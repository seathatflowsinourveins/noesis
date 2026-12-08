#!/usr/bin/env python3
"""Pre-Wall (<= 2026-10-15) H115 Decoupled Dual-Leg SSR Uptick + Inverse-ETF + EOD Guard Study.

Preregistered and cryptographically locked in `/mnt/z/sota-data/manifests/prewall_h115_prereg.json`
(`6` decoupled LONG arms + `6` decoupled SHORT arms = `12` arms total, `K: 1,770 -> 1,782`,
`HLZ t = 4.8091`), addressing all three causal failures diagnosed in H114:

1. **SHORT SSR Uptick Repricing + EOD Squeeze Guard + Causal Inverse-ETF Routing:**
   - Enables `RegShoRule201SsrConfig(enforce_mode="REPRICE_UPTICK", reprice_aggressive_limits=True)`
     so `COLLARED_LIMIT_OTO` short orders under Reg SHO Rule 201 reprice cleanly to `NBB + 1 tick`
     instead of accumulating `12,303` SSR rejections (`ssr_rejected_short_orders == 0`).
   - Tests `eod_flatten_shorts=True` (no-overnight-short-squeeze guard flattening at 15:55 ET).
   - Tests causal `regime == -1` bear-regime inverse-ETF routing (`SOXS`/`SQQQ` long-inverse
     exposure with zero SSR uptick rejection and zero CTB borrow fee) and hybrid routing.
2. **LONG Payoff Convexity & Sample Power (`n_trades >= min_trl`):**
   - Evaluates broader pre-wall conformal selectivity (`q75..q90`, `max_events_per_leg=400`),
     `breathing_compound` progressive profit-lock trailing (`enable_half_r_micro_lock=False`), and
     `enable_non_noise_fast_sell` ablations (`False` vs `True`).
3. **Decoupled Tuning Selection (`<= 2025-10-31`) & Untouched Holdout (`2025-11-11..2026-10-15`):**
   - LONG selects its best arm independently on Tuning; SHORT selects its best arm independently on
     Tuning; Holdout evaluates `LONG`, `SHORT`, `COMBINED`, and `COMBINED_AUTOREVERSE` once.
   - Runs full `NautilusTrader v2` `BacktestNode` + PR #73 4-`SimulationModules` + Rust
     `hftbacktest` L1 Gate 1 + `skfolio` `8/3` CPCV (`21` OOS paths, `cpcv_min_samples=48`) +
     `ml4t-diagnostic` DSR/MinTRL/PBO + `arch` SPA + `statsmodels` HAC + `2022-2023` Bear Stress
     Block + unmodified `nautilus_dark` tearsheets + live `MLflow :5000`.
"""

from __future__ import annotations

import argparse
import bisect
import contextlib
import hashlib
import json
import math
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
    _append_trial_ledger,
    _atomic_write_json,
    _evaluate_leg_six_gates,
    _sha256_file,
    ensure_bear_2022_2023_catalog,
    read_prior_ledger_cumulative_k,
    verify_risk_kernel_sha256,
)
from scripts.run_h112_prewall_study import (  # noqa: E402
    DEFAULT_H111_DOSSIER_PATH,
    DEFAULT_L1_MAX_SPREAD_BPS,
    _build_h112_dry_run_panel,
    _compute_spy_benchmark_returns,
    _evaluate_h112_l1_gate,
    _load_window_bars,
    _plan_non_overlapping_windows,
    apply_h112_conformal_gate,
)
from scripts.run_h113_prewall_study import (  # noqa: E402
    DEFAULT_DOSSIER_PATH as DEFAULT_H113_DOSSIER_PATH,
)
from scripts.run_h113_prewall_study import (  # noqa: E402
    DEFAULT_H112_DOSSIER_PATH,
    _build_h113_signals_from_bars,
    attach_dml_confounders,
    fit_h113_dml_conformal_model,
    run_chernozhukov_plr_dml,
    transform_with_dml_orth_features,
)
from scripts.run_h114_prewall_study import (  # noqa: E402
    DEFAULT_CALIBRATION_DB_PATH,
    _extract_sim_modules_diagnostics,
    _read_disk_z_calibration_audit,
    calibrate_causal_per_symbol_min_trailing,
    load_pit_corporate_actions,
)
from scripts.run_h114_prewall_study import (  # noqa: E402
    DEFAULT_DOSSIER_PATH as DEFAULT_H114_DOSSIER_PATH,
)
from scripts.run_sim_backtest_tearsheet_suite import (  # noqa: E402
    build_causal_multi_session_signals,
    populate_nautilus_parquet_catalog,
)

from tier0_sota import discovery as disc  # noqa: E402
from tier0_sota import engine as eng  # noqa: E402
from tier0_sota import research as res  # noqa: E402
from tier0_sota import sim_modules as sm  # noqa: E402

ET_TZ = ZoneInfo("America/New_York")
SCHEMA_VERSION = "tier0.prewall-h115-falsification-dossier.v1"
PREREG_SCHEMA_VERSION = "tier0.prewall-h115-prereg.v1"
MAX_H115_LONG_ARMS = 6
MAX_H115_SHORT_ARMS = 6
MAX_H115_ARMS = MAX_H115_LONG_ARMS + MAX_H115_SHORT_ARMS

DEFAULT_DOSSIER_PATH = disc.DEFAULT_DATA_ROOT / "manifests" / "h115_prewall_dossier.json"
DEFAULT_PREREG_SNAPSHOT_PATH = disc.DEFAULT_DATA_ROOT / "manifests" / "prewall_h115_prereg.json"
DEFAULT_MLFLOW_URI = resolve_mlflow_tracking_uri()
DEFAULT_MLFLOW_EXPERIMENT = "tier0-sota-h115-falsification"

LOCKED_H115_PREREGISTRATION: dict[str, Any] = {
    "schema_version": PREREG_SCHEMA_VERSION,
    "hypothesis_id": "H115_DECOUPLED_SSR_UPTICK_INVERSE_ETF_EOD_GUARD",
    "registered_at_utc": "2026-11-29T17:10:00+00:00",
    "prewall_cutoff_iso": PREWALL_CUTOFF_ISO,
    "paper_only": True,
    "live_execution_enabled": False,
    "risk_kernel_sha256": EXPECTED_RISK_SHA256,
    "forbidden_live_ports": [4001, 7496, 8796, 8798],
    "temporal_splits": {
        "tuning_start": "2024-01-31",
        "tuning_end": "2025-10-31",
        "purge_gap_trading_days": 6,
        "dml_crossfit_folds": 5,
        "holdout_start": "2025-11-11",
        "holdout_end": PREWALL_CUTOFF_ISO,
        "bear_stress_start": "2022-01-03",
        "bear_stress_end": "2023-12-29",
        "causal_bar_visibility": "t_close_ns = t_ns + 60_000_000_000 <= decision_ts_ns",
        "calendar": "XNYS",
    },
    "trial_accounting": {
        "prior_ledger_cumulative_k_base": 1770,
        "h115_preregistered_long_arms": MAX_H115_LONG_ARMS,
        "h115_preregistered_short_arms": MAX_H115_SHORT_ARMS,
        "h115_preregistered_arms": MAX_H115_ARMS,
        "max_allowed_arms": MAX_H115_ARMS,
        "cumulative_trials_total_floor": 1770 + MAX_H115_ARMS,
        "hlz_t_hurdle_floor": round(float(res.hlz_t_hurdle(1770 + MAX_H115_ARMS)), 4),
        "ledger_path": str(DEFAULT_LEDGER_PATH),
        "ledger_study_id": "H115_DECOUPLED_SSR_UPTICK_INVERSE_ETF_V1",
    },
    "wave3_mechanisms_tested": {
        "decoupled_per_leg_arm_selection": True,
        "ssr_uptick_reprice_aggressive_limits": True,
        "causal_bear_inverse_etf_routing": ["SOXS", "SQQQ"],
        "eod_no_overnight_short_squeeze_guard": True,
        "eod_flatten_minute_et": 955,
        "pr73_simulation_modules": [
            "PitCorporateActionsModule",
            "RegShoRule201SsrModule",
            "LuldHaltReopenModule",
            "ShortBorrowCtbRecallModule",
        ],
    },
    "long_candidate_arms": [
        {
            "arm_id": "H115_L01",
            "leg": "LONG",
            "selectivity_profile": "conformal_q75",
            "mapie_confidence_level": 0.70,
            "max_select_quantile": 0.25,
            "hold_sessions": 3,
            "long_min_intraday_rvol": 2.0,
            "rth_entry_mode": "COLLARED_LIMIT_OTO",
            "emulate_oto_stop": False,
            "r_lock_preset": "breathing_compound",
            "enable_half_r_micro_lock": False,
            "min_trail_floor_mult": "1.5",
            "enable_non_noise_fast_sell": False,
            "use_calibrated_min_trailing": True,
            "use_sim_modules": True,
        },
        {
            "arm_id": "H115_L02",
            "leg": "LONG",
            "selectivity_profile": "conformal_q75",
            "mapie_confidence_level": 0.70,
            "max_select_quantile": 0.25,
            "hold_sessions": 3,
            "long_min_intraday_rvol": 2.5,
            "rth_entry_mode": "COLLARED_LIMIT_OTO",
            "emulate_oto_stop": False,
            "r_lock_preset": "breathing_compound",
            "enable_half_r_micro_lock": False,
            "min_trail_floor_mult": "1.5",
            "enable_non_noise_fast_sell": False,
            "use_calibrated_min_trailing": True,
            "use_sim_modules": True,
        },
        {
            "arm_id": "H115_L03",
            "leg": "LONG",
            "selectivity_profile": "conformal_q80",
            "mapie_confidence_level": 0.75,
            "max_select_quantile": 0.20,
            "hold_sessions": 3,
            "long_min_intraday_rvol": 2.5,
            "rth_entry_mode": "COLLARED_LIMIT_OTO",
            "emulate_oto_stop": False,
            "r_lock_preset": "breathing_compound",
            "enable_half_r_micro_lock": False,
            "min_trail_floor_mult": "1.5",
            "enable_non_noise_fast_sell": False,
            "use_calibrated_min_trailing": True,
            "use_sim_modules": True,
        },
        {
            "arm_id": "H115_L04",
            "leg": "LONG",
            "selectivity_profile": "conformal_q80",
            "mapie_confidence_level": 0.75,
            "max_select_quantile": 0.20,
            "hold_sessions": 4,
            "long_min_intraday_rvol": 2.5,
            "rth_entry_mode": "COLLARED_LIMIT_OTO",
            "emulate_oto_stop": False,
            "r_lock_preset": "breathing_compound",
            "enable_half_r_micro_lock": False,
            "min_trail_floor_mult": "1.8",
            "enable_non_noise_fast_sell": False,
            "use_calibrated_min_trailing": True,
            "use_sim_modules": True,
        },
        {
            "arm_id": "H115_L05",
            "leg": "LONG",
            "selectivity_profile": "conformal_q85",
            "mapie_confidence_level": 0.80,
            "max_select_quantile": 0.15,
            "hold_sessions": 3,
            "long_min_intraday_rvol": 2.5,
            "rth_entry_mode": "COLLARED_LIMIT_OTO",
            "emulate_oto_stop": False,
            "r_lock_preset": "breathing_compound",
            "enable_half_r_micro_lock": False,
            "min_trail_floor_mult": "1.5",
            "enable_non_noise_fast_sell": False,
            "use_calibrated_min_trailing": True,
            "use_sim_modules": True,
        },
        {
            "arm_id": "H115_L06",
            "leg": "LONG",
            "selectivity_profile": "conformal_q90",
            "mapie_confidence_level": 0.80,
            "max_select_quantile": 0.10,
            "hold_sessions": 3,
            "long_min_intraday_rvol": 2.5,
            "rth_entry_mode": "COLLARED_LIMIT_OTO",
            "emulate_oto_stop": False,
            "r_lock_preset": "breathing_compound",
            "enable_half_r_micro_lock": False,
            "min_trail_floor_mult": "1.5",
            "enable_non_noise_fast_sell": True,
            "use_calibrated_min_trailing": True,
            "use_sim_modules": True,
        },
    ],
    "short_candidate_arms": [
        {
            "arm_id": "H115_S01",
            "leg": "SHORT",
            "short_routing": "DIRECT_SHORT_SSR_REPRICE",
            "selectivity_profile": "conformal_q85",
            "mapie_confidence_level": 0.80,
            "max_select_quantile": 0.15,
            "hold_sessions": 3,
            "inverse_rvol_threshold": 1.8,
            "eod_flatten_shorts": False,
            "reprice_aggressive_limits": True,
            "rth_entry_mode": "COLLARED_LIMIT_OTO",
            "emulate_oto_stop": False,
            "r_lock_preset": "breathing_compound",
            "enable_half_r_micro_lock": False,
            "min_trail_floor_mult": "1.5",
            "enable_non_noise_fast_sell": False,
            "use_calibrated_min_trailing": True,
            "use_sim_modules": True,
        },
        {
            "arm_id": "H115_S02",
            "leg": "SHORT",
            "short_routing": "DIRECT_SHORT_SSR_REPRICE",
            "selectivity_profile": "conformal_q85",
            "mapie_confidence_level": 0.80,
            "max_select_quantile": 0.15,
            "hold_sessions": 1,
            "inverse_rvol_threshold": 1.8,
            "eod_flatten_shorts": True,
            "reprice_aggressive_limits": True,
            "rth_entry_mode": "COLLARED_LIMIT_OTO",
            "emulate_oto_stop": False,
            "r_lock_preset": "breathing_compound",
            "enable_half_r_micro_lock": False,
            "min_trail_floor_mult": "1.5",
            "enable_non_noise_fast_sell": False,
            "use_calibrated_min_trailing": True,
            "use_sim_modules": True,
        },
        {
            "arm_id": "H115_S03",
            "leg": "SHORT",
            "short_routing": "DIRECT_SHORT_SSR_REPRICE",
            "selectivity_profile": "conformal_q80",
            "mapie_confidence_level": 0.75,
            "max_select_quantile": 0.20,
            "hold_sessions": 1,
            "inverse_rvol_threshold": 1.8,
            "eod_flatten_shorts": True,
            "reprice_aggressive_limits": True,
            "rth_entry_mode": "COLLARED_LIMIT_OTO",
            "emulate_oto_stop": False,
            "r_lock_preset": "breathing_compound",
            "enable_half_r_micro_lock": False,
            "min_trail_floor_mult": "1.5",
            "enable_non_noise_fast_sell": True,
            "use_calibrated_min_trailing": True,
            "use_sim_modules": True,
        },
        {
            "arm_id": "H115_S04",
            "leg": "SHORT",
            "short_routing": "INVERSE_ETF_BEAR_ROUTING",
            "selectivity_profile": "causal_reg_neg1",
            "mapie_confidence_level": 0.80,
            "max_select_quantile": 0.15,
            "hold_sessions": 1,
            "inverse_rvol_threshold": 1.8,
            "eod_flatten_shorts": True,
            "reprice_aggressive_limits": True,
            "rth_entry_mode": "COLLARED_LIMIT_OTO",
            "emulate_oto_stop": False,
            "r_lock_preset": "breathing_compound",
            "enable_half_r_micro_lock": False,
            "min_trail_floor_mult": "1.5",
            "enable_non_noise_fast_sell": False,
            "use_calibrated_min_trailing": True,
            "use_sim_modules": True,
        },
        {
            "arm_id": "H115_S05",
            "leg": "SHORT",
            "short_routing": "INVERSE_ETF_BEAR_ROUTING",
            "selectivity_profile": "causal_reg_neg1",
            "mapie_confidence_level": 0.80,
            "max_select_quantile": 0.15,
            "hold_sessions": 1,
            "inverse_rvol_threshold": 2.0,
            "eod_flatten_shorts": True,
            "reprice_aggressive_limits": True,
            "rth_entry_mode": "COLLARED_LIMIT_OTO",
            "emulate_oto_stop": False,
            "r_lock_preset": "breathing_compound",
            "enable_half_r_micro_lock": False,
            "min_trail_floor_mult": "1.5",
            "enable_non_noise_fast_sell": False,
            "use_calibrated_min_trailing": True,
            "use_sim_modules": True,
        },
        {
            "arm_id": "H115_S06",
            "leg": "SHORT",
            "short_routing": "HYBRID_SSR_REPRICE_PLUS_INVERSE_ETF",
            "selectivity_profile": "conformal_q85",
            "mapie_confidence_level": 0.80,
            "max_select_quantile": 0.15,
            "hold_sessions": 1,
            "inverse_rvol_threshold": 1.8,
            "eod_flatten_shorts": True,
            "reprice_aggressive_limits": True,
            "rth_entry_mode": "COLLARED_LIMIT_OTO",
            "emulate_oto_stop": False,
            "r_lock_preset": "breathing_compound",
            "enable_half_r_micro_lock": False,
            "min_trail_floor_mult": "1.5",
            "enable_non_noise_fast_sell": False,
            "use_calibrated_min_trailing": True,
            "use_sim_modules": True,
        },
    ],
    "six_gate_promotion_contract": {
        "cpcv_n_folds": 8,
        "cpcv_n_test_folds": 3,
        "cpcv_min_samples": 48,
        "cpcv_oos_paths_required": 16,
        "dsr_min": 0.95,
        "pbo_max": 0.50,
        "spa_p_max": 0.05,
        "l1_min_fills_per_leg": 16,
        "l1_markout_floor_bps": -20.0,
        "promote_rule": (
            "PROMOTE only if BOTH LONG and SHORT independently pass 6/6 gates on untouched "
            "pre-wall Holdout (2025-11-11..2026-10-15) at cumulative K >= 1782 (HLZ t >= 4.8091) "
            "with unprotected_shares_count == 0."
        ),
    },
}


def _log_stage(msg: str) -> None:
    ts = datetime.now(UTC).strftime("%H:%M:%S")
    print(f"[h115 {ts}Z] {msg}", file=sys.stderr, flush=True)


def load_h115_preregistration(path: Path | None = None) -> tuple[dict[str, Any], str]:
    """Load & validate H115 decoupled preregistration contract (fail-closed PIT/arm caps)."""
    if path is not None:
        raw = path.read_bytes()
        doc = json.loads(raw.decode("utf-8"))
        sha = hashlib.sha256(raw).hexdigest()
    else:
        canonical = json.dumps(LOCKED_H115_PREREGISTRATION, sort_keys=True, separators=(",", ":"))
        doc = json.loads(canonical)
        sha = hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    cutoff = str(doc.get("prewall_cutoff_iso", ""))
    disc.assert_pre_wall_date(cutoff)
    if doc.get("paper_only") is not True or doc.get("live_execution_enabled") is not False:
        raise ValueError("H115 preregistration failed paper_only / live_execution_enabled check")
    long_arms = doc.get("long_candidate_arms")
    short_arms = doc.get("short_candidate_arms")
    if not isinstance(long_arms, list) or not (1 <= len(long_arms) <= MAX_H115_LONG_ARMS):
        raise ValueError(
            f"H115 preregistration must declare 1..{MAX_H115_LONG_ARMS} long_candidate_arms"
        )
    if not isinstance(short_arms, list) or not (1 <= len(short_arms) <= MAX_H115_SHORT_ARMS):
        raise ValueError(
            f"H115 preregistration must declare 1..{MAX_H115_SHORT_ARMS} short_candidate_arms"
        )
    return doc, sha


def build_causal_inverse_etf_signals_for_days(
    lake_root: Path,
    *,
    days: Sequence[str],
    inverse_rvol_threshold: float = 1.8,
    eod_flatten_minute_et: int = 955,
    max_trade_date: str = PREWALL_CUTOFF_ISO,
) -> tuple[dict[str, dict[int, int]], pl.DataFrame, list[str], dict[str, Any]]:
    """Build causal `reg == -1` SOXS/SQQQ long-inverse signals & slice bars to active days."""
    disc.assert_pre_wall_date(max_trade_date)
    bars_root = lake_root / "alpaca-sip" / "raw" / "bars-1min"
    syms = ("SPY", "QQQ", "SOXX", "SOXS", "SQQQ")
    frames: list[pl.DataFrame] = []
    for wd in sorted(d for d in days if d <= max_trade_date):
        day_dir = bars_root / wd
        if not day_dir.is_dir():
            continue
        d_wd = date.fromisoformat(wd)
        lo_ns = int(datetime.combine(d_wd, dt_time(9, 0), tzinfo=ET_TZ).timestamp() * 1e9)
        hi_ns = int(datetime.combine(d_wd, dt_time(16, 30), tzinfo=ET_TZ).timestamp() * 1e9)
        sub = (
            pl.scan_parquet(str(day_dir / "*.parquet"))
            .filter(
                pl.col("symbol").str.to_uppercase().is_in(list(syms))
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
        return {}, pl.DataFrame(), [], {"signals_count": 0, "active_days": 0}

    full_df = disc.validate_causal_bars(
        pl.concat(frames, how="vertical_relaxed")
        .unique(subset=["symbol", "t_ns"], keep="last")
        .sort(["symbol", "t_ns"]),
        validate=True,
    )
    bm_df = full_df.filter(pl.col("symbol").is_in(list(REGIME_BENCHMARKS))).sort(["t_ns", "symbol"])
    reg_map = disc.compute_causal_market_regime(bm_df) if bm_df.height >= 20 else {}
    sorted_reg_ts = sorted(reg_map)

    def _reg_at(ts_close_ns: int) -> int:
        if not sorted_reg_ts:
            return 0
        idx = bisect.bisect_right(sorted_reg_ts, ts_close_ns) - 1
        return reg_map[sorted_reg_ts[idx]] if idx >= 0 else 0

    signals: dict[str, dict[int, int]] = {}
    active_days_set: set[str] = set()
    eod_h, eod_m = divmod(int(eod_flatten_minute_et), 60)
    total_entries = 0

    for sym in BEAR_INVERSE_HEDGES:
        sub = full_df.filter(pl.col("symbol") == sym).sort("t_ns")
        if sub.is_empty():
            continue
        cur_d: date | None = None
        done_today = False
        pv = 0.0
        vv = 0.0
        his: list[float] = []
        vols: list[float] = []
        smap: dict[int, int] = {}

        for t_ns, hi, lo, cl, vol in sub.select(["t_ns", "h", "l", "c", "v"]).iter_rows():
            dt_ny = datetime.fromtimestamp(int(t_ns) / 1e9, tz=UTC).astimezone(ET_TZ)
            d_ny = dt_ny.date()
            hm = dt_ny.hour * 60 + dt_ny.minute
            if d_ny != cur_d:
                cur_d = d_ny
                done_today = False
                pv = 0.0
                vv = 0.0
                his = []
                vols = []
            if hm < 570 or hm >= 960:
                continue
            pv += ((float(hi) + float(lo) + float(cl)) / 3.0) * float(vol)
            vv += float(vol)
            vw = pv / vv if vv > 0.0 else float(cl)
            t_close_ns = int(t_ns) + disc.BAR_DURATION_NS
            if not done_today and 585 <= hm <= 870 and len(his) >= 15:
                base_v = sum(vols[:-4]) / max(1, len(vols) - 4) if len(vols) >= 10 else 0.0
                recent_v = (sum(vols[-4:]) + float(vol)) / 5.0 if len(vols) >= 10 else 0.0
                rvol = (recent_v / base_v) if base_v > 0.0 else 0.0
                if (
                    _reg_at(t_close_ns) == -1
                    and float(cl) > max(his[-30:])
                    and float(cl) > vw
                    and rvol >= float(inverse_rvol_threshold)
                ):
                    smap[t_close_ns] = 1
                    ex_ns = int(
                        datetime.combine(d_ny, dt_time(eod_h, eod_m), tzinfo=ET_TZ).timestamp()
                        * 1e9
                    )
                    smap[ex_ns] = 0
                    active_days_set.add(d_ny.isoformat())
                    done_today = True
                    total_entries += 1
            his.append(float(hi))
            vols.append(float(vol))
        if smap:
            signals[sym] = smap

    if not active_days_set:
        return {}, pl.DataFrame(), [], {"signals_count": 0, "active_days": 0}

    active_days = sorted(active_days_set)
    sliced_df = (
        full_df.with_columns(
            pl.from_epoch(pl.col("t_ns"), time_unit="ns")
            .dt.replace_time_zone("UTC")
            .dt.convert_time_zone("America/New_York")
            .dt.date()
            .cast(pl.String)
            .alias("_ny_d")
        )
        .filter(pl.col("_ny_d").is_in(active_days))
        .drop("_ny_d")
        .sort(["symbol", "t_ns"])
    )
    return (
        signals,
        sliced_df,
        active_days,
        {
            "signals_count": total_entries,
            "by_symbol": {
                s: sum(1 for v in m.values() if v > 0) for s, m in sorted(signals.items())
            },
            "active_days": len(active_days),
        },
    )


def merge_signal_maps(
    *maps: Mapping[str, Mapping[int, int]],
) -> dict[str, dict[int, int]]:
    """Merge per-symbol signal dicts deterministically without mutating inputs."""
    merged: dict[str, dict[int, int]] = {}
    for mp in maps:
        for sym, smap in mp.items():
            dst = merged.setdefault(str(sym).upper(), {})
            for ts_ns, val in smap.items():
                dst[int(ts_ns)] = int(val)
    return merged


def run_h115_backtest_node(
    catalog_dir: Path,
    *,
    symbols: Sequence[str],
    benchmark_symbols: Sequence[str],
    signals_by_symbol: Mapping[str, dict[int, int]],
    arm: Mapping[str, Any],
    cost_bps_per_side: Decimal,
    auto_reverse: bool,
    auto_reentry: bool = False,
    min_reentry_lock_tier: int = 2,
    reentry_cooldown_secs: int = 60,
    max_reentries: int = 2,
    enable_non_noise_fast_sell: bool | None = None,
    eod_flatten_shorts: bool | None = None,
    reprice_aggressive_limits: bool | None = None,
    per_symbol_min_trailing_pct: Mapping[str, Decimal | float | str] | None = None,
    per_symbol_archetype: Mapping[str, str] | None = None,
    corporate_actions: Sequence[sm.CorporateActionEvent] = (),
    htb_ctb_rate_by_symbol: Mapping[str, Decimal] | None = None,
    as_of_date_iso: str = PREWALL_CUTOFF_ISO,
    tearsheet_path: Path | None = None,
    tearsheet_title: str | None = None,
    benchmark_returns: Any = None,
) -> dict[str, Any]:
    """Run official NautilusTrader v2 BacktestNode with H115 SSR uptick repricing & EOD guard."""
    if not signals_by_symbol or not symbols:
        return {
            "engine": "NautilusTrader v2 BacktestNode (empty)",
            "trade_returns": (),
            "round_trip_trades_count": 0,
            "total_return_pct": 0.0,
            "auto_reverses_total": 0,
            "auto_reentries_total": 0,
            "reentry_loser_blocks_total": 0,
            "fast_sell_exits_total": 0,
            "eod_short_flattens_total": 0,
            "unprotected_shares_count": 0,
            "rth_limit_oto_entries": 0,
            "oto_emulated_stops": 0,
            "stops_attached_total": 0,
            "trailing_ratchets_total": 0,
            "session_transitions_total": 0,
            "sim_modules_diagnostics": _extract_sim_modules_diagnostics(()),
        }

    eff_reprice_limits = (
        bool(reprice_aggressive_limits)
        if reprice_aggressive_limits is not None
        else bool(arm.get("reprice_aggressive_limits", True))
    )
    eff_eod_shorts = (
        bool(eod_flatten_shorts)
        if eod_flatten_shorts is not None
        else bool(arm.get("eod_flatten_shorts", False))
    )
    use_sim_mods = bool(arm.get("use_sim_modules", True))
    sim_mods: tuple[Any, ...] = (
        sm.build_us_equities_sim_modules(
            ssr_config=sm.RegShoRule201SsrConfig(
                enforce_mode="REPRICE_UPTICK",
                reprice_aggressive_limits=eff_reprice_limits,
            ),
            luld_config=sm.LuldHaltReopenConfig(
                auto_detect_band_breach=True,
                tier1_band_pct=Decimal("0.05"),
                reopen_collar_slippage_bps=Decimal("25.0"),
                rth_only=True,
            ),
            borrow_config=sm.ShortBorrowCtbRecallConfig(
                default_annual_ctb_rate=Decimal("0.005"),
                annual_ctb_rate_by_symbol=dict(htb_ctb_rate_by_symbol or {}),
                round_lot_size=100,
                accrue_same_day_intraday=True,
            ),
            corp_actions_config=sm.PitCorporateActionsConfig(
                actions=tuple(corporate_actions),
                as_of_date_iso=as_of_date_iso,
                enforce_prewall=True,
            ),
        )
        if use_sim_mods
        else ()
    )

    rth_mode: Literal["MARKET", "COLLARED_LIMIT_OTO"] = (
        "MARKET" if str(arm.get("rth_entry_mode", "")) == "MARKET" else "COLLARED_LIMIT_OTO"
    )
    r_lock_preset = str(arm.get("r_lock_preset", "breathing_compound"))
    eff_fast_sell = (
        bool(enable_non_noise_fast_sell)
        if enable_non_noise_fast_sell is not None
        else bool(arm.get("enable_non_noise_fast_sell", False))
    )
    eff_min_trails = (
        dict(per_symbol_min_trailing_pct)
        if (bool(arm.get("use_calibrated_min_trailing", True)) and per_symbol_min_trailing_pct)
        else None
    )

    rep = eng.run_nautilus_catalog_backtest_node(
        catalog_dir,
        symbols=list(symbols),
        benchmark_symbols=list(benchmark_symbols),
        signals_by_symbol=signals_by_symbol,
        venue_profile="ALPACA_PAPER_1000",
        starting_cash=Decimal("100000"),
        cost_bps_per_side=Decimal(str(cost_bps_per_side)),
        chunk_size=50_000,
        rth_entry_mode=rth_mode,
        emulate_oto_stop=bool(arm.get("emulate_oto_stop", False)),
        r_lock_preset=r_lock_preset,
        per_symbol_min_trailing_pct=eff_min_trails,
        per_symbol_archetype=per_symbol_archetype,
        strategy_kwargs={
            "enable_24x5_trailing": True,
            "session_protection_24x5": eng.SESSION_PROTECTION_24X5,
            "auto_reverse": bool(auto_reverse),
            "auto_reentry": bool(auto_reentry),
            "min_reentry_lock_tier": int(min_reentry_lock_tier),
            "reentry_cooldown_secs": int(reentry_cooldown_secs),
            "max_reentries": int(max_reentries),
            "semi_auto_confirmed": True,
            "shortable": True,
            "enable_native_5m_bars": False,
            "enable_adaptive_lossless_be": True,
            "enable_half_r_micro_lock": bool(
                arm.get("enable_half_r_micro_lock", r_lock_preset != "breathing_compound")
            ),
            "min_trail_floor_mult": Decimal(str(arm.get("min_trail_floor_mult", "1.5"))),
            "enable_non_noise_fast_sell": eff_fast_sell,
            "eod_flatten_shorts": eff_eod_shorts,
            "eod_flatten_minute_et": 955,
        },
        bar_adaptive_high_low_ordering=True,
        liquidity_consumption=True,
        prob_fill_on_limit=0.85,
        random_seed=115,
        latency_scale=1.0,
        modules=sim_mods,
        tearsheet_output_path=tearsheet_path,
        tearsheet_title=tearsheet_title,
        benchmark_returns=benchmark_returns,
    )
    rep["win_rate_pct"] = round(float(rep.get("win_rate", 0.0)) * 100.0, 2)
    rep["auto_reverse_enabled"] = bool(auto_reverse)
    rep["auto_reentry_enabled"] = bool(auto_reentry)
    rep["min_reentry_lock_tier"] = int(min_reentry_lock_tier)
    rep["reentry_cooldown_secs"] = int(reentry_cooldown_secs)
    rep["enable_non_noise_fast_sell"] = eff_fast_sell
    rep["eod_flatten_shorts"] = eff_eod_shorts
    rep["reprice_aggressive_limits"] = eff_reprice_limits
    rep["calibrated_min_trailing_symbols_applied"] = (
        sum(1 for s in symbols if eff_min_trails and s.upper() in eff_min_trails)
        if eff_min_trails
        else 0
    )
    rep["sim_modules_diagnostics"] = _extract_sim_modules_diagnostics(sim_mods)
    return rep


def _run_h115_bear_stress_block(
    bear_catalog_dir: Path,
    *,
    arm: Mapping[str, Any],
    per_symbol_min_trailing_pct: Mapping[str, Decimal],
    per_symbol_archetype: Mapping[str, str],
    eod_flatten_shorts: bool,
    tearsheet_path: Path | None,
    dry_run: bool,
) -> dict[str, Any]:
    """Run causal 2022-2023 Bear Stress Block with SSR uptick repricing + EOD short guard."""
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

    tmp_cat = Path(tempfile.mkdtemp(prefix="h115_bear_cat_"))
    try:
        populate_nautilus_parquet_catalog(
            bars_df, tmp_cat, clear_existing=True, verify_round_trip=False
        )
        rep = run_h115_backtest_node(
            tmp_cat,
            symbols=sorted(bear_sigs.keys()),
            benchmark_symbols=benchmarks,
            signals_by_symbol=bear_sigs,
            arm=arm,
            cost_bps_per_side=Decimal("4.0"),
            auto_reverse=True,
            auto_reentry=True,
            min_reentry_lock_tier=2,
            reentry_cooldown_secs=60,
            enable_non_noise_fast_sell=bool(arm.get("enable_non_noise_fast_sell", False)),
            eod_flatten_shorts=eod_flatten_shorts,
            reprice_aggressive_limits=True,
            per_symbol_min_trailing_pct=per_symbol_min_trailing_pct,
            per_symbol_archetype=per_symbol_archetype,
            as_of_date_iso="2023-12-29",
            tearsheet_path=tearsheet_path,
            tearsheet_title=(
                "Tier-0 SOTA H115 2022-2023 Bear Stress Block "
                "(SSR Uptick Reprice + Inverse ETF + EOD Short Guard)"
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
        "reentry_loser_blocks_total": int(rep.get("reentry_loser_blocks_total", 0)),
        "fast_sell_exits_total": int(rep.get("fast_sell_exits_total", 0)),
        "eod_short_flattens_total": int(rep.get("eod_short_flattens_total", 0)),
        "unprotected_shares_count": int(rep.get("unprotected_shares_count", 0)),
        "sim_modules_diagnostics": rep.get("sim_modules_diagnostics"),
        "tearsheet_path": str(tearsheet_path)
        if tearsheet_path is not None and tearsheet_path.is_file()
        else None,
    }


def _build_h111_to_h115_comparison(
    h111_path: Path,
    h112_path: Path,
    h113_path: Path,
    h114_path: Path,
    h115_six_gate: Mapping[str, Any],
    h115_node_stats: Mapping[str, Any],
    h115_bear: Mapping[str, Any],
) -> dict[str, Any]:
    def _load(p: Path) -> dict[str, Any]:
        if not p.is_file():
            return {}
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return {}

    d111, d112, d113, d114 = (
        _load(h111_path),
        _load(h112_path),
        _load(h113_path),
        _load(h114_path),
    )
    legs_out: dict[str, Any] = {}
    for leg in ("LONG", "SHORT", "COMBINED", "COMBINED_AUTOREVERSE"):
        a = (d111.get("holdout_six_gate") or {}).get(leg) or {}
        b = (d112.get("holdout_six_gate") or {}).get(leg) or {}
        c = (d113.get("holdout_six_gate") or {}).get(leg) or {}
        d = (d114.get("holdout_six_gate") or {}).get(leg) or {}
        e = h115_six_gate.get(leg) or {}
        a1, a2 = a.get("falsification_1x") or {}, a.get("falsification_2x") or {}
        b1, b2 = b.get("falsification_1x") or {}, b.get("falsification_2x") or {}
        c1, c2 = c.get("falsification_1x") or {}, c.get("falsification_2x") or {}
        d1, d2 = d.get("falsification_1x") or {}, d.get("falsification_2x") or {}
        e1, e2 = e.get("falsification_1x") or {}, e.get("falsification_2x") or {}
        nd = (d114.get("holdout_nautilus_stats") or {}).get(leg) or {}
        ne = h115_node_stats.get(leg) or {}
        legs_out[leg] = {
            "h111_1x_bps": a1.get("mean_bps"),
            "h112_1x_bps": b1.get("mean_bps"),
            "h113_1x_bps": c1.get("mean_bps"),
            "h114_1x_bps": d1.get("mean_bps"),
            "h115_1x_bps": e1.get("mean_bps"),
            "h111_2x_bps": a2.get("mean_bps"),
            "h112_2x_bps": b2.get("mean_bps"),
            "h113_2x_bps": c2.get("mean_bps"),
            "h114_2x_bps": d2.get("mean_bps"),
            "h115_2x_bps": e2.get("mean_bps"),
            "h114_gates_passed": d.get("gates_passed_count"),
            "h115_gates_passed": e.get("gates_passed_count"),
            "h114_profit_factor": nd.get("profit_factor"),
            "h115_profit_factor": ne.get("profit_factor"),
            "h114_payoff_ratio": nd.get("payoff_ratio"),
            "h115_payoff_ratio": ne.get("payoff_ratio"),
        }
    return {
        "h111_dossier_found": bool(d111),
        "h112_dossier_found": bool(d112),
        "h113_dossier_found": bool(d113),
        "h114_dossier_found": bool(d114),
        "legs": legs_out,
        "bear_2022_2023": {
            "h111_mean_1x_bps": (d111.get("bear_2022_2023_stress_block") or {}).get("mean_1x_bps"),
            "h112_mean_1x_bps": (d112.get("bear_2022_2023_stress_block") or {}).get("mean_1x_bps"),
            "h113_mean_1x_bps": (d113.get("bear_2022_2023_stress_block") or {}).get("mean_1x_bps"),
            "h114_mean_1x_bps": (d114.get("bear_2022_2023_stress_block") or {}).get("mean_1x_bps"),
            "h115_mean_1x_bps": h115_bear.get("mean_1x_bps"),
            "h114_profit_factor": (d114.get("bear_2022_2023_stress_block") or {}).get(
                "profit_factor"
            ),
            "h115_profit_factor": h115_bear.get("profit_factor"),
        },
    }


def _log_h115_to_mlflow(
    dossier: Mapping[str, Any],
    *,
    tracking_uri: str | None = None,
    experiment_name: str,
    tearsheet_paths: Sequence[Path],
) -> dict[str, Any]:
    resolved_tracking_uri = resolve_mlflow_tracking_uri(explicit=tracking_uri)
    try:
        import mlflow

        mlflow.set_tracking_uri(resolved_tracking_uri)
        exp = mlflow.set_experiment(experiment_name)
        with mlflow.start_run(run_name="h115-wave3-decoupled-ssr-uptick-inverse-etf-6gate") as run:
            mlflow.set_tags(
                {
                    "hypothesis_id": str(dossier["hypothesis_id"]),
                    "paper_only": "true",
                    "live_execution_enabled": "false",
                    "prewall_cutoff_iso": PREWALL_CUTOFF_ISO,
                    "risk_kernel_sha256": EXPECTED_RISK_SHA256,
                    "overall_verdict": str(dossier["verdict"]["overall_verdict"]),
                    "wave": "wave3",
                }
            )
            mlflow.log_params(
                {
                    "selected_long_arm_id": str(dossier["tuning"]["selected_long_arm_id"]),
                    "selected_short_arm_id": str(dossier["tuning"]["selected_short_arm_id"]),
                    "short_routing": str(
                        dossier["tuning"]["selected_short_arm"].get("short_routing", "")
                    ),
                    "eod_flatten_shorts": bool(
                        dossier["tuning"]["selected_short_arm"].get("eod_flatten_shorts", False)
                    ),
                    "reprice_aggressive_limits": bool(
                        dossier["tuning"]["selected_short_arm"].get(
                            "reprice_aggressive_limits", True
                        )
                    ),
                    "arms_evaluated": int(dossier["trial_accounting"]["h115_arms_evaluated"]),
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
                "unprotected_shares_count": float(dossier.get("unprotected_shares_count", 0)),
                "fast_sell_exits_total": float(dossier.get("fast_sell_exits", 0)),
                "eod_short_flattens_total": float(dossier.get("eod_short_flattens", 0)),
            }
            for leg in ("LONG", "SHORT", "COMBINED", "COMBINED_AUTOREVERSE"):
                ho = dossier["holdout_six_gate"].get(leg)
                if not isinstance(ho, Mapping):
                    continue
                f1, f2 = ho["falsification_1x"], ho["falsification_2x"]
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
            sm_diag = dossier.get("sim_modules_diagnostics") or {}
            for k_name in (
                "ssr_triggered_events_count",
                "ssr_rejected_short_orders",
                "ssr_repriced_short_orders",
                "luld_halt_events_count",
                "borrow_ctb_accruals_count",
                "borrow_total_ctb_fee_usd",
            ):
                val = sm_diag.get(k_name)
                if isinstance(val, (int, float)) and math.isfinite(float(val)):
                    metrics[f"sim_mod_{k_name}"] = float(val)
            mlflow.log_metrics(metrics)
            for tp in tearsheet_paths:
                if tp.is_file():
                    with contextlib.suppress(OSError):
                        mlflow.log_artifact(str(tp), artifact_path="tearsheets")
            return {
                "enabled": True,
                "logged": True,
                "tracking_uri": resolved_tracking_uri,
                "experiment_name": experiment_name,
                "experiment_id": str(exp.experiment_id),
                "run_id": str(run.info.run_id),
            }
    except Exception as exc:  # noqa: BLE001
        return {
            "enabled": True,
            "logged": False,
            "tracking_uri": resolved_tracking_uri,
            "error": f"{type(exc).__name__}: {exc}",
        }


def _meta_map(frame: pl.DataFrame) -> dict[tuple[str, str], tuple[float, float]]:
    out_m: dict[tuple[str, str], tuple[float, float]] = {}
    if frame.is_empty():
        return out_m
    for r in frame.select(
        ["symbol", "trade_date", "mean_20d_vol", "mean_20d_range_pct"]
    ).iter_rows():
        out_m[(str(r[0]).upper(), str(r[1]))] = (
            float(r[2] or 2_000_000.0),
            float(r[3] or 0.03),
        )
    return out_m


def _htb_rates_from_frame(frame: pl.DataFrame) -> dict[str, Decimal]:
    if frame.is_empty() or "regsho_restricted_pit" not in frame.columns:
        return {}
    htb_syms = frame.filter(pl.col("regsho_restricted_pit") == 1)["symbol"].unique().to_list()
    return {str(s).upper(): Decimal("0.15") for s in htb_syms if str(s).strip()}


def _build_short_signals_for_arm(
    *,
    arm: Mapping[str, Any],
    sel_s: pl.DataFrame,
    all_days: Sequence[str],
    split_days: Sequence[str],
    lake_root: Path,
    max_trade_date: str,
    inv_cache: dict[
        float, tuple[dict[str, dict[int, int]], pl.DataFrame, list[str], dict[str, Any]]
    ],
    direct_cache: dict[tuple[str, int], dict[str, Any]],
    tmp_dirs_to_clean: list[Path],
) -> tuple[
    dict[str, dict[int, int]],
    Path,
    list[str],
    tuple[sm.CorporateActionEvent, ...],
    dict[str, Decimal],
    dict[str, Any],
]:
    """Build causal SHORT-leg signals & catalog for DIRECT, INVERSE_ETF, or HYBRID routing."""
    routing = str(arm.get("short_routing", "DIRECT_SHORT_SSR_REPRICE"))
    prof_key = str(arm.get("selectivity_profile", "conformal_q85"))
    hold_s = int(arm.get("hold_sessions", 1))
    inv_rvol = float(arm.get("inverse_rvol_threshold", 1.8))

    if (
        routing in ("INVERSE_ETF_BEAR_ROUTING", "HYBRID_SSR_REPRICE_PLUS_INVERSE_ETF")
        and inv_rvol not in inv_cache
    ):
        inv_cache[inv_rvol] = build_causal_inverse_etf_signals_for_days(
            lake_root,
            days=split_days,
            inverse_rvol_threshold=inv_rvol,
            eod_flatten_minute_et=955,
            max_trade_date=max_trade_date,
        )
    inv_sigs, inv_bars, _, inv_meta = inv_cache.get(inv_rvol, ({}, pl.DataFrame(), [], {}))

    if routing == "INVERSE_ETF_BEAR_ROUTING":
        ckey = (f"INV_{inv_rvol}", 1)
        if ckey not in direct_cache:
            cat_tmp = Path(tempfile.mkdtemp(prefix=f"h115_inv_{inv_rvol}_"))
            tmp_dirs_to_clean.append(cat_tmp)
            if not inv_bars.is_empty():
                populate_nautilus_parquet_catalog(
                    inv_bars, cat_tmp, clear_existing=True, verify_round_trip=False
                )
            bm_avail = [
                s
                for s in REGIME_BENCHMARKS
                if not inv_bars.is_empty() and s in set(inv_bars["symbol"].unique().to_list())
            ]
            corp = load_pit_corporate_actions(
                lake_root, symbols=list(BEAR_INVERSE_HEDGES), as_of_date_iso=max_trade_date
            )
            direct_cache[ckey] = {
                "cat_dir": cat_tmp,
                "bm_syms": bm_avail,
                "sigs": inv_sigs,
                "corp": corp,
                "htb": {},
                "bars": inv_bars,
            }
        cc = direct_cache[ckey]
        return cc["sigs"], cc["cat_dir"], cc["bm_syms"], cc["corp"], cc["htb"], inv_meta

    dkey = (f"{routing}_{prof_key}_{inv_rvol}", hold_s)
    if dkey not in direct_cache:
        ev_s = [
            (str(r[0]).upper(), str(r[1]), "SHORT", bool(r[2]))
            for r in sel_s.select(["symbol", "trade_date", "regsho_restricted_pit"]).iter_rows()
        ]
        meta_s = _meta_map(sel_s)
        win_s = _plan_non_overlapping_windows(ev_s, all_days=all_days, hold_sessions=hold_s)
        bars_s = _load_window_bars(win_s, lake_root=lake_root, max_trade_date=max_trade_date)
        sig_s, sig_meta = _build_h113_signals_from_bars(
            bars_s,
            win_s,
            event_meta_by_key=meta_s,
            long_min_intraday_rvol=2.5,
            enable_reentry_signals=False,
            enable_climax_reverse_signals=False,
        )
        if routing == "HYBRID_SSR_REPRICE_PLUS_INVERSE_ETF" and not inv_bars.is_empty():
            sig_s = merge_signal_maps(sig_s, inv_sigs)
            if not bars_s.is_empty():
                bars_s = (
                    pl.concat([bars_s, inv_bars], how="vertical_relaxed")
                    .unique(subset=["symbol", "t_ns"], keep="last")
                    .sort(["symbol", "t_ns"])
                )
            else:
                bars_s = inv_bars
        cat_tmp = Path(tempfile.mkdtemp(prefix=f"h115_s_{prof_key}_{hold_s}d_"))
        tmp_dirs_to_clean.append(cat_tmp)
        if not bars_s.is_empty():
            populate_nautilus_parquet_catalog(
                bars_s, cat_tmp, clear_existing=True, verify_round_trip=False
            )
        bm_avail = [
            s
            for s in REGIME_BENCHMARKS
            if not bars_s.is_empty() and s in set(bars_s["symbol"].unique().to_list())
        ]
        corp = load_pit_corporate_actions(
            lake_root, symbols=sorted(sig_s.keys()), as_of_date_iso=max_trade_date
        )
        direct_cache[dkey] = {
            "cat_dir": cat_tmp,
            "bm_syms": bm_avail,
            "sigs": sig_s,
            "corp": corp,
            "htb": _htb_rates_from_frame(sel_s),
            "bars": bars_s,
            "meta": {**sig_meta, "inverse_meta": inv_meta},
        }
    cc = direct_cache[dkey]
    return cc["sigs"], cc["cat_dir"], cc["bm_syms"], cc["corp"], cc["htb"], cc["meta"]


def _short_l1_events_from_signals(
    signals_by_symbol: Mapping[str, Mapping[int, int]],
    fallback_events: pl.DataFrame,
) -> pl.DataFrame:
    rows: list[dict[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for sym, smap in sorted(signals_by_symbol.items()):
        for ts_ns, val in sorted(smap.items()):
            if int(val) == 0:
                continue
            td = (
                datetime.fromtimestamp(int(ts_ns) / 1e9, tz=UTC)
                .astimezone(ET_TZ)
                .date()
                .isoformat()
            )
            if (sym, td) not in seen:
                seen.add((sym, td))
                rows.append({"symbol": sym, "trade_date": td})
    if rows:
        return pl.DataFrame(rows)
    return fallback_events


def run_h115_study(
    *,
    prereg_path: Path | None = None,
    lake_root: Path = DEFAULT_LAKE_ROOT,
    bear_catalog_dir: Path = DEFAULT_BEAR_CATALOG_DIR,
    output_path: Path = DEFAULT_DOSSIER_PATH,
    prereg_snapshot_path: Path | None = DEFAULT_PREREG_SNAPSHOT_PATH,
    h111_dossier_path: Path = DEFAULT_H111_DOSSIER_PATH,
    h112_dossier_path: Path = DEFAULT_H112_DOSSIER_PATH,
    h113_dossier_path: Path = DEFAULT_H113_DOSSIER_PATH,
    h114_dossier_path: Path = DEFAULT_H114_DOSSIER_PATH,
    calibration_db_path: Path = DEFAULT_CALIBRATION_DB_PATH,
    ledger_path: Path = DEFAULT_LEDGER_PATH,
    tearsheet_dir: Path = DEFAULT_TEARSHEET_DIR,
    max_events_per_leg: int = 400,
    min_l1_slices_per_leg: int = 36,
    enable_mlflow: bool = True,
    mlflow_uri: str | None = None,
    write_ledger: bool = False,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Execute preregistered H115 decoupled dual-leg pre-wall study."""
    t0 = time.monotonic()
    risk_sha = verify_risk_kernel_sha256()
    prereg, prereg_sha = load_h115_preregistration(prereg_path)

    splits = prereg["temporal_splits"]
    tuning_start = str(splits["tuning_start"])
    tuning_end = str(splits["tuning_end"])
    purge_days = int(splits["purge_gap_trading_days"])
    dml_folds = int(splits.get("dml_crossfit_folds", 5))
    holdout_start = str(splits["holdout_start"])
    holdout_end = str(splits["holdout_end"])
    disc.assert_pre_wall_date(tuning_end)
    disc.assert_pre_wall_date(holdout_end)

    if prereg_snapshot_path is not None and not dry_run:
        _atomic_write_json(prereg_snapshot_path, prereg)

    _log_stage("Stage 1/8: Verifying 2022-2023 Bear ParquetDataCatalog & Disk-Z calibration...")
    bear_cat_meta = ensure_bear_2022_2023_catalog(
        lake_root, catalog_dir=bear_catalog_dir, dry_run=dry_run
    )
    disk_z_cal_audit = (
        {"available": False, "dry_run": True}
        if dry_run
        else _read_disk_z_calibration_audit(calibration_db_path)
    )

    _log_stage("Stage 2/8: Building 9-table sqlglot-verified PIT panels (Tuning & Holdout)...")
    if dry_run:
        tuning_df = attach_dml_confounders(_build_h112_dry_run_panel("2025-05-01", 45, 115))
        holdout_df = attach_dml_confounders(_build_h112_dry_run_panel("2026-06-01", 30, 116))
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
        tuning_df = attach_dml_confounders(raw_tune)
        holdout_df = attach_dml_confounders(raw_ho)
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

    _log_stage("Stage 3/8: Calibrating causal Tuning-only per-symbol trailing & running DML...")
    (
        per_sym_min_trail,
        per_sym_arch,
        causal_trail_summary,
    ) = calibrate_causal_per_symbol_min_trailing(tuning_df)
    dml_long = run_chernozhukov_plr_dml(
        tuning_df, leg="LONG", n_folds=dml_folds, purge_days=purge_days, random_state=115
    )
    dml_short = run_chernozhukov_plr_dml(
        tuning_df, leg="SHORT", n_folds=dml_folds, purge_days=purge_days, random_state=116
    )

    _log_stage("Stage 4/8: Fitting GPU CatBoost + LightGBM + SHAP/shapiq on DML targets...")
    long_model = fit_h113_dml_conformal_model(
        dml_long, purge_days=purge_days, use_gpu=not dry_run, random_state=115
    )
    short_model = fit_h113_dml_conformal_model(
        dml_short, purge_days=purge_days, use_gpu=not dry_run, random_state=116
    )

    cal_eval_l = dml_long["tuning_eligible_with_dml"].filter(
        pl.col("trade_date") >= str(long_model["cal_start_date"])
    )
    cal_eval_s = dml_short["tuning_eligible_with_dml"].filter(
        pl.col("trade_date") >= str(short_model["cal_start_date"])
    )
    ho_eval_l = transform_with_dml_orth_features(
        holdout_df.filter(pl.col("h112_long_eligible")), dml_long
    )
    ho_eval_s = transform_with_dml_orth_features(
        holdout_df.filter(pl.col("h112_short_eligible")), dml_short
    )

    _log_stage("Stage 5/8: Evaluating 6 LONG + 6 SHORT decoupled arms on Tuning Calibration...")
    long_arms: list[dict[str, Any]] = list(prereg["long_candidate_arms"])
    short_arms: list[dict[str, Any]] = list(prereg["short_candidate_arms"])
    all_arms_count = len(long_arms) + len(short_arms)
    cost_1x = Decimal("4.0")
    cost_tca = eng.TCA_CALIBRATED_COST_BPS_1X
    cost_2x = Decimal("8.0")

    all_bar_days: list[str] = []
    if not dry_run:
        bars_root = lake_root / "alpaca-sip" / "raw" / "bars-1min"
        all_bar_days = sorted(
            p.name
            for p in bars_root.iterdir()
            if p.is_dir() and len(p.name) == 10 and p.name <= holdout_end
        )
    tune_days = [d for d in all_bar_days if tuning_start <= d <= tuning_end]
    ho_days = [d for d in all_bar_days if holdout_start <= d <= holdout_end]

    tmp_dirs_to_clean: list[Path] = []
    long_arm_summaries: list[dict[str, Any]] = []
    short_arm_summaries: list[dict[str, Any]] = []
    tuning_long_arrays: list[np.ndarray] = []
    tuning_short_arrays: list[np.ndarray] = []
    tuning_comb_arrays: list[np.ndarray] = []

    best_long_arm = long_arms[0]
    best_long_obj = -1e9
    best_short_arm = short_arms[0]
    best_short_obj = -1e9

    long_tune_cache: dict[tuple[str, int, float], dict[str, Any]] = {}
    short_inv_tune_cache: dict[
        float, tuple[dict[str, dict[int, int]], pl.DataFrame, list[str], dict[str, Any]]
    ] = {}
    short_tune_cache: dict[tuple[str, int], dict[str, Any]] = {}

    try:
        # 5A. Independent LONG Tuning Selection
        for arm in long_arms:
            arm_id = str(arm["arm_id"])
            prof_key = str(arm["selectivity_profile"])
            conf_lvl = float(arm["mapie_confidence_level"])
            max_q = float(arm["max_select_quantile"])
            hold_s = int(arm["hold_sessions"])
            long_rvol = float(arm.get("long_min_intraday_rvol", 2.5))
            fast_sell = bool(arm.get("enable_non_noise_fast_sell", False))

            sel_l, gate_l = apply_h112_conformal_gate(
                long_model,
                cal_eval_l,
                confidence_level=conf_lvl,
                max_select_quantile=max_q,
                min_edge_bps=16.0,
                min_events_floor=18 if dry_run else 50,
                max_events_cap=28 if dry_run else max_events_per_leg,
            )

            if dry_run:
                r_l = (
                    (sel_l["fwd3_oc_bps"].to_numpy().astype(float) - 16.0) / 1e4
                    if sel_l.height
                    else np.asarray([], float)
                )
                fs_cnt = 0
                unprot = 0
                pf_val = None
                payoff_val = None
            else:
                ckey = (prof_key, hold_s, long_rvol)
                if ckey not in long_tune_cache:
                    ev_l = [
                        (str(r[0]).upper(), str(r[1]), "LONG", bool(r[2]))
                        for r in sel_l.select(
                            ["symbol", "trade_date", "regsho_restricted_pit"]
                        ).iter_rows()
                    ]
                    win_l = _plan_non_overlapping_windows(
                        ev_l, all_days=tune_days, hold_sessions=hold_s
                    )
                    bars_l = _load_window_bars(
                        win_l, lake_root=lake_root, max_trade_date=tuning_end
                    )
                    sig_l, _ = _build_h113_signals_from_bars(
                        bars_l,
                        win_l,
                        event_meta_by_key=_meta_map(sel_l),
                        long_min_intraday_rvol=long_rvol,
                        enable_reentry_signals=False,
                        enable_climax_reverse_signals=False,
                    )
                    cat_l = Path(tempfile.mkdtemp(prefix=f"h115_tune_l_{arm_id}_"))
                    tmp_dirs_to_clean.append(cat_l)
                    if not bars_l.is_empty():
                        populate_nautilus_parquet_catalog(
                            bars_l, cat_l, clear_existing=True, verify_round_trip=False
                        )
                    bm_l = [
                        s
                        for s in REGIME_BENCHMARKS
                        if not bars_l.is_empty() and s in set(bars_l["symbol"].unique().to_list())
                    ]
                    corp_l = load_pit_corporate_actions(
                        lake_root, symbols=sorted(sig_l.keys()), as_of_date_iso=tuning_end
                    )
                    long_tune_cache[ckey] = {
                        "cat_dir": cat_l,
                        "bm_syms": bm_l,
                        "sig_l": sig_l,
                        "corp": corp_l,
                    }
                cc = long_tune_cache[ckey]
                rep_l = run_h115_backtest_node(
                    cc["cat_dir"],
                    symbols=sorted(cc["sig_l"].keys()),
                    benchmark_symbols=cc["bm_syms"],
                    signals_by_symbol=cc["sig_l"],
                    arm=arm,
                    cost_bps_per_side=cost_2x,
                    auto_reverse=False,
                    auto_reentry=False,
                    min_reentry_lock_tier=0,
                    enable_non_noise_fast_sell=fast_sell,
                    eod_flatten_shorts=False,
                    reprice_aggressive_limits=True,
                    per_symbol_min_trailing_pct=per_sym_min_trail,
                    per_symbol_archetype=per_sym_arch,
                    corporate_actions=cc["corp"],
                    as_of_date_iso=tuning_end,
                )
                r_l = np.asarray(rep_l.get("trade_returns") or (), dtype=float)
                fs_cnt = int(rep_l.get("fast_sell_exits_total", 0))
                unprot = int(rep_l.get("unprotected_shares_count", 0))
                pf_val = rep_l.get("profit_factor")
                payoff_val = rep_l.get("payoff_ratio")

            tuning_long_arrays.append(r_l)
            mean_l = round(float(np.mean(r_l)) * 1e4, 3) if r_l.size else -999.0
            sample_pen = -25.0 if (not dry_run and r_l.size < 60) else 0.0
            obj_l = mean_l + sample_pen
            long_arm_summaries.append(
                {
                    "arm_id": arm_id,
                    "selectivity_profile": prof_key,
                    "hold_sessions": hold_s,
                    "long_min_intraday_rvol": long_rvol,
                    "r_lock_preset": arm["r_lock_preset"],
                    "enable_non_noise_fast_sell": fast_sell,
                    "tuning_2x_n": int(r_l.size),
                    "tuning_2x_mean_bps": mean_l,
                    "profit_factor": pf_val,
                    "payoff_ratio": payoff_val,
                    "fast_sell_exits_total": fs_cnt,
                    "unprotected_shares_count": unprot,
                    "tuning_objective": round(obj_l, 4),
                    "conformal_gate": gate_l,
                }
            )
            _log_stage(
                f"  Tuning LONG {arm_id} ({prof_key}, rvol={long_rvol}, hold={hold_s}, "
                f"fs={fast_sell}): n={r_l.size}, 2x={mean_l:+.2f}bps, obj={obj_l:+.2f}"
            )
            if obj_l > best_long_obj:
                best_long_obj = obj_l
                best_long_arm = arm

        # 5B. Independent SHORT Tuning Selection
        for arm in short_arms:
            arm_id = str(arm["arm_id"])
            routing = str(arm["short_routing"])
            prof_key = str(arm["selectivity_profile"])
            conf_lvl = float(arm["mapie_confidence_level"])
            max_q = float(arm["max_select_quantile"])
            hold_s = int(arm["hold_sessions"])
            eod_g = bool(arm.get("eod_flatten_shorts", True))
            fast_sell = bool(arm.get("enable_non_noise_fast_sell", False))

            sel_s, gate_s = apply_h112_conformal_gate(
                short_model,
                cal_eval_s,
                confidence_level=conf_lvl,
                max_select_quantile=max_q,
                min_edge_bps=16.0,
                min_events_floor=18 if dry_run else 50,
                max_events_cap=28 if dry_run else max_events_per_leg,
            )

            if dry_run:
                r_s = (
                    (-sel_s["fwd3_oc_bps"].to_numpy().astype(float) - 16.0) / 1e4
                    if sel_s.height
                    else np.asarray([], float)
                )
                ssr_rej = ssr_rep = eod_flat = unprot = 0
                ctb_usd = 0.0
                pf_val = payoff_val = None
            else:
                sig_s, cat_s, bm_s, corp_s, htb_s, _ = _build_short_signals_for_arm(
                    arm=arm,
                    sel_s=sel_s,
                    all_days=tune_days,
                    split_days=tune_days,
                    lake_root=lake_root,
                    max_trade_date=tuning_end,
                    inv_cache=short_inv_tune_cache,
                    direct_cache=short_tune_cache,
                    tmp_dirs_to_clean=tmp_dirs_to_clean,
                )
                rep_s = run_h115_backtest_node(
                    cat_s,
                    symbols=sorted(sig_s.keys()),
                    benchmark_symbols=bm_s,
                    signals_by_symbol=sig_s,
                    arm=arm,
                    cost_bps_per_side=cost_2x,
                    auto_reverse=False,
                    auto_reentry=False,
                    min_reentry_lock_tier=0,
                    enable_non_noise_fast_sell=fast_sell,
                    eod_flatten_shorts=eod_g,
                    reprice_aggressive_limits=True,
                    per_symbol_min_trailing_pct=per_sym_min_trail,
                    per_symbol_archetype=per_sym_arch,
                    corporate_actions=corp_s,
                    htb_ctb_rate_by_symbol=htb_s,
                    as_of_date_iso=tuning_end,
                )
                r_s = np.asarray(rep_s.get("trade_returns") or (), dtype=float)
                sm_d = rep_s.get("sim_modules_diagnostics") or {}
                ssr_rej = int(sm_d.get("ssr_rejected_short_orders", 0))
                ssr_rep = int(sm_d.get("ssr_repriced_short_orders", 0))
                ctb_usd = float(sm_d.get("borrow_total_ctb_fee_usd", 0.0))
                eod_flat = int(rep_s.get("eod_short_flattens_total", 0))
                unprot = int(rep_s.get("unprotected_shares_count", 0))
                pf_val = rep_s.get("profit_factor")
                payoff_val = rep_s.get("payoff_ratio")

            tuning_short_arrays.append(r_s)
            mean_s = round(float(np.mean(r_s)) * 1e4, 3) if r_s.size else -999.0
            sample_pen = -25.0 if (not dry_run and r_s.size < res.MIN_CPCV_SAMPLES) else 0.0
            obj_s = mean_s + sample_pen
            short_arm_summaries.append(
                {
                    "arm_id": arm_id,
                    "short_routing": routing,
                    "selectivity_profile": prof_key,
                    "hold_sessions": hold_s,
                    "eod_flatten_shorts": eod_g,
                    "reprice_aggressive_limits": True,
                    "enable_non_noise_fast_sell": fast_sell,
                    "tuning_2x_n": int(r_s.size),
                    "tuning_2x_mean_bps": mean_s,
                    "profit_factor": pf_val,
                    "payoff_ratio": payoff_val,
                    "ssr_rejected_short_orders": ssr_rej,
                    "ssr_repriced_short_orders": ssr_rep,
                    "borrow_total_ctb_fee_usd": ctb_usd,
                    "eod_short_flattens_total": eod_flat,
                    "unprotected_shares_count": unprot,
                    "tuning_objective": round(obj_s, 4),
                    "conformal_gate": gate_s,
                }
            )
            _log_stage(
                f"  Tuning SHORT {arm_id} ({routing}, eod={eod_g}): "
                f"n={r_s.size}, 2x={mean_s:+.2f}bps, ssr_rej={ssr_rej}, ssr_rep={ssr_rep}, "
                f"ctb=${ctb_usd:.2f}, obj={obj_s:+.2f}"
            )
            if obj_s > best_short_obj:
                best_short_obj = obj_s
                best_short_arm = arm

        for rl, rs in zip(tuning_long_arrays, tuning_short_arrays, strict=False):
            tuning_comb_arrays.append(
                np.concatenate([rl, rs]) if (rl.size or rs.size) else np.asarray([], float)
            )
    finally:
        for d in tmp_dirs_to_clean:
            shutil.rmtree(d, ignore_errors=True)

    _log_stage(
        f"Stage 6/8: Single-pass Untouched Holdout ({holdout_start}..{holdout_end}) on decoupled "
        f"LONG={best_long_arm['arm_id']} + SHORT={best_short_arm['arm_id']}..."
    )
    ho_sel_l, ho_gate_l = apply_h112_conformal_gate(
        long_model,
        ho_eval_l,
        confidence_level=float(best_long_arm["mapie_confidence_level"]),
        max_select_quantile=float(best_long_arm["max_select_quantile"]),
        min_edge_bps=16.0,
        min_events_floor=18 if dry_run else 50,
        max_events_cap=28 if dry_run else max_events_per_leg,
    )
    ho_sel_s, ho_gate_s = apply_h112_conformal_gate(
        short_model,
        ho_eval_s,
        confidence_level=float(best_short_arm["mapie_confidence_level"]),
        max_select_quantile=float(best_short_arm["max_select_quantile"]),
        min_edge_bps=16.0,
        min_events_floor=18 if dry_run else 50,
        max_events_cap=28 if dry_run else max_events_per_leg,
    )

    ts_long = tearsheet_dir / "nautilus_prewall_h115_holdout_long_tearsheet.html"
    ts_short = tearsheet_dir / "nautilus_prewall_h115_holdout_short_tearsheet.html"
    ts_ar = tearsheet_dir / "nautilus_prewall_h115_holdout_autoreverse_tearsheet.html"
    ts_bear = tearsheet_dir / "nautilus_prewall_h115_bear_2022_2023_tearsheet.html"

    ho_rets: dict[str, dict[str, np.ndarray]] = {
        "LONG": {},
        "SHORT": {},
        "COMBINED": {},
        "COMBINED_AUTOREVERSE": {},
    }
    ho_node_stats: dict[str, Any] = {}
    tearsheet_receipts: list[dict[str, Any]] = []
    full_phil_stats: dict[str, Any] = {}
    ho_corp_count = 0

    if dry_run:
        col_h = "fwd3_oc_bps"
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
            "reentry_loser_blocks_total": 0,
            "fast_sell_exits_total": 0,
            "eod_short_flattens_total": 0,
            "unprotected_shares_count": 0,
            "round_trip_trades_count": int(ho_rets["COMBINED_AUTOREVERSE"]["1x"].size),
            "sim_modules_diagnostics": _extract_sim_modules_diagnostics(()),
            "dry_run": True,
        }
    else:
        hold_l = int(best_long_arm["hold_sessions"])
        long_rvol = float(best_long_arm.get("long_min_intraday_rvol", 2.5))
        arm_fast_sell_l = bool(best_long_arm.get("enable_non_noise_fast_sell", False))

        hold_s = int(best_short_arm["hold_sessions"])
        short_routing = str(best_short_arm["short_routing"])
        eod_g_s = bool(best_short_arm.get("eod_flatten_shorts", True))
        arm_fast_sell_s = bool(best_short_arm.get("enable_non_noise_fast_sell", False))
        inv_rvol_s = float(best_short_arm.get("inverse_rvol_threshold", 1.8))

        ev_ho_l = [
            (str(r[0]).upper(), str(r[1]), "LONG", bool(r[2]))
            for r in ho_sel_l.select(["symbol", "trade_date", "regsho_restricted_pit"]).iter_rows()
        ]
        win_ho_l = _plan_non_overlapping_windows(
            ev_ho_l, all_days=all_bar_days, hold_sessions=hold_l
        )
        bars_ho_l = _load_window_bars(win_ho_l, lake_root=lake_root, max_trade_date=holdout_end)
        sig_ho_l, meta_sig_l = _build_h113_signals_from_bars(
            bars_ho_l,
            win_ho_l,
            event_meta_by_key=_meta_map(ho_sel_l),
            long_min_intraday_rvol=long_rvol,
            enable_reentry_signals=False,
            enable_climax_reverse_signals=False,
        )

        # Build Holdout SHORT signals according to best_short_arm routing
        ho_inv_sigs, ho_inv_bars, _, ho_inv_meta = (
            build_causal_inverse_etf_signals_for_days(
                lake_root,
                days=ho_days,
                inverse_rvol_threshold=inv_rvol_s,
                eod_flatten_minute_et=955,
                max_trade_date=holdout_end,
            )
            if short_routing in ("INVERSE_ETF_BEAR_ROUTING", "HYBRID_SSR_REPRICE_PLUS_INVERSE_ETF")
            else ({}, pl.DataFrame(), [], {})
        )
        ev_ho_s = [
            (str(r[0]).upper(), str(r[1]), "SHORT", bool(r[2]))
            for r in ho_sel_s.select(["symbol", "trade_date", "regsho_restricted_pit"]).iter_rows()
        ]
        if short_routing == "INVERSE_ETF_BEAR_ROUTING":
            sig_ho_s = ho_inv_sigs
            bars_ho_s = ho_inv_bars
            meta_sig_s = {"windows_count": ho_inv_meta.get("active_days", 0), **ho_inv_meta}
        else:
            win_ho_s = _plan_non_overlapping_windows(
                ev_ho_s, all_days=all_bar_days, hold_sessions=hold_s
            )
            bars_ho_s = _load_window_bars(win_ho_s, lake_root=lake_root, max_trade_date=holdout_end)
            sig_ho_s, meta_sig_s = _build_h113_signals_from_bars(
                bars_ho_s,
                win_ho_s,
                event_meta_by_key=_meta_map(ho_sel_s),
                long_min_intraday_rvol=2.5,
                enable_reentry_signals=False,
                enable_climax_reverse_signals=False,
            )
            if (
                short_routing == "HYBRID_SSR_REPRICE_PLUS_INVERSE_ETF"
                and not ho_inv_bars.is_empty()
            ):
                sig_ho_s = merge_signal_maps(sig_ho_s, ho_inv_sigs)
                bars_ho_s = (
                    pl.concat([bars_ho_s, ho_inv_bars], how="vertical_relaxed")
                    .unique(subset=["symbol", "t_ns"], keep="last")
                    .sort(["symbol", "t_ns"])
                    if not bars_ho_s.is_empty()
                    else ho_inv_bars
                )

        # Combined + Auto-Reverse Holdout dataset
        bars_parts = [b for b in (bars_ho_l, bars_ho_s) if not b.is_empty()]
        ho_bars_all = (
            pl.concat(bars_parts, how="vertical_relaxed")
            .unique(subset=["symbol", "t_ns"], keep="last")
            .sort(["symbol", "t_ns"])
            if bars_parts
            else pl.DataFrame()
        )
        spy_bench_ho = _compute_spy_benchmark_returns(ho_bars_all)
        bm_syms_ho = [
            s
            for s in REGIME_BENCHMARKS
            if not ho_bars_all.is_empty() and s in set(ho_bars_all["symbol"].unique().to_list())
        ]
        win_ho_ar = _plan_non_overlapping_windows(
            [*ev_ho_l, *(ev_ho_s if short_routing != "INVERSE_ETF_BEAR_ROUTING" else [])],
            all_days=all_bar_days,
            hold_sessions=max(hold_l, hold_s),
        )
        sig_ho_ar, meta_sig_ar = _build_h113_signals_from_bars(
            ho_bars_all,
            win_ho_ar,
            event_meta_by_key={**_meta_map(ho_sel_l), **_meta_map(ho_sel_s)},
            long_min_intraday_rvol=long_rvol,
            climax_natr_vwap_mult=2.5,
            climax_min_rvol=3.0,
            enable_reentry_signals=True,
            enable_climax_reverse_signals=True,
        )
        if short_routing in ("INVERSE_ETF_BEAR_ROUTING", "HYBRID_SSR_REPRICE_PLUS_INVERSE_ETF"):
            sig_ho_ar = merge_signal_maps(sig_ho_ar, ho_inv_sigs)

        ho_syms = sorted(set(sig_ho_l) | set(sig_ho_s) | set(sig_ho_ar))
        ho_corp_actions = load_pit_corporate_actions(
            lake_root, symbols=ho_syms, as_of_date_iso=holdout_end
        )
        ho_corp_count = len(ho_corp_actions)
        ho_htb_rates = (
            _htb_rates_from_frame(ho_sel_s) if short_routing != "INVERSE_ETF_BEAR_ROUTING" else {}
        )

        ho_cat_tmp = Path(tempfile.mkdtemp(prefix="h115_ho_shared_cat_"))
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
                    "reentry_loser_blocks_total": int(rep.get("reentry_loser_blocks_total", 0)),
                    "fast_sell_exits_total": int(rep.get("fast_sell_exits_total", 0)),
                    "eod_short_flattens_total": int(rep.get("eod_short_flattens_total", 0)),
                    "unprotected_shares_count": int(rep.get("unprotected_shares_count", 0)),
                    "calibrated_min_trailing_symbols_applied": int(
                        rep.get("calibrated_min_trailing_symbols_applied", 0)
                    ),
                    "venue_fidelity": rep.get("venue_fidelity"),
                    "sim_modules_diagnostics": rep.get("sim_modules_diagnostics"),
                }

            for leg, sig_m, w_meta, ts_out, arm_use, fs_use, eod_use in (
                ("LONG", sig_ho_l, meta_sig_l, ts_long, best_long_arm, arm_fast_sell_l, False),
                ("SHORT", sig_ho_s, meta_sig_s, ts_short, best_short_arm, arm_fast_sell_s, eod_g_s),
            ):
                _log_stage(
                    f"  Running Holdout {leg} BacktestNode ({arm_use['arm_id']}, 1x/TCA/2x)..."
                )
                for cname, cbps in (("1x", cost_1x), ("tca", cost_tca), ("2x", cost_2x)):
                    rep = run_h115_backtest_node(
                        ho_cat_tmp,
                        symbols=sorted(sig_m.keys()),
                        benchmark_symbols=bm_syms_ho,
                        signals_by_symbol=sig_m,
                        arm=arm_use,
                        cost_bps_per_side=cbps,
                        auto_reverse=False,
                        auto_reentry=False,
                        min_reentry_lock_tier=0,
                        reentry_cooldown_secs=60,
                        enable_non_noise_fast_sell=fs_use,
                        eod_flatten_shorts=eod_use,
                        reprice_aggressive_limits=True,
                        per_symbol_min_trailing_pct=per_sym_min_trail,
                        per_symbol_archetype=per_sym_arch,
                        corporate_actions=ho_corp_actions,
                        htb_ctb_rate_by_symbol=ho_htb_rates if leg == "SHORT" else {},
                        as_of_date_iso=holdout_end,
                        tearsheet_path=ts_out if cname == "1x" else None,
                        tearsheet_title=(
                            f"Tier-0 SOTA H115 Holdout {leg} ({arm_use['arm_id']}, "
                            "Wave-3 Decoupled SSR Reprice + Inverse ETF + EOD Guard)"
                        ),
                        benchmark_returns=spy_bench_ho if cname == "1x" else None,
                    )
                    ho_rets[leg][cname] = np.asarray(rep.get("trade_returns") or (), dtype=float)
                    if cname == "1x":
                        ho_node_stats[leg] = _extract_stats(rep, w_meta)
                        _record_ts(leg, ts_out)

            _log_stage(
                "  Running Holdout Wave-3 Paired Auto-Reverse + Re-Entry + "
                "SSR Reprice + EOD Guard..."
            )
            for cname, cbps in (("1x", cost_1x), ("tca", cost_tca), ("2x", cost_2x)):
                rep_ar = run_h115_backtest_node(
                    ho_cat_tmp,
                    symbols=sorted(sig_ho_ar.keys()),
                    benchmark_symbols=bm_syms_ho,
                    signals_by_symbol=sig_ho_ar,
                    arm=best_long_arm,
                    cost_bps_per_side=cbps,
                    auto_reverse=True,
                    auto_reentry=True,
                    min_reentry_lock_tier=2,
                    reentry_cooldown_secs=60,
                    enable_non_noise_fast_sell=arm_fast_sell_l,
                    eod_flatten_shorts=eod_g_s,
                    reprice_aggressive_limits=True,
                    per_symbol_min_trailing_pct=per_sym_min_trail,
                    per_symbol_archetype=per_sym_arch,
                    corporate_actions=ho_corp_actions,
                    htb_ctb_rate_by_symbol=ho_htb_rates,
                    as_of_date_iso=holdout_end,
                    tearsheet_path=ts_ar if cname == "1x" else None,
                    tearsheet_title=(
                        f"Tier-0 SOTA H115 Holdout Auto-Reverse ({best_long_arm['arm_id']} + "
                        f"{best_short_arm['arm_id']})"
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

        _log_stage(
            "Stage 7/8: Running Signal-Conditioned published-orb L1 Gate 1 & Bear Stress Block..."
        )
        short_l1_ev = (
            _short_l1_events_from_signals(sig_ho_s, ho_sel_s)
            if short_routing == "INVERSE_ETF_BEAR_ROUTING"
            else ho_sel_s
        )
        l1_primary, l1_prob = _evaluate_h112_l1_gate(
            lake_root,
            long_events=ho_sel_l,
            short_events=short_l1_ev,
            start_date=holdout_start,
            end_date=holdout_end,
            min_slices_per_leg=min_l1_slices_per_leg,
            max_spread_bps=DEFAULT_L1_MAX_SPREAD_BPS,
            long_signals_by_symbol=sig_ho_l,
            short_signals_by_symbol=sig_ho_s,
        )
        bear_stress = _run_h115_bear_stress_block(
            bear_catalog_dir,
            arm=best_long_arm,
            per_symbol_min_trailing_pct=per_sym_min_trail,
            per_symbol_archetype=per_sym_arch,
            eod_flatten_shorts=eod_g_s,
            tearsheet_path=ts_bear,
            dry_run=False,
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

    _log_stage("Stage 8/8: Running canonical 6-gate falsification (ZERO relaxation) & logging...")
    prior_floor = int(prereg["trial_accounting"]["prior_ledger_cumulative_k_base"])
    prior_k = prior_floor if dry_run else read_prior_ledger_cumulative_k(ledger_path, prior_floor)
    n_trials_total = prior_k + all_arms_count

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

    total_unprotected = (
        int((ho_node_stats.get("LONG") or {}).get("unprotected_shares_count", 0))
        + int((ho_node_stats.get("SHORT") or {}).get("unprotected_shares_count", 0))
        + int(full_phil_stats.get("unprotected_shares_count", 0))
        + int(bear_stress.get("unprotected_shares_count", 0))
    )
    cross_leg_promoted = bool(
        long_6g["promoted"] and short_6g["promoted"] and total_unprotected == 0
    )
    verdict = {
        "cross_leg_promoted": cross_leg_promoted,
        "overall_verdict": "PROMOTE" if cross_leg_promoted else "DISCARD",
        "long_verdict": long_6g["verdict"],
        "short_verdict": short_6g["verdict"],
        "combined_verdict": comb_6g["verdict"],
        "combined_autoreverse_verdict": ar_6g["verdict"],
        "rule": prereg["six_gate_promotion_contract"]["promote_rule"],
    }

    def _diff(a: Any, b: Any) -> float | None:
        if isinstance(a, (int, float)) and isinstance(b, (int, float)):
            return round(float(a) - float(b), 4)
        return None

    c1_bps = comb_6g["falsification_1x"].get("mean_bps")
    c2_bps = comb_6g["falsification_2x"].get("mean_bps")
    ar1_bps = ar_6g["falsification_1x"].get("mean_bps")
    ar2_bps = ar_6g["falsification_2x"].get("mean_bps")
    indep_n = int(comb_6g["falsification_1x"].get("n_trades") or 0)
    ar_n = int(ar_6g["falsification_1x"].get("n_trades") or 0)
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
        "reentry_loser_blocks": int(full_phil_stats.get("reentry_loser_blocks_total", 0)),
        "fast_sell_exits": int(full_phil_stats.get("fast_sell_exits_total", 0)),
        "eod_short_flattens": int(full_phil_stats.get("eod_short_flattens_total", 0)),
        "unprotected_shares_count": int(full_phil_stats.get("unprotected_shares_count", 0)),
        "auto_reverse_delta": auto_reverse_delta,
        "six_gate": ar_6g,
    }

    trial_accounting: dict[str, Any] = {
        "prereg_k_prev": prior_floor,
        "prereg_k_new": prior_floor + all_arms_count,
        "prior_cumulative_trials_base": prior_k,
        "h115_arms_evaluated": all_arms_count,
        "cumulative_trials_total": n_trials_total,
        "hlz_t_hurdle": round(float(res.hlz_t_hurdle(n_trials_total)), 4),
        "ledger_appended": False,
    }

    holdout_six_gate = {
        "LONG": long_6g,
        "SHORT": short_6g,
        "COMBINED": comb_6g,
        "COMBINED_AUTOREVERSE": ar_6g,
    }
    comp_5way = _build_h111_to_h115_comparison(
        h111_dossier_path,
        h112_dossier_path,
        h113_dossier_path,
        h114_dossier_path,
        holdout_six_gate,
        ho_node_stats,
        bear_stress,
    )

    dossier: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "hypothesis_id": prereg["hypothesis_id"],
        "prewall_cutoff_iso": PREWALL_CUTOFF_ISO,
        "paper_only": True,
        "live_execution_enabled": False,
        "dry_run": dry_run,
        "risk_kernel_sha256": risk_sha,
        "preregistration": {
            "source": (
                str(prereg_path) if prereg_path is not None else "LOCKED_H115_PREREGISTRATION"
            ),
            "snapshot_path": str(prereg_snapshot_path)
            if (prereg_snapshot_path is not None and not dry_run)
            else None,
            "prereg_sha256": prereg_sha,
            "wave3_mechanisms_tested": prereg.get("wave3_mechanisms_tested"),
        },
        "trial_accounting": trial_accounting,
        "pit_panel": {
            "tuning": tuning_panel_meta,
            "holdout": holdout_panel_meta,
            "holdout_pit_corporate_actions_loaded": ho_corp_count,
        },
        "causal_per_symbol_min_trailing": causal_trail_summary,
        "disk_z_calibration_audit": disk_z_cal_audit,
        "bear_2022_2023_catalog": bear_cat_meta,
        "bear_2022_2023_stress_block": bear_stress,
        "ml_conformal_models": {
            "LONG": {
                "selected_features": long_model["selected_features"],
                "cal_pearson_ic": long_model["cal_pearson_ic"],
                "holdout_gate": ho_gate_l,
            },
            "SHORT": {
                "selected_features": short_model["selected_features"],
                "cal_pearson_ic": short_model["cal_pearson_ic"],
                "holdout_gate": ho_gate_s,
            },
        },
        "tuning": {
            "decoupled": True,
            "selected_long_arm_id": best_long_arm["arm_id"],
            "selected_long_arm": best_long_arm,
            "best_long_tuning_objective": round(best_long_obj, 4),
            "selected_short_arm_id": best_short_arm["arm_id"],
            "selected_short_arm": best_short_arm,
            "best_short_tuning_objective": round(best_short_obj, 4),
            "long_arms_summary": long_arm_summaries,
            "short_arms_summary": short_arm_summaries,
        },
        "l1_queue_markout": l1_primary,
        "l1_prob_queue_sensitivity": l1_prob,
        "holdout_nautilus_stats": ho_node_stats,
        "full_philosophy_autoreverse": full_philosophy_autoreverse,
        "auto_reverse_delta": auto_reverse_delta,
        "auto_reverses": int(full_phil_stats.get("auto_reverses_total", 0)),
        "auto_reentries": int(full_phil_stats.get("auto_reentries_total", 0)),
        "reentry_loser_blocks": int(full_phil_stats.get("reentry_loser_blocks_total", 0)),
        "fast_sell_exits": (
            int(indep_l_ns.get("fast_sell_exits_total", 0))
            + int(indep_s_ns.get("fast_sell_exits_total", 0))
        ),
        "eod_short_flattens": (
            int(indep_s_ns.get("eod_short_flattens_total", 0))
            + int(full_phil_stats.get("eod_short_flattens_total", 0))
        ),
        "unprotected_shares_count": total_unprotected,
        "sim_modules_diagnostics": (
            indep_s_ns.get("sim_modules_diagnostics")
            or full_phil_stats.get("sim_modules_diagnostics")
        ),
        "holdout_six_gate": holdout_six_gate,
        "h111_to_h115_comparison": comp_5way,
        "tearsheets": tearsheet_receipts,
        "verdict": verdict,
        "mlflow": {"enabled": False, "logged": False, "run_id": None},
        "elapsed_secs": round(time.monotonic() - t0, 2),
    }

    if enable_mlflow and not dry_run:
        dossier["mlflow"] = _log_h115_to_mlflow(
            dossier,
            tracking_uri=mlflow_uri,
            experiment_name=DEFAULT_MLFLOW_EXPERIMENT,
            tearsheet_paths=[ts_long, ts_short, ts_ar, ts_bear],
        )

    if write_ledger and not dry_run:
        raw_run_id = dossier["mlflow"].get("run_id")
        ledger_res = _append_trial_ledger(
            ledger_path,
            study_id=str(prereg["trial_accounting"]["ledger_study_id"]),
            hypothesis_id=str(prereg["hypothesis_id"]),
            prereg_path=prereg_snapshot_path or DEFAULT_PREREG_SNAPSHOT_PATH,
            prereg_sha256=prereg_sha,
            arms_evaluated=all_arms_count,
            prior_k=prior_k,
            selected_arm_id=f"{best_long_arm['arm_id']}+{best_short_arm['arm_id']}",
            verdict=verdict,
            mlflow_run_id=raw_run_id if isinstance(raw_run_id, str) else None,
        )
        trial_accounting["ledger_appended"] = bool(ledger_res["appended"])
        trial_accounting["ledger_path"] = str(ledger_path)

    _atomic_write_json(output_path, dossier)
    _log_stage(
        f"COMPLETE in {dossier['elapsed_secs']}s -> {output_path} "
        f"(verdict={verdict['overall_verdict']}, unprotected={total_unprotected})"
    )
    return dossier


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=(
            "H115 Pre-Wall (<= 2026-10-15) Decoupled Dual-Leg SSR Uptick + "
            "Inverse-ETF + EOD Short Guard Study"
        )
    )
    p.add_argument("--prereg-path", type=Path, default=None)
    p.add_argument("--lake-root", type=Path, default=DEFAULT_LAKE_ROOT)
    p.add_argument("--bear-catalog-dir", type=Path, default=DEFAULT_BEAR_CATALOG_DIR)
    p.add_argument("--output-path", type=Path, default=DEFAULT_DOSSIER_PATH)
    p.add_argument("--prereg-snapshot-path", type=Path, default=DEFAULT_PREREG_SNAPSHOT_PATH)
    p.add_argument("--h111-dossier-path", type=Path, default=DEFAULT_H111_DOSSIER_PATH)
    p.add_argument("--h112-dossier-path", type=Path, default=DEFAULT_H112_DOSSIER_PATH)
    p.add_argument("--h113-dossier-path", type=Path, default=DEFAULT_H113_DOSSIER_PATH)
    p.add_argument("--h114-dossier-path", type=Path, default=DEFAULT_H114_DOSSIER_PATH)
    p.add_argument("--calibration-db-path", type=Path, default=DEFAULT_CALIBRATION_DB_PATH)
    p.add_argument("--ledger-path", type=Path, default=DEFAULT_LEDGER_PATH)
    p.add_argument("--tearsheet-dir", type=Path, default=DEFAULT_TEARSHEET_DIR)
    p.add_argument("--max-events-per-leg", type=int, default=400)
    p.add_argument("--min-l1-slices-per-leg", type=int, default=36)
    p.add_argument("--mlflow", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--mlflow-uri", type=str, default=resolve_mlflow_tracking_uri())
    p.add_argument("--write-ledger", action="store_true", default=False)
    p.add_argument("--dry-run", action="store_true", default=False)
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    dossier = run_h115_study(
        prereg_path=args.prereg_path,
        lake_root=args.lake_root,
        bear_catalog_dir=args.bear_catalog_dir,
        output_path=args.output_path,
        prereg_snapshot_path=args.prereg_snapshot_path,
        h111_dossier_path=args.h111_dossier_path,
        h112_dossier_path=args.h112_dossier_path,
        h113_dossier_path=args.h113_dossier_path,
        h114_dossier_path=args.h114_dossier_path,
        calibration_db_path=args.calibration_db_path,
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
                "selected_long_arm_id": dossier["tuning"]["selected_long_arm_id"],
                "selected_short_arm_id": dossier["tuning"]["selected_short_arm_id"],
                "trial_accounting": dossier["trial_accounting"],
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
                        "min_trl": dossier["holdout_six_gate"][leg]["falsification_1x"]["min_trl"],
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
