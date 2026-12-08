#!/usr/bin/env python3
"""Pre-Wall (<= 2026-10-15) H114 Wave-2 SimulationModules + Calibrated Fast-Sell Auto-Reverse Study.

Preregistered and cryptographically locked (`MAX_H114_ARMS = 6`, `K: 1,764 -> 1,770`,
`HLZ t = 4.8079`), evaluating the full Wave-2 native NautilusTrader v2 stack:
1. PR #73 native US-equities `SimulationModules` (`src/tier0_sota/sim_modules.py`):
   - `PitCorporateActionsModule` (PIT split/reverse-split continuity loaded from pre-wall lake
     `universe/{year}/daily_{raw,split}.csv.gz` strictly `<= as_of_date <= 2026-10-15`),
   - `RegShoRule201SsrModule` (SEC Reg SHO Rule 201 -10% SSR alternative uptick rule),
   - `LuldHaltReopenModule` (causal 5-min reference band LULD pauses & reopening-cross collar),
   - `ShortBorrowCtbRecallModule` (FINRA Rule 4560 daily short-borrow CTB accrual & locate caps),
   coordinated with `UsEquitiesMicrostructureFillModel`, `StaticLatencyModel`,
   `bar_adaptive_high_low_ordering=True`, and `liquidity_consumption=True` via
   `eng.run_nautilus_catalog_backtest_node(...)`.
2. PR #70 native `SignalExecutionStrategy` parity (`src/tier0_sota/engine.py`):
   - Strictly causal Tuning-only (`<= 2025-10-31`) per-symbol `calibrated_min_trailing_pct` and
     `archetype` derived via `eng.compute_non_noise_min_trail_spec(...)` (zero post-wall leakage),
   - Native `enable_non_noise_fast_sell` (`fast_sell_exits`),
   - Native profit-lock-only `60s` rapid re-entry (`min_reentry_lock_tier=2`,
     `reentry_loser_blocks`),
   - High-threshold institutional climax & causal `regime == -1` crash-flip auto-reverse.
3. PR #73 signal-conditioned Rust `hftbacktest` L1 Gate 1 (`PartialFillExchange` +
   `IntpOrderLatency` + `<= 35 bps` spread veto on real `published-orb` pre-wall L1 slices),
   2022-2023 Bear Stress Block, canonical 6-gate falsification across `LONG`, `SHORT`,
   `COMBINED`, and `COMBINED_AUTOREVERSE` (ZERO gate relaxation), unmodified `nautilus_dark`
   tearsheets, live `MLflow :5000`, atomic `+6` trial ledger append (`--write-ledger`), and
   `/mnt/z/sota-data/manifests/h114_prewall_dossier.json`.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import math
import shutil
import sys
import tempfile
import time
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any, Literal

import duckdb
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
from scripts.run_sim_backtest_tearsheet_suite import (  # noqa: E402
    build_causal_multi_session_signals,
    populate_nautilus_parquet_catalog,
)

from tier0_sota import discovery as disc  # noqa: E402
from tier0_sota import engine as eng  # noqa: E402
from tier0_sota import research as res  # noqa: E402
from tier0_sota import risk as rk  # noqa: E402
from tier0_sota import sim_modules as sm  # noqa: E402

SCHEMA_VERSION = "tier0.prewall-h114-falsification-dossier.v1"
PREREG_SCHEMA_VERSION = "tier0.prewall-h114-prereg.v1"
MAX_H114_ARMS = 6

DEFAULT_DOSSIER_PATH = disc.DEFAULT_DATA_ROOT / "manifests" / "h114_prewall_dossier.json"
DEFAULT_PREREG_SNAPSHOT_PATH = disc.DEFAULT_DATA_ROOT / "manifests" / "prewall_h114_prereg.json"
DEFAULT_CALIBRATION_DB_PATH = (
    disc.DEFAULT_DATA_ROOT / "manifests" / "historical_extreme_mover_calibration.duckdb"
)
DEFAULT_MLFLOW_URI = resolve_mlflow_tracking_uri()
DEFAULT_MLFLOW_EXPERIMENT = "tier0-sota-h114-falsification"

LOCKED_H114_PREREGISTRATION: dict[str, Any] = {
    "schema_version": PREREG_SCHEMA_VERSION,
    "hypothesis_id": "H114_WAVE2_SIM_MODULES_CALIBRATED_FASTSELL_AUTOREVERSE",
    "registered_at_utc": "2026-11-29T09:15:00+00:00",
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
        "prior_ledger_cumulative_k_base": 1764,
        "h114_preregistered_arms": 6,
        "max_allowed_arms": MAX_H114_ARMS,
        "cumulative_trials_total_floor": 1770,
        "hlz_t_hurdle_floor": 4.8079,
        "ledger_path": str(DEFAULT_LEDGER_PATH),
        "ledger_study_id": "H114_WAVE2_SIM_MODULES_CALIBRATED_FASTSELL_V1",
    },
    "wave2_mechanisms_tested": {
        "pr73_simulation_modules": [
            "PitCorporateActionsModule",
            "RegShoRule201SsrModule",
            "LuldHaltReopenModule",
            "ShortBorrowCtbRecallModule",
        ],
        "pr73_microstructure_fidelity": {
            "fill_model": "UsEquitiesMicrostructureFillModel",
            "latency_model": "StaticLatencyModel (ALPACA profile)",
            "bar_adaptive_high_low_ordering": True,
            "liquidity_consumption": True,
            "signal_conditioned_hftbacktest_gate1": True,
        },
        "pr70_native_strategy_parity": {
            "strategy_class": "tier0_sota.engine.SignalExecutionStrategy",
            "causal_per_symbol_min_trailing_source": (
                "Tuning-only (<= 2025-10-31) per-symbol median NATR/price -> "
                "compute_non_noise_min_trail_spec (zero post-wall leakage)"
            ),
            "enable_non_noise_fast_sell_tested": True,
            "native_min_reentry_lock_tier": 2,
            "reentry_cooldown_secs": 60,
        },
    },
    "candidate_arms": [
        {
            "arm_id": "H114_A01",
            "mode": "INDEPENDENT_LEGS",
            "selectivity_profile": "conformal_q90",
            "mapie_confidence_level": 0.80,
            "max_select_quantile": 0.10,
            "hold_sessions": 2,
            "long_min_intraday_rvol": 2.5,
            "auto_reverse": False,
            "auto_reentry": False,
            "min_reentry_lock_tier": 0,
            "reentry_cooldown_secs": 60,
            "climax_natr_vwap_mult": 2.5,
            "climax_min_rvol": 3.0,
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
            "arm_id": "H114_A02",
            "mode": "INDEPENDENT_LEGS",
            "selectivity_profile": "conformal_q90",
            "mapie_confidence_level": 0.80,
            "max_select_quantile": 0.10,
            "hold_sessions": 3,
            "long_min_intraday_rvol": 2.5,
            "auto_reverse": False,
            "auto_reentry": False,
            "min_reentry_lock_tier": 0,
            "reentry_cooldown_secs": 60,
            "climax_natr_vwap_mult": 2.5,
            "climax_min_rvol": 3.0,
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
            "arm_id": "H114_A03",
            "mode": "INDEPENDENT_LEGS",
            "selectivity_profile": "conformal_q92",
            "mapie_confidence_level": 0.84,
            "max_select_quantile": 0.08,
            "hold_sessions": 3,
            "long_min_intraday_rvol": 2.5,
            "auto_reverse": False,
            "auto_reentry": False,
            "min_reentry_lock_tier": 0,
            "reentry_cooldown_secs": 60,
            "climax_natr_vwap_mult": 2.5,
            "climax_min_rvol": 3.0,
            "rth_entry_mode": "COLLARED_LIMIT_OTO",
            "emulate_oto_stop": False,
            "r_lock_preset": "default_tight",
            "enable_half_r_micro_lock": True,
            "min_trail_floor_mult": "1.2",
            "enable_non_noise_fast_sell": True,
            "use_calibrated_min_trailing": True,
            "use_sim_modules": True,
        },
        {
            "arm_id": "H114_A04",
            "mode": "WAVE2_SIM_CALIB_FASTSELL_AUTOREVERSE",
            "selectivity_profile": "conformal_q90",
            "mapie_confidence_level": 0.80,
            "max_select_quantile": 0.10,
            "hold_sessions": 2,
            "long_min_intraday_rvol": 2.5,
            "auto_reverse": True,
            "auto_reentry": True,
            "min_reentry_lock_tier": 2,
            "reentry_cooldown_secs": 60,
            "climax_natr_vwap_mult": 2.5,
            "climax_min_rvol": 3.0,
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
            "arm_id": "H114_A05",
            "mode": "WAVE2_SIM_CALIB_FASTSELL_AUTOREVERSE",
            "selectivity_profile": "conformal_q90",
            "mapie_confidence_level": 0.80,
            "max_select_quantile": 0.10,
            "hold_sessions": 3,
            "long_min_intraday_rvol": 2.5,
            "auto_reverse": True,
            "auto_reentry": True,
            "min_reentry_lock_tier": 2,
            "reentry_cooldown_secs": 60,
            "climax_natr_vwap_mult": 2.5,
            "climax_min_rvol": 3.0,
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
            "arm_id": "H114_A06",
            "mode": "WAVE2_SIM_CALIB_FASTSELL_AUTOREVERSE",
            "selectivity_profile": "conformal_q92",
            "mapie_confidence_level": 0.84,
            "max_select_quantile": 0.08,
            "hold_sessions": 3,
            "long_min_intraday_rvol": 2.5,
            "auto_reverse": True,
            "auto_reentry": True,
            "min_reentry_lock_tier": 2,
            "reentry_cooldown_secs": 60,
            "climax_natr_vwap_mult": 2.5,
            "climax_min_rvol": 3.0,
            "rth_entry_mode": "COLLARED_LIMIT_OTO",
            "emulate_oto_stop": False,
            "r_lock_preset": "default_tight",
            "enable_half_r_micro_lock": True,
            "min_trail_floor_mult": "1.2",
            "enable_non_noise_fast_sell": True,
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
            "pre-wall Holdout (2025-11-11..2026-10-15) at cumulative K >= 1770 (HLZ t >= 4.8079) "
            "with unprotected_shares_count == 0."
        ),
    },
}


def _log_stage(msg: str) -> None:
    ts = datetime.now(UTC).strftime("%H:%M:%S")
    print(f"[h114 {ts}Z] {msg}", file=sys.stderr, flush=True)


def load_h114_preregistration(path: Path | None = None) -> tuple[dict[str, Any], str]:
    """Load & validate H114 preregistration contract; fail closed on cutoff, mode, or arm cap."""
    if path is not None:
        raw = path.read_bytes()
        doc = json.loads(raw.decode("utf-8"))
        sha = hashlib.sha256(raw).hexdigest()
    else:
        canonical = json.dumps(LOCKED_H114_PREREGISTRATION, sort_keys=True, separators=(",", ":"))
        doc = json.loads(canonical)
        sha = hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    cutoff = str(doc.get("prewall_cutoff_iso", ""))
    disc.assert_pre_wall_date(cutoff)
    if doc.get("paper_only") is not True or doc.get("live_execution_enabled") is not False:
        raise ValueError("H114 preregistration failed paper_only / live_execution_enabled check")
    arms = doc.get("candidate_arms")
    if not isinstance(arms, list) or not (1 <= len(arms) <= MAX_H114_ARMS):
        raise ValueError(
            f"H114 preregistration must declare 1..{MAX_H114_ARMS} arms, got "
            f"{len(arms) if isinstance(arms, list) else type(arms).__name__}"
        )
    return doc, sha


def calibrate_causal_per_symbol_min_trailing(
    tuning_df: pl.DataFrame,
    *,
    venue_profile: str = "ALPACA_PAPER_1000",
    cost_bps_per_side: Decimal = Decimal("4.0"),
) -> tuple[dict[str, Decimal], dict[str, str], dict[str, Any]]:
    """Compute strictly causal Tuning-only per-symbol `calibrated_min_trailing_pct` & archetype.

    Uses ONLY Tuning rows (`<= 2025-10-31`, verified fail-closed) to estimate each symbol's
    reference price and 1-minute NATR scale (`daily_range_pct / sqrt(390)`), then computes the
    non-noise minimum trailing floor via `eng.compute_non_noise_min_trail_spec` clamped strictly
    within `<= risk.MAX_STOP_LOSS_PCT` (`2.00%`). Zero Holdout or post-wall information is read.
    """
    if tuning_df.is_empty():
        return {}, {}, {"symbols_calibrated": 0, "max_trade_date": None}

    max_td = str(tuning_df.select(pl.col("trade_date").cast(pl.String).max()).item() or "")
    if max_td:
        disc.assert_pre_wall_date(max_td)

    px_col = "prev_close" if "prev_close" in tuning_df.columns else "open_px"
    has_px = px_col in tuning_df.columns
    has_rng = "mean_20d_range_pct" in tuning_df.columns
    has_gap = "open_gap_pct" in tuning_df.columns
    has_rvol = "prev_rvol_20d" in tuning_df.columns

    aggs: list[pl.Expr] = [pl.len().alias("_n")]
    aggs.append(
        pl.col(px_col).cast(pl.Float64).median().alias("med_px")
        if has_px
        else pl.lit(50.0).alias("med_px")
    )
    aggs.append(
        pl.col("mean_20d_range_pct").cast(pl.Float64).median().alias("med_rng")
        if has_rng
        else pl.lit(0.035).alias("med_rng")
    )
    aggs.append(
        pl.col("open_gap_pct").cast(pl.Float64).abs().median().alias("med_abs_gap")
        if has_gap
        else pl.lit(0.02).alias("med_abs_gap")
    )
    aggs.append(
        pl.col("prev_rvol_20d").cast(pl.Float64).median().alias("med_rvol")
        if has_rvol
        else pl.lit(1.5).alias("med_rvol")
    )

    sym_stats = (
        tuning_df.with_columns(pl.col("symbol").cast(pl.String).str.to_uppercase().alias("_sym"))
        .group_by("_sym")
        .agg(aggs)
        .sort("_sym")
    )

    sqrt_390 = math.sqrt(390.0)
    trail_map: dict[str, Decimal] = {}
    arch_map: dict[str, str] = {}
    sample_profiles: list[dict[str, Any]] = []

    for row in sym_stats.iter_rows(named=True):
        sym = str(row["_sym"]).strip().upper()
        if not sym:
            continue
        ref_px_f = float(row["med_px"] or 50.0)
        ref_px_f = max(2.0, ref_px_f) if math.isfinite(ref_px_f) else 50.0
        daily_rng = float(row["med_rng"] or 0.035)
        daily_rng = max(0.01, min(0.25, daily_rng)) if math.isfinite(daily_rng) else 0.035
        natr_1m = max(0.0008, min(0.020, daily_rng / sqrt_390))

        med_gap = float(row["med_abs_gap"] or 0.0)
        med_rvol = float(row["med_rvol"] or 1.0)
        if med_gap >= 0.04:
            archetype = "PREMARKET_EARLY_IGNITION"
        elif med_rvol >= 2.2:
            archetype = "SUDDEN_VOLUME_IGNITION"
        else:
            archetype = "EARLY_EP_MOMENTUM_BURST"

        spec = eng.compute_non_noise_min_trail_spec(
            symbol=sym,
            entry_price=Decimal(f"{ref_px_f:.4f}"),
            side="LONG",
            session="RTH",
            natr_pct=Decimal(f"{natr_1m:.6f}"),
            spread_bps=Decimal("5.0"),
            archetype=archetype,
            venue_profile=venue_profile,
            cost_bps_per_side=cost_bps_per_side,
        )
        nn_pct = min(rk.MAX_STOP_LOSS_PCT, Decimal(str(spec["non_noise_min_trail_pct"])))
        trail_map[sym] = nn_pct
        arch_map[sym] = archetype
        if len(sample_profiles) < 12:
            sample_profiles.append(
                {
                    "symbol": sym,
                    "archetype": archetype,
                    "tuning_median_price": round(ref_px_f, 4),
                    "tuning_natr_1m_pct": round(natr_1m, 6),
                    "calibrated_min_trailing_pct": float(nn_pct),
                }
            )

    trails_f = [float(v) for v in trail_map.values()]
    summary = {
        "strictly_causal_tuning_only": True,
        "max_tuning_trade_date": max_td or None,
        "symbols_calibrated": len(trail_map),
        "min_trailing_pct_min": round(min(trails_f), 6) if trails_f else None,
        "min_trailing_pct_median": round(float(np.median(trails_f)), 6) if trails_f else None,
        "min_trailing_pct_max": round(max(trails_f), 6) if trails_f else None,
        "sample_profiles": sample_profiles,
    }
    return trail_map, arch_map, summary


def load_pit_corporate_actions(
    lake_root: Path,
    *,
    symbols: Sequence[str],
    as_of_date_iso: str,
) -> tuple[sm.CorporateActionEvent, ...]:
    """Extract PIT split / reverse-split events from pre-wall universe daily raw vs split files.

    Strictly refuses any ex-date beyond `as_of_date_iso` or `DISCOVERY_WALL_ISO` (`2026-10-15`).
    """
    disc.assert_pre_wall_date(as_of_date_iso)
    cutoff_iso = min(as_of_date_iso, PREWALL_CUTOFF_ISO)
    sym_set = sorted({str(s).strip().upper() for s in symbols if str(s).strip()})
    if not sym_set:
        return ()

    uni_root = lake_root / "universe"
    if not uni_root.is_dir():
        return ()

    cutoff_yr = int(cutoff_iso[:4])
    parts: list[pl.DataFrame] = []
    for yr in range(2022, cutoff_yr + 1):
        raw_p = uni_root / str(yr) / "daily_raw.csv.gz"
        spl_p = uni_root / str(yr) / "daily_split.csv.gz"
        if not (raw_p.is_file() and spl_p.is_file()):
            continue
        try:
            raw_df = (
                pl.read_csv(raw_p)
                .filter(pl.col("symbol").is_in(sym_set))
                .select(
                    [
                        pl.col("symbol").cast(pl.String).str.to_uppercase().alias("symbol"),
                        pl.col("ts_utc").cast(pl.String).str.slice(0, 10).alias("d"),
                        pl.col("close").cast(pl.Float64).alias("rc"),
                    ]
                )
            )
            spl_df = (
                pl.read_csv(spl_p)
                .filter(pl.col("symbol").is_in(sym_set))
                .select(
                    [
                        pl.col("symbol").cast(pl.String).str.to_uppercase().alias("symbol"),
                        pl.col("ts_utc").cast(pl.String).str.slice(0, 10).alias("d"),
                        pl.col("close").cast(pl.Float64).alias("sc"),
                    ]
                )
            )
            joined = raw_df.join(spl_df, on=["symbol", "d"], how="inner")
            if not joined.is_empty():
                parts.append(joined)
        except Exception as exc:  # noqa: BLE001
            _log_stage(f"  WARN skipping universe split file for {yr}: {type(exc).__name__}")

    if not parts:
        return ()

    full = (
        pl.concat(parts, how="vertical_relaxed")
        .filter((pl.col("d") <= cutoff_iso) & (pl.col("rc") > 0.0) & (pl.col("sc") > 0.0))
        .unique(subset=["symbol", "d"], keep="last")
        .sort(["symbol", "d"])
        .with_columns((pl.col("rc") / pl.col("sc")).alias("fac"))
        .with_columns((pl.col("fac").shift(1).over("symbol") / pl.col("fac")).alias("ratio"))
        .filter(pl.col("ratio").is_not_null() & ((pl.col("ratio") - 1.0).abs() > 0.05))
    )

    events: list[sm.CorporateActionEvent] = []
    for row in full.select(["symbol", "d", "ratio"]).iter_rows():
        sym, ex_d, ratio_f = str(row[0]), str(row[1]), float(row[2])
        if not (math.isfinite(ratio_f) and ratio_f > 0.0):
            continue
        # Snap near-integer split ratios (e.g. 9.9998 -> 10.0) for clean Decimal continuity.
        nearest_int = round(ratio_f)
        if nearest_int >= 2 and abs(ratio_f - nearest_int) <= 0.02:
            ratio_dec = Decimal(str(nearest_int))
        elif ratio_f < 1.0 and ratio_f > 0.0:
            inv_int = round(1.0 / ratio_f)
            if inv_int >= 2 and abs((1.0 / ratio_f) - inv_int) <= 0.02:
                ratio_dec = (Decimal("1") / Decimal(str(inv_int))).quantize(Decimal("0.0001"))
            else:
                ratio_dec = Decimal(f"{ratio_f:.4f}")
        else:
            ratio_dec = Decimal(f"{ratio_f:.4f}")
        if ratio_dec <= Decimal("0"):
            continue
        act_type: Literal["SPLIT", "REVERSE_SPLIT"] = (
            "SPLIT" if ratio_dec >= Decimal("1") else "REVERSE_SPLIT"
        )
        events.append(
            sm.CorporateActionEvent(
                symbol=sym,
                ex_date_iso=ex_d,
                action_type=act_type,
                split_ratio=ratio_dec,
            )
        )
    return tuple(events)


def _read_disk_z_calibration_audit(db_path: Path = DEFAULT_CALIBRATION_DB_PATH) -> dict[str, Any]:
    """Read-only metadata check of Disk-Z calibration DuckDB (never used as pre-wall inputs)."""
    if not db_path.is_file():
        return {"available": False, "path": str(db_path)}
    cfg = res.duckdb_runtime_config(preserve_insertion_order=True)
    try:
        with (
            res.optional_duckdb_evidence(db_path),
            duckdb.connect(str(db_path), read_only=True, config=dict(cfg)) as con,
        ):
            tables = {str(r[0]) for r in con.execute("SHOW TABLES").fetchall()}
            mt_tbl = (
                "latest_per_symbol_min_trailing"
                if "latest_per_symbol_min_trailing" in tables
                else "per_symbol_min_trailing"
            )
            ind_tbl = (
                "latest_per_symbol_indicator_profiles"
                if "latest_per_symbol_indicator_profiles" in tables
                else (
                    "per_symbol_indicator_profiles"
                    if "per_symbol_indicator_profiles" in tables
                    else None
                )
            )
            mt_row = (
                con.execute(f"SELECT COUNT(*) FROM {mt_tbl}").fetchone()  # noqa: S608
                if mt_tbl in tables
                else None
            )
            mt_cnt = int(mt_row[0]) if mt_row and mt_row[0] is not None else 0
            ind_row = (
                con.execute(f"SELECT COUNT(*) FROM {ind_tbl}").fetchone()  # noqa: S608
                if ind_tbl is not None
                else None
            )
            ind_cnt = int(ind_row[0]) if ind_row and ind_row[0] is not None else 0
            snap_seq = None
            if "calibration_runs" in tables:
                row = con.execute("SELECT MAX(snapshot_seq) FROM calibration_runs").fetchone()
                snap_seq = int(row[0]) if row and row[0] is not None else None
    except res.CorruptDuckDBEvidence as exc:
        print(f"[WARN] Skipping unreadable optional DuckDB {db_path}: {exc}", file=sys.stderr)
        return {"available": False, "path": str(db_path), "error": str(exc)}
    return {
        "available": True,
        "path": str(db_path),
        "used_for_prewall_backtest": False,
        "latest_snapshot_seq": snap_seq,
        "latest_per_symbol_min_trailing_rows": mt_cnt,
        "latest_per_symbol_indicator_profiles_rows": ind_cnt,
        "has_append_only_latest_views": (
            "latest_per_symbol_min_trailing" in tables
            and "latest_per_symbol_indicator_profiles" in tables
        ),
    }


def _extract_sim_modules_diagnostics(modules: Sequence[Any]) -> dict[str, Any]:
    corp = next((m for m in modules if isinstance(m, sm.PitCorporateActionsModule)), None)
    ssr = next((m for m in modules if isinstance(m, sm.RegShoRule201SsrModule)), None)
    luld = next((m for m in modules if isinstance(m, sm.LuldHaltReopenModule)), None)
    borrow = next((m for m in modules if isinstance(m, sm.ShortBorrowCtbRecallModule)), None)
    return {
        "active_modules": [type(m).__name__ for m in modules],
        "ssr_triggered_events_count": len(ssr.triggered_events) if ssr is not None else 0,
        "ssr_rejected_short_orders": int(ssr.rejected_short_orders) if ssr is not None else 0,
        "ssr_repriced_short_orders": int(ssr.repriced_short_orders) if ssr is not None else 0,
        "luld_halt_events_count": len(luld.halt_events) if luld is not None else 0,
        "luld_frozen_order_attempts": int(luld.frozen_order_attempts) if luld is not None else 0,
        "luld_reopen_cross_fills": int(luld.reopen_cross_fills) if luld is not None else 0,
        "borrow_ctb_accruals_count": len(borrow.ctb_accruals) if borrow is not None else 0,
        "borrow_total_ctb_fee_usd": round(float(borrow.total_ctb_fee_usd), 4)
        if borrow is not None
        else 0.0,
        "borrow_locate_rejections": int(borrow.locate_rejections) if borrow is not None else 0,
        "borrow_recall_events_count": len(borrow.recall_events) if borrow is not None else 0,
        "corp_split_events_count": len(corp.split_events) if corp is not None else 0,
        "corp_dividend_events_count": len(corp.dividend_events) if corp is not None else 0,
        "corp_total_dividend_adj_usd": round(float(corp.total_dividend_adjustment_usd), 4)
        if corp is not None
        else 0.0,
    }


def run_h114_backtest_node(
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
    per_symbol_min_trailing_pct: Mapping[str, Decimal | float | str] | None = None,
    per_symbol_archetype: Mapping[str, str] | None = None,
    corporate_actions: Sequence[sm.CorporateActionEvent] = (),
    htb_ctb_rate_by_symbol: Mapping[str, Decimal] | None = None,
    as_of_date_iso: str = PREWALL_CUTOFF_ISO,
    tearsheet_path: Path | None = None,
    tearsheet_title: str | None = None,
    benchmark_returns: Any = None,
) -> dict[str, Any]:
    """Run official NautilusTrader v2 BacktestNode with PR #73 SimulationModules + PR #70 parity."""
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
            "unprotected_shares_count": 0,
            "rth_limit_oto_entries": 0,
            "oto_emulated_stops": 0,
            "stops_attached_total": 0,
            "trailing_ratchets_total": 0,
            "session_transitions_total": 0,
            "sim_modules_diagnostics": _extract_sim_modules_diagnostics(()),
        }

    use_sim_mods = bool(arm.get("use_sim_modules", True))
    sim_mods: tuple[Any, ...] = (
        sm.build_us_equities_sim_modules(
            ssr_config=sm.RegShoRule201SsrConfig(enforce_mode="REPRICE_UPTICK"),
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
        else bool(arm.get("enable_non_noise_fast_sell", True))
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
        },
        bar_adaptive_high_low_ordering=True,
        liquidity_consumption=True,
        prob_fill_on_limit=0.85,
        random_seed=114,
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
    rep["calibrated_min_trailing_symbols_applied"] = (
        sum(1 for s in symbols if eff_min_trails and s.upper() in eff_min_trails)
        if eff_min_trails
        else 0
    )
    rep["sim_modules_diagnostics"] = _extract_sim_modules_diagnostics(sim_mods)
    return rep


def _run_h114_bear_stress_block(
    bear_catalog_dir: Path,
    *,
    arm: Mapping[str, Any],
    per_symbol_min_trailing_pct: Mapping[str, Decimal],
    per_symbol_archetype: Mapping[str, str],
    tearsheet_path: Path | None,
    dry_run: bool,
) -> dict[str, Any]:
    """Run causal 2022-2023 Bear Stress Block with PR #73 SimulationModules + PR #70 parity."""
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

    tmp_cat = Path(tempfile.mkdtemp(prefix="h114_bear_cat_"))
    try:
        populate_nautilus_parquet_catalog(
            bars_df, tmp_cat, clear_existing=True, verify_round_trip=False
        )
        rep = run_h114_backtest_node(
            tmp_cat,
            symbols=sorted(bear_sigs.keys()),
            benchmark_symbols=benchmarks,
            signals_by_symbol=bear_sigs,
            arm=arm,
            cost_bps_per_side=Decimal("4.0"),
            auto_reverse=bool(arm.get("auto_reverse", True)),
            auto_reentry=True,
            min_reentry_lock_tier=2,
            reentry_cooldown_secs=60,
            enable_non_noise_fast_sell=bool(arm.get("enable_non_noise_fast_sell", True)),
            per_symbol_min_trailing_pct=per_symbol_min_trailing_pct,
            per_symbol_archetype=per_symbol_archetype,
            as_of_date_iso="2023-12-29",
            tearsheet_path=tearsheet_path,
            tearsheet_title=(
                "Tier-0 SOTA H114 2022-2023 Bear Stress Block "
                "(Wave-2 SimulationModules + Calibrated Fast-Sell + Lock>=2 Re-Entry)"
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
        "unprotected_shares_count": int(rep.get("unprotected_shares_count", 0)),
        "sim_modules_diagnostics": rep.get("sim_modules_diagnostics"),
        "tearsheet_path": str(tearsheet_path)
        if tearsheet_path is not None and tearsheet_path.is_file()
        else None,
    }


def _build_h111_to_h114_comparison(
    h111_path: Path,
    h112_path: Path,
    h113_path: Path,
    h114_six_gate: Mapping[str, Any],
    h114_node_stats: Mapping[str, Any],
    h114_bear: Mapping[str, Any],
) -> dict[str, Any]:
    def _load(p: Path) -> dict[str, Any]:
        if not p.is_file():
            return {}
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return {}

    d111, d112, d113 = _load(h111_path), _load(h112_path), _load(h113_path)
    legs_out: dict[str, Any] = {}
    for leg in ("LONG", "SHORT", "COMBINED", "COMBINED_AUTOREVERSE"):
        a = (d111.get("holdout_six_gate") or {}).get(leg) or {}
        b = (d112.get("holdout_six_gate") or {}).get(leg) or {}
        c = (d113.get("holdout_six_gate") or {}).get(leg) or {}
        d = h114_six_gate.get(leg) or {}
        a1, a2 = a.get("falsification_1x") or {}, a.get("falsification_2x") or {}
        b1, b2 = b.get("falsification_1x") or {}, b.get("falsification_2x") or {}
        c1, c2 = c.get("falsification_1x") or {}, c.get("falsification_2x") or {}
        d1, d2 = d.get("falsification_1x") or {}, d.get("falsification_2x") or {}
        nc = (d113.get("holdout_nautilus_stats") or {}).get(leg) or {}
        nd = h114_node_stats.get(leg) or {}
        legs_out[leg] = {
            "h111_1x_bps": a1.get("mean_bps"),
            "h112_1x_bps": b1.get("mean_bps"),
            "h113_1x_bps": c1.get("mean_bps"),
            "h114_1x_bps": d1.get("mean_bps"),
            "h111_2x_bps": a2.get("mean_bps"),
            "h112_2x_bps": b2.get("mean_bps"),
            "h113_2x_bps": c2.get("mean_bps"),
            "h114_2x_bps": d2.get("mean_bps"),
            "h113_l1_markout_bps": (c.get("l1_markout") or {}).get("mean_markout_bps"),
            "h114_l1_markout_bps": (d.get("l1_markout") or {}).get("mean_markout_bps"),
            "h113_gates_passed": c.get("gates_passed_count"),
            "h114_gates_passed": d.get("gates_passed_count"),
            "h113_profit_factor": nc.get("profit_factor"),
            "h114_profit_factor": nd.get("profit_factor"),
            "h113_payoff_ratio": nc.get("payoff_ratio"),
            "h114_payoff_ratio": nd.get("payoff_ratio"),
        }
    return {
        "h111_dossier_found": bool(d111),
        "h112_dossier_found": bool(d112),
        "h113_dossier_found": bool(d113),
        "legs": legs_out,
        "bear_2022_2023": {
            "h111_mean_1x_bps": (d111.get("bear_2022_2023_stress_block") or {}).get("mean_1x_bps"),
            "h112_mean_1x_bps": (d112.get("bear_2022_2023_stress_block") or {}).get("mean_1x_bps"),
            "h113_mean_1x_bps": (d113.get("bear_2022_2023_stress_block") or {}).get("mean_1x_bps"),
            "h114_mean_1x_bps": h114_bear.get("mean_1x_bps"),
            "h113_profit_factor": (d113.get("bear_2022_2023_stress_block") or {}).get(
                "profit_factor"
            ),
            "h114_profit_factor": h114_bear.get("profit_factor"),
        },
    }


def _log_h114_to_mlflow(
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
        with mlflow.start_run(run_name="h114-wave2-sim-modules-calibrated-fastsell-6gate") as run:
            mlflow.set_tags(
                {
                    "hypothesis_id": str(dossier["hypothesis_id"]),
                    "paper_only": "true",
                    "live_execution_enabled": "false",
                    "prewall_cutoff_iso": PREWALL_CUTOFF_ISO,
                    "risk_kernel_sha256": EXPECTED_RISK_SHA256,
                    "overall_verdict": str(dossier["verdict"]["overall_verdict"]),
                    "wave": "wave2",
                }
            )
            mlflow.log_params(
                {
                    "selected_arm_id": str(dossier["tuning"]["selected_arm_id"]),
                    "arms_evaluated": int(dossier["trial_accounting"]["h114_arms_evaluated"]),
                    "cumulative_trials_total": int(
                        dossier["trial_accounting"]["cumulative_trials_total"]
                    ),
                    "use_sim_modules": True,
                    "use_calibrated_min_trailing": True,
                    "enable_non_noise_fast_sell": bool(
                        dossier["tuning"]["selected_arm"].get("enable_non_noise_fast_sell", True)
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
            fp = dossier.get("full_philosophy_autoreverse") or {}
            for k_name in (
                "auto_reverses_total",
                "auto_reentries_total",
                "reentry_loser_blocks_total",
                "fast_sell_exits_total",
                "unprotected_shares_count",
            ):
                val = fp.get(k_name)
                if isinstance(val, (int, float)) and math.isfinite(float(val)):
                    metrics[f"autoreverse_{k_name}"] = float(val)
            sm_diag = fp.get("sim_modules_diagnostics") or {}
            for k_name in (
                "ssr_triggered_events_count",
                "ssr_rejected_short_orders",
                "ssr_repriced_short_orders",
                "luld_halt_events_count",
                "luld_frozen_order_attempts",
                "luld_reopen_cross_fills",
                "borrow_ctb_accruals_count",
                "borrow_total_ctb_fee_usd",
                "corp_split_events_count",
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


def run_h114_study(
    *,
    prereg_path: Path | None = None,
    lake_root: Path = DEFAULT_LAKE_ROOT,
    bear_catalog_dir: Path = DEFAULT_BEAR_CATALOG_DIR,
    output_path: Path = DEFAULT_DOSSIER_PATH,
    prereg_snapshot_path: Path | None = DEFAULT_PREREG_SNAPSHOT_PATH,
    h111_dossier_path: Path = DEFAULT_H111_DOSSIER_PATH,
    h112_dossier_path: Path = DEFAULT_H112_DOSSIER_PATH,
    h113_dossier_path: Path = DEFAULT_H113_DOSSIER_PATH,
    calibration_db_path: Path = DEFAULT_CALIBRATION_DB_PATH,
    ledger_path: Path = DEFAULT_LEDGER_PATH,
    tearsheet_dir: Path = DEFAULT_TEARSHEET_DIR,
    max_events_per_leg: int = 200,
    min_l1_slices_per_leg: int = 36,
    enable_mlflow: bool = True,
    mlflow_uri: str | None = None,
    write_ledger: bool = False,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Execute preregistered H114 Wave-2 SimulationModules + Calibrated Fast-Sell study."""
    t0 = time.monotonic()
    risk_sha = verify_risk_kernel_sha256()
    prereg, prereg_sha = load_h114_preregistration(prereg_path)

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
        tuning_df = attach_dml_confounders(_build_h112_dry_run_panel("2025-05-01", 45, 114))
        holdout_df = attach_dml_confounders(_build_h112_dry_run_panel("2026-06-01", 30, 115))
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
        tuning_df, leg="LONG", n_folds=dml_folds, purge_days=purge_days, random_state=114
    )
    dml_short = run_chernozhukov_plr_dml(
        tuning_df, leg="SHORT", n_folds=dml_folds, purge_days=purge_days, random_state=115
    )

    _log_stage("Stage 4/8: Fitting GPU CatBoost + LightGBM + SHAP/shapiq on DML targets...")
    long_model = fit_h113_dml_conformal_model(
        dml_long, purge_days=purge_days, use_gpu=not dry_run, random_state=114
    )
    short_model = fit_h113_dml_conformal_model(
        dml_short, purge_days=purge_days, use_gpu=not dry_run, random_state=115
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

    _log_stage("Stage 5/8: Evaluating 6 Wave-2 arms strictly on Tuning Calibration...")
    arms: list[dict[str, Any]] = list(prereg["candidate_arms"])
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
    tune_days = [d for d in all_bar_days if d <= tuning_end]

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
            is_re = bool(arm.get("auto_reentry", False))
            min_tier = int(arm.get("min_reentry_lock_tier", 2))
            fast_sell = bool(arm.get("enable_non_noise_fast_sell", True))
            long_rvol = float(arm.get("long_min_intraday_rvol", 2.5))
            climax_mult = float(arm.get("climax_natr_vwap_mult", 2.5))
            climax_rvol = float(arm.get("climax_min_rvol", 3.0))

            sel_l, gate_l = apply_h112_conformal_gate(
                long_model,
                cal_eval_l,
                confidence_level=conf_lvl,
                max_select_quantile=max_q,
                min_edge_bps=16.0,
                min_events_floor=18 if dry_run else 50,
                max_events_cap=28 if dry_run else max_events_per_leg,
            )
            sel_s, gate_s = apply_h112_conformal_gate(
                short_model,
                cal_eval_s,
                confidence_level=conf_lvl,
                max_select_quantile=max_q,
                min_edge_bps=16.0,
                min_events_floor=18 if dry_run else 50,
                max_events_cap=28 if dry_run else max_events_per_leg,
            )

            ar_count = re_count = loser_blk = fast_sell_cnt = unprot_cnt = 0
            if dry_run:
                col_h = "fwd3_oc_bps"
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
                    meta_both = {**_meta_map(sel_l), **_meta_map(sel_s)}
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
                    cat_tmp = Path(tempfile.mkdtemp(prefix=f"h114_tune_{prof_key}_{hold_s}d_"))
                    tmp_dirs_to_clean.append(cat_tmp)
                    if not bars_all.is_empty():
                        populate_nautilus_parquet_catalog(
                            bars_all, cat_tmp, clear_existing=True, verify_round_trip=False
                        )
                    sig_l, _ = _build_h113_signals_from_bars(
                        bars_all,
                        win_l,
                        event_meta_by_key=meta_both,
                        long_min_intraday_rvol=long_rvol,
                        enable_reentry_signals=False,
                        enable_climax_reverse_signals=False,
                    )
                    sig_s, _ = _build_h113_signals_from_bars(
                        bars_all,
                        win_s,
                        event_meta_by_key=meta_both,
                        long_min_intraday_rvol=long_rvol,
                        enable_reentry_signals=False,
                        enable_climax_reverse_signals=False,
                    )
                    sig_ar, _ = _build_h113_signals_from_bars(
                        bars_all,
                        win_comb,
                        event_meta_by_key=meta_both,
                        long_min_intraday_rvol=long_rvol,
                        climax_natr_vwap_mult=climax_mult,
                        climax_min_rvol=climax_rvol,
                        enable_reentry_signals=True,
                        enable_climax_reverse_signals=True,
                    )
                    bm_avail = [
                        s
                        for s in REGIME_BENCHMARKS
                        if not bars_all.is_empty()
                        and s in set(bars_all["symbol"].unique().to_list())
                    ]
                    tune_syms = sorted(set(sig_l) | set(sig_s) | set(sig_ar))
                    tune_corp = load_pit_corporate_actions(
                        lake_root, symbols=tune_syms, as_of_date_iso=tuning_end
                    )
                    tune_htb = {**_htb_rates_from_frame(sel_l), **_htb_rates_from_frame(sel_s)}
                    tune_cache[ckey] = {
                        "cat_dir": cat_tmp,
                        "bm_syms": bm_avail,
                        "sig_l": sig_l,
                        "sig_s": sig_s,
                        "sig_ar": sig_ar,
                        "corp_actions": tune_corp,
                        "htb_rates": tune_htb,
                    }

                cc = tune_cache[ckey]
                if not is_ar:
                    rep_l = run_h114_backtest_node(
                        cc["cat_dir"],
                        symbols=sorted(cc["sig_l"].keys()),
                        benchmark_symbols=cc["bm_syms"],
                        signals_by_symbol=cc["sig_l"],
                        arm=arm,
                        cost_bps_per_side=cost_2x,
                        auto_reverse=False,
                        auto_reentry=is_re,
                        min_reentry_lock_tier=min_tier,
                        reentry_cooldown_secs=60,
                        enable_non_noise_fast_sell=fast_sell,
                        per_symbol_min_trailing_pct=per_sym_min_trail,
                        per_symbol_archetype=per_sym_arch,
                        corporate_actions=cc["corp_actions"],
                        htb_ctb_rate_by_symbol=cc["htb_rates"],
                        as_of_date_iso=tuning_end,
                    )
                    rep_s = run_h114_backtest_node(
                        cc["cat_dir"],
                        symbols=sorted(cc["sig_s"].keys()),
                        benchmark_symbols=cc["bm_syms"],
                        signals_by_symbol=cc["sig_s"],
                        arm=arm,
                        cost_bps_per_side=cost_2x,
                        auto_reverse=False,
                        auto_reentry=is_re,
                        min_reentry_lock_tier=min_tier,
                        reentry_cooldown_secs=60,
                        enable_non_noise_fast_sell=fast_sell,
                        per_symbol_min_trailing_pct=per_sym_min_trail,
                        per_symbol_archetype=per_sym_arch,
                        corporate_actions=cc["corp_actions"],
                        htb_ctb_rate_by_symbol=cc["htb_rates"],
                        as_of_date_iso=tuning_end,
                    )
                    r_l = np.asarray(rep_l.get("trade_returns") or (), dtype=float)
                    r_s = np.asarray(rep_s.get("trade_returns") or (), dtype=float)
                    r_c = (
                        np.concatenate([r_l, r_s])
                        if (r_l.size or r_s.size)
                        else np.asarray([], float)
                    )
                    fast_sell_cnt = int(rep_l.get("fast_sell_exits_total", 0)) + int(
                        rep_s.get("fast_sell_exits_total", 0)
                    )
                    unprot_cnt = int(rep_l.get("unprotected_shares_count", 0)) + int(
                        rep_s.get("unprotected_shares_count", 0)
                    )
                else:
                    rep_ar = run_h114_backtest_node(
                        cc["cat_dir"],
                        symbols=sorted(cc["sig_ar"].keys()),
                        benchmark_symbols=cc["bm_syms"],
                        signals_by_symbol=cc["sig_ar"],
                        arm=arm,
                        cost_bps_per_side=cost_2x,
                        auto_reverse=True,
                        auto_reentry=True,
                        min_reentry_lock_tier=min_tier,
                        reentry_cooldown_secs=60,
                        enable_non_noise_fast_sell=fast_sell,
                        per_symbol_min_trailing_pct=per_sym_min_trail,
                        per_symbol_archetype=per_sym_arch,
                        corporate_actions=cc["corp_actions"],
                        htb_ctb_rate_by_symbol=cc["htb_rates"],
                        as_of_date_iso=tuning_end,
                    )
                    r_c = np.asarray(rep_ar.get("trade_returns") or (), dtype=float)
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
                    loser_blk = int(rep_ar.get("reentry_loser_blocks_total", 0))
                    fast_sell_cnt = int(rep_ar.get("fast_sell_exits_total", 0))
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
                    "r_lock_preset": arm["r_lock_preset"],
                    "enable_non_noise_fast_sell": fast_sell,
                    "auto_reverse": is_ar,
                    "auto_reentry": is_re,
                    "min_reentry_lock_tier": min_tier,
                    "tuning_2x_long_n": int(r_l.size),
                    "tuning_2x_long_mean_bps": mean_l,
                    "tuning_2x_short_n": int(r_s.size),
                    "tuning_2x_short_mean_bps": mean_s,
                    "tuning_2x_combined_n": int(r_c.size),
                    "tuning_2x_combined_mean_bps": mean_c,
                    "auto_reverses_total": ar_count,
                    "auto_reentries_total": re_count,
                    "reentry_loser_blocks_total": loser_blk,
                    "fast_sell_exits_total": fast_sell_cnt,
                    "unprotected_shares_count": unprot_cnt,
                    "tuning_objective": round(obj, 4),
                    "conformal_long_gate": gate_l,
                    "conformal_short_gate": gate_s,
                }
            )
            _log_stage(
                f"  Tuning {arm_id} ({arm['mode']}, {hold_s}d, fast_sell={fast_sell}): "
                f"L={mean_l:+.2f}bps S={mean_s:+.2f}bps C={mean_c:+.2f}bps "
                f"(ar={ar_count}, re={re_count}, fs={fast_sell_cnt}, "
                f"blk={loser_blk}, obj={obj:+.2f})"
            )
            if obj > best_obj:
                best_obj = obj
                best_arm = arm
    finally:
        for d in tmp_dirs_to_clean:
            shutil.rmtree(d, ignore_errors=True)

    _log_stage(
        f"Stage 6/8: Single-pass Untouched Holdout ({holdout_start}..{holdout_end}) "
        f"on selected arm {best_arm['arm_id']}..."
    )
    ho_sel_l, ho_gate_l = apply_h112_conformal_gate(
        long_model,
        ho_eval_l,
        confidence_level=float(best_arm["mapie_confidence_level"]),
        max_select_quantile=float(best_arm["max_select_quantile"]),
        min_edge_bps=16.0,
        min_events_floor=18 if dry_run else 50,
        max_events_cap=28 if dry_run else max_events_per_leg,
    )
    ho_sel_s, ho_gate_s = apply_h112_conformal_gate(
        short_model,
        ho_eval_s,
        confidence_level=float(best_arm["mapie_confidence_level"]),
        max_select_quantile=float(best_arm["max_select_quantile"]),
        min_edge_bps=16.0,
        min_events_floor=18 if dry_run else 50,
        max_events_cap=28 if dry_run else max_events_per_leg,
    )

    ts_long = tearsheet_dir / "nautilus_prewall_h114_holdout_long_tearsheet.html"
    ts_short = tearsheet_dir / "nautilus_prewall_h114_holdout_short_tearsheet.html"
    ts_ar = tearsheet_dir / "nautilus_prewall_h114_holdout_autoreverse_tearsheet.html"
    ts_bear = tearsheet_dir / "nautilus_prewall_h114_bear_2022_2023_tearsheet.html"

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
            "unprotected_shares_count": 0,
            "round_trip_trades_count": int(ho_rets["COMBINED_AUTOREVERSE"]["1x"].size),
            "sim_modules_diagnostics": _extract_sim_modules_diagnostics(()),
            "dry_run": True,
        }
    else:
        hold_s = int(best_arm["hold_sessions"])
        long_rvol = float(best_arm.get("long_min_intraday_rvol", 2.5))
        climax_mult = float(best_arm.get("climax_natr_vwap_mult", 2.5))
        climax_rvol = float(best_arm.get("climax_min_rvol", 3.0))
        arm_fast_sell = bool(best_arm.get("enable_non_noise_fast_sell", True))

        ev_ho_l = [
            (str(r[0]).upper(), str(r[1]), "LONG", bool(r[2]))
            for r in ho_sel_l.select(["symbol", "trade_date", "regsho_restricted_pit"]).iter_rows()
        ]
        ev_ho_s = [
            (str(r[0]).upper(), str(r[1]), "SHORT", bool(r[2]))
            for r in ho_sel_s.select(["symbol", "trade_date", "regsho_restricted_pit"]).iter_rows()
        ]
        meta_ho_both = {**_meta_map(ho_sel_l), **_meta_map(ho_sel_s)}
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

        sig_ho_l, meta_sig_l = _build_h113_signals_from_bars(
            ho_bars_all,
            win_ho_l,
            event_meta_by_key=meta_ho_both,
            long_min_intraday_rvol=long_rvol,
            enable_reentry_signals=False,
            enable_climax_reverse_signals=False,
        )
        sig_ho_s, meta_sig_s = _build_h113_signals_from_bars(
            ho_bars_all,
            win_ho_s,
            event_meta_by_key=meta_ho_both,
            long_min_intraday_rvol=long_rvol,
            enable_reentry_signals=False,
            enable_climax_reverse_signals=False,
        )
        sig_ho_ar, meta_sig_ar = _build_h113_signals_from_bars(
            ho_bars_all,
            win_ho_ar,
            event_meta_by_key=meta_ho_both,
            long_min_intraday_rvol=long_rvol,
            climax_natr_vwap_mult=climax_mult,
            climax_min_rvol=climax_rvol,
            enable_reentry_signals=True,
            enable_climax_reverse_signals=True,
        )

        ho_syms = sorted(set(sig_ho_l) | set(sig_ho_s) | set(sig_ho_ar))
        ho_corp_actions = load_pit_corporate_actions(
            lake_root, symbols=ho_syms, as_of_date_iso=holdout_end
        )
        ho_corp_count = len(ho_corp_actions)
        ho_htb_rates = {**_htb_rates_from_frame(ho_sel_l), **_htb_rates_from_frame(ho_sel_s)}

        ho_cat_tmp = Path(tempfile.mkdtemp(prefix="h114_ho_shared_cat_"))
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
                    "unprotected_shares_count": int(rep.get("unprotected_shares_count", 0)),
                    "calibrated_min_trailing_symbols_applied": int(
                        rep.get("calibrated_min_trailing_symbols_applied", 0)
                    ),
                    "venue_fidelity": rep.get("venue_fidelity"),
                    "sim_modules_diagnostics": rep.get("sim_modules_diagnostics"),
                }

            for leg, sig_m, w_meta, ts_out in (
                ("LONG", sig_ho_l, meta_sig_l, ts_long),
                ("SHORT", sig_ho_s, meta_sig_s, ts_short),
            ):
                _log_stage(
                    f"  Running Holdout {leg} BacktestNode (1x/TCA/2x, Wave-2 SimModules)..."
                )
                for cname, cbps in (("1x", cost_1x), ("tca", cost_tca), ("2x", cost_2x)):
                    rep = run_h114_backtest_node(
                        ho_cat_tmp,
                        symbols=sorted(sig_m.keys()),
                        benchmark_symbols=bm_syms_ho,
                        signals_by_symbol=sig_m,
                        arm=best_arm,
                        cost_bps_per_side=cbps,
                        auto_reverse=False,
                        auto_reentry=False,
                        min_reentry_lock_tier=0,
                        reentry_cooldown_secs=60,
                        enable_non_noise_fast_sell=arm_fast_sell,
                        per_symbol_min_trailing_pct=per_sym_min_trail,
                        per_symbol_archetype=per_sym_arch,
                        corporate_actions=ho_corp_actions,
                        htb_ctb_rate_by_symbol=ho_htb_rates,
                        as_of_date_iso=holdout_end,
                        tearsheet_path=ts_out if cname == "1x" else None,
                        tearsheet_title=(
                            f"Tier-0 SOTA H114 Holdout {leg} ({best_arm['arm_id']}, {hold_s}d, "
                            "Wave-2 SimulationModules + Calibrated Fast-Sell)"
                        ),
                        benchmark_returns=spy_bench_ho if cname == "1x" else None,
                    )
                    ho_rets[leg][cname] = np.asarray(rep.get("trade_returns") or (), dtype=float)
                    if cname == "1x":
                        ho_node_stats[leg] = _extract_stats(rep, w_meta)
                        _record_ts(leg, ts_out)

            _log_stage(
                "  Running Holdout Wave-2 Climax Auto-Reverse + Calibrated Fast-Sell + "
                "Lock>=2 60s Re-Entry..."
            )
            for cname, cbps in (("1x", cost_1x), ("tca", cost_tca), ("2x", cost_2x)):
                rep_ar = run_h114_backtest_node(
                    ho_cat_tmp,
                    symbols=sorted(sig_ho_ar.keys()),
                    benchmark_symbols=bm_syms_ho,
                    signals_by_symbol=sig_ho_ar,
                    arm=best_arm,
                    cost_bps_per_side=cbps,
                    auto_reverse=True,
                    auto_reentry=True,
                    min_reentry_lock_tier=2,
                    reentry_cooldown_secs=60,
                    enable_non_noise_fast_sell=True,
                    per_symbol_min_trailing_pct=per_sym_min_trail,
                    per_symbol_archetype=per_sym_arch,
                    corporate_actions=ho_corp_actions,
                    htb_ctb_rate_by_symbol=ho_htb_rates,
                    as_of_date_iso=holdout_end,
                    tearsheet_path=ts_ar if cname == "1x" else None,
                    tearsheet_title=(
                        f"Tier-0 SOTA H114 Holdout Wave-2 Auto-Reverse + Fast-Sell + "
                        f"Lock>=2 Re-Entry ({best_arm['arm_id']}, {hold_s}d)"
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
        bear_stress = _run_h114_bear_stress_block(
            bear_catalog_dir,
            arm=best_arm,
            per_symbol_min_trailing_pct=per_sym_min_trail,
            per_symbol_archetype=per_sym_arch,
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
        "unprotected_shares_count": int(full_phil_stats.get("unprotected_shares_count", 0)),
        "auto_reverse_delta": auto_reverse_delta,
        "six_gate": ar_6g,
    }

    trial_accounting: dict[str, Any] = {
        "prior_cumulative_trials_base": prior_k,
        "h114_arms_evaluated": len(arms),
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
    comp_4way = _build_h111_to_h114_comparison(
        h111_dossier_path,
        h112_dossier_path,
        h113_dossier_path,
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
                str(prereg_path) if prereg_path is not None else "LOCKED_H114_PREREGISTRATION"
            ),
            "snapshot_path": str(prereg_snapshot_path)
            if (prereg_snapshot_path is not None and not dry_run)
            else None,
            "prereg_sha256": prereg_sha,
            "wave2_mechanisms_tested": prereg.get("wave2_mechanisms_tested"),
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
        "auto_reentries": int(full_phil_stats.get("auto_reentries_total", 0)),
        "reentry_loser_blocks": int(full_phil_stats.get("reentry_loser_blocks_total", 0)),
        "fast_sell_exits": int(full_phil_stats.get("fast_sell_exits_total", 0)),
        "unprotected_shares_count": total_unprotected,
        "sim_modules_diagnostics": full_phil_stats.get("sim_modules_diagnostics"),
        "holdout_six_gate": holdout_six_gate,
        "h111_to_h114_comparison": comp_4way,
        "tearsheets": tearsheet_receipts,
        "verdict": verdict,
        "mlflow": {"enabled": False, "logged": False, "run_id": None},
        "elapsed_secs": round(time.monotonic() - t0, 2),
    }

    if enable_mlflow and not dry_run:
        dossier["mlflow"] = _log_h114_to_mlflow(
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
            arms_evaluated=len(arms),
            prior_k=prior_k,
            selected_arm_id=str(best_arm["arm_id"]),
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
            "H114 Pre-Wall (<= 2026-10-15) Wave-2 SimulationModules + "
            "Calibrated Fast-Sell + Profit-Lock Auto-Reverse Study"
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
    p.add_argument("--calibration-db-path", type=Path, default=DEFAULT_CALIBRATION_DB_PATH)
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
    dossier = run_h114_study(
        prereg_path=args.prereg_path,
        lake_root=args.lake_root,
        bear_catalog_dir=args.bear_catalog_dir,
        output_path=args.output_path,
        prereg_snapshot_path=args.prereg_snapshot_path,
        h111_dossier_path=args.h111_dossier_path,
        h112_dossier_path=args.h112_dossier_path,
        h113_dossier_path=args.h113_dossier_path,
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
                "selected_arm_id": dossier["tuning"]["selected_arm_id"],
                "trial_accounting": dossier["trial_accounting"],
                "causal_per_symbol_min_trailing": {
                    k: v
                    for k, v in dossier["causal_per_symbol_min_trailing"].items()
                    if k != "sample_profiles"
                },
                "disk_z_calibration_audit": dossier["disk_z_calibration_audit"],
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
                        "reentry_loser_blocks",
                        "fast_sell_exits",
                        "unprotected_shares_count",
                        "sim_modules_diagnostics",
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
