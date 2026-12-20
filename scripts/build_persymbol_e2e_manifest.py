#!/usr/bin/env python3
"""Build the unified Per-Symbol 2020-2026 Pre-Wall E2E Strategy Performance Manifest.

Strictly causal pre-wall (<= 2026-10-15), US Equities & US Options only (zero crypto),
paper-only (`paper_only=True`, `live_execution_enabled=False`), zero custom HTML/JS/Plotly.

Unifies all empirical pre-wall sources under `/mnt/z/sota-data` into two atomic outputs:
- `/mnt/z/sota-data/manifests/persymbol_e2e_2020_2026_manifest.json`
- `/mnt/z/sota-data/manifests/persymbol_e2e_2020_2026_rows.parquet`

Post-wall observational Paper Farm TCA (`paper_lane_pa1..pa3.duckdb`) is read in
`read_only=True` mode and kept strictly segregated under `postwall_paper_tca_by_symbol`
with `postwall_observational=True` (never mixed into pre-wall backtest rows).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import sys
import time
from collections.abc import Mapping, Sequence
from datetime import UTC, date, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

import duckdb
import polars as pl

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from tier0_sota import discovery as disc  # noqa: E402
from tier0_sota.conviction import VERIFIED_LEVERAGED_PROXY_MAP  # noqa: E402
from tier0_sota.engine import EXECUTION_VENUE_PROFILES  # noqa: E402
from tier0_sota.live.paper_farm import (  # noqa: E402
    ALPACA_LANE_PROFILES,
    IBKR_PAPER_ACCOUNT,
    preferred_situation_lane_order,
)
from tier0_sota.live.performance import _summarize_tca_fill_details  # noqa: E402
from tier0_sota.live.scanner import (  # noqa: E402
    _calibration_cutoff_fields,
    _validate_strict_fit_manifest,
)
from tier0_sota.provenance import (  # noqa: E402
    SplitConfigV1,
    build_provenance_bundle,
    read_trial_ledger_cumulative_k,
)
from tier0_sota.research import (  # noqa: E402
    CorruptDuckDBEvidence,
    duckdb_runtime_config,
    optional_duckdb_evidence,
    paper_lane_duckdb_config,
)

EXPECTED_RISK_SHA256 = "ad8071dcd4196c4c529c02107114ebfdda6692bc9d7c220031f1b19ea3e4d847"
SCHEMA_VERSION = "tier0.persymbol-e2e-2020-2026-manifest.v1"
PREWALL_CUTOFF_ISO = disc.DISCOVERY_WALL_ISO
H117_STRATEGY_ID = "H117_EXTREME_MOVER_ASYMMETRIC_VOL_TRAIL_CLIMAX_AUTOREVERSE_V1"
H117_REQUIRED_BOOKS: tuple[str, ...] = ("LONG", "SHORT", "COMBINED", "COMBINED_AUTOREVERSE")
H117_CANONICAL_GATES: frozenset[str] = frozenset(
    {
        "1_l1",
        "2_return_positive",
        "3_cpcv_oos_positive",
        "4_dsr_pbo_credible",
        "5_hansen_spa_significant",
        "6_hac_t_stat_significant",
    }
)
COVERAGE_YEARS: tuple[int, ...] = (2020, 2021, 2022, 2023, 2024, 2025, 2026)
YEAR_REGIME_LABELS: dict[int, str] = {
    2020: "2020_COVID_CRASH_REBOUND",
    2021: "2021_GROWTH_PEAK",
    2022: "2022_BEAR_DRAWDOWN",
    2023: "2023_AI_RECOVERY",
    2024: "2024_BULL_EXPANSION",
    2025: "2025_CHOP_ROTATION",
    2026: "2026_PREWALL_LE_1015",
}

DEFAULT_S5_HEADLINE_ARMS: tuple[str, ...] = (
    "B1_AS_TRADED_REPLAYABLE|POP_PAPERLIKE|FIXED|CENTRAL|ETB_ALL",
    "B2_LEAK_FREE_VARIANT|POP_PAPERLIKE|FIXED|CENTRAL|ETB_ALL",
    "B1_AS_TRADED_REPLAYABLE|POP_FULL|FIXED|LOW|ETB_ALL",
)
S5_ARM_DISPLAY_ALIAS: dict[str, str] = {
    "B1_AS_TRADED_REPLAYABLE|POP_PAPERLIKE|FIXED|CENTRAL|ETB_ALL": (
        "B1_PL_FIXED_OHLC_CENTRAL_ETB_ALL"
    ),
    "B2_LEAK_FREE_VARIANT|POP_PAPERLIKE|FIXED|CENTRAL|ETB_ALL": (
        "B2_PL_FIXED_OHLC_CENTRAL_ETB_ALL"
    ),
    "B1_AS_TRADED_REPLAYABLE|POP_FULL|FIXED|LOW|ETB_ALL": "B1_FULL_FIXED_OHLC_LOW_ETB_ALL",
}
S5_ALIAS_TO_CANONICAL: dict[str, str] = {v: k for k, v in S5_ARM_DISPLAY_ALIAS.items()}

_DATE_DIR_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_CRYPTO_PAIR_RE = re.compile(
    r"^(?:BTC|ETH|SOL|DOGE|XRP|ADA|AVAX|DOT|LINK|LTC|SHIB|BNB|MATIC|UNI|ATOM|NEAR|SUI|PEPE)"
    r"(?:[-/]?USD[TC]?|[-/]?PERP)$",
    re.IGNORECASE,
)
_BWF_PREWALL_RE = re.compile(r"^nautilus_prewall_bars_with_fills_([A-Z0-9.\-]+)\.html$")
_BWF_H110_RE = re.compile(r"^nautilus_prewall_h110_bars_with_fills_([A-Z0-9.\-]+)\.html$")
_BWF_BEAR2022_RE = re.compile(r"^nautilus_bear2022_bars_with_fills_([A-Z0-9.\-]+)\.html$")

PARQUET_ROW_SCHEMA: dict[str, pl.DataType] = {
    "symbol": pl.String(),
    "strategy_id": pl.String(),
    "arm_id": pl.String(),
    "leg": pl.String(),
    "year": pl.Int32(),
    "year_regime": pl.String(),
    "prewall_only": pl.Boolean(),
    "postwall_observational": pl.Boolean(),
    "trades_count": pl.Int64(),
    "fills_count": pl.Int64(),
    "wins_count": pl.Int64(),
    "losses_count": pl.Int64(),
    "win_rate": pl.Float64(),
    "gross_pnl_usd": pl.Float64(),
    "net_pnl_usd": pl.Float64(),
    "commissions_usd": pl.Float64(),
    "avg_winner_usd": pl.Float64(),
    "avg_loser_usd": pl.Float64(),
    "payoff_ratio": pl.Float64(),
    "profit_factor": pl.Float64(),
    "expectancy_usd": pl.Float64(),
    "worst_trade_pct": pl.Float64(),
    "stops_attached": pl.Int64(),
    "trailing_ratchets": pl.Int64(),
    "max_lock_tier_max": pl.Int32(),
    "lock_tier_dist_json": pl.String(),
    "exit_cause_dist_json": pl.String(),
    "six_gate_status": pl.String(),
    "six_gate_verdict": pl.String(),
    "l1_markout_bps": pl.Float64(),
    "rth_min_trailing_pct": pl.Float64(),
    "premarket_min_trailing_pct": pl.Float64(),
    "afterhours_min_trailing_pct": pl.Float64(),
    "overnight_min_trailing_pct": pl.Float64(),
    "natr_pct": pl.Float64(),
    "mover_score": pl.Float64(),
    "category": pl.String(),
    "archetype": pl.String(),
    "in_full_prewall_60": pl.Boolean(),
    "in_bear_2022_2023_13": pl.Boolean(),
    "in_calibrated_27": pl.Boolean(),
    "tearsheet_html_url": pl.String(),
    "tearsheet_plotly_json_path": pl.String(),
    "mlflow_experiment_id": pl.String(),
    "mlflow_run_id": pl.String(),
    "mlflow_run_url": pl.String(),
    "notes": pl.String(),
}

PAPER_PROFILE_SCHEMA: dict[str, pl.DataType] = {
    "long_proxy": pl.String(),
    "short_proxy": pl.String(),
    "long_leverage": pl.Float64(),
    "short_leverage": pl.Float64(),
    "leverage": pl.Float64(),
    "max_proxy_leverage": pl.Float64(),
    "assigned_paper_lane": pl.String(),
    "assigned_paper_account": pl.String(),
}

UNIFIED_SUMMARY_SCHEMA: dict[str, pl.DataType] = {
    "symbol": pl.String(),
    "catalog_tier": pl.Int32(),
    "in_core_symbols": pl.Boolean(),
    "in_full_prewall_60": pl.Boolean(),
    "in_bear_2022_2023_13": pl.Boolean(),
    "in_calibrated_27": pl.Boolean(),
    "has_tearsheet": pl.Boolean(),
    "h114_sim_modules_active": pl.Boolean(),
    "h114_sim_modules_list_json": pl.String(),
    "category": pl.String(),
    "archetype": pl.String(),
    "preferred_side": pl.String(),
    "natr_pct": pl.Float64(),
    "mover_score": pl.Float64(),
    "rth_min_trailing_pct": pl.Float64(),
    "premarket_min_trailing_pct": pl.Float64(),
    "afterhours_min_trailing_pct": pl.Float64(),
    "overnight_min_trailing_pct": pl.Float64(),
    "primary_bar_interval": pl.String(),
    "confirmation_bar_interval": pl.String(),
    "atr_period": pl.Int32(),
    "rvol_window_bars": pl.Int32(),
    "r_lock_preset": pl.String(),
    "min_reentry_lock_tier": pl.Int32(),
    "reentry_cooldown_secs": pl.Int32(),
    "adaptive_breakeven_trigger_pct": pl.Float64(),
    "fast_sell_non_noise_reversal_pct": pl.Float64(),
    "spread_bps": pl.Float64(),
    "ultra_liquid_tier": pl.Boolean(),
    "sim_prewall_only": pl.Boolean(),
    "calibration_fit_valid": pl.Boolean(),
    "sim_strategies_count": pl.Int32(),
    "sim_rows_count": pl.Int32(),
    "sim_trades_count": pl.Int64(),
    "sim_fills_count": pl.Int64(),
    "sim_wins_count": pl.Int64(),
    "sim_losses_count": pl.Int64(),
    "sim_win_rate": pl.Float64(),
    "sim_net_pnl_usd": pl.Float64(),
    "sim_gross_pnl_usd": pl.Float64(),
    "sim_commissions_usd": pl.Float64(),
    "sim_profit_factor": pl.Float64(),
    "sim_max_lock_tier_max": pl.Int32(),
    "sim_trailing_ratchets": pl.Int64(),
    "sim_nautilus_60d_net_pnl_usd": pl.Float64(),
    "sim_nautilus_60d_win_rate": pl.Float64(),
    "sim_nautilus_60d_profit_factor": pl.Float64(),
    "paper_postwall_observational": pl.Boolean(),
    "paper_lanes_json": pl.String(),
    "paper_fills_count": pl.Int64(),
    "paper_unique_orders_count": pl.Int64(),
    "paper_mean_is_bps": pl.Float64(),
    "paper_order_mean_is_bps": pl.Float64(),
    "paper_notional_weighted_is_bps": pl.Float64(),
    "paper_p95_is_bps": pl.Float64(),
    "paper_mean_markout_60s_bps": pl.Float64(),
    "paper_total_commission_usd": pl.Float64(),
    "paper_total_borrow_fee_usd": pl.Float64(),
    "paper_supervised_stops_count": pl.Int64(),
    "paper_supervised_stops_rule612_compliant": pl.Boolean(),
    "paper_active_trailed_count": pl.Int32(),
    "paper_active_max_lock_tier": pl.Int32(),
    "paper_fast_sell_armed": pl.Boolean(),
    "tca_parity_strata_count": pl.Int32(),
    "tca_parity_slippage_drift_bps": pl.Float64(),
    "tca_parity_fill_rate_drift": pl.Float64(),
    "tca_parity_within_2x_envelope": pl.Boolean(),
    "tv_staged_tickets_count": pl.Int32(),
    "tv_staged_presets_count": pl.Int32(),
    "tv_movers_rank": pl.Int32(),
    "tv_movers_score": pl.Float64(),
    "tv_movers_rvol": pl.Float64(),
    "tv_darkpool_trf_ratio": pl.Float64(),
    "tv_calibrated_category": pl.String(),
    "live_tier1_has_position": pl.Boolean(),
    "live_tier1_side": pl.String(),
    "live_tier1_qty": pl.Float64(),
    "live_tier1_protected_shares": pl.Float64(),
    "live_tier1_unprotected_shares": pl.Float64(),
    "live_tier1_ext_hours_protected_shares": pl.Float64(),
    "live_tier1_rule_612_compliant": pl.Boolean(),
    "live_tier1_unrealized_pl_usd": pl.Float64(),
    "tearsheet_html_url": pl.String(),
    "tearsheet_plotly_json_url": pl.String(),
    "tearsheet_plotly_json_path": pl.String(),
    "mlflow_run_url": pl.String(),
    **PAPER_PROFILE_SCHEMA,
}


def _resolve_data_root() -> Path:
    default_root = r"Z:\sota-data" if os.name == "nt" else str(Path.home() / "sota-data")
    return Path(os.environ.get("TIER0_DATA_ROOT", "").strip() or default_root)


def verify_risk_kernel_sha256(repo_root: Path = REPO_ROOT) -> str:
    """Fail-closed SHA-256 verification of immutable `src/tier0_sota/risk.py`."""
    risk_path = repo_root / "src" / "tier0_sota" / "risk.py"
    digest = hashlib.sha256(risk_path.read_bytes()).hexdigest()
    if digest != EXPECTED_RISK_SHA256:
        raise RuntimeError(
            f"Immutable risk.py SHA-256 mismatch: expected {EXPECTED_RISK_SHA256}, got {digest}"
        )
    return digest


def is_crypto_symbol(symbol: str) -> bool:
    """Return True iff `symbol` is a crypto pair/ticker (US Equities & Options only)."""
    cleaned = str(symbol or "").strip().upper()
    if not cleaned:
        return False
    if "/" in cleaned or cleaned.endswith(("-USD", "-USDT", "-USDC", "USDT", "USDC", "-PERP")):
        return True
    if cleaned.endswith(".CRYPTO"):
        return True
    return bool(_CRYPTO_PAIR_RE.match(cleaned))


def assert_non_crypto_symbol(symbol: str) -> str:
    """Fail closed if a crypto symbol enters the US Equities & US Options manifest."""
    cleaned = str(symbol or "").strip().upper()
    if not cleaned:
        raise ValueError("Empty symbol is not allowed")
    if is_crypto_symbol(cleaned):
        raise ValueError(f"Crypto symbol refused (US Equities & Options only): {cleaned}")
    return cleaned


def _clean_float(val: Any, digits: int = 6) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        fv = float(val)
    except (TypeError, ValueError):
        return None
    return round(fv, digits) if math.isfinite(fv) else None


def _clean_int(val: Any) -> int | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        return int(val)
    except (TypeError, ValueError):
        return None


def _sanitize_json(obj: Any) -> Any:
    if isinstance(obj, Mapping):
        return {str(k): _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    if isinstance(obj, float):
        return round(obj, 6) if math.isfinite(obj) else None
    return obj


def _write_json_atomic(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(
        json.dumps(_sanitize_json(dict(payload)), indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    os.replace(tmp, path)


def _write_parquet_atomic(path: Path, df: pl.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    df.write_parquet(tmp, compression="zstd")
    os.replace(tmp, path)


def _load_json_safe(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        loaded = json.loads(path.read_text(encoding="utf-8"))
        return dict(loaded) if isinstance(loaded, Mapping) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def _as_dict(val: Any) -> dict[str, Any]:
    return dict(val) if isinstance(val, Mapping) else {}


def _expected_xnys_sessions_by_year(cutoff_date: date) -> dict[int, int]:
    """Compute exact XNYS session counts for 2020..2026 capped at `cutoff_date`."""
    cal = disc.get_xnys_calendar()
    counts: dict[int, int] = {}
    for yr in COVERAGE_YEARS:
        yr_start = date(yr, 1, 1)
        yr_end = min(date(yr, 12, 31), cutoff_date)
        if yr_start > yr_end:
            counts[yr] = 0
            continue
        sessions = cal.sessions_in_range(yr_start.isoformat(), yr_end.isoformat())
        counts[yr] = len(sessions)
    return counts


def _scan_date_partitions(
    root_dir: Path,
    cutoff_date: date,
) -> tuple[dict[int, int], int]:
    """Count YYYY-MM-DD child directories or parquet stems by year strictly <= cutoff_date."""
    by_year: dict[int, set[str]] = {yr: set() for yr in COVERAGE_YEARS}
    postwall_excluded = 0
    if not root_dir.is_dir():
        return {yr: 0 for yr in COVERAGE_YEARS}, 0
    with os.scandir(root_dir) as it:
        for entry in it:
            name = Path(entry.name).stem if entry.is_file() else entry.name
            if not _DATE_DIR_RE.match(name):
                continue
            parsed = date.fromisoformat(name)
            if parsed > cutoff_date:
                postwall_excluded += 1
                continue
            if parsed.year in by_year:
                by_year[parsed.year].add(name)
    return {yr: len(days) for yr, days in by_year.items()}, postwall_excluded


def _scan_orb_symbol_date_partitions(
    root_dir: Path,
    cutoff_date: date,
) -> tuple[dict[int, int], dict[int, int], int]:
    """Scan published-orb/<SYMBOL>/<YYYY-MM-DD>_*.parquet (or date-dir fallback) <= cutoff_date."""
    days_by_year: dict[int, set[str]] = {yr: set() for yr in COVERAGE_YEARS}
    syms_by_year: dict[int, set[str]] = {yr: set() for yr in COVERAGE_YEARS}
    postwall_excluded = 0
    if not root_dir.is_dir():
        empty = {yr: 0 for yr in COVERAGE_YEARS}
        return dict(empty), dict(empty), 0
    with os.scandir(root_dir) as top_it:
        for entry in top_it:
            if not entry.is_dir():
                continue
            if _DATE_DIR_RE.match(entry.name):
                parsed = date.fromisoformat(entry.name)
                if parsed > cutoff_date:
                    postwall_excluded += 1
                    continue
                if parsed.year in days_by_year:
                    days_by_year[parsed.year].add(entry.name)
                continue
            sym = entry.name.strip().upper()
            if not sym or is_crypto_symbol(sym):
                continue
            with os.scandir(entry.path) as sub_it:
                for fentry in sub_it:
                    if not fentry.name.endswith(".parquet"):
                        continue
                    prefix = fentry.name[:10]
                    if not _DATE_DIR_RE.match(prefix):
                        continue
                    parsed = date.fromisoformat(prefix)
                    if parsed > cutoff_date:
                        postwall_excluded += 1
                        continue
                    if parsed.year in days_by_year:
                        days_by_year[parsed.year].add(prefix)
                        syms_by_year[parsed.year].add(sym)
    return (
        {yr: len(days) for yr, days in days_by_year.items()},
        {yr: len(syms) for yr, syms in syms_by_year.items()},
        postwall_excluded,
    )


def _scan_parquet_dates_and_symbols_by_year(
    parquet_path: Path,
    *,
    date_col: str,
    symbol_col: str | None,
    cutoff_date: date,
) -> tuple[dict[int, int], dict[int, int], int]:
    """Lazy-scan a Parquet table for pre-wall date counts & distinct symbol counts per year."""
    empty = {yr: 0 for yr in COVERAGE_YEARS}
    if not parquet_path.is_file():
        return dict(empty), dict(empty), 0
    try:
        lf = pl.scan_parquet(str(parquet_path))
        schema = lf.collect_schema()
        if date_col not in schema.names():
            return dict(empty), dict(empty), 0
        dt_type = schema[date_col]
        if dt_type == pl.Date:
            d_expr = pl.col(date_col)
        elif isinstance(dt_type, pl.Datetime):
            d_expr = pl.col(date_col).dt.date()
        else:
            d_expr = pl.col(date_col).cast(pl.String).str.slice(0, 10).str.to_date("%Y-%m-%d")

        base = lf.select(
            [
                d_expr.alias("_d"),
                *(
                    [pl.col(symbol_col).cast(pl.String).alias("_sym")]
                    if symbol_col and symbol_col in schema.names()
                    else []
                ),
            ]
        ).filter(pl.col("_d").is_not_null())

        post_cnt = int(
            base.filter(pl.col("_d") > pl.lit(cutoff_date))
            .select(pl.len())
            .collect(engine="streaming")
            .item()
            or 0
        )
        pre = base.filter(pl.col("_d") <= pl.lit(cutoff_date)).with_columns(
            pl.col("_d").dt.year().alias("_yr")
        )
        aggs = [pl.col("_d").n_unique().alias("days")]
        if symbol_col and symbol_col in schema.names():
            aggs.append(pl.col("_sym").n_unique().alias("syms"))
        agg_df = pre.group_by("_yr").agg(aggs).collect(engine="streaming")
        days_map = dict(empty)
        syms_map = dict(empty)
        for row in agg_df.iter_rows(named=True):
            yr = int(row["_yr"])
            if yr in days_map:
                days_map[yr] = int(row["days"] or 0)
                if "syms" in row:
                    syms_map[yr] = int(row["syms"] or 0)
        return days_map, syms_map, post_cnt
    except Exception:  # noqa: BLE001
        return dict(empty), dict(empty), 0


def build_coverage_matrix_2020_2026(
    data_root: Path,
    *,
    cutoff_iso: str = PREWALL_CUTOFF_ISO,
) -> list[dict[str, Any]]:
    """Build exact 2020..2026 (<= 2026-10-15) US Equities & US Options data coverage matrix."""
    cutoff_date = disc.assert_pre_wall_date(cutoff_iso)
    expected_sessions = _expected_xnys_sessions_by_year(cutoff_date)

    lake = data_root / "prewall-lake"
    manifests = data_root / "manifests"

    bars_1m_days, bars_1m_post = _scan_date_partitions(
        lake / "alpaca-sip" / "raw" / "bars-1min", cutoff_date
    )
    bear_1m_days, bear_1m_post = _scan_date_partitions(
        lake / "alpaca-sip" / "raw" / "bars-1min-bear-2022-2023", cutoff_date
    )
    core_2020_2021_days, core_2020_2021_post = _scan_date_partitions(
        lake / "alpaca-sip" / "raw" / "bars-1min-2020-2021", cutoff_date
    )
    orb_quotes_days, orb_quotes_syms, orb_post = _scan_orb_symbol_date_partitions(
        lake / "published-orb" / "quotes", cutoff_date
    )
    df10_days, df10_syms, df10_post = _scan_parquet_dates_and_symbols_by_year(
        lake / "derived" / "df10_daily_20d_baselines.parquet",
        date_col="trade_date",
        symbol_col="symbol",
        cutoff_date=cutoff_date,
    )
    alfred_days, alfred_series, _ = _scan_parquet_dates_and_symbols_by_year(
        lake / "public-tables" / "alfred_macro_vintages.parquet",
        date_col="observation_date",
        symbol_col="series_id",
        cutoff_date=cutoff_date,
    )
    sec_filings_days, sec_ciks, _ = _scan_parquet_dates_and_symbols_by_year(
        lake / "derived" / "sec_filings_clean_prewall.parquet",
        date_col="accepted",
        symbol_col="cik",
        cutoff_date=cutoff_date,
    )
    if sum(sec_filings_days.values()) == 0:
        sec_filings_days, sec_ciks, _ = _scan_parquet_dates_and_symbols_by_year(
            lake / "derived" / "sec_filings_clean_prewall.parquet",
            date_col="filed",
            symbol_col="cik",
            cutoff_date=cutoff_date,
        )

    full_cat_man = _load_json_safe(manifests / "nautilus_full_prewall_catalog_manifest.json")
    bear_cat_man = _load_json_safe(manifests / "nautilus_bear_2022_2023_catalog_manifest.json")
    core_2020_man = _load_json_safe(manifests / "prewall_2020_2021_manifest.json")
    sim_cov_man = _load_json_safe(manifests / "sim_backtest_coverage_manifest.json")

    full_cat_syms = int(
        full_cat_man.get("instruments_count") or len(full_cat_man.get("symbols") or []) or 0
    )
    bear_cat_syms = int(
        bear_cat_man.get("instruments_count") or len(bear_cat_man.get("bars_by_symbol") or {}) or 0
    )
    core_2020_syms = int(
        core_2020_man.get("symbols_count")
        or len(core_2020_man.get("symbols") or [])
        or bear_cat_syms
        or 13
    )
    sim_60d_syms = int((sim_cov_man.get("nautilus_catalog") or {}).get("instruments_count") or 0)

    # Check if any historical US options directory exists (honestly 0 B today).
    options_dir = lake / "options-opra"
    options_files = list(options_dir.rglob("*.parquet")) if options_dir.is_dir() else []
    options_bytes = sum(p.stat().st_size for p in options_files) if options_files else 0

    rows: list[dict[str, Any]] = []
    for yr in COVERAGE_YEARS:
        exp_n = expected_sessions[yr]
        full_1m = bars_1m_days[yr]
        bear_1m = bear_1m_days[yr]
        core_2020_1m = core_2020_2021_days[yr]
        orb_n = orb_quotes_days[yr]
        df10_n = df10_days[yr]
        df10_s = df10_syms[yr]

        # Nautilus catalog coverage by year derived from actual catalog manifests & date spans.
        naut_full_present = yr in (2024, 2025, 2026) and full_cat_syms > 0 and full_1m > 0
        naut_bear_present = yr in (2022, 2023) and bear_cat_syms > 0 and bear_1m > 0
        naut_60d_present = yr == 2026 and sim_60d_syms > 0

        if full_1m >= exp_n and exp_n > 0:
            eq_status = "COMPLETE_FULL_UNIVERSE"
            eq_syms_covered = df10_s if df10_s > 0 else full_cat_syms
            eq_gap_summary = (
                "Full US NMS 1m SIP + 60-sym Nautilus catalog complete"
                if orb_n >= exp_n
                else f"Full 1m SIP complete; ORB L1 missing {max(0, exp_n - orb_n)} sessions"
            )
            eq_backfill = "NONE_REQUIRED_FOR_1M_EQUITIES"
        elif bear_1m > 0:
            eq_status = "PARTIAL_CORE_13_ONLY"
            eq_syms_covered = bear_cat_syms or 13
            eq_gap_summary = (
                f"Core {eq_syms_covered} symbols 1m SIP + Nautilus catalog present "
                f"({bear_1m}/{exp_n} sessions); missing remaining 47/60 extreme movers, "
                "full-universe 1m, df10 baselines, and L1 quotes"
            )
            eq_backfill = "Alpaca SIP (alpaca-py StockHistoricalDataClient via fnox --profile data)"
        elif core_2020_1m > 0:
            eq_status = "PARTIAL_CORE_13_ONLY"
            eq_syms_covered = core_2020_syms
            eq_gap_summary = (
                f"Core {eq_syms_covered} symbols 1m SIP raw backfilled "
                f"({core_2020_1m}/{exp_n} sessions); missing remaining 47/60 extreme movers, "
                "Nautilus catalog build, df10 baselines, and L1 quotes"
            )
            eq_backfill = "Alpaca SIP (alpaca-py StockHistoricalDataClient via fnox --profile data)"
        else:
            eq_status = "MISSING"
            eq_syms_covered = 0
            eq_gap_summary = (
                f"0/{exp_n} US Equity 1m/daily bars, 0 L1 quotes, 0 Nautilus catalog bars "
                "(only ALFRED macro + SEC float/shares present)"
            )
            eq_backfill = "Alpaca SIP (alpaca-py StockHistoricalDataClient via fnox --profile data)"

        rows.append(
            {
                "year": yr,
                "year_regime": YEAR_REGIME_LABELS[yr],
                "prewall_cutoff_iso": cutoff_date.isoformat(),
                "xnys_sessions_expected": exp_n,
                "bars_1min_full_universe_sessions": full_1m,
                "bars_1min_bear_core_sessions": bear_1m,
                "bars_1min_core_2020_2021_sessions": core_2020_1m,
                "orb_l1_quotes_sessions": orb_n,
                "orb_l1_unique_symbols": orb_quotes_syms[yr],
                "df10_daily_baselines_sessions": df10_n,
                "df10_unique_symbols": df10_s,
                "alfred_macro_days": alfred_days[yr],
                "alfred_macro_series_count": alfred_series[yr],
                "sec_filings_days": sec_filings_days[yr],
                "sec_filings_ciks": sec_ciks[yr],
                "nautilus_catalog_symbols": (
                    full_cat_syms
                    if naut_full_present
                    else (
                        bear_cat_syms
                        if naut_bear_present
                        else (sim_60d_syms if naut_60d_present else 0)
                    )
                ),
                "nautilus_catalog_source": (
                    "nautilus-catalog-full-prewall"
                    if naut_full_present
                    else (
                        "nautilus-catalog-bear-2022-2023"
                        if naut_bear_present
                        else ("nautilus-catalog" if naut_60d_present else "NONE")
                    )
                ),
                "equities_1m_status": eq_status,
                "equities_symbols_covered": eq_syms_covered,
                "equities_gap_summary": eq_gap_summary,
                "equities_backfill_provider": eq_backfill,
                "options_opra_status": "PRESENT" if options_bytes > 0 else "MISSING",
                "options_opra_bytes": options_bytes,
                "options_backfill_provider": (
                    "ORATS (Phase 1) or Databento OPRA (Phase 3) — not configured in fnox"
                ),
                "postwall_dates_excluded_total": (
                    bars_1m_post + bear_1m_post + core_2020_2021_post + orb_post + df10_post
                ),
            }
        )
    return rows


def _resolve_s5_run_dir(data_root: Path, s5_run_dir: Path | None = None) -> Path | None:
    if s5_run_dir is not None:
        return s5_run_dir if s5_run_dir.is_dir() else None
    candidates = sorted(data_root.glob("research-runs/paper-rule-replay/*/*/baseline/days"))
    if not candidates:
        return None
    # Prefer the run directory with the most day partitions (deterministic tie-break by path).
    best_days = max(candidates, key=lambda p: (sum(1 for d in p.iterdir() if d.is_dir()), str(p)))
    return best_days.parent.parent


def aggregate_s5_paper_rule_replay_rows(
    data_root: Path,
    *,
    s5_run_dir: Path | None = None,
    arm_keys: Sequence[str] = DEFAULT_S5_HEADLINE_ARMS,
    cutoff_iso: str = PREWALL_CUTOFF_ISO,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Aggregate S5 PAPER_RULE_REPLAY_V1 per-symbol × arm × leg × year via lazy Polars."""
    cutoff_date = disc.assert_pre_wall_date(cutoff_iso)
    resolved_run = _resolve_s5_run_dir(data_root, s5_run_dir=s5_run_dir)
    if resolved_run is None:
        return [], {"available": False, "run_dir": None, "files_scanned": 0, "rows_aggregated": 0}

    days_root = resolved_run / "baseline" / "days"
    if not days_root.is_dir():
        return [], {
            "available": False,
            "run_dir": str(resolved_run),
            "files_scanned": 0,
            "rows_aggregated": 0,
        }

    # Resolve canonical arm keys & corresponding population parquet filename suffixes.
    canonical_arms: list[str] = []
    pop_globs: set[str] = set()
    for raw_arm in arm_keys:
        canon = S5_ALIAS_TO_CANONICAL.get(raw_arm, raw_arm)
        canonical_arms.append(canon)
        parts = canon.split("|")
        if len(parts) >= 2:
            pop_globs.add(f"{parts[0]}__{parts[1]}.parquet")

    parquet_files: list[Path] = []
    for day_dir in sorted(days_root.iterdir()):
        if not day_dir.is_dir() or not _DATE_DIR_RE.match(day_dir.name):
            continue
        day_val = date.fromisoformat(day_dir.name)
        if day_val > cutoff_date:
            raise disc.PreWallViolationError(
                f"S5 paper-rule-replay directory {day_dir} exceeds pre-wall cutoff {cutoff_date}"
            )
        if pop_globs:
            for fname in sorted(pop_globs):
                cand = day_dir / fname
                if cand.is_file():
                    parquet_files.append(cand)
        else:
            parquet_files.extend(sorted(day_dir.glob("*.parquet")))

    if not parquet_files:
        return [], {
            "available": False,
            "run_dir": str(resolved_run),
            "files_scanned": 0,
            "rows_aggregated": 0,
        }

    lf = pl.scan_parquet([str(p) for p in parquet_files])
    schema = lf.collect_schema()
    needed = [
        "day",
        "arm_key",
        "symbol",
        "leg",
        "gross_pnl",
        "commissions",
        "net_pnl",
        "max_lock_tier",
        "exit_cause",
        "entry_px",
        "qty",
    ]
    missing_cols = [c for c in needed if c not in schema.names()]
    if missing_cols:
        raise ValueError(f"S5 parquet missing required columns: {missing_cols}")

    base = lf.select(needed).with_columns(
        [
            pl.col("day").cast(pl.Date),
            pl.col("symbol").cast(pl.String).str.strip_chars().str.to_uppercase(),
            pl.col("leg").cast(pl.String).str.strip_chars().str.to_uppercase(),
            pl.col("arm_key").cast(pl.String).str.strip_chars(),
            pl.col("exit_cause").cast(pl.String).fill_null("UNKNOWN"),
            pl.col("gross_pnl").cast(pl.Float64),
            pl.col("commissions").cast(pl.Float64),
            pl.col("net_pnl").cast(pl.Float64),
            pl.col("entry_px").cast(pl.Float64),
            pl.col("qty").cast(pl.Float64),
            pl.col("max_lock_tier").cast(pl.Int32).fill_null(0),
        ]
    )

    # Strict PIT fail-closed check on actual row dates.
    max_day_val = base.select(pl.col("day").max()).collect(engine="streaming").item()
    if isinstance(max_day_val, date) and max_day_val > cutoff_date:
        raise disc.PreWallViolationError(
            f"S5 paper-rule-replay contains post-wall trade date {max_day_val} > {cutoff_date}"
        )

    filtered = base.filter(pl.col("arm_key").is_in(canonical_arms)).with_columns(
        [
            pl.col("day").dt.year().cast(pl.Int32).alias("year"),
            (
                pl.when((pl.col("entry_px") > 0.0) & (pl.col("qty").abs() > 0.0))
                .then((pl.col("net_pnl") / (pl.col("entry_px") * pl.col("qty").abs())) * 100.0)
                .otherwise(None)
            ).alias("trade_ret_pct"),
        ]
    )

    agg_df = (
        filtered.group_by(["symbol", "arm_key", "leg", "year"])
        .agg(
            [
                pl.len().cast(pl.Int64).alias("trades_count"),
                (pl.col("net_pnl") > 0.0).sum().cast(pl.Int64).alias("wins_count"),
                (pl.col("net_pnl") <= 0.0).sum().cast(pl.Int64).alias("losses_count"),
                pl.col("gross_pnl").sum().alias("gross_pnl_usd"),
                pl.col("net_pnl").sum().alias("net_pnl_usd"),
                pl.col("commissions").sum().alias("commissions_usd"),
                pl.col("net_pnl").filter(pl.col("net_pnl") > 0.0).mean().alias("avg_winner_usd"),
                pl.col("net_pnl").filter(pl.col("net_pnl") <= 0.0).mean().alias("avg_loser_usd"),
                pl.col("net_pnl").filter(pl.col("net_pnl") > 0.0).sum().alias("sum_wins_usd"),
                pl.col("net_pnl").filter(pl.col("net_pnl") <= 0.0).sum().alias("sum_losses_usd"),
                pl.col("trade_ret_pct").min().alias("worst_trade_pct"),
                pl.col("max_lock_tier").max().cast(pl.Int32).alias("max_lock_tier_max"),
                (pl.col("max_lock_tier") == 0).sum().cast(pl.Int64).alias("lt_0"),
                (pl.col("max_lock_tier") == 1).sum().cast(pl.Int64).alias("lt_1"),
                (pl.col("max_lock_tier") == 2).sum().cast(pl.Int64).alias("lt_2"),
                (pl.col("max_lock_tier") == 3).sum().cast(pl.Int64).alias("lt_3"),
                (pl.col("max_lock_tier") >= 4).sum().cast(pl.Int64).alias("lt_4"),
                (pl.col("exit_cause") == "NN_TRAIL").sum().cast(pl.Int64).alias("ex_nn_trail"),
                (pl.col("exit_cause") == "KERNEL_STOP").sum().cast(pl.Int64).alias("ex_kernel"),
                (pl.col("exit_cause") == "FLIP_FLATTEN").sum().cast(pl.Int64).alias("ex_flip"),
                (pl.col("exit_cause") == "EOD_FLATTEN").sum().cast(pl.Int64).alias("ex_eod"),
            ]
        )
        .sort(["symbol", "arm_key", "year", "leg"])
        .collect(engine="streaming")
    )

    out_rows: list[dict[str, Any]] = []
    for r in agg_df.iter_rows(named=True):
        sym = assert_non_crypto_symbol(str(r["symbol"]))
        yr = int(r["year"])
        trades = int(r["trades_count"] or 0)
        wins = int(r["wins_count"] or 0)
        losses = int(r["losses_count"] or 0)
        avg_w = _clean_float(r["avg_winner_usd"], 4)
        avg_l = _clean_float(r["avg_loser_usd"], 4)
        sum_w = _clean_float(r["sum_wins_usd"], 4) or 0.0
        sum_l = abs(_clean_float(r["sum_losses_usd"], 4) or 0.0)
        net_pnl = _clean_float(r["net_pnl_usd"], 4)
        payoff = (
            round(avg_w / abs(avg_l), 4)
            if avg_w is not None and avg_l is not None and abs(avg_l) > 1e-9
            else None
        )
        pf = round(sum_w / sum_l, 4) if sum_w > 0.0 and sum_l > 1e-9 else None
        arm_canon = str(r["arm_key"])
        arm_alias = S5_ARM_DISPLAY_ALIAS.get(arm_canon, arm_canon)
        lt_dist = {
            "0": int(r["lt_0"] or 0),
            "1": int(r["lt_1"] or 0),
            "2": int(r["lt_2"] or 0),
            "3": int(r["lt_3"] or 0),
            "4": int(r["lt_4"] or 0),
        }
        ex_dist = {
            "NN_TRAIL": int(r["ex_nn_trail"] or 0),
            "KERNEL_STOP": int(r["ex_kernel"] or 0),
            "FLIP_FLATTEN": int(r["ex_flip"] or 0),
            "EOD_FLATTEN": int(r["ex_eod"] or 0),
        }
        out_rows.append(
            {
                "symbol": sym,
                "strategy_id": "S5_PAPER_RULE_REPLAY_V1",
                "arm_id": arm_alias,
                "leg": str(r["leg"]),
                "year": yr,
                "year_regime": YEAR_REGIME_LABELS.get(yr, f"{yr}_PREWALL"),
                "prewall_only": True,
                "postwall_observational": False,
                "trades_count": trades,
                "fills_count": trades * 2,
                "wins_count": wins,
                "losses_count": losses,
                "win_rate": round(wins / trades, 6) if trades > 0 else None,
                "gross_pnl_usd": _clean_float(r["gross_pnl_usd"], 4),
                "net_pnl_usd": net_pnl,
                "commissions_usd": _clean_float(r["commissions_usd"], 4),
                "avg_winner_usd": avg_w,
                "avg_loser_usd": avg_l,
                "payoff_ratio": payoff,
                "profit_factor": pf,
                "expectancy_usd": round(net_pnl / trades, 4)
                if net_pnl is not None and trades > 0
                else None,
                "worst_trade_pct": _clean_float(r["worst_trade_pct"], 4),
                "stops_attached": trades,
                "trailing_ratchets": None,
                "max_lock_tier_max": _clean_int(r["max_lock_tier_max"]),
                "lock_tier_dist_json": json.dumps(lt_dist, sort_keys=True),
                "exit_cause_dist_json": json.dumps(ex_dist, sort_keys=True),
                "six_gate_status": "S5_SEALED_PREWALL",
                "six_gate_verdict": "DIAGNOSTIC_UNPROMOTED",
                "l1_markout_bps": None,
                "notes": f"canonical_arm={arm_canon}",
            }
        )

    meta = {
        "available": True,
        "run_dir": str(resolved_run),
        "files_scanned": len(parquet_files),
        "arms_included": [S5_ARM_DISPLAY_ALIAS.get(a, a) for a in canonical_arms],
        "rows_aggregated": len(out_rows),
        "unique_symbols": len({row["symbol"] for row in out_rows}),
        "max_trade_date": max_day_val.isoformat() if isinstance(max_day_val, date) else None,
    }
    return out_rows, meta


def _inspect_calibration_json_strict_fit(
    manifests: Path,
) -> tuple[Path | None, dict[str, Any] | None, bool, str | None]:
    """Validate the primary/fallback calibration JSON manifest against strict FIT <= 2026-10-01."""
    for name in (
        "historical_extreme_mover_calibration_manifest.json",
        "prewall_early_mover_calibration_manifest.json",
    ):
        cand = manifests / name
        if not cand.is_file():
            continue
        try:
            raw = json.loads(cand.read_text(encoding="utf-8"))
        except (OSError, ValueError, TypeError):
            reason = "unreadable_or_invalid_json"
            print(
                f"[WARN] Refusing calibration JSON {cand} (strict FIT failed: {reason})",
                file=sys.stderr,
            )
            return cand, None, False, reason
        if not isinstance(raw, Mapping):
            reason = "non_object_manifest"
            print(
                f"[WARN] Refusing calibration JSON {cand} (strict FIT failed: {reason})",
                file=sys.stderr,
            )
            return cand, None, False, reason
        ok_fit, _, reject_reason = _validate_strict_fit_manifest(
            raw,
            cutoff_fields=_calibration_cutoff_fields(raw),
            require_split_bounds=False,
        )
        if ok_fit:
            return cand, dict(raw), True, None
        reason = reject_reason or "invalid_or_postwall_date:missing"
        print(
            f"[WARN] Refusing calibration JSON {cand} (strict FIT failed: {reason})",
            file=sys.stderr,
        )
        return cand, None, False, reason
    return None, None, True, None


def _load_per_symbol_trailing_and_catalog_with_status(
    data_root: Path,
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    """Join strict-FIT calibrated trailing floors (DuckDB/JSON) + full-prewall 60 + bear-2022 13."""
    manifests = data_root / "manifests"
    info: dict[str, dict[str, Any]] = {}

    def _entry(sym: str) -> dict[str, Any]:
        s = assert_non_crypto_symbol(sym)
        return info.setdefault(
            s,
            {
                "symbol": s,
                "category": None,
                "archetype": None,
                "preferred_side": None,
                "natr_pct": None,
                "mover_score": None,
                "rth_min_trailing_pct": None,
                "premarket_min_trailing_pct": None,
                "afterhours_min_trailing_pct": None,
                "overnight_min_trailing_pct": None,
                "indicator_interval_profile": None,
                "in_full_prewall_60": False,
                "in_bear_2022_2023_13": False,
                "in_calibrated_27": False,
            },
        )

    # 1. Calibrated trailing floors & indicator profiles from DuckDB (read-only) with JSON fallback,
    #    gated fail-closed by `_validate_strict_fit_manifest` (strict FIT <= 2026-10-01).
    cal_loaded = False
    _, valid_cal_json, cal_fit_valid, cal_rejected_reason = _inspect_calibration_json_strict_fit(
        manifests
    )
    cal_db = manifests / "historical_extreme_mover_calibration.duckdb"
    if cal_fit_valid and cal_db.is_file():
        cfg = duckdb_runtime_config(preserve_insertion_order=True)
        q_rows: list[tuple[Any, ...]] = []
        ind_rows: list[tuple[Any, ...]] = []
        try:
            with (
                optional_duckdb_evidence(cal_db),
                duckdb.connect(str(cal_db), read_only=True, config=dict(cfg)) as con,
            ):
                tables = {str(r[0]) for r in con.execute("SHOW TABLES").fetchall()}
                db_fit_ok = True
                if "calibration_runs" in tables:
                    run_cols = {
                        str(r[1])
                        for r in con.execute("PRAGMA table_info('calibration_runs')").fetchall()
                    }
                    sel_cols = ["prewall_wall_date"]
                    if "fit_cutoff_iso" in run_cols:
                        sel_cols.append("fit_cutoff_iso")
                    db_fit_doc: dict[str, Any] = {}
                    order_clause = (
                        " ORDER BY snapshot_seq DESC" if "snapshot_seq" in run_cols else ""
                    )
                    run_rows = con.execute(
                        f"SELECT {', '.join(sel_cols)} FROM calibration_runs{order_clause}"  # noqa: S608 - fixed allowlisted column names
                    ).fetchall()
                    if run_rows:
                        latest_run = run_rows[0] if order_clause else run_rows[-1]
                        for col_name, col_val in zip(sel_cols, latest_run, strict=True):
                            if col_val is not None and str(col_val).strip():
                                db_fit_doc[col_name] = str(col_val).strip()
                    if (
                        "fit_cutoff_iso" not in db_fit_doc
                        and valid_cal_json is not None
                        and valid_cal_json.get("fit_cutoff_iso") is not None
                    ):
                        db_fit_doc["fit_cutoff_iso"] = valid_cal_json["fit_cutoff_iso"]
                    if "early_detection_latency" in tables:
                        lat_row = con.execute(
                            """
                            SELECT MAX(trade_date)
                            FROM early_detection_latency
                            WHERE COALESCE(scope, '') NOT IN (
                                'postwall_observational',
                                'postwall_observational_current_week'
                            )
                            """
                        ).fetchone()
                        if (
                            lat_row is not None
                            and lat_row[0] is not None
                            and str(lat_row[0]).strip()
                        ):
                            db_fit_doc["max_trade_date"] = str(lat_row[0]).strip()
                    ok_db, _, db_reject = _validate_strict_fit_manifest(
                        db_fit_doc,
                        cutoff_fields=_calibration_cutoff_fields(db_fit_doc),
                        require_split_bounds=False,
                    )
                    if not ok_db:
                        db_fit_ok = False
                        cal_fit_valid = False
                        cal_rejected_reason = db_reject or "invalid_or_postwall_date:missing"
                        print(
                            f"[WARN] Refusing calibration DuckDB {cal_db} "
                            f"(strict FIT failed: {cal_rejected_reason})",
                            file=sys.stderr,
                        )
                if db_fit_ok:
                    mt_source = (
                        "latest_per_symbol_min_trailing"
                        if "latest_per_symbol_min_trailing" in tables
                        else "per_symbol_min_trailing"
                    )
                    q_rows = con.execute(
                        f"""
                        SELECT symbol, category, archetype, preferred_side, natr_pct,
                               rth_min_trailing_pct, premarket_min_trailing_pct,
                               afterhours_min_trailing_pct, overnight_min_trailing_pct
                        FROM {mt_source}
                        """  # noqa: S608 - fixed allowlisted view/table name
                    ).fetchall()
                    ind_source = (
                        "latest_per_symbol_indicator_profiles"
                        if "latest_per_symbol_indicator_profiles" in tables
                        else (
                            "per_symbol_indicator_profiles"
                            if "per_symbol_indicator_profiles" in tables
                            else None
                        )
                    )
                    if ind_source is not None:
                        ind_rows = con.execute(
                            f"""
                            SELECT symbol, primary_bar_interval, confirmation_bar_interval,
                                   atr_period, rvol_window_bars, r_lock_preset,
                                   min_reentry_lock_tier, reentry_cooldown_secs,
                                   rth_min_trailing_pct, adaptive_breakeven_trigger_pct,
                                   fast_sell_non_noise_reversal_pct, spread_bps, ultra_liquid_tier
                            FROM {ind_source}
                            """  # noqa: S608 - fixed allowlisted view/table name
                        ).fetchall()
        except CorruptDuckDBEvidence as exc:
            print(f"[WARN] Skipping unreadable optional DuckDB {cal_db}: {exc}", file=sys.stderr)
            q_rows, ind_rows = [], []
        for row in q_rows:
            sym = str(row[0] or "").strip().upper()
            if not sym or is_crypto_symbol(sym):
                continue
            rec = _entry(sym)
            rec["category"] = str(row[1]) if row[1] is not None else None
            rec["archetype"] = str(row[2]) if row[2] is not None else None
            rec["preferred_side"] = str(row[3]) if row[3] is not None else None
            rec["raw_natr_pct"] = _clean_float(row[4], 12)
            rec["natr_pct"] = _clean_float(row[4], 6)
            rec["rth_min_trailing_pct"] = _clean_float(row[5], 6)
            rec["premarket_min_trailing_pct"] = _clean_float(row[6], 6)
            rec["afterhours_min_trailing_pct"] = _clean_float(row[7], 6)
            rec["overnight_min_trailing_pct"] = _clean_float(row[8], 6)
            rec["in_calibrated_27"] = True
        for irow in ind_rows:
            sym = str(irow[0] or "").strip().upper()
            if not sym or is_crypto_symbol(sym):
                continue
            rec = _entry(sym)
            rec["indicator_interval_profile"] = {
                "primary_bar_interval": str(irow[1]) if irow[1] is not None else "1m",
                "confirmation_bar_interval": str(irow[2]) if irow[2] is not None else "5m",
                "atr_period": _clean_int(irow[3]),
                "rvol_window_bars": _clean_int(irow[4]),
                "r_lock_preset": str(irow[5]) if irow[5] is not None else None,
                "min_reentry_lock_tier": _clean_int(irow[6]),
                "reentry_cooldown_secs": _clean_int(irow[7]),
                "rth_min_trailing_pct": _clean_float(irow[8], 6),
                "adaptive_breakeven_trigger_pct": _clean_float(irow[9], 6),
                "fast_sell_non_noise_reversal_pct": _clean_float(irow[10], 6),
                "spread_bps": _clean_float(irow[11], 4),
                "ultra_liquid_tier": bool(irow[12]) if irow[12] is not None else False,
            }
        cal_loaded = len(q_rows) > 0

    if not cal_loaded and cal_fit_valid and valid_cal_json is not None:
        ind_map_json = _as_dict(valid_cal_json.get("per_symbol_indicator_interval_profiles"))
        for item in valid_cal_json.get("per_symbol_min_trailing_floor") or []:
            if not isinstance(item, Mapping):
                continue
            sym = str(item.get("symbol") or "").strip().upper()
            if not sym or is_crypto_symbol(sym):
                continue
            rec = _entry(sym)
            rec["category"] = str(item["category"]) if item.get("category") else None
            rec["archetype"] = str(item["archetype"]) if item.get("archetype") else None
            rec["preferred_side"] = (
                str(item["preferred_side"]) if item.get("preferred_side") else None
            )
            rec["raw_natr_pct"] = _clean_float(item.get("natr_pct"), 12)
            rec["natr_pct"] = _clean_float(item.get("natr_pct"), 6)
            rec["rth_min_trailing_pct"] = _clean_float(item.get("rth_min_trailing_pct"), 6)
            rec["premarket_min_trailing_pct"] = _clean_float(
                item.get("premarket_min_trailing_pct"), 6
            )
            rec["afterhours_min_trailing_pct"] = _clean_float(
                item.get("afterhours_min_trailing_pct"), 6
            )
            rec["overnight_min_trailing_pct"] = _clean_float(
                item.get("overnight_min_trailing_pct"), 6
            )
            raw_ip = item.get("indicator_interval_profile") or ind_map_json.get(sym)
            if isinstance(raw_ip, Mapping):
                rec["indicator_interval_profile"] = dict(raw_ip)
            rec["in_calibrated_27"] = True
        cal_loaded = any(rec.get("in_calibrated_27") for rec in info.values())

    # 2. Full pre-wall 60-symbol catalog manifest + mover scores.
    full_cat = _load_json_safe(manifests / "nautilus_full_prewall_catalog_manifest.json")
    for raw_s in full_cat.get("symbols") or []:
        sym = str(raw_s or "").strip().upper()
        if sym and not is_crypto_symbol(sym):
            _entry(sym)["in_full_prewall_60"] = True
    for item in full_cat.get("ranked_extreme_mover_metrics") or []:
        if not isinstance(item, Mapping):
            continue
        sym = str(item.get("symbol") or "").strip().upper()
        if not sym or is_crypto_symbol(sym):
            continue
        rec = _entry(sym)
        rec["in_full_prewall_60"] = True
        rec["mover_score"] = _clean_float(item.get("mover_score"), 4)

    # 3. Bear 2022-2023 13-symbol catalog manifest.
    bear_cat = _load_json_safe(manifests / "nautilus_bear_2022_2023_catalog_manifest.json")
    for raw_s in bear_cat.get("bars_by_symbol") or {}:
        sym = str(raw_s or "").strip().upper()
        if sym and not is_crypto_symbol(sym):
            _entry(sym)["in_bear_2022_2023_13"] = True

    status: dict[str, Any] = {
        "calibration_fit_valid": cal_fit_valid,
        "calibration_loaded": cal_loaded,
        "calibration_rejected_reason": cal_rejected_reason,
    }
    return info, status


def load_per_symbol_trailing_and_catalog(data_root: Path) -> dict[str, dict[str, Any]]:
    """Join calibrated trailing floors (DuckDB/JSON) + full-prewall 60 + bear-2022 13 catalogs."""
    info, _ = _load_per_symbol_trailing_and_catalog_with_status(data_root)
    return info


def _decimal_or_zero(val: Any) -> Decimal:
    if val is None or isinstance(val, bool):
        return Decimal("0")
    try:
        fv = float(val)
    except (TypeError, ValueError):
        return Decimal("0")
    if not math.isfinite(fv):
        return Decimal("0")
    return Decimal(str(val))


def load_postwall_paper_tca_by_symbol(data_root: Path) -> dict[str, dict[str, Any]]:
    """Read live paper TCA & supervised stops per symbol (strictly postwall_observational)."""
    manifests = data_root / "manifests"
    agg: dict[str, dict[str, Any]] = {}
    stops_agg: dict[str, dict[str, Any]] = {}

    cfg: dict[str, str] | None = None
    for lane_num, db_name in (
        ("PA1", "paper_lane_pa1.duckdb"),
        ("PA2", "paper_lane_pa2.duckdb"),
        ("PA3", "paper_lane_pa3.duckdb"),
    ):
        db_path = manifests / db_name
        if not db_path.is_file():
            continue
        if cfg is None:
            cfg = paper_lane_duckdb_config()
        try:
            with (
                optional_duckdb_evidence(db_path),
                duckdb.connect(str(db_path), read_only=True, config=dict(cfg)) as con,
            ):
                raw_fills = []
                stop_rows = []
                tables = {r[0] for r in con.execute("SHOW TABLES").fetchall()}
                if "paper_tca_fills" in tables:
                    cols = {str(r[0]) for r in con.execute("DESCRIBE paper_tca_fills").fetchall()}
                    acct_sel = "account" if "account" in cols else f"'{lane_num}' AS account"
                    oid_sel = (
                        "broker_order_id"
                        if "broker_order_id" in cols
                        else "CAST(rowid AS VARCHAR) AS broker_order_id"
                    )
                    qty_sel = "filled_qty" if "filled_qty" in cols else "1.0 AS filled_qty"
                    px_sel = "fill_price" if "fill_price" in cols else "0.0 AS fill_price"
                    exec_sel = (
                        "execution_bps" if "execution_bps" in cols else "0.0 AS execution_bps"
                    )
                    delay_sel = "delay_bps" if "delay_bps" in cols else "0.0 AS delay_bps"
                    raw_fills = con.execute(
                        f"""
                        SELECT upper(symbol) AS sym,
                               {acct_sel},
                               {oid_sel},
                               {qty_sel},
                               {px_sel},
                               implementation_shortfall_bps,
                               markout_60s_bps,
                               total_net_cost_bps,
                               COALESCE(commission_usd, 0.0) AS comm_usd,
                               COALESCE(borrow_fee_usd, 0.0) AS borrow_usd,
                               {exec_sel},
                               {delay_sel},
                               ts_utc
                        FROM paper_tca_fills
                        WHERE symbol IS NOT NULL AND trim(symbol) <> ''
                        """  # noqa: S608 - fixed allowlisted column names
                    ).fetchall()
                if "paper_supervised_stops" in tables:
                    stop_rows = con.execute(
                        """
                        SELECT upper(symbol) AS sym,
                               broker_order_id,
                               session,
                               protective_stop_mode,
                               collar_bps,
                               max_loss_pct,
                               status
                        FROM paper_supervised_stops
                        WHERE symbol IS NOT NULL AND trim(symbol) <> ''
                        """
                    ).fetchall()
        except CorruptDuckDBEvidence as exc:
            print(f"[WARN] Skipping unreadable optional DuckDB {db_path}: {exc}", file=sys.stderr)
            continue

        for row in raw_fills:
            sym = str(row[0] or "").strip().upper()
            if not sym or is_crypto_symbol(sym):
                continue
            is_val = _clean_float(row[5], 6)
            if is_val is None:
                continue
            cur = agg.setdefault(
                sym,
                {
                    "symbol": sym,
                    "lanes": set(),
                    "is_vals": [],
                    "mk60_vals": [],
                    "net_vals": [],
                    "fill_details": [],
                    "total_commission_usd": 0.0,
                    "total_borrow_fee_usd": 0.0,
                    "first_fill_utc": None,
                    "last_fill_utc": None,
                },
            )
            cur["lanes"].add(lane_num)
            cur["is_vals"].append(is_val)
            mk_val = _clean_float(row[6], 6)
            if mk_val is not None:
                cur["mk60_vals"].append(mk_val)
            nc_val = _clean_float(row[7], 6)
            if nc_val is not None:
                cur["net_vals"].append(nc_val)
            cur["total_commission_usd"] += float(row[8] or 0.0)
            cur["total_borrow_fee_usd"] += float(row[9] or 0.0)
            first_s = str(row[12]) if row[12] is not None else None
            if first_s:
                if cur["first_fill_utc"] is None or first_s < cur["first_fill_utc"]:
                    cur["first_fill_utc"] = first_s
                if cur["last_fill_utc"] is None or first_s > cur["last_fill_utc"]:
                    cur["last_fill_utc"] = first_s
            cur["fill_details"].append(
                {
                    "account": str(row[1] or lane_num),
                    "broker_order_id": str(row[2] or ""),
                    "filled_qty": _decimal_or_zero(row[3]) or Decimal("1"),
                    "fill_price": _decimal_or_zero(row[4]),
                    "execution_bps": _decimal_or_zero(row[10]),
                    "delay_bps": _decimal_or_zero(row[11]),
                    "is_bps": _decimal_or_zero(row[5]),
                }
            )

        for srow in stop_rows:
            sym = str(srow[0] or "").strip().upper()
            if not sym or is_crypto_symbol(sym):
                continue
            scur = stops_agg.setdefault(
                sym,
                {
                    "stops_count": 0,
                    "order_ids": set(),
                    "sessions": set(),
                    "collared_count": 0,
                    "statuses": set(),
                    "max_loss_pcts": [],
                },
            )
            scur["stops_count"] += 1
            if srow[1] is not None and str(srow[1]).strip():
                scur["order_ids"].add(str(srow[1]).strip())
            if srow[2] is not None and str(srow[2]).strip():
                scur["sessions"].add(str(srow[2]).strip().upper())
            mode = str(srow[3] or "").strip().upper()
            if "COLLARED" in mode or "STOP_LIMIT" in mode:
                scur["collared_count"] += 1
            ml_pct = _clean_float(srow[5], 6)
            if ml_pct is not None:
                scur["max_loss_pcts"].append(ml_pct)
            if srow[6] is not None and str(srow[6]).strip():
                scur["statuses"].add(str(srow[6]).strip().upper())

    final: dict[str, dict[str, Any]] = {}
    for sym in sorted(set(agg) | set(stops_agg)):
        cur = agg.get(sym)
        scur = stops_agg.get(sym)
        if cur is not None:
            is_vals: list[float] = cur["is_vals"]
            n = len(is_vals)
            sorted_is = sorted(is_vals)
            if n == 1:
                p95_is: float | None = round(sorted_is[0], 4)
            elif n > 1:
                pos = 0.95 * (n - 1)
                lo = int(pos)
                hi = min(lo + 1, n - 1)
                p95_is = round(sorted_is[lo] + (sorted_is[hi] - sorted_is[lo]) * (pos - lo), 4)
            else:
                p95_is = None
            perold = _summarize_tca_fill_details(cur["fill_details"])
            mk_vals: list[float] = cur["mk60_vals"]
            nc_vals: list[float] = cur["net_vals"]
            entry: dict[str, Any] = {
                "symbol": sym,
                "postwall_observational": True,
                "segregated_from_prewall": True,
                "lanes": sorted(cur["lanes"]),
                "fills_count": n,
                "unique_orders_count": int(perold["unique_orders_count"]),
                "mean_is_bps": round(sum(is_vals) / n, 4) if n > 0 else None,
                "order_mean_is_bps": _clean_float(perold["order_mean_is_bps"], 4),
                "notional_weighted_is_bps": _clean_float(perold["notional_weighted_is_bps"], 4),
                "liquid_ge10_orders_count": int(perold["liquid_ge10_orders_count"]),
                "liquid_ge10_order_mean_is_bps": (
                    _clean_float(perold["liquid_ge10_order_mean_is_bps"], 4)
                    if int(perold["liquid_ge10_orders_count"]) > 0
                    else None
                ),
                "liquid_ge10_notional_weighted_is_bps": (
                    _clean_float(perold["liquid_ge10_notional_weighted_is_bps"], 4)
                    if int(perold["liquid_ge10_orders_count"]) > 0
                    else None
                ),
                "p95_is_bps": p95_is,
                "mean_markout_60s_bps": round(sum(mk_vals) / len(mk_vals), 4) if mk_vals else None,
                "mean_total_net_cost_bps": round(sum(nc_vals) / len(nc_vals), 4)
                if nc_vals
                else None,
                "total_commission_usd": round(cur["total_commission_usd"], 4),
                "total_borrow_fee_usd": round(cur["total_borrow_fee_usd"], 4),
                "first_fill_utc": cur["first_fill_utc"],
                "last_fill_utc": cur["last_fill_utc"],
            }
        else:
            entry = {
                "symbol": sym,
                "postwall_observational": True,
                "segregated_from_prewall": True,
                "lanes": [],
                "fills_count": 0,
                "unique_orders_count": 0,
                "mean_is_bps": None,
                "order_mean_is_bps": None,
                "notional_weighted_is_bps": None,
                "liquid_ge10_orders_count": 0,
                "liquid_ge10_order_mean_is_bps": None,
                "liquid_ge10_notional_weighted_is_bps": None,
                "p95_is_bps": None,
                "mean_markout_60s_bps": None,
                "mean_total_net_cost_bps": None,
                "total_commission_usd": 0.0,
                "total_borrow_fee_usd": 0.0,
                "first_fill_utc": None,
                "last_fill_utc": None,
                "supervised_stops": {},
            }
        if scur is not None:
            ml_list: list[float] = scur["max_loss_pcts"]
            max_loss_obs = max(ml_list) if ml_list else None
            distinct_ord = len(scur["order_ids"])
            entry["supervised_stops"] = {
                "stops_count": int(scur["stops_count"]),
                "distinct_orders_count": distinct_ord,
                "ratchets_count": max(0, int(scur["stops_count"]) - distinct_ord),
                "collared_stops_count": int(scur["collared_count"]),
                "sessions": sorted(scur["sessions"]),
                "statuses": sorted(scur["statuses"]),
                "max_loss_pct_observed": _clean_float(max_loss_obs, 6),
                "rule_612_compliant": (max_loss_obs is None or max_loss_obs <= 0.02 + 1e-9),
            }
        else:
            entry["supervised_stops"] = {
                "stops_count": 0,
                "distinct_orders_count": 0,
                "ratchets_count": 0,
                "collared_stops_count": 0,
                "sessions": [],
                "statuses": [],
                "max_loss_pct_observed": None,
                "rule_612_compliant": True,
            }
        final[sym] = entry
    return final


def load_per_symbol_tca_parity(
    data_root: Path,
    postwall_tca: Mapping[str, Mapping[str, Any]],
) -> dict[str, dict[str, Any]]:
    """Join `tca_parity_reconciliation_manifest.json` strata with Perold TCA & stops."""
    manifests = data_root / "manifests"
    parity_doc = _load_json_safe(manifests / "tca_parity_reconciliation_manifest.json")
    strata_by_sym: dict[str, list[dict[str, Any]]] = {}
    for item in parity_doc.get("strata") or []:
        if not isinstance(item, Mapping):
            continue
        sym = str(item.get("symbol") or "").strip().upper()
        if not sym or is_crypto_symbol(sym):
            continue
        strata_by_sym.setdefault(sym, []).append(dict(item))

    out: dict[str, dict[str, Any]] = {}
    for sym in sorted(set(postwall_tca) | set(strata_by_sym)):
        tca = dict(postwall_tca.get(sym) or {})
        strata = strata_by_sym.get(sym, [])
        notional_sum = sum(
            max(0.0, float(s.get("notional_usd") or 0.0))
            for s in strata
            if isinstance(s.get("notional_usd"), (int, float))
        )
        drift_vals = [
            float(s["slippage_bps_drift"])
            for s in strata
            if isinstance(s.get("slippage_bps_drift"), (int, float))
            and math.isfinite(float(s["slippage_bps_drift"]))
        ]
        if strata and notional_sum > 0.0:
            weighted_drift = sum(
                float(s["slippage_bps_drift"]) * max(0.0, float(s.get("notional_usd") or 0.0))
                for s in strata
                if isinstance(s.get("slippage_bps_drift"), (int, float))
                and math.isfinite(float(s["slippage_bps_drift"]))
            )
            slippage_drift = round(weighted_drift / notional_sum, 4)
        elif drift_vals:
            slippage_drift = round(sum(drift_vals) / len(drift_vals), 4)
        else:
            slippage_drift = None

        fill_drifts = [
            float(s["fill_rate_drift"])
            for s in strata
            if isinstance(s.get("fill_rate_drift"), (int, float))
            and math.isfinite(float(s["fill_rate_drift"]))
        ]
        stop_drifts = [
            float(s["stop_trigger_drift"])
            for s in strata
            if isinstance(s.get("stop_trigger_drift"), (int, float))
            and math.isfinite(float(s["stop_trigger_drift"]))
        ]
        pnl_drifts = [
            float(s["pnl_attribution_drift"])
            for s in strata
            if isinstance(s.get("pnl_attribution_drift"), (int, float))
            and math.isfinite(float(s["pnl_attribution_drift"]))
        ]
        env_flags = [
            bool(s["parity_within_2x_envelope"])
            for s in strata
            if isinstance(s.get("parity_within_2x_envelope"), bool)
        ]
        out[sym] = {
            "symbol": sym,
            "postwall_observational": True,
            "segregated_from_prewall": True,
            "lanes": tca.get("lanes", []),
            "fills_count": int(tca.get("fills_count") or 0),
            "unique_orders_count": int(tca.get("unique_orders_count") or 0),
            "mean_is_bps": tca.get("mean_is_bps"),
            "order_mean_is_bps": tca.get("order_mean_is_bps"),
            "notional_weighted_is_bps": tca.get("notional_weighted_is_bps"),
            "liquid_ge10_orders_count": int(tca.get("liquid_ge10_orders_count") or 0),
            "liquid_ge10_order_mean_is_bps": tca.get("liquid_ge10_order_mean_is_bps"),
            "liquid_ge10_notional_weighted_is_bps": tca.get("liquid_ge10_notional_weighted_is_bps"),
            "p95_is_bps": tca.get("p95_is_bps"),
            "mean_markout_60s_bps": tca.get("mean_markout_60s_bps"),
            "supervised_stops": tca.get("supervised_stops") or {},
            "strata_count": len(strata),
            "slippage_bps_drift": slippage_drift,
            "fill_rate_drift": round(sum(fill_drifts) / len(fill_drifts), 4)
            if fill_drifts
            else None,
            "stop_trigger_drift": round(sum(stop_drifts) / len(stop_drifts), 4)
            if stop_drifts
            else None,
            "pnl_attribution_drift": round(sum(pnl_drifts) / len(pnl_drifts), 4)
            if pnl_drifts
            else None,
            "parity_within_2x_envelope": all(env_flags) if env_flags else None,
            "strata": strata,
        }
    return out


def load_per_symbol_live_tier1(data_root: Path) -> dict[str, dict[str, Any]]:
    """Read sanitized Tier-1 live account open positions per symbol (strictly read-only)."""
    doc = _load_json_safe(data_root / "manifests" / "live_account_tier1_telemetry_manifest.json")
    out: dict[str, dict[str, Any]] = {}
    for pos in doc.get("open_positions") or []:
        if not isinstance(pos, Mapping):
            continue
        sym = str(pos.get("symbol") or "").strip().upper()
        if not sym or is_crypto_symbol(sym):
            continue
        qty_abs = abs(_clean_float(pos.get("qty"), 6) or 0.0)
        prot = _clean_float(pos.get("protected_shares"), 6) or 0.0
        unprot = _clean_float(pos.get("unprotected_shares"), 6)
        if unprot is None:
            unprot = max(0.0, qty_abs - prot)
        ext_prot = _clean_float(pos.get("extended_hours_protective_stop_shares"), 6) or 0.0
        r612 = pos.get("existing_stops_rule_612_compliant")
        out[sym] = {
            "symbol": sym,
            "lane": "live",
            "tier": "tier1_read_only",
            "read_only": True,
            "postwall_observational": True,
            "segregated_from_prewall": True,
            "side": str(pos.get("side") or pos.get("broker_side") or "LONG").strip().upper(),
            "qty": qty_abs,
            "protected_shares": prot,
            "unprotected_shares": unprot,
            "ext_hours_protected_shares": min(qty_abs, ext_prot),
            "rule_612_compliant": bool(r612) if isinstance(r612, bool) else None,
            "unrealized_pl": _clean_float(pos.get("unrealized_pl"), 4),
            "unrealized_plpc": _clean_float(pos.get("unrealized_plpc"), 6),
            "resting_protective_stop_orders_count": _clean_int(
                pos.get("resting_protective_stop_orders_count")
            ),
            "other_open_exit_orders_count": _clean_int(pos.get("other_open_exit_orders_count")),
            "active_session": doc.get("active_session"),
            "generated_at_utc": doc.get("generated_at_utc"),
        }
    return out


def load_per_symbol_active_paper_positions(data_root: Path) -> dict[str, dict[str, Any]]:
    """Read active trailed positions across Paper Farm lanes (strictly postwall_observational)."""
    manifests = data_root / "manifests"
    finos_doc = _load_json_safe(manifests / "finos_paper_farm_performance.json")
    perf_doc = _load_json_safe(manifests / "paper_farm_live_performance_manifest.json")
    raw_positions = (
        _as_dict(finos_doc.get("tv_half_auto")).get("active_trailed_positions")
        or finos_doc.get("active_positions")
        or perf_doc.get("active_trailed_positions")
        or []
    )
    grouped: dict[str, list[dict[str, Any]]] = {}
    for pos in raw_positions:
        if not isinstance(pos, Mapping):
            continue
        sym = str(pos.get("symbol") or "").strip().upper()
        if not sym or is_crypto_symbol(sym):
            continue
        grouped.setdefault(sym, []).append(
            {
                "account": str(pos.get("account") or "").strip().upper(),
                "lane_id": str(pos.get("lane_id") or "").strip(),
                "side": str(pos.get("side") or "LONG").strip().upper(),
                "qty": _clean_float(pos.get("qty"), 6),
                "lock_tier": _clean_int(pos.get("lock_tier")) or 0,
                "fast_sell_armed": bool(pos.get("fast_sell_armed") is True),
                "peak_reverse_armed": bool(pos.get("peak_reverse_armed") is True),
                "rapid_reentry_ready": bool(pos.get("rapid_reentry_ready") is True),
                "order_mode": str(pos.get("order_mode") or "STOP_LIMIT").strip().upper(),
                "outside_rth": bool(pos.get("outside_rth") is True),
                "active_session": str(pos.get("active_session") or "CLOSED").strip().upper(),
                "active_stop": _clean_float(pos.get("active_stop"), 4),
                "min_trailing_pct": _clean_float(pos.get("min_trailing_pct"), 6),
                "unprotected_fractional_qty": _clean_float(
                    pos.get("unprotected_fractional_qty"), 6
                ),
            }
        )
    out: dict[str, dict[str, Any]] = {}
    for sym, plist in sorted(grouped.items()):
        out[sym] = {
            "symbol": sym,
            "postwall_observational": True,
            "segregated_from_prewall": True,
            "positions_count": len(plist),
            "accounts": sorted({p["account"] for p in plist if p["account"]}),
            "sides": sorted({p["side"] for p in plist if p["side"]}),
            "total_qty": round(sum(float(p["qty"] or 0.0) for p in plist), 6),
            "max_lock_tier": max((int(p["lock_tier"]) for p in plist), default=0),
            "fast_sell_armed": any(p["fast_sell_armed"] for p in plist),
            "peak_reverse_armed": any(p["peak_reverse_armed"] for p in plist),
            "rapid_reentry_ready": any(p["rapid_reentry_ready"] for p in plist),
            "positions": plist,
        }
    return out


def load_per_symbol_tv_staged(data_root: Path) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    """Read TradingView half-auto staged tickets, presets & scanner mover rank per symbol."""
    manifests = data_root / "manifests"
    from tier0_sota.tv.tickets import read_ticket_pack

    state, docs = read_ticket_pack(manifests / "tv_sota_pack")
    tickets_doc = docs.get("live_half_auto_tickets", {})
    staged_tv_doc = docs.get("staged_tv_presets", {})
    staged_scan_doc = docs.get("staged_scan_presets", {})
    movers_doc = _load_json_safe(manifests / "live_whole_market_movers_manifest.json")

    by_sym: dict[str, dict[str, Any]] = {}

    def _slot(sym: str) -> dict[str, Any]:
        return by_sym.setdefault(
            sym,
            {
                "symbol": sym,
                "postwall_observational": True,
                "segregated_from_prewall": True,
                "semi_auto_confirmed": False,
                "staged_tickets_count": 0,
                "ready_half_auto_count": 0,
                "standby_presets_count": 0,
                "staged_presets_count": 0,
                "_preset_ids": set(),
                "movers_rank": None,
                "movers_score": None,
                "movers_rvol": None,
                "darkpool_trf_ratio": None,
                "calibrated_category": None,
                "setup_archetype": None,
            },
        )

    for ticket in tickets_doc.get("tickets") or []:
        if not isinstance(ticket, Mapping):
            continue
        sym = str(ticket.get("symbol") or "").strip().upper()
        if not sym or is_crypto_symbol(sym):
            continue
        sl = _slot(sym)
        sl["staged_tickets_count"] += 1
        if str(ticket.get("readiness") or "").strip().upper() == "READY_HALF_AUTO":
            sl["ready_half_auto_count"] += 1

    for standby in tickets_doc.get("standby_presets") or []:
        if not isinstance(standby, Mapping):
            continue
        sym = str(standby.get("symbol") or "").strip().upper()
        if not sym or is_crypto_symbol(sym):
            continue
        _slot(sym)["standby_presets_count"] += 1

    for preset_list in (staged_tv_doc.get("presets"), staged_scan_doc.get("presets")):
        for idx, preset in enumerate(preset_list or []):
            if not isinstance(preset, Mapping):
                continue
            sym = str(preset.get("symbol") or "").strip().upper()
            if not sym or is_crypto_symbol(sym):
                continue
            sl = _slot(sym)
            pid = str(preset.get("alert_id") or f"{sym}:{idx}")
            sl["_preset_ids"].add(pid)

    for idx, mover in enumerate(movers_doc.get("entries") or [], start=1):
        if not isinstance(mover, Mapping):
            continue
        sym = str(mover.get("symbol") or "").strip().upper()
        if not sym or is_crypto_symbol(sym):
            continue
        sl = _slot(sym)
        sl["movers_rank"] = _clean_int(mover.get("rank")) or idx
        sl["movers_score"] = _clean_float(mover.get("score"), 4)
        sl["movers_rvol"] = _clean_float(mover.get("rvol") or mover.get("rvol_normalized"), 4)
        # Keep the routing inputs separate from the rounded RVOL display metric.
        normalized_rvol = mover.get("rvol_normalized")
        sl["rvol_normalized"] = (
            normalized_rvol if normalized_rvol is not None else mover.get("rvol")
        )
        sl["natr_pct"] = mover.get("natr_pct")
        sl["session"] = mover.get("session")
        sl["side"] = mover.get("side")
        sl["origin"] = mover.get("origin")
        sl["darkpool_trf_ratio"] = _clean_float(mover.get("darkpool_trf_ratio"), 4)
        sl["calibrated_category"] = (
            str(mover.get("calibrated_category")) if mover.get("calibrated_category") else None
        )
        sl["setup_archetype"] = (
            str(mover.get("setup_archetype")) if mover.get("setup_archetype") else None
        )

    missing = set()
    if not isinstance(tickets_doc.get("tickets"), list):
        missing.update(("staged_tickets_count", "ready_half_auto_count"))
    if not isinstance(tickets_doc.get("standby_presets"), list):
        missing.add("standby_presets_count")
    if not isinstance(staged_scan_doc.get("presets"), list) or (
        "staged_tv_presets" in docs and not isinstance(staged_tv_doc.get("presets"), list)
    ):
        missing.add("staged_presets_count")
    if missing and not state["reason"]:
        state = {**state, "reason": "MISSING_TV_FIGURES"}
    out: dict[str, dict[str, Any]] = {}
    for sym, sl in sorted(by_sym.items()):
        preset_ids = sl.pop("_preset_ids")
        sl["staged_presets_count"] = len(preset_ids)
        for key in missing:
            sl[key] = None
        out[sym] = sl
    return state, out


def discover_upstream_deep_links(
    data_root: Path,
    *,
    mlflow_meta_by_strategy: Mapping[str, Mapping[str, Any]],
    tearsheets_base_url: str = "http://127.0.0.1:18793/tearsheets",
    mlflow_base_url: str = "http://127.0.0.1:15000",
    grafana_base_url: str = "http://127.0.0.1:13001",
    optuna_base_url: str = "http://127.0.0.1:18080",
    duckdb_ui_url: str = "http://127.0.0.1:4213",
    marimo_url: str = "http://127.0.0.1:12718",
) -> dict[str, Any]:
    """Index all unmodified Caddy HTML/.plotly.json tearsheets & upstream deep-link pointers."""
    ts_dir = data_root / "manifests" / "tearsheets"
    by_symbol: dict[str, dict[str, Any]] = {}
    portfolio_tearsheets: list[dict[str, Any]] = []

    if ts_dir.is_dir():
        for html_file in sorted(ts_dir.rglob("*.html")):
            fname = html_file.name
            rel_path = html_file.relative_to(ts_dir).as_posix()
            url = f"{tearsheets_base_url.rstrip('/')}/{rel_path}"
            pjson = html_file.with_suffix(".plotly.json")
            pjson_str = str(pjson) if pjson.is_file() else None
            size_bytes = html_file.stat().st_size

            matched = False
            for strat_key, rx in (
                ("NAUTILUS_PREWALL_60D", _BWF_PREWALL_RE),
                ("NAUTILUS_H110_PAYOFF_PARITY", _BWF_H110_RE),
                ("NAUTILUS_BEAR_2022_SAMPLE", _BWF_BEAR2022_RE),
            ):
                m = rx.match(fname)
                if m:
                    sym = m.group(1).upper()
                    if is_crypto_symbol(sym):
                        matched = True
                        break
                    slot = by_symbol.setdefault(sym, {})
                    slot[strat_key] = {
                        "html_url": url,
                        "html_path": str(html_file),
                        "html_size_bytes": size_bytes,
                        "plotly_json_path": pjson_str,
                        "plotly_json_url": (
                            f"{tearsheets_base_url.rstrip('/')}/{pjson.name}"
                            if pjson_str is not None
                            else None
                        ),
                    }
                    matched = True
                    break
            if not matched:
                portfolio_tearsheets.append(
                    {
                        "filename": rel_path,
                        "url": url,
                        "path": str(html_file),
                        "size_bytes": size_bytes,
                        "plotly_json_path": pjson_str,
                    }
                )

    mlflow_links: dict[str, dict[str, Any]] = {}
    for strat_key, meta in sorted(mlflow_meta_by_strategy.items()):
        eid = str(meta.get("experiment_id") or "").strip()
        rid = str(meta.get("run_id") or "").strip()
        run_url = (
            f"{mlflow_base_url.rstrip('/')}/#/experiments/{eid}/runs/{rid}"
            if eid and rid
            else (f"{mlflow_base_url.rstrip('/')}/#/experiments/{eid}" if eid else mlflow_base_url)
        )
        mlflow_links[strat_key] = {
            "experiment_name": str(meta.get("experiment_name") or ""),
            "experiment_id": eid or None,
            "run_id": rid or None,
            "run_url": run_url,
        }

    sim_audit_db = data_root / "manifests" / "paper_farm_ui" / "sim_prewall_audit.duckdb"
    sim_audit_tables: list[str] = []
    if sim_audit_db.is_file():
        cfg = duckdb_runtime_config(preserve_insertion_order=True)
        try:
            with (
                optional_duckdb_evidence(sim_audit_db),
                duckdb.connect(str(sim_audit_db), read_only=True, config=dict(cfg)) as con,
            ):
                sim_audit_tables = sorted(str(r[0]) for r in con.execute("SHOW TABLES").fetchall())
        except CorruptDuckDBEvidence as exc:
            sim_audit_tables = []
            print(
                f"[WARN] Skipping unreadable optional DuckDB {sim_audit_db}: {exc}", file=sys.stderr
            )

    return {
        "by_symbol": by_symbol,
        "portfolio_tearsheets": portfolio_tearsheets,
        "mlflow_experiments": mlflow_links,
        "portals": {
            "caddy_tearsheets": f"{tearsheets_base_url.rstrip('/')}/",
            "mlflow": f"{mlflow_base_url.rstrip('/')}/",
            "optuna": f"{optuna_base_url.rstrip('/')}/dashboard",
            "grafana_sim_control_center": (
                f"{grafana_base_url.rstrip('/')}/d/tier0-sim-backtest-control-center"
            ),
            "grafana_order_presets": (
                f"{grafana_base_url.rstrip('/')}/d/tier0-order-presets-momentum"
            ),
            "duckdb_ui": f"{duckdb_ui_url.rstrip('/')}/",
            "marimo": f"{marimo_url.rstrip('/')}/",
        },
        "sim_prewall_audit_duckdb": {
            "path": str(sim_audit_db),
            "exists": sim_audit_db.is_file(),
            "tables": sim_audit_tables,
        },
    }


def _load_first_json(manifests_dir: Path, candidates: Sequence[str]) -> dict[str, Any]:
    for name in candidates:
        loaded = _load_json_safe(manifests_dir / name)
        if loaded:
            return loaded
    return {}


def _h117_holdout_leg(costs: Mapping[str, Any]) -> dict[str, Any]:
    """Project H117's separate cost books onto the common leg, never substituting tuning."""
    one = _as_dict(costs.get("1x"))
    two = _as_dict(costs.get("2x"))
    g1, g2 = _as_dict(one.get("six_gates")), _as_dict(two.get("six_gates"))
    passed = None
    if one.get("executed") is False or two.get("executed") is False:
        verdict = "NOT_EVALUATED_HOLDOUT"
    elif g1.keys() == H117_CANONICAL_GATES and g2.keys() == H117_CANONICAL_GATES:
        # The study requires every canonical gate to pass at BOTH costs.
        passed = sum(g1[key] is True and g2[key] is True for key in H117_CANONICAL_GATES)
        verdict = "PROMOTE" if passed == len(H117_CANONICAL_GATES) else "DISCARD"
    else:
        verdict = "UNVERIFIED"
    return {
        "verdict": verdict,
        "gates_passed_count": passed,
        "falsification_1x": one.get("falsification"),
        "falsification_2x": two.get("falsification"),
        "l1_markout": one.get("l1_markout"),
        "gates_passed_by_cost": {
            "1x": _clean_int(one.get("gates_passed_count")),
            "2x": _clean_int(two.get("gates_passed_count")),
        },
    }


def _h117_allows_promotion(
    doc: Mapping[str, Any], legs_out: Mapping[str, Mapping[str, Any]]
) -> bool:
    """Fail closed unless H117 identity, 4 holdout legs, canonical 6 gates, and constraints pass."""
    if str(doc.get("hypothesis_id") or "") != H117_STRATEGY_ID:
        return False
    if doc.get("verdict") != "PROMOTE":
        return False
    if not all(
        legs_out.get(leg, {}).get("verdict") == "PROMOTE"
        and legs_out.get(leg, {}).get("gates_passed_count") == len(H117_CANONICAL_GATES)
        for leg in H117_REQUIRED_BOOKS
    ):
        return False
    constraints = _as_dict(doc.get("constraints"))
    if not constraints or not all(v is True for v in constraints.values()):
        return False
    return (
        constraints.get("six_gates_every_holdout_book_cost") is True
        and constraints.get("no_uncovered_shares") is True
    )


def _h117_within_cutoff(doc: Mapping[str, Any], cutoff_iso: str) -> bool:
    """Reject an H117 dossier whose cutoff or holdout window extends beyond cutoff_iso."""
    if not doc:
        return False
    doc_cutoff = str(doc.get("prewall_cutoff_iso") or "").strip()
    if doc_cutoff and doc_cutoff[:10] > cutoff_iso:
        return False
    hc = _as_dict(doc.get("holdout_coverage"))
    win = hc.get("window")
    if isinstance(win, Sequence) and not isinstance(win, (str, bytes)) and len(win) >= 2:
        end_iso = str(win[1] or "").strip()
        if end_iso and end_iso[:10] > cutoff_iso:
            return False
    return True


def _extract_six_gate_summary(
    *,
    h109: Mapping[str, Any],
    h110: Mapping[str, Any],
    h111: Mapping[str, Any] | None = None,
    h112: Mapping[str, Any] | None = None,
    h113: Mapping[str, Any] | None = None,
    h114: Mapping[str, Any] | None = None,
    h115: Mapping[str, Any] | None = None,
    h116: Mapping[str, Any] | None = None,
    h117: Mapping[str, Any] | None = None,
    sim_cov: Mapping[str, Any],
    ml4t_man: Mapping[str, Any],
    s5_meta: Mapping[str, Any],
    bear_cat: Mapping[str, Any],
) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    """Summarize aggregate 6-gate dossiers and collect MLflow pointers per strategy."""
    summaries: list[dict[str, Any]] = []
    mlflow_by_strat: dict[str, dict[str, Any]] = {}

    def _summarize_dossier(strat_id: str, doc: Mapping[str, Any] | None) -> None:
        if not doc:
            return
        mlf = _as_dict(doc.get("mlflow"))
        if mlf:
            mlflow_by_strat[strat_id] = mlf
        verdict = _as_dict(doc.get("verdict"))
        trial_acc = _as_dict(doc.get("trial_accounting"))
        holdout = _as_dict(doc.get("holdout_six_gate"))
        l1_blk = _as_dict(doc.get("l1_queue_markout"))
        legs_out: dict[str, Any] = {}
        leg_keys: list[str] = ["LONG", "SHORT", "COMBINED"]
        if "COMBINED_AUTOREVERSE" in holdout:
            leg_keys.append("COMBINED_AUTOREVERSE")
        for leg in leg_keys:
            lo = _as_dict(holdout.get(leg))
            if strat_id == H117_STRATEGY_ID:
                lo = _h117_holdout_leg(lo)
            l1_leg = _as_dict(l1_blk.get(leg) or lo.get("l1_markout"))
            f1 = _as_dict(lo.get("falsification_1x_4bps") or lo.get("falsification_1x"))
            f2 = _as_dict(lo.get("falsification_2x_8bps") or lo.get("falsification_2x"))
            raw_pbo = lo.get("empirical_pbo")
            if raw_pbo is None:
                raw_pbo = lo.get("pbo") if lo.get("pbo") is not None else f1.get("pbo")
            raw_passive = l1_leg.get("passive_filled")
            if raw_passive is None:
                raw_passive = l1_leg.get("passive_fills")
            legs_out[leg] = {
                "verdict": str(lo.get("verdict") or verdict.get(f"{leg.lower()}_verdict") or ""),
                "gates_passed_count": _clean_int(lo.get("gates_passed_count")),
                "n_trades": _clean_int(f1.get("n_trades")),
                "mean_1x_bps": _clean_float(f1.get("mean_bps"), 4),
                "mean_2x_bps": _clean_float(f2.get("mean_bps"), 4),
                "dsr": _clean_float(f1.get("dsr"), 4),
                "pbo": _clean_float(raw_pbo, 4),
                "spa_p": _clean_float(f1.get("spa_p"), 4),
                "hac_t": _clean_float(f1.get("hac_t"), 4),
                "l1_markout_bps": _clean_float(l1_leg.get("mean_markout_bps"), 4),
                "l1_passive_filled": _clean_int(raw_passive),
            }
            if "gates_passed_by_cost" in lo:
                legs_out[leg]["gates_passed_by_cost"] = lo["gates_passed_by_cost"]
        overall = doc.get("verdict")
        if strat_id == H117_STRATEGY_ID:
            promoted = _h117_allows_promotion(doc, legs_out)
            overall_verdict = (
                "PROMOTE"
                if promoted
                else (
                    overall if isinstance(overall, str) and overall != "PROMOTE" else "UNVERIFIED"
                )
            )
        else:
            promoted = bool(verdict.get("cross_leg_promoted", False))
            overall_verdict = (
                overall
                if isinstance(overall, str)
                else (verdict.get("overall_verdict") or "UNVERIFIED")
            )
        entry: dict[str, Any] = {
            "strategy_id": strat_id,
            "hypothesis_id": str(doc.get("hypothesis_id") or strat_id),
            "prewall_cutoff_iso": str(doc.get("prewall_cutoff_iso") or PREWALL_CUTOFF_ISO),
            "overall_verdict": overall_verdict,
            "cross_leg_promoted": promoted,
            "cumulative_trials_total": _clean_int(
                trial_acc.get("cumulative_trials_total", trial_acc.get("cumulative_K_after"))
            ),
            "hlz_t_hurdle": _clean_float(trial_acc.get("hlz_t_hurdle"), 4),
            "legs": legs_out,
            "mlflow_experiment_id": str(mlf.get("experiment_id") or "") or None,
            "mlflow_run_id": str(mlf.get("run_id") or "") or None,
        }
        bear_blk = _as_dict(doc.get("bear_2022_2023_stress_block"))
        if strat_id == H117_STRATEGY_ID:
            for key in ("disposition", "headline_scope", "holdout_coverage", "forensic_receipts"):
                if key in doc:
                    entry[key] = doc[key]
            entry["payoff_ratio"] = _clean_float(doc.get("payoff_ratio"))
            bear = _as_dict(doc.get("bear_stress"))
            if bear:
                # Adjudicated H117 has coverage + books; a tuning rejection has no replay.
                coverage = _as_dict(bear.get("coverage")) or bear
                combined = _as_dict(_as_dict(bear.get("books")).get("COMBINED"))
                one = _as_dict(combined.get("1x"))
                bear_blk = {
                    "executed": coverage.get("executed", bool(coverage.get("sessions"))),
                    "n_trades": one.get("n_trades"),
                    "mean_1x_bps": _as_dict(one.get("falsification")).get("mean_bps"),
                }
                entry["bear_stress"] = {k: v for k, v in coverage.items() if k != "books"}
        if bear_blk:
            bear_per_leg = _as_dict(bear_blk.get("per_leg"))
            bear_comb_1x = _as_dict(_as_dict(bear_per_leg.get("COMBINED")).get("1x"))
            bear_n_trades = bear_blk.get("n_trades")
            if bear_n_trades is None:
                bear_n_trades = bear_comb_1x.get("n_trades")
            bear_mean_1x = bear_blk.get("mean_1x_bps")
            if bear_mean_1x is None:
                bear_mean_1x = bear_comb_1x.get("mean_bps")
            entry["bear_2022_2023_stress_block"] = {
                "executed": bool(bear_blk.get("executed", False)),
                "n_trades": _clean_int(bear_n_trades),
                "mean_1x_bps": _clean_float(bear_mean_1x, 4),
                "win_rate_pct": _clean_float(bear_blk.get("win_rate_pct"), 4),
                "total_return_pct": _clean_float(bear_blk.get("total_return_pct"), 4),
                "max_drawdown_pct": _clean_float(bear_blk.get("max_drawdown_pct"), 4),
            }
        if any(
            k in doc
            for k in (
                "auto_reverses",
                "auto_reentries",
                "auto_reverses_total",
                "auto_reentries_total",
                "unprotected_shares_count",
            )
        ):
            raw_ar = doc.get("auto_reverses", doc.get("auto_reverses_total"))
            if raw_ar is None:
                comb_ar = _as_dict(holdout.get("COMBINED_AUTOREVERSE"))
                comb_ar_1x = _as_dict(
                    comb_ar.get("falsification_1x_4bps") or comb_ar.get("falsification_1x")
                )
                raw_ar = _as_dict(comb_ar_1x.get("session_counts")).get("auto_reverses_total")
            entry["auto_reverses"] = _clean_int(raw_ar)
            entry["auto_reentries"] = _clean_int(
                doc.get("auto_reentries", doc.get("auto_reentries_total"))
            )
            entry["unprotected_shares_count"] = _clean_int(doc.get("unprotected_shares_count"))
        if "reentry_loser_blocks" in doc:
            entry["reentry_loser_blocks"] = _clean_int(doc.get("reentry_loser_blocks"))
        if "fast_sell_exits" in doc:
            entry["fast_sell_exits"] = _clean_int(doc.get("fast_sell_exits"))
        if "eod_short_flattens" in doc:
            entry["eod_short_flattens"] = _clean_int(doc.get("eod_short_flattens"))
        sm_diag = _as_dict(doc.get("sim_modules_diagnostics"))
        if sm_diag:
            entry["sim_modules_diagnostics"] = sm_diag
        summaries.append(entry)

    _summarize_dossier("H109_MULTIFEED_PREWALL", h109)
    _summarize_dossier("NAUTILUS_H110_PAYOFF_PARITY", h110)
    _summarize_dossier("H111_CONFORMAL_MULTIDAY_PREWALL", h111)
    _summarize_dossier("H112_FULL_PHILOSOPHY_AUTOREVERSE", h112)
    _summarize_dossier("H113_CAUSAL_DML_AUTOREVERSE", h113)
    _summarize_dossier("H114_WAVE2_SIM_MODULES_CALIB", h114)
    _summarize_dossier("H115_WAVE3_DECOUPLED_SSR_INVERSE", h115)
    _summarize_dossier("H116_OPENING_BREADTH_EXTREME_MOVERS_V1", h116)
    _summarize_dossier(H117_STRATEGY_ID, h117)

    if sim_cov:
        mlf_sim = _as_dict(sim_cov.get("mlflow"))
        if mlf_sim:
            mlflow_by_strat["NAUTILUS_PREWALL_60D"] = mlf_sim
        eb = _as_dict(sim_cov.get("empirical_backtest"))
        summaries.append(
            {
                "strategy_id": "NAUTILUS_PREWALL_60D",
                "hypothesis_id": "NAUTILUS_PARQUET_CATALOG_EMPIRICAL_60D",
                "prewall_cutoff_iso": str(sim_cov.get("prewall_cutoff_iso") or PREWALL_CUTOFF_ISO),
                "overall_verdict": "BASELINE_DIAGNOSTIC",
                "cross_leg_promoted": False,
                "round_trip_trades_count": _clean_int(eb.get("round_trip_trades_count")),
                "win_rate": _clean_float(eb.get("win_rate"), 6),
                "total_return_pct": _clean_float(eb.get("total_return_pct"), 4),
                "max_drawdown_pct": _clean_float(eb.get("max_drawdown_pct"), 4),
                "sharpe_ratio_252": _clean_float(eb.get("sharpe_ratio_252"), 4),
                "mlflow_experiment_id": str(mlf_sim.get("experiment_id") or "") or None,
                "mlflow_run_id": str(mlf_sim.get("run_id") or "") or None,
            }
        )

    if ml4t_man:
        mlf_ml4t = _as_dict(ml4t_man.get("mlflow"))
        if mlf_ml4t:
            mlflow_by_strat["ML4T_SKFOLIO_SHAP_SUITE"] = mlf_ml4t

    if s5_meta.get("available"):
        mlflow_by_strat.setdefault(
            "S5_PAPER_RULE_REPLAY_V1",
            {
                "experiment_name": "tier0-sota-paper-rule-replay",
                "experiment_id": "10",
                "run_id": None,
            },
        )
        summaries.append(
            {
                "strategy_id": "S5_PAPER_RULE_REPLAY_V1",
                "hypothesis_id": "PAPER_RULE_REPLAY_V1",
                "prewall_cutoff_iso": PREWALL_CUTOFF_ISO,
                "overall_verdict": "DIAGNOSTIC_UNPROMOTED",
                "cross_leg_promoted": False,
                "unique_symbols": _clean_int(s5_meta.get("unique_symbols")),
                "rows_aggregated": _clean_int(s5_meta.get("rows_aggregated")),
                "arms_included": list(s5_meta.get("arms_included") or []),
                "mlflow_experiment_id": "10",
                "mlflow_run_id": None,
            }
        )

    if bear_cat:
        summaries.append(
            {
                "strategy_id": "NAUTILUS_BEAR_2022_SAMPLE",
                "hypothesis_id": "NAUTILUS_BEAR_2022_2023_CATALOG",
                "prewall_cutoff_iso": str(bear_cat.get("prewall_cutoff_iso") or PREWALL_CUTOFF_ISO),
                "overall_verdict": "HTML_TEARSHEET_ONLY_NO_JSON_DOSSIER",
                "cross_leg_promoted": False,
                "instruments_count": _clean_int(bear_cat.get("instruments_count")),
                "bars_written_total": _clean_int(bear_cat.get("bars_written_total")),
            }
        )

    return summaries, mlflow_by_strat


def _extract_nautilus_per_symbol_rows(
    *,
    sim_cov: Mapping[str, Any],
    h110: Mapping[str, Any],
    h114: Mapping[str, Any] | None = None,
    bear_cat: Mapping[str, Any],
    deep_links: Mapping[str, Any],
) -> list[dict[str, Any]]:
    """Extract per-symbol rows from Nautilus 60d empirical, H110, H114 & Bear 2022."""
    rows: list[dict[str, Any]] = []
    by_sym_links = _as_dict(deep_links.get("by_symbol"))

    # 1. NAUTILUS_PREWALL_60D per_strategy rows.
    eb = _as_dict(sim_cov.get("empirical_backtest"))
    per_strat = _as_dict(eb.get("per_strategy"))
    sig_counts = _as_dict(_as_dict(sim_cov.get("causal_signals")).get("signal_counts_by_symbol"))
    arm_60d = str(eb.get("r_lock_preset") or "default_tight")
    for raw_sym, st in sorted(per_strat.items()):
        if not isinstance(st, Mapping):
            continue
        sym = assert_non_crypto_symbol(str(raw_sym))
        sc = _as_dict(sig_counts.get(sym))
        long_s = int(sc.get("long") or 0)
        short_s = int(sc.get("short") or 0)
        trades = _clean_int(st.get("closed_positions_count")) or _clean_int(
            st.get("trade_returns_count")
        )
        rows.append(
            {
                "symbol": sym,
                "strategy_id": "NAUTILUS_PREWALL_60D",
                "arm_id": arm_60d,
                "leg": "COMBINED",
                "year": 2026,
                "year_regime": YEAR_REGIME_LABELS[2026],
                "prewall_only": True,
                "postwall_observational": False,
                "trades_count": trades,
                "fills_count": (trades * 2) if trades is not None else None,
                "wins_count": _clean_int(st.get("winning_positions")),
                "losses_count": _clean_int(st.get("losing_positions")),
                "win_rate": _clean_float(st.get("win_rate"), 6),
                "gross_pnl_usd": None,
                "net_pnl_usd": _clean_float(st.get("pnl_total_usd"), 4),
                "commissions_usd": None,
                "avg_winner_usd": _clean_float(st.get("avg_winner_usd"), 4),
                "avg_loser_usd": _clean_float(st.get("avg_loser_usd"), 4),
                "payoff_ratio": _clean_float(st.get("payoff_ratio"), 4),
                "profit_factor": _clean_float(st.get("profit_factor"), 4),
                "expectancy_usd": _clean_float(st.get("expectancy_usd"), 4),
                "worst_trade_pct": None,
                "stops_attached": _clean_int(st.get("stops_attached")),
                "trailing_ratchets": _clean_int(st.get("trailing_ratchets")),
                "max_lock_tier_max": _clean_int(st.get("max_lock_tier")),
                "lock_tier_dist_json": None,
                "exit_cause_dist_json": None,
                "six_gate_status": "NAUTILUS_CATALOG_60D",
                "six_gate_verdict": "BASELINE_DIAGNOSTIC",
                "l1_markout_bps": None,
                "notes": (
                    f"bars_1m={int(st.get('bars_processed') or 0)} "
                    f"long_sig={long_s} short_sig={short_s} "
                    f"halt={bool(st.get('halt_triggered', False))}"
                ),
            }
        )

    # 2. NAUTILUS_H110_PAYOFF_PARITY per-symbol presence & tearsheet rows.
    if h110:
        pay = _as_dict(h110.get("payoff_asymmetry"))
        verdict = _as_dict(h110.get("verdict"))
        l1_comb = _as_dict(_as_dict(h110.get("l1_queue_markout")).get("COMBINED"))
        h110_syms = {
            assert_non_crypto_symbol(str(s))
            for s in (pay.get("symbols_traded") or [])
            if str(s).strip()
        }
        for sym, links in by_sym_links.items():
            if isinstance(links, Mapping) and "NAUTILUS_H110_PAYOFF_PARITY" in links:
                h110_syms.add(assert_non_crypto_symbol(str(sym)))
        h110_arm = str(pay.get("arm_id") or "H110_BREATHING_COLLARED_LIMIT_OTO")
        h110_verdict = str(verdict.get("overall_verdict") or "DISCARD")
        h110_l1 = _clean_float(l1_comb.get("mean_markout_bps"), 4)
        for sym in sorted(h110_syms):
            rows.append(
                {
                    "symbol": sym,
                    "strategy_id": "NAUTILUS_H110_PAYOFF_PARITY",
                    "arm_id": h110_arm,
                    "leg": "COMBINED",
                    "year": 2026,
                    "year_regime": YEAR_REGIME_LABELS[2026],
                    "prewall_only": True,
                    "postwall_observational": False,
                    "trades_count": None,
                    "fills_count": None,
                    "wins_count": None,
                    "losses_count": None,
                    "win_rate": None,
                    "gross_pnl_usd": None,
                    "net_pnl_usd": None,
                    "commissions_usd": None,
                    "avg_winner_usd": None,
                    "avg_loser_usd": None,
                    "payoff_ratio": None,
                    "profit_factor": None,
                    "expectancy_usd": None,
                    "worst_trade_pct": None,
                    "stops_attached": None,
                    "trailing_ratchets": None,
                    "max_lock_tier_max": _clean_int(pay.get("max_lock_tier")),
                    "lock_tier_dist_json": None,
                    "exit_cause_dist_json": None,
                    "six_gate_status": "PORTFOLIO_H110_6GATE_ONLY",
                    "six_gate_verdict": h110_verdict,
                    "l1_markout_bps": h110_l1,
                    "notes": (
                        "Portfolio-level H110 6-gate dossier (per-symbol JSON metrics not yet "
                        "emitted; unmodified Nautilus bars_with_fills HTML linked)"
                    ),
                }
            )

    # 3. H114_WAVE2_SIM_MODULES_CALIB per-symbol telemetry (when present in dossier).
    if h114:
        h114_per_sym = _as_dict(h114.get("per_symbol") or h114.get("per_strategy"))
        h114_verdict = str(_as_dict(h114.get("verdict")).get("overall_verdict") or "DISCARD")
        h114_arm = str(
            _as_dict(h114.get("tuning")).get("selected_arm_id") or "H114_WAVE2_SIM_MODULES"
        )
        for raw_sym, st in sorted(h114_per_sym.items()):
            if not isinstance(st, Mapping):
                continue
            sym = assert_non_crypto_symbol(str(raw_sym))
            trades = _clean_int(st.get("trades_count") or st.get("closed_positions_count"))
            rows.append(
                {
                    "symbol": sym,
                    "strategy_id": "H114_WAVE2_SIM_MODULES_CALIB",
                    "arm_id": h114_arm,
                    "leg": str(st.get("leg") or "COMBINED"),
                    "year": 2026,
                    "year_regime": YEAR_REGIME_LABELS[2026],
                    "prewall_only": True,
                    "postwall_observational": False,
                    "trades_count": trades,
                    "fills_count": _clean_int(st.get("fills_count"))
                    or ((trades * 2) if trades is not None else None),
                    "wins_count": _clean_int(st.get("wins_count") or st.get("winning_positions")),
                    "losses_count": _clean_int(
                        st.get("losses_count") or st.get("losing_positions")
                    ),
                    "win_rate": _clean_float(st.get("win_rate"), 6),
                    "gross_pnl_usd": _clean_float(st.get("gross_pnl_usd"), 4),
                    "net_pnl_usd": _clean_float(
                        st.get("net_pnl_usd") or st.get("pnl_total_usd"), 4
                    ),
                    "commissions_usd": _clean_float(st.get("commissions_usd"), 4),
                    "avg_winner_usd": _clean_float(st.get("avg_winner_usd"), 4),
                    "avg_loser_usd": _clean_float(st.get("avg_loser_usd"), 4),
                    "payoff_ratio": _clean_float(st.get("payoff_ratio"), 4),
                    "profit_factor": _clean_float(st.get("profit_factor"), 4),
                    "expectancy_usd": _clean_float(st.get("expectancy_usd"), 4),
                    "worst_trade_pct": _clean_float(st.get("worst_trade_pct"), 4),
                    "stops_attached": _clean_int(st.get("stops_attached")),
                    "trailing_ratchets": _clean_int(st.get("trailing_ratchets")),
                    "max_lock_tier_max": _clean_int(
                        st.get("max_lock_tier_max") or st.get("max_lock_tier")
                    ),
                    "lock_tier_dist_json": None,
                    "exit_cause_dist_json": None,
                    "six_gate_status": "H114_SIM_MODULES_6GATE",
                    "six_gate_verdict": h114_verdict,
                    "l1_markout_bps": _clean_float(st.get("l1_markout_bps"), 4),
                    "notes": "H114 SimulationModules per-symbol dossier telemetry",
                }
            )

    # 4. NAUTILUS_BEAR_2022_SAMPLE per-symbol catalog & tearsheet rows.
    bear_bars = _as_dict(bear_cat.get("bars_by_symbol"))
    bear_syms = {assert_non_crypto_symbol(str(s)) for s in bear_bars}
    for sym, links in by_sym_links.items():
        if isinstance(links, Mapping) and "NAUTILUS_BEAR_2022_SAMPLE" in links:
            bear_syms.add(assert_non_crypto_symbol(str(sym)))
    for sym in sorted(bear_syms):
        b_cnt = _clean_int(bear_bars.get(sym))
        sym_link_map = _as_dict(by_sym_links.get(sym))
        has_html = "NAUTILUS_BEAR_2022_SAMPLE" in sym_link_map
        rows.append(
            {
                "symbol": sym,
                "strategy_id": "NAUTILUS_BEAR_2022_SAMPLE",
                "arm_id": "BEAR_2022_2023_CATALOG",
                "leg": "COMBINED",
                "year": 2022,
                "year_regime": YEAR_REGIME_LABELS[2022],
                "prewall_only": True,
                "postwall_observational": False,
                "trades_count": None,
                "fills_count": None,
                "wins_count": None,
                "losses_count": None,
                "win_rate": None,
                "gross_pnl_usd": None,
                "net_pnl_usd": None,
                "commissions_usd": None,
                "avg_winner_usd": None,
                "avg_loser_usd": None,
                "payoff_ratio": None,
                "profit_factor": None,
                "expectancy_usd": None,
                "worst_trade_pct": None,
                "stops_attached": None,
                "trailing_ratchets": None,
                "max_lock_tier_max": None,
                "lock_tier_dist_json": None,
                "exit_cause_dist_json": None,
                "six_gate_status": (
                    "HTML_TEARSHEET_ONLY_NO_JSON_DOSSIER"
                    if has_html
                    else "CATALOG_BARS_ONLY_NO_BACKTEST_RUN"
                ),
                "six_gate_verdict": "UNRUN_FULL_501D",
                "l1_markout_bps": None,
                "notes": f"bear_2022_2023_bars_1m={b_cnt if b_cnt is not None else 0}",
            }
        )

    return rows


def _symbol_paper_profile(
    symbol: str,
    calibration: Mapping[str, Any],
    mover: Mapping[str, Any],
    active_paper: Mapping[str, Any],
) -> dict[str, Any]:
    """Keep unique active paper owner, leave conflicts unset, else use situation lane order."""
    spec = VERIFIED_LEVERAGED_PROXY_MAP.get(symbol)
    if spec is not None and not spec.proxy_verified:
        spec = None
    long_leverage = float(spec.long_leverage) if spec else 1.0
    short_leverage = float(spec.short_leverage) if spec else 1.0
    side = str(mover.get("side") or calibration.get("preferred_side") or "").strip().upper()
    short = side in ("SELL", "SHORT")
    overnight_short = short and str(mover.get("session") or "").strip().upper() == "OVERNIGHT"
    accounts = sorted({str(a) for a in (active_paper.get("accounts") or []) if a})
    if len(accounts) > 1:
        account: str | None = None
    elif len(accounts) == 1 and (
        accounts[0] in ALPACA_LANE_PROFILES or accounts[0] == IBKR_PAPER_ACCOUNT
    ):
        account = accounts[0]
    elif overnight_short:
        # For a new overnight short, remaining on Alpaca would require a different symbol.
        account = IBKR_PAPER_ACCOUNT
    else:
        natr = mover.get("natr_pct")
        if natr is None:
            natr = calibration.get("raw_natr_pct")
        if natr is None:
            natr = calibration.get("natr_pct")
        account = preferred_situation_lane_order(
            origin=str(mover.get("origin") or ""),
            natr_pct=natr,
            rvol_normalized=mover.get("rvol_normalized"),
        )[0]
    if account is None:
        assigned_lane: str | None = None
    elif account == IBKR_PAPER_ACCOUNT:
        assigned_lane = EXECUTION_VENUE_PROFILES["IBKR_PAPER_4002"].routing_tier
    else:
        assigned_lane = ALPACA_LANE_PROFILES[account]["lane_id"]
    return {
        "long_proxy": spec.long_proxy if spec else None,
        "short_proxy": spec.short_proxy if spec else None,
        "long_leverage": long_leverage,
        "short_leverage": short_leverage,
        "leverage": short_leverage if short else long_leverage,
        "max_proxy_leverage": max(long_leverage, short_leverage),
        "assigned_paper_lane": assigned_lane,
        "assigned_paper_account": account,
    }


def _build_unified_summary_rows(
    *,
    all_symbols: Sequence[str],
    core_symbols: set[str],
    symbol_catalog: Sequence[Mapping[str, Any]],
    enriched_rows: Sequence[Mapping[str, Any]],
    trailing_map: Mapping[str, Mapping[str, Any]],
    per_symbol_tca_parity: Mapping[str, Mapping[str, Any]],
    per_symbol_active_paper: Mapping[str, Mapping[str, Any]],
    per_symbol_tv_staged: Mapping[str, Mapping[str, Any]],
    per_symbol_live_tier1: Mapping[str, Mapping[str, Any]],
    by_sym_links: Mapping[str, Mapping[str, Any]],
    mlflow_links: Mapping[str, Mapping[str, Any]],
    h114: Mapping[str, Any],
    calibration_fit_valid: bool = True,
) -> list[dict[str, Any]]:
    """Build flat 1-row-per-symbol summary across all 4 lanes + indicator profiles."""
    catalog_by_sym = {str(item["value"]): item for item in symbol_catalog}
    sim_by_sym: dict[str, list[Mapping[str, Any]]] = {}
    all_sim_by_sym: dict[str, list[Mapping[str, Any]]] = {}
    for r in enriched_rows:
        sym_r = str(r["symbol"])
        all_sim_by_sym.setdefault(sym_r, []).append(r)
        if r.get("prewall_only") is True and not r.get("postwall_observational"):
            sim_by_sym.setdefault(sym_r, []).append(r)

    h114_modules = list(_as_dict(h114.get("sim_modules_diagnostics")).get("active_modules") or [])
    h114_modules_json = json.dumps(h114_modules) if h114_modules else "[]"
    h114_syms = set(_as_dict(h114.get("per_symbol") or h114.get("per_strategy")).keys())
    default_mlf_url = (
        _as_dict(mlflow_links.get("NAUTILUS_PREWALL_60D")).get("run_url")
        or _as_dict(mlflow_links.get("H114_WAVE2_SIM_MODULES_CALIB")).get("run_url")
        or _as_dict(mlflow_links.get("S5_PAPER_RULE_REPLAY_V1")).get("run_url")
    )

    out: list[dict[str, Any]] = []
    for sym in all_symbols:
        tinfo = trailing_map.get(sym, {})
        ip = _as_dict(tinfo.get("indicator_interval_profile"))
        all_sym_sim_rows = all_sim_by_sym.get(sym, [])
        sim_rows = sim_by_sym.get(sym, [])
        sim_prewall_only = all(
            r.get("prewall_only") is True and not r.get("postwall_observational")
            for r in all_sym_sim_rows
        )
        n60_rows = [r for r in sim_rows if r.get("strategy_id") == "NAUTILUS_PREWALL_60D"]
        # Aggregate Sim E2E avoiding double-counting multiple S5 arms: prefer NAUTILUS_PREWALL_60D
        # or headline S5 arm B1_PL_FIXED_OHLC_CENTRAL_ETB_ALL, falling back to all sim rows.
        s5_head_rows = [
            r
            for r in sim_rows
            if r.get("strategy_id") == "S5_PAPER_RULE_REPLAY_V1"
            and r.get("arm_id") == "B1_PL_FIXED_OHLC_CENTRAL_ETB_ALL"
        ]
        agg_source = s5_head_rows or sim_rows

        trades_vals = [
            int(r["trades_count"]) for r in agg_source if r.get("trades_count") is not None
        ]
        fills_vals = [int(r["fills_count"]) for r in agg_source if r.get("fills_count") is not None]
        wins_vals = [int(r["wins_count"]) for r in agg_source if r.get("wins_count") is not None]
        losses_vals = [
            int(r["losses_count"]) for r in agg_source if r.get("losses_count") is not None
        ]
        net_vals = [float(r["net_pnl_usd"]) for r in agg_source if r.get("net_pnl_usd") is not None]
        gross_vals = [
            float(r["gross_pnl_usd"]) for r in agg_source if r.get("gross_pnl_usd") is not None
        ]
        comm_vals = [
            float(r["commissions_usd"]) for r in agg_source if r.get("commissions_usd") is not None
        ]
        lock_vals = [
            int(r["max_lock_tier_max"]) for r in sim_rows if r.get("max_lock_tier_max") is not None
        ]
        ratchet_vals = [
            int(r["trailing_ratchets"]) for r in sim_rows if r.get("trailing_ratchets") is not None
        ]
        tot_trades = sum(trades_vals) if trades_vals else None
        tot_wins = sum(wins_vals) if wins_vals else None
        tot_losses = sum(losses_vals) if losses_vals else None
        sim_wr = (
            round(tot_wins / tot_trades, 6)
            if tot_trades and tot_trades > 0 and tot_wins is not None
            else None
        )
        pf_vals = [
            float(r["profit_factor"])
            for r in agg_source
            if r.get("profit_factor") is not None and math.isfinite(float(r["profit_factor"]))
        ]
        sim_pf = round(sum(pf_vals) / len(pf_vals), 4) if pf_vals else None
        n60_row = n60_rows[0] if n60_rows else {}

        tca_p = per_symbol_tca_parity.get(sym, {})
        stops = _as_dict(tca_p.get("supervised_stops"))
        act_p = per_symbol_active_paper.get(sym, {})
        tv_s = per_symbol_tv_staged.get(sym, {})
        live_t1 = per_symbol_live_tier1.get(sym, {})

        sym_links = _as_dict(by_sym_links.get(sym))
        ts_link = _as_dict(
            sym_links.get("NAUTILUS_PREWALL_60D")
            or sym_links.get("NAUTILUS_H110_PAYOFF_PARITY")
            or sym_links.get("NAUTILUS_BEAR_2022_SAMPLE")
            or (next(iter(sym_links.values()), {}) if sym_links else {})
        )
        h114_active = bool(h114_modules) and (
            sym in h114_syms or bool(tinfo.get("in_full_prewall_60")) or sym in sym_links
        )

        out.append(
            {
                "symbol": sym,
                "catalog_tier": catalog_by_sym[sym]["tier"],
                **{key: catalog_by_sym[sym][key] for key in PAPER_PROFILE_SCHEMA},
                "in_core_symbols": sym in core_symbols,
                "in_full_prewall_60": bool(tinfo.get("in_full_prewall_60", False)),
                "in_bear_2022_2023_13": bool(tinfo.get("in_bear_2022_2023_13", False)),
                "in_calibrated_27": bool(tinfo.get("in_calibrated_27", False)),
                "has_tearsheet": sym in by_sym_links,
                "h114_sim_modules_active": h114_active,
                "h114_sim_modules_list_json": h114_modules_json,
                "category": tinfo.get("category"),
                "archetype": tinfo.get("archetype"),
                "preferred_side": tinfo.get("preferred_side"),
                "natr_pct": tinfo.get("natr_pct"),
                "mover_score": tinfo.get("mover_score"),
                "rth_min_trailing_pct": (
                    tinfo.get("rth_min_trailing_pct") if calibration_fit_valid else None
                ),
                "premarket_min_trailing_pct": (
                    tinfo.get("premarket_min_trailing_pct") if calibration_fit_valid else None
                ),
                "afterhours_min_trailing_pct": (
                    tinfo.get("afterhours_min_trailing_pct") if calibration_fit_valid else None
                ),
                "overnight_min_trailing_pct": (
                    tinfo.get("overnight_min_trailing_pct") if calibration_fit_valid else None
                ),
                "primary_bar_interval": ip.get("primary_bar_interval"),
                "confirmation_bar_interval": ip.get("confirmation_bar_interval"),
                "atr_period": _clean_int(ip.get("atr_period")),
                "rvol_window_bars": _clean_int(ip.get("rvol_window_bars")),
                "r_lock_preset": ip.get("r_lock_preset"),
                "min_reentry_lock_tier": _clean_int(ip.get("min_reentry_lock_tier")),
                "reentry_cooldown_secs": _clean_int(ip.get("reentry_cooldown_secs")),
                "adaptive_breakeven_trigger_pct": _clean_float(
                    ip.get("adaptive_breakeven_trigger_pct"), 6
                ),
                "fast_sell_non_noise_reversal_pct": _clean_float(
                    ip.get("fast_sell_non_noise_reversal_pct"), 6
                ),
                "spread_bps": _clean_float(ip.get("spread_bps"), 4),
                "ultra_liquid_tier": (
                    bool(ip["ultra_liquid_tier"]) if "ultra_liquid_tier" in ip else None
                ),
                "sim_prewall_only": sim_prewall_only,
                "calibration_fit_valid": bool(calibration_fit_valid),
                "sim_strategies_count": len({str(r["strategy_id"]) for r in sim_rows}),
                "sim_rows_count": len(sim_rows),
                "sim_trades_count": tot_trades,
                "sim_fills_count": sum(fills_vals) if fills_vals else None,
                "sim_wins_count": tot_wins,
                "sim_losses_count": tot_losses,
                "sim_win_rate": sim_wr,
                "sim_net_pnl_usd": round(sum(net_vals), 4) if net_vals else None,
                "sim_gross_pnl_usd": round(sum(gross_vals), 4) if gross_vals else None,
                "sim_commissions_usd": round(sum(comm_vals), 4) if comm_vals else None,
                "sim_profit_factor": sim_pf,
                "sim_max_lock_tier_max": max(lock_vals) if lock_vals else None,
                "sim_trailing_ratchets": sum(ratchet_vals) if ratchet_vals else None,
                "sim_nautilus_60d_net_pnl_usd": _clean_float(n60_row.get("net_pnl_usd"), 4),
                "sim_nautilus_60d_win_rate": _clean_float(n60_row.get("win_rate"), 6),
                "sim_nautilus_60d_profit_factor": _clean_float(n60_row.get("profit_factor"), 4),
                "paper_postwall_observational": True,
                "paper_lanes_json": json.dumps(list(tca_p.get("lanes") or [])),
                "paper_fills_count": _clean_int(tca_p.get("fills_count")),
                "paper_unique_orders_count": _clean_int(tca_p.get("unique_orders_count")),
                "paper_mean_is_bps": _clean_float(tca_p.get("mean_is_bps"), 4),
                "paper_order_mean_is_bps": _clean_float(tca_p.get("order_mean_is_bps"), 4),
                "paper_notional_weighted_is_bps": _clean_float(
                    tca_p.get("notional_weighted_is_bps"), 4
                ),
                "paper_p95_is_bps": _clean_float(tca_p.get("p95_is_bps"), 4),
                "paper_mean_markout_60s_bps": _clean_float(tca_p.get("mean_markout_60s_bps"), 4),
                "paper_total_commission_usd": _clean_float(
                    tca_p.get("total_commission_usd") if "total_commission_usd" in tca_p else None,
                    4,
                ),
                "paper_total_borrow_fee_usd": _clean_float(
                    tca_p.get("total_borrow_fee_usd") if "total_borrow_fee_usd" in tca_p else None,
                    4,
                ),
                "paper_supervised_stops_count": _clean_int(stops.get("stops_count")),
                "paper_supervised_stops_rule612_compliant": (
                    bool(stops["rule_612_compliant"])
                    if isinstance(stops.get("rule_612_compliant"), bool)
                    else None
                ),
                "paper_active_trailed_count": _clean_int(act_p.get("positions_count")),
                "paper_active_max_lock_tier": _clean_int(act_p.get("max_lock_tier")),
                "paper_fast_sell_armed": (
                    bool(act_p["fast_sell_armed"]) if "fast_sell_armed" in act_p else None
                ),
                "tca_parity_strata_count": _clean_int(tca_p.get("strata_count")),
                "tca_parity_slippage_drift_bps": _clean_float(tca_p.get("slippage_bps_drift"), 4),
                "tca_parity_fill_rate_drift": _clean_float(tca_p.get("fill_rate_drift"), 4),
                "tca_parity_within_2x_envelope": (
                    bool(tca_p["parity_within_2x_envelope"])
                    if isinstance(tca_p.get("parity_within_2x_envelope"), bool)
                    else None
                ),
                "tv_staged_tickets_count": _clean_int(tv_s.get("staged_tickets_count")),
                "tv_staged_presets_count": _clean_int(tv_s.get("staged_presets_count")),
                "tv_movers_rank": _clean_int(tv_s.get("movers_rank")),
                "tv_movers_score": _clean_float(tv_s.get("movers_score"), 4),
                "tv_movers_rvol": _clean_float(tv_s.get("movers_rvol"), 4),
                "tv_darkpool_trf_ratio": _clean_float(tv_s.get("darkpool_trf_ratio"), 4),
                "tv_calibrated_category": tv_s.get("calibrated_category"),
                "live_tier1_has_position": bool(live_t1),
                "live_tier1_side": live_t1.get("side"),
                "live_tier1_qty": _clean_float(live_t1.get("qty"), 6),
                "live_tier1_protected_shares": _clean_float(live_t1.get("protected_shares"), 6),
                "live_tier1_unprotected_shares": _clean_float(live_t1.get("unprotected_shares"), 6),
                "live_tier1_ext_hours_protected_shares": _clean_float(
                    live_t1.get("ext_hours_protected_shares"), 6
                ),
                "live_tier1_rule_612_compliant": live_t1.get("rule_612_compliant"),
                "live_tier1_unrealized_pl_usd": _clean_float(live_t1.get("unrealized_pl"), 4),
                "tearsheet_html_url": ts_link.get("html_url"),
                "tearsheet_plotly_json_url": ts_link.get("plotly_json_url"),
                "tearsheet_plotly_json_path": ts_link.get("plotly_json_path"),
                "mlflow_run_url": default_mlf_url,
            }
        )
    return out


def build_persymbol_e2e_manifest(
    *,
    data_root: Path | None = None,
    s5_run_dir: Path | None = None,
    s5_arm_keys: Sequence[str] = DEFAULT_S5_HEADLINE_ARMS,
    cutoff_iso: str = PREWALL_CUTOFF_ISO,
    manifest_path: Path | None = None,
    parquet_path: Path | None = None,
    summary_parquet_path: Path | None = None,
    tearsheets_base_url: str = "http://127.0.0.1:18793/tearsheets",
    mlflow_base_url: str = "http://127.0.0.1:15000",
    grafana_base_url: str = "http://127.0.0.1:13001",
    optuna_base_url: str = "http://127.0.0.1:18080",
    duckdb_ui_url: str = "http://127.0.0.1:4213",
    marimo_url: str = "http://127.0.0.1:12718",
) -> dict[str, Any]:
    """Build and atomically write the unified Per-Symbol 2020-2026 E2E manifest + Parquets."""
    t0 = time.monotonic()
    risk_sha = verify_risk_kernel_sha256()
    cutoff_date = disc.assert_pre_wall_date(cutoff_iso)

    root = data_root or _resolve_data_root()
    manifests_dir = root / "manifests"
    out_manifest = manifest_path or (manifests_dir / "persymbol_e2e_2020_2026_manifest.json")
    out_parquet = parquet_path or (manifests_dir / "persymbol_e2e_2020_2026_rows.parquet")
    out_summary_parquet = summary_parquet_path or (
        manifests_dir / "persymbol_unified_summary.parquet"
    )

    coverage_matrix = build_coverage_matrix_2020_2026(root, cutoff_iso=cutoff_date.isoformat())
    s5_rows, s5_meta = aggregate_s5_paper_rule_replay_rows(
        root,
        s5_run_dir=s5_run_dir,
        arm_keys=s5_arm_keys,
        cutoff_iso=cutoff_date.isoformat(),
    )
    trailing_map, cal_fit_status = _load_per_symbol_trailing_and_catalog_with_status(root)
    postwall_tca = load_postwall_paper_tca_by_symbol(root)
    per_symbol_tca_parity = load_per_symbol_tca_parity(root, postwall_tca)
    per_symbol_live_tier1 = load_per_symbol_live_tier1(root)
    per_symbol_active_paper = load_per_symbol_active_paper_positions(root)
    ticket_pack, per_symbol_tv_staged = load_per_symbol_tv_staged(root)

    sim_cov = _load_json_safe(manifests_dir / "sim_backtest_coverage_manifest.json")
    h109 = _load_first_json(
        manifests_dir,
        ("prewall_h109_falsification_dossier.json", "h109_prewall_dossier.json"),
    )
    h110 = _load_first_json(
        manifests_dir,
        ("prewall_h110_falsification_dossier.json", "h110_prewall_dossier.json"),
    )
    h111 = _load_first_json(
        manifests_dir,
        ("h111_prewall_dossier.json", "prewall_h111_falsification_dossier.json"),
    )
    h112 = _load_first_json(
        manifests_dir,
        ("h112_prewall_dossier.json", "prewall_h112_falsification_dossier.json"),
    )
    h113 = _load_first_json(
        manifests_dir,
        ("h113_prewall_dossier.json", "prewall_h113_falsification_dossier.json"),
    )
    h114 = _load_first_json(
        manifests_dir,
        ("h114_prewall_dossier.json", "prewall_h114_falsification_dossier.json"),
    )
    h115 = _load_first_json(
        manifests_dir,
        ("h115_prewall_dossier.json", "prewall_h115_falsification_dossier.json"),
    )
    h116 = _load_first_json(
        manifests_dir,
        ("h116_prewall_dossier.json", "prewall_h116_falsification_dossier.json"),
    )
    h116_tracking = _load_json_safe(manifests_dir / "h116_tracking_receipt.json")
    if h116 and h116_tracking:
        h116_mlf = dict(_as_dict(h116.get("mlflow")))
        track_mlf = _as_dict(h116_tracking.get("mlflow"))
        if track_mlf and (not h116_mlf.get("run_id") or not h116_mlf.get("experiment_name")):
            h116_mlf = {**h116_mlf, **track_mlf}
        h116 = {**h116, "mlflow": h116_mlf}
    h117_path = manifests_dir / "h117_prewall_dossier.json"
    h117 = _load_json_safe(h117_path)
    if h117_path.is_file() and not h117:
        raise ValueError(f"Unreadable or empty pre-wall dossier: {h117_path.name}")
    if h117 and not _h117_within_cutoff(h117, cutoff_iso):
        h117 = {}
    ml4t_man = _load_json_safe(manifests_dir / "ml4t_shap_tearsheet_manifest.json")
    bear_cat = _load_json_safe(manifests_dir / "nautilus_bear_2022_2023_catalog_manifest.json")
    postwall_regime_raw = _load_json_safe(manifests_dir / "postwall_recent_regime_manifest.json")
    postwall_recent_regime: dict[str, Any] = (
        {
            "available": True,
            "postwall_observational": True,
            "segregated_from_prewall": True,
            "manifest_path": str(manifests_dir / "postwall_recent_regime_manifest.json"),
            "window": postwall_regime_raw.get("window"),
            "generated_at_utc": postwall_regime_raw.get("generated_at_utc"),
            "strict_isolation_from_prewall_lake": bool(
                postwall_regime_raw.get("strict_isolation_from_prewall_lake", True)
            ),
        }
        if postwall_regime_raw
        else {
            "available": False,
            "postwall_observational": True,
            "segregated_from_prewall": True,
        }
    )

    six_gate_summary, mlflow_by_strat = _extract_six_gate_summary(
        h109=h109,
        h110=h110,
        h111=h111,
        h112=h112,
        h113=h113,
        h114=h114,
        h115=h115,
        h116=h116,
        h117=h117,
        sim_cov=sim_cov,
        ml4t_man=ml4t_man,
        s5_meta=s5_meta,
        bear_cat=bear_cat,
    )
    deep_links = discover_upstream_deep_links(
        root,
        mlflow_meta_by_strategy=mlflow_by_strat,
        tearsheets_base_url=tearsheets_base_url,
        mlflow_base_url=mlflow_base_url,
        grafana_base_url=grafana_base_url,
        optuna_base_url=optuna_base_url,
        duckdb_ui_url=duckdb_ui_url,
        marimo_url=marimo_url,
    )
    naut_rows = _extract_nautilus_per_symbol_rows(
        sim_cov=sim_cov,
        h110=h110,
        h114=h114,
        bear_cat=bear_cat,
        deep_links=deep_links,
    )

    by_sym_links = deep_links["by_symbol"]
    mlflow_links = deep_links["mlflow_experiments"]
    all_raw_rows = [*naut_rows, *s5_rows]

    enriched_rows: list[dict[str, Any]] = []
    s5_trades_by_sym: dict[str, int] = {}
    # H117 is portfolio-level and does not produce per-symbol trade rows.
    strategies_seen: set[str] = {H117_STRATEGY_ID} if h117 else set()
    for row in all_raw_rows:
        sym = assert_non_crypto_symbol(str(row["symbol"]))
        strat_id = str(row["strategy_id"])
        strategies_seen.add(strat_id)
        if strat_id == "S5_PAPER_RULE_REPLAY_V1":
            s5_trades_by_sym[sym] = s5_trades_by_sym.get(sym, 0) + int(row.get("trades_count") or 0)

        tinfo = trailing_map.get(sym, {})
        sym_links = by_sym_links.get(sym, {})
        strat_link = sym_links.get(strat_id) or sym_links.get("NAUTILUS_PREWALL_60D") or {}
        mlf_link = mlflow_links.get(strat_id, {})

        full_row: dict[str, Any] = {
            **row,
            "symbol": sym,
            "rth_min_trailing_pct": tinfo.get("rth_min_trailing_pct"),
            "premarket_min_trailing_pct": tinfo.get("premarket_min_trailing_pct"),
            "afterhours_min_trailing_pct": tinfo.get("afterhours_min_trailing_pct"),
            "overnight_min_trailing_pct": tinfo.get("overnight_min_trailing_pct"),
            "natr_pct": tinfo.get("natr_pct"),
            "mover_score": tinfo.get("mover_score"),
            "category": tinfo.get("category"),
            "archetype": tinfo.get("archetype"),
            "in_full_prewall_60": bool(tinfo.get("in_full_prewall_60", False)),
            "in_bear_2022_2023_13": bool(tinfo.get("in_bear_2022_2023_13", False)),
            "in_calibrated_27": bool(tinfo.get("in_calibrated_27", False)),
            "tearsheet_html_url": strat_link.get("html_url"),
            "tearsheet_plotly_json_path": strat_link.get("plotly_json_path"),
            "mlflow_experiment_id": mlf_link.get("experiment_id"),
            "mlflow_run_id": mlf_link.get("run_id"),
            "mlflow_run_url": mlf_link.get("run_url"),
        }
        enriched_rows.append(full_row)

    enriched_rows.sort(
        key=lambda r: (
            str(r["symbol"]),
            str(r["strategy_id"]),
            str(r["arm_id"]),
            int(r["year"]),
            str(r["leg"]),
        )
    )

    if enriched_rows:
        rows_df = pl.DataFrame(enriched_rows, schema=PARQUET_ROW_SCHEMA)
    else:
        rows_df = pl.DataFrame(schema=PARQUET_ROW_SCHEMA)
    _write_parquet_atomic(out_parquet, rows_df)

    # Identify core symbols (full-prewall 60 ∪ bear 13 ∪ calibrated 27 ∪ tearsheet ∪ paper/live).
    core_symbols: set[str] = set()
    for sym, tinfo in trailing_map.items():
        if (
            tinfo.get("in_full_prewall_60")
            or tinfo.get("in_bear_2022_2023_13")
            or tinfo.get("in_calibrated_27")
        ):
            core_symbols.add(sym)
    core_symbols.update(by_sym_links.keys())
    core_symbols.update(postwall_tca.keys())
    core_symbols.update(per_symbol_tca_parity.keys())
    core_symbols.update(per_symbol_live_tier1.keys())
    core_symbols.update(per_symbol_active_paper.keys())

    all_symbols = sorted(
        core_symbols | {r["symbol"] for r in enriched_rows} | set(per_symbol_tv_staged.keys())
    )
    symbol_catalog: list[dict[str, Any]] = []
    for sym in all_symbols:
        tinfo = trailing_map.get(sym, {})
        has_ts = sym in by_sym_links
        in_60 = bool(tinfo.get("in_full_prewall_60", False))
        in_bear = bool(tinfo.get("in_bear_2022_2023_13", False))
        in_cal = bool(tinfo.get("in_calibrated_27", False))
        in_paper = sym in postwall_tca
        in_live = sym in per_symbol_live_tier1
        s5_n = s5_trades_by_sym.get(sym, 0)
        badges: list[str] = []
        if in_live:
            badges.append("LiveTier1")
        if has_ts:
            badges.append("Tearsheet")
        if in_bear:
            badges.append("Bear22")
        if in_60:
            badges.append("Prewall60")
        if in_cal:
            badges.append("Cal27")
        if in_paper:
            badges.append("PaperTCA")
        if s5_n > 0:
            badges.append(f"S5:{s5_n}")
        tier = (
            0
            if (has_ts and in_bear)
            else (1 if (has_ts or in_live) else (2 if (in_60 or in_cal or in_paper) else 3))
        )
        symbol_catalog.append(
            {
                "value": sym,
                "label": f"{sym} ({', '.join(badges)})" if badges else sym,
                "tier": tier,
                "has_tearsheet": has_ts,
                "in_full_prewall_60": in_60,
                "in_bear_2022_2023_13": in_bear,
                "in_calibrated_27": in_cal,
                "has_postwall_paper_tca": in_paper,
                "has_live_tier1_position": in_live,
                "s5_trades": s5_n,
                **_symbol_paper_profile(
                    sym,
                    tinfo,
                    per_symbol_tv_staged.get(sym, {}),
                    per_symbol_active_paper.get(sym, {}),
                ),
            }
        )
    symbol_catalog.sort(
        key=lambda item: (int(item["tier"]), -int(item["s5_trades"]), item["value"])
    )

    summary_rows = _build_unified_summary_rows(
        all_symbols=all_symbols,
        core_symbols=core_symbols,
        symbol_catalog=symbol_catalog,
        enriched_rows=enriched_rows,
        trailing_map=trailing_map,
        per_symbol_tca_parity=per_symbol_tca_parity,
        per_symbol_active_paper=per_symbol_active_paper,
        per_symbol_tv_staged=per_symbol_tv_staged,
        per_symbol_live_tier1=per_symbol_live_tier1,
        by_sym_links=by_sym_links,
        mlflow_links=mlflow_links,
        h114=h114,
        calibration_fit_valid=bool(cal_fit_status["calibration_fit_valid"]),
    )
    if summary_rows:
        summary_df = pl.DataFrame(summary_rows, schema=UNIFIED_SUMMARY_SCHEMA)
    else:
        summary_df = pl.DataFrame(schema=UNIFIED_SUMMARY_SCHEMA)
    _write_parquet_atomic(out_summary_parquet, summary_df)

    n_trials_cum = read_trial_ledger_cumulative_k(manifests_dir / "prewall_trial_ledger.jsonl")
    provenance_bundle = build_provenance_bundle(
        study_id="persymbol_e2e_2020_2026_manifest",
        fill_model="NAUTILUS_L1_PLUS_HFTBACKTEST_QUEUE",
        latency_model="SIM_CAL_ALPACA_1000RPM",
        cost_table={
            "sim_1x_bps": 4.0,
            "sim_2x_bps": 8.0,
            "paper_live_observed_tca_symbols": len(postwall_tca),
        },
        seed=0,
        claim_ceiling="PREWALL_FALSIFICATION_PAPER_ONLY",
        n_trials_cumulative=n_trials_cum,
        dataset_frame=summary_df if summary_df.height > 0 else rows_df,
        dataset_metadata={
            "unique_symbols_count": len(all_symbols),
            "core_symbols_count": len(core_symbols),
            "parquet_rows_count": len(enriched_rows),
            "unified_summary_rows_count": len(summary_rows),
            "strategies_present": sorted(strategies_seen),
        },
        data_root=root,
        split_config=SplitConfigV1(prewall_cutoff=cutoff_date.isoformat()),
        repo_root=REPO_ROOT,
    )
    provenance_dict = provenance_bundle.model_dump(mode="json")

    core_symbol_rows = [r for r in enriched_rows if r["symbol"] in core_symbols]

    manifest_payload: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "paper_only": True,
        "live_execution_enabled": False,
        "risk_kernel_sha256": risk_sha,
        "risk_kernel_sha256_match": risk_sha == EXPECTED_RISK_SHA256,
        "causal_pit_enforced": True,
        "calibration_fit_valid": bool(cal_fit_status["calibration_fit_valid"]),
        **(
            {"calibration_fit_rejected_reason": cal_fit_status["calibration_rejected_reason"]}
            if cal_fit_status.get("calibration_rejected_reason") is not None
            else {}
        ),
        "prewall_cutoff_iso": cutoff_date.isoformat(),
        "asset_classes": ["US_EQUITIES", "US_OPTIONS"],
        "crypto_excluded": True,
        "zero_custom_html_js": True,
        "provenance": provenance_dict["manifest"],
        "provenance_bundle": provenance_dict,
        "parquet_rows_path": str(out_parquet),
        "parquet_rows_count": len(enriched_rows),
        "unified_summary_parquet_path": str(out_summary_parquet),
        "unified_summary_rows_count": len(summary_rows),
        "core_symbol_rows_count": len(core_symbol_rows),
        "unique_symbols_count": len(all_symbols),
        "core_symbols_count": len(core_symbols),
        "strategies_present": sorted(strategies_seen),
        "s5_paper_rule_replay": s5_meta,
        "coverage_matrix_2020_2026": coverage_matrix,
        "strategy_six_gate_summary": six_gate_summary,
        "symbol_catalog": symbol_catalog,
        "per_symbol_trailing_and_risk": {sym: trailing_map[sym] for sym in sorted(trailing_map)},
        "core_symbol_rows": core_symbol_rows,
        "postwall_paper_tca_by_symbol": postwall_tca,
        "per_symbol_tca_parity": per_symbol_tca_parity,
        "per_symbol_active_paper_positions": per_symbol_active_paper,
        "per_symbol_tv_staged": per_symbol_tv_staged,
        "per_symbol_live_tier1": per_symbol_live_tier1,
        "postwall_paper_tca_symbols": len(postwall_tca),
        "tca_parity_symbols": len(per_symbol_tca_parity),
        "live_tier1_symbols": len(per_symbol_live_tier1),
        "ticket_pack": ticket_pack,
        "tv_staged_symbols": len(per_symbol_tv_staged) if ticket_pack["reason"] is None else None,
        "postwall_recent_regime_summary": postwall_recent_regime,
        "upstream_deep_links": deep_links,
        "elapsed_secs": round(time.monotonic() - t0, 2),
    }
    _write_json_atomic(out_manifest, manifest_payload)
    return manifest_payload


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build unified Per-Symbol 2020-2026 E2E Strategy Performance Manifest."
    )
    parser.add_argument("--data-root", type=Path, default=None)
    parser.add_argument("--s5-run-dir", type=Path, default=None)
    parser.add_argument("--cutoff-iso", type=str, default=PREWALL_CUTOFF_ISO)
    parser.add_argument("--manifest-path", type=Path, default=None)
    parser.add_argument("--parquet-path", type=Path, default=None)
    parser.add_argument("--summary-parquet-path", type=Path, default=None)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    doc = build_persymbol_e2e_manifest(
        data_root=args.data_root,
        s5_run_dir=args.s5_run_dir,
        cutoff_iso=args.cutoff_iso,
        manifest_path=args.manifest_path,
        parquet_path=args.parquet_path,
        summary_parquet_path=args.summary_parquet_path,
    )
    print(
        json.dumps(
            {
                "PERSYMBOL_E2E_MANIFEST_OK": 1,
                "schema_version": doc["schema_version"],
                "prewall_cutoff_iso": doc["prewall_cutoff_iso"],
                "unique_symbols_count": doc["unique_symbols_count"],
                "core_symbols_count": doc["core_symbols_count"],
                "parquet_rows_count": doc["parquet_rows_count"],
                "unified_summary_rows_count": doc["unified_summary_rows_count"],
                "strategies_present": doc["strategies_present"],
                "coverage_years": [r["year"] for r in doc["coverage_matrix_2020_2026"]],
                "postwall_paper_tca_symbols": doc["postwall_paper_tca_symbols"],
                "tca_parity_symbols": doc["tca_parity_symbols"],
                "live_tier1_symbols": doc["live_tier1_symbols"],
                "ticket_pack": doc["ticket_pack"],
                "tv_staged_symbols": doc["tv_staged_symbols"],
                "parquet_rows_path": doc["parquet_rows_path"],
                "unified_summary_parquet_path": doc["unified_summary_parquet_path"],
                "elapsed_secs": doc["elapsed_secs"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
