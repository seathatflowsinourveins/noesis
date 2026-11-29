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
from pathlib import Path
from typing import Any

import duckdb
import polars as pl

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from tier0_sota import discovery as disc  # noqa: E402

EXPECTED_RISK_SHA256 = "ad8071dcd4196c4c529c02107114ebfdda6692bc9d7c220031f1b19ea3e4d847"
SCHEMA_VERSION = "tier0.persymbol-e2e-2020-2026-manifest.v1"
PREWALL_CUTOFF_ISO = disc.DISCOVERY_WALL_ISO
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


def _resolve_data_root() -> Path:
    default_root = r"Z:\sota-data" if os.name == "nt" else "/mnt/z/sota-data"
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
            base.filter(pl.col("_d") > pl.lit(cutoff_date)).select(pl.len()).collect().item() or 0
        )
        pre = base.filter(pl.col("_d") <= pl.lit(cutoff_date)).with_columns(
            pl.col("_d").dt.year().alias("_yr")
        )
        aggs = [pl.col("_d").n_unique().alias("days")]
        if symbol_col and symbol_col in schema.names():
            aggs.append(pl.col("_sym").n_unique().alias("syms"))
        agg_df = pre.group_by("_yr").agg(aggs).collect()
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
    max_day_val = base.select(pl.col("day").max()).collect().item()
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
        .collect()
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


def load_per_symbol_trailing_and_catalog(data_root: Path) -> dict[str, dict[str, Any]]:
    """Join calibrated trailing floors (DuckDB/JSON) + full-prewall 60 + bear-2022 13 catalogs."""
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

    # 1. Calibrated trailing floors & indicator profiles from DuckDB (read-only) with JSON fallback.
    cal_loaded = False
    cal_db = manifests / "historical_extreme_mover_calibration.duckdb"
    if cal_db.is_file():
        try:
            with duckdb.connect(str(cal_db), read_only=True) as con:
                tables = {str(r[0]) for r in con.execute("SHOW TABLES").fetchall()}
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
                ind_rows: list[tuple[Any, ...]] = []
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
            for row in q_rows:
                sym = str(row[0] or "").strip().upper()
                if not sym or is_crypto_symbol(sym):
                    continue
                rec = _entry(sym)
                rec["category"] = str(row[1]) if row[1] is not None else None
                rec["archetype"] = str(row[2]) if row[2] is not None else None
                rec["preferred_side"] = str(row[3]) if row[3] is not None else None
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
        except Exception:  # noqa: BLE001
            cal_loaded = False

    if not cal_loaded:
        cal_json = _load_first_json(
            manifests,
            (
                "historical_extreme_mover_calibration_manifest.json",
                "prewall_early_mover_calibration_manifest.json",
            ),
        )
        ind_map_json = _as_dict(cal_json.get("per_symbol_indicator_interval_profiles"))
        for item in cal_json.get("per_symbol_min_trailing_floor") or []:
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

    return info


def load_postwall_paper_tca_by_symbol(data_root: Path) -> dict[str, dict[str, Any]]:
    """Read live paper TCA per symbol from PA1..PA3 DuckDBs (strictly postwall_observational)."""
    manifests = data_root / "manifests"
    agg: dict[str, dict[str, Any]] = {}
    for lane_num, db_name in (
        ("PA1", "paper_lane_pa1.duckdb"),
        ("PA2", "paper_lane_pa2.duckdb"),
        ("PA3", "paper_lane_pa3.duckdb"),
    ):
        db_path = manifests / db_name
        if not db_path.is_file():
            continue
        try:
            with duckdb.connect(str(db_path), read_only=True) as con:
                tables = {r[0] for r in con.execute("SHOW TABLES").fetchall()}
                if "paper_tca_fills" not in tables:
                    continue
                q_rows = con.execute(
                    """
                    SELECT upper(symbol) AS sym,
                           COUNT(*) AS fills_n,
                           AVG(implementation_shortfall_bps) AS mean_is,
                           MEDIAN(implementation_shortfall_bps) AS med_is,
                           QUANTILE_CONT(implementation_shortfall_bps, 0.95) AS p95_is,
                           AVG(markout_60s_bps) AS mean_mk60,
                           AVG(total_net_cost_bps) AS mean_net_cost,
                           SUM(COALESCE(commission_usd, 0.0)) AS comm_usd,
                           SUM(COALESCE(borrow_fee_usd, 0.0)) AS borrow_usd,
                           MIN(ts_utc) AS first_ts,
                           MAX(ts_utc) AS last_ts
                    FROM paper_tca_fills
                    WHERE symbol IS NOT NULL AND trim(symbol) <> ''
                    GROUP BY upper(symbol)
                    """
                ).fetchall()
            for row in q_rows:
                sym = str(row[0] or "").strip().upper()
                if not sym or is_crypto_symbol(sym):
                    continue
                fills_n = int(row[1] or 0)
                if fills_n <= 0:
                    continue
                cur = agg.setdefault(
                    sym,
                    {
                        "symbol": sym,
                        "postwall_observational": True,
                        "segregated_from_prewall": True,
                        "lanes": [],
                        "fills_count": 0,
                        "_weighted_is": 0.0,
                        "_weighted_mk60": 0.0,
                        "_mk60_n": 0,
                        "_weighted_net_cost": 0.0,
                        "_net_cost_n": 0,
                        "p95_is_bps": None,
                        "total_commission_usd": 0.0,
                        "total_borrow_fee_usd": 0.0,
                        "first_fill_utc": None,
                        "last_fill_utc": None,
                    },
                )
                cur["lanes"].append(lane_num)
                cur["fills_count"] += fills_n
                if row[2] is not None and math.isfinite(float(row[2])):
                    cur["_weighted_is"] += float(row[2]) * fills_n
                if row[4] is not None and math.isfinite(float(row[4])):
                    prev_p95 = cur["p95_is_bps"]
                    val_p95 = float(row[4])
                    cur["p95_is_bps"] = (
                        round(max(prev_p95, val_p95), 4)
                        if prev_p95 is not None
                        else round(val_p95, 4)
                    )
                if row[5] is not None and math.isfinite(float(row[5])):
                    cur["_weighted_mk60"] += float(row[5]) * fills_n
                    cur["_mk60_n"] += fills_n
                if row[6] is not None and math.isfinite(float(row[6])):
                    cur["_weighted_net_cost"] += float(row[6]) * fills_n
                    cur["_net_cost_n"] += fills_n
                cur["total_commission_usd"] = round(
                    cur["total_commission_usd"] + float(row[7] or 0.0), 4
                )
                cur["total_borrow_fee_usd"] = round(
                    cur["total_borrow_fee_usd"] + float(row[8] or 0.0), 4
                )
                first_s = str(row[9]) if row[9] is not None else None
                last_s = str(row[10]) if row[10] is not None else None
                if first_s and (cur["first_fill_utc"] is None or first_s < cur["first_fill_utc"]):
                    cur["first_fill_utc"] = first_s
                if last_s and (cur["last_fill_utc"] is None or last_s > cur["last_fill_utc"]):
                    cur["last_fill_utc"] = last_s
        except (duckdb.Error, OSError) as exc:
            sys.stderr.write(f"[WARN] skipping unreadable paper TCA db {db_path.name}: {exc}\n")

    final: dict[str, dict[str, Any]] = {}
    for sym, cur in sorted(agg.items()):
        n = int(cur["fills_count"])
        final[sym] = {
            "symbol": sym,
            "postwall_observational": True,
            "segregated_from_prewall": True,
            "lanes": sorted(set(cur["lanes"])),
            "fills_count": n,
            "mean_is_bps": round(cur["_weighted_is"] / n, 4) if n > 0 else None,
            "p95_is_bps": cur["p95_is_bps"],
            "mean_markout_60s_bps": (
                round(cur["_weighted_mk60"] / cur["_mk60_n"], 4) if cur["_mk60_n"] > 0 else None
            ),
            "mean_total_net_cost_bps": (
                round(cur["_weighted_net_cost"] / cur["_net_cost_n"], 4)
                if cur["_net_cost_n"] > 0
                else None
            ),
            "total_commission_usd": cur["total_commission_usd"],
            "total_borrow_fee_usd": cur["total_borrow_fee_usd"],
            "first_fill_utc": cur["first_fill_utc"],
            "last_fill_utc": cur["last_fill_utc"],
        }
    return final


def discover_upstream_deep_links(
    data_root: Path,
    *,
    mlflow_meta_by_strategy: Mapping[str, Mapping[str, Any]],
    tearsheets_base_url: str = "http://127.0.0.1:8793/tearsheets",
    mlflow_base_url: str = "http://127.0.0.1:5000",
    grafana_base_url: str = "http://127.0.0.1:3001",
    optuna_base_url: str = "http://127.0.0.1:8080",
    duckdb_ui_url: str = "http://127.0.0.1:4213",
    marimo_url: str = "http://127.0.0.1:2718",
) -> dict[str, Any]:
    """Index all unmodified Caddy HTML/.plotly.json tearsheets & upstream deep-link pointers."""
    ts_dir = data_root / "manifests" / "tearsheets"
    by_symbol: dict[str, dict[str, Any]] = {}
    portfolio_tearsheets: list[dict[str, Any]] = []

    if ts_dir.is_dir():
        for html_file in sorted(ts_dir.glob("*.html")):
            fname = html_file.name
            url = f"{tearsheets_base_url.rstrip('/')}/{fname}"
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
                        "filename": fname,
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
        try:
            with duckdb.connect(str(sim_audit_db), read_only=True) as con:
                sim_audit_tables = sorted(str(r[0]) for r in con.execute("SHOW TABLES").fetchall())
        except Exception:  # noqa: BLE001
            sim_audit_tables = []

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


def _extract_six_gate_summary(
    *,
    h109: Mapping[str, Any],
    h110: Mapping[str, Any],
    h111: Mapping[str, Any] | None = None,
    h112: Mapping[str, Any] | None = None,
    h113: Mapping[str, Any] | None = None,
    h114: Mapping[str, Any] | None = None,
    h115: Mapping[str, Any] | None = None,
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
            l1_leg = _as_dict(l1_blk.get(leg) or lo.get("l1_markout"))
            f1 = _as_dict(lo.get("falsification_1x_4bps") or lo.get("falsification_1x"))
            f2 = _as_dict(lo.get("falsification_2x_8bps") or lo.get("falsification_2x"))
            legs_out[leg] = {
                "verdict": str(lo.get("verdict") or verdict.get(f"{leg.lower()}_verdict") or ""),
                "gates_passed_count": _clean_int(lo.get("gates_passed_count")),
                "n_trades": _clean_int(f1.get("n_trades")),
                "mean_1x_bps": _clean_float(f1.get("mean_bps"), 4),
                "mean_2x_bps": _clean_float(f2.get("mean_bps"), 4),
                "dsr": _clean_float(f1.get("dsr"), 4),
                "pbo": _clean_float(lo.get("empirical_pbo"), 4),
                "spa_p": _clean_float(f1.get("spa_p"), 4),
                "hac_t": _clean_float(f1.get("hac_t"), 4),
                "l1_markout_bps": _clean_float(l1_leg.get("mean_markout_bps"), 4),
                "l1_passive_filled": _clean_int(l1_leg.get("passive_filled")),
            }
        entry: dict[str, Any] = {
            "strategy_id": strat_id,
            "hypothesis_id": str(doc.get("hypothesis_id") or strat_id),
            "prewall_cutoff_iso": str(doc.get("prewall_cutoff_iso") or PREWALL_CUTOFF_ISO),
            "overall_verdict": str(verdict.get("overall_verdict") or "UNVERIFIED"),
            "cross_leg_promoted": bool(verdict.get("cross_leg_promoted", False)),
            "cumulative_trials_total": _clean_int(trial_acc.get("cumulative_trials_total")),
            "hlz_t_hurdle": _clean_float(trial_acc.get("hlz_t_hurdle"), 4),
            "legs": legs_out,
            "mlflow_experiment_id": str(mlf.get("experiment_id") or "") or None,
            "mlflow_run_id": str(mlf.get("run_id") or "") or None,
        }
        bear_blk = _as_dict(doc.get("bear_2022_2023_stress_block"))
        if bear_blk:
            entry["bear_2022_2023_stress_block"] = {
                "executed": bool(bear_blk.get("executed", False)),
                "n_trades": _clean_int(bear_blk.get("n_trades")),
                "mean_1x_bps": _clean_float(bear_blk.get("mean_1x_bps"), 4),
                "win_rate_pct": _clean_float(bear_blk.get("win_rate_pct"), 4),
                "total_return_pct": _clean_float(bear_blk.get("total_return_pct"), 4),
                "max_drawdown_pct": _clean_float(bear_blk.get("max_drawdown_pct"), 4),
            }
        if any(k in doc for k in ("auto_reverses", "auto_reentries", "unprotected_shares_count")):
            entry["auto_reverses"] = _clean_int(doc.get("auto_reverses"))
            entry["auto_reentries"] = _clean_int(doc.get("auto_reentries"))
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
    bear_cat: Mapping[str, Any],
    deep_links: Mapping[str, Any],
) -> list[dict[str, Any]]:
    """Extract per-symbol rows from Nautilus 60d empirical, H110 payoff parity & Bear 2022."""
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

    # 3. NAUTILUS_BEAR_2022_SAMPLE per-symbol catalog & tearsheet rows.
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


def build_persymbol_e2e_manifest(
    *,
    data_root: Path | None = None,
    s5_run_dir: Path | None = None,
    s5_arm_keys: Sequence[str] = DEFAULT_S5_HEADLINE_ARMS,
    cutoff_iso: str = PREWALL_CUTOFF_ISO,
    manifest_path: Path | None = None,
    parquet_path: Path | None = None,
    tearsheets_base_url: str = "http://127.0.0.1:8793/tearsheets",
    mlflow_base_url: str = "http://127.0.0.1:5000",
    grafana_base_url: str = "http://127.0.0.1:3001",
    optuna_base_url: str = "http://127.0.0.1:8080",
    duckdb_ui_url: str = "http://127.0.0.1:4213",
    marimo_url: str = "http://127.0.0.1:2718",
) -> dict[str, Any]:
    """Build and atomically write the unified Per-Symbol 2020-2026 E2E manifest + Parquet table."""
    t0 = time.monotonic()
    risk_sha = verify_risk_kernel_sha256()
    cutoff_date = disc.assert_pre_wall_date(cutoff_iso)

    root = data_root or _resolve_data_root()
    manifests_dir = root / "manifests"
    out_manifest = manifest_path or (manifests_dir / "persymbol_e2e_2020_2026_manifest.json")
    out_parquet = parquet_path or (manifests_dir / "persymbol_e2e_2020_2026_rows.parquet")

    coverage_matrix = build_coverage_matrix_2020_2026(root, cutoff_iso=cutoff_date.isoformat())
    s5_rows, s5_meta = aggregate_s5_paper_rule_replay_rows(
        root,
        s5_run_dir=s5_run_dir,
        arm_keys=s5_arm_keys,
        cutoff_iso=cutoff_date.isoformat(),
    )
    trailing_map = load_per_symbol_trailing_and_catalog(root)
    postwall_tca = load_postwall_paper_tca_by_symbol(root)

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
        bear_cat=bear_cat,
        deep_links=deep_links,
    )

    by_sym_links = deep_links["by_symbol"]
    mlflow_links = deep_links["mlflow_experiments"]
    all_raw_rows = [*naut_rows, *s5_rows]

    enriched_rows: list[dict[str, Any]] = []
    s5_trades_by_sym: dict[str, int] = {}
    strategies_seen: set[str] = set()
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

    # Identify core symbols (full-prewall 60 ∪ bear 13 ∪ calibrated 27 ∪ tearsheet ∪ active paper).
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

    all_symbols = sorted(core_symbols | {r["symbol"] for r in enriched_rows})
    symbol_catalog: list[dict[str, Any]] = []
    for sym in all_symbols:
        tinfo = trailing_map.get(sym, {})
        has_ts = sym in by_sym_links
        in_60 = bool(tinfo.get("in_full_prewall_60", False))
        in_bear = bool(tinfo.get("in_bear_2022_2023_13", False))
        in_cal = bool(tinfo.get("in_calibrated_27", False))
        in_paper = sym in postwall_tca
        s5_n = s5_trades_by_sym.get(sym, 0)
        badges: list[str] = []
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
            else (1 if has_ts else (2 if (in_60 or in_cal or in_paper) else 3))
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
                "s5_trades": s5_n,
            }
        )
    symbol_catalog.sort(
        key=lambda item: (int(item["tier"]), -int(item["s5_trades"]), item["value"])
    )

    core_symbol_rows = [r for r in enriched_rows if r["symbol"] in core_symbols]

    manifest_payload: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "paper_only": True,
        "live_execution_enabled": False,
        "risk_kernel_sha256": risk_sha,
        "risk_kernel_sha256_match": risk_sha == EXPECTED_RISK_SHA256,
        "causal_pit_enforced": True,
        "prewall_cutoff_iso": cutoff_date.isoformat(),
        "asset_classes": ["US_EQUITIES", "US_OPTIONS"],
        "crypto_excluded": True,
        "zero_custom_html_js": True,
        "parquet_rows_path": str(out_parquet),
        "parquet_rows_count": len(enriched_rows),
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
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    doc = build_persymbol_e2e_manifest(
        data_root=args.data_root,
        s5_run_dir=args.s5_run_dir,
        cutoff_iso=args.cutoff_iso,
        manifest_path=args.manifest_path,
        parquet_path=args.parquet_path,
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
                "strategies_present": doc["strategies_present"],
                "coverage_years": [r["year"] for r in doc["coverage_matrix_2020_2026"]],
                "postwall_paper_tca_symbols": len(doc["postwall_paper_tca_by_symbol"]),
                "parquet_rows_path": doc["parquet_rows_path"],
                "elapsed_secs": doc["elapsed_secs"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
