"""All-Market 5-Pillar Quant & 11-GICS Sector Rotation Ranker (Advisory-Only).

Upstream-only implementation using pinned Polars, DuckDB, PyArrow, and Pydantic v2
with zero custom frameworks, zero self-built charts, and fail-closed advisory bounds
(`order_eligible: Literal[False] = False` on every symbol and sector row).

Implements:
- Deterministic SEC 4-digit SIC -> 11 GICS sectors (`XLK..XLC`) + explicit `UNMAPPED`
  fallback (never silently drops unmapped tickers) + subtheme ETF tags (`SOXX`, `IBB`,
  `KRE`, `IWM`) + direct ETF recognition (`is_etf=True`).
- Vectorized Polars (`compute_all_market_5pillar_polars`) and DuckDB SQL
  (`compute_all_market_5pillar_duckdb`) engines with exact numerical parity
  (`abs(diff) < 1e-9`) across all 5 pillars, locked H128 `ANTI_CHASE_MEAN_REVERSION`
  bands, and single-pass cross-sector rotation metrics.
- Full 11-GICS Sector Rotation Board (`build_sector_rotation_board`) always emitting
  all 11 sectors (`LIVE_COHORT` or `NO_ACTIVE_MOVERS`) plus `UNMAPPED` when present.
- Zero-truncation unified live snapshot loader (`load_live_all_market_5pillar_snapshot`)
  with atomic Parquet writer (`write_all_market_5pillar_parquets`) and CLI entrypoint.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import os
import re
import tempfile
import time
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Final, Literal
from zoneinfo import ZoneInfo

import duckdb
import polars as pl
from pydantic import BaseModel, ConfigDict, Field

from tier0_sota.live import ranking_contract as rc
from tier0_sota.live.stage_manifest import extract_scan_code_digest, resolve_running_code_digest

_NY_TZ = ZoneInfo("America/New_York")
SCHEMA_VERSION: Final[str] = "tier0.all-market-sector-rank.v1"
LIVE_5PILLAR_PARQUET_FILENAME: Final[str] = "all_market_5pillar_live.parquet"
LIVE_SECTOR_BOARD_PARQUET_FILENAME: Final[str] = "sector_rotation_live.parquet"
DEFAULT_MAX_PARQUET_AGE_SECONDS: Final[float] = rc.SOURCE_FRESHNESS_CEILING_SECONDS
H128_EXTENDED_THRESHOLD_PCT: Final[float] = 12.0
H128_ELEVATED_THRESHOLD_PCT: Final[float] = 6.0
H128_IGNITION_THRESHOLD_PCT: Final[float] = 2.0
H128_COMPOSITE_CAP: Final[float] = 55.0
NATR_FLOOR_PCT: Final[float] = 0.25
DEFAULT_NATR_PCT: Final[float] = 1.5
FRACTIONAL_NATR_THRESHOLD: Final[float] = 0.5
DEFAULT_SPREAD_BPS: Final[float] = 25.0
_SIC_ASCII_RE: Final[re.Pattern[str]] = re.compile(r"^([0-9]{1,4})(?:\.0+)?$")

GICS_SECTORS: Final[tuple[tuple[str, str, str], ...]] = (
    ("XLK", "Information Technology", "XLK"),
    ("XLF", "Financials", "XLF"),
    ("XLE", "Energy", "XLE"),
    ("XLV", "Health Care", "XLV"),
    ("XLI", "Industrials", "XLI"),
    ("XLY", "Consumer Discretionary", "XLY"),
    ("XLP", "Consumer Staples", "XLP"),
    ("XLU", "Utilities", "XLU"),
    ("XLB", "Materials", "XLB"),
    ("XLRE", "Real Estate", "XLRE"),
    ("XLC", "Communication Services", "XLC"),
)
GICS_SECTOR_NAMES: Final[dict[str, str]] = {code: name for code, name, _ in GICS_SECTORS}
GICS_SECTOR_ETFS: Final[dict[str, str]] = {code: etf for code, _, etf in GICS_SECTORS}
GICS_SECTOR_CODES: Final[frozenset[str]] = frozenset(GICS_SECTOR_NAMES)
UNMAPPED_SECTOR_CODE: Final[str] = "UNMAPPED"
UNMAPPED_SECTOR_NAME: Final[str] = "Unmapped / Broad Benchmark"

# Direct ETF recognition: (sector_code, subtheme_etf)
DIRECT_ETF_MAP: Final[dict[str, tuple[str, str]]] = {
    "XLK": ("XLK", ""),
    "XLF": ("XLF", ""),
    "XLE": ("XLE", ""),
    "XLV": ("XLV", ""),
    "XLI": ("XLI", ""),
    "XLY": ("XLY", ""),
    "XLP": ("XLP", ""),
    "XLU": ("XLU", ""),
    "XLB": ("XLB", ""),
    "XLRE": ("XLRE", ""),
    "XLC": ("XLC", ""),
    "SOXX": ("XLK", "SOXX"),
    "SMH": ("XLK", "SOXX"),
    "IBB": ("XLV", "IBB"),
    "XBI": ("XLV", "IBB"),
    "KRE": ("XLF", "KRE"),
    "IWM": (UNMAPPED_SECTOR_CODE, "IWM"),
    "SPY": (UNMAPPED_SECTOR_CODE, ""),
    "QQQ": (UNMAPPED_SECTOR_CODE, ""),
    "RSP": (UNMAPPED_SECTOR_CODE, ""),
    "VIXY": (UNMAPPED_SECTOR_CODE, ""),
}

NUMERIC_PARITY_COLUMNS: Final[tuple[str, ...]] = (
    "p1_velocity_score",
    "p2_microstructure_score",
    "p3_technical_mtf_score",
    "p4_sector_alpha_score",
    "p5_catalyst_quality_score",
    "composite_5pillar_score",
    "sigma_breakout",
    "sector_median_chg_pct",
    "sector_rs_vs_market",
    "sector_breadth_pct_up",
    "rel_alpha_vs_sector",
    "sector_percentile",
)

RANKED_OUTPUT_COLUMNS: Final[tuple[str, ...]] = (
    "market_rank",
    "sector_rank",
    "symbol",
    "exchange",
    "company_name",
    "sic",
    "sector_code",
    "sector_name",
    "sector_etf",
    "subtheme_etf",
    "is_etf",
    "sector_mapping_source",
    "price_tier",
    "stage",
    "side",
    "session",
    "last_price",
    "daily_chg_pct",
    "intraday_from_open_pct",
    "tod_rvol",
    "tod_rvol_source",
    "dollar_vol",
    "spread_bps",
    "vol_buildup_ratio",
    "hidden_volume_ratio",
    "darkpool_trf_ratio",
    "natr_pct",
    "vwap_dist_pct",
    "avwap_dist_pct",
    "avwap_provenance",
    "as_of_utc",
    "scenario_cohort",
    "mtf_aligned_intervals",
    "wick_rejection_ratio",
    "catalyst_score",
    "confidence_score",
    "disarm_count",
    "historical_edge_tier",
    "low_rvol_demoted",
    "h128_anti_chase_band",
    "sigma_breakout",
    "sector_member_count",
    "sector_median_chg_pct",
    "sector_rs_vs_market",
    "sector_breadth_pct_up",
    "rel_alpha_vs_sector",
    "sector_percentile",
    "p1_velocity_score",
    "p2_microstructure_score",
    "p3_technical_mtf_score",
    "p4_sector_alpha_score",
    "p5_catalyst_quality_score",
    "composite_5pillar_score",
    "order_eligible",
    "schema_version",
)

SECTOR_BOARD_COLUMNS: Final[tuple[str, ...]] = (
    "sector_composite_rank",
    "sector_code",
    "sector_name",
    "sector_etf",
    "coverage_status",
    "sector_rotation_state",
    "active_movers_count",
    "sector_breadth_pct_up",
    "breadth_delta_from_50",
    "sector_median_chg_pct",
    "sector_mean_chg_pct",
    "sector_rs_vs_market",
    "sector_sigma_breakout_median",
    "sector_avg_tod_rvol",
    "sector_total_dollar_vol",
    "sector_extreme_movers_count",
    "sector_h128_extended_count",
    "sector_avg_p1",
    "sector_avg_p2",
    "sector_avg_p3",
    "sector_avg_p4",
    "sector_avg_p5",
    "sector_avg_5pillar_score",
    "sector_composite_score",
    "top_alpha_symbol",
    "top_alpha_chg_pct",
    "top_laggard_symbol",
    "top_laggard_chg_pct",
    "order_eligible",
    "schema_version",
)


class AllMarket5PillarRow(BaseModel):
    """Advisory-only 5-pillar ranked equity/ETF row (`order_eligible=False` immutable)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    market_rank: int = Field(ge=1)
    sector_rank: int = Field(ge=1)
    symbol: str = Field(min_length=1)
    exchange: str = ""
    company_name: str = ""
    sic: str = ""
    sector_code: str
    sector_name: str
    sector_etf: str = ""
    subtheme_etf: str = ""
    is_etf: bool = False
    sector_mapping_source: str = "UNMAPPED"
    price_tier: str = "UNKNOWN"
    stage: str = "UNKNOWN"
    side: str = "BUY"
    session: str = "RTH"
    last_price: float = Field(ge=0.0)
    daily_chg_pct: float
    intraday_from_open_pct: float
    tod_rvol: float = Field(ge=0.0)
    tod_rvol_source: Literal["time_of_day", "same_session_minutes", "unknown"] = "unknown"
    dollar_vol: float = Field(ge=0.0)
    spread_bps: float | None = None
    vol_buildup_ratio: float = Field(ge=0.0)
    hidden_volume_ratio: float = Field(ge=0.0, le=1.0)
    darkpool_trf_ratio: float = Field(ge=0.0, le=1.0)
    natr_pct: float = Field(gt=0.0)
    vwap_dist_pct: float
    avwap_dist_pct: float
    avwap_provenance: Literal["OBSERVED_ANCHORED_VWAP", "SESSION_VWAP_PROXY", "ABSENT"]
    as_of_utc: str = ""
    scenario_cohort: Literal[
        "HIGH_TECH_META_TREND",
        "MORNING_SURGE_0930_1030",
        "EOD_SURGE_1500_1600",
        "COMPULSORY_TRIM_1550_GUARD",
        "EXTENDED_24X5",
        "STANDARD_RTH",
    ]
    mtf_aligned_intervals: int = Field(ge=0, le=5)
    wick_rejection_ratio: float = Field(ge=0.0, le=1.0)
    catalyst_score: float = Field(ge=0.0, le=100.0)
    confidence_score: float = Field(ge=0.0, le=100.0)
    disarm_count: int = Field(ge=0)
    historical_edge_tier: str = ""
    low_rvol_demoted: bool = False
    h128_anti_chase_band: Literal[
        "BASE_BUILDING",
        "IGNITION_SWEET_SPOT",
        "ELEVATED_MOMENTUM",
        "EXTENDED_FADE_RISK",
    ]
    sigma_breakout: float
    sector_member_count: int = Field(ge=1)
    sector_median_chg_pct: float
    sector_rs_vs_market: float
    sector_breadth_pct_up: float = Field(ge=0.0, le=100.0)
    rel_alpha_vs_sector: float
    sector_percentile: float = Field(ge=0.0, le=100.0)
    p1_velocity_score: float = Field(ge=0.0, le=100.0)
    p2_microstructure_score: float = Field(ge=0.0, le=100.0)
    p3_technical_mtf_score: float = Field(ge=0.0, le=100.0)
    p4_sector_alpha_score: float = Field(ge=0.0, le=100.0)
    p5_catalyst_quality_score: float = Field(ge=0.0, le=100.0)
    composite_5pillar_score: float = Field(ge=0.0, le=100.0)
    order_eligible: Literal[False] = False
    schema_version: Literal["tier0.all-market-sector-rank.v1"] = SCHEMA_VERSION


class SectorRotationRow(BaseModel):
    """Advisory-only 11-GICS sector rotation board row (`order_eligible=False` immutable)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    sector_composite_rank: int = Field(ge=1)
    sector_code: str
    sector_name: str
    sector_etf: str = ""
    coverage_status: Literal["LIVE_COHORT", "NO_ACTIVE_MOVERS"]
    sector_rotation_state: Literal[
        "LEADING",
        "IMPROVING",
        "WEAKENING",
        "LAGGING",
        "NO_ACTIVE_MOVERS",
    ]
    active_movers_count: int = Field(ge=0)
    sector_breadth_pct_up: float = Field(ge=0.0, le=100.0)
    breadth_delta_from_50: float = Field(ge=-50.0, le=50.0)
    sector_median_chg_pct: float
    sector_mean_chg_pct: float
    sector_rs_vs_market: float
    sector_sigma_breakout_median: float
    sector_avg_tod_rvol: float = Field(ge=0.0)
    sector_total_dollar_vol: float = Field(ge=0.0)
    sector_extreme_movers_count: int = Field(ge=0)
    sector_h128_extended_count: int = Field(ge=0)
    sector_avg_p1: float = Field(ge=0.0, le=100.0)
    sector_avg_p2: float = Field(ge=0.0, le=100.0)
    sector_avg_p3: float = Field(ge=0.0, le=100.0)
    sector_avg_p4: float = Field(ge=0.0, le=100.0)
    sector_avg_p5: float = Field(ge=0.0, le=100.0)
    sector_avg_5pillar_score: float = Field(ge=0.0, le=100.0)
    sector_composite_score: float = Field(ge=0.0, le=100.0)
    top_alpha_symbol: str = ""
    top_alpha_chg_pct: float = 0.0
    top_laggard_symbol: str = ""
    top_laggard_chg_pct: float = 0.0
    order_eligible: Literal[False] = False
    schema_version: Literal["tier0.all-market-sector-rank.v1"] = SCHEMA_VERSION


def _safe_float(val: Any, default: float = 0.0) -> float:
    if val is None or isinstance(val, bool):
        return default
    try:
        out = float(val)
    except (TypeError, ValueError):
        return default
    return out if math.isfinite(out) else default


def _safe_opt_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        out = float(val)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def _normalize_natr_pct_points(
    val: float | None, *, already_pct_points: bool = False
) -> float | None:
    """Normalize positive NATR to percentage points (raw fractional <= 0.50 -> * 100.0)."""
    if val is None or not math.isfinite(val) or val <= 0.0:
        return None
    if already_pct_points:
        return val
    if val <= FRACTIONAL_NATR_THRESHOLD:
        return val * 100.0
    return val


def _normalize_sic(raw_sic: Any) -> str:
    if raw_sic is None or isinstance(raw_sic, bool):
        return ""
    if isinstance(raw_sic, int):
        if raw_sic <= 0 or raw_sic > 9999:
            return ""
        return f"{raw_sic:04d}"
    if isinstance(raw_sic, float):
        if (
            not math.isfinite(raw_sic)
            or raw_sic <= 0.0
            or raw_sic > 9999.0
            or not raw_sic.is_integer()
        ):
            return ""
        return f"{int(raw_sic):04d}"
    text = str(raw_sic).strip()
    if not text:
        return ""
    match = _SIC_ASCII_RE.fullmatch(text)
    if match is None:
        return ""
    return match.group(1).zfill(4)


def map_sic_to_gics(raw_sic: Any) -> tuple[str, str, str]:
    """Deterministically map a 4-digit SEC SIC code to `(sector_code, sector_name, subtheme_etf)`.

    Returns `(UNMAPPED_SECTOR_CODE, UNMAPPED_SECTOR_NAME, "")` if the SIC code is missing,
    non-4-digit, or nonclassifiable (never drops symbols).
    """
    sic_str = _normalize_sic(raw_sic)
    if not sic_str:
        return UNMAPPED_SECTOR_CODE, UNMAPPED_SECTOR_NAME, ""
    code = int(sic_str)
    if code <= 0 or code >= 9000:
        return UNMAPPED_SECTOR_CODE, UNMAPPED_SECTOR_NAME, ""

    subtheme = ""
    if code in {3559, 3674}:
        subtheme = "SOXX"
    elif 2833 <= code <= 2836:
        subtheme = "IBB"
    elif 6020 <= code <= 6036:
        subtheme = "KRE"

    # Real Estate (XLRE)
    if (6500 <= code <= 6599) or code == 6798:
        return "XLRE", GICS_SECTOR_NAMES["XLRE"], subtheme

    # Energy (XLE)
    if (
        (1200 <= code <= 1399)
        or (2900 <= code <= 2999)
        or (4600 <= code <= 4699)
        or (5170 <= code <= 5179)
        or code == 3533
    ):
        return "XLE", GICS_SECTOR_NAMES["XLE"], subtheme

    # Health Care (XLV)
    if (
        (2830 <= code <= 2836)
        or (3840 <= code <= 3859)
        or (8000 <= code <= 8099)
        or code in {3826, 5047, 5122, 6324, 8731}
    ):
        return "XLV", GICS_SECTOR_NAMES["XLV"], subtheme

    # Financials (XLF)
    if (6000 <= code <= 6499) or (6700 <= code <= 6799):
        return "XLF", GICS_SECTOR_NAMES["XLF"], subtheme

    # Information Technology (XLK)
    if (
        (3570 <= code <= 3579)
        or (3660 <= code <= 3679)
        or (7370 <= code <= 7379)
        or code in {3559, 3695, 3825, 3827, 5045, 5065}
    ):
        return "XLK", GICS_SECTOR_NAMES["XLK"], subtheme

    # Communication Services (XLC)
    if (
        (4800 <= code <= 4899)
        or (2710 <= code <= 2749)
        or (7310 <= code <= 7319)
        or (7800 <= code <= 7899)
        or (7920 <= code <= 7929)
    ):
        return "XLC", GICS_SECTOR_NAMES["XLC"], subtheme

    # Utilities (XLU)
    if (4900 <= code <= 4999) and not (4950 <= code <= 4959):
        return "XLU", GICS_SECTOR_NAMES["XLU"], subtheme

    # Consumer Staples (XLP)
    if (
        (100 <= code <= 999)
        or (2000 <= code <= 2199)
        or (2840 <= code <= 2844)
        or (5140 <= code <= 5159)
        or (5180 <= code <= 5199)
        or (5400 <= code <= 5499)
        or code in {5331, 5912}
    ):
        return "XLP", GICS_SECTOR_NAMES["XLP"], subtheme

    # Materials (XLB)
    if (
        (1000 <= code <= 1099)
        or (1400 <= code <= 1499)
        or ((2400 <= code <= 2499) and code not in {2451, 2452})
        or (2600 <= code <= 2699)
        or (2800 <= code <= 2899)
        or (3200 <= code <= 3299)
        or (3300 <= code <= 3399)
    ):
        return "XLB", GICS_SECTOR_NAMES["XLB"], subtheme

    # Consumer Discretionary (XLY)
    if (
        (1520 <= code <= 1539)
        or (2200 <= code <= 2399)
        or code in {2451, 2452, 3021, 3751, 3792}
        or (2500 <= code <= 2599)
        or (3100 <= code <= 3199)
        or (3630 <= code <= 3659)
        or (3710 <= code <= 3716)
        or (3940 <= code <= 3949)
        or (5200 <= code <= 5399)
        or (5500 <= code <= 5999)
        or (7000 <= code <= 7099)
        or (7200 <= code <= 7299)
        or (7500 <= code <= 7599)
        or (7900 <= code <= 7999)
        or (8200 <= code <= 8299)
    ):
        return "XLY", GICS_SECTOR_NAMES["XLY"], subtheme

    # Industrials (XLI)
    if (
        (1500 <= code <= 1799)
        or (2750 <= code <= 2799)
        or (3000 <= code <= 3099)
        or (3400 <= code <= 3999)
        or (4000 <= code <= 4599)
        or (4700 <= code <= 4799)
        or (4950 <= code <= 4959)
        or (5000 <= code <= 5199)
        or (7300 <= code <= 7399)
        or (7600 <= code <= 7699)
        or (8100 <= code <= 8199)
        or (8300 <= code <= 8999)
    ):
        return "XLI", GICS_SECTOR_NAMES["XLI"], subtheme

    return UNMAPPED_SECTOR_CODE, UNMAPPED_SECTOR_NAME, subtheme


def classify_symbol_sector(
    symbol: str,
    *,
    raw_sic: Any = None,
    explicit_sector_code: str | None = None,
    explicit_is_etf: bool = False,
    explicit_mapping_source: str | None = None,
    price_tier: str = "",
    entity_type: str = "",
    category: str = "",
) -> dict[str, Any]:
    """Resolve canonical sector metadata for a symbol with ETF and subtheme recognition."""
    sym = str(symbol or "").strip().upper()
    sic_norm = _normalize_sic(raw_sic)
    ent_upper = str(entity_type or "").strip().upper()
    cat_upper = str(category or "").strip().upper()
    is_etf = (
        bool(explicit_is_etf)
        or (sym in DIRECT_ETF_MAP)
        or ("ETF" in ent_upper)
        or ("ETF" in cat_upper)
    )

    if sym in DIRECT_ETF_MAP:
        sec_code, subtheme = DIRECT_ETF_MAP[sym]
        sec_name = GICS_SECTOR_NAMES.get(sec_code, UNMAPPED_SECTOR_NAME)
        return {
            "sic": sic_norm,
            "sector_code": sec_code,
            "sector_name": sec_name,
            "sector_etf": GICS_SECTOR_ETFS.get(sec_code, ""),
            "subtheme_etf": subtheme,
            "is_etf": True,
            "sector_mapping_source": "DIRECT_ETF",
        }

    exp = str(explicit_sector_code or "").strip().upper()
    if exp in GICS_SECTOR_CODES:
        sic_sec, _, sic_sub = map_sic_to_gics(sic_norm)
        subtheme = sic_sub
        if not subtheme and price_tier == "SMALLCAP_EARLY_1_TO_10" and not is_etf:
            subtheme = "IWM"
        if explicit_mapping_source in {"DIRECT_ETF", "SEC_SIC", "EXPLICIT", "UNMAPPED"}:
            mapping_src = explicit_mapping_source
        else:
            mapping_src = "SEC_SIC" if sic_sec == exp else "EXPLICIT"
        return {
            "sic": sic_norm,
            "sector_code": exp,
            "sector_name": GICS_SECTOR_NAMES[exp],
            "sector_etf": GICS_SECTOR_ETFS[exp],
            "subtheme_etf": subtheme,
            "is_etf": is_etf,
            "sector_mapping_source": mapping_src,
        }

    sec_code, sec_name, subtheme = map_sic_to_gics(sic_norm)
    if not subtheme and price_tier == "SMALLCAP_EARLY_1_TO_10" and not is_etf:
        subtheme = "IWM"
    source = "SEC_SIC" if sec_code != UNMAPPED_SECTOR_CODE else "UNMAPPED"
    return {
        "sic": sic_norm,
        "sector_code": sec_code,
        "sector_name": sec_name,
        "sector_etf": GICS_SECTOR_ETFS.get(sec_code, ""),
        "subtheme_etf": subtheme,
        "is_etf": is_etf,
        "sector_mapping_source": source,
    }


def load_sec_symbols_table(data_root: Path | None) -> pl.DataFrame:
    """Load `prewall-lake/public-tables/sec_symbols.parquet` via Polars if present."""
    empty = pl.DataFrame(
        schema={
            "symbol": pl.String,
            "sec_sic": pl.String,
            "sec_name": pl.String,
            "sec_exchange": pl.String,
            "sec_category": pl.String,
            "sec_entity_type": pl.String,
        }
    )
    if data_root is None:
        return empty
    candidates = (
        data_root / "prewall-lake" / "public-tables" / "sec_symbols.parquet",
        data_root / "manifests" / "sec_symbols.parquet",
    )
    sec_path = next((p for p in candidates if p.is_file()), None)
    if sec_path is None:
        return empty
    try:
        raw = pl.read_parquet(sec_path)
    except Exception:
        return empty
    if raw.is_empty() or "symbol" not in raw.columns:
        return empty

    def _str_col(col_name: str, alias: str) -> pl.Expr:
        if col_name in raw.columns:
            return pl.col(col_name).cast(pl.String).fill_null("").str.strip_chars().alias(alias)
        return pl.lit("").cast(pl.String).alias(alias)

    return (
        raw.select(
            pl.col("symbol")
            .cast(pl.String)
            .fill_null("")
            .str.strip_chars()
            .str.to_uppercase()
            .alias("symbol"),
            _str_col("sic", "sec_sic"),
            _str_col("name", "sec_name"),
            _str_col("exchange", "sec_exchange"),
            _str_col("category", "sec_category"),
            _str_col("entity_type", "sec_entity_type"),
        )
        .filter(pl.col("symbol") != "")
        .unique(subset=["symbol"], keep="first")
    )


def _load_persymbol_summary_table(data_root: Path | None) -> pl.DataFrame:
    empty = pl.DataFrame(
        schema={
            "symbol": pl.String,
            "ps_natr_pct": pl.Float64,
            "ps_spread_bps": pl.Float64,
            "ps_category": pl.String,
        }
    )
    if data_root is None:
        return empty
    ps_path = data_root / "manifests" / "persymbol_unified_summary.parquet"
    if not ps_path.is_file():
        return empty
    try:
        raw = pl.read_parquet(ps_path)
    except Exception:
        return empty
    if raw.is_empty() or "symbol" not in raw.columns:
        return empty

    def _f_col(col_name: str, alias: str) -> pl.Expr:
        if col_name in raw.columns:
            return pl.col(col_name).cast(pl.Float64, strict=False).alias(alias)
        return pl.lit(None, dtype=pl.Float64).alias(alias)

    cat_expr = (
        pl.col("category").cast(pl.String).fill_null("").str.strip_chars().alias("ps_category")
        if "category" in raw.columns
        else pl.lit("", dtype=pl.String).alias("ps_category")
    )
    return (
        raw.select(
            pl.col("symbol")
            .cast(pl.String)
            .fill_null("")
            .str.strip_chars()
            .str.to_uppercase()
            .alias("symbol"),
            _f_col("natr_pct", "ps_natr_pct"),
            _f_col("spread_bps", "ps_spread_bps"),
            cat_expr,
        )
        .filter(pl.col("symbol") != "")
        .unique(subset=["symbol"], keep="first")
    )


def _empty_canonical_input_df() -> pl.DataFrame:
    return pl.DataFrame(
        schema={
            "symbol": pl.String,
            "exchange": pl.String,
            "company_name": pl.String,
            "sic": pl.String,
            "sector_code": pl.String,
            "sector_name": pl.String,
            "sector_etf": pl.String,
            "subtheme_etf": pl.String,
            "is_etf": pl.Boolean,
            "sector_mapping_source": pl.String,
            "price_tier": pl.String,
            "stage": pl.String,
            "side": pl.String,
            "session": pl.String,
            "last_price": pl.Float64,
            "daily_chg_pct": pl.Float64,
            "intraday_from_open_pct": pl.Float64,
            "tod_rvol": pl.Float64,
            "tod_rvol_source": pl.String,
            "dollar_vol": pl.Float64,
            "spread_bps": pl.Float64,
            "spread_bps_eff": pl.Float64,
            "vol_buildup_ratio": pl.Float64,
            "hidden_volume_ratio": pl.Float64,
            "darkpool_trf_ratio": pl.Float64,
            "natr_pct": pl.Float64,
            "vwap_dist_pct": pl.Float64,
            "avwap_dist_pct": pl.Float64,
            "avwap_provenance": pl.String,
            "as_of_utc": pl.String,
            "_minute_et": pl.Int64,
            "mtf_aligned_intervals": pl.Int64,
            "wick_rejection_ratio": pl.Float64,
            "catalyst_score": pl.Float64,
            "confidence_score": pl.Float64,
            "disarm_count": pl.Int64,
            "historical_edge_tier": pl.String,
            "low_rvol_demoted": pl.Boolean,
        }
    )


def _empty_ranked_df() -> pl.DataFrame:
    return pl.DataFrame(
        schema={
            "market_rank": pl.Int64,
            "sector_rank": pl.Int64,
            "symbol": pl.String,
            "exchange": pl.String,
            "company_name": pl.String,
            "sic": pl.String,
            "sector_code": pl.String,
            "sector_name": pl.String,
            "sector_etf": pl.String,
            "subtheme_etf": pl.String,
            "is_etf": pl.Boolean,
            "sector_mapping_source": pl.String,
            "price_tier": pl.String,
            "stage": pl.String,
            "side": pl.String,
            "session": pl.String,
            "last_price": pl.Float64,
            "daily_chg_pct": pl.Float64,
            "intraday_from_open_pct": pl.Float64,
            "tod_rvol": pl.Float64,
            "tod_rvol_source": pl.String,
            "dollar_vol": pl.Float64,
            "spread_bps": pl.Float64,
            "vol_buildup_ratio": pl.Float64,
            "hidden_volume_ratio": pl.Float64,
            "darkpool_trf_ratio": pl.Float64,
            "natr_pct": pl.Float64,
            "vwap_dist_pct": pl.Float64,
            "avwap_dist_pct": pl.Float64,
            "avwap_provenance": pl.String,
            "as_of_utc": pl.String,
            "scenario_cohort": pl.String,
            "mtf_aligned_intervals": pl.Int64,
            "wick_rejection_ratio": pl.Float64,
            "catalyst_score": pl.Float64,
            "confidence_score": pl.Float64,
            "disarm_count": pl.Int64,
            "historical_edge_tier": pl.String,
            "low_rvol_demoted": pl.Boolean,
            "h128_anti_chase_band": pl.String,
            "sigma_breakout": pl.Float64,
            "sector_member_count": pl.Int64,
            "sector_median_chg_pct": pl.Float64,
            "sector_rs_vs_market": pl.Float64,
            "sector_breadth_pct_up": pl.Float64,
            "rel_alpha_vs_sector": pl.Float64,
            "sector_percentile": pl.Float64,
            "p1_velocity_score": pl.Float64,
            "p2_microstructure_score": pl.Float64,
            "p3_technical_mtf_score": pl.Float64,
            "p4_sector_alpha_score": pl.Float64,
            "p5_catalyst_quality_score": pl.Float64,
            "composite_5pillar_score": pl.Float64,
            "order_eligible": pl.Boolean,
            "schema_version": pl.String,
        }
    )


def _parse_manifest_timestamp(raw: Any) -> datetime | None:
    if not isinstance(raw, str):
        return None
    text = raw.strip()
    if not text:
        return None
    if text.endswith("Z"):
        text = f"{text[:-1]}+00:00"
    try:
        dt = datetime.fromisoformat(text)
    except ValueError:
        return None
    if dt.tzinfo is None:
        return None
    return dt.astimezone(UTC)


def _scenario_timestamp(raw: Mapping[str, Any]) -> datetime | None:
    """Use only the source observation clock, never wall time or file modification time."""
    for key in ("as_of_utc", "bar_close_utc", "timestamp_utc", "timestamp"):
        value = raw.get(key)
        if isinstance(value, datetime):
            return value.astimezone(UTC) if value.tzinfo else None
        if value is not None:
            return _parse_manifest_timestamp(value)
    return None


def prepare_canonical_input_frame(
    rows: Sequence[Mapping[str, Any]] | pl.DataFrame,
    *,
    sec_symbols_df: pl.DataFrame | None = None,
    persymbol_df: pl.DataFrame | None = None,
) -> pl.DataFrame:
    """Normalize heterogeneous mover records into a clean canonical Polars DataFrame.

    Never drops symbols (deduplicates strictly by uppercase `symbol`, preserving every
    distinct symbol and labeling unmapped securities explicitly as `UNMAPPED`).
    """
    if isinstance(rows, pl.DataFrame):
        if rows.is_empty():
            return _empty_canonical_input_df()
        raw_records: list[dict[str, Any]] = rows.to_dicts()
    else:
        raw_records = [dict(r) for r in rows if isinstance(r, Mapping)]
        if not raw_records:
            return _empty_canonical_input_df()

    sec_lookup: dict[str, dict[str, Any]] = {}
    if sec_symbols_df is not None and not sec_symbols_df.is_empty():
        for rec in sec_symbols_df.to_dicts():
            s = str(rec.get("symbol") or "").strip().upper()
            if s:
                sec_lookup[s] = rec

    ps_lookup: dict[str, dict[str, Any]] = {}
    if persymbol_df is not None and not persymbol_df.is_empty():
        for rec in persymbol_df.to_dicts():
            s = str(rec.get("symbol") or "").strip().upper()
            if s:
                ps_lookup[s] = rec

    dedup: dict[str, dict[str, Any]] = {}
    for raw in raw_records:
        sym = str(raw.get("symbol") or "").strip().upper()
        if not sym:
            continue
        sec_info = sec_lookup.get(sym, {})
        ps_info = ps_lookup.get(sym, {})

        raw_vb = raw.get("volume_breakpoint")
        vb: Mapping[str, Any] = raw_vb if isinstance(raw_vb, Mapping) else {}
        raw_mtf = raw.get("mtf_mega_trend")
        mtf: Mapping[str, Any] = raw_mtf if isinstance(raw_mtf, Mapping) else {}
        raw_rev = raw.get("reversal_convergence")
        rev: Mapping[str, Any] = raw_rev if isinstance(raw_rev, Mapping) else {}
        raw_lp = raw.get("lossless_protection")
        lp: Mapping[str, Any] = raw_lp if isinstance(raw_lp, Mapping) else {}

        daily_chg = _safe_opt_float(raw.get("daily_chg_pct"))
        if daily_chg is None:
            daily_chg = _safe_opt_float(raw.get("daily_change_pct"))
        if daily_chg is None:
            daily_chg = _safe_opt_float(raw.get("change_pct"))
        if daily_chg is None:
            daily_chg = _safe_opt_float(raw.get("session_move_pct"))
        if daily_chg is None:
            daily_chg = 0.0

        last_px = _safe_opt_float(raw.get("last_price"))
        if last_px is None:
            last_px = _safe_opt_float(raw.get("price"))
        if last_px is None:
            last_px = _safe_opt_float(lp.get("entry_px"))
        last_px_val = max(0.0, last_px if last_px is not None else 0.0)

        intra_open = _safe_float(raw.get("intraday_from_open_pct"), 0.0)

        # Keep the existing scoring precedence. A re-ranked row already carries
        # its source, while older ranked files cannot prove how the value arose.
        tod_rvol = _safe_opt_float(raw.get("tod_rvol"))
        source = raw.get("tod_rvol_source", "unknown" if "market_rank" in raw else "time_of_day")
        if tod_rvol is None:
            tod_rvol = _safe_opt_float(vb.get("tod_rvol"))
            source = vb.get("tod_rvol_source", "time_of_day")
        if tod_rvol is None:
            tod_rvol = _safe_opt_float(raw.get("rvol"))
            source = "same_session_minutes"
        if (
            tod_rvol is None
            or tod_rvol < 0
            or source not in ("time_of_day", "same_session_minutes")
        ):
            source = "unknown"
        tod_rvol_val = max(0.0, tod_rvol if tod_rvol is not None else 0.0)

        dollar_vol = max(0.0, _safe_float(raw.get("dollar_vol"), 0.0))

        raw_spread = _safe_opt_float(raw.get("spread_bps"))
        if raw_spread is None:
            raw_spread = _safe_opt_float(ps_info.get("ps_spread_bps"))
        if raw_spread is not None and raw_spread < 0.0:
            raw_spread = 0.0
        spread_eff = raw_spread if raw_spread is not None else DEFAULT_SPREAD_BPS

        vol_buildup = _safe_opt_float(raw.get("vol_buildup_ratio"))
        if vol_buildup is None:
            vol_buildup = _safe_opt_float(vb.get("vol_buildup_ratio"))
        vol_buildup_val = max(0.0, vol_buildup if vol_buildup is not None else 1.0)

        hidden_vol = _safe_opt_float(raw.get("hidden_volume_ratio"))
        if hidden_vol is None:
            hidden_vol = _safe_opt_float(vb.get("hidden_volume_ratio"))
        hidden_vol_val = min(1.0, max(0.0, hidden_vol if hidden_vol is not None else 0.0))

        darkpool = _safe_opt_float(raw.get("darkpool_trf_ratio"))
        if darkpool is None:
            darkpool = _safe_opt_float(vb.get("darkpool_trf_ratio"))
        darkpool_val = min(1.0, max(0.0, darkpool if darkpool is not None else 0.0))

        is_canonical_row = str(raw.get("schema_version") or "") == SCHEMA_VERSION
        raw_natr = _safe_opt_float(raw.get("natr_pct"))
        measured_natr = _normalize_natr_pct_points(raw_natr, already_pct_points=is_canonical_row)
        ps_natr = _normalize_natr_pct_points(
            _safe_opt_float(ps_info.get("ps_natr_pct")), already_pct_points=False
        )

        measured_vwap = _safe_opt_float(raw.get("vwap_dist_pct"))
        measured_vwap_natr = _safe_opt_float(rev.get("vwap_dist_natr"))
        if measured_vwap is None and measured_vwap_natr is None and last_px_val > 0:
            session_vwap = _safe_float(raw.get("session_vwap") or raw.get("vwap"))
            if session_vwap > 0:
                measured_vwap = (last_px_val / session_vwap - 1.0) * 100.0
        measured_avwap = _safe_opt_float(raw.get("avwap_dist_pct"))

        # Ranked rows always carry numeric distances, even when imputed. Never upgrade
        # those values on a second pass or when merging duplicate manifest pools.
        prior = raw.get("avwap_provenance")
        anchor_kind = str(raw.get("vwap_anchor_kind") or "").upper()
        if prior == "ABSENT":
            measured_vwap = measured_vwap_natr = measured_avwap = None
        elif (
            raw.get("is_true_anchored_vwap") is False
            or anchor_kind.startswith("SESSION_VWAP")
            or (prior is not None and prior != "OBSERVED_ANCHORED_VWAP")
            or (prior is None and raw.get("is_true_anchored_vwap") is not True)
        ):
            if measured_vwap is None and measured_vwap_natr is None:
                measured_vwap = measured_avwap
            measured_avwap = None
        elif measured_avwap is None and raw.get("is_true_anchored_vwap") is True:
            anchor = _safe_float(raw.get("avwap_price") or raw.get("avwap_trigger_price"))
            if anchor > 0 and last_px_val > 0:
                measured_avwap = (last_px_val / anchor - 1.0) * 100.0

        mtf_raw = raw.get("mtf_aligned_intervals")
        if mtf_raw is None:
            mtf_raw = mtf.get("aligned_intervals_count")
        count = _safe_float(mtf_raw)
        mtf_val = int(count) if 0 <= count <= 5 and count.is_integer() else 0

        wick_raw = _safe_opt_float(raw.get("wick_rejection_ratio"))
        if wick_raw is None:
            wick_raw = _safe_opt_float(rev.get("wick_rejection_ratio"))
        wick_val = min(1.0, max(0.0, wick_raw if wick_raw is not None else 0.0))

        cat_raw = _safe_opt_float(raw.get("catalyst_score"))
        if cat_raw is None:
            cat_raw = _safe_opt_float(raw.get("sec_catalyst_score"))
        cat_val = min(100.0, max(0.0, cat_raw if cat_raw is not None else 0.0))

        conf_raw = _safe_opt_float(raw.get("confidence_score"))
        if conf_raw is None:
            conf_raw = _safe_opt_float(rev.get("reconcile_confidence"))
            if conf_raw is not None and conf_raw <= 1.0:
                conf_raw = conf_raw * 100.0
        conf_val = min(100.0, max(0.0, conf_raw if conf_raw is not None else 0.0))

        disarm_raw = raw.get("disarm_count")
        if disarm_raw is None:
            reasons = raw.get("disarm_reasons")
            is_seq = isinstance(reasons, Sequence) and not isinstance(reasons, str)
            disarm_val = len(reasons) if is_seq else 0
        else:
            disarm_val = max(0, int(_safe_float(disarm_raw, 0.0)))

        price_tier = str(raw.get("price_tier") or raw.get("liquidity_tier") or "UNKNOWN").strip()
        if price_tier == "UNKNOWN" and last_px_val > 0.0:
            price_tier = "INSTITUTIONAL_GE10" if last_px_val >= 10.0 else "SMALLCAP_EARLY_1_TO_10"

        raw_sic = raw.get("sic") or sec_info.get("sec_sic")
        explicit_sec = str(raw.get("sector_code") or "").strip().upper()
        explicit_map_src = (
            str(raw.get("sector_mapping_source") or "").strip().upper() if is_canonical_row else ""
        )
        raw_entity_type = str(raw.get("entity_type") or sec_info.get("sec_entity_type") or "")
        raw_category = str(
            raw.get("category") or sec_info.get("sec_category") or ps_info.get("ps_category") or ""
        )
        sector_meta = classify_symbol_sector(
            sym,
            raw_sic=raw_sic,
            explicit_sector_code=explicit_sec if explicit_sec else None,
            explicit_is_etf=bool(raw.get("is_etf", False)),
            explicit_mapping_source=explicit_map_src if explicit_map_src else None,
            price_tier=price_tier,
            entity_type=raw_entity_type,
            category=raw_category,
        )

        raw_side = str(raw.get("side") or "").strip().upper()
        if raw_side not in {"BUY", "SELL"}:
            raw_side = "BUY" if daily_chg >= 0.0 else "SELL"

        edge_tier = str(raw.get("historical_edge_tier") or "").strip().upper()
        stage = str(raw.get("stage") or "UNKNOWN").strip() or "UNKNOWN"
        session = str(raw.get("session") or "RTH").strip() or "RTH"
        exchange = str(raw.get("exchange") or sec_info.get("sec_exchange") or "").strip().upper()
        raw_name = raw.get("company_name") or raw.get("name") or sec_info.get("sec_name") or ""
        company_name = str(raw_name).strip()

        normalized = {
            "symbol": sym,
            "exchange": exchange,
            "company_name": company_name,
            "sic": sector_meta["sic"],
            "sector_code": sector_meta["sector_code"],
            "sector_name": sector_meta["sector_name"],
            "sector_etf": sector_meta["sector_etf"],
            "subtheme_etf": sector_meta["subtheme_etf"],
            "is_etf": bool(sector_meta["is_etf"]),
            "sector_mapping_source": sector_meta["sector_mapping_source"],
            "price_tier": price_tier,
            "stage": stage,
            "side": raw_side,
            "session": session,
            "last_price": last_px_val,
            "daily_chg_pct": daily_chg,
            "intraday_from_open_pct": intra_open,
            "tod_rvol": tod_rvol_val,
            "tod_rvol_source": source,
            "dollar_vol": dollar_vol,
            "spread_bps": raw_spread,
            "spread_bps_eff": spread_eff,
            "vol_buildup_ratio": vol_buildup_val,
            "hidden_volume_ratio": hidden_vol_val,
            "darkpool_trf_ratio": darkpool_val,
            "_timestamp": _scenario_timestamp(raw),
            "_scan_id": str(raw.get("scan_id") or "").strip(),
            "_has_bar_close": _parse_manifest_timestamp(raw.get("bar_close_utc")) is not None,
            "_measured_natr": measured_natr,
            "_ps_natr": ps_natr,
            "_measured_vwap": measured_vwap,
            "_measured_vwap_natr": measured_vwap_natr,
            "_measured_avwap": measured_avwap,
            "_explicit_sec": explicit_sec if explicit_sec in GICS_SECTOR_CODES else "",
            "_explicit_map_src": explicit_map_src,
            "_entity_type": raw_entity_type,
            "_category": raw_category,
            "natr_pct": DEFAULT_NATR_PCT,
            "vwap_dist_pct": 0.0,
            "avwap_dist_pct": 0.0,
            "mtf_aligned_intervals": mtf_val,
            "wick_rejection_ratio": wick_val,
            "catalyst_score": cat_val,
            "confidence_score": conf_val,
            "disarm_count": disarm_val,
            "historical_edge_tier": edge_tier,
            "low_rvol_demoted": bool(raw.get("low_rvol_demoted", False)),
        }
        # Merge deterministically if symbol appears across pools (prefer measured over defaults)
        existing = dedup.get(sym)
        if existing is None:
            dedup[sym] = normalized
        else:
            dedup[sym] = _merge_canonical_rows(existing, normalized)

    if not dedup:
        return _empty_canonical_input_df()

    ordered: list[dict[str, Any]] = []
    for k in sorted(dedup):
        rec = dict(dedup[k])
        m_natr = rec.pop("_measured_natr", None)
        p_natr = rec.pop("_ps_natr", None)
        m_vwap = rec.pop("_measured_vwap", None)
        m_vwap_natr = rec.pop("_measured_vwap_natr", None)
        m_avwap = rec.pop("_measured_avwap", None)
        exp_sec = str(rec.pop("_explicit_sec", "") or "")
        exp_map_src = str(rec.pop("_explicit_map_src", "") or "")
        ent_type = str(rec.pop("_entity_type", "") or "")
        cat_str = str(rec.pop("_category", "") or "")

        # Recompute derived sector/subtheme metadata ONCE after all duplicate records are merged
        if rec["price_tier"] == "UNKNOWN" and float(rec["last_price"]) > 0.0:
            rec["price_tier"] = (
                "INSTITUTIONAL_GE10"
                if float(rec["last_price"]) >= 10.0
                else "SMALLCAP_EARLY_1_TO_10"
            )
        final_sector_meta = classify_symbol_sector(
            rec["symbol"],
            raw_sic=rec["sic"],
            explicit_sector_code=exp_sec if exp_sec else None,
            explicit_is_etf=bool(rec["is_etf"]),
            explicit_mapping_source=exp_map_src if exp_map_src else None,
            price_tier=str(rec["price_tier"]),
            entity_type=ent_type,
            category=cat_str,
        )
        rec["sic"] = final_sector_meta["sic"]
        rec["sector_code"] = final_sector_meta["sector_code"]
        rec["sector_name"] = final_sector_meta["sector_name"]
        rec["sector_etf"] = final_sector_meta["sector_etf"]
        rec["subtheme_etf"] = final_sector_meta["subtheme_etf"]
        rec["is_etf"] = bool(final_sector_meta["is_etf"])
        rec["sector_mapping_source"] = final_sector_meta["sector_mapping_source"]

        final_natr = (
            m_natr if m_natr is not None else (p_natr if p_natr is not None else DEFAULT_NATR_PCT)
        )
        if m_vwap is not None:
            final_vwap = m_vwap
        elif m_vwap_natr is not None:
            # Convert NATR-multiple VWAP distance (e.g. 3.0 NATR units @ 2.0% NATR -> 6.0%)
            final_vwap = m_vwap_natr * final_natr
        else:
            final_vwap = 0.0
        final_avwap = m_avwap if m_avwap is not None else final_vwap

        rec["natr_pct"] = final_natr
        rec["vwap_dist_pct"] = final_vwap
        rec["avwap_dist_pct"] = final_avwap
        rec["avwap_provenance"] = (
            "OBSERVED_ANCHORED_VWAP"
            if m_avwap is not None
            else "SESSION_VWAP_PROXY"
            if m_vwap is not None or m_vwap_natr is not None
            else "ABSENT"
        )
        stamp = rec.pop("_timestamp")
        rec.pop("_scan_id", None)
        rec.pop("_has_bar_close", None)
        rec["as_of_utc"] = stamp.isoformat() if stamp else ""
        et = stamp.astimezone(_NY_TZ) if stamp else None
        rec["_minute_et"] = et.hour * 60 + et.minute if et else -1
        ordered.append(rec)
    return pl.DataFrame(ordered, schema=_empty_canonical_input_df().schema)


def _merge_canonical_rows(base: dict[str, Any], incoming: dict[str, Any]) -> dict[str, Any]:
    """Deterministically merge duplicate symbol records from multiple manifest pools."""
    # A newer snapshot replaces the old one across distinct scans, while records
    # from the same scan (matching scan_id) merge enrichment cleanly despite
    # second-level skew between sweep now_utc and enriched bar_close_utc.
    base_scan = str(base.get("_scan_id") or "").strip()
    inc_scan = str(incoming.get("_scan_id") or "").strip()
    same_scan = bool(base_scan and inc_scan and base_scan == inc_scan)
    previous, current = base["_timestamp"], incoming["_timestamp"]
    if previous is None or current is None:
        # Undated records can carry static classification, never combine them with
        # a dated observation or splice technical evidence across unknown clocks.
        if previous is not None or current is not None:
            return incoming if current is not None else base
        if base_scan or inc_scan:
            return base
    elif not same_scan and (base_scan or inc_scan or previous != current):
        return incoming if (current, inc_scan) > (previous, base_scan) else base
    merged = dict(base)
    if merged["_timestamp"] is None or (
        same_scan and incoming.get("_has_bar_close") and not merged.get("_has_bar_close")
    ):
        merged["_timestamp"] = incoming["_timestamp"]
        merged["_has_bar_close"] = bool(incoming.get("_has_bar_close"))
    for str_key in (
        "exchange",
        "company_name",
        "sic",
        "historical_edge_tier",
        "_explicit_sec",
        "_explicit_map_src",
        "_entity_type",
        "_category",
    ):
        if not merged.get(str_key) and incoming.get(str_key):
            merged[str_key] = incoming[str_key]
    if (
        merged["sector_code"] == UNMAPPED_SECTOR_CODE
        and incoming["sector_code"] != UNMAPPED_SECTOR_CODE
    ):
        for k in (
            "sic",
            "sector_code",
            "sector_name",
            "sector_etf",
            "subtheme_etf",
            "sector_mapping_source",
        ):
            merged[k] = incoming[k]
    merged["is_etf"] = bool(merged["is_etf"] or incoming["is_etf"])
    if merged["stage"] == "UNKNOWN" and incoming["stage"] != "UNKNOWN":
        merged["stage"] = incoming["stage"]
    if merged["price_tier"] == "UNKNOWN" and incoming["price_tier"] != "UNKNOWN":
        merged["price_tier"] = incoming["price_tier"]
    if merged["tod_rvol"] == 0 and (
        incoming["tod_rvol"] > 0 or merged["tod_rvol_source"] == "unknown"
    ):
        merged["tod_rvol"] = incoming["tod_rvol"]
        merged["tod_rvol_source"] = incoming["tod_rvol_source"]
    for pos_key in ("last_price", "dollar_vol"):
        if merged[pos_key] <= 0.0 and incoming[pos_key] > 0.0:
            merged[pos_key] = incoming[pos_key]
    if merged["daily_chg_pct"] == 0.0 and incoming["daily_chg_pct"] != 0.0:
        merged["daily_chg_pct"] = incoming["daily_chg_pct"]
        merged["side"] = incoming["side"]
    if merged["intraday_from_open_pct"] == 0.0 and incoming["intraday_from_open_pct"] != 0.0:
        merged["intraday_from_open_pct"] = incoming["intraday_from_open_pct"]
    if merged["spread_bps"] is None and incoming["spread_bps"] is not None:
        merged["spread_bps"] = incoming["spread_bps"]
        merged["spread_bps_eff"] = incoming["spread_bps_eff"]
    # Measured NATR / VWAP / AVWAP strictly override defaults/inferred fallbacks
    if merged.get("_measured_natr") is None and incoming.get("_measured_natr") is not None:
        merged["_measured_natr"] = incoming["_measured_natr"]
    if merged.get("_ps_natr") is None and incoming.get("_ps_natr") is not None:
        merged["_ps_natr"] = incoming["_ps_natr"]
    if merged.get("_measured_vwap") is None and incoming.get("_measured_vwap") is not None:
        merged["_measured_vwap"] = incoming["_measured_vwap"]
    if (
        merged.get("_measured_vwap_natr") is None
        and incoming.get("_measured_vwap_natr") is not None
    ):
        merged["_measured_vwap_natr"] = incoming["_measured_vwap_natr"]
    if merged.get("_measured_avwap") is None and incoming.get("_measured_avwap") is not None:
        merged["_measured_avwap"] = incoming["_measured_avwap"]
    merged["vol_buildup_ratio"] = max(merged["vol_buildup_ratio"], incoming["vol_buildup_ratio"])
    merged["hidden_volume_ratio"] = max(
        merged["hidden_volume_ratio"], incoming["hidden_volume_ratio"]
    )
    merged["darkpool_trf_ratio"] = max(merged["darkpool_trf_ratio"], incoming["darkpool_trf_ratio"])
    merged["mtf_aligned_intervals"] = max(
        merged["mtf_aligned_intervals"], incoming["mtf_aligned_intervals"]
    )
    merged["wick_rejection_ratio"] = max(
        merged["wick_rejection_ratio"], incoming["wick_rejection_ratio"]
    )
    merged["catalyst_score"] = max(merged["catalyst_score"], incoming["catalyst_score"])
    merged["confidence_score"] = max(merged["confidence_score"], incoming["confidence_score"])
    merged["disarm_count"] = max(merged["disarm_count"], incoming["disarm_count"])
    merged["low_rvol_demoted"] = bool(merged["low_rvol_demoted"] or incoming["low_rvol_demoted"])
    return merged


def compute_all_market_5pillar_polars(
    rows: Sequence[Mapping[str, Any]] | pl.DataFrame,
    *,
    sec_symbols_df: pl.DataFrame | None = None,
    persymbol_df: pl.DataFrame | None = None,
) -> pl.DataFrame:
    """Compute all 5 pillars + cross-sector rotation + composite rank via vectorized Polars."""
    df = prepare_canonical_input_frame(
        rows, sec_symbols_df=sec_symbols_df, persymbol_df=persymbol_df
    )
    if df.is_empty():
        return _empty_ranked_df()

    # Deterministic order for ordinal sector_percentile (daily_chg_pct ASC, symbol ASC)
    df = df.sort(["sector_code", "daily_chg_pct", "symbol"], descending=[False, False, False])

    abs_chg = pl.col("daily_chg_pct").abs()
    is_extended = abs_chg >= H128_EXTENDED_THRESHOLD_PCT
    natr_denom = pl.max_horizontal(pl.col("natr_pct"), pl.lit(NATR_FLOOR_PCT))

    # Stage 1: Cross-sector statistics & H128 band + sigma_breakout
    df = df.with_columns(
        pl.when(abs_chg >= H128_EXTENDED_THRESHOLD_PCT)
        .then(pl.lit("EXTENDED_FADE_RISK"))
        .when(abs_chg >= H128_ELEVATED_THRESHOLD_PCT)
        .then(pl.lit("ELEVATED_MOMENTUM"))
        .when(abs_chg >= H128_IGNITION_THRESHOLD_PCT)
        .then(pl.lit("IGNITION_SWEET_SPOT"))
        .otherwise(pl.lit("BASE_BUILDING"))
        .alias("h128_anti_chase_band"),
        (pl.col("daily_chg_pct") / natr_denom).alias("sigma_breakout"),
        pl.len().over("sector_code").cast(pl.Int64).alias("sector_member_count"),
        pl.col("daily_chg_pct").median().over("sector_code").alias("sector_median_chg_pct"),
        pl.col("daily_chg_pct").median().alias("_market_median_chg_pct"),
        (
            (pl.col("daily_chg_pct") > 0.0).cast(pl.Float64).sum().over("sector_code")
            * 100.0
            / pl.len().over("sector_code").cast(pl.Float64)
        ).alias("sector_breadth_pct_up"),
        pl.int_range(0, pl.len()).over("sector_code").cast(pl.Float64).alias("_sec_ord_idx"),
    )

    df = df.with_columns(
        (pl.col("sector_median_chg_pct") - pl.col("_market_median_chg_pct")).alias(
            "sector_rs_vs_market"
        ),
        (pl.col("daily_chg_pct") - pl.col("sector_median_chg_pct")).alias("rel_alpha_vs_sector"),
        pl.when(pl.col("sector_member_count") <= 1)
        .then(pl.lit(50.0))
        .otherwise(
            pl.col("_sec_ord_idx") * 100.0 / (pl.col("sector_member_count").cast(pl.Float64) - 1.0)
        )
        .alias("sector_percentile"),
    )

    # Pillar 1: Pure Velocity + Locked H128 Anti-Chase
    h128_eff_move = (
        pl.when(is_extended)
        .then(pl.max_horizontal(pl.lit(0.0), pl.lit(12.0) - (abs_chg - 12.0) * 0.35))
        .otherwise(abs_chg)
    )
    h128_penalty = (
        pl.when(is_extended)
        .then(pl.min_horizontal(pl.lit(35.0), pl.lit(10.0) + (abs_chg - 12.0) * 0.65))
        .otherwise(pl.lit(0.0))
    )
    same_dir_open = ((pl.col("daily_chg_pct") > 0.0) & (pl.col("intraday_from_open_pct") > 0.0)) | (
        (pl.col("daily_chg_pct") < 0.0) & (pl.col("intraday_from_open_pct") < 0.0)
    )
    open_cont_bonus = (
        pl.when((~is_extended) & same_dir_open)
        .then(pl.min_horizontal(pl.lit(15.0), pl.col("intraday_from_open_pct").abs() * 2.0))
        .otherwise(pl.lit(0.0))
    )
    rvol_vel_pts = pl.min_horizontal(
        pl.lit(35.0),
        (pl.min_horizontal(pl.col("tod_rvol"), pl.lit(250.0)) + 1.0).log() * 6.3,
    )
    low_rvol_pen = pl.when(pl.col("low_rvol_demoted")).then(pl.lit(15.0)).otherwise(pl.lit(0.0))
    p1_expr = (
        (h128_eff_move / 12.0) * 50.0 + rvol_vel_pts + open_cont_bonus - h128_penalty - low_rvol_pen
    ).clip(0.0, 100.0)

    # Pillar 2: Liquidity & Microstructure
    p2_rvol_pts = pl.min_horizontal(
        pl.lit(30.0),
        (pl.min_horizontal(pl.col("tod_rvol"), pl.lit(250.0)) + 1.0).log() * 5.4,
    )
    p2_dvol_pts = pl.min_horizontal(
        pl.lit(30.0),
        (pl.col("dollar_vol") / 1_000_000.0 + 1.0).log() * 4.5,
    )
    p2_spread_pts = (pl.lit(20.0) - (pl.col("spread_bps_eff") - 5.0) * 0.12).clip(0.0, 20.0)
    p2_buildup_pts = pl.min_horizontal(
        pl.lit(10.0),
        pl.max_horizontal(pl.lit(0.0), (pl.col("vol_buildup_ratio") - 1.0) * 5.0),
    )
    p2_inst_pts = pl.min_horizontal(
        pl.lit(10.0),
        pl.col("hidden_volume_ratio") * 6.0 + pl.col("darkpool_trf_ratio") * 6.0,
    )
    p2_expr = (p2_rvol_pts + p2_dvol_pts + p2_spread_pts + p2_buildup_pts + p2_inst_pts).clip(
        0.0, 100.0
    )

    # Pillar 3: Technical & MTF Structure
    abs_sig = pl.col("sigma_breakout").abs()
    p3_sigma_pts = (
        pl.when(abs_sig <= 4.0)
        .then(pl.min_horizontal(pl.lit(35.0), abs_sig * 10.0))
        .otherwise(pl.max_horizontal(pl.lit(5.0), pl.lit(35.0) - (abs_sig - 4.0) * 4.0))
    )
    vwap_aligned = (
        (pl.col("daily_chg_pct") >= 0.0)
        & (pl.col("vwap_dist_pct") >= -1.5)
        & (pl.col("vwap_dist_pct") <= 6.0)
    ) | (
        (pl.col("daily_chg_pct") < 0.0)
        & (pl.col("vwap_dist_pct") >= -6.0)
        & (pl.col("vwap_dist_pct") <= 1.5)
    )
    p3_vwap_pts = (
        pl.when(vwap_aligned)
        .then(pl.lit(20.0) - pl.min_horizontal(pl.lit(15.0), pl.col("vwap_dist_pct").abs() * 1.5))
        .otherwise(pl.max_horizontal(pl.lit(0.0), pl.lit(10.0) - pl.col("vwap_dist_pct").abs()))
    )
    p3_avwap_pts = (pl.lit(10.0) - pl.col("avwap_dist_pct").abs() * 0.8).clip(0.0, 10.0)
    p3_mtf_pts = pl.min_horizontal(
        pl.lit(25.0), pl.col("mtf_aligned_intervals").cast(pl.Float64) * 5.0
    )
    p3_wick_pts = pl.min_horizontal(pl.lit(10.0), pl.col("wick_rejection_ratio") * 10.0)
    p3_exh_pen = pl.when(is_extended).then(pl.lit(12.0)).otherwise(pl.lit(0.0))
    p3_expr = (
        p3_sigma_pts + p3_vwap_pts + p3_avwap_pts + p3_mtf_pts + p3_wick_pts - p3_exh_pen
    ).clip(0.0, 100.0)

    # Pillar 4: Cross-Sector Rotation & Relative Alpha
    # Locked H128: extended movers NEVER receive synthetic alpha above actual |rel_alpha|.
    p4_alpha_base = pl.min_horizontal(pl.lit(12.0), pl.col("rel_alpha_vs_sector").abs())
    p4_alpha_eff = (
        pl.when(is_extended)
        .then(
            pl.max_horizontal(
                pl.lit(0.0),
                pl.min_horizontal(p4_alpha_base, pl.lit(12.0) - (abs_chg - 12.0) * 0.5) - 4.0,
            )
        )
        .otherwise(p4_alpha_base)
    )
    p4_alpha_pts = (p4_alpha_eff / 12.0) * 45.0
    rs_aligned = (
        pl.when(pl.col("daily_chg_pct") >= 0.0)
        .then(pl.col("sector_rs_vs_market"))
        .otherwise(-pl.col("sector_rs_vs_market"))
    )
    p4_rs_pts = (pl.lit(15.0) + rs_aligned * 3.0).clip(0.0, 30.0)
    breadth_aligned = (
        pl.when(pl.col("daily_chg_pct") >= 0.0)
        .then(pl.col("sector_breadth_pct_up"))
        .otherwise(pl.lit(100.0) - pl.col("sector_breadth_pct_up"))
    )
    p4_breadth_pts = (breadth_aligned * 0.25).clip(0.0, 25.0)
    p4_expr = (p4_alpha_pts + p4_rs_pts + p4_breadth_pts).clip(0.0, 100.0)

    # Pillar 5: Beyond Technical — Catalyst, Quality, Disarm & Historical Edge
    p5_tier_pts = (
        pl.when(pl.col("price_tier") == "LARGE_CAP_LIQUID")
        .then(pl.lit(15.0))
        .when(pl.col("price_tier") == "INSTITUTIONAL_GE10")
        .then(pl.lit(10.0))
        .when(pl.col("price_tier") == "SMALLCAP_EARLY_1_TO_10")
        .then(pl.lit(4.0))
        .otherwise(pl.lit(5.0))
    )
    p5_edge_pts = (
        pl.when(
            pl.col("historical_edge_tier").is_in(
                ["PROVEN_POSITIVE_EDGE", "HIGH", "TIER_A", "PROVEN"]
            )
        )
        .then(pl.lit(15.0))
        .when(pl.col("historical_edge_tier").is_in(["MIXED_POSITIVE_WINRATE", "MEDIUM", "TIER_B"]))
        .then(pl.lit(9.0))
        .when(pl.col("historical_edge_tier").is_in(["LOW", "TIER_C"]))
        .then(pl.lit(4.0))
        .when(pl.col("historical_edge_tier") == "NEGATIVE_PREWALL_EDGE")
        .then(pl.lit(2.0))
        .otherwise(pl.lit(5.0))
    )
    p5_disarm_pen = pl.min_horizontal(pl.lit(40.0), pl.col("disarm_count").cast(pl.Float64) * 15.0)
    p5_expr = (
        pl.col("catalyst_score") * 0.35
        + pl.col("confidence_score") * 0.35
        + p5_tier_pts
        + p5_edge_pts
        - p5_disarm_pen
    ).clip(0.0, 100.0)

    df = df.with_columns(
        p1_expr.alias("p1_velocity_score"),
        p2_expr.alias("p2_microstructure_score"),
        p3_expr.alias("p3_technical_mtf_score"),
        p4_expr.alias("p4_sector_alpha_score"),
        p5_expr.alias("p5_catalyst_quality_score"),
    )

    raw_comp = (
        pl.col("p1_velocity_score") * 0.25
        + pl.col("p2_microstructure_score") * 0.20
        + pl.col("p3_technical_mtf_score") * 0.20
        + pl.col("p4_sector_alpha_score") * 0.20
        + pl.col("p5_catalyst_quality_score") * 0.15
    )
    h128_comp_cap = pl.max_horizontal(
        pl.lit(0.0),
        pl.lit(H128_COMPOSITE_CAP) - pl.min_horizontal(pl.lit(25.0), (abs_chg - 12.0) * 0.5),
    )
    h128_comp_penalized = pl.max_horizontal(
        pl.lit(0.0),
        raw_comp - pl.lit(8.0) - pl.min_horizontal(pl.lit(20.0), (abs_chg - 12.0) * 0.5),
    )
    comp_expr = (
        pl.when(is_extended)
        .then(pl.min_horizontal(h128_comp_penalized, h128_comp_cap))
        .otherwise(raw_comp)
    ).clip(0.0, 100.0)

    df = df.with_columns(
        comp_expr.alias("composite_5pillar_score"),
        pl.col("daily_chg_pct").abs().alias("_abs_chg"),
    )

    # Deterministic final ranking (identical IEEE-754 floor(x*1e6 + 0.5) quantization vs DuckDB)
    df = df.with_columns(
        ((pl.col("composite_5pillar_score") * 1_000_000.0 + 0.5).floor().cast(pl.Int64)).alias(
            "_comp_sort_key"
        ),
    )
    minute = pl.col("_minute_et")
    extended = (pl.col("session").str.to_uppercase() != "RTH") | (
        (minute >= 0) & ~minute.is_between(570, 960, closed="left")
    )
    meta_trend = (
        (minute >= 0)
        & (pl.col("mtf_aligned_intervals") == 5)
        & (pl.col("sigma_breakout").abs() >= 2.0)
        & (pl.col("avwap_provenance") == "OBSERVED_ANCHORED_VWAP")
    )
    cohort = (
        pl.when(extended)
        .then(pl.lit("EXTENDED_24X5"))
        .when(minute >= 950)
        .then(pl.lit("COMPULSORY_TRIM_1550_GUARD"))
        .when(meta_trend)
        .then(pl.lit("HIGH_TECH_META_TREND"))
        .when(minute.is_between(570, 630, closed="left"))
        .then(pl.lit("MORNING_SURGE_0930_1030"))
        .when(minute >= 900)
        .then(pl.lit("EOD_SURGE_1500_1600"))
        .otherwise(pl.lit("STANDARD_RTH"))
    )
    df = df.sort(
        ["_comp_sort_key", "_abs_chg", "symbol"],
        descending=[True, True, False],
    ).with_columns(
        (pl.int_range(1, pl.len() + 1).cast(pl.Int64)).alias("market_rank"),
        (pl.int_range(1, pl.len() + 1).over("sector_code").cast(pl.Int64)).alias("sector_rank"),
        cohort.alias("scenario_cohort"),
        pl.lit(False).alias("order_eligible"),
        pl.lit(SCHEMA_VERSION).alias("schema_version"),
    )

    return df.select(list(RANKED_OUTPUT_COLUMNS))


_DUCKDB_5PILLAR_SQL: Final[str] = """
WITH
market_stats AS (
    SELECT MEDIAN(daily_chg_pct) AS market_median_chg_pct
    FROM canonical_input
),
sector_stats AS (
    SELECT
        sector_code,
        CAST(COUNT(*) AS BIGINT) AS sector_member_count,
        MEDIAN(daily_chg_pct) AS sector_median_chg_pct,
        CAST(SUM(CASE WHEN daily_chg_pct > 0.0 THEN 1 ELSE 0 END) AS DOUBLE)
            * 100.0 / CAST(COUNT(*) AS DOUBLE) AS sector_breadth_pct_up
    FROM canonical_input
    GROUP BY sector_code
),
enriched AS (
    SELECT
        c.*,
        CASE
            WHEN ABS(c.daily_chg_pct) >= 12.0 THEN 'EXTENDED_FADE_RISK'
            WHEN ABS(c.daily_chg_pct) >= 6.0 THEN 'ELEVATED_MOMENTUM'
            WHEN ABS(c.daily_chg_pct) >= 2.0 THEN 'IGNITION_SWEET_SPOT'
            ELSE 'BASE_BUILDING'
        END AS h128_anti_chase_band,
        c.daily_chg_pct / GREATEST(c.natr_pct, 0.25) AS sigma_breakout,
        s.sector_member_count,
        s.sector_median_chg_pct,
        s.sector_median_chg_pct - m.market_median_chg_pct AS sector_rs_vs_market,
        s.sector_breadth_pct_up,
        c.daily_chg_pct - s.sector_median_chg_pct AS rel_alpha_vs_sector,
        CASE
            WHEN s.sector_member_count <= 1 THEN 50.0
            ELSE CAST(
                ROW_NUMBER() OVER (
                    PARTITION BY c.sector_code
                    ORDER BY c.daily_chg_pct ASC, c.symbol ASC
                ) - 1 AS DOUBLE
            ) * 100.0 / CAST(s.sector_member_count - 1 AS DOUBLE)
        END AS sector_percentile
    FROM canonical_input AS c
    JOIN sector_stats AS s ON c.sector_code = s.sector_code
    CROSS JOIN market_stats AS m
),
pillars AS (
    SELECT
        e.*,
        -- Pillar 1: Pure Velocity + Locked H128 Anti-Chase
        LEAST(100.0, GREATEST(0.0,
            (
                CASE
                    WHEN ABS(e.daily_chg_pct) >= 12.0
                    THEN GREATEST(0.0, 12.0 - (ABS(e.daily_chg_pct) - 12.0) * 0.35)
                    ELSE ABS(e.daily_chg_pct)
                END / 12.0
            ) * 50.0
            + LEAST(35.0, LN(LEAST(e.tod_rvol, 250.0) + 1.0) * 6.3)
            + CASE
                WHEN ABS(e.daily_chg_pct) < 12.0
                     AND (
                         (e.daily_chg_pct > 0.0 AND e.intraday_from_open_pct > 0.0)
                         OR (e.daily_chg_pct < 0.0 AND e.intraday_from_open_pct < 0.0)
                     )
                THEN LEAST(15.0, ABS(e.intraday_from_open_pct) * 2.0)
                ELSE 0.0
              END
            - CASE
                WHEN ABS(e.daily_chg_pct) >= 12.0
                THEN LEAST(35.0, 10.0 + (ABS(e.daily_chg_pct) - 12.0) * 0.65)
                ELSE 0.0
              END
            - CASE WHEN e.low_rvol_demoted THEN 15.0 ELSE 0.0 END
        )) AS p1_velocity_score,

        -- Pillar 2: Liquidity & Microstructure
        LEAST(100.0, GREATEST(0.0,
            LEAST(30.0, LN(LEAST(e.tod_rvol, 250.0) + 1.0) * 5.4)
            + LEAST(30.0, LN(e.dollar_vol / 1000000.0 + 1.0) * 4.5)
            + LEAST(20.0, GREATEST(0.0, 20.0 - (e.spread_bps_eff - 5.0) * 0.12))
            + LEAST(10.0, GREATEST(0.0, (e.vol_buildup_ratio - 1.0) * 5.0))
            + LEAST(10.0, e.hidden_volume_ratio * 6.0 + e.darkpool_trf_ratio * 6.0)
        )) AS p2_microstructure_score,

        -- Pillar 3: Technical & MTF Structure
        LEAST(100.0, GREATEST(0.0,
            CASE
                WHEN ABS(e.sigma_breakout) <= 4.0
                THEN LEAST(35.0, ABS(e.sigma_breakout) * 10.0)
                ELSE GREATEST(5.0, 35.0 - (ABS(e.sigma_breakout) - 4.0) * 4.0)
            END
            + CASE
                WHEN (e.daily_chg_pct >= 0.0 AND e.vwap_dist_pct >= -1.5 AND e.vwap_dist_pct <= 6.0)
                  OR (e.daily_chg_pct < 0.0 AND e.vwap_dist_pct >= -6.0 AND e.vwap_dist_pct <= 1.5)
                THEN 20.0 - LEAST(15.0, ABS(e.vwap_dist_pct) * 1.5)
                ELSE GREATEST(0.0, 10.0 - ABS(e.vwap_dist_pct))
              END
            + LEAST(10.0, GREATEST(0.0, 10.0 - ABS(e.avwap_dist_pct) * 0.8))
            + LEAST(25.0, CAST(e.mtf_aligned_intervals AS DOUBLE) * 5.0)
            + LEAST(10.0, e.wick_rejection_ratio * 10.0)
            - CASE WHEN ABS(e.daily_chg_pct) >= 12.0 THEN 12.0 ELSE 0.0 END
        )) AS p3_technical_mtf_score,

        -- Pillar 4: Cross-Sector Rotation & Relative Alpha
        LEAST(100.0, GREATEST(0.0,
            (
                CASE
                    WHEN ABS(e.daily_chg_pct) >= 12.0
                    THEN GREATEST(
                        0.0,
                        LEAST(
                            LEAST(12.0, ABS(e.rel_alpha_vs_sector)),
                            12.0 - (ABS(e.daily_chg_pct) - 12.0) * 0.5
                        ) - 4.0
                    )
                    ELSE LEAST(12.0, ABS(e.rel_alpha_vs_sector))
                END / 12.0
            ) * 45.0
            + LEAST(30.0, GREATEST(0.0,
                15.0 + (
                    CASE
                        WHEN e.daily_chg_pct >= 0.0 THEN e.sector_rs_vs_market
                        ELSE -e.sector_rs_vs_market
                    END
                ) * 3.0
            ))
            + LEAST(25.0, GREATEST(0.0,
                (
                    CASE
                        WHEN e.daily_chg_pct >= 0.0 THEN e.sector_breadth_pct_up
                        ELSE 100.0 - e.sector_breadth_pct_up
                    END
                ) * 0.25
            ))
        )) AS p4_sector_alpha_score,

        -- Pillar 5: Beyond Technical — Catalyst, Quality, Disarm & Edge
        LEAST(100.0, GREATEST(0.0,
            e.catalyst_score * 0.35
            + e.confidence_score * 0.35
            + CASE
                WHEN e.price_tier = 'LARGE_CAP_LIQUID' THEN 15.0
                WHEN e.price_tier = 'INSTITUTIONAL_GE10' THEN 10.0
                WHEN e.price_tier = 'SMALLCAP_EARLY_1_TO_10' THEN 4.0
                ELSE 5.0
              END
            + CASE
                WHEN e.historical_edge_tier IN (
                    'PROVEN_POSITIVE_EDGE', 'HIGH', 'TIER_A', 'PROVEN'
                ) THEN 15.0
                WHEN e.historical_edge_tier IN (
                    'MIXED_POSITIVE_WINRATE', 'MEDIUM', 'TIER_B'
                ) THEN 9.0
                WHEN e.historical_edge_tier IN ('LOW', 'TIER_C') THEN 4.0
                WHEN e.historical_edge_tier = 'NEGATIVE_PREWALL_EDGE' THEN 2.0
                ELSE 5.0
              END
            - LEAST(40.0, CAST(e.disarm_count AS DOUBLE) * 15.0)
        )) AS p5_catalyst_quality_score
    FROM enriched AS e
),
scored AS (
    SELECT
        p.*,
        LEAST(100.0, GREATEST(0.0,
            CASE
                WHEN ABS(p.daily_chg_pct) >= 12.0
                THEN LEAST(
                    GREATEST(
                        0.0,
                        p.p1_velocity_score * 0.25
                        + p.p2_microstructure_score * 0.20
                        + p.p3_technical_mtf_score * 0.20
                        + p.p4_sector_alpha_score * 0.20
                        + p.p5_catalyst_quality_score * 0.15
                        - 8.0
                        - LEAST(20.0, (ABS(p.daily_chg_pct) - 12.0) * 0.5)
                    ),
                    GREATEST(
                        0.0,
                        55.0 - LEAST(25.0, (ABS(p.daily_chg_pct) - 12.0) * 0.5)
                    )
                )
                ELSE
                    p.p1_velocity_score * 0.25
                    + p.p2_microstructure_score * 0.20
                    + p.p3_technical_mtf_score * 0.20
                    + p.p4_sector_alpha_score * 0.20
                    + p.p5_catalyst_quality_score * 0.15
            END
        )) AS composite_5pillar_score
    FROM pillars AS p
)
SELECT
    CAST(ROW_NUMBER() OVER (
        ORDER BY
            CAST(FLOOR(composite_5pillar_score * 1000000.0 + 0.5) AS BIGINT) DESC,
            ABS(daily_chg_pct) DESC,
            symbol ASC
    ) AS BIGINT) AS market_rank,
    CAST(ROW_NUMBER() OVER (
        PARTITION BY sector_code
        ORDER BY
            CAST(FLOOR(composite_5pillar_score * 1000000.0 + 0.5) AS BIGINT) DESC,
            ABS(daily_chg_pct) DESC,
            symbol ASC
    ) AS BIGINT) AS sector_rank,
    symbol,
    exchange,
    company_name,
    sic,
    sector_code,
    sector_name,
    sector_etf,
    subtheme_etf,
    is_etf,
    sector_mapping_source,
    price_tier,
    stage,
    side,
    session,
    last_price,
    daily_chg_pct,
    intraday_from_open_pct,
    tod_rvol,
    tod_rvol_source,
    dollar_vol,
    spread_bps,
    vol_buildup_ratio,
    hidden_volume_ratio,
    darkpool_trf_ratio,
    natr_pct,
    vwap_dist_pct,
    avwap_dist_pct,
    avwap_provenance,
    as_of_utc,
    CASE
        WHEN UPPER(session) <> 'RTH' OR _minute_et BETWEEN 0 AND 569 OR _minute_et >= 960
            THEN 'EXTENDED_24X5'
        WHEN _minute_et >= 950 THEN 'COMPULSORY_TRIM_1550_GUARD'
        WHEN _minute_et >= 0 AND mtf_aligned_intervals = 5 AND ABS(sigma_breakout) >= 2.0
            AND avwap_provenance = 'OBSERVED_ANCHORED_VWAP' THEN 'HIGH_TECH_META_TREND'
        WHEN _minute_et BETWEEN 570 AND 629 THEN 'MORNING_SURGE_0930_1030'
        WHEN _minute_et >= 900 THEN 'EOD_SURGE_1500_1600'
        ELSE 'STANDARD_RTH'
    END AS scenario_cohort,
    mtf_aligned_intervals,
    wick_rejection_ratio,
    catalyst_score,
    confidence_score,
    disarm_count,
    historical_edge_tier,
    low_rvol_demoted,
    h128_anti_chase_band,
    sigma_breakout,
    sector_member_count,
    sector_median_chg_pct,
    sector_rs_vs_market,
    sector_breadth_pct_up,
    rel_alpha_vs_sector,
    sector_percentile,
    p1_velocity_score,
    p2_microstructure_score,
    p3_technical_mtf_score,
    p4_sector_alpha_score,
    p5_catalyst_quality_score,
    composite_5pillar_score,
    FALSE AS order_eligible,
    'tier0.all-market-sector-rank.v1' AS schema_version
FROM scored
ORDER BY
    CAST(FLOOR(composite_5pillar_score * 1000000.0 + 0.5) AS BIGINT) DESC,
    ABS(daily_chg_pct) DESC,
    symbol ASC
"""


def compute_all_market_5pillar_duckdb(
    rows: Sequence[Mapping[str, Any]] | pl.DataFrame,
    *,
    sec_symbols_df: pl.DataFrame | None = None,
    persymbol_df: pl.DataFrame | None = None,
) -> pl.DataFrame:
    """Compute all 5 pillars + cross-sector rotation + composite rank via in-memory DuckDB SQL."""
    df = prepare_canonical_input_frame(
        rows, sec_symbols_df=sec_symbols_df, persymbol_df=persymbol_df
    )
    if df.is_empty():
        return _empty_ranked_df()

    arrow_tbl = df.to_arrow()
    with duckdb.connect(database=":memory:") as con:
        con.register("canonical_input", arrow_tbl)
        res_arrow = con.sql(_DUCKDB_5PILLAR_SQL).to_arrow_table()
    out = pl.from_arrow(res_arrow)
    if isinstance(out, pl.Series):
        return _empty_ranked_df()
    return out.select(list(RANKED_OUTPUT_COLUMNS))


def summarize_scenario_cohorts(ranked_df: pl.DataFrame) -> pl.DataFrame:
    """Count offline snapshot membership and anchor coverage, without inferring returns."""
    return (
        ranked_df.group_by("scenario_cohort")
        .agg(
            pl.len().alias("symbol_count"),
            (pl.col("avwap_provenance") == "OBSERVED_ANCHORED_VWAP").sum().alias("observed_count"),
            (pl.col("avwap_provenance") == "SESSION_VWAP_PROXY").sum().alias("proxy_count"),
            (pl.col("avwap_provenance") == "ABSENT").sum().alias("absent_count"),
        )
        .with_columns(pl.lit(False).alias("order_eligible"))
        .sort("scenario_cohort")
    )


def build_sector_rotation_board(ranked_df: pl.DataFrame) -> pl.DataFrame:
    """Build full 11-GICS Sector Rotation Board (`LIVE_COHORT` | `NO_ACTIVE_MOVERS`).

    Always emits all 11 official GICS sectors ranked 1..11 by `sector_composite_score`,
    plus an explicit `UNMAPPED` row (rank 12) when unmapped symbols exist.
    """
    market_median = (
        _safe_float(ranked_df["daily_chg_pct"].median(), 0.0) if not ranked_df.is_empty() else 0.0
    )

    by_sector: dict[str, pl.DataFrame] = {}
    if not ranked_df.is_empty():
        for part in ranked_df.partition_by("sector_code", as_dict=False, maintain_order=True):
            code = str(part["sector_code"][0])
            by_sector[code] = part

    sector_defs: list[tuple[str, str, str]] = list(GICS_SECTORS)
    if UNMAPPED_SECTOR_CODE in by_sector:
        sector_defs.append((UNMAPPED_SECTOR_CODE, UNMAPPED_SECTOR_NAME, ""))

    gics_rows: list[dict[str, Any]] = []
    unmapped_row: dict[str, Any] | None = None

    for sec_code, sec_name, sec_etf in sector_defs:
        sub = by_sector.get(sec_code)
        if sub is None or sub.is_empty():
            row = {
                "sector_composite_rank": 0,
                "sector_code": sec_code,
                "sector_name": sec_name,
                "sector_etf": sec_etf,
                "coverage_status": "NO_ACTIVE_MOVERS",
                "sector_rotation_state": "NO_ACTIVE_MOVERS",
                "active_movers_count": 0,
                "sector_breadth_pct_up": 0.0,
                "breadth_delta_from_50": 0.0,
                "sector_median_chg_pct": 0.0,
                "sector_mean_chg_pct": 0.0,
                "sector_rs_vs_market": 0.0,
                "sector_sigma_breakout_median": 0.0,
                "sector_avg_tod_rvol": 0.0,
                "sector_total_dollar_vol": 0.0,
                "sector_extreme_movers_count": 0,
                "sector_h128_extended_count": 0,
                "sector_avg_p1": 0.0,
                "sector_avg_p2": 0.0,
                "sector_avg_p3": 0.0,
                "sector_avg_p4": 0.0,
                "sector_avg_p5": 0.0,
                "sector_avg_5pillar_score": 0.0,
                "sector_composite_score": 0.0,
                "top_alpha_symbol": "",
                "top_alpha_chg_pct": 0.0,
                "top_laggard_symbol": "",
                "top_laggard_chg_pct": 0.0,
                "order_eligible": False,
                "schema_version": SCHEMA_VERSION,
            }
            gics_rows.append(row)
            continue

        count = sub.height
        med_chg = _safe_float(sub["daily_chg_pct"].median(), 0.0)
        mean_chg = _safe_float(sub["daily_chg_pct"].mean(), 0.0)
        rs_vs_mkt = med_chg - market_median
        breadth_up = _safe_float((sub["daily_chg_pct"] > 0.0).mean(), 0.0) * 100.0
        breadth_delta = breadth_up - 50.0
        sig_med = _safe_float(sub["sigma_breakout"].median(), 0.0)
        avg_rvol = _safe_float(sub["tod_rvol"].mean(), 0.0)
        tot_dvol = _safe_float(sub["dollar_vol"].sum(), 0.0)
        extreme_cnt = int(
            sub.filter((pl.col("daily_chg_pct").abs() >= 5.0) | (pl.col("tod_rvol") >= 3.0)).height
        )
        h128_cnt = int(sub.filter(pl.col("h128_anti_chase_band") == "EXTENDED_FADE_RISK").height)

        avg_p1 = _safe_float(sub["p1_velocity_score"].mean(), 0.0)
        avg_p2 = _safe_float(sub["p2_microstructure_score"].mean(), 0.0)
        avg_p3 = _safe_float(sub["p3_technical_mtf_score"].mean(), 0.0)
        avg_p4 = _safe_float(sub["p4_sector_alpha_score"].mean(), 0.0)
        avg_p5 = _safe_float(sub["p5_catalyst_quality_score"].mean(), 0.0)
        avg_comp = _safe_float(sub["composite_5pillar_score"].mean(), 0.0)

        top_row = sub.sort(["daily_chg_pct", "symbol"], descending=[True, False]).row(0, named=True)
        lag_row = sub.sort(["daily_chg_pct", "symbol"], descending=[False, False]).row(
            0, named=True
        )

        if rs_vs_mkt > 0.0 and breadth_up >= 50.0:
            rot_state = "LEADING"
        elif rs_vs_mkt <= 0.0 and breadth_up >= 50.0:
            rot_state = "IMPROVING"
        elif rs_vs_mkt > 0.0 and breadth_up < 50.0:
            rot_state = "WEAKENING"
        else:
            rot_state = "LAGGING"

        rs_component = min(100.0, max(0.0, 50.0 + rs_vs_mkt * 8.0))
        depth_component = min(100.0, math.log1p(count) * 20.0)
        sec_comp = min(
            100.0,
            max(
                0.0,
                0.45 * avg_comp + 0.25 * rs_component + 0.20 * breadth_up + 0.10 * depth_component,
            ),
        )

        row = {
            "sector_composite_rank": 0,
            "sector_code": sec_code,
            "sector_name": sec_name,
            "sector_etf": sec_etf,
            "coverage_status": "LIVE_COHORT",
            "sector_rotation_state": rot_state,
            "active_movers_count": count,
            "sector_breadth_pct_up": breadth_up,
            "breadth_delta_from_50": breadth_delta,
            "sector_median_chg_pct": med_chg,
            "sector_mean_chg_pct": mean_chg,
            "sector_rs_vs_market": rs_vs_mkt,
            "sector_sigma_breakout_median": sig_med,
            "sector_avg_tod_rvol": avg_rvol,
            "sector_total_dollar_vol": tot_dvol,
            "sector_extreme_movers_count": extreme_cnt,
            "sector_h128_extended_count": h128_cnt,
            "sector_avg_p1": avg_p1,
            "sector_avg_p2": avg_p2,
            "sector_avg_p3": avg_p3,
            "sector_avg_p4": avg_p4,
            "sector_avg_p5": avg_p5,
            "sector_avg_5pillar_score": avg_comp,
            "sector_composite_score": sec_comp,
            "top_alpha_symbol": str(top_row["symbol"]),
            "top_alpha_chg_pct": _safe_float(top_row["daily_chg_pct"], 0.0),
            "top_laggard_symbol": str(lag_row["symbol"]),
            "top_laggard_chg_pct": _safe_float(lag_row["daily_chg_pct"], 0.0),
            "order_eligible": False,
            "schema_version": SCHEMA_VERSION,
        }
        if sec_code == UNMAPPED_SECTOR_CODE:
            unmapped_row = row
        else:
            gics_rows.append(row)

    gics_rows.sort(
        key=lambda r: (
            0 if r["coverage_status"] == "LIVE_COHORT" else 1,
            -float(r["sector_composite_score"]),
            -float(r["sector_rs_vs_market"]),
            str(r["sector_code"]),
        )
    )
    final_rows: list[dict[str, Any]] = []
    for idx, row in enumerate(gics_rows, start=1):
        row["sector_composite_rank"] = idx
        final_rows.append(row)
    if unmapped_row is not None:
        unmapped_row["sector_composite_rank"] = len(final_rows) + 1
        final_rows.append(unmapped_row)

    return pl.DataFrame(final_rows).select(list(SECTOR_BOARD_COLUMNS))


_GRAND_RANKING_POOL_KEYS: Final[tuple[str, ...]] = (
    "top_candidates",
    "landscape_extreme_movers",
    "lossless_high_liq_mid_large_caps",
    "disarmed_candidates",
    "track_only_candidates",
    "track_only_movers",
)


def _has_valid_symbol(item: Any) -> bool:
    return isinstance(item, Mapping) and bool(str(item.get("symbol") or "").strip())


def collect_grand_ranking_pools(doc: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Collect all symbols from flat grand-ranking pools and nested `tracks` mappings."""
    collected: list[dict[str, Any]] = []
    for pool_key in _GRAND_RANKING_POOL_KEYS:
        pool = doc.get(pool_key)
        if isinstance(pool, list):
            for item in pool:
                if _has_valid_symbol(item):
                    collected.append(dict(item))
    tracks = doc.get("tracks")
    if isinstance(tracks, Mapping):
        for track_name in sorted(tracks):
            track_pool = tracks.get(track_name)
            if isinstance(track_pool, list):
                for item in track_pool:
                    if _has_valid_symbol(item):
                        collected.append(dict(item))
    return collected


def _is_valid_ranked_parquet(df: pl.DataFrame) -> bool:
    if df.schema != _empty_ranked_df().schema:
        return False
    if df.is_empty():
        return True
    if (
        not df["tod_rvol_source"]
        .is_in(["time_of_day", "same_session_minutes", "unknown"])
        .fill_null(False)
        .all()
    ):
        return False
    if any(
        not df[c].drop_nulls().is_finite().all()
        for c, dtype in df.schema.items()
        if dtype.is_float()
    ):
        return False
    schema_vals = set(df["schema_version"].drop_nulls().unique().to_list())
    if schema_vals != {SCHEMA_VERSION} or df["schema_version"].null_count() > 0:
        return False
    if df["order_eligible"].null_count() > 0:
        return False
    return all(v is False for v in df["order_eligible"].to_list())


_MOVERS = "live_whole_market_movers_manifest.json"
_RECEIPT = "all_market_5pillar_receipt.json"
_FILES = (LIVE_5PILLAR_PARQUET_FILENAME, LIVE_SECTOR_BOARD_PARQUET_FILENAME)
_WRITER = "ExtremeMoverScanner.scan"


def _guard_paths(root: Path, directory: Path) -> None:
    from tier0_sota.live.scanner import (
        DEFAULT_GRAND_MARKET_RANKING_FILENAME,
        _is_native_operational_path,
    )

    paths = [
        root,
        directory,
        *(
            directory / f
            for f in (_MOVERS, DEFAULT_GRAND_MARKET_RANKING_FILENAME, *_FILES, _RECEIPT)
        ),
    ]
    if not all(_is_native_operational_path(p) for p in paths):
        raise ValueError("Non-native publication path")


def _session_feed(instant: datetime) -> tuple[str, str]:
    from tier0_sota.live.scanner import eng, resolve_session_market_feed

    ns = int(instant.timestamp() * 1_000_000_000)
    session = eng.classify_us_equity_session_et(ns)
    return session, resolve_session_market_feed(session, ns).value


def _source_bytes(directory: Path) -> tuple[bytes, bytes]:
    from tier0_sota.live.scanner import DEFAULT_GRAND_MARKET_RANKING_FILENAME

    return (directory / _MOVERS).read_bytes(), (
        directory / DEFAULT_GRAND_MARKET_RANKING_FILENAME
    ).read_bytes()


def _identity(raw: tuple[bytes, bytes], doc: dict[str, Any]) -> dict[str, Any]:
    """Validate both scanner documents before accepting any projected rows."""
    ranking = doc["grand_market_ranking"]
    standalone = json.loads(raw[1])
    instant = rc._parse_utc_instant(doc["generated_at_utc"])
    digest = extract_scan_code_digest(doc)
    if (
        doc["schema_version"] != rc.WHOLE_MARKET_MOVERS_SCHEMA
        or instant is None
        or digest is None
        or digest != resolve_running_code_digest()
        or not isinstance(standalone, dict)
        or not rc._scan_pair(ranking, doc, standalone)["matches"]
        or doc["scan_clock_evidence"]["generated_at_utc"] != doc["generated_at_utc"]
        or doc["scan_clock_evidence"]["scan_code_digest"] != digest
        or ranking["ranking_contract_version"] != rc.RANKING_CONTRACT_VERSION
    ):
        raise ValueError("Inconsistent scan")
    session, feed = _session_feed(instant)
    sweep = doc["full_market_sweep_summary"]
    universe = rc._nonneg_int(sweep["universe_scanned"])
    qualifying = rc._nonneg_int(sweep["qualifying_movers_count"])
    candidates = rc._nonneg_int(ranking["summary"]["total_candidates"])
    observed = rc._nonneg_int(sweep["observed_snapshots"])
    admitted = rc._nonneg_int(sweep["admitted_snapshots"])
    if (
        session == "CLOSED"
        or session != ranking["active_session"]
        or feed != doc["market_data_feed"]
        or doc["feed_sources"][0] != f"alpaca_{feed}"
        or sweep["enabled"] is not True
        or not universe
        or qualifying is None
        or not len(doc["full_market_top_movers"]) <= qualifying <= universe
        or not rc.is_valid_sha256_hex(sweep["membership_sha256"])
        or not observed
        or observed > universe
        or admitted is None
        or not qualifying <= admitted <= observed
        or candidates is None
        or candidates < admitted
        or (not candidates and (observed != universe or ranking["disarmed_symbols"]))
        or ranking["universe_scanned"] != max(universe, candidates)
        or rc._nonneg_int(ranking["summary"]["disarmed_count"]) != len(ranking["disarmed_symbols"])
        or rc._nonneg_int(doc["ranked_count"]) != len(doc["entries"])
        or rc._nonneg_int(ranking["summary"]["top_ranked_count"]) != len(ranking["top_candidates"])
        or rc._nonneg_int(ranking["summary"]["disarmed_candidates_returned"])
        != len(ranking["disarmed_candidates"])
    ):
        raise ValueError("Invalid source feed or counts")
    return {
        "writer_id": _WRITER,
        "scan_clock_evidence": doc["scan_clock_evidence"],
        "scan_id": rc.build_scan_id(doc["generated_at_utc"], digest),
        "scan_code_digest": digest,
        "source_generated_at_utc": doc["generated_at_utc"],
        "session": session,
        "feed_source": f"alpaca_{feed}",
        "universe_scanned": universe,
        "sweep_floor_usd": sweep["min_price_usd"],
        "qualifying_count": qualifying,
        "candidate_count": candidates,
        "admitted_snapshots": admitted,
        "observed_snapshots": observed,
        "membership_sha256": sweep["membership_sha256"],
        "movers_sha256": hashlib.sha256(raw[0]).hexdigest(),
        "ranking_sha256": hashlib.sha256(raw[1]).hexdigest(),
    }


def _current(
    identity: Mapping[str, Any], now: datetime, ceiling: float = DEFAULT_MAX_PARQUET_AGE_SECONDS
) -> bool:
    instant = datetime.fromisoformat(identity["source_generated_at_utc"])
    age = (now - instant).total_seconds()
    session, feed = _session_feed(now)
    return (
        0 <= age < min(ceiling, DEFAULT_MAX_PARQUET_AGE_SECONDS)
        and session == identity["session"]
        and f"alpaca_{feed}" == identity["feed_source"]
    )


def _validate_members(doc: dict[str, Any], identity: dict[str, Any], ranked: pl.DataFrame) -> None:
    symbols = set(ranked["symbol"].to_list())
    pools = [
        *doc["full_market_top_movers"],
        *doc["early_stage_ignition_movers"],
        *doc["first_hint_unusual_volume_movers"],
        *doc["unusual_volume_anomalies"],
        *doc["entries"],
        *collect_grand_ranking_pools(doc["grand_market_ranking"]),
    ]
    if (
        not _is_valid_ranked_parquet(ranked)
        or len(symbols) != ranked.height
        or ranked.height < identity["qualifying_count"]
        or ranked.height > identity["candidate_count"] + identity["qualifying_count"]
        or any(not sym for sym in symbols)
        or any(r["symbol"] not in symbols for r in pools)
        or (
            not symbols
            and len(set(doc["grand_market_ranking"]["disarmed_symbols"]))
            != identity["candidate_count"]
        )
    ):
        raise ValueError("Invalid publication membership")


def _commit(
    directory: Path,
    raw: tuple[bytes, bytes],
    identity: dict[str, Any],
    ranked: pl.DataFrame,
    board: pl.DataFrame,
    *,
    price_times: dict[str, str | None],
    measurements: dict[str, dict[str, float]],
    now_utc: datetime | None = None,
    deadline: float | None = None,
    previous: bytes | None = None,
) -> dict[str, Any]:
    """Stage both outputs. Commit their byte digests last, rolling back failed replacements."""

    def check_generation() -> None:
        if deadline is not None and time.monotonic() >= deadline:
            raise TimeoutError("Advisory budget expired")
        # Injected scans can materialize offline fixtures (#419). A missing clock
        # never authorizes replacement, a CLI rewrite, or a live read.
        if (
            now_utc is None
            or (directory / _RECEIPT).exists()
            or any((directory / name).exists() for name in _FILES)
        ) and not rc.evaluate_clock_freshness(
            identity["scan_clock_evidence"], rc.capture_observer_clock_evidence()
        )["available"]:
            raise ValueError("Unverified scan clock")
        if not _current(identity, now_utc or datetime.now(UTC)) or raw != _source_bytes(directory):
            raise ValueError("Scan changed during publication")

    check_generation()
    receipt = {**identity, "row_count": ranked.height, "board_count": board.height}
    metadata = {"generation": json.dumps(receipt, sort_keys=True)}
    target = directory / _RECEIPT
    with tempfile.TemporaryDirectory(dir=directory) as tmp:
        stage = Path(tmp)
        for name, frame in zip(_FILES, (ranked, board), strict=True):
            tags = dict(metadata)
            if name == LIVE_5PILLAR_PARQUET_FILENAME:
                tags["price_observed_at_utc"] = json.dumps(price_times, sort_keys=True)
                tags["measurements"] = json.dumps(measurements, sort_keys=True, allow_nan=False)
            frame.write_parquet(stage / name, metadata=tags)
            receipt[name] = hashlib.sha256((stage / name).read_bytes()).hexdigest()
        (stage / _RECEIPT).write_text(json.dumps(receipt, sort_keys=True), encoding="utf-8")
        with (directory / _MOVERS).open("rb") as lock:
            if os.name == "posix":
                import fcntl

                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if previous is not None and (
                target.read_bytes() != previous
                or any(
                    hashlib.sha256((directory / name).read_bytes()).hexdigest()
                    != json.loads(previous)[name]
                    for name in _FILES
                )
            ):
                raise ValueError("Publication changed during verification")
            check_generation()
            replaced = []
            try:
                for name in (*_FILES, _RECEIPT):
                    path = directory / name
                    if path.exists():
                        os.link(path, stage / (name + ".old"))
                    os.replace(stage / name, path)
                    replaced.append(name)
            except OSError:
                for name in reversed(replaced):
                    backup = stage / (name + ".old")
                    if backup.exists():
                        os.replace(backup, directory / name)
                    else:
                        (directory / name).unlink()
                raise
    return {
        "schema_version": SCHEMA_VERSION,
        "ranked_parquet_path": str(directory / _FILES[0]),
        "sector_board_parquet_path": str(directory / _FILES[1]),
        "total_symbols_ranked": ranked.height,
        "sectors_emitted": board.height,
        "unmapped_symbols_count": ranked.filter(
            pl.col("sector_code") == UNMAPPED_SECTOR_CODE
        ).height,
        "order_eligible": False,
    }


def _observed_measurements(
    rows: Sequence[Mapping[str, Any]], ranked: pl.DataFrame
) -> dict[str, dict[str, float]]:
    """977/e34124–26. Keep source observations separate from offline imputations."""
    observed: dict[str, dict[str, float]] = {sym: {} for sym in ranked["symbol"]}
    enriched = {r["symbol"] for r in rows if rc._parse_utc_instant(r.get("bar_close_utc"))}
    for row in rows:
        sym = row["symbol"]
        fields = observed[sym]
        # Grand-ranking volume and reversal summaries can contain fallback
        # values. Only an actual bar enrichment can supply their measurements.
        if sym in enriched:
            for group, key, name in (
                ("mtf_mega_trend", "aligned_intervals_count", "mtf_aligned_intervals"),
                ("reversal_convergence", "wick_rejection_ratio", "wick_rejection_ratio"),
            ):
                nested = row.get(group)
                if (
                    isinstance(nested, Mapping)
                    and (value := _safe_opt_float(nested.get(key))) is not None
                ):
                    fields.setdefault(name, value)
        if isinstance(row.get("disarm_reasons"), list):
            fields.setdefault("disarm_count", len(row["disarm_reasons"]))
        if _safe_opt_float(row.get("last_price")) is None:
            continue
        for key in (
            "intraday_from_open_pct",
            "tod_rvol",
            "dollar_vol",
            "spread_bps",
            "vol_buildup_ratio",
            "hidden_volume_ratio",
            "darkpool_trf_ratio",
            "vwap_dist_pct",
            "mtf_aligned_intervals",
            "wick_rejection_ratio",
            "disarm_count",
        ):
            if (value := _safe_opt_float(row.get(key))) is not None:
                fields.setdefault(key, value)
        for key in ("daily_chg_pct", "daily_change_pct", "change_pct", "session_move_pct"):
            if (value := _safe_opt_float(row.get(key))) is not None:
                fields.setdefault("daily_chg_pct", value)
                break
        if (value := _safe_opt_float(row.get("rvol"))) is not None:
            fields.setdefault("tod_rvol", value)
        if (natr := _safe_opt_float(row.get("natr_pct"))) is not None and natr > 0:
            fields.setdefault("natr_pct", natr)
        if (
            row.get("is_true_anchored_vwap") is True
            and (value := _safe_opt_float(row.get("avwap_dist_pct"))) is not None
        ):
            fields.setdefault("avwap_dist_pct", value)

    for record in ranked.iter_rows(named=True):
        fields = observed[record["symbol"]]
        if record["avwap_provenance"] != "OBSERVED_ANCHORED_VWAP":
            fields.pop("avwap_dist_pct", None)
        # Retain the ranker's units and measured values. Its duplicate merge
        # can otherwise replace an observed zero with a fallback or a later move.
        for key in fields:
            if fields[key] != 0 and key != "vol_buildup_ratio":
                fields[key] = record[key]
        if "natr_pct" in fields and fields.get("daily_chg_pct") == record["daily_chg_pct"]:
            fields["sigma_breakout"] = record["sigma_breakout"]
    return observed


def write_all_market_5pillar_parquets(
    rows: Sequence[Mapping[str, Any]],
    manifest_dir: Path,
    *,
    data_root: Path,
    source_path: Path,
    serialized: str,
    snapshots: Mapping[str, Any],
    admitted_symbols: frozenset[str],
    combined_symbols: frozenset[str],
    previous_closes: Mapping[str, float],
    bar_closes: Mapping[str, float],
    qualifying_count: int,
    now_utc: datetime | None,
    deadline: float,
) -> dict[str, Any]:
    """Only a completed, observed scan can attest the full pre-slice capture."""
    _guard_paths(data_root, manifest_dir)
    raw = _source_bytes(manifest_dir)
    if source_path != manifest_dir / _MOVERS or raw[0] != serialized.encode():
        raise ValueError("Unmatched scanner source")
    source = json.loads(raw[0])
    from tier0_sota.live.scanner import sweep_membership_digest

    identity = _identity(raw, source)
    qualifying = rows[:qualifying_count]
    combined = {
        row["symbol"]
        for key in (
            "entries",
            "early_stage_ignition_movers",
            "full_market_top_movers",
            "first_hint_unusual_volume_movers",
            "unusual_volume_anomalies",
        )
        for row in source[key]
    }
    candidates = admitted_symbols | combined_symbols
    if (
        not snapshots
        or len(snapshots) != identity["observed_snapshots"]
        or sweep_membership_digest(snapshots, qualifying) != identity["membership_sha256"]
        or admitted_symbols
        != {s for s, row in snapshots.items() if row["quote_reject_reason"] is None}
        or len(admitted_symbols) != identity["admitted_snapshots"]
        or combined_symbols != combined
        or (combined & snapshots.keys()) - admitted_symbols
        or len(candidates) != identity["candidate_count"]
        or (
            not candidates
            and not rc.evaluate_clock_freshness(
                identity["scan_clock_evidence"], rc.capture_observer_clock_evidence()
            )["available"]
        )
        or any(r["symbol"] not in candidates for r in rows)
        or any(r["symbol"] not in admitted_symbols for r in qualifying)
        or any(
            row["symbol"] != key
            or row["as_of_utc"] != identity["source_generated_at_utc"]
            or row.get("scan_id", identity["scan_id"]) != identity["scan_id"]
            for key, row in snapshots.items()
        )
        or qualifying_count != identity["qualifying_count"]
        or not _current(identity, now_utc or datetime.now(UTC))
        or any(
            s["session"] != identity["session"] or s["feed"] != source["market_data_feed"]
            for s in snapshots.values()
        )
        or any(
            not _has_valid_symbol(r)
            or r.get("scan_id", identity["scan_id"]) != identity["scan_id"]
            or r.get("scan_code_digest", identity["scan_code_digest"])
            != identity["scan_code_digest"]
            or r.get("generated_at_utc", source["generated_at_utc"]) != source["generated_at_utc"]
            for r in rows
        )
    ):
        raise ValueError("Incomplete or mixed scan")
    # 977/e34125. The full sweep observes prices even for symbols outside all
    # published pools. Missing snapshots do not identify a halt or a missing close.
    identity["below_sweep_floor"] = sum(
        row["last_price"] is not None and row["last_price"] < identity["sweep_floor_usd"]
        for row in snapshots.values()
    )
    # #423. Pair the sweep, entries and both ranking sources with one verified scan.
    ranked = compute_all_market_5pillar_polars(
        [{**r, "scan_id": identity["scan_id"]} for r in rows]
    )
    _validate_members(source, identity, ranked)
    # 977/e34124. The ranker keeps the first positive price. Sweep rows come
    # first, followed by entries (closed bars), then the other snapshot pools.
    captured = {row["symbol"] for row in rows[:qualifying_count]}
    entries = {row["symbol"]: row for row in source["entries"]}
    price_times: dict[str, str | None] = {}
    measurements = _observed_measurements(rows, ranked)
    for symbol, price in ranked.select("symbol", "last_price").iter_rows():
        entry = entries.get(symbol)
        snapshot = snapshots.get(symbol, {})
        stamp = None
        selected = None
        if price > 0 and symbol not in captured and entry is not None:
            if price == entry.get("last_price"):
                stamp = entry.get("bar_close_utc")
                selected = bar_closes.get(symbol)
        elif price > 0 and price == round(snapshot.get("last_price", 0), 4):
            stamp = snapshot.get("price_observed_at_utc")
            selected = snapshot["last_price"]
        price_times[symbol] = stamp
        # Mac 487/e22130. Match the scanner's signed move from the actual
        # selected price and adjusted prior close, before presentation rounding.
        prior = previous_closes.get(symbol)
        if selected is not None and prior is not None and prior > 0:
            measurements[symbol]["daily_chg_pct"] = ((selected / prior) - 1.0) * 100.0
        else:
            measurements[symbol].pop("daily_chg_pct", None)
            measurements[symbol].pop("sigma_breakout", None)
    return _commit(
        manifest_dir,
        raw,
        identity,
        ranked,
        build_sector_rotation_board(ranked),
        price_times=price_times,
        measurements=measurements,
        now_utc=now_utc,
        deadline=deadline,
    )


def load_live_all_market_5pillar_snapshot(
    data_root: Path,
    *,
    manifest_dir: Path | None = None,
    max_parquet_age_seconds: float = DEFAULT_MAX_PARQUET_AGE_SECONDS,
    engine: Literal["polars", "duckdb"] = "polars",
    now_utc: datetime | None = None,
) -> dict[str, Any]:
    """Read one committed generation. Neither slice JSON nor mtime proves publication."""
    directory = manifest_dir if manifest_dir is not None else data_root / "manifests"
    result: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "source_path": "UNAVAILABLE",
        "as_of_utc": None,
        "parquet_age_seconds": None,
        "feed_source": None,
        "session": None,
        "total_symbols_ranked": None,
        "unmapped_symbols_count": None,
        "order_eligible": False,
        "ranked_df": _empty_ranked_df(),
        "sector_board_df": pl.DataFrame(),
    }
    try:
        _guard_paths(data_root, directory)
        movers = (directory / _MOVERS).read_bytes()
        doc = json.loads(movers)
        instant = rc._parse_utc_instant(doc["generated_at_utc"])
        now = now_utc or datetime.now(UTC)
        if instant is None:
            return result
        result.update(
            as_of_utc=instant.isoformat(), parquet_age_seconds=(now - instant).total_seconds()
        )
        raw = _source_bytes(directory)
        if raw[0] != movers or instant > now:
            return result
        identity = _identity(raw, doc)
        result.update(feed_source=identity["feed_source"], session=identity["session"])
        receipt = (directory / _RECEIPT).read_bytes()
        record = json.loads(receipt)
        observed = rc._nonneg_int(record["observed_snapshots"])
        below = rc._nonneg_int(record["below_sweep_floor"])
        if (
            not observed
            or observed != identity["observed_snapshots"]
            or below is None
            or not below <= observed <= identity["universe_scanned"]
        ):
            return result
        identity.update(observed_snapshots=observed, below_sweep_floor=below)
        content = [(directory / name).read_bytes() for name in _FILES]
        ranked, board = (pl.read_parquet(data) for data in content)
        if "tod_rvol_source" not in ranked.columns:
            # Only upgrade the exact previous schema. Keep verification of the
            # original bytes, generation and receipt below intact.
            schema = _empty_ranked_df().drop("tod_rvol_source").schema
            if ranked.schema != schema:
                return result
            ranked = ranked.with_columns(pl.lit("unknown").alias("tod_rvol_source")).select(
                RANKED_OUTPUT_COLUMNS
            )
        expected = {**identity, "row_count": ranked.height, "board_count": board.height}
        metadata = json.dumps(expected, sort_keys=True)
        for name, data in zip(_FILES, content, strict=True):
            if pl.read_parquet_metadata(data).get("generation") != metadata:
                return result
            expected[name] = hashlib.sha256(data).hexdigest()
        if not rc._json_strict_equal(record, expected):
            return result
        _validate_members(doc, identity, ranked)
        tags = pl.read_parquet_metadata(content[0])
        price_times = json.loads(tags["price_observed_at_utc"])
        measurements = json.loads(tags["measurements"])
        if (
            not isinstance(price_times, dict)
            or set(price_times) != set(ranked["symbol"])
            or not isinstance(measurements, dict)
            or measurements.keys() != price_times.keys()
            or any(
                not isinstance(fields, dict)
                or any(
                    type(value) not in (int, float) or not math.isfinite(value)
                    for value in fields.values()
                )
                for fields in measurements.values()
            )
        ):
            return result
        expected_board = build_sector_rotation_board(ranked)
        if (
            board.schema != expected_board.schema
            or not board.equals(expected_board)
            or (
                receipt != (directory / _RECEIPT).read_bytes()
                or raw != _source_bytes(directory)
                or any(
                    data != (directory / name).read_bytes()
                    for name, data in zip(_FILES, content, strict=True)
                )
            )
        ):
            return result
        freshness = rc.evaluate_clock_freshness(
            identity["scan_clock_evidence"], rc.capture_observer_clock_evidence()
        )
        if not freshness["available"] and freshness["reason"] != rc.UNAVAILABLE_STALE:
            return result
        # 977/e34125. Distinct published symbols and sweep inputs describe
        # different pools. Preserve their verified sizes even after expiry.
        result.update(
            observed_symbol_count=ranked.height,
            universe_scanned=identity["universe_scanned"],
            observed_snapshot_count=observed,
        )
        if not freshness["available"] or not _current(
            identity, now_utc or datetime.now(UTC), max_parquet_age_seconds
        ):
            result.update(source_path="STALE", stale_count=ranked.height or None)
            return result
        if engine == "duckdb" and not ranked.is_empty():
            independent = compute_all_market_5pillar_duckdb(ranked)
            if not compute_polars_duckdb_max_abs_diff(ranked, independent) < 1e-9:
                return result
        from tier0_sota.terminal.manifest import evaluate_feed_clock_freshness

        # Re-evaluate on every read. A new scan or a fresh quote does not
        # advance the price clock, including across a BOATS/SIP handoff.
        read_at = now_utc or datetime.now(UTC)
        price_status: dict[str, str] = {}
        price_ages: dict[str, float | None] = {}
        for symbol, row_time in ranked.select("symbol", "as_of_utc").iter_rows():
            raw_time = price_times[symbol]
            stamp = rc._parse_utc_instant(raw_time)
            if raw_time is not None and stamp is None:
                return result
            state, age = evaluate_feed_clock_freshness(stamp, read_at)
            row_stamp = rc._parse_utc_instant(row_time)
            if row_stamp is None or row_stamp > instant or (stamp is not None and stamp > instant):
                state = "UNAVAILABLE"
            elif state == "CURRENT" and (
                (read_at - row_stamp).total_seconds()
                >= min(max_parquet_age_seconds, DEFAULT_MAX_PARQUET_AGE_SECONDS)
                or _session_feed(row_stamp) != (identity["session"], doc["market_data_feed"])
            ):
                state = "STALE"
            if (
                stamp is not None
                and state == "CURRENT"
                and _session_feed(stamp) != (identity["session"], doc["market_data_feed"])
            ):
                state = "STALE"
            price_status[symbol] = state
            price_ages[symbol] = None if state == "UNAVAILABLE" else age
        exceptions = doc["full_market_sweep_summary"]["quote_exception_counts"]
        result.update(
            source_path="PARQUET_LIVE_EMPTY" if ranked.is_empty() else "PARQUET_LIVE",
            price_observed_at_utc=price_times,
            price_age_seconds=price_ages,
            price_status=price_status,
            measurements=measurements,
            stale_trade_count=rc._nonneg_int(exceptions.get("STALE_TRADE")),
            stale_quote_count=rc._nonneg_int(exceptions.get("STALE_QUOTE")),
            halted_count=rc._nonneg_int(exceptions.get("LULD_HALTED")),
            stale_count=sum(state == "STALE" for state in price_status.values()),
            unavailable_price_count=sum(state == "UNAVAILABLE" for state in price_status.values()),
            below_sweep_floor_count=below,
            sweep_floor_usd=identity["sweep_floor_usd"],
            missing_snapshot_count=identity["universe_scanned"] - observed,
            total_symbols_ranked=ranked.height,
            unmapped_symbols_count=ranked.filter(
                pl.col("sector_code") == UNMAPPED_SECTOR_CODE
            ).height,
            ranked_df=ranked,
            sector_board_df=board,
            _identity=identity,
            _source=raw,
            _receipt=receipt,
        )
    except (
        OSError,
        ValueError,
        TypeError,
        KeyError,
        AttributeError,
        IndexError,
        OverflowError,
        pl.exceptions.PolarsError,
    ):
        logging.getLogger(__name__).debug("Unavailable advisory generation", exc_info=True)
    return result


_ALL_NONNULL_FLOAT_PARITY_COLUMNS: Final[tuple[str, ...]] = (
    "last_price",
    "daily_chg_pct",
    "intraday_from_open_pct",
    "tod_rvol",
    "dollar_vol",
    "vol_buildup_ratio",
    "hidden_volume_ratio",
    "darkpool_trf_ratio",
    "natr_pct",
    "vwap_dist_pct",
    "avwap_dist_pct",
    "wick_rejection_ratio",
    "catalyst_score",
    "confidence_score",
    *NUMERIC_PARITY_COLUMNS,
)
_ALL_EXACT_NONNULL_PARITY_COLUMNS: Final[tuple[str, ...]] = (
    "market_rank",
    "sector_rank",
    "symbol",
    "exchange",
    "company_name",
    "sic",
    "sector_code",
    "sector_name",
    "sector_etf",
    "subtheme_etf",
    "is_etf",
    "sector_mapping_source",
    "price_tier",
    "stage",
    "side",
    "session",
    "tod_rvol_source",
    "avwap_provenance",
    "as_of_utc",
    "scenario_cohort",
    "mtf_aligned_intervals",
    "disarm_count",
    "historical_edge_tier",
    "low_rvol_demoted",
    "h128_anti_chase_band",
    "sector_member_count",
    "order_eligible",
    "schema_version",
)


def compute_polars_duckdb_max_abs_diff(polars_df: pl.DataFrame, duckdb_df: pl.DataFrame) -> float:
    """Return max abs float diff across all ranked columns, or `inf` on schema/rank/NaN/null."""
    expected_schema = _empty_ranked_df().schema
    if polars_df.schema != expected_schema or duckdb_df.schema != expected_schema:
        return math.inf
    if polars_df.height != duckdb_df.height:
        return math.inf
    if polars_df.is_empty():
        return 0.0
    # Strict rank, metadata, membership & advisory parity in ranked order (zero nulls allowed)
    for exact_col in _ALL_EXACT_NONNULL_PARITY_COLUMNS:
        if polars_df[exact_col].null_count() > 0 or duckdb_df[exact_col].null_count() > 0:
            return math.inf
        if polars_df[exact_col].to_list() != duckdb_df[exact_col].to_list():
            return math.inf
    p_sorted = polars_df.sort("symbol")
    d_sorted = duckdb_df.sort("symbol")
    if p_sorted["symbol"].to_list() != d_sorted["symbol"].to_list():
        return math.inf
    max_diff = 0.0
    for col in _ALL_NONNULL_FLOAT_PARITY_COLUMNS:
        p_col = p_sorted[col]
        d_col = d_sorted[col]
        if (
            p_col.null_count() > 0
            or d_col.null_count() > 0
            or bool(p_col.is_nan().any())
            or bool(d_col.is_nan().any())
            or bool(p_col.is_infinite().any())
            or bool(d_col.is_infinite().any())
        ):
            return math.inf
        diffs = (p_col - d_col).abs()
        raw_max = diffs.max()
        if raw_max is None or isinstance(raw_max, bool) or not isinstance(raw_max, (int, float)):
            return math.inf
        col_max = float(raw_max)
        if not math.isfinite(col_max):
            return math.inf
        if col_max > max_diff:
            max_diff = col_max
    # Explicitly nullable spread_bps: null masks must match identically, non-nulls must match
    p_sp = p_sorted["spread_bps"]
    d_sp = d_sorted["spread_bps"]
    if p_sp.is_null().to_list() != d_sp.is_null().to_list():
        return math.inf
    p_sp_nn = p_sp.drop_nulls()
    d_sp_nn = d_sp.drop_nulls()
    if p_sp_nn.len() > 0:
        if (
            bool(p_sp_nn.is_nan().any())
            or bool(d_sp_nn.is_nan().any())
            or bool(p_sp_nn.is_infinite().any())
            or bool(d_sp_nn.is_infinite().any())
        ):
            return math.inf
        raw_sp_max = (p_sp_nn - d_sp_nn).abs().max()
        if (
            raw_sp_max is None
            or isinstance(raw_sp_max, bool)
            or not isinstance(raw_sp_max, (int, float))
        ):
            return math.inf
        sp_max = float(raw_sp_max)
        if not math.isfinite(sp_max):
            return math.inf
        if sp_max > max_diff:
            max_diff = sp_max
    return max_diff


def _build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Tier-0 All-Market 5-Pillar & 11-GICS Sector Rotation Ranker (Advisory-Only)"
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        default=Path(os.environ.get("TIER0_DATA_ROOT", ".")),
        help="Path to sota-data root containing manifests/ and prewall-lake/public-tables/.",
    )
    parser.add_argument(
        "--engine",
        choices=("polars", "duckdb"),
        default="polars",
        help="Ranking compute engine (default: polars).",
    )
    parser.add_argument(
        "--write-parquets",
        action="store_true",
        help="Atomically persist all_market_5pillar_live.parquet and sector_rotation_live.parquet.",
    )
    parser.add_argument(
        "--verify-parity",
        action="store_true",
        help="Run both Polars and DuckDB engines and exit non-zero if abs(diff) >= 1e-9.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_cli_parser().parse_args(argv)
    data_root: Path = args.data_root
    manifest_dir = data_root / "manifests"

    snap = load_live_all_market_5pillar_snapshot(data_root, engine=args.engine)
    ranked_df: pl.DataFrame = snap["ranked_df"]
    board_df: pl.DataFrame = snap["sector_board_df"]

    # Capture authoritative snapshot ONCE; verify & publish that exact DataFrame (zero re-reads).
    parity_diff: float | None = None
    valid = snap["total_symbols_ranked"] is not None
    parity_ok: bool | None = None
    if args.verify_parity and valid and not ranked_df.is_empty():
        p_df = compute_all_market_5pillar_polars(ranked_df)
        d_df = compute_all_market_5pillar_duckdb(ranked_df)
        pd_diff = compute_polars_duckdb_max_abs_diff(p_df, d_df)
        snap_diff = compute_polars_duckdb_max_abs_diff(ranked_df, p_df)
        parity_diff = max(pd_diff, snap_diff)
        parity_ok = math.isfinite(parity_diff) and parity_diff < 1e-9

    written: dict[str, Any] | None = None
    if args.write_parquets and valid and parity_ok is not False:
        try:
            _guard_paths(data_root, manifest_dir)
            written = _commit(
                manifest_dir,
                snap["_source"],
                snap["_identity"],
                ranked_df,
                board_df,
                price_times=snap["price_observed_at_utc"],
                measurements=snap["measurements"],
                previous=snap["_receipt"],
            )
        except (OSError, ValueError, pl.exceptions.PolarsError):
            valid = False
            snap["source_path"] = "UNAVAILABLE"

    live_sectors = (
        board_df.filter(pl.col("coverage_status") == "LIVE_COHORT").height if valid else None
    )
    out = {
        "schema_version": SCHEMA_VERSION,
        "source_path": snap["source_path"],
        "as_of_utc": snap["as_of_utc"],
        "engine": args.engine,
        "total_symbols_ranked": ranked_df.height if valid else None,
        "sectors_emitted": board_df.height if valid else None,
        "sectors_live_count": live_sectors,
        "unmapped_symbols_count": snap["unmapped_symbols_count"],
        "parity_max_abs_diff": (
            parity_diff if (parity_diff is None or math.isfinite(parity_diff)) else "inf"
        ),
        "parity_ok": parity_ok,
        "parity_checked": parity_ok is not None,
        "written": written,
        "order_eligible": False,
    }
    print(json.dumps(out, indent=2, sort_keys=True))
    return 0 if valid and parity_ok is not False else 1


if __name__ == "__main__":
    raise SystemExit(main())
