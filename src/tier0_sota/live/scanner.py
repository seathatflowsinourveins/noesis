"""Whole-market live extreme-mover scanner (Alpaca SIP + FINRA TRF + ETB lookup)."""

from __future__ import annotations

import contextlib
import hashlib
import itertools
import json
import logging
import math
import os
import re

try:
    import fcntl as _fcntl
except ImportError:  # pragma: no cover
    _fcntl = None
import stat
import statistics
import subprocess
import sys
import threading
import time
import weakref
from collections import Counter, deque
from collections.abc import Callable, Iterable, Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from contextvars import ContextVar
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal
from functools import partial
from pathlib import Path
from typing import Any, Final, Literal
from urllib.parse import urlparse
from zoneinfo import ZoneInfo

import alpaca.data as ad
import alpaca.trading as at
import polars as pl
from alpaca.common.enums import Sort
from alpaca.common.exceptions import APIError
from alpaca.data.enums import (
    Adjustment,
    CorporateActionsType,
    DataFeed,
    Exchange,
    MostActivesBy,
    OptionsFeed,
)
from alpaca.data.historical.corporate_actions import CorporateActionsClient
from alpaca.data.historical.news import NewsClient
from alpaca.data.historical.option import OptionHistoricalDataClient
from alpaca.data.models.bars import Bar
from alpaca.data.models.corporate_actions import CorporateActionsSet
from alpaca.data.models.trades import Trade, TradingStatus
from alpaca.data.requests import (
    CorporateActionsRequest,
    MarketMoversRequest,
    MostActivesRequest,
    NewsRequest,
    OptionBarsRequest,
    OptionChainRequest,
    StockBarsRequest,
    StockSnapshotRequest,
    StockTradesRequest,
)
from alpaca.data.timeframe import TimeFrame
from alpaca.trading.enums import AssetBorrowStatus, AssetClass, AssetStatus
from alpaca.trading.requests import GetAssetsRequest, GetOptionContractsRequest
from nautilus_trader.indicators import (
    AverageTrueRange,
    MovingAverageType,
    VolumeWeightedAveragePrice,
)
from requests import Response
from requests.adapters import HTTPAdapter
from requests.exceptions import RequestException, Timeout

from tier0_sota import conviction as conv
from tier0_sota import discovery as disc
from tier0_sota import engine as eng
from tier0_sota import risk as rk
from tier0_sota.live import terminal_feed_store
from tier0_sota.live.alert_pregate import (
    H128_DETPREGATE_PROJECTION_SCHEMA,
    H128DetPreGateRowProjectionV1,
    H128DetPreGateSummaryV1,
    evaluate_nms_cross_section_h128_pregate,
)
from tier0_sota.live.compounding_feedback import (
    PAPER_POLICY_OBSERVATION,
    CompoundingFeedbackPolicySnapshot,
    evaluate_symbol_feedback_gate,
    feedback_policy_fields,
    paper_feedback_policy_tags,
    paper_side,
    resolve_session_be_plus_fee_bps,
    snapshot_compounding_feedback_policy,
)
from tier0_sota.live.ranking_contract import (
    RANKING_CONTRACT_VERSION,
    build_scan_id,
    build_unattested_scanner_bar_inventory,
    capture_scan_clock_evidence,
    evaluate_calibration_pin,
)
from tier0_sota.live.stage_manifest import (
    SCAN_CODE_DIGEST_FIELD,
    InconsistentScanDigestError,
    InvalidScanDigestError,
    is_valid_sha256_hex,
    resolve_running_code_digest,
)

_NY_TZ = ZoneInfo("America/New_York")
VIX_PROXY_SYMBOL: str = "VIXY"
DEFAULT_PIN_SYMBOLS: tuple[str, ...] = ("SOXL", "SOXS", "TQQQ", "SQQQ")
FLAGSHIP_LIQUID_SYMBOLS: tuple[str, ...] = (
    "TQQQ",
    "SQQQ",
    "SOXL",
    "SOXS",
    "NVDA",
    "MU",
    "AMD",
    "TSLA",
    "QQQ",
    "SPY",
)
DEFAULT_EARLY_MOVER_TUNING_FILENAME = "early_mover_tuning_manifest.json"
EARLY_MOVER_TUNING_MAX_AGE_HOURS = 168.0
OVERNIGHT_SEED_SYMBOLS: tuple[str, ...] = (
    "NVDA",
    "TSLA",
    "AMD",
    "PLTR",
    "SMCI",
    "MSTR",
    "COIN",
    "AVGO",
    "META",
    "SPXS",
    "UPRO",
)
TECHNICAL_BREAKOUT_LEADER_SYMBOLS: tuple[str, ...] = (
    "NVDA",
    "AVGO",
    "AMD",
    "TSLA",
    "META",
    "PLTR",
    "SMCI",
    "MU",
    "MSTR",
    "COIN",
    "DELL",
    "MRVL",
    "SNDK",
    "AAPL",
    "MSFT",
    "AMZN",
    "GOOGL",
    "INTC",
    "CRWV",
)
INVERSE_ETF_ANNUAL_EXPENSE_RATES: dict[str, float] = {
    "SOXS": 0.0099,
    "SQQQ": 0.0095,
    "SPXS": 0.0101,
    "SDOW": 0.0095,
    "NVD": 0.0115,
    "NVDS": 0.0115,
}
CORE_REGIME_BENCHMARKS = ("SPY", "QQQ", "SOXX")
EQUITY_BENCHMARKS = ("SPY", "QQQ", "SOXX", "RSP")
PREWALL_PIT_WALL_DATE = "2026-10-15"
STRICT_FIT_CUTOFF_ISO: str = disc.FIT_END_ISO
# Item 785: decisive PROVEN/NEGATIVE historical edge tiers require at least this many trades.
MIN_EDGE_TIER_TRADE_COUNT: Final[int] = 8
# Item 785: playback provenance labels so legacy pre-wall (<= 2026-10-15) thresholds are never
# mislabeled as the strict FIT window (<= STRICT_FIT_CUTOFF_ISO).
PLAYBACK_PROVENANCE_FROZEN_PREWALL: Final[str] = "FROZEN_PREWALL_ADR0040_0044"
PLAYBACK_PROVENANCE_STRICT_FIT: Final[str] = "STRICT_FIT_CUTOFF_ISO"


def classify_playback_provenance(
    cutoff_iso: str | None, *, has_explicit_fit_cutoff: bool = False
) -> str:
    """Label a playback/threshold source: strict FIT only with an explicit FIT cutoff.

    Legacy pre-wall sources (`prewall_cutoff_iso <= 2026-10-15`) are always labeled
    `FROZEN_PREWALL_ADR0040_0044`; only an explicit `fit_cutoff_iso <= STRICT_FIT_CUTOFF_ISO`
    earns `STRICT_FIT_CUTOFF_ISO`.
    """
    raw = str(cutoff_iso or "").strip()
    if has_explicit_fit_cutoff and _ISO_DATE_RE.match(raw) and raw <= STRICT_FIT_CUTOFF_ISO:
        return PLAYBACK_PROVENANCE_STRICT_FIT
    return PLAYBACK_PROVENANCE_FROZEN_PREWALL


def _is_paper_environment(environment: str | None) -> bool:
    """True only for an explicit PAPER environment (LIVE/SIM/None stay fail-closed)."""
    return environment is not None and str(environment).strip().upper() == "PAPER"


_TUNED_BRANCH_CALIBRATION_KEYS: frozenset[str] = frozenset(
    {"lit_iso_weight", "breakout_leader_bonus"}
)


def _default_native_data_root() -> Path:
    return Path(r"Z:\sota-data") if os.name == "nt" else Path.home() / "sota-data"


def _resolve_scanner_data_root() -> Path:
    raw = os.environ.get("TIER0_DATA_ROOT", "").strip()
    return Path(raw) if raw else _default_native_data_root()


DEFAULT_HISTORICAL_CALIBRATION_MANIFEST = (
    disc.DEFAULT_DATA_ROOT / "manifests" / "historical_extreme_mover_calibration_manifest.json"
)
DEFAULT_PREWALL_CALIBRATION_MANIFEST = (
    disc.DEFAULT_DATA_ROOT / "manifests" / "prewall_early_mover_calibration_manifest.json"
)
CALIBRATION_PIN_PATH_ENV = "TIER0_CALIBRATION_PIN_PATH"
CALIBRATION_PIN_SHA256_ENV = "TIER0_CALIBRATION_PIN_SHA256"
CALIBRATION_ALLOW_ROLLING_ENV = "TIER0_CALIBRATION_ALLOW_ROLLING_POSTWALL"
_PROSPECTIVE_ROLLING_MIN_UTC = datetime(2026, 12, 1, 0, 0, 0, tzinfo=UTC)
_PREWALL_WALL_END_UTC = datetime(2026, 10, 1, 23, 59, 59, 999999, tzinfo=UTC)
_PREWALL_FIT_END_EXCLUSIVE_MAX_UTC = datetime(2026, 10, 2, 0, 0, 0, tzinfo=UTC)
_SEALED_HOLDOUT_END_EXCLUSIVE_UTC = datetime(2026, 10, 16, 0, 0, 0, tzinfo=UTC)
DEFAULT_PERSYMBOL_SUMMARY_PARQUET = (
    disc.DEFAULT_DATA_ROOT / "manifests" / "persymbol_unified_summary.parquet"
)
DEFAULT_PERSYMBOL_MTF_PLAYBACK_FILENAME = "persymbol_mtf_volume_playback_quality_manifest.json"
DEFAULT_PERSYMBOL_MTF_PLAYBACK_MANIFEST = (
    disc.DEFAULT_DATA_ROOT / "manifests" / DEFAULT_PERSYMBOL_MTF_PLAYBACK_FILENAME
)
DEFAULT_MULTI_INTERVAL_MANIFEST_FILENAME = "multi_interval_sota_decision_manifest.json"
DEFAULT_GRAND_MARKET_RANKING_FILENAME = "grand_market_ranking_manifest.json"
DEFAULT_GRAND_REVERSAL_PLAYBACK_STUDY = (
    disc.DEFAULT_DATA_ROOT / "manifests" / "grand_reversal_playback_study.json"
)
GRAND_MARKET_RANKING_SCHEMA_VERSION = "tier0.grand-market-ranking.v1"
RISK_KERNEL_SHA256 = "ad8071dcd4196c4c529c02107114ebfdda6692bc9d7c220031f1b19ea3e4d847"
MTF_INTERVALS: tuple[tuple[str, str, int], ...] = (
    ("1m", "1m", 10),
    ("5m", "5m", 15),
    ("15m", "15m", 20),
    ("1h", "1h", 25),
    ("1D", "1d", 30),
)
MTF_SYNC_INTERVALS: tuple[str, ...] = ("1s", "5s", "15s", "30s", "1m", "5m", "15m", "1h", "1D")
MTF_SYNC_INTERVAL_POLARS: dict[str, str] = {
    "1s": "1s",
    "5s": "5s",
    "15s": "15s",
    "30s": "30s",
    "1m": "1m",
    "5m": "5m",
    "15m": "15m",
    "1h": "1h",
    "1D": "1d",
}
MTF_SYNC_INTERVAL_NS: dict[str, int] = {
    "1s": 1_000_000_000,
    "5s": 5_000_000_000,
    "15s": 15_000_000_000,
    "30s": 30_000_000_000,
    "1m": 60_000_000_000,
    "5m": 300_000_000_000,
    "15m": 900_000_000_000,
    "1h": 3_600_000_000_000,
    "1D": 86_400_000_000_000,
}
MTF_SYNC_SCHEMA: dict[str, pl.DataType] = {
    "symbol": pl.Utf8(),
    "timestamp_ns": pl.Int64(),
    "t_close_ns": pl.Int64(),
    "interval": pl.Utf8(),
    "open": pl.Float64(),
    "high": pl.Float64(),
    "low": pl.Float64(),
    "close": pl.Float64(),
    "volume": pl.Int64(),
    "vwap": pl.Float64(),
    "trade_count": pl.Int64(),
    "session": pl.Utf8(),
    "pit_split_adjusted": pl.Boolean(),
}
ALGO_TRADER_PLUS_LIMIT_RPM: int = 10_000
DEFAULT_EARLY_MOVER_WEIGHTS: dict[str, float] = {
    "move_weight": 2.0,
    "rvol_weight": 10.0,
    "trf_weight": 8.0,
    "trf_block_weight": 6.0,
    "vol_buildup_weight": 4.0,
    "lit_iso_weight": 5.0,
    "breakout_leader_bonus": 8.0,
}
_ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_OCC_SYM_RE = re.compile(r"^[A-Z0-9.-]{1,6}\d{6}([CP])\d{8}$")
_CORP_ACTION_PRIORITY: tuple[str, ...] = (
    "REVERSE_SPLIT",
    "FORWARD_SPLIT",
    "UNIT_SPLIT",
    "CASH_MERGER",
    "STOCK_MERGER",
    "STOCK_AND_CASH_MERGER",
    "SPIN_OFF",
    "REDEMPTION",
    "WORTHLESS_REMOVAL",
    "RIGHTS_DISTRIBUTION",
    "STOCK_DIVIDEND",
    "CASH_DIVIDEND",
    "NAME_CHANGE",
)
_TV_EXCHANGE_MAP: dict[str, str] = {
    "NASDAQ": "NASDAQ",
    "NYSE": "NYSE",
    "AMEX": "AMEX",
    "ARCA": "AMEX",
    "NYSEARCA": "AMEX",
    "BATS": "BATS",
    "IEX": "IEX",
    "IEXG": "IEX",
    "OTC": "OTC",
}
VALID_EQUITY_RE = re.compile(r"^[A-Z][A-Z0-9.-]{0,6}$")
_NMS_ALLOWED_EXCHANGES: frozenset[str] = frozenset(
    {"NASDAQ", "NYSE", "AMEX", "ARCA", "NYSEARCA", "BATS", "IEX"}
)
_NMS_PURE_TICKER_RE = re.compile(r"^[A-Z]{1,5}$")
_WARRANT_SUFFIXES: tuple[str, ...] = (".WS", ".RT", ".U", ".PR")

# Pre-parabolic First-Hint Unusual Volume Ignition thresholds (calibrated via Option A pre-wall).
FIRST_HINT_MIN_ABS_MOVE_PCT: float = 0.8
FIRST_HINT_MAX_ABS_MOVE_PCT: float = 8.0
FIRST_HINT_MIN_PRICE: float = 10.0
FIRST_HINT_MIN_DOLLAR_VOL: float = 5_000_000.0
FIRST_HINT_MAX_SPREAD_BPS: float = 35.0
FIRST_HINT_MIN_TOD_RVOL: float = 2.5
FIRST_HINT_MIN_VOL_BUILDUP_RATIO: float = 1.8
FIRST_HINT_MIN_VOL_BUILDUP_MOVE_PCT: float = 1.5
FIRST_HINT_MIN_HIDDEN_VOL_RATIO: float = 2.0
FIRST_HINT_MIN_HIDDEN_VOL_TOD_RVOL: float = 1.8
FIRST_HINT_MIN_DARKPOOL_TRF_RATIO: float = 0.45
FIRST_HINT_MIN_TRF_TOD_RVOL: float = 1.5


def _is_warrant_or_right_symbol(sym: str) -> bool:
    """Reject penny warrants/rights/units (e.g. GGROW, SVAQW, NMZ.RT, SLND.WS)."""
    s = sym.strip().upper()
    if not s:
        return True
    if any(s.endswith(suf) for suf in _WARRANT_SUFFIXES):
        return True
    if not _NMS_PURE_TICKER_RE.match(s):
        return True
    return len(s) == 5 and s[-1] in {"W", "R", "U"}


# Single source of truth for pre-wall (<= 2026-10-15) U-shape ToD RVOL constants & XNYS close
# minute lives in `tier0_sota.discovery` (ADR-0028, sim_tod_rvol_prewall_study.json).
TOD_RVOL_RTH_CDF_ONE_MINUS_B: float = disc.TOD_RVOL_RTH_CDF_ONE_MINUS_B
TOD_RVOL_RTH_CDF_B: float = disc.TOD_RVOL_RTH_CDF_B
TOD_RVOL_RTH_CDF_P: float = disc.TOD_RVOL_RTH_CDF_P
TOD_RVOL_RTH_SHARE_OF_FULLDAY: float = disc.TOD_RVOL_RTH_SHARE_OF_FULLDAY
TOD_RVOL_PM_SHARE_OF_FULLDAY: float = disc.TOD_RVOL_PM_SHARE_OF_FULLDAY
TOD_RVOL_EARLY_CLOSE_SCALE: float = disc.TOD_RVOL_EARLY_CLOSE_SCALE
_xnys_rth_close_hm = disc.xnys_rth_close_minute_et


def compute_rth_tod_cdf(elapsed_rth_mins: float, *, rth_session_mins: float = 390.0) -> float:
    """Pre-wall (<= 2026-10-15) monotone U-shape RTH cumulative volume CDF F_RTH(u) in (0, 1]."""
    sess_mins = max(1.0, float(rth_session_mins))
    u_min = 1.0 / sess_mins
    u = max(u_min, min(1.0, float(elapsed_rth_mins) / sess_mins))
    cdf = TOD_RVOL_RTH_CDF_ONE_MINUS_B * (u**TOD_RVOL_RTH_CDF_P) + TOD_RVOL_RTH_CDF_B * (u**6)
    return max(1e-6, min(1.0, cdf))


def compute_tod_expected_volume_fraction(
    now_utc: datetime,
    sess: str,
    *,
    include_premarket: bool = True,
) -> float:
    """Expected cumulative full-day volume fraction at `now_utc` using pre-wall U-shape ToD CDF."""
    ny = now_utc.astimezone(_NY_TZ)
    mins = ny.hour * 60 + ny.minute + ny.second / 60.0
    if sess == "RTH":
        rth_close_hm = _xnys_rth_close_hm(ny.date())
        rth_session_mins = max(60.0, float(rth_close_hm - 570))
        ec_scale = TOD_RVOL_EARLY_CLOSE_SCALE if rth_close_hm < 960 else 1.0
        f_rth = compute_rth_tod_cdf(mins - 570.0, rth_session_mins=rth_session_mins)
        pm_part = TOD_RVOL_PM_SHARE_OF_FULLDAY if include_premarket else 0.0
        base_frac = pm_part + TOD_RVOL_RTH_SHARE_OF_FULLDAY * f_rth
        return max(1e-4, min(1.0, ec_scale * base_frac))
    if sess == "PRE_MARKET":
        pm_progress = max(0.10, min(1.0, (mins - 240.0) / 330.0))
        return max(0.002, TOD_RVOL_PM_SHARE_OF_FULLDAY * pm_progress)
    if sess == "AFTER_HOURS":
        rth_close_hm = _xnys_rth_close_hm(ny.date())
        if rth_close_hm < 960:
            ah_frac = max(0.0, min(1.0, (mins - float(rth_close_hm)) / 240.0))
            return min(1.0, TOD_RVOL_EARLY_CLOSE_SCALE + 0.06 * ah_frac)
        return 1.0
    return 0.25


def compute_tod_rvol(
    cumulative_vol: float,
    baseline_daily_vol: float,
    now_utc: datetime,
    sess: str,
    *,
    include_premarket: bool = True,
) -> float:
    """Causal Time-of-Day normalized RVOL using the pre-wall U-shape volume CDF."""
    if cumulative_vol <= 0.0 or baseline_daily_vol <= 0.0 or sess == "CLOSED":
        return 0.0
    expected_frac = compute_tod_expected_volume_fraction(
        now_utc, sess, include_premarket=include_premarket
    )
    return (cumulative_vol / baseline_daily_vol) / expected_frac


def _estimate_session_elapsed_fraction(now_utc: datetime, sess: str) -> float:
    """Causal expected cumulative volume fraction of the active US session for ToD pace RVOL."""
    return compute_tod_expected_volume_fraction(now_utc, sess, include_premarket=True)


def _classify_mover_stage(daily_pct: float, tod_rvol: float) -> str:
    """Classify whole-market mover lifecycle stage (Early-Stage Ignition vs Expansion vs Climax)."""
    abs_chg = abs(daily_pct)
    if abs_chg >= 50.0:
        return "PARABOLIC_CLIMAX_SURGE"
    if abs_chg >= 25.0:
        return "ACTIVE_EXTREME_EXPANSION"
    if abs_chg >= 3.0 and tod_rvol >= 2.0:
        return "EARLY_STAGE_IGNITION"
    return "EARLY_STAGE_WATCH"


_UNVERIFIED = {
    "shortable": False,
    "easy_to_borrow": False,
    "borrow_source": None,
    "borrow_as_of_utc": None,
    "short_fee_bps": 30.0,
    "exchange": None,
    "has_options": False,
    "overnight_tradable": False,
}
_EMPTY_OPRA: dict[str, Any] = {
    "uoa_vol_oi_ratio": None,
    "uoa_call_put_ratio": None,
    "net_dealer_gex_usd": None,
    "iv_skew_25d": None,
    "uoa_active": False,
}
_EMPTY_CATALYST: dict[str, Any] = {
    "catalyst_news_24h_count": 0,
    "latest_catalyst_utc": None,
    "latest_catalyst_source": None,
    "corp_action_flag": None,
    "corp_action_ex_date": None,
}
_EMPTY_SEC_CATALYST: dict[str, Any] = {
    "sec_catalyst_score": 0.0,
    "sec_catalyst_summary": {
        "catalyst_score": 0.0,
        "recent_8k_count": 0,
        "recent_10q_10k_count": 0,
        "insider_form4_count": 0,
        "material_8k_count": 0,
        "accepted_filings_count": 0,
        "excluded_future_filings": 0,
        "latest_form": None,
        "latest_accepted_utc": None,
        "pit_safe": True,
        "source": "offline_empty_fail_closed",
    },
}


def _ga(obj: Any, key: str, default: Any = None) -> Any:
    return obj.get(key, default) if isinstance(obj, dict) else getattr(obj, key, default)


def _f(val: Any, default: float = 0.0) -> float:
    try:
        out = float(val)
        return out if math.isfinite(out) else default
    except (TypeError, ValueError, OverflowError):
        return default


def _bar_session(bar: Any) -> str:
    ts = _ga(bar, "timestamp")
    if ts is None:
        return "CLOSED"
    return eng.classify_us_equity_session_et(int(ts.timestamp() * 1_000_000_000))


def _is_rth_open_auction_bar(bar: Any) -> bool:
    """Return True when bar timestamp is the 09:30 ET RTH opening-auction minute."""
    ts = _ga(bar, "timestamp")
    if ts is None:
        return False
    ny = ts.astimezone(_NY_TZ)
    return ny.hour == 9 and ny.minute == 30


def _compute_same_session_rvol(
    bars: Sequence[Any], sess: str, *, early_fallback_rvol: float = 1.5
) -> float:
    """Compute RVOL strictly within the active 24/5 session (zero RTH/AH dilution)."""
    if sess == "CLOSED" or not bars:
        return 0.0
    sess_bars = [b for b in bars if _bar_session(b) == sess]
    if not sess_bars:
        return 0.0
    if len(sess_bars) >= 6:
        prior = sess_bars[:-5]
        recent = sess_bars[-5:]
        if sess == "RTH" and len(prior) >= 3:
            non_open_prior = [b for b in prior if not _is_rth_open_auction_bar(b)]
            if len(non_open_prior) >= 2:
                prior = non_open_prior
        base_v = sum(_f(_ga(b, "volume")) for b in prior) / len(prior)
        rec_v = sum(_f(_ga(b, "volume")) for b in recent) / len(recent)
        return (rec_v / base_v) if base_v > 0 else 0.0
    if len(sess_bars) >= 2:
        prior = sess_bars[:-1]
        base_v = sum(_f(_ga(b, "volume")) for b in prior) / len(prior)
        rec_v = _f(_ga(sess_bars[-1], "volume"))
        return (rec_v / base_v) if base_v > 0 else 0.0
    return early_fallback_rvol if _f(_ga(sess_bars[0], "volume")) > 0 else 0.0


def _session_day(now: datetime) -> date:
    local = now.astimezone(_NY_TZ)
    return local.date() + timedelta(days=int(local.hour >= 20))


def _daily_bar_date(bar: Any) -> date | None:
    raw = _ga(bar, "timestamp")
    try:
        stamp = _snapshot_time(raw)
        return stamp.astimezone(_NY_TZ).date() if stamp else _parse_iso_date_opt(raw)
    except OverflowError:  # The zero time of year 1 has no New York date.
        return None


@dataclass(frozen=True, slots=True)
class _SessionBase:
    day: date
    prior: date
    splits: Mapping[str, Mapping[str, Any]]
    # SIP snapshots that arrived so far. None while the session's own feed is SIP.
    sip: Mapping[str, Any] | None = None
    # SIP 20-day volumes that arrived so far, 0 where SIP has none. Unused in SIP hours.
    adv20: dict[str, float] = field(default_factory=dict)
    # The names asked for one, and whether the sweep counts them as covered.
    adv20_asked: dict[str, bool] = field(default_factory=dict)

    @classmethod
    def at(
        cls,
        now: datetime,
        splits: Mapping[str, Mapping[str, Any]],
        sip: Mapping[str, Any] | None = None,
    ) -> _SessionBase:
        day = _session_day(now)
        # Do not guess a weekday on calendar failure. Holidays are precisely the
        # cases in which that guess would admit the wrong close.
        prior = disc.get_xnys_calendar().date_to_session(
            (day - timedelta(days=1)).isoformat(), direction="previous"
        )
        return cls(day, date(prior.year, prior.month, prior.day), splits, sip)

    @property
    def evidence(self) -> dict[str, str]:
        """Date and feed of a resolved close. `resolve` reads SIP bars in every session."""
        return {"prior_close_date": self.prior.isoformat(), "prior_close_feed": DataFeed.SIP.value}

    def factor(self, symbol: str) -> float:
        split = self.splits.get(symbol, {})
        ex = _parse_iso_date_opt(split.get("ex_date"))
        return _f(split.get("factor")) if ex and self.prior < ex <= self.day else 1.0

    def resolve(self, symbol: str, snapshot: Any) -> tuple[Any, float, float] | None:
        """Return the dated regular bar, adjusted close and applied split factor."""
        if self.sip is not None:
            # An overnight feed's daily bar holds its own trades, never the regular close.
            snapshot = self.sip.get(symbol)
        matches = [
            bar
            for bar in (_ga(snapshot, "daily_bar"), _ga(snapshot, "previous_daily_bar"))
            if _daily_bar_date(bar) == self.prior
        ]
        if not matches:
            return None
        close = _f(_ga(matches[0], "close"))
        if close <= 0 or any(_f(_ga(b, "close")) != close for b in matches):
            return None
        factor = self.factor(symbol)
        if factor <= 0 or not math.isfinite(close * factor) or close * factor <= 0:
            return None
        return matches[0], close * factor, factor


_SESSION_FIELDS = (
    "prior_close_date",
    "prior_close_feed",
    "session_volume",
    "volume_source",
    "volume_feeds",
    "last_session_dollar_vol",
)


def _unknown_move(
    symbol: str,
    reason: str,
    now: datetime,
    feed: DataFeed,
    snapshot: Any = None,
    bars: Sequence[Any] = (),
) -> dict[str, Any]:
    """Keep only independently dated observations, never a synthetic side."""
    trade = _ga(snapshot, "latest_trade")
    stamp = _snapshot_time(_ga(trade, "timestamp"))
    day = _session_day(now)
    px = _f(_ga(trade, "price"))
    row: dict[str, Any] = {
        "symbol": symbol,
        "reason": reason,
        "prior_close_date": None,
        "prior_close_feed": None,
        "last_price": None,
        "minute_bar": None,
        "feed": feed.value,
        "volume_source": "unknown",
        "volume_feeds": [feed.value],
        "session_volume": None,
    }
    if stamp and _session_day(stamp) == day and stamp <= now and px > 0:
        row.update(last_price=px, price_observed_at_utc=stamp.isoformat())
    bar = bars[-1] if bars else _ga(snapshot, "minute_bar")
    opened = _snapshot_time(_ga(bar, "timestamp"))
    if opened and _session_day(opened) == day and opened + timedelta(minutes=1) <= now:
        values = {
            k: _safe_finite(_ga(bar, k)) for k in ("open", "high", "low", "close", "volume", "vwap")
        }
        row["minute_bar"] = {"timestamp": opened.isoformat(), **values}
        if row.get("last_price") is None and _f(values["close"]) > 0:
            row.update(last_price=values["close"], price_observed_at_utc=opened.isoformat())
    return row


def _compute_volume_buildup(bars: Sequence[Any], sess: str) -> tuple[float, int]:
    """Compute causal multi-bar same-session volume buildup ratio & consecutive tail ramp."""
    if sess == "CLOSED" or not bars:
        return 0.0, 0
    vols = [_f(_ga(b, "volume"), 0.0) for b in bars if _bar_session(b) == sess]
    if not vols:
        return 0.0, 0
    ramp = 0
    for i in range(len(vols) - 1, 0, -1):
        if vols[i] > vols[i - 1] and vols[i] > 0.0:
            ramp += 1
        else:
            break
    if len(vols) >= 4:
        recent = vols[-3:]
        prior = vols[max(0, len(vols) - 15) : len(vols) - 3]
        base = sum(prior) / len(prior)
        ratio = (sum(recent) / len(recent)) / base if base > 0.0 else 0.0
    elif len(vols) >= 2:
        base = sum(vols[:-1]) / (len(vols) - 1)
        ratio = vols[-1] / base if base > 0.0 else 0.0
    else:
        ratio = 0.0
    return round(ratio, 3), ramp


def _compute_hidden_volume_ratio(rvol: float, bars: Sequence[Any], atr_val: float | None) -> float:
    """Causal absorption proxy: RVOL divided by normalized bar-range / ATR."""
    if atr_val is None or not bars or rvol <= 0.0:
        return 0.0
    last = bars[-1]
    last_range = max(0.0, _f(_ga(last, "high")) - _f(_ga(last, "low")))
    return round(rvol / max(0.25, last_range / max(atr_val, 1e-6)), 3)


def _nautilus_session_vwap(
    bars: Sequence[Any],
    *,
    fallback_close_hl: bool = False,
) -> float | None:
    """Compute session VWAP via upstream NautilusTrader v2 `VolumeWeightedAveragePrice`."""
    indicator = VolumeWeightedAveragePrice()
    for bar in bars:
        bv = _f(_ga(bar, "volume"), 0.0)
        if bv <= 0.0:
            continue
        hi = _f(_ga(bar, "high"), 0.0)
        lo = _f(_ga(bar, "low"), 0.0)
        cl = _f(_ga(bar, "close"), 0.0)
        if fallback_close_hl:
            if cl <= 0.0:
                continue
            tp = ((hi if hi > 0.0 else cl) + (lo if lo > 0.0 else cl) + cl) / 3.0
        else:
            tp = (hi + lo + cl) / 3.0
        indicator.update_raw(tp, bv)
    if not indicator.initialized:
        return None
    vwap = float(indicator.value)
    return vwap if vwap > 0.0 else None


def _valid_natr_bar(bar: Any) -> bool:
    """Independent of the legacy indicator, which still receives the original window."""
    op, hi, lo, close = (
        _safe_finite(_ga(bar, key)) or 0.0 for key in ("open", "high", "low", "close")
    )
    volume = _safe_finite(_ga(bar, "volume"))
    return 0 < lo <= op <= hi and lo <= close <= hi and volume is not None and volume >= 0


def _natr_observation(
    bars: Sequence[Any],
    value: float | None,
    *,
    dropped: bool = False,
    fallback: Sequence[Any] | None = None,
    evaluated: bool = True,
) -> dict[str, Any]:
    """Count gaps, not elapsed minutes, between consecutive valid observations."""
    valid = gaps = 0
    previous = None
    for bar in bars:
        if _valid_natr_bar(bar):
            valid += 1
            stamp = _snapshot_time(_ga(bar, "timestamp"))
            if previous and stamp and stamp - previous > timedelta(minutes=1):
                gaps += 1
            previous = stamp
    invalid = len(bars) - valid
    status, cause = "none", None
    if not evaluated:
        cause = "not_evaluated"
    elif not bars:
        cause = "no_bars"
    elif dropped:
        cause = "snapshot_replaced_bars"
    elif invalid and (value is None or fallback is None or not all(map(_valid_natr_bar, fallback))):
        cause = "invalid_bars"
        if value is not None:
            status = "invalid_bars"
    elif len(fallback if fallback is not None else bars) < 14:
        cause = "fewer_than_14" if len(bars) < 14 else "invalid_bars"
        if value is not None:
            status = "short"
    elif value is None:
        cause = "no_positive_range"
    else:
        status = "measured"
    return dict(
        natr_status=status,
        natr_valid_bars=valid,
        natr_invalid_bars=invalid,
        natr_gaps=gaps,
        natr_cause=cause,
    )


def _row_natr(
    row: Mapping[str, Any], observations: Mapping[str, Mapping[str, Any]]
) -> Mapping[str, Any]:
    observation = observations.get(row["symbol"])
    if observation is None:
        return _natr_observation((), None, evaluated=False)
    if "natr_pct" not in row and observation["natr_cause"] != "not_evaluated":
        # Discovery and ranking rows can share a symbol without carrying its value.
        return dict(observation, natr_status="none", natr_cause="not_on_row")
    return observation


def _nautilus_short_history_atr(
    bars: Sequence[Any], *, included: list[Any] | None = None
) -> float | None:
    """Compute short-history simple ATR via upstream NautilusTrader v2 `AverageTrueRange`."""
    valid_ohlc: list[tuple[float, float, float]] = []
    prev_c: float | None = None
    for bar in bars:
        hi = _f(_ga(bar, "high"), 0.0)
        lo = _f(_ga(bar, "low"), 0.0)
        cl = _f(_ga(bar, "close"), 0.0)
        if hi > 0.0 and lo > 0.0 and hi >= lo:
            eff_cl = cl if cl > 0.0 else (prev_c if prev_c is not None else lo)
            valid_ohlc.append((hi, lo, eff_cl))
            if included is not None:
                included.append(bar)
            if cl > 0.0:
                prev_c = cl
    if len(valid_ohlc) < 2:
        return None
    short_atr = AverageTrueRange(
        len(valid_ohlc),
        MovingAverageType.Simple,
        use_previous=True,
    )
    for hi, lo, cl in valid_ohlc:
        short_atr.update_raw(hi, lo, cl)
    if short_atr.initialized and short_atr.value > 0.0:
        return float(short_atr.value)
    return None


def _causal_prior_vwap(sess_bars: Sequence[Any]) -> float | None:
    """Compute causal session VWAP strictly over `sess_bars[:-1]` (zero look-ahead)."""
    if len(sess_bars) < 2:
        return None
    return _nautilus_session_vwap(sess_bars[:-1])


def _detect_causal_peak_confirmed(
    bars: Sequence[Any], sess: str, natr: Decimal | None, rvol: float
) -> bool:
    """Causal reversal peak: red breakdown < prior_low after >= 2*NATR extension above VWAP."""
    if sess == "CLOSED" or natr is None or float(natr) <= 0.0 or rvol < 2.0:
        return False
    sess_bars = [b for b in bars if _bar_session(b) == sess]
    vwap = _causal_prior_vwap(sess_bars)
    if vwap is None:
        return False
    prior, last = sess_bars[-2], sess_bars[-1]
    prior_ext_px = max(_f(_ga(prior, "high")), _f(_ga(prior, "close")))
    extended = (prior_ext_px - vwap) / vwap >= 2.0 * float(natr)
    last_open, last_close = _f(_ga(last, "open")), _f(_ga(last, "close"))
    prior_low = _f(_ga(prior, "low"))
    return bool(extended and last_close < last_open and last_close < prior_low)


def _detect_causal_oversold_climax_confirmed(
    bars: Sequence[Any], sess: str, natr: Decimal | None, rvol: float
) -> tuple[bool, float]:
    """Causal oversold climax long reversal: >= 2*NATR below VWAP + green/hammer reclaim."""
    if sess == "CLOSED" or natr is None or float(natr) <= 0.0 or rvol < 1.5:
        return False, 0.0
    sess_bars = [b for b in bars if _bar_session(b) == sess]
    vwap = _causal_prior_vwap(sess_bars)
    if vwap is None:
        return False, 0.0
    prior, last = sess_bars[-2], sess_bars[-1]
    prior_ext_low = (
        min(v for v in (_f(_ga(prior, "low"), 0.0), _f(_ga(prior, "close"), 0.0)) if v > 0.0)
        if (_f(_ga(prior, "low"), 0.0) > 0.0 or _f(_ga(prior, "close"), 0.0) > 0.0)
        else 0.0
    )
    if prior_ext_low <= 0.0:
        return False, 0.0
    extended_down = (vwap - prior_ext_low) / vwap >= 2.0 * float(natr)
    last_open = _f(_ga(last, "open"))
    last_high = _f(_ga(last, "high"))
    last_low = _f(_ga(last, "low"))
    last_close = _f(_ga(last, "close"))
    bar_range = max(0.0, last_high - last_low)
    lower_wick = max(0.0, min(last_open, last_close) - last_low) if bar_range > 0.0 else 0.0
    lower_wick_ratio = round(lower_wick / bar_range, 3) if bar_range > 0.0 else 0.0
    prior_high = _f(_ga(prior, "high"))
    prior_low = _f(_ga(prior, "low"))
    green_reclaim = last_close > last_open and prior_high > 0.0 and last_close > prior_high
    hammer_reclaim = (
        lower_wick_ratio >= 0.55
        and last_close >= last_open
        and prior_low > 0.0
        and last_close > prior_low
    )
    return bool(extended_down and (green_reclaim or hammer_reclaim)), lower_wick_ratio


def resolve_alpaca_env_creds(account: str = "ALPACA_PA1") -> tuple[str, str]:
    """Read Alpaca Paper credentials strictly from process env (never opens .env*)."""
    idx = account.removeprefix("ALPACA_PA")
    k_names = [f"ALPACA_PA{idx}_API_KEY"] + (["APCA_API_KEY_ID"] if idx == "1" else [])
    s_names = [f"ALPACA_PA{idx}_SECRET", f"ALPACA_PA{idx}_SECRET_KEY"] + (
        ["APCA_API_SECRET_KEY"] if idx == "1" else []
    )
    key = next((v for k in k_names if (v := os.environ.get(k, "").strip())), "")
    sec = next((v for s in s_names if (v := os.environ.get(s, "").strip())), "")
    if key.startswith("AK"):
        raise PermissionError(f"Refused potential Live AK key for {account}; Paper keys only.")
    return key, sec


def resolve_session_market_feed(session: str, ts_utc_ns: int) -> DataFeed:
    """Resolve Alpaca market data feed (21:00 ET SIP 23x5 handoff on >= 2026-12-06)."""
    sess = str(session or "").strip().upper()
    if sess != "OVERNIGHT":
        return DataFeed.SIP
    dt_et = datetime.fromtimestamp(ts_utc_ns / 1_000_000_000, tz=UTC).astimezone(_NY_TZ)
    if dt_et.date() < eng.SIP_23X5_CUTOVER_DATE:
        return DataFeed.BOATS
    if eng.is_sip_dark_boats_overnight_window_et(ts_utc_ns):
        return DataFeed.BOATS
    return DataFeed.SIP


FEED_BOUNDARY_FIRST_MINUTE_NO_BARS = "FEED_BOUNDARY_FIRST_MINUTE_NO_BARS"
ObserverRequestException = RequestException
_optional_volume = ContextVar("optional_volume", default=False)
# Calls a background page leaves to the required requests of the same scan.
_BACKGROUND_RESERVE = 150


class ObserverCycle:
    """One activation's wall-clock evidence and monotonic I/O cutoff, shared by its workers."""

    def __init__(self, activated: datetime, start: float, previous: Sequence[Any]) -> None:
        stamps = [stamp for raw in previous if (stamp := _parse_utc_iso_opt(raw))]
        age = max(0.0, (activated - min(stamps)).total_seconds()) if stamps else 45.0
        self.previous_age = age
        # The Mac single-fallback control used 28s for ranking. Reserve 32s for ranking
        # and writes where feasible, while flooring I/O at 15s so late-window cycles
        # (60s <= age < 90s) and recovery scans never starve sweep after account_refresh.
        remaining = 90.0 - age
        io_budget = min(32.0, max(15.0, remaining / 3, remaining - 32.0))
        self.io_deadline = start + io_budget
        self.deadline = self.io_deadline
        self.activated = activated
        self.timings: dict[str, float] = {}
        self.status: dict[str, str] = {}
        self.visible: dict[str, str] = {}
        self.failure: RequestException | None = None
        self.request_timeout_cap: float | None = None

    def remaining(self) -> float:
        if self.failure is not None:
            raise self.failure
        remaining = self.deadline - time.monotonic()
        if remaining <= 0:
            raise Timeout("Observer stage deadline expired")
        return remaining

    def call[T](self, name: str, seconds: float, fn: Callable[[], T]) -> T:
        started = time.monotonic()
        self.deadline = min(self.io_deadline, started + seconds)
        self.failure = None
        try:
            self.remaining()
            result = fn()
            self.remaining()
            self.status[name] = "ok"
            return result
        except Exception as exc:
            self.status[name] = "timeout" if isinstance(exc, Timeout) else "unavailable"
            raise
        finally:
            self.timings[name] = time.monotonic() - started
            self.deadline = self.io_deadline
            self.failure = None
            logging.getLogger(__name__).info(
                "observer stage=%s status=%s elapsed_s=%.4f",
                name,
                self.status[name],
                self.timings[name],
            )

    def evidence(self) -> dict[str, Any]:
        return {
            "activation_utc": self.activated.isoformat(),
            "previous_source_age_s": self.previous_age,
            "stage_timings_s": self.timings,
            "stage_status": self.status,
            "timeout_count": list(self.status.values()).count("timeout"),
            "degraded_count": sum(value != "ok" for value in self.status.values()),
            "replacement_visible_utc": self.visible,
        }

    def mount(self, client: Any) -> None:
        adapter = ObserverDeadlineHTTPAdapter(self)
        for prefix in ("https://", "http://"):
            client._session.mount(prefix, adapter)
        # Run after the quota hook, before alpaca-py can enter its fixed retry sleep.
        client._session.hooks["response"].append(self._check_response)

    def _record_request_failure(self, exc: RequestException) -> None:
        # Optional volume can finish during an unrelated required stage.
        if not _optional_volume.get():
            self.failure = exc

    def _check_response(self, response: Response, **_ignored: Any) -> None:
        if response.status_code == 404 and _is_alpaca_order_lookup_url(
            str(getattr(response, "url", "") or "")
        ):
            # Exempt benign purged-order 404s on single-order Alpaca Trading lookups so
            # alpaca-py converts them into APIError(404) without poisoning ObserverCycle.failure;
            # non-order 404s and non-404 errors remain fail-closed.
            return
        try:
            response.raise_for_status()
        except RequestException as exc:
            response.close()
            self._record_request_failure(exc)
            raise


class ObserverDeadlineHTTPAdapter(HTTPAdapter):
    def __init__(self, cycle: ObserverCycle) -> None:
        super().__init__(max_retries=0)
        self.cycle = cycle

    def send(
        self,
        request: Any,
        stream: bool = False,
        timeout: Any = None,
        verify: Any = True,
        cert: Any = None,
        proxies: Any = None,
    ) -> Response:
        if request.method != "GET":
            raise PermissionError("Observer transport accepts only read-only GET requests")
        remaining = self.cycle.remaining()
        req_cap = getattr(self.cycle, "request_timeout_cap", None)
        eff_remaining = (
            min(remaining, float(req_cap))
            if isinstance(req_cap, (int, float)) and not isinstance(req_cap, bool) and req_cap > 0
            else remaining
        )
        # Allocate both phases from one absolute budget. Explicit shorter caller
        # timeouts must also survive the mount. Cap connect at 25% of the budget so
        # keep-alive pooled API reads retain >= 75% of tight per-lane slices.
        connect, read = timeout if isinstance(timeout, tuple) else (timeout, timeout)
        connect = min(2.0, eff_remaining / 4, connect if connect is not None else eff_remaining)
        read = min(5.0, eff_remaining - connect, read if read is not None else eff_remaining)
        try:
            response = super().send(request, stream, (connect, read), verify, cert, proxies)
            if not stream:
                _ = response.content
            self.cycle.remaining()
            return response
        except RequestException as exc:
            # Requests wraps a body socket timeout in ConnectionError after headers.
            cause: BaseException | None = exc
            while cause is not None:
                if isinstance(cause, TimeoutError):
                    msg = (
                        "Observer stage deadline expired"
                        if time.monotonic() >= self.cycle.deadline
                        else "Observer response body timed out"
                    )
                    failure = Timeout(msg)
                    self.cycle._record_request_failure(failure)
                    raise failure from exc
                cause = cause.__cause__ or cause.__context__
            self.cycle._record_request_failure(exc)
            raise


def _is_alpaca_trading_url(url: Any) -> bool:
    """Return True when ``url`` targets an Alpaca Trading/Broker host rather than Market Data."""
    if not isinstance(url, str) or not url.strip():
        return False
    host = (urlparse(url.strip()).hostname or "").strip().lower()
    if not host:
        return False
    return host.endswith(".alpaca.markets") and not host.startswith("data.")


def _is_alpaca_order_lookup_url(url: str) -> bool:
    """Return True only for single-order Alpaca Trading lookup endpoints."""
    if not _is_alpaca_trading_url(url):
        return False
    path = (urlparse(url.strip()).path or "").rstrip("/")
    if path == "/v2/orders:by_client_order_id":
        return True
    if path.startswith("/v2/orders/"):
        segment = path[len("/v2/orders/") :]
        return len(segment) > 0 and "/" not in segment
    return False


def _is_alpaca_trading_client(client: Any) -> bool:
    """Return True when ``client`` is an Alpaca TradingClient (200 rpm trading family)."""
    if client is None:
        return False
    if isinstance(client, at.TradingClient):
        return True
    base_url = getattr(client, "_base_url", None) or getattr(client, "base_url", None)
    return _is_alpaca_trading_url(str(base_url) if base_url is not None else None)


class AlgoTraderPlusBudgeter:
    """Dedicated 10,000 rpm Market Data REST budgeter decoupled from ProtectiveExitRateBudget."""

    def __init__(
        self,
        limit_rpm: int = ALGO_TRADER_PLUS_LIMIT_RPM,
        *,
        safety_floor: int = 25,
        max_wait_cycles: int = 64,
        mono_fn: Callable[[], float] | None = None,
        wall_fn: Callable[[], float] | None = None,
        wait_fn: Callable[[float], Any] | None = None,
    ) -> None:
        self.observer: ObserverCycle | None = None
        self._limit_rpm = max(1, int(limit_rpm))
        self._remaining = self._limit_rpm
        self._reset_epoch_s = 0.0
        self._rate_limited_until_s = 0.0
        self._optional_limited_until_s = 0.0
        self._safety_floor = max(0, int(safety_floor))
        self._max_wait_cycles = max(1, int(max_wait_cycles))
        self._lock = threading.Lock()
        self._wait_event = threading.Event()
        self._window: deque[tuple[float, int]] = deque()
        self._mono_fn = mono_fn or time.monotonic
        self._wall_fn = wall_fn or time.time
        self._wait_fn = wait_fn or self._wait_event.wait
        self._attached_clients: weakref.WeakSet[Any] = weakref.WeakSet()
        self.headers_seen: int = 0
        self.throttle_waits: int = 0
        self.throttle_wait_secs: float = 0.0
        self.rate_limit_429_count: int = 0

    @property
    def limit_rpm(self) -> int:
        with self._lock:
            return self._limit_rpm

    @property
    def remaining(self) -> int:
        with self._lock:
            return self._remaining

    @property
    def reset_epoch_s(self) -> float:
        with self._lock:
            return self._reset_epoch_s

    def _prune_window(self, now_mono: float) -> int:
        while self._window and (now_mono - self._window[0][0]) >= 60.0:
            self._window.popleft()
        return sum(cost for _, cost in self._window)

    def update_from_headers(
        self,
        headers: Mapping[str, Any] | None,
        *,
        status_code: int | None = None,
        now_wall_s: float | None = None,
        url: str | None = None,
        optional: bool = False,
    ) -> None:
        """Update quota & 429 reset epoch from Alpaca Market Data X-RateLimit-* response headers.

        Strictly ignores responses from Alpaca trading hosts (paper/live trading APIs at 200 rpm)
        so a trading rate-limit header never overwrites the 10,000 rpm market-data budgeter.
        """
        if _is_alpaca_trading_url(url):
            return
        wall_now = self._wall_fn() if now_wall_s is None else float(now_wall_s)
        hdr_lower = (
            {str(k).strip().lower(): v for k, v in headers.items()}
            if isinstance(headers, Mapping)
            else {}
        )
        raw_lim = hdr_lower.get("x-ratelimit-limit")
        raw_rem = hdr_lower.get("x-ratelimit-remaining")
        raw_rst = hdr_lower.get("x-ratelimit-reset")
        raw_retry = hdr_lower.get("retry-after")
        if optional and status_code == 429:
            # Pause optional requests only. A required one gets its own answer.
            until_s = max(wall_now + max(0.05, _f(raw_retry, 1.0)), _f(raw_rst))
            with self._lock:
                self.rate_limit_429_count += 1
                self._optional_limited_until_s = max(self._optional_limited_until_s, until_s)
            return

        with self._lock:
            if raw_lim is not None:
                try:
                    lim_val = int(float(str(raw_lim).strip()))
                except (ValueError, TypeError):
                    lim_val = 0
                if lim_val > 0:
                    self._limit_rpm = lim_val
                    self.headers_seen += 1
            if raw_rem is not None:
                try:
                    rem_val = int(float(str(raw_rem).strip()))
                except (ValueError, TypeError):
                    rem_val = -1
                if rem_val >= 0:
                    self._remaining = rem_val
                    self.headers_seen += 1
            if raw_rst is not None:
                try:
                    rst_val = float(str(raw_rst).strip())
                except (ValueError, TypeError):
                    rst_val = 0.0
                if rst_val > 0.0:
                    self._reset_epoch_s = rst_val
                    self.headers_seen += 1
            if status_code == 429:
                self.rate_limit_429_count += 1
                self._remaining = 0
                retry_delay = 1.0
                if raw_retry is not None:
                    try:
                        retry_delay = max(0.05, float(str(raw_retry).strip()))
                    except (ValueError, TypeError):
                        retry_delay = 1.0
                until_s = max(wall_now + retry_delay, self._reset_epoch_s)
                self._rate_limited_until_s = max(self._rate_limited_until_s, until_s)

    def attach_to_client(self, client: Any) -> Any:
        """Attach an Alpaca response hook via `_session.hooks['response']` on data clients."""
        if client is None or _is_alpaca_trading_client(client):
            return client
        session: Any = getattr(client, "_session", None)
        if session is None:
            return client
        hooks = getattr(session, "hooks", None)
        if not isinstance(hooks, Mapping):
            return client
        resp_hooks = hooks.get("response")
        if not isinstance(resp_hooks, list):
            return client
        with self._lock:
            try:
                if client in self._attached_clients:
                    return client
                self._attached_clients.add(client)
            except TypeError:
                attached_map = getattr(session, "_tier0_budgeters", None)
                if not isinstance(attached_map, weakref.WeakSet):
                    attached_map = weakref.WeakSet()
                    with contextlib.suppress(AttributeError, TypeError):
                        session._tier0_budgeters = attached_map
                if self in attached_map:
                    return client
                attached_map.add(self)
        with contextlib.suppress(AttributeError, TypeError):
            session._tier0_budgeter_attached = True

        def _on_response(response: Any, *_args: Any, **_kwargs: Any) -> None:
            headers = getattr(response, "headers", None)
            status_code = getattr(response, "status_code", None)
            req = getattr(response, "request", None)
            resp_url = getattr(response, "url", None) or getattr(req, "url", None)
            self.update_from_headers(
                headers if isinstance(headers, Mapping) else None,
                status_code=int(status_code) if isinstance(status_code, int) else None,
                url=str(resp_url) if resp_url is not None else None,
                optional=_optional_volume.get(),
            )

        resp_hooks.append(_on_response)
        return client

    def acquire(
        self, cost: int = 1, *, stop_event: threading.Event | None = None, optional: int = False
    ) -> float:
        """Reserve market data REST capacity, waiting cleanly if quota/429 backoff is active.

        An optional request never waits. A number is the count of calls it must leave over.
        """
        eff_cost = max(1, int(cost))
        total_waited = 0.0
        for _ in range(self._max_wait_cycles):
            if self.observer:
                self.observer.remaining()
            wait_secs = 0.0
            with self._lock:
                now_mono = self._mono_fn()
                now_wall = self._wall_fn()
                used = self._prune_window(now_mono)
                eff_floor = min(self._safety_floor, max(0, self._limit_rpm // 10))
                if optional and (
                    now_wall < max(self._rate_limited_until_s, self._optional_limited_until_s)
                    or min(self._remaining, self._limit_rpm - used)
                    < eff_cost + max(self._safety_floor, optional)
                ):
                    raise Timeout("No spare market data quota for optional bars")
                if now_wall < self._rate_limited_until_s:
                    wait_secs = min(65.0, max(0.005, self._rate_limited_until_s - now_wall))
                elif (
                    self.headers_seen > 0
                    and self._remaining <= eff_floor
                    and self._reset_epoch_s > now_wall
                ):
                    wait_secs = min(65.0, max(0.005, self._reset_epoch_s - now_wall))
                elif (used + eff_cost) > self._limit_rpm and self._window:
                    oldest_mono = self._window[0][0]
                    wait_secs = min(65.0, max(0.005, 60.0 - (now_mono - oldest_mono) + 0.001))
                else:
                    self._window.append((now_mono, eff_cost))
                    if self._remaining > 0:
                        self._remaining = max(0, self._remaining - eff_cost)
                    return total_waited
                if self.observer and wait_secs >= self.observer.remaining():
                    self.observer.failure = Timeout("Quota reset exceeds observer deadline")
                    raise self.observer.failure
                self.throttle_waits += 1
                self.throttle_wait_secs += wait_secs
            if stop_event is not None and stop_event.is_set():
                return total_waited
            self._wait_fn(wait_secs)
            total_waited += wait_secs
        return total_waited

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            used = self._prune_window(self._mono_fn())
            return {
                "limit_rpm": self._limit_rpm,
                "remaining": self._remaining,
                "reset_epoch_s": self._reset_epoch_s,
                "window_used": used,
                "headers_seen": self.headers_seen,
                "throttle_waits": self.throttle_waits,
                "throttle_wait_secs": round(self.throttle_wait_secs, 4),
                "rate_limit_429_count": self.rate_limit_429_count,
                "decoupled_from_trading_budget": True,
            }


_DEFAULT_MARKET_DATA_BUDGETER = AlgoTraderPlusBudgeter()


def _coerce_bar_obj(sym: str, item: Any) -> Any:
    if not isinstance(item, Mapping):
        if not _ga(item, "symbol"):
            with contextlib.suppress(AttributeError):
                item.symbol = sym
        return item
    if "t" in item and "o" in item and "c" in item:
        return Bar(sym, dict(item))
    payload = dict(item)
    payload.setdefault("symbol", sym)
    return Bar(sym, payload) if "t" in payload else _SimpleNamespaceObj(payload)


def _coerce_trade_obj(sym: str, item: Any) -> Any:
    if not isinstance(item, Mapping):
        if not _ga(item, "symbol"):
            with contextlib.suppress(AttributeError):
                item.symbol = sym
        return item
    if "t" in item and "p" in item:
        return Trade(sym, dict(item))
    payload = dict(item)
    payload.setdefault("symbol", sym)
    return Trade(sym, payload) if "t" in payload else _SimpleNamespaceObj(payload)


class _SimpleNamespaceObj:
    """Lightweight attribute accessor for pre-mapped test double dict rows."""

    def __init__(self, payload: Mapping[str, Any]) -> None:
        for k, v in payload.items():
            setattr(self, str(k), v)


HISTORICAL_CLOSED_1M_FINALITY_SOURCE: Final[str] = "alpaca_historical_bars_closed"


def attest_closed_historical_1m_bars(
    bars_map: Mapping[str, Sequence[Any]],
    *,
    now_utc: datetime,
    feed: DataFeed | str | None,
) -> dict[str, list[Any]]:
    """Attach explicit producer finality to CLOSED REST 1m bars (Item 785 Wave 2A).

    A bar is attested only when `bar_close_utc = bar_open_utc + 60s <= floor_min(now_utc)`;
    forming bars (`bar_close_utc > now`) and bars without a tz-aware timestamp pass through
    untouched and are never attested. Attested bars keep every original attribute (attribute
    access is preserved for downstream consumers) plus `symbol`, `feed`, `bar_open_utc`,
    `bar_close_utc`, `is_updated=False`, `is_trade_synthesized=False`, `revision_count=0` and
    `finality_source="alpaca_historical_bars_closed"`.
    """
    floor_now = now_utc.astimezone(UTC).replace(second=0, microsecond=0)
    feed_val = (
        str(getattr(feed, "value", feed)).strip().lower()
        if feed is not None and str(getattr(feed, "value", feed)).strip()
        else None
    )
    out: dict[str, list[Any]] = {}
    for raw_sym, seq in bars_map.items():
        sym = str(raw_sym or "").strip().upper()
        attested: list[Any] = []
        for b in seq or ():
            ts = _ga(b, "timestamp")
            if not isinstance(ts, datetime) or ts.tzinfo is None:
                attested.append(b)
                continue
            open_dt = ts.astimezone(UTC)
            close_dt = open_dt + timedelta(seconds=60)
            if close_dt > floor_now or open_dt.second != 0 or open_dt.microsecond != 0:
                attested.append(b)
                continue
            payload: dict[str, Any] = {
                "timestamp": ts,
                "open": _ga(b, "open"),
                "high": _ga(b, "high"),
                "low": _ga(b, "low"),
                "close": _ga(b, "close"),
                "volume": _ga(b, "volume"),
                "vwap": _ga(b, "vwap"),
                "trade_count": _ga(b, "trade_count"),
            }
            if isinstance(b, Mapping):
                payload = dict(b) | payload
            else:
                with contextlib.suppress(TypeError):
                    payload = {
                        k: v for k, v in vars(b).items() if not str(k).startswith("_")
                    } | payload
            payload |= {
                "symbol": sym or str(_ga(b, "symbol") or "").strip().upper(),
                "feed": feed_val,
                "bar_open_utc": open_dt.isoformat(),
                "bar_close_utc": close_dt.isoformat(),
                "is_updated": False,
                "is_trade_synthesized": False,
                "revision_count": 0,
                "finality_source": HISTORICAL_CLOSED_1M_FINALITY_SOURCE,
            }
            attested.append(_SimpleNamespaceObj(payload))
        out[sym or str(raw_sym)] = attested
    return out


def select_mode2_leader_mtf50_union(
    snap_meta: Mapping[str, Mapping[str, Any]],
    *,
    top_n: int = 50,
    min_dollar_vol: float = 5_000_000.0,
    max_spread_bps: float = 100.0,
    max_leaders: int = 50,
) -> list[str]:
    """Mode 2 `lossless_high_liq_mid_large_caps` leaders unioned with the MTF-50 set.

    Leaders are `is_large_cap_liquid` or `FLAGSHIP_LIQUID_SYMBOLS` names (all flagships plus
    the top `max_leaders` large-cap leaders by `dollar_vol`); MTF-50 is the top `top_n` by
    `dollar_vol` among names with `dollar_vol >= min_dollar_vol` and
    `spread_bps <= max_spread_bps` (missing spread is not eligible for MTF-50 only). Decoupled
    from OPRA/SEC budgets. Deterministic sort order.
    """
    leaders_ranked: list[tuple[float, str]] = []
    mtf_eligible: list[tuple[float, str]] = []
    for raw_sym, meta in snap_meta.items():
        if not isinstance(meta, Mapping):
            continue
        sym = str(raw_sym or "").strip().upper()
        if not sym:
            continue
        dvol = _f(meta.get("dollar_vol"), _f(meta.get("last_session_dollar_vol")))
        if bool(meta.get("is_large_cap_liquid")) or sym in FLAGSHIP_LIQUID_SYMBOLS:
            leaders_ranked.append((dvol, sym))
        spread = _safe_finite(meta.get("spread_bps"))
        if dvol >= min_dollar_vol and spread is not None and spread <= max_spread_bps:
            mtf_eligible.append((dvol, sym))
    leaders_ranked.sort(key=lambda t: (-t[0], t[1]))
    mtf_eligible.sort(key=lambda t: (-t[0], t[1]))
    # Flagships are always kept; other large-cap leaders are bounded by `max_leaders` (by
    # dollar volume) so the 200 RPM market-data budget is not blown by the union.
    flagships = {sym for _, sym in leaders_ranked if sym in FLAGSHIP_LIQUID_SYMBOLS}
    leaders = flagships | {sym for _, sym in leaders_ranked[: max(0, int(max_leaders))]}
    mtf50 = {sym for _, sym in mtf_eligible[: max(0, int(top_n))]}
    return sorted(leaders | mtf50)


def compute_closed_bar_true_avwap(
    bars: Sequence[Any] | None,
    *,
    prior_close: float | None = None,
    move_pct: float | None = None,
) -> float | None:
    """Causal swing-extreme AVWAP from attested CLOSED 1m bars (`discovery` delegation).

    Only bars carrying `finality_source="alpaca_historical_bars_closed"` count; fewer than 2
    closed bars -> None (callers then fall back honestly to the daily VWAP proxy).
    """
    closed = [
        b
        for b in (bars or ())
        if _ga(b, "finality_source") == HISTORICAL_CLOSED_1M_FINALITY_SOURCE
        and _f(_ga(b, "close"), 0.0) > 0.0
    ]
    if len(closed) < 2:
        return None
    tech = disc.compute_causal_technical_alignment(
        [_f(_ga(b, "close")) for b in closed],
        [_f(_ga(b, "high")) for b in closed],
        [_f(_ga(b, "low")) for b in closed],
        [max(0.0, _f(_ga(b, "volume"))) for b in closed],
        prior_close=prior_close,
        move_pct=move_pct,
    )
    av = _safe_finite(tech.get("avwap"))
    return round(av, 4) if av is not None and av > 0.0 else None


def fetch_stock_bars_paginated(
    client: Any,
    request: StockBarsRequest,
    *,
    budgeter: AlgoTraderPlusBudgeter | None = None,
    page_limit: int = 10_000,
    max_pages: int = 10_000,
    optional: int = False,
) -> dict[str, list[Any]]:
    """Fetch bars, keeping the original mapping API for enrichment callers."""
    bars, _ = _fetch_stock_bars_pages(
        client,
        request,
        budgeter=budgeter,
        page_limit=page_limit,
        max_pages=max_pages,
        optional=optional,
    )
    return bars


def _fetch_stock_bars_pages(
    client: Any,
    request: StockBarsRequest,
    *,
    budgeter: AlgoTraderPlusBudgeter | None,
    page_limit: int = 10_000,
    max_pages: int,
    optional: int,
    raw_fields: bool = False,
) -> tuple[dict[str, list[Any]], bool]:
    """Return the bars seen and whether the provider exhausted the requested range."""
    from alpaca.data.mappings import BAR_MAPPING

    if client is None:
        return {}, False
    eff_budgeter = budgeter or _DEFAULT_MARKET_DATA_BUDGETER
    eff_budgeter.attach_to_client(client)
    eff_page_limit = min(max(1, int(page_limit)), 10_000)

    get_fn = getattr(client, "get", None)
    if callable(get_fn):
        base_params = request.to_request_fields()
        out: dict[str, list[Any]] = {}
        page_token: str | None = None
        for _ in range(max_pages):
            eff_budgeter.acquire(optional=optional)
            page_params = dict(base_params)
            page_params["limit"] = eff_page_limit
            if page_token is not None:
                page_params["page_token"] = page_token
            else:
                page_params.pop("page_token", None)
            resp = get_fn("/stocks/bars", data=page_params)
            if not isinstance(resp, Mapping):
                return out, False
            raw_bars = resp.get("bars")
            if isinstance(raw_bars, Mapping):
                for raw_sym, items in raw_bars.items():
                    sym = str(raw_sym or "").strip().upper()
                    if not sym or not items:
                        continue
                    bucket = out.setdefault(sym, [])
                    for item in items:
                        if raw_fields and isinstance(item, dict):
                            # A malformed low must not discard other triggers on this page.
                            bucket.append({BAR_MAPPING.get(k, k): v for k, v in item.items()})
                        else:
                            bucket.append(_coerce_bar_obj(sym, item))
            next_tok = resp.get("next_page_token")
            if not next_tok:
                return out, isinstance(raw_bars, Mapping)
            page_token = str(next_tok)
        return out, False

    eff_budgeter.acquire(optional=optional)
    res = client.get_stock_bars(request)
    data_map = _ga(res, "data")
    if not isinstance(data_map, Mapping):
        data_map = res if isinstance(res, Mapping) else {}
    return {
        str(k).strip().upper(): list(v or ()) for k, v in data_map.items() if str(k or "").strip()
    }, not _ga(res, "next_page_token")


def fetch_stock_trades_paginated(
    client: Any,
    request: StockTradesRequest,
    *,
    budgeter: AlgoTraderPlusBudgeter | None = None,
    page_limit: int = 10_000,
    max_pages: int = 10_000,
    max_total_per_symbol: int | None = None,
) -> dict[str, list[Any]]:
    """Fetch `StockTradesRequest` pages with budgeter pacing and zero trailing truncation."""
    if client is None:
        return {}
    eff_budgeter = budgeter or _DEFAULT_MARKET_DATA_BUDGETER
    eff_budgeter.attach_to_client(client)
    eff_page_limit = min(max(1, int(page_limit)), 10_000)

    get_fn = getattr(client, "get", None)
    if callable(get_fn):
        base_params = request.to_request_fields()
        raw_req_syms = getattr(request, "symbol_or_symbols", None)
        if isinstance(raw_req_syms, str):
            requested_syms = {raw_req_syms.strip().upper()} if raw_req_syms.strip() else set()
        elif isinstance(raw_req_syms, Sequence):
            requested_syms = {str(s).strip().upper() for s in raw_req_syms if str(s or "").strip()}
        else:
            requested_syms = set()
        out: dict[str, list[Any]] = {}
        page_token: str | None = None
        for _ in range(max_pages):
            eff_budgeter.acquire()
            page_params = dict(base_params)
            if max_total_per_symbol is not None and max_total_per_symbol > 0:
                if requested_syms:
                    page_params["limit"] = min(
                        eff_page_limit, int(max_total_per_symbol) * len(requested_syms)
                    )
                else:
                    page_params["limit"] = eff_page_limit
            else:
                page_params["limit"] = eff_page_limit
            if page_token is not None:
                page_params["page_token"] = page_token
            else:
                page_params.pop("page_token", None)
            resp = get_fn("/stocks/trades", data=page_params)
            if not isinstance(resp, Mapping):
                break
            raw_trades = resp.get("trades")
            if isinstance(raw_trades, Mapping):
                for raw_sym, items in raw_trades.items():
                    sym = str(raw_sym or "").strip().upper()
                    if not sym or not items:
                        continue
                    bucket = out.setdefault(sym, [])
                    for item in items:
                        if max_total_per_symbol is not None and len(bucket) >= max_total_per_symbol:
                            break
                        bucket.append(_coerce_trade_obj(sym, item))
            if (
                max_total_per_symbol is not None
                and max_total_per_symbol > 0
                and requested_syms
                and all(len(out.get(sym, ())) >= max_total_per_symbol for sym in requested_syms)
            ):
                break
            next_tok = resp.get("next_page_token")
            if not next_tok:
                break
            page_token = str(next_tok)
        return out

    eff_budgeter.acquire()
    res = client.get_stock_trades(request)
    data_map = _ga(res, "data")
    if not isinstance(data_map, Mapping):
        data_map = res if isinstance(res, Mapping) else {}
    return {
        str(k).strip().upper(): (
            list(v or ())[:max_total_per_symbol]
            if max_total_per_symbol is not None and max_total_per_symbol > 0
            else list(v or ())
        )
        for k, v in data_map.items()
        if str(k or "").strip()
    }


def fetch_corporate_actions_paginated(
    client: Any,
    request: CorporateActionsRequest,
    *,
    budgeter: AlgoTraderPlusBudgeter | None = None,
    page_limit: int = 1_000,
    max_pages: int = 10_000,
) -> dict[str, list[Any]]:
    """Fetch all v1 `/corporate-actions` pages (`limit=None` pagination, no 1k truncation)."""
    if client is None:
        return {}
    eff_budgeter = budgeter or _DEFAULT_MARKET_DATA_BUDGETER
    eff_budgeter.attach_to_client(client)
    eff_page_limit = min(max(1, int(page_limit)), 1_000)

    get_fn = getattr(client, "get", None)
    if callable(get_fn):
        base_params = request.to_request_fields()
        if request.symbols:
            base_params["symbols"] = ",".join(str(s) for s in request.symbols)
        if request.cusips:
            base_params["cusips"] = ",".join(str(c) for c in request.cusips)
        if request.types:
            base_params["types"] = ",".join(
                str(t.value if hasattr(t, "value") else t) for t in request.types
            )
        if request.ids:
            base_params["ids"] = ",".join(str(i) for i in request.ids)
        merged_raw: dict[str, list[Any]] = {}
        merged_objs: dict[str, list[Any]] = {}
        page_token: str | None = None
        for _ in range(max_pages):
            eff_budgeter.acquire()
            page_params = dict(base_params)
            page_params["limit"] = eff_page_limit
            if page_token is not None:
                page_params["page_token"] = page_token
            else:
                page_params.pop("page_token", None)
            resp = get_fn("/corporate-actions", data=page_params)
            if not isinstance(resp, Mapping):
                break
            raw_ca = resp.get("corporate_actions")
            if isinstance(raw_ca, Mapping):
                for bucket, items in raw_ca.items():
                    if not items:
                        continue
                    for item in items:
                        if isinstance(item, Mapping):
                            merged_raw.setdefault(str(bucket), []).append(dict(item))
                        else:
                            merged_objs.setdefault(str(bucket), []).append(item)
            next_tok = resp.get("next_page_token")
            if not next_tok:
                break
            page_token = str(next_tok)
        out: dict[str, list[Any]] = {}
        if merged_raw:
            parsed = CorporateActionsSet(merged_raw).data
            for k, v in parsed.items():
                out[str(k)] = list(v)
        for k, v in merged_objs.items():
            out.setdefault(str(k), []).extend(v)
        return out

    eff_req = request
    if hasattr(request, "model_copy") and getattr(request, "limit", None) is not None:
        eff_req = request.model_copy(update={"limit": None})
    eff_budgeter.acquire()
    res = client.get_corporate_actions(eff_req)
    data_map = _ga(res, "data")
    if not isinstance(data_map, Mapping):
        data_map = res if isinstance(res, Mapping) else {}
    return {str(k): list(v or ()) for k, v in data_map.items()}


def _to_utc_ns(raw_ts: Any) -> int | None:
    if raw_ts is None or isinstance(raw_ts, bool):
        return None
    if isinstance(raw_ts, int):
        return raw_ts
    if isinstance(raw_ts, float):
        return int(raw_ts) if math.isfinite(raw_ts) else None
    if isinstance(raw_ts, datetime):
        dt = raw_ts.replace(tzinfo=UTC) if raw_ts.tzinfo is None else raw_ts.astimezone(UTC)
        return int(dt.timestamp() * 1_000_000_000)
    if isinstance(raw_ts, str):
        dt = datetime.fromisoformat(raw_ts.strip().replace("Z", "+00:00"))
        dt_utc = dt.replace(tzinfo=UTC) if dt.tzinfo is None else dt.astimezone(UTC)
        return int(dt_utc.timestamp() * 1_000_000_000)
    return None


def _empty_mtf_sync_frame() -> pl.DataFrame:
    return pl.DataFrame(schema=MTF_SYNC_SCHEMA)


def build_mtf_sync_frame(
    bars_or_trades: pl.DataFrame | Sequence[Any] | Mapping[str, Sequence[Any]],
    *,
    symbol: str | None = None,
    intervals: Sequence[str] = MTF_SYNC_INTERVALS,
    enforce_prewall: bool = True,
    pit_split_adjusted: bool = False,
    source_kind: Literal["auto", "bars", "trades"] = "auto",
) -> pl.DataFrame:
    """Build strictly causal 13-col Polars MTF frame (`1s..1D`, `t_close_ns <= DISCOVERY_WALL`)."""
    req_intervals = [str(iv) for iv in intervals if str(iv) in MTF_SYNC_INTERVAL_POLARS]
    if not req_intervals:
        return _empty_mtf_sync_frame()

    if isinstance(bars_or_trades, pl.DataFrame):
        if bars_or_trades.height == 0:
            return _empty_mtf_sync_frame()
        raw_df = bars_or_trades
    else:
        rows_list: list[dict[str, Any]] = []
        if isinstance(bars_or_trades, Mapping):
            iter_items: list[tuple[str | None, Any]] = [
                (str(k).strip().upper(), obj)
                for k, seq in bars_or_trades.items()
                for obj in (seq or ())
            ]
        else:
            iter_items = [(symbol, obj) for obj in (bars_or_trades or ())]

        for fallback_sym, obj in iter_items:
            sym_val = str(_ga(obj, "symbol") or fallback_sym or "").strip().upper()
            if not sym_val:
                continue
            ts_ns = _to_utc_ns(
                _ga(obj, "timestamp_ns")
                or _ga(obj, "t_ns")
                or _ga(obj, "timestamp")
                or _ga(obj, "t")
            )
            if ts_ns is None:
                continue
            px_val = _safe_finite(
                _ga(obj, "price") if _ga(obj, "price") is not None else _ga(obj, "p")
            )
            close_val = _safe_finite(
                _ga(obj, "close") if _ga(obj, "close") is not None else _ga(obj, "c")
            )
            if source_kind == "trades" or (
                source_kind == "auto" and px_val is not None and close_val is None
            ):
                if px_val is None or px_val <= 0.0:
                    continue
                sz = max(
                    0.0,
                    _f(_ga(obj, "size") if _ga(obj, "size") is not None else _ga(obj, "s"), 0.0),
                )
                rows_list.append(
                    {
                        "symbol": sym_val,
                        "timestamp_ns": ts_ns,
                        "open": px_val,
                        "high": px_val,
                        "low": px_val,
                        "close": px_val,
                        "volume": sz,
                        "vwap": px_val,
                        "trade_count": 1,
                        "_is_trade": True,
                    }
                )
            else:
                if close_val is None or close_val <= 0.0:
                    continue
                op_v = _f(
                    _ga(obj, "open") if _ga(obj, "open") is not None else _ga(obj, "o"), close_val
                )
                hi_v = _f(
                    _ga(obj, "high") if _ga(obj, "high") is not None else _ga(obj, "h"), close_val
                )
                lo_v = _f(
                    _ga(obj, "low") if _ga(obj, "low") is not None else _ga(obj, "l"), close_val
                )
                vol_v = max(
                    0.0,
                    _f(
                        _ga(obj, "volume") if _ga(obj, "volume") is not None else _ga(obj, "v"), 0.0
                    ),
                )
                vw_v = _f(
                    _ga(obj, "vwap") if _ga(obj, "vwap") is not None else _ga(obj, "vw"),
                    close_val,
                )
                tc_v = int(
                    max(
                        1.0,
                        _f(
                            _ga(obj, "trade_count")
                            if _ga(obj, "trade_count") is not None
                            else _ga(obj, "n"),
                            1.0,
                        ),
                    )
                )
                rows_list.append(
                    {
                        "symbol": sym_val,
                        "timestamp_ns": ts_ns,
                        "open": op_v,
                        "high": max(hi_v, op_v, close_val),
                        "low": min(lo_v, op_v, close_val),
                        "close": close_val,
                        "volume": vol_v,
                        "vwap": vw_v if vw_v > 0.0 else close_val,
                        "trade_count": tc_v,
                        "_is_trade": False,
                    }
                )
        if not rows_list:
            return _empty_mtf_sync_frame()
        raw_df = pl.DataFrame(rows_list)

    # Normalize Polars input DataFrame columns across raw lake (`t_ns,o,h,l,c,v,n,vw`) & trades.
    cols = set(raw_df.columns)
    ts_col = (
        "timestamp_ns" if "timestamp_ns" in cols else ("t_ns" if "t_ns" in cols else "timestamp")
    )
    if ts_col not in cols:
        raise ValueError("Input DataFrame missing timestamp_ns / t_ns / timestamp column")

    norm_exprs: list[pl.Expr] = []
    if "symbol" in cols:
        norm_exprs.append(
            pl.col("symbol").cast(pl.Utf8).str.strip_chars().str.to_uppercase().alias("symbol")
        )
    elif symbol:
        norm_exprs.append(pl.lit(symbol.strip().upper(), dtype=pl.Utf8).alias("symbol"))
    else:
        raise ValueError("symbol must be provided when input lacks a symbol column")

    if raw_df.schema[ts_col] == pl.Int64:
        norm_exprs.append(pl.col(ts_col).cast(pl.Int64).alias("timestamp_ns"))
    elif raw_df.schema[ts_col] == pl.Utf8:
        norm_exprs.append(
            pl.col(ts_col)
            .str.to_datetime(time_unit="ns", time_zone="UTC")
            .dt.epoch("ns")
            .cast(pl.Int64)
            .alias("timestamp_ns")
        )
    else:
        norm_exprs.append(
            pl.col(ts_col)
            .cast(pl.Datetime(time_unit="ns", time_zone="UTC"))
            .dt.epoch("ns")
            .cast(pl.Int64)
            .alias("timestamp_ns")
        )

    is_trades_df = source_kind == "trades" or (
        source_kind == "auto"
        and (
            ("_is_trade" in cols and bool(raw_df["_is_trade"].all()))
            or (
                bool({"price", "p"} & cols)
                and "close" not in cols
                and ("c" not in cols or isinstance(raw_df.schema.get("c"), pl.List))
            )
        )
    )
    if is_trades_df and ({"price", "p"} & cols):
        p_col = "price" if "price" in cols else "p"
        s_col = "size" if "size" in cols else ("s" if "s" in cols else None)
        norm_exprs.extend(
            [
                pl.col(p_col).cast(pl.Float64).alias("open"),
                pl.col(p_col).cast(pl.Float64).alias("high"),
                pl.col(p_col).cast(pl.Float64).alias("low"),
                pl.col(p_col).cast(pl.Float64).alias("close"),
                (
                    pl.col(s_col).cast(pl.Float64).fill_null(0.0)
                    if s_col is not None
                    else pl.lit(0.0, dtype=pl.Float64)
                ).alias("volume"),
                pl.col(p_col).cast(pl.Float64).alias("vwap"),
                pl.lit(1, dtype=pl.Int64).alias("trade_count"),
            ]
        )
    else:
        o_col = "open" if "open" in cols else "o"
        h_col = "high" if "high" in cols else "h"
        l_col = "low" if "low" in cols else "l"
        c_col = "close" if "close" in cols else "c"
        v_col = "volume" if "volume" in cols else ("v" if "v" in cols else None)
        vw_col = "vwap" if "vwap" in cols else ("vw" if "vw" in cols else None)
        tc_col = "trade_count" if "trade_count" in cols else ("n" if "n" in cols else None)
        norm_exprs.extend(
            [
                pl.col(o_col).cast(pl.Float64).alias("open"),
                pl.col(h_col).cast(pl.Float64).alias("high"),
                pl.col(l_col).cast(pl.Float64).alias("low"),
                pl.col(c_col).cast(pl.Float64).alias("close"),
                (
                    pl.col(v_col).cast(pl.Float64).fill_null(0.0)
                    if v_col is not None
                    else pl.lit(0.0, dtype=pl.Float64)
                ).alias("volume"),
                (
                    pl.col(vw_col).cast(pl.Float64).fill_null(pl.col(c_col).cast(pl.Float64))
                    if vw_col is not None
                    else pl.col(c_col).cast(pl.Float64)
                ).alias("vwap"),
                (
                    pl.col(tc_col).cast(pl.Int64).fill_null(1)
                    if tc_col is not None
                    else pl.lit(1, dtype=pl.Int64)
                ).alias("trade_count"),
            ]
        )

    base_df = (
        raw_df.select(norm_exprs)
        .filter(pl.col("close").is_finite() & (pl.col("close") > 0.0))
        .sort(["symbol", "timestamp_ns"])
    )
    if base_df.height == 0:
        return _empty_mtf_sync_frame()

    max_input_ns = base_df.select(pl.col("timestamp_ns").max()).item()
    if enforce_prewall and isinstance(max_input_ns, int):
        disc.assert_pre_wall_ns(max_input_ns)

    # Detect source granularity so 1m bars never fabricate fake sub-minute (1s/5s/15s) bars.
    if is_trades_df:
        min_source_ns = 1_000_000_000
    else:
        deltas = (
            base_df.with_columns(
                (pl.col("timestamp_ns") - pl.col("timestamp_ns").shift(1).over("symbol")).alias(
                    "_dt"
                )
            )
            .filter(pl.col("_dt") > 0)
            .select(pl.col("_dt").min())
            .item()
        )
        if isinstance(deltas, int) and deltas > 0:
            if deltas < 5_000_000_000:
                min_source_ns = 1_000_000_000
            elif deltas < 15_000_000_000:
                min_source_ns = 5_000_000_000
            elif deltas < 60_000_000_000:
                min_source_ns = 15_000_000_000
            else:
                min_source_ns = 60_000_000_000
        else:
            min_source_ns = 60_000_000_000

    base_df = base_df.with_columns(
        pl.from_epoch(pl.col("timestamp_ns"), time_unit="ns")
        .dt.replace_time_zone("UTC")
        .alias("timestamp_dt"),
        (pl.col("vwap") * pl.col("volume")).alias("_pv"),
    )

    frames: list[pl.DataFrame] = []
    for iv_label in req_intervals:
        iv_ns = MTF_SYNC_INTERVAL_NS[iv_label]
        if iv_ns < min_source_ns:
            continue
        every = MTF_SYNC_INTERVAL_POLARS[iv_label]
        agg = (
            base_df.group_by_dynamic(
                "timestamp_dt",
                every=every,
                closed="left",
                label="left",
                group_by="symbol",
            )
            .agg(
                [
                    pl.col("open").first().alias("open"),
                    pl.col("high").max().alias("high"),
                    pl.col("low").min().alias("low"),
                    pl.col("close").last().alias("close"),
                    pl.col("volume").sum().alias("_vol_sum"),
                    pl.col("_pv").sum().alias("_pv_sum"),
                    pl.col("trade_count").sum().cast(pl.Int64).alias("trade_count"),
                ]
            )
            .with_columns(
                pl.col("timestamp_dt").dt.epoch("ns").cast(pl.Int64).alias("timestamp_ns"),
                pl.when(pl.col("_vol_sum") > 0.0)
                .then(pl.col("_pv_sum") / pl.col("_vol_sum"))
                .otherwise(pl.col("close"))
                .cast(pl.Float64)
                .alias("vwap"),
                pl.col("_vol_sum").round(0).cast(pl.Int64).alias("volume"),
                pl.lit(iv_label, dtype=pl.Utf8).alias("interval"),
                pl.lit(bool(pit_split_adjusted), dtype=pl.Boolean).alias("pit_split_adjusted"),
            )
        )
        if enforce_prewall:
            agg = agg.with_columns(
                pl.min_horizontal(
                    pl.col("timestamp_ns") + pl.lit(iv_ns, dtype=pl.Int64),
                    pl.lit(disc.DISCOVERY_WALL_UTC_NS, dtype=pl.Int64),
                ).alias("t_close_ns")
            )
        else:
            agg = agg.with_columns(
                (pl.col("timestamp_ns") + pl.lit(iv_ns, dtype=pl.Int64)).alias("t_close_ns")
            )
        if enforce_prewall and agg.height > 0:
            max_close = agg.select(pl.col("t_close_ns").max()).item()
            if isinstance(max_close, int):
                disc.assert_pre_wall_ns(max_close)
        agg = agg.with_columns(
            pl.col("timestamp_ns")
            .map_elements(eng.classify_us_equity_session_et, return_dtype=pl.Utf8)
            .alias("session")
        )
        frames.append(agg.select(list(MTF_SYNC_SCHEMA)))

    if not frames:
        return _empty_mtf_sync_frame()
    return pl.concat(frames, how="vertical").sort(["symbol", "interval", "timestamp_ns"])


def _is_native_operational_path(path: Path) -> bool:
    if os.name == "nt":
        return True
    from tier0_sota.live.workflow_manifest import validate_operational_data_root_filesystem

    res = validate_operational_data_root_filesystem(path)
    return bool(res.get("ok"))


def _resolve_df10_baselines_path(explicit: Path | None = None) -> Path | None:
    if explicit is not None:
        if not explicit.is_file():
            return None
        return explicit if _is_native_operational_path(explicit) else None

    env_candidates: list[Path] = []
    if market_root := os.environ.get("TIER0_MARKET_DATA_ROOT", "").strip():
        env_candidates.append(Path(market_root) / "derived" / "df10_daily_20d_baselines.parquet")
    if data_root := os.environ.get("TIER0_DATA_ROOT", "").strip():
        env_candidates.append(
            Path(data_root) / "prewall-lake" / "derived" / "df10_daily_20d_baselines.parquet"
        )
    for cand in env_candidates:
        if not _is_native_operational_path(cand):
            return None
        if cand.is_file():
            return cand

    fallback_candidates: list[Path] = [
        disc.DEFAULT_MARKET_DATA_ROOT / "derived" / "df10_daily_20d_baselines.parquet"
    ]
    native_ext4_fallback = (
        _default_native_data_root()
        / "prewall-lake"
        / "derived"
        / "df10_daily_20d_baselines.parquet"
    )
    if native_ext4_fallback not in fallback_candidates:
        fallback_candidates.append(native_ext4_fallback)
    for cand in fallback_candidates:
        if cand.is_file() and _is_native_operational_path(cand):
            return cand
    return None


def load_df10_baseline_map(
    syms: Sequence[str] | None = None,
    *,
    as_of_date: date | None = None,
    parquet_path: Path | None = None,
) -> dict[str, dict[str, Any]]:
    """Load strictly PIT pre-wall 20d baselines from `df10_daily_20d_baselines.parquet`."""
    eff_path = _resolve_df10_baselines_path(parquet_path)
    if eff_path is None:
        return {}
    wall_date = (
        min(as_of_date, disc.DISCOVERY_WALL_DATE) if as_of_date else disc.DISCOVERY_WALL_DATE
    )
    wall_iso = wall_date.isoformat()
    try:
        lf = pl.scan_parquet(str(eff_path))
        schema_cols = set(lf.collect_schema().names())
        if "symbol" not in schema_cols or "trade_date" not in schema_cols:
            return {}
        lf = lf.with_columns(
            pl.col("symbol").cast(pl.Utf8).str.strip_chars().str.to_uppercase().alias("symbol"),
            pl.col("trade_date").cast(pl.Utf8).str.slice(0, 10).alias("trade_date"),
        ).filter(pl.col("trade_date") <= wall_iso)
        if syms:
            upper_syms = sorted({str(s).strip().upper() for s in syms if str(s or "").strip()})
            if not upper_syms:
                return {}
            lf = lf.filter(pl.col("symbol").is_in(upper_syms))
        keep_cols = [
            col
            for col in (
                "symbol",
                "trade_date",
                "mean_20d_vol",
                "mean_20d_dvol",
                "prev_raw_close",
                "raw_close",
                "rvol_20d",
            )
            if col in schema_cols
        ]
        df = lf.select(keep_cols).sort(["symbol", "trade_date"]).group_by("symbol").last().collect()
    except (OSError, ValueError, TypeError, pl.exceptions.PolarsError):
        return {}
    out: dict[str, dict[str, Any]] = {}
    for row in df.to_dicts():
        sym = str(row.get("symbol") or "").strip().upper()
        if not sym:
            continue
        out[sym] = {
            "trade_date": str(row.get("trade_date") or ""),
            "mean_20d_vol": _safe_finite(row.get("mean_20d_vol")),
            "mean_20d_dvol": _safe_finite(row.get("mean_20d_dvol")),
            "prev_raw_close": _safe_finite(row.get("prev_raw_close")),
            "raw_close": _safe_finite(row.get("raw_close")),
            "rvol_20d": _safe_finite(row.get("rvol_20d")),
        }
    return out


def reconcile_adv20_with_df10(
    adv20_map: Mapping[str, float],
    syms: Sequence[str],
    *,
    as_of_date: date | None = None,
    parquet_path: Path | None = None,
) -> dict[str, float]:
    """Reconcile REST ADV20 volumes with local `df10_daily_20d_baselines.parquet`."""
    reconciled = {
        str(k).strip().upper(): float(v)
        for k, v in adv20_map.items()
        if str(k or "").strip() and _f(v, 0.0) > 0.0
    }
    missing = [
        str(s).strip().upper()
        for s in syms
        if str(s or "").strip() and str(s).strip().upper() not in reconciled
    ]
    if not missing:
        return reconciled
    df10_map = load_df10_baseline_map(missing, as_of_date=as_of_date, parquet_path=parquet_path)
    for sym in missing:
        rec = df10_map.get(sym)
        if not rec:
            continue
        mean_v = _f(rec.get("mean_20d_vol"), 0.0)
        if mean_v > 0.0:
            reconciled[sym] = round(mean_v, 2)
    return reconciled


def normalize_tv_exchange(raw_exchange: Any) -> str | None:
    """Normalize Alpaca Asset.exchange enum/string into a TradingView watchlist exchange prefix."""
    if raw_exchange is None:
        return None
    raw = str(_ga(raw_exchange, "value", raw_exchange) or "").strip().upper()
    if not raw:
        return None
    return _TV_EXCHANGE_MAP.get(raw)


def _infer_setup_archetype(
    *,
    mv: float,
    rvol: float,
    macro_regime: int,
    trf_val: float | None,
    unusual_volume_buildup: bool,
    hidden_volume_ratio: float,
    peak_confirmed: bool,
    oversold_climax_confirmed: bool = False,
    avwap_reclaim: bool = False,
    breakout_20d: bool = False,
) -> str:
    if peak_confirmed:
        return "PEAK_REVERSAL"
    if oversold_climax_confirmed:
        return "EXHAUSTION_HAMMER"
    if macro_regime == -1:
        return "CRASH_ALIGNMENT"
    if abs(mv) >= 3.5 and rvol >= 3.0:
        return "EARLY_EP_MOMENTUM_BURST"
    if breakout_20d or (avwap_reclaim and mv > 0.0 and rvol >= 1.4):
        return "VCP_BREAKOUT"
    if (
        (trf_val is not None and trf_val >= 0.35)
        or unusual_volume_buildup
        or hidden_volume_ratio >= 1.5
    ):
        return "HIDDEN_VOL_ACCUM"
    return "EXTREME_REVERSAL"


def _resolve_prior_sip_trf_window(now_utc: datetime) -> tuple[datetime, datetime]:
    """Return a causal 15-min continuous institutional SIP window before prior RTH close."""
    from tier0_sota.discovery import get_xnys_calendar

    ny_now = now_utc.astimezone(_NY_TZ)
    try:
        cal = get_xnys_calendar()
        cand_date = ny_now.date() if ny_now.hour >= 20 else ny_now.date() - timedelta(days=1)
        prev_sess = cal.date_to_session(cand_date.isoformat(), direction="previous")
        rth_close_utc = cal.session_close(prev_sess).to_pydatetime().astimezone(UTC)
        if rth_close_utc >= now_utc:
            prev_sess = cal.previous_session(prev_sess)
            rth_close_utc = cal.session_close(prev_sess).to_pydatetime().astimezone(UTC)
        # 15:40-15:55 ET avoids the 15:59-16:00 lit closing-cross flood while staying causal.
        end_utc = rth_close_utc - timedelta(minutes=5)
        start_utc = rth_close_utc - timedelta(minutes=20)
        return start_utc, end_utc
    except (ValueError, KeyError, TypeError, AttributeError, RuntimeError):
        fallback_end = ny_now.replace(hour=15, minute=55, second=0, microsecond=0).astimezone(UTC)
        if fallback_end >= now_utc:
            fallback_end -= timedelta(days=1)
        return fallback_end - timedelta(minutes=15), fallback_end


def _parse_trade_conditions(raw_conditions: Any) -> set[str]:
    if raw_conditions is None:
        return set()
    if isinstance(raw_conditions, str):
        return {c.strip().upper() for c in raw_conditions if c.strip()}
    out: set[str] = set()
    try:
        for item in raw_conditions:
            val = str(item or "").strip().upper()
            if val:
                out.add(val)
    except TypeError:
        val = str(raw_conditions).strip().upper()
        if val:
            out.add(val)
    return out


DEFAULT_SSR_STATE_FILENAME: Final[str] = "ssr_rule201_state.json"
_SSR_TRIGGER_MULT = Decimal("0.90")
LOG = logging.getLogger(__name__)


class SsrStateCorruptError(ValueError):
    """Raised when a persisted Reg SHO Rule 201 SSR state file is corrupt or unreadable."""


def next_xnys_trading_day(session_day: date) -> date:
    """Resolve the next XNYS equity trading session date after ``session_day``."""
    from tier0_sota.discovery import get_xnys_calendar

    try:
        cal = get_xnys_calendar()
        iso = session_day.isoformat()
        if cal.is_session(iso):
            nxt = cal.next_session(iso)
        else:
            nxt = cal.date_to_session(iso, direction="next")
        return date(nxt.year, nxt.month, nxt.day)
    except Exception:  # noqa: BLE001
        nxt_d = session_day + timedelta(days=1)
        while nxt_d.weekday() >= 5:
            nxt_d += timedelta(days=1)
        return nxt_d


def previous_xnys_trading_day(session_day: date) -> date:
    """Resolve the prior XNYS equity trading session date before ``session_day``."""
    from tier0_sota.discovery import get_xnys_calendar

    try:
        cal = get_xnys_calendar()
        iso = session_day.isoformat()
        if cal.is_session(iso):
            prev = cal.previous_session(iso)
        else:
            prev = cal.date_to_session(iso, direction="previous")
        return date(prev.year, prev.month, prev.day)
    except Exception:  # noqa: BLE001
        prev_d = session_day - timedelta(days=1)
        while prev_d.weekday() >= 5:
            prev_d -= timedelta(days=1)
        return prev_d


_STRICT_ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def _parse_ssr_strict_iso_date(raw: Any) -> date | None:
    """Parse exact YYYY-MM-DD date string or date object (rejects trailing garbage)."""
    if isinstance(raw, (datetime, bool)):
        return None
    if isinstance(raw, date):
        return raw
    if isinstance(raw, str):
        text = raw.strip()
        if _STRICT_ISO_DATE_RE.match(text):
            try:
                return date.fromisoformat(text)
            except ValueError:
                return None
    return None


def _parse_iso_date_opt(raw: date | str | None) -> date | None:
    if isinstance(raw, datetime):
        return raw.astimezone(_NY_TZ).date() if raw.tzinfo else raw.date()
    return _parse_ssr_strict_iso_date(raw)


def _ssr_drop_breached(low_px: float, ref_close: float) -> bool:
    """Exact Decimal Rule 201 threshold check (low <= ref_close * 0.90), avoiding float drift."""
    if (
        not (math.isfinite(low_px) and math.isfinite(ref_close))
        or low_px <= 0.0
        or ref_close <= 0.0
    ):
        return False
    return Decimal(str(low_px)) <= Decimal(str(ref_close)) * _SSR_TRIGGER_MULT


def load_persisted_ssr_active_map(
    path: Path | None, *, as_of_date: date | None = None, official: dict[str, date] | None = None
) -> dict[str, date]:
    """Load persisted Reg SHO Rule 201 active-until dates, failing closed on corrupt JSON."""
    if path is None:
        return {}

    def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        obj: dict[str, Any] = {}
        for k, v in pairs:
            if k in obj:
                raise SsrStateCorruptError(f"Duplicate JSON key {k!r} in SSR state file {path}")
            obj[k] = v
        return obj

    try:
        raw = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_reject_duplicate_keys)
    except FileNotFoundError:
        return {}
    except SsrStateCorruptError:
        LOG.error("Persisted SSR state file %s contains duplicate JSON keys", path)
        raise
    except (OSError, ValueError, TypeError, RecursionError) as exc:
        LOG.error("Persisted SSR state file %s is corrupt/unreadable: %s", path, exc)
        raise SsrStateCorruptError(f"Corrupt or unreadable SSR state file {path}: {exc}") from exc
    if not isinstance(raw, Mapping):
        LOG.error("Persisted SSR state file %s root payload is not a JSON object", path)
        raise SsrStateCorruptError(f"Corrupt SSR state root in {path}: expected JSON object")
    if "symbols" in raw:
        entries = raw.get("symbols")
        if not isinstance(entries, Mapping):
            LOG.error("Persisted SSR state file %s has non-mapping 'symbols' field", path)
            raise SsrStateCorruptError(f"Corrupt SSR state 'symbols' in {path}: expected mapping")
    else:
        entries = raw
    out: dict[str, date] = {}
    seen_syms: set[str] = set()
    for sym_raw, val in entries.items():
        if not isinstance(sym_raw, str) or not sym_raw.strip():
            LOG.error("Persisted SSR state file %s has empty/invalid symbol key %r", path, sym_raw)
            raise SsrStateCorruptError(f"Corrupt SSR empty symbol key {sym_raw!r} in {path}")
        sym = sym_raw.strip().upper()
        if sym in seen_syms:
            LOG.error("Persisted SSR state file %s has duplicate normalized symbol %s", path, sym)
            raise SsrStateCorruptError(f"Duplicate normalized symbol {sym!r} in {path}")
        seen_syms.add(sym)
        until_raw = val.get("active_until_date") if isinstance(val, Mapping) else val
        until_d = _parse_ssr_strict_iso_date(until_raw)
        if until_d is None:
            LOG.error("Persisted SSR state file %s has invalid date for %s: %r", path, sym, val)
            raise SsrStateCorruptError(f"Corrupt SSR active_until_date for {sym} in {path}")
        if as_of_date is not None and as_of_date > until_d:
            continue
        out[sym] = until_d
        if official is not None and isinstance(val, Mapping) and val.get("source") == "official":
            official[sym] = max(until_d, official.get(sym, until_d))
    return out


def save_persisted_ssr_active_map(
    path: Path | None,
    active_until_by_symbol: Mapping[str, date],
    *,
    as_of_date: date | None = None,
    generated_at_utc: str | None = None,
    official: Mapping[str, date] | None = None,
) -> None:
    """Persist active Reg SHO Rule 201 carry-over dates with locked read-merge-write."""
    if path is None:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    lock_path = path.with_name(f".{path.name}.lock")
    with lock_path.open("a+", encoding="utf-8") as lock_fh:
        if _fcntl is not None:
            _fcntl.flock(lock_fh.fileno(), _fcntl.LOCK_EX)
        else:  # pragma: no cover
            LOG.warning("fcntl unavailable on this platform; SSR ledger merge is unlocked")
        try:
            sources = dict(official or {})
            merged: dict[str, date] = {}
            if path.is_file():
                for sym_e, until_e in load_persisted_ssr_active_map(
                    path, as_of_date=as_of_date, official=sources
                ).items():
                    merged[sym_e] = until_e
            for sym_raw, until_d in active_until_by_symbol.items():
                sym = sym_raw.strip().upper()
                if not sym:
                    continue
                if as_of_date is not None and as_of_date > until_d:
                    continue
                prev = merged.get(sym)
                if prev is None or until_d > prev:
                    merged[sym] = until_d
            pruned = {
                sym: {"active_until_date": until_d.isoformat(), "source": "official"}
                if sources.get(sym) == until_d
                else until_d.isoformat()
                for sym, until_d in sorted(merged.items())
            }
            payload = {
                "schema_version": "tier0.ssr-rule201-state.v1",
                "generated_at_utc": generated_at_utc or datetime.now(UTC).isoformat(),
                "as_of_et_date": as_of_date.isoformat() if as_of_date is not None else None,
                "symbols": pruned,
            }
            tmp = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
            tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
            tmp.replace(path)
        finally:
            if _fcntl is not None:
                _fcntl.flock(lock_fh.fileno(), _fcntl.LOCK_UN)


def ssr_windows(now: datetime) -> list[tuple[datetime, datetime, date]]:
    """XNYS [open, closed-minute cutoff) and reference day, oldest first."""
    cal = disc.get_xnys_calendar()
    day = now.astimezone(_NY_TZ).date()
    current = cal.date_to_session(day.isoformat(), direction="next")
    windows = []
    for session in (cal.previous_session(current), current):
        start = cal.session_open(session).to_pydatetime()
        end = min(cal.session_close(session).to_pydatetime(), now.replace(second=0, microsecond=0))
        windows.append((start, max(start, end), cal.previous_session(session).date()))
    return windows


def official_ssr(event: Any, received: datetime) -> tuple[str, date] | None:
    """Alpaca CTA status E (not reason E). UTP has no documented SSR status."""
    if (
        _ga(event, "tape", _ga(event, "z")) not in ("A", "B")
        or _ga(event, "status_code", _ga(event, "sc")) != "E"
    ):
        return None
    stamp = _parse_utc_iso_opt(_ga(event, "timestamp", _ga(event, "t")))
    sym = str(_ga(event, "symbol", _ga(event, "S")) or "").strip().upper()
    if not sym or stamp is None or stamp > received:
        return None
    until = next_xnys_trading_day(stamp.astimezone(_NY_TZ).date())
    return (sym, until) if until >= received.astimezone(_NY_TZ).date() else None


def _detect_technical_breakout_leader(
    *,
    symbol: str,
    bars: Sequence[Any],
    sess: str,
    mv: float,
    rvol: float,
    vol_buildup_ratio: float,
    atr_val: float | None,
    dollar_vol: float,
    min_dollar_vol: float,
) -> bool:
    """Detect early causal VWAP reclaim + breakout expansion in liquid technical leaders."""
    if (
        sess == "CLOSED"
        or symbol not in TECHNICAL_BREAKOUT_LEADER_SYMBOLS
        or dollar_vol < min_dollar_vol
        or abs(mv) < 1.25
        or (rvol < 1.4 and vol_buildup_ratio < 1.5)
    ):
        return False
    sess_bars = [b for b in bars if _bar_session(b) == sess]
    if len(sess_bars) < 3:
        return False
    vwap = _nautilus_session_vwap(sess_bars)
    if vwap is None:
        return False
    prior_bars = sess_bars[:-1]
    last = sess_bars[-1]
    last_close = _f(_ga(last, "close"), 0.0)
    last_open = _f(_ga(last, "open"), 0.0)
    last_range = max(0.0, _f(_ga(last, "high")) - _f(_ga(last, "low")))
    or_slice = sess_bars[: min(5, len(prior_bars))]
    or_high = max(_f(_ga(b, "high")) for b in or_slice)
    or_low = min(_f(_ga(b, "low")) for b in or_slice)
    prior_high = max(_f(_ga(b, "high")) for b in prior_bars[-5:])
    prior_low = min(_f(_ga(b, "low")) for b in prior_bars[-5:])
    range_exp = atr_val is not None and atr_val > 0.0 and last_range >= 1.15 * atr_val
    if mv > 0.0:
        return bool(
            last_close > vwap
            and last_close >= last_open
            and (last_close >= prior_high or last_close > or_high or range_exp)
        )
    return bool(
        last_close < vwap
        and last_close <= last_open
        and (last_close <= prior_low or last_close < or_low or range_exp)
    )


def _classify_potential_category(
    *,
    symbol: str,
    is_ext: bool,
    is_tech_breakout_leader: bool,
    vol_buildup_ratio: float,
    rvol_normalized: float,
    lit_iso_sweep_ratio: float | None,
    trf_val: float | None,
    trf_block_ratio: float | None,
    hidden_volume_ratio: float,
    uoa_active: bool,
) -> str:
    """Classify each ranked mover into a deterministic early-find potential category."""
    if is_ext:
        return "EXTREME_READY"
    if symbol in INVERSE_ETF_ANNUAL_EXPENSE_RATES:
        return "CRASH_HEDGE_INVERSE"
    if (
        vol_buildup_ratio >= 2.0
        or rvol_normalized >= 2.5
        or (lit_iso_sweep_ratio is not None and lit_iso_sweep_ratio >= 0.25)
    ):
        return "SUDDEN_VOLUME_SURGE"
    if (
        uoa_active
        or (trf_val is not None and trf_val >= 0.35)
        or (trf_block_ratio is not None and trf_block_ratio >= 0.15)
        or hidden_volume_ratio >= 1.5
    ):
        return "UV_DARKPOOL_OPRA_BUILDUP"
    if is_tech_breakout_leader:
        return "TECHNICAL_BREAKOUT_LEADER"
    return "PINNED_STANDBY"


def _classify_calibrated_category(
    *,
    symbol: str,
    session: str,
    is_ext: bool,
    is_tech_breakout_leader: bool,
    vol_buildup_ratio: float,
    rvol_normalized: float,
    lit_iso_sweep_ratio: float | None,
    trf_val: float | None,
    trf_block_ratio: float | None,
    hidden_volume_ratio: float,
    uoa_active: bool,
    peak_confirmed: bool,
    macro_regime: int,
    catalyst_news_count: int = 0,
) -> str:
    """Classify mover into the 5-category calibrated early-detection taxonomy."""
    if peak_confirmed or (macro_regime == -1 and symbol in INVERSE_ETF_ANNUAL_EXPENSE_RATES):
        return "PARABOLIC_CLIMAX_SHORT_REVERSAL"
    if session == "PRE_MARKET" and (
        catalyst_news_count > 0 or is_ext or is_tech_breakout_leader or rvol_normalized >= 1.5
    ):
        return "PREMARKET_CATALYST_LEADER"
    if (
        vol_buildup_ratio >= 2.0
        or rvol_normalized >= 2.5
        or (lit_iso_sweep_ratio is not None and lit_iso_sweep_ratio >= 0.25)
    ):
        return "SUDDEN_VOLUME_IGNITION"
    if (
        uoa_active
        or is_tech_breakout_leader
        or (trf_val is not None and trf_val >= 0.35)
        or (trf_block_ratio is not None and trf_block_ratio >= 0.15)
        or hidden_volume_ratio >= 1.5
    ):
        return "DARKPOOL_ACCUMULATION_BREAKOUT"
    return "EXTREME_MOVER_CONTINUATION"


def _compute_symbol_technicals(
    bars: Sequence[Any],
    sess: str,
    px: float,
    atr_val: float | None,
    natr: Decimal | None,
    *,
    avwap: float | None = None,
    avwap_dist_pct: float | None = None,
    lower_wick_ratio: float = 0.0,
) -> dict[str, Any]:
    """Compute causal session VWAP/AVWAP, high/low, ATR/NATR, and range-expansion technicals."""
    sess_bars = [b for b in bars if _bar_session(b) == sess] if sess != "CLOSED" else []
    target = sess_bars or list(bars)
    highs = [hi for bar in target if (hi := _f(_ga(bar, "high"), 0.0)) > 0.0]
    lows = [lo for bar in target if (lo := _f(_ga(bar, "low"), 0.0)) > 0.0]
    raw_vwap = _nautilus_session_vwap(target, fallback_close_hl=True)
    vwap = round(raw_vwap, 4) if raw_vwap is not None else None
    vwap_dist_pct = (
        round(((px / vwap) - 1.0) * 100.0, 3)
        if vwap is not None and vwap > 0.0 and px > 0.0
        else None
    )
    has_true_avwap = avwap is not None and avwap > 0.0
    eff_avwap = round(avwap, 4) if has_true_avwap else vwap
    eff_avwap_dist = (
        round(avwap_dist_pct, 3)
        if avwap_dist_pct is not None
        else (
            round(((px / eff_avwap) - 1.0) * 100.0, 3)
            if eff_avwap is not None and eff_avwap > 0.0 and px > 0.0
            else None
        )
    )
    last_range = (
        max(0.0, _f(_ga(target[-1], "high"), 0.0) - _f(_ga(target[-1], "low"), 0.0))
        if target
        else 0.0
    )
    range_exp = round(last_range / atr_val, 3) if atr_val is not None and atr_val > 0.0 else None
    prior_bar = target[-2] if len(target) >= 2 else None
    return {
        "vwap": vwap,
        "vwap_dist_pct": vwap_dist_pct,
        "above_vwap": bool(vwap is not None and px > vwap),
        "avwap": eff_avwap,
        "avwap_dist_pct": eff_avwap_dist,
        "above_avwap": bool(eff_avwap is not None and px > eff_avwap),
        "is_true_anchored_vwap": has_true_avwap,
        "atr_14": round(atr_val, 6) if atr_val is not None else None,
        "natr_pct": float(natr) if natr is not None else None,
        "session_high": round(max(highs), 4) if highs else None,
        "session_low": round(min(lows), 4) if lows else None,
        "prior_bar_high": round(_f(_ga(prior_bar, "high"), 0.0), 4) if prior_bar else None,
        "prior_bar_low": round(_f(_ga(prior_bar, "low"), 0.0), 4) if prior_bar else None,
        "lower_wick_ratio": lower_wick_ratio,
        "range_expansion_ratio": range_exp,
    }


def _crash_unconfirmed_reason(raw_intraday_regime: int, *daily: float | None) -> str | None:
    """Name the daily moves without which the green tape rule could still turn a crash into 0."""
    missing = [bm for bm, v in zip(CORE_REGIME_BENCHMARKS, daily, strict=True) if v is None]
    if raw_intraday_regime != -1 or not missing or any(v is not None and v <= 0 for v in daily):
        return None
    return f"DAILY_MOVES_MISSING:{','.join(missing)}"


def _reconcile_causal_macro_regime(
    *,
    raw_intraday_regime: int,
    sess: str,
    regime_ready: Sequence[str],
    regime_basis: str,
    spy_mv: float,
    qqq_mv: float,
    soxx_mv: float,
    spy_daily_mv: float | None,
    qqq_daily_mv: float | None,
    soxx_daily_mv: float | None,
    rsp_daily_mv: float | None,
    spy_intraday_mv: float,
    qqq_intraday_mv: float,
    soxx_intraday_mv: float,
    vix_proxy_daily_pct: float | None,
) -> tuple[int, str, str]:
    """Reconcile causal intraday 1m benchmark regime with daily-vs-prev_close & VIXY context."""
    daily_core_vals = (spy_daily_mv, qqq_daily_mv, soxx_daily_mv)
    has_all_daily_core = all(v is not None for v in daily_core_vals)
    mean_daily = (
        ((spy_daily_mv + qqq_daily_mv + soxx_daily_mv) / 3.0)
        if has_all_daily_core
        and spy_daily_mv is not None
        and qqq_daily_mv is not None
        and soxx_daily_mv is not None
        else 0.0
    )
    all_daily_green = (
        has_all_daily_core
        and spy_daily_mv is not None
        and qqq_daily_mv is not None
        and soxx_daily_mv is not None
        and spy_daily_mv > 0.0
        and qqq_daily_mv > 0.0
        and soxx_daily_mv > 0.0
        and mean_daily >= 0.25
    )
    core_intraday_vals = (spy_intraday_mv, qqq_intraday_mv, soxx_intraday_mv)
    mean_intraday = sum(core_intraday_vals) / 3.0
    intraday_nonfading = min(core_intraday_vals) >= -0.05 and mean_intraday > 0.0
    rsp_agrees_green = rsp_daily_mv is None or rsp_daily_mv > 0.0
    vix_calm_or_falling = vix_proxy_daily_pct is None or vix_proxy_daily_pct <= 1.0
    vix_strongly_confirming = vix_proxy_daily_pct is None or vix_proxy_daily_pct <= 0.0

    if raw_intraday_regime == -1 and all_daily_green:
        return (
            0,
            "INTRADAY_GAP_FADE_IN_GREEN_TAPE",
            (
                f"INTRADAY_GAP_FADE_IN_GREEN_TAPE: Daily vs prev_close GREEN "
                f"(SPY {spy_daily_mv:+.2f}%, QQQ {qqq_daily_mv:+.2f}%, SOXX {soxx_daily_mv:+.2f}%) "
                f"while 1m VWAP/MA30/ADWIN pulled back (SPY {spy_intraday_mv:+.2f}%, "
                f"QQQ {qqq_intraday_mv:+.2f}%, SOXX {soxx_intraday_mv:+.2f}%); "
                "downgraded CRASH(-1) -> NEUTRAL(0) to avoid shorting a green gap-up tape."
            ),
        )
    if raw_intraday_regime == -1:
        return (
            -1,
            "SYNCHRONIZED_BEAR_CRASH",
            (
                f"SYNCHRONIZED_BEAR_CRASH: Core benchmarks below 1m VWAP & MA30 (ml4t/ADWIN) "
                f"(SPY {spy_mv:+.2f}%, QQQ {qqq_mv:+.2f}%, SOXX {soxx_mv:+.2f}%; "
                f"intraday SPY {spy_intraday_mv:+.2f}%, QQQ {qqq_intraday_mv:+.2f}%, "
                f"SOXX {soxx_intraday_mv:+.2f}%)."
            ),
        )
    if raw_intraday_regime == 1:
        return (
            1,
            "RISK_ON_EXPANSION",
            (
                f"RISK_ON_EXPANSION: Core benchmarks above 1m VWAP & MA30 (ml4t/ADWIN) "
                f"(SPY {spy_mv:+.2f}%, QQQ {qqq_mv:+.2f}%, SOXX {soxx_mv:+.2f}%)."
            ),
        )
    if (
        raw_intraday_regime == 0
        and sess != "CLOSED"
        and all(bm in regime_ready for bm in CORE_REGIME_BENCHMARKS)
        and all_daily_green
    ):
        rsp_note = f", RSP {rsp_daily_mv:+.2f}%" if rsp_daily_mv is not None else ""
        vix_note = f", VIXY {vix_proxy_daily_pct:+.2f}%" if vix_proxy_daily_pct is not None else ""
        if mean_daily >= 0.75 and rsp_agrees_green and vix_strongly_confirming:
            if mean_intraday < -0.50:
                return (
                    0,
                    "INTRADAY_GAP_FADE_IN_GREEN_TAPE",
                    (
                        f"INTRADAY_GAP_FADE_IN_GREEN_TAPE: Strong daily GREEN "
                        f"(mean {mean_daily:+.2f}%: SPY {spy_daily_mv:+.2f}%, "
                        f"QQQ {qqq_daily_mv:+.2f}%, SOXX {soxx_daily_mv:+.2f}%"
                        f"{rsp_note}{vix_note}) "
                        f"while intraday pulled back {mean_intraday:+.2f}% (< -0.50%); "
                        "held NEUTRAL(0) pending intraday reclaim."
                    ),
                )
            return (
                1,
                "RISK_ON_EXPANSION",
                (
                    f"RISK_ON_EXPANSION: Strong green tape confirmed "
                    f"(mean {mean_daily:+.2f}%: SPY {spy_daily_mv:+.2f}%, "
                    f"QQQ {qqq_daily_mv:+.2f}%, SOXX {soxx_daily_mv:+.2f}%{rsp_note}{vix_note}; "
                    f"intraday mean {mean_intraday:+.2f}% >= -0.50%; basis={regime_basis})."
                ),
            )
        if intraday_nonfading and rsp_agrees_green and vix_calm_or_falling:
            return (
                1,
                "RISK_ON_EXPANSION",
                (
                    f"RISK_ON_EXPANSION: Unanimous green benchmarks vs prev_close "
                    f"with intraday follow-through "
                    f"(SPY {spy_daily_mv:+.2f}%/{spy_intraday_mv:+.2f}%, "
                    f"QQQ {qqq_daily_mv:+.2f}%/{qqq_intraday_mv:+.2f}%, "
                    f"SOXX {soxx_daily_mv:+.2f}%/{soxx_intraday_mv:+.2f}%{rsp_note}{vix_note}; "
                    f"basis={regime_basis})."
                ),
            )
        if mean_intraday < -0.10:
            return (
                0,
                "INTRADAY_GAP_FADE_IN_GREEN_TAPE",
                (
                    f"INTRADAY_GAP_FADE_IN_GREEN_TAPE: Daily vs prev_close GREEN "
                    f"(SPY {spy_daily_mv:+.2f}%, QQQ {qqq_daily_mv:+.2f}%, "
                    f"SOXX {soxx_daily_mv:+.2f}%) "
                    f"while intraday momentum faded (SPY {spy_intraday_mv:+.2f}%, "
                    f"QQQ {qqq_intraday_mv:+.2f}%, SOXX {soxx_intraday_mv:+.2f}%); "
                    "held NEUTRAL(0) pending intraday reclaim."
                ),
            )
    return (
        0,
        "MIXED_OR_TRANSITIONAL",
        (
            f"MIXED_OR_TRANSITIONAL: Cross-benchmark 1m VWAP/MA30 signals mixed "
            f"(SPY {spy_mv:+.2f}%, QQQ {qqq_mv:+.2f}%, SOXX {soxx_mv:+.2f}%; "
            f"basis={regime_basis})."
        ),
    )


def _compute_causal_trigger_points(
    *,
    px: float,
    side: rk.Side,
    technicals: Mapping[str, Any],
    potential_category: str,
    min_trail_pct: float,
) -> dict[str, float | None]:
    """Compute causal entry, AVWAP, and reversal trigger prices quantized under Rule 612."""
    if px <= 0.0:
        return {
            "avwap_price": None,
            "entry_trigger_price": None,
            "avwap_trigger_price": None,
            "reversal_trigger_price": None,
        }
    raw_avwap = technicals.get("avwap") or technicals.get("vwap")
    avwap_f = float(raw_avwap) if raw_avwap is not None and float(raw_avwap) > 0.0 else None
    prior_hi = technicals.get("prior_bar_high")
    prior_lo = technicals.get("prior_bar_low")
    sess_hi = technicals.get("session_high")
    sess_lo = technicals.get("session_low")

    avwap_trig: float | None = None
    if avwap_f is not None:
        avwap_trig = float(
            rk.quantize_rule_612(Decimal(f"{avwap_f:.4f}"), side=side, is_stop=False)
        )

    if potential_category == "PARABOLIC_PEAK_REVERSAL":
        rev_raw = float(prior_lo) if prior_lo and float(prior_lo) > 0.0 else px
        entry_raw = min(px, rev_raw) if rev_raw > 0.0 else px
    elif potential_category == "OVERSOLD_CLIMAX_REVERSAL":
        rev_raw = float(prior_hi) if prior_hi and float(prior_hi) > 0.0 else px
        entry_raw = max(px, rev_raw) if rev_raw > 0.0 else px
    elif potential_category == "AVWAP_RECLAIM_PULLBACK" and avwap_f is not None:
        entry_raw = max(px, avwap_f) if side == "LONG" else min(px, avwap_f)
        rev_raw = avwap_f * (1.0 - min_trail_pct if side == "LONG" else 1.0 + min_trail_pct)
    elif potential_category == "VCP_STAGE2_BREAKOUT" and sess_hi and float(sess_hi) > 0.0:
        entry_raw = max(px, float(prior_hi or sess_hi)) if side == "LONG" else px
        rev_raw = avwap_f if avwap_f is not None else px * (1.0 - min_trail_pct)
    else:
        entry_raw = px
        if side == "LONG":
            rev_raw = float(prior_lo or sess_lo or px * (1.0 - min_trail_pct))
        else:
            rev_raw = float(prior_hi or sess_hi or px * (1.0 + min_trail_pct))

    entry_trig = float(
        rk.quantize_rule_612(Decimal(f"{max(0.01, entry_raw):.4f}"), side=side, is_stop=False)
    )
    rev_trig = float(
        rk.quantize_rule_612(Decimal(f"{max(0.01, rev_raw):.4f}"), side=side, is_stop=True)
    )
    return {
        "avwap_price": round(avwap_f, 4) if avwap_f is not None else None,
        "entry_trigger_price": entry_trig,
        "avwap_trigger_price": avwap_trig,
        "reversal_trigger_price": rev_trig,
    }


def _select_balanced_top_k(scored: Sequence[dict[str, Any]], top_k: int) -> list[dict[str, Any]]:
    """Rank deterministically by score while preserving flagship movers & SOTA setups."""
    ordered = sorted(scored, key=lambda r: (-float(r["score"]), str(r["symbol"])))
    cap = max(1, int(top_k))
    selected = list(ordered[:cap])
    if len(ordered) <= cap:
        return selected

    selected_syms = {str(r["symbol"]) for r in selected}
    reserves: list[dict[str, Any]] = []
    reserve_syms: set[str] = set()
    max_flagship_reserve = min(4, max(1, cap // 3))
    for cand in ordered:
        if len(reserves) >= max_flagship_reserve:
            break
        sym = str(cand["symbol"])
        if sym in selected_syms or sym in reserve_syms:
            continue
        if bool(cand.get("flagship_top_k_eligible")):
            reserves.append(cand)
            reserve_syms.add(sym)

    if cap >= 6:
        max_total_reserve = min(len(reserves) + 5, max(len(reserves), (cap * 2) // 3))

        def _add_if_missing(predicate: Callable[[Mapping[str, Any]], bool], limit: int = 1) -> None:
            if any(predicate(r) for r in selected) or any(predicate(r) for r in reserves):
                return
            added = 0
            for cand in ordered:
                if len(reserves) >= max_total_reserve or added >= limit:
                    break
                sym = str(cand["symbol"])
                if sym in selected_syms or sym in reserve_syms:
                    continue
                if predicate(cand):
                    reserves.append(cand)
                    reserve_syms.add(sym)
                    added += 1

        _add_if_missing(lambda r: str(r.get("side") or "") == "SELL", limit=1)
        _add_if_missing(
            lambda r: (
                str(r.get("potential_category") or "")
                in {"OVERSOLD_CLIMAX_REVERSAL", "AVWAP_RECLAIM_PULLBACK"}
            ),
            limit=1,
        )
        _add_if_missing(
            lambda r: str(r.get("liquidity_tier") or "") in {"FLAGSHIP_LIQUID", "LARGE_CAP_LIQUID"},
            limit=1,
        )
        _add_if_missing(
            lambda r: (
                str(r.get("liquidity_tier") or "") in {"FLAGSHIP_LIQUID", "LARGE_CAP_LIQUID"}
                and str(r.get("side") or "") == "SELL"
                and abs(_f(r.get("daily_change_pct", r.get("session_move_pct")), 0.0)) >= 0.8
            ),
            limit=1,
        )
        _add_if_missing(
            lambda r: bool(
                r.get("early_ignition_detected")
                or str(r.get("stage") or "").upper()
                in {"EARLY_RUNNER_SCOUT", "EARLY_STAGE_IGNITION"}
            ),
            limit=1,
        )

    if not reserves:
        return selected
    keep_head = [r for r in selected if bool(r.get("flagship_top_k_eligible"))]
    non_flagship_head = [r for r in selected if not bool(r.get("flagship_top_k_eligible"))]
    slots_for_non_flagship = max(0, cap - len(keep_head) - len(reserves))
    merged = [*keep_head, *non_flagship_head[:slots_for_non_flagship], *reserves]
    merged.sort(key=lambda r: (-float(r["score"]), str(r["symbol"])))
    return merged[:cap]


def _compute_multifeed_conviction_fusion(
    enriched: Mapping[str, Any],
) -> tuple[float, dict[str, Any]]:
    """Fuse FINRA TRF, OPRA UOA/GEX, News/FiscalAI & SEC PIT into a bounded [0, 25] boost."""
    trf_ratio = max(0.0, _f(enriched.get("darkpool_trf_ratio"), 0.0))
    trf_block = max(0.0, _f(enriched.get("trf_block_ratio"), 0.0))
    lit_iso = max(0.0, _f(enriched.get("lit_iso_sweep_ratio"), 0.0))
    trf_pts = (
        min(7.0, trf_ratio * 8.0 + trf_block * 6.0 + lit_iso * 8.0)
        if (trf_ratio > 0.0 or trf_block > 0.0 or lit_iso > 0.0)
        else 0.0
    )

    uoa_active = bool(enriched.get("uoa_active"))
    uoa_vol_oi = max(0.0, _f(enriched.get("uoa_vol_oi_ratio"), 0.0))
    raw_gex = enriched.get("net_dealer_gex_usd")
    has_gex = raw_gex is not None and abs(_f(raw_gex, 0.0)) > 0.0
    opra_pts = min(
        7.0,
        (3.0 if uoa_active else 0.0) + min(3.0, uoa_vol_oi * 0.75) + (1.0 if has_gex else 0.0),
    )

    news_cnt = max(0, int(enriched.get("catalyst_news_24h_count") or 0))
    news_pts = min(5.5, math.log1p(news_cnt) * 2.5) if news_cnt > 0 else 0.0

    sec_score = max(0.0, _f(enriched.get("sec_catalyst_score"), 0.0))
    sec_pts = min(5.5, sec_score * 1.1) if sec_score > 0.0 else 0.0

    raw_cf = enriched.get("catalyst_factor")
    cat_pts = 0.0
    cat_summary: dict[str, Any] | None = None
    if raw_cf is not None:
        if isinstance(raw_cf, Mapping):
            cf_long = max(0.0, _f(raw_cf.get("long_incentive_score"), 0.0))
            cf_short = max(0.0, _f(raw_cf.get("short_incentive_score"), 0.0))
            cf_haircut = min(1.0, max(0.0, _f(raw_cf.get("binary_event_haircut"), 0.0)))
            cf_blackout = bool(raw_cf.get("event_blackout_active"))
            cf_cap = _f(raw_cf.get("auto_leverage_multiplier_cap"), 1.0)
            cf_events = tuple(str(e) for e in (raw_cf.get("active_event_ids") or ()))
        else:
            cf_long = max(0.0, float(getattr(raw_cf, "long_incentive_score", 0.0)))
            cf_short = max(0.0, float(getattr(raw_cf, "short_incentive_score", 0.0)))
            cf_haircut = min(1.0, max(0.0, float(getattr(raw_cf, "binary_event_haircut", 0.0))))
            cf_blackout = bool(getattr(raw_cf, "event_blackout_active", False))
            cf_cap = float(getattr(raw_cf, "auto_leverage_multiplier_cap", 1.0))
            cf_events = tuple(str(e) for e in (getattr(raw_cf, "active_event_ids", ()) or ()))
        side_str = str(enriched.get("side") or "").strip().upper()
        aligned = cf_short if side_str in {"SELL", "SHORT"} else cf_long
        if cf_events or aligned > 0.0:
            cat_pts = min(5.0, (aligned / 100.0) * 5.0 * max(0.25, 1.0 - 0.5 * cf_haircut))
        cat_summary = {
            "active": cat_pts > 0.0,
            "score_component": round(cat_pts, 2),
            "active_event_ids": list(cf_events),
            "event_blackout_active": cf_blackout,
            "auto_leverage_multiplier_cap": cf_cap,
        }

    boost = round(min(25.0, trf_pts + opra_pts + news_pts + sec_pts + cat_pts), 2)
    active_feeds: list[str] = []
    if trf_pts > 0.0:
        active_feeds.append("finra_trf")
    if opra_pts > 0.0:
        active_feeds.append("opra_uoa_gex")
    if news_pts > 0.0:
        active_feeds.append("alpaca_news_fiscal_ai")
    if sec_pts > 0.0:
        active_feeds.append("sec_edgar_pit")
    if cat_pts > 0.0:
        active_feeds.append("scheduled_catalyst_pit")

    summary: dict[str, Any] = {
        "multifeed_conviction_boost": boost,
        "feeds_confirming_count": len(active_feeds),
        "active_feeds": active_feeds,
        "pit_safe": True,
        "finra_trf": {
            "active": trf_pts > 0.0,
            "score_component": round(trf_pts, 2),
            "darkpool_trf_ratio": enriched.get("darkpool_trf_ratio"),
            "trf_block_ratio": enriched.get("trf_block_ratio"),
            "lit_iso_sweep_ratio": enriched.get("lit_iso_sweep_ratio"),
        },
        "opra_options": {
            "active": opra_pts > 0.0,
            "score_component": round(opra_pts, 2),
            "uoa_active": uoa_active,
            "uoa_vol_oi_ratio": enriched.get("uoa_vol_oi_ratio"),
            "net_dealer_gex_usd": enriched.get("net_dealer_gex_usd"),
        },
        "alpaca_news_fiscal_ai": {
            "active": news_pts > 0.0,
            "score_component": round(news_pts, 2),
            "catalyst_news_24h_count": news_cnt,
        },
        "sec_edgar_pit": {
            "active": sec_pts > 0.0,
            "score_component": round(sec_pts, 2),
            "sec_catalyst_score": round(sec_score, 3),
        },
    }
    if cat_summary is not None:
        summary["scheduled_catalyst_pit"] = cat_summary
    return boost, summary


def _safe_finite(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        out = float(val)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def _compute_interval_vote(
    *,
    label: str,
    last_c: float,
    vwap_ref: float,
    ema_fast: float,
    ema_slow: float,
    bar_ret_pct: float,
    window_ret_pct: float,
    daily_change_pct: float | None,
) -> int:
    if label == "1D" and daily_change_pct is not None:
        if (daily_change_pct >= 0.20 and last_c >= vwap_ref * 0.997) or daily_change_pct >= 0.50:
            return 1
        if (daily_change_pct <= -0.20 and last_c <= vwap_ref * 1.003) or daily_change_pct <= -0.50:
            return -1
        return 0
    if (
        (last_c >= vwap_ref or last_c >= ema_fast)
        and (bar_ret_pct >= 0.03 or window_ret_pct >= 0.05 or last_c > ema_fast >= ema_slow)
        and not (last_c < vwap_ref and bar_ret_pct < -0.05)
    ):
        return 1
    if (
        (last_c <= vwap_ref or last_c <= ema_fast)
        and (bar_ret_pct <= -0.03 or window_ret_pct <= -0.05 or last_c < ema_fast <= ema_slow)
        and not (last_c > vwap_ref and bar_ret_pct > 0.05)
    ):
        return -1
    return 0


def compute_causal_multi_interval_indicators(
    bars: Sequence[Any],
    *,
    cutoff_utc: datetime | None = None,
    daily_change_pct: float | None = None,
    prev_close: float | None = None,
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    """Resample 1m bars causally (`1m/5m/15m/1h/1D`) via Polars + ml4t-engineer."""
    from ml4t.engineer import compute_features

    rows: list[dict[str, Any]] = []
    for b in bars:
        ts = _ga(b, "timestamp")
        if ts is None:
            continue
        if isinstance(ts, datetime) and ts.tzinfo is None:
            ts = ts.replace(tzinfo=UTC)
        if cutoff_utc is not None and isinstance(ts, datetime) and ts > cutoff_utc:
            continue
        cl = _f(_ga(b, "close"), 0.0)
        if cl <= 0.0:
            continue
        op = _f(_ga(b, "open"), cl) or cl
        hi = _f(_ga(b, "high"), cl) or cl
        lo = _f(_ga(b, "low"), cl) or cl
        vo = max(0.0, _f(_ga(b, "volume"), 0.0))
        rows.append(
            {
                "timestamp": ts.astimezone(UTC) if isinstance(ts, datetime) else ts,
                "open": op,
                "high": max(hi, op, cl),
                "low": min(lo, op, cl),
                "close": cl,
                "volume": vo,
            }
        )

    eff_daily_chg = _safe_finite(daily_change_pct)
    if not rows:
        fallback_vote = (
            1
            if (eff_daily_chg is not None and eff_daily_chg >= 0.25)
            else (-1 if (eff_daily_chg is not None and eff_daily_chg <= -0.25) else 0)
        )
        per_iv = {
            lbl: {
                "bars": 0,
                "close": None,
                "vwap": None,
                "avwap": None,
                "ema_fast": None,
                "ema_slow": None,
                "return_pct": round(eff_daily_chg, 3)
                if (lbl == "1D" and eff_daily_chg is not None)
                else 0.0,
                "trend_vs_vwap_pct": 0.0,
                "trend_vs_avwap_pct": 0.0,
                "volatility_pct": 0.0,
                "rsi": None,
                "roc": None,
                "vote": fallback_vote if lbl == "1D" else 0,
            }
            for lbl, _, _ in MTF_INTERVALS
        }
        return per_iv, {
            "mtf_alignment_score": 50.0,
            "intervals_aligned_long": 1 if fallback_vote == 1 else 0,
            "intervals_aligned_short": 1 if fallback_vote == -1 else 0,
            "per_interval_votes": {lbl: per_iv[lbl]["vote"] for lbl, _, _ in MTF_INTERVALS},
            "recommended_side": (
                "LONG" if fallback_vote == 1 else ("SHORT" if fallback_vote == -1 else "NEUTRAL")
            ),
        }

    df = pl.DataFrame(rows).sort("timestamp")
    last_close = float(df["close"][-1])
    first_open = float(df["open"][0])
    if eff_daily_chg is None and prev_close is not None and prev_close > 0.0:
        eff_daily_chg = ((last_close / prev_close) - 1.0) * 100.0

    # Causal session VWAP & swing-extreme AVWAP strictly over bars <= cutoff_utc.
    cls_list = df["close"].to_list()
    his_list = df["high"].to_list()
    los_list = df["low"].to_list()
    vos_list = df["volume"].to_list()
    tps = [(h + lo + c) / 3.0 for h, lo, c in zip(his_list, los_list, cls_list, strict=True)]
    tot_v = sum(vos_list)
    sess_vwap = (
        sum(tp * v for tp, v in zip(tps, vos_list, strict=True)) / tot_v
        if tot_v > 0.0
        else last_close
    )
    bull_bias = (
        eff_daily_chg
        if eff_daily_chg is not None
        else ((last_close / max(first_open, 1e-6)) - 1.0) * 100.0
    ) >= 0.0
    anchor_idx = (
        min(range(len(los_list)), key=lambda idx: los_list[idx])
        if bull_bias
        else max(range(len(his_list)), key=lambda idx: his_list[idx])
    )
    av_v = sum(vos_list[anchor_idx:])
    avwap = (
        sum(tps[j] * vos_list[j] for j in range(anchor_idx, len(tps))) / av_v
        if av_v > 0.0
        else sess_vwap
    )

    per_iv: dict[str, dict[str, Any]] = {}
    long_wt = 0.0
    short_wt = 0.0
    total_wt = 0.0
    for lbl, every, weight in MTF_INTERVALS:
        agg = (
            df
            if lbl == "1m"
            else df.group_by_dynamic("timestamp", every=every, closed="left", label="left").agg(
                [
                    pl.col("open").first(),
                    pl.col("high").max(),
                    pl.col("low").min(),
                    pl.col("close").last(),
                    pl.col("volume").sum(),
                ]
            )
        )
        agg = agg.with_columns(
            [
                pl.col("close").ewm_mean(span=5, adjust=False).alias("ema_fast"),
                pl.col("close").ewm_mean(span=13, adjust=False).alias("ema_slow"),
            ]
        )
        roc_v: float | None = None
        rsi_v: float | None = None
        natr_v: float | None = None
        if agg.height >= 2:
            try:
                feat = compute_features(
                    agg.select(["timestamp", "open", "high", "low", "close", "volume"]),
                    ["roc", "rsi", "natr"],
                    timestamp_col="timestamp",
                    assume_sorted=True,
                    calendar=None,
                )
                feat_df = feat.collect() if isinstance(feat, pl.LazyFrame) else feat
                last_f = feat_df.tail(1).to_dicts()[0]
                roc_v = _safe_finite(last_f.get("roc"))
                rsi_v = _safe_finite(last_f.get("rsi"))
                natr_v = _safe_finite(last_f.get("natr"))
            except (ValueError, TypeError, RuntimeError):
                roc_v, rsi_v, natr_v = None, None, None

        n_iv = agg.height
        c_last = float(agg["close"][-1])
        o_last = float(agg["open"][-1])
        h_last = float(agg["high"][-1])
        l_last = float(agg["low"][-1])
        ema_f = float(agg["ema_fast"][-1])
        ema_s = float(agg["ema_slow"][-1])
        prev_c_iv = float(agg["close"][-2]) if n_iv >= 2 else o_last
        bar_ret = ((c_last / max(prev_c_iv, 1e-6)) - 1.0) * 100.0
        win_base = float(agg["open"][max(0, n_iv - 6)])
        win_ret = ((c_last / max(win_base, 1e-6)) - 1.0) * 100.0
        vol_pct = (
            natr_v
            if (natr_v is not None and natr_v > 0.0)
            else ((h_last - l_last) / max(c_last, 1e-6)) * 100.0
        )
        eff_ret = (
            eff_daily_chg
            if (lbl == "1D" and eff_daily_chg is not None)
            else (win_ret if lbl in {"1m", "5m"} and n_iv >= 2 else bar_ret)
        )
        vote = _compute_interval_vote(
            label=lbl,
            last_c=c_last,
            vwap_ref=sess_vwap,
            ema_fast=ema_f,
            ema_slow=ema_s,
            bar_ret_pct=bar_ret,
            window_ret_pct=win_ret,
            daily_change_pct=eff_daily_chg,
        )
        if vote == 1:
            long_wt += weight
        elif vote == -1:
            short_wt += weight
        total_wt += weight
        per_iv[lbl] = {
            "bars": int(n_iv),
            "close": round(c_last, 4),
            "vwap": round(sess_vwap, 4),
            "avwap": round(avwap, 4),
            "ema_fast": round(ema_f, 4),
            "ema_slow": round(ema_s, 4),
            "return_pct": round(eff_ret, 3),
            "trend_vs_vwap_pct": round(((c_last / max(sess_vwap, 1e-6)) - 1.0) * 100.0, 3),
            "trend_vs_avwap_pct": round(((c_last / max(avwap, 1e-6)) - 1.0) * 100.0, 3),
            "volatility_pct": round(vol_pct, 3),
            "rsi": round(rsi_v, 2) if rsi_v is not None else None,
            "roc": round(roc_v, 3) if roc_v is not None else None,
            "vote": vote,
        }

    aligned_long = sum(1 for v in per_iv.values() if v["vote"] == 1)
    aligned_short = sum(1 for v in per_iv.values() if v["vote"] == -1)
    net_score = round(50.0 + ((long_wt - short_wt) / max(total_wt, 1.0)) * 50.0, 2)
    rec_side = (
        "LONG"
        if long_wt > short_wt + 10.0
        else ("SHORT" if short_wt > long_wt + 10.0 else "NEUTRAL")
    )
    return per_iv, {
        "mtf_alignment_score": net_score,
        "intervals_aligned_long": aligned_long,
        "intervals_aligned_short": aligned_short,
        "per_interval_votes": {lbl: per_iv[lbl]["vote"] for lbl, _, _ in MTF_INTERVALS},
        "recommended_side": rec_side,
    }


def compute_market_indicator_mtf_sync(
    bars_map: Mapping[str, Sequence[Any]],
    *,
    cutoff_utc: datetime | None,
    daily_pcts: Mapping[str, float | None],
    prev_closes: Mapping[str, float] | None = None,
    vix_proxy_daily_pct: float | None = None,
) -> dict[str, Any]:
    """Compute synchronized `1m/5m/15m/1h/1D` matrix across SPY/QQQ/SOXX/RSP + VIXY."""
    per_benchmark: dict[str, dict[str, dict[str, Any]]] = {}
    active_bms: list[str] = []
    for bm in EQUITY_BENCHMARKS:
        bm_bars = bars_map.get(bm) or ()
        d_pct = daily_pcts.get(bm)
        if not bm_bars and d_pct is None:
            continue
        active_bms.append(bm)
        pc = (prev_closes or {}).get(bm)
        per_iv, _ = compute_causal_multi_interval_indicators(
            bm_bars, cutoff_utc=cutoff_utc, daily_change_pct=d_pct, prev_close=pc
        )
        per_benchmark[bm] = per_iv

    per_interval: dict[str, dict[str, Any]] = {}
    long_bias = 0.0
    short_bias = 0.0
    total_wt = 0.0
    for lbl, _, weight in MTF_INTERVALS:
        votes: list[int] = []
        rets: list[float] = []
        for bm in active_bms:
            iv_rec = per_benchmark[bm][lbl]
            votes.append(int(iv_rec["vote"]))
            if iv_rec.get("return_pct") is not None:
                rets.append(float(iv_rec["return_pct"]))
        avg_ret = round(sum(rets) / len(rets), 3) if rets else 0.0
        if votes:
            bull_n = sum(1 for v in votes if v == 1)
            bear_n = sum(1 for v in votes if v == -1)
            if min(votes) >= 0 and (bull_n > len(votes) / 2 or avg_ret >= 0.15):
                cons = 1
            elif max(votes) <= 0 and (bear_n > len(votes) / 2 or avg_ret <= -0.15):
                cons = -1
            else:
                cons = 0
        else:
            cons = 0
        total_wt += weight
        if cons == 1:
            long_bias += weight
        elif cons == -1:
            short_bias += weight
        per_interval[lbl] = {
            "consensus_vote": cons,
            "avg_return_pct": avg_ret,
            "benchmark_votes": {bm: per_benchmark[bm][lbl]["vote"] for bm in active_bms},
        }

    vix_adj_long = 8.0 if (vix_proxy_daily_pct is not None and vix_proxy_daily_pct <= -1.0) else 0.0
    vix_adj_short = 8.0 if (vix_proxy_daily_pct is not None and vix_proxy_daily_pct >= 2.0) else 0.0
    long_bias_score = round(min(100.0, (long_bias / max(total_wt, 1.0)) * 92.0 + vix_adj_long), 2)
    short_bias_score = round(
        min(100.0, (short_bias / max(total_wt, 1.0)) * 92.0 + vix_adj_short), 2
    )

    v_1d = per_interval["1D"]["consensus_vote"]
    v_1h = per_interval["1h"]["consensus_vote"]
    v_15m = per_interval["15m"]["consensus_vote"]
    v_5m = per_interval["5m"]["consensus_vote"]
    v_1m = per_interval["1m"]["consensus_vote"]
    core_daily = [daily_pcts.get(bm) for bm in CORE_REGIME_BENCHMARKS]
    all_core_daily_green = all(v is not None and v > 0.0 for v in core_daily)
    all_core_daily_red = all(v is not None and v < 0.0 for v in core_daily)

    if (v_1d == 1 or all_core_daily_green) and (v_1h >= 0 or v_15m >= 0):
        if v_1m < 0 or v_5m < 0:
            sync_state = "PULLBACK_LONG_DIP"
        elif v_1h == 1 or v_15m == 1 or long_bias_score >= 65.0:
            sync_state = "STRONG_LONG"
        else:
            sync_state = (
                "PULLBACK_LONG_DIP" if long_bias_score > short_bias_score else "BALANCED_ROTATION"
            )
    elif (v_1d == -1 or all_core_daily_red) and (v_1h <= 0 or v_15m <= 0):
        if v_1m > 0 or v_5m > 0:
            sync_state = "BOUNCE_SHORT_FADE"
        elif v_1h == -1 or v_15m == -1 or short_bias_score >= 65.0:
            sync_state = "STRONG_SHORT"
        else:
            sync_state = (
                "BOUNCE_SHORT_FADE" if short_bias_score > long_bias_score else "BALANCED_ROTATION"
            )
    elif long_bias_score >= 65.0 and short_bias_score < 25.0:
        sync_state = "STRONG_LONG"
    elif short_bias_score >= 65.0 and long_bias_score < 25.0:
        sync_state = "STRONG_SHORT"
    else:
        sync_state = "BALANCED_ROTATION"

    return {
        "schema_version": "tier0.market-indicator-mtf-sync.v1",
        "benchmarks_evaluated": active_bms,
        "vix_proxy_symbol": VIX_PROXY_SYMBOL,
        "vix_proxy_daily_pct": vix_proxy_daily_pct,
        "benchmark_daily_pct": {bm: daily_pcts.get(bm) for bm in EQUITY_BENCHMARKS},
        "per_interval": per_interval,
        "per_benchmark": per_benchmark,
        "long_bias_score": long_bias_score,
        "short_bias_score": short_bias_score,
        "mtf_sync_state": sync_state,
    }


def load_historical_edge_bridge(
    parquet_path: Path | None = None,
    calibration_manifest_path: Path | None = None,
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    """Read-only calibration and pre-wall summary bridge.

    Rows are labeled `playback_provenance="FROZEN_PREWALL_ADR0040_0044"` (legacy
    `prewall_cutoff_iso <= 2026-10-15`), never strict FIT (`<= STRICT_FIT_CUTOFF_ISO`).
    """
    eff_pq = parquet_path if parquet_path is not None else DEFAULT_PERSYMBOL_SUMMARY_PARQUET
    eff_cal = (
        calibration_manifest_path
        if calibration_manifest_path is not None
        else (
            DEFAULT_HISTORICAL_CALIBRATION_MANIFEST
            if DEFAULT_HISTORICAL_CALIBRATION_MANIFEST.is_file()
            else DEFAULT_PREWALL_CALIBRATION_MANIFEST
        )
    )
    cal_trails: dict[str, float] = {}
    cal_profiles: dict[str, dict[str, Any]] = {}
    cal_loaded = False
    cal_rejected_reason: str | None = None
    if eff_cal.is_file():
        try:
            cal_doc = json.loads(eff_cal.read_text(encoding="utf-8"))
            if isinstance(cal_doc, Mapping):
                ok_cal, _, reject_reason = _validate_strict_fit_manifest(
                    cal_doc,
                    cutoff_fields=_calibration_cutoff_fields(cal_doc),
                    require_split_bounds=False,
                )
                if ok_cal:
                    cal_trails = _extract_symbol_min_trails(cal_doc)
                    raw_profs = cal_doc.get("per_symbol_indicator_interval_profiles")
                    if isinstance(raw_profs, Mapping):
                        cal_profiles = {
                            str(k).strip().upper(): dict(v)
                            for k, v in raw_profs.items()
                            if isinstance(v, Mapping)
                        }
                    cal_loaded = True
                else:
                    cal_rejected_reason = reject_reason or "invalid_or_postwall_date:missing"
                    logging.getLogger(__name__).warning(
                        "historical_edge_bridge calibration rejected (%s): path=%s",
                        cal_rejected_reason,
                        eff_cal,
                    )
            else:
                cal_rejected_reason = "non_object_manifest"
                logging.getLogger(__name__).warning(
                    "historical_edge_bridge calibration rejected (%s): path=%s",
                    cal_rejected_reason,
                    eff_cal,
                )
        except (OSError, ValueError, TypeError):
            cal_loaded = False
            cal_rejected_reason = "unreadable_or_invalid_json"

    by_sym: dict[str, dict[str, Any]] = {}
    pq_exists = eff_pq.is_file()
    if pq_exists:
        try:
            df = pl.read_parquet(eff_pq)
            if "sim_prewall_only" in df.columns:
                df = df.filter(pl.col("sim_prewall_only").fill_null(False))
            for row in df.to_dicts():
                sym = str(row.get("symbol") or "").strip().upper()
                if not sym:
                    continue
                win_rate = _safe_finite(row.get("sim_nautilus_60d_win_rate"))
                if win_rate is None:
                    win_rate = _safe_finite(row.get("sim_win_rate"))
                pf = _safe_finite(row.get("sim_nautilus_60d_profit_factor"))
                if pf is None:
                    pf = _safe_finite(row.get("sim_profit_factor"))
                sharpe = _safe_finite(row.get("historical_sharpe")) or _safe_finite(
                    row.get("sharpe")
                )
                if sharpe is None and pf is not None:
                    wr_v = win_rate if win_rate is not None else 0.5
                    sharpe = round(
                        min(4.0, max(-4.0, math.log(max(0.05, pf)) * 1.5 + (wr_v - 0.5) * 2.0)),
                        3,
                    )
                if cal_loaded and cal_rejected_reason is None:
                    min_trail = cal_trails.get(sym) or _safe_finite(row.get("rth_min_trailing_pct"))
                else:
                    min_trail = None
                if min_trail is not None and min_trail > float(rk.MAX_STOP_LOSS_PCT):
                    min_trail = float(rk.MAX_STOP_LOSS_PCT)
                raw_tc = row.get("sim_trades_count")
                if raw_tc is None:
                    raw_tc = row.get("historical_trade_count")
                if raw_tc is None:
                    raw_tc = row.get("trades_count")
                if raw_tc is None:
                    raw_tc = row.get("n_trades")
                if raw_tc is None:
                    raw_tc = row.get("trade_count")
                trade_count: int | None = None
                if raw_tc is not None and not isinstance(raw_tc, bool):
                    tc_f = _safe_finite(raw_tc)
                    if tc_f is not None and tc_f >= 0.0:
                        trade_count = int(tc_f)
                prof_cal = cal_profiles.get(sym) or {}
                cal_cat = str(prof_cal.get("category") or row.get("category") or "").strip() or None
                # Item 785: PROVEN/NEGATIVE edge tiers need >= 8 historical trades of evidence;
                # thinner (or unknown) samples stay MIXED/NEUTRAL instead of a decisive tier.
                tc_sufficient = trade_count is not None and trade_count >= MIN_EDGE_TIER_TRADE_COUNT
                if (
                    tc_sufficient
                    and pf is not None
                    and pf >= 1.2
                    and (win_rate is None or win_rate >= 0.5)
                ):
                    edge_tier = "PROVEN_POSITIVE_EDGE"
                elif win_rate is not None and win_rate >= 0.45:
                    edge_tier = "MIXED_POSITIVE_WINRATE"
                elif tc_sufficient and pf is not None and pf < 0.8:
                    edge_tier = "NEGATIVE_PREWALL_EDGE"
                else:
                    edge_tier = "NEUTRAL_PREWALL_EDGE"
                by_sym[sym] = {
                    "prewall_cutoff_iso": PREWALL_PIT_WALL_DATE,
                    "historical_sharpe": round(sharpe, 3) if sharpe is not None else None,
                    "historical_win_rate": round(win_rate, 4) if win_rate is not None else None,
                    "historical_profit_factor": round(pf, 4) if pf is not None else None,
                    "historical_trade_count": trade_count,
                    "calibrated_category": cal_cat,
                    "calibrated_min_trailing_pct": round(min_trail, 6)
                    if min_trail is not None
                    else None,
                    "historical_edge_tier": edge_tier,
                    "playback_provenance": PLAYBACK_PROVENANCE_FROZEN_PREWALL,
                }
        except (OSError, ValueError, TypeError, RuntimeError):
            pq_exists = False

    for sym, min_tr in cal_trails.items():
        if sym not in by_sym:
            prof_cal = cal_profiles.get(sym) or {}
            by_sym[sym] = {
                "prewall_cutoff_iso": PREWALL_PIT_WALL_DATE,
                "historical_sharpe": None,
                "historical_win_rate": None,
                "historical_profit_factor": None,
                "historical_trade_count": None,
                "calibrated_category": str(prof_cal.get("category") or "").strip() or None,
                "calibrated_min_trailing_pct": round(min_tr, 6),
                "historical_edge_tier": "CALIBRATED_ONLY",
                "playback_provenance": PLAYBACK_PROVENANCE_FROZEN_PREWALL,
            }

    provenance: dict[str, Any] = {
        "prewall_cutoff_iso": PREWALL_PIT_WALL_DATE,
        "playback_provenance": PLAYBACK_PROVENANCE_FROZEN_PREWALL,
        "pit_safe": True,
        "source_parquet": str(eff_pq),
        "parquet_exists": pq_exists,
        "source_calibration_manifest": str(eff_cal),
        "calibration_loaded": cal_loaded,
        "symbols_enriched_count": len(by_sym),
    }
    if cal_rejected_reason is not None:
        provenance["calibration_rejected_reason"] = cal_rejected_reason
    return by_sym, provenance


def _paper_farm_early_helpers() -> tuple[Any, Any, Any]:
    """Lazily import early-opportunity helpers from paper_farm to avoid import cycles."""
    from tier0_sota.live.paper_farm import (
        _effective_liquidity_dollar_vol,
        is_early_stage_explosive_runner,
        is_large_cap_opening_spike,
    )

    return (
        _effective_liquidity_dollar_vol,
        is_large_cap_opening_spike,
        is_early_stage_explosive_runner,
    )


def _calibration_gate_unavailable(
    reason: str,
    *,
    evidence_matches_pin: bool | None,
    observed_sha256: str | None,
    diagnostic: str,
) -> dict[str, Any]:
    return {
        "status": "UNAVAILABLE",
        "reason": reason,
        "evidence_matches_pin": evidence_matches_pin,
        "observed_sha256": observed_sha256,
        "diagnostic": diagnostic,
        "sides": {
            side: {
                "status": "UNAVAILABLE",
                "reason": reason,
                "evidence_id": None,
                "evidence_sha256": None,
                "data_cutoff_date": None,
                "qualified_count": None,
                "cohort_count": None,
            }
            for side in ("LONG", "SHORT")
        },
        "qualified_by_side": {"LONG": False, "SHORT": False},
        "abstain_by_side": {"LONG": True, "SHORT": True},
    }


def _resolve_calibration_pin_inputs(
    *,
    calibration_pin: Mapping[str, Any] | None = None,
    calibration_raw_bytes: bytes | None = None,
    calibration_pin_path: Path | None = None,
    calibration_expected_sha256: str | None = None,
    allow_env: bool = False,
) -> tuple[Mapping[str, Any] | None, bytes | None, str | None, str | None]:
    """Resolve explicit or env-configured calibration pin inputs fail-closed.

    Returns ``(pin_payload, raw_bytes, expected_sha256, file_error_diagnostic)``.
    Never reads an unpinned file without an explicit SHA-256 pin; unreadable or non-regular
    files return an explicit error diagnostic so the gate fails closed.
    """
    eff_path = calibration_pin_path
    eff_sha = (
        calibration_expected_sha256.strip().lower()
        if isinstance(calibration_expected_sha256, str) and calibration_expected_sha256.strip()
        else calibration_expected_sha256
    )
    if allow_env:
        if calibration_pin is None and calibration_raw_bytes is None and eff_path is None:
            raw_env_path = os.environ.get(CALIBRATION_PIN_PATH_ENV, "").strip()
            if raw_env_path:
                eff_path = Path(raw_env_path)
        if eff_sha is None:
            raw_env_sha = os.environ.get(CALIBRATION_PIN_SHA256_ENV, "").strip().lower()
            if raw_env_sha:
                eff_sha = raw_env_sha

    raw_bytes = calibration_raw_bytes
    if raw_bytes is None and eff_path is not None:
        if not isinstance(eff_sha, str) or not is_valid_sha256_hex(eff_sha):
            return calibration_pin, None, eff_sha, "CALIBRATION_PIN_SHA256_MISSING"
        open_flags = (
            os.O_RDONLY
            | getattr(os, "O_NONBLOCK", 0)
            | getattr(os, "O_NOFOLLOW", 0)
            | getattr(os, "O_CLOEXEC", 0)
            | getattr(os, "O_BINARY", 0)
        )
        try:
            fd = os.open(os.fspath(eff_path), open_flags)
        except FileNotFoundError:
            return calibration_pin, None, eff_sha, "CALIBRATION_PIN_FILE_MISSING"
        except OSError:
            try:
                st_probe = eff_path.lstat()
                if stat.S_ISLNK(st_probe.st_mode):
                    return calibration_pin, None, eff_sha, "CALIBRATION_PIN_NOT_REGULAR_FILE"
            except OSError:
                pass
            return calibration_pin, None, eff_sha, "CALIBRATION_PIN_FILE_UNREADABLE"
        try:
            f_st = os.fstat(fd)
            if not stat.S_ISREG(f_st.st_mode):
                return calibration_pin, None, eff_sha, "CALIBRATION_PIN_NOT_REGULAR_FILE"
            max_bytes = 4 * 1024 * 1024
            if f_st.st_size > max_bytes:
                return calibration_pin, None, eff_sha, "CALIBRATION_PIN_FILE_TOO_LARGE"
            with os.fdopen(fd, "rb") as fh:
                fd = -1
                data = fh.read(max_bytes + 1)
            if len(data) > max_bytes:
                return calibration_pin, None, eff_sha, "CALIBRATION_PIN_FILE_TOO_LARGE"
            raw_bytes = data
        except OSError:
            return calibration_pin, None, eff_sha, "CALIBRATION_PIN_FILE_UNREADABLE"
        finally:
            if fd >= 0:
                os.close(fd)

    return calibration_pin, raw_bytes, eff_sha, None


def _evaluate_scanner_calibration_gate(
    *,
    calibration_pin: Mapping[str, Any] | None = None,
    calibration_raw_bytes: bytes | None = None,
    calibration_pin_path: Path | None = None,
    calibration_expected_sha256: str | None = None,
    calibration_expected_cohort_ids_by_side: Mapping[str, Sequence[str]] | None = None,
    as_of_utc: str,
    allow_rolling_postwall: bool = False,
    allow_env: bool = False,
) -> dict[str, Any]:
    """Verify calibration evidence + SHA-256 pin with strict <= 2026-10-15 pre-wall isolation."""
    pin_payload, raw_bytes, expected_sha256, file_err = _resolve_calibration_pin_inputs(
        calibration_pin=calibration_pin,
        calibration_raw_bytes=calibration_raw_bytes,
        calibration_pin_path=calibration_pin_path,
        calibration_expected_sha256=calibration_expected_sha256,
        allow_env=allow_env,
    )
    if file_err is not None:
        return _calibration_gate_unavailable(
            "CALIBRATION_EVIDENCE_INVALID",
            evidence_matches_pin=False if expected_sha256 is not None else None,
            observed_sha256=None,
            diagnostic=file_err,
        )

    gate = evaluate_calibration_pin(
        pin_payload,
        raw_bytes=raw_bytes,
        expected_sha256=expected_sha256,
        expected_cohort_ids_by_side=calibration_expected_cohort_ids_by_side,
        as_of_utc=as_of_utc,
    )
    if gate.get("status") != "AVAILABLE":
        return gate

    # Enforce strict <= 2026-10-15 pre-wall isolation on BOTH data_cutoff_date AND actual
    # fit_end_exclusive_utc/cutoff_utc unless explicitly enabled (strict bool True) in Dec 2026+.
    as_of_dt = _parse_utc_iso_opt(as_of_utc)
    raw_sides = gate.get("sides")
    sides_map: Mapping[str, Any] = raw_sides if isinstance(raw_sides, Mapping) else {}
    cutoff_dates = [
        str(side_obj.get("data_cutoff_date") or "").strip()
        for side_obj in sides_map.values()
        if isinstance(side_obj, Mapping) and str(side_obj.get("data_cutoff_date") or "").strip()
    ]
    max_cutoff_date = max(cutoff_dates) if cutoff_dates else ""
    parsed_payload: Mapping[str, Any] | None = None
    if raw_bytes is not None:
        try:
            loaded = json.loads(raw_bytes.decode("utf-8"))
            if isinstance(loaded, Mapping):
                parsed_payload = loaded
        except (UnicodeDecodeError, ValueError):
            parsed_payload = None
    elif isinstance(pin_payload, Mapping):
        parsed_payload = pin_payload
    has_fit_end = isinstance(parsed_payload, Mapping) and "fit_end_exclusive_utc" in parsed_payload
    has_cutoff_alias = isinstance(parsed_payload, Mapping) and "cutoff_utc" in parsed_payload
    fit_end_dt = (
        _parse_utc_iso_opt(parsed_payload.get("fit_end_exclusive_utc"))
        if has_fit_end and isinstance(parsed_payload, Mapping)
        else None
    )
    cutoff_alias_dt = (
        _parse_utc_iso_opt(parsed_payload.get("cutoff_utc"))
        if has_cutoff_alias and isinstance(parsed_payload, Mapping)
        else None
    )
    if (has_fit_end and fit_end_dt is None) or (has_cutoff_alias and cutoff_alias_dt is None):
        return _calibration_gate_unavailable(
            "CALIBRATION_EVIDENCE_INVALID",
            evidence_matches_pin=gate.get("evidence_matches_pin"),
            observed_sha256=gate.get("observed_sha256"),
            diagnostic="CALIBRATION_CUTOFF_METADATA_INVALID",
        )
    if fit_end_dt is not None and cutoff_alias_dt is not None and fit_end_dt != cutoff_alias_dt:
        return _calibration_gate_unavailable(
            "CALIBRATION_EVIDENCE_INVALID",
            evidence_matches_pin=gate.get("evidence_matches_pin"),
            observed_sha256=gate.get("observed_sha256"),
            diagnostic="CALIBRATION_CUTOFF_ALIAS_CONFLICT",
        )
    eff_fit_end_dt = fit_end_dt if fit_end_dt is not None else cutoff_alias_dt
    try:
        cutoff_day = date.fromisoformat(max_cutoff_date) if max_cutoff_date else None
    except ValueError:
        cutoff_day = None
    if cutoff_day is None or eff_fit_end_dt is None:
        return _calibration_gate_unavailable(
            "CALIBRATION_EVIDENCE_INVALID",
            evidence_matches_pin=gate.get("evidence_matches_pin"),
            observed_sha256=gate.get("observed_sha256"),
            diagnostic="CALIBRATION_CUTOFF_METADATA_INVALID",
        )
    max_consistent_fit_end = datetime(
        cutoff_day.year, cutoff_day.month, cutoff_day.day, tzinfo=UTC
    ) + timedelta(days=1)
    if eff_fit_end_dt > max_consistent_fit_end:
        return _calibration_gate_unavailable(
            "CALIBRATION_EVIDENCE_INVALID",
            evidence_matches_pin=gate.get("evidence_matches_pin"),
            observed_sha256=gate.get("observed_sha256"),
            diagnostic="CALIBRATION_CUTOFF_FIT_END_INCONSISTENT",
        )
    in_prewall_replay = as_of_dt is None or as_of_dt < _SEALED_HOLDOUT_END_EXCLUSIVE_UTC
    in_sealed_holdout_cutoff = (
        STRICT_FIT_CUTOFF_ISO < max_cutoff_date <= PREWALL_PIT_WALL_DATE
        or _PREWALL_FIT_END_EXCLUSIVE_MAX_UTC < eff_fit_end_dt <= _SEALED_HOLDOUT_END_EXCLUSIVE_UTC
    )
    if in_sealed_holdout_cutoff:
        return _calibration_gate_unavailable(
            "CALIBRATION_EVIDENCE_INVALID",
            evidence_matches_pin=gate.get("evidence_matches_pin"),
            observed_sha256=gate.get("observed_sha256"),
            diagnostic="POST_PREWALL_CUTOFF_VIOLATION",
        )
    rolling_eligible = (
        allow_rolling_postwall is True
        and not in_prewall_replay
        and as_of_dt is not None
        and as_of_dt >= _PROSPECTIVE_ROLLING_MIN_UTC
    )
    if (
        max_cutoff_date > STRICT_FIT_CUTOFF_ISO
        or eff_fit_end_dt > _PREWALL_FIT_END_EXCLUSIVE_MAX_UTC
    ) and not rolling_eligible:
        return _calibration_gate_unavailable(
            "CALIBRATION_EVIDENCE_INVALID",
            evidence_matches_pin=gate.get("evidence_matches_pin"),
            observed_sha256=gate.get("observed_sha256"),
            diagnostic="POST_PREWALL_CUTOFF_VIOLATION",
        )
    return gate


def _shared_scan_copy(value: Any) -> Any:
    """Project PAPER-only metadata out of independent files and nested shared pools."""
    if isinstance(value, dict):
        return {k: _shared_scan_copy(v) for k, v in value.items() if k != PAPER_POLICY_OBSERVATION}
    if isinstance(value, list):
        return [_shared_scan_copy(v) for v in value]
    return value


def classify_symbol_liquidity_quality(
    meta: Mapping[str, Any],
    *,
    manifest_dir: Path | None = None,
    lane_account: str | None = None,
    side: str | None = None,
    policy_snapshot: CompoundingFeedbackPolicySnapshot | None = None,
    environment: Literal["PAPER", "LIVE", "SIM"] | None = None,
) -> tuple[str, float, bool]:
    """Classify symbol into TIER_1/TIER_2/TIER_3 (`risk`/sizing invariant parity with Track 12A).

    `environment="PAPER"` (Item 785 Dec 8 feedback pass-through) records a feedback-gate
    quarantine and SEC dilution flags as observational metadata only, so TIER_1/TIER_2 stays
    intact; LIVE/`None` keeps the strict fail-closed demotion to TIER_3 unchanged.
    """
    eff_dvol_fn, opening_spike_fn, _ = _paper_farm_early_helpers()
    sym = str(meta.get("symbol") or "").strip().upper()
    raw_policy = meta.get("compounding_feedback_policy")
    policy_override = raw_policy if isinstance(raw_policy, Mapping) else None
    eff_lane = lane_account or (str(meta.get("lane_account") or "").strip() or None)
    scoped_side = paper_side(side, meta.get("side"))
    if environment == "PAPER":
        eff_side: str | None = (
            scoped_side
            if scoped_side in {"UNKNOWN", "CONFLICT"}
            else (side or (str(meta.get("side") or "").strip() or None))
        )
    elif scoped_side == "CONFLICT":
        # Preserve CONFLICT explicitly so directional quarantine fails closed.
        eff_side = "CONFLICT"
    else:
        eff_side = (
            (side or (str(meta.get("side") or "").strip() or None))
            if scoped_side in {"LONG", "SHORT"}
            else None
        )
    if manifest_dir is not None or policy_override is not None or policy_snapshot is not None:
        gate = evaluate_symbol_feedback_gate(
            manifest_dir,
            sym,
            lane_account=eff_lane,
            side=eff_side,
            policy_override=policy_override,
            policy_snapshot=policy_snapshot,
            environment=environment,
        )
        if gate.get("allowed") is not True:
            return "TIER_3_SMALL_CAP_OR_WIDE_SPREAD", 0.15, True
    px = _safe_finite(
        next(
            (
                meta.get(k)
                for k in ("last_price", "price", "trigger_price", "entry_price", "entry_ref_price")
                if meta.get(k) is not None
            ),
            None,
        )
    )
    eff_dvol_dec = eff_dvol_fn(meta)
    dollar_vol = (
        float(eff_dvol_dec) if eff_dvol_dec is not None else _safe_finite(meta.get("dollar_vol"))
    )
    if dollar_vol is None:
        dvol_m = _safe_finite(meta.get("cum_dollar_volume_m") or meta.get("dollar_volume_m"))
        if dvol_m is not None:
            dollar_vol = dvol_m * 1_000_000.0
    spread_bps = _safe_finite(meta.get("spread_bps"))
    raw_hc = meta.get("historical_context")
    hist_tier = str(
        meta.get("historical_edge_tier")
        or (raw_hc.get("historical_edge_tier") if isinstance(raw_hc, Mapping) else "")
        or ""
    ).strip()
    adverse_watch = bool(
        meta.get("adverse_selection_watch") or meta.get("adverse_selection_blocked")
    )
    neg_edge = hist_tier == "NEGATIVE_PREWALL_EDGE" or bool(meta.get("negative_prewall_edge"))
    opening_spike = bool(opening_spike_fn(meta))
    liq_label = str(meta.get("liquidity_tier") or "").strip().upper()
    is_flagship_or_lc = bool(
        meta.get("is_flagship_liquid")
        or sym in FLAGSHIP_LIQUID_SYMBOLS
        or liq_label in {"FLAGSHIP_LIQUID", "LARGE_CAP_LIQUID"}
    )
    if (
        adverse_watch
        or (neg_edge and not opening_spike)
        or px is None
        or px < 10.0
        or dollar_vol is None
        or dollar_vol < 15_000_000.0
        or (spread_bps is not None and spread_bps > 18.0)
    ):
        return "TIER_3_SMALL_CAP_OR_WIDE_SPREAD", 0.15, True
    if (
        not neg_edge
        and px >= 20.0
        and dollar_vol >= 100_000_000.0
        and (spread_bps is None or spread_bps <= 8.0)
        and (is_flagship_or_lc or dollar_vol >= 100_000_000.0)
    ):
        return "TIER_1_MEGA_FLAGSHIP_LIQUID", 1.00, False
    return "TIER_2_MID_INSTITUTIONAL_LIQUID", 0.65, False


def _decisive_cash_alloc_pct(confidence_tier: str, quality_tier: str) -> float:
    """Map (confidence_tier x symbol_quality_tier) to canonical recommended cash alloc %."""
    if confidence_tier == "DISARMED_FALSE_ALARM":
        return 0.0
    if quality_tier == "TIER_3_SMALL_CAP_OR_WIDE_SPREAD" or confidence_tier == "MICRO_WATCH":
        return 2.0
    if confidence_tier == "DECISIVE_TIER_S":
        return 20.0 if quality_tier == "TIER_1_MEGA_FLAGSHIP_LIQUID" else 12.0
    return 10.0 if quality_tier == "TIER_1_MEGA_FLAGSHIP_LIQUID" else 6.0


def evaluate_decisive_moment_and_quality(
    meta: Mapping[str, Any],
    *,
    mtf_sync: Mapping[str, Any] | None = None,
    side: str | None = None,
    manifest_dir: Path | None = None,
    lane_account: str | None = None,
    policy_snapshot: CompoundingFeedbackPolicySnapshot | None = None,
    environment: Literal["PAPER", "LIVE", "SIM"] | None = None,
    paper_feedback_reporting: bool = False,
) -> dict[str, Any]:
    """Compute canonical Wave 12 decisive confidence score, mode, quality tier, & disarm reasons.

    `environment="PAPER"` threads the Dec 8 PAPER feedback pass-through: a compounding
    feedback quarantine is stamped observationally
    (`compounding_feedback_observational_would_block`) without disarming or demoting
    TIER_1/TIER_2. LIVE/`None` stays strictly fail-closed.
    """
    sym = str(meta.get("symbol") or "").strip().upper()
    raw_policy = meta.get("compounding_feedback_policy")
    policy_override = raw_policy if isinstance(raw_policy, Mapping) else None
    eff_lane = lane_account or (str(meta.get("lane_account") or "").strip() or None)
    chg = _safe_finite(
        meta.get("daily_change_pct")
        if meta.get("daily_change_pct") is not None
        else meta.get("session_move_pct")
    )
    explicit_side_inputs: list[Any] = []
    if side is not None:
        explicit_side_inputs.append(side)
    if "side" in meta:
        explicit_side_inputs.append(meta.get("side"))
    has_explicit_hint = bool(explicit_side_inputs)
    any_malformed_side_input = any(
        (not isinstance(v, str))
        or (v.strip().upper() not in {"BUY", "LONG", "SELL", "SHORT", "SELL_SHORT"})
        for v in explicit_side_inputs
    )
    side_scope = (
        paper_side(*explicit_side_inputs)
        if has_explicit_hint
        else paper_side(side, meta.get("side"))
    )
    explicit_side_invalid = bool(
        has_explicit_hint and (any_malformed_side_input or side_scope not in {"LONG", "SHORT"})
    )
    if explicit_side_invalid and side_scope in {"LONG", "SHORT"}:
        side_scope = "UNKNOWN"

    if side_scope == "LONG":
        eff_side = "BUY"
        feedback_side: str | None = eff_side
    elif side_scope == "SHORT":
        eff_side = "SELL"
        feedback_side = eff_side
    elif side_scope == "CONFLICT":
        eff_side = "CONFLICT"
        feedback_side = "CONFLICT"
    elif has_explicit_hint:
        eff_side = "UNKNOWN"
        feedback_side = "UNKNOWN" if environment == "PAPER" else "CONFLICT"
    else:
        eff_side = "SELL" if (chg is not None and chg < 0.0) else "BUY"
        feedback_side = (
            "UNKNOWN" if environment == "PAPER" else ("SHORT" if eff_side == "SELL" else "LONG")
        )

    # The quality tier and the feedback gate below must judge the same policy: without a
    # caller's scan snapshot, read the persisted policy once here instead of once per gate.
    eff_policy_snapshot = policy_snapshot
    if eff_policy_snapshot is None and policy_override is None and manifest_dir is not None:
        eff_policy_snapshot = snapshot_compounding_feedback_policy(manifest_dir)

    quality_tier, _, _ = classify_symbol_liquidity_quality(
        meta,
        manifest_dir=manifest_dir,
        lane_account=eff_lane,
        side=feedback_side,
        policy_snapshot=eff_policy_snapshot,
        environment=environment,
    )
    dollar_vol = _safe_finite(meta.get("dollar_vol"))
    if dollar_vol is None:
        dvol_m = _safe_finite(meta.get("cum_dollar_volume_m") or meta.get("dollar_volume_m"))
        if dvol_m is not None:
            dollar_vol = dvol_m * 1_000_000.0
    spread_bps = _safe_finite(meta.get("spread_bps"))
    tod_rvol = _safe_finite(
        meta.get("tod_rvol")
        if meta.get("tod_rvol") is not None
        else (
            meta.get("rvol_normalized")
            if meta.get("rvol_normalized") is not None
            else meta.get("rvol")
        )
    )
    vbr = _safe_finite(meta.get("vol_buildup_ratio"))
    hvr = _safe_finite(
        meta.get("hidden_volume_ratio")
        if meta.get("hidden_volume_ratio") is not None
        else meta.get("hidden_vol_ratio")
    )
    trf = _safe_finite(meta.get("darkpool_trf_ratio"))
    raw_hc = meta.get("historical_context")
    hist_ctx: Mapping[str, Any] = raw_hc if isinstance(raw_hc, Mapping) else {}
    hist_tier = str(
        meta.get("historical_edge_tier") or hist_ctx.get("historical_edge_tier") or "UNMAPPED"
    ).strip()

    raw_mtf = meta.get("mtf_summary")
    mtf_map: Mapping[str, Any] = raw_mtf if isinstance(raw_mtf, Mapping) else {}
    raw_mtf_sc = (
        mtf_map.get("mtf_alignment_score")
        if mtf_map.get("mtf_alignment_score") is not None
        else meta.get("mtf_alignment_score")
    )
    mtf_score_raw = _safe_finite(raw_mtf_sc)
    aligned_n_raw = (
        mtf_map.get("intervals_aligned_long")
        if eff_side == "BUY"
        else (mtf_map.get("intervals_aligned_short") if eff_side == "SELL" else None)
    )
    aligned_n = (
        int(aligned_n_raw)
        if isinstance(aligned_n_raw, (int, float)) and not isinstance(aligned_n_raw, bool)
        else None
    )
    has_mtf_votes = mtf_score_raw is not None or aligned_n is not None

    # 1. Multi-Interval (1m/5m/15m/1h/1D) Confluence (0..35)
    if has_mtf_votes:
        dir_mtf_score = (
            (
                mtf_score_raw
                if eff_side == "BUY"
                else ((100.0 - mtf_score_raw) if eff_side == "SELL" else 0.0)
            )
            if mtf_score_raw is not None
            else 50.0
        )
        mtf_pts = min(
            35.0,
            max(0.0, (dir_mtf_score / 100.0) * 20.0 + ((aligned_n or 0) * 3.0)),
        )
    else:
        ta_sc = _safe_finite(meta.get("technical_alignment_score"))
        mtf_pts = min(35.0, max(16.0, (ta_sc or 65.0) * 0.34))

    # 2. Unusual Volume / Velocity / TRF / Climax Inflection (0..25)
    uv_pts = 0.0
    if (tod_rvol or 0.0) >= 2.5:
        uv_pts += 12.0
    elif (tod_rvol or 0.0) >= 1.8:
        uv_pts += 8.0
    elif (tod_rvol or 0.0) >= 1.4:
        uv_pts += 4.0
    if (vbr or 0.0) >= 1.8:
        uv_pts += 6.0
    if (hvr or 0.0) >= 1.8:
        uv_pts += 4.0
    if (trf or 0.0) >= 0.45:
        uv_pts += 5.0
    elif (trf or 0.0) >= 0.35:
        uv_pts += 3.0
    is_climax_reverse = bool(
        meta.get("peak_confirmed")
        or meta.get("oversold_climax_confirmed")
        or str(meta.get("potential_category") or meta.get("setup_signal") or "").upper()
        in {
            "PARABOLIC_PEAK_REVERSAL",
            "OVERSOLD_CLIMAX_REVERSAL",
            "EXHAUSTION_HAMMER",
        }
        or str(meta.get("setup_archetype") or "").upper()
        in {"PEAK_REVERSAL", "EXHAUSTION_HAMMER", "EXTREME_REVERSAL"}
    )
    px = _safe_finite(
        next(
            (
                meta.get(k)
                for k in ("last_price", "price", "trigger_price", "entry_price", "entry_ref_price")
                if meta.get(k) is not None
            ),
            None,
        )
    )
    is_extreme_mover_capture = bool(
        px is not None
        and px >= 10.0
        and dollar_vol is not None
        and dollar_vol >= 25_000_000.0
        and tod_rvol is not None
        and tod_rvol >= 25.0
        and (spread_bps is None or spread_bps <= 300.0)
        and aligned_n is not None
        and aligned_n >= 4
        and hist_tier != "NEGATIVE_PREWALL_EDGE"
    )

    if (
        is_climax_reverse
        or is_extreme_mover_capture
        or (chg is not None and 0.8 <= abs(chg) <= 8.0)
    ):
        uv_pts += 3.0
    if is_extreme_mover_capture:
        uv_pts += 5.0
    uv_pts = min(25.0, uv_pts)

    # 3. Symbol Liquidity Quality + Technical Structure (0..25)
    tier_pts = (
        15.0
        if quality_tier == "TIER_1_MEGA_FLAGSHIP_LIQUID"
        else (10.0 if quality_tier == "TIER_2_MID_INSTITUTIONAL_LIQUID" else 3.0)
    )
    vwap_dist = _safe_finite(meta.get("vwap_dist_pct"))
    avwap_dist = _safe_finite(meta.get("avwap_dist_pct"))
    ta_score = _safe_finite(meta.get("technical_alignment_score"))
    struct_pts = 0.0
    if (
        (vwap_dist is not None and -1.5 <= vwap_dist <= 5.0)
        or (avwap_dist is not None and -1.5 <= avwap_dist <= 5.0)
        or (ta_score is not None and ta_score >= 65.0)
    ):
        struct_pts += 5.0
    elif vwap_dist is None and avwap_dist is None:
        struct_pts += 3.0
    if bool(
        meta.get("avwap_reclaim")
        or meta.get("unusual_volume_buildup")
        or meta.get("first_hint_uv_ignition")
    ):
        struct_pts += 5.0
    elif chg is not None and abs(chg) >= 1.5:
        struct_pts += 3.0
    qual_tech_pts = min(25.0, tier_pts + struct_pts)

    # 4. Macro Sync + Pre-Wall Edge (0..15)
    sync_state = (
        str(
            (mtf_sync or {}).get("mtf_sync_state")
            or mtf_map.get("mtf_sync_state")
            or meta.get("mtf_sync_state")
            or ""
        )
        .strip()
        .upper()
    )
    is_inv = sym in INVERSE_ETF_ANNUAL_EXPENSE_RATES
    sync_pts = 8.0
    if eff_side == "BUY":
        if sync_state in {"STRONG_LONG", "PULLBACK_LONG_DIP"} or (
            is_inv and sync_state in {"STRONG_SHORT", "BOUNCE_SHORT_FADE"}
        ):
            sync_pts = 11.0
        elif (
            sync_state in {"STRONG_SHORT", "BOUNCE_SHORT_FADE"}
            and not is_inv
            and not is_climax_reverse
        ):
            sync_pts = 2.0
    elif eff_side == "SELL":
        if sync_state in {"STRONG_SHORT", "BOUNCE_SHORT_FADE"} or is_climax_reverse:
            sync_pts = 11.0
        elif sync_state == "STRONG_LONG" and not is_climax_reverse:
            sync_pts = 2.0
    else:
        sync_pts = 0.0
    edge_pts = (
        4.0
        if hist_tier == "PROVEN_POSITIVE_EDGE"
        else (
            2.0
            if hist_tier == "MIXED_POSITIVE_WINRATE"
            else (-6.0 if hist_tier == "NEGATIVE_PREWALL_EDGE" else 1.0)
        )
    )
    macro_edge_pts = max(0.0, min(15.0, sync_pts + edge_pts))

    raw_score = round(max(0.0, min(100.0, mtf_pts + uv_pts + qual_tech_pts + macro_edge_pts)), 2)

    _, opening_spike_fn, explosive_runner_fn = _paper_farm_early_helpers()
    opening_spike = (
        False
        if explicit_side_invalid
        else bool(opening_spike_fn(meta, mtf_sync=mtf_sync, side=eff_side))
    )
    explosive_runner = False if explicit_side_invalid else bool(explosive_runner_fn(meta))

    disarm_reasons: list[str] = []
    if explicit_side_invalid:
        disarm_reasons.append(
            "CONFLICTING_EXPLICIT_SIDE" if side_scope == "CONFLICT" else "INVALID_EXPLICIT_SIDE"
        )
    if (
        spread_bps is not None
        and spread_bps > 35.0
        and not explosive_runner
        and not is_extreme_mover_capture
    ):
        disarm_reasons.append(f"WIDE_SPREAD_NOISE({spread_bps:.1f}bps)")
    if dollar_vol is not None and dollar_vol < 5_000_000.0 and not explosive_runner:
        disarm_reasons.append(f"ILLIQUID_DOLLAR_VOL(${dollar_vol / 1_000_000.0:.2f}M)")
    if has_mtf_votes and aligned_n is not None and aligned_n < 2 and not is_climax_reverse:
        disarm_reasons.append(f"MTF_CONFLUENCE_WEAK({aligned_n}/5)")
    counter_regime_blocked = (
        sync_state in {"STRONG_SHORT", "BOUNCE_SHORT_FADE"}
        and eff_side == "BUY"
        and not is_inv
        and not is_climax_reverse
    ) or (sync_state == "STRONG_LONG" and eff_side == "SELL" and not is_climax_reverse)
    if counter_regime_blocked:
        disarm_reasons.append(f"COUNTER_REGIME_NO_EDGE({eff_side}_VS_{sync_state})")
    if hist_tier == "NEGATIVE_PREWALL_EDGE" and not is_climax_reverse and not opening_spike:
        disarm_reasons.append("NEGATIVE_PREWALL_EDGE")
    feedback_gate = evaluate_symbol_feedback_gate(
        manifest_dir,
        sym,
        lane_account=eff_lane,
        side=feedback_side,
        policy_override=policy_override,
        policy_snapshot=eff_policy_snapshot,
        environment=environment,
    )
    if feedback_gate.get("allowed") is not True:
        disarm_reasons.append("COMPOUNDING_BLEED_QUARANTINE")

    hard_disarm = bool(disarm_reasons)
    if (
        explosive_runner
        and (quality_tier == "TIER_3_SMALL_CAP_OR_WIDE_SPREAD" or raw_score < 70.0)
        and not counter_regime_blocked
        and not hard_disarm
    ):
        raw_score = round(max(raw_score, 66.0), 2)
        conf_tier = "MICRO_WATCH"
        setup_mode = "EARLY_RUNNER_SCOUT_SHORT" if eff_side == "SELL" else "EARLY_RUNNER_SCOUT_LONG"
        quality_tier = "TIER_3_SMALL_CAP_OR_WIDE_SPREAD"
    else:
        if hard_disarm and raw_score >= 65.0:
            raw_score = 62.0
        if raw_score < 65.0:
            disarm_reasons.append(f"LOW_DECISIVE_SCORE({raw_score:.1f}<65)")

        if raw_score < 65.0 or hard_disarm:
            conf_tier = "DISARMED_FALSE_ALARM"
            setup_mode = "DISARMED_FALSE_ALARM"
        else:
            conf_tier = (
                "DECISIVE_TIER_S"
                if raw_score >= 85.0
                else ("CONFIDENT_TIER_A" if raw_score >= 70.0 else "MICRO_WATCH")
            )
            if is_climax_reverse:
                setup_mode = (
                    "MTF_DECISIVE_REVERSE_SHORT"
                    if eff_side == "SELL"
                    else "MTF_DECISIVE_REVERSE_LONG"
                )
            elif is_extreme_mover_capture and spread_bps is not None and spread_bps > 35.0:
                setup_mode = (
                    "MTF_CRITICAL_EXTREME_SHORT"
                    if eff_side == "SELL"
                    else "MTF_CRITICAL_EXTREME_LONG"
                )
            else:
                setup_mode = (
                    "MTF_CONFIDENT_MOVER_SHORT"
                    if eff_side == "SELL"
                    else "MTF_CONFIDENT_MOVER_LONG"
                )

    alloc_pct = _decisive_cash_alloc_pct(conf_tier, quality_tier)
    return {
        "decisive_confidence_score": raw_score,
        "confidence_tier": conf_tier,
        "decisive_setup_mode": setup_mode,
        "symbol_quality_tier": quality_tier,
        "recommended_cash_alloc_pct": alloc_pct,
        "early_stage_opportunity": bool(explosive_runner or opening_spike),
        "disarm_reasons": disarm_reasons,
        "compounding_feedback_status": str(feedback_gate["status"]),
        "compounding_notional_multiplier": float(feedback_gate["notional_multiplier"]),
        "compounding_auto_leverage_allowed": bool(feedback_gate["auto_leverage_allowed"]),
        **paper_feedback_policy_tags(
            feedback_gate,
            environment="PAPER"
            if paper_feedback_reporting and environment is None
            else environment,
            lane_account=eff_lane,
            meta=meta,
            stage="scanner",
            side=feedback_side,
            snapshot=eff_policy_snapshot,
            inline=policy_override is not None,
            admitted=False if conf_tier == "DISARMED_FALSE_ALARM" else None,
            hold_reasons=disarm_reasons,
        ),
    } | (
        {
            "compounding_feedback_observational_would_block": bool(
                feedback_gate.get("observational_only") is True
                and feedback_gate.get("would_block") is True
            )
        }
        if environment is not None
        else {}
    )


_PLAYBACK_STAT_KEYS: Final[frozenset[str]] = frozenset(
    {
        "n_ignition_events",
        "early_extreme_volume_events",
        "ignition_events",
        "n_reconcile_events",
        "climax_reverse_events",
        "reconcile_events_n",
        "playback_events_n",
        "playback_event_count",
        "ignition_1r_hit_rate",
        "early_extreme_volume_win_1r",
        "hit_1r_rate",
        "shrunk_hit_1r_rate",
        "ignition_stop_survival_rate",
        "stop_survival_rate",
        "shrunk_rule612_survival_rate",
        "reconcile_reversal_hit_rate",
        "climax_reverse_win_1r",
        "reconcile_rate",
        "shrunk_reconcile_hit_rate",
        "historical_win_rate",
        "playback_confidence",
        "playback_credibility",
        "scarcity_tier",
        "mtf_intervals_available",
        "intervals_available_count",
        "mtf_coverage_ratio",
        "calibrated_min_trailing_pct",
        "max_bar_close_utc",
        "last_included_close_utc",
        "max_observed_bar_close_utc",
        "manifest_max_observed_bar_close_utc",
        "generated_at_utc",
        "as_of_utc",
        "manifest_generated_at_utc",
        "playback_generated_at_utc",
        "prewall_cutoff_iso",
        "prewall_cutoff_date",
    }
)

_PLAYBACK_DERIVED_ENRICHMENT_KEYS: Final[frozenset[str]] = frozenset(
    {
        "symbol_quality_score",
        "playback_event_count",
        "playback_events_n",
        "playback_confidence",
        "playback_scarcity",
        "intervals_available_session",
        "intervals_available_session_median",
        "scarcity_flag",
        "scarcity_penalized",
        "opportunity_confidence",
        "early_extreme_volume_confirmed",
        "recommended_auto_leverage_tier",
        "auto_leverage_max_multiplier",
        "auto_leverage_plan",
    }
)


_INDEPENDENT_FLAT_PLAYBACK_CLOSE_KEYS: Final[tuple[str, ...]] = (
    "manifest_max_observed_bar_close_utc",
    "max_observed_bar_close_utc",
    "last_included_close_utc",
)
_INDEPENDENT_FLAT_PLAYBACK_PUB_KEYS: Final[tuple[str, ...]] = (
    "manifest_generated_at_utc",
    "playback_generated_at_utc",
)


def _strip_derived_playback_enrichment_fields(mapping: Mapping[str, Any]) -> dict[str, Any]:
    """Strip derived playback enrichment outputs so they are recomputed from validated inputs."""
    return {k: v for k, v in mapping.items() if k not in _PLAYBACK_DERIVED_ENRICHMENT_KEYS}


def _has_independent_flat_playback_provenance_as_of(
    mapping: Mapping[str, Any] | None,
    as_of_dt: datetime | None,
    *,
    decision_ts_invalid: bool = False,
) -> bool:
    """Return True iff flat playback carries independent cutoff-validated close & pub timestamps.

    Neither a candidate row's own market-data ``max_bar_close_utc`` nor generic candidate-level
    ``generated_at_utc`` / ``as_of_utc`` timestamps may ever validate flat playback fields; flat
    playback requires an explicit playback-provenanced close timestamp AND playback-provenanced
    publication timestamp (``manifest_generated_at_utc`` / ``playback_generated_at_utc``), both
    strictly parseable UTC timestamps <= ``as_of_dt`` (and close <= pre-wall).
    """
    if decision_ts_invalid or not isinstance(mapping, Mapping) or as_of_dt is None:
        return False
    if not _is_playback_profile_available_as_of(mapping, as_of_dt, require_provenance=True):
        return False
    has_independent_close = any(
        (parsed := _parse_utc_iso_opt(mapping.get(k))) is not None
        and parsed <= as_of_dt
        and parsed.date().isoformat() <= PREWALL_PIT_WALL_DATE
        for k in _INDEPENDENT_FLAT_PLAYBACK_CLOSE_KEYS
    )
    has_independent_pub = any(
        (parsed := _parse_utc_iso_opt(mapping.get(k))) is not None and parsed <= as_of_dt
        for k in _INDEPENDENT_FLAT_PLAYBACK_PUB_KEYS
    )
    return has_independent_close and has_independent_pub


def _strip_rejected_playback_fields(mapping: Mapping[str, Any]) -> dict[str, Any]:
    """Strip every derived playback field on cutoff rejection while preserving safety disarms."""
    out: dict[str, Any] = {}
    for k, v in mapping.items():
        if k in _PLAYBACK_STAT_KEYS or k in _PLAYBACK_DERIVED_ENRICHMENT_KEYS:
            continue
        if k == "historical_edge_tier" and str(v or "").strip() != "NEGATIVE_PREWALL_EDGE":
            continue
        out[k] = v
    return out


def _has_playback_or_positive_edge_fields(mapping: Mapping[str, Any]) -> bool:
    """Return True when mapping carries playback stats or a positive historical edge tier."""
    if any(k in mapping and mapping.get(k) is not None for k in _PLAYBACK_STAT_KEYS):
        return True
    raw_tier = mapping.get("historical_edge_tier")
    return isinstance(raw_tier, str) and raw_tier.strip() not in {
        "",
        "UNMAPPED",
        "NEGATIVE_PREWALL_EDGE",
    }


def _is_playback_mapping_rejected_as_of(
    mapping: Mapping[str, Any] | None,
    as_of_dt: datetime | None,
    *,
    decision_ts_invalid: bool = False,
    require_provenance: bool = False,
) -> bool:
    """Return True when a mapping carries playback/historical data rejected by UTC cutoff."""
    if not isinstance(mapping, Mapping):
        return False
    if not _has_playback_or_positive_edge_fields(mapping):
        return False
    if decision_ts_invalid:
        return True
    return as_of_dt is not None and not _is_playback_profile_available_as_of(
        mapping, as_of_dt, require_provenance=require_provenance
    )


def _filter_playback_mapping_as_of(
    mapping: Mapping[str, Any] | None,
    as_of_dt: datetime | None,
    *,
    decision_ts_invalid: bool = False,
    keep_non_playback: bool = False,
    require_provenance: bool = False,
) -> dict[str, Any]:
    """Filter playback fields from any candidate representation against UTC causal cutoff."""
    if not isinstance(mapping, Mapping):
        return {}
    if not _has_playback_or_positive_edge_fields(mapping):
        return dict(mapping) if keep_non_playback else {}
    if decision_ts_invalid:
        return _strip_rejected_playback_fields(mapping) if keep_non_playback else {}
    if as_of_dt is not None and not _is_playback_profile_available_as_of(
        mapping, as_of_dt, require_provenance=require_provenance
    ):
        return _strip_rejected_playback_fields(mapping) if keep_non_playback else {}
    return dict(mapping)


def _is_negative_prewall_edge_profile(mapping: Mapping[str, Any] | None) -> bool:
    """Return True when a mapping carries an explicit NEGATIVE_PREWALL_EDGE safety disarm."""
    if not isinstance(mapping, Mapping):
        return False
    return str(
        mapping.get("historical_edge_tier") or ""
    ).strip() == "NEGATIVE_PREWALL_EDGE" or bool(mapping.get("negative_prewall_edge"))


def _build_fail_closed_negative_disarm_entry(
    sym: str,
    raw_prof: Mapping[str, Any],
) -> dict[str, Any]:
    """Build a minimal fail-closed NEGATIVE_PREWALL_EDGE disarm entry with zero playback credit."""
    entry: dict[str, Any] = {
        "symbol": sym,
        "historical_edge_tier": "NEGATIVE_PREWALL_EDGE",
        "negative_prewall_edge": True,
    }
    for key in ("adverse_selection_watch", "adverse_selection_blocked"):
        if bool(raw_prof.get(key)):
            entry[key] = True
    return entry


def _extract_negative_disarm_lookup(doc: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    """Preserve explicit NEGATIVE_PREWALL_EDGE disarms fail-closed when timing checks reject."""
    raw_profiles = doc.get("per_symbol_profiles")
    if not isinstance(raw_profiles, Mapping):
        return {}
    out: dict[str, dict[str, Any]] = {}
    for raw_sym, raw_prof in raw_profiles.items():
        if not isinstance(raw_prof, Mapping):
            continue
        sym = str(raw_sym or "").strip().upper()
        if sym and _is_negative_prewall_edge_profile(raw_prof):
            out[sym] = _build_fail_closed_negative_disarm_entry(sym, raw_prof)
    return out


def _resolve_cutoff_validated_historical_tier(
    *,
    row: Mapping[str, Any],
    row_for_playback: Mapping[str, Any],
    raw_hist_ctx: Mapping[str, Any] | None,
    hist_ctx: Mapping[str, Any],
    raw_ext_hist_ctx: Mapping[str, Any] | None = None,
    raw_pb_ctx: Mapping[str, Any] | None,
    pb_ctx: Mapping[str, Any],
    mtf_sum: Mapping[str, Any],
    as_of_dt: datetime | None,
    decision_ts_invalid: bool = False,
) -> str:
    """Resolve historical edge tier strictly from cutoff-validated playback/historical data.

    Never lets a copied ``mtf_summary.historical_edge_tier`` (or flat positive tier) survive after
    source history was rejected by the UTC decision cutoff, while always preserving the
    ``NEGATIVE_PREWALL_EDGE`` safety disarm across both external and inline history sources.
    """
    hist_rejected = _is_playback_mapping_rejected_as_of(
        raw_hist_ctx, as_of_dt, decision_ts_invalid=decision_ts_invalid
    )
    ext_hist_rejected = _is_playback_mapping_rejected_as_of(
        raw_ext_hist_ctx, as_of_dt, decision_ts_invalid=decision_ts_invalid
    )
    pb_rejected = _is_playback_mapping_rejected_as_of(
        raw_pb_ctx, as_of_dt, decision_ts_invalid=decision_ts_invalid, require_provenance=True
    )
    row_rejected = _is_playback_mapping_rejected_as_of(
        row, as_of_dt, decision_ts_invalid=decision_ts_invalid
    )
    source_history_rejected = (
        decision_ts_invalid or hist_rejected or ext_hist_rejected or pb_rejected or row_rejected
    )

    raw_neg_tier = next(
        (
            "NEGATIVE_PREWALL_EDGE"
            for src in (
                row,
                raw_hist_ctx,
                raw_ext_hist_ctx,
                raw_pb_ctx,
                mtf_sum,
                hist_ctx,
                pb_ctx,
                row_for_playback,
            )
            if _is_negative_prewall_edge_profile(src)
        ),
        "",
    )
    if raw_neg_tier:
        return "NEGATIVE_PREWALL_EDGE"
    validated_tier = str(
        pb_ctx.get("historical_edge_tier")
        or hist_ctx.get("historical_edge_tier")
        or ("" if source_history_rejected else (row_for_playback.get("historical_edge_tier") or ""))
    ).strip()
    if not validated_tier and not source_history_rejected:
        mtf_tier = str(mtf_sum.get("historical_edge_tier") or "").strip()
        if mtf_tier and (
            mtf_tier == "NEGATIVE_PREWALL_EDGE"
            or (as_of_dt is None or as_of_dt.date().isoformat() > PREWALL_PIT_WALL_DATE)
        ):
            validated_tier = mtf_tier
    return validated_tier or "UNMAPPED"


def _compute_scarcity_and_playback_stats(
    row: Mapping[str, Any],
    hist_ctx: Mapping[str, Any],
    playback_ctx: Mapping[str, Any],
    mtf_sum: Mapping[str, Any],
    *,
    k_prior: float = 15.0,
    min_events: int = 8,
    as_of_dt: datetime | None = None,
    decision_ts_invalid: bool = False,
) -> tuple[dict[str, Any], float, bool]:
    """Compute Empirical-Bayes shrunk playback rates, scarcity tier & credibility multiplier."""
    eff_row = _filter_playback_mapping_as_of(
        row, as_of_dt, decision_ts_invalid=decision_ts_invalid, keep_non_playback=True
    )
    eff_hist = _filter_playback_mapping_as_of(
        hist_ctx, as_of_dt, decision_ts_invalid=decision_ts_invalid, keep_non_playback=True
    )
    eff_pb = _filter_playback_mapping_as_of(
        playback_ctx,
        as_of_dt,
        decision_ts_invalid=decision_ts_invalid,
        keep_non_playback=False,
        require_provenance=True,
    )
    pb = dict(eff_hist) | dict(eff_pb)
    n_ign = _first_int(pb, "n_ignition_events", "early_extreme_volume_events", "ignition_events")
    if n_ign is None:
        n_ign = _first_int(
            eff_row, "n_ignition_events", "early_extreme_volume_events", "ignition_events"
        )
    n_rec = _first_int(pb, "n_reconcile_events", "climax_reverse_events")
    if n_rec is None:
        n_rec = _first_int(eff_row, "n_reconcile_events", "climax_reverse_events")
    explicit_pb = _first_int(pb, "playback_events_n", "playback_event_count")

    n_ign_val = max(0, n_ign or 0)
    n_rec_val = max(0, n_rec or 0)
    if explicit_pb is not None and (n_ign is None and n_rec is None):
        n_ign_val = max(0, explicit_pb)
    pb_events_n = max(0, explicit_pb) if explicit_pb is not None else (n_ign_val + n_rec_val)

    iv_count = _first_int(pb, "mtf_intervals_available", "intervals_available_count")
    if iv_count is None:
        iv_count = _first_int(mtf_sum, "intervals_available_count")
    if iv_count is None:
        iv_count = _first_int(eff_row, "mtf_intervals_available", "intervals_available_count")
    if iv_count is None:
        votes = mtf_sum.get("per_interval_votes")
        ivs = mtf_sum.get("intervals")
        if isinstance(votes, Mapping) and votes:
            iv_count = len(votes)
        elif isinstance(ivs, Mapping) and ivs:
            iv_count = len(ivs)
        elif _safe_finite(mtf_sum.get("mtf_alignment_score")) is not None:
            iv_count = 5
        else:
            iv_count = 0
    iv_val = min(5, max(0, iv_count))
    mtf_cov = round(iv_val / 5.0, 4)

    raw_hit_1r = _safe_finite(
        pb.get("ignition_1r_hit_rate")
        if pb.get("ignition_1r_hit_rate") is not None
        else pb.get("early_extreme_volume_win_1r")
    )
    if raw_hit_1r is None:
        raw_hit_1r = _safe_finite(
            eff_row.get("ignition_1r_hit_rate")
            if eff_row.get("ignition_1r_hit_rate") is not None
            else eff_row.get("early_extreme_volume_win_1r")
        )
    if raw_hit_1r is None:
        hist_wr = _safe_finite(pb.get("historical_win_rate"))
        if hist_wr is not None and 0.0 <= hist_wr <= 1.0:
            raw_hit_1r = hist_wr
    hit_1r_val = min(1.0, max(0.0, raw_hit_1r)) if raw_hit_1r is not None else 0.4095

    raw_surv = _safe_finite(pb.get("ignition_stop_survival_rate"))
    if raw_surv is None:
        raw_surv = _safe_finite(eff_row.get("ignition_stop_survival_rate"))
    surv_val = min(1.0, max(0.0, raw_surv)) if raw_surv is not None else 0.7358

    raw_rec = _safe_finite(
        pb.get("reconcile_reversal_hit_rate")
        if pb.get("reconcile_reversal_hit_rate") is not None
        else pb.get("climax_reverse_win_1r")
    )
    if raw_rec is None:
        raw_rec = _safe_finite(
            eff_row.get("reconcile_reversal_hit_rate")
            if eff_row.get("reconcile_reversal_hit_rate") is not None
            else eff_row.get("climax_reverse_win_1r")
        )
    rec_val = min(1.0, max(0.0, raw_rec)) if raw_rec is not None else 0.50

    w_ign = pb_events_n / (pb_events_n + max(1.0, float(k_prior)))
    rec_n = n_rec_val if n_rec_val > 0 else (pb_events_n // 2)
    w_rec = rec_n / (rec_n + max(1.0, float(k_prior)))

    shrunk_hit_1r = _safe_finite(pb.get("shrunk_hit_1r_rate"))
    if shrunk_hit_1r is None:
        shrunk_hit_1r = w_ign * hit_1r_val + (1.0 - w_ign) * 0.4095
    shrunk_surv = _safe_finite(pb.get("shrunk_rule612_survival_rate"))
    if shrunk_surv is None:
        shrunk_surv = w_ign * surv_val + (1.0 - w_ign) * 0.7358
    shrunk_rec = _safe_finite(pb.get("shrunk_reconcile_hit_rate"))
    if shrunk_rec is None:
        shrunk_rec = w_rec * rec_val + (1.0 - w_rec) * 0.50

    explicit_tier = (
        str(pb.get("scarcity_tier") or eff_row.get("scarcity_tier") or "").strip().upper()
    )
    if explicit_tier in {"RICH", "MID", "SCARCE", "ULTRA_SCARCE"}:
        scarcity_tier = explicit_tier
    elif pb_events_n < 3 or iv_val < 2:
        scarcity_tier = "ULTRA_SCARCE"
    elif pb_events_n < min_events or iv_val < 3:
        scarcity_tier = "SCARCE"
    elif pb_events_n >= 30:
        scarcity_tier = "RICH"
    else:
        scarcity_tier = "MID"

    scarcity_penalized = bool(
        scarcity_tier in {"SCARCE", "ULTRA_SCARCE"} or pb_events_n < min_events or iv_val < 3
    )
    tier_base = {"RICH": 1.0, "MID": 0.90, "SCARCE": 0.55, "ULTRA_SCARCE": 0.35}[scarcity_tier]
    pb_conf = _safe_finite(pb.get("playback_confidence"))
    if pb_conf is None:
        pb_conf = (
            (0.45 * shrunk_hit_1r + 0.30 * shrunk_surv + 0.25 * shrunk_rec)
            * (0.50 + 0.50 * mtf_cov)
            * (1.0 if not scarcity_penalized else max(0.30, pb_events_n / float(min_events)))
        )
    pb_conf = min(1.0, max(0.0, pb_conf))
    credibility = min(1.0, max(0.20, tier_base * (0.55 + 0.45 * pb_conf) * (0.60 + 0.40 * mtf_cov)))
    return (
        {
            "scarcity_tier": scarcity_tier,
            "playback_events_n": pb_events_n,
            "n_ignition_events": n_ign,
            "reconcile_events_n": n_rec,
            "mtf_intervals_available": iv_val,
            "mtf_coverage_ratio": mtf_cov,
            "shrunk_hit_1r_rate": round(min(1.0, max(0.0, shrunk_hit_1r)), 4),
            "shrunk_rule612_survival_rate": round(min(1.0, max(0.0, shrunk_surv)), 4),
            "shrunk_reconcile_hit_rate": round(min(1.0, max(0.0, shrunk_rec)), 4),
            "playback_confidence": round(pb_conf, 4),
        },
        round(credibility, 4),
        scarcity_penalized,
    )


_TRUE_AVWAP_KEYS: Final[frozenset[str]] = frozenset(
    {
        "is_true_anchored_vwap",
        "vwap_anchor_kind",
        "avwap_trigger_price",
        "avwap_price",
        "avwap_dist_pct",
    }
)


def _apply_closed_bar_true_avwap_upgrades(
    snap_meta: Mapping[str, dict[str, Any]],
    bars_map: Mapping[str, Any],
    row_lists: Sequence[Sequence[Any]] = (),
) -> None:
    """Upgrade snap_meta to a true closed-1m AVWAP and sync all 5 fields onto sweep rows.

    ``avwap_price``/``avwap_dist_pct`` follow the upgraded anchor so no consumer sees a true
    anchor flag next to a stale daily-VWAP price; rows without attested bars stay untouched.
    """
    upgrades: dict[str, dict[str, Any]] = {}
    for av_sym, av_meta in snap_meta.items():
        av_px = compute_closed_bar_true_avwap(
            bars_map.get(av_sym),
            prior_close=_safe_finite(av_meta.get("prev_close")),
            move_pct=_safe_finite(av_meta.get("daily_change_pct")),
        )
        if av_px is None or av_px <= 0.0:
            continue
        last_px = _safe_finite(av_meta.get("last_price"))
        dist = (
            round((last_px / av_px - 1.0) * 100.0, 3)
            if last_px is not None and last_px > 0.0 and av_px > 0.0
            else None
        )
        fields = {
            "is_true_anchored_vwap": True,
            "vwap_anchor_kind": "SWING_EXTREME_AVWAP_CLOSED_1M",
            "avwap_trigger_price": av_px,
            "avwap_price": av_px,
            "avwap_dist_pct": dist,
        }
        av_meta.update(fields)
        upgrades[str(av_sym).strip().upper()] = fields
    if not upgrades:
        return
    for rows in row_lists:
        for row in rows:
            if not isinstance(row, dict):
                continue
            fields_for_row = upgrades.get(str(row.get("symbol") or "").strip().upper())
            if fields_for_row is not None:
                row.update(fields_for_row)


def _merge_first_hint_rows(
    candidates: Sequence[Mapping[str, Any]],
    snap_meta: Mapping[str, Mapping[str, Any]] | None,
) -> dict[str, dict[str, Any]]:
    """Merge ranked/sweep candidates with raw snap_meta preserving highest-fidelity fields."""
    merged: dict[str, dict[str, Any]] = {}
    if snap_meta:
        for raw_s, s_row in snap_meta.items():
            sym = str(raw_s or "").strip().upper()
            if sym and isinstance(s_row, Mapping):
                merged[sym] = dict(s_row) | {"symbol": sym}
    for row in candidates:
        if not isinstance(row, Mapping):
            continue
        sym = str(row.get("symbol") or "").strip().upper()
        if not sym:
            continue
        base = merged.get(sym, {})
        combined = dict(base)
        # Never downgrade an attested true AVWAP back to a daily-VWAP proxy from a later hint.
        protect_avwap = (
            base.get("is_true_anchored_vwap") is True
            and row.get("is_true_anchored_vwap") is not True
        )
        _valid_long = {"BUY", "LONG"}
        _valid_short = {"SELL", "SHORT", "SELL_SHORT"}
        for k, v in row.items():
            if protect_avwap and k in _TRUE_AVWAP_KEYS:
                continue
            if k == "side":
                if "side" not in combined:
                    combined["side"] = v
                else:
                    prev_s = combined["side"]
                    prev_u = prev_s.strip().upper() if isinstance(prev_s, str) else ""
                    new_u = v.strip().upper() if isinstance(v, str) else ""
                    prev_valid = isinstance(prev_s, str) and (
                        prev_u in _valid_long or prev_u in _valid_short
                    )
                    new_valid = isinstance(v, str) and (
                        new_u in _valid_long or new_u in _valid_short
                    )
                    if not new_valid:
                        # Never discard an explicit malformed/null side for earlier metadata.
                        combined["side"] = v
                    elif not prev_valid:
                        # Never mask an earlier explicit malformed/null side.
                        continue
                    else:
                        prev_dir = "LONG" if prev_u in _valid_long else "SHORT"
                        new_dir = "LONG" if new_u in _valid_long else "SHORT"
                        combined["side"] = "CONFLICT" if prev_dir != new_dir else v
                continue
            if v is not None or k not in combined:
                combined[k] = v
        combined["symbol"] = sym
        merged[sym] = combined
    return merged


def _first_int(mapping: Mapping[str, Any], *keys: str) -> int | None:
    for key in keys:
        val = _safe_finite(mapping.get(key))
        if val is not None:
            return int(val)
    return None


def _parse_utc_iso_opt(raw: Any) -> datetime | None:
    """Parse an ISO-8601 timestamp or datetime strictly into a timezone-aware UTC datetime."""
    if isinstance(raw, datetime):
        if raw.tzinfo is None or raw.utcoffset() is None:
            return None
        return raw.astimezone(UTC)
    if not isinstance(raw, str):
        return None
    tok = raw.strip()
    if not tok:
        return None
    try:
        dt = datetime.fromisoformat(tok.replace("Z", "+00:00"))
    except ValueError:
        return None
    if dt.tzinfo is None or dt.utcoffset() is None:
        return None
    return dt.astimezone(UTC)


def _snapshot_time(raw: Any) -> datetime | None:
    # The SDK also supplies naive UTC datetimes on some historical fixtures.
    if isinstance(raw, datetime) and raw.tzinfo is None:
        return raw.replace(tzinfo=UTC)
    return _parse_utc_iso_opt(raw)


@dataclass(frozen=True, order=True, slots=True)
class _Tick:
    """An aware source instant, retaining only precision present on the wire."""

    instant: datetime
    submicro_ns: int = 0

    @classmethod
    def parse(cls, raw: Any, *, strict: bool) -> _Tick | None:
        stamp = _parse_utc_iso_opt(raw) if strict else _snapshot_time(raw)
        if stamp is None:
            return None
        if strict and isinstance(raw, str):
            match = re.fullmatch(
                r"\d{4}-\d\d-\d\d[T ]\d\d:\d\d:\d\d(?:\.(\d{1,9}))?(?:Z|[+-]\d\d:\d\d)",
                raw.strip(),
            )
            if not match:
                return None
            return cls(stamp, int((match[1] or "").ljust(9, "0")[6:]))
        return cls(stamp)

    def isoformat(self) -> str:
        if self.submicro_ns:
            return self.instant.isoformat(timespec="microseconds").replace(
                "+00:00", f"{self.submicro_ns:03}+00:00"
            )
        return self.instant.isoformat()


def _raw_snapshot_fields(snapshot: dict[str, Any]) -> dict[str, Any]:
    """Use Alpaca's REST aliases without coercing raw source clocks to datetime."""
    from alpaca.data.mappings import BAR_MAPPING, QUOTE_MAPPING, SNAPSHOT_MAPPING, TRADE_MAPPING

    fields = {}
    for key, value in snapshot.items():
        name = SNAPSHOT_MAPPING.get(key, key)
        if isinstance(value, dict):
            mapping = {"latest_trade": TRADE_MAPPING, "latest_quote": QUOTE_MAPPING}.get(
                name, BAR_MAPPING
            )
            value = {mapping.get(k, k): v for k, v in value.items()}
        fields[name] = value
    return fields


def _duplicate_evidence(row: Mapping[str, Any], snap: Any) -> dict[str, Any]:
    """Preserve competing source observations without picking a display price."""
    from alpaca.data.mappings import BAR_MAPPING, QUOTE_MAPPING, TRADE_MAPPING

    source = {}
    for key, fields in (
        ("latest_trade", TRADE_MAPPING),
        ("latest_quote", QUOTE_MAPPING),
        ("daily_bar", BAR_MAPPING),
        ("previous_daily_bar", BAR_MAPPING),
        ("minute_bar", BAR_MAPPING),
    ):
        record = _ga(snap, key)
        values = {name: _ga(record, name) for name in fields.values()}
        if key in ("latest_trade", "latest_quote"):
            values["timestamp"] = row[f"{key}_timestamp_utc"] or values["timestamp"]
        source[key] = values
    return {
        "source": json.loads(json.dumps(source, default=str)),
        **{k: v for k, v in row.items() if k.startswith("status_") or k == "halt_latched"},
        "received_at_utc": row["received_at_utc"],
        "quote_book_state": row["quote_book_state"],
        "quote_reject_reason": row["quote_reject_reason"],
        "daily_change_pct": row["daily_pct"],
        "order_eligible": False,
    }


@dataclass
class _TradingState:
    """Per-scanner evidence only. REST never supplies a status or a connect time."""

    latest: TradingStatus | None = None
    halt: TradingStatus | None = None
    resume: TradingStatus | None = None
    gap: datetime | None = None
    rejected_at: _Tick | None = None
    conflict: tuple[_Tick, _Tick] | None = None

    @staticmethod
    def action(event: TradingStatus) -> str:
        if event.tape in ("A", "B"):
            return {"2": "halt", "3": "resume"}.get(event.status_code, "unknown")
        if event.tape in ("C", "O"):
            return {"H": "halt", "P": "pause", "Q": "quotation", "T": "resume"}.get(
                event.status_code, "unknown"
            )
        return "unknown"

    def observe(self, event: TradingStatus, received: datetime) -> None:
        stamp = _parse_utc_iso_opt(event.timestamp)
        if stamp is None or stamp > received:
            raise ValueError("Invalid status source clock")
        action = self.action(event)
        if self.latest is None or stamp > self.latest.timestamp:
            self.latest = event
        if action in ("halt", "pause"):
            if self.resume and self.resume.tape == event.tape and stamp < self.resume.timestamp:
                return
            if self.halt is None or stamp >= self.halt.timestamp:
                self.halt = event
        elif action == "resume":
            if self.gap and stamp <= self.gap:
                return
            if self.halt and (stamp <= self.halt.timestamp or self.halt.tape != event.tape):
                return
            if self.resume is None or stamp > self.resume.timestamp:
                self.resume = event
                self.halt = None

    def evidence(self, received: datetime) -> dict[str, Any]:
        event = self.latest
        observed = event is not None and (self.gap is None or event.timestamp > self.gap)
        reason = "status unknown since gap" if self.gap else "status not observed"
        return {
            "status_observed": observed,
            "status_action": self.action(event) if observed and event else "unknown",
            "status_origin": "TradingStatus" if observed else "REST snapshot",
            "status_reason": event.reason_code if observed and event else reason,
            "status_code": event.status_code if observed and event else None,
            "status_tape": event.tape if observed and event else None,
            "status_timestamp_utc": event.timestamp.isoformat() if observed and event else None,
            "status_gap_age_seconds": (received - self.gap).total_seconds()
            if self.gap and self.gap <= received
            else None,
            "halt_latched": self.halt is not None,
        }


def _snapshot_quote_state(
    snap: Any,
    bid: float,
    ask: float,
    quote_time: _Tick | None,
    trade_time: _Tick | None,
    now_utc: datetime,
    *,
    strict: bool = True,
) -> str:
    """Check the book against the sweep clock, independently of momentum and spread."""
    quote, trade = _ga(snap, "latest_quote"), _ga(snap, "latest_trade")
    for record in (snap, quote, trade):
        status = _ga(record, "trading_status")
        if (
            _ga(record, "halted")
            or _ga(record, "luld_halted")
            or (
                status is not None
                and (
                    str(getattr(status, "value", status)).strip().upper()
                    in {"LULD", "HALTED", "PAUSED"}
                    if strict
                    else str(getattr(status, "value", status)).strip().lower() != "active"
                )
            )
        ):
            return "LULD_HALTED"
    if bid <= 0 and ask <= 0:
        return "ABSENT_QUOTE"
    if bid <= 0:
        return "ASK_ONLY"
    if ask <= 0:
        return "BID_ONLY"
    if ask < bid:
        return "CROSSED"
    if strict:
        conditions = set(_ga(quote, "conditions") or ())
        if "L" in conditions:
            return "CLOSED_QUOTE"
        tape = _ga(quote, "tape")
        if "N" in conditions or ("U" in conditions and tape in ("C", "O")):
            return "NON_FIRM"
        allowed = {"A", "B", "H", "O", "R", " "}
        if tape in ("A", "B"):
            allowed.add("W")
        if conditions - allowed:
            return "INELIGIBLE_QUOTE"
        if any(_f(_ga(quote, key, 1)) <= 0 for key in ("bid_size", "ask_size")):
            return "EMPTY_QUOTE_SIZE"
        if _f(_ga(trade, "price")) <= 0 or _f(_ga(trade, "size", 1)) <= 0:
            return "ABSENT_TRADE"
    for kind, tick, stamp, max_age in (
        ("quote", quote, quote_time, 10),
        ("trade", trade, trade_time, 60),
    ):
        if strict and stamp is None:
            return f"UNDATED_{kind.upper()}"
        if strict and stamp is not None and stamp > _Tick(now_utc):
            return f"FUTURE_{kind.upper()}"
        if (
            _ga(snap, f"{kind}_stale")
            or _ga(snap, f"stale_{kind}")
            or _ga(tick, "stale")
            or _ga(tick, "is_stale")
            or (stamp is None and _ga(tick, "timestamp") is not None)
            or (stamp is not None and stamp < _Tick(now_utc - timedelta(seconds=max_age)))
        ):
            return f"STALE_{kind.upper()}"
    return "LOCKED" if bid == ask else "TWO_SIDED_VALID"


def sweep_membership_digest(
    snapshots: Mapping[str, Any], qualifying: Sequence[Mapping[str, Any]]
) -> str:
    """Bind the raw evidence, admission decisions and full pre-slice membership."""
    records = [
        (
            key,
            row["quote_reject_reason"],
            row["received_at_utc"],
            row["latest_trade_timestamp_utc"],
            row["latest_quote_timestamp_utc"],
            row["price_observed_at_utc"],
            row["last_price"],
            row["prev_close"],
        )
        for key, row in sorted(snapshots.items())
    ]
    evidence = [records, sorted(row["symbol"] for row in qualifying)]
    return hashlib.sha256(json.dumps(evidence, separators=(",", ":")).encode()).hexdigest()


def _signed_mover_diagnostics(parsed: Mapping[str, dict[str, Any]]) -> dict[str, Any]:
    """Rank signed moves before any liquidity, RVOL, book or spread admission."""
    result: dict[str, Any] = {"universe_with_price_count": len(parsed)}
    for group, sign in (("gainers", 1), ("losers", -1)):
        symbols = sorted(
            (sym for sym, rec in parsed.items() if sign * rec["daily_pct"] > 0),
            key=lambda sym: (-sign * parsed[sym]["daily_pct"], sym),
        )
        result[f"total_{group}_count"] = len(symbols)
        result[f"top_{group}"] = [
            {
                "rank": rank,
                "symbol": sym,
                "daily_change_pct": round(parsed[sym]["daily_pct"], 2),
                **{
                    key: value
                    for key, value in parsed[sym].items()
                    if key.startswith("status_") or key in ("halt_latched", "received_at_utc")
                },
                "quote_book_state": parsed[sym]["quote_book_state"],
                "quote_reject_reason": parsed[sym]["quote_reject_reason"],
                "order_eligible": False,
            }
            for rank, sym in enumerate(symbols[:50], 1)
        ]
    return result


def _is_within_prewall_utc_cutoff(raw_ts: Any) -> bool:
    """Verify timestamp parses strictly as tz-aware UTC and is <= PREWALL_PIT_WALL_DATE."""
    parsed = _parse_utc_iso_opt(raw_ts)
    if parsed is None:
        return False
    return parsed.date().isoformat() <= PREWALL_PIT_WALL_DATE


def _is_playback_profile_available_as_of(
    profile: Mapping[str, Any],
    as_of_dt: datetime,
    *,
    manifest_close_dt: datetime | None = None,
    require_provenance: bool = False,
) -> bool:
    """Verify causal availability of a playback profile at ``as_of_dt`` (no lookahead)."""
    has_explicit_close = manifest_close_dt is not None
    bar_close_keys = {
        "max_observed_bar_close_utc",
        "max_bar_close_utc",
        "last_included_close_utc",
        "manifest_max_observed_bar_close_utc",
    }
    for key in (
        "max_observed_bar_close_utc",
        "max_bar_close_utc",
        "last_included_close_utc",
        "manifest_max_observed_bar_close_utc",
        "generated_at_utc",
        "as_of_utc",
        "manifest_generated_at_utc",
        "playback_generated_at_utc",
    ):
        raw_val = profile.get(key)
        if raw_val is None or (isinstance(raw_val, str) and not raw_val.strip()):
            continue
        parsed = _parse_utc_iso_opt(raw_val)
        if parsed is None or parsed > as_of_dt:
            return False
        if key in bar_close_keys:
            if parsed.date().isoformat() > PREWALL_PIT_WALL_DATE:
                return False
            has_explicit_close = True
    wall_raw = str(
        profile.get("prewall_cutoff_iso") or profile.get("prewall_cutoff_date") or ""
    ).strip()
    if wall_raw and not (_ISO_DATE_RE.match(wall_raw) and wall_raw <= PREWALL_PIT_WALL_DATE):
        return False
    # During pre-wall replay (<= PREWALL_PIT_WALL_DATE), require explicit tz-aware UTC bar-close
    # provenance <= as_of_dt so unprovenanced profiles can NEVER leak future intraday events.
    if as_of_dt.date().isoformat() <= PREWALL_PIT_WALL_DATE and not has_explicit_close:
        return False
    if (
        wall_raw
        and _ISO_DATE_RE.match(wall_raw)
        and as_of_dt.date().isoformat() <= wall_raw
        and not has_explicit_close
    ):
        return False
    return not (require_provenance and not has_explicit_close and not wall_raw)


def _load_persymbol_mtf_playback_lookup(
    manifest_dir: Path | None = None,
    *,
    as_of_utc: datetime | str | None = None,
) -> dict[str, dict[str, Any]]:
    """Load PIT-safe (<= 2026-10-15) per-symbol MTF playback quality profiles fail-closed.

    When ``as_of_utc`` is provided, binds both snapshot-level and per-profile timestamps strictly
    to ``as_of_utc`` so historical intraday replay never leaks future same-day bars while valid
    post-wall live sessions still consume the frozen October pre-wall profile.
    """
    if manifest_dir is not None:
        path = Path(manifest_dir) / DEFAULT_PERSYMBOL_MTF_PLAYBACK_FILENAME
    else:
        env_root = os.environ.get("TIER0_DATA_ROOT", "").strip()
        path = (
            Path(env_root) / "manifests" / DEFAULT_PERSYMBOL_MTF_PLAYBACK_FILENAME
            if env_root
            else DEFAULT_PERSYMBOL_MTF_PLAYBACK_MANIFEST
        )
    if not path.is_file():
        return {}
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError):
        return {}
    if not isinstance(doc, Mapping):
        return {}
    wall_raw = str(doc.get("prewall_cutoff_iso") or doc.get("prewall_cutoff_date") or "").strip()
    if not (_ISO_DATE_RE.match(wall_raw) and wall_raw <= PREWALL_PIT_WALL_DATE):
        return {}
    if doc.get("strict_causal_pit") is not True:
        return {}
    if doc.get("zero_postwall_data") is False:
        return {}
    manifest_close_dt: datetime | None = None
    for key in ("max_observed_bar_close_utc", "last_included_close_utc"):
        raw_obs = doc.get(key)
        if raw_obs is None or (isinstance(raw_obs, str) and not raw_obs.strip()):
            continue
        parsed_obs = _parse_utc_iso_opt(raw_obs)
        if parsed_obs is None or parsed_obs.date().isoformat() > PREWALL_PIT_WALL_DATE:
            return {}
        if manifest_close_dt is None or parsed_obs > manifest_close_dt:
            manifest_close_dt = parsed_obs

    manifest_pub_dt: datetime | None = None
    for key in ("generated_at_utc", "as_of_utc"):
        raw_pub = doc.get(key)
        if raw_pub is None or (isinstance(raw_pub, str) and not raw_pub.strip()):
            continue
        parsed_pub = _parse_utc_iso_opt(raw_pub)
        if parsed_pub is None:
            return _extract_negative_disarm_lookup(doc)
        if manifest_pub_dt is None or parsed_pub > manifest_pub_dt:
            manifest_pub_dt = parsed_pub

    as_of_dt: datetime | None = None
    if as_of_utc is not None:
        as_of_dt = _parse_utc_iso_opt(as_of_utc)
        if as_of_dt is None:
            return _extract_negative_disarm_lookup(doc)
        if manifest_close_dt is not None and manifest_close_dt > as_of_dt:
            return _extract_negative_disarm_lookup(doc)
        if manifest_pub_dt is not None and manifest_pub_dt > as_of_dt:
            return _extract_negative_disarm_lookup(doc)

    raw_profiles = doc.get("per_symbol_profiles")
    if not isinstance(raw_profiles, Mapping):
        return {}

    lookup: dict[str, dict[str, Any]] = {}
    for raw_sym, raw_prof in raw_profiles.items():
        if not isinstance(raw_prof, Mapping):
            continue
        sym = str(raw_sym or "").strip().upper()
        if not sym:
            continue
        is_neg_disarm = _is_negative_prewall_edge_profile(raw_prof)
        bad_bar_ts = False
        for key in ("max_observed_bar_close_utc", "max_bar_close_utc", "last_included_close_utc"):
            raw_bar = raw_prof.get(key)
            if raw_bar is None or (isinstance(raw_bar, str) and not raw_bar.strip()):
                continue
            if not _is_within_prewall_utc_cutoff(raw_bar):
                bad_bar_ts = True
                break
        if bad_bar_ts:
            if is_neg_disarm:
                lookup[sym] = _build_fail_closed_negative_disarm_entry(sym, raw_prof)
            continue
        prof = dict(raw_prof)
        prof.setdefault("prewall_cutoff_iso", wall_raw)
        prof.setdefault("prewall_cutoff_date", wall_raw)
        prof["playback_provenance"] = classify_playback_provenance(
            str(prof.get("fit_cutoff_iso") or doc.get("fit_cutoff_iso") or ""),
            has_explicit_fit_cutoff=bool(prof.get("fit_cutoff_iso") or doc.get("fit_cutoff_iso")),
        )
        if manifest_close_dt is not None:
            prof["manifest_max_observed_bar_close_utc"] = manifest_close_dt.isoformat()
            if not str(prof.get("max_observed_bar_close_utc") or "").strip():
                prof["max_observed_bar_close_utc"] = manifest_close_dt.isoformat()
        prof_pub_dt: datetime | None = manifest_pub_dt
        bad_pub_ts = False
        for pub_key in (
            "manifest_generated_at_utc",
            "playback_generated_at_utc",
            "generated_at_utc",
            "as_of_utc",
        ):
            raw_pub = prof.get(pub_key)
            if raw_pub is None or (isinstance(raw_pub, str) and not raw_pub.strip()):
                continue
            parsed_pub = _parse_utc_iso_opt(raw_pub)
            if parsed_pub is None:
                bad_pub_ts = True
                break
            if prof_pub_dt is None or parsed_pub > prof_pub_dt:
                prof_pub_dt = parsed_pub
        if bad_pub_ts:
            if is_neg_disarm:
                lookup[sym] = _build_fail_closed_negative_disarm_entry(sym, raw_prof)
            continue
        if prof_pub_dt is not None:
            prof["manifest_generated_at_utc"] = prof_pub_dt.isoformat()
            raw_prof_gen = prof.get("generated_at_utc")
            if raw_prof_gen is None or (isinstance(raw_prof_gen, str) and not raw_prof_gen.strip()):
                prof["generated_at_utc"] = prof_pub_dt.isoformat()
            else:
                parsed_prof_gen = _parse_utc_iso_opt(raw_prof_gen)
                if parsed_prof_gen is not None and prof_pub_dt > parsed_prof_gen:
                    prof["generated_at_utc"] = prof_pub_dt.isoformat()
        if as_of_dt is not None and not _is_playback_profile_available_as_of(
            prof, as_of_dt, manifest_close_dt=manifest_close_dt
        ):
            if is_neg_disarm:
                lookup[sym] = _build_fail_closed_negative_disarm_entry(sym, raw_prof)
            continue
        n_ign = _first_int(
            prof, "n_ignition_events", "early_extreme_volume_events", "ignition_events"
        )
        n_rec = _first_int(prof, "n_reconcile_events", "climax_reverse_events")
        if prof.get("n_ignition_events") is None and n_ign is not None:
            prof["n_ignition_events"] = max(0, n_ign)
        if prof.get("n_reconcile_events") is None and n_rec is not None:
            prof["n_reconcile_events"] = max(0, n_rec)
        if prof.get("playback_event_count") is None and (n_ign is not None or n_rec is not None):
            prof["playback_event_count"] = max(0, (n_ign or 0) + (n_rec or 0))
        if (
            prof.get("ignition_1r_hit_rate") is None
            and prof.get("early_extreme_volume_win_1r") is not None
        ):
            prof["ignition_1r_hit_rate"] = prof["early_extreme_volume_win_1r"]
        if (
            prof.get("reconcile_reversal_hit_rate") is None
            and prof.get("climax_reverse_win_1r") is not None
        ):
            prof["reconcile_reversal_hit_rate"] = prof["climax_reverse_win_1r"]
        lookup[sym] = prof
    return lookup


def _compute_auto_leverage_max_multiplier(
    *,
    sym: str,
    side: str,
    session: str,
    leverage_tier: str,
) -> float:
    """Compute FINRA 4210 & session-bounded max notional multiplier for ADR-0040 telemetry."""
    norm_side: rk.Side = "LONG" if str(side).strip().upper() in {"BUY", "LONG"} else "SHORT"
    policy = conv.extract_asset_margin_policy(None, side=norm_side, symbol=sym)
    if policy.is_leveraged_or_inverse or policy.cash_only:
        return 1.0
    sess_u = str(session).strip().upper()
    if leverage_tier == "MAX_AUTO_LEVERAGE_EXTREME_VOLUME":
        base_cap = (
            float(conv.DEFAULT_RTH_INTRADAY_MAX_MULT)
            if sess_u == "RTH"
            else float(conv.DEFAULT_REGT_OVERNIGHT_MULT)
        )
        return round(max(1.0, min(base_cap, float(policy.max_asset_notional_mult))), 4)
    if leverage_tier == "STANDARD_CONVICTION":
        return round(
            max(
                1.0,
                min(
                    float(conv.DEFAULT_REGT_OVERNIGHT_MULT),
                    float(policy.max_asset_notional_mult),
                ),
            ),
            4,
        )
    return 1.0


def _compute_first_hint_opportunity_enrichment(
    *,
    sym: str,
    side: str,
    row: Mapping[str, Any],
    hist_ctx: Mapping[str, Any],
    hist_edge_entry: Mapping[str, Any],
    mtf_sum: Mapping[str, Any],
    market_indicator_mtf_sync: Mapping[str, Any] | None,
    chg: float,
    dollar_vol: float,
    spread_bps: float | None,
    tod_rvol: float | None,
    vol_buildup: float | None,
    mtf_score: float | None,
    hist_tier: str,
    sync_state: str,
    environment: Literal["PAPER", "LIVE", "SIM"] | None = None,
) -> dict[str, Any]:
    """Compute additive ADR-0040 MTF/playback opportunity confidence fields for First-Hint.

    `environment="PAPER"` forwards `sec_advisory_only=True` (Desk Refinement A): SEC dilution
    flags stay observational metadata and are never order-eligible; LIVE/`None` is unchanged.
    """
    sec_advisory_only = _is_paper_environment(environment)
    playback_ctx = dict(hist_edge_entry) | dict(hist_ctx)
    raw_session = str(row.get("session") or "RTH").strip().upper()
    session_lit: Literal["PRE_MARKET", "RTH", "AFTER_HOURS", "OVERNIGHT", "CLOSED"]
    if raw_session == "PRE_MARKET":
        session_lit = "PRE_MARKET"
    elif raw_session == "AFTER_HOURS":
        session_lit = "AFTER_HOURS"
    elif raw_session == "OVERNIGHT":
        session_lit = "OVERNIGHT"
    elif raw_session == "CLOSED":
        session_lit = "CLOSED"
    else:
        session_lit = "RTH"

    n_ign = _first_int(
        playback_ctx,
        "n_ignition_events",
        "early_extreme_volume_events",
        "playback_event_count",
        "ignition_events",
    )
    if n_ign is None:
        n_ign = _first_int(
            row,
            "n_ignition_events",
            "early_extreme_volume_events",
            "ignition_events",
        )
    n_ign_val = max(0, n_ign or 0)

    n_rec = _first_int(playback_ctx, "n_reconcile_events", "climax_reverse_events")
    if n_rec is None:
        n_rec = _first_int(row, "n_reconcile_events", "climax_reverse_events")
    n_rec_val = max(0, n_rec or 0)

    iv_count = _first_int(mtf_sum, "intervals_available_count")
    if iv_count is None:
        iv_count = _first_int(
            row,
            "intervals_available_count",
            "intervals_available_session",
            "intervals_available_session_median",
        )
    if iv_count is None:
        iv_count = _first_int(
            playback_ctx,
            "intervals_available_count",
            "intervals_available_session",
            "intervals_available_session_median",
        )
    if iv_count is None:
        votes = mtf_sum.get("per_interval_votes")
        ivs = mtf_sum.get("intervals")
        if isinstance(votes, Mapping) and votes:
            iv_count = len(votes)
        elif isinstance(ivs, Mapping) and ivs:
            iv_count = len(ivs)
        elif mtf_score is not None:
            iv_count = 5
        else:
            iv_count = 0
    iv_val = min(5, max(0, iv_count))

    hit_1r = _safe_finite(playback_ctx.get("ignition_1r_hit_rate"))
    if hit_1r is None:
        hit_1r = _safe_finite(playback_ctx.get("early_extreme_volume_win_1r"))
    if hit_1r is None:
        hit_1r = _safe_finite(row.get("ignition_1r_hit_rate"))
    if hit_1r is None:
        hit_1r = _safe_finite(row.get("early_extreme_volume_win_1r"))
    if hit_1r is None:
        hist_wr = _safe_finite(playback_ctx.get("historical_win_rate"))
        if hist_wr is None:
            hist_wr = _safe_finite(row.get("historical_win_rate"))
        if hist_wr is not None and 0.0 <= hist_wr <= 1.0:
            hit_1r = hist_wr
    hit_1r_val = min(1.0, max(0.0, hit_1r)) if hit_1r is not None else 0.45

    surv = _safe_finite(playback_ctx.get("ignition_stop_survival_rate"))
    if surv is None:
        surv = _safe_finite(row.get("ignition_stop_survival_rate"))
    surv_val = min(1.0, max(0.0, surv)) if surv is not None else 0.55

    rec_hit = _safe_finite(playback_ctx.get("reconcile_reversal_hit_rate"))
    if rec_hit is None:
        rec_hit = _safe_finite(playback_ctx.get("climax_reverse_win_1r"))
    if rec_hit is None:
        rec_hit = _safe_finite(row.get("reconcile_reversal_hit_rate"))
    if rec_hit is None:
        rec_hit = _safe_finite(row.get("climax_reverse_win_1r"))
    rec_hit_val = min(1.0, max(0.0, rec_hit)) if rec_hit is not None else 0.45

    natr_raw = _safe_finite(row.get("natr_pct") or mtf_sum.get("natr_pct"))
    natr_val = min(0.50, max(0.0, natr_raw)) if natr_raw is not None else 0.015
    bvr_raw = _safe_finite(row.get("bar_vol_ratio"))
    bvr_val = max(0.0, bvr_raw) if bvr_raw is not None else 1.0
    vz_raw = _safe_finite(row.get("vol_zscore"))
    vz_val = vz_raw if vz_raw is not None else 0.0
    mfo_raw = _safe_finite(row.get("move_from_open_pct"))
    mfo_val = mfo_raw if mfo_raw is not None else chg
    eff_mtf = min(100.0, max(0.0, mtf_score)) if mtf_score is not None else 50.0

    raw_macro = row.get("macro_regime")
    if raw_macro is None and isinstance(market_indicator_mtf_sync, Mapping):
        raw_macro = market_indicator_mtf_sync.get("macro_regime")
    macro_lit: Literal[-1, 0, 1]
    if raw_macro in (-1, 0, 1) and not isinstance(raw_macro, bool):
        macro_lit = raw_macro
    elif "LONG" in sync_state:
        macro_lit = 1
    elif "SHORT" in sync_state:
        macro_lit = -1
    else:
        macro_lit = 0

    crash_detected = bool(
        row.get("crash_detected")
        or (
            isinstance(market_indicator_mtf_sync, Mapping)
            and market_indicator_mtf_sync.get("crash_detected")
        )
    )
    stress_vix = _safe_finite(row.get("stress_vix_level"))
    if stress_vix is None and isinstance(market_indicator_mtf_sync, Mapping):
        stress_vix = _safe_finite(market_indicator_mtf_sync.get("stress_vix_level"))

    res_conv = _safe_finite(row.get("research_conviction_score"))
    if res_conv is None:
        res_conv = _safe_finite(playback_ctx.get("research_conviction_score"))
    if res_conv is None:
        if hist_tier == "PROVEN_POSITIVE_EDGE":
            res_conv = 85.0
        elif hist_tier == "MIXED_POSITIVE_WINRATE":
            res_conv = 65.0
        else:
            res_conv = 55.0
    res_conv_val = min(100.0, max(0.0, res_conv))

    prewall_cutoff = str(
        playback_ctx.get("prewall_cutoff_date")
        or playback_ctx.get("prewall_cutoff_iso")
        or conv.PREWALL_CUTOFF_ISO
    ).strip()
    as_of_ns_raw = playback_ctx.get("as_of_ns")
    as_of_ns = (
        int(as_of_ns_raw)
        if isinstance(as_of_ns_raw, int) and not isinstance(as_of_ns_raw, bool) and as_of_ns_raw > 0
        else None
    )

    opp_inp = conv.SymbolPlaybackQualityInput(
        symbol=sym,
        side="LONG" if side == "BUY" else "SHORT",
        session=session_lit,
        spread_bps=Decimal(str(round(max(0.0, spread_bps if spread_bps is not None else 5.0), 4))),
        dollar_vol_usd=Decimal(str(round(max(0.0, dollar_vol), 2))),
        natr_pct=Decimal(str(round(natr_val, 6))),
        mtf_alignment_score=Decimal(str(round(eff_mtf, 4))),
        intervals_available_count=iv_val,
        tod_rvol=Decimal(str(round(max(0.0, tod_rvol if tod_rvol is not None else 0.0), 4))),
        bar_vol_ratio=Decimal(str(round(bvr_val, 4))),
        vol_buildup_ratio=Decimal(
            str(round(max(0.0, vol_buildup if vol_buildup is not None else 1.0), 4))
        ),
        vol_zscore=Decimal(str(round(vz_val, 4))),
        move_from_open_pct=Decimal(str(round(mfo_val, 4))),
        n_ignition_events=n_ign_val,
        n_reconcile_events=n_rec_val,
        ignition_1r_hit_rate=Decimal(str(round(hit_1r_val, 4))),
        ignition_stop_survival_rate=Decimal(str(round(surv_val, 4))),
        reconcile_reversal_hit_rate=Decimal(str(round(rec_hit_val, 4))),
        macro_regime=macro_lit,
        crash_detected=crash_detected,
        stress_vix_level=(
            Decimal(str(round(max(0.0, stress_vix), 4))) if stress_vix is not None else None
        ),
        research_conviction_score=Decimal(str(round(res_conv_val, 4))),
        prewall_cutoff_date=prewall_cutoff,
        as_of_ns=as_of_ns,
    )
    opp_conf = conv.evaluate_symbol_opportunity_confidence(
        opp_inp, sec_advisory_only=sec_advisory_only
    )

    explicit_pb = _first_int(playback_ctx, "playback_event_count")
    pb_count = (
        max(0, explicit_pb)
        if explicit_pb is not None
        else int(opp_conf.n_ignition_events + opp_conf.n_reconcile_events)
    )
    iv_session_raw = (
        _safe_finite(playback_ctx.get("intervals_available_session"))
        or _safe_finite(playback_ctx.get("intervals_available_session_median"))
        or _safe_finite(row.get("intervals_available_session"))
        or _safe_finite(row.get("intervals_available_session_median"))
        or _safe_finite(mtf_sum.get("intervals_available_session"))
    )
    iv_session = (
        round(min(5.0, max(0.0, iv_session_raw)), 4)
        if iv_session_raw is not None
        else float(iv_val)
    )
    max_mult = _compute_auto_leverage_max_multiplier(
        sym=sym,
        side=side,
        session=session_lit,
        leverage_tier=opp_conf.leverage_tier,
    )
    return {
        "symbol_quality_score": round(float(opp_conf.symbol_quality_score), 4),
        "playback_event_count": pb_count,
        "intervals_available_session": iv_session,
        "scarcity_penalized": bool(opp_conf.scarcity_penalized),
        "opportunity_confidence": round(float(opp_conf.confidence_score), 6),
        "early_extreme_volume_confirmed": bool(opp_conf.early_extreme_volume_confirmed),
        "recommended_auto_leverage_tier": opp_conf.leverage_tier,
        "auto_leverage_max_multiplier": max_mult,
    } | (
        {
            "sec_advisory_only": bool(opp_conf.sec_advisory_only),
            "sec_flags_order_eligible": bool(opp_conf.sec_flags_order_eligible),
        }
        if environment is not None
        else {}
    )


def compute_first_hint_unusual_volume_movers(
    candidates: Sequence[Mapping[str, Any]],
    *,
    snap_meta: Mapping[str, Mapping[str, Any]] | None = None,
    historical_edge_by_symbol: Mapping[str, Mapping[str, Any]] | None = None,
    market_indicator_mtf_sync: Mapping[str, Any] | None = None,
    playback_manifest_dir: Path | None = None,
    playback_by_symbol: Mapping[str, Mapping[str, Any]] | None = None,
    min_abs_move_pct: float = FIRST_HINT_MIN_ABS_MOVE_PCT,
    max_abs_move_pct: float = FIRST_HINT_MAX_ABS_MOVE_PCT,
    min_price: float = FIRST_HINT_MIN_PRICE,
    min_dollar_vol: float = FIRST_HINT_MIN_DOLLAR_VOL,
    max_spread_bps: float = FIRST_HINT_MAX_SPREAD_BPS,
    min_tod_rvol: float = FIRST_HINT_MIN_TOD_RVOL,
    min_vol_buildup_ratio: float = FIRST_HINT_MIN_VOL_BUILDUP_RATIO,
    min_hidden_vol_ratio: float = FIRST_HINT_MIN_HIDDEN_VOL_RATIO,
    min_darkpool_trf_ratio: float = FIRST_HINT_MIN_DARKPOOL_TRF_RATIO,
    top_n: int = 15,
    environment: Literal["PAPER", "LIVE", "SIM"] | None = None,
    paper_feedback_reporting: bool = False,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Isolate pre-parabolic First-Hint Unusual Volume Ignition before parabolic extension."""
    merged = _merge_first_hint_rows(candidates, snap_meta)
    pb_lookup: Mapping[str, Mapping[str, Any]] = (
        playback_by_symbol
        if playback_by_symbol is not None
        else _load_persymbol_mtf_playback_lookup(playback_manifest_dir)
    )
    first_hint: list[dict[str, Any]] = []
    anomalies: list[dict[str, Any]] = []
    trigger_counts: dict[str, int] = {
        "tod_rvol": 0,
        "vol_buildup_ratio": 0,
        "hidden_vol_ratio": 0,
        "darkpool_trf_ratio": 0,
    }
    sync_state = str((market_indicator_mtf_sync or {}).get("mtf_sync_state") or "UNKNOWN")

    for sym, row in merged.items():
        px = _safe_finite(
            row.get("last_price") if row.get("last_price") is not None else row.get("price")
        )
        chg = _safe_finite(
            row.get("daily_change_pct")
            if row.get("daily_change_pct") is not None
            else row.get("session_move_pct")
        )
        dollar_vol = _safe_finite(row.get("dollar_vol"))
        spread_bps = _safe_finite(row.get("spread_bps"))
        if px is None or px <= 0.0 or chg is None or dollar_vol is None:
            continue

        tod_rvol = _safe_finite(
            row.get("tod_rvol")
            if row.get("tod_rvol") is not None
            else (
                row.get("rvol_normalized")
                if row.get("rvol_normalized") is not None
                else row.get("rvol")
            )
        )
        vol_buildup = _safe_finite(row.get("vol_buildup_ratio"))
        hidden_vol = _safe_finite(
            row.get("hidden_volume_ratio")
            if row.get("hidden_volume_ratio") is not None
            else row.get("hidden_vol_ratio")
        )
        trf_ratio = _safe_finite(row.get("darkpool_trf_ratio"))

        abs_chg = abs(chg)
        eff_rvol = tod_rvol or 0.0
        triggers: list[str] = []
        if tod_rvol is not None and tod_rvol >= min_tod_rvol:
            triggers.append(f"tod_rvol>={min_tod_rvol:g}")
        if (
            vol_buildup is not None
            and vol_buildup >= min_vol_buildup_ratio
            and abs_chg >= FIRST_HINT_MIN_VOL_BUILDUP_MOVE_PCT
        ):
            triggers.append(f"vol_buildup>={min_vol_buildup_ratio:g}")
        if (
            hidden_vol is not None
            and hidden_vol >= min_hidden_vol_ratio
            and eff_rvol >= FIRST_HINT_MIN_HIDDEN_VOL_TOD_RVOL
        ):
            triggers.append(f"hidden_vol>={min_hidden_vol_ratio:g}")
        if (
            trf_ratio is not None
            and trf_ratio >= min_darkpool_trf_ratio
            and (
                eff_rvol >= FIRST_HINT_MIN_TRF_TOD_RVOL
                or abs_chg >= FIRST_HINT_MIN_VOL_BUILDUP_MOVE_PCT
            )
        ):
            triggers.append(f"darkpool_trf>={min_darkpool_trf_ratio:g}")
        _, _, explosive_runner_fn = _paper_farm_early_helpers()
        explosive_scout = bool(explosive_runner_fn(row))
        if not triggers and explosive_scout:
            triggers.append("early_runner_surge")
        if not triggers or (
            dollar_vol < min_dollar_vol and not (explosive_scout and dollar_vol >= 1_500_000.0)
        ):
            continue

        pre_parabolic = (
            min_abs_move_pct <= abs_chg <= max_abs_move_pct
            and px >= min_price
            and (spread_bps is None or spread_bps <= max_spread_bps)
        )
        scout_admitted = (not pre_parabolic) and explosive_scout
        fh_stage = (
            "FIRST_HINT_UNUSUAL_VOLUME"
            if pre_parabolic
            else ("EARLY_RUNNER_SCOUT" if scout_admitted else "EXTENDED_UNUSUAL_VOLUME")
        )
        fh_anom_stage = (
            "FIRST_HINT_PRE_PARABOLIC"
            if pre_parabolic
            else ("EARLY_RUNNER_SCOUT" if scout_admitted else "EXTENDED_UNUSUAL_VOLUME")
        )

        hist_edge_entry = dict(pb_lookup.get(sym) or {}) | dict(
            (historical_edge_by_symbol or {}).get(sym) or {}
        )
        hist_ctx = (
            dict(pb_lookup.get(sym) or {}) | dict(raw_hc)
            if isinstance((raw_hc := row.get("historical_context")), Mapping)
            else dict(hist_edge_entry)
        )
        mtf_sum = dict(row["mtf_summary"]) if isinstance(row.get("mtf_summary"), Mapping) else {}
        sec_score = _safe_finite(row.get("sec_catalyst_score")) or 0.0
        mtf_score = _safe_finite(mtf_sum.get("mtf_alignment_score"))
        hist_tier = (
            "NEGATIVE_PREWALL_EDGE"
            if any(
                _is_negative_prewall_edge_profile(src)
                for src in (
                    row,
                    mtf_sum,
                    hist_ctx,
                    pb_lookup.get(sym),
                    (historical_edge_by_symbol or {}).get(sym),
                )
            )
            else str(
                row.get("historical_edge_tier")
                or mtf_sum.get("historical_edge_tier")
                or hist_ctx.get("historical_edge_tier")
                or "UNMAPPED"
            ).strip()
        )
        raw_side = str(row.get("side") or "").strip().upper()
        side = raw_side if raw_side in {"BUY", "SELL"} else ("BUY" if chg >= 0.0 else "SELL")
        eff_aligned = _first_int(
            mtf_sum,
            "intervals_aligned_long" if side == "BUY" else "intervals_aligned_short",
        )
        if eff_aligned is None:
            eff_aligned = _first_int(
                row,
                "intervals_aligned_long" if side == "BUY" else "intervals_aligned_short",
            )
        critical_extreme_capture = bool(
            px >= 10.0
            and dollar_vol >= 25_000_000.0
            and eff_rvol >= 25.0
            and abs_chg >= min_abs_move_pct
            and (spread_bps is None or spread_bps <= 300.0)
            and eff_aligned is not None
            and eff_aligned >= 4
            and hist_tier != "NEGATIVE_PREWALL_EDGE"
        )
        vwap_dist = _safe_finite(row.get("vwap_dist_pct"))
        avwap_dist = _safe_finite(row.get("avwap_dist_pct"))
        avwap_px = _safe_finite(
            row.get("avwap_price") or row.get("avwap_trigger_price") or row.get("vwap")
        )

        ex_raw = str(row.get("exchange") or row.get("tv_exchange") or "NASDAQ").strip().upper()
        tv_ex = _TV_EXCHANGE_MAP.get(ex_raw, "NASDAQ")
        raw_tv = str(row.get("tv_symbol") or "").strip().upper()
        tv_sym = raw_tv if ":" in raw_tv else f"{tv_ex}:{sym}"

        # Option A pre-wall calibrated ranking formula + MTF/SEC/historical edge tie-breakers.
        uv_strength = (
            14.0 * math.log1p(min(max(eff_rvol, 0.0), 100.0))
            + 3.0 * max(0.0, vol_buildup or 0.0)
            + 5.0 * min(abs_chg, 12.0)
            + 4.0 * math.log1p(max(0.0, dollar_vol / 10_000_000.0))
            + (10.0 * trf_ratio if trf_ratio is not None else 0.0)
            + (2.5 * max(0.0, (hidden_vol or 1.0) - 1.0) if hidden_vol is not None else 0.0)
        )
        liq_score = -(min(8.0, (spread_bps or 0.0) * 0.2) if spread_bps is not None else 0.0)
        sweet_spot_bonus = 2.0 if 1.2 <= abs_chg <= 6.0 else 0.0
        vwap_bonus = (
            2.5
            if (vwap_dist is not None and -1.5 <= vwap_dist <= 4.5)
            or (avwap_dist is not None and -1.5 <= avwap_dist <= 4.5)
            else 0.0
        )
        edge_bonus = (
            4.0
            if hist_tier == "PROVEN_POSITIVE_EDGE"
            else (1.5 if hist_tier == "MIXED_POSITIVE_WINRATE" else 0.0)
        )
        mtf_bonus = (
            (mtf_score - 50.0) * 0.12
            if mtf_score is not None and side == "BUY"
            else ((50.0 - mtf_score) * 0.12 if mtf_score is not None else 0.0)
        )
        cat_bonus = min(6.0, sec_score * 0.6)
        hint_score = round(
            max(
                0.0,
                uv_strength
                + liq_score
                + sweet_spot_bonus
                + vwap_bonus
                + edge_bonus
                + mtf_bonus
                + cat_bonus,
            ),
            2,
        )

        record: dict[str, Any] = {
            "symbol": sym,
            "tv_symbol": tv_sym,
            "exchange": tv_ex,
            "side": side,
            "stage": (
                "CRITICAL_EXTREME_VOLUME_CAPTURE"
                if (critical_extreme_capture and not pre_parabolic)
                else fh_stage
            ),
            "anomaly_stage": (
                "CRITICAL_EXTREME_VOLUME_CAPTURE"
                if (critical_extreme_capture and not pre_parabolic)
                else fh_anom_stage
            ),
            "pre_parabolic": pre_parabolic,
            "early_stage_opportunity": bool(pre_parabolic or scout_admitted),
            "critical_extreme_capture": critical_extreme_capture,
            "session": row.get("session"),
            "last_price": round(px, 4),
            "prior_close": row.get("prior_close"),
            "daily_change_pct": round(chg, 2),
            "session_move_pct": round(chg, 2),
            "dollar_vol": round(dollar_vol, 2),
            "spread_bps": spread_bps,
            "tod_rvol": round(tod_rvol, 2) if tod_rvol is not None else None,
            "rvol": round(tod_rvol, 2) if tod_rvol is not None else None,
            "vol_buildup_ratio": round(vol_buildup, 2) if vol_buildup is not None else None,
            "hidden_volume_ratio": round(hidden_vol, 2) if hidden_vol is not None else None,
            "darkpool_trf_ratio": round(trf_ratio, 4) if trf_ratio is not None else None,
            "vwap_dist_pct": round(vwap_dist, 2) if vwap_dist is not None else None,
            "is_true_anchored_vwap": row.get("is_true_anchored_vwap") is True,
            "avwap_price": round(avwap_px, 4) if avwap_px is not None else None,
            "avwap_dist_pct": round(avwap_dist, 2) if avwap_dist is not None else None,
            "ignition_triggers": triggers,
            "ignition_triggers_count": len(triggers),
            "mtf_alignment_score": mtf_score,
            "mtf_sync_state": str(mtf_sum.get("mtf_sync_state") or sync_state),
            "recommended_side": mtf_sum.get("recommended_side"),
            "mtf_summary": mtf_sum,
            "sec_catalyst_score": round(sec_score, 2),
            "sec_catalyst_summary": row.get("sec_catalyst_summary") or {},
            "historical_edge_tier": hist_tier,
            "historical_sharpe": hist_ctx.get("historical_sharpe"),
            "historical_win_rate": hist_ctx.get("historical_win_rate"),
            "historical_profit_factor": hist_ctx.get("historical_profit_factor"),
            "historical_context": hist_ctx,
            "first_hint_score": hint_score,
            "score": hint_score,
            "ranking_reason": row.get("ranking_reason"),
            "market_feed_reason": row.get("market_feed_reason"),
        }
        dec_input = dict(record)
        for fwd_key in (
            "liquidity_tier",
            "technical_alignment_score",
            "peak_confirmed",
            "oversold_climax_confirmed",
            "potential_category",
            "setup_signal",
            "setup_archetype",
            "avwap_reclaim",
            "unusual_volume_buildup",
            "first_hint_uv_ignition",
            "adverse_selection_watch",
            "adverse_selection_blocked",
            "is_flagship_liquid",
            "hidden_vol_ratio",
        ):
            if row.get(fwd_key) is not None:
                dec_input[fwd_key] = row.get(fwd_key)
        dec = evaluate_decisive_moment_and_quality(
            dec_input,
            mtf_sync=market_indicator_mtf_sync,
            side=side,
            environment=environment,
            paper_feedback_reporting=paper_feedback_reporting,
        )
        record.update(dec)
        if PAPER_POLICY_OBSERVATION in dec:
            tag = record[PAPER_POLICY_OBSERVATION]
            tag["effect"]["stage"] = "first_hint_without_policy"
            tag["file_state"] = "UNKNOWN"
        record.update(
            _compute_first_hint_opportunity_enrichment(
                sym=sym,
                side=side,
                row=row,
                hist_ctx=hist_ctx,
                hist_edge_entry=hist_edge_entry,
                mtf_sum=mtf_sum,
                market_indicator_mtf_sync=market_indicator_mtf_sync,
                chg=chg,
                dollar_vol=dollar_vol,
                spread_bps=spread_bps,
                tod_rvol=tod_rvol,
                vol_buildup=vol_buildup,
                mtf_score=mtf_score,
                hist_tier=hist_tier,
                sync_state=sync_state,
                environment=environment,
            )
        )
        row_sess = str(row.get("session") or "RTH")
        early_bp = _build_volume_breakpoint_payload(
            row, active_session=row_sess, chg=chg, thresholds=None
        )
        is_rocket = _is_early_momentum_rocket(
            row,
            px=px,
            dollar_vol=dollar_vol,
            spread_bps=spread_bps,
            chg=chg,
            tod_rvol=float(early_bp["tod_rvol"]),
            bar_vol_ratio=float(early_bp["bar_vol_ratio"]),
            vol_buildup=float(early_bp["vol_buildup_ratio"]),
        )
        record["early_momentum_rocket"] = is_rocket
        anomalies.append(record)
        if pre_parabolic or scout_admitted or critical_extreme_capture:
            first_hint.append(record)
            if tod_rvol is not None and tod_rvol >= min_tod_rvol:
                trigger_counts["tod_rvol"] += 1
            if (
                vol_buildup is not None
                and vol_buildup >= min_vol_buildup_ratio
                and abs_chg >= FIRST_HINT_MIN_VOL_BUILDUP_MOVE_PCT
            ):
                trigger_counts["vol_buildup_ratio"] += 1
            if hidden_vol is not None and hidden_vol >= min_hidden_vol_ratio:
                trigger_counts["hidden_vol_ratio"] += 1
            if trf_ratio is not None and trf_ratio >= min_darkpool_trf_ratio:
                trigger_counts["darkpool_trf_ratio"] += 1

    first_hint.sort(
        key=lambda r: (
            -float(r["first_hint_score"]),
            float(r["spread_bps"]) if r["spread_bps"] is not None else 999.0,
            -float(r["dollar_vol"]),
            r["symbol"],
        )
    )
    anomalies.sort(
        key=lambda r: (
            0 if r["pre_parabolic"] else 1,
            -float(r["first_hint_score"]),
            -float(r["dollar_vol"]),
            r["symbol"],
        )
    )
    top_fh = [r | {"rank": idx} for idx, r in enumerate(first_hint[: max(1, int(top_n))], 1)]
    top_anoms = [r | {"rank": idx} for idx, r in enumerate(anomalies[: max(1, int(top_n)) * 2], 1)]
    disarmed_fh_n = sum(
        1 for r in first_hint if float(r.get("decisive_confidence_score") or 0.0) < 70.0
    )
    decisive_fh_n = len(first_hint) - disarmed_fh_n
    summary = {
        "schema_version": "tier0.first-hint-summary.v1",
        "prewall_calibration_option": "Option_A_prewall_20261015",
        "first_hint_count": len(first_hint),
        "emitted_first_hint_count": len(top_fh),
        "decisive_candidates_count": decisive_fh_n,
        "disarmed_false_alarms_count": disarmed_fh_n,
        "anomalies_count": len(anomalies),
        "mtf_sync_state": sync_state,
        "top_symbol": top_fh[0]["symbol"] if top_fh else None,
        "top_tv_symbol": top_fh[0]["tv_symbol"] if top_fh else None,
        "triggers_breakdown": trigger_counts,
        "thresholds": {
            "min_abs_move_pct": float(min_abs_move_pct),
            "max_abs_move_pct": float(max_abs_move_pct),
            "min_price": float(min_price),
            "min_dollar_vol": float(min_dollar_vol),
            "max_spread_bps": float(max_spread_bps),
            "min_tod_rvol": float(min_tod_rvol),
            "min_vol_buildup_ratio": float(min_vol_buildup_ratio),
            "min_hidden_vol_ratio": float(min_hidden_vol_ratio),
            "min_darkpool_trf_ratio": float(min_darkpool_trf_ratio),
        },
    }
    return top_fh, top_anoms, summary


def _extract_symbol_min_trails(doc: Mapping[str, Any]) -> dict[str, float]:
    """Extract PIT-calibrated per-symbol min_trailing_pct clamped strictly <= risk.py 2.00%."""
    max_trail = float(rk.MAX_STOP_LOSS_PCT)
    out: dict[str, float] = {}
    for key in (
        "per_symbol_min_trailing_pct",
        "symbol_min_trailing_pct",
        "min_trailing_pct_by_symbol",
    ):
        raw_map = doc.get(key)
        if isinstance(raw_map, Mapping):
            for sym, val in raw_map.items():
                sym_u = str(sym or "").strip().upper()
                v = _f(val, -1.0)
                if sym_u and 0.0 < v <= max_trail:
                    out[sym_u] = round(v, 6)
    for key in ("per_symbol_calibration", "symbols", "symbol_profiles", "calibrated_symbols"):
        raw_tbl = doc.get(key)
        if isinstance(raw_tbl, Mapping):
            for sym, row in raw_tbl.items():
                if not isinstance(row, Mapping):
                    continue
                sym_u = str(sym or "").strip().upper()
                v = _f(row.get("min_trailing_pct"), -1.0)
                if sym_u and 0.0 < v <= max_trail and sym_u not in out:
                    out[sym_u] = round(v, 6)
        elif isinstance(raw_tbl, Sequence) and not isinstance(raw_tbl, (str, bytes)):
            for row in raw_tbl:
                if not isinstance(row, Mapping):
                    continue
                sym_u = str(row.get("symbol") or "").strip().upper()
                v = _f(row.get("min_trailing_pct"), -1.0)
                if sym_u and 0.0 < v <= max_trail and sym_u not in out:
                    out[sym_u] = round(v, 6)
    return out


def _parse_strict_iso_date(raw: Any) -> str | None:
    """Return canonical YYYY-MM-DD string iff `raw` is a valid calendar ISO date."""
    if not isinstance(raw, str):
        return None
    val = raw.strip()
    if not _ISO_DATE_RE.match(val):
        return None
    try:
        return date.fromisoformat(val).isoformat()
    except ValueError:
        return None


def _detect_quarantine_marker(doc: Mapping[str, Any]) -> str | None:
    """Return a quarantine reason marker if the manifest carries any QUARANTINED* indicator."""
    if doc.get("quarantined") is True:
        return "quarantined=true"
    containers: list[Mapping[str, Any]] = [doc]
    for sub_key in ("metadata", "provenance"):
        sub = doc.get(sub_key)
        if isinstance(sub, Mapping):
            containers.append(sub)
    for container in containers:
        for key in (
            "status",
            "quarantine_status",
            "manifest_status",
            "validation_status",
            "audit_status",
            "fit_status",
        ):
            raw_val = container.get(key)
            if isinstance(raw_val, str) and "QUARANTINED" in raw_val.strip().upper():
                return f"{key}={raw_val.strip()}"
    return None


def _extract_range_dates(raw: Any) -> list[Any]:
    """Expand a single ISO date or `YYYY-MM-DD..YYYY-MM-DD` range string into raw items."""
    if isinstance(raw, str) and ".." in raw:
        return [part.strip() for part in raw.split("..")]
    return [raw]


def _calibration_cutoff_fields(doc: Mapping[str, Any]) -> tuple[tuple[str, Any], ...]:
    """Collect all top-level and nested cutoff/max-date fields for calibration FIT validation."""
    pit_policy = doc.get("pit_policy")
    metadata = doc.get("metadata")
    provenance = doc.get("provenance")
    return (
        ("prewall_wall_date", doc.get("prewall_wall_date")),
        ("prewall_cutoff_iso", doc.get("prewall_cutoff_iso")),
        ("prewall_cutoff", doc.get("prewall_cutoff")),
        ("fit_cutoff_iso", doc.get("fit_cutoff_iso")),
        ("fit_end_iso", doc.get("fit_end_iso")),
        ("wall_date", doc.get("wall_date")),
        ("pit_wall_date", doc.get("pit_wall_date")),
        ("cutoff_iso", doc.get("cutoff_iso")),
        ("max_date", doc.get("max_date")),
        ("max_trade_date", doc.get("max_trade_date")),
        (
            "pit_policy.wall_date",
            pit_policy.get("wall_date") if isinstance(pit_policy, Mapping) else None,
        ),
        (
            "pit_policy.prewall_cutoff_iso",
            pit_policy.get("prewall_cutoff_iso") if isinstance(pit_policy, Mapping) else None,
        ),
        (
            "pit_policy.fit_cutoff_iso",
            pit_policy.get("fit_cutoff_iso") if isinstance(pit_policy, Mapping) else None,
        ),
        (
            "metadata.wall_date",
            metadata.get("wall_date") if isinstance(metadata, Mapping) else None,
        ),
        (
            "metadata.prewall_cutoff_iso",
            metadata.get("prewall_cutoff_iso") if isinstance(metadata, Mapping) else None,
        ),
        (
            "metadata.fit_cutoff_iso",
            metadata.get("fit_cutoff_iso") if isinstance(metadata, Mapping) else None,
        ),
        (
            "provenance.wall_date",
            provenance.get("wall_date") if isinstance(provenance, Mapping) else None,
        ),
        (
            "provenance.prewall_wall_date",
            provenance.get("prewall_wall_date") if isinstance(provenance, Mapping) else None,
        ),
        (
            "provenance.prewall_cutoff_iso",
            provenance.get("prewall_cutoff_iso") if isinstance(provenance, Mapping) else None,
        ),
        (
            "provenance.fit_cutoff_iso",
            provenance.get("fit_cutoff_iso") if isinstance(provenance, Mapping) else None,
        ),
    )


def _validate_strict_fit_manifest(
    doc: Mapping[str, Any],
    *,
    cutoff_fields: Sequence[tuple[str, Any]],
    require_split_bounds: bool,
    require_fit_cutoff_or_floor_provenance: bool = True,
) -> tuple[bool, str | None, str | None]:
    """Fail-closed validator for strict FIT <= 2026-10-01 manifests (tuning & calibration)."""
    q_marker = _detect_quarantine_marker(doc)
    if q_marker is not None:
        return False, None, f"quarantined_manifest:{q_marker}"

    present_cutoffs: list[tuple[str, Any]] = [
        (name, val)
        for name, val in cutoff_fields
        if val is not None and (not isinstance(val, str) or val.strip() != "")
    ]
    if not present_cutoffs:
        return False, None, "invalid_or_missing_cutoff:missing"

    resolved_cutoff: str | None = None
    has_explicit_fit_cutoff = False
    for name, raw_val in present_cutoffs:
        parsed_c = _parse_strict_iso_date(raw_val)
        if parsed_c is None:
            return False, None, f"invalid_or_missing_cutoff:{name}={raw_val!r}"
        if parsed_c > STRICT_FIT_CUTOFF_ISO:
            return False, parsed_c, f"post_fit_cutoff_or_postwall_date:{name}={parsed_c}"
        if resolved_cutoff is None:
            resolved_cutoff = parsed_c
        if name == "fit_cutoff_iso" or name.endswith(".fit_cutoff_iso"):
            has_explicit_fit_cutoff = True

    # Inspect all split-bound containers (`prewall_split`, top-level `train_days`/`val_days`,
    # `sessions`, `split_bounds`/`split`, and `provenance.split_config`).
    date_items: list[tuple[str, Any]] = []
    has_train_bound = False
    has_val_bound = False
    has_floor_provenance_span = False

    def _collect_list(field_label: str, raw_seq: Any) -> tuple[bool, str | None]:
        if raw_seq is None:
            return False, None
        if isinstance(raw_seq, (str, bytes)) or not isinstance(raw_seq, Sequence):
            return False, f"malformed_split_bound:{field_label}"
        if len(raw_seq) == 0:
            return False, None
        for item in raw_seq:
            date_items.append((field_label, item))
        return True, None

    def _collect_floor_provenance_span(field_label: str, raw_span: Any) -> tuple[bool, str | None]:
        if raw_span is None:
            return False, None
        if isinstance(raw_span, str):
            parts = _extract_range_dates(raw_span)
            if len(parts) < 2:
                return False, f"malformed_split_bound:{field_label}={raw_span!r}"
            for part in parts:
                date_items.append((field_label, part))
            return True, None
        if isinstance(raw_span, Mapping):
            span_found = False
            for rk_name in ("date_span", "floor_date_span", "fit_window", "date_range"):
                rval = raw_span.get(rk_name)
                if rval is not None:
                    parts = _extract_range_dates(rval)
                    if len(parts) < 2:
                        return False, f"malformed_split_bound:{field_label}.{rk_name}={rval!r}"
                    for part in parts:
                        date_items.append((f"{field_label}.{rk_name}", part))
                    span_found = True
            for start_k, end_k in (
                ("start_date", "end_date"),
                ("min_trade_date", "max_trade_date"),
                ("fit_start", "fit_end"),
                ("min_date", "max_date"),
            ):
                s_val = raw_span.get(start_k)
                e_val = raw_span.get(end_k)
                if s_val is not None or e_val is not None:
                    if s_val is None or e_val is None:
                        return (
                            False,
                            f"malformed_split_bound:{field_label}.{start_k}/{end_k}",
                        )
                    date_items.append((f"{field_label}.{start_k}", s_val))
                    date_items.append((f"{field_label}.{end_k}", e_val))
                    span_found = True
            for extra_k in ("fit_cutoff_iso", "cutoff_iso"):
                ev = raw_span.get(extra_k)
                if ev is not None:
                    date_items.append((f"{field_label}.{extra_k}", ev))
            if not span_found:
                return False, f"malformed_split_bound:{field_label}:missing_span"
            return True, None
        return False, f"malformed_split_bound:{field_label}"

    split_containers: list[tuple[str, Mapping[str, Any]]] = [("root", doc)]
    for ck in ("prewall_split", "sessions", "split_bounds", "split"):
        sub = doc.get(ck)
        if sub is not None:
            if not isinstance(sub, Mapping):
                return False, resolved_cutoff, f"malformed_split_bound:{ck}"
            split_containers.append((ck, sub))

    for prefix, container in split_containers:
        for lk, is_train, is_val in (
            ("train_days", True, False),
            ("val_days", False, True),
            ("holdout_days", False, True),
            ("test_days", False, True),
            ("fit_days", True, False),
            ("calibration_days", True, False),
            ("sessions_used", True, False),
            ("purge_gap_days", False, False),
        ):
            if lk in container and container[lk] is not None:
                ok_l, err_l = _collect_list(f"{prefix}.{lk}", container[lk])
                if err_l is not None:
                    return False, resolved_cutoff, err_l
                if ok_l:
                    has_train_bound = has_train_bound or is_train
                    has_val_bound = has_val_bound or is_val
        for sk, is_train, is_val in (
            ("train_start", True, False),
            ("train_end", True, False),
            ("val_start", False, True),
            ("val_end", False, True),
            ("holdout_start", False, True),
            ("holdout_end", False, True),
            ("test_start", False, True),
            ("test_end", False, True),
            ("fit_start", True, False),
            ("fit_end", True, False),
            ("max_date", False, False),
            ("max_trade_date", False, False),
        ):
            if sk in container and container[sk] is not None:
                date_items.append((f"{prefix}.{sk}", container[sk]))
                has_train_bound = has_train_bound or is_train
                has_val_bound = has_val_bound or is_val
        for wk in ("fit_window", "calibration_window", "prewall_window", "date_range"):
            wval = container.get(wk)
            if wval is not None:
                for part in _extract_range_dates(wval):
                    date_items.append((f"{prefix}.{wk}", part))

    # Inspect explicit floor provenance date spans (root and nested under `provenance`).
    prov_obj = doc.get("provenance")
    floor_span_containers: list[tuple[str, Mapping[str, Any]]] = [("root", doc)]
    if isinstance(prov_obj, Mapping):
        floor_span_containers.append(("provenance", prov_obj))
    for prefix, container in floor_span_containers:
        for fk in (
            "floor_provenance",
            "min_trailing_provenance",
            "floor_date_span",
            "min_trailing_date_span",
        ):
            if fk in container and container[fk] is not None:
                ok_fp, err_fp = _collect_floor_provenance_span(f"{prefix}.{fk}", container[fk])
                if err_fp is not None:
                    return False, resolved_cutoff, err_fp
                if ok_fp:
                    has_floor_provenance_span = True

    # Inspect embedded calibration rows for leaked holdout dates and full row date coverage.
    raw_floor = doc.get("per_symbol_min_trailing_floor")
    if isinstance(raw_floor, Sequence) and not isinstance(raw_floor, (str, bytes)):
        dated_floor_syms: set[str] = set()
        all_floor_rows_dated = len(raw_floor) > 0
        for idx, row in enumerate(raw_floor):
            if not isinstance(row, Mapping):
                all_floor_rows_dated = False
                continue
            row_d = row.get("trade_date") or row.get("date")
            row_span = row.get("provenance_date_span") or row.get("date_span")
            row_has_date = False
            if row_d is not None:
                date_items.append((f"per_symbol_min_trailing_floor[{idx}].trade_date", row_d))
                row_has_date = True
            if row_span is not None:
                ok_rs, err_rs = _collect_floor_provenance_span(
                    f"per_symbol_min_trailing_floor[{idx}].date_span", row_span
                )
                if err_rs is not None:
                    return False, resolved_cutoff, err_rs
                row_has_date = row_has_date or ok_rs
            if row_has_date:
                rsym = str(row.get("symbol") or "").strip().upper()
                if rsym:
                    dated_floor_syms.add(rsym)
            else:
                all_floor_rows_dated = False
        if all_floor_rows_dated:
            pct_map = doc.get("per_symbol_min_trailing_pct")
            if isinstance(pct_map, Mapping) and pct_map:
                pct_syms = {str(k).strip().upper() for k in pct_map if str(k).strip()}
                if pct_syms <= dated_floor_syms:
                    has_floor_provenance_span = True
            else:
                has_floor_provenance_span = True
    ho_metrics = doc.get("holdout_metrics")
    if isinstance(ho_metrics, Mapping):
        ho_cal = ho_metrics.get("calibrated")
        if isinstance(ho_cal, Mapping):
            ho_lat = ho_cal.get("latency_table")
            if isinstance(ho_lat, Sequence) and not isinstance(ho_lat, (str, bytes)):
                for idx, row in enumerate(ho_lat):
                    if isinstance(row, Mapping):
                        row_d = row.get("trade_date") or row.get("date")
                        if row_d is not None:
                            date_items.append(
                                (f"holdout_metrics.calibrated.latency_table[{idx}]", row_d)
                            )

    if isinstance(prov_obj, Mapping):
        split_cfg = prov_obj.get("split_config")
        if isinstance(split_cfg, Mapping):
            if split_cfg.get("prewall_cutoff") is not None:
                date_items.append(
                    ("provenance.split_config.prewall_cutoff", split_cfg["prewall_cutoff"])
                )
            for wk, is_train, is_val in (
                ("tuning_window", True, False),
                ("holdout_window", False, True),
            ):
                wval = split_cfg.get(wk)
                if wval is not None:
                    parts = _extract_range_dates(wval)
                    for part in parts:
                        date_items.append((f"provenance.split_config.{wk}", part))
                    if parts:
                        has_train_bound = has_train_bound or is_train
                        has_val_bound = has_val_bound or is_val

    for field_label, raw_d in date_items:
        parsed_d = _parse_strict_iso_date(raw_d)
        if parsed_d is None:
            return False, resolved_cutoff, f"malformed_split_bound:{field_label}={raw_d!r}"
        if parsed_d > STRICT_FIT_CUTOFF_ISO:
            return (
                False,
                resolved_cutoff,
                f"split_bound_exceeds_fit_cutoff:{field_label}={parsed_d}",
            )

    if require_split_bounds and not (has_train_bound and has_val_bound):
        return False, resolved_cutoff, "missing_split_bounds"

    if require_fit_cutoff_or_floor_provenance and not (
        has_explicit_fit_cutoff or has_floor_provenance_span
    ):
        return False, resolved_cutoff, "missing_fit_cutoff_or_floor_provenance"

    return True, resolved_cutoff, None


def load_extreme_mover_calibration(
    manifest_path: Path | None = None,
) -> tuple[dict[str, float], dict[str, float], dict[str, Any]]:
    """Load strict-FIT (<= 2026-10-01) weights & per-symbol min_trailing_pct fail-closed."""
    weights = dict(DEFAULT_EARLY_MOVER_WEIGHTS)
    symbol_min_trails: dict[str, float] = {}
    meta: dict[str, Any] = {
        "source": "deterministic_default",
        "wall_date": STRICT_FIT_CUTOFF_ISO,
        "manifest_loaded": False,
        "applied_weight_count": 0,
        "applied_weight_keys": [],
        "calibrated_symbols_count": 0,
    }
    target_path = manifest_path
    if target_path is None:
        target_path = (
            DEFAULT_HISTORICAL_CALIBRATION_MANIFEST
            if DEFAULT_HISTORICAL_CALIBRATION_MANIFEST.is_file()
            else DEFAULT_PREWALL_CALIBRATION_MANIFEST
        )
    elif (
        not target_path.is_file()
        and target_path == DEFAULT_PREWALL_CALIBRATION_MANIFEST
        and DEFAULT_HISTORICAL_CALIBRATION_MANIFEST.is_file()
    ):
        target_path = DEFAULT_HISTORICAL_CALIBRATION_MANIFEST
    if target_path is None or not target_path.is_file():
        return weights, symbol_min_trails, meta
    try:
        doc = json.loads(target_path.read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError):
        return weights, symbol_min_trails, meta
    if not isinstance(doc, Mapping):
        return weights, symbol_min_trails, meta

    ok_bounds, wall_str, reject_reason = _validate_strict_fit_manifest(
        doc,
        cutoff_fields=_calibration_cutoff_fields(doc),
        require_split_bounds=False,
    )
    if not ok_bounds or wall_str is None:
        reason = reject_reason or "invalid_or_postwall_date:missing"
        logging.getLogger(__name__).warning(
            "extreme_mover_calibration rejected (%s): path=%s; using deterministic_default",
            reason,
            target_path,
        )
        meta["rejected_reason"] = reason
        return weights, symbol_min_trails, meta
    raw_weights: Any = None
    for candidate in (
        doc.get("calibrated_weights"),
        doc.get("best_weights"),
        doc.get("optuna_best_params"),
        doc.get("weights"),
        (doc.get("optuna") or {}).get("best_params")
        if isinstance(doc.get("optuna"), Mapping)
        else None,
    ):
        if isinstance(candidate, Mapping) and candidate:
            raw_weights = candidate
            break
    aliases = {
        "move_weight": ("move_weight", "w_move", "early_move_weight"),
        "rvol_weight": ("rvol_weight", "w_rvol", "early_rvol_weight"),
        "trf_weight": ("trf_weight", "w_trf", "darkpool_weight", "w_short_vol"),
        "trf_block_weight": ("trf_block_weight", "w_trf_block"),
        "vol_buildup_weight": ("vol_buildup_weight", "w_vol_buildup", "w_surge", "surge_weight"),
        "lit_iso_weight": ("lit_iso_weight", "w_lit_iso"),
        "breakout_leader_bonus": (
            "breakout_leader_bonus",
            "w_breakout",
            "breakout_weight",
            "orb_vwap_weight",
        ),
    }
    applied_keys: list[str] = []
    if isinstance(raw_weights, Mapping):
        for target_key, cand_keys in aliases.items():
            for ck in cand_keys:
                if ck in raw_weights:
                    val = _f(raw_weights[ck], -1.0)
                    if 0.1 <= val <= 30.0:
                        weights[target_key] = round(val, 4)
                        applied_keys.append(target_key)
                        break
    symbol_min_trails = _extract_symbol_min_trails(doc)
    if applied_keys or symbol_min_trails:
        meta["source"] = str(target_path)
        meta["wall_date"] = wall_str
        meta["manifest_loaded"] = True
        meta["applied_weight_count"] = len(applied_keys)
        meta["applied_weight_keys"] = sorted(applied_keys)
        meta["calibrated_symbols_count"] = len(symbol_min_trails)
    return weights, symbol_min_trails, meta


def _default_tuning_manifest_path() -> Path:
    env_p = os.environ.get("TIER0_EARLY_MOVER_TUNING_MANIFEST", "").strip()
    if env_p:
        return Path(env_p)
    data_root = _resolve_scanner_data_root()
    return data_root / "manifests" / DEFAULT_EARLY_MOVER_TUNING_FILENAME


def load_early_mover_tuning_manifest(
    path: Path | None = None,
    *,
    max_age_hours: float = EARLY_MOVER_TUNING_MAX_AGE_HOURS,
    now_utc: datetime | None = None,
) -> dict[str, Any]:
    """Fail-closed strict-FIT (<= 2026-10-01) loader for fine-tuned early-mover weights."""
    resolved = path if path is not None else _default_tuning_manifest_path()
    fallback: dict[str, Any] = {
        "loaded": False,
        "source": "default_causal_fallback",
        "tuning_run_id": "default_causal_v1",
        "weights": dict(disc.DEFAULT_EARLY_MOVER_WEIGHTS),
        "applied_weight_count": 0,
        "applied_weight_keys": [],
        "prewall_cutoff_iso": None,
        "rejected_reason": None,
        "generated_at_utc": None,
        "prewall_recall_at_top15": None,
        "prewall_median_ttd_mins": None,
    }

    def _reject(reason: str) -> dict[str, Any]:
        logging.getLogger(__name__).warning(
            "early_mover_tuning_manifest rejected (%s): path=%s; falling back to default_causal_v1",
            reason,
            resolved,
        )
        return fallback | {"rejected_reason": reason}

    if not resolved.is_file():
        return fallback
    try:
        raw = json.loads(resolved.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return _reject("unreadable_or_invalid_json")
    if not isinstance(raw, dict):
        return _reject("non_object_manifest")
    if raw.get("schema_version") != "tier0.early-mover-tuning.v1":
        return _reject(f"unexpected_schema_version:{raw.get('schema_version')!r}")
    if raw.get("paper_only") is not True or raw.get("live_execution_enabled") is not False:
        return _reject("safety_flags_violation")

    ok_bounds, cutoff_str, reject_reason = _validate_strict_fit_manifest(
        raw,
        cutoff_fields=(
            ("prewall_cutoff_iso", raw.get("prewall_cutoff_iso")),
            ("prewall_cutoff", raw.get("prewall_cutoff")),
            ("fit_cutoff_iso", raw.get("fit_cutoff_iso")),
        ),
        require_split_bounds=True,
    )
    if not ok_bounds or cutoff_str is None:
        return _reject(reject_reason or "invalid_or_missing_cutoff:missing")

    weights_raw = raw.get("weights") or raw.get("best_weights")
    if not isinstance(weights_raw, Mapping):
        return _reject("missing_weights")

    applied_weight_keys: list[str] = []
    for key in disc.EARLY_MOVER_WEIGHT_KEYS:
        val = weights_raw.get(key)
        if isinstance(val, bool) or val is None:
            continue
        try:
            fval = float(val)
        except (TypeError, ValueError):
            continue
        if math.isfinite(fval):
            applied_weight_keys.append(key)
    if not applied_weight_keys:
        return _reject("no_valid_tuning_weights")

    gen_raw = raw.get("generated_at_utc")
    if isinstance(gen_raw, str) and gen_raw.strip() and max_age_hours > 0.0:
        try:
            gen_dt = datetime.fromisoformat(gen_raw.replace("Z", "+00:00"))
            if gen_dt.tzinfo is None:
                gen_dt = gen_dt.replace(tzinfo=UTC)
            ref_now = now_utc or datetime.now(UTC)
            age_hours = (ref_now.astimezone(UTC) - gen_dt.astimezone(UTC)).total_seconds() / 3600.0
            if age_hours > max_age_hours:
                return _reject(f"stale_manifest:{age_hours:.1f}h>{max_age_hours:.1f}h")
        except ValueError:
            return _reject("invalid_generated_at_utc")

    val_metrics = raw.get("validation_metrics") or (
        raw.get("prewall_split", {}).get("val_metrics", {})
        if isinstance(raw.get("prewall_split"), Mapping)
        else {}
    )
    val_map: Mapping[str, Any] = val_metrics if isinstance(val_metrics, Mapping) else {}
    run_id = str(raw.get("tuning_run_id") or "tuned_causal_v1").strip() or "tuned_causal_v1"
    return {
        "loaded": True,
        "source": str(resolved),
        "tuning_run_id": run_id,
        "weights": disc.normalize_early_mover_scoring_weights(weights_raw),
        "applied_weight_count": len(applied_weight_keys),
        "applied_weight_keys": sorted(applied_weight_keys),
        "prewall_cutoff_iso": cutoff_str,
        "rejected_reason": None,
        "generated_at_utc": gen_raw if isinstance(gen_raw, str) else None,
        "prewall_recall_at_top15": val_map.get("recall_at_top15"),
        "prewall_median_ttd_mins": val_map.get("median_time_to_first_detect_mins"),
    }


def load_prewall_early_mover_weights(
    manifest_path: Path | None = None,
) -> tuple[dict[str, float], dict[str, Any]]:
    """Load strict-FIT (<= 2026-10-01) early-detection weights with deterministic fallback."""
    weights, _, meta = load_extreme_mover_calibration(manifest_path)
    return weights, meta


def aggregate_finra_trf_ratios(trades: Sequence[Any]) -> dict[str, dict[str, Any]]:
    """Compute FINRA TRF (Exchange.D) darkpool, institutional block & lit ISO sweep metrics."""
    out: dict[str, dict[str, Any]] = {}
    for tr in trades:
        sym = str(_ga(tr, "symbol", "") or "").strip().upper()
        sz = _f(_ga(tr, "size"), 0.0)
        if not sym or sz <= 0.0:
            continue
        px = _f(_ga(tr, "price"), 0.0)
        conds = _parse_trade_conditions(_ga(tr, "conditions"))
        is_odd_lot = ("I" in conds) or (sz < 100.0)
        is_deriv_priced = "4" in conds
        ex = _ga(tr, "exchange")
        ex_str = str(_ga(ex, "value", ex) or "").strip().upper()
        rec = out.setdefault(
            sym,
            {
                "trf_volume": 0.0,
                "trf_round_lot_volume": 0.0,
                "trf_block_volume": 0.0,
                "trf_block_count": 0,
                "darkpool_block_count": 0,
                "trf_block_notional_usd": 0.0,
                "trf_excluded_odd_lot_volume": 0.0,
                "trf_excluded_deriv_volume": 0.0,
                "lit_iso_sweep_volume": 0.0,
                "lit_iso_sweep_count": 0,
                "total_volume": 0.0,
                "darkpool_trf_ratio": 0.0,
                "trf_round_lot_ratio": 0.0,
                "trf_block_ratio": 0.0,
                "lit_iso_sweep_ratio": 0.0,
            },
        )
        rec["total_volume"] += sz
        if ex_str == Exchange.D.value:
            rec["trf_volume"] += sz
            if is_odd_lot:
                rec["trf_excluded_odd_lot_volume"] += sz
            if is_deriv_priced:
                rec["trf_excluded_deriv_volume"] += sz
            if not is_odd_lot and not is_deriv_priced and sz >= 100.0:
                rec["trf_round_lot_volume"] += sz
                notional = sz * px if px > 0.0 else 0.0
                if (px > 0.0 and notional >= 50_000.0) or (px <= 0.0 and sz >= 500.0):
                    rec["trf_block_volume"] += sz
                    rec["trf_block_count"] += 1
                    rec["darkpool_block_count"] += 1
                    rec["trf_block_notional_usd"] = round(
                        float(rec["trf_block_notional_usd"]) + notional, 2
                    )
        elif "F" in conds:
            rec["lit_iso_sweep_volume"] += sz
            rec["lit_iso_sweep_count"] += 1
        denom = max(1.0, float(rec["total_volume"]))
        rec["darkpool_trf_ratio"] = round(float(rec["trf_volume"]) / denom, 4)
        rec["trf_round_lot_ratio"] = round(float(rec["trf_round_lot_volume"]) / denom, 4)
        rec["trf_block_ratio"] = round(float(rec["trf_block_volume"]) / denom, 4)
        rec["lit_iso_sweep_ratio"] = round(float(rec["lit_iso_sweep_volume"]) / denom, 4)
    return out


def lookup_alpaca_paper_borrow(
    symbols: Sequence[str], trading_client: Any, *, as_of: datetime | None = None
) -> dict[str, dict[str, Any]]:
    """Post-selection `alpaca_paper_asset` shortable, ETB borrow, options & TV exchange lookup."""
    reqs = sorted({s.strip().upper() for s in symbols if isinstance(s, str) and s.strip()})
    if not reqs or trading_client is None:
        return {}
    now_iso = (as_of or datetime.now(UTC)).isoformat()
    raw = (
        trading_client.get_all_assets(GetAssetsRequest(status=AssetStatus.ACTIVE))
        if len(reqs) > 10
        else [trading_client.get_asset(s) for s in reqs]
    )
    out: dict[str, dict[str, Any]] = {}
    for asset in raw:
        sym = str(_ga(asset, "symbol", "") or "").strip().upper()
        if sym not in reqs:
            continue
        sh = bool(_ga(asset, "shortable", False))
        bs = _ga(asset, "borrow_status")
        etb = (
            bs == AssetBorrowStatus.EASY_TO_BORROW
            or str(_ga(bs, "value", bs)).strip().lower().endswith("easy_to_borrow")
            if bs is not None
            else bool(_ga(asset, "easy_to_borrow", False))
        )
        raw_attrs = _ga(asset, "attributes") or ()
        attrs = {str(_ga(a, "value", a)).strip().lower() for a in raw_attrs}
        has_options = bool(_ga(asset, "has_options", False)) or ("has_options" in attrs)
        overnight_tradable = bool(_ga(asset, "overnight_tradable", False)) or (
            "overnight_tradable" in attrs
        )
        out[sym] = {
            "shortable": sh,
            "easy_to_borrow": sh and etb,
            "borrow_source": "alpaca_paper_asset",
            "borrow_as_of_utc": now_iso,
            "short_fee_bps": 0.0 if (sh and etb) else 30.0,
            "exchange": normalize_tv_exchange(_ga(asset, "exchange")),
            "has_options": has_options,
            "overnight_tradable": overnight_tradable,
        }
    return out


def _infer_option_side(contract_sym: str, raw_type: Any = None) -> str | None:
    if raw_type is not None:
        raw = str(_ga(raw_type, "value", raw_type) or "").strip().lower()
        if raw.startswith("c"):
            return "call"
        if raw.startswith("p"):
            return "put"
    m = _OCC_SYM_RE.match(contract_sym.strip().upper())
    if m:
        return "call" if m.group(1) == "C" else "put"
    return None


def enrich_opra_uoa_gex(
    candidates: Sequence[Mapping[str, Any]],
    *,
    option_client: Any | None = None,
    trading_client: Any | None = None,
    now_utc: datetime | None = None,
    max_symbols: int = 8,
    time_budget_secs: float = 8.0,
) -> dict[str, dict[str, Any]]:
    """Bounded, fail-closed Alpaca OPRA UOA (`Vol/OI`), Dealer `GEX` & 25d IV Skew overlay."""
    if option_client is None or not candidates or max_symbols <= 0:
        return {}
    now = now_utc or datetime.now(UTC)
    exp_gte = now.date().isoformat()
    exp_lte = (now.date() + timedelta(days=21)).isoformat()
    deadline = time.monotonic() + max(0.5, float(time_budget_secs))

    targets: list[tuple[str, float]] = []
    seen: set[str] = set()
    for row in candidates:
        sym = str(row.get("symbol") or "").strip().upper()
        if not sym or sym in seen:
            continue
        if "has_options" in row and not bool(row.get("has_options")):
            continue
        spot = _f(row.get("last_price"), 0.0)
        if spot <= 0.0:
            continue
        seen.add(sym)
        targets.append((sym, spot))
        if len(targets) >= max_symbols:
            break
    if not targets:
        return {}

    def _enrich_one(item: tuple[str, float]) -> tuple[str, dict[str, Any]]:
        sym, spot = item
        if time.monotonic() >= deadline:
            return sym, dict(_EMPTY_OPRA)
        strike_lo = round(max(0.5, spot * 0.85), 2)
        strike_hi = round(spot * 1.15, 2)
        try:
            chain = option_client.get_option_chain(
                OptionChainRequest(
                    underlying_symbol=sym,
                    feed=OptionsFeed.OPRA,
                    expiration_date_gte=exp_gte,
                    expiration_date_lte=exp_lte,
                    strike_price_gte=strike_lo,
                    strike_price_lte=strike_hi,
                )
            )
        except (APIError, ValueError, TypeError, AttributeError, OSError, RuntimeError):
            return sym, dict(_EMPTY_OPRA)
        if not isinstance(chain, Mapping) or not chain:
            return sym, dict(_EMPTY_OPRA)

        oi_map: dict[str, tuple[float, str | None]] = {}
        if (
            trading_client is not None
            and hasattr(trading_client, "get_option_contracts")
            and time.monotonic() < deadline
        ):
            try:
                resp = trading_client.get_option_contracts(
                    GetOptionContractsRequest(
                        underlying_symbols=[sym],
                        expiration_date_gte=exp_gte,
                        expiration_date_lte=exp_lte,
                        strike_price_gte=str(strike_lo),
                        strike_price_lte=str(strike_hi),
                        limit=100,
                    )
                )
                contracts = _ga(resp, "option_contracts") or ()
                for c in contracts:
                    csym = str(_ga(c, "symbol", "") or "").strip().upper()
                    if not csym:
                        continue
                    oi_val = max(0.0, _f(_ga(c, "open_interest"), 0.0))
                    oi_map[csym] = (oi_val, _infer_option_side(csym, _ga(c, "type")))
            except (APIError, ValueError, TypeError, AttributeError, OSError, RuntimeError):
                oi_map = {}

        vol_map: dict[str, float] = {}
        if hasattr(option_client, "get_option_bars") and time.monotonic() < deadline:
            bar_targets = (
                [k for k, _ in sorted(oi_map.items(), key=lambda kv: (-kv[1][0], kv[0]))[:40]]
                if oi_map
                else list(chain.keys())[:40]
            )
            if bar_targets:
                try:
                    bars_resp = option_client.get_option_bars(
                        OptionBarsRequest(
                            symbol_or_symbols=bar_targets,
                            timeframe=TimeFrame.Day,
                            start=now - timedelta(days=5),
                            end=now,
                        )
                    )
                    bdata = _ga(bars_resp, "data") or {}
                    for csym, blist in bdata.items():
                        if blist:
                            vol_map[str(csym).strip().upper()] = max(
                                0.0, _f(_ga(blist[-1], "volume"), 0.0)
                            )
                except (APIError, ValueError, TypeError, AttributeError, OSError, RuntimeError):
                    vol_map = {}

        call_vol = 0.0
        put_vol = 0.0
        call_oi = 0.0
        put_oi = 0.0
        net_gex = 0.0
        gex_contracts = 0
        best_call_25d: tuple[float, float] | None = None
        best_put_25d: tuple[float, float] | None = None

        all_csyms = set(chain.keys()) | set(oi_map.keys())
        for raw_csym in all_csyms:
            csym = str(raw_csym).strip().upper()
            snap = chain.get(raw_csym) or chain.get(csym)
            oi_val, c_side = oi_map.get(csym, (0.0, None))
            side = c_side or _infer_option_side(csym)
            if side is None:
                continue
            c_vol = vol_map.get(csym, 0.0)
            if c_vol <= 0.0 and snap is not None:
                c_vol = max(0.0, _f(_ga(_ga(snap, "latest_trade"), "size"), 0.0))
            if side == "call":
                call_vol += c_vol
                call_oi += oi_val
            else:
                put_vol += c_vol
                put_oi += oi_val
            if snap is None:
                continue
            greeks = _ga(snap, "greeks")
            gamma = _f(_ga(greeks, "gamma"), 0.0) if greeks is not None else 0.0
            delta = _f(_ga(greeks, "delta"), float("nan")) if greeks is not None else float("nan")
            iv = _f(_ga(snap, "implied_volatility"), 0.0)
            if gamma > 0.0 and oi_val > 0.0:
                sign = 1.0 if side == "call" else -1.0
                net_gex += sign * gamma * oi_val * (spot * spot)
                gex_contracts += 1
            if iv > 0.0 and math.isfinite(delta):
                if side == "call" and 0.10 <= delta <= 0.40:
                    dist = abs(delta - 0.25)
                    if best_call_25d is None or dist < best_call_25d[0]:
                        best_call_25d = (dist, iv)
                elif side == "put" and -0.40 <= delta <= -0.10:
                    dist = abs(delta + 0.25)
                    if best_put_25d is None or dist < best_put_25d[0]:
                        best_put_25d = (dist, iv)

        tot_vol = call_vol + put_vol
        tot_oi = call_oi + put_oi
        vol_oi = round(tot_vol / tot_oi, 4) if tot_oi > 0.0 else None
        cp_ratio = (
            round(call_vol / put_vol, 4)
            if put_vol > 0.0
            else (round(call_oi / put_oi, 4) if put_oi > 0.0 else None)
        )
        gex_out = round(net_gex, 2) if gex_contracts > 0 else None
        iv_skew = (
            round(best_put_25d[1] - best_call_25d[1], 4)
            if best_put_25d is not None and best_call_25d is not None
            else None
        )
        uoa_active = bool(
            (vol_oi is not None and vol_oi >= 1.5)
            or (
                vol_oi is not None
                and vol_oi >= 1.0
                and cp_ratio is not None
                and (cp_ratio >= 2.0 or cp_ratio <= 0.5)
            )
        )
        return sym, {
            "uoa_vol_oi_ratio": vol_oi,
            "uoa_call_put_ratio": cp_ratio,
            "net_dealer_gex_usd": gex_out,
            "iv_skew_25d": iv_skew,
            "uoa_active": uoa_active,
        }

    out: dict[str, dict[str, Any]] = {}
    if len(targets) == 1:
        sym, rec = _enrich_one(targets[0])
        out[sym] = rec
        return out
    with ThreadPoolExecutor(max_workers=min(4, len(targets))) as pool:
        for sym, rec in pool.map(_enrich_one, targets):
            out[sym] = rec
    return out


def _normalize_corp_action_type(raw_bucket: str, item: Any) -> str:
    raw = str(_ga(item, "corporate_action_type", raw_bucket) or raw_bucket).strip().upper()
    singular = raw[:-1] if raw.endswith("S") and raw not in _CORP_ACTION_PRIORITY else raw
    if singular in _CORP_ACTION_PRIORITY:
        return singular
    return raw or "CORPORATE_ACTION"


def enrich_catalyst_and_corp_actions(
    symbols: Sequence[str],
    *,
    news_client: Any | None = None,
    corp_actions_client: Any | None = None,
    now_utc: datetime | None = None,
    news_lookback_hours: int = 24,
    corp_window_days: int = 5,
) -> dict[str, dict[str, Any]]:
    """Bounded post-selection NewsClient (`fiscal.ai`) + CorporateActionsClient (±5d) guard."""
    reqs = sorted({s.strip().upper() for s in symbols if isinstance(s, str) and s.strip()})
    if not reqs or (news_client is None and corp_actions_client is None):
        return {}
    now = now_utc or datetime.now(UTC)
    out: dict[str, dict[str, Any]] = {sym: dict(_EMPTY_CATALYST) for sym in reqs}
    req_set = set(reqs)

    def _fetch_news() -> list[Any]:
        if news_client is None:
            return []
        try:
            res = news_client.get_news(
                NewsRequest(
                    symbols=",".join(reqs),
                    start=now - timedelta(hours=news_lookback_hours),
                    limit=50,
                )
            )
            if isinstance(res, list):
                return res
            data = _ga(res, "data")
            if isinstance(data, Mapping):
                return list(data.get("news") or ())
            return list(_ga(res, "news") or ())
        except (APIError, ValueError, TypeError, AttributeError, OSError, RuntimeError):
            return []

    def _fetch_ca() -> dict[str, list[Any]]:
        if corp_actions_client is None:
            return {}
        try:
            res = corp_actions_client.get_corporate_actions(
                CorporateActionsRequest(
                    symbols=reqs,
                    start=now.date() - timedelta(days=corp_window_days),
                    end=now.date() + timedelta(days=corp_window_days),
                )
            )
            data = _ga(res, "data")
            if isinstance(data, Mapping):
                return {str(k): list(v or ()) for k, v in data.items()}
            return {}
        except (APIError, ValueError, TypeError, AttributeError, OSError, RuntimeError):
            return {}

    with ThreadPoolExecutor(max_workers=2) as pool:
        news_fut = pool.submit(_fetch_news)
        ca_fut = pool.submit(_fetch_ca)
        news_items, ca_map = news_fut.result(), ca_fut.result()

    latest_dt_by_sym: dict[str, datetime] = {}
    for item in news_items:
        item_syms = _ga(item, "symbols") or ()
        created = _ga(item, "created_at")
        created_dt: datetime | None = None
        if isinstance(created, datetime):
            created_dt = created.astimezone(UTC) if created.tzinfo else created.replace(tzinfo=UTC)
        elif isinstance(created, str) and created.strip():
            try:
                parsed = datetime.fromisoformat(created.replace("Z", "+00:00"))
                created_dt = parsed.astimezone(UTC) if parsed.tzinfo else parsed.replace(tzinfo=UTC)
            except ValueError:
                created_dt = None
        src = str(_ga(item, "source", "") or "").strip() or None
        for raw_s in item_syms:
            sym = str(raw_s or "").strip().upper()
            if sym not in req_set:
                continue
            out[sym]["catalyst_news_24h_count"] = int(out[sym]["catalyst_news_24h_count"]) + 1
            if created_dt is not None and (
                sym not in latest_dt_by_sym or created_dt > latest_dt_by_sym[sym]
            ):
                latest_dt_by_sym[sym] = created_dt
                out[sym]["latest_catalyst_utc"] = created_dt.isoformat()
                out[sym]["latest_catalyst_source"] = src

    prio_rank = {name: idx for idx, name in enumerate(_CORP_ACTION_PRIORITY)}
    best_ca_rank: dict[str, int] = {}
    for bucket, items in ca_map.items():
        for item in items:
            sym = str(_ga(item, "symbol", "") or "").strip().upper()
            if sym not in req_set:
                continue
            ca_type = _normalize_corp_action_type(bucket, item)
            rank = prio_rank.get(ca_type, len(_CORP_ACTION_PRIORITY))
            if sym not in best_ca_rank or rank < best_ca_rank[sym]:
                best_ca_rank[sym] = rank
                ex_raw = _ga(item, "ex_date") or _ga(item, "process_date")
                ex_str = (
                    ex_raw.isoformat()
                    if isinstance(ex_raw, (date, datetime))
                    else (str(ex_raw).strip() or None if ex_raw is not None else None)
                )
                out[sym]["corp_action_flag"] = ca_type
                out[sym]["corp_action_ex_date"] = ex_str
    return out


def _observer_enrichment(
    cycle: ObserverCycle, stage: str, account: str | None, now: datetime, **inputs: Any
) -> Any:
    """Reap even a resolver, trickling body or local Parquet reader that exceeds the cutoff."""
    payload = json.dumps([stage, account, now.isoformat(), cycle.deadline, inputs])
    try:
        completed = subprocess.run(
            [
                sys.executable,
                "-c",
                "from tier0_sota.live.scanner import _observer_enrichment_main as run; run()",
            ],
            input=payload,
            capture_output=True,
            text=True,
            timeout=cycle.remaining(),
            check=True,
        )
    except subprocess.TimeoutExpired as exc:
        raise Timeout(f"{stage} worker exceeded the observer deadline") from exc
    except subprocess.CalledProcessError as exc:
        raise RuntimeError(f"{stage} worker failed") from exc
    status, value = json.loads(completed.stdout)
    if status == "timeout":
        raise Timeout(f"{stage} transport timed out")
    if status != "ok":
        raise RuntimeError(f"{stage} source unavailable")
    return value


def _observer_enrichment_main() -> None:
    stage, account, stamp, deadline, inputs = json.load(sys.stdin)
    now = datetime.fromisoformat(stamp)
    cycle = ObserverCycle(now, time.monotonic(), [])
    cycle.deadline = deadline
    try:
        cycle.remaining()
        if stage == "sec":
            directory = inputs.pop("parquet_dir")
            value = enrich_sec_pit_catalysts(
                **inputs,
                now_utc=now,
                parquet_dir=Path(directory) if directory else None,
                allow_network=False,
            )
            if value[1].get("source") == "fail_closed_error":
                raise RuntimeError("SEC source unavailable")
        else:
            key, secret = resolve_alpaca_env_creds(account)
            if stage == "opra":
                option_client = OptionHistoricalDataClient(key, secret)
                trading_client = at.TradingClient(key, secret, paper=True)
                cycle.mount(option_client)
                cycle.mount(trading_client)
                value = enrich_opra_uoa_gex(
                    **inputs,
                    now_utc=now,
                    option_client=option_client,
                    trading_client=trading_client,
                )
            elif stage == "news_and_corporate_actions":
                news = NewsClient(key, secret)
                actions = CorporateActionsClient(key, secret)
                cycle.mount(news)
                cycle.mount(actions)
                value = enrich_catalyst_and_corp_actions(
                    **inputs, now_utc=now, news_client=news, corp_actions_client=actions
                )
            else:
                raise ValueError("Unknown observer enrichment")
        cycle.remaining()
    except Timeout:
        print(json.dumps(["timeout", None]))
    except (APIError, ValueError, OSError, RuntimeError):
        print(json.dumps(["unavailable", None]))
    else:
        print(json.dumps(["ok", value]))


def enrich_sec_pit_catalysts(
    symbols: Sequence[str],
    *,
    now_utc: datetime | None = None,
    offline_filings: Mapping[str, list[dict[str, Any]]] | None = None,
    allow_network: bool = False,
    lookback_days: int = 30,
    parquet_dir: Path | None = None,
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    """Fail-closed offline/cached EdgarTools PIT SEC 8-K/10-Q/10-K/Form-4 catalyst enrichment."""
    reqs = sorted({s.strip().upper() for s in symbols if isinstance(s, str) and s.strip()})
    if not reqs:
        return {}, {
            "enabled": False,
            "pit_safe": True,
            "allow_network": bool(allow_network),
            "source": "empty_symbols",
            "symbols_count": 0,
            "total_accepted_filings": 0,
            "excluded_future_filings": 0,
        }
    as_of_iso = (now_utc or datetime.now(UTC)).astimezone(UTC).isoformat()
    offline_dict = (
        {str(k).strip().upper(): list(v) for k, v in offline_filings.items()}
        if offline_filings is not None
        else None
    )
    try:
        rep = disc.load_causal_sec_catalysts(
            reqs,
            as_of_utc=as_of_iso,
            offline_filings=offline_dict,
            allow_network=bool(allow_network),
            lookback_days=int(lookback_days),
            parquet_dir=parquet_dir,
        )
    except Exception as exc:  # noqa: BLE001
        fallback_out = {
            sym: {
                "sec_catalyst_score": 0.0,
                "sec_catalyst_summary": dict(_EMPTY_SEC_CATALYST["sec_catalyst_summary"]),
            }
            for sym in reqs
        }
        return fallback_out, {
            "enabled": True,
            "pit_safe": True,
            "allow_network": bool(allow_network),
            "source": "fail_closed_error",
            "error": type(exc).__name__,
            "symbols_count": len(reqs),
            "total_accepted_filings": 0,
            "excluded_future_filings": 0,
        }

    src = str(rep.get("source") or "offline_empty_fail_closed")
    by_sym = rep.get("by_symbol") if isinstance(rep.get("by_symbol"), Mapping) else {}
    out: dict[str, dict[str, Any]] = {}
    for sym in reqs:
        rec = by_sym.get(sym) if isinstance(by_sym, Mapping) else None
        if not isinstance(rec, Mapping):
            out[sym] = {
                "sec_catalyst_score": 0.0,
                "sec_catalyst_summary": {
                    **dict(_EMPTY_SEC_CATALYST["sec_catalyst_summary"]),
                    "source": src,
                },
            }
            continue
        score = round(_f(rec.get("catalyst_score"), 0.0), 2)
        out[sym] = {
            "sec_catalyst_score": score,
            "sec_catalyst_summary": {
                "catalyst_score": score,
                "recent_8k_count": int(rec.get("recent_8k_count") or 0),
                "recent_10q_10k_count": int(rec.get("recent_10q_10k_count") or 0),
                "insider_form4_count": int(rec.get("insider_form4_count") or 0),
                "material_8k_count": int(rec.get("material_8k_count") or 0),
                "accepted_filings_count": int(rec.get("accepted_filings_count") or 0),
                "excluded_future_filings": int(rec.get("excluded_future_filings") or 0),
                "latest_form": rec.get("latest_form"),
                "latest_accepted_utc": rec.get("latest_accepted_utc"),
                "pit_safe": bool(rec.get("pit_safe", True)),
                "source": src,
            },
        }
    meta = {
        "enabled": True,
        "pit_safe": bool(rep.get("pit_safe", True)),
        "allow_network": bool(rep.get("allow_network", False)),
        "source": src,
        "edgartools_version": rep.get("edgartools_version"),
        "as_of_utc": rep.get("as_of_utc"),
        "symbols_count": int(rep.get("symbols_count") or len(reqs)),
        "total_accepted_filings": int(rep.get("total_accepted_filings") or 0),
        "excluded_future_filings": int(rep.get("excluded_future_filings") or 0),
    }
    return out, meta


@dataclass(frozen=True)
class ExtremeMoverScanner:
    """Alpaca SIP + FINRA TRF + OPRA + Catalyst whole-market extreme-mover scanner."""

    screener_client: Any | None = None
    data_client: Any | None = None
    trading_client: Any | None = None
    option_client: Any | None = None
    news_client: Any | None = None
    corp_actions_client: Any | None = None
    pin_symbols: tuple[str, ...] = DEFAULT_PIN_SYMBOLS
    min_move_pct: float = 3.5
    min_rvol: float = 1.5
    min_price: float = 10.0
    min_dollar_vol: float = 5_000_000.0
    max_enrichment_candidates: int = 90
    opra_max_symbols: int = 8
    opra_time_budget_secs: float = 8.0
    calibration_manifest_path: Path | None = None
    calibration_pin: Mapping[str, Any] | None = None
    calibration_raw_bytes: bytes | None = None
    calibration_pin_path: Path | None = None
    calibration_expected_sha256: str | None = None
    calibration_expected_cohort_ids_by_side: Mapping[str, Sequence[str]] | None = None
    calibration_allow_rolling_postwall: bool = False
    tuning_manifest_path: Path | None = None
    enable_sec_pit_catalysts: bool = True
    sec_allow_network: bool = False
    sec_offline_filings: Mapping[str, list[dict[str, Any]]] | None = None
    sec_parquet_dir: Path | None = None
    enable_full_market_sweep: bool = True
    early_mover_min_price: float = 1.0
    early_mover_min_dollar_vol: float = 500_000.0
    universe_cache_path: Path | None = None
    split_cache_path: Path | None = None
    adv20_cache_path: Path | None = None
    persymbol_summary_parquet_path: Path | None = None
    multi_interval_manifest_path: Path | None = None
    grand_market_ranking_path: Path | None = None
    catalyst_factors: Mapping[str, Any] | None = None
    catalyst_schedule: Any | None = None
    market_data_budgeter: AlgoTraderPlusBudgeter | None = None
    df10_baselines_path: Path | None = None
    ssr_state_path: Path | None = None
    _official_ssr: dict[str, date] = field(
        default_factory=dict, init=False, compare=False, repr=False
    )
    _ssr_active_until_date: dict[str, date] = field(
        default_factory=dict, init=False, repr=False, compare=False
    )

    _volume_requests: dict[DataFeed, Future[dict[str, float]]] = field(
        default_factory=dict, init=False, repr=False, compare=False
    )
    observer: ObserverCycle | None = None
    observer_account: str | None = None
    # Item 785: execution environment threaded into decisive/quality/feedback gating. `None`
    # (default) and "LIVE" stay strictly fail-closed; "PAPER" enables observational pass-through.
    environment: Literal["PAPER", "LIVE", "SIM"] | None = None
    # The PAPER observer uses strict, unspecified gate semantics. Reporting must not
    # switch those gates (or the SEC advisory mode) to environment="PAPER".
    paper_feedback_reporting: bool = False
    paper_feedback_status: dict[str, Any] | None = None

    _overnight_halts: set[str] = field(default_factory=set, init=False, compare=False, repr=False)
    _trading_states: dict[str, _TradingState] = field(
        default_factory=dict, init=False, compare=False, repr=False
    )
    snapshot_clock: Callable[[], datetime] | None = None
    _status_channel: _TradingState = field(
        default_factory=_TradingState, init=False, compare=False, repr=False
    )

    def observe_trading_status(self, event: TradingStatus, *, received: datetime) -> None:
        """Accept a supplied SDK event. No status subscription exists on the REST path."""
        sym = event.symbol.strip().upper()
        if not sym or _parse_utc_iso_opt(received) is None:
            raise ValueError("Missing status identity or receipt clock")
        self._trading_states.setdefault(sym, _TradingState(gap=self._status_channel.gap)).observe(
            event, received
        )

        if indicator := official_ssr(event, received):
            _, until = indicator
            self._official_ssr[sym] = max(until, self._official_ssr.get(sym, until))
            if self.ssr_state_path:
                try:
                    save_persisted_ssr_active_map(
                        self.ssr_state_path,
                        self._official_ssr,
                        as_of_date=received.astimezone(_NY_TZ).date(),
                        generated_at_utc=received.isoformat(),
                        official=self._official_ssr,
                    )
                except (OSError, ValueError):
                    LOG.exception("Could not persist official SSR for %s, retaining in memory", sym)

    def mark_status_gap(self, at: datetime) -> None:
        if _parse_utc_iso_opt(at) is None:
            raise ValueError("Invalid gap clock")
        for state in (self._status_channel, *self._trading_states.values()):
            if state.gap is None or at > state.gap:
                state.gap = at

    def _market_data_budgeter(self) -> AlgoTraderPlusBudgeter:
        budgeter = self.market_data_budgeter or _DEFAULT_MARKET_DATA_BUDGETER
        budgeter.attach_to_client(self.data_client)
        budgeter.attach_to_client(self.corp_actions_client)
        return budgeter

    def _resolve_all_market_manifest_dir(self, *, output_path: Path | None = None) -> Path | None:
        """Resolve manifest output dir for full-market 5-pillar Parquet snapshots (fail-soft)."""
        for candidate_path in (
            output_path,
            self.grand_market_ranking_path,
            self.persymbol_summary_parquet_path,
            self.multi_interval_manifest_path,
            self.universe_cache_path,
            self.calibration_manifest_path,
        ):
            if candidate_path is not None:
                return (
                    candidate_path.parent
                    if _is_native_operational_path(candidate_path)
                    and _is_native_operational_path(candidate_path.parent)
                    else None
                )
        env_manifest = os.environ.get("TIER0_MANIFEST_DIR", "").strip()
        if env_manifest:
            return Path(env_manifest) if _is_native_operational_path(Path(env_manifest)) else None
        env_root = os.environ.get("TIER0_DATA_ROOT", "").strip()
        if env_root:
            target = Path(env_root) / "manifests"
            if _is_native_operational_path(Path(env_root)) and _is_native_operational_path(target):
                return target
        return None

    @classmethod
    def from_env(cls, account: str = "ALPACA_PA1", **kw: Any) -> ExtremeMoverScanner:
        key, sec = resolve_alpaca_env_creds(account)
        if not (key and sec):
            raise RuntimeError(f"Missing Alpaca Paper credentials in env for {account}")
        budgeter = kw.setdefault("market_data_budgeter", AlgoTraderPlusBudgeter())
        opt_cli = kw.setdefault("option_client", OptionHistoricalDataClient(key, sec))
        news_cli = kw.setdefault("news_client", NewsClient(key, sec))
        ca_cli = kw.setdefault("corp_actions_client", CorporateActionsClient(key, sec))
        kw.setdefault("calibration_manifest_path", None)
        if (
            "calibration_pin" not in kw
            and "calibration_raw_bytes" not in kw
            and "calibration_pin_path" not in kw
        ):
            env_pin_path = os.environ.get(CALIBRATION_PIN_PATH_ENV, "").strip()
            if env_pin_path:
                kw["calibration_pin_path"] = Path(env_pin_path)
        if "calibration_expected_sha256" not in kw:
            env_pin_sha = os.environ.get(CALIBRATION_PIN_SHA256_ENV, "").strip().lower()
            if env_pin_sha:
                kw["calibration_expected_sha256"] = env_pin_sha
        if "calibration_allow_rolling_postwall" not in kw:
            env_allow_rolling = os.environ.get(CALIBRATION_ALLOW_ROLLING_ENV, "").strip().lower()
            kw["calibration_allow_rolling_postwall"] = env_allow_rolling in {
                "1",
                "true",
                "yes",
                "on",
            }
        data_cli = ad.StockHistoricalDataClient(key, sec)
        budgeter.attach_to_client(data_cli)
        budgeter.attach_to_client(ca_cli)
        budgeter.attach_to_client(opt_cli)
        budgeter.attach_to_client(news_cli)
        scanner = cls(
            observer_account=account if kw.get("observer") else None,
            screener_client=ad.ScreenerClient(key, sec),
            data_client=data_cli,
            trading_client=at.TradingClient(key, sec, paper=True),
            **kw,
        )

        if scanner.observer:
            budgeter.observer = scanner.observer
            for client in (
                scanner.data_client,
                scanner.screener_client,
                opt_cli,
                news_cli,
                ca_cli,
            ):
                if client is not None:
                    budgeter.attach_to_client(client)
                    scanner.observer.mount(client)
            if scanner.trading_client is not None:
                scanner.observer.mount(scanner.trading_client)
        return scanner

    def _discover_raw(
        self, *, include_screener: bool = True, extra_symbols: Sequence[str] = ()
    ) -> dict[str, dict[str, Any]]:
        cands: dict[str, dict[str, Any]] = {}
        if include_screener and self.screener_client is not None:
            sc = self.screener_client
            with ThreadPoolExecutor(max_workers=3) as pool:
                act_vol_fut = pool.submit(
                    sc.get_most_actives, MostActivesRequest(top=100, by=MostActivesBy.VOLUME)
                )
                act_trd_fut = pool.submit(
                    sc.get_most_actives, MostActivesRequest(top=100, by=MostActivesBy.TRADES)
                )
                mov_fut = pool.submit(sc.get_market_movers, MarketMoversRequest(top=50))
                act_vol = act_vol_fut.result()
                try:
                    act_trd = act_trd_fut.result()
                except (APIError, ValueError, TypeError, AttributeError, OSError, RuntimeError):
                    if self.observer:
                        raise
                    act_trd = None
                mov = mov_fut.result()
            for src, attr, tag in (
                (act_vol, "most_actives", "alpaca_most_actives"),
                (act_trd, "most_actives", "alpaca_most_actives_trades"),
                (mov, "gainers", "alpaca_gainers"),
                (mov, "losers", "alpaca_losers"),
            ):
                for item in _ga(src, attr) or ():
                    sym = str(_ga(item, "symbol", "") or "").strip().upper()
                    if not sym or not VALID_EQUITY_RE.match(sym):
                        continue
                    px = _f(_ga(item, "price"))
                    vol = _f(_ga(item, "volume"))
                    chg = _f(_ga(item, "percent_change"))
                    tcnt = _f(_ga(item, "trade_count"))
                    rec = cands.setdefault(
                        sym,
                        {
                            "symbol": sym,
                            "price": 0.0,
                            "volume": 0.0,
                            "move": 0.0,
                            "trade_count": 0.0,
                            "tags": [],
                        },
                    )
                    rec["price"] = max(rec["price"], px)
                    rec["volume"] = max(rec["volume"], vol)
                    rec["trade_count"] = max(rec["trade_count"], tcnt)
                    if abs(chg) > abs(rec["move"]):
                        rec["move"] = chg
                    if tag not in rec["tags"]:
                        rec["tags"].append(tag)
        for pin in self.pin_symbols:
            if (p := pin.strip().upper()) and VALID_EQUITY_RE.match(p):
                rec = cands.setdefault(
                    p,
                    {
                        "symbol": p,
                        "price": 0.0,
                        "volume": 0.0,
                        "move": 0.0,
                        "trade_count": 0.0,
                        "tags": [],
                    },
                )
                if "pinned" not in rec["tags"]:
                    rec["tags"].append("pinned")
        for seed in extra_symbols:
            if (s := seed.strip().upper()) and VALID_EQUITY_RE.match(s):
                rec = cands.setdefault(
                    s,
                    {
                        "symbol": s,
                        "price": 0.0,
                        "volume": 0.0,
                        "move": 0.0,
                        "trade_count": 0.0,
                        "tags": [],
                    },
                )
                if "overnight_seed" not in rec["tags"]:
                    rec["tags"].append("overnight_seed")
        return cands

    def _bound_enrichment_candidates(
        self,
        cands: Mapping[str, Mapping[str, Any]],
        priority_symbols: Sequence[str],
    ) -> dict[str, dict[str, Any]]:
        """Bound candidate enrichment to `max_enrichment_candidates` while pruning sub-$10 noise."""
        prio = {s.strip().upper() for s in priority_symbols if s and s.strip()}
        eligible: list[tuple[str, dict[str, Any]]] = []
        for sym, meta in cands.items():
            px = _f(meta.get("price"), 0.0)
            if 0.0 < px < self.min_price and sym not in prio:
                continue
            eligible.append((sym, dict(meta)))
        cap = max(len(prio), int(self.max_enrichment_candidates))
        if len(eligible) <= cap:
            return dict(eligible)

        def _prio_key(
            item: tuple[str, dict[str, Any]],
        ) -> tuple[int, int, float, int, float, float, str]:
            sym, m = item
            mv_abs = abs(_f(m.get("move"), 0.0))
            is_prio = 0 if sym in prio else 1
            is_active_flagship = 0 if (sym in FLAGSHIP_LIQUID_SYMBOLS and mv_abs >= 3.0) else 1
            is_leader = 0 if sym in TECHNICAL_BREAKOUT_LEADER_SYMBOLS else 1
            return (
                is_prio,
                is_active_flagship,
                -mv_abs,
                is_leader,
                -_f(m.get("volume"), 0.0),
                -_f(m.get("trade_count"), 0.0),
                sym,
            )

        eligible.sort(key=_prio_key)
        return dict(eligible[:cap])

    def _fetch_trf_window(
        self,
        syms: Sequence[str],
        *,
        start_utc: datetime,
        end_utc: datetime,
        source: str,
        as_of_iso: str,
        sort: Sort | None = None,
        limit: int = 1000,
    ) -> dict[str, dict[str, Any]]:
        dc = self.data_client
        if dc is None or not syms or not hasattr(dc, "get_stock_trades"):
            return {}
        unique_syms = list(dict.fromkeys(s.strip().upper() for s in syms if s and s.strip()))
        if not unique_syms:
            return {}

        budgeter = self._market_data_budgeter()

        def _query_one(sym: str) -> list[Any]:
            req_kw: dict[str, Any] = {
                "symbol_or_symbols": sym,
                "start": start_utc,
                "end": end_utc,
                "feed": DataFeed.SIP,
                "limit": limit,
            }
            if sort is not None:
                req_kw["sort"] = sort
            try:
                data_map = fetch_stock_trades_paginated(
                    dc,
                    StockTradesRequest(**req_kw),
                    budgeter=budgeter,
                    max_total_per_symbol=limit,
                )
            except (APIError, ValueError, TypeError, AttributeError, OSError, RuntimeError):
                if self.observer:
                    raise
                return []
            t_list = data_map.get(sym) or ()
            out_trades: list[Any] = []
            for tr in t_list:
                if not _ga(tr, "symbol"):
                    tr.symbol = sym
                out_trades.append(tr)
            return out_trades

        flat: list[Any] = []
        if len(unique_syms) == 1:
            flat.extend(_query_one(unique_syms[0]))
        else:
            with ThreadPoolExecutor(max_workers=min(8, len(unique_syms))) as pool:
                for batch in pool.map(_query_one, unique_syms):
                    flat.extend(batch)
        agg = aggregate_finra_trf_ratios(flat)
        for rec in agg.values():
            rec["darkpool_trf_source"] = source
            rec["darkpool_trf_as_of_utc"] = as_of_iso
        return agg

    def _select_trf_targets(
        self,
        syms: Sequence[str],
        bars_map: Mapping[str, Sequence[Any]],
        priority_symbols: Sequence[str],
        *,
        max_targets: int = 24,
    ) -> list[str]:
        prio = {s.strip().upper() for s in priority_symbols if s and s.strip()}

        def _rank_key(sym: str) -> tuple[int, float, float, str]:
            sb = bars_map.get(sym) or ()
            mv_abs = (
                abs(((_f(_ga(sb[-1], "close")) / _f(_ga(sb[0], "open"))) - 1.0) * 100.0)
                if len(sb) >= 2 and _f(_ga(sb[0], "open"), 0.0) > 0.0
                else 0.0
            )
            tot_v = sum(_f(_ga(b, "volume"), 0.0) for b in sb)
            return (0 if sym in prio else 1, -mv_abs, -tot_v, sym)

        active = [s for s in syms if bars_map.get(s) or s in prio]
        active.sort(key=_rank_key)
        return active[:max_targets]

    def _ssr_evidence(
        self,
        symbols: Sequence[str],
        now: datetime,
        closes: Mapping[str, float] | None,
        active: dict[str, date],
        corrupt: bool,
        recent: Mapping[str, Sequence[Any]] | None = None,
        snapshots: Mapping[str, Mapping[str, Any]] | None = None,
    ) -> dict[str, dict[str, Any]]:
        """Separate SIP minute windows leave ranking and ATR inputs unchanged."""
        windows = ssr_windows(now)
        budget = self._market_data_budgeter()
        result: dict[str, dict[str, Any]] = {}
        day = now.astimezone(_NY_TZ).date()
        first_ref = datetime.combine(windows[0][2], datetime.min.time(), _NY_TZ)
        session_close = (
            disc.get_xnys_calendar().session_close(windows[1][0].date().isoformat()).to_pydatetime()
        )

        # One page per 25 symbols x 390 minutes. A partial page cannot prove clear.
        def read(
            batch: list[str], start: datetime, end: datetime, frame: TimeFrame
        ) -> tuple[dict[str, list[Any]], bool]:
            if start >= end:
                return {}, True
            token = _optional_volume.set(True)
            try:
                req = StockBarsRequest(
                    symbol_or_symbols=batch,
                    timeframe=frame,
                    start=start,
                    end=end - timedelta(minutes=1),
                    feed=DataFeed.SIP,
                    adjustment=Adjustment.SPLIT,
                )
                return _fetch_stock_bars_pages(
                    self.data_client,
                    req,
                    budgeter=budget,
                    max_pages=1,
                    optional=True,
                    raw_fields=True,
                )
            except (
                APIError,
                RequestException,
                OSError,
                RuntimeError,
                TypeError,
                ValueError,
                AttributeError,
            ):
                LOG.warning("Rule 201 history unavailable for %d symbols", len(batch))
                return {}, False
            finally:
                _optional_volume.reset(token)

        # Submit independent pages together. Only this thread merges rows, in input order.
        with ThreadPoolExecutor(max_workers=4) as pool:
            daily = {
                i: pool.submit(
                    read, list(symbols[i : i + 200]), first_ref, windows[0][1], TimeFrame.Day
                )
                for i in range(0, len(symbols), 200)
            }
            minutes = {
                i: [
                    pool.submit(read, list(symbols[i : i + 25]), start, end, TimeFrame.Minute)
                    for start, end, _ in windows
                ]
                for i in range(0, len(symbols), 25)
            }
        for offset, pages in minutes.items():
            batch = symbols[offset : offset + 25]
            refs, refs_complete = daily[offset // 200 * 200].result()
            sessions = [page.result() for page in pages]
            for sym in batch:
                until = active.get(sym)
                if (official := self._official_ssr.get(sym)) and official >= day:
                    until = max(official, until or official)
                proof = []
                trade_only = False
                complete = not corrupt
                for index, (start, end, ref_day) in enumerate(windows):
                    daily_close = next(
                        (
                            _safe_finite(_ga(bar, "close"))
                            for bar in refs.get(sym, ())
                            if _daily_bar_date(bar) == ref_day
                        ),
                        None,
                    )
                    reference = closes.get(sym) if index and closes is not None else daily_close
                    history, window_complete = sessions[index]
                    if not index or closes is None:
                        window_complete &= refs_complete
                    lows: dict[datetime, float] = {}
                    for bar in history.get(sym, ()):
                        stamp = _parse_utc_iso_opt(_ga(bar, "timestamp"))
                        low = _safe_finite(_ga(bar, "low"))
                        if (
                            stamp is None
                            or stamp.second
                            or stamp.microsecond
                            or low is None
                            or low <= 0
                        ):
                            window_complete = False
                        elif start <= stamp < end:
                            lows[stamp] = min(low, lows.get(stamp, low))
                    # Alpaca omits intervals without a qualifying print. An empty session
                    # still cannot establish that this symbol was represented in the feed.
                    if start < end and not lows:
                        window_complete = False
                    snapshot = (snapshots or {}).get(sym, {})
                    newest = _parse_utc_iso_opt(snapshot.get("minute_bar_timestamp_utc"))
                    if newest and start <= newest < end and (not lows or newest >= max(lows)):
                        low = _safe_finite(snapshot.get("minute_bar_low"))
                        if newest.second or newest.microsecond or low is None or low <= 0:
                            window_complete = False
                        else:
                            lows[newest] = min(low, lows.get(newest, low))
                    if (
                        not window_complete
                        or not reference
                        or not math.isfinite(reference)
                        or reference <= 0
                    ):
                        complete = False
                    bar_low = min(lows.values(), default=None)
                    # Preserve positive evidence from the original enrichment even on quota refusal.
                    if index and recent:
                        for bar in recent.get(sym, ()):
                            stamp = _parse_utc_iso_opt(_ga(bar, "timestamp"))
                            low = _f(_ga(bar, "low"))
                            if (
                                stamp is not None
                                and start <= stamp < end
                                and low > 0
                                and math.isfinite(low)
                            ):
                                bar_low = min(low, bar_low or low)
                    trade_price = None
                    if index and snapshots:
                        # A snapshot may arrive after the scan starts. New prints can trigger
                        # but never extend the completed history used to establish clearance.
                        received = _parse_utc_iso_opt(snapshot.get("received_at_utc")) or now
                        latest_low = _safe_finite(snapshot.get("minute_bar_low"))
                        if (
                            newest
                            and end <= newest <= received
                            and start <= newest < session_close
                            and not newest.second
                            and not newest.microsecond
                            and latest_low
                            and latest_low > 0
                        ):
                            bar_low = min(latest_low, bar_low or latest_low)
                        trade_time = _parse_utc_iso_opt(snapshot.get("latest_trade_timestamp_utc"))
                        price = _f(snapshot.get("last_price"))
                        if (
                            trade_time
                            and start <= trade_time <= received
                            and trade_time < session_close
                            and math.isfinite(price)
                            and price > 0
                        ):
                            trade_price = price
                    minimum = min(trade_price, bar_low or trade_price) if trade_price else bar_low
                    triggered = bool(
                        reference and minimum and _ssr_drop_breached(minimum, reference)
                    )
                    if (
                        index
                        and reference
                        and minimum
                        and daily_close
                        and daily_close > 0
                        and triggered != _ssr_drop_breached(minimum, daily_close)
                    ):
                        # Conflicting reference prices cannot establish either outcome.
                        complete = window_complete = False
                    elif triggered and reference:
                        # A print need not qualify for the minute low. Carry only if the
                        # bar itself breached against every available reference.
                        strict_close = (
                            min(reference, daily_close)
                            if index and daily_close and daily_close > 0
                            else reference
                        )
                        if bar_low and _ssr_drop_breached(bar_low, strict_close):
                            expiry = next_xnys_trading_day(start.astimezone(_NY_TZ).date())
                            until = max(expiry, until or expiry)
                        else:
                            trade_only = True
                    proof.append(
                        {
                            "start": start.isoformat(),
                            "end": end.isoformat(),
                            "minutes": len(lows),
                            "complete": window_complete,
                            "prior_close_date": ref_day.isoformat(),
                            "prior_close": reference,
                            "low": minimum,
                        }
                    )
                if until:
                    active[sym] = until
                active_now = bool(until) or trade_only
                official_active = bool(until and self._official_ssr.get(sym) == until)
                result[sym] = {
                    "ssr_symbol": sym,
                    "ssr_status": "active" if active_now else "clear" if complete else "unknown",
                    "ssr_source": "official" if official_active else "estimate",
                    "ssr_feed": "cta_status" if official_active else "sip_1m",
                    "ssr_windows": proof,
                    "ssr_as_of_utc": now.isoformat(),
                    "ssr_active": active_now,
                    "ssr_active_until_date": until.isoformat() if until else None,
                    "ssr_carried_over_t1": until == day,
                }
        return result

    def _fetch_bars_batched(
        self,
        syms: Sequence[str],
        now_utc: datetime,
        feed: DataFeed,
        *,
        chunk_size: int = 35,
    ) -> dict[str, list[Any]]:
        dc = self.data_client
        if dc is None or not syms:
            return {}
        req_syms = sorted({*syms, *EQUITY_BENCHMARKS})
        start_utc = now_utc - timedelta(hours=6)
        # Alpaca timestamps minute bars at the start of the interval.
        end_utc = now_utc.replace(second=0, microsecond=0) - timedelta(minutes=1)

        budgeter = self._market_data_budgeter()

        def _one_chunk(batch: list[str]) -> dict[str, list[Any]]:
            req = StockBarsRequest(
                symbol_or_symbols=batch,
                timeframe=TimeFrame.Minute,
                start=start_utc,
                end=end_utc,
                feed=feed,
            )
            return fetch_stock_bars_paginated(dc, req, budgeter=budgeter)

        if len(req_syms) <= max(chunk_size, 40):
            return attest_closed_historical_1m_bars(
                _one_chunk(req_syms), now_utc=now_utc, feed=feed
            )
        chunks = [req_syms[i : i + chunk_size] for i in range(0, len(req_syms), chunk_size)]
        merged: dict[str, list[Any]] = {}
        with ThreadPoolExecutor(max_workers=min(4, len(chunks))) as pool:
            for part in pool.map(_one_chunk, chunks):
                merged.update(part)
        return attest_closed_historical_1m_bars(merged, now_utc=now_utc, feed=feed)

    def _start_session_volume(
        self, symbols: Sequence[str], now: datetime
    ) -> dict[DataFeed, Future[dict[str, float]] | None]:
        """Fetch completed hours only. The existing minute request covers the tail.

        Publication checks only finished futures. The per-feed guard belongs to this
        scanner instance, so it cannot coordinate separate runner processes. Python
        joins in-flight workers at process exit even after shutdown(wait=False).
        The observer caps connect at 2 s and read inactivity at 5 s per request.
        Continued data delivery can extend the exit wait beyond both limits.
        """
        start = datetime.combine(_session_day(now), datetime.min.time(), _NY_TZ) - timedelta(
            hours=4
        )
        hour = start.astimezone(UTC)
        windows: dict[DataFeed, list[datetime]] = {}
        while hour + timedelta(hours=1) <= now:
            ns = int(hour.timestamp()) * 1_000_000_000
            feed = resolve_session_market_feed(eng.classify_us_equity_session_et(ns), ns)
            windows.setdefault(feed, []).append(hour)
            hour += timedelta(hours=1)
        dc = self.data_client
        if not symbols or not windows or dc is None:
            return {}
        budget = self._market_data_budgeter()

        def completed(feed: DataFeed, hours: list[datetime]) -> dict[str, float]:
            # One bounded page per feed. A truncated response is not a total.
            token = _optional_volume.set(True)
            try:
                req = StockBarsRequest(
                    symbol_or_symbols=list(symbols),
                    timeframe=TimeFrame.Hour,
                    start=hours[0],
                    end=hours[-1] + timedelta(hours=1) - timedelta(seconds=1),
                    feed=feed,
                    limit=10_000,
                )
                budget.acquire(optional=True)
                if callable(getattr(dc, "get", None)):
                    result = dc.get("/stocks/bars", data=req.to_request_fields())
                    if result.get("next_page_token"):
                        return {}
                    data = result.get("bars") or {}
                else:
                    result = dc.get_stock_bars(req)
                    data = _ga(result, "data", result)
                totals = {}
                for sym, bars in data.items():
                    seen: set[datetime] = set()
                    total = 0.0
                    for bar in bars:
                        ts = _parse_utc_iso_opt(_ga(bar, "timestamp", _ga(bar, "t")))
                        volume = _f(_ga(bar, "volume", _ga(bar, "v")), -1)
                        if ts is None or ts not in hours or ts in seen or volume < 0:
                            break
                        seen.add(ts)
                        total += volume
                    else:
                        if total > 0 and math.isfinite(total):
                            totals[sym] = total
                return totals
            except (APIError, ValueError, TypeError, AttributeError, OSError, RuntimeError) as exc:
                LOG.warning("Session volume unavailable for %s (%s)", feed.name, type(exc).__name__)
                return {}
            finally:
                _optional_volume.reset(token)

        # A slow optional response must never join the scan's critical path.
        pool = ThreadPoolExecutor(max_workers=len(windows))
        try:
            launched: dict[DataFeed, Future[dict[str, float]] | None] = {}
            for feed, hours in windows.items():
                previous = self._volume_requests.get(feed)
                if previous is not None and not previous.done():
                    # No backlog and no reuse of another scan's response.
                    launched[feed] = None
                    continue
                self._volume_requests[feed] = pool.submit(completed, feed, hours)
                launched[feed] = self._volume_requests[feed]
            return launched
        finally:
            pool.shutdown(wait=False)

    def _fetch_regime_warmup_bars(
        self,
        syms: Sequence[str],
        end_utc: datetime,
        feed: DataFeed,
        *,
        lookback_hours: int = 96,
    ) -> dict[str, list[Any]]:
        """Fetch causal 96h benchmark warmup bars up to `end_utc` for regime computation."""
        dc = self.data_client
        if dc is None or not syms:
            return {}
        try:
            req = StockBarsRequest(
                symbol_or_symbols=sorted(syms),
                timeframe=TimeFrame.Minute,
                start=end_utc - timedelta(hours=lookback_hours),
                end=end_utc,
                feed=feed,
            )
            return fetch_stock_bars_paginated(dc, req, budgeter=self._market_data_budgeter())
        except (APIError, ValueError, TypeError, AttributeError, OSError, RuntimeError):
            if self.observer:
                raise
            return {}

    def _load_nms_universe(self, now_utc: datetime) -> dict[str, str]:
        """Load active tradable US NMS equities (NASDAQ/NYSE/AMEX/BATS/IEX), cached per ET day."""
        tc = self.trading_client
        if tc is None or not hasattr(tc, "get_all_assets"):
            return {}
        ny_day = now_utc.astimezone(_NY_TZ).date().isoformat()
        self._overnight_halts.clear()
        cache_p = self.universe_cache_path
        if cache_p is None:
            data_root = _resolve_scanner_data_root()
            if data_root.exists():
                cache_p = data_root / "manifests" / ".nms_equity_universe_cache.json"
        if cache_p is not None and cache_p.is_file():
            try:
                cached = json.loads(cache_p.read_text(encoding="utf-8"))
                if (
                    isinstance(cached, Mapping)
                    and cached.get("ny_date") == ny_day
                    and isinstance(cached.get("symbols"), Mapping)
                    and len(cached["symbols"]) >= 1000
                ):
                    # A legacy symbol map contains no evidence of asset restrictions.
                    if self.environment == "LIVE":
                        return {str(k): str(v) for k, v in cached["symbols"].items()}
                    halted = cached.get("overnight_halted")
                    if isinstance(halted, list) and all(
                        isinstance(sym, str) and sym in cached["symbols"] for sym in halted
                    ):
                        self._overnight_halts.update(halted)
                        return {str(k): str(v) for k, v in cached["symbols"].items()}
            except (OSError, ValueError, TypeError):
                pass
        try:
            assets = tc.get_all_assets(
                GetAssetsRequest(status=AssetStatus.ACTIVE, asset_class=AssetClass.US_EQUITY)
            )
        except (APIError, ValueError, TypeError, AttributeError, OSError, RuntimeError):
            if self.observer:
                raise
            return {}
        out: dict[str, str] = {}
        for asset in assets or ():
            if not bool(_ga(asset, "tradable", False)):
                continue
            sym = str(_ga(asset, "symbol", "") or "").strip().upper()
            if not sym or _is_warrant_or_right_symbol(sym):
                continue
            raw_ex = _ga(asset, "exchange")
            raw_ex_str = str(_ga(raw_ex, "value", raw_ex) or "").strip().upper()
            if raw_ex_str not in _NMS_ALLOWED_EXCHANGES:
                continue
            tv_ex = normalize_tv_exchange(raw_ex) or raw_ex_str
            out[sym] = tv_ex
            if "overnight_halted" in (_ga(asset, "attributes") or ()):
                self._overnight_halts.add(sym)
        if cache_p is not None and len(out) >= 1000:
            try:
                cache_p.parent.mkdir(parents=True, exist_ok=True)
                tmp = cache_p.with_name(f".{cache_p.name}.{os.getpid()}.tmp")
                tmp.write_text(
                    json.dumps(
                        {
                            "ny_date": ny_day,
                            "symbols": out,
                            "overnight_halted": sorted(self._overnight_halts),
                        }
                    )
                    + "\n",
                    encoding="utf-8",
                )
                tmp.replace(cache_p)
            except OSError:
                pass
        return out

    def _resolve_daily_cache_path(self, explicit: Path | None, filename: str) -> Path | None:
        """Resolve per-ET-day cache path while keeping test `universe_cache_path` dirs isolated."""
        if explicit is not None:
            return explicit
        if self.universe_cache_path is not None:
            return self.universe_cache_path.parent / filename
        data_root = _resolve_scanner_data_root()
        if data_root.exists():
            return data_root / "manifests" / filename
        return None

    def _load_recent_split_factors(self, now_utc: datetime) -> dict[str, dict[str, Any]]:
        """Load daily-cached forward/reverse split adjustment factors via CorporateActions."""
        cc = self.corp_actions_client
        if cc is None or not hasattr(cc, "get_corporate_actions"):
            return {}
        ny_date = _session_day(now_utc)
        ny_day = ny_date.isoformat()
        cache_p = self._resolve_daily_cache_path(
            self.split_cache_path, ".nms_split_factors_cache.json"
        )
        if cache_p is not None and cache_p.is_file():
            try:
                cached = json.loads(cache_p.read_text(encoding="utf-8"))
                if (
                    isinstance(cached, Mapping)
                    and cached.get("ny_date") == ny_day
                    and isinstance(cached.get("splits"), Mapping)
                ):
                    return {
                        str(k).strip().upper(): dict(v)
                        for k, v in cached["splits"].items()
                        if isinstance(v, Mapping) and _f(v.get("factor"), 0.0) > 0.0
                    }
            except (OSError, ValueError, TypeError):
                pass
        try:
            data = fetch_corporate_actions_paginated(
                cc,
                CorporateActionsRequest(
                    types=[
                        CorporateActionsType.REVERSE_SPLIT,
                        CorporateActionsType.FORWARD_SPLIT,
                    ],
                    start=ny_date - timedelta(days=3),
                    end=ny_date,
                    limit=None,
                ),
                budgeter=self._market_data_budgeter(),
            )
        except (APIError, ValueError, TypeError, AttributeError, OSError, RuntimeError):
            if self.observer:
                raise
            return {}
        out: dict[str, dict[str, Any]] = {}
        for bucket in ("reverse_splits", "forward_splits"):
            items = data.get(bucket) or ()
            for item in items:
                sym = str(_ga(item, "symbol", "") or "").strip().upper()
                old_rate = _f(_ga(item, "old_rate"), 0.0)
                new_rate = _f(_ga(item, "new_rate"), 0.0)
                if not sym or old_rate <= 0.0 or new_rate <= 0.0:
                    continue
                factor = old_rate / new_rate
                if factor <= 0.0 or not math.isfinite(factor):
                    continue
                raw_ex = _ga(item, "ex_date") or _ga(item, "process_date") or ny_day
                ex_iso = raw_ex.isoformat() if isinstance(raw_ex, date) else str(raw_ex)[:10]
                prev_rec = out.get(sym)
                if prev_rec is None or ex_iso >= str(prev_rec.get("ex_date") or ""):
                    out[sym] = {
                        "factor": round(factor, 6),
                        "old_rate": old_rate,
                        "new_rate": new_rate,
                        "ex_date": ex_iso,
                        "kind": bucket,
                    }
        if cache_p is not None:
            try:
                cache_p.parent.mkdir(parents=True, exist_ok=True)
                tmp = cache_p.with_name(f".{cache_p.name}.{os.getpid()}.tmp")
                tmp.write_text(
                    json.dumps({"ny_date": ny_day, "splits": out}) + "\n", encoding="utf-8"
                )
                tmp.replace(cache_p)
            except OSError:
                pass
        return out

    def _request_last_closes(self, symbols: Iterable[str], arrived: dict[str, Any] | None) -> None:
        """Ask SIP for the last regular session's bars while an overnight feed is in use.

        Nobody waits. Answers land in `arrived`. A refused or late one leaves its names
        without a base in this scan. With an observer its I/O deadline bounds what is in
        flight. Without one nothing does, and a hanging request can hold the process at exit.
        """
        dc = self.data_client
        if arrived is None or dc is None or not hasattr(dc, "get_stock_snapshot"):
            return
        missing = sorted(s for s in symbols if s not in arrived)
        budget = self._market_data_budgeter()

        def read(batch: list[str]) -> None:
            token = _optional_volume.set(True)
            try:
                budget.acquire(optional=_BACKGROUND_RESERVE)
                req = StockSnapshotRequest(symbol_or_symbols=batch, feed=DataFeed.SIP)
                if callable(getattr(dc, "get", None)):
                    # Building SDK objects here would take interpreter time from the sweep.
                    answer = dc.get("/stocks/snapshots", data=req.to_request_fields())
                else:
                    answer = dc.get_stock_snapshot(req)
                for sym, snap in answer.items():
                    arrived[str(sym).strip().upper()] = (
                        _raw_snapshot_fields(snap) if isinstance(snap, dict) else snap
                    )
            except Exception as exc:  # Whatever an optional answer holds, its names stay unknown.
                LOG.warning("Last closes unavailable for %d (%s)", len(batch), type(exc).__name__)
            finally:
                _optional_volume.reset(token)

        pool = ThreadPoolExecutor(max_workers=4, thread_name_prefix="last-close")
        for i in range(0, len(missing), 1000):
            pool.submit(read, missing[i : i + 1000])
        pool.shutdown(wait=False)

    def _load_or_fetch_adv20(
        self,
        syms: Sequence[str],
        now_utc: datetime,
        feed: DataFeed,
        arrived: dict[str, float] | None = None,
    ) -> dict[str, float]:
        """Load or batch-fetch split-adjusted 20-day median ADV cached per ET day and feed.

        With `arrived` the request is optional. What is known lands there at once, each page as
        it comes, with 0 for a name that has no such volume. A failed page leaves its names out.
        """
        key = "adv20" if feed == DataFeed.SIP else f"adv20_{feed.value}"
        unique_syms = sorted({str(s).strip().upper() for s in syms if s and str(s).strip()})
        if not unique_syms:
            return {}
        ny_date = now_utc.astimezone(_NY_TZ).date()
        ny_day = ny_date.isoformat()
        cache_p = self._resolve_daily_cache_path(self.adv20_cache_path, ".nms_adv20_cache.json")
        cached_map: dict[str, float] = {}
        day_file: dict[str, Any] = {}
        if cache_p is not None and cache_p.is_file():
            try:
                cached = json.loads(cache_p.read_text(encoding="utf-8"))
                if isinstance(cached, Mapping) and cached.get("ny_date") == ny_day:
                    day_file = dict(cached)
                    late = now_utc.astimezone(_NY_TZ).hour >= 20
                    if late and day_file.get("adv20_feed") != DataFeed.SIP.value:
                        # An older program may have put the overnight feed's volumes there.
                        day_file.pop("adv20", None)
                    cached_map = {
                        str(k).strip().upper(): _f(v, 0.0)
                        for k, v in (day_file.get(key) or {}).items()
                        if _f(v, 0.0) > 0.0
                    }
            except (OSError, ValueError, TypeError, AttributeError):
                cached_map = {}
        if arrived is not None:
            arrived.update(cached_map)
        missing = [s for s in unique_syms if s not in cached_map]
        dc = self.data_client
        budgeter = self._market_data_budgeter()
        newly_fetched: dict[str, float] = {}
        if missing and dc is not None and hasattr(dc, "get_stock_bars"):
            start_utc = now_utc - timedelta(days=35)
            end_utc = now_utc - timedelta(days=1)
            chunks = [missing[i : i + 200] for i in range(0, len(missing), 200)]

            def _fetch_adv_chunk(batch: list[str]) -> dict[str, float]:
                token = _optional_volume.set(arrived is not None)
                try:
                    req = StockBarsRequest(
                        symbol_or_symbols=batch,
                        timeframe=TimeFrame.Day,
                        start=start_utc,
                        end=end_utc,
                        feed=feed,
                        adjustment=Adjustment.SPLIT,
                    )
                    spare = _BACKGROUND_RESERVE if arrived is not None else 0
                    data_map = fetch_stock_bars_paginated(
                        dc, req, budgeter=budgeter, optional=spare
                    )
                except (APIError, ValueError, TypeError, AttributeError, OSError, RuntimeError):
                    if self.observer or arrived is not None:
                        raise
                    return {}
                finally:
                    _optional_volume.reset(token)
                if not isinstance(data_map, Mapping):
                    return {}
                chunk_out: dict[str, float] = {}
                for raw_sym, b_list in data_map.items():
                    sym = str(raw_sym or "").strip().upper()
                    if not sym or not b_list:
                        continue
                    prior_vols: list[float] = []
                    prior_days: set[date] = set()
                    for bar in b_list:
                        b_day = _daily_bar_date(bar)
                        if b_day is None or b_day >= ny_date:
                            continue
                        v = _f(_ga(bar, "volume"), 0.0)
                        if v > 0.0:
                            prior_vols.append(v)
                            prior_days.add(b_day)
                    # Require >= 3 distinct prior dates so intraday 1m mocks fall back cleanly.
                    if len(prior_days) >= 3 and prior_vols:
                        med = float(statistics.median(prior_vols[-20:]))
                        if med > 0.0:
                            chunk_out[sym] = round(med, 2)
                return chunk_out

            def _fetch_page(batch: list[str]) -> dict[str, float]:
                try:
                    page = _fetch_adv_chunk(batch)
                except Exception as exc:
                    if arrived is None:
                        raise
                    LOG.warning(
                        "20-day volumes unavailable for %d (%s)", len(batch), type(exc).__name__
                    )
                    return {}
                if arrived is not None:
                    arrived.update({sym: page.get(sym, 0.0) for sym in batch})
                return page

            if len(chunks) == 1:
                newly_fetched.update(_fetch_page(chunks[0]))
            else:
                with ThreadPoolExecutor(max_workers=min(4, len(chunks))) as pool:
                    for part in pool.map(_fetch_page, chunks):
                        newly_fetched.update(part)

            if newly_fetched:
                cached_map.update(newly_fetched)
                if cache_p is not None:
                    try:
                        cache_p.parent.mkdir(parents=True, exist_ok=True)
                        tmp = cache_p.with_name(f".{cache_p.name}.{key}.{os.getpid()}.tmp")
                        tmp.write_text(
                            json.dumps(
                                day_file
                                | {"ny_date": ny_day, key: cached_map}
                                | ({"adv20_feed": feed.value} if key == "adv20" else {})
                            )
                            + "\n",
                            encoding="utf-8",
                        )
                        tmp.replace(cache_p)
                    except OSError:
                        pass

        if key == "adv20" and (
            self.df10_baselines_path is not None or self.universe_cache_path is None
        ):
            still_missing = [s for s in unique_syms if s not in cached_map]
            if still_missing:
                reconciled = reconcile_adv20_with_df10(
                    cached_map,
                    still_missing,
                    as_of_date=ny_date,
                    parquet_path=self.df10_baselines_path,
                )
                for s in still_missing:
                    if s in reconciled and reconciled[s] > 0.0:
                        cached_map[s] = reconciled[s]

        if arrived is not None:
            arrived.update(cached_map)
        return {s: cached_map[s] for s in unique_syms if s in cached_map and cached_map[s] > 0.0}

    def _sweep_full_market_movers(
        self,
        now_utc: datetime,
        sess: str,
        feed: DataFeed,
        realtime: bool = False,
        *,
        max_workers: int = 4,
        base: _SessionBase | None = None,
        unknown: dict[str, dict[str, Any]] | None = None,
        qualifying_out: list[dict[str, Any]] | None = None,
        persist_all_market_parquets: bool = False,
    ) -> tuple[
        list[dict[str, Any]], list[dict[str, Any]], dict[str, Any], dict[str, dict[str, Any]]
    ]:
        """Sweep 100% of active US NMS equities via official Alpaca StockSnapshotRequest."""
        t0 = time.monotonic()
        empty_summary: dict[str, Any] = {
            "enabled": bool(self.enable_full_market_sweep),
            "universe_scanned": 0,
            "qualifying_movers_count": 0,
            "early_stage_count": 0,
            "extreme_expansion_count": 0,
            "parabolic_climax_count": 0,
            "split_adjusted_count": 0,
            "spread_filtered_count": 0,
            "quote_exception_counts": {},
            "quote_rejected_count": 0,
            "pure_signed_pct_movers": _signed_mover_diagnostics({}),
            "adv20_covered_count": 0,
            "min_price_usd": float(self.early_mover_min_price),
            "min_dollar_vol_usd": float(self.early_mover_min_dollar_vol),
            "tod_rvol_expected_frac": 0.0,
            "tod_rvol_early_close": False,
            "elapsed_secs": 0.0,
        }
        dc = self.data_client
        if (
            not self.enable_full_market_sweep
            or sess == "CLOSED"
            or dc is None
            or not hasattr(dc, "get_stock_snapshot")
        ):
            return [], [], empty_summary, {}
        universe = self._load_nms_universe(now_utc)
        if not universe:
            return [], [], empty_summary, {}

        syms = list(universe)
        ny_date = now_utc.astimezone(_NY_TZ).date()
        elapsed_frac = _estimate_session_elapsed_fraction(now_utc, sess)
        is_early_close_day = _xnys_rth_close_hm(ny_date) < 960
        before_open = sess in {"OVERNIGHT", "PRE_MARKET"}
        if base is None:
            closes: dict[str, Any] | None = None if feed == DataFeed.SIP else {}
            self._request_last_closes(syms, closes)
            base = _SessionBase.at(now_utc, self._load_recent_split_factors(now_utc), closes)
        chunks = [syms[i : i + 1000] for i in range(0, len(syms), 1000)]
        budgeter = self._market_data_budgeter()
        budgeter.attach_to_client(dc)

        def _fetch_chunk(batch: list[str]) -> tuple[Mapping[str, Any], datetime]:
            try:
                budgeter.acquire()
                res = dc.get_stock_snapshot(
                    StockSnapshotRequest(symbol_or_symbols=batch, feed=feed)
                )
                received = (
                    self.snapshot_clock()
                    if self.snapshot_clock
                    else (datetime.now(UTC) if realtime else now_utc)
                )
                return (res if isinstance(res, Mapping) else {}), received
            except (APIError, ValueError, TypeError, AttributeError, OSError, RuntimeError):
                if self.observer:
                    raise
                return {}, now_utc

        if len(chunks) == 1:
            parts = [_fetch_chunk(chunks[0])]
        else:
            with ThreadPoolExecutor(max_workers=max(1, min(max_workers, len(chunks)))) as pool:
                parts = list(pool.map(_fetch_chunk, chunks))

        quote_exceptions: Counter[str] = Counter()
        # Bounded diagnostic sample, including observations without a prior close.
        rejected_sample: list[dict[str, Any]] = []

        def record_rejection(symbol: str, reason: str) -> None:
            quote_exceptions[reason] += 1
            if len(rejected_sample) < 50:
                rejected_sample.append(
                    {"symbol": symbol, "reason": reason, "order_eligible": False}
                )

        parsed_all: dict[str, dict[str, Any]] = {}
        adv_targets: set[str] = (
            {p.strip().upper() for p in self.pin_symbols if p and p.strip()}
            | set(EQUITY_BENCHMARKS)
            | set(FLAGSHIP_LIQUID_SYMBOLS)
        )
        adv_targets.add(VIX_PROXY_SYMBOL)

        strict = self.environment != "LIVE"
        conflicts = 0
        observed: dict[str, list[tuple[_Tick | None, _Tick | None, dict[str, Any], Any]]] = {}
        for part, received in parts:
            for raw_sym, snap in part.items():
                sym = str(raw_sym or "").strip().upper()
                if not sym or sym not in universe:
                    continue
                if (
                    strict
                    and isinstance(snap, dict)
                    and ("latestTrade" in snap or "latestQuote" in snap)
                ):
                    snap = _raw_snapshot_fields(snap)
                lt = _ga(snap, "latest_trade")
                lq = _ga(snap, "latest_quote")
                mb = _ga(snap, "minute_bar")
                db = _ga(snap, "daily_bar")
                resolved = base.resolve(sym, snap)
                px = _f(_ga(lt, "price"), 0.0) if lt is not None else 0.0
                price_from_trade = px > 0.0
                today = db if _daily_bar_date(db) == base.day else None
                if px <= 0.0:
                    px = _f(_ga(today, "close"))
                use_daily = not before_open and today is not None
                dvol = _f(_ga(today, "volume")) if use_daily else 0.0
                dopen = _f(_ga(today, "open")) if use_daily else 0.0
                dvwap = _f(_ga(today, "vwap")) if use_daily else 0.0

                bid = _f(_ga(lq, "bid_price"), 0.0) if lq is not None else 0.0
                ask = _f(_ga(lq, "ask_price"), 0.0) if lq is not None else 0.0
                spread_bps: float | None = None
                if bid > 0.0 and ask >= bid:
                    mid = 0.5 * (bid + ask)
                    if mid > 0.0:
                        spread_bps = round(((ask - bid) / mid) * 10_000.0, 1)

                lt_time = _Tick.parse(_ga(lt, "timestamp"), strict=strict)
                lq_time = _Tick.parse(_ga(lq, "timestamp"), strict=strict)
                book_state = _snapshot_quote_state(
                    snap, bid, ask, lq_time, lt_time, received if strict else now_utc, strict=strict
                )
                state = self._trading_states.setdefault(
                    sym, _TradingState(gap=self._status_channel.gap)
                )
                if strict and any(
                    str(_ga(row, "symbol", sym)).strip().upper() != sym for row in (snap, lt, lq)
                ):
                    book_state = "SYMBOL_MISMATCH"
                reject = None if book_state in {"TWO_SIDED_VALID", "LOCKED"} else book_state
                if strict and sess == "OVERNIGHT" and sym in self._overnight_halts:
                    reject = "OVERNIGHT_HALTED"
                if strict and state.halt:
                    conflicts += int(not reject)
                    reject = "LULD_HALTED"
                if reject:
                    record_rejection(sym, reject)
                    if strict:
                        watermark = (
                            max(lt_time, lq_time)
                            if lt_time and lq_time and max(lt_time, lq_time) <= _Tick(received)
                            else _Tick(received)
                        )
                        state.rejected_at = max(state.rejected_at or watermark, watermark)
                if resolved is None or px <= 0.0:
                    if unknown is not None:
                        reason = "NO_VALID_PRIOR_SESSION_CLOSE" if resolved is None else "NO_PRICE"
                        unknown[sym] = _unknown_move(sym, reason, now_utc, feed, snap)
                        if resolved:
                            unknown[sym].update(base.evidence)
                    continue
                pdb, prev_close, factor = resolved
                pvol = _f(_ga(pdb, "volume")) / factor
                split_adjusted = factor != 1.0
                split_factor = round(factor, 4)
                mb_time = _snapshot_time(_ga(mb, "timestamp"))
                db_time = _snapshot_time(_ga(db, "timestamp"))
                price_time = lt_time if price_from_trade else db_time
                pdb_time = _snapshot_time(_ga(pdb, "timestamp"))
                pdb_day = base.prior.isoformat()

                daily_pct = ((px / prev_close) - 1.0) * 100.0
                intra_open_pct = (((px / dopen) - 1.0) * 100.0) if dopen > 0.0 else None
                vwap_dist_pct = (((px / dvwap) - 1.0) * 100.0) if dvwap > 0.0 else None
                # At discovery time only liquidity is known. Keep it separate
                # from the session volume retrieved for shortlisted names.
                if not use_daily:
                    dvol = pvol
                dollar_vol = (px if use_daily else prev_close) * dvol
                is_flagship = sym in FLAGSHIP_LIQUID_SYMBOLS
                eff_sweep_dvol = max(dollar_vol, prev_close * pvol * 0.25 if pvol > 0.0 else 0.0)
                is_large_cap_liquid = (
                    px >= 10.0
                    and dollar_vol >= 10_000_000.0
                    and (spread_bps is None or float(spread_bps) <= 35.0)
                ) or (
                    px >= 20.0
                    and eff_sweep_dvol >= 25_000_000.0
                    and dvol >= 25_000.0
                    and abs(daily_pct) >= 0.8
                    and (spread_bps is None or float(spread_bps) <= 12.0)
                )
                is_early_runner_probe = (
                    px >= 3.0
                    and dollar_vol >= 1_500_000.0
                    and dvol >= 100_000.0
                    and 3.0 <= abs(daily_pct) <= 35.0
                    and (spread_bps is None or float(spread_bps) <= 120.0)
                )
                is_qual = (
                    px >= self.early_mover_min_price
                    and dollar_vol >= self.early_mover_min_dollar_vol
                    and (
                        (
                            dvol >= 100_000.0
                            and (
                                abs(daily_pct) >= 3.0
                                or (is_large_cap_liquid and abs(daily_pct) >= 0.8)
                            )
                        )
                        or (is_flagship and px >= 10.0 and abs(daily_pct) >= 0.8)
                    )
                ) or is_early_runner_probe
                is_first_hint_probe = (
                    px >= FIRST_HINT_MIN_PRICE
                    and dollar_vol >= FIRST_HINT_MIN_DOLLAR_VOL
                    and FIRST_HINT_MIN_ABS_MOVE_PCT <= abs(daily_pct) <= FIRST_HINT_MAX_ABS_MOVE_PCT
                    and (spread_bps is None or float(spread_bps) <= FIRST_HINT_MAX_SPREAD_BPS)
                    and dvol >= 50_000.0
                )
                is_extreme_rvol_probe = (
                    px >= 10.0
                    and dollar_vol >= 25_000_000.0
                    and abs(daily_pct) >= 3.0
                    and (spread_bps is None or float(spread_bps) <= 300.0)
                    and dvol >= 50_000.0
                )
                if not reject and (is_qual or is_first_hint_probe or is_extreme_rvol_probe):
                    adv_targets.add(sym)
                parsed_all[sym] = {
                    "received_at_utc": received.isoformat(),
                    **state.evidence(received),
                    "px": px,
                    "prev_close": prev_close,
                    "use_daily": use_daily,
                    "dvol": dvol,
                    "pvol": pvol,
                    "daily_pct": daily_pct,
                    "intra_open_pct": intra_open_pct,
                    "vwap_dist_pct": vwap_dist_pct,
                    "dvwap": dvwap if dvwap > 0.0 else None,
                    "dollar_vol": dollar_vol,
                    "spread_bps": spread_bps,
                    "split_adjusted": split_adjusted,
                    "split_factor": split_factor,
                    "tv_ex": universe[sym],
                    "quote_book_state": book_state,
                    "quote_reject_reason": reject,
                    "is_qual": is_qual,
                    "is_large_cap_liquid": is_large_cap_liquid,
                    "latest_trade_timestamp_utc": lt_time.isoformat() if lt_time else None,
                    "price_observed_at_utc": price_time.isoformat() if price_time else None,
                    "best_bid": bid,
                    "best_ask": ask,
                    "latest_quote_timestamp_utc": lq_time.isoformat() if lq_time else None,
                    "minute_bar_timestamp_utc": mb_time.isoformat() if mb_time else None,
                    "minute_bar_low": _safe_finite(_ga(mb, "low")),
                    "daily_bar_timestamp_utc": db_time.isoformat() if db_time else None,
                    "pdb_timestamp_utc": pdb_time.isoformat() if pdb_time else None,
                    "pdb_session_date": pdb_day,
                }

                if strict:
                    observed.setdefault(sym, []).append((lt_time, lq_time, parsed_all[sym], snap))

        # Reconcile all priced observations before either signed display or admission.
        if unknown:
            for symbol in unknown:
                parsed_all.pop(symbol, None)
                observed.pop(symbol, None)
        # A rejection still advances its own watermark above, even if superseded here.
        duplicates: dict[str, list[dict[str, Any]]] = {}
        snap_meta: dict[str, dict[str, Any]] = {}
        rejected_observations = quote_exceptions.total()
        for sym, observations in observed.items():
            state = self._trading_states[sym]
            trade, quote, chosen, _ = observations[0]
            conflict = False
            if len(observations) > 1:
                evidence = [_duplicate_evidence(row, snap) for _, _, row, snap in observations]
                duplicates[sym] = sorted(evidence, key=lambda r: json.dumps(r, sort_keys=True))
                # A maximum must beat every different observation on BOTH clocks.
                # A missing clock cannot prove order. Only exact replays can tie.
                complete = [(t, q, i) for i, (t, q, _, _) in enumerate(observations) if t and q]
                if complete:
                    trade, quote, best = max(complete)
                else:
                    best = 0
                conflict = any(
                    not (trade and quote and t and q and trade > t and quote > q)
                    and (
                        item["source"] != evidence[best]["source"]
                        or item["quote_reject_reason"] != evidence[best]["quote_reject_reason"]
                    )
                    for item, (t, q, _, _) in zip(evidence, observations, strict=True)
                )
                if not conflict:
                    chosen = min(
                        (r for t, q, r, _ in observations if (t, q) == (trade, quote)),
                        key=lambda r: r["received_at_utc"],
                    )
            prior = state.conflict
            if conflict or (prior and trade and quote and (trade <= prior[0] or quote <= prior[1])):
                valid_pairs = [
                    (t, q)
                    for t, q, r, _ in observations
                    if t and q and not r["quote_reject_reason"]
                ]
                # Each rejected tick already has its own reason and watermark.
                # Retain a separate bound only for unresolved competing valid pairs.
                rejected_observations += len(valid_pairs)
                if valid_pairs and (prior or len(valid_pairs) > 1):
                    if prior:
                        valid_pairs.append(prior)
                    state.conflict = (
                        max(t for t, _ in valid_pairs),
                        max(q for _, q in valid_pairs),
                    )
                if sym not in duplicates:
                    duplicates[sym] = [_duplicate_evidence(chosen, observations[0][3])]
                if valid_pairs:
                    record_rejection(sym, "DUPLICATE_CONFLICT")
                else:
                    quote_exceptions["DUPLICATE_CONFLICT"] += 1
                del parsed_all[sym]
                snap_meta[sym] = {
                    "symbol": sym,
                    "session": sess,
                    "feed": feed.value,
                    "as_of_utc": now_utc.isoformat(),
                    "order_eligible": False,
                    "quote_book_state": "UNAVAILABLE",
                    "quote_reject_reason": "DUPLICATE_CONFLICT",
                    "last_price": None,
                    "prev_close": chosen["prev_close"]
                    if all(r["prev_close"] == chosen["prev_close"] for _, _, r, _ in observations)
                    else None,
                    "price_observed_at_utc": None,
                    "received_at_utc": None,
                    **{
                        key: value
                        for key, value in chosen.items()
                        if (key.startswith("status_") or key in ("halt_latched", "received_at_utc"))
                        and all(r[key] == value for _, _, r, _ in observations)
                    },
                    "latest_trade_timestamp_utc": None,
                    "latest_quote_timestamp_utc": None,
                }
                continue
            parsed_all[sym] = chosen
            if chosen["quote_reject_reason"] or not trade or not quote:
                continue
            state.conflict = None
            if state.rejected_at and min(trade, quote) <= state.rejected_at:
                rejected_observations += 1
                chosen["quote_reject_reason"] = "NOT_NEWER_THAN_REJECTION"
                record_rejection(sym, "NOT_NEWER_THAN_REJECTION")

        # Size needs the SIP volume at every hour. A ratio needs that of the session's own feed.
        own_adv20 = self._load_or_fetch_adv20(
            sorted(adv_targets), now_utc, feed, None if base.sip is None else {}
        )
        adv20_map = own_adv20 if base.sip is None else {}
        if base.sip is not None:
            base.adv20_asked.update(dict.fromkeys(adv_targets, False))
            pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="last-close")
            pool.submit(
                self._load_or_fetch_adv20, list(adv_targets), now_utc, DataFeed.SIP, base.adv20
            )
            pool.shutdown(wait=False)

        qualifying: list[dict[str, Any]] = []
        early_candidates: list[dict[str, Any]] = []
        split_adjusted_count = 0
        spread_filtered_count = 0
        adv20_covered_count = 0
        max_early_spread_bps = 150.0 if sess == "RTH" else 300.0

        for sym, rec in parsed_all.items():
            px = float(rec["px"])
            prev_close = float(rec["prev_close"])
            use_daily = rec["use_daily"]
            dvol = float(rec["dvol"])
            pvol = float(rec["pvol"])
            daily_pct = float(rec["daily_pct"])
            intra_open_pct = rec["intra_open_pct"]
            vwap_dist_pct = rec["vwap_dist_pct"]
            dollar_vol = float(rec["dollar_vol"])
            spread_bps = rec["spread_bps"]
            split_adjusted = bool(rec["split_adjusted"])
            split_factor = float(rec["split_factor"])
            tv_ex = str(rec["tv_ex"])

            adv20_val = adv20_map.get(sym)
            if own_adv20.get(sym, 0.0) > 0.0:
                base_vol = own_adv20[sym]
                rvol_baseline_source = "adv_20_median_split_adj"
            else:
                # The last session's bar is SIP's, so it is no base for another feed's volume.
                base_vol = pvol if base.sip is None else 0.0
                rvol_baseline_source = "prev_daily_bar"

            daily_rvol = (dvol / base_vol) if use_daily and base_vol > 0.0 else 0.0
            tod_rvol = (daily_rvol / elapsed_frac) if daily_rvol > 0.0 else 0.0
            landscape_rocket_ok = (
                px >= 2.0
                and dollar_vol >= 2_000_000.0
                and (spread_bps is None or float(spread_bps) <= 35.0)
                and abs(daily_pct) >= 3.0
                and tod_rvol >= 2.5
            )
            early_rocket_flag = bool(
                landscape_rocket_ok
                and (
                    px < 10.0
                    or abs(daily_pct) >= 12.0
                    or (adv20_val is not None and 0.0 < adv20_val < 1_000_000.0)
                )
            )

            admission = {
                "latest_trade_timestamp_utc": rec["latest_trade_timestamp_utc"],
                "best_bid": rec.get("best_bid"),
                "best_ask": rec.get("best_ask"),
                "latest_quote_timestamp_utc": rec["latest_quote_timestamp_utc"],
                **{
                    k: v
                    for k, v in rec.items()
                    if k.startswith("status_") or k in ("halt_latched", "received_at_utc")
                },
                "quote_book_state": rec["quote_book_state"],
                "quote_reject_reason": rec["quote_reject_reason"],
                "order_eligible": False,
                "as_of_utc": now_utc.isoformat(),
                **base.evidence,
                "last_session_dollar_vol": round(prev_close * pvol, 2) if pvol > 0 else None,
                "volume_source": "daily_bar" if use_daily and dvol > 0 else "unknown",
                "volume_feeds": [feed.value],
                "session_volume": dvol if use_daily and dvol > 0 else None,
            }
            snap_meta[sym] = {
                **admission,
                "symbol": sym,
                "feed": str(getattr(feed, "value", feed)).strip().lower() or None,
                "is_large_cap_liquid": bool(rec.get("is_large_cap_liquid")),
                "prev_close": prev_close,
                "last_price": px,
                "daily_change_pct": round(daily_pct, 2),
                "daily_volume": dvol if use_daily else None,
                "prev_daily_volume": pvol,
                "adv_20": round(adv20_val, 0) if adv20_val is not None else None,
                "rvol_baseline_source": rvol_baseline_source if use_daily else None,
                "daily_rvol": round(daily_rvol, 2) if use_daily else None,
                "tod_rvol": round(tod_rvol, 2) if use_daily else None,
                "tod_rvol_expected_frac": round(elapsed_frac, 4),
                "is_flagship_liquid": sym in FLAGSHIP_LIQUID_SYMBOLS,
                "dollar_vol": round(dollar_vol, 2) if use_daily else None,
                "spread_bps": spread_bps,
                "split_adjusted": split_adjusted,
                "split_factor": split_factor,
                "early_momentum_rocket": early_rocket_flag,
                "exchange": tv_ex,
                "side": "BUY" if daily_pct >= 0.0 else "SELL",
                "session": sess,
                "vwap": round(float(rec["dvwap"]), 4) if rec.get("dvwap") is not None else None,
                "session_vwap": (
                    round(float(rec["dvwap"]), 4) if rec.get("dvwap") is not None else None
                ),
                "session_vwap_trigger_price": (
                    round(float(rec["dvwap"]), 4) if rec.get("dvwap") is not None else None
                ),
                "avwap_trigger_price": (
                    round(float(rec["dvwap"]), 4) if rec.get("dvwap") is not None else None
                ),
                "vwap_anchor_kind": (
                    "SESSION_VWAP_DAILY_BAR" if rec.get("dvwap") is not None else None
                ),
                "is_true_anchored_vwap": False,
                "vwap_dist_pct": (
                    round(float(vwap_dist_pct), 2) if vwap_dist_pct is not None else None
                ),
                "intra_open_pct": (
                    round(float(intra_open_pct), 2) if intra_open_pct is not None else None
                ),
                "price_observed_at_utc": rec["price_observed_at_utc"],
                "minute_bar_timestamp_utc": rec.get("minute_bar_timestamp_utc"),
                "minute_bar_low": rec.get("minute_bar_low"),
                "daily_bar_timestamp_utc": rec.get("daily_bar_timestamp_utc"),
                "pdb_timestamp_utc": rec.get("pdb_timestamp_utc"),
                "pdb_session_date": rec.get("pdb_session_date"),
                "prior_close_fallback_used": False,
            }
            if split_adjusted:
                split_adjusted_count += 1
            if rec["quote_reject_reason"] or not rec["is_qual"]:
                continue
            if adv20_val is not None and adv20_val > 0.0:
                adv20_covered_count += 1
            if sym in base.adv20_asked:
                base.adv20_asked[sym] = True

            stage = _classify_mover_stage(daily_pct, tod_rvol)
            is_large_cap_liquid = bool(rec.get("is_large_cap_liquid"))
            price_tier = (
                "LARGE_CAP_LIQUID"
                if is_large_cap_liquid
                else ("INSTITUTIONAL_GE10" if px >= self.min_price else "SMALLCAP_EARLY_1_TO_10")
            )
            side = "BUY" if daily_pct > 0.0 else "SELL"
            dvwap_px = rec.get("dvwap")
            capped_rvol = min(tod_rvol, 500.0)
            spread_penalty = (
                min(25.0, max(0.0, (float(spread_bps) - 100.0) * 0.05))
                if spread_bps is not None
                else 0.0
            )
            whole_score = (
                min(abs(daily_pct), 150.0) * 1.6
                + math.log1p(max(0.0, capped_rvol)) * 7.5
                + math.log1p(max(0.0, dollar_vol / 1_000_000.0)) * 3.0
                - spread_penalty
            )
            low_rvol_demoted = (
                use_daily
                and stage in {"PARABOLIC_CLIMAX_SURGE", "ACTIVE_EXTREME_EXPANSION"}
                and tod_rvol < 1.0
            )
            row = {
                **admission,
                "symbol": sym,
                "exchange": tv_ex,
                "tv_symbol": f"{tv_ex}:{sym}",
                "stage": stage,
                "price_tier": price_tier,
                "liquidity_tier": price_tier,
                "side": side,
                "session": sess,
                "last_price": round(px, 4),
                "prior_close": round(prev_close, 4),
                "daily_change_pct": round(daily_pct, 2),
                "session_move_pct": round(daily_pct, 2),
                "intraday_from_open_pct": round(intra_open_pct, 2)
                if intra_open_pct is not None
                else None,
                "vwap": round(float(dvwap_px), 4) if dvwap_px is not None else None,
                "session_vwap": round(float(dvwap_px), 4) if dvwap_px is not None else None,
                "session_vwap_trigger_price": (
                    round(float(dvwap_px), 4) if dvwap_px is not None else None
                ),
                "avwap_trigger_price": round(float(dvwap_px), 4) if dvwap_px is not None else None,
                "vwap_anchor_kind": "SESSION_VWAP_DAILY_BAR" if dvwap_px is not None else None,
                "is_true_anchored_vwap": False,
                "vwap_dist_pct": round(vwap_dist_pct, 2) if vwap_dist_pct is not None else None,
                "daily_volume": round(dvol, 0) if use_daily else None,
                "prev_daily_volume": round(pvol, 0),
                "adv_20": round(adv20_val, 0) if adv20_val is not None else None,
                "rvol_baseline_source": rvol_baseline_source if use_daily else None,
                "daily_rvol": round(daily_rvol, 2) if use_daily else None,
                "tod_rvol": round(tod_rvol, 2) if use_daily else None,
                "tod_rvol_expected_frac": round(elapsed_frac, 4),
                "is_flagship_liquid": sym in FLAGSHIP_LIQUID_SYMBOLS,
                "early_ignition_detected": bool(tod_rvol >= 8.0 and abs(daily_pct) >= 2.5),
                "rvol": round(tod_rvol, 2) if use_daily else None,
                "rvol_normalized": round(tod_rvol, 2) if use_daily else None,
                "dollar_vol": round(dollar_vol, 2) if use_daily else None,
                "spread_bps": spread_bps,
                "split_adjusted": split_adjusted,
                "split_factor": split_factor,
                "low_rvol_demoted": low_rvol_demoted,
                "early_momentum_rocket": early_rocket_flag,
                "score": round(whole_score, 2),
            }
            if spread_bps is not None and float(spread_bps) > 500.0:
                spread_filtered_count += 1
            if abs(daily_pct) >= 3.0 or is_large_cap_liquid:
                qualifying.append(row)

            spread_ok_early = spread_bps is not None and float(spread_bps) <= max_early_spread_bps
            vwap_aligned = (
                vwap_dist_pct is None
                or (daily_pct > 0.0 and -2.5 <= vwap_dist_pct <= 12.0)
                or (daily_pct < 0.0 and -12.0 <= vwap_dist_pct <= 2.5)
            )
            early_move_ok = 3.0 <= abs(daily_pct) < 25.0 and tod_rvol >= 2.0
            large_cap_early_ok = is_large_cap_liquid and (
                (1.5 <= abs(daily_pct) < 25.0 and tod_rvol >= 1.5)
                or (0.8 <= abs(daily_pct) < 25.0 and tod_rvol >= 2.0)
            )
            flagship_early_ok = (
                sym in FLAGSHIP_LIQUID_SYMBOLS
                and 3.0 <= abs(daily_pct) < 25.0
                and dollar_vol >= self.early_mover_min_dollar_vol
            )
            extreme_rvol_capture_ok = (
                px >= 10.0
                and dollar_vol >= 25_000_000.0
                and tod_rvol >= 25.0
                and abs(daily_pct) >= 3.0
                and (spread_bps is None or float(spread_bps) <= 300.0)
            )
            if (
                (
                    early_move_ok
                    or large_cap_early_ok
                    or flagship_early_ok
                    or (landscape_rocket_ok and abs(daily_pct) < 25.0)
                )
                and vwap_aligned
                and spread_ok_early
            ) or extreme_rvol_capture_ok:
                open_expand = (
                    3.0
                    if intra_open_pct is not None
                    and (
                        (daily_pct > 0.0 and intra_open_pct > 0.0)
                        or (daily_pct < 0.0 and intra_open_pct < 0.0)
                    )
                    else 0.0
                )
                liq_bonus = 4.0 if is_large_cap_liquid else 0.0
                early_score = (
                    abs(daily_pct) * 1.4
                    + math.log1p(min(tod_rvol, 200.0)) * 9.0
                    + math.log1p(max(0.0, dollar_vol / 1_000_000.0)) * 2.5
                    + open_expand
                    + liq_bonus
                )
                early_candidates.append(
                    row
                    | {
                        "stage": (
                            "CRITICAL_EXTREME_CAPTURE"
                            if (extreme_rvol_capture_ok and abs(daily_pct) >= 25.0)
                            else "EARLY_STAGE_IGNITION"
                        ),
                        "early_stage_score": round(early_score, 2),
                    }
                )

        # Wave 21: Capture full un-truncated qualifying pool BEFORE [:25]/[:15] slicing.
        if qualifying_out is not None:
            qualifying_out.extend(qualifying)

        top_full_pool = [
            r for r in qualifying if r["spread_bps"] is not None and float(r["spread_bps"]) <= 500.0
        ]
        top_full_pool.sort(
            key=lambda r: (
                1 if bool(r.get("low_rvol_demoted")) else 0,
                -float(r["score"]),
                -abs(float(r["daily_change_pct"])),
                r["symbol"],
            )
        )
        early_candidates.sort(
            key=lambda r: (-float(r["early_stage_score"]), -_f(r["tod_rvol"]), r["symbol"])
        )
        top_early_pool: list[dict[str, Any]] = list(early_candidates[:15])
        seen_early = {r["symbol"] for r in top_early_pool}
        if len(early_candidates) > 15:
            flagship_early = [
                r
                for r in early_candidates
                if r["symbol"] in FLAGSHIP_LIQUID_SYMBOLS
                and abs(float(r["daily_change_pct"])) >= 3.0
                and r["symbol"] not in seen_early
            ]
            sell_early = [
                r for r in early_candidates if r["side"] == "SELL" and r["symbol"] not in seen_early
            ]
            lc_early = [
                r
                for r in early_candidates
                if r.get("liquidity_tier") == "LARGE_CAP_LIQUID" and r["symbol"] not in seen_early
            ]
            inject_early = [*flagship_early[:3], *sell_early[:2], *lc_early[:2]]
            if inject_early:
                keep_n = max(1, 15 - len(inject_early))
                merged_early: list[dict[str, Any]] = []
                used_e: set[str] = set()
                for cand in (*top_early_pool[:keep_n], *inject_early):
                    if cand["symbol"] not in used_e and len(merged_early) < 15:
                        used_e.add(cand["symbol"])
                        merged_early.append(cand)
                merged_early.sort(
                    key=lambda r: (
                        -float(r["early_stage_score"]),
                        -_f(r["tod_rvol"]),
                        r["symbol"],
                    )
                )
                top_early_pool = merged_early
        # Only report measured zeros. A quiet REST response has no halt coverage.
        if strict and len(parsed_all) == len(universe):
            if all(
                r["quote_book_state"] in {"LOCKED", "TWO_SIDED_VALID", "STALE_TRADE"}
                for r in parsed_all.values()
            ):
                quote_exceptions.setdefault("STALE_QUOTE", 0)
            if all(
                r["quote_book_state"] in {"LOCKED", "TWO_SIDED_VALID"} for r in parsed_all.values()
            ):
                quote_exceptions.setdefault("STALE_TRADE", 0)
            if all(r["status_action"] in {"halt", "pause", "resume"} for r in parsed_all.values()):
                quote_exceptions.setdefault("LULD_HALTED", 0)
        top_full = [row | {"rank": idx} for idx, row in enumerate(top_full_pool[:25], 1)]
        top_early = [row | {"rank": idx} for idx, row in enumerate(top_early_pool, 1)]
        summary = {
            "enabled": True,
            "universe_scanned": len(universe),
            "observed_snapshots": len(snap_meta),
            "admitted_snapshots": sum(not row["quote_reject_reason"] for row in snap_meta.values())
            if strict
            else len(snap_meta),
            "membership_sha256": sweep_membership_digest(snap_meta, qualifying),
            "qualifying_movers_count": len(qualifying),
            "early_stage_count": len(early_candidates),
            "extreme_expansion_count": sum(
                1 for r in top_full_pool if r["stage"] == "ACTIVE_EXTREME_EXPANSION"
            ),
            "parabolic_climax_count": sum(
                1 for r in top_full_pool if r["stage"] == "PARABOLIC_CLIMAX_SURGE"
            ),
            "split_adjusted_count": split_adjusted_count,
            "spread_filtered_count": spread_filtered_count,
            "halt_state_conflicts": conflicts,
            "quote_exception_counts": dict(quote_exceptions),
            "quote_rejected_count": rejected_observations,
            "rejected_observation_sample": rejected_sample,
            "duplicate_observations": duplicates,
            "pure_signed_pct_movers": _signed_mover_diagnostics(parsed_all),
            "adv20_covered_count": adv20_covered_count,
            "min_price_usd": float(self.early_mover_min_price),
            "min_dollar_vol_usd": float(self.early_mover_min_dollar_vol),
            "tod_rvol_expected_frac": round(elapsed_frac, 5),
            "tod_rvol_early_close": is_early_close_day,
            "elapsed_secs": round(time.monotonic() - t0, 2),
        }
        return top_full, top_early, summary, snap_meta

    def sweep_fast_snapshot_top_movers(
        self,
        now_utc: datetime,
        sess: str,
        feed: DataFeed,
        *,
        top_n: int = 25,
        bars_top_n: int = 20,
        max_workers: int = 2,
    ) -> list[dict[str, Any]]:
        """Whole-market fast snapshot radar ranked by `discovery.compute_potential_priority_score`.

        Reuses `_sweep_full_market_movers` (snapshot / NMS universe / ADV20 / split / budgeter,
        `max_workers <= 2`) and `_fetch_bars_batched` (attested CLOSED 1m bars, single chunk) with
        zero new HTTP clients. Per mover it attaches Mode 4
        (`discovery.detect_consec_concession_volume_buyin`) and Mode 2 high-technical
        (`discovery.compute_high_technical_leader_indicators`) indicators plus Desk Refinement C
        telemetry: `mtf_alignment_count`, `choppiness_index`, `fractal_efficiency`,
        `tsmom_20d_aligned`, `mode4_subpattern`, `buy_vol_source`, `consec_buyin_bars`,
        `potential_priority_score`. PAPER-only observational radar; it never places orders.
        """
        eff_workers = max(1, min(2, int(max_workers)))
        top_full, top_early, _, snap_meta = self._sweep_full_market_movers(
            now_utc, sess, feed, max_workers=eff_workers, realtime=True
        )
        movers: dict[str, dict[str, Any]] = {}
        for row in (*top_early, *top_full):
            m_sym = str(row.get("symbol") or "").strip().upper()
            if m_sym and m_sym not in movers:
                movers[m_sym] = dict(row)
        if not movers:
            return []
        by_move = sorted(
            movers,
            key=lambda k: (-abs(_f(movers[k].get("daily_change_pct"), 0.0)), k),
        )
        # Single `_fetch_bars_batched` chunk (<= 40 incl. benchmarks): no extra thread pool.
        bar_syms = by_move[: max(0, min(int(bars_top_n), 40 - len(EQUITY_BENCHMARKS)))]
        bars_map = self._fetch_bars_batched(bar_syms, now_utc, feed) if bar_syms else {}
        as_of_ns = int(now_utc.astimezone(UTC).replace(second=0, microsecond=0).timestamp() * 1e9)

        out: list[dict[str, Any]] = []
        for m_sym in by_move:
            row = movers[m_sym]
            meta = snap_meta.get(m_sym) or {}
            chg = _f(row.get("daily_change_pct"), 0.0)
            side: Literal["LONG", "SHORT"] = "LONG" if chg >= 0.0 else "SHORT"
            closed = [
                b
                for b in (bars_map.get(m_sym) or ())
                if _ga(b, "finality_source") == HISTORICAL_CLOSED_1M_FINALITY_SOURCE
            ]
            tech: dict[str, Any] = {}
            mode4: dict[str, Any] = {}
            aligned = 1 if chg != 0.0 else 0
            if closed:
                frame_cols: dict[str, list[Any]] = {
                    "timestamp_ns": [int(_ga(b, "timestamp").timestamp() * 1e9) for b in closed],
                    "t_close_ns": [
                        int(_ga(b, "timestamp").timestamp() * 1e9) + 60_000_000_000 for b in closed
                    ],
                    "open": [_f(_ga(b, "open")) for b in closed],
                    "high": [_f(_ga(b, "high")) for b in closed],
                    "low": [_f(_ga(b, "low")) for b in closed],
                    "close": [_f(_ga(b, "close")) for b in closed],
                    "volume": [max(0.0, _f(_ga(b, "volume"))) for b in closed],
                }
                # Never fabricate trade_count=0: a missing/invalid count drops the column so
                # Mode 4 fails closed with TRADE_COUNT_UNAVAILABLE.
                tcs = [_safe_finite(_ga(b, "trade_count")) for b in closed]
                if all(tc_v is not None and tc_v >= 0.0 for tc_v in tcs):
                    frame_cols["trade_count"] = [int(tc_v or 0.0) for tc_v in tcs]
                frame = pl.DataFrame(frame_cols)
                if frame.height >= 2:
                    tech = disc.compute_high_technical_leader_indicators(frame, side=side)
                if side == "LONG":
                    mode4 = disc.detect_consec_concession_volume_buyin(
                        frame,
                        interval="1m",
                        symbol=m_sym,
                        as_of_ns=as_of_ns,
                        buy_vol_source="TICK_RULE",
                        tod_rvol=_safe_finite(row.get("tod_rvol")),
                    )
                closes = frame["close"].to_list()
                opens = frame["open"].to_list()
                for win in (1, 5, 15, 60):
                    if len(closes) >= win:
                        w_ret = closes[-1] - opens[-win]
                        if (w_ret > 0.0 and side == "LONG") or (w_ret < 0.0 and side == "SHORT"):
                            aligned += 1
            spread = _safe_finite(row.get("spread_bps", meta.get("spread_bps")))
            chop = _safe_finite(tech.get("choppiness_index"))
            # `tsmom_20d_aligned` needs daily bars; the radar only has intraday 1m bars, so it is
            # reported honestly as None instead of a 20-minute proxy under a 20-day name.
            tsmom = None
            consec = int(mode4.get("consec_buyin_bars") or 0)
            pps = disc.compute_potential_priority_score(
                consec_buyin_bars=consec,
                mode4_triggered=bool(mode4.get("triggered")),
                mtf_alignment_count=aligned,
                intervals_available_count=5,
                choppiness_index=chop,
                tsmom_20d_aligned=tsmom if isinstance(tsmom, bool) else None,
                spread_bps=spread,
                upper_wick_frac=_safe_finite(mode4.get("upper_wick_frac")),
            )
            out.append(
                row
                | {
                    "symbol": m_sym,
                    "radar_side": side,
                    "closed_1m_bars_attested": len(closed),
                    "mtf_alignment_count": aligned,
                    "choppiness_index": chop,
                    "fractal_efficiency": _safe_finite(tech.get("fractal_efficiency")),
                    "tsmom_20d_aligned": tsmom if isinstance(tsmom, bool) else None,
                    "mode4_triggered": bool(mode4.get("triggered")),
                    "mode4_subpattern": mode4.get("mode4_subpattern"),
                    "buy_vol_source": mode4.get("buy_vol_source"),
                    "consec_buyin_bars": consec,
                    "high_technical_indicators": tech,
                    "potential_priority_score": round(float(pps), 4),
                }
            )
        out.sort(key=lambda r: (-_f(r.get("potential_priority_score"), 0.0), str(r["symbol"])))
        return [r | {"radar_rank": i} for i, r in enumerate(out[: max(0, int(top_n))], 1)]

    def _fetch_prev_closes(
        self, syms: Sequence[str], feed: DataFeed, base: _SessionBase
    ) -> dict[str, float]:
        """Fetch the same dated close as the sweep, including for benchmarks."""
        dc = self.data_client
        if dc is None or not syms or not hasattr(dc, "get_stock_snapshot"):
            return {}
        unique = list(dict.fromkeys(s.strip().upper() for s in syms if s and s.strip()))
        if base.sip is not None:
            return {s: found[1] for s in unique if (found := base.resolve(s, None))}
        out: dict[str, float] = {}
        budgeter = self._market_data_budgeter()
        budgeter.attach_to_client(dc)
        for i in range(0, len(unique), 50):
            chunk = unique[i : i + 50]
            try:
                budgeter.acquire()
                snaps = dc.get_stock_snapshot(
                    StockSnapshotRequest(symbol_or_symbols=chunk, feed=feed)
                )
            except (APIError, ValueError, TypeError, AttributeError, OSError, RuntimeError):
                if self.observer:
                    raise
                continue
            if not isinstance(snaps, Mapping):
                continue
            for sym, snap in snaps.items():
                symbol = str(sym).strip().upper()
                if isinstance(snap, dict):
                    snap = _raw_snapshot_fields(snap)
                if resolved := base.resolve(symbol, snap):
                    out[symbol] = resolved[1]
        return out

    def _resolve_vix_proxy_daily_pct(
        self,
        sweep_snap_meta: Mapping[str, Mapping[str, Any]],
        feed: DataFeed,
        sess: str,
        base: _SessionBase,
    ) -> float | None:
        """Resolve causal daily % change for VIXY proxy from sweep metadata or snapshot."""
        vix_meta = sweep_snap_meta.get(VIX_PROXY_SYMBOL) or {}
        if vix_meta.get("daily_change_pct") is not None:
            return round(_f(vix_meta["daily_change_pct"], 0.0), 3)
        if (
            self.data_client is not None
            and hasattr(self.data_client, "get_stock_snapshot")
            and sess != "CLOSED"
        ):
            try:
                budgeter = self._market_data_budgeter()
                budgeter.attach_to_client(self.data_client)
                budgeter.acquire()
                v_snaps = self.data_client.get_stock_snapshot(
                    StockSnapshotRequest(symbol_or_symbols=[VIX_PROXY_SYMBOL], feed=feed)
                )
                v_sn = v_snaps.get(VIX_PROXY_SYMBOL) if isinstance(v_snaps, Mapping) else None
                if v_sn is not None:
                    if isinstance(v_sn, dict):
                        v_sn = _raw_snapshot_fields(v_sn)
                    v_lt = _ga(v_sn, "latest_trade")
                    v_db = _ga(v_sn, "daily_bar")
                    resolved = base.resolve(VIX_PROXY_SYMBOL, v_sn)
                    v_px = _f(_ga(v_lt, "price"), 0.0) if v_lt is not None else 0.0
                    if v_px <= 0.0 and _daily_bar_date(v_db) == base.day:
                        v_px = _f(_ga(v_db, "close"), 0.0)
                    v_pc = resolved[1] if resolved else 0.0
                    if v_px > 0.0 and v_pc > 0.0:
                        return round(((v_px / v_pc) - 1.0) * 100.0, 3)
            except (APIError, ValueError, TypeError, AttributeError, OSError, RuntimeError):
                if self.observer:
                    raise
                return None
        return None

    def _enrich_sip(
        self,
        syms: Sequence[str],
        now_utc: datetime,
        feed: DataFeed = DataFeed.SIP,
        *,
        fetch_trades: bool = True,
        priority_symbols: Sequence[str] = (),
    ) -> tuple[dict[str, list[Any]], dict[str, dict[str, Any]]]:
        if self.data_client is None or not syms:
            return {}, {}
        dc = self.data_client
        if not fetch_trades or not hasattr(dc, "get_stock_trades"):
            return self._fetch_bars_batched(syms, now_utc, feed), {}
        if feed == DataFeed.BOATS:
            bars_map = self._fetch_bars_batched(syms, now_utc, feed)
            trf_targets = self._select_trf_targets(syms, bars_map, priority_symbols, max_targets=24)
            if not trf_targets:
                return bars_map, {}
            tr_start, tr_end = _resolve_prior_sip_trf_window(now_utc)
            trf_stats = self._fetch_trf_window(
                trf_targets,
                start_utc=tr_start,
                end_utc=tr_end,
                source="prior_sip_trf_carryover",
                as_of_iso=tr_end.isoformat(),
                sort=Sort.DESC,
                limit=1000,
            )
            return bars_map, trf_stats

        tr_end = now_utc.replace(second=0, microsecond=0) - timedelta(microseconds=1)
        tr_start = tr_end - timedelta(minutes=15) + timedelta(microseconds=1)
        if len(syms) <= 10:
            with ThreadPoolExecutor(max_workers=2) as pool:
                bars_fut = pool.submit(self._fetch_bars_batched, syms, now_utc, feed)
                trf_fut = pool.submit(
                    self._fetch_trf_window,
                    syms,
                    start_utc=tr_start,
                    end_utc=tr_end,
                    source="live_sip_trf_15m",
                    as_of_iso=tr_end.isoformat(),
                    limit=1000,
                )
                bars_map, trf_stats = bars_fut.result(), trf_fut.result()
            return bars_map, trf_stats

        bars_map = self._fetch_bars_batched(syms, now_utc, feed)
        trf_targets = self._select_trf_targets(syms, bars_map, priority_symbols, max_targets=32)
        trf_stats = self._fetch_trf_window(
            trf_targets,
            start_utc=tr_start,
            end_utc=tr_end,
            source="live_sip_trf_15m",
            as_of_iso=tr_end.isoformat(),
            limit=1000,
        )
        return bars_map, trf_stats

    def scan(
        self,
        *,
        top_k: int = 15,
        output_path: Path | None = None,
        now_utc: datetime | None = None,
        catalyst_factors: Mapping[str, Any] | None = None,
        catalyst_schedule: Any | None = None,
    ) -> dict[str, Any]:
        """Run whole-market Alpaca SIP/BOATS + FINRA TRF + OPRA + Catalyst scan."""
        from tier0_sota.catalysts import (
            CatalystScheduleV1,
            PrePlannedCatalystFactorV1,
            assert_catalyst_pit_safe,
            synthesize_preplanned_catalyst_factor,
        )
        from tier0_sota.live.paper_farm import (
            build_symbol_24x5_session_presets,
            compute_symbol_min_trailing_pct,
        )

        now = now_utc or datetime.now(UTC)
        now_ns = int(now.timestamp() * 1_000_000_000)
        scan_as_of_ns = now_ns
        scan_code_digest = resolve_running_code_digest()
        # Host clock readings are bound to the scan instant only when this scan read that
        # instant from the host clock itself; an injected instant gets evidence without them.
        scan_clock_evidence = capture_scan_clock_evidence(
            generated_at_utc=now.isoformat(),
            scan_code_digest=scan_code_digest,
            read_host_clock=now_utc is None,
        )
        eff_cat_factors_raw = (
            catalyst_factors if catalyst_factors is not None else self.catalyst_factors
        )
        eff_cat_schedule_raw = (
            catalyst_schedule if catalyst_schedule is not None else self.catalyst_schedule
        )
        resolved_cat_factors: dict[str, PrePlannedCatalystFactorV1] = {}
        if eff_cat_factors_raw is not None:
            for raw_sym, raw_cf in eff_cat_factors_raw.items():
                cf_obj = (
                    raw_cf
                    if isinstance(raw_cf, PrePlannedCatalystFactorV1)
                    else PrePlannedCatalystFactorV1.model_validate(raw_cf)
                )
                norm_sym = str(raw_sym).strip().upper()
                if cf_obj.symbol != norm_sym:
                    raise ValueError(
                        f"Catalyst factor symbol {cf_obj.symbol!r} does not match key {norm_sym!r}"
                    )
                assert_catalyst_pit_safe(
                    known_at_ns=cf_obj.known_at_ns,
                    as_of_ns=scan_as_of_ns,
                    prewall_enforced=cf_obj.prewall_enforced,
                    context=f"scanner:{cf_obj.symbol}",
                )
                resolved_cat_factors[norm_sym] = cf_obj
        resolved_cat_schedule: CatalystScheduleV1 | None = None
        if eff_cat_schedule_raw is not None:
            resolved_cat_schedule = (
                eff_cat_schedule_raw
                if isinstance(eff_cat_schedule_raw, CatalystScheduleV1)
                else CatalystScheduleV1.model_validate(eff_cat_schedule_raw)
            )
            assert_catalyst_pit_safe(
                known_at_ns=resolved_cat_schedule.as_of_ns,
                as_of_ns=scan_as_of_ns,
                prewall_enforced=resolved_cat_schedule.prewall_enforced,
                context="scanner:catalyst_schedule",
            )
        sess = eng.classify_us_equity_session_et(now_ns)
        eff_manifest_dir = (
            output_path.parent
            if output_path is not None
            else (
                self.calibration_manifest_path.parent
                if self.calibration_manifest_path is not None
                else None
            )
        )
        session_be_bps_map = (
            {
                s: resolve_session_be_plus_fee_bps(eff_manifest_dir, s, default_bps=Decimal("10"))
                for s in ("PRE_MARKET", "RTH", "AFTER_HOURS", "OVERNIGHT")
            }
            if eff_manifest_dir is not None
            else None
        )
        weights, symbol_min_trails, weight_meta = load_extreme_mover_calibration(
            self.calibration_manifest_path
        )
        tuning_cfg = load_early_mover_tuning_manifest(self.tuning_manifest_path, now_utc=now)
        tuned_weights: dict[str, float] = dict(tuning_cfg["weights"])
        tuning_run_id = str(tuning_cfg["tuning_run_id"])
        loaded_cal_keys = set(weight_meta.get("applied_weight_keys") or ())
        if tuning_cfg["loaded"]:
            live_cal_applied_keys = sorted(loaded_cal_keys & _TUNED_BRANCH_CALIBRATION_KEYS)
            live_tuned_applied_keys = sorted(
                str(k) for k in (tuning_cfg.get("applied_weight_keys") or ())
            )
            live_scoring_branch = "early_mover_tuning_plus_cal_addons"
        else:
            live_cal_applied_keys = sorted(loaded_cal_keys & set(DEFAULT_EARLY_MOVER_WEIGHTS))
            live_tuned_applied_keys = []
            live_scoring_branch = "calibration_weights_default_causal_v1"
        weight_meta = dict(weight_meta)
        weight_meta["loaded_weight_count"] = len(loaded_cal_keys)
        weight_meta["applied_weight_keys"] = live_cal_applied_keys
        weight_meta["applied_weight_count"] = len(live_cal_applied_keys)
        weight_meta["live_scoring_branch"] = live_scoring_branch
        overnight_seeds = (
            (*OVERNIGHT_SEED_SYMBOLS, *DEFAULT_PIN_SYMBOLS)
            if sess == "OVERNIGHT"
            else (FLAGSHIP_LIQUID_SYMBOLS if sess != "CLOSED" else ())
        )
        observer = self.observer

        def required[T](name: str, fn: Callable[[], T]) -> T:
            return observer.call(name, 20.0, fn) if observer else fn()

        def optional[T](name: str, seconds: float, fn: Callable[[], T], fallback: T) -> T:
            if observer is None:
                return fn()
            try:
                return observer.call(name, seconds, fn)
            except (APIError, OSError, ValueError, RuntimeError):
                return fallback

        feed = resolve_session_market_feed(sess, now_ns)
        sip_closes: dict[str, Any] | None = None if feed == DataFeed.SIP else {}
        if sip_closes is not None and self.enable_full_market_sweep:
            # Discovery gives these answers their head start on the sweep.
            self._request_last_closes(
                required("universe", lambda: self._load_nms_universe(now)), sip_closes
            )
        raw_cands = required(
            "discover",
            lambda: self._discover_raw(
                include_screener=(sess != "CLOSED"),
                extra_symbols=overnight_seeds,
            ),
        )
        base = _SessionBase.at(
            now, self._load_recent_split_factors(now) if sess != "CLOSED" else {}, sip_closes
        )
        unknown: dict[str, dict[str, Any]] = {}
        full_qualifying_capture: list[dict[str, Any]] = []
        full_market_top, early_stage_top, sweep_summary, sweep_snap_meta = required(
            "sweep",
            lambda: self._sweep_full_market_movers(
                now,
                sess,
                feed,
                now_utc is None,
                qualifying_out=full_qualifying_capture,
                base=base,
                unknown=unknown,
                persist_all_market_parquets=False,
            ),
        )
        before_open = sess in {"OVERNIGHT", "PRE_MARKET"}
        if before_open:
            # Both movers and most-actives can still describe the last session.
            # Keep discovery membership only, even for shortlist prioritization.
            for symbol, candidate in raw_cands.items():
                observed_row = sweep_snap_meta.get(symbol, {})
                candidate.update(
                    price=_f(observed_row.get("last_price")),
                    volume=0.0,
                    trade_count=0.0,
                    move=_f(observed_row.get("daily_change_pct")),
                )
                candidate["tags"] = list(
                    dict.fromkeys(
                        "alpaca_movers" if tag in {"alpaca_gainers", "alpaca_losers"} else tag
                        for tag in candidate.get("tags", [])
                    )
                )
        raw_count = len(raw_cands)
        admitted_snapshots = sweep_snap_meta
        if self.environment != "LIVE":
            admitted_snapshots = {
                k: v for k, v in sweep_snap_meta.items() if not v.get("quote_reject_reason")
            }
            # Keep pins available for bars/maintenance. They are not an admission override.
            if sweep_summary.get("universe_scanned"):
                raw_cands = {k: v for k, v in raw_cands.items() if k in admitted_snapshots}
            else:
                # Loss of a source is neither a new price pair nor a trading resumption.
                for sym in tuple(raw_cands):
                    prior = self._trading_states.get(sym)
                    if prior and (prior.halt or prior.rejected_at or prior.conflict):
                        del raw_cands[sym]
        # Inject liquid (>= min_price) whole-market movers (SHORT, flagship & large-cap)
        # into raw_cands so warrant/micro-cap sweeps never hide flagship leaders like TQQQ.
        flagship_sweep = [
            r
            for r in (*early_stage_top, *full_market_top)
            if r.get("symbol") in FLAGSHIP_LIQUID_SYMBOLS
            and abs(_f(r.get("daily_change_pct"), 0.0)) >= 3.0
        ]
        sell_sweep = [
            r
            for r in (*early_stage_top, *full_market_top)
            if _f(r.get("last_price"), 0.0) >= self.min_price and r.get("side") == "SELL"
        ]
        lc_sweep = [
            r
            for r in (*early_stage_top, *full_market_top)
            if r.get("liquidity_tier") == "LARGE_CAP_LIQUID"
        ]
        liquid_sweep_hits: list[dict[str, Any]] = []
        seen_sweep_syms: set[str] = set()
        for row in (
            *flagship_sweep,
            *early_stage_top,
            *sell_sweep[:6],
            *lc_sweep[:6],
            *full_market_top,
        ):
            r_px = _f(row.get("last_price"), 0.0)
            if r_px < self.min_price and not bool(row.get("early_momentum_rocket")):
                continue
            s_sym = str(row["symbol"])
            if s_sym not in seen_sweep_syms:
                seen_sweep_syms.add(s_sym)
                liquid_sweep_hits.append(row)
        for row in liquid_sweep_hits[:36]:
            s_sym = str(row["symbol"])
            rec = raw_cands.setdefault(
                s_sym,
                {
                    "symbol": s_sym,
                    "price": 0.0,
                    "volume": 0.0,
                    "move": 0.0,
                    "trade_count": 0.0,
                    "tags": [],
                },
            )
            rec["price"] = max(rec["price"], _f(row.get("last_price"), 0.0))
            rec["volume"] = max(rec["volume"], _f(row.get("daily_volume"), 0.0))
            if abs(_f(row.get("daily_change_pct"), 0.0)) > abs(rec["move"]):
                rec["move"] = _f(row.get("daily_change_pct"), 0.0)
            if "full_market_sweep" not in rec["tags"]:
                rec["tags"].append("full_market_sweep")

        # Item 785 Mode 2: lossless high-liquidity mid/large-cap leaders unioned with MTF-50
        # always reach `_fetch_bars_batched` enrichment (decoupled from OPRA/SEC budgets).
        mode2_mtf50_union = select_mode2_leader_mtf50_union(admitted_snapshots)
        for u_sym in mode2_mtf50_union:
            u_meta = admitted_snapshots.get(u_sym) or {}
            u_rec = raw_cands.setdefault(
                u_sym,
                {
                    "symbol": u_sym,
                    "price": 0.0,
                    "volume": 0.0,
                    "move": 0.0,
                    "trade_count": 0.0,
                    "tags": [],
                },
            )
            u_rec["price"] = max(_f(u_rec.get("price"), 0.0), _f(u_meta.get("last_price"), 0.0))
            u_rec["volume"] = max(_f(u_rec.get("volume"), 0.0), _f(u_meta.get("daily_volume"), 0.0))
            if abs(_f(u_meta.get("daily_change_pct"), 0.0)) > abs(_f(u_rec.get("move"), 0.0)):
                u_rec["move"] = _f(u_meta.get("daily_change_pct"), 0.0)
            u_tags = u_rec.setdefault("tags", [])
            if isinstance(u_tags, list) and "mode2_leader_mtf50" not in u_tags:
                u_tags.append("mode2_leader_mtf50")

        pins = {p.strip().upper() for p in self.pin_symbols if p.strip()}
        flagship_movers = {
            f_sym
            for f_sym in FLAGSHIP_LIQUID_SYMBOLS
            if abs(_f((admitted_snapshots.get(f_sym) or {}).get("daily_change_pct"), 0.0)) >= 3.0
            and _f(
                (admitted_snapshots.get(f_sym) or {}).get(
                    "last_session_dollar_vol" if before_open else "dollar_vol"
                ),
                0.0,
            )
            >= self.min_dollar_vol
        }
        landscape_rockets = {
            str(r["symbol"]).strip().upper()
            for r in early_stage_top
            if bool(r.get("early_momentum_rocket")) and r.get("symbol")
        }
        priority_enrichment = sorted(
            pins
            | flagship_movers
            | landscape_rockets
            | set(mode2_mtf50_union)
            | (set(overnight_seeds) if sess == "OVERNIGHT" else set())
        )
        cands = self._bound_enrichment_candidates(raw_cands, priority_enrichment)
        if observer and sess != "CLOSED" and not sweep_snap_meta and not unknown:
            observer.status["sweep"] = "unavailable"
            raise RuntimeError(f"Required whole-market snapshots unavailable ({feed.name})")
        self._request_last_closes({*cands, *pins, *EQUITY_BENCHMARKS, VIX_PROXY_SYMBOL}, sip_closes)
        bars_map, trf_stats = required(
            "sip",
            lambda: self._enrich_sip(
                sorted(set(cands) | pins) if self.environment != "LIVE" else sorted(cands),
                now,
                feed,
                fetch_trades=(sess != "CLOSED"),
                priority_symbols=sorted(pins),
            ),
        )
        if observer and sess != "CLOSED" and not any(bars_map.values()):
            # The request ends at the previous minute. At the overnight open or
            # SIP handoff it cannot yet include a closed minute of the new feed.
            # The selector keeps 21:00 on BOATS before the cutover.
            local = now.astimezone(_NY_TZ)
            if (
                self.data_client is not None
                and (cands or (self.environment != "LIVE" and pins))
                and sess == "OVERNIGHT"
                and local.minute == 0
                and (local.hour, feed) in ((20, DataFeed.BOATS), (21, DataFeed.SIP))
            ):
                observer.status["sip"] = FEED_BOUNDARY_FIRST_MINUTE_NO_BARS
                return {
                    "status": "UNAVAILABLE",
                    "reason": FEED_BOUNDARY_FIRST_MINUTE_NO_BARS,
                    "session": sess,
                    "feed": feed.name,
                    "ranked_count": None,
                }
            observer.status["sip"] = "unavailable"
            raise RuntimeError(f"Required {feed.name} bars unavailable")
        hours = self._start_session_volume(sorted(cands), now) if before_open else {}
        last_open = now.replace(second=0, microsecond=0) - timedelta(minutes=1)
        if before_open:
            for symbol, bars in bars_map.items():
                bars_map[symbol] = [
                    b
                    for b in bars
                    if (stamp := _parse_utc_iso_opt(_ga(b, "timestamp"))) is not None
                    and _session_day(stamp) == base.day
                    and stamp <= last_open
                ]
        # Item 785: upgrade the daily-VWAP proxy to a true causal swing-extreme AVWAP wherever
        # attested CLOSED 1m bars exist; otherwise keep the honest dvwap fallback (False).
        _apply_closed_bar_true_avwap_upgrades(
            admitted_snapshots, bars_map, (full_market_top, early_stage_top)
        )

        prev_closes: dict[str, float] = {
            sym: float(m["prev_close"])
            for sym, m in sweep_snap_meta.items()
            if _f(m.get("prev_close"), 0.0) > 0.0
        }
        missing_prev = sorted((set(cands) | set(EQUITY_BENCHMARKS)) - set(prev_closes))
        if missing_prev:
            prev_closes.update(
                required(
                    "previous_closes", lambda: self._fetch_prev_closes(missing_prev, feed, base)
                )
            )

        for symbol, evidence in unknown.items():
            if bars := bars_map.get(symbol):
                bar_row = _unknown_move(symbol, evidence["reason"], now, feed, bars=bars)
                if bar_row["minute_bar"]:
                    evidence["minute_bar"] = bar_row["minute_bar"]
                    if evidence["last_price"] is None:
                        known = {k: evidence[k] for k in ("prior_close_date", "prior_close_feed")}
                        evidence.update(bar_row | known)

        def _causal_bm_bars(bm_sym: str) -> list[Any]:
            raw = bars_map.get(bm_sym) or ()
            return [b for b in raw if _ga(b, "timestamp") is None or b.timestamp <= last_open]

        def _bench_intraday_mv(bm_sym: str) -> float:
            b_list = _causal_bm_bars(bm_sym)
            if len(b_list) >= 2 and _f(_ga(b_list[0], "open"), 0.0) > 0.0:
                return round(
                    ((_f(_ga(b_list[-1], "close")) / _f(_ga(b_list[0], "open"))) - 1.0) * 100.0,
                    3,
                )
            return 0.0

        def _bench_daily_mv(bm_sym: str) -> float | None:
            pc = prev_closes.get(bm_sym)
            b_list = _causal_bm_bars(bm_sym)
            if pc is not None and pc > 0.0 and b_list:
                last_c = _f(_ga(b_list[-1], "close"), 0.0)
                if last_c > 0.0:
                    return round(((last_c / pc) - 1.0) * 100.0, 3)
            return None

        spy_intraday_mv = _bench_intraday_mv("SPY")
        qqq_intraday_mv = _bench_intraday_mv("QQQ")
        soxx_intraday_mv = _bench_intraday_mv("SOXX")
        rsp_intraday_mv = _bench_intraday_mv("RSP")

        spy_daily_mv = _bench_daily_mv("SPY")
        qqq_daily_mv = _bench_daily_mv("QQQ")
        soxx_daily_mv = _bench_daily_mv("SOXX")
        rsp_daily_mv = _bench_daily_mv("RSP")

        spy_mv = spy_daily_mv if spy_daily_mv is not None else spy_intraday_mv
        qqq_mv = qqq_daily_mv if qqq_daily_mv is not None else qqq_intraday_mv
        soxx_mv = soxx_daily_mv if soxx_daily_mv is not None else soxx_intraday_mv
        rsp_mv = rsp_daily_mv if rsp_daily_mv is not None else rsp_intraday_mv

        last_open = now.replace(second=0, microsecond=0) - timedelta(minutes=1)
        regime_tol = (
            timedelta(minutes=1)
            if sess == "RTH"
            else (timedelta(minutes=10) if sess == "OVERNIGHT" else timedelta(minutes=3))
        )
        fresh: list[str] = []
        regime_ready: list[str] = []
        for sym in EQUITY_BENCHMARKS:
            causal_bm = [
                b
                for b in (bars_map.get(sym) or ())
                if _ga(b, "timestamp") is not None and b.timestamp <= last_open
            ]
            if not causal_bm:
                continue
            latest_ts = causal_bm[-1].timestamp
            if latest_ts == last_open:
                fresh.append(sym)
            if timedelta(0) <= last_open - latest_ts <= regime_tol:
                regime_ready.append(sym)

        macro_regime = 0
        regime_basis = "insufficient_benchmarks"
        if sess != "CLOSED" and all(bm in regime_ready for bm in CORE_REGIME_BENCHMARKS):
            from tier0_sota.discovery import WARMUP_BARS, compute_causal_market_regime

            regime_bars_map: dict[str, list[Any]] = {
                sym: list(bars_map.get(sym) or ()) for sym in regime_ready
            }
            if (
                min(
                    (
                        len(
                            [
                                b
                                for b in regime_bars_map[bm]
                                if _ga(b, "timestamp") is not None and b.timestamp <= last_open
                            ]
                        )
                        for bm in CORE_REGIME_BENCHMARKS
                    ),
                    default=0,
                )
                <= WARMUP_BARS
            ):
                warmup = required(
                    "regime_warmup",
                    lambda: self._fetch_regime_warmup_bars(regime_ready, last_open, feed),
                )
                for sym in regime_ready:
                    merged_by_ts: dict[datetime, Any] = {
                        b.timestamp: b
                        for b in (warmup.get(sym) or ())
                        if _ga(b, "timestamp") is not None and b.timestamp <= last_open
                    }
                    orig_causal = [
                        b
                        for b in regime_bars_map[sym]
                        if _ga(b, "timestamp") is not None and b.timestamp <= last_open
                    ]
                    for b in orig_causal:
                        merged_by_ts[b.timestamp] = b
                    if len(merged_by_ts) > len(orig_causal):
                        regime_bars_map[sym] = [merged_by_ts[ts] for ts in sorted(merged_by_ts)]

            history = pl.DataFrame(
                [
                    {
                        "symbol": sym,
                        "t_ns": int(b.timestamp.timestamp() * 1e9),
                        "h": b.high,
                        "l": b.low,
                        "c": b.close,
                        "v": b.volume,
                    }
                    for sym in regime_ready
                    for b in regime_bars_map[sym]
                    if _ga(b, "timestamp") is not None and b.timestamp <= last_open
                ]
            )
            target_ns = int((last_open + timedelta(minutes=1)).timestamp() * 1e9)
            reg_map = compute_causal_market_regime(history)
            if target_ns in reg_map:
                macro_regime = reg_map[target_ns]
            else:
                min_ns = int((last_open - regime_tol + timedelta(minutes=1)).timestamp() * 1e9)
                causal_keys = [ts for ts in reg_map if min_ns <= ts <= target_ns]
                macro_regime = reg_map[max(causal_keys)] if causal_keys else 0
            regime_basis = (
                "all_4_benchmarks"
                if len(fresh) == len(EQUITY_BENCHMARKS)
                else "core_3_spy_qqq_soxx"
            )

        vix_proxy_daily_pct = required(
            "vix", lambda: self._resolve_vix_proxy_daily_pct(sweep_snap_meta, feed, sess, base)
        )
        raw_intraday_regime = macro_regime
        macro_regime, regime_substate, regime_reason = _reconcile_causal_macro_regime(
            raw_intraday_regime=raw_intraday_regime,
            sess=sess,
            regime_ready=regime_ready,
            regime_basis=regime_basis,
            spy_mv=spy_mv,
            qqq_mv=qqq_mv,
            soxx_mv=soxx_mv,
            spy_daily_mv=spy_daily_mv,
            qqq_daily_mv=qqq_daily_mv,
            soxx_daily_mv=soxx_daily_mv,
            rsp_daily_mv=rsp_daily_mv,
            spy_intraday_mv=spy_intraday_mv,
            qqq_intraday_mv=qqq_intraday_mv,
            soxx_intraday_mv=soxx_intraday_mv,
            vix_proxy_daily_pct=vix_proxy_daily_pct,
        )
        regime_unknown_reason = _crash_unconfirmed_reason(
            raw_intraday_regime, spy_daily_mv, qqq_daily_mv, soxx_daily_mv
        )
        market_indicator_mtf_sync = compute_market_indicator_mtf_sync(
            bars_map,
            cutoff_utc=last_open,
            daily_pcts={
                "SPY": spy_daily_mv,
                "QQQ": qqq_daily_mv,
                "SOXX": soxx_daily_mv,
                "RSP": rsp_daily_mv,
            },
            prev_closes=prev_closes,
            vix_proxy_daily_pct=vix_proxy_daily_pct,
        )
        hist_edge_by_sym, hist_provenance = load_historical_edge_bridge(
            parquet_path=self.persymbol_summary_parquet_path,
            calibration_manifest_path=self.calibration_manifest_path,
        )
        playback_dir = (
            self.calibration_manifest_path.parent
            if self.calibration_manifest_path is not None
            else (
                self.multi_interval_manifest_path.parent
                if self.multi_interval_manifest_path is not None
                else None
            )
        )
        playback_by_sym = _load_persymbol_mtf_playback_lookup(playback_dir, as_of_utc=now)

        now_ny = now.astimezone(_NY_TZ)
        cur_et_day = now_ny.date()
        eff_ssr_state_path = self.ssr_state_path
        if eff_ssr_state_path is None:
            if output_path is not None:
                eff_ssr_state_path = output_path.parent / DEFAULT_SSR_STATE_FILENAME
            elif self.grand_market_ranking_path is not None:
                eff_ssr_state_path = (
                    self.grand_market_ranking_path.parent / DEFAULT_SSR_STATE_FILENAME
                )
        active_ssr_until: dict[str, date] = {
            k: v for k, v in self._ssr_active_until_date.items() if cur_et_day <= v
        }
        ssr_state_corrupt = False
        try:
            persisted_ssr = load_persisted_ssr_active_map(
                eff_ssr_state_path, as_of_date=cur_et_day, official=self._official_ssr
            )
        except SsrStateCorruptError:
            LOG.error(
                "Corrupt SSR state %s prevents clearance. Unconfirmed symbols are unknown.",
                eff_ssr_state_path,
            )
            ssr_state_corrupt = True
            persisted_ssr = {}
        for sym_k, until_d in persisted_ssr.items():
            prev_u = active_ssr_until.get(sym_k)
            if prev_u is None or until_d > prev_u:
                active_ssr_until[sym_k] = until_d
        for symbol, until in self._official_ssr.copy().items():
            if until >= cur_et_day:
                active_ssr_until[symbol] = max(until, active_ssr_until.get(symbol, until))
        elapsed_rth_mins = (now_ny.hour * 60 + now_ny.minute + now_ny.second / 60.0) - 570.0
        completed_hours = [f.result() if f is not None and f.done() else {} for f in hours.values()]
        feeds = [source.value for source in hours]
        tail = now.replace(minute=0, second=0, microsecond=0)
        if feed.value not in feeds and (not feeds or now.minute):
            feeds.append(feed.value)
        if before_open:
            # No same-clock history is available. Do not use daily volume for
            # pace or substitute a partial total when a feed is unavailable.
            for symbol in cands:
                tail_bars = [b for b in bars_map.get(symbol, []) if b.timestamp >= tail]
                current = [_f(_ga(b, "volume"), -1) for b in tail_bars]
                total = sum(part.get(symbol, 0.0) for part in completed_hours) + sum(current)
                known = (
                    all(symbol in part for part in completed_hours)
                    and (now.minute == 0 or bool(current))
                    and len({b.timestamp for b in tail_bars}) == len(current)
                    and all(v >= 0 for v in current)
                    and math.isfinite(total)
                    and total > 0
                )
                meta_row = admitted_snapshots.get(symbol)
                if meta_row is not None:
                    meta_row.update(
                        session_volume=total if known else None,
                        volume_feeds=feeds,
                        volume_source="session_bars" if known else "unknown",
                        daily_volume=total if known else None,
                        dollar_vol=round(total * meta_row["last_price"], 2) if known else None,
                    )
                cands[symbol]["volume"] = total if known else 0.0
            arrived_adv20 = dict(base.adv20)
            for symbol in base.adv20_asked.keys() & sweep_snap_meta.keys():
                adv20 = arrived_adv20.get(symbol)
                sweep_snap_meta[symbol].update(
                    adv_20=round(adv20, 0) if adv20 else None,
                    adv_20_status="NOT_ARRIVED"
                    if adv20 is None
                    else ("ARRIVED" if adv20 else "NO_VOLUME"),
                )
            for row in (*full_market_top, *early_stage_top, *full_qualifying_capture):
                snap_row = admitted_snapshots.get(row["symbol"], {})
                for key in (
                    "session_volume",
                    "volume_source",
                    "volume_feeds",
                    "daily_volume",
                    "dollar_vol",
                    "adv_20",
                    "adv_20_status",
                ):
                    if key in snap_row:
                        row[key] = snap_row[key]
            if base.sip is not None:
                sweep_summary["adv20_covered_count"] = sum(
                    counted and bool(arrived_adv20.get(symbol))
                    for symbol, counted in base.adv20_asked.items()
                )
        signed = sweep_summary.get("pure_signed_pct_movers", {})
        for group in ("top_gainers", "top_losers"):
            for row in signed.get(group, []):
                facts = sweep_snap_meta.get(row["symbol"], {})
                row.update({k: facts[k] for k in _SESSION_FIELDS if k in facts})
        scored: list[dict[str, Any]] = []
        natr_by_symbol: dict[str, dict[str, Any]] = {}
        # An unknown regime keeps the crash labels, and a second pass writes the neutral ones.
        neutral_rows: list[dict[str, Any]] = []
        passes = itertools.chain(
            ((macro_regime, *cand) for cand in cands.items()),
            ((0, row["symbol"], cands[row["symbol"]]) for row in scored if regime_unknown_reason),
        )
        for label_regime, sym, meta in passes:
            window = sb = bars_map.get(sym) or []
            observed = _ga(sb[-1], "timestamp") if sb else None
            bar_close = observed + timedelta(minutes=1) if observed is not None else None
            sm = admitted_snapshots.get(sym) or {}
            px = _f(_ga(sb[-1], "close")) if sb else _f(meta["price"])
            if px <= 0 and _f(sm.get("last_price")) > 0:
                px = _f(sm["last_price"])
                sb = []
                bar_close = None
            prior_close = prev_closes.get(sym)
            if sym in unknown or prior_close is None or not math.isfinite(px) or px <= 0:
                if sym not in unknown:
                    reason = "NO_VALID_PRIOR_SESSION_CLOSE" if not prior_close else "NO_PRICE"
                    unknown[sym] = _unknown_move(sym, reason, now, feed, bars=sb)
                    if prior_close:
                        unknown[sym].update(base.evidence)
                continue
            if (
                px < self.min_price
                and sym not in pins
                and not (px >= 2.0 and bool(sm.get("early_momentum_rocket")))
            ):
                continue
            bmv = (
                ((float(sb[-1].close) / float(sb[0].open)) - 1.0) * 100.0
                if len(sb) >= 2 and float(sb[0].open) > 0
                else 0.0
            )
            daily_mv = ((px / prior_close) - 1.0) * 100.0
            is_split_adj = base.factor(sym) != 1.0
            mv = (
                meta["move"]
                if not before_open
                and (not sm or sm.get("daily_volume") is not None)
                and not is_split_adj
                and feed == DataFeed.SIP
                and abs(meta["move"]) > 0.0
                else daily_mv
            )
            minute_volume = sum(_f(_ga(b, "volume")) for b in sb)
            vol = (
                (float(meta["volume"]) or minute_volume)
                if before_open
                else max(float(meta["volume"]), minute_volume)
            )
            dollar_vol = px * vol
            snap_rvol = _f(sm.get("tod_rvol"), 0.0)
            same_sess_rvol = _compute_same_session_rvol(sb, sess, early_fallback_rvol=self.min_rvol)
            if sess == "RTH" and snap_rvol > 0.0 and 0.0 <= elapsed_rth_mins < 60.0:
                rvol = snap_rvol
            else:
                rvol = max(same_sess_rvol, snap_rvol)
            bar_sess_match = (
                bar_close is not None
                and eng.classify_us_equity_session_et(
                    int(bar_close.timestamp() * 1e9) - 60_000_000_000
                )
                == sess
            )
            annual_borrow_rate = INVERSE_ETF_ANNUAL_EXPENSE_RATES.get(sym, 0.0)
            is_ext = (
                sess != "CLOSED"
                and bar_close is not None
                and bar_sess_match
                and timedelta(0) <= now - bar_close <= timedelta(minutes=2)
                and abs(mv) >= self.min_move_pct
                and rvol >= self.min_rvol
                and (dollar_vol >= self.min_dollar_vol or sym in pins)
            )
            atr = AverageTrueRange(14)
            for bar in sb:
                atr.update_raw(float(bar.high), float(bar.low), float(bar.close))
            atr_val = float(atr.value) if atr.initialized and atr.value > 0.0 else None
            included: list[Any] | None = None
            if atr_val is None and len(sb) >= 2:
                included = []
                atr_val = _nautilus_short_history_atr(sb, included=included)
            natr_by_symbol[sym] = _natr_observation(
                window, atr_val, dropped=bool(window and not sb), fallback=included
            )
            natr = Decimal(str(atr_val / px)) if atr_val is not None and px > 0 else None
            trf_rec = trf_stats.get(sym)
            trf_val = float(trf_rec["darkpool_trf_ratio"]) if trf_rec is not None else None
            trf_round_lot_ratio = (
                float(trf_rec["trf_round_lot_ratio"]) if trf_rec is not None else None
            )
            trf_block_ratio = float(trf_rec["trf_block_ratio"]) if trf_rec is not None else None
            trf_block_count = int(trf_rec["trf_block_count"]) if trf_rec is not None else 0
            trf_block_notional_usd = (
                round(float(trf_rec["trf_block_notional_usd"]), 2) if trf_rec is not None else 0.0
            )
            lit_iso_sweep_ratio = (
                float(trf_rec["lit_iso_sweep_ratio"]) if trf_rec is not None else None
            )
            lit_iso_sweep_count = int(trf_rec["lit_iso_sweep_count"]) if trf_rec is not None else 0
            trf_vol = round(float(trf_rec["trf_volume"]), 2) if trf_rec is not None else None
            trf_tot_vol = round(float(trf_rec["total_volume"]), 2) if trf_rec is not None else None
            trf_source = str(trf_rec["darkpool_trf_source"]) if trf_rec is not None else None
            trf_as_of = str(trf_rec["darkpool_trf_as_of_utc"]) if trf_rec is not None else None
            vol_buildup_ratio, vol_ramp_bars = _compute_volume_buildup(sb, sess)
            unusual_volume_buildup = bool(
                rvol >= 2.0
                or vol_buildup_ratio >= 1.8
                or (trf_val or 0.0) >= 0.40
                or (lit_iso_sweep_ratio or 0.0) >= 0.25
            )
            hidden_volume_ratio = _compute_hidden_volume_ratio(rvol, sb, atr_val)
            peak_confirmed = _detect_causal_peak_confirmed(sb, sess, natr, rvol)
            oversold_climax_confirmed, lower_wick_ratio = (
                _detect_causal_oversold_climax_confirmed(sb, sess, natr, rvol)
                if not peak_confirmed
                else (False, 0.0)
            )
            sess_sb = [b for b in sb if _bar_session(b) == sess] or list(sb)
            tech = disc.compute_causal_technical_alignment(
                [_f(_ga(b, "close"), px) for b in sess_sb],
                [_f(_ga(b, "high"), px) for b in sess_sb],
                [_f(_ga(b, "low"), px) for b in sess_sb],
                [_f(_ga(b, "volume"), 0.0) for b in sess_sb],
                prior_close=prior_close,
                rvol=rvol,
                vol_buildup_ratio=vol_buildup_ratio,
                trf_block_ratio=trf_block_ratio,
                darkpool_trf_ratio=trf_val,
                session=sess,
                move_pct=mv,
            )
            technical_alignment_score = float(tech["technical_alignment_score"])
            premarket_ignition = bool(tech["premarket_ignition"])
            bar_recent = (
                bar_close is not None
                and bar_sess_match
                and timedelta(0)
                <= now - bar_close
                <= timedelta(minutes=5 if sess == "OVERNIGHT" else 2)
            )
            is_uv_darkpool = (
                sess != "CLOSED"
                and bar_recent
                and abs(mv) >= 1.5
                and dollar_vol >= self.min_dollar_vol
                and (
                    unusual_volume_buildup
                    or (trf_val is not None and trf_val >= 0.35)
                    or (trf_block_ratio is not None and trf_block_ratio >= 0.15)
                    or hidden_volume_ratio >= 1.5
                )
            )
            is_sudden_vol_surge = (
                sess != "CLOSED"
                and bar_recent
                and abs(mv) >= 1.25
                and dollar_vol >= self.min_dollar_vol
                and (
                    vol_buildup_ratio >= 2.0
                    or rvol >= 2.5
                    or (lit_iso_sweep_ratio is not None and lit_iso_sweep_ratio >= 0.25)
                )
            )
            sudden_volume_surge = bool(tech["sudden_volume_surge"] or is_sudden_vol_surge)
            early_ignition_detected = bool(
                tech["early_ignition_detected"]
                or (premarket_ignition and bar_recent)
                or (is_sudden_vol_surge and technical_alignment_score >= 55.0)
            )
            is_pm_ignition = (
                sess == "PRE_MARKET"
                and bar_recent
                and premarket_ignition
                and dollar_vol >= self.min_dollar_vol
            )
            is_tech_breakout_leader = bar_recent and _detect_technical_breakout_leader(
                symbol=sym,
                bars=sb,
                sess=sess,
                mv=mv,
                rvol=rvol,
                vol_buildup_ratio=vol_buildup_ratio,
                atr_val=atr_val,
                dollar_vol=dollar_vol,
                min_dollar_vol=self.min_dollar_vol,
            )
            is_overnight_active = (
                sess == "OVERNIGHT"
                and bar_recent
                and abs(mv) >= 1.5
                and rvol >= 1.25
                and dollar_vol >= 1_000_000.0
            )
            is_liquid_big_mover = (
                sess != "CLOSED"
                and bar_recent
                and abs(mv) >= 5.0
                and dollar_vol >= self.min_dollar_vol
            )
            if not (
                is_ext
                or sym in pins
                or is_uv_darkpool
                or is_sudden_vol_surge
                or is_pm_ignition
                or is_tech_breakout_leader
                or is_overnight_active
                or is_liquid_big_mover
            ):
                continue  # reject flat/sleepy mega-caps (e.g. flat AAPL, flat META)

            avwap_reclaim = bool(tech.get("avwap_reclaim_pullback") or tech.get("vwap_reclaim"))
            breakout_20d = bool(tech["breakout_20d"])
            is_large_cap_liquid = (
                px >= 10.0
                and dollar_vol >= 10_000_000.0
                and (sm.get("spread_bps") is None or float(sm["spread_bps"]) <= 35.0)
            )
            is_flagship_liquid = sym in FLAGSHIP_LIQUID_SYMBOLS
            flagship_top_k_eligible = bool(
                is_flagship_liquid and abs(mv) >= 3.0 and dollar_vol >= self.min_dollar_vol
            )
            liquidity_tier = (
                "FLAGSHIP_LIQUID"
                if flagship_top_k_eligible
                else (
                    "LARGE_CAP_LIQUID"
                    if is_large_cap_liquid
                    else (
                        "INSTITUTIONAL_GE10" if px >= self.min_price else "SMALLCAP_EARLY_1_TO_10"
                    )
                )
            )
            watch_tier = (
                "EXTREME_READY"
                if is_ext
                else "PREMARKET_IGNITION"
                if is_pm_ignition
                else "UV_DARKPOOL_BUILDUP"
                if is_uv_darkpool
                else "TECHNICAL_BREAKOUT_LEADER"
                if is_tech_breakout_leader
                else "OVERNIGHT_ACTIVE"
                if is_overnight_active
                else "PINNED_STANDBY"
            )
            if peak_confirmed:
                potential_category = "PARABOLIC_PEAK_REVERSAL"
                side: rk.Side = "SHORT"
            elif oversold_climax_confirmed:
                potential_category = "OVERSOLD_CLIMAX_REVERSAL"
                side = "LONG"
            elif premarket_ignition:
                potential_category = "PREMARKET_EARLY_IGNITION"
                side = "SHORT" if mv <= -self.min_move_pct else "LONG"
            elif is_ext:
                potential_category = (
                    "CRASH_INVERSE_HEDGE"
                    if (
                        label_regime == -1
                        or (sym in INVERSE_ETF_ANNUAL_EXPENSE_RATES and mv >= 1.5)
                    )
                    else "EP_MOMENTUM_BURST"
                )
                side = "SHORT" if mv <= -self.min_move_pct else "LONG"
            elif sym in INVERSE_ETF_ANNUAL_EXPENSE_RATES:
                potential_category = (
                    "CRASH_INVERSE_HEDGE"
                    if (label_regime == -1 or mv >= 1.5)
                    else "CRASH_HEDGE_INVERSE"
                )
                side = "SHORT" if mv <= -self.min_move_pct else "LONG"
            elif is_tech_breakout_leader:
                potential_category = "TECHNICAL_BREAKOUT_LEADER"
                side = "SHORT" if mv <= -self.min_move_pct else "LONG"
            elif (
                vol_buildup_ratio >= 2.0
                or rvol >= 2.5
                or (lit_iso_sweep_ratio is not None and lit_iso_sweep_ratio >= 0.25)
            ):
                potential_category = "SUDDEN_VOLUME_SURGE"
                side = "SHORT" if mv <= -self.min_move_pct else "LONG"
            elif bool(tech.get("avwap_reclaim_pullback")) or (
                avwap_reclaim and abs(mv) >= 1.5 and rvol >= 1.5
            ):
                potential_category = "AVWAP_RECLAIM_PULLBACK"
                side = "SHORT" if mv <= -1.5 else "LONG"
            elif breakout_20d:
                potential_category = "VCP_STAGE2_BREAKOUT"
                side = "SHORT" if mv <= -self.min_move_pct else "LONG"
            elif (
                (trf_val is not None and trf_val >= 0.35)
                or (trf_block_ratio is not None and trf_block_ratio >= 0.15)
                or hidden_volume_ratio >= 1.5
            ):
                potential_category = "DARKPOOL_ACCUMULATION"
                side = "SHORT" if mv <= -self.min_move_pct else "LONG"
            elif sym in pins and abs(mv) < 1.5:
                potential_category = "PINNED_STANDBY"
                side = "SHORT" if mv <= -self.min_move_pct else "LONG"
            else:
                potential_category = "EXTREME_MOVER_WATCH"
                side = "SHORT" if mv <= -self.min_move_pct else "LONG"

            if (
                not peak_confirmed
                and not oversold_climax_confirmed
                and mv <= -1.5
                and (is_sudden_vol_surge or is_overnight_active or is_tech_breakout_leader)
                and sym not in INVERSE_ETF_ANNUAL_EXPENSE_RATES
            ):
                side = "SHORT"
            sched, sp_map = eng.select_pooled_trailing_schedule(natr or Decimal(0))
            prof = eng.get_session_protection_profile(sess, sp_map)
            stop_px = (
                None
                if sess == "CLOSED" or px <= 0
                else float(
                    rk.compute_capped_stop_price(
                        Decimal(f"{px:.4f}"), side, max_loss_pct=prof.initial_max_loss_pct
                    )
                )
            )
            ref_preset_px = px if px > 0.0 else _f(prior_close, 0.0)
            setup_signal = (
                "PARABOLIC_PEAK_REVERSAL"
                if peak_confirmed
                else "OVERSOLD_CLIMAX_REVERSAL"
                if oversold_climax_confirmed
                else "AVWAP_RECLAIM_PULLBACK"
                if bool(tech.get("avwap_reclaim_pullback"))
                else "VCP_STAGE2_BREAKOUT"
                if breakout_20d
                else "EARLY_EP_MOMENTUM_BURST"
                if potential_category == "EP_MOMENTUM_BURST"
                else potential_category
            )
            row_spread_bps = sm.get("spread_bps")
            min_trail_pct = (
                float(
                    compute_symbol_min_trailing_pct(
                        price=Decimal(f"{ref_preset_px:.4f}"),
                        natr_pct=natr if natr is not None else Decimal("0.015"),
                        session=sess,
                        spread_bps=row_spread_bps,
                        calibrated_min_trailing_pct=symbol_min_trails.get(sym),
                        symbol=sym,
                        side=side,
                        archetype=potential_category,
                    )
                )
                if ref_preset_px > 0.0
                else float(prof.min_trail_pct)
            )
            calibrated_category = _classify_calibrated_category(
                symbol=sym,
                session=sess,
                is_ext=is_ext,
                is_tech_breakout_leader=is_tech_breakout_leader,
                vol_buildup_ratio=vol_buildup_ratio,
                rvol_normalized=rvol,
                lit_iso_sweep_ratio=lit_iso_sweep_ratio,
                trf_val=trf_val,
                trf_block_ratio=trf_block_ratio,
                hidden_volume_ratio=hidden_volume_ratio,
                uoa_active=False,
                peak_confirmed=peak_confirmed,
                macro_regime=label_regime,
            )
            technicals = _compute_symbol_technicals(
                sb,
                sess,
                px,
                atr_val,
                natr,
                avwap=_f(tech.get("avwap"), 0.0) or None,
                avwap_dist_pct=tech.get("avwap_dist_pct"),
                lower_wick_ratio=lower_wick_ratio,
            )
            trigger_points = _compute_causal_trigger_points(
                px=px,
                side=side,
                technicals=technicals,
                potential_category=potential_category,
                min_trail_pct=min_trail_pct,
            )
            early_detection = {
                "first_detected_utc": now.isoformat(),
                "bar_close_utc": bar_close.isoformat() if bar_close else None,
                "session": sess,
                "rvol_normalized": round(rvol, 2),
                "vol_buildup_ratio": round(vol_buildup_ratio, 2),
                "vol_ramp_bars": vol_ramp_bars,
                "hidden_volume_ratio": hidden_volume_ratio,
                "peak_confirmed": peak_confirmed,
                "oversold_climax_confirmed": oversold_climax_confirmed,
                "avwap_reclaim": avwap_reclaim,
                "reversal_confirmed": bool(peak_confirmed or oversold_climax_confirmed),
                "avwap_price": trigger_points["avwap_price"],
                "entry_trigger_price": trigger_points["entry_trigger_price"],
                "avwap_trigger_price": trigger_points["avwap_trigger_price"],
                "reversal_trigger_price": trigger_points["reversal_trigger_price"],
                "calibration_source": weight_meta["source"],
                "calibration_wall_date": weight_meta["wall_date"],
            }
            session_order_presets = (
                build_symbol_24x5_session_presets(
                    symbol=sym,
                    side=side,
                    ref_price=Decimal(f"{ref_preset_px:.4f}"),
                    natr_pct=natr if natr is not None else Decimal("0.015"),
                    spread_bps=row_spread_bps,
                    calibrated_min_trailing_pct=symbol_min_trails.get(sym),
                    archetype=potential_category,
                    be_plus_fee_bps_by_session=session_be_bps_map,
                )
                if ref_preset_px > 0.0
                else {}
            )
            archetype = _infer_setup_archetype(
                mv=mv,
                rvol=rvol,
                macro_regime=label_regime,
                trf_val=trf_val,
                unusual_volume_buildup=unusual_volume_buildup,
                hidden_volume_ratio=hidden_volume_ratio,
                peak_confirmed=peak_confirmed,
                oversold_climax_confirmed=oversold_climax_confirmed,
                avwap_reclaim=avwap_reclaim,
                breakout_20d=breakout_20d,
            )
            setup_bonus = (
                8.0
                if (peak_confirmed or oversold_climax_confirmed)
                else (5.0 if avwap_reclaim else 0.0)
            ) + (4.0 if is_large_cap_liquid else 0.0)
            if tuning_cfg["loaded"]:
                sc = (
                    disc.score_early_mover_candidate(
                        move_pct=mv,
                        rvol=rvol,
                        vol_buildup_ratio=vol_buildup_ratio,
                        darkpool_trf_ratio=trf_val,
                        trf_block_ratio=trf_block_ratio,
                        hidden_volume_ratio=hidden_volume_ratio,
                        technical_alignment_score=technical_alignment_score,
                        premarket_ignition=premarket_ignition,
                        is_extreme_eligible=is_ext,
                        is_pinned=sym in pins,
                        weights=tuned_weights,
                    )
                    + (lit_iso_sweep_ratio or 0.0) * weights["lit_iso_weight"]
                    + (weights["breakout_leader_bonus"] if is_tech_breakout_leader else 0.0)
                    + setup_bonus
                )
            else:
                vol_bonus = min(
                    12.0, max(0.0, vol_buildup_ratio - 1.0) * weights["vol_buildup_weight"]
                )
                sc = (
                    abs(mv) * weights["move_weight"]
                    + math.log1p(max(0.0, rvol)) * weights["rvol_weight"]
                    + (trf_val or 0.0) * weights["trf_weight"]
                    + (trf_block_ratio or 0.0) * weights["trf_block_weight"]
                    + (lit_iso_sweep_ratio or 0.0) * weights["lit_iso_weight"]
                    + vol_bonus
                    + min(5.0, max(0.0, hidden_volume_ratio)) * tuned_weights["w_hvr"]
                    + technical_alignment_score * tuned_weights["w_tech_breakout"]
                    + (tuned_weights["w_premarket_ignition"] if premarket_ignition else 0.0)
                    + (weights["breakout_leader_bonus"] if is_tech_breakout_leader else 0.0)
                    + setup_bonus
                    + (25.0 if is_ext else 0.0)
                    + (15.0 if sym in pins else 0.0)
                )
            (scored if label_regime == macro_regime else neutral_rows).append(
                {
                    "symbol": sym,
                    "score": round(sc, 2),
                    "last_price": round(px, 4),
                    "prior_close": prior_close,
                    **base.evidence,
                    "last_session_dollar_vol": sm.get("last_session_dollar_vol"),
                    "session_volume": (meta["volume"] or None)
                    if before_open
                    else sm.get("session_volume"),
                    "volume_source": ("session_bars" if meta["volume"] else "unknown")
                    if before_open
                    else sm.get("volume_source", "unknown"),
                    "volume_feeds": feeds,
                    "best_bid": sm.get("best_bid"),
                    "best_ask": sm.get("best_ask"),
                    "latest_quote_timestamp_utc": sm.get("latest_quote_timestamp_utc"),
                    "annual_borrow_rate": annual_borrow_rate,
                    "session_move_pct": round(mv, 2),
                    "daily_change_pct": round(daily_mv, 2),
                    "intraday_window_pct": round(bmv, 2),
                    "change_pct": round(mv, 2),
                    "rvol_normalized": round(rvol, 2) if not before_open or rvol > 0 else None,
                    "rvol": round(rvol, 2) if not before_open or rvol > 0 else None,
                    "adv_20": sm.get("adv_20"),
                    **({"adv_20_status": sm["adv_20_status"]} if "adv_20_status" in sm else {}),
                    "rvol_baseline_source": "same_session_minutes"
                    if before_open
                    else sm.get("rvol_baseline_source") or "prev_daily_bar",
                    "spread_bps": sm.get("spread_bps"),
                    "split_adjusted": is_split_adj,
                    "split_factor": round(base.factor(sym), 4),
                    "vol_buildup_ratio": round(vol_buildup_ratio, 2),
                    "vol_ramp_bars": vol_ramp_bars,
                    "unusual_volume_buildup": unusual_volume_buildup,
                    "hidden_volume_ratio": hidden_volume_ratio,
                    "peak_confirmed": peak_confirmed,
                    "oversold_climax_confirmed": oversold_climax_confirmed,
                    "avwap_reclaim": avwap_reclaim,
                    "reversal_confirmed": bool(peak_confirmed or oversold_climax_confirmed),
                    "lower_wick_ratio": lower_wick_ratio,
                    "technical_breakout_leader": is_tech_breakout_leader,
                    "is_flagship_liquid": is_flagship_liquid,
                    "flagship_top_k_eligible": flagship_top_k_eligible,
                    "liquidity_tier": liquidity_tier,
                    "setup_archetype": archetype,
                    "setup_signal": setup_signal,
                    "watch_tier": watch_tier,
                    "potential_category": potential_category,
                    "technical_alignment_score": technical_alignment_score,
                    "early_ignition_detected": early_ignition_detected,
                    "premarket_ignition": premarket_ignition,
                    "sudden_volume_surge": sudden_volume_surge,
                    "tuning_run_id": tuning_run_id,
                    "calibrated_category": calibrated_category,
                    "min_trailing_pct": min_trail_pct,
                    "avwap_price": trigger_points["avwap_price"],
                    "avwap_dist_pct": technicals.get("avwap_dist_pct"),
                    "session_vwap": (
                        sm.get("session_vwap")
                        if sm.get("session_vwap") is not None
                        else sm.get("vwap")
                    ),
                    "vwap_anchor_kind": (
                        "ANCHORED_VWAP_1M_BARS"
                        if bool(technicals.get("is_true_anchored_vwap"))
                        else (
                            "SESSION_VWAP_DAILY_BAR"
                            if (technicals.get("vwap") is not None or sm.get("vwap") is not None)
                            else None
                        )
                    ),
                    "is_true_anchored_vwap": bool(technicals.get("is_true_anchored_vwap")),
                    "entry_trigger_price": trigger_points["entry_trigger_price"],
                    "avwap_trigger_price": trigger_points["avwap_trigger_price"],
                    "reversal_trigger_price": trigger_points["reversal_trigger_price"],
                    "technicals": technicals,
                    "early_detection": early_detection,
                    "session_order_presets": session_order_presets,
                    "dollar_vol": round(dollar_vol, 2) if not before_open or vol > 0 else None,
                    "darkpool_trf_ratio": trf_val,
                    "trf_round_lot_ratio": trf_round_lot_ratio,
                    "trf_block_ratio": trf_block_ratio,
                    "trf_block_count": trf_block_count,
                    "darkpool_block_count": trf_block_count,
                    "trf_block_notional_usd": trf_block_notional_usd,
                    "lit_iso_sweep_ratio": lit_iso_sweep_ratio,
                    "lit_iso_sweep_count": lit_iso_sweep_count,
                    "darkpool_trf_volume": trf_vol,
                    "darkpool_total_volume": trf_tot_vol,
                    "darkpool_trf_source": trf_source,
                    "darkpool_trf_as_of_utc": trf_as_of,
                    "side": "SELL" if side == "SHORT" else "BUY",
                    "session": sess,
                    "bar_close_utc": bar_close.isoformat() if bar_close else None,
                    "trailing_schedule": sched,
                    "natr_pct": float(natr) if natr is not None else None,
                    "initial_stop_px": stop_px,
                    "extreme_mover_eligible": is_ext,
                    "pinned": sym in pins,
                    "screen_buckets": list(meta["tags"]),
                }
            )

        crash_rows = {row["symbol"]: row for row in scored}
        for row in neutral_rows:
            crash_row = crash_rows[row["symbol"]]
            crash_row["regime_neutral"] = {k: v for k, v in row.items() if v != crash_row[k]}

        if resolved_cat_factors or resolved_cat_schedule is not None:
            for row in scored:
                cand_sym = str(row["symbol"])
                cf_obj = resolved_cat_factors.get(cand_sym)
                if cf_obj is None and resolved_cat_schedule is not None:
                    synth = synthesize_preplanned_catalyst_factor(
                        symbol=cand_sym,
                        events=resolved_cat_schedule.events,
                        as_of_ns=scan_as_of_ns,
                        prewall_enforced=resolved_cat_schedule.prewall_enforced,
                    )
                    if synth.active_event_ids:
                        cf_obj = synth
                if cf_obj is not None:
                    aligned_sc = float(
                        cf_obj.short_incentive_score
                        if str(row.get("side") or "").upper() in {"SELL", "SHORT"}
                        else cf_obj.long_incentive_score
                    )
                    pre_boost = (
                        round(
                            min(
                                10.0,
                                (aligned_sc / 100.0)
                                * 10.0
                                * max(0.25, 1.0 - 0.5 * float(cf_obj.binary_event_haircut)),
                            ),
                            2,
                        )
                        if (cf_obj.active_event_ids or aligned_sc > 0.0)
                        else 0.0
                    )
                    row["score"] = round(_f(row.get("score"), 0.0) + pre_boost, 2)
                    row["catalyst_pre_topk_boost"] = pre_boost
                    row["catalyst_factor"] = cf_obj.model_dump(mode="json")

        selected = _select_balanced_top_k(scored, top_k)
        selected_syms = [r["symbol"] for r in selected]
        b_map = optional(
            "borrow",
            3.0,
            lambda: lookup_alpaca_paper_borrow(selected_syms, self.trading_client, as_of=now),
            {},
        )
        # Give published entries the first pages if the scan deadline cuts history short.
        ssr_rows = self._ssr_evidence(
            list(dict.fromkeys((*selected_syms, *cands))),
            now,
            prev_closes if base.prior == ssr_windows(now)[1][2] else None,
            active_ssr_until,
            ssr_state_corrupt,
            bars_map,
            admitted_snapshots,
        )
        for symbol, record in unknown.items():
            record.update(
                ssr_rows.get(
                    symbol,
                    {
                        "ssr_symbol": symbol,
                        "ssr_status": "unknown",
                        "ssr_source": "estimate",
                        "ssr_as_of_utc": now.isoformat(),
                    },
                )
            )
        for row in scored:
            row.update(ssr_rows[row["symbol"]])
        selected_with_borrow = [row | b_map.get(row["symbol"], _UNVERIFIED) for row in selected]

        opra_map: dict[str, dict[str, Any]] = {}
        cat_map: dict[str, dict[str, Any]] = {}
        if (
            self.option_client is not None
            or self.news_client is not None
            or (self.corp_actions_client is not None)
        ):

            def fetch_opra() -> dict[str, dict[str, Any]]:
                if observer and self.observer_account:
                    targets = [
                        {k: row[k] for k in ("symbol", "last_price", "has_options") if k in row}
                        for row in selected_with_borrow
                    ]
                    return _observer_enrichment(
                        observer,
                        "opra",
                        self.observer_account,
                        now,
                        candidates=targets,
                        max_symbols=self.opra_max_symbols,
                        time_budget_secs=self.opra_time_budget_secs,
                    )
                return enrich_opra_uoa_gex(
                    selected_with_borrow,
                    option_client=self.option_client,
                    trading_client=self.trading_client,
                    now_utc=now,
                    max_symbols=self.opra_max_symbols,
                    time_budget_secs=self.opra_time_budget_secs,
                )

            def catalysts() -> dict[str, dict[str, Any]]:
                if observer and self.observer_account:
                    return _observer_enrichment(
                        observer,
                        "news_and_corporate_actions",
                        self.observer_account,
                        now,
                        symbols=selected_syms,
                    )
                return enrich_catalyst_and_corp_actions(
                    selected_syms,
                    news_client=self.news_client,
                    corp_actions_client=self.corp_actions_client,
                    now_utc=now,
                )

            if observer:
                opra_map = optional("opra", min(3.0, self.opra_time_budget_secs), fetch_opra, {})
                cat_map = optional("news_and_corporate_actions", 3.0, catalysts, {})
            else:
                with ThreadPoolExecutor(max_workers=2) as pool:
                    opra_fut = pool.submit(fetch_opra)
                    cat_fut = pool.submit(catalysts)
                    opra_map, cat_map = opra_fut.result(), cat_fut.result()

        sec_map: dict[str, dict[str, Any]] = {}
        sec_meta: dict[str, Any] = {
            "enabled": False,
            "pit_safe": True,
            "allow_network": False,
            "source": "disabled",
            "symbols_count": 0,
            "total_accepted_filings": 0,
            "excluded_future_filings": 0,
        }
        if self.enable_sec_pit_catalysts and selected_syms:
            sec_map, sec_meta = optional(
                "sec",
                3.0,
                lambda: (
                    _observer_enrichment(
                        observer,
                        "sec",
                        None,
                        now,
                        symbols=selected_syms,
                        offline_filings=self.sec_offline_filings,
                        parquet_dir=str(self.sec_parquet_dir) if self.sec_parquet_dir else None,
                    )
                    if observer
                    else enrich_sec_pit_catalysts(
                        selected_syms,
                        now_utc=now,
                        offline_filings=self.sec_offline_filings,
                        allow_network=self.sec_allow_network,
                        parquet_dir=self.sec_parquet_dir,
                    )
                ),
                ({}, {**sec_meta, "source": "unavailable"}),
            )

        # One policy read for this scan's entries, taken here rather than at the top of the
        # scan so it is no older than the per-symbol reads it replaces.
        # The observer publishes to funded readers. Keep its row projection strict.
        report_rows = self.paper_feedback_reporting and output_path is None
        scan_policy_snapshot = (
            snapshot_compounding_feedback_policy(eff_manifest_dir)
            if eff_manifest_dir is not None
            else None
        )
        entries: list[dict[str, Any]] = []
        symbol_mtf_decisions: dict[str, dict[str, Any]] = {}
        for i, row in enumerate(selected_with_borrow, 1):
            sym = str(row["symbol"])
            opra = opra_map.get(sym, _EMPTY_OPRA)
            cat = cat_map.get(sym, _EMPTY_CATALYST)
            sec_cat = sec_map.get(
                sym,
                {
                    "sec_catalyst_score": 0.0,
                    "sec_catalyst_summary": dict(_EMPTY_SEC_CATALYST["sec_catalyst_summary"]),
                },
            )
            enriched = row | opra | cat | sec_cat | {"rank": i}
            neutral: dict[str, Any] | None = row.get("regime_neutral")
            mf_boost, mf_summary = _compute_multifeed_conviction_fusion(enriched)
            base_score = round(_f(row["score"], 0.0), 2)
            enriched["base_score"] = base_score
            enriched["multifeed_conviction_boost"] = mf_boost
            enriched["multifeed_signals_summary"] = mf_summary
            enriched["score"] = round(base_score + mf_boost, 2)
            if bool(opra.get("uoa_active")) or int(cat.get("catalyst_news_24h_count") or 0) > 0:
                classify = partial(
                    _classify_calibrated_category,
                    symbol=sym,
                    session=sess,
                    is_ext=bool(enriched["extreme_mover_eligible"]),
                    is_tech_breakout_leader=bool(enriched["technical_breakout_leader"]),
                    vol_buildup_ratio=_f(enriched["vol_buildup_ratio"], 0.0),
                    rvol_normalized=_f(enriched["rvol_normalized"], 0.0),
                    lit_iso_sweep_ratio=enriched["lit_iso_sweep_ratio"],
                    trf_val=enriched["darkpool_trf_ratio"],
                    trf_block_ratio=enriched["trf_block_ratio"],
                    hidden_volume_ratio=_f(enriched["hidden_volume_ratio"], 0.0),
                    uoa_active=bool(opra.get("uoa_active")),
                    peak_confirmed=bool(enriched["peak_confirmed"]),
                    catalyst_news_count=int(cat.get("catalyst_news_24h_count") or 0),
                )
                enriched["calibrated_category"] = classify(macro_regime=macro_regime)
                if neutral is not None:
                    neutral["calibrated_category"] = classify(macro_regime=0)
            if bool(opra.get("uoa_active")) and enriched["potential_category"] in {
                "EXTREME_MOVER_WATCH",
                "PINNED_STANDBY",
            }:
                enriched["potential_category"] = "DARKPOOL_ACCUMULATION"
            elif (
                int(cat.get("catalyst_news_24h_count") or 0) > 0
                and abs(_f(enriched["session_move_pct"], 0.0)) >= 3.0
                and enriched["potential_category"] in {"EXTREME_MOVER_WATCH", "PINNED_STANDBY"}
            ):
                enriched["potential_category"] = "PEAD_DRIFT"
            daily_disp = _f(enriched.get("daily_change_pct", enriched["session_move_pct"]), 0.0)
            intra_disp = _f(enriched.get("intraday_window_pct", 0.0), 0.0)
            reason_parts = [
                f"{daily_disp:+.2f}% daily (intraday {intra_disp:+.2f}%)",
                f"RVOL {_f(enriched['rvol'], 0.0):.2f}x",
                f"VolBuildup {_f(enriched['vol_buildup_ratio'], 0.0):.2f}x",
                f"TA {_f(enriched['technical_alignment_score'], 0.0):.0f}",
                str(enriched.get("potential_category") or enriched.get("calibrated_category")),
            ]
            if enriched.get("avwap_dist_pct") is not None:
                reason_parts.append(f"AVWAP {_f(enriched['avwap_dist_pct'], 0.0):+.2f}%")
            if enriched.get("darkpool_trf_ratio") is not None:
                reason_parts.append(f"TRF {_f(enriched['darkpool_trf_ratio'], 0.0) * 100.0:.0f}%")
            if bool(opra.get("uoa_active")):
                reason_parts.append("OPRA UOA")
            if int(cat.get("catalyst_news_24h_count") or 0) > 0:
                reason_parts.append(f"News({int(cat['catalyst_news_24h_count'])})")
            if _f(sec_cat.get("sec_catalyst_score"), 0.0) > 0.0:
                reason_parts.append(f"SEC({_f(sec_cat['sec_catalyst_score'], 0.0):.1f})")
            cat_pit_sum = mf_summary.get("scheduled_catalyst_pit")
            if isinstance(cat_pit_sum, Mapping) and cat_pit_sum.get("active"):
                cat_pts = _f(cat_pit_sum.get("score_component"), 0.0)
                reason_parts.append(f"Catalyst(+{cat_pts:.1f})")
            if mf_boost > 0.0:
                reason_parts.append(f"MultiFeed(+{mf_boost:.1f})")
            reason_parts.append(f"Macro:{regime_substate}")
            enriched["market_feed_reason"] = regime_reason
            enriched["ranking_reason"] = " | ".join(reason_parts)
            if neutral is not None:
                reason_parts[4] = neutral.get("potential_category", reason_parts[4])
                reason_parts[-1] = f"Macro:{regime_unknown_reason}"
                neutral["ranking_reason"] = " | ".join(reason_parts)
                neutral["market_feed_reason"] = regime_unknown_reason
            sym_per_iv, mtf_sum = compute_causal_multi_interval_indicators(
                bars_map.get(sym) or (),
                cutoff_utc=last_open,
                daily_change_pct=_safe_finite(enriched.get("daily_change_pct")),
                prev_close=prev_closes.get(sym),
            )
            pb_ctx = _filter_playback_mapping_as_of(
                playback_by_sym.get(sym),
                now,
                keep_non_playback=False,
                require_provenance=True,
            )
            hist_edge_ctx = _filter_playback_mapping_as_of(
                hist_edge_by_sym.get(sym),
                now,
                keep_non_playback=True,
            )
            hist_ctx = pb_ctx | hist_edge_ctx
            mtf_summary_entry = dict(mtf_sum)
            mtf_summary_entry["mtf_sync_state"] = str(market_indicator_mtf_sync["mtf_sync_state"])
            raw_inline_scan_hist: Mapping[str, Any] | None = (
                raw_ih
                if isinstance((raw_ih := enriched.get("historical_context")), Mapping)
                else None
            )
            resolved_scan_tier = _resolve_cutoff_validated_historical_tier(
                row=enriched,
                row_for_playback=enriched,
                raw_hist_ctx=hist_edge_by_sym.get(sym),
                hist_ctx=hist_edge_ctx,
                raw_ext_hist_ctx=raw_inline_scan_hist,
                raw_pb_ctx=playback_by_sym.get(sym),
                pb_ctx=pb_ctx,
                mtf_sum=mtf_summary_entry,
                as_of_dt=now,
            )
            if resolved_scan_tier == "NEGATIVE_PREWALL_EDGE":
                hist_ctx["historical_edge_tier"] = "NEGATIVE_PREWALL_EDGE"
            mtf_summary_entry["historical_edge_tier"] = resolved_scan_tier
            enriched["mtf_summary"] = mtf_summary_entry
            enriched["historical_context"] = hist_ctx
            dec = evaluate_decisive_moment_and_quality(
                enriched,
                mtf_sync=market_indicator_mtf_sync,
                side=str(enriched.get("side") or ""),
                manifest_dir=eff_manifest_dir,
                policy_snapshot=scan_policy_snapshot,
                environment=self.environment,
                paper_feedback_reporting=report_rows,
            )
            enriched.update(dec)
            opp_enrich = _compute_first_hint_opportunity_enrichment(
                sym=sym,
                side=str(enriched.get("side") or "BUY"),
                row=enriched,
                hist_ctx=hist_ctx,
                hist_edge_entry=pb_ctx,
                mtf_sum=mtf_summary_entry,
                market_indicator_mtf_sync=market_indicator_mtf_sync,
                chg=daily_disp,
                dollar_vol=max(0.0, _f(enriched.get("dollar_vol"), 0.0)),
                spread_bps=_safe_finite(enriched.get("spread_bps")),
                tod_rvol=_safe_finite(enriched.get("rvol_normalized")),
                vol_buildup=_safe_finite(enriched.get("vol_buildup_ratio")),
                mtf_score=_safe_finite(mtf_summary_entry.get("mtf_alignment_score")),
                hist_tier=mtf_summary_entry["historical_edge_tier"],
                sync_state=mtf_summary_entry["mtf_sync_state"],
                environment=self.environment,
            )
            enriched.update(opp_enrich)
            symbol_mtf_decisions[sym] = {
                "symbol": sym,
                SCAN_CODE_DIGEST_FIELD: scan_code_digest,
                "side": enriched.get("side"),
                "score": enriched.get("score"),
                "mtf_alignment_score": mtf_summary_entry["mtf_alignment_score"],
                "mtf_sync_state": mtf_summary_entry["mtf_sync_state"],
                "recommended_side": mtf_summary_entry["recommended_side"],
                "per_interval_votes": mtf_summary_entry["per_interval_votes"],
                "intervals_aligned_long": mtf_summary_entry["intervals_aligned_long"],
                "intervals_aligned_short": mtf_summary_entry["intervals_aligned_short"],
                "historical_edge_tier": mtf_summary_entry["historical_edge_tier"],
                "decisive_confidence_score": dec["decisive_confidence_score"],
                "confidence_tier": dec["confidence_tier"],
                "decisive_setup_mode": dec["decisive_setup_mode"],
                "symbol_quality_tier": dec["symbol_quality_tier"],
                "recommended_cash_alloc_pct": dec["recommended_cash_alloc_pct"],
                "disarm_reasons": dec["disarm_reasons"],
                **feedback_policy_fields(dec),
                "mtf_summary": mtf_summary_entry,
                "intervals": sym_per_iv,
                "historical_context": hist_ctx or None,
                **opp_enrich,
            }
            entries.append(enriched)

        entries.sort(key=lambda r: (-float(r["score"]), str(r["symbol"])))
        for idx_rank, entry_row in enumerate(entries, 1):
            entry_row["rank"] = idx_rank
            entry_row[SCAN_CODE_DIGEST_FIELD] = scan_code_digest

        def _attach_sweep_reasons(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
            out_rows: list[dict[str, Any]] = []
            for r in rows:
                d_chg = _f(r.get("daily_change_pct"), 0.0)
                t_rvol = _f(r.get("tod_rvol"), 0.0)
                d_vol_m = _f(r.get("dollar_vol"), 0.0) / 1_000_000.0
                parts = [
                    f"{d_chg:+.2f}% daily",
                    f"PaceRVOL {t_rvol:.1f}x"
                    if r.get("tod_rvol") is not None
                    else "PaceRVOL unknown",
                    f"Vol {_f(r.get('daily_volume'), 0.0) / 1_000_000.0:.2f}M (${d_vol_m:.1f}M)"
                    if r.get("daily_volume") is not None
                    else "Volume unknown",
                    str(r.get("stage") or "EARLY_STAGE_WATCH"),
                    str(r.get("price_tier") or "SMALLCAP_EARLY_1_TO_10"),
                ]
                if r.get("vwap_dist_pct") is not None:
                    parts.append(f"VWAP {_f(r['vwap_dist_pct'], 0.0):+.2f}%")
                if r.get("spread_bps") is not None:
                    parts.append(f"Spread {_f(r['spread_bps'], 0.0):.0f}bps")
                if bool(r.get("split_adjusted")):
                    parts.append(f"SplitAdj {_f(r.get('split_factor'), 1.0):g}x")
                parts.append(f"Macro:{regime_substate}")
                out_rows.append(
                    r
                    | {
                        "market_feed_reason": regime_reason,
                        "ranking_reason": " | ".join(parts),
                        SCAN_CODE_DIGEST_FIELD: scan_code_digest,
                    }
                )
            return out_rows

        full_market_top = _attach_sweep_reasons(full_market_top)
        early_stage_top = _attach_sweep_reasons(early_stage_top)

        first_hint_movers, unusual_vol_anomalies, first_hint_summary = (
            compute_first_hint_unusual_volume_movers(
                [*entries, *early_stage_top, *full_market_top],
                snap_meta=admitted_snapshots,
                historical_edge_by_symbol=hist_edge_by_sym,
                market_indicator_mtf_sync=market_indicator_mtf_sync,
                playback_by_symbol=playback_by_sym,
                top_n=max(10, int(top_k)),
                environment=self.environment,
                paper_feedback_reporting=report_rows,
            )
        )
        volume_rows = {r["symbol"]: r for r in entries}
        for fh_row in (*first_hint_movers, *unusual_vol_anomalies):
            facts = volume_rows.get(fh_row["symbol"]) or admitted_snapshots.get(
                fh_row["symbol"], {}
            )
            for key in _SESSION_FIELDS:
                fh_row[key] = facts.get(key)
            if before_open:
                fh_row["tod_rvol"] = None
            fh_row[SCAN_CODE_DIGEST_FIELD] = scan_code_digest
            if not fh_row.get("market_feed_reason"):
                fh_row["market_feed_reason"] = regime_reason
            if not fh_row.get("ranking_reason"):
                fh_parts = [
                    f"{_f(fh_row.get('daily_change_pct'), 0.0):+.2f}% daily",
                    "ToD-RVOL unknown"
                    if before_open
                    else f"ToD-RVOL {_f(fh_row.get('tod_rvol'), 0.0):.2f}x",
                    f"Triggers:{','.join(fh_row.get('ignition_triggers') or [])}",
                    str(fh_row.get("stage") or "FIRST_HINT_UNUSUAL_VOLUME"),
                    f"Macro:{regime_substate}",
                ]
                fh_row["ranking_reason"] = " | ".join(fh_parts)

        report_policy = self.environment == "PAPER" or (
            self.environment is None and self.paper_feedback_reporting
        )
        scan_observation = paper_feedback_policy_tags(
            None,
            environment="PAPER" if report_policy else None,
            snapshot=scan_policy_snapshot,
            stage="scan",
        )
        if self.paper_feedback_status is not None and report_policy:
            self.paper_feedback_status.update(scan_observation)
        if output_path is not None:
            scan_observation = {}
        if report_policy and output_path is None:
            # First-hint evaluates without a policy input. Preserve that verdict
            # alongside the independently observed scan file state.
            for hint in (*first_hint_movers, *unusual_vol_anomalies):
                tag = hint.get(PAPER_POLICY_OBSERVATION)
                if tag is not None:
                    tag["file_state"] = scan_observation[PAPER_POLICY_OBSERVATION]["file_state"]
                    tag["file_reason"] = scan_observation[PAPER_POLICY_OBSERVATION]["file_reason"]
                    tag["effect"]["stage"] = "first_hint_without_policy"
            for observed in (*early_stage_top, *full_market_top):
                observed.update(
                    paper_feedback_policy_tags(
                        None,
                        environment="PAPER",
                        meta=observed,
                        snapshot=scan_policy_snapshot,
                        stage="discovery",
                    )
                )
        feed_sources = (
            (["alpaca_boats", "finra_trf_exchange_d"] if trf_stats else ["alpaca_boats"])
            if feed == DataFeed.BOATS
            else ["alpaca_sip", "finra_trf_exchange_d"]
        )
        if opra_map:
            feed_sources.append("alpaca_opra_options")
        if self.news_client is not None and cat_map:
            feed_sources.append("alpaca_news_fiscal_ai")
        if self.corp_actions_client is not None and cat_map:
            feed_sources.append("alpaca_corporate_actions")
        mtf_decision_out_path = self.multi_interval_manifest_path
        if mtf_decision_out_path is None and output_path is not None:
            mtf_decision_out_path = output_path.parent / DEFAULT_MULTI_INTERVAL_MANIFEST_FILENAME
        mtf_disarmed_n = sum(
            1
            for d in symbol_mtf_decisions.values()
            if float(d.get("decisive_confidence_score") or 0.0) < 70.0
            or d.get("decisive_setup_mode") == "DISARMED_FALSE_ALARM"
        )
        multi_interval_decision_doc = {
            "schema_version": "tier0.multi-interval-sota-decision.v1",
            "generated_at_utc": now.isoformat(),
            SCAN_CODE_DIGEST_FIELD: scan_code_digest,
            "session": sess,
            "paper_only": True,
            "live_execution_enabled": False,
            "intervals": [lbl for lbl, _, _ in MTF_INTERVALS],
            "market_indicator_mtf_sync": market_indicator_mtf_sync,
            "historical_manifest_provenance": hist_provenance,
            "first_hint_summary": first_hint_summary,
            "decisive_candidates_count": len(symbol_mtf_decisions) - mtf_disarmed_n,
            "disarmed_false_alarms_count": mtf_disarmed_n,
            "symbol_mtf_decisions": symbol_mtf_decisions,
        }
        if mtf_decision_out_path is not None:
            if self.environment == "PAPER" or report_rows:
                multi_interval_decision_doc = _shared_scan_copy(multi_interval_decision_doc)
            mtf_decision_out_path.parent.mkdir(parents=True, exist_ok=True)
            mtf_tmp = mtf_decision_out_path.with_name(
                f".{mtf_decision_out_path.name}.{os.getpid()}.tmp"
            )
            mtf_tmp.write_text(
                json.dumps(multi_interval_decision_doc, indent=2) + "\n",
                encoding="utf-8",
            )
            mtf_tmp.replace(mtf_decision_out_path)
        grand_ranking_out_path = self.grand_market_ranking_path
        if grand_ranking_out_path is None and output_path is not None:
            grand_ranking_out_path = output_path.parent / DEFAULT_GRAND_MARKET_RANKING_FILENAME
        ranking_started = time.monotonic()
        combined_ranking_candidates = [
            *entries,
            *early_stage_top,
            *full_market_top,
            *first_hint_movers,
            *unusual_vol_anomalies,
        ]
        # Attach only after selection. A discovery row may have no indicator evaluation.
        for symbol, bars in bars_map.items():
            if symbol not in natr_by_symbol:
                natr_by_symbol[symbol] = _natr_observation(bars, None, evaluated=False)
        for row in (
            *combined_ranking_candidates,
            *unknown.values(),
            *signed.get("top_gainers", ()),
            *signed.get("top_losers", ()),
        ):
            observation = _row_natr(row, natr_by_symbol)
            row.update(observation)
            if isinstance(row.get("technicals"), dict):
                row["technicals"].update(observation)
        slot_manifest_dir = (
            output_path.parent
            if output_path is not None
            else (grand_ranking_out_path.parent if grand_ranking_out_path is not None else None)
        )
        terminal_feed_store.attach_attributable_mtf_bar_slots(
            combined_ranking_candidates,
            snap_meta=admitted_snapshots,
            bars_map=bars_map,
            scan_id=build_scan_id(now.isoformat(), scan_code_digest),
            as_of_utc=now.isoformat(),
            manifest_dir=slot_manifest_dir,
            feed_snapshot={} if slot_manifest_dir is None else None,
        )
        scan_merged_for_h128 = _merge_first_hint_rows(
            combined_ranking_candidates, admitted_snapshots
        )
        scan_explicit_syms = {
            str(r.get("symbol") or "").strip().upper()
            for r in combined_ranking_candidates
            if isinstance(r, Mapping) and str(r.get("symbol") or "").strip()
        }
        scan_skipped_syms: set[str] = set()
        for h_sym, h_row in scan_merged_for_h128.items():
            if h_sym in scan_explicit_syms:
                continue
            h_px = _safe_finite(
                h_row.get("last_price")
                if h_row.get("last_price") is not None
                else h_row.get("price")
            )
            h_dvol = _safe_finite(h_row.get("dollar_vol"))
            if h_dvol is None:
                h_dvol_m = _safe_finite(
                    h_row.get("cum_dollar_volume_m") or h_row.get("dollar_volume_m")
                )
                if h_dvol_m is not None:
                    h_dvol = h_dvol_m * 1_000_000.0
            h_spread = _safe_finite(h_row.get("spread_bps"))
            if (
                h_px is None
                or h_px < 2.0
                or h_dvol is None
                or h_dvol < 2_000_000.0
                or (h_spread is not None and h_spread > 35.0)
            ):
                scan_skipped_syms.add(h_sym)
        scan_filtered_snap = (
            {
                k: v
                for k, v in admitted_snapshots.items()
                if str(k).strip().upper() not in scan_skipped_syms
            }
            if isinstance(admitted_snapshots, Mapping)
            else None
        )
        h128_pregate_by_sym, h128_pregate_summary = evaluate_nms_cross_section_h128_pregate(
            candidates=[
                row for sym, row in scan_merged_for_h128.items() if sym not in scan_skipped_syms
            ],
            snap_meta=scan_filtered_snap,
            bars_map=bars_map,
            as_of_utc=now,
            session_bucket=sess,
            scan_code_digest=scan_code_digest,
        )
        grand_market_ranking = build_grand_market_ranking(
            combined_ranking_candidates,
            natr_by_symbol=natr_by_symbol,
            snap_meta=admitted_snapshots,
            bars_map=bars_map,
            historical_edge_by_symbol=hist_edge_by_sym,
            playback_by_symbol=playback_by_sym,
            market_indicator_mtf_sync=market_indicator_mtf_sync,
            macro_regime=macro_regime,
            active_session=sess,
            universe_scanned=int(sweep_summary.get("universe_scanned") or len(cands)),
            generated_at_utc=now.isoformat(),
            output_path=grand_ranking_out_path,
            manifest_dir=output_path.parent if output_path is not None else None,
            top_n=max(15, int(top_k)),
            scan_code_digest=scan_code_digest,
            scan_clock_evidence=scan_clock_evidence,
            calibration_pin=self.calibration_pin,
            calibration_raw_bytes=self.calibration_raw_bytes,
            calibration_pin_path=self.calibration_pin_path,
            calibration_expected_sha256=self.calibration_expected_sha256,
            calibration_expected_cohort_ids_by_side=self.calibration_expected_cohort_ids_by_side,
            calibration_allow_rolling_postwall=self.calibration_allow_rolling_postwall,
            h128_pregate_by_symbol=h128_pregate_by_sym,
            h128_pregate_summary=h128_pregate_summary,
            observer=observer,
            environment=self.environment,
            paper_feedback_reporting=report_rows,
        )
        if observer:
            observer.timings["ranking_and_write"] = time.monotonic() - ranking_started
        self._ssr_active_until_date.clear()
        self._ssr_active_until_date.update(
            {k: v for k, v in active_ssr_until.items() if cur_et_day <= v}
        )
        if eff_ssr_state_path is not None and not ssr_state_corrupt:
            save_persisted_ssr_active_map(
                eff_ssr_state_path,
                self._ssr_active_until_date,
                as_of_date=cur_et_day,
                official=self._official_ssr,
                generated_at_utc=now.isoformat(),
            )
        ssr_active_symbols_map = {
            k: v.isoformat() for k, v in sorted(self._ssr_active_until_date.items())
        }
        ranked = [r for rows in grand_market_ranking["tracks"].values() for r in rows]
        sweep_summary["adv20_not_arrived_capped_count"] = len(
            {
                r["symbol"]
                for r in ranked + grand_market_ranking["disarmed_candidates"]
                if r["lossless_1000rpm_plan"]["size_cap_policy"] == "TIER_3_ADV20_NOT_ARRIVED"
            }
        )
        sweep_summary["late_close_count"] = sum(
            row["reason"] == "NO_VALID_PRIOR_SESSION_CLOSE" and bool(base.resolve(sym, None))
            for sym, row in unknown.items()
        )
        manifest = {
            **({"observer": observer.evidence()} if observer else {}),
            "schema_version": "tier0.whole-market-movers.v2",
            **scan_observation,
            "generated_at_utc": now.isoformat(),
            SCAN_CODE_DIGEST_FIELD: scan_code_digest,
            "ssr_active_symbols": ssr_active_symbols_map,
            "ssr_by_symbol": ssr_rows,
            "ssr_state_corrupt": ssr_state_corrupt,
            "scan_clock_evidence": scan_clock_evidence,
            "market_data_feed": feed.value,
            "market_data_budgeter": self._market_data_budgeter().snapshot(),
            "feed_sources": feed_sources,
            "early_weights_calibration": weight_meta,
            "sec_pit_catalysts": sec_meta,
            "discovery_summary": {
                "raw_candidates_count": raw_count,
                "enriched_candidates_count": len(cands),
                "max_enrichment_candidates": int(self.max_enrichment_candidates),
            },
            "full_market_sweep_summary": sweep_summary,
            "unknown_moves": [unknown[s] for s in sorted(unknown)],
            "first_hint_summary": first_hint_summary,
            "first_hint_unusual_volume_movers": first_hint_movers,
            "unusual_volume_anomalies": unusual_vol_anomalies,
            "early_stage_ignition_movers": early_stage_top,
            "full_market_top_movers": full_market_top,
            "grand_market_ranking": grand_market_ranking,
            "macro_regime": {
                "regime": macro_regime,
                "crash_detected": macro_regime == -1,
                "raw_intraday_regime": raw_intraday_regime,
                # While this is false, only paper reads the regime as 0 (``paper_regime_view``).
                "regime_known": regime_unknown_reason is None,
                "regime_unknown_reason": regime_unknown_reason,
                "regime_label": {-1: "CRASH", 0: "NEUTRAL", 1: "BULL"}[macro_regime],
                "regime_substate": regime_substate,
                "regime_reason": regime_reason,
                "spy_session_pct": spy_mv,
                "qqq_session_pct": qqq_mv,
                "soxx_session_pct": soxx_mv,
                "rsp_session_pct": rsp_mv,
                "spy_daily_pct": spy_daily_mv,
                "qqq_daily_pct": qqq_daily_mv,
                "soxx_daily_pct": soxx_daily_mv,
                "rsp_daily_pct": rsp_daily_mv,
                "spy_intraday_pct": spy_intraday_mv,
                "qqq_intraday_pct": qqq_intraday_mv,
                "soxx_intraday_pct": soxx_intraday_mv,
                "rsp_intraday_pct": rsp_intraday_mv,
                "fresh_equity_benchmarks": fresh,
                "core_benchmarks_used": [bm for bm in CORE_REGIME_BENCHMARKS if bm in regime_ready],
                "regime_basis": regime_basis,
                "vix_proxy_symbol": VIX_PROXY_SYMBOL,
                "vix_proxy_daily_pct": vix_proxy_daily_pct,
                "vix_available": vix_proxy_daily_pct is not None,
            },
            "market_indicator_mtf_sync": market_indicator_mtf_sync,
            "historical_manifest_provenance": hist_provenance,
            "multi_interval_sota_decision": {
                "schema_version": "tier0.multi-interval-sota-decision.v1",
                "manifest_path": (
                    str(mtf_decision_out_path) if mtf_decision_out_path is not None else None
                ),
                "symbols_count": len(symbol_mtf_decisions),
                "mtf_sync_state": market_indicator_mtf_sync["mtf_sync_state"],
            },
            "pin_symbols": list(self.pin_symbols),
            "early_mover_tuning": {
                "loaded": bool(tuning_cfg["loaded"]),
                "source": tuning_cfg["source"],
                "tuning_run_id": tuning_run_id,
                "weights": tuned_weights,
                "applied_weight_count": len(live_tuned_applied_keys),
                "applied_weight_keys": live_tuned_applied_keys,
                "prewall_cutoff_iso": tuning_cfg.get("prewall_cutoff_iso"),
                "rejected_reason": tuning_cfg.get("rejected_reason"),
                "generated_at_utc": tuning_cfg["generated_at_utc"],
                "prewall_recall_at_top15": tuning_cfg["prewall_recall_at_top15"],
                "prewall_median_ttd_mins": tuning_cfg["prewall_median_ttd_mins"],
            },
            "ranked_count": len(entries),
            "entries": entries,
        }
        if output_path is not None:
            output_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = output_path.with_name(f".{output_path.name}.{os.getpid()}.tmp")
            if self.environment == "PAPER":
                manifest = _shared_scan_copy(manifest)
            serialized = json.dumps(manifest, indent=2) + "\n"
            tmp.write_text(serialized, encoding="utf-8")
            tmp.replace(output_path)
            if observer:
                observer.visible["movers"] = datetime.now(UTC).isoformat()
            # Only the enriched scan can commit a generation, after shared movers visibility.
            # One synchronous attempt, no retries, queue, or work carried into another scan.
            started = time.monotonic()
            try:
                directory = self._resolve_all_market_manifest_dir(output_path=output_path)
                if directory is not None and sweep_snap_meta and sess != "CLOSED":
                    from tier0_sota.live.all_market_sector_ranker import (
                        collect_grand_ranking_pools,
                        write_all_market_5pillar_parquets,
                    )

                    write_all_market_5pillar_parquets(
                        [
                            *full_qualifying_capture,
                            *combined_ranking_candidates,
                            *collect_grand_ranking_pools(grand_market_ranking),
                        ],
                        directory,
                        data_root=directory.parent,
                        source_path=output_path,
                        serialized=serialized,
                        snapshots=sweep_snap_meta,
                        admitted_symbols=frozenset(admitted_snapshots),
                        combined_symbols=frozenset(
                            row["symbol"] for row in combined_ranking_candidates
                        ),
                        previous_closes=prev_closes,
                        bar_closes={
                            row["symbol"]: float(bars[-1].close)
                            for row in entries
                            if (bars := bars_map.get(row["symbol"]))
                        },
                        qualifying_count=len(full_qualifying_capture),
                        now_utc=now_utc,
                        deadline=started + 2.0,
                    )
            except Exception:
                LOG.warning("Advisory publication skipped", exc_info=True)
            if observer:
                observer.timings["all_market_parquets"] = time.monotonic() - started
                logging.getLogger(__name__).info(
                    "observer generated_at_utc=%s %s", now.isoformat(), observer.evidence()
                )
        return manifest


def _bars_seq_to_polars_1m(symbol: str, bars: Sequence[Any]) -> tuple[pl.DataFrame, bool] | None:
    """Convert live bar objects/mappings into normalized 1m Polars DataFrame & prewall flag."""
    rows: list[dict[str, Any]] = []
    max_close_ns = 0
    for bar in bars:
        ts_raw = _ga(bar, "timestamp")
        if ts_raw is None:
            ts_ns_raw = _ga(bar, "t_ns")
            if ts_ns_raw is None:
                continue
            t_ns = int(ts_ns_raw)
        elif isinstance(ts_raw, datetime):
            dt_utc = ts_raw.astimezone(UTC) if ts_raw.tzinfo else ts_raw.replace(tzinfo=UTC)
            t_ns = int(dt_utc.timestamp() * 1_000_000_000)
        else:
            continue
        o_v = _f(_ga(bar, "open") if _ga(bar, "open") is not None else _ga(bar, "o"), 0.0)
        h_v = _f(_ga(bar, "high") if _ga(bar, "high") is not None else _ga(bar, "h"), 0.0)
        l_v = _f(_ga(bar, "low") if _ga(bar, "low") is not None else _ga(bar, "l"), 0.0)
        c_v = _f(_ga(bar, "close") if _ga(bar, "close") is not None else _ga(bar, "c"), 0.0)
        v_v = _f(_ga(bar, "volume") if _ga(bar, "volume") is not None else _ga(bar, "v"), 0.0)
        if min(o_v, h_v, l_v, c_v) <= 0.0 or v_v < 0.0 or h_v < l_v:
            continue
        max_close_ns = max(max_close_ns, t_ns + disc.BAR_DURATION_NS)
        rows.append(
            {"symbol": symbol, "t_ns": t_ns, "o": o_v, "h": h_v, "l": l_v, "c": c_v, "v": v_v}
        )
    if len(rows) < 5:
        return None
    return pl.DataFrame(rows), bool(max_close_ns <= disc.DISCOVERY_WALL_UTC_NS)


GRAND_REVERSAL_PLAYBACK_THRESHOLDS_PROVENANCE: Final[str] = PLAYBACK_PROVENANCE_FROZEN_PREWALL


def load_grand_reversal_playback_thresholds(
    manifest_path: Path | None = None,
) -> dict[str, float]:
    """Load PIT-safe (<= 2026-10-15) calibrated thresholds with frozen pre-wall defaults.

    Provenance is `GRAND_REVERSAL_PLAYBACK_THRESHOLDS_PROVENANCE`
    (`FROZEN_PREWALL_ADR0040_0044`): these legacy <= 2026-10-15 thresholds are never strict FIT.
    """
    defaults: dict[str, float] = {
        "pm_bar_vol_ratio_min": 3.0,
        "pm_tod_rvol_min": 2.0,
        "pm_vol_zscore_min": 2.5,
        "rth_bar_vol_ratio_min": 2.5,
        "rth_tod_rvol_min": 1.5,
        "rth_vol_zscore_min": 2.0,
        "climax_vol_ratio_min": 3.5,
        "min_wick_rejection": 0.35,
        "min_extension_natr": 2.0,
        "k_prior": 15.0,
        "min_events": 8.0,
        "max_leverage_confidence_min": 80.0,
        "max_leverage_quality_min": 82.0,
    }
    path = manifest_path if manifest_path is not None else DEFAULT_GRAND_REVERSAL_PLAYBACK_STUDY
    if not path.is_file():
        return defaults
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError):
        return defaults
    if not isinstance(doc, Mapping):
        return defaults
    wall_raw = str(doc.get("prewall_cutoff_iso") or doc.get("prewall_wall_date") or "").strip()
    if not (_ISO_DATE_RE.match(wall_raw) and wall_raw <= PREWALL_PIT_WALL_DATE):
        return defaults
    cal = doc.get("calibrated_thresholds") or doc.get("calibrated_recommendations")
    if not isinstance(cal, Mapping):
        return defaults
    pm = cal.get("early_breakpoint_pre_market") or cal.get("early_ignition_pre_market")
    if isinstance(pm, Mapping):
        if (v := _safe_finite(pm.get("bar_vol_ratio_min"))) is not None and v > 0.0:
            defaults["pm_bar_vol_ratio_min"] = v
        if (v := _safe_finite(pm.get("tod_rvol_min"))) is not None and v > 0.0:
            defaults["pm_tod_rvol_min"] = v
        if (v := _safe_finite(pm.get("vol_zscore_min"))) is not None and v > 0.0:
            defaults["pm_vol_zscore_min"] = v
    rth = cal.get("early_breakpoint_early_rth") or cal.get("early_ignition_early_rth")
    if isinstance(rth, Mapping):
        if (v := _safe_finite(rth.get("bar_vol_ratio_min"))) is not None and v > 0.0:
            defaults["rth_bar_vol_ratio_min"] = v
        if (v := _safe_finite(rth.get("tod_rvol_min"))) is not None and v > 0.0:
            defaults["rth_tod_rvol_min"] = v
        if (v := _safe_finite(rth.get("vol_zscore_min"))) is not None and v > 0.0:
            defaults["rth_vol_zscore_min"] = v
    eb = cal.get("scarcity_and_auto_leverage_gating") or cal.get("empirical_bayes_shrinkage")
    if isinstance(eb, Mapping):
        if (v := _safe_finite(eb.get("k_prior") or eb.get("recommended_k_prior"))) is not None and (
            v >= 1.0
        ):
            defaults["k_prior"] = v
        if (
            v := _safe_finite(eb.get("min_events_for_max_leverage") or eb.get("min_events"))
        ) is not None and v >= 1.0:
            defaults["min_events"] = v
        if (v := _safe_finite(eb.get("max_leverage_confidence_min"))) is not None and v > 0.0:
            defaults["max_leverage_confidence_min"] = v * 100.0 if v <= 1.0 else v
        if (v := _safe_finite(eb.get("max_leverage_quality_min"))) is not None and v > 0.0:
            defaults["max_leverage_quality_min"] = v
    clx = cal.get("at_decisive_reversal_confirmed") or cal.get("climax_reconcile_reversal")
    if isinstance(clx, Mapping):
        if (
            v := _safe_finite(clx.get("climax_bar_vol_ratio_min") or clx.get("min_bar_vol_ratio"))
        ) is not None and v > 0.0:
            defaults["climax_vol_ratio_min"] = v
        if (
            v := _safe_finite(clx.get("wick_rejection_min") or clx.get("min_wick_rejection_ratio"))
        ) is not None and 0.0 < v < 1.0:
            defaults["min_wick_rejection"] = v
        if (
            v := _safe_finite(clx.get("vwap_dist_natr_min") or clx.get("min_extension_natr"))
        ) is not None and v > 0.0:
            defaults["min_extension_natr"] = v
    return defaults


_BAR_TS_MISSING: Final[object] = object()


def _extract_bar_ts_ns_strict(bar: Any) -> tuple[bool, int | None]:
    """Return ``(has_explicit_ts_field, ts_ns)`` so unparseable timestamps fail closed."""
    if isinstance(bar, Mapping):
        has_t_ns = "t_ns" in bar
        has_timestamp = "timestamp" in bar
        has_t = "t" in bar
        if not (has_t_ns or has_timestamp or has_t):
            return False, None
        if has_t_ns:
            raw_t_ns = bar["t_ns"]
            if (
                isinstance(raw_t_ns, (int, float))
                and not isinstance(raw_t_ns, bool)
                and math.isfinite(float(raw_t_ns))
            ):
                return True, int(raw_t_ns)
            return True, None
        raw_ts = bar["timestamp"] if has_timestamp else bar["t"]
    else:
        raw_t_ns = getattr(bar, "t_ns", _BAR_TS_MISSING)
        if raw_t_ns is not _BAR_TS_MISSING:
            if (
                isinstance(raw_t_ns, (int, float))
                and not isinstance(raw_t_ns, bool)
                and math.isfinite(float(raw_t_ns))
            ):
                return True, int(raw_t_ns)
            return True, None
        raw_timestamp = getattr(bar, "timestamp", _BAR_TS_MISSING)
        raw_t = getattr(bar, "t", _BAR_TS_MISSING)
        if raw_timestamp is _BAR_TS_MISSING and raw_t is _BAR_TS_MISSING:
            return False, None
        raw_ts = raw_timestamp if raw_timestamp is not _BAR_TS_MISSING else raw_t

    if isinstance(raw_ts, datetime):
        dt = raw_ts.astimezone(UTC) if raw_ts.tzinfo is not None else raw_ts.replace(tzinfo=UTC)
        return True, int(dt.timestamp() * 1_000_000_000)
    if isinstance(raw_ts, str):
        tok = raw_ts.strip()
        if tok:
            try:
                dt = datetime.fromisoformat(tok.replace("Z", "+00:00"))
            except ValueError:
                return True, None
            dt = dt.astimezone(UTC) if dt.tzinfo is not None else dt.replace(tzinfo=UTC)
            return True, int(dt.timestamp() * 1_000_000_000)
        return True, None
    if isinstance(raw_ts, (int, float)) and not isinstance(raw_ts, bool):
        val = float(raw_ts)
        if math.isfinite(val):
            return True, int(val if abs(val) >= 1e15 else val * 1_000_000_000)
    return True, None


def _extract_bar_ts_ns(bar: Any) -> int | None:
    """Extract canonical bar timestamp in UTC nanoseconds (None if absent or invalid)."""
    _, ts_ns = _extract_bar_ts_ns_strict(bar)
    return ts_ns


def _extract_bar_raw_volume(bar: Any) -> Any:
    if isinstance(bar, Mapping):
        return bar.get("volume") if "volume" in bar else bar.get("v")
    vol = getattr(bar, "volume", None)
    return vol if vol is not None else getattr(bar, "v", None)


def _derive_causal_bar_vol_stats(
    bars_seq: Sequence[Any] | None,
) -> tuple[float | None, float | None]:
    """Derive strictly causal (prior-window) bar_vol_ratio and vol_zscore from live 1m bars.

    Identifies and validates the latest closed bar FIRST (after chronological sorting and
    deduplication by timestamp). Fails closed if any bar carries an explicit but unparseable
    timestamp key, if bars mix timestamped and untimestamped entries, or if the latest bar's
    volume is missing, negative, or non-finite. Computes the baseline strictly over earlier
    valid bars (``bar_ts < current_ts``).
    """
    if not bars_seq or len(bars_seq) < 4:
        return None, None
    extracted: list[tuple[int, bool, int | None, Any]] = []
    for idx, bar in enumerate(bars_seq):
        has_ts_field, ts_ns = _extract_bar_ts_ns_strict(bar)
        extracted.append((idx, has_ts_field, ts_ns, _extract_bar_raw_volume(bar)))
    # Supplied-but-unparseable timestamp keys MUST fail closed instead of falling back to
    # positional slicing (which could admit duplicated spikes into their own baseline).
    if any(has_ts_field and ts_ns is None for _, has_ts_field, ts_ns, _ in extracted):
        return None, None
    has_any_ts = any(ts_ns is not None for _, _, ts_ns, _ in extracted)
    if has_any_ts:
        if any(ts_ns is None for _, _, ts_ns, _ in extracted):
            # Mixed timestamped and untimestamped bars: fail closed rather than guess order.
            return None, None
        ordered = sorted(extracted, key=lambda item: (int(item[2] or 0), item[0]))
        dedup_by_ts: dict[int, Any] = {}
        for _, _, ts, raw_v in ordered:
            if ts is None:
                return None, None
            dedup_by_ts[ts] = raw_v
        deduped = sorted(dedup_by_ts.items(), key=lambda pair: pair[0])
    else:
        deduped = [(idx, raw_v) for idx, _, _, raw_v in extracted]

    if len(deduped) < 4:
        return None, None

    latest_ts, latest_raw_v = deduped[-1]
    latest = _safe_finite(latest_raw_v)
    if latest is None or latest < 0.0:
        return None, None

    prior: list[float] = []
    for bar_ts, raw_v in deduped[:-1]:
        if bar_ts >= latest_ts:
            continue
        v_f = _safe_finite(raw_v)
        if v_f is not None and v_f >= 0.0:
            prior.append(v_f)
    if len(prior) < 3:
        return None, None
    mean_p = sum(prior) / len(prior)
    if mean_p <= 0.0:
        return None, None
    bvr = latest / mean_p
    var_p = sum((v - mean_p) ** 2 for v in prior) / len(prior)
    std_p = math.sqrt(var_p)
    vz = (latest - mean_p) / std_p if std_p > 1e-9 else None
    return bvr, vz


def _build_volume_breakpoint_payload(
    row: Mapping[str, Any],
    *,
    active_session: str,
    chg: float,
    thresholds: Mapping[str, float] | None = None,
    bars_seq: Sequence[Any] | None = None,
) -> dict[str, Any]:
    """Assemble volume_breakpoint metrics & early extreme-volume breakpoint flag."""
    tod_rvol = _safe_finite(
        row.get("tod_rvol")
        if row.get("tod_rvol") is not None
        else (
            row.get("rvol_normalized")
            if row.get("rvol_normalized") is not None
            else row.get("rvol")
        )
    )
    bar_vol_ratio = _safe_finite(row.get("bar_vol_ratio"))
    vol_zscore = _safe_finite(row.get("vol_zscore"))
    if (bar_vol_ratio is None or vol_zscore is None) and bars_seq:
        derived_bvr, derived_vz = _derive_causal_bar_vol_stats(bars_seq)
        if bar_vol_ratio is None and derived_bvr is not None:
            bar_vol_ratio = derived_bvr
        if vol_zscore is None and derived_vz is not None:
            vol_zscore = derived_vz
    vol_buildup = _safe_finite(row.get("vol_buildup_ratio"))
    hidden_vol = _safe_finite(
        row.get("hidden_volume_ratio")
        if row.get("hidden_volume_ratio") is not None
        else row.get("hidden_vol_ratio")
    )
    trf_ratio = _safe_finite(row.get("darkpool_trf_ratio"))

    tod_v = round(max(0.0, tod_rvol or 0.0), 4)
    bvr_v = round(max(0.0, bar_vol_ratio if bar_vol_ratio is not None else 1.0), 4)
    vz_v = round(vol_zscore if vol_zscore is not None else 0.0, 4)
    vbr_v = round(max(0.0, vol_buildup if vol_buildup is not None else 1.0), 4)
    hvr_v = round(max(0.0, hidden_vol if hidden_vol is not None else 1.0), 4)
    trf_v = round(max(0.0, trf_ratio), 4) if trf_ratio is not None else None

    thr = thresholds or {}
    pm_bvr = float(thr.get("pm_bar_vol_ratio_min", 3.0))
    pm_tod = float(thr.get("pm_tod_rvol_min", 2.0))
    pm_vz = float(thr.get("pm_vol_zscore_min", 2.5))
    rth_bvr = float(thr.get("rth_bar_vol_ratio_min", 2.5))
    rth_tod = float(thr.get("rth_tod_rvol_min", 1.5))
    rth_vz = float(thr.get("rth_vol_zscore_min", 2.0))

    sess_u = active_session.strip().upper()
    pm_break = sess_u == "PRE_MARKET" and (bvr_v >= pm_bvr or tod_v >= pm_tod) and vz_v >= pm_vz
    rth_break = sess_u == "RTH" and (
        (bvr_v >= rth_bvr and tod_v >= rth_tod) or (bvr_v >= 3.0 and vz_v >= rth_vz)
    )
    general_break = tod_v >= 2.5 and (bvr_v >= 3.0 or vbr_v >= 1.8) and abs(chg) >= 1.5
    extreme_bp = bool(
        row.get("extreme_early_vol_breakpoint")
        or row.get("early_extreme_volume_confirmed")
        or pm_break
        or rth_break
        or general_break
    )
    return {
        "tod_rvol": tod_v,
        "bar_vol_ratio": bvr_v,
        "vol_zscore": vz_v,
        "vol_buildup_ratio": vbr_v,
        "hidden_volume_ratio": hvr_v,
        "darkpool_trf_ratio": trf_v,
        "extreme_early_vol_breakpoint": extreme_bp,
    }


def _causal_mtf_features_once(
    sym: str,
    bars_seq: Sequence[Any] | None,
    cache: dict[str, dict[str, Any] | None] | None,
) -> dict[str, Any] | None:
    """Convert a symbol's 1m bars and build its causal MTF features at most once.

    The entry holds the converted bars, the pre-wall flag and the feature frame (None when
    building it raised what the evaluators' callers treat as "no result"). With a ``cache`` the
    work is done on the first request for the symbol and reused by every later one.
    """
    if cache is not None and sym in cache:
        return cache[sym]
    entry: dict[str, Any] | None = None
    conv_res = _bars_seq_to_polars_1m(sym, bars_seq) if bars_seq else None
    if conv_res is not None:
        df_1m, is_prewall = conv_res
        feat: pl.DataFrame | None
        try:
            feat = disc.build_causal_mtf_playback_features(
                df_1m,
                symbol=sym,
                fail_closed_postwall=is_prewall,
                observational_only=not is_prewall,
            )
        except (ValueError, TypeError, RuntimeError):
            feat = None
        entry = {"df_1m": df_1m, "is_prewall": is_prewall, "feat": feat}
    if cache is not None:
        cache[sym] = entry
    return entry


def _build_reversal_convergence_payload(
    sym: str,
    row: Mapping[str, Any],
    *,
    px: float,
    bars_seq: Sequence[Any] | None,
    rev_override: Mapping[str, Any] | None,
    mtf_feat_cache: dict[str, dict[str, Any] | None] | None = None,
) -> dict[str, Any]:
    """Resolve reversal_convergence from override, causal 1m bars, or scanner row fallback."""
    src: Mapping[str, Any] | None = rev_override
    if src is None and isinstance(row.get("reversal_convergence"), Mapping):
        src = row["reversal_convergence"]
    if src is None and bars_seq:
        feat_entry = _causal_mtf_features_once(sym, bars_seq, mtf_feat_cache)
        if feat_entry is not None and feat_entry["feat"] is not None:
            try:
                src = disc.evaluate_causal_decisive_reversal_state(
                    feat_entry["df_1m"],
                    symbol=sym,
                    fail_closed_postwall=feat_entry["is_prewall"],
                    observational_only=not feat_entry["is_prewall"],
                    precomputed_feat=feat_entry["feat"],
                )
            except (ValueError, TypeError, RuntimeError):
                src = None

    if src is not None:
        stage = str(src.get("reversal_stage") or "NONE").strip().upper()
        if stage not in {"NONE", "APPROACHING_REVERSAL_POINT", "AT_DECISIVE_REVERSAL"}:
            stage = "NONE"
        rev_dir = str(src.get("reversal_direction") or "NEUTRAL").strip().upper()
        prox = round(min(100.0, max(0.0, _f(src.get("reversal_proximity_score"), 0.0))), 2)
        vwap_natr = round(_f(src.get("vwap_dist_natr"), 0.0), 4)
        wick_rej = round(min(1.0, max(0.0, _f(src.get("wick_rejection_ratio"), 0.0))), 4)
        rec_px = _safe_finite(src.get("reconcile_level_px"))
        rec_dist = _safe_finite(src.get("reconcile_distance_pct"))
        if rec_dist is None and rec_px is not None and px > 0.0:
            rec_dist = abs(px - rec_px) / px * 100.0
        rec_conf = round(min(1.0, max(0.0, _f(src.get("reconcile_confidence"), 0.0))), 4)
        auto_ready = bool(
            src.get("auto_reverse_ready")
            if src.get("auto_reverse_ready") is not None
            else (stage == "AT_DECISIVE_REVERSAL" and rec_conf >= 0.55)
        )
        return {
            "reversal_stage": stage,
            "reversal_direction": rev_dir,
            "reversal_proximity_score": prox,
            "vwap_dist_natr": vwap_natr,
            "wick_rejection_ratio": wick_rej,
            "reconcile_level_px": round(rec_px, 4) if rec_px is not None else None,
            "reconcile_distance_pct": round(rec_dist, 4) if rec_dist is not None else None,
            "reconcile_confidence": rec_conf,
            "auto_reverse_ready": auto_ready,
        }

    natr_v = max(1e-4, _safe_finite(row.get("natr_pct")) or 0.015)
    vwap_dist_pct = _safe_finite(row.get("vwap_dist_pct")) or 0.0
    vwap_natr = round((vwap_dist_pct / 100.0) / natr_v, 4)
    peak_conf = bool(row.get("peak_confirmed"))
    oversold_conf = bool(row.get("oversold_climax_confirmed"))
    wick_rej = round(
        min(
            1.0,
            max(
                0.0,
                _safe_finite(row.get("wick_rejection_ratio"))
                or _safe_finite(row.get("lower_wick_ratio"))
                or _safe_finite(row.get("upper_wick_ratio"))
                or 0.0,
            ),
        ),
        4,
    )
    if peak_conf:
        stage = "AT_DECISIVE_REVERSAL"
        rev_dir = "SHORT"
    elif oversold_conf:
        stage = "AT_DECISIVE_REVERSAL"
        rev_dir = "LONG"
    elif abs(vwap_natr) >= 1.5 and (
        wick_rej >= 0.25
        or _f(row.get("bar_vol_ratio"), 1.0) >= 2.0
        or _f(row.get("vol_zscore"), 0.0) >= 1.8
    ):
        stage = "APPROACHING_REVERSAL_POINT"
        rev_dir = "SHORT" if vwap_natr >= 0.0 else "LONG"
    else:
        stage = "NONE"
        rev_dir = "SHORT" if vwap_natr > 0.25 else ("LONG" if vwap_natr < -0.25 else "NEUTRAL")

    rec_px = _safe_finite(
        row.get("reconcile_level_px")
        or row.get("reversal_trigger_price")
        or row.get("avwap_price")
        or row.get("vwap")
    )
    if rec_px is None and px > 0.0:
        vw_denom = 1.0 + vwap_dist_pct / 100.0
        vw_est = px / vw_denom if abs(vw_denom) > 0.1 else px
        rec_px = 0.5 * (px + vw_est)
    rec_dist = round(abs(px - rec_px) / max(px, 1e-6) * 100.0, 4) if rec_px is not None else None
    prox = round(
        min(
            100.0,
            max(
                0.0,
                abs(vwap_natr) * 20.0
                + wick_rej * 30.0
                + (25.0 if stage == "AT_DECISIVE_REVERSAL" else 0.0),
            ),
        ),
        2,
    )
    rec_conf = round(
        min(1.0, max(0.0, 0.72 if stage == "AT_DECISIVE_REVERSAL" else prox / 100.0)), 4
    )
    return {
        "reversal_stage": stage,
        "reversal_direction": rev_dir,
        "reversal_proximity_score": prox,
        "vwap_dist_natr": vwap_natr,
        "wick_rejection_ratio": wick_rej,
        "reconcile_level_px": round(rec_px, 4) if rec_px is not None else None,
        "reconcile_distance_pct": rec_dist,
        "reconcile_confidence": rec_conf,
        "auto_reverse_ready": bool(stage == "AT_DECISIVE_REVERSAL" and rec_conf >= 0.55),
    }


def _build_auto_leverage_plan(
    sym: str,
    *,
    side: str,
    active_session: str,
    macro_regime: int,
    quality_tier: str,
    confidence_score: float,
    opportunity_quality_score: float,
    scarcity_penalized: bool,
    extreme_early_vol_breakpoint: bool,
    reversal_stage: str,
    reconcile_confidence: float,
    sync_state: str,
    max_lev_conf_min: float = 80.0,
    max_lev_qual_min: float = 82.0,
) -> dict[str, Any]:
    """Build scarcity-gated Stage-1 leveraged ETF proxy or Stage-2 margin auto-leverage plan."""
    proxy = conv.VERIFIED_LEVERAGED_PROXY_MAP.get(sym)
    is_inv = sym in INVERSE_ETF_ANNUAL_EXPENSE_RATES
    sess_u = active_session.strip().upper()
    is_rev = reversal_stage == "AT_DECISIVE_REVERSAL"

    macro_aligned = True
    if not is_rev and (
        (side == "BUY" and (macro_regime == -1 or "SHORT" in sync_state) and not is_inv)
        or (side == "SELL" and (macro_regime == 1 or sync_state == "STRONG_LONG"))
    ):
        macro_aligned = False

    blocked_reason: str | None = None
    if sess_u == "CLOSED":
        blocked_reason = "SESSION_CLOSED"
    elif scarcity_penalized:
        blocked_reason = "SCARCE_PLAYBACK_HISTORY"
    elif quality_tier == "TIER_3_SMALL_CAP_OR_WIDE_SPREAD":
        blocked_reason = "LOW_SYMBOL_LIQUIDITY_TIER"
    elif confidence_score < max_lev_conf_min or opportunity_quality_score < max_lev_qual_min:
        blocked_reason = "CONFIDENCE_OR_QUALITY_BELOW_THRESHOLD"
    elif not macro_aligned:
        blocked_reason = "MACRO_REGIME_MISALIGNED"
    elif not (extreme_early_vol_breakpoint or (is_rev and reconcile_confidence >= 0.65)):
        blocked_reason = "NO_EXTREME_VOL_OR_RECONCILE_TRIGGER"

    max_eligible = blocked_reason is None
    if not max_eligible:
        return {
            "max_leverage_eligible": False,
            "leverage_stage": (
                "SCARCE_OR_LOW_CONFIDENCE_DERATED" if scarcity_penalized else "STANDARD_1X"
            ),
            "resolved_symbol": sym,
            "target_leverage_factor": 0.5 if scarcity_penalized else 1.0,
            "blocked_reason": blocked_reason,
        }

    if proxy is not None and side == "BUY" and proxy.long_proxy:
        return {
            "max_leverage_eligible": True,
            "leverage_stage": "STAGE1_LEVERAGED_ETF_PROXY",
            "resolved_symbol": proxy.long_proxy,
            "target_leverage_factor": float(proxy.long_leverage),
            "blocked_reason": None,
        }
    if proxy is not None and side == "SELL" and proxy.short_proxy:
        return {
            "max_leverage_eligible": True,
            "leverage_stage": "STAGE1_INVERSE_ETF_PROXY",
            "resolved_symbol": proxy.short_proxy,
            "target_leverage_factor": float(proxy.short_leverage),
            "blocked_reason": None,
        }
    stage2_mult = 2.0 if sess_u == "RTH" else 1.5
    return {
        "max_leverage_eligible": True,
        "leverage_stage": "STAGE2_MARGIN_PYRAMID",
        "resolved_symbol": sym,
        "target_leverage_factor": stage2_mult,
        "blocked_reason": None,
    }


def _build_lossless_protection_payload(
    sym: str,
    *,
    px: float,
    side: str,
    active_session: str,
    natr_pct: float,
    spread_bps: float | None,
    calibrated_min_trail: float | None,
) -> dict[str, Any]:
    """Compute Rule-612 clamped initial stop, 4-tier lock rungs & non-noise trailing floor."""
    from tier0_sota.live.paper_farm import compute_symbol_min_trailing_pct

    rk_side: rk.Side = "SHORT" if side == "SELL" else "LONG"
    eff_px = max(0.01, px)
    px_d = Decimal(f"{eff_px:.4f}")
    natr_d = Decimal(str(round(max(0.001, min(0.50, natr_pct)), 6)))
    sess_u = active_session.strip().upper() or "RTH"
    _, sp_map = eng.select_pooled_trailing_schedule(natr_d)
    prof = eng.get_session_protection_profile(sess_u, sp_map)
    stop_cap = min(rk.MAX_STOP_LOSS_PCT, max(Decimal("0.0050"), prof.initial_max_loss_pct))

    stop_px_d = rk.compute_capped_stop_price(px_d, rk_side, max_loss_pct=stop_cap)
    risk_r = abs(px_d - stop_px_d)
    stop_pct = float((risk_r / px_d).quantize(Decimal("0.000001")))

    nn_trail_d = compute_symbol_min_trailing_pct(
        price=px_d,
        natr_pct=natr_d,
        session=sess_u,
        spread_bps=spread_bps,
        calibrated_min_trailing_pct=calibrated_min_trail,
        symbol=sym,
        side=rk_side,
    )
    sign = Decimal("1") if rk_side == "LONG" else Decimal("-1")

    def _q(val: Decimal) -> Decimal:
        return rk.quantize_rule_612(max(rk.TICK_SUB_DOLLAR, val), side=rk_side, is_stop=True)

    be_px = _q(px_d * (Decimal("1.0010") if rk_side == "LONG" else Decimal("0.9990")))
    l1_px = _q(px_d + sign * Decimal("0.45") * risk_r)
    l2_px = _q(px_d + sign * Decimal("1.35") * risk_r)
    l3_px = _q(px_d + sign * Decimal("2.35") * risk_r)
    if rk_side == "LONG":
        l1_px = max(be_px, l1_px)
        l2_px = max(l1_px, l2_px)
        l3_px = max(l2_px, l3_px)
    else:
        l1_px = min(be_px, l1_px)
        l2_px = min(l1_px, l2_px)
        l3_px = min(l2_px, l3_px)

    return {
        "entry_px": round(float(px_d), 4),
        "initial_stop_px": float(stop_px_d),
        "stop_pct": round(stop_pct, 6),
        "non_noise_min_trail_pct": float(nn_trail_d),
        "be_plus_fee_px": float(be_px),
        "lock_1r_px": float(l1_px),
        "lock_2r_px": float(l2_px),
        "lock_3r_px": float(l3_px),
        "session_order_mode": prof.order_mode,
        "unprotected_shares_count": 0,
    }


def _resolve_mtf_mega_trend(
    sym: str,
    row: Mapping[str, Any],
    mtf_sum: Mapping[str, Any],
    bars_seq: Sequence[Any] | None,
    *,
    side: str,
    mtf_feat_cache: dict[str, dict[str, Any] | None] | None = None,
) -> dict[str, Any]:
    """Resolve 5-interval (1m/5m/15m/1h/1D) MTF mega-trend agreement cleanly."""
    explicit = row.get("mtf_mega_trend")
    if isinstance(explicit, Mapping) and "aligned_intervals_count" in explicit:
        aligned_cnt = max(0, min(5, int(explicit.get("aligned_intervals_count") or 0)))
        direction = str(explicit.get("direction") or "NEUTRAL").strip().upper()
        if direction not in {"LONG", "SHORT", "NEUTRAL"}:
            direction = "NEUTRAL"
        return disc.classify_mtf_mega_trend(
            intervals_aligned_long=aligned_cnt if direction == "LONG" else 0,
            intervals_aligned_short=aligned_cnt if direction == "SHORT" else 0,
            side=side,
        )

    votes = mtf_sum.get("per_interval_votes")
    if isinstance(votes, Mapping) and votes:
        return disc.classify_mtf_mega_trend(per_interval_votes=votes, side=side)

    if bars_seq:
        feat_entry = _causal_mtf_features_once(sym, bars_seq, mtf_feat_cache)
        if feat_entry is not None and feat_entry["feat"] is not None:
            # The mega-trend from the bars does not depend on the side: one evaluation serves
            # the base side and the flipped side.
            if "mega" not in feat_entry:
                try:
                    feat_entry["mega"] = disc.evaluate_causal_mtf_mega_trend(
                        feat_entry["df_1m"],
                        symbol=sym,
                        fail_closed_postwall=feat_entry["is_prewall"],
                        observational_only=not feat_entry["is_prewall"],
                        precomputed_feat=feat_entry["feat"],
                    )
                except (ValueError, TypeError, RuntimeError):
                    feat_entry["mega"] = None
            if feat_entry["mega"] is not None:
                return dict(feat_entry["mega"])

    long_n = _first_int(mtf_sum, "intervals_aligned_long")
    short_n = _first_int(mtf_sum, "intervals_aligned_short")
    if long_n is None and short_n is None:
        raw_cnt = _first_int(row, "mtf_aligned_count")
        if raw_cnt is not None:
            if side == "SELL":
                short_n = raw_cnt
            else:
                long_n = raw_cnt
    return disc.classify_mtf_mega_trend(
        intervals_aligned_long=long_n,
        intervals_aligned_short=short_n,
        mtf_alignment_score=_safe_finite(
            mtf_sum.get("mtf_alignment_score")
            if mtf_sum.get("mtf_alignment_score") is not None
            else row.get("mtf_alignment_score")
        ),
        side=side,
    )


def _is_early_momentum_rocket(
    row: Mapping[str, Any],
    *,
    px: float | None,
    dollar_vol: float | None,
    spread_bps: float | None,
    chg: float,
    tod_rvol: float,
    bar_vol_ratio: float,
    vol_buildup: float,
) -> bool:
    """Identify RETO-archetype early-stage landscape velocity rockets down to $2.00."""
    if px is None or px < 2.0 or dollar_vol is None or dollar_vol < 2_000_000.0:
        return False
    if spread_bps is not None and spread_bps > 35.0:
        return False
    if bool(row.get("early_momentum_rocket")):
        return True
    vel_ok = abs(chg) >= 3.0 and (tod_rvol >= 2.5 or bar_vol_ratio >= 2.5 or vol_buildup >= 1.8)
    if not vel_ok:
        return False
    adv20 = _safe_finite(row.get("adv_20"))
    thin_prior_adv20 = bool(
        row.get("thin_prior_adv20")
        or (adv20 is not None and 0.0 < adv20 < 1_000_000.0 and tod_rvol >= 5.0)
    )
    return bool(px < 10.0 or abs(chg) >= 12.0 or thin_prior_adv20)


def _build_lossless_1000rpm_plan(
    *,
    early_momentum_rocket: bool,
    rev_stage: str,
    qual_tier: str,
    maybe_thin: bool = False,
) -> dict[str, Any]:
    """Build 1000 RPM Wave-12E dynamic lossless gain-protect policy metadata."""
    is_rocket_or_t3 = early_momentum_rocket or qual_tier == "TIER_3_SMALL_CAP_OR_WIDE_SPREAD"
    cadence_secs = 0.60 if early_momentum_rocket else 0.75
    if early_momentum_rocket:
        fast_profile = "FAST_SELL_5S_8S_LANDSCAPE_ROCKET"
    elif rev_stage == "AT_DECISIVE_REVERSAL":
        fast_profile = "FAST_SELL_5S_8S_RECONCILE"
    else:
        fast_profile = "FAST_SELL_5S_8S_INSTITUTIONAL"

    if is_rocket_or_t3:
        size_policy = "TIER_3_ROCKET_QTY1_OR_CAPPED"
    elif maybe_thin:
        size_policy = "TIER_3_ADV20_NOT_ARRIVED"
    elif qual_tier == "TIER_1_MEGA_FLAGSHIP_LIQUID":
        size_policy = "TIER_1_SCALED_INSTITUTIONAL"
    else:
        size_policy = "TIER_2_MID_CAP_SCALED"

    return {
        "venue_profile": "ALPACA_PAPER_1000",
        "max_rpm": 1000,
        "exit_reserve_rpm": 100,
        "ratchet_cadence_secs": cadence_secs,
        "gain_protect_mode": "DYNAMIC_WAVE12E_LOSSLESS",
        "fast_sell_reentry_profile": fast_profile,
        "size_cap_policy": size_policy,
        "unprotected_shares_count": 0,
    }


def _entry_bar_slots(row: Mapping[str, Any]) -> Any:
    """Per-timeframe bar records a producer supplied on a row, under either accepted key."""
    slots = row.get("mtf_bar_slots")
    return slots if slots is not None else row.get("bar_finality_slots")


def _build_entry_bar_inventory(
    sym: str,
    row: Mapping[str, Any],
    mtf_sum: Mapping[str, Any],
    bars_seq: Sequence[Any] | None,
    *,
    scan_id: str,
    as_of_utc: str,
) -> dict[str, Any]:
    """The five-slot bar inventory of one ranking entry.

    Slot records supplied on the row are decided on their own evidence. Otherwise the live 1m
    bar is published as observed only: its time (the row's early-detection bar close, else
    the last 1m bar's start plus one minute) and the scanner's 1m vote, never a counted close.
    """
    observed_close: str | None = None
    early = row.get("early_detection")
    if isinstance(early, Mapping) and isinstance(early.get("bar_close_utc"), str):
        observed_close = early["bar_close_utc"]
    elif bars_seq:
        last_ts = _ga(bars_seq[-1], "timestamp")
        if isinstance(last_ts, datetime):
            last_utc = last_ts.astimezone(UTC) if last_ts.tzinfo else last_ts.replace(tzinfo=UTC)
            observed_close = (last_utc + timedelta(minutes=1)).isoformat()
    votes = mtf_sum.get("per_interval_votes")
    supplied = _entry_bar_slots(row)
    return build_unattested_scanner_bar_inventory(
        symbol=sym,
        observed_1m_close_utc=observed_close,
        observed_1m_vote=votes.get("1m") if isinstance(votes, Mapping) else None,
        attested_slots=supplied if isinstance(supplied, Mapping) else None,
        scan_id=scan_id,
        as_of_utc=as_of_utc,
    )


DEFAULT_MAX_DISARMED_CANDIDATES: int = 100


def _validate_grand_ranking_input_stamps(
    *,
    candidates: Sequence[Mapping[str, Any]],
    snap_meta: Mapping[str, Mapping[str, Any]] | None,
    target_digest: str,
) -> None:
    """Fail closed if any pre-stamped input row has a malformed or conflicting scan_code_digest."""
    if not is_valid_sha256_hex(target_digest):
        raise InvalidScanDigestError(
            f"Invalid {SCAN_CODE_DIGEST_FIELD} passed to build_grand_market_ranking: "
            "expected 64-char lowercase SHA-256 hex"
        )
    observed: list[tuple[str, str]] = []
    sources: list[tuple[str, Mapping[str, Any]]] = [
        (f"candidates[{idx}]", row)
        for idx, row in enumerate(candidates)
        if isinstance(row, Mapping)
    ]
    if snap_meta:
        sources.extend(
            (f"snap_meta[{sym!r}]", s_row)
            for sym, s_row in snap_meta.items()
            if isinstance(s_row, Mapping)
        )
    for loc, row in sources:
        if SCAN_CODE_DIGEST_FIELD not in row:
            continue
        raw_val = row[SCAN_CODE_DIGEST_FIELD]
        if raw_val is None:
            raise InconsistentScanDigestError(
                f"Null {SCAN_CODE_DIGEST_FIELD} at {loc} conflicts with target scan digest "
                f"{target_digest}"
            )
        if not is_valid_sha256_hex(raw_val):
            raise InvalidScanDigestError(
                f"Invalid {SCAN_CODE_DIGEST_FIELD} at {loc}: expected 64-char lowercase SHA-256 hex"
            )
        observed.append((loc, raw_val))
    distinct = list(dict.fromkeys(val for _, val in observed))
    if len(distinct) > 1:
        sample = ", ".join(f"{loc}={val[:12]}" for loc, val in observed[:4])
        raise InconsistentScanDigestError(
            f"Conflicting {SCAN_CODE_DIGEST_FIELD} values across build_grand_market_ranking "
            f"inputs ({len(distinct)} distinct digests: {sample})"
        )
    if distinct and distinct[0] != target_digest:
        first_loc, first_val = observed[0]
        raise InconsistentScanDigestError(
            f"Input row {first_loc} carries {SCAN_CODE_DIGEST_FIELD}={first_val} "
            f"which disagrees with target scan digest {target_digest}"
        )


def build_grand_market_ranking(
    candidates: Sequence[Mapping[str, Any]],
    *,
    natr_by_symbol: Mapping[str, Mapping[str, Any]] | None = None,
    snap_meta: Mapping[str, Mapping[str, Any]] | None = None,
    bars_map: Mapping[str, Sequence[Any]] | None = None,
    historical_edge_by_symbol: Mapping[str, Mapping[str, Any]] | None = None,
    playback_by_symbol: Mapping[str, Mapping[str, Any]] | None = None,
    reversal_by_symbol: Mapping[str, Mapping[str, Any]] | None = None,
    market_indicator_mtf_sync: Mapping[str, Any] | None = None,
    macro_regime: int = 0,
    active_session: str = "RTH",
    universe_scanned: int = 0,
    generated_at_utc: str | None = None,
    output_path: Path | None = None,
    calibration_study_path: Path | None = None,
    manifest_dir: Path | None = None,
    top_n: int = 25,
    max_disarmed_candidates: int = DEFAULT_MAX_DISARMED_CANDIDATES,
    scan_code_digest: str | None = None,
    policy_snapshot: CompoundingFeedbackPolicySnapshot | None = None,
    scan_clock_evidence: Mapping[str, Any] | None = None,
    calibration_pin: Mapping[str, Any] | None = None,
    calibration_raw_bytes: bytes | None = None,
    calibration_pin_path: Path | None = None,
    calibration_expected_sha256: str | None = None,
    calibration_expected_cohort_ids_by_side: Mapping[str, Sequence[str]] | None = None,
    calibration_allow_rolling_postwall: bool = False,
    h128_pregate_by_symbol: Mapping[str, Mapping[str, Any]] | None = None,
    h128_pregate_summary: Mapping[str, Any] | None = None,
    observer: ObserverCycle | None = None,
    environment: Literal["PAPER", "LIVE", "SIM"] | None = None,
    paper_feedback_reporting: bool = False,
) -> dict[str, Any]:
    """Build `tier0.grand-market-ranking.v1` across momentum ignition & decisive reversals.

    `environment` threads to `evaluate_decisive_moment_and_quality` (PAPER pass-through).
    """
    eff_scan_code_digest = (
        scan_code_digest if scan_code_digest is not None else resolve_running_code_digest()
    )
    _validate_grand_ranking_input_stamps(
        candidates=candidates,
        snap_meta=snap_meta,
        target_digest=eff_scan_code_digest,
    )
    cal_thr = load_grand_reversal_playback_thresholds(calibration_study_path)
    merged = _merge_first_hint_rows(candidates, snap_meta)
    explicit_candidate_syms = {
        str(r.get("symbol") or "").strip().upper()
        for r in candidates
        if isinstance(r, Mapping) and str(r.get("symbol") or "").strip()
    }
    sync_state = str((market_indicator_mtf_sync or {}).get("mtf_sync_state") or "UNKNOWN").upper()
    sess_u = str(active_session or "RTH").strip().upper() or "RTH"

    ranked_pool: list[dict[str, Any]] = []
    disarmed_pool: list[dict[str, Any]] = []
    disarmed_skipped_symbols: list[str] = []
    decision_ts_invalid = False
    if generated_at_utc is not None:
        as_of_dt = _parse_utc_iso_opt(generated_at_utc)
        if as_of_dt is None:
            decision_ts_invalid = True
    else:
        as_of_dt = datetime.now(UTC)
    # One timestamp string for the document, its clock evidence and every bar's as-of check.
    gen_iso = generated_at_utc or (as_of_dt or datetime.now(UTC)).isoformat()
    # Host readings are captured only when this call read the instant from the host clock.
    eff_scan_clock_evidence = (
        dict(scan_clock_evidence)
        if scan_clock_evidence is not None
        else capture_scan_clock_evidence(
            generated_at_utc=gen_iso,
            scan_code_digest=eff_scan_code_digest,
            read_host_clock=generated_at_utc is None,
        )
    )
    bar_scan_id = build_scan_id(gen_iso, eff_scan_code_digest)
    pre_skipped_syms: set[str] = set()
    for sym, row in merged.items():
        if sym in explicit_candidate_syms:
            continue
        p_px = _safe_finite(
            row.get("last_price") if row.get("last_price") is not None else row.get("price")
        )
        p_dvol = _safe_finite(row.get("dollar_vol"))
        if p_dvol is None:
            p_dvol_m = _safe_finite(row.get("cum_dollar_volume_m") or row.get("dollar_volume_m"))
            if p_dvol_m is not None:
                p_dvol = p_dvol_m * 1_000_000.0
        p_spread = _safe_finite(row.get("spread_bps"))
        if (
            p_px is None
            or p_px < 2.0
            or p_dvol is None
            or p_dvol < 2_000_000.0
            or (p_spread is not None and p_spread > 35.0)
        ):
            pre_skipped_syms.add(sym)

    if h128_pregate_by_symbol is not None and h128_pregate_summary is not None:
        eff_h128_by_sym: dict[str, dict[str, Any]] = {
            str(k).strip().upper(): H128DetPreGateRowProjectionV1.model_validate(v).model_dump(
                mode="json"
            )
            for k, v in h128_pregate_by_symbol.items()
        }
        eff_h128_summary: dict[str, Any] = H128DetPreGateSummaryV1.model_validate(
            h128_pregate_summary
        ).model_dump(mode="json")
    else:
        filtered_snap_meta = (
            {k: v for k, v in snap_meta.items() if str(k).strip().upper() not in pre_skipped_syms}
            if isinstance(snap_meta, Mapping)
            else None
        )
        eff_h128_by_sym, eff_h128_summary = evaluate_nms_cross_section_h128_pregate(
            candidates=[row for sym, row in merged.items() if sym not in pre_skipped_syms],
            snap_meta=filtered_snap_meta,
            bars_map=bars_map,
            as_of_utc=gen_iso,
            session_bucket=sess_u,
            scan_code_digest=eff_scan_code_digest,
        )

    # Every symbol of this ranking is judged against one read of the feedback policy, taken
    # fresh on each call unless the caller passes the snapshot its own scan already took.
    eff_policy_snapshot = policy_snapshot
    if eff_policy_snapshot is None and manifest_dir is not None:
        eff_policy_snapshot = snapshot_compounding_feedback_policy(manifest_dir)

    for sym, row in merged.items():
        px = _safe_finite(
            row.get("last_price") if row.get("last_price") is not None else row.get("price")
        )
        dollar_vol = _safe_finite(row.get("dollar_vol"))
        if dollar_vol is None:
            dvol_m = _safe_finite(row.get("cum_dollar_volume_m") or row.get("dollar_volume_m"))
            if dvol_m is not None:
                dollar_vol = dvol_m * 1_000_000.0
        spread_bps = _safe_finite(row.get("spread_bps"))
        if sym not in explicit_candidate_syms and (
            px is None
            or px < 2.0
            or dollar_vol is None
            or dollar_vol < 2_000_000.0
            or (spread_bps is not None and spread_bps > 35.0)
        ):
            disarmed_skipped_symbols.append(sym)
            continue
        chg = (
            _safe_finite(
                row.get("daily_change_pct")
                if row.get("daily_change_pct") is not None
                else row.get("session_move_pct")
            )
            or 0.0
        )

        raw_inline_hist_ctx = (
            dict(raw_hc) if isinstance((raw_hc := row.get("historical_context")), Mapping) else {}
        )
        raw_ext_hist_ctx = (
            dict(raw_ehc)
            if isinstance((raw_ehc := (historical_edge_by_symbol or {}).get(sym)), Mapping)
            else {}
        )
        raw_pb_ctx = (playback_by_symbol or {}).get(sym)
        ext_hist_ctx = _filter_playback_mapping_as_of(
            raw_ext_hist_ctx,
            as_of_dt,
            decision_ts_invalid=decision_ts_invalid,
            keep_non_playback=True,
        )
        inline_hist_ctx = _filter_playback_mapping_as_of(
            raw_inline_hist_ctx,
            as_of_dt,
            decision_ts_invalid=decision_ts_invalid,
            keep_non_playback=True,
        )
        hist_ctx = ext_hist_ctx | inline_hist_ctx
        pb_ctx = _filter_playback_mapping_as_of(
            raw_pb_ctx,
            as_of_dt,
            decision_ts_invalid=decision_ts_invalid,
            keep_non_playback=False,
            require_provenance=True,
        )
        row_for_playback = _filter_playback_mapping_as_of(
            row,
            as_of_dt,
            decision_ts_invalid=decision_ts_invalid,
            keep_non_playback=True,
        )
        mtf_sum = dict(row["mtf_summary"]) if isinstance(row.get("mtf_summary"), Mapping) else {}
        hist_tier = _resolve_cutoff_validated_historical_tier(
            row=row,
            row_for_playback=row_for_playback,
            raw_hist_ctx=raw_inline_hist_ctx,
            hist_ctx=hist_ctx,
            raw_ext_hist_ctx=raw_ext_hist_ctx,
            raw_pb_ctx=raw_pb_ctx,
            pb_ctx=pb_ctx,
            mtf_sum=mtf_sum,
            as_of_dt=as_of_dt,
            decision_ts_invalid=decision_ts_invalid,
        )
        if hist_tier == "NEGATIVE_PREWALL_EDGE":
            hist_ctx["historical_edge_tier"] = "NEGATIVE_PREWALL_EDGE"
        if mtf_sum:
            mtf_sum["historical_edge_tier"] = hist_tier

        has_explicit_row_side = "side" in row
        raw_side_val = row.get("side") if has_explicit_row_side else None
        raw_side = raw_side_val.strip().upper() if isinstance(raw_side_val, str) else ""
        malformed_explicit_side = has_explicit_row_side and (
            not isinstance(raw_side_val, str)
            or raw_side not in {"BUY", "LONG", "SELL", "SHORT", "SELL_SHORT"}
        )
        base_side = (
            "UNKNOWN"
            if malformed_explicit_side
            else (
                "BUY"
                if raw_side in {"BUY", "LONG"}
                else (
                    "SELL"
                    if raw_side in {"SELL", "SHORT", "SELL_SHORT"}
                    else ("BUY" if chg >= 0.0 else "SELL")
                )
            )
        )
        eff_px = px if (px is not None and px > 0.0) else 1.0
        # One conversion and one MTF feature build per symbol, shared by the reversal state
        # and the mega-trend; dropped with the symbol so nothing accumulates over the universe.
        sym_feat_cache: dict[str, dict[str, Any] | None] = {}
        rev_conv = _build_reversal_convergence_payload(
            sym,
            row,
            px=eff_px,
            bars_seq=(bars_map or {}).get(sym),
            rev_override=(reversal_by_symbol or {}).get(sym),
            mtf_feat_cache=sym_feat_cache,
        )
        rev_stage = str(rev_conv["reversal_stage"])
        rev_dir = str(rev_conv["reversal_direction"])
        mtf_mega = _resolve_mtf_mega_trend(
            sym,
            row,
            mtf_sum,
            (bars_map or {}).get(sym),
            side=base_side,
            mtf_feat_cache=sym_feat_cache,
        )
        if malformed_explicit_side:
            eff_side = "UNKNOWN"
        elif rev_stage == "AT_DECISIVE_REVERSAL" and rev_dir in {"LONG", "SHORT"}:
            eff_side = "BUY" if rev_dir == "LONG" else "SELL"
        elif mtf_mega["aligned"] and mtf_mega["direction"] in {"LONG", "SHORT"}:
            eff_side = "BUY" if mtf_mega["direction"] == "LONG" else "SELL"
        else:
            eff_side = base_side
        if eff_side != base_side:
            mtf_mega = _resolve_mtf_mega_trend(
                sym,
                row,
                mtf_sum,
                (bars_map or {}).get(sym),
                side=eff_side,
                mtf_feat_cache=sym_feat_cache,
            )

        dec_row = row_for_playback | {
            "symbol": sym,
            "historical_context": hist_ctx,
            "historical_edge_tier": hist_tier,
            "mtf_summary": mtf_sum,
            **(
                {"side": eff_side}
                if (not malformed_explicit_side and eff_side in {"BUY", "SELL"})
                else {}
            ),
        }
        dec = evaluate_decisive_moment_and_quality(
            dec_row,
            mtf_sync=market_indicator_mtf_sync,
            side=None if malformed_explicit_side else eff_side,
            manifest_dir=manifest_dir,
            policy_snapshot=eff_policy_snapshot,
            environment=environment,
            paper_feedback_reporting=paper_feedback_reporting,
        )
        pb_stats, credibility, scarcity_penalized = _compute_scarcity_and_playback_stats(
            row_for_playback,
            hist_ctx,
            pb_ctx,
            mtf_sum,
            k_prior=float(cal_thr["k_prior"]),
            min_events=int(cal_thr["min_events"]),
            as_of_dt=as_of_dt,
            decision_ts_invalid=decision_ts_invalid,
        )
        vol_bp = _build_volume_breakpoint_payload(
            row,
            active_session=sess_u,
            chg=chg,
            thresholds=cal_thr,
            bars_seq=(bars_map or {}).get(sym),
        )
        is_rocket, is_rocket_if_thin = (
            _is_early_momentum_rocket(
                marked,
                px=px,
                dollar_vol=dollar_vol,
                spread_bps=spread_bps,
                chg=chg,
                tod_rvol=float(vol_bp["tod_rvol"]),
                bar_vol_ratio=float(vol_bp["bar_vol_ratio"]),
                vol_buildup=float(vol_bp["vol_buildup_ratio"]),
            )
            for marked in (row, row | {"adv_20": 1.0})
        )
        rocket_mtf_ok = bool(
            is_rocket
            and mtf_mega["aligned"]
            and px is not None
            and px >= 2.0
            and dollar_vol is not None
            and dollar_vol >= 2_000_000.0
            and (spread_bps is None or spread_bps <= 35.0)
        )

        disarm_reasons: list[str] = []
        if px is None or px < 2.0:
            disarm_reasons.append(f"PENNY_OR_INVALID_PRICE(${px or 0.0:.2f})")
        elif px < 5.0 and not rocket_mtf_ok:
            disarm_reasons.append(f"PENNY_OR_SUB5_UNVERIFIED(${px:.2f})")
        elif px < 10.0 and not is_rocket and (dollar_vol is None or dollar_vol < 10_000_000.0):
            disarm_reasons.append(f"SUB10_LOW_LIQUIDITY(${px:.2f})")
        if spread_bps is not None and spread_bps > 35.0:
            disarm_reasons.append(f"WIDE_SPREAD_NOISE({spread_bps:.1f}bps)")
        min_dvol = 2_000_000.0 if is_rocket else 5_000_000.0
        if dollar_vol is None or dollar_vol < min_dvol:
            disarm_reasons.append(f"ILLIQUID_DOLLAR_VOL(${(dollar_vol or 0.0) / 1e6:.2f}M)")
        if hist_tier == "NEGATIVE_PREWALL_EDGE":
            disarm_reasons.append("NEGATIVE_PREWALL_EDGE")
        for dr in dec.get("disarm_reasons") or ():
            dr_s = str(dr)
            if dr_s.startswith("LOW_DECISIVE_SCORE") and (rev_stage != "NONE" or rocket_mtf_ok):
                continue
            if dr_s.startswith("COUNTER_REGIME_NO_EDGE") and rev_stage == "AT_DECISIVE_REVERSAL":
                continue
            if dr_s not in disarm_reasons:
                disarm_reasons.append(dr_s)

        qual_tier = str(dec["symbol_quality_tier"])
        per_sym_qual = (
            1.00
            if qual_tier == "TIER_1_MEGA_FLAGSHIP_LIQUID"
            else (0.78 if qual_tier == "TIER_2_MID_INSTITUTIONAL_LIQUID" else 0.35)
        )
        dec_conf = float(dec["decisive_confidence_score"])
        mtf_boost = (
            12.0
            if mtf_mega["mega_trend_tier"] == "UNANIMOUS_5_OF_5_MEGA_TREND"
            else (7.0 if mtf_mega["mega_trend_tier"] == "STRONG_4_OF_5_MEGA_TREND" else 0.0)
        )
        pb_conf_pct = float(pb_stats["playback_confidence"]) * 100.0
        prox_score = float(rev_conv["reversal_proximity_score"])
        if rev_stage == "AT_DECISIVE_REVERSAL":
            conf_score = round(
                min(100.0, max(dec_conf, 0.45 * dec_conf + 0.35 * prox_score + 0.20 * pb_conf_pct)),
                2,
            )
            opp_track = "AT_DECISIVE_REVERSAL"
        elif rev_stage == "APPROACHING_REVERSAL_POINT":
            conf_score = round(
                min(100.0, max(55.0, 0.45 * dec_conf + 0.40 * prox_score + 0.15 * pb_conf_pct)),
                2,
            )
            opp_track = "APPROACHING_REVERSAL_POINT"
        else:
            conf_score = round(min(100.0, 0.72 * dec_conf + 0.28 * pb_conf_pct + mtf_boost), 2)
            opp_track = "EARLY_MOMENTUM_IGNITION"

        if (
            rev_stage == "NONE"
            and conf_score < 65.0
            and dec_conf < 65.0
            and not rocket_mtf_ok
            and not any(r.startswith("LOW_DECISIVE_SCORE") for r in disarm_reasons)
        ):
            disarm_reasons.append(f"LOW_DECISIVE_SCORE({dec_conf:.1f}<65)")

        edge_pts = (
            12.0
            if hist_tier == "PROVEN_POSITIVE_EDGE"
            else (6.0 if hist_tier == "MIXED_POSITIVE_WINRATE" else 2.0)
        )
        opp_qual_score = round(
            min(
                100.0,
                max(
                    0.0,
                    per_sym_qual * 55.0
                    + (15.0 if vol_bp["extreme_early_vol_breakpoint"] else 6.0)
                    + float(pb_stats["mtf_coverage_ratio"]) * 18.0
                    + edge_pts,
                ),
            ),
            2,
        )

        is_disarmed = bool(disarm_reasons)
        mtf_priority_mult = (
            1.12
            if mtf_mega["mega_trend_tier"] == "UNANIMOUS_5_OF_5_MEGA_TREND"
            else (1.05 if mtf_mega["mega_trend_tier"] == "STRONG_4_OF_5_MEGA_TREND" else 0.94)
        )
        raw_prod = max(
            1e-6,
            (conf_score / 100.0)
            * (opp_qual_score / 100.0)
            * per_sym_qual
            * credibility
            * mtf_priority_mult,
        )
        if is_disarmed:
            conf_tier = "DISARMED_FALSE_ALARM"
            grand_score = round(min(49.0, (raw_prod**0.55) * 60.0), 2)
        else:
            conf_tier = (
                "DECISIVE_TIER_S"
                if conf_score >= 85.0
                else ("CONFIDENT_TIER_A" if conf_score >= 70.0 else "APPROACHING_WATCH")
            )
            grand_score = round(min(100.0, max(0.0, (raw_prod**0.55) * 100.0)), 2)

        ex_raw = str(row.get("exchange") or row.get("tv_exchange") or "NASDAQ").strip().upper()
        tv_ex = _TV_EXCHANGE_MAP.get(ex_raw, "NASDAQ")
        raw_tv = str(row.get("tv_symbol") or "").strip().upper()
        tv_sym = raw_tv if ":" in raw_tv else f"{tv_ex}:{sym}"

        auto_lev = _build_auto_leverage_plan(
            sym,
            side=eff_side,
            active_session=sess_u,
            macro_regime=macro_regime,
            quality_tier=qual_tier,
            confidence_score=conf_score,
            opportunity_quality_score=opp_qual_score,
            scarcity_penalized=scarcity_penalized or is_disarmed,
            extreme_early_vol_breakpoint=bool(vol_bp["extreme_early_vol_breakpoint"]),
            reversal_stage=rev_stage,
            reconcile_confidence=float(rev_conv["reconcile_confidence"]),
            sync_state=sync_state,
            max_lev_conf_min=float(cal_thr["max_leverage_confidence_min"]),
            max_lev_qual_min=float(cal_thr["max_leverage_quality_min"]),
        )
        lossless_prot = _build_lossless_protection_payload(
            sym,
            px=eff_px,
            side=eff_side,
            active_session=sess_u,
            natr_pct=_safe_finite(row.get("natr_pct")) or 0.015,
            spread_bps=spread_bps,
            calibrated_min_trail=_safe_finite(
                row.get("min_trailing_pct") or hist_ctx.get("calibrated_min_trailing_pct")
            ),
        )

        lossless_1000rpm = _build_lossless_1000rpm_plan(
            early_momentum_rocket=is_rocket,
            rev_stage=rev_stage,
            qual_tier=qual_tier,
            maybe_thin=is_rocket_if_thin and row.get("adv_20_status") == "NOT_ARRIVED",
        )
        in_landscape = (
            not is_disarmed
            and px is not None
            and px >= 2.0
            and dollar_vol is not None
            and dollar_vol >= 2_000_000.0
            and (spread_bps is None or spread_bps <= 35.0)
            and (
                is_rocket
                or bool(vol_bp["extreme_early_vol_breakpoint"])
                or float(vol_bp["tod_rvol"]) >= 2.5
                or abs(chg) >= 5.0
            )
        )
        in_high_liq_mid_large = (
            not is_disarmed
            and not is_rocket
            and px is not None
            and px >= 10.0
            and dollar_vol is not None
            and dollar_vol >= 25_000_000.0
            and (spread_bps is None or spread_bps <= 18.0)
            and qual_tier in {"TIER_1_MEGA_FLAGSHIP_LIQUID", "TIER_2_MID_INSTITUTIONAL_LIQUID"}
        )
        memberships: list[str] = []
        if not is_disarmed:
            if mtf_mega["aligned"]:
                memberships.append("mega_trend_mtf_unanimous")
            if in_landscape:
                memberships.append("landscape_extreme_movers")
            if in_high_liq_mid_large:
                memberships.append("lossless_high_liq_mid_large_caps")
            track_key = opp_track.lower()
            if track_key not in memberships:
                memberships.append(track_key)

        hist_win_rate = _safe_finite(
            hist_ctx.get("historical_win_rate")
            if hist_ctx.get("historical_win_rate") is not None
            else row_for_playback.get("historical_win_rate")
        )
        hist_profit_factor = _safe_finite(
            hist_ctx.get("historical_profit_factor")
            if hist_ctx.get("historical_profit_factor") is not None
            else row_for_playback.get("historical_profit_factor")
        )
        hist_sharpe = _safe_finite(
            hist_ctx.get("historical_sharpe")
            if hist_ctx.get("historical_sharpe") is not None
            else row_for_playback.get("historical_sharpe")
        )
        raw_hist_tc = (
            hist_ctx.get("historical_trade_count")
            if hist_ctx.get("historical_trade_count") is not None
            else row_for_playback.get("historical_trade_count")
        )
        hist_trade_count: int | None = None
        if raw_hist_tc is not None and not isinstance(raw_hist_tc, bool):
            htc_f = _safe_finite(raw_hist_tc)
            if htc_f is not None and htc_f >= 0.0:
                hist_trade_count = int(htc_f)

        entry_obj: dict[str, Any] = {
            "grand_rank": None,
            **{k: row[k] for k in _SESSION_FIELDS if k in row},
            **feedback_policy_fields(dec),
            "symbol": sym,
            "tv_symbol": tv_sym,
            "exchange": tv_ex,
            "side": eff_side,
            "opportunity_track": opp_track,
            "grand_rank_score": grand_score,
            "confidence_score": conf_score,
            "confidence_tier": conf_tier,
            "opportunity_quality_score": opp_qual_score,
            "symbol_quality_tier": qual_tier,
            "historical_edge_tier": hist_tier,
            "historical_win_rate": (round(hist_win_rate, 4) if hist_win_rate is not None else None),
            "historical_profit_factor": (
                round(hist_profit_factor, 4) if hist_profit_factor is not None else None
            ),
            "historical_sharpe": round(hist_sharpe, 3) if hist_sharpe is not None else None,
            "historical_trade_count": hist_trade_count,
            "mtf_mega_trend": mtf_mega,
            "mtf_bar_inventory": _build_entry_bar_inventory(
                sym,
                row,
                mtf_sum,
                (bars_map or {}).get(sym),
                scan_id=bar_scan_id,
                as_of_utc=gen_iso,
            ),
            "list_memberships": memberships,
            "early_momentum_rocket": is_rocket,
            "lossless_1000rpm_plan": lossless_1000rpm,
            "playback_scarcity": pb_stats,
            "volume_breakpoint": (vol_bp | {"tod_rvol": None})
            if "volume_source" in row and active_session in {"OVERNIGHT", "PRE_MARKET"}
            else vol_bp,
            "reversal_convergence": rev_conv,
            "auto_leverage_plan": auto_lev,
            "lossless_protection": lossless_prot,
            "h128_detpregate": eff_h128_by_sym.get(sym),
            **(
                {"sec_flag": str(eff_h128_by_sym[sym]["sec_flag"])}
                if (
                    sym in eff_h128_by_sym
                    and str(eff_h128_by_sym[sym].get("sec_flag") or "NONE").upper() != "NONE"
                )
                else {}
            ),
            **(
                {"dilution_risk_flag": True}
                if (
                    row.get("dilution_risk_flag") is True
                    or (
                        isinstance(row.get("fundamental_quality"), Mapping)
                        and row["fundamental_quality"].get("dilution_risk_flag") is True
                    )
                )
                else {}
            ),
            **(
                {"sec_filing_ts_utc": str(raw_sec_ts).strip()}
                if isinstance(
                    (
                        raw_sec_ts := (
                            row.get("sec_filing_ts_utc")
                            or row.get("sec_accepted_at_utc")
                            or row.get("filed_at_utc")
                        )
                    ),
                    str,
                )
                and raw_sec_ts.strip()
                else {}
            ),
            "disarm_reasons": disarm_reasons,
            "_sort_spread": spread_bps if spread_bps is not None else 999.0,
            "_sort_dvol": dollar_vol or 0.0,
            "_in_landscape": in_landscape,
            "_in_high_liq_mid_large": in_high_liq_mid_large,
        }
        if isinstance(_entry_bar_slots(row), Mapping):
            # The producer's own slot records travel with the row so a reader can verify them.
            entry_obj["mtf_bar_slots"] = _entry_bar_slots(row)
        if is_disarmed:
            disarmed_pool.append(entry_obj)
        else:
            ranked_pool.append(entry_obj)

    def _sort_key(r: Mapping[str, Any]) -> tuple[float, float, float, float, str]:
        return (
            -float(r["grand_rank_score"]),
            -float(r["confidence_score"]),
            float(r["_sort_spread"]),
            -float(r["_sort_dvol"]),
            str(r["symbol"]),
        )

    ranked_pool.sort(key=_sort_key)
    disarmed_pool.sort(key=_sort_key)

    def _clean(rec: dict[str, Any], rank_idx: int | None) -> dict[str, Any]:
        out = {k: v for k, v in rec.items() if not k.startswith("_")}
        if natr_by_symbol is not None:
            out.update(_row_natr(out, natr_by_symbol))
        out["grand_rank"] = rank_idx
        out[SCAN_CODE_DIGEST_FIELD] = eff_scan_code_digest
        return out

    limit = max(1, int(top_n))
    top_candidates = [_clean(r, idx) for idx, r in enumerate(ranked_pool[:limit], 1)]
    all_ranked = [_clean(r, idx) for idx, r in enumerate(ranked_pool, 1)]
    disarmed_cap = max(0, int(max_disarmed_candidates))
    explicit_disarmed = [
        r for r in disarmed_pool if str(r.get("symbol") or "") in explicit_candidate_syms
    ]
    other_disarmed = [
        r for r in disarmed_pool if str(r.get("symbol") or "") not in explicit_candidate_syms
    ]
    selected_disarmed = [*explicit_disarmed, *other_disarmed[:disarmed_cap]]
    disarmed_candidates = [_clean(r, None) for r in selected_disarmed]
    all_disarmed_symbols = sorted(
        {
            *(str(r.get("symbol") or "").strip().upper() for r in disarmed_pool if r.get("symbol")),
            *(s.strip().upper() for s in disarmed_skipped_symbols if s.strip()),
        }
    )
    total_disarmed_count = len(all_disarmed_symbols)

    mega_trend_unanimous = sorted(
        [r for r in all_ranked if bool(r["mtf_mega_trend"].get("aligned"))],
        key=lambda r: (
            -int(r["mtf_mega_trend"].get("aligned_intervals_count") or 0),
            -float(r["grand_rank_score"]),
            str(r["symbol"]),
        ),
    )
    # The first rank a symbol has in the full ranking, looked up once instead of per item.
    rank_by_sym: dict[str, Any] = {}
    for ranked_row in all_ranked:
        rank_by_sym.setdefault(ranked_row["symbol"], ranked_row["grand_rank"])
    landscape_extreme_movers = [
        _clean(r, r_idx)
        for r_idx, r in enumerate(
            [item for item in ranked_pool if bool(item.get("_in_landscape"))], 1
        )
    ]
    for item in landscape_extreme_movers:
        item["grand_rank"] = rank_by_sym.get(item["symbol"], item["grand_rank"])
    lossless_high_liq_mid_large_caps = [
        _clean(r, r_idx)
        for r_idx, r in enumerate(
            [item for item in ranked_pool if bool(item.get("_in_high_liq_mid_large"))], 1
        )
    ]
    for item in lossless_high_liq_mid_large_caps:
        item["grand_rank"] = rank_by_sym.get(item["symbol"], item["grand_rank"])

    tracks = {
        "mega_trend_mtf_unanimous": mega_trend_unanimous,
        "early_momentum_ignition": [
            r for r in all_ranked if r["opportunity_track"] == "EARLY_MOMENTUM_IGNITION"
        ],
        "at_decisive_reversal": [
            r for r in all_ranked if r["opportunity_track"] == "AT_DECISIVE_REVERSAL"
        ],
        "approaching_reversal_point": [
            r for r in all_ranked if r["opportunity_track"] == "APPROACHING_REVERSAL_POINT"
        ],
    }

    # Ensure h128_detpregate_summary aligns with the exact published symbol universe
    # (for both direct ranking and precomputed production scan paths).
    published_rows = [
        *top_candidates,
        *landscape_extreme_movers,
        *lossless_high_liq_mid_large_caps,
        *disarmed_candidates,
        *(r for trows in tracks.values() for r in trows),
    ]
    published_syms = {str(r["symbol"]).strip().upper() for r in published_rows if r.get("symbol")}
    if published_syms != set(eff_h128_by_sym) or int(
        eff_h128_summary.get("evaluated_count", -1)
    ) != len(published_syms):
        pub_snap = (
            {k: v for k, v in snap_meta.items() if str(k).strip().upper() in published_syms}
            if isinstance(snap_meta, Mapping)
            else None
        )
        eff_h128_by_sym, eff_h128_summary = evaluate_nms_cross_section_h128_pregate(
            candidates=[merged[s] for s in sorted(published_syms) if s in merged],
            snap_meta=pub_snap,
            bars_map=bars_map,
            as_of_utc=gen_iso,
            session_bucket=sess_u,
            scan_code_digest=eff_scan_code_digest,
        )
        for pub_r in published_rows:
            psym = str(pub_r.get("symbol") or "").strip().upper()
            if psym in eff_h128_by_sym:
                pub_r["h128_detpregate"] = eff_h128_by_sym[psym]

    doc: dict[str, Any] = {
        "schema_version": GRAND_MARKET_RANKING_SCHEMA_VERSION,
        "generated_at_utc": gen_iso,
        SCAN_CODE_DIGEST_FIELD: eff_scan_code_digest,
        "ranking_contract_version": RANKING_CONTRACT_VERSION,
        "scan_clock_evidence": eff_scan_clock_evidence,
        "calibration_gate": _evaluate_scanner_calibration_gate(
            calibration_pin=calibration_pin,
            calibration_raw_bytes=calibration_raw_bytes,
            calibration_pin_path=calibration_pin_path,
            calibration_expected_sha256=calibration_expected_sha256,
            calibration_expected_cohort_ids_by_side=calibration_expected_cohort_ids_by_side,
            as_of_utc=gen_iso,
            allow_rolling_postwall=calibration_allow_rolling_postwall,
            allow_env=False,
        ),
        "active_session": sess_u,
        "macro_regime": int(macro_regime),
        "universe_scanned": max(int(universe_scanned), len(merged)),
        "paper_only": True,
        "live_execution_enabled": False,
        "risk_kernel_sha256": RISK_KERNEL_SHA256,
        "h128_detpregate_schema_version": H128_DETPREGATE_PROJECTION_SCHEMA,
        "h128_detpregate_summary": eff_h128_summary,
        "summary": {
            "total_candidates": len(merged),
            "top_ranked_count": len(top_candidates),
            "mega_trend_unanimous_count": len(mega_trend_unanimous),
            "landscape_extreme_movers_count": len(landscape_extreme_movers),
            "lossless_high_liq_mid_large_caps_count": len(lossless_high_liq_mid_large_caps),
            "early_momentum_count": len(tracks["early_momentum_ignition"]),
            "at_reversal_count": len(tracks["at_decisive_reversal"]),
            "approaching_reversal_count": len(tracks["approaching_reversal_point"]),
            "extreme_vol_max_leverage_eligible_count": sum(
                1 for r in all_ranked if bool(r["auto_leverage_plan"].get("max_leverage_eligible"))
            ),
            "disarmed_count": total_disarmed_count,
            "disarmed_quarantine_count": total_disarmed_count,
            "disarmed_candidates_returned": len(disarmed_candidates),
            "primary_focus_symbol": top_candidates[0]["symbol"] if top_candidates else None,
        },
        "top_candidates": top_candidates,
        "landscape_extreme_movers": landscape_extreme_movers,
        "lossless_high_liq_mid_large_caps": lossless_high_liq_mid_large_caps,
        "tracks": tracks,
        "disarmed_symbols": all_disarmed_symbols,
        "disarmed_candidates": disarmed_candidates,
    }
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = output_path.with_name(f".{output_path.name}.{os.getpid()}.tmp")
        shared = (
            _shared_scan_copy(doc) if environment == "PAPER" or paper_feedback_reporting else doc
        )
        tmp.write_text(json.dumps(shared, indent=2) + "\n", encoding="utf-8")
        tmp.replace(output_path)
        if observer:
            observer.visible["ranking"] = datetime.now(UTC).isoformat()
    return doc


def build_live_lane_preset_bundle(
    scan_doc: Mapping[str, Any],
    *,
    lanes: Mapping[str, Any] | None = None,
    output_path: Path | None = None,
    tca_allows_entry: bool = True,
    playback_manifest_dir: Path | None = None,
) -> dict[str, Any]:
    """Build deterministic `live_lane_order_preset_bundle.json` bridging Paper <-> TV <-> FINOS."""
    from tier0_sota.live.paper_farm import (
        ALPACA_LANE_PROFILES,
        build_symbol_24x5_session_presets,
        compute_fast_reverse_trigger,
        compute_symbol_min_trailing_pct,
        preferred_situation_lane_order,
        resolve_alpaca_paper_venue_profile,
        select_short_or_inverse_fallback,
    )

    alpaca_venue_profile, alpaca_max_rpm = resolve_alpaca_paper_venue_profile()
    lane_map: Mapping[str, Any] = ALPACA_LANE_PROFILES if lanes is None else lanes
    macro = dict(scan_doc.get("macro_regime") or {})
    macro_regime = int(macro.get("regime", 0))
    mtf_sync_doc = (
        dict(scan_doc["market_indicator_mtf_sync"])
        if isinstance(scan_doc.get("market_indicator_mtf_sync"), Mapping)
        else {}
    )
    eff_manifest_dir = playback_manifest_dir or (
        output_path.parent if output_path is not None else None
    )
    bundle_be_bps_map = (
        {
            s: resolve_session_be_plus_fee_bps(eff_manifest_dir, s, default_bps=Decimal("10"))
            for s in ("PRE_MARKET", "RTH", "AFTER_HOURS", "OVERNIGHT")
        }
        if eff_manifest_dir is not None
        else None
    )
    bundle_as_of = scan_doc.get("generated_at_utc")
    if playback_manifest_dir is not None:
        playback_lookup = _load_persymbol_mtf_playback_lookup(
            playback_manifest_dir, as_of_utc=bundle_as_of
        )
    elif (
        output_path is not None
        and (output_path.parent / DEFAULT_PERSYMBOL_MTF_PLAYBACK_FILENAME).is_file()
    ):
        playback_lookup = _load_persymbol_mtf_playback_lookup(
            output_path.parent, as_of_utc=bundle_as_of
        )
    elif output_path is None:
        playback_lookup = _load_persymbol_mtf_playback_lookup(as_of_utc=bundle_as_of)
    else:
        playback_lookup = {}
    entries = [e for e in (scan_doc.get("entries") or ()) if isinstance(e, Mapping)]
    active_session = str(entries[0].get("session") if entries else "CLOSED").strip().upper()
    top_symbols: list[dict[str, Any]] = []

    for row in entries:
        sym = str(row.get("symbol") or "").strip().upper()
        if not sym:
            continue
        sess = str(row.get("session") or active_session or "CLOSED").strip().upper()
        natr_raw = row.get("natr_pct")
        natr_d = Decimal(str(natr_raw)) if natr_raw is not None else Decimal("0.015")
        rvol_raw = row.get("rvol_normalized")
        sched_name, sp_map = eng.select_pooled_trailing_schedule(natr_d)
        prof = eng.get_session_protection_profile(sess, sp_map)
        route = select_short_or_inverse_fallback(
            sym, market_regime=macro_regime, borrow_meta=dict(row), session=sess
        )
        origin = route[2] if route else ""
        routed_side: rk.Side = (
            route[1] if route else ("SHORT" if row.get("side") == "SELL" else "LONG")
        )

        order = preferred_situation_lane_order(
            origin=origin, natr_pct=natr_raw, rvol_normalized=rvol_raw
        )
        lane_account: str | None = None
        lane_id: str | None = None
        for acct in (*order, *(k for k in lane_map if k not in order)):
            candidate = lane_map.get(acct)
            if candidate is None:
                continue
            breaker = getattr(candidate, "breaker", None)
            allows_fn = getattr(candidate, "daily_breaker_allows_entry", None)
            if callable(allows_fn):
                if not allows_fn():
                    continue
            elif breaker is not None and not breaker.allow_entry():
                continue
            lane_account = acct
            if isinstance(candidate, Mapping):
                lane_id = str(candidate.get("lane_id") or acct)
            else:
                lane_id = str(getattr(candidate, "profile", {}).get("lane_id") or acct)
            break

        watch_tier = str(row.get("watch_tier") or "")
        entry_eligible = False
        entry_hold_reason: str | None = None
        if sess == "CLOSED":
            entry_hold_reason = "SESSION_CLOSED"
        elif not tca_allows_entry:
            entry_hold_reason = "TCA_RECALIBRATION_REQUIRED"
        elif row.get("extreme_mover_eligible") is not True:
            if watch_tier == "PREMARKET_IGNITION":
                entry_hold_reason = "PREMARKET_EARLY_IGNITION_WATCH"
            elif watch_tier == "UV_DARKPOOL_BUILDUP":
                entry_hold_reason = "UV_DARKPOOL_EARLY_BUILDUP"
            elif watch_tier == "TECHNICAL_BREAKOUT_LEADER":
                entry_hold_reason = "TECHNICAL_BREAKOUT_EARLY_BUILDUP"
            else:
                mv_abs = abs(_f(row.get("session_move_pct"), 0.0))
                entry_hold_reason = (
                    "LOW_RVOL_NOT_EXTREME" if mv_abs >= 3.5 else "LOW_MOVE_NOT_EXTREME"
                )
        elif lane_account is None:
            entry_hold_reason = "DAILY_DRAWDOWN_BREAKER_TRIPPED"
        elif route is None:
            entry_hold_reason = "MACRO_REGIME_NEUTRAL"
        else:
            entry_eligible = True

        px_val = _f(row.get("last_price"), 0.0)
        ref_px_val = px_val if px_val > 0.0 else _f(row.get("prior_close"), 0.0)
        be_plus_fee_px: float | None = None
        fast_sell_rev_trigger: float | None = None
        min_trail_d = Decimal(str(prof.min_trail_pct))
        session_presets: dict[str, dict[str, Any]] = {}
        bundle_arch = (
            str(
                row.get("potential_category")
                or row.get("setup_archetype")
                or "EARLY_EP_MOMENTUM_BURST"
            )
            .strip()
            .upper()
            or "EARLY_EP_MOMENTUM_BURST"
        )
        if ref_px_val > 0.0:
            px_d = Decimal(f"{ref_px_val:.4f}")
            cal_trail = row.get("min_trailing_pct")
            row_spread = row.get("spread_bps")
            min_trail_d = compute_symbol_min_trailing_pct(
                price=px_d,
                natr_pct=natr_d,
                session=sess,
                spread_bps=row_spread,
                calibrated_min_trailing_pct=cal_trail,
                symbol=sym,
                side=routed_side,
                archetype=bundle_arch,
                venue_profile=alpaca_venue_profile,
            )
            be_bps = resolve_session_be_plus_fee_bps(
                eff_manifest_dir, sess, default_bps=Decimal("10")
            )
            be_off = be_bps / Decimal("10000")
            be_mult = (Decimal("1") + be_off) if routed_side == "LONG" else (Decimal("1") - be_off)
            be_plus_fee_px = float(
                rk.quantize_rule_612(
                    max(rk.TICK_SUB_DOLLAR, px_d * be_mult), side=routed_side, is_stop=True
                )
            )
            fast_sell_rev_trigger = float(
                compute_fast_reverse_trigger(px_d, routed_side, min_trail_d)
            )
            session_presets = build_symbol_24x5_session_presets(
                symbol=sym,
                side=routed_side,
                ref_price=px_d,
                natr_pct=natr_d,
                spread_bps=row_spread,
                calibrated_min_trailing_pct=cal_trail,
                archetype=bundle_arch,
                alpaca_venue_profile=alpaca_venue_profile,
                alpaca_max_rpm=alpaca_max_rpm,
                be_plus_fee_bps_by_session=bundle_be_bps_map,
            )

        bundle_as_of_dt = _parse_utc_iso_opt(bundle_as_of) if bundle_as_of is not None else None
        bundle_ts_invalid = bundle_as_of is not None and bundle_as_of_dt is None
        raw_pb_ctx = playback_lookup.get(sym)
        pb_row_ctx = _filter_playback_mapping_as_of(
            raw_pb_ctx,
            bundle_as_of_dt,
            decision_ts_invalid=bundle_ts_invalid,
            keep_non_playback=False,
            require_provenance=True,
        )
        raw_hist_ctx = (
            dict(row["historical_context"])
            if isinstance(row.get("historical_context"), Mapping)
            else {}
        )
        filtered_hist_ctx = _filter_playback_mapping_as_of(
            raw_hist_ctx,
            bundle_as_of_dt,
            decision_ts_invalid=bundle_ts_invalid,
            keep_non_playback=True,
        )
        merged_hist_ctx = pb_row_ctx | filtered_hist_ctx
        raw_mtf_sum = (
            dict(row["mtf_summary"]) if isinstance(row.get("mtf_summary"), Mapping) else {}
        )
        row_pb_filtered = _strip_derived_playback_enrichment_fields(
            _filter_playback_mapping_as_of(
                row,
                bundle_as_of_dt,
                decision_ts_invalid=bundle_ts_invalid,
                keep_non_playback=True,
            )
        )
        hist_rejected = _is_playback_mapping_rejected_as_of(
            raw_hist_ctx, bundle_as_of_dt, decision_ts_invalid=bundle_ts_invalid
        )
        pb_rejected = _is_playback_mapping_rejected_as_of(
            raw_pb_ctx,
            bundle_as_of_dt,
            decision_ts_invalid=bundle_ts_invalid,
            require_provenance=True,
        )
        row_rejected = _is_playback_mapping_rejected_as_of(
            row, bundle_as_of_dt, decision_ts_invalid=bundle_ts_invalid
        )
        prewall_replay_bundle = (
            not bundle_ts_invalid
            and bundle_as_of_dt is not None
            and bundle_as_of_dt.date().isoformat() <= PREWALL_PIT_WALL_DATE
        )
        playback_cutoff_rejected = bundle_ts_invalid or hist_rejected or pb_rejected or row_rejected
        flat_playback_provenance_ok = _has_independent_flat_playback_provenance_as_of(
            row, bundle_as_of_dt, decision_ts_invalid=bundle_ts_invalid
        )
        # Never treat a candidate row's own earlier bar close or generic generated_at_utc/as_of_utc
        # as provenance for flat playback stats or enrichment fields; preserve raw flat playback
        # inputs during pre-wall replay ONLY when they carry independent cutoff-validated close &
        # playback-provenanced publication timestamps.
        if playback_cutoff_rejected or (prewall_replay_bundle and not flat_playback_provenance_ok):
            row_pb_filtered = _strip_rejected_playback_fields(row_pb_filtered)
        if bundle_ts_invalid or hist_rejected:
            filtered_hist_ctx = _strip_rejected_playback_fields(filtered_hist_ctx)
            merged_hist_ctx = pb_row_ctx | filtered_hist_ctx
        validated_bundle_tier = _resolve_cutoff_validated_historical_tier(
            row=row,
            row_for_playback=row_pb_filtered,
            raw_hist_ctx=raw_hist_ctx,
            hist_ctx=filtered_hist_ctx,
            raw_pb_ctx=raw_pb_ctx,
            pb_ctx=pb_row_ctx,
            mtf_sum=raw_mtf_sum,
            as_of_dt=bundle_as_of_dt,
            decision_ts_invalid=bundle_ts_invalid,
        )
        if validated_bundle_tier == "NEGATIVE_PREWALL_EDGE":
            merged_hist_ctx["historical_edge_tier"] = "NEGATIVE_PREWALL_EDGE"
        if raw_mtf_sum:
            raw_mtf_sum["historical_edge_tier"] = validated_bundle_tier
        opp_fields = _compute_first_hint_opportunity_enrichment(
            sym=sym,
            side="BUY" if routed_side == "LONG" else "SELL",
            row=row_pb_filtered,
            hist_ctx=merged_hist_ctx,
            hist_edge_entry=pb_row_ctx,
            mtf_sum=raw_mtf_sum,
            market_indicator_mtf_sync=mtf_sync_doc,
            chg=_f(row.get("daily_change_pct", row.get("session_move_pct")), 0.0),
            dollar_vol=max(0.0, _f(row.get("dollar_vol"), 0.0)),
            spread_bps=_safe_finite(row.get("spread_bps")),
            tod_rvol=_safe_finite(
                row.get("tod_rvol") if row.get("tod_rvol") is not None else rvol_raw
            ),
            vol_buildup=_safe_finite(row.get("vol_buildup_ratio")),
            mtf_score=_safe_finite(raw_mtf_sum.get("mtf_alignment_score")),
            hist_tier=validated_bundle_tier,
            sync_state=str(
                raw_mtf_sum.get("mtf_sync_state") or mtf_sync_doc.get("mtf_sync_state") or "UNKNOWN"
            ),
        )

        top_symbols.append(
            {
                "symbol": sym,
                "exchange": row.get("exchange"),
                "rank": row.get("rank"),
                "watch_tier": watch_tier or None,
                "potential_category": row.get("potential_category"),
                "technical_alignment_score": row.get("technical_alignment_score"),
                "early_ignition_detected": bool(row.get("early_ignition_detected")),
                "premarket_ignition": bool(row.get("premarket_ignition")),
                "sudden_volume_surge": bool(row.get("sudden_volume_surge")),
                "tuning_run_id": row.get("tuning_run_id"),
                "calibrated_category": row.get("calibrated_category"),
                "setup_archetype": row.get("setup_archetype"),
                "lane_account": lane_account,
                "lane_id": lane_id,
                "venue_profile": alpaca_venue_profile,
                "side": routed_side,
                "origin": origin or None,
                "entry_eligible": entry_eligible,
                "entry_hold_reason": entry_hold_reason,
                "last_price": row.get("last_price"),
                "session_move_pct": row.get("session_move_pct"),
                "rvol_normalized": rvol_raw,
                "trailing_schedule": sched_name,
                "min_trailing_pct": float(min_trail_d),
                "order_mode": prof.order_mode,
                "collar_bps": float(prof.limit_collar_bps),
                "stop_price": row.get("initial_stop_px"),
                "prior_close": row.get("prior_close"),
                **{key: value for key, value in row.items() if key.startswith("ssr_")},
                "ssr_active": bool(row.get("ssr_active")),
                "ssr_carried_over_t1": bool(row.get("ssr_carried_over_t1")),
                "ssr_active_until_date": row.get("ssr_active_until_date"),
                "annual_borrow_rate": row.get("annual_borrow_rate"),
                "darkpool_trf_ratio": row.get("darkpool_trf_ratio"),
                "trf_block_ratio": row.get("trf_block_ratio"),
                "trf_block_count": int(
                    row.get("trf_block_count", row.get("darkpool_block_count") or 0)
                ),
                "darkpool_block_count": int(row.get("darkpool_block_count") or 0),
                "trf_block_notional_usd": row.get("trf_block_notional_usd"),
                "lit_iso_sweep_ratio": row.get("lit_iso_sweep_ratio"),
                "darkpool_trf_source": row.get("darkpool_trf_source"),
                "vol_buildup_ratio": row.get("vol_buildup_ratio"),
                "vol_ramp_bars": int(row.get("vol_ramp_bars") or 0),
                "unusual_volume_buildup": bool(row.get("unusual_volume_buildup")),
                "hidden_volume_ratio": row.get("hidden_volume_ratio"),
                "peak_confirmed": bool(row.get("peak_confirmed")),
                "oversold_climax_confirmed": bool(row.get("oversold_climax_confirmed")),
                "avwap_reclaim": bool(row.get("avwap_reclaim")),
                "reversal_confirmed": bool(
                    row.get("reversal_confirmed")
                    or row.get("peak_confirmed")
                    or row.get("oversold_climax_confirmed")
                ),
                "setup_signal": row.get("setup_signal") or row.get("potential_category"),
                "liquidity_tier": row.get("liquidity_tier"),
                "avwap_price": row.get("avwap_price"),
                "avwap_dist_pct": row.get("avwap_dist_pct"),
                "session_vwap": row.get("session_vwap"),
                "vwap_anchor_kind": row.get("vwap_anchor_kind"),
                "is_true_anchored_vwap": row.get("is_true_anchored_vwap"),
                "entry_trigger_price": row.get("entry_trigger_price"),
                "avwap_trigger_price": row.get("avwap_trigger_price"),
                "reversal_trigger_price": row.get("reversal_trigger_price"),
                "technicals": row.get("technicals"),
                "early_detection": row.get("early_detection"),
                "uoa_vol_oi_ratio": row.get("uoa_vol_oi_ratio"),
                "uoa_call_put_ratio": row.get("uoa_call_put_ratio"),
                "net_dealer_gex_usd": row.get("net_dealer_gex_usd"),
                "iv_skew_25d": row.get("iv_skew_25d"),
                "uoa_active": bool(row.get("uoa_active")),
                "catalyst_news_24h_count": int(row.get("catalyst_news_24h_count") or 0),
                "latest_catalyst_utc": row.get("latest_catalyst_utc"),
                "corp_action_flag": row.get("corp_action_flag"),
                "sec_catalyst_score": _f(row.get("sec_catalyst_score"), 0.0),
                "sec_catalyst_summary": row.get("sec_catalyst_summary"),
                "multifeed_conviction_boost": _f(row.get("multifeed_conviction_boost"), 0.0),
                "multifeed_signals_summary": (
                    dict(row["multifeed_signals_summary"])
                    if isinstance(row.get("multifeed_signals_summary"), Mapping)
                    else {}
                ),
                "mtf_summary": raw_mtf_sum,
                "historical_context": merged_hist_ctx,
                **opp_fields,
                "shortable": bool(row.get("shortable")),
                "easy_to_borrow": bool(row.get("easy_to_borrow")),
                "lossless_trailing": {
                    "trailing_schedule": sched_name,
                    "initial_max_loss_pct": float(prof.initial_max_loss_pct),
                    "min_trailing_pct": float(min_trail_d),
                    "be_plus_fee_price": be_plus_fee_px,
                    "order_mode": prof.order_mode,
                    "collar_bps": float(prof.limit_collar_bps),
                    "synthetic_stop_ratchet": True,
                },
                "session_order_presets": session_presets,
                "fast_sell_non_noise_reverse_trigger": fast_sell_rev_trigger,
                "auto_reverse_flatten_first": True,
                "auto_reentry": True,
                "reentry_cooldown_secs": 60,
            }
        )

    bundle = {
        "schema_version": "tier0.live-lane-preset-bundle.v1",
        "generated_at_utc": scan_doc.get("generated_at_utc") or datetime.now(UTC).isoformat(),
        "paper_only": True,
        "live_execution_enabled": False,
        "venue_profile": alpaca_venue_profile,
        "alpaca_per_lane_max_rpm": alpaca_max_rpm,
        "session": active_session,
        "macro_regime": macro,
        "market_indicator_mtf_sync": (
            dict(scan_doc["market_indicator_mtf_sync"])
            if isinstance(scan_doc.get("market_indicator_mtf_sync"), Mapping)
            else {}
        ),
        "historical_manifest_provenance": (
            dict(scan_doc["historical_manifest_provenance"])
            if isinstance(scan_doc.get("historical_manifest_provenance"), Mapping)
            else {}
        ),
        "tca_calibration_ok": bool(tca_allows_entry),
        "top_potential_symbols": top_symbols,
    }
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = output_path.with_name(f".{output_path.name}.{os.getpid()}.tmp")
        tmp.write_text(json.dumps(bundle, indent=2) + "\n", encoding="utf-8")
        tmp.replace(output_path)
    return bundle


def blend_scanner_entries_with_conviction(
    scanner_entries: Sequence[Mapping[str, Any]],
    conviction_signals: Sequence[Any],
    *,
    research_weight: Decimal = Decimal("0.40"),
    scanner_weight: Decimal = Decimal("0.60"),
    top_k: int = 15,
    enforce_prewall: bool = True,
    prefer_etf_proxy: bool = True,
    catalyst_factors: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Fuse live scanner entries with PIT-validated research conviction via conviction.py."""
    from tier0_sota.catalysts import PrePlannedCatalystFactorV1
    from tier0_sota.conviction import (
        ConvictionSignalInput,
        rank_conviction_universe,
        to_tv_watchlist_conviction_overlay,
    )

    cf_by_sym: dict[str, PrePlannedCatalystFactorV1] = {}
    for entry in scanner_entries:
        if isinstance(entry, Mapping) and entry.get("symbol") and entry.get("catalyst_factor"):
            sym_k = str(entry["symbol"]).strip().upper()
            raw_cf = entry["catalyst_factor"]
            cf_obj = (
                raw_cf
                if isinstance(raw_cf, PrePlannedCatalystFactorV1)
                else PrePlannedCatalystFactorV1.model_validate(raw_cf)
            )
            if cf_obj.symbol not in (sym_k, "*"):
                raise ValueError(
                    f"Catalyst factor symbol {cf_obj.symbol!r} does not match "
                    f"entry symbol {sym_k!r}"
                )
            cf_by_sym[sym_k] = cf_obj
    if catalyst_factors is not None:
        for raw_sym, raw_cf in catalyst_factors.items():
            if raw_cf is None:
                continue
            sym_k = str(raw_sym).strip().upper()
            cf_obj = (
                raw_cf
                if isinstance(raw_cf, PrePlannedCatalystFactorV1)
                else PrePlannedCatalystFactorV1.model_validate(raw_cf)
            )
            if cf_obj.symbol not in (sym_k, "*"):
                raise ValueError(
                    f"Catalyst factor symbol {cf_obj.symbol!r} does not match key symbol {sym_k!r}"
                )
            cf_by_sym[sym_k] = cf_obj

    validated: list[ConvictionSignalInput] = []
    for raw_sig in conviction_signals:
        sig = (
            raw_sig
            if isinstance(raw_sig, ConvictionSignalInput)
            else ConvictionSignalInput.model_validate(raw_sig)
        )
        if sig.catalyst_factor is None:
            cf_match = cf_by_sym.get(sig.symbol) or cf_by_sym.get("*")
            if cf_match is not None:
                sig = ConvictionSignalInput.model_validate(
                    sig.model_dump() | {"catalyst_factor": cf_match}
                )
        validated.append(sig)
    ranked = rank_conviction_universe(
        validated,
        scanner_entries=scanner_entries,
        enforce_prewall=enforce_prewall,
        research_weight=research_weight,
        scanner_weight=scanner_weight,
        top_k=top_k,
        prefer_etf_proxy=prefer_etf_proxy,
    )
    return {
        "conviction_universe_rank": ranked.model_dump(mode="json"),
        "tv_watchlist_overlay": to_tv_watchlist_conviction_overlay(ranked),
    }


def scan_extreme_movers(**kw: Any) -> dict[str, Any]:
    """Convenience entrypoint running `ExtremeMoverScanner.from_env().scan(...)`."""
    acct = str(kw.pop("account", "ALPACA_PA1"))
    top_k, out = int(kw.pop("top_k", 15)), kw.pop("output_path", None)
    doc = ExtremeMoverScanner.from_env(account=acct, **kw).scan(top_k=top_k, output_path=out)
    if out is not None and doc.get("reason") != FEED_BOUNDARY_FIRST_MINUTE_NO_BARS:
        out_p = Path(out)
        build_live_lane_preset_bundle(
            doc, output_path=out_p.parent / "live_lane_order_preset_bundle.json"
        )
    return doc
