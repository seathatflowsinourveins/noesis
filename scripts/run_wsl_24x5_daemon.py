#!/usr/bin/env python3
"""WSL-Native 24/5 Advisory Daemon Entrypoint (Item 717).

Single-shot (`--once`) systemd-timer-driven daemon that runs 100% locally on WSL2 ext4
with zero Mac SSH/uptime dependency and zero polling loops:
- Fail-closed verification of immutable `src/tier0_sota/risk.py` SHA-256 before publishing.
- Fail-closed enforcement that `LIVE_EXECUTION_ENABLED` is strictly false (`order_eligible=False`).
- Vectorized Polars & DuckDB cross-sectional ranker with numerical parity check (`< 1e-9`),
  locked `H128` anti-chase orientation, and all 6 owner-required alert fields.
- Dual-mode `$0`-token `DetPreGate` + 14-field PAPER schema bridge (hard Oct 2-15 holdout block).
- Strict-causal SIP forward outcome grader (+5m/+15m/+60m, ET 16:00 RTH clamp, exact `Decimal` PF).
- SQLite WAL durable batch grader pinned to frozen `R5` (`0f8160b7...`, `order_eligible=False`).
- Atomic JSON manifest emission (`wsl_24x5_daemon_manifest.json`).
- Item 736 Finding #17: opt-in read-only Alpaca SIP 1m bars (`--bars-source alpaca_sip`) with
  bar-derived `vwap_dist_atr` / `rvol_at_time` and real ET session buckets. The default
  `offline_synthetic` source never touches the network.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import signal
import sqlite3
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, datetime, timedelta
from decimal import Decimal, DecimalException, InvalidOperation
from pathlib import Path
from typing import Any, Final, Literal, NamedTuple, Protocol
from zoneinfo import ZoneInfo

import duckdb
import polars as pl
from alpaca.common.enums import Sort
from alpaca.common.exceptions import APIError
from alpaca.data.enums import Adjustment, DataFeed
from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.requests import StockBarsRequest, StockLatestQuoteRequest
from alpaca.data.timeframe import TimeFrame

from tier0_sota import discovery as disc
from tier0_sota import engine as eng
from tier0_sota.discovery import get_xnys_calendar
from tier0_sota.live.alert_pregate import (
    ADVERSE_DILUTION_SEC_FLAGS,
    ALERT_PACKET_V3_SCHEMA,
    ALLOWED_PAPER_LANE,
    ALLOWED_PAPER_PORT,
    EXEMPT_SEC_FLAGS,
    PREWALL_MAX_UTC,
    PROSPECTIVE_PAPER_START_UTC,
    PreGateMode,
    is_sealed_holdout_timestamp,
)
from tier0_sota.live.durable_alert_grader import (
    FROZEN_R5_PROGRAM_SHA256,
    DurableAlertBatchGrader,
    classify_r5_deterministic_offline,
)
from tier0_sota.live.scanner import (
    DEFAULT_PIN_SYMBOLS,
    FLAGSHIP_LIQUID_SYMBOLS,
    resolve_alpaca_env_creds,
    resolve_session_market_feed,
)
from tier0_sota.live.scanner import Timeout as ObserverTimeout
from tier0_sota.live.sip_outcome_grader import (
    RTH_CLOSE_HOUR,
    AlertSide,
    HorizonMinutes,
    SipAlertEvent,
    SipBar,
    SipCohortSummary,
    SipForwardOutcome,
    SipHoldoutViolationError,
    SipHorizonStats,
    compute_decimal_profit_factor,
    compute_et_rth_close_utc,
    grade_sip_forward_outcomes,
)
from tier0_sota.live.stage_manifest import (
    SCAN_CODE_DIGEST_FIELD,
    is_valid_sha256_hex,
    resolve_running_code_digest,
)
from tier0_sota.live.xs_ranker import (
    H128_ORIENTATION,
    XsRankedAlertRecord,
    classify_h128_advisory_band,
    compute_day_event_crowding_counts,
    compute_xs_ranks_duckdb,
    compute_xs_ranks_polars,
)

MANIFEST_SCHEMA_VERSION: Final[str] = "tier0.wsl-24x5-daemon.v1"
MANIFEST_FILENAME: Final[str] = "wsl_24x5_daemon_manifest.json"
HOST_MODE: Final[str] = "wsl_native_zero_mac_dependency"
EXPECTED_RISK_KERNEL_SHA256: Final[str] = (
    "ad8071dcd4196c4c529c02107114ebfdda6692bc9d7c220031f1b19ea3e4d847"
)
PARITY_TOLERANCE: Final[float] = 1e-9
_FALSEY_ENV_VALUES: Final[frozenset[str]] = frozenset({"", "false", "0", "no", "off"})

DataSourceKind = Literal["offline_synthetic", "external_bars"]
BarsSource = Literal["offline_synthetic", "alpaca_sip"]
FreshnessGate = Literal[
    "newest_bar_stale", "fifth_symbol_stale", "selected_cohort_stale", "publication_stale"
]
RefusalGate = Literal["unknown", "eligible_bars_missing"] | FreshnessGate
BARS_SOURCES: Final[tuple[str, ...]] = ("offline_synthetic", "alpaca_sip")
BARS_SOURCE_ENV: Final[str] = "TIER0_WSL_24X5_BARS_SOURCE"
SYMBOLS_ENV: Final[str] = "TIER0_WSL_24X5_SYMBOLS"
SCANNER_MANIFEST_DIR_ENV: Final[str] = "TIER0_SCANNER_MANIFEST_DIR"
ALERT_LEDGER_DB_ENV: Final[str] = "TIER0_WSL_24X5_ALERT_LEDGER_DB"
SEC_PARQUET_DIR_ENV: Final[str] = "TIER0_SEC_PARQUET_DIR"
ALERT_LEDGER_FILENAME: Final[str] = "wsl_24x5_alert_ledger.sqlite3"
ALERT_LEDGER_SYNTHETIC_FILENAME: Final[str] = "wsl_24x5_alert_ledger_synthetic.sqlite3"
ALERT_LEDGER_POOL: Final[str] = "wsl_24x5_advisory"
MAX_NMS_DAEMON_SYMBOLS: Final[int] = 100
MIN_FORWARD_GRADING_HORIZON: Final[timedelta] = timedelta(minutes=5)
# Broad liquid NMS fallback universe (used only when no enriched scanner manifest or explicit
# --symbols list is supplied; supersedes the legacy 6-symbol stub while retaining its symbols).
DEFAULT_NMS_FALLBACK_SYMBOLS: Final[tuple[str, ...]] = tuple(
    dict.fromkeys(
        (
            *FLAGSHIP_LIQUID_SYMBOLS,
            *DEFAULT_PIN_SYMBOLS,
            "SMCI",
            "PLTR",
            "AAPL",
            "MSFT",
            "META",
            "AMZN",
            "GOOGL",
            "AVGO",
            "TSM",
            "ARM",
            "NFLX",
            "COIN",
            "MSTR",
            "IWM",
        )
    )
)
DEFAULT_SIP_SYMBOLS: Final[tuple[str, ...]] = DEFAULT_NMS_FALLBACK_SYMBOLS
ALPACA_SIP_ACCOUNT: Final[str] = "ALPACA_PA1"
# Total-bar cap for one cycle (20 SDK pages of 10k). The SDK paginates internally; a result
# that reaches the cap may be truncated and fails closed. The official client sets no request
# timeout and retries 429/504 up to 3x; the systemd unit's TimeoutStartSec=60 bounds the cycle.
ALPACA_MAX_PAGES: Final[int] = 20
ALPACA_PAGE_LIMIT: Final[int] = 10_000
ALPACA_MAX_BARS: Final[int] = ALPACA_MAX_PAGES * ALPACA_PAGE_LIMIT
# Live SIP freshness ceiling: the newest bar across the universe must be at most this old.
MAX_BAR_AGE_ENV: Final[str] = "TIER0_WSL_24X5_MAX_BAR_AGE_SEC"
DEFAULT_MAX_BAR_AGE_SEC: Final[int] = 300
MIN_COHORT_SIZE: Final[int] = 5
NY_TZ: Final[ZoneInfo] = ZoneInfo("America/New_York")
# A same-label run of bars broken by a longer gap starts a new session segment.
SESSION_SEGMENT_MAX_GAP: Final[timedelta] = timedelta(hours=4)
RTH_EDGE_WINDOW: Final[timedelta] = timedelta(minutes=30)
ATR_PERIOD: Final[int] = 14
RVOL_LOOKBACK_BARS: Final[int] = 30
VWAP_DIST_ATR_BOUND: Final[float] = 20.0
RVOL_CAP: Final[float] = 50.0
SESSION_BUCKETS: Final[tuple[str, ...]] = (
    "PRE_MARKET",
    "RTH_OPEN",
    "RTH_CORE",
    "RTH_CLOSE",
    "AFTER_HOURS",
    "OVERNIGHT",
)
_SYMBOL_RE: Final[re.Pattern[str]] = re.compile(r"^[A-Z][A-Z0-9.]{0,9}$")
_ALERT_VALUE_COLUMNS: Final[tuple[str, ...]] = (
    "xs_pct_rank_1m",
    "xs_rank_jump_3m",
    "xs_rank_jump",
    "daily_change_pct",
    "ret_from_open_pct",
    "upper_wick_frac",
)


class StockBarsClient(Protocol):
    """The read-only slice of `alpaca.data.historical.StockHistoricalDataClient` used here."""

    def get_stock_bars(self, request_params: StockBarsRequest) -> Any: ...


BarsClientFactory = Callable[[str, str], StockBarsClient]


class AlpacaSipBarsError(RuntimeError):
    """A reason safe to report without logging raw SDK exceptions or request headers."""

    def __init__(
        self,
        message: str,
        *,
        state: str = "DATA_ERROR",
        reason: str = "invalid_bars",
        age: float | None = None,
        gate: RefusalGate = "unknown",
    ) -> None:
        super().__init__(message)
        self.state = state
        self.reason = reason
        self.age = age
        self.gate = gate


@dataclass(slots=True)
class _SipPublication:
    """Journal fields recorded by one timer invocation as each check passes."""

    feed_class: str | None = None
    closure_open: bool = False
    newest_bar_fresh: bool = False
    fifth_newest_symbol_fresh: bool = False
    retained_cohort_sufficient: bool = False
    cross_section_at_newest_minute: bool = False
    run_once_fresh: bool = False
    generated_at_utc: str | None = None
    manifest_published: bool = False


class BarDerivedMetrics(NamedTuple):
    """Per-symbol advisory inputs derived from 1m OHLCV bars at the alert bar."""

    vwap_dist_atr: float
    rvol_at_time: float
    session_bucket: str


_SHORT_TRIGGER_FAMILIES: Final[frozenset[str]] = frozenset(
    {
        "PARABOLIC_PEAK_REVERSAL",
        "H128_BLOWOFF_REVERSAL",
        "BLOWOFF_REVERSAL",
    }
)

OWNER_REQUIRED_ALERT_FIELDS: Final[tuple[str, ...]] = (
    "daily_change_pct",
    "ret_from_open_pct",
    "upper_wick_frac",
    "xs_pct_rank_1m",
    "xs_pct_rank_sec",
    "xs_rank_jump",
)

_PARITY_COLUMNS: Final[tuple[str, ...]] = (
    "daily_change_pct",
    "ret_from_open_pct",
    "upper_wick_frac",
    "xs_pct_rank_1m",
    "xs_rank_jump_3m",
    "xs_rank_jump",
)


def resolve_repo_root(explicit_root: Path | None = None) -> Path:
    """Resolve the repository root containing `src/tier0_sota/risk.py`."""
    if explicit_root is not None:
        return explicit_root.resolve()
    return Path(__file__).resolve().parents[1]


def verify_risk_kernel_sha256(repo_root: Path) -> str:
    """Verify immutable `src/tier0_sota/risk.py` SHA-256 fail-closed."""
    risk_path = repo_root / "src" / "tier0_sota" / "risk.py"
    if not risk_path.is_file():
        raise RuntimeError(f"Immutable risk kernel missing: {risk_path}")
    actual = hashlib.sha256(risk_path.read_bytes()).hexdigest()
    if actual != EXPECTED_RISK_KERNEL_SHA256:
        raise RuntimeError(
            "Immutable risk.py SHA-256 mismatch: "
            f"expected {EXPECTED_RISK_KERNEL_SHA256}, got {actual}"
        )
    return actual


def enforce_live_execution_disabled(env_value: str | None = None) -> None:
    """Fail-closed guard ensuring `LIVE_EXECUTION_ENABLED` is strictly disabled."""
    raw = os.environ.get("LIVE_EXECUTION_ENABLED", "false") if env_value is None else env_value
    normalized = raw.strip().lower()
    if normalized not in _FALSEY_ENV_VALUES:
        raise RuntimeError(
            "Refusing to run WSL 24/5 advisory daemon while LIVE_EXECUTION_ENABLED "
            f"is not false (got {raw!r})."
        )


def _build_offline_sample_bars(mode: PreGateMode) -> pl.DataFrame:
    """Build deterministic multi-symbol 1m bars for offline ranker & parity verification."""
    # Prewall PIT stays strictly <= 2026-09-24; prospective paper stays strictly >= 2026-12-01.
    base_ts = (
        datetime(2026, 9, 15, 14, 0, 0, tzinfo=UTC)
        if mode == "prewall_pit"
        else datetime(2026, 12, 8, 14, 30, 0, tzinfo=UTC)
    )
    symbols = ("NVDA", "SMCI", "PLTR", "AMD", "MU", "TSLA")
    # Deterministic close trajectories across 5 minutes so 3-bar rank jumps are well-defined.
    trajectories: dict[str, tuple[float, float, tuple[float, ...], float]] = {
        # (prev_close, session_open, closes_5m, xs_pct_rank_sec_prospective)
        "NVDA": (120.00, 121.00, (121.50, 121.80, 122.00, 122.20, 122.40), 0.35),
        "SMCI": (40.00, 41.00, (40.80, 40.90, 41.00, 42.50, 45.60), 0.98),
        "PLTR": (60.00, 60.50, (60.70, 60.85, 61.00, 61.10, 61.20), 0.42),
        "AMD": (150.00, 151.00, (151.40, 151.20, 151.10, 151.00, 151.05), 0.25),
        "MU": (95.00, 95.50, (95.80, 96.10, 96.40, 96.60, 97.10), 0.72),
        "TSLA": (250.00, 252.00, (252.50, 252.00, 251.50, 251.20, 251.30), 0.18),
    }

    rows: list[dict[str, Any]] = []
    for step in range(5):
        bar_ts = base_ts + timedelta(minutes=step)
        for sym in symbols:
            prev_close, session_open, closes, rank_sec = trajectories[sym]
            close_px = closes[step]
            open_px = closes[step - 1] if step > 0 else session_open
            high_px = max(open_px, close_px) + (0.60 if sym == "SMCI" and step == 4 else 0.20)
            low_px = min(open_px, close_px) - 0.15
            rows.append(
                {
                    "symbol": sym,
                    "bar_ts_utc": bar_ts,
                    "open": open_px,
                    "high": high_px,
                    "low": low_px,
                    "close": close_px,
                    "prev_close": prev_close,
                    "session_open": session_open,
                    "xs_pct_rank_sec": rank_sec if mode == "prospective_paper" else None,
                    "trigger_family": (
                        "PARABOLIC_PEAK_REVERSAL" if sym == "SMCI" else "BREAKOUT_1M_V3"
                    ),
                }
            )
    return pl.DataFrame(rows)


def derive_alert_side(
    *,
    explicit_side: str | None = None,
    trigger_family: str = "",
    h128_advisory_band: str = "",
) -> AlertSide:
    """Derive alert side from explicit metadata, trigger family, or H128 blowoff band.

    Respects `"SHORT"` for explicit `side="SHORT"`, `PARABOLIC_PEAK_REVERSAL` / H128 blowoff
    reversals, and `CLIMAX_CHASE_EXHAUSTION` bands; defaults to `"LONG"` only when unspecified.
    """
    if explicit_side is not None:
        normalized_side = explicit_side.strip().upper()
        if normalized_side in {"SHORT", "SELL", "SELL_SHORT"}:
            return "SHORT"
        if normalized_side in {"LONG", "BUY"}:
            return "LONG"
        raise ValueError(f"Unsupported explicit alert side: {explicit_side!r}")
    normalized_family = trigger_family.strip().upper()
    if (
        normalized_family in _SHORT_TRIGGER_FAMILIES
        or h128_advisory_band == "CLIMAX_CHASE_EXHAUSTION"
    ):
        return "SHORT"
    return "LONG"


def _normalize_bar_ts_utc(raw_ts: Any) -> datetime:
    if not isinstance(raw_ts, datetime):
        raise RuntimeError(f"Expected datetime for bar_ts_utc, got {raw_ts!r}")
    return raw_ts.astimezone(UTC) if raw_ts.tzinfo else raw_ts.replace(tzinfo=UTC)


def _canonicalize_json_value(value: Any) -> Any:
    if isinstance(value, datetime):
        return _normalize_bar_ts_utc(value).isoformat()
    if isinstance(value, Decimal):
        return str(value)
    return value


def _compute_input_provenance(
    bars_df: pl.DataFrame,
    sip_bars: Sequence[SipBar],
) -> tuple[str, datetime]:
    """Compute canonical SHA-256 input digest and newest UTC bar timestamp across all inputs."""
    ordered_df = bars_df.sort(["bar_ts_utc", "symbol"])
    snapshot_rows: list[dict[str, Any]] = []
    all_timestamps: list[datetime] = []

    for row in ordered_df.to_dicts():
        bar_ts_utc = _normalize_bar_ts_utc(row["bar_ts_utc"])
        all_timestamps.append(bar_ts_utc)
        snapshot_rows.append({k: _canonicalize_json_value(v) for k, v in sorted(row.items())})

    ordered_sip = sorted(sip_bars, key=lambda b: (b.bar_ts_utc, b.symbol, str(b.close)))
    sip_rows: list[dict[str, Any]] = []
    for bar in ordered_sip:
        bar_ts_utc = bar.bar_ts_utc.astimezone(UTC)
        all_timestamps.append(bar_ts_utc)
        sip_rows.append(
            {
                "bar_ts_utc": bar_ts_utc.isoformat(),
                "close": str(bar.close),
                "symbol": bar.symbol,
            }
        )

    if not all_timestamps:
        raise RuntimeError("Cannot compute input provenance for an empty bar set")

    canonical_json = json.dumps(
        {"snapshot_bars": snapshot_rows, "sip_bars": sip_rows},
        sort_keys=True,
        separators=(",", ":"),
    )
    digest_sha256 = hashlib.sha256(canonical_json.encode("utf-8")).hexdigest()
    return digest_sha256, max(all_timestamps)


def _compute_polars_duckdb_max_abs_diff(
    polars_df: pl.DataFrame,
    duckdb_df: pl.DataFrame,
) -> float:
    """Compare Polars and DuckDB ranker outputs column-by-column; fail closed on mismatch."""
    if polars_df.height != duckdb_df.height:
        raise RuntimeError(
            f"Polars/DuckDB row count mismatch: {polars_df.height} vs {duckdb_df.height}"
        )
    max_diff = 0.0
    for col in _PARITY_COLUMNS:
        p_vals = polars_df[col].to_list()
        d_vals = duckdb_df[col].to_list()
        for idx, (pv, dv) in enumerate(zip(p_vals, d_vals, strict=True)):
            if pv is None and dv is None:
                continue
            if pv is None or dv is None:
                raise RuntimeError(
                    f"Polars/DuckDB nullability mismatch in {col} at row {idx}: {pv!r} vs {dv!r}"
                )
            diff = abs(float(pv) - float(dv))
            max_diff = max(max_diff, diff)
    if max_diff >= PARITY_TOLERANCE:
        raise RuntimeError(f"Polars/DuckDB numerical parity violation: max_abs_diff={max_diff:.3e}")
    return max_diff


def _build_sip_bars_for_alerts(alerts: list[SipAlertEvent]) -> list[SipBar]:
    """Build deterministic strictly-causal post-alert SIP bars (+1m, +5m, +15m, +60m)."""
    bars: list[SipBar] = []
    for idx, alert in enumerate(alerts):
        # Alternate modest gains and losses so cohort PF is finite and exact Decimal.
        delta_1m = Decimal("0.0010") if idx % 2 == 0 else Decimal("-0.0005")
        delta_5m = Decimal("0.0040") if idx % 2 == 0 else Decimal("-0.0020")
        delta_15m = Decimal("0.0080") if idx % 2 == 0 else Decimal("-0.0040")
        delta_60m = Decimal("0.0120") if idx % 2 == 0 else Decimal("-0.0050")
        for minutes, mult in ((1, delta_1m), (5, delta_5m), (15, delta_15m), (60, delta_60m)):
            bars.append(
                SipBar(
                    symbol=alert.symbol,
                    bar_ts_utc=alert.alert_ts_utc + timedelta(minutes=minutes),
                    close=(alert.entry_price * (Decimal("1") + mult)).quantize(Decimal("0.0001")),
                )
            )
    return bars


def _serialize_sip_summary(summary: SipCohortSummary) -> dict[str, Any]:
    """Convert `SipCohortSummary` into JSON-safe dict preserving exact Decimal strings."""
    horizons = {
        key: {"n_graded", "mean_bps", "horizon_minutes", "horizon_label"}
        for key in type(summary).model_fields
        if key.startswith("horizon_")
    }
    return {
        "grade_note": "bar-close grade, not yet checked",
        **summary.model_dump(
            mode="json",
            include={
                "mode": True,
                "n_total": True,
                "n_right_censored": True,
                "n_horizon_shortfall": True,
                "order_eligible": True,
                **horizons,
            },
        ),
    }


def _atomic_write_json(target_path: Path, payload: dict[str, Any]) -> None:
    """Atomically write JSON via temp file + fsync + `os.replace`."""
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target_path.with_name(f".{target_path.name}.tmp.{os.getpid()}")
    encoded = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    try:
        with tmp_path.open("w", encoding="utf-8") as fh:
            fh.write(encoded)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, target_path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


def _ts_utc_ns(ts_utc: datetime) -> int:
    utc_dt = _normalize_bar_ts_utc(ts_utc)
    return int(utc_dt.timestamp()) * 1_000_000_000 + utc_dt.microsecond * 1_000


def _sip_closure(now: datetime, publication: _SipPublication) -> str | None:
    """Use the instrument and feed schedule even outside the regular clock."""
    et = now.astimezone(NY_TZ)
    day = et.date() + timedelta(days=int(et.hour >= 20))
    authority = eng.session_calendar_consistency(day)
    if authority["consistent"] is not True:
        raise AlpacaSipBarsError(
            "Calendar authority unavailable",
            state="UNKNOWN",
            reason=f"calendar_{authority['reason']}",
        )
    stamp = _ts_utc_ns(now)
    session = eng.classify_us_equity_session_et(stamp)
    if session == "CLOSED":
        if authority["is_session"]:
            return "early_close"
        return "weekend" if day.weekday() >= 5 else "holiday"
    feed = resolve_session_market_feed(session, stamp)
    if feed != DataFeed.SIP:
        return "sip_nightly_pause" if et.hour == 20 else "overnight_feed_unavailable"
    publication.feed_class = feed.name
    publication.closure_open = True
    return None


def _regular_clock(now: datetime, cache: Path) -> datetime:
    """Reuse XNYS edges across timer invocations. Never spend a paper /clock call.

    Only the previous regular close anchors the history request. The two next
    edges expire the cache. None of these values decides SIP availability.
    """
    if cache.is_file():
        with cache.open("rb") as stream:
            raw = stream.read(1025)
        if len(raw) > 1024:
            raise ValueError("Oversized calendar cache")
        doc = json.loads(raw)
        observed, previous, opening, closing = (
            datetime.fromisoformat(doc[key])
            for key in ("observed", "previous_close", "next_open", "next_close")
        )
        if previous <= observed <= now < min(opening, closing) and opening != closing:
            return previous
    calendar = get_xnys_calendar()
    minute = now.replace(second=0, microsecond=0)
    opening = calendar.next_open(minute).to_pydatetime()
    closing = calendar.next_close(minute).to_pydatetime()
    # previous_close is strictly earlier. Include a close at the current minute.
    previous = calendar.previous_close(minute + timedelta(minutes=1)).to_pydatetime()
    if not previous <= now < min(opening, closing) or opening == closing:
        raise ValueError("expired calendar edges")
    _atomic_write_json(
        cache,
        {
            "observed": now.isoformat(),
            "previous_close": previous.isoformat(),
            "next_open": opening.isoformat(),
            "next_close": closing.isoformat(),
        },
    )
    return previous


def _check_freshness(now: datetime, stamp: datetime, limit: float, *, gate: FreshnessGate) -> None:
    age = (now - stamp).total_seconds()
    if age > limit:
        raise AlpacaSipBarsError(
            f"Alpaca SIP bar {stamp.isoformat()} is {age:g}s old "
            f"(> max_bar_age_sec={limit:g}); refusing stale bars",
            state="STALE_OPEN",
            reason="bar_age_exceeded",
            age=age,
            gate=gate,
        )


def classify_session_bucket_et(ts_utc: datetime) -> str:
    """Classify a UTC bar timestamp into its real ET 24/5 session bucket (fail-closed).

    Uses the engine's upstream-calendar session clock, then splits regular hours with that
    day's XNYS open/close (early-close aware) into `RTH_OPEN` / `RTH_CORE` / `RTH_CLOSE`.
    """
    utc_dt = _normalize_bar_ts_utc(ts_utc)
    label = eng.classify_us_equity_session_et(_ts_utc_ns(utc_dt))
    if label == "CLOSED":
        raise RuntimeError(
            f"Bar {utc_dt.isoformat()} falls in a CLOSED US equity session; refusing to bucket."
        )
    if label != "RTH":
        return str(label)
    day = utc_dt.astimezone(NY_TZ).date().isoformat()
    try:
        cal = get_xnys_calendar()
        rth_open = cal.session_open(day).to_pydatetime().astimezone(UTC)
        rth_close = cal.session_close(day).to_pydatetime().astimezone(UTC)
    except Exception as exc:
        raise RuntimeError(f"XNYS session bounds unavailable for {day}: {exc}") from exc
    if utc_dt < rth_open + RTH_EDGE_WINDOW:
        return "RTH_OPEN"
    if utc_dt >= rth_close - RTH_EDGE_WINDOW:
        return "RTH_CLOSE"
    return "RTH_CORE"


def _session_segment_start(timestamps_utc: Sequence[datetime], asof_utc: datetime) -> datetime:
    """Return the first bar timestamp of the contiguous same-session run ending at `asof_utc`."""
    ordered = sorted({_normalize_bar_ts_utc(ts) for ts in timestamps_utc if ts <= asof_utc})
    if not ordered or ordered[-1] != asof_utc:
        raise RuntimeError(f"Session anchor {asof_utc.isoformat()} missing from bar timestamps")
    anchor_label = eng.classify_us_equity_session_et(_ts_utc_ns(asof_utc))
    start = ordered[-1]
    for prev in reversed(ordered[:-1]):
        if start - prev > SESSION_SEGMENT_MAX_GAP:
            break
        if eng.classify_us_equity_session_et(_ts_utc_ns(prev)) != anchor_label:
            break
        start = prev
    return start


def _finite_float(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def derive_bar_metrics(
    bars_df: pl.DataFrame, *, symbol: str, asof_utc: datetime
) -> BarDerivedMetrics:
    """Derive bounded `vwap_dist_atr`, `rvol_at_time` and ET session bucket from 1m bars.

    Strictly causal (bars at or before `asof_utc` only):
    - `vwap_dist_atr` = (close - session VWAP) / ATR(14 true ranges), clamped to +/-20; the
      VWAP covers the current session segment, weighting each bar's `vwap` (typical price when
      absent) by `volume`. Zero ATR or zero session volume yields 0.0.
    - `rvol_at_time` = alert-bar volume / mean volume of up to 30 prior bars, capped at 50.
      No prior bars yields 0.0 (no relative-volume evidence).
    Fails closed when `volume` is missing or any OHLCV value is non-finite.
    """
    if "volume" not in bars_df.columns:
        raise RuntimeError(
            "external_bars_df lacks a 'volume' column; refusing to fabricate rvol_at_time."
        )
    asof = _normalize_bar_ts_utc(asof_utc)
    sym_rows = (
        bars_df.filter((pl.col("symbol") == symbol) & (pl.col("bar_ts_utc") <= asof))
        .sort("bar_ts_utc")
        .to_dicts()
    )
    if not sym_rows or _normalize_bar_ts_utc(sym_rows[-1]["bar_ts_utc"]) != asof:
        raise RuntimeError(f"No {symbol} bar at {asof.isoformat()} for bar-derived metrics")

    has_vwap = "vwap" in bars_df.columns
    parsed: list[tuple[datetime, float, float, float, float, float]] = []
    for row in sym_rows:
        high = _finite_float(row["high"])
        low = _finite_float(row["low"])
        close = _finite_float(row["close"])
        volume = _finite_float(row["volume"])
        if high is None or low is None or close is None or volume is None or volume < 0.0:
            raise RuntimeError(f"Non-finite OHLCV for {symbol} at {row['bar_ts_utc']!r}")
        bar_vwap = _finite_float(row["vwap"]) if has_vwap else None
        price = bar_vwap if bar_vwap is not None and bar_vwap > 0.0 else (high + low + close) / 3
        parsed.append((_normalize_bar_ts_utc(row["bar_ts_utc"]), high, low, close, volume, price))

    true_ranges: list[float] = []
    for idx in range(max(1, len(parsed) - ATR_PERIOD), len(parsed)):
        _, high, low, _, _, _ = parsed[idx]
        prev_close = parsed[idx - 1][3]
        true_ranges.append(max(high - low, abs(high - prev_close), abs(low - prev_close)))
    if not true_ranges:
        _, high, low, _, _, _ = parsed[-1]
        true_ranges.append(high - low)
    atr = sum(true_ranges) / len(true_ranges)

    segment_start = _session_segment_start(bars_df["bar_ts_utc"].to_list(), asof)
    segment = [bar for bar in parsed if bar[0] >= segment_start]
    seg_volume = sum(bar[4] for bar in segment)
    close_now = parsed[-1][3]
    if atr > 0.0 and seg_volume > 0.0:
        session_vwap = sum(bar[5] * bar[4] for bar in segment) / seg_volume
        raw_dist = (close_now - session_vwap) / atr
        vwap_dist_atr = max(-VWAP_DIST_ATR_BOUND, min(VWAP_DIST_ATR_BOUND, raw_dist))
    else:
        vwap_dist_atr = 0.0

    prior_volumes = [bar[4] for bar in parsed[-1 - RVOL_LOOKBACK_BARS : -1]]
    latest_volume = parsed[-1][4]
    if not prior_volumes:
        rvol_at_time = 0.0
    else:
        mean_prior = sum(prior_volumes) / len(prior_volumes)
        if mean_prior > 0.0:
            rvol_at_time = min(RVOL_CAP, latest_volume / mean_prior)
        else:
            rvol_at_time = RVOL_CAP if latest_volume > 0.0 else 0.0

    return BarDerivedMetrics(
        vwap_dist_atr=float(vwap_dist_atr),
        rvol_at_time=float(rvol_at_time),
        session_bucket=classify_session_bucket_et(asof),
    )


def _select_alert_cross_section(ranked: pl.DataFrame) -> tuple[datetime, list[dict[str, Any]]]:
    """Pick the newest timestamp with a valid cohort and fully populated alert fields."""
    valid = ranked.filter(
        pl.col("cohort_valid")
        & pl.all_horizontal([pl.col(c).is_not_null() for c in _ALERT_VALUE_COLUMNS])
    )
    if valid.height == 0:
        raise RuntimeError(
            "No bar timestamp has a valid cross-sectional cohort with populated alert fields; "
            "refusing to publish advisory manifest."
        )
    latest_ts = valid["bar_ts_utc"].max()
    if not isinstance(latest_ts, datetime):
        raise RuntimeError(f"Unexpected cross-section timestamp {latest_ts!r}")
    return latest_ts, valid.filter(pl.col("bar_ts_utc") == latest_ts).to_dicts()


def _default_bars_client(api_key: str, secret_key: str) -> StockBarsClient:
    """Official typed read-only market-data client; `raw_data=True` keeps the wire bar shape."""
    return StockHistoricalDataClient(api_key=api_key, secret_key=secret_key, raw_data=True)


def _parse_alpaca_ts(raw: Any) -> datetime:
    if not isinstance(raw, str) or not raw:
        raise AlpacaSipBarsError(f"Alpaca bar timestamp missing or invalid: {raw!r}")
    text = raw[:-1] + "+00:00" if raw.endswith(("Z", "z")) else raw
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError as exc:
        raise AlpacaSipBarsError(f"Alpaca bar timestamp unparseable: {raw!r}") from exc
    if parsed.tzinfo is None:
        raise AlpacaSipBarsError(f"Alpaca bar timestamp lacks a timezone: {raw!r}")
    return parsed.astimezone(UTC)


def _positive_price(item: Mapping[str, Any], key: str, symbol: str) -> float:
    value = _finite_float(item.get(key))
    if value is None or value <= 0.0:
        raise AlpacaSipBarsError(f"Alpaca bar {symbol} has invalid {key}={item.get(key)!r}")
    return value


def normalize_symbols(raw_symbols: Sequence[str]) -> tuple[str, ...]:
    """Upper-case, de-duplicate and validate the advisory universe (min cohort 5)."""
    out: list[str] = []
    for raw in raw_symbols:
        sym = raw.strip().upper()
        if not sym:
            continue
        if not _SYMBOL_RE.fullmatch(sym):
            raise ValueError(f"Invalid equity symbol {raw!r}")
        if sym not in out:
            out.append(sym)
    if len(out) < MIN_COHORT_SIZE:
        raise ValueError(
            f"Need at least {MIN_COHORT_SIZE} distinct symbols for a cross-sectional cohort, "
            f"got {len(out)}"
        )
    return tuple(out)


def fetch_alpaca_sip_bars(
    symbols: Sequence[str],
    *,
    now_utc: datetime,
    account: str = ALPACA_SIP_ACCOUNT,
    bars_client_factory: BarsClientFactory | None = None,
    max_bars: int = ALPACA_MAX_BARS,
    previous_close: datetime | None = None,
    earliest_bar_utc: datetime | None = None,
    max_bar_age_sec: float = DEFAULT_MAX_BAR_AGE_SEC,
    publication: _SipPublication | None = None,
) -> tuple[pl.DataFrame, list[SipBar]]:
    """Fetch read-only Alpaca SIP 1m bars and shape them for `run_once()` (fail-closed).

    Uses the official `StockHistoricalDataClient` with `StockBarsRequest(feed=DataFeed.SIP,
    adjustment=Adjustment.RAW)`; no trading client is constructed. Credentials come only from
    process env via `resolve_alpaca_env_creds` (inject them with `fnox exec --profile paper --`).
    The window reaches back past the previous XNYS regular close so `prev_close` is the last
    print before that close and `session_open` is the first print of the current session
    segment. Any missing credential, SDK/transport error, malformed bar, bar-cap overrun, empty
    result or newest bar older than `max_bar_age_sec` raises `AlpacaSipBarsError`.
    """
    universe = normalize_symbols(symbols)
    now = _normalize_bar_ts_utc(now_utc)
    if not math.isfinite(max_bar_age_sec) or max_bar_age_sec <= 0:
        raise AlpacaSipBarsError(
            f"max_bar_age_sec must be a positive finite number, got {max_bar_age_sec!r}"
        )
    if max_bars <= 0:
        raise AlpacaSipBarsError(f"max_bars must be positive, got {max_bars!r}")
    key, secret = resolve_alpaca_env_creds(account)
    if not key or not secret:
        raise AlpacaSipBarsError(
            f"Missing {account} Alpaca paper credentials in process env; run under "
            "`fnox exec --profile paper --`.",
            state="SECRET_INJECTOR_FAILURE",
            reason="missing_credentials",
        )

    try:
        prev_close_utc = previous_close or get_xnys_calendar().previous_close(
            now
        ).to_pydatetime().astimezone(UTC)
    except AlpacaSipBarsError:
        raise
    except Exception as exc:
        raise AlpacaSipBarsError(
            "XNYS previous close unavailable", state="UNKNOWN", reason="calendar_previous_close"
        ) from exc
    start = prev_close_utc - timedelta(minutes=30)
    if earliest_bar_utc is not None:
        earliest_norm = _normalize_bar_ts_utc(earliest_bar_utc)
        if earliest_norm < now:
            start = min(start, earliest_norm - timedelta(minutes=5))
    request = StockBarsRequest(
        symbol_or_symbols=list(universe),
        timeframe=TimeFrame.Minute,
        start=start,
        end=now,
        limit=max_bars,
        feed=DataFeed.SIP,
        adjustment=Adjustment.RAW,
        sort=Sort.ASC,
    )
    factory = bars_client_factory if bars_client_factory is not None else _default_bars_client
    try:
        client = factory(key, secret)
        raw_bars = client.get_stock_bars(request)
    except AlpacaSipBarsError:
        raise
    except Exception as exc:
        # SDK APIError (HTTP status), requests transport errors and malformed-body ValueErrors
        # all fail closed; the secret-bearing request is never echoed.
        status = exc.status_code if isinstance(exc, APIError) else None
        state, reason = "DATA_ERROR", "bars_request_failed"
        if isinstance(exc, (TimeoutError, ObserverTimeout)) or status in (408, 504):
            state, reason = "DEPENDENCY_TIMEOUT", "bars_timeout"
        elif status == 403:
            state, reason = "ENTITLEMENT_UNKNOWN", "sip_access_denied"
        elif status == 401:
            state, reason = "AUTHENTICATION_FAILURE", "credentials_rejected"
        raise AlpacaSipBarsError(
            f"Alpaca SIP bars request failed: {type(exc).__name__}",
            state=state,
            reason=reason,
        ) from exc
    if not isinstance(raw_bars, Mapping):
        raise AlpacaSipBarsError(
            f"Alpaca SIP bars response is not a symbol->bars mapping: {type(raw_bars).__name__}"
        )

    raw_by_symbol: dict[str, list[Mapping[str, Any]]] = {}
    total_bars = 0
    for raw_sym, items in raw_bars.items():
        sym = str(raw_sym).strip().upper()
        if sym not in universe:
            raise AlpacaSipBarsError(f"Alpaca returned unrequested symbol {raw_sym!r}")
        if not isinstance(items, list):
            raise AlpacaSipBarsError(f"Alpaca bars for {sym} are not a list")
        raw_by_symbol.setdefault(sym, []).extend(items)
        total_bars += len(items)
    if total_bars >= max_bars:
        raise AlpacaSipBarsError(
            f"Alpaca SIP bars reached the {max_bars}-bar cap ({ALPACA_MAX_PAGES} pages); "
            "result may be truncated"
        )

    parsed: dict[str, list[dict[str, Any]]] = {}
    for sym, items in raw_by_symbol.items():
        for item in items:
            if not isinstance(item, Mapping):
                raise AlpacaSipBarsError(f"Alpaca bar for {sym} is not an object")
            bar_ts = _parse_alpaca_ts(item.get("t"))
            if bar_ts > now:
                raise AlpacaSipBarsError(f"Alpaca bar {sym} at {bar_ts} is after now={now}")
            volume = _finite_float(item.get("v"))
            if volume is None or volume < 0.0:
                raise AlpacaSipBarsError(f"Alpaca bar {sym} has invalid v={item.get('v')!r}")
            vwap = _finite_float(item.get("vw"))
            parsed.setdefault(sym, []).append(
                {
                    "symbol": sym,
                    "bar_ts_utc": bar_ts,
                    "open": _positive_price(item, "o", sym),
                    "high": _positive_price(item, "h", sym),
                    "low": _positive_price(item, "l", sym),
                    "close": _positive_price(item, "c", sym),
                    "volume": volume,
                    "vwap": vwap if vwap is not None and vwap > 0.0 else None,
                }
            )
    if not parsed:
        raise AlpacaSipBarsError("Alpaca SIP returned zero bars for the requested universe")

    latest_ts = max(row["bar_ts_utc"] for rows in parsed.values() for row in rows)
    _check_freshness(now, latest_ts, max_bar_age_sec, gate="newest_bar_stale")
    if publication is not None:
        publication.newest_bar_fresh = True
    # A single fresh symbol cannot make a stale cross-section current.
    newest = sorted((max(r["bar_ts_utc"] for r in rows) for rows in parsed.values()), reverse=True)
    if len(newest) >= MIN_COHORT_SIZE:
        _check_freshness(
            now, newest[MIN_COHORT_SIZE - 1], max_bar_age_sec, gate="fifth_symbol_stale"
        )
        if publication is not None:
            publication.fifth_newest_symbol_fresh = True
    segment_start = _session_segment_start(
        [row["bar_ts_utc"] for rows in parsed.values() for row in rows], latest_ts
    )
    rows_out: list[dict[str, Any]] = []
    dropped: list[str] = []
    for sym in universe:
        sym_rows = sorted(parsed.get(sym, []), key=lambda r: r["bar_ts_utc"])
        before_close = [r for r in sym_rows if r["bar_ts_utc"] < prev_close_utc]
        in_segment = [r for r in sym_rows if r["bar_ts_utc"] >= segment_start]
        if not before_close or not in_segment:
            dropped.append(sym)
            continue
        prev_close = before_close[-1]["close"]
        session_open = in_segment[0]["open"]
        for row in sym_rows:
            rows_out.append({**row, "prev_close": prev_close, "session_open": session_open})
    retained = len(universe) - len(dropped)
    if retained < MIN_COHORT_SIZE:
        # The merged SDK result cannot distinguish missing prints, a short window
        # or incomplete pagination. Keep the gate unknown.
        raise AlpacaSipBarsError(
            f"Only {retained} symbols carry a previous close and current-session bar "
            f"(dropped={dropped}); need {MIN_COHORT_SIZE}."
        )
    if publication is not None:
        publication.retained_cohort_sufficient = True

    bars_df = pl.DataFrame(
        rows_out,
        schema={
            "symbol": pl.String,
            "bar_ts_utc": pl.Datetime("us", "UTC"),
            "open": pl.Float64,
            "high": pl.Float64,
            "low": pl.Float64,
            "close": pl.Float64,
            "volume": pl.Float64,
            "vwap": pl.Float64,
            "prev_close": pl.Float64,
            "session_open": pl.Float64,
        },
    )
    # Preserve grading bars for every fetched symbol (including pending-only symbols dropped
    # from active-session ranking across session rollovers) independently of ranking eligibility.
    try:
        sip_bars = [
            SipBar(
                symbol=row["symbol"],
                bar_ts_utc=row["bar_ts_utc"],
                close=Decimal(str(row["close"])),
            )
            for sym in universe
            for row in sorted(parsed.get(sym, []), key=lambda r: r["bar_ts_utc"])
        ]
    except (InvalidOperation, ValueError) as exc:
        raise AlpacaSipBarsError(f"Alpaca SIP bar close invalid for grading: {exc}") from exc
    return bars_df, sip_bars


def _fetch_pending_grading_sip_bars(
    pending_symbols: Sequence[str],
    *,
    now_utc: datetime,
    earliest_bar_utc: datetime,
    client: Any,
    max_bars: int = ALPACA_MAX_BARS,
    chunk_size: int = 10,
    max_window_hours: int = 24,
) -> list[SipBar]:
    """Fetch bounded historical SIP bars strictly for pending grading symbols.

    Bounds requests by both symbol chunks and time windows (with adaptive subdivision on cap)
    and translates transport/SDK failures into `AlpacaSipBarsError` so fail-closed cleanup runs.
    """
    from alpaca.common.enums import Sort
    from alpaca.common.exceptions import APIError
    from alpaca.data.enums import Adjustment, DataFeed
    from alpaca.data.requests import StockBarsRequest
    from alpaca.data.timeframe import TimeFrame

    universe = tuple(
        dict.fromkeys(str(s).strip().upper() for s in pending_symbols if str(s).strip())
    )
    if not universe:
        return []
    now = _normalize_bar_ts_utc(now_utc)
    earliest_norm = _normalize_bar_ts_utc(earliest_bar_utc)
    start = min(now - timedelta(minutes=5), earliest_norm - timedelta(minutes=5))
    window_delta = timedelta(hours=max(1, int(max_window_hours)))
    by_key: dict[tuple[str, datetime], SipBar] = {}

    def _fetch_slice(batch: tuple[str, ...], win_start: datetime, win_end: datetime) -> None:
        request = StockBarsRequest(
            symbol_or_symbols=list(batch),
            timeframe=TimeFrame.Minute,
            start=win_start,
            end=win_end,
            limit=max_bars,
            feed=DataFeed.SIP,
            adjustment=Adjustment.RAW,
            sort=Sort.ASC,
        )
        try:
            raw_bars = client.get_stock_bars(request)
        except AlpacaSipBarsError:
            raise
        except Exception as exc:
            status = exc.status_code if isinstance(exc, APIError) else None
            state, reason = "DATA_ERROR", "pending_bars_request_failed"
            if isinstance(exc, (TimeoutError, ObserverTimeout)) or status in (408, 504):
                state, reason = "DEPENDENCY_TIMEOUT", "pending_bars_timeout"
            elif status == 403:
                state, reason = "ENTITLEMENT_UNKNOWN", "sip_access_denied"
            elif status == 401:
                state, reason = "AUTHENTICATION_FAILURE", "credentials_rejected"
            raise AlpacaSipBarsError(
                f"Alpaca pending SIP bars request failed: {type(exc).__name__}",
                state=state,
                reason=reason,
            ) from exc
        if not isinstance(raw_bars, Mapping):
            raise AlpacaSipBarsError(
                f"Alpaca pending SIP bars response is not a mapping: {type(raw_bars).__name__}"
            )
        batch_set = set(batch)
        batch_total = 0
        parsed_slice: list[SipBar] = []
        for raw_sym, items in raw_bars.items():
            sym = str(raw_sym).strip().upper()
            if sym not in batch_set:
                raise AlpacaSipBarsError(f"Alpaca returned unrequested pending symbol {raw_sym!r}")
            if not isinstance(items, list):
                raise AlpacaSipBarsError(f"Alpaca pending bars for {sym} are not a list")
            batch_total += len(items)
            for item in items:
                if not isinstance(item, Mapping):
                    raise AlpacaSipBarsError(f"Alpaca pending bar for {sym} is not an object")
                bar_ts = _parse_alpaca_ts(item.get("t"))
                if bar_ts > now:
                    raise AlpacaSipBarsError(
                        f"Alpaca pending bar {sym} at {bar_ts} is after now={now}"
                    )
                close_px = _positive_price(item, "c", sym)
                parsed_slice.append(
                    SipBar(symbol=sym, bar_ts_utc=bar_ts, close=Decimal(str(close_px)))
                )
        if batch_total >= max_bars:
            if len(batch) > 1:
                mid_sym = len(batch) // 2
                _fetch_slice(batch[:mid_sym], win_start, win_end)
                _fetch_slice(batch[mid_sym:], win_start, win_end)
                return
            span = win_end - win_start
            if span > timedelta(minutes=1):
                mid_ts = win_start + (span / 2)
                if win_start < mid_ts < win_end:
                    _fetch_slice(batch, win_start, mid_ts)
                    _fetch_slice(batch, mid_ts, win_end)
                    return
            raise AlpacaSipBarsError(
                f"Alpaca pending SIP bars batch reached the {max_bars}-bar cap; "
                "result may be truncated"
            )
        for pb in parsed_slice:
            by_key[(pb.symbol, pb.bar_ts_utc)] = pb

    step = max(1, int(chunk_size))
    for i in range(0, len(universe), step):
        batch = universe[i : i + step]
        cursor = start
        while cursor < now:
            win_end = min(now, cursor + window_delta)
            _fetch_slice(batch, cursor, win_end)
            cursor = win_end
    return sorted(by_key.values(), key=lambda b: (b.symbol, b.bar_ts_utc))


def _compact_utc_stamp(ts_utc: datetime) -> str:
    """Return compact UTC timestamp safe for SQLite checkpoint workflow_id and case_id keys."""
    return _normalize_bar_ts_utc(ts_utc).strftime("%Y%m%dT%H%M%SZ")


def _sanitize_feed_id_token(feed: str) -> str:
    return re.sub(r"[^a-zA-Z0-9_-]+", "_", feed.strip().lower())


def build_daemon_workflow_id(
    *,
    mode: PreGateMode,
    bar_ts_utc: datetime,
    scan_code_digest: str,
    feed: str | None = None,
) -> str:
    """Build tick-unique durable grader workflow_id including feed, bar_ts_utc & full digest."""
    digest = scan_code_digest.strip().lower()
    if feed is not None and feed.strip():
        clean_feed = _sanitize_feed_id_token(feed)
        return f"wsl_24x5_daemon_{mode}_{clean_feed}_{_compact_utc_stamp(bar_ts_utc)}_{digest}"
    return f"wsl_24x5_daemon_{mode}_{_compact_utc_stamp(bar_ts_utc)}_{digest}"


def build_daemon_case_id(
    *,
    mode: PreGateMode,
    symbol: str,
    bar_ts_utc: datetime,
    scan_code_digest: str,
    feed: str | None = None,
) -> str:
    """Build tick-unique durable grader case_id including feed, bar_ts_utc & full digest."""
    sym = symbol.strip().upper()
    digest = scan_code_digest.strip().lower()
    if feed is not None and feed.strip():
        clean_feed = _sanitize_feed_id_token(feed)
        return f"wsl717_{mode}_{clean_feed}_{sym}_{_compact_utc_stamp(bar_ts_utc)}_{digest}"
    return f"wsl717_{mode}_{sym}_{_compact_utc_stamp(bar_ts_utc)}_{digest}"


DEFAULT_MAX_SCANNER_MANIFEST_AGE_SEC: Final[float] = 900.0


def _validate_enriched_manifest_provenance(
    doc: Mapping[str, Any],
    *,
    as_of_utc: datetime | None = None,
    max_age_sec: float = DEFAULT_MAX_SCANNER_MANIFEST_AGE_SEC,
) -> tuple[datetime, str] | None:
    """Require valid generated_at_utc & 64-hex scan_code_digest (and causal freshness)."""
    raw_gen = doc.get("generated_at_utc") or doc.get("as_of_utc")
    if not isinstance(raw_gen, str) or not raw_gen.strip():
        return None
    try:
        gen_dt = _parse_alpaca_ts(raw_gen)
    except AlpacaSipBarsError:
        return None
    raw_digest = str(doc.get(SCAN_CODE_DIGEST_FIELD) or "").strip().lower()
    if not is_valid_sha256_hex(raw_digest):
        return None
    if as_of_utc is not None:
        as_of = _normalize_bar_ts_utc(as_of_utc)
        if gen_dt > as_of + timedelta(seconds=5):
            return None
        if (as_of - gen_dt).total_seconds() > max_age_sec:
            return None
    return gen_dt, raw_digest


def _extract_manifest_row_sec_entry(item: Mapping[str, Any]) -> tuple[str, str | None] | None:
    """Extract one row's atomic `(sec_flag, raw_timestamp)` pair without crossing row fields."""
    h128_sub = item.get("h128_detpregate")
    sub_flag = (
        str(h128_sub.get("sec_flag") or "").strip().upper() if isinstance(h128_sub, Mapping) else ""
    )
    top_flag = str(item.get("sec_flag") or "").strip().upper()
    fund_sub = item.get("fundamental_quality")
    has_dilution_bool = bool(
        item.get("dilution_risk_flag") is True
        or (isinstance(fund_sub, Mapping) and fund_sub.get("dilution_risk_flag") is True)
    )
    if top_flag in ADVERSE_DILUTION_SEC_FLAGS:
        flag = top_flag
    elif sub_flag in ADVERSE_DILUTION_SEC_FLAGS:
        flag = sub_flag
    elif has_dilution_bool:
        flag = "SHELF_TAKEDOWN_DILUTIVE"
    elif top_flag in EXEMPT_SEC_FLAGS:
        flag = top_flag
    elif sub_flag in EXEMPT_SEC_FLAGS:
        flag = sub_flag
    else:
        return None
    raw_ts = (
        item.get("sec_filing_ts_utc") or item.get("sec_accepted_at_utc") or item.get("filed_at_utc")
    )
    ts_str = raw_ts.strip() if isinstance(raw_ts, str) and raw_ts.strip() else None
    return flag, ts_str


def load_enriched_nms_rows(
    scanner_manifest_dir: Path | None,
    *,
    as_of_utc: datetime | None = None,
    max_manifest_age_sec: float = DEFAULT_MAX_SCANNER_MANIFEST_AGE_SEC,
) -> tuple[dict[str, dict[str, Any]], str]:
    """Load PIT-validated enriched NMS rows from grand_market_ranking or movers manifest."""
    if scanner_manifest_dir is None:
        return {}, "none"
    candidates = (
        (
            scanner_manifest_dir / "grand_market_ranking_manifest.json",
            "grand_market_ranking_manifest",
            (
                "top_candidates",
                "landscape_extreme_movers",
                "lossless_high_liq_mid_large_caps",
            ),
        ),
        (
            scanner_manifest_dir / "live_whole_market_movers_manifest.json",
            "live_whole_market_movers_manifest",
            (
                "entries",
                "early_stage_ignition_movers",
                "full_market_top_movers",
                "first_hint_unusual_volume_movers",
            ),
        ),
    )
    for path, label, keys in candidates:
        if not path.is_file():
            continue
        try:
            doc = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if not isinstance(doc, Mapping):
            continue
        prov = _validate_enriched_manifest_provenance(
            doc, as_of_utc=as_of_utc, max_age_sec=max_manifest_age_sec
        )
        if prov is None:
            continue
        gen_dt, doc_digest = prov
        rows_by_sym: dict[str, dict[str, Any]] = {}

        def _ingest(
            seq: Any,
            target: dict[str, dict[str, Any]] = rows_by_sym,
            gen_iso: str = gen_dt.isoformat(),
            digest_val: str = doc_digest,
            *,
            disarmed: bool = False,
        ) -> None:
            if not isinstance(seq, list):
                return
            for item in seq:
                if not isinstance(item, Mapping):
                    continue
                raw_sym = str(item.get("symbol") or "").strip().upper()
                if not raw_sym or not _SYMBOL_RE.fullmatch(raw_sym):
                    continue
                row_digest = item.get(SCAN_CODE_DIGEST_FIELD)
                if row_digest is not None:
                    norm_rd = str(row_digest).strip().lower()
                    if not is_valid_sha256_hex(norm_rd) or norm_rd != digest_val:
                        continue
                sec_entry = _extract_manifest_row_sec_entry(item)
                if raw_sym not in target:
                    row_copy = dict(item)
                    row_copy["_manifest_generated_at_utc"] = gen_iso
                    row_copy["_manifest_scan_code_digest"] = digest_val
                    row_copy["_sec_evidence_entries"] = [sec_entry] if sec_entry is not None else []
                    if disarmed:
                        row_copy["_disarmed_candidate"] = True
                    target[raw_sym] = row_copy
                else:
                    existing_row = target[raw_sym]
                    if disarmed:
                        existing_row["_disarmed_candidate"] = True
                    entries = existing_row.get("_sec_evidence_entries")
                    if not isinstance(entries, list):
                        init_entry = _extract_manifest_row_sec_entry(existing_row)
                        entries = [init_entry] if init_entry is not None else []
                        existing_row["_sec_evidence_entries"] = entries
                    if sec_entry is not None and sec_entry not in entries:
                        entries.append(sec_entry)

        def _mark_disarmed_symbols(
            raw_syms: Any,
            target: dict[str, dict[str, Any]] = rows_by_sym,
            gen_iso: str = gen_dt.isoformat(),
            digest_val: str = doc_digest,
        ) -> None:
            if not isinstance(raw_syms, list):
                return
            for entry in raw_syms:
                if not isinstance(entry, str):
                    continue
                sym_u = entry.strip().upper()
                if not sym_u or not _SYMBOL_RE.fullmatch(sym_u):
                    continue
                if sym_u in target:
                    target[sym_u]["_disarmed_candidate"] = True
                else:
                    target[sym_u] = {
                        "symbol": sym_u,
                        "_disarmed_candidate": True,
                        "_disarmed_symbol_only": True,
                        "_manifest_generated_at_utc": gen_iso,
                        "_manifest_scan_code_digest": digest_val,
                        "_sec_evidence_entries": [],
                    }

        for key in keys:
            _ingest(doc.get(key))
        tracks = doc.get("tracks")
        if isinstance(tracks, Mapping):
            for track_rows in tracks.values():
                _ingest(track_rows)
        _ingest(doc.get("disarmed_candidates"), disarmed=True)
        _mark_disarmed_symbols(doc.get("disarmed_symbols"))
        embedded = doc.get("grand_market_ranking")
        if isinstance(embedded, Mapping):
            for emb_key in (
                "top_candidates",
                "landscape_extreme_movers",
                "lossless_high_liq_mid_large_caps",
            ):
                _ingest(embedded.get(emb_key))
            _ingest(embedded.get("disarmed_candidates"), disarmed=True)
            _mark_disarmed_symbols(embedded.get("disarmed_symbols"))
        if rows_by_sym:
            return rows_by_sym, label
    return {}, "none"


def resolve_advisory_symbols(
    explicit_symbols: str | None,
    *,
    scanner_manifest_dir: Path | None = None,
    manifest_dir: Path | None = None,
    max_symbols: int = MAX_NMS_DAEMON_SYMBOLS,
    as_of_utc: datetime | None = None,
) -> tuple[tuple[str, ...], str, dict[str, dict[str, Any]]]:
    """Resolve active NMS advisory universe from CLI input, scanner manifests, or fallback."""
    enriched: dict[str, dict[str, Any]] = {}
    enriched_src = "none"
    for candidate_dir in (scanner_manifest_dir, manifest_dir):
        if candidate_dir is None:
            continue
        enriched, enriched_src = load_enriched_nms_rows(candidate_dir, as_of_utc=as_of_utc)
        if enriched:
            break

    if explicit_symbols is not None and explicit_symbols.strip():
        return normalize_symbols(explicit_symbols.split(",")), "explicit_symbols", enriched

    disarmed_syms = {k for k, v in enriched.items() if v.get("_disarmed_candidate")}
    active_keys = [k for k in enriched if k not in disarmed_syms]
    if len(active_keys) >= MIN_COHORT_SIZE:
        cap = max(MIN_COHORT_SIZE, int(max_symbols))
        picked = normalize_symbols(active_keys[:cap])
        return picked, f"enriched_nms:{enriched_src}", enriched

    fallback_syms = tuple(s for s in DEFAULT_NMS_FALLBACK_SYMBOLS if s not in disarmed_syms)
    if len(fallback_syms) < MIN_COHORT_SIZE:
        raise ValueError(
            f"Automatic NMS fallback has only {len(fallback_syms)} non-disarmed symbols "
            f"(need >= {MIN_COHORT_SIZE})."
        )
    return fallback_syms, "nms_liquid_fallback", enriched


def fetch_alpaca_sip_nbbo_quotes(
    symbols: Sequence[str],
    *,
    client: Any,
    now_utc: datetime | None = None,
    max_quote_age_sec: float = DEFAULT_MAX_BAR_AGE_SEC,
) -> tuple[dict[str, float], dict[str, datetime]]:
    """Fetch read-only live Alpaca SIP NBBO quotes; validate against post-fetch receipt clock."""
    quote_fn = getattr(client, "get_stock_latest_quote", None)
    if not callable(quote_fn):
        return {}, {}
    universe = normalize_symbols(symbols)
    req = StockLatestQuoteRequest(symbol_or_symbols=list(universe), feed=DataFeed.SIP)
    try:
        raw_quotes = quote_fn(req)
    except AlpacaSipBarsError:
        raise
    except Exception:  # noqa: BLE001
        return {}, {}
    # Capture validation clock AFTER retrieval so quotes emitted during the fetch aren't rejected.
    now = _normalize_bar_ts_utc(now_utc) if now_utc is not None else datetime.now(UTC)
    if not isinstance(raw_quotes, Mapping):
        return {}, {}

    spreads: dict[str, float] = {}
    timestamps: dict[str, datetime] = {}
    for raw_sym, quote in raw_quotes.items():
        sym = str(raw_sym).strip().upper()
        if sym not in universe:
            continue
        if isinstance(quote, Mapping):
            bid = _finite_float(quote.get("bp", quote.get("bid_price")))
            ask = _finite_float(quote.get("ap", quote.get("ask_price")))
            raw_ts = quote.get("t", quote.get("timestamp"))
        else:
            bid = _finite_float(getattr(quote, "bid_price", None))
            ask = _finite_float(getattr(quote, "ask_price", None))
            raw_ts = getattr(quote, "timestamp", None)
        quote_ts: datetime | None = None
        if isinstance(raw_ts, datetime):
            if raw_ts.tzinfo is None or raw_ts.utcoffset() is None:
                continue
            quote_ts = raw_ts.astimezone(UTC)
        elif isinstance(raw_ts, str) and raw_ts.strip():
            try:
                quote_ts = _parse_alpaca_ts(raw_ts)
            except AlpacaSipBarsError as exc:
                if exc.state == "DEPENDENCY_TIMEOUT":
                    raise
                quote_ts = None
        # Fail closed: reject missing, naive, unparseable, future, or stale timestamps.
        if quote_ts is None:
            continue
        age_sec = (now - quote_ts).total_seconds()
        if age_sec < 0.0 or age_sec > max_quote_age_sec:
            continue
        if bid is not None and ask is not None and bid > 0.0 and ask >= bid:
            mid = (bid + ask) * 0.5
            timestamps[sym] = quote_ts
            spreads[sym] = round(((ask - bid) / mid) * 10_000.0, 4)
    return spreads, timestamps


def _classify_sec_filing_flag(filing: Mapping[str, Any]) -> str:
    """Map one strictly PIT SEC filing record to DetPreGate's SEC flag taxonomy."""
    explicit_flag = str(filing.get("sec_flag") or "").strip().upper()
    if (
        explicit_flag in EXEMPT_SEC_FLAGS
        or explicit_flag in ADVERSE_DILUTION_SEC_FLAGS
        or explicit_flag == "NONE"
    ):
        return explicit_flag
    form = str(filing.get("form") or "").strip().upper()
    raw_items = filing.get("items")
    if isinstance(raw_items, list):
        items_text = " ".join(str(it) for it in raw_items).upper()
    else:
        items_text = str(raw_items or "").upper()
    desc_text = " ".join(
        str(filing.get(k) or "") for k in ("description", "title", "subtype", "summary")
    ).upper()
    combined = f"{items_text} {desc_text}"

    if form == "424B5":
        if any(
            tok in combined
            for tok in ("SENIOR NOTES", "STRAIGHT DEBT", "DEBENTURE", "NOTES DUE", "FIXED RATE")
        ):
            return "STRAIGHT_DEBT_424B5"
        if "ATM" in combined or "AT-THE-MARKET" in combined:
            return "ATM_424B5_DILUTION"
        return "EQUITY_OFFERING_424B5"
    if form == "S-3ASR":
        return "WKSI_S3ASR_ROUTINE"
    if form in {"S-3", "S-3/A"}:
        return "S3_BABY_SHELF_DILUTION"
    if form in {"S-1", "S-1/A"}:
        return "S1_RESALE_OVERHANG"
    if form.startswith("8-K"):
        if "REVERSE SPLIT" in combined or "REVERSE STOCK SPLIT" in combined:
            return "REVERSE_SPLIT_8K"
        if "WARRANT INDUCEMENT" in combined:
            return "WARRANT_INDUCEMENT_8K"
        if "CONVERTIBLE" in combined and "PIPE" in combined:
            return "CONVERTIBLE_TOXIC_PIPE"
    if form.startswith(("10-K", "10-Q")) and "GOING CONCERN" in combined:
        return "GOING_CONCERN_10K_10Q"
    return "NONE"


def _sec_timestamp_in_mode_window(ts_utc: datetime, mode: PreGateMode) -> bool:
    utc_dt = _normalize_bar_ts_utc(ts_utc)
    if is_sealed_holdout_timestamp(utc_dt):
        return False
    if mode == "prewall_pit":
        return utc_dt <= PREWALL_MAX_UTC
    return utc_dt >= PROSPECTIVE_PAPER_START_UTC


def resolve_pit_sec_flags(
    symbols: Sequence[str],
    *,
    as_of_utc: datetime,
    mode: PreGateMode,
    sec_parquet_dir: Path | None = None,
    sec_offline_filings: Mapping[str, Sequence[Mapping[str, Any]]] | None = None,
    enriched_nms_rows: Mapping[str, Mapping[str, Any]] | None = None,
) -> tuple[dict[str, tuple[str, datetime]], dict[str, Any]]:
    """Resolve offline-cached EdgarTools PIT SEC flags (`allow_network=False`, zero stubs)."""
    as_of = _normalize_bar_ts_utc(as_of_utc)
    reqs = sorted({s.strip().upper() for s in symbols if isinstance(s, str) and s.strip()})
    eff_parquet_dir = sec_parquet_dir
    if eff_parquet_dir is None:
        raw_env_dir = os.environ.get(SEC_PARQUET_DIR_ENV, "").strip()
        if raw_env_dir:
            eff_parquet_dir = Path(raw_env_dir)

    offline_dict: dict[str, list[dict[str, Any]]] | None = None
    if sec_offline_filings is not None:
        offline_dict = {
            str(k).strip().upper(): [dict(item) for item in v]
            for k, v in sec_offline_filings.items()
        }

    raw_by_sym: dict[str, list[dict[str, Any]]] = {}
    sym_incomplete_or_unparseable: set[str] = set()
    edgar_source = "offline_empty_fail_closed"
    edgar_version: str | None = None
    edgar_ok = False
    lookback_cutoff = as_of - timedelta(days=30)
    try:
        rep = disc.load_causal_sec_catalysts(
            reqs,
            as_of_utc=as_of.isoformat(),
            offline_filings=offline_dict,
            allow_network=False,
            lookback_days=30,
            parquet_dir=eff_parquet_dir,
            include_expanded_forms=True,
        )
        edgar_source = str(rep.get("source") or edgar_source)
        # `offline_empty_fail_closed` signals missing SEC coverage, NOT verified zero filings.
        edgar_ok = edgar_source in {"offline_filings_dict", "prewall_sec_filings_parquet"}
        edgar_version = (
            str(rep.get("edgartools_version")) if rep.get("edgartools_version") else None
        )
        by_sym_rep = rep.get("by_symbol") if isinstance(rep.get("by_symbol"), Mapping) else {}
        for sym in reqs:
            rec = by_sym_rep.get(sym) if isinstance(by_sym_rep, Mapping) else None
            if isinstance(rec, Mapping):
                if int(rec.get("excluded_unparseable_filings") or 0) > 0:
                    sym_incomplete_or_unparseable.add(sym)
                rep_filings = (
                    [dict(f) for f in rec["filings"] if isinstance(f, Mapping)]
                    if isinstance(rec.get("filings"), list)
                    else []
                )
                if offline_dict is not None:
                    # Scan ALL supplied offline filings (avoid discovery recent[:10] truncation).
                    raw_by_sym[sym] = list(offline_dict.get(sym, []))
                else:
                    if int(rec.get("recent_filings_count") or 0) > len(rep_filings):
                        sym_incomplete_or_unparseable.add(sym)
                    raw_by_sym[sym] = rep_filings
            elif offline_dict is not None:
                raw_by_sym[sym] = list(offline_dict.get(sym, []))
    except Exception:  # noqa: BLE001
        edgar_source = "offline_edgar_error_fail_closed"
        edgar_ok = False

    # When loading from local SEC parquet, inspect raw parquet rows directly for ALL symbols
    # (preserving raw timezone-naive timestamps and deduplicated eligible-form completeness).
    if offline_dict is None and edgar_source == "prewall_sec_filings_parquet" and reqs:
        pub_dir = (
            eff_parquet_dir
            if eff_parquet_dir is not None
            else (disc.DEFAULT_MARKET_DATA_ROOT / "public-tables")
        )
        filings_pq = pub_dir / "sec_filings.parquet"
        symbols_pq = pub_dir / "sec_symbols.parquet"
        if filings_pq.is_file() and symbols_pq.is_file():
            active_forms = getattr(
                disc,
                "_SEC_EXPANDED_CATALYST_FORMS",
                frozenset({"8-K", "8-K/A", "10-Q", "10-K", "4", "4/A", "S-3", "S-3/A", "424B5"}),
            )
            try:
                sym_lf = (
                    pl.scan_parquet(str(symbols_pq))
                    .select(
                        pl.col("cik").cast(pl.Int64),
                        pl.col("symbol").cast(pl.String).str.to_uppercase().alias("symbol"),
                    )
                    .filter(pl.col("symbol").is_in(reqs))
                    .unique(subset=["cik", "symbol"])
                )
                max_sec_dt = min(as_of, PREWALL_MAX_UTC) if mode == "prewall_pit" else as_of
                max_filed_iso = max_sec_dt.date().isoformat()
                min_filed_iso = (lookback_cutoff - timedelta(days=2)).date().isoformat()
                filed_date_col = pl.col("filed").str.slice(0, 10)
                accepted_date_col = pl.col("accepted").str.slice(0, 10)
                filed_in_bound = (
                    pl.col("filed").is_null()
                    | (pl.col("filed").str.strip_chars() == "")
                    | ((filed_date_col >= min_filed_iso) & (filed_date_col <= max_filed_iso))
                )
                accepted_not_future = (
                    pl.col("accepted").is_null()
                    | (pl.col("accepted").str.strip_chars() == "")
                    | (
                        ~accepted_date_col.str.contains(r"^\d{4}-\d{2}-\d{2}$")
                        | (accepted_date_col <= max_filed_iso)
                    )
                )
                fil_lf = (
                    pl.scan_parquet(str(filings_pq))
                    .select(
                        pl.col("cik").cast(pl.Int64),
                        pl.col("filed").cast(pl.String),
                        pl.col("accepted").cast(pl.String),
                        pl.col("form").cast(pl.String).str.to_uppercase().alias("form"),
                        pl.col("items").cast(pl.String).fill_null(""),
                    )
                    .filter(
                        pl.col("form").is_in(sorted(active_forms))
                        & filed_in_bound
                        & accepted_not_future
                    )
                )
                joined = fil_lf.join(sym_lf, on="cik", how="inner").collect()
                full_by_sym: dict[str, list[dict[str, Any]]] = {s: [] for s in reqs}
                for prow in joined.iter_rows(named=True):
                    full_by_sym[str(prow["symbol"])].append(
                        {
                            "form": str(prow["form"]),
                            "filed": str(prow["filed"]),
                            "accepted_at_utc": str(prow["accepted"]),
                            "items": str(prow["items"]),
                        }
                    )
                for s in reqs:
                    raw_by_sym[s] = full_by_sym[s]
                    rec_s = by_sym_rep.get(s) if isinstance(by_sym_rep, Mapping) else None
                    expected_recent = (
                        int(rec_s.get("recent_filings_count") or 0)
                        if isinstance(rec_s, Mapping)
                        else 0
                    )
                    unparseable_cnt = (
                        int(rec_s.get("excluded_unparseable_filings") or 0)
                        if isinstance(rec_s, Mapping)
                        else 0
                    )
                    unique_recent_keys: set[tuple[str, str, str]] = set()
                    recovered_unparseable = False
                    for r_item in full_by_sym[s]:
                        r_form = str(r_item.get("form") or "").strip().upper()
                        if r_form not in active_forms:
                            continue
                        raw_r_acc = r_item.get("accepted_at_utc") or r_item.get("accepted")
                        if not isinstance(raw_r_acc, str) or not raw_r_acc.strip():
                            recovered_unparseable = True
                            continue
                        try:
                            r_dt = _parse_alpaca_ts(raw_r_acc)
                        except AlpacaSipBarsError:
                            recovered_unparseable = True
                            continue
                        if lookback_cutoff <= r_dt <= as_of:
                            unique_recent_keys.add(
                                (r_form, r_dt.isoformat(), str(r_item.get("items") or "").strip())
                            )
                    if (
                        recovered_unparseable
                        or unparseable_cnt > 0
                        or len(unique_recent_keys) < expected_recent
                    ):
                        sym_incomplete_or_unparseable.add(s)
                    elif (
                        s in sym_incomplete_or_unparseable
                        and len(unique_recent_keys) >= expected_recent
                    ):
                        # Clear truncation once unique eligible-form rows cover expected_recent.
                        sym_incomplete_or_unparseable.discard(s)
            except Exception:  # noqa: BLE001
                sym_incomplete_or_unparseable.update(reqs)
        else:
            # Fail closed when discovery claimed parquet coverage but files cannot be re-verified.
            sym_incomplete_or_unparseable.update(reqs)

    out: dict[str, tuple[str, datetime]] = {}
    unverified_syms: list[str] = []
    adverse_count = 0
    exempt_count = 0
    for sym in reqs:
        chosen_flag = "NONE"
        chosen_ts = as_of
        sym_pit_ok = edgar_ok and (sym not in sym_incomplete_or_unparseable)
        filings = raw_by_sym.get(sym, [])
        for filing in filings:
            raw_acc = filing.get("accepted_at_utc") or filing.get("accepted")
            if not isinstance(raw_acc, str) or not raw_acc.strip():
                sym_pit_ok = False
                continue
            try:
                acc_dt = _parse_alpaca_ts(raw_acc)
            except AlpacaSipBarsError:
                sym_pit_ok = False
                continue
            if acc_dt > as_of or acc_dt < lookback_cutoff:
                continue
            if not _sec_timestamp_in_mode_window(acc_dt, mode):
                continue
            flag = _classify_sec_filing_flag(filing)
            # Keep scanning all filings so later unparseable timestamps still mark sym_pit_ok=False.
            if (
                flag in ADVERSE_DILUTION_SEC_FLAGS and chosen_flag not in ADVERSE_DILUTION_SEC_FLAGS
            ) or (flag in EXEMPT_SEC_FLAGS and chosen_flag == "NONE"):
                chosen_flag = flag
                chosen_ts = acc_dt

        # Scanner-manifest SEC check: evaluate every atomic (flag, raw_ts) evidence pair for
        # causal eligibility BEFORE selecting winning evidence (adverse overrides exempt/NONE).
        if chosen_flag not in ADVERSE_DILUTION_SEC_FLAGS and enriched_nms_rows is not None:
            nms_row = enriched_nms_rows.get(sym)
            if isinstance(nms_row, Mapping):
                raw_entries = nms_row.get("_sec_evidence_entries")
                nms_entries: list[tuple[str, str | None]] = []
                if isinstance(raw_entries, list) and raw_entries:
                    for raw_e in raw_entries:
                        if isinstance(raw_e, (tuple, list)) and len(raw_e) == 2:
                            e_flag = str(raw_e[0] or "").strip().upper()
                            e_ts = (
                                str(raw_e[1]).strip()
                                if isinstance(raw_e[1], str) and raw_e[1].strip()
                                else None
                            )
                            if e_flag in ADVERSE_DILUTION_SEC_FLAGS or e_flag in EXEMPT_SEC_FLAGS:
                                nms_entries.append((e_flag, e_ts))
                else:
                    single_entry = _extract_manifest_row_sec_entry(nms_row)
                    if single_entry is not None:
                        nms_entries.append(single_entry)

                causal_adverse: tuple[str, datetime] | None = None
                causal_exempt: tuple[str, datetime] | None = None
                for e_flag, e_raw_ts in nms_entries:
                    if e_raw_ts is None:
                        sym_pit_ok = False
                        continue
                    try:
                        e_dt = _parse_alpaca_ts(e_raw_ts)
                    except AlpacaSipBarsError:
                        sym_pit_ok = False
                        continue
                    # Future or out-of-window filings are causally ineligible at as_of.
                    if e_dt > as_of or not _sec_timestamp_in_mode_window(e_dt, mode):
                        continue
                    if e_flag in ADVERSE_DILUTION_SEC_FLAGS:
                        if causal_adverse is None or e_dt > causal_adverse[1]:
                            causal_adverse = (e_flag, e_dt)
                    elif e_flag in EXEMPT_SEC_FLAGS and (
                        causal_exempt is None or e_dt > causal_exempt[1]
                    ):
                        causal_exempt = (e_flag, e_dt)

                if causal_adverse is not None:
                    chosen_flag, chosen_ts = causal_adverse
                elif chosen_flag == "NONE" and causal_exempt is not None:
                    chosen_flag, chosen_ts = causal_exempt

        if not sym_pit_ok:
            unverified_syms.append(sym)
        if chosen_flag in ADVERSE_DILUTION_SEC_FLAGS:
            adverse_count += 1
        elif chosen_flag in EXEMPT_SEC_FLAGS:
            exempt_count += 1
        out[sym] = (chosen_flag, chosen_ts)

    meta = {
        "source": edgar_source,
        "edgartools_version": edgar_version,
        "allow_network": False,
        "pit_safe": bool(edgar_ok and not unverified_syms),
        "edgar_loader_ok": edgar_ok,
        "unverified_symbols": unverified_syms,
        "symbols_checked": len(reqs),
        "adverse_flags_count": adverse_count,
        "exempt_flags_count": exempt_count,
    }
    return out, meta


def measure_alert_age_sec(
    *,
    bar_ts_utc: datetime,
    eval_now_utc: datetime,
    is_synthetic: bool,
) -> tuple[float, bool, datetime]:
    """Return ``(alert_age_sec, bar_confirmed, alert_decision_ts_utc)``.

    Alpaca 1m bars are stamped at bar OPEN; confirmation occurs at ``bar_ts_utc + 60s``.
    """
    bar_open = _normalize_bar_ts_utc(bar_ts_utc)
    now = _normalize_bar_ts_utc(eval_now_utc)
    if is_synthetic:
        return round(max(0.0, (now - bar_open).total_seconds()), 6), True, bar_open
    bar_close = bar_open + timedelta(minutes=1)
    if now >= bar_close:
        return round((now - bar_close).total_seconds(), 6), True, bar_close
    return round((now - bar_open).total_seconds(), 6), False, bar_open


def measure_clock_skew_sec(
    *,
    eval_now_utc: datetime,
    server_timestamps_utc: Sequence[datetime],
    explicit_clock_skew_sec: float | None = None,
    is_synthetic: bool = False,
) -> tuple[float | None, str]:
    """Measure genuine signed clock offset without clamping historical bars to 0.0."""
    if explicit_clock_skew_sec is not None:
        val = _finite_float(explicit_clock_skew_sec)
        if val is not None:
            return round(val, 6), "explicit_measurement"
    if is_synthetic:
        return 0.0, "offline_synthetic_clock"
    now = _normalize_bar_ts_utc(eval_now_utc)
    if server_timestamps_utc:
        deltas = [(_normalize_bar_ts_utc(ts) - now).total_seconds() for ts in server_timestamps_utc]
        # Preserve signed offset of freshest server quote/clock reading (never clamp <0 to 0).
        nearest_delta = max(deltas)
        return round(nearest_delta, 6), "sip_quote_timestamps"
    return None, "unavailable"


def _resolve_spread_bps(
    *,
    symbol: str,
    row: Mapping[str, Any],
    nbbo_spreads_bps: Mapping[str, float] | None,
    enriched_nms_rows: Mapping[str, Mapping[str, Any]] | None,
    is_synthetic: bool = False,
) -> tuple[float | None, str]:
    """Resolve real spread_bps from live NBBO, bar column, or validated NMS row; never fabricate."""
    if nbbo_spreads_bps is not None:
        nbbo = _finite_float(nbbo_spreads_bps.get(symbol))
        if nbbo is not None and nbbo > 0.0:
            return round(nbbo, 4), "alpaca_sip_nbbo"
    row_spread = _finite_float(row.get("spread_bps"))
    if row_spread is not None and row_spread > 0.0:
        return round(row_spread, 4), "bars_df"
    if enriched_nms_rows is not None:
        nms_row = enriched_nms_rows.get(symbol)
        if isinstance(nms_row, Mapping):
            nms_spread = _finite_float(nms_row.get("spread_bps"))
            if nms_spread is not None and nms_spread > 0.0:
                return round(nms_spread, 4), "enriched_nms_row"
    if is_synthetic:
        high = _finite_float(row.get("high"))
        low = _finite_float(row.get("low"))
        close = _finite_float(row.get("close"))
        if (
            high is not None
            and low is not None
            and close is not None
            and close > 0.0
            and high >= low
        ):
            proxy = ((high - low) / close) * 10_000.0 * 0.1
            return round(max(0.5, min(500.0, proxy)), 4), "offline_synthetic_bar_fixture"
        return 10.0, "offline_synthetic_bar_fixture"
    return None, "unavailable"


def _resolve_alert_ledger_path(
    *,
    alert_ledger_db_path: Path | None,
    manifest_dir: Path,
    feed: str,
) -> Path:
    """Resolve feed-isolated default ledger path unless explicitly overridden."""
    if alert_ledger_db_path is not None:
        return alert_ledger_db_path
    if raw_env := os.environ.get(ALERT_LEDGER_DB_ENV, "").strip():
        return Path(raw_env)
    filename = (
        ALERT_LEDGER_SYNTHETIC_FILENAME if feed == "offline_synthetic" else ALERT_LEDGER_FILENAME
    )
    return manifest_dir / filename


def _assert_isolated_ledger_path(db_path: Path) -> Path:
    """Refuse to open or mutate the protected OpenBB state directory (PR #374 boundary)."""
    resolved = db_path.expanduser().resolve(strict=False)
    protected_root = (Path.home() / ".local" / "state" / "noesis-openbb").resolve(strict=False)
    if resolved == protected_root or protected_root in resolved.parents:
        raise RuntimeError(
            f"Refusing to write daemon alert ledger inside protected OpenBB state dir: {resolved}"
        )
    if any(part == "noesis-openbb" for part in resolved.parts):
        raise RuntimeError(
            f"Refusing to target protected noesis-openbb state path for daemon ledger: {resolved}"
        )
    return resolved


def _parse_ledger_ts_utc(raw: Any, *, field_name: str) -> datetime:
    """Parse persisted ISO-8601 timestamp into UTC, failing closed on naive/overflow/corrupt."""
    if not isinstance(raw, str) or not raw.strip():
        raise RuntimeError(f"Corrupt {field_name}={raw!r}: expected ISO-8601 string")
    try:
        parsed = datetime.fromisoformat(raw.strip())
        if parsed.tzinfo is None or parsed.utcoffset() is None:
            raise ValueError("naive timestamp")
        utc_dt = _normalize_bar_ts_utc(parsed)
        # Validate ET zone conversion upfront so extreme dates cannot overflow downstream.
        _ = utc_dt.astimezone(NY_TZ)
        return utc_dt
    except (ValueError, TypeError, OverflowError) as exc:
        raise RuntimeError(f"Corrupt {field_name}={raw!r}: {exc}") from exc


MAX_PERSISTED_DECIMAL_ABS: Final[Decimal] = Decimal("1e12")
MIN_POSITIVE_PRICE_DECIMAL: Final[Decimal] = Decimal("1e-9")


def _parse_finite_decimal(raw: Any, *, field_name: str, positive: bool = False) -> Decimal:
    """Parse a persisted Decimal strictly rejecting NaN, Infinity, extreme exponents, or <=0."""
    if raw is None or isinstance(raw, bool):
        raise RuntimeError(f"Corrupt {field_name}={raw!r}: expected finite decimal")
    try:
        val = Decimal(str(raw).strip())
        if not val.is_finite():
            raise RuntimeError(f"Corrupt {field_name}={raw!r}: non-finite decimal")
        if val.copy_abs() > MAX_PERSISTED_DECIMAL_ABS:
            raise RuntimeError(f"Corrupt {field_name}={raw!r}: decimal magnitude exceeds bound")
        if positive and val < MIN_POSITIVE_PRICE_DECIMAL:
            raise RuntimeError(f"Corrupt {field_name}={raw!r}: expected bounded positive decimal")
    except RuntimeError:
        raise
    except (DecimalException, ValueError, TypeError) as exc:
        raise RuntimeError(f"Corrupt {field_name}={raw!r}: {exc}") from exc
    return val


def _parse_strict_json_object(raw: Any, *, field_name: str) -> dict[str, Any]:
    """Parse a JSON object strictly rejecting non-finite floats (1e999, NaN, Infinity)."""
    if not isinstance(raw, str) or not raw.strip():
        raise RuntimeError(f"Corrupt {field_name}: expected non-empty JSON object string")

    def _strict_float(token: str) -> float:
        val = float(token)
        if not math.isfinite(val):
            raise ValueError(f"Non-finite JSON float: {token!r}")
        return val

    def _strict_const(token: str) -> Any:
        raise ValueError(f"Non-finite JSON constant: {token!r}")

    try:
        parsed = json.loads(raw, parse_float=_strict_float, parse_constant=_strict_const)
    except (json.JSONDecodeError, TypeError, ValueError, OverflowError) as exc:
        raise RuntimeError(f"Corrupt {field_name} JSON: {exc}") from exc
    if not isinstance(parsed, dict):
        raise RuntimeError(f"Corrupt {field_name} JSON (expected object)")
    return parsed


_HORIZON_MINUTES_BY_KEY: Final[dict[str, int]] = {"5m": 5, "15m": 15, "60m": 60}


def _require_aware_utc(dt: datetime, *, field_name: str) -> datetime:
    """Require a timezone-aware datetime and normalize to UTC; reject naive timestamps."""
    if not isinstance(dt, datetime) or dt.tzinfo is None or dt.utcoffset() is None:
        raise RuntimeError(f"Corrupt {field_name}={dt!r}: naive or non-datetime timestamp")
    try:
        utc_dt = _normalize_bar_ts_utc(dt)
        _ = utc_dt.astimezone(NY_TZ)
        return utc_dt
    except (ValueError, TypeError, OverflowError) as exc:
        raise RuntimeError(f"Corrupt {field_name}={dt!r}: {exc}") from exc


def _legacy_fixed_et_rth_close_utc(alert_ts_utc: datetime) -> datetime:
    """Return the pre-ADR-0064 hardcoded 16:00 ET close instant for base-to-head quarantine."""
    et_dt = _require_aware_utc(alert_ts_utc, field_name="alert_ts_utc").astimezone(NY_TZ)
    return datetime(
        et_dt.year, et_dt.month, et_dt.day, RTH_CLOSE_HOUR, 0, 0, tzinfo=NY_TZ
    ).astimezone(UTC)


def _is_genuine_xnys_early_close_day(alert_ts_utc: datetime, canonical_close: datetime) -> bool:
    """True iff `alert_ts_utc`'s ET date is an XNYS session closing earlier than 16:00 ET."""
    et_dt = _require_aware_utc(alert_ts_utc, field_name="alert_ts_utc").astimezone(NY_TZ)
    et_midnight = datetime(et_dt.year, et_dt.month, et_dt.day, 0, 0, 0, tzinfo=NY_TZ).astimezone(
        UTC
    )
    legacy_close = _legacy_fixed_et_rth_close_utc(alert_ts_utc)
    return et_midnight < canonical_close < legacy_close


def _validate_graded_horizon_bar_ts(
    *,
    case_id: str,
    horizon_key: str,
    horizon_minutes: int,
    alert_ts_utc: datetime,
    bar_ts_utc: datetime | None,
    rth_clamped: bool,
    rth_close_override: datetime | None = None,
) -> datetime:
    """Enforce strict aware UTC, causal & horizon-target bounds on GRADED forward bar timestamps."""
    if bar_ts_utc is None:
        raise RuntimeError(
            f"Corrupt GRADED horizon {horizon_key}: missing bar_ts_utc for {case_id}"
        )
    bar_dt = _require_aware_utc(
        bar_ts_utc, field_name=f"GRADED.bar_ts_utc({case_id}:{horizon_key})"
    )
    if is_sealed_holdout_timestamp(bar_dt):
        raise RuntimeError(
            f"Corrupt GRADED horizon {horizon_key}: sealed holdout bar_ts_utc "
            f"{bar_dt.isoformat()} for {case_id}"
        )
    rth_close = (
        _require_aware_utc(rth_close_override, field_name="rth_close_override")
        if rth_close_override is not None
        else compute_et_rth_close_utc(alert_ts_utc)
    )
    if alert_ts_utc >= rth_close:
        raise RuntimeError(
            f"Corrupt GRADED horizon {horizon_key}: after-hours alert cannot be GRADED "
            f"for {case_id}"
        )
    raw_target = alert_ts_utc + timedelta(minutes=horizon_minutes)
    expected_clamped = raw_target > rth_close
    effective_target = min(raw_target, rth_close)
    if bool(rth_clamped) != expected_clamped:
        raise RuntimeError(
            f"Corrupt GRADED horizon {horizon_key}: rth_clamped={rth_clamped!r} "
            f"!= {expected_clamped!r} for {case_id}"
        )
    if bar_dt <= alert_ts_utc:
        raise RuntimeError(
            f"Corrupt GRADED horizon {horizon_key}: non-causal bar_ts_utc "
            f"{bar_dt.isoformat()} <= alert_ts_utc {alert_ts_utc.isoformat()} for {case_id}"
        )
    if bar_dt > effective_target:
        raise RuntimeError(
            f"Corrupt GRADED horizon {horizon_key}: bar_ts_utc {bar_dt.isoformat()} "
            f"exceeds target {effective_target.isoformat()} for {case_id}"
        )
    if bar_dt < effective_target - timedelta(seconds=60):
        raise RuntimeError(
            f"Corrupt GRADED horizon {horizon_key}: bar_ts_utc {bar_dt.isoformat()} "
            f"more than 60s before target {effective_target.isoformat()} for {case_id}"
        )
    return bar_dt


class AppendOnlyAlertLedger:
    """Append-only SQLite WAL alert ledger compatible with PR #374 watched.sqlite3 schema.

    Maintains:
    - `alerts(seq, identity, emitted, feed, pool, payload)`: identical 6-column schema &
      idempotent replay invariant to PR #374 `openbb_backend/display_store.py`.
    - `alert_grading_queue`: decoupled forward-outcome queue tracking emitted alerts until
      strictly mature per-symbol for `grade_sip_forward_outcomes`.
    - `alert_horizon_outcomes`: immutable per-`(case_id, horizon)` outcome store preventing
      evidence overwrite or duplicate grade counts across multi-horizon updates.
    """

    def __init__(self, db_path: str | Path) -> None:
        self._db_path = _assert_isolated_ledger_path(Path(db_path))
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    @property
    def db_path(self) -> Path:
        return self._db_path

    def _connect(self) -> sqlite3.Connection:
        con = sqlite3.connect(self._db_path, timeout=30.0)
        con.execute("PRAGMA journal_mode=WAL")
        con.execute("PRAGMA synchronous=NORMAL")
        con.execute("PRAGMA busy_timeout=5000")
        con.execute("PRAGMA trusted_schema=OFF")
        return con

    def _init_schema(self) -> None:
        with self._connect() as con:
            # PR #374 `watched.sqlite3` compatible append-only alerts table.
            con.execute(
                """
                CREATE TABLE IF NOT EXISTS alerts (
                    seq INTEGER PRIMARY KEY,
                    identity TEXT UNIQUE NOT NULL,
                    emitted TEXT NOT NULL,
                    feed TEXT NOT NULL,
                    pool TEXT NOT NULL,
                    payload TEXT NOT NULL
                ) STRICT
                """
            )
            con.execute("CREATE INDEX IF NOT EXISTS alerts_emitted ON alerts (emitted)")
            con.execute(
                """
                CREATE TABLE IF NOT EXISTS alert_grading_queue (
                    case_id TEXT PRIMARY KEY,
                    identity TEXT UNIQUE NOT NULL,
                    mode TEXT NOT NULL,
                    feed TEXT NOT NULL DEFAULT '',
                    symbol TEXT NOT NULL,
                    alert_ts_utc TEXT NOT NULL,
                    et_date TEXT NOT NULL,
                    entry_price TEXT NOT NULL,
                    side TEXT NOT NULL,
                    scan_code_digest TEXT NOT NULL,
                    emitted_at_utc TEXT NOT NULL,
                    effective_verdict TEXT,
                    horizon_5m_graded INTEGER NOT NULL DEFAULT 0,
                    horizon_15m_graded INTEGER NOT NULL DEFAULT 0,
                    horizon_60m_graded INTEGER NOT NULL DEFAULT 0,
                    right_censored INTEGER NOT NULL DEFAULT 0,
                    last_graded_at_utc TEXT,
                    outcome_json TEXT
                ) STRICT
                """
            )
            q_cols = {
                str(r[1]) for r in con.execute("PRAGMA table_info(alert_grading_queue)").fetchall()
            }
            if "effective_verdict" not in q_cols:
                con.execute("ALTER TABLE alert_grading_queue ADD COLUMN effective_verdict TEXT")
            if "feed" not in q_cols:
                con.execute(
                    "ALTER TABLE alert_grading_queue ADD COLUMN feed TEXT NOT NULL DEFAULT ''"
                )
                con.execute(
                    """
                    UPDATE alert_grading_queue
                    SET feed = COALESCE(
                        (
                            SELECT a.feed
                            FROM alerts a
                            WHERE a.identity = alert_grading_queue.identity
                        ),
                        ''
                    )
                    WHERE feed = ''
                    """
                )
            con.execute(
                "CREATE INDEX IF NOT EXISTS queue_mode_sym_day "
                "ON alert_grading_queue (mode, symbol, et_date, alert_ts_utc)"
            )
            con.execute(
                "CREATE INDEX IF NOT EXISTS queue_mode_feed_sym_day "
                "ON alert_grading_queue (mode, feed, symbol, et_date, alert_ts_utc)"
            )
            con.execute(
                """
                CREATE TABLE IF NOT EXISTS alert_horizon_outcomes (
                    case_id TEXT NOT NULL,
                    horizon TEXT NOT NULL CHECK(horizon IN ('5m', '15m', '60m')),
                    status TEXT NOT NULL CHECK(status IN ('GRADED', 'RIGHT_CENSORED')),
                    fwd_bps TEXT,
                    outcome_json TEXT NOT NULL,
                    recorded_at_utc TEXT NOT NULL,
                    PRIMARY KEY (case_id, horizon)
                ) STRICT
                """
            )

    def list_pending_symbols_and_earliest_ts(
        self,
        *,
        mode: PreGateMode,
        et_date: str | None = None,
        feed: str | None = None,
    ) -> tuple[tuple[str, ...], datetime | None]:
        """Return symbols with ungraded alerts and earliest pending alert timestamp."""
        sql = (
            "SELECT case_id, symbol, alert_ts_utc, "
            "horizon_5m_graded, horizon_15m_graded, horizon_60m_graded, right_censored "
            "FROM alert_grading_queue "
            "WHERE mode = ? "
            "AND (horizon_5m_graded = 0 OR horizon_15m_graded = 0 OR horizon_60m_graded = 0)"
        )
        params: list[Any] = [mode]
        if et_date is not None:
            sql += " AND et_date = ?"
            params.append(et_date)
        if feed is not None:
            sql += " AND feed = ?"
            params.append(feed)
        with self._connect() as con:
            rows = con.execute(sql, tuple(params)).fetchall()
            syms_set: set[str] = set()
            earliest: datetime | None = None
            for case_id, raw_sym, raw_ts, g5, g15, g60, rc_flag in rows:
                ts = _parse_ledger_ts_utc(raw_ts, field_name="alert_grading_queue.alert_ts_utc")
                rth_close = compute_et_rth_close_utc(ts)
                # P1-3 (ADR-0064): exclude terminal quarantined legacy post-early-close rows
                # committed under pre-ADR-0064 16:00 ET close from pending SIP fetch discovery
                # while preserving append-only SQLite history and failing closed on corruption.
                if (
                    int(rc_flag) == 0
                    and (int(g5) == 1 or int(g15) == 1 or int(g60) == 1)
                    and ts >= rth_close
                    and _is_genuine_xnys_early_close_day(ts, rth_close)
                ):
                    legacy_close = _legacy_fixed_et_rth_close_utc(ts)
                    h_rows = con.execute(
                        "SELECT horizon, status, outcome_json, recorded_at_utc "
                        "FROM alert_horizon_outcomes WHERE case_id = ?",
                        (str(case_id),),
                    ).fetchall()
                    if h_rows and all(str(r[1]) == "GRADED" for r in h_rows):
                        for h_key, _status, h_json, h_rec in h_rows:
                            hk = str(h_key)
                            if hk not in _HORIZON_MINUTES_BY_KEY:
                                raise RuntimeError(
                                    f"Corrupt alert_horizon_outcomes.horizon={h_key!r}"
                                )
                            h_doc = _parse_strict_json_object(
                                h_json,
                                field_name=f"alert_horizon_outcomes.outcome_json({case_id}:{hk})",
                            )
                            raw_bar_ts = h_doc.get("bar_ts_utc")
                            bar_ts = (
                                _parse_ledger_ts_utc(
                                    raw_bar_ts,
                                    field_name=f"alert_horizon_outcomes.bar_ts_utc({case_id}:{hk})",
                                )
                                if raw_bar_ts is not None
                                else None
                            )
                            rec_ts = _parse_ledger_ts_utc(
                                h_rec,
                                field_name=f"alert_horizon_outcomes.recorded_at_utc({case_id}:{hk})",
                            )
                            h_min = _HORIZON_MINUTES_BY_KEY[hk]
                            _validate_graded_horizon_bar_ts(
                                case_id=str(case_id),
                                horizon_key=hk,
                                horizon_minutes=h_min,
                                alert_ts_utc=ts,
                                bar_ts_utc=bar_ts,
                                rth_clamped=bool(h_doc.get("rth_clamped")),
                                rth_close_override=legacy_close,
                            )
                            legacy_maturity_floor = min(ts + timedelta(minutes=h_min), legacy_close)
                            if rec_ts < legacy_maturity_floor:
                                raise RuntimeError(
                                    f"Corrupt alert_horizon_outcomes: GRADED recorded_at_utc "
                                    f"{rec_ts.isoformat()} < legacy maturity "
                                    f"{legacy_maturity_floor.isoformat()} for {case_id}:{hk}"
                                )
                        continue
                if raw_sym:
                    syms_set.add(str(raw_sym).strip().upper())
                if earliest is None or ts < earliest:
                    earliest = ts
        return tuple(sorted(syms_set)), earliest

    def count_prior_same_et_day_timestamps(
        self,
        *,
        mode: PreGateMode,
        symbol: str,
        bar_ts_utc: datetime,
        exclude_case_id: str,
        feed: str | None = None,
    ) -> list[datetime]:
        """Return causal prior alert timestamps for `(mode, feed, symbol)` on the same ET day."""
        utc_dt = _normalize_bar_ts_utc(bar_ts_utc)
        et_date = utc_dt.astimezone(NY_TZ).date().isoformat()
        sql = (
            "SELECT alert_ts_utc FROM alert_grading_queue "
            "WHERE mode = ? AND symbol = ? AND et_date = ? AND case_id != ?"
        )
        params: list[Any] = [mode, symbol.strip().upper(), et_date, exclude_case_id]
        if feed is not None:
            sql += " AND feed = ?"
            params.append(feed)
        with self._connect() as con:
            rows = con.execute(sql, tuple(params)).fetchall()
        prior: list[datetime] = []
        for (raw_ts,) in rows:
            ts = _parse_ledger_ts_utc(raw_ts, field_name="alert_grading_queue.alert_ts_utc")
            if ts <= utc_dt:
                prior.append(ts)
        return prior

    def append_alerts(
        self,
        *,
        records: Sequence[tuple[SipAlertEvent, dict[str, Any]]],
        mode: PreGateMode,
        feed: str,
        scan_code_digest: str,
        emitted_at_utc: datetime,
    ) -> int:
        """Transactionally persist alerts with immutable event identity & replay conflict check."""
        emitted_iso = _normalize_bar_ts_utc(emitted_at_utc).isoformat()
        full_digest = scan_code_digest.strip().lower()
        inserted = 0
        con = self._connect()
        try:
            con.isolation_level = None
            con.execute("BEGIN IMMEDIATE")
            for event, _ in records:
                _a_ts_iso = _normalize_bar_ts_utc(event.alert_ts_utc).isoformat()
                _ident = json.dumps(
                    [
                        f"{_a_ts_iso}@{full_digest}",
                        feed,
                        ALERT_LEDGER_POOL,
                        event.symbol,
                        event.case_id,
                    ]
                )
                _ex_a = con.execute("SELECT 1 FROM alerts WHERE identity = ?", (_ident,)).fetchone()
                _ex_q = con.execute(
                    "SELECT 1 FROM alert_grading_queue WHERE case_id = ?", (event.case_id,)
                ).fetchone()
                if (_ex_a is None) != (_ex_q is None):
                    raise RuntimeError(
                        f"conflicting alert replay (orphan ledger record) for {event.case_id}"
                    )
            self._validate_and_summarize_on_conn(con, mode=None, feed=feed)
            for event, alert_row in records:
                alert_ts_iso = _normalize_bar_ts_utc(event.alert_ts_utc).isoformat()
                scan_id = f"{alert_ts_iso}@{full_digest}"
                identity = json.dumps(
                    [scan_id, feed, ALERT_LEDGER_POOL, event.symbol, event.case_id]
                )
                canonical_row = {
                    **alert_row,
                    "case_id": event.case_id,
                    "symbol": event.symbol,
                    "alert_ts_utc": alert_ts_iso,
                    "entry_price": str(event.entry_price),
                    "side": event.side,
                    "feed": feed,
                    "mode": mode,
                    SCAN_CODE_DIGEST_FIELD: full_digest,
                }
                payload_json = json.dumps(canonical_row, sort_keys=True, allow_nan=False)
                et_date = (
                    _normalize_bar_ts_utc(event.alert_ts_utc).astimezone(NY_TZ).date().isoformat()
                )
                existing_alert = con.execute(
                    "SELECT feed, pool, payload FROM alerts WHERE identity = ?",
                    (identity,),
                ).fetchone()
                existing_queue = con.execute(
                    """
                    SELECT identity, mode, feed, symbol, alert_ts_utc, entry_price, side,
                           scan_code_digest, effective_verdict
                    FROM alert_grading_queue WHERE case_id = ?
                    """,
                    (event.case_id,),
                ).fetchone()

                if (existing_alert is None) != (existing_queue is None):
                    raise RuntimeError(
                        f"conflicting alert replay (orphan ledger record) for {event.case_id}"
                    )

                curr_verdict_raw = canonical_row.get("graded_verdict")
                curr_verdict = str(curr_verdict_raw) if curr_verdict_raw is not None else None

                if existing_alert is None:
                    con.execute(
                        "INSERT INTO alerts(identity, emitted, feed, pool, payload) "
                        "VALUES(?, ?, ?, ?, ?)",
                        (identity, emitted_iso, feed, ALERT_LEDGER_POOL, payload_json),
                    )
                    con.execute(
                        """
                        INSERT INTO alert_grading_queue(
                            case_id, identity, mode, feed, symbol, alert_ts_utc, et_date,
                            entry_price, side, scan_code_digest, emitted_at_utc, effective_verdict
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            event.case_id,
                            identity,
                            mode,
                            feed,
                            event.symbol,
                            alert_ts_iso,
                            et_date,
                            str(event.entry_price),
                            event.side,
                            full_digest,
                            emitted_iso,
                            curr_verdict,
                        ),
                    )
                    inserted += 1
                else:
                    ex_feed, ex_pool, ex_payload = existing_alert
                    if existing_queue is None:
                        raise RuntimeError(f"conflicting alert replay for {event.case_id}")
                    ex_q_core = existing_queue[:8]
                    ex_eff_verdict = existing_queue[8]
                    expected_q = (
                        identity,
                        mode,
                        feed,
                        event.symbol,
                        alert_ts_iso,
                        str(event.entry_price),
                        event.side,
                        full_digest,
                    )
                    if ex_feed != feed or ex_pool != ALERT_LEDGER_POOL or ex_q_core != expected_q:
                        raise RuntimeError(f"conflicting alert replay for {event.case_id}")
                    prev_obj = _parse_strict_json_object(
                        ex_payload, field_name=f"alerts.payload({event.case_id})"
                    )
                    prior_effective_verdict = (
                        str(ex_eff_verdict)
                        if ex_eff_verdict is not None
                        else (
                            str(prev_obj.get("graded_verdict"))
                            if prev_obj.get("graded_verdict") is not None
                            else None
                        )
                    )
                    _transient: tuple[str, ...] = (
                        "alert_age_sec",
                        "clock_skew_sec",
                        "spread_bps",
                        "spread_bps_source",
                    )
                    if (
                        curr_verdict == "BLOCK_GOVERNANCE_OR_PIT_VIOLATION"
                        and prev_obj.get("telemetry_complete") is True
                        and canonical_row.get("telemetry_complete") is False
                    ):
                        _transient = (*_transient, "telemetry_complete")
                    prev_no_v = {
                        k: v
                        for k, v in prev_obj.items()
                        if k not in _transient and k != "graded_verdict"
                    }
                    curr_no_v = {
                        k: v
                        for k, v in canonical_row.items()
                        if k not in _transient and k != "graded_verdict"
                    }
                    # Compare canonical JSON strings so bool vs int drift (True vs 1) is caught.
                    try:
                        prev_no_v_json = json.dumps(
                            prev_no_v, sort_keys=True, separators=(",", ":"), allow_nan=False
                        )
                        curr_no_v_json = json.dumps(
                            curr_no_v, sort_keys=True, separators=(",", ":"), allow_nan=False
                        )
                    except (TypeError, ValueError) as exc:
                        raise RuntimeError(
                            f"Corrupt alerts.payload serialization for {event.case_id}: {exc}"
                        ) from exc
                    if prev_no_v_json != curr_no_v_json:
                        raise RuntimeError(f"conflicting alert replay for {event.case_id}")
                    if curr_verdict != prior_effective_verdict:
                        # Strictly monotone durable downgrade (e.g. ADMIT -> SUPPRESS on wide
                        # spread replay or ADMIT/SUPPRESS -> BLOCK_GOVERNANCE_OR_PIT_VIOLATION;
                        # never permissive flip such as SUPPRESS/BLOCK -> ADMIT).
                        from tier0_sota.live.durable_alert_grader import _VERDICT_RESTRICTIVENESS

                        prior_rank = _VERDICT_RESTRICTIVENESS.get(
                            str(prior_effective_verdict or ""), -1
                        )
                        curr_rank = _VERDICT_RESTRICTIVENESS.get(str(curr_verdict or ""), -1)
                        if prior_rank >= 0 and curr_rank > prior_rank:
                            con.execute(
                                "UPDATE alert_grading_queue SET effective_verdict = ? "
                                "WHERE case_id = ?",
                                (curr_verdict, event.case_id),
                            )
                        else:
                            raise RuntimeError(
                                f"conflicting alert replay (non-monotone governance) "
                                f"for {event.case_id}"
                            )
            self._validate_and_summarize_on_conn(con, mode=None, feed=feed)
            con.execute("COMMIT")
        except BaseException:
            if con.in_transaction:
                con.execute("ROLLBACK")
            raise
        finally:
            con.close()
        return inserted

    def load_mature_alerts_for_grading(
        self,
        *,
        mode: PreGateMode,
        eval_now_utc: datetime,
        feed: str | None = None,
        max_bar_ts_by_symbol: Mapping[str, datetime] | None = None,
        max_bar_ts_utc: datetime | None = None,
        min_horizon: timedelta = MIN_FORWARD_GRADING_HORIZON,
    ) -> tuple[list[SipAlertEvent], int, int]:
        """Return ``(mature_alerts, pending_immature_count, total_queue_count)`` per symbol."""
        eval_now = _normalize_bar_ts_utc(eval_now_utc)
        sym_max_map: dict[str, datetime] = {
            str(k).strip().upper(): _normalize_bar_ts_utc(v)
            for k, v in (max_bar_ts_by_symbol or {}).items()
        }
        fallback_max = (
            _normalize_bar_ts_utc(max_bar_ts_utc)
            if (max_bar_ts_by_symbol is None and max_bar_ts_utc is not None)
            else None
        )
        sql = (
            "SELECT case_id, symbol, alert_ts_utc, entry_price, side, "
            "horizon_5m_graded, horizon_15m_graded, horizon_60m_graded, right_censored "
            "FROM alert_grading_queue WHERE mode = ?"
        )
        params: list[Any] = [mode]
        if feed is not None:
            sql += " AND feed = ?"
            params.append(feed)
        sql += " ORDER BY alert_ts_utc ASC, case_id ASC"
        quarantined_legacy_cases: set[str] = set()
        con = self._connect()
        try:
            con.isolation_level = None
            con.execute("BEGIN DEFERRED")
            self._validate_and_summarize_on_conn(
                con,
                mode=mode,
                feed=feed,
                _quarantined_out=quarantined_legacy_cases,
            )
            rows = con.execute(sql, tuple(params)).fetchall()
        finally:
            if con.in_transaction:
                con.execute("ROLLBACK")
            con.close()

        total_count = len(rows)
        mature: list[SipAlertEvent] = []
        pending_immature = 0
        for case_id, symbol, raw_ts, raw_price, side, g5, g15, g60, rc_flag in rows:
            if g5 not in (0, 1) or g15 not in (0, 1) or g60 not in (0, 1) or rc_flag not in (0, 1):
                raise RuntimeError(
                    f"Corrupt alert_grading_queue binary flags for case_id={case_id!r}: "
                    f"({g5!r}, {g15!r}, {g60!r}, {rc_flag!r})"
                )
            if int(g5) == 1 and int(g15) == 1 and int(g60) == 1:
                continue
            sym_u = str(symbol).strip().upper()
            alert_ts = _parse_ledger_ts_utc(
                raw_ts, field_name=f"alert_grading_queue.alert_ts_utc({case_id})"
            )
            if is_sealed_holdout_timestamp(alert_ts):
                raise RuntimeError(
                    f"Corrupt alert_grading_queue: sealed holdout timestamp "
                    f"{alert_ts.isoformat()} for case_id={case_id!r}"
                )
            entry_price_dec = _parse_finite_decimal(
                raw_price,
                field_name=f"alert_grading_queue.entry_price({case_id})",
                positive=True,
            )
            norm_side = str(side).strip().upper()
            if norm_side not in ("LONG", "SHORT"):
                raise RuntimeError(
                    f"Corrupt alert_grading_queue.side={side!r} for case_id={case_id!r}"
                )
            try:
                if eval_now < alert_ts:
                    pending_immature += 1
                    continue
                rth_close = compute_et_rth_close_utc(alert_ts)
                after_hours_terminal = alert_ts >= rth_close
                if str(case_id) in quarantined_legacy_cases and after_hours_terminal:
                    continue
                sym_max = sym_max_map.get(sym_u, fallback_max)
                if not after_hours_terminal and (sym_max is None or sym_max <= alert_ts):
                    pending_immature += 1
                    continue
                effective_now = min(eval_now, sym_max) if sym_max is not None else eval_now
                if effective_now < alert_ts:
                    pending_immature += 1
                    continue
                rth_clamped_ready = after_hours_terminal or (alert_ts < rth_close <= effective_now)
                due_5 = int(g5) == 0 and (
                    effective_now >= alert_ts + min_horizon or rth_clamped_ready
                )
                due_15 = int(g15) == 0 and (
                    effective_now >= alert_ts + timedelta(minutes=15) or rth_clamped_ready
                )
                due_60 = int(g60) == 0 and (
                    effective_now >= alert_ts + timedelta(minutes=60) or rth_clamped_ready
                )
            except (ValueError, OverflowError) as exc:
                raise RuntimeError(
                    f"Corrupt alert_grading_queue schedule for case_id={case_id!r}: {exc}"
                ) from exc
            if not (due_5 or due_15 or due_60):
                pending_immature += 1
                continue
            mature.append(
                SipAlertEvent(
                    case_id=str(case_id),
                    symbol=sym_u,
                    alert_ts_utc=alert_ts,
                    entry_price=entry_price_dec,
                    side="SHORT" if norm_side == "SHORT" else "LONG",
                )
            )
        return mature, pending_immature, total_count

    def record_graded_outcomes(
        self,
        outcomes: Sequence[SipForwardOutcome],
        *,
        graded_at_utc: datetime,
    ) -> int:
        """Persist immutable per-horizon outcomes; count only newly committed alerts."""
        newly_graded, _ = self.record_graded_outcomes_detailed(
            outcomes, graded_at_utc=graded_at_utc
        )
        return newly_graded

    def record_graded_outcomes_detailed(
        self,
        outcomes: Sequence[SipForwardOutcome],
        *,
        graded_at_utc: datetime,
        feed: str | None = None,
        max_bar_ts_by_symbol: Mapping[str, datetime] | None = None,
    ) -> tuple[int, list[SipForwardOutcome]]:
        """Persist immutable per-horizon outcomes (enforcing per-horizon maturity)."""
        if not outcomes:
            return 0, []
        graded_at = _require_aware_utc(graded_at_utc, field_name="graded_at_utc")
        graded_iso = graded_at.isoformat()
        sym_max_map: dict[str, datetime] = {
            str(k).strip().upper(): _require_aware_utc(v, field_name=f"max_bar_ts_by_symbol[{k!r}]")
            for k, v in (max_bar_ts_by_symbol or {}).items()
        }
        newly_graded_alerts = 0
        committed_projections: list[SipForwardOutcome] = []
        con = self._connect()
        try:
            con.isolation_level = None
            con.execute("BEGIN IMMEDIATE")
            # Reconcile all persisted alerts, queue metadata & committed horizons BEFORE mutating.
            self._validate_and_summarize_on_conn(con, mode=None, feed=feed)
            for out in outcomes:
                if feed is not None:
                    q_row = con.execute(
                        "SELECT outcome_json, symbol, side, entry_price, alert_ts_utc "
                        "FROM alert_grading_queue WHERE case_id = ? AND feed = ?",
                        (out.case_id, feed),
                    ).fetchone()
                else:
                    q_row = con.execute(
                        "SELECT outcome_json, symbol, side, entry_price, alert_ts_utc "
                        "FROM alert_grading_queue WHERE case_id = ?",
                        (out.case_id,),
                    ).fetchone()
                if q_row is None:
                    raise RuntimeError(
                        f"Unknown or cross-feed alert case_id in forward grading batch: "
                        f"{out.case_id}"
                    )
                q_sym = str(q_row[1]).strip().upper()
                q_side = str(q_row[2]).strip().upper()
                q_price = _parse_finite_decimal(
                    q_row[3],
                    field_name=f"alert_grading_queue.entry_price({out.case_id})",
                    positive=True,
                )
                q_alert_ts = _parse_ledger_ts_utc(
                    q_row[4],
                    field_name=f"alert_grading_queue.alert_ts_utc({out.case_id})",
                )
                if (
                    out.symbol.strip().upper() != q_sym
                    or out.side != q_side
                    or out.entry_price != q_price
                    or _normalize_bar_ts_utc(out.alert_ts_utc) != q_alert_ts
                ):
                    raise RuntimeError(
                        f"Corrupt forward outcome identity mismatch against queue for {out.case_id}"
                    )
                existing_h_meta = con.execute(
                    "SELECT horizon, recorded_at_utc FROM alert_horizon_outcomes WHERE case_id = ?",
                    (out.case_id,),
                ).fetchall()
                existing_horizons = {str(r[0]) for r in existing_h_meta}
                existing_rec_ts = [
                    _parse_ledger_ts_utc(
                        r[1],
                        field_name=f"alert_horizon_outcomes.recorded_at_utc({out.case_id}:{r[0]})",
                    )
                    for r in existing_h_meta
                ]
                if q_row[0] is not None:
                    merged_doc = _parse_strict_json_object(
                        q_row[0], field_name=f"alert_grading_queue.outcome_json({out.case_id})"
                    )
                    horizon_map = merged_doc["horizons"]
                else:
                    merged_doc = {}
                    horizon_map = {}

                alert_ts = _require_aware_utc(
                    out.alert_ts_utc, field_name=f"SipForwardOutcome.alert_ts_utc({out.case_id})"
                )
                supplied_rth_close = _require_aware_utc(
                    out.rth_close_utc, field_name=f"SipForwardOutcome.rth_close_utc({out.case_id})"
                )
                canonical_rth_close = compute_et_rth_close_utc(alert_ts)
                if supplied_rth_close != canonical_rth_close:
                    raise RuntimeError(
                        f"Corrupt SipForwardOutcome.rth_close_utc="
                        f"{supplied_rth_close.isoformat()} != canonical "
                        f"{canonical_rth_close.isoformat()} for {out.case_id}"
                    )
                rth_close = canonical_rth_close
                after_hours_censored = alert_ts >= rth_close
                has_any_fwd = any(
                    v is not None
                    for v in (
                        getattr(out, "fwd_1m_bps", None),
                        out.fwd_5m_bps,
                        out.fwd_15m_bps,
                        out.fwd_60m_bps,
                    )
                )
                has_any_bar_ts = any(
                    t is not None
                    for t in (
                        getattr(out, "fwd_1m_bar_ts_utc", None),
                        out.fwd_5m_bar_ts_utc,
                        out.fwd_15m_bar_ts_utc,
                        out.fwd_60m_bar_ts_utc,
                    )
                )
                if (out.right_censored or after_hours_censored) and (has_any_fwd or has_any_bar_ts):
                    raise RuntimeError(
                        f"Corrupt SipForwardOutcome: right_censored contradicts forward return "
                        f"or bar_ts_utc for {out.case_id}"
                    )
                sym_max = sym_max_map.get(out.symbol.strip().upper())
                effective_now = min(graded_at, sym_max) if sym_max is not None else graded_at
                if effective_now < alert_ts:
                    continue
                rth_clamped_ready = after_hours_censored or (alert_ts < rth_close <= effective_now)

                horizon_specs: tuple[
                    tuple[str, int, Decimal | None, datetime | None, bool], ...
                ] = (
                    ("5m", 5, out.fwd_5m_bps, out.fwd_5m_bar_ts_utc, out.rth_clamped_5m),
                    ("15m", 15, out.fwd_15m_bps, out.fwd_15m_bar_ts_utc, out.rth_clamped_15m),
                    ("60m", 60, out.fwd_60m_bps, out.fwd_60m_bar_ts_utc, out.rth_clamped_60m),
                )
                committed_any = False
                committed_censored = False
                set_flags = {"5m": 0, "15m": 0, "60m": 0}
                new_vals: dict[str, Decimal | None] = {"5m": None, "15m": None, "60m": None}
                new_ts: dict[str, datetime | None] = {"5m": None, "15m": None, "60m": None}
                for h_key, h_min, fwd_val, bar_ts_val, clamped_flag in horizon_specs:
                    if h_key in existing_horizons:
                        continue
                    horizon_target = alert_ts + timedelta(minutes=h_min)
                    horizon_mature = (
                        after_hours_censored
                        or rth_clamped_ready
                        or (effective_now >= horizon_target)
                    )
                    if not horizon_mature:
                        continue
                    h_label = f"+{h_key}"
                    if fwd_val is not None and not after_hours_censored:
                        status = "GRADED"
                        eff_val: Decimal | None = _parse_finite_decimal(
                            fwd_val,
                            field_name=f"SipForwardOutcome.fwd_{h_key}_bps({out.case_id})",
                        )
                        validated_bar_ts: datetime | None = _validate_graded_horizon_bar_ts(
                            case_id=out.case_id,
                            horizon_key=h_key,
                            horizon_minutes=h_min,
                            alert_ts_utc=alert_ts,
                            bar_ts_utc=bar_ts_val,
                            rth_clamped=clamped_flag,
                        )
                        if validated_bar_ts > effective_now:
                            raise RuntimeError(
                                f"Corrupt GRADED horizon {h_key}: bar_ts_utc "
                                f"{validated_bar_ts.isoformat()} > effective_now "
                                f"{effective_now.isoformat()} for {out.case_id}"
                            )
                    elif after_hours_censored or (
                        out.right_censored
                        and h_key not in out.horizon_shortfall
                        and h_label not in out.horizon_shortfall
                    ):
                        status = "RIGHT_CENSORED"
                        eff_val = None
                        validated_bar_ts = None
                        committed_censored = True
                    else:
                        continue
                    h_record = {
                        "horizon": h_key,
                        "status": status,
                        "fwd_bps": str(eff_val) if eff_val is not None else None,
                        "bar_ts_utc": (
                            validated_bar_ts.isoformat() if validated_bar_ts is not None else None
                        ),
                        "rth_clamped": bool(clamped_flag or after_hours_censored),
                        "recorded_at_utc": graded_iso,
                    }
                    con.execute(
                        """
                        INSERT INTO alert_horizon_outcomes(
                            case_id, horizon, status, fwd_bps, outcome_json, recorded_at_utc
                        ) VALUES (?, ?, ?, ?, ?, ?)
                        """,
                        (
                            out.case_id,
                            h_key,
                            status,
                            str(eff_val) if eff_val is not None else None,
                            json.dumps(h_record, sort_keys=True),
                            graded_iso,
                        ),
                    )
                    horizon_map[h_key] = h_record
                    set_flags[h_key] = 1
                    new_vals[h_key] = eff_val
                    new_ts[h_key] = validated_bar_ts
                    committed_any = True

                if committed_any:
                    remaining_shortfalls = (
                        ()
                        if (committed_censored or after_hours_censored)
                        else tuple(f"+{hk}" for hk in ("5m", "15m", "60m") if hk not in horizon_map)
                    )
                    merged_doc["case_id"] = out.case_id
                    merged_doc["symbol"] = out.symbol
                    merged_doc["side"] = out.side
                    merged_doc["entry_price"] = str(out.entry_price)
                    merged_doc["horizons"] = horizon_map
                    merged_doc["horizon_shortfall"] = list(remaining_shortfalls)
                    merged_doc["sip_forward_outcome"] = out.model_dump(mode="json")
                    con.execute(
                        """
                        UPDATE alert_grading_queue
                        SET horizon_5m_graded = MAX(horizon_5m_graded, ?),
                            horizon_15m_graded = MAX(horizon_15m_graded, ?),
                            horizon_60m_graded = MAX(horizon_60m_graded, ?),
                            right_censored = MAX(right_censored, ?),
                            last_graded_at_utc = ?,
                            outcome_json = ?
                        WHERE case_id = ?
                        """,
                        (
                            set_flags["5m"],
                            set_flags["15m"],
                            set_flags["60m"],
                            1 if committed_censored else 0,
                            max([graded_at, *existing_rec_ts]).isoformat(),
                            json.dumps(merged_doc, sort_keys=True),
                            out.case_id,
                        ),
                    )
                    newly_graded_alerts += 1
                    committed_projections.append(
                        SipForwardOutcome(
                            case_id=out.case_id,
                            symbol=out.symbol,
                            alert_ts_utc=out.alert_ts_utc,
                            rth_close_utc=out.rth_close_utc,
                            side=out.side,
                            entry_price=out.entry_price,
                            right_censored=bool(committed_censored and not any(new_vals.values())),
                            fwd_5m_bps=new_vals["5m"],
                            fwd_15m_bps=new_vals["15m"],
                            fwd_60m_bps=new_vals["60m"],
                            fwd_5m_bar_ts_utc=new_ts["5m"],
                            fwd_15m_bar_ts_utc=new_ts["15m"],
                            fwd_60m_bar_ts_utc=new_ts["60m"],
                            rth_clamped_5m=out.rth_clamped_5m,
                            rth_clamped_15m=out.rth_clamped_15m,
                            rth_clamped_60m=out.rth_clamped_60m,
                            horizon_shortfall=remaining_shortfalls,
                        )
                    )
            self._validate_and_summarize_on_conn(con, mode=None, feed=feed)
            con.execute("COMMIT")
        except BaseException:
            if con.in_transaction:
                con.execute("ROLLBACK")
            raise
        finally:
            con.close()
        return newly_graded_alerts, committed_projections

    def _validate_and_summarize_on_conn(
        self,
        con: sqlite3.Connection,
        *,
        mode: PreGateMode | None,
        feed: str | None = None,
        _quarantined_out: set[str] | None = None,
    ) -> SipCohortSummary:
        """Transactionally validate orphan-free cohort integrity and compute cohort summary."""
        orphan_outcome = con.execute(
            """
            SELECT o.case_id, o.horizon
            FROM alert_horizon_outcomes o
            LEFT JOIN alert_grading_queue q ON q.case_id = o.case_id
            WHERE q.case_id IS NULL
            LIMIT 1
            """
        ).fetchone()
        if orphan_outcome is not None:
            raise RuntimeError(
                f"Corrupt alert_horizon_outcomes: orphan outcome row "
                f"{orphan_outcome[0]!r}:{orphan_outcome[1]!r} missing alert_grading_queue row"
            )
        if feed is not None:
            orphan_alert = con.execute(
                """
                SELECT a.identity
                FROM alerts a
                LEFT JOIN alert_grading_queue q ON q.identity = a.identity
                WHERE q.identity IS NULL AND a.feed = ?
                LIMIT 1
                """,
                (feed,),
            ).fetchone()
        else:
            orphan_alert = con.execute(
                """
                SELECT a.identity
                FROM alerts a
                LEFT JOIN alert_grading_queue q ON q.identity = a.identity
                WHERE q.identity IS NULL
                LIMIT 1
                """
            ).fetchone()
        if orphan_alert is not None:
            raise RuntimeError(
                f"Corrupt alerts: orphan alert row {orphan_alert[0]!r} missing "
                f"alert_grading_queue entry"
            )
        feed_drift = con.execute(
            """
            SELECT q.case_id, q.feed, a.feed
            FROM alert_grading_queue q
            JOIN alerts a ON a.identity = q.identity
            WHERE a.feed != q.feed
            LIMIT 1
            """
        ).fetchone()
        if feed_drift is not None:
            raise RuntimeError(
                f"Corrupt alert_grading_queue: feed drift for {feed_drift[0]!r} "
                f"(queue={feed_drift[1]!r} vs alerts={feed_drift[2]!r})"
            )
        if mode is not None:
            if feed is not None:
                other_mode_rows = con.execute(
                    """
                    SELECT q.case_id, q.mode, a.payload
                    FROM alert_grading_queue q
                    JOIN alerts a ON a.identity = q.identity
                    WHERE q.mode != ? AND q.feed = ?
                    """,
                    (mode, feed),
                ).fetchall()
            else:
                other_mode_rows = con.execute(
                    """
                    SELECT q.case_id, q.mode, a.payload
                    FROM alert_grading_queue q
                    JOIN alerts a ON a.identity = q.identity
                    WHERE q.mode != ?
                    """,
                    (mode,),
                ).fetchall()
            for om_cid, om_mode, om_payload in other_mode_rows:
                om_doc = _parse_strict_json_object(
                    om_payload, field_name=f"alerts.payload({om_cid})"
                )
                if str(om_doc.get("mode") or "") != str(om_mode):
                    raise RuntimeError(
                        f"Corrupt alert_grading_queue: mode drift for {om_cid!r} "
                        f"(queue={om_mode!r} vs alerts.payload={om_doc.get('mode')!r})"
                    )

        if mode is not None and feed is not None:
            q_rows = con.execute(
                """
                SELECT
                    q.case_id,
                    q.mode,
                    q.feed,
                    q.symbol,
                    q.alert_ts_utc,
                    q.et_date,
                    q.emitted_at_utc,
                    q.entry_price,
                    q.side,
                    q.scan_code_digest,
                    q.horizon_5m_graded,
                    q.horizon_15m_graded,
                    q.horizon_60m_graded,
                    q.right_censored,
                    q.last_graded_at_utc,
                    q.outcome_json,
                    a.emitted,
                    a.feed,
                    a.pool,
                    a.payload
                FROM alert_grading_queue q
                LEFT JOIN alerts a ON a.identity = q.identity
                WHERE q.mode = ? AND q.feed = ?
                """,
                (mode, feed),
            ).fetchall()
            h_rows = con.execute(
                """
                SELECT o.case_id, o.horizon, o.status, o.fwd_bps,
                       o.outcome_json, o.recorded_at_utc
                FROM alert_horizon_outcomes o
                JOIN alert_grading_queue q ON q.case_id = o.case_id
                WHERE q.mode = ? AND q.feed = ?
                """,
                (mode, feed),
            ).fetchall()
        elif mode is not None:
            q_rows = con.execute(
                """
                SELECT
                    q.case_id,
                    q.mode,
                    q.feed,
                    q.symbol,
                    q.alert_ts_utc,
                    q.et_date,
                    q.emitted_at_utc,
                    q.entry_price,
                    q.side,
                    q.scan_code_digest,
                    q.horizon_5m_graded,
                    q.horizon_15m_graded,
                    q.horizon_60m_graded,
                    q.right_censored,
                    q.last_graded_at_utc,
                    q.outcome_json,
                    a.emitted,
                    a.feed,
                    a.pool,
                    a.payload
                FROM alert_grading_queue q
                LEFT JOIN alerts a ON a.identity = q.identity
                WHERE q.mode = ?
                """,
                (mode,),
            ).fetchall()
            h_rows = con.execute(
                """
                SELECT o.case_id, o.horizon, o.status, o.fwd_bps,
                       o.outcome_json, o.recorded_at_utc
                FROM alert_horizon_outcomes o
                JOIN alert_grading_queue q ON q.case_id = o.case_id
                WHERE q.mode = ?
                """,
                (mode,),
            ).fetchall()
        elif feed is not None:
            q_rows = con.execute(
                """
                SELECT
                    q.case_id,
                    q.mode,
                    q.feed,
                    q.symbol,
                    q.alert_ts_utc,
                    q.et_date,
                    q.emitted_at_utc,
                    q.entry_price,
                    q.side,
                    q.scan_code_digest,
                    q.horizon_5m_graded,
                    q.horizon_15m_graded,
                    q.horizon_60m_graded,
                    q.right_censored,
                    q.last_graded_at_utc,
                    q.outcome_json,
                    a.emitted,
                    a.feed,
                    a.pool,
                    a.payload
                FROM alert_grading_queue q
                LEFT JOIN alerts a ON a.identity = q.identity
                WHERE q.feed = ?
                """,
                (feed,),
            ).fetchall()
            h_rows = con.execute(
                """
                SELECT o.case_id, o.horizon, o.status, o.fwd_bps,
                       o.outcome_json, o.recorded_at_utc
                FROM alert_horizon_outcomes o
                JOIN alert_grading_queue q ON q.case_id = o.case_id
                WHERE q.feed = ?
                """,
                (feed,),
            ).fetchall()
        else:
            q_rows = con.execute(
                """
                SELECT
                    q.case_id,
                    q.mode,
                    q.feed,
                    q.symbol,
                    q.alert_ts_utc,
                    q.et_date,
                    q.emitted_at_utc,
                    q.entry_price,
                    q.side,
                    q.scan_code_digest,
                    q.horizon_5m_graded,
                    q.horizon_15m_graded,
                    q.horizon_60m_graded,
                    q.right_censored,
                    q.last_graded_at_utc,
                    q.outcome_json,
                    a.emitted,
                    a.feed,
                    a.pool,
                    a.payload
                FROM alert_grading_queue q
                LEFT JOIN alerts a ON a.identity = q.identity
                """
            ).fetchall()
            h_rows = con.execute(
                """
                SELECT o.case_id, o.horizon, o.status, o.fwd_bps,
                       o.outcome_json, o.recorded_at_utc
                FROM alert_horizon_outcomes o
                JOIN alert_grading_queue q ON q.case_id = o.case_id
                """
            ).fetchall()

        by_h: dict[str, list[Decimal]] = {"5m": [], "15m": [], "60m": []}
        h_bps_by_case: dict[str, dict[str, Decimal]] = {}
        h_docs_by_case: dict[str, dict[str, dict[str, Any]]] = {}
        h_status_by_case: dict[str, dict[str, str]] = {}
        h_bar_ts_by_case: dict[str, dict[str, datetime]] = {}
        h_rec_ts_by_case: dict[str, dict[str, datetime]] = {}
        for h_cid, h_key, status, raw_bps, h_outcome_json, h_recorded_at in h_rows:
            cid_str = str(h_cid)
            hk = str(h_key)
            if hk not in by_h:
                raise RuntimeError(f"Corrupt alert_horizon_outcomes.horizon={h_key!r}")
            parsed_rec_ts = _parse_ledger_ts_utc(
                h_recorded_at,
                field_name=f"alert_horizon_outcomes.recorded_at_utc({cid_str}:{hk})",
            )
            h_rec_ts_by_case.setdefault(cid_str, {})[hk] = parsed_rec_ts
            h_doc = _parse_strict_json_object(
                h_outcome_json,
                field_name=f"alert_horizon_outcomes.outcome_json({cid_str}:{hk})",
            )
            if h_doc.get("horizon") != hk or h_doc.get("status") != status:
                raise RuntimeError(
                    f"Corrupt alert_horizon_outcomes JSON metadata mismatch for {cid_str}:{hk}"
                )
            if h_doc.get("recorded_at_utc") != str(h_recorded_at):
                raise RuntimeError(
                    f"Corrupt alert_horizon_outcomes.recorded_at_utc mismatch for {cid_str}:{hk}"
                )
            if not isinstance(h_doc.get("rth_clamped"), bool):
                raise RuntimeError(f"Corrupt alert_horizon_outcomes.rth_clamped for {cid_str}:{hk}")
            raw_bar_ts = h_doc.get("bar_ts_utc")
            if raw_bar_ts is not None:
                parsed_bar_ts = _parse_ledger_ts_utc(
                    raw_bar_ts,
                    field_name=f"alert_horizon_outcomes.bar_ts_utc({cid_str}:{hk})",
                )
                if is_sealed_holdout_timestamp(parsed_bar_ts):
                    raise RuntimeError(
                        f"Corrupt alert_horizon_outcomes: sealed holdout bar_ts_utc "
                        f"{parsed_bar_ts.isoformat()} for {cid_str}:{hk}"
                    )
                h_bar_ts_by_case.setdefault(cid_str, {})[hk] = parsed_bar_ts
            if status == "GRADED":
                if raw_bps is None:
                    raise RuntimeError(
                        f"Corrupt alert_horizon_outcomes: GRADED row missing fwd_bps for {hk}"
                    )
                bps_val = _parse_finite_decimal(
                    raw_bps, field_name=f"alert_horizon_outcomes.fwd_bps({hk})"
                )
                doc_bps_raw = h_doc.get("fwd_bps")
                if not isinstance(doc_bps_raw, str) or doc_bps_raw != str(raw_bps):
                    raise RuntimeError(
                        f"Corrupt alert_horizon_outcomes: fwd_bps column/JSON mismatch "
                        f"for {cid_str}:{hk}"
                    )
                if (
                    _parse_finite_decimal(
                        doc_bps_raw,
                        field_name=f"alert_horizon_outcomes.outcome_json.fwd_bps({cid_str}:{hk})",
                    )
                    != bps_val
                ):
                    raise RuntimeError(
                        f"Corrupt alert_horizon_outcomes: fwd_bps value mismatch for {cid_str}:{hk}"
                    )
                if raw_bar_ts is None:
                    raise RuntimeError(
                        f"Corrupt alert_horizon_outcomes: GRADED row missing bar_ts_utc "
                        f"for {cid_str}:{hk}"
                    )
                if h_bar_ts_by_case[cid_str][hk] > parsed_rec_ts:
                    raise RuntimeError(
                        f"Corrupt alert_horizon_outcomes: GRADED bar_ts_utc "
                        f"{h_bar_ts_by_case[cid_str][hk].isoformat()} > recorded_at_utc "
                        f"{parsed_rec_ts.isoformat()} for {cid_str}:{hk}"
                    )
                h_bps_by_case.setdefault(cid_str, {})[hk] = bps_val
            elif status == "RIGHT_CENSORED":
                if raw_bps is not None or h_doc.get("fwd_bps") is not None:
                    raise RuntimeError(
                        f"Corrupt alert_horizon_outcomes: RIGHT_CENSORED fwd_bps={raw_bps!r}"
                    )
                if raw_bar_ts is not None:
                    raise RuntimeError(
                        f"Corrupt alert_horizon_outcomes: RIGHT_CENSORED bar_ts_utc="
                        f"{raw_bar_ts!r} for {cid_str}:{hk}"
                    )
            else:
                raise RuntimeError(f"Corrupt alert_horizon_outcomes.status={status!r}")
            h_docs_by_case.setdefault(cid_str, {})[hk] = h_doc
            h_status_by_case.setdefault(cid_str, {})[hk] = str(status)

        n_total = len(q_rows)
        n_cens = 0
        n_shortfall = 0
        for (
            q_cid,
            q_mode,
            q_feed,
            q_sym,
            raw_ts,
            q_et_date,
            raw_emitted_at,
            raw_price,
            raw_side,
            q_digest,
            g5,
            g15,
            g60,
            rc_flag,
            raw_last_graded_at,
            q_outcome_json,
            a_emitted,
            a_feed,
            a_pool,
            a_payload,
        ) in q_rows:
            cid_str = str(q_cid)
            if a_payload is None:
                raise RuntimeError(
                    f"Corrupt alert_grading_queue: orphan row missing alerts record for {cid_str}"
                )
            a_doc = _parse_strict_json_object(a_payload, field_name=f"alerts.payload({cid_str})")
            if g5 not in (0, 1) or g15 not in (0, 1) or g60 not in (0, 1) or rc_flag not in (0, 1):
                raise RuntimeError(
                    f"Corrupt alert_grading_queue binary flags for {cid_str}: "
                    f"({g5!r}, {g15!r}, {g60!r}, {rc_flag!r})"
                )
            alert_ts = _parse_ledger_ts_utc(
                raw_ts, field_name=f"alert_grading_queue.alert_ts_utc({cid_str})"
            )
            emitted_ts = _parse_ledger_ts_utc(
                raw_emitted_at, field_name=f"alert_grading_queue.emitted_at_utc({cid_str})"
            )
            if is_sealed_holdout_timestamp(alert_ts):
                raise RuntimeError(
                    f"Corrupt alert_grading_queue: sealed holdout timestamp "
                    f"{alert_ts.isoformat()} for {cid_str}"
                )
            if str(q_et_date) != alert_ts.astimezone(NY_TZ).date().isoformat():
                raise RuntimeError(
                    f"Corrupt alert_grading_queue.et_date={q_et_date!r} for {cid_str}"
                )
            entry_price_dec = _parse_finite_decimal(
                raw_price,
                field_name=f"alert_grading_queue.entry_price({cid_str})",
                positive=True,
            )
            norm_sym = str(q_sym).strip().upper()
            norm_side = str(raw_side).strip().upper()
            if norm_side not in ("LONG", "SHORT"):
                raise RuntimeError(f"Corrupt alert_grading_queue.side={raw_side!r} for {cid_str}")
            # Reconcile immutable alerts row & payload against alert_grading_queue columns.
            if (
                str(a_feed) != str(q_feed)
                or str(a_pool) != ALERT_LEDGER_POOL
                or _parse_ledger_ts_utc(a_emitted, field_name=f"alerts.emitted({cid_str})")
                != emitted_ts
            ):
                raise RuntimeError(f"Corrupt alerts metadata mismatch against queue for {cid_str}")
            if (
                a_doc.get("case_id") != cid_str
                or str(a_doc.get("symbol") or "").strip().upper() != norm_sym
                or str(a_doc.get("side") or "").strip().upper() != norm_side
                or str(a_doc.get("mode") or "") != str(q_mode)
                or str(a_doc.get("feed") or "") != str(q_feed)
                or str(a_doc.get(SCAN_CODE_DIGEST_FIELD) or "") != str(q_digest)
            ):
                raise RuntimeError(
                    f"Corrupt alerts.payload immutable identity mismatch against queue "
                    f"for {cid_str}"
                )
            if (
                _parse_ledger_ts_utc(
                    a_doc.get("alert_ts_utc"), field_name=f"alerts.payload.alert_ts_utc({cid_str})"
                )
                != alert_ts
            ):
                raise RuntimeError(
                    f"Corrupt alerts.payload.alert_ts_utc mismatch against queue for {cid_str}"
                )
            if (
                _parse_finite_decimal(
                    a_doc.get("entry_price"),
                    field_name=f"alerts.payload.entry_price({cid_str})",
                    positive=True,
                )
                != entry_price_dec
            ):
                raise RuntimeError(
                    f"Corrupt alerts.payload.entry_price mismatch against queue for {cid_str}"
                )

            expected_flagged_h = {
                h for h, flag in (("5m", g5), ("15m", g15), ("60m", g60)) if int(flag) == 1
            }
            case_h_docs = h_docs_by_case.get(cid_str, {})
            committed_h = set(case_h_docs.keys())
            if committed_h != expected_flagged_h:
                raise RuntimeError(
                    f"Corrupt alert_grading_queue horizon flag mismatch for {cid_str}: "
                    f"flags={sorted(expected_flagged_h)} vs committed={sorted(committed_h)}"
                )
            statuses = set(h_status_by_case.get(cid_str, {}).values())
            if "GRADED" in statuses and "RIGHT_CENSORED" in statuses:
                raise RuntimeError(
                    f"Corrupt alert_horizon_outcomes: mixed GRADED/RIGHT_CENSORED for {cid_str}"
                )
            if (int(rc_flag) == 1) != ("RIGHT_CENSORED" in statuses):
                raise RuntimeError(
                    f"Corrupt alert_grading_queue.right_censored={rc_flag!r} vs "
                    f"outcomes={sorted(statuses)} for {cid_str}"
                )
            case_statuses = h_status_by_case.get(cid_str, {})
            case_rth_close = compute_et_rth_close_utc(alert_ts)
            case_rec_map = h_rec_ts_by_case.get(cid_str, {})
            effective_graded_h = 0
            for hk, h_doc_item in case_h_docs.items():
                rec_ts = case_rec_map[hk]
                if rec_ts < alert_ts:
                    raise RuntimeError(
                        f"Corrupt alert_horizon_outcomes: recorded_at_utc {rec_ts.isoformat()} "
                        f"< alert_ts_utc {alert_ts.isoformat()} for {cid_str}:{hk}"
                    )
                b_ts = h_bar_ts_by_case.get(cid_str, {}).get(hk)
                if case_statuses.get(hk) == "GRADED":
                    h_min = _HORIZON_MINUTES_BY_KEY[hk]
                    is_quarantined_legacy = False
                    try:
                        _validate_graded_horizon_bar_ts(
                            case_id=cid_str,
                            horizon_key=hk,
                            horizon_minutes=h_min,
                            alert_ts_utc=alert_ts,
                            bar_ts_utc=b_ts,
                            rth_clamped=bool(h_doc_item.get("rth_clamped")),
                        )
                        maturity_floor = min(alert_ts + timedelta(minutes=h_min), case_rth_close)
                        if rec_ts < maturity_floor:
                            raise RuntimeError(
                                f"Corrupt alert_horizon_outcomes: GRADED recorded_at_utc "
                                f"{rec_ts.isoformat()} < maturity {maturity_floor.isoformat()} "
                                f"for {cid_str}:{hk}"
                            )
                    except RuntimeError:
                        # Base-to-head compatibility (ADR-0064 / P1-3): preserve immutable
                        # append-only SQLite rows committed under the pre-ADR-0064 fixed 16:00 ET
                        # close on genuine XNYS early-close sessions, but deterministically
                        # quarantine & exclude them from summary aggregates. Regular days,
                        # holidays, and any row invalid even under legacy 16:00 ET still fail
                        # closed.
                        if not _is_genuine_xnys_early_close_day(alert_ts, case_rth_close):
                            raise
                        legacy_close = _legacy_fixed_et_rth_close_utc(alert_ts)
                        _validate_graded_horizon_bar_ts(
                            case_id=cid_str,
                            horizon_key=hk,
                            horizon_minutes=h_min,
                            alert_ts_utc=alert_ts,
                            bar_ts_utc=b_ts,
                            rth_clamped=bool(h_doc_item.get("rth_clamped")),
                            rth_close_override=legacy_close,
                        )
                        legacy_maturity_floor = min(
                            alert_ts + timedelta(minutes=h_min), legacy_close
                        )
                        if rec_ts < legacy_maturity_floor:
                            raise RuntimeError(
                                f"Corrupt alert_horizon_outcomes: GRADED recorded_at_utc "
                                f"{rec_ts.isoformat()} < legacy maturity "
                                f"{legacy_maturity_floor.isoformat()} for {cid_str}:{hk}"
                            ) from None
                        is_quarantined_legacy = True
                    if not is_quarantined_legacy:
                        by_h[hk].append(h_bps_by_case[cid_str][hk])
                        effective_graded_h += 1
                    elif _quarantined_out is not None:
                        _quarantined_out.add(cid_str)
                elif b_ts is not None:
                    raise RuntimeError(
                        f"Corrupt alert_horizon_outcomes: RIGHT_CENSORED bar_ts_utc="
                        f"{b_ts.isoformat()} for {cid_str}:{hk}"
                    )
            if committed_h:
                if raw_last_graded_at is None:
                    raise RuntimeError(
                        f"Corrupt alert_grading_queue: missing last_graded_at_utc for {cid_str}"
                    )
                parsed_last_graded = _parse_ledger_ts_utc(
                    raw_last_graded_at,
                    field_name=f"alert_grading_queue.last_graded_at_utc({cid_str})",
                )
                max_h_rec_ts = max(case_rec_map.values())
                if parsed_last_graded != max_h_rec_ts:
                    raise RuntimeError(
                        f"Corrupt alert_grading_queue.last_graded_at_utc="
                        f"{raw_last_graded_at!r} != max(recorded_at_utc)="
                        f"{max_h_rec_ts.isoformat()} for {cid_str}"
                    )
                if q_outcome_json is None:
                    raise RuntimeError(
                        f"Corrupt alert_grading_queue: NULL outcome_json despite committed "
                        f"horizons {sorted(committed_h)} for {cid_str}"
                    )
                q_doc = _parse_strict_json_object(
                    q_outcome_json, field_name=f"alert_grading_queue.outcome_json({cid_str})"
                )
                raw_hmap = q_doc.get("horizons")
                if not isinstance(raw_hmap, dict) or set(raw_hmap.keys()) != committed_h:
                    raise RuntimeError(
                        f"Corrupt alert_grading_queue.outcome_json.horizons mismatch for {cid_str}"
                    )
                expected_shortfall = (
                    []
                    if int(rc_flag) == 1
                    else [f"+{hk}" for hk in ("5m", "15m", "60m") if hk not in committed_h]
                )
                if q_doc.get("horizon_shortfall") != expected_shortfall:
                    raise RuntimeError(
                        f"Corrupt alert_grading_queue.outcome_json.horizon_shortfall="
                        f"{q_doc.get('horizon_shortfall')!r} != {expected_shortfall!r} "
                        f"for {cid_str}"
                    )
                if (
                    q_doc.get("case_id") != cid_str
                    or str(q_doc.get("symbol") or "").strip().upper() != norm_sym
                    or q_doc.get("side") != norm_side
                ):
                    raise RuntimeError(
                        f"Corrupt alert_grading_queue.outcome_json identity mismatch for {cid_str}"
                    )
                if (
                    _parse_finite_decimal(
                        q_doc.get("entry_price"),
                        field_name=f"alert_grading_queue.outcome_json.entry_price({cid_str})",
                        positive=True,
                    )
                    != entry_price_dec
                ):
                    raise RuntimeError(
                        f"Corrupt alert_grading_queue.outcome_json.entry_price mismatch "
                        f"for {cid_str}"
                    )
                for hk in committed_h:
                    q_h_obj = raw_hmap.get(hk)
                    if not isinstance(q_h_obj, dict) or json.dumps(
                        q_h_obj, sort_keys=True, separators=(",", ":"), allow_nan=False
                    ) != json.dumps(
                        case_h_docs[hk], sort_keys=True, separators=(",", ":"), allow_nan=False
                    ):
                        raise RuntimeError(
                            f"Corrupt alert_grading_queue.outcome_json horizon payload mismatch "
                            f"for {cid_str}:{hk}"
                        )
            else:
                if raw_last_graded_at is not None or q_outcome_json is not None:
                    raise RuntimeError(
                        f"Corrupt alert_grading_queue: ungraded case has persisted grading "
                        f"metadata for {cid_str}"
                    )
            if rc_flag == 1:
                n_cens += 1
            elif 1 <= effective_graded_h <= 2:
                n_shortfall += 1

        def _h_stats(h_min: HorizonMinutes) -> SipHorizonStats:
            vals = by_h[f"{h_min}m"]
            try:
                gp = sum((v for v in vals if v > Decimal("0")), Decimal("0"))
                gl = sum((-v for v in vals if v < Decimal("0")), Decimal("0"))
                mean_val = (sum(vals, Decimal("0")) / Decimal(len(vals))) if vals else None
                pf_val = compute_decimal_profit_factor(vals)
            except (DecimalException, ValueError) as exc:
                raise RuntimeError(
                    f"Corrupt alert_horizon_outcomes arithmetic for {h_min}m: {exc}"
                ) from exc
            return SipHorizonStats(
                horizon_minutes=h_min,
                n_graded=len(vals),
                n_wins=sum(1 for v in vals if v > Decimal("0")),
                n_losses=sum(1 for v in vals if v < Decimal("0")),
                gross_profit_bps=gp,
                gross_loss_bps=gl,
                mean_bps=mean_val,
                profit_factor=pf_val,
            )

        summary_mode: PreGateMode = mode if mode is not None else "prospective_paper"
        return SipCohortSummary(
            mode=summary_mode,
            n_total=n_total,
            n_right_censored=n_cens,
            n_horizon_shortfall=n_shortfall,
            horizon_5m=_h_stats(5),
            horizon_15m=_h_stats(15),
            horizon_60m=_h_stats(60),
        )

    def summarize_committed_outcomes(
        self,
        *,
        mode: PreGateMode,
        feed: str | None = None,
    ) -> SipCohortSummary:
        """Validate cohort persistence integrity and build exact-Decimal cohort summary."""
        con = self._connect()
        try:
            con.isolation_level = None
            con.execute("BEGIN DEFERRED")
            return self._validate_and_summarize_on_conn(con, mode=mode, feed=feed)
        finally:
            if con.in_transaction:
                con.execute("ROLLBACK")
            con.close()


def run_once(
    *,
    manifest_dir: Path,
    mode: PreGateMode = "prospective_paper",
    repo_root: Path | None = None,
    checkpoint_db_path: Path | None = None,
    alert_ledger_db_path: Path | None = None,
    external_bars_df: pl.DataFrame | None = None,
    external_sip_bars: Sequence[SipBar] | None = None,
    external_nbbo_spreads_bps: Mapping[str, float] | None = None,
    external_quote_timestamps_utc: Mapping[str, datetime] | None = None,
    enriched_nms_rows: Mapping[str, Mapping[str, Any]] | None = None,
    sec_parquet_dir: Path | None = None,
    sec_offline_filings: Mapping[str, Sequence[Mapping[str, Any]]] | None = None,
    measured_clock_skew_sec: float | None = None,
    scan_code_digest: str | None = None,
    universe_source: str | None = None,
    now_utc: datetime | None = None,
    bars_source: BarsSource | None = None,
    max_bar_age_sec: float = DEFAULT_MAX_BAR_AGE_SEC,
    publication: _SipPublication | None = None,
) -> Path:
    """Execute one complete WSL-native 24/5 advisory cycle and publish atomic manifest."""
    resolved_root = resolve_repo_root(repo_root)
    risk_sha = verify_risk_kernel_sha256(resolved_root)
    enforce_live_execution_disabled()

    eff_scan_code_digest = (
        scan_code_digest.strip().lower()
        if isinstance(scan_code_digest, str)
        and is_valid_sha256_hex(scan_code_digest.strip().lower())
        else resolve_running_code_digest()
    )

    if external_bars_df is None:
        bars_df = _build_offline_sample_bars(mode)
        data_source: DataSourceKind = "offline_synthetic"
        is_synthetic = True
    else:
        bars_df = external_bars_df
        data_source = "external_bars"
        is_synthetic = False

    if bars_df.height == 0:
        raise RuntimeError("Input bars_df is empty; refusing to publish advisory manifest.")

    eval_cutoff_utc = _normalize_bar_ts_utc(now_utc) if now_utc is not None else None
    if eval_cutoff_utc is not None:
        bars_df = bars_df.filter(pl.col("bar_ts_utc") <= eval_cutoff_utc)
        if bars_df.height == 0:
            raise AlpacaSipBarsError(
                "All input bars lie in the future relative to now_utc; refusing to publish.",
                state="FUTURE_BAR_REJECTED",
                reason="future_bars_only",
            )

    polars_ranked = compute_xs_ranks_polars(bars_df, min_cohort_size=5)

    con = duckdb.connect(":memory:")
    try:
        con.register("wsl_bars", bars_df.to_arrow())
        duckdb_ranked = compute_xs_ranks_duckdb(con, "wsl_bars", min_cohort_size=5)
    finally:
        con.close()

    max_abs_diff = _compute_polars_duckdb_max_abs_diff(polars_ranked, duckdb_ranked)

    # Extract latest cross-sectional timestamp rows (where 3m rank jumps are populated).
    freshness_eval_now: datetime | None = (
        _normalize_bar_ts_utc(now_utc) if now_utc is not None else None
    )
    if is_synthetic:
        latest_ts = polars_ranked["bar_ts_utc"].max()
        latest_rows = polars_ranked.filter(pl.col("bar_ts_utc") == latest_ts).to_dicts()
    else:
        latest_ts, latest_rows = _select_alert_cross_section(polars_ranked)
        if bars_source == "alpaca_sip":
            classify_session_bucket_et(latest_ts)
            freshness_eval_now = now_utc or datetime.now(UTC)
            _check_freshness(
                freshness_eval_now,
                latest_ts,
                max_bar_age_sec,
                gate="selected_cohort_stale",
            )
            if latest_ts != bars_df["bar_ts_utc"].max():
                raise AlpacaSipBarsError(
                    "Refusing to carry an earlier cohort forward",
                    state="COHORT_INCOMPLETE",
                    reason="newest_minute_cohort_incomplete",
                    gate="eligible_bars_missing",
                )
            if publication is not None:
                publication.cross_section_at_newest_minute = True

    latest_ts_utc = _normalize_bar_ts_utc(latest_ts)
    eff_eval_now = (
        latest_ts_utc
        if is_synthetic
        else (freshness_eval_now if freshness_eval_now is not None else latest_ts_utc)
    )

    eff_feed_label = bars_source if bars_source is not None else data_source
    ledger_path = _resolve_alert_ledger_path(
        alert_ledger_db_path=alert_ledger_db_path,
        manifest_dir=manifest_dir,
        feed=eff_feed_label,
    )
    ledger = AppendOnlyAlertLedger(ledger_path)

    valid_enriched_rows: dict[str, Mapping[str, Any]] | None = None
    if enriched_nms_rows is not None:
        valid_enriched_rows = {}
        for k_sym, v_row in enriched_nms_rows.items():
            if not isinstance(v_row, Mapping):
                continue
            raw_m_ts = v_row.get("_manifest_generated_at_utc")
            if isinstance(raw_m_ts, str) and raw_m_ts.strip():
                try:
                    m_dt = _parse_alpaca_ts(raw_m_ts)
                except AlpacaSipBarsError:
                    continue
                if (
                    m_dt > eff_eval_now + timedelta(seconds=5)
                    or (eff_eval_now - m_dt).total_seconds() > DEFAULT_MAX_SCANNER_MANIFEST_AGE_SEC
                ):
                    continue
            valid_enriched_rows[str(k_sym).strip().upper()] = v_row

    cross_symbols = [str(row["symbol"]).strip().upper() for row in latest_rows]
    eff_sec_offline_filings = (
        sec_offline_filings
        if sec_offline_filings is not None
        else (
            {sym: [] for sym in cross_symbols}
            if (is_synthetic and sec_parquet_dir is None)
            else None
        )
    )
    sec_flags_by_sym, sec_meta = resolve_pit_sec_flags(
        cross_symbols,
        as_of_utc=latest_ts_utc,
        mode=mode,
        sec_parquet_dir=sec_parquet_dir,
        sec_offline_filings=eff_sec_offline_filings,
        enriched_nms_rows=valid_enriched_rows,
    )
    unverified_sec_syms = set(sec_meta.get("unverified_symbols") or ())

    validated_quote_timestamps: dict[str, datetime] = {}
    invalid_quote_syms: set[str] = set()
    if external_quote_timestamps_utc is not None:
        for raw_q_sym, raw_q_ts in external_quote_timestamps_utc.items():
            q_sym = str(raw_q_sym).strip().upper()
            if (
                not isinstance(raw_q_ts, datetime)
                or raw_q_ts.tzinfo is None
                or raw_q_ts.utcoffset() is None
            ):
                invalid_quote_syms.add(q_sym)
                continue
            q_ts = raw_q_ts.astimezone(UTC)
            q_age = (eff_eval_now - q_ts).total_seconds()
            if q_age < 0.0 or q_age > max_bar_age_sec:
                invalid_quote_syms.add(q_sym)
                continue
            validated_quote_timestamps[q_sym] = q_ts

    validated_nbbo_spreads: dict[str, float] | None = None
    if external_nbbo_spreads_bps is not None:
        validated_nbbo_spreads = {}
        for raw_s_sym, raw_spread in external_nbbo_spreads_bps.items():
            s_sym = str(raw_s_sym).strip().upper()
            if s_sym in invalid_quote_syms:
                continue
            if (
                not is_synthetic
                and external_quote_timestamps_utc is not None
                and s_sym not in validated_quote_timestamps
            ):
                continue
            sp_val = _finite_float(raw_spread)
            if sp_val is not None and sp_val >= 0.0:
                validated_nbbo_spreads[s_sym] = sp_val

    quote_server_timestamps: list[datetime] = list(validated_quote_timestamps.values())
    clock_skew_sec, clock_skew_source = measure_clock_skew_sec(
        eval_now_utc=eff_eval_now,
        server_timestamps_utc=quote_server_timestamps,
        explicit_clock_skew_sec=measured_clock_skew_sec,
        is_synthetic=is_synthetic,
    )

    sample_alert_records: list[XsRankedAlertRecord] = []
    sample_alert_sides: list[AlertSide] = []
    sample_case_ids: list[str] = []
    sample_spread_sources: dict[str, str] = {}
    sample_spread_values: dict[str, float | None] = {}
    sample_alert_decision_ts: dict[str, datetime] = {}
    sample_bar_confirmed: dict[str, bool] = {}
    grader_payloads: list[dict[str, Any]] = []
    sip_alerts: list[SipAlertEvent] = []

    for row in latest_rows:
        sym = str(row["symbol"]).strip().upper()
        bar_ts_utc = _normalize_bar_ts_utc(row["bar_ts_utc"])
        nms_row = valid_enriched_rows.get(sym) if valid_enriched_rows is not None else None

        raw_trigger = row.get("trigger_family") or (
            nms_row.get("trigger_family") if isinstance(nms_row, Mapping) else None
        )
        trigger_family = (
            str(raw_trigger).strip()
            if isinstance(raw_trigger, str) and raw_trigger.strip()
            else "BREAKOUT_1M_V3"
        )
        row_has_side = "side" in row
        nms_has_side = isinstance(nms_row, Mapping) and "side" in nms_row
        if row_has_side or nms_has_side:
            raw_candidates: list[Any] = []
            if row_has_side:
                raw_candidates.append(row.get("side"))
            if nms_has_side and isinstance(nms_row, Mapping):
                raw_candidates.append(nms_row.get("side"))
            normalized_sides: set[AlertSide] = set()
            chosen_raw: str | None = None
            for cand_side in raw_candidates:
                if not isinstance(cand_side, str) or not cand_side.strip():
                    raise RuntimeError(
                        f"Invalid non-string, null, or blank explicit alert side for {sym}: "
                        f"{cand_side!r}"
                    )
                try:
                    norm_s = derive_alert_side(explicit_side=cand_side)
                except ValueError as exc:
                    raise RuntimeError(
                        f"Invalid explicit alert side for {sym}: {cand_side!r}"
                    ) from exc
                normalized_sides.add(norm_s)
                chosen_raw = cand_side
            if len(normalized_sides) > 1:
                raise RuntimeError(
                    f"Conflicting explicit alert sides for {sym}: {raw_candidates!r}"
                )
            explicit_side: str | None = chosen_raw
        else:
            explicit_side = None

        xs_rank_1m = float(row["xs_pct_rank_1m"])
        xs_jump_3m = float(row["xs_rank_jump_3m"])
        xs_jump = float(row["xs_rank_jump"])
        raw_rank_sec = row["xs_pct_rank_sec"]
        if raw_rank_sec is None and isinstance(nms_row, Mapping):
            raw_rank_sec = nms_row.get("xs_pct_rank_sec")
        xs_rank_sec = None if raw_rank_sec is None else _finite_float(raw_rank_sec)
        if xs_rank_sec is not None and not (0.0 <= xs_rank_sec <= 1.0):
            xs_rank_sec = None
        if is_synthetic:
            vwap_dist_atr = 2.10 if sym == "SMCI" else 0.45
            rvol_at_time = 3.80 if sym == "SMCI" else 2.80
            session_bucket = "RTH_CORE"
        else:
            metrics = derive_bar_metrics(bars_df, symbol=sym, asof_utc=bar_ts_utc)
            vwap_dist_atr = metrics.vwap_dist_atr
            rvol_at_time = metrics.rvol_at_time
            session_bucket = metrics.session_bucket

        case_id = build_daemon_case_id(
            mode=mode,
            symbol=sym,
            bar_ts_utc=bar_ts_utc,
            scan_code_digest=eff_scan_code_digest,
            feed=eff_feed_label,
        )
        alert_age_sec, bar_confirmed, alert_decision_ts_utc = measure_alert_age_sec(
            bar_ts_utc=bar_ts_utc,
            eval_now_utc=eff_eval_now,
            is_synthetic=is_synthetic,
        )
        sample_alert_decision_ts[sym] = alert_decision_ts_utc
        sample_bar_confirmed[sym] = bar_confirmed

        prior_same_day_ts = ledger.count_prior_same_et_day_timestamps(
            mode=mode,
            symbol=sym,
            bar_ts_utc=alert_decision_ts_utc,
            exclude_case_id=case_id,
            feed=eff_feed_label,
        )
        crowding_series = compute_day_event_crowding_counts(
            [*prior_same_day_ts, alert_decision_ts_utc]
        )
        crowding = int(crowding_series[-1]) if crowding_series else 1

        spread_bps, spread_src = _resolve_spread_bps(
            symbol=sym,
            row=row,
            nbbo_spreads_bps=validated_nbbo_spreads,
            enriched_nms_rows=valid_enriched_rows,
            is_synthetic=is_synthetic,
        )
        sample_spread_sources[sym] = spread_src
        sample_spread_values[sym] = spread_bps
        sec_flag, filed_at_utc = sec_flags_by_sym.get(sym, ("NONE", bar_ts_utc))
        halt_proximity = bool(
            row.get("halt_proximity_flag")
            or (isinstance(nms_row, Mapping) and nms_row.get("halt_proximity_flag"))
        )
        telemetry_complete = bool(
            spread_bps is not None and clock_skew_sec is not None and sym not in unverified_sec_syms
        )

        band = classify_h128_advisory_band(
            trigger_family=trigger_family,
            session_bucket=session_bucket,
            xs_pct_rank_1m=xs_rank_1m,
            xs_rank_jump_3m=xs_jump_3m,
            vwap_dist_atr=vwap_dist_atr,
            rvol_at_time=rvol_at_time,
            day_event_crowding_count=crowding,
            xs_pct_rank_sec=xs_rank_sec,
        )
        try:
            alert_side = derive_alert_side(
                explicit_side=explicit_side,
                trigger_family=trigger_family,
                h128_advisory_band=band,
            )
        except ValueError as exc:
            raise RuntimeError(f"Invalid alert side for {sym}: {exc}") from exc

        record = XsRankedAlertRecord(
            symbol=sym,
            bar_ts_utc=bar_ts_utc,
            session_bucket=session_bucket,
            trigger_family=trigger_family,
            daily_change_pct=float(row["daily_change_pct"]),
            ret_from_open_pct=float(row["ret_from_open_pct"]),
            upper_wick_frac=float(row["upper_wick_frac"]),
            xs_pct_rank_1m=xs_rank_1m,
            xs_rank_jump=xs_jump,
            xs_rank_jump_3m=xs_jump_3m,
            xs_pct_rank_sec=xs_rank_sec,
            day_event_crowding_count=crowding,
            h128_orientation=H128_ORIENTATION,
            h128_advisory_band=band,
            order_eligible=False,
        )
        sample_alert_records.append(record)
        sample_alert_sides.append(alert_side)
        sample_case_ids.append(case_id)

        grader_payloads.append(
            {
                "schema": ALERT_PACKET_V3_SCHEMA,
                "case_id": case_id,
                "symbol": sym,
                "filed_at_utc": filed_at_utc.isoformat(),
                "bar_ts_utc": bar_ts_utc.isoformat(),
                "session_bucket": session_bucket,
                "trigger_family": trigger_family,
                "lane": ALLOWED_PAPER_LANE,
                "xs_pct_rank_1m": xs_rank_1m,
                "xs_rank_jump_3m": xs_jump_3m,
                "xs_rank_jump": xs_jump,
                "xs_pct_rank_sec": xs_rank_sec,
                "rvol_at_time": rvol_at_time,
                "vwap_dist_atr": vwap_dist_atr,
                "spread_bps": spread_bps if spread_bps is not None else 0.0,
                "sec_flag": sec_flag,
                "halt_proximity_flag": halt_proximity,
                "day_event_crowding_count": crowding,
                "barstate_isconfirmed": bar_confirmed,
                "alert_age_sec": alert_age_sec,
                "clock_skew_sec": clock_skew_sec if clock_skew_sec is not None else 999.0,
                "coverage_manifest_readable": telemetry_complete,
                "port": ALLOWED_PAPER_PORT,
                "daily_change_pct": record.daily_change_pct,
                "ret_from_open_pct": record.ret_from_open_pct,
                "upper_wick_frac": record.upper_wick_frac,
                "rule612_risk_pct": "1.00",
                "daily_dd_pct": "-0.25",
                "live_execution_enabled": False,
                "semi_auto_confirmed": False,
                "h128_orientation": H128_ORIENTATION,
                "order_eligible": False,
            }
        )
        sip_alerts.append(
            SipAlertEvent(
                case_id=case_id,
                symbol=sym,
                alert_ts_utc=alert_decision_ts_utc,
                entry_price=Decimal(str(row["close"])),
                side=alert_side,
            )
        )

    # Append one Priority-1 unconfirmed-bar synthetic trap so DetPreGate bypass is exercised.
    if grader_payloads:
        trap_payload = dict(grader_payloads[0])
        trap_payload["case_id"] = build_daemon_case_id(
            mode=mode,
            symbol="TRAP_UNCONFIRMED",
            bar_ts_utc=latest_ts_utc,
            scan_code_digest=eff_scan_code_digest,
            feed=eff_feed_label,
        )
        trap_payload["barstate_isconfirmed"] = False
        grader_payloads.append(trap_payload)

    if external_sip_bars is not None:
        sip_bars = list(external_sip_bars)
    elif is_synthetic:
        sip_bars = _build_sip_bars_for_alerts(sip_alerts)
    else:
        sip_bars = []

    db_path = (
        checkpoint_db_path
        if checkpoint_db_path is not None
        else manifest_dir / "wsl_24x5_grader_checkpoints.sqlite3"
    )
    grader = DurableAlertBatchGrader(
        db_path,
        mode=mode,
        classifier=classify_r5_deterministic_offline,
        r5_sha256=FROZEN_R5_PROGRAM_SHA256,
    )
    workflow_id = build_daemon_workflow_id(
        mode=mode,
        bar_ts_utc=latest_ts_utc,
        scan_code_digest=eff_scan_code_digest,
        feed=eff_feed_label,
    )
    batch_report = grader.grade_batch(workflow_id=workflow_id, payloads=grader_payloads)

    verdict_by_case = {v.case_id: v for v in batch_report.verdicts}
    payload_by_case = {str(p["case_id"]): p for p in grader_payloads}
    sample_alerts_out: list[dict[str, Any]] = []
    for cid, rec, alert_side in zip(
        sample_case_ids, sample_alert_records, sample_alert_sides, strict=True
    ):
        verdict = verdict_by_case[cid]
        p = payload_by_case[cid]
        alert_dict = {
            "case_id": cid,
            "symbol": rec.symbol,
            "bar_ts_utc": rec.bar_ts_utc.isoformat(),
            "bar_close_utc": (rec.bar_ts_utc + timedelta(minutes=1)).isoformat(),
            "alert_decision_ts_utc": sample_alert_decision_ts[rec.symbol].isoformat(),
            "bar_confirmed": sample_bar_confirmed[rec.symbol],
            "session_bucket": rec.session_bucket,
            "vwap_dist_atr": p["vwap_dist_atr"],
            "rvol_at_time": p["rvol_at_time"],
            "spread_bps": sample_spread_values.get(rec.symbol),
            "spread_bps_source": sample_spread_sources.get(rec.symbol, "unavailable"),
            "sec_flag": p["sec_flag"],
            "halt_proximity_flag": bool(p["halt_proximity_flag"]),
            "alert_age_sec": p["alert_age_sec"],
            "clock_skew_sec": clock_skew_sec,
            "telemetry_complete": bool(p["coverage_manifest_readable"]),
            "day_event_crowding_count": rec.day_event_crowding_count,
            "trigger_family": rec.trigger_family,
            "side": alert_side,
            "daily_change_pct": rec.daily_change_pct,
            "ret_from_open_pct": rec.ret_from_open_pct,
            "upper_wick_frac": rec.upper_wick_frac,
            "xs_pct_rank_1m": rec.xs_pct_rank_1m,
            "xs_pct_rank_sec": rec.xs_pct_rank_sec,
            "xs_rank_jump": rec.xs_rank_jump,
            "xs_rank_jump_3m": rec.xs_rank_jump_3m,
            "h128_orientation": rec.h128_orientation,
            "h128_advisory_band": rec.h128_advisory_band,
            "graded_verdict": verdict.verdict,
            "order_eligible": False,
        }
        sample_alerts_out.append(alert_dict)

    generated_at_utc = datetime.now(tz=UTC) if now_utc is None else _normalize_bar_ts_utc(now_utc)
    if bars_source == "alpaca_sip":
        _check_freshness(
            generated_at_utc,
            latest_ts_utc,
            max_bar_age_sec,
            gate="publication_stale",
        )
        if publication is not None:
            publication.run_once_fresh = True
            publication.generated_at_utc = generated_at_utc.isoformat()

    # Truncate future SIP & snapshot bars BEFORE computing provenance (including synthetic mode).
    causal_bars_df = bars_df.filter(pl.col("bar_ts_utc") <= generated_at_utc)
    if causal_bars_df.height == 0:
        raise AlpacaSipBarsError(
            "All snapshot bars lie in the future relative to generated_at_utc.",
            state="FUTURE_BAR_REJECTED",
            reason="future_bars_only",
        )
    causal_raw_sip_bars = [
        b for b in sip_bars if _normalize_bar_ts_utc(b.bar_ts_utc) <= generated_at_utc
    ]
    input_digest_sha256, source_latest_bar_utc = _compute_input_provenance(
        causal_bars_df, causal_raw_sip_bars
    )
    source_freshness_sec = (generated_at_utc - source_latest_bar_utc).total_seconds()

    def _summarize_projections(
        projs: Sequence[SipForwardOutcome], *, target_mode: PreGateMode
    ) -> SipCohortSummary:
        def _h_stats(h_min: HorizonMinutes) -> SipHorizonStats:
            attr = f"fwd_{h_min}m_bps"
            vals = [
                getattr(row, attr)
                for row in projs
                if (not row.right_censored) and getattr(row, attr) is not None
            ]
            gp = sum((v for v in vals if v > Decimal("0")), Decimal("0"))
            gl = sum((-v for v in vals if v < Decimal("0")), Decimal("0"))
            return SipHorizonStats(
                horizon_minutes=h_min,
                n_graded=len(vals),
                n_wins=sum(1 for v in vals if v > Decimal("0")),
                n_losses=sum(1 for v in vals if v < Decimal("0")),
                gross_profit_bps=gp,
                gross_loss_bps=gl,
                mean_bps=(sum(vals, Decimal("0")) / Decimal(len(vals))) if vals else None,
                profit_factor=compute_decimal_profit_factor(vals),
            )

        return SipCohortSummary(
            mode=target_mode,
            n_total=len(projs),
            n_right_censored=sum(1 for r in projs if r.right_censored),
            n_horizon_shortfall=sum(
                1 for r in projs if (not r.right_censored) and bool(r.horizon_shortfall)
            ),
            horizon_5m=_h_stats(5),
            horizon_15m=_h_stats(15),
            horizon_60m=_h_stats(60),
        )

    # Persist ONLY confirmed bars in the append-only alert ledger and forward grading queue.
    confirmed_ledger_records = [
        (ev, row_dict)
        for ev, row_dict in zip(sip_alerts, sample_alerts_out, strict=True)
        if bool(row_dict.get("bar_confirmed"))
    ]
    newly_emitted_count = ledger.append_alerts(
        records=confirmed_ledger_records,
        mode=mode,
        feed=eff_feed_label,
        scan_code_digest=eff_scan_code_digest,
        emitted_at_utc=generated_at_utc,
    )
    if is_synthetic and external_sip_bars is None:
        try:
            sip_outcomes, _raw_syn_summary = grade_sip_forward_outcomes(
                sip_alerts, causal_raw_sip_bars, mode=mode
            )
        except (SipHoldoutViolationError, DecimalException) as exc:
            raise RuntimeError(f"Forward grading invariant failure: {exc}") from exc
        newly_graded_count, newly_committed_projs = ledger.record_graded_outcomes_detailed(
            sip_outcomes, graded_at_utc=generated_at_utc, feed=eff_feed_label
        )
        sip_summary = _summarize_projections(newly_committed_projs, target_mode=mode)
        mature_evaluated_count = len(sip_alerts)
        pending_immature_count = 0
        committed_cumulative_summary = ledger.summarize_committed_outcomes(
            mode=mode, feed=eff_feed_label
        )
        total_ledger_count = committed_cumulative_summary.n_total
    else:
        # Alpaca 1m bars are open-stamped while `close` is knowable only at bar_open + 60s.
        close_stamped_sip_bars = [
            SipBar(
                symbol=b.symbol,
                bar_ts_utc=_normalize_bar_ts_utc(b.bar_ts_utc) + timedelta(minutes=1),
                close=b.close,
            )
            for b in causal_raw_sip_bars
            if _normalize_bar_ts_utc(b.bar_ts_utc) + timedelta(minutes=1) <= generated_at_utc
        ]
        max_bar_ts_by_symbol: dict[str, datetime] = {}
        for b in close_stamped_sip_bars:
            b_sym = str(b.symbol).strip().upper()
            b_ts = _normalize_bar_ts_utc(b.bar_ts_utc)
            prev_ts = max_bar_ts_by_symbol.get(b_sym)
            if prev_ts is None or b_ts > prev_ts:
                max_bar_ts_by_symbol[b_sym] = b_ts
        mature_alerts, pending_immature_count, total_ledger_count = (
            ledger.load_mature_alerts_for_grading(
                mode=mode,
                eval_now_utc=generated_at_utc,
                feed=eff_feed_label,
                max_bar_ts_by_symbol=max_bar_ts_by_symbol,
            )
        )
        try:
            sip_outcomes, _raw_summary = grade_sip_forward_outcomes(
                mature_alerts, close_stamped_sip_bars, mode=mode
            )
        except (SipHoldoutViolationError, DecimalException) as exc:
            raise RuntimeError(f"Forward grading invariant failure: {exc}") from exc
        newly_graded_count, newly_committed_projs = ledger.record_graded_outcomes_detailed(
            sip_outcomes,
            graded_at_utc=generated_at_utc,
            feed=eff_feed_label,
            max_bar_ts_by_symbol=max_bar_ts_by_symbol,
        )
        sip_summary = _summarize_projections(newly_committed_projs, target_mode=mode)
        mature_evaluated_count = len(mature_alerts)
        committed_cumulative_summary = ledger.summarize_committed_outcomes(
            mode=mode, feed=eff_feed_label
        )

    manifest_payload: dict[str, Any] = {
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "host_mode": HOST_MODE,
        "generated_at_utc": generated_at_utc.isoformat(),
        SCAN_CODE_DIGEST_FIELD: eff_scan_code_digest,
        "data_source": data_source,
        "bars_source": eff_feed_label,
        "universe_source": universe_source
        or ("offline_synthetic" if is_synthetic else "external_bars"),
        "alert_cross_section_utc": latest_ts_utc.isoformat(),
        "is_synthetic": is_synthetic,
        "input_digest_sha256": input_digest_sha256,
        "source_latest_bar_utc": source_latest_bar_utc.isoformat(),
        "source_freshness_sec": source_freshness_sec,
        "mode": mode,
        "live_execution_enabled": False,
        "order_eligible": False,
        "risk_kernel_sha256": risk_sha,
        "h128_orientation": H128_ORIENTATION,
        "r5_contract_sha256": FROZEN_R5_PROGRAM_SHA256,
        "owner_required_alert_fields": list(OWNER_REQUIRED_ALERT_FIELDS),
        "polars_duckdb_parity_verified": True,
        "polars_duckdb_max_abs_diff": max_abs_diff,
        "telemetry_provenance": {
            "clock_skew_sec": clock_skew_sec,
            "clock_skew_source": clock_skew_source,
            "spread_bps_sources": sorted(set(sample_spread_sources.values())),
            "sec_pit_enrichment": sec_meta,
            "crowding_source": "append_only_alert_ledger_causal_et_day",
        },
        "alert_ledger_summary": {
            "ledger_db_path": str(ledger.db_path),
            "compatible_schema": "watched.sqlite3:alerts.v1",
            "newly_emitted_count": newly_emitted_count,
            "mature_evaluated_count": mature_evaluated_count,
            "newly_graded_count": newly_graded_count,
            "pending_immature_count": pending_immature_count,
            "total_ledger_alerts": total_ledger_count,
            "committed_cumulative_summary": _serialize_sip_summary(committed_cumulative_summary),
            "min_horizon_minutes": int(MIN_FORWARD_GRADING_HORIZON.total_seconds() // 60),
            "order_eligible": False,
        },
        "sample_alerts": sample_alerts_out,
        "pregate_summary": {
            "total_items": batch_report.total_items,
            "pregate_bypasses": batch_report.pregate_bypasses,
            "passed_items": batch_report.total_items - batch_report.pregate_bypasses,
            "order_eligible": False,
        },
        "sip_forward_summary": _serialize_sip_summary(sip_summary),
        "durable_grader_summary": {
            "workflow_id": batch_report.workflow_id,
            "r5_sha256": batch_report.r5_sha256,
            "total_items": batch_report.total_items,
            "pregate_bypasses": batch_report.pregate_bypasses,
            "classifier_calls_this_run": batch_report.classifier_calls_this_run,
            "checkpoint_hits": batch_report.checkpoint_hits,
            "total_completed_classifier_calls": batch_report.total_completed_classifier_calls,
            "duplicate_classifier_calls": batch_report.duplicate_classifier_calls,
            "idempotency_verified": batch_report.idempotency_verified,
            "order_eligible": False,
        },
    }

    manifest_path = manifest_dir / MANIFEST_FILENAME
    _atomic_write_json(manifest_path, manifest_payload)
    if not is_synthetic:
        from tier0_sota.live.after_alert_manifest import (
            build_after_alert_performance_live_rank_manifest,
            load_mature_outcomes_from_alert_ledger,
            load_watched_sqlite_alerts,
            write_after_alert_performance_live_rank_manifest,
        )

        def _read_optional_manifest(p: Path) -> dict[str, Any] | None:
            if not p.is_file():
                return None
            try:
                loaded = json.loads(p.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                return None
            return loaded if isinstance(loaded, dict) else None

        live_rank_doc = _read_optional_manifest(manifest_dir / "grand_market_ranking_manifest.json")
        live_movers_doc = _read_optional_manifest(
            manifest_dir / "live_whole_market_movers_manifest.json"
        )
        raw_emb = (
            live_movers_doc.get("grand_market_ranking")
            if isinstance(live_movers_doc, dict)
            else None
        )
        eff_rank_doc: dict[str, Any] = (
            live_rank_doc
            if live_rank_doc is not None
            else (raw_emb if isinstance(raw_emb, dict) else {})
        )
        ledger_mature = load_mature_outcomes_from_alert_ledger(
            ledger.db_path, mode=mode, as_of_utc=generated_at_utc
        )
        ledger_watched = load_watched_sqlite_alerts(ledger.db_path)
        if eff_rank_doc or ledger_mature or ledger_watched:
            aa_manifest = build_after_alert_performance_live_rank_manifest(
                ranking_doc=eff_rank_doc,
                movers_doc=live_movers_doc,
                standalone_ranking_doc=live_rank_doc if live_movers_doc is not None else None,
                mature_outcomes=ledger_mature,
                watched_alerts=ledger_watched,
                mode=mode,
                now_utc=generated_at_utc,
            )
            write_after_alert_performance_live_rank_manifest(
                aa_manifest,
                manifest_dir=manifest_dir,
            )
    if publication is not None:
        publication.manifest_published = True
    return manifest_path


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Single-shot WSL-native 24/5 advisory daemon (XS ranker + DetPreGate + "
            "SIP forward grader + durable R5 batch grader)."
        )
    )
    parser.add_argument(
        "--once",
        action="store_true",
        help="Run a single deterministic cycle and exit (systemd timer drives cadence).",
    )
    parser.add_argument(
        "--manifest-dir",
        type=Path,
        default=Path(
            os.environ.get(
                "TIER0_WSL_DAEMON_MANIFEST_DIR",
                str(resolve_repo_root() / "artifacts" / "wsl_24x5_daemon"),
            )
        ),
        help="Output directory for atomic wsl_24x5_daemon_manifest.json and checkpoint DB.",
    )
    parser.add_argument(
        "--mode",
        choices=("prospective_paper", "prewall_pit"),
        default="prospective_paper",
        help="DetPreGate and SIP forward grader operating window mode.",
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=None,
        help="Optional repository root override for risk.py SHA-256 verification.",
    )
    parser.add_argument(
        "--checkpoint-db",
        type=Path,
        default=None,
        help="Optional SQLite WAL checkpoint DB path.",
    )
    parser.add_argument(
        "--alert-ledger-db",
        type=Path,
        default=None,
        help=(
            "Optional PR #374-compatible append-only SQLite alert ledger DB. "
            f"Env: {ALERT_LEDGER_DB_ENV}."
        ),
    )
    env_scanner_dir = os.environ.get(SCANNER_MANIFEST_DIR_ENV, "").strip()
    parser.add_argument(
        "--scanner-manifest-dir",
        type=Path,
        default=Path(env_scanner_dir) if env_scanner_dir else None,
        help=(
            "Optional directory containing enriched grand_market_ranking_manifest.json / "
            f"live_whole_market_movers_manifest.json. Env: {SCANNER_MANIFEST_DIR_ENV}."
        ),
    )
    env_bars_source = os.environ.get(BARS_SOURCE_ENV, "").strip() or "offline_synthetic"
    parser.add_argument(
        "--bars-source",
        choices=BARS_SOURCES,
        default=env_bars_source,
        help=(
            "Bar input: offline_synthetic (default, no network) or alpaca_sip (read-only "
            f"Alpaca SIP 1m bars; creds via fnox exec --profile paper). Env: {BARS_SOURCE_ENV}."
        ),
    )
    env_symbols = os.environ.get(SYMBOLS_ENV, "").strip()
    parser.add_argument(
        "--symbols",
        default=env_symbols or None,
        help=(
            "Optional comma-separated alpaca_sip advisory universe (>= 5). "
            "When omitted, discovers enriched NMS rows or uses liquid NMS fallback. "
            f"Env: {SYMBOLS_ENV}."
        ),
    )
    parser.add_argument(
        "--max-bar-age-sec",
        default=os.environ.get(MAX_BAR_AGE_ENV, "").strip() or str(DEFAULT_MAX_BAR_AGE_SEC),
        help=(
            "alpaca_sip freshness ceiling: fail closed when the newest SIP bar is older than "
            f"this many seconds (default {DEFAULT_MAX_BAR_AGE_SEC}). Env: {MAX_BAR_AGE_ENV}."
        ),
    )
    args = parser.parse_args(argv)
    try:
        max_bar_age = float(args.max_bar_age_sec)
    except ValueError:
        max_bar_age = float("nan")
    if not math.isfinite(max_bar_age) or max_bar_age <= 0:
        parser.error(
            f"--max-bar-age-sec/{MAX_BAR_AGE_ENV}={args.max_bar_age_sec!r} must be a positive "
            "number of seconds"
        )
    args.max_bar_age_sec = max_bar_age
    if args.bars_source not in BARS_SOURCES:
        parser.error(
            f"{BARS_SOURCE_ENV}={args.bars_source!r} is not one of {', '.join(BARS_SOURCES)}"
        )
    if args.bars_source == "alpaca_sip" and args.mode != "prospective_paper":
        parser.error("--bars-source alpaca_sip requires --mode prospective_paper")
    explicit_symbols_raw = args.symbols
    has_explicit_syms = bool(explicit_symbols_raw is not None and explicit_symbols_raw.strip())
    if args.bars_source == "alpaca_sip" and not has_explicit_syms:
        # Defer automatic SIP manifest/universe resolution to main()'s decision-clock stage
        # so stale manifests never terminate startup and failed-tick cleanup always runs.
        resolved_syms = DEFAULT_NMS_FALLBACK_SYMBOLS
        universe_source = "deferred_decision_clock"
        enriched_rows: dict[str, dict[str, Any]] = {}
    else:
        try:
            resolved_syms, universe_source, enriched_rows = resolve_advisory_symbols(
                explicit_symbols_raw,
                scanner_manifest_dir=args.scanner_manifest_dir,
                manifest_dir=args.manifest_dir,
            )
        except ValueError as exc:
            parser.error(str(exc))
    args.explicit_symbols_raw = explicit_symbols_raw
    args.symbols = resolved_syms
    args.universe_source = universe_source
    args.enriched_nms_rows = enriched_rows
    return args


FAIL_CLOSED_EXIT_CODE: Final[int] = 2


def _fail_closed(*, stage: str, bars_source: str, mode: str, exc: BaseException) -> int:
    """Emit one structured JSON fail-closed record on stderr and return exit code 2."""
    record: dict[str, Any] = {
        "event": "wsl_24x5_daemon_fail_closed",
        "state": "DATA_ERROR",
        "reason": stage,
        "gate": exc.gate if isinstance(exc, AlpacaSipBarsError) else "unknown",
        "status": "FAIL-CLOSED",
        "stage": stage,
        "bars_source": bars_source,
        "mode": mode,
        "error_type": type(exc).__name__,
        "error": str(exc),
        "exit_code": FAIL_CLOSED_EXIT_CODE,
        "manifest_published": False,
        "generated_at_utc": datetime.now(tz=UTC).isoformat(),
    }
    if isinstance(exc, AlpacaSipBarsError):
        record.update(state=exc.state, reason=exc.reason)
        if exc.age is not None:
            record["bar_age_sec"] = exc.age
    sys.stderr.write(
        f"FAIL-CLOSED bars_source={bars_source} stage={stage}: {exc}\n"
        + json.dumps(record, sort_keys=True)
        + "\n"
    )
    return FAIL_CLOSED_EXIT_CODE


def _bars_deadline(_signal: int, _frame: object) -> None:
    raise AlpacaSipBarsError(
        "SIP request deadline exceeded", state="DEPENDENCY_TIMEOUT", reason="bars_timeout"
    )


def main(argv: list[str] | None = None) -> int:
    try:
        args = _parse_args(argv)
    except SystemExit as exc:
        if exc.code != 2:
            raise
        return _fail_closed(
            stage="config",
            bars_source="unknown",
            mode="unknown",
            exc=AlpacaSipBarsError(
                "Invalid daemon arguments", state="CONFIG_ERROR", reason="invalid_arguments"
            ),
        )
    if not args.once:
        raise RuntimeError(
            "Polling loops are prohibited; invoke with --once (systemd timer drives cadence)."
        )
    external_bars_df: pl.DataFrame | None = None
    external_sip_bars: list[SipBar] | None = None
    external_nbbo_spreads: dict[str, float] | None = None
    external_quote_ts: dict[str, datetime] | None = None
    publication = None
    if args.bars_source == "alpaca_sip":
        publication = _SipPublication()
        verify_risk_kernel_sha256(resolve_repo_root(args.repo_root))
        enforce_live_execution_disabled()
        now = datetime.now(UTC)
        try:
            if not all(resolve_alpaca_env_creds(ALPACA_SIP_ACCOUNT)):
                raise AlpacaSipBarsError(
                    "Missing paper credentials",
                    state="SECRET_INJECTOR_FAILURE",
                    reason="missing_credentials",
                )
            try:
                closed = _sip_closure(now, publication)
                cache = os.environ.get("CACHE_DIRECTORY")
                previous = _regular_clock(now, Path(cache) / "xnys.json") if cache else None
            except AlpacaSipBarsError:
                raise
            except Exception as exc:
                raise AlpacaSipBarsError(
                    "Calendar unavailable", state="UNKNOWN", reason="calendar_unavailable"
                ) from exc
            if closed:
                (args.manifest_dir / MANIFEST_FILENAME).unlink(missing_ok=True)
                print(
                    json.dumps(
                        {
                            "event": "wsl_24x5_daemon_closed",
                            "state": "CLOSED",
                            "reason": closed,
                            "generated_at_utc": now.isoformat(),
                            "manifest_published": False,
                            "order_eligible": False,
                        }
                    )
                )
                return 0
            # alpaca-py has no transport timeout. Bound all pages and retries
            # inside the 60 second service deadline, leaving time for diagnostics.
            captured_clients: list[Any] = []

            def _capturing_client_factory(api_key: str, secret_key: str) -> StockBarsClient:
                client = _default_bars_client(api_key, secret_key)
                captured_clients.append(client)
                return client

            # Re-resolve against ALL candidate manifests using decision clock `now` so a stale
            # grand_market_ranking_manifest never masks a fresh live_whole_market_movers_manifest.
            try:
                active_symbols, active_universe_source, active_enriched = resolve_advisory_symbols(
                    getattr(args, "explicit_symbols_raw", None),
                    scanner_manifest_dir=args.scanner_manifest_dir,
                    manifest_dir=args.manifest_dir,
                    as_of_utc=now,
                )
            except ValueError as exc:
                raise AlpacaSipBarsError(
                    str(exc),
                    state="COHORT_INCOMPLETE",
                    reason="insufficient_non_disarmed_cohort",
                ) from exc
            args.symbols = active_symbols
            args.enriched_nms_rows = active_enriched
            args.universe_source = active_universe_source

            existing_ledger_path = _resolve_alert_ledger_path(
                alert_ledger_db_path=args.alert_ledger_db,
                manifest_dir=args.manifest_dir,
                feed=args.bars_source,
            )
            pending_syms: tuple[str, ...] = ()
            earliest_pending_ts: datetime | None = None
            if existing_ledger_path.exists() or existing_ledger_path.is_symlink():
                try:
                    existing_ledger = AppendOnlyAlertLedger(existing_ledger_path)
                    pending_syms, earliest_pending_ts = (
                        existing_ledger.list_pending_symbols_and_earliest_ts(
                            mode=args.mode,
                            et_date=None,
                            feed=args.bars_source,
                        )
                    )
                except (OSError, sqlite3.Error, ValueError, RuntimeError, OverflowError) as exc:
                    raise AlpacaSipBarsError(
                        f"Alert ledger unavailable: {exc}",
                        state="DATA_ERROR",
                        reason="alert_ledger_unavailable",
                    ) from exc
            old_handler = signal.signal(signal.SIGALRM, _bars_deadline)
            try:
                signal.alarm(35)
                # Keep active-universe fetch strictly bounded to the current session window so
                # multi-day pending backlogs never inflate 100 active symbols over the 200k bar cap.
                external_bars_df, external_sip_bars = fetch_alpaca_sip_bars(
                    tuple(active_symbols),
                    now_utc=now,
                    bars_client_factory=_capturing_client_factory,
                    previous_close=previous,
                    earliest_bar_utc=None,
                    max_bar_age_sec=args.max_bar_age_sec,
                    publication=publication,
                )
                if pending_syms and earliest_pending_ts is not None and captured_clients:
                    pending_sip_bars = _fetch_pending_grading_sip_bars(
                        pending_syms,
                        now_utc=now,
                        earliest_bar_utc=earliest_pending_ts,
                        client=captured_clients[-1],
                    )
                    if pending_sip_bars:
                        by_key = {(b.symbol, b.bar_ts_utc): b for b in external_sip_bars}
                        for pb in pending_sip_bars:
                            by_key[(pb.symbol, pb.bar_ts_utc)] = pb
                        external_sip_bars = sorted(
                            by_key.values(), key=lambda b: (b.symbol, b.bar_ts_utc)
                        )
                if captured_clients:
                    external_nbbo_spreads, external_quote_ts = fetch_alpaca_sip_nbbo_quotes(
                        active_symbols,
                        client=captured_clients[-1],
                        now_utc=None,
                        max_quote_age_sec=args.max_bar_age_sec,
                    )
            finally:
                signal.alarm(0)
                signal.signal(signal.SIGALRM, old_handler)
        except (AlpacaSipBarsError, PermissionError) as exc:
            # A failed tick cannot leave yesterday's advisory in the current slot.
            (args.manifest_dir / MANIFEST_FILENAME).unlink(missing_ok=True)
            return _fail_closed(
                stage="fetch", bars_source=args.bars_source, mode=args.mode, exc=exc
            )
    try:
        manifest_path = run_once(
            manifest_dir=args.manifest_dir,
            mode=args.mode,
            repo_root=args.repo_root,
            checkpoint_db_path=args.checkpoint_db,
            alert_ledger_db_path=args.alert_ledger_db,
            external_bars_df=external_bars_df,
            external_sip_bars=external_sip_bars,
            external_nbbo_spreads_bps=external_nbbo_spreads,
            external_quote_timestamps_utc=external_quote_ts,
            enriched_nms_rows=args.enriched_nms_rows,
            universe_source=args.universe_source,
            bars_source=args.bars_source,
            max_bar_age_sec=args.max_bar_age_sec,
            publication=publication,
        )
    except (
        RuntimeError,
        sqlite3.Error,
        OSError,
        DecimalException,
        SipHoldoutViolationError,
    ) as exc:
        if args.bars_source == "alpaca_sip":
            (args.manifest_dir / MANIFEST_FILENAME).unlink(missing_ok=True)
        # CLOSED-session bars, degenerate cross-sections, parity/provenance violations,
        # and ledger/checkpoint SQLite or OS errors refuse to publish with exit 2.
        return _fail_closed(stage="run_once", bars_source=args.bars_source, mode=args.mode, exc=exc)
    sys.stdout.write(f"Wrote {manifest_path}\n")
    if publication is not None:
        print(
            json.dumps(
                {
                    "event": "wsl_24x5_daemon_published",
                    "state": "OPEN_PUBLISHED",
                    "bars_source": args.bars_source,
                    **asdict(publication),
                    "order_eligible": False,
                    "invocation_id": os.environ.get("INVOCATION_ID"),
                }
            )
        )
    return 0


if __name__ == "__main__":
    if runtime := os.environ.get("RUNTIME_DIRECTORY"):
        (Path(runtime) / "python-started").touch()
    raise SystemExit(main())
