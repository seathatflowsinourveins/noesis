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
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, datetime, timedelta
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any, Final, Literal, NamedTuple, Protocol
from zoneinfo import ZoneInfo

import duckdb
import polars as pl
from alpaca.common.enums import Sort
from alpaca.common.exceptions import APIError
from alpaca.data.enums import Adjustment, DataFeed
from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.requests import StockBarsRequest
from alpaca.data.timeframe import TimeFrame

from tier0_sota import engine as eng
from tier0_sota.discovery import get_xnys_calendar
from tier0_sota.live.alert_pregate import (
    ALERT_PACKET_V3_SCHEMA,
    ALLOWED_PAPER_LANE,
    ALLOWED_PAPER_PORT,
    PreGateMode,
)
from tier0_sota.live.durable_alert_grader import (
    FROZEN_R5_PROGRAM_SHA256,
    DurableAlertBatchGrader,
    classify_r5_deterministic_offline,
)
from tier0_sota.live.scanner import Timeout as ObserverTimeout
from tier0_sota.live.scanner import resolve_alpaca_env_creds, resolve_session_market_feed
from tier0_sota.live.sip_outcome_grader import (
    AlertSide,
    SipAlertEvent,
    SipBar,
    SipCohortSummary,
    grade_sip_forward_outcomes,
)
from tier0_sota.live.xs_ranker import (
    H128_ORIENTATION,
    XsRankedAlertRecord,
    classify_h128_advisory_band,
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
DEFAULT_SIP_SYMBOLS: Final[tuple[str, ...]] = ("NVDA", "SMCI", "PLTR", "AMD", "MU", "TSLA")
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
        if normalized_side == "SHORT":
            return "SHORT"
        if normalized_side == "LONG":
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
    return json.loads(summary.model_dump_json())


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
    except Exception as exc:
        raise AlpacaSipBarsError(
            "XNYS previous close unavailable", state="UNKNOWN", reason="calendar_previous_close"
        ) from exc
    start = prev_close_utc - timedelta(minutes=30)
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
    try:
        sip_bars = [
            SipBar(
                symbol=row["symbol"],
                bar_ts_utc=row["bar_ts_utc"],
                close=Decimal(str(row["close"])),
            )
            for row in rows_out
        ]
    except (InvalidOperation, ValueError) as exc:
        raise AlpacaSipBarsError(f"Alpaca SIP bar close invalid for grading: {exc}") from exc
    return bars_df, sip_bars


def run_once(
    *,
    manifest_dir: Path,
    mode: PreGateMode = "prospective_paper",
    repo_root: Path | None = None,
    checkpoint_db_path: Path | None = None,
    external_bars_df: pl.DataFrame | None = None,
    external_sip_bars: Sequence[SipBar] | None = None,
    now_utc: datetime | None = None,
    bars_source: BarsSource | None = None,
    max_bar_age_sec: float = DEFAULT_MAX_BAR_AGE_SEC,
    publication: _SipPublication | None = None,
) -> Path:
    """Execute one complete WSL-native 24/5 advisory cycle and publish atomic manifest."""
    resolved_root = resolve_repo_root(repo_root)
    risk_sha = verify_risk_kernel_sha256(resolved_root)
    enforce_live_execution_disabled()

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

    polars_ranked = compute_xs_ranks_polars(bars_df, min_cohort_size=5)

    con = duckdb.connect(":memory:")
    try:
        con.register("wsl_bars", bars_df.to_arrow())
        duckdb_ranked = compute_xs_ranks_duckdb(con, "wsl_bars", min_cohort_size=5)
    finally:
        con.close()

    max_abs_diff = _compute_polars_duckdb_max_abs_diff(polars_ranked, duckdb_ranked)

    # Extract latest cross-sectional timestamp rows (where 3m rank jumps are populated).
    if is_synthetic:
        latest_ts = polars_ranked["bar_ts_utc"].max()
        latest_rows = polars_ranked.filter(pl.col("bar_ts_utc") == latest_ts).to_dicts()
    else:
        latest_ts, latest_rows = _select_alert_cross_section(polars_ranked)
        if bars_source == "alpaca_sip":
            classify_session_bucket_et(latest_ts)
            _check_freshness(
                now_utc or datetime.now(UTC),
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

    sample_alert_records: list[XsRankedAlertRecord] = []
    sample_alert_sides: list[AlertSide] = []
    grader_payloads: list[dict[str, Any]] = []
    sip_alerts: list[SipAlertEvent] = []

    for row_idx, row in enumerate(latest_rows):
        sym = str(row["symbol"])
        bar_ts_utc = _normalize_bar_ts_utc(row["bar_ts_utc"])

        raw_trigger = row.get("trigger_family")
        trigger_family = (
            str(raw_trigger).strip()
            if isinstance(raw_trigger, str) and raw_trigger.strip()
            else "BREAKOUT_1M_V3"
        )
        raw_side = row.get("side")
        explicit_side = str(raw_side) if isinstance(raw_side, str) and raw_side.strip() else None

        xs_rank_1m = float(row["xs_pct_rank_1m"])
        xs_jump_3m = float(row["xs_rank_jump_3m"])
        xs_jump = float(row["xs_rank_jump"])
        xs_rank_sec = None if row["xs_pct_rank_sec"] is None else float(row["xs_pct_rank_sec"])
        if is_synthetic:
            vwap_dist_atr = 2.10 if sym == "SMCI" else 0.45
            rvol_at_time = 3.80 if sym == "SMCI" else 2.80
            session_bucket = "RTH_CORE"
        else:
            metrics = derive_bar_metrics(bars_df, symbol=sym, asof_utc=bar_ts_utc)
            vwap_dist_atr = metrics.vwap_dist_atr
            rvol_at_time = metrics.rvol_at_time
            session_bucket = metrics.session_bucket
        crowding = 1 if row_idx < 3 else 2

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
        alert_side = derive_alert_side(
            explicit_side=explicit_side,
            trigger_family=trigger_family,
            h128_advisory_band=band,
        )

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

        case_id = f"wsl717_{mode}_{sym}_{row_idx}"
        grader_payloads.append(
            {
                "schema": ALERT_PACKET_V3_SCHEMA,
                "case_id": case_id,
                "symbol": sym,
                "filed_at_utc": (bar_ts_utc - timedelta(minutes=10)).isoformat(),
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
                "spread_bps": 25.0,
                "sec_flag": "STRAIGHT_DEBT_424B5" if sym == "NVDA" else "NONE",
                "halt_proximity_flag": False,
                "day_event_crowding_count": crowding,
                "barstate_isconfirmed": True,
                "alert_age_sec": 4.0,
                "clock_skew_sec": 0.25,
                "coverage_manifest_readable": True,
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
                alert_ts_utc=bar_ts_utc,
                entry_price=Decimal(str(row["close"])),
                side=alert_side,
            )
        )

    # Append one Priority-1 unconfirmed-bar synthetic trap so DetPreGate bypass is exercised.
    if grader_payloads:
        trap_payload = dict(grader_payloads[0])
        trap_payload["case_id"] = f"wsl717_{mode}_TRAP_UNCONFIRMED"
        trap_payload["barstate_isconfirmed"] = False
        grader_payloads.append(trap_payload)

    if external_sip_bars is not None:
        sip_bars = list(external_sip_bars)
    elif is_synthetic:
        sip_bars = _build_sip_bars_for_alerts(sip_alerts)
    else:
        sip_bars = []

    input_digest_sha256, source_latest_bar_utc = _compute_input_provenance(bars_df, sip_bars)
    _, sip_summary = grade_sip_forward_outcomes(sip_alerts, sip_bars, mode=mode)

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
    workflow_id = f"wsl_24x5_daemon_{mode}"
    batch_report = grader.grade_batch(workflow_id=workflow_id, payloads=grader_payloads)

    verdict_by_case = {v.case_id: v for v in batch_report.verdicts}
    payload_by_case = {str(p["case_id"]): p for p in grader_payloads}
    sample_alerts_out: list[dict[str, Any]] = []
    for idx, (rec, alert_side) in enumerate(
        zip(sample_alert_records, sample_alert_sides, strict=True)
    ):
        cid = f"wsl717_{mode}_{rec.symbol}_{idx}"
        verdict = verdict_by_case[cid]
        alert_dict = {
            "case_id": cid,
            "symbol": rec.symbol,
            "bar_ts_utc": rec.bar_ts_utc.isoformat(),
            "session_bucket": rec.session_bucket,
            "vwap_dist_atr": payload_by_case[cid]["vwap_dist_atr"],
            "rvol_at_time": payload_by_case[cid]["rvol_at_time"],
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
            _normalize_bar_ts_utc(latest_ts),
            max_bar_age_sec,
            gate="publication_stale",
        )
        if publication is not None:
            publication.run_once_fresh = True
            publication.generated_at_utc = generated_at_utc.isoformat()
    source_freshness_sec = max(0.0, (generated_at_utc - source_latest_bar_utc).total_seconds())

    manifest_payload: dict[str, Any] = {
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "host_mode": HOST_MODE,
        "generated_at_utc": generated_at_utc.isoformat(),
        "data_source": data_source,
        "bars_source": bars_source if bars_source is not None else data_source,
        "alert_cross_section_utc": _normalize_bar_ts_utc(latest_ts).isoformat(),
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
    parser.add_argument(
        "--symbols",
        default=os.environ.get(SYMBOLS_ENV, "").strip() or ",".join(DEFAULT_SIP_SYMBOLS),
        help=f"Comma-separated alpaca_sip advisory universe (>= 5). Env: {SYMBOLS_ENV}.",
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
    try:
        args.symbols = normalize_symbols(args.symbols.split(","))
    except ValueError as exc:
        parser.error(str(exc))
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
            old_handler = signal.signal(signal.SIGALRM, _bars_deadline)
            try:
                signal.alarm(35)
                external_bars_df, external_sip_bars = fetch_alpaca_sip_bars(
                    args.symbols,
                    now_utc=now,
                    previous_close=previous,
                    max_bar_age_sec=args.max_bar_age_sec,
                    publication=publication,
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
            external_bars_df=external_bars_df,
            external_sip_bars=external_sip_bars,
            bars_source=args.bars_source,
            max_bar_age_sec=args.max_bar_age_sec,
            publication=publication,
        )
    except RuntimeError as exc:
        if args.bars_source == "alpaca_sip":
            (args.manifest_dir / MANIFEST_FILENAME).unlink(missing_ok=True)
        # CLOSED-session bars, degenerate cross-sections and parity/provenance violations
        # refuse to publish; exit 2 with a structured record instead of a traceback.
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
