"""Wave 32 Real-SIP Alert-Time NBBO + 1m Forward Bar Capture & Collared-Stop Execution Engine.

Implements all 5 P0 remediations from the Wave 31 3-Lab Adversarial Stress-Test using strictly
already-pinned OSI upstreams (``alpaca-py``, ``duckdb``, ``polars``, ``pydantic``, stdlib):

- **Immutable Safety Locks:** ``paper_only=True``, ``live_execution_enabled=False``,
  ``order_eligible=False``, ``semi_auto_confirmed=False``, ``mac_broker_ports=0``, fail-closed
  SHA-256 verification of live imported ``src/tier0_sota/risk.py``, and unconditional rejection
  of sealed holdout ``2026-10-02..2026-10-15`` (both UTC and ``America/New_York`` ET, enforced
  in Python AND DuckDB SQL ``CHECK`` constraints). Zero ``assert``-only invariants (identical
  behavior under ``python -O``).
- **P0-1 (Upstream Alert-Time SIP NBBO + 1m Forward Bar Capture):**
  - 4 DuckDB tables (``alert_events_canonical``, ``alert_entry_sip_quotes``,
    ``alert_forward_sip_bars``, ``alert_sip_outcomes``) with terminal-state immutability,
    persisted ``ffill_no_trade``, SQL holdout ``CHECK`` guards, and atomic Polars Parquet
    mirrors (``write_parquet(tmp)`` + ``os.replace``).
  - ``AlpacaSipCaptureAdapter`` using ``Sort.DESC, limit=1`` for alert-time entry AND exit SIP
    NBBO (``quote_age_sec <= 60`` freshness & two-sided book gates), closed-bar attested ``1m``
    forward SIP capture + Polars ``+5m/+15m/+30m/+60m`` windowing, explicit ``PENDING_MATURITY``
    state with capture watermark / grace protection (never coerced to missing/0), per-event
    parent ``alert_id`` ``side`` binding (fail-closed on dangling/duplicate/ambiguous parents),
    and strict sliding-window ``<= 10 rpm`` token-bucket rate pacing.
- **P0-2 (Collared ``STOP_LIMIT`` Non-Fill & Integer-Qty Execution):**
  - Explicit ``UNFILLED_COLLAR_EXPOSURE`` modeling when an adverse gap breaches ``35bp``
    (Track 1 Tech/Mid-Large) or ``50bp`` (Track 2 Small-Cap / Overnight) ``STOP_LIMIT`` collar
    (delegating Rule-612 stop caps, collared limit quantization, and cost-aware progressive
    trailing ratchets to immutable ``risk.py`` and ``engine.py``), plus strict integer share
    floors (``qty=1`` cannot split 50%/50% — fail-closed or explicit single-tranche accounting).
- **P0-3 (Ban Synthetic-Duplicate Receipts from Promotion):**
  - Fail-closed promotion gate rejecting duplicate ``(symbol, alert_ts_utc, event_id)``,
    duplicate ``event_id``, duplicate ``(symbol, alert_ts_utc)``, cross-receipt twin digests,
    re-stamped date-invariant content fingerprints, overlapping cohort event IDs, unverified
    prior-receipt ledgers, or synthetic/replayed provenance markers, emitting canonical SHA-256
    dataset + content-fingerprint digests.
- **P0-4 (Per-Track Statistical & Quarantine Floors + ``ALPACA_PA1``/``ALPACA_PA3`` Hard Block):**
  - Independent per-track readiness per explicit ``horizon`` deduplicated by ``event_id``,
    requiring ``mature_n >= 30``, ``coverage >= 60%``, and conservative 95% Wilson CI bounds
    (``ROUND_FLOOR`` lower / ``ROUND_CEILING`` upper), excluding ``ffill_no_trade`` and
    ``REJECTED_EXECUTION_GATE`` rows from tradable ``mature_n``.
  - Per-``(track, symbol)`` quarantine requiring ``mature_n >= 3`` over an explicit lookback
    window anchored to the latest contributing event's ``fired_at_utc`` + explicit TTL expiry
    and evidence digest (never self-renewing forever).
  - Fail-closed ``ALPACA_PA1`` / ``ALPACA_PA3`` enforcement validating exact allowed paper lane
    FIRST (never ``record_only``, never admitting live or unrecognized lanes).
- **P0-5 (Real NBBO Spread / Borrow / HTB / SSR Costs):**
  - Zero hardcoded ``5bp`` / ``1.5%`` fallbacks; deducts real observed entry & exit NBBO spread
    ``(ask - bid) / mid``, scales annualized ``htb_borrow_bps`` by full holding window, requires
    ``easy_to_borrow=True`` on Alpaca shorts, checks both consecutive prior-session AND same-day
    intraday RTH Rule-201 SSR triggers, and fails closed unconditionally on ``shortable=False``
    or ``ssr_active=True`` for ``SHORT`` signals.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import logging
import math
import numbers
import os
import re
import tempfile
import threading
import time
from collections import defaultdict, deque
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, date, datetime, timedelta
from decimal import ROUND_CEILING, ROUND_FLOOR, Decimal, InvalidOperation, localcontext
from pathlib import Path
from typing import Any, Final, Literal, Self
from zoneinfo import ZoneInfo

import duckdb
import polars as pl
from alpaca.common.enums import Sort
from alpaca.data.enums import Adjustment, DataFeed
from alpaca.data.requests import (
    StockBarsRequest,
    StockLatestQuoteRequest,
    StockQuotesRequest,
    StockTradesRequest,
)
from alpaca.data.timeframe import TimeFrame
from exchange_calendars.errors import CalendarError
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from tier0_sota import engine as _eng
from tier0_sota import risk as _risk
from tier0_sota.discovery import get_xnys_calendar
from tier0_sota.live.alert_pregate import is_sealed_holdout_timestamp
from tier0_sota.live.scanner import attest_closed_historical_1m_bars
from tier0_sota.tv.post_alert_grader import (
    MAX_CPCV_PBO_EXCLUSIVE as GRADER_MAX_CPCV_PBO_EXCLUSIVE,
)
from tier0_sota.tv.post_alert_grader import (
    MIN_COVERAGE_RATIO_PER_TRACK as GRADER_MIN_COVERAGE_RATIO_PER_TRACK,
)
from tier0_sota.tv.post_alert_grader import (
    MIN_MATURE_ALERTS_PER_TRACK as GRADER_MIN_MATURE_ALERTS_PER_TRACK,
)
from tier0_sota.tv.post_alert_grader import (
    MIN_NYSE_SESSIONS_PER_TRACK as GRADER_MIN_NYSE_SESSIONS_PER_TRACK,
)
from tier0_sota.tv.post_alert_grader import (
    compute_monotonic_optuna_objective_bps,
)

_LOGGER = logging.getLogger(__name__)

SCHEMA_VERSION: Final[Literal["tier0.w32-sip-alert-outcome-capture.v1"]] = (
    "tier0.w32-sip-alert-outcome-capture.v1"
)
EXPECTED_RISK_KERNEL_SHA256: Final[str] = (
    "ad8071dcd4196c4c529c02107114ebfdda6692bc9d7c220031f1b19ea3e4d847"
)

PAPER_ONLY: Final[Literal[True]] = True
LIVE_EXECUTION_ENABLED: Final[Literal[False]] = False
ORDER_ELIGIBLE: Final[Literal[False]] = False
SEMI_AUTO_CONFIRMED: Final[Literal[False]] = False
MAC_BROKER_PORTS: Final[Literal[0]] = 0

TRACK_1_TECHNICAL_SECTOR_MID_LARGE: Final[Literal["TRACK_1_TECHNICAL_SECTOR_MID_LARGE"]] = (
    "TRACK_1_TECHNICAL_SECTOR_MID_LARGE"
)
TRACK_2_SMALL_CAP_EARLY_EXTREME: Final[Literal["TRACK_2_SMALL_CAP_EARLY_EXTREME"]] = (
    "TRACK_2_SMALL_CAP_EARLY_EXTREME"
)

TrackName = Literal[
    "TRACK_1_TECHNICAL_SECTOR_MID_LARGE",
    "TRACK_2_SMALL_CAP_EARLY_EXTREME",
]
TrackId = Literal[1, 2]
AlertSide = Literal["LONG", "SHORT"]
CanonicalSide = Literal["LONG", "SHORT", "UNKNOWN_SIDE"]
SipSessionName = Literal["RTH", "PRE_MARKET", "AFTER_HOURS", "OVERNIGHT"]
HorizonName = Literal["1m", "5m", "15m", "30m", "60m", "EOD"]
MaturityState = Literal[
    "PENDING_MATURITY",
    "MATURE_GRADED",
    "MISSING_DATA_SHORTFALL",
    "CAUSAL_LOOKAHEAD_REJECTED",
]
QuoteBookState = Literal[
    "TWO_SIDED_VALID",
    "CLOCK_SKEW_CLAMPED",
    "LOCKED",
    "CROSSED",
    "ONE_SIDED",
    "STALE",
    "MISSING",
    "CAUSAL_LOOKAHEAD_REJECTED",
    "SESSION_CLOSED",
]
ExecutionState = Literal[
    "WORKING",
    "FILLED_STOP_MARKET",
    "FILLED_STOP_LIMIT",
    "UNFILLED_COLLAR_EXPOSURE",
    "HELD_TO_HORIZON",
    "REJECTED_EXECUTION_GATE",
]
SingleSharePolicy = Literal["FAIL_CLOSED", "SINGLE_TRANCHE"]

ALL_TRACKS: Final[tuple[TrackName, ...]] = (
    TRACK_1_TECHNICAL_SECTOR_MID_LARGE,
    TRACK_2_SMALL_CAP_EARLY_EXTREME,
)
TRACK_ID_TO_NAME: Final[dict[TrackId, TrackName]] = {
    1: TRACK_1_TECHNICAL_SECTOR_MID_LARGE,
    2: TRACK_2_SMALL_CAP_EARLY_EXTREME,
}
TRACK_NAME_TO_ID: Final[dict[TrackName, TrackId]] = {
    TRACK_1_TECHNICAL_SECTOR_MID_LARGE: 1,
    TRACK_2_SMALL_CAP_EARLY_EXTREME: 2,
}
ALL_MATURITY_STATES: Final[frozenset[str]] = frozenset(
    {
        "PENDING_MATURITY",
        "MATURE_GRADED",
        "MISSING_DATA_SHORTFALL",
        "CAUSAL_LOOKAHEAD_REJECTED",
    }
)
HORIZON_MINUTES_MAP: Final[dict[str, int]] = {
    "1m": 1,
    "5m": 5,
    "15m": 15,
    "30m": 30,
    "60m": 60,
}

# P0-1 constants
ALLOWED_SIP_FEEDS: Final[frozenset[str]] = frozenset({"sip", "boats"})
DEFAULT_MAX_QUOTE_AGE_SEC: Final[Decimal] = Decimal("60")
HARD_MAX_QUOTE_AGE_SEC: Final[Decimal] = Decimal("60")
DEFAULT_LIVE_CLOCK_SKEW_SEC: Final[Decimal] = Decimal("2")
HARD_MAX_TOKEN_BUCKET_RPM: Final[Decimal] = Decimal("10")
DEFAULT_BAR_CHUNK_SIZE: Final[int] = 50
DAILY_NATR_PERIOD: Final[int] = 14
DEFAULT_SHORTFALL_GRACE_SEC: Final[int] = 120
MIN_EXT_OBSERVED_BAR_RATIO: Final[Decimal] = Decimal("0.50")

# P0-2 constants
TRACK_1_STOP_LIMIT_COLLAR_BPS: Final[Decimal] = Decimal("35")
TRACK_2_STOP_LIMIT_COLLAR_BPS: Final[Decimal] = Decimal("50")

# P0-3 constants
ALLOWED_PROMOTION_DATA_ORIGINS: Final[frozenset[str]] = frozenset(
    {"LIVE_SIP_PROSPECTIVE", "PREWALL_SIP_PIT"}
)
NEAR_DUPLICATE_WINDOW_SEC: Final[Decimal] = Decimal("5")
BANNED_PROVENANCE_TOKENS: Final[frozenset[str]] = frozenset(
    {
        "SYNTHETIC",
        "SYNTHETIC_FIXTURE",
        "REPLAY",
        "REPLAYED",
        "MOCK",
        "FAKE",
        "FIXTURE",
        "DUPLICATE_RECEIPT",
        "SMOKE_ONLY",
        "BACKFILL_FABRICATED",
    }
)

# P0-4 constants (aligned strictly with canonical post_alert_grader.py #468)
MIN_PER_TRACK_MATURE_N: Final[int] = GRADER_MIN_MATURE_ALERTS_PER_TRACK
MIN_PER_TRACK_NYSE_SESSIONS: Final[int] = GRADER_MIN_NYSE_SESSIONS_PER_TRACK
MIN_PER_TRACK_COVERAGE: Final[Decimal] = Decimal(str(GRADER_MIN_COVERAGE_RATIO_PER_TRACK))
MAX_CPCV_PBO_EXCLUSIVE: Final[float] = GRADER_MAX_CPCV_PBO_EXCLUSIVE
CalendarLookupStatus = Literal[
    "OK",
    "DEGRADED_CALENDAR_UNAVAILABLE",
    "DEGRADED_OUT_OF_RANGE",
]
WILSON_Z_95: Final[Decimal] = Decimal("1.959963984540054")
CHASE_TIGHTEN_THRESHOLD: Final[Decimal] = Decimal("0.40")
FALSE_ALARM_WIDEN_THRESHOLD: Final[Decimal] = Decimal("0.50")
FALSE_ALARM_CHASE_UPPER_CEILING: Final[Decimal] = Decimal("0.25")
MIN_SYMBOL_QUARANTINE_N: Final[int] = 3
DEFAULT_QUARANTINE_TTL_HOURS: Final[int] = 120
MAX_QUARANTINE_TTL_HOURS: Final[int] = 720
TRACK_CONFIRM_BOUNDS_SEC: Final[dict[TrackId, tuple[int, int]]] = {
    1: (45, 110),
    2: (35, 95),
}
ENFORCED_PAPER_LANES: Final[frozenset[str]] = frozenset({"ALPACA_PA1", "ALPACA_PA3"})

# P0-5 constants
SECONDS_PER_CALENDAR_YEAR: Final[Decimal] = Decimal("31536000")  # 365 * 86400
MAX_FRACTIONAL_NATR: Final[Decimal] = Decimal("1.0")

# Internal math constants
_ZERO: Final[Decimal] = Decimal("0")
_ONE: Final[Decimal] = Decimal("1")
_TWO: Final[Decimal] = Decimal("2")
_FOUR: Final[Decimal] = Decimal("4")
_BPS_MULT: Final[Decimal] = Decimal("10000")
_QUANT_4: Final[Decimal] = Decimal("0.0001")
_QUANT_6: Final[Decimal] = Decimal("0.000001")
_MAX_ABS_DECIMAL: Final[Decimal] = Decimal("1e11")
_EPOCH_UTC: Final[datetime] = datetime(1970, 1, 1, tzinfo=UTC)
_NY_TZ: Final[ZoneInfo] = ZoneInfo("America/New_York")
_SAFE_PARTITION_RE: Final[re.Pattern[str]] = re.compile(r"^[A-Za-z0-9._-]+$")
_HEX64_RE: Final[re.Pattern[str]] = re.compile(r"^[0-9a-f]{64}$")
_WORD_TOKEN_RE: Final[re.Pattern[str]] = re.compile(r"[a-z0-9]+")

_LONG_CONDITION_TOKENS: Final[frozenset[str]] = frozenset(
    {"up", "above", "long", "bull", "bullish", "buy", "breakout"}
)
_SHORT_CONDITION_TOKENS: Final[frozenset[str]] = frozenset(
    {"down", "below", "short", "bear", "bearish", "sell", "breakdown"}
)


def _holdout_check_sql(col: str) -> str:
    return (
        f"NOT ("
        f"CAST({col} AT TIME ZONE 'UTC' AS DATE) "
        f"BETWEEN DATE '2026-10-02' AND DATE '2026-10-15' "
        f"OR CAST({col} AT TIME ZONE 'America/New_York' AS DATE) "
        f"BETWEEN DATE '2026-10-02' AND DATE '2026-10-15'"
        f")"
    )


_DUCKDB_DDL: Final[tuple[str, ...]] = (
    f"""
    CREATE TABLE IF NOT EXISTS alert_events_canonical (
        event_id VARCHAR(64) PRIMARY KEY,
        source VARCHAR NOT NULL,
        symbol VARCHAR NOT NULL,
        side VARCHAR NOT NULL CHECK (side IN ('LONG', 'SHORT', 'UNKNOWN_SIDE')),
        track TINYINT NOT NULL CHECK (track IN (1, 2)),
        fired_at_utc TIMESTAMPTZ NOT NULL CHECK ({_holdout_check_sql("fired_at_utc")}),
        intake_ts_utc TIMESTAMPTZ CHECK (
            intake_ts_utc IS NULL OR ({_holdout_check_sql("intake_ts_utc")})
        ),
        confirm_delay_sec DOUBLE,
        session VARCHAR NOT NULL CHECK (
            session IN ('RTH', 'PRE_MARKET', 'AFTER_HOURS', 'OVERNIGHT')
        ),
        preset_id VARCHAR,
        parent_alert_id VARCHAR,
        condition_type VARCHAR,
        data_origin VARCHAR NOT NULL,
        quarantine_reason VARCHAR,
        ingested_at TIMESTAMPTZ DEFAULT now()
    )
    """,
    f"""
    CREATE TABLE IF NOT EXISTS alert_entry_sip_quotes (
        event_id VARCHAR(64) PRIMARY KEY REFERENCES alert_events_canonical(event_id),
        feed VARCHAR NOT NULL,
        bid DECIMAL(18, 6),
        ask DECIMAL(18, 6),
        mid DECIMAL(18, 6),
        last DECIMAL(18, 6),
        spread_bps DECIMAL(12, 4),
        quote_age_sec DECIMAL(12, 4),
        quote_book_state VARCHAR NOT NULL,
        quote_ts_utc TIMESTAMPTZ CHECK (
            quote_ts_utc IS NULL OR ({_holdout_check_sql("quote_ts_utc")})
        ),
        natr_pct DECIMAL(10, 6),
        ssr_active BOOLEAN,
        shortable BOOLEAN,
        easy_to_borrow BOOLEAN,
        htb_borrow_bps DECIMAL(12, 4)
    )
    """,
    f"""
    CREATE TABLE IF NOT EXISTS alert_forward_sip_bars (
        symbol VARCHAR NOT NULL,
        bar_open_ts_utc TIMESTAMPTZ NOT NULL CHECK ({_holdout_check_sql("bar_open_ts_utc")}),
        bar_interval_sec INTEGER NOT NULL CHECK (bar_interval_sec = 60),
        open DECIMAL(18, 6) NOT NULL,
        high DECIMAL(18, 6) NOT NULL,
        low DECIMAL(18, 6) NOT NULL,
        close DECIMAL(18, 6) NOT NULL,
        volume BIGINT NOT NULL,
        vwap DECIMAL(18, 6),
        exit_bid DECIMAL(18, 6),
        exit_ask DECIMAL(18, 6),
        exit_spread_bps DECIMAL(12, 4),
        feed VARCHAR NOT NULL,
        attested BOOLEAN NOT NULL,
        PRIMARY KEY (symbol, bar_open_ts_utc)
    )
    """,
    f"""
    CREATE TABLE IF NOT EXISTS alert_sip_outcomes (
        event_id VARCHAR(64) NOT NULL REFERENCES alert_events_canonical(event_id),
        horizon VARCHAR NOT NULL CHECK (horizon IN ('1m', '5m', '15m', '30m', '60m', 'EOD')),
        maturity_state VARCHAR NOT NULL CHECK (
            maturity_state IN (
                'PENDING_MATURITY',
                'MATURE_GRADED',
                'MISSING_DATA_SHORTFALL',
                'CAUSAL_LOOKAHEAD_REJECTED'
            )
        ),
        bars_evaluated INTEGER NOT NULL DEFAULT 0,
        expected_bars INTEGER NOT NULL DEFAULT 0,
        fwd_return_bps DECIMAL(12, 4),
        mfe_bps DECIMAL(12, 4),
        mae_bps DECIMAL(12, 4),
        eff_spread_bps DECIMAL(12, 4),
        borrow_cost_bps DECIMAL(12, 4),
        net_return_bps DECIMAL(12, 4),
        execution_state VARCHAR,
        unfilled_collar_exposure BOOLEAN NOT NULL DEFAULT FALSE,
        ffill_no_trade BOOLEAN NOT NULL DEFAULT FALSE,
        classification VARCHAR,
        graded_at TIMESTAMPTZ NOT NULL CHECK ({_holdout_check_sql("graded_at")}),
        PRIMARY KEY (event_id, horizon)
    )
    """,
)


# ---------------------------------------------------------------------------
# Fail-Closed Exceptions
# ---------------------------------------------------------------------------


class RiskKernelImmutabilityError(RuntimeError):
    """Raised fail-closed when immutable ``src/tier0_sota/risk.py`` SHA-256 diverges."""


class SealedHoldoutViolationError(ValueError):
    """Raised fail-closed when any timestamp falls inside sealed holdout 2026-10-02..2026-10-15."""


class IntegerShareAllocationError(ValueError):
    """Raised fail-closed when integer share tranche allocation would require fractional shares."""


class PromotionGateRejectedError(ValueError):
    """Raised fail-closed when a dataset fails P0-3 duplicate or synthetic provenance checks."""


class ShortEligibilityError(ValueError):
    """Raised fail-closed when a SHORT signal violates shortable/SSR/ETB/borrow/session rules."""


class MissingExitQuoteError(ValueError):
    """Raised fail-closed when observed exit NBBO is unavailable (zero 5bp fallback)."""


# ---------------------------------------------------------------------------
# Shared Safety, Time, and Decimal Utilities
# ---------------------------------------------------------------------------


def verify_risk_kernel_sha256(risk_path: Path | None = None) -> str:
    """Verify immutable ``src/tier0_sota/risk.py`` SHA-256 digest fail-closed."""
    target = risk_path if risk_path is not None else Path(_risk.__file__).resolve()
    if not target.is_file():
        raise RiskKernelImmutabilityError(f"Risk kernel file not found at {target}")
    digest = hashlib.sha256(target.read_bytes()).hexdigest()
    if not hmac.compare_digest(digest, EXPECTED_RISK_KERNEL_SHA256):
        raise RiskKernelImmutabilityError(
            f"Risk kernel SHA-256 mismatch: expected {EXPECTED_RISK_KERNEL_SHA256}, got {digest}"
        )
    return digest


def _ensure_utc(ts: datetime, *, field_name: str) -> datetime:
    if not isinstance(ts, datetime) or ts.tzinfo is None or ts.utcoffset() is None:
        raise ValueError(f"{field_name} must be a timezone-aware datetime, got {ts!r}")
    return ts.astimezone(UTC)


def _utc_to_epoch_ns(ts_utc: datetime) -> int:
    delta = ts_utc.astimezone(UTC) - _EPOCH_UTC
    return (delta.days * 86_400 + delta.seconds) * 1_000_000_000 + delta.microseconds * 1_000


def compute_et_rth_close_utc(alert_ts_utc: datetime) -> datetime:
    """Return the ``16:00:00 America/New_York`` RTH close UTC instant for ``alert_ts_utc``."""
    utc_dt = _ensure_utc(alert_ts_utc, field_name="alert_ts_utc")
    et_dt = utc_dt.astimezone(_NY_TZ)
    rth_close_et = datetime(et_dt.year, et_dt.month, et_dt.day, 16, 0, 0, tzinfo=_NY_TZ)
    return rth_close_et.astimezone(UTC)


def assert_not_sealed_holdout(ts_utc: datetime, *, context: str) -> datetime:
    """Fail-closed guard rejecting Oct 2-15, 2026 sealed holdout (UTC and ET)."""
    utc_dt = _ensure_utc(ts_utc, field_name=context)
    if is_sealed_holdout_timestamp(utc_dt):
        raise SealedHoldoutViolationError(
            f"SEALED_HOLDOUT_VIOLATION: {context} timestamp {utc_dt.isoformat()} falls inside "
            "sealed holdout 2026-10-02..2026-10-15"
        )
    return utc_dt


def _clean_symbol(raw: Any) -> str:
    if not isinstance(raw, str):
        raise ValueError(f"symbol must be str, got {type(raw).__name__}")
    cleaned = raw.strip().upper()
    if ":" in cleaned:
        cleaned = cleaned.rsplit(":", 1)[-1].strip()
    if not cleaned:
        raise ValueError(f"symbol must be non-empty, got {raw!r}")
    return cleaned


def _sanitize_partition_value(raw: Any, *, field_name: str) -> str:
    cleaned = str(raw).strip()
    if not cleaned or not _SAFE_PARTITION_RE.fullmatch(cleaned) or ".." in cleaned:
        raise ValueError(f"Unsafe Parquet partition value for {field_name}: {raw!r}")
    return cleaned


def _parse_decimal(
    value: Any,
    *,
    field_name: str,
    strictly_positive: bool = False,
    non_negative: bool = False,
) -> Decimal:
    if isinstance(value, bool) or value is None:
        raise ValueError(f"{field_name} must be a finite Decimal, got {value!r}")
    try:
        dec = value if isinstance(value, Decimal) else Decimal(str(value).strip())
    except (InvalidOperation, ValueError) as exc:
        raise ValueError(f"{field_name} is not a valid Decimal: {value!r}") from exc
    if not dec.is_finite():
        raise ValueError(f"{field_name} must be finite, got {value!r}")
    if dec.copy_abs() > _MAX_ABS_DECIMAL:
        raise ValueError(f"{field_name} magnitude exceeds {_MAX_ABS_DECIMAL}: {value!r}")
    if strictly_positive and dec <= _ZERO:
        raise ValueError(f"{field_name} must be strictly positive, got {value!r}")
    if non_negative and dec < _ZERO:
        raise ValueError(f"{field_name} must be non-negative, got {value!r}")
    return dec


def _parse_optional_decimal(
    value: Any,
    *,
    field_name: str,
    strictly_positive: bool = False,
    non_negative: bool = False,
) -> Decimal | None:
    if value is None:
        return None
    return _parse_decimal(
        value,
        field_name=field_name,
        strictly_positive=strictly_positive,
        non_negative=non_negative,
    )


def _q4(value: Decimal) -> Decimal:
    with localcontext() as ctx:
        ctx.prec = max(ctx.prec, 50)
        return value.quantize(_QUANT_4)


def _q6(value: Decimal) -> Decimal:
    with localcontext() as ctx:
        ctx.prec = max(ctx.prec, 50)
        return value.quantize(_QUANT_6)


def _canon_px(value: Decimal | None) -> str | None:
    """Canonical fixed-scale 6-dp decimal string (scale-invariant across DuckDB/Parquet/float)."""
    return None if value is None else format(_q6(value), "f")


def _canon_bps(value: Decimal | None) -> str | None:
    """Canonical fixed-scale 4-dp decimal string (scale-invariant across DuckDB/Parquet/float)."""
    return None if value is None else format(_q4(value), "f")


def _signed_return_bps(entry: Decimal, exit_px: Decimal, side: AlertSide) -> Decimal:
    with localcontext() as ctx:
        ctx.prec = max(ctx.prec, 50)
        raw = ((exit_px - entry) / entry) * _BPS_MULT
        return raw if side == "LONG" else -raw


def _decimal_elapsed_seconds(start_utc: datetime, end_utc: datetime) -> Decimal:
    delta = end_utc - start_utc
    total_us = (delta.days * 86_400 + delta.seconds) * 1_000_000 + delta.microseconds
    return Decimal(total_us) / Decimal(1_000_000)


def ceil_minute_utc(ts_utc: datetime) -> datetime:
    """Return the first whole-minute UTC timestamp ``>= ts_utc`` (no straddling bars)."""
    utc_dt = _ensure_utc(ts_utc, field_name="ts_utc")
    floored = utc_dt.replace(second=0, microsecond=0)
    if utc_dt == floored:
        return floored
    return floored + timedelta(minutes=1)


def _validate_natr_fractional(natr_pct: Any) -> Decimal:
    if natr_pct is None:
        raise ValueError("natr_pct is required (zero hardcoded 1.5% fallback permitted)")
    dec = _parse_decimal(natr_pct, field_name="natr_pct", strictly_positive=True)
    if dec > MAX_FRACTIONAL_NATR:
        raise ValueError(
            f"natr_pct must be a fractional ratio in (0, 1.0] (e.g. 0.015 for 1.5%), got {dec!r}"
        )
    return dec


def _normalize_session_name(raw: str | None) -> SipSessionName:
    if raw is None or not isinstance(raw, str) or not raw.strip():
        raise ValueError(f"session is required, got {raw!r}")
    label = raw.strip().upper()
    if label == "PRE_MARKET":
        return "PRE_MARKET"
    if label in {"AFTER_HOURS", "POST_MARKET"}:
        return "AFTER_HOURS"
    if label in {"OVERNIGHT", "OVERNIGHT_BOATS"}:
        return "OVERNIGHT"
    if label == "RTH":
        return "RTH"
    raise ValueError(f"Unsupported session {raw!r}; expected RTH/PRE_MARKET/AFTER_HOURS/OVERNIGHT")


def _extract_attr_or_key(obj: Any, key: str) -> Any:
    if isinstance(obj, Mapping):
        return obj.get(key)
    return getattr(obj, key, None)


def _coerce_strict_bool(value: Any, *, field_name: str) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        low = value.strip().lower()
        if low == "true":
            return True
        if low == "false":
            return False
    if isinstance(value, int) and value in (0, 1):
        return bool(value)
    raise ValueError(f"{field_name} must be boolean, got {value!r}")


def _parse_utc_value(raw: Any, *, field_name: str) -> datetime:
    if isinstance(raw, datetime):
        return _ensure_utc(raw, field_name=field_name)
    if isinstance(raw, str) and raw.strip():
        text = raw.strip()
        if text.endswith(("Z", "z")):
            text = f"{text[:-1]}+00:00"
        try:
            dt = datetime.fromisoformat(text)
        except ValueError as exc:
            raise ValueError(f"{field_name} is not valid ISO-8601: {raw!r}") from exc
        return _ensure_utc(dt, field_name=field_name)
    raise ValueError(f"{field_name} must be tz-aware datetime or ISO-8601 string, got {raw!r}")


def compute_canonical_event_id(
    *,
    source: str,
    symbol: str,
    side: CanonicalSide,
    fired_at_utc: datetime,
    parent_alert_id: str | None = None,
) -> str:
    """Derive deterministic 64-char hex SHA-256 event_id from canonical alert identity."""
    sym = _clean_symbol(symbol)
    dt_iso = assert_not_sealed_holdout(fired_at_utc, context="event_id.fired_at_utc").isoformat()
    payload = json.dumps(
        {
            "source": source.strip(),
            "symbol": sym,
            "side": side,
            "fired_at_utc": dt_iso,
            "parent_alert_id": (parent_alert_id or "").strip(),
        },
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


# ---------------------------------------------------------------------------
# Feed Plan Selection (Reusing engine.py 24/5 Session Clocks)
# ---------------------------------------------------------------------------


def select_session_feed_plan(
    alert_ts_utc: datetime,
) -> tuple[SipSessionName, tuple[DataFeed, ...]]:
    """Select canonical Alpaca data feed plan reusing ``engine.py`` 24/5 session clocks."""
    utc_dt = assert_not_sealed_holdout(alert_ts_utc, context="feed_plan.alert_ts_utc")
    ts_ns = _utc_to_epoch_ns(utc_dt)
    session = _eng.classify_us_equity_session_et(ts_ns)
    if session == "CLOSED":
        raise ValueError(f"Session is CLOSED at {utc_dt.isoformat()}; SIP capture refused")
    if session != "OVERNIGHT":
        return session, (DataFeed.SIP,)
    dt_et = utc_dt.astimezone(_NY_TZ)
    post_cutover = dt_et.date() >= _eng.SIP_23X5_CUTOVER_DATE
    is_dark_window = _eng.is_sip_dark_boats_overnight_window_et(ts_ns)
    if not post_cutover or is_dark_window:
        return "OVERNIGHT", (DataFeed.BOATS,)
    return "OVERNIGHT", (DataFeed.SIP, DataFeed.BOATS)


# ---------------------------------------------------------------------------
# Pydantic Data Contracts (All paper_only=True, order_eligible=False)
# ---------------------------------------------------------------------------


class NbboQuote(BaseModel):
    """Validated strictly two-sided NBBO quote with exact ``Decimal`` mid & spread bps."""

    model_config = ConfigDict(extra="forbid", frozen=True, revalidate_instances="always")

    bid: Decimal
    ask: Decimal

    @field_validator("bid", "ask", mode="before")
    @classmethod
    def _validate_prices(cls, value: Any) -> Decimal:
        return _parse_decimal(value, field_name="nbbo_price", strictly_positive=True)

    @model_validator(mode="after")
    def _check_two_sided_ordering(self) -> NbboQuote:
        if self.ask <= self.bid:
            raise ValueError(
                f"NBBO quote must be strictly two-sided (ask > bid), "
                f"got bid={self.bid}, ask={self.ask}"
            )
        return self

    @property
    def mid(self) -> Decimal:
        with localcontext() as ctx:
            ctx.prec = max(ctx.prec, 50)
            return (self.bid + self.ask) / _TWO

    @property
    def spread_bps(self) -> Decimal:
        with localcontext() as ctx:
            ctx.prec = max(ctx.prec, 50)
            return ((self.ask - self.bid) / self.mid) * _BPS_MULT


class CanonicalAlertEvent(BaseModel):
    """Canonical row for DuckDB ``alert_events_canonical`` (explicit ``data_origin`` & session)."""

    model_config = ConfigDict(extra="forbid", frozen=True, revalidate_instances="always")

    event_id: str = Field(min_length=1, max_length=64)
    source: str = Field(min_length=1)
    symbol: str = Field(min_length=1)
    side: CanonicalSide
    track: TrackId
    fired_at_utc: datetime
    data_origin: str = Field(min_length=1)
    intake_ts_utc: datetime | None = None
    confirm_delay_sec: float | None = None
    session: SipSessionName | None = None
    preset_id: str | None = None
    parent_alert_id: str | None = None
    condition_type: str | None = None
    quarantine_reason: str | None = None
    paper_only: Literal[True] = PAPER_ONLY
    live_execution_enabled: Literal[False] = LIVE_EXECUTION_ENABLED
    order_eligible: Literal[False] = ORDER_ELIGIBLE
    semi_auto_confirmed: Literal[False] = SEMI_AUTO_CONFIRMED
    mac_broker_ports: Literal[0] = MAC_BROKER_PORTS

    @field_validator("source", mode="before")
    @classmethod
    def _validate_source(cls, value: Any) -> str:
        return _sanitize_partition_value(value, field_name="source")

    @field_validator("symbol", mode="before")
    @classmethod
    def _validate_symbol(cls, value: Any) -> str:
        return _clean_symbol(value)

    @field_validator("fired_at_utc")
    @classmethod
    def _validate_fired_at(cls, value: datetime) -> datetime:
        return assert_not_sealed_holdout(value, context="alert.fired_at_utc")

    @field_validator("intake_ts_utc")
    @classmethod
    def _validate_intake_ts(cls, value: datetime | None) -> datetime | None:
        if value is None:
            return None
        return assert_not_sealed_holdout(value, context="alert.intake_ts_utc")

    @field_validator("confirm_delay_sec")
    @classmethod
    def _validate_delay(cls, value: float | None) -> float | None:
        if value is None:
            return None
        if isinstance(value, bool) or not math.isfinite(value) or value < 0.0:
            raise ValueError(f"confirm_delay_sec must be finite and >= 0, got {value!r}")
        return float(value)

    @model_validator(mode="after")
    def _reconcile_session_with_fired_at(self) -> CanonicalAlertEvent:
        derived_session, _ = select_session_feed_plan(self.fired_at_utc)
        if self.session is None:
            object.__setattr__(self, "session", derived_session)
        elif self.session != derived_session:
            raise ValueError(
                f"session={self.session!r} contradicts fired_at_utc "
                f"({self.fired_at_utc.isoformat()}) session {derived_session!r}"
            )
        return self

    @property
    def resolved_session(self) -> SipSessionName:
        if self.session is None:
            derived, _ = select_session_feed_plan(self.fired_at_utc)
            return derived
        return self.session

    @property
    def alert_ts_utc(self) -> datetime:
        return self.fired_at_utc

    def model_copy(self, *, update: Mapping[str, Any] | None = None, deep: bool = False) -> Self:
        copied = super().model_copy(update=update, deep=deep)
        return self.__class__.model_validate(copied.model_dump())


class EntrySipQuote(BaseModel):
    """Canonical row for DuckDB ``alert_entry_sip_quotes`` with strict per-state invariants."""

    model_config = ConfigDict(extra="forbid", frozen=True, revalidate_instances="always")

    event_id: str = Field(min_length=1, max_length=64)
    feed: str = Field(min_length=1)
    bid: Decimal | None = None
    ask: Decimal | None = None
    mid: Decimal | None = None
    last: Decimal | None = None
    spread_bps: Decimal | None = None
    quote_age_sec: Decimal | None = None
    quote_book_state: QuoteBookState
    quote_ts_utc: datetime | None = None
    natr_pct: Decimal | None = None
    ssr_active: bool | None = None
    shortable: bool | None = None
    easy_to_borrow: bool | None = None
    htb_borrow_bps: Decimal | None = None

    @field_validator("feed", mode="before")
    @classmethod
    def _validate_feed(cls, value: Any) -> str:
        cleaned = _sanitize_partition_value(value, field_name="feed").lower()
        if cleaned not in ALLOWED_SIP_FEEDS:
            raise ValueError(
                f"Unsupported feed {value!r}; only {sorted(ALLOWED_SIP_FEEDS)} permitted"
            )
        return cleaned

    @field_validator("quote_ts_utc")
    @classmethod
    def _validate_quote_ts(cls, value: datetime | None) -> datetime | None:
        if value is None:
            return None
        return assert_not_sealed_holdout(value, context="entry_quote.quote_ts_utc")

    @field_validator("natr_pct")
    @classmethod
    def _validate_natr(cls, value: Decimal | None) -> Decimal | None:
        if value is None:
            return None
        return _validate_natr_fractional(value)

    @field_validator("ssr_active", "shortable", "easy_to_borrow", mode="before")
    @classmethod
    def _validate_strict_optional_bool(cls, value: Any) -> bool | None:
        if value is None:
            return None
        if type(value) is not bool:
            raise ValueError(
                f"Expected strict bool or None, got {type(value).__name__} ({value!r})"
            )
        return value

    @field_validator("htb_borrow_bps")
    @classmethod
    def _validate_borrow(cls, value: Decimal | None) -> Decimal | None:
        return _parse_optional_decimal(value, field_name="htb_borrow_bps", non_negative=True)

    @model_validator(mode="after")
    def _enforce_book_state_invariants(self) -> EntrySipQuote:
        if self.quote_book_state in ("TWO_SIDED_VALID", "CLOCK_SKEW_CLAMPED"):
            if self.bid is None or self.ask is None or self.bid <= _ZERO or self.ask <= self.bid:
                raise ValueError(
                    f"{self.quote_book_state} requires 0 < bid < ask, "
                    f"got bid={self.bid}, ask={self.ask}"
                )
            if self.quote_ts_utc is None or self.quote_age_sec is None:
                raise ValueError(f"{self.quote_book_state} requires quote_ts_utc and quote_age_sec")
            if self.quote_book_state == "TWO_SIDED_VALID" and not (
                _ZERO <= self.quote_age_sec <= HARD_MAX_QUOTE_AGE_SEC
            ):
                raise ValueError(
                    f"TWO_SIDED_VALID requires 0 <= quote_age_sec <= {HARD_MAX_QUOTE_AGE_SEC}, "
                    f"got {self.quote_age_sec}"
                )
            if self.quote_book_state == "CLOCK_SKEW_CLAMPED" and not (
                -DEFAULT_LIVE_CLOCK_SKEW_SEC <= self.quote_age_sec < _ZERO
            ):
                raise ValueError(
                    f"CLOCK_SKEW_CLAMPED requires -{DEFAULT_LIVE_CLOCK_SKEW_SEC} "
                    f"<= quote_age_sec < 0, got {self.quote_age_sec}"
                )
            nbbo = NbboQuote(bid=self.bid, ask=self.ask)
            expected_mid = _q6(nbbo.mid)
            expected_spread = _q4(nbbo.spread_bps)
            if self.mid is None or (self.mid - expected_mid).copy_abs() > Decimal("0.00001"):
                raise ValueError(
                    f"{self.quote_book_state} mid ({self.mid}) disagrees with "
                    f"(bid+ask)/2 ({expected_mid})"
                )
            if self.spread_bps is None or (self.spread_bps - expected_spread).copy_abs() > Decimal(
                "0.01"
            ):
                raise ValueError(
                    f"{self.quote_book_state} spread_bps ({self.spread_bps}) disagrees with "
                    f"observed NBBO spread ({expected_spread})"
                )
        elif self.quote_book_state == "STALE":
            if self.quote_age_sec is not None and self.quote_age_sec <= HARD_MAX_QUOTE_AGE_SEC:
                raise ValueError(
                    f"STALE state requires quote_age_sec > {HARD_MAX_QUOTE_AGE_SEC}, "
                    f"got {self.quote_age_sec}"
                )
        elif (
            self.quote_book_state == "CAUSAL_LOOKAHEAD_REJECTED"
            and self.quote_age_sec is not None
            and self.quote_age_sec >= _ZERO
        ):
            raise ValueError(
                f"CAUSAL_LOOKAHEAD_REJECTED requires negative quote_age_sec, "
                f"got {self.quote_age_sec}"
            )
        return self

    def to_nbbo_quote(self) -> NbboQuote:
        """Return validated ``NbboQuote`` if executable two-sided; else raise fail-closed."""
        if (
            self.quote_book_state not in ("TWO_SIDED_VALID", "CLOCK_SKEW_CLAMPED")
            or self.bid is None
            or self.ask is None
        ):
            raise ValueError(
                f"Entry quote for {self.event_id} is not TWO_SIDED_VALID "
                f"(state={self.quote_book_state})"
            )
        return NbboQuote(bid=self.bid, ask=self.ask)

    def model_copy(self, *, update: Mapping[str, Any] | None = None, deep: bool = False) -> Self:
        copied = super().model_copy(update=update, deep=deep)
        return self.__class__.model_validate(copied.model_dump())


class ForwardSipBar(BaseModel):
    """Canonical row for DuckDB ``alert_forward_sip_bars`` (strictly attested 1m bars)."""

    model_config = ConfigDict(extra="forbid", frozen=True, revalidate_instances="always")

    symbol: str = Field(min_length=1)
    bar_open_ts_utc: datetime
    bar_interval_sec: Literal[60] = 60
    open: Decimal
    high: Decimal
    low: Decimal
    close: Decimal
    volume: int = Field(ge=0)
    vwap: Decimal | None = None
    exit_bid: Decimal | None = None
    exit_ask: Decimal | None = None
    exit_spread_bps: Decimal | None = None
    feed: str = "sip"
    attested: bool = True

    @field_validator("symbol", mode="before")
    @classmethod
    def _validate_symbol(cls, value: Any) -> str:
        return _clean_symbol(value)

    @field_validator("feed", mode="before")
    @classmethod
    def _validate_feed(cls, value: Any) -> str:
        cleaned = _sanitize_partition_value(value, field_name="feed").lower()
        if cleaned not in ALLOWED_SIP_FEEDS:
            raise ValueError(
                f"Unsupported feed {value!r}; only {sorted(ALLOWED_SIP_FEEDS)} permitted"
            )
        return cleaned

    @field_validator("bar_open_ts_utc")
    @classmethod
    def _validate_bar_open(cls, value: datetime) -> datetime:
        utc_dt = assert_not_sealed_holdout(value, context="forward_bar.bar_open_ts_utc")
        if utc_dt.second != 0 or utc_dt.microsecond != 0:
            raise ValueError(
                f"bar_open_ts_utc must be whole-minute aligned (second=0, microsecond=0), "
                f"got {utc_dt.isoformat()}"
            )
        return utc_dt

    @field_validator("open", "high", "low", "close", mode="before")
    @classmethod
    def _validate_ohlc_prices(cls, value: Any) -> Decimal:
        return _parse_decimal(value, field_name="bar_price", strictly_positive=True)

    @field_validator("vwap", "exit_bid", "exit_ask", mode="before")
    @classmethod
    def _validate_opt_pos_prices(cls, value: Any) -> Decimal | None:
        return _parse_optional_decimal(value, field_name="bar_opt_price", strictly_positive=True)

    @field_validator("exit_spread_bps", mode="before")
    @classmethod
    def _validate_opt_spread(cls, value: Any) -> Decimal | None:
        return _parse_optional_decimal(value, field_name="exit_spread_bps", non_negative=True)

    @model_validator(mode="after")
    def _validate_ohlc_and_exit_nbbo(self) -> ForwardSipBar:
        if self.high < max(self.open, self.close):
            raise ValueError(
                f"bar high={self.high} cannot be below max(open={self.open}, close={self.close})"
            )
        if self.low > min(self.open, self.close):
            raise ValueError(
                f"bar low={self.low} cannot be above min(open={self.open}, close={self.close})"
            )
        if (self.exit_bid is None) != (self.exit_ask is None):
            raise ValueError("exit_bid and exit_ask must either both be set or both be None")
        if self.exit_bid is not None and self.exit_ask is not None:
            nbbo = NbboQuote(bid=self.exit_bid, ask=self.exit_ask)
            computed_sp = _q4(nbbo.spread_bps)
            if self.exit_spread_bps is None:
                object.__setattr__(self, "exit_spread_bps", computed_sp)
            elif (self.exit_spread_bps - computed_sp).copy_abs() > Decimal("0.01"):
                raise ValueError(
                    f"exit_spread_bps ({self.exit_spread_bps}) disagrees with observed "
                    f"exit NBBO spread ({computed_sp})"
                )
        elif self.exit_spread_bps is not None:
            raise ValueError("exit_spread_bps cannot be set without exit_bid and exit_ask")
        return self

    @property
    def bar_close_ts_utc(self) -> datetime:
        return self.bar_open_ts_utc + timedelta(seconds=60)

    def to_exit_nbbo_quote(self) -> NbboQuote | None:
        if self.exit_bid is None or self.exit_ask is None:
            return None
        return NbboQuote(bid=self.exit_bid, ask=self.exit_ask)


OutcomeClassification = Literal[
    "TRUE_EARLY_META_TREND",
    "POST_INCENTIVE_CHASE_TRAP",
    "FALSE_ALARM_NOISE",
    "PENDING_OUTCOME",
]
_VALID_MATURE_CLASSIFICATIONS: Final[frozenset[str]] = frozenset(
    {
        "TRUE_EARLY_META_TREND",
        "POST_INCENTIVE_CHASE_TRAP",
        "FALSE_ALARM_NOISE",
    }
)


class SipHorizonOutcomeRecord(BaseModel):
    """Canonical row for DuckDB ``alert_sip_outcomes``."""

    model_config = ConfigDict(extra="forbid", frozen=True, revalidate_instances="always")

    event_id: str = Field(min_length=1, max_length=64)
    horizon: HorizonName
    maturity_state: MaturityState
    bars_evaluated: int = Field(ge=0)
    expected_bars: int = Field(ge=0)
    fwd_return_bps: Decimal | None = None
    mfe_bps: Decimal | None = None
    mae_bps: Decimal | None = None
    eff_spread_bps: Decimal | None = None
    borrow_cost_bps: Decimal | None = None
    net_return_bps: Decimal | None = None
    execution_state: ExecutionState | None = None
    unfilled_collar_exposure: bool = False
    ffill_no_trade: bool = False
    classification: OutcomeClassification | None = None
    graded_at: datetime
    paper_only: Literal[True] = PAPER_ONLY
    live_execution_enabled: Literal[False] = LIVE_EXECUTION_ENABLED
    order_eligible: Literal[False] = ORDER_ELIGIBLE
    semi_auto_confirmed: Literal[False] = SEMI_AUTO_CONFIRMED
    mac_broker_ports: Literal[0] = MAC_BROKER_PORTS

    @field_validator("graded_at")
    @classmethod
    def _validate_graded_at(cls, value: datetime) -> datetime:
        return assert_not_sealed_holdout(value, context="outcome.graded_at")

    @model_validator(mode="after")
    def _enforce_maturity_invariants(self) -> SipHorizonOutcomeRecord:
        if (
            self.maturity_state == "MATURE_GRADED"
            and self.execution_state != "REJECTED_EXECUTION_GATE"
            and self.net_return_bps is None
        ):
            raise ValueError(
                "MATURE_GRADED outcome requires non-null net_return_bps "
                "(unless execution_state == 'REJECTED_EXECUTION_GATE')"
            )
        if self.execution_state == "REJECTED_EXECUTION_GATE" and self.net_return_bps is not None:
            raise ValueError(
                "REJECTED_EXECUTION_GATE outcome must not carry "
                f"net_return_bps={self.net_return_bps}"
            )
        if (
            self.maturity_state
            in ("PENDING_MATURITY", "MISSING_DATA_SHORTFALL", "CAUSAL_LOOKAHEAD_REJECTED")
            and self.net_return_bps is not None
        ):
            raise ValueError(
                f"{self.maturity_state} outcome must not carry net_return_bps={self.net_return_bps}"
            )
        return self

    def model_copy(self, *, update: Mapping[str, Any] | None = None, deep: bool = False) -> Self:
        copied = super().model_copy(update=update, deep=deep)
        return self.__class__.model_validate(copied.model_dump())


# ---------------------------------------------------------------------------
# P0-1: Strict Sliding-Window Token Bucket (<= 10 rpm), Quotes, Bars, Side Binding
# ---------------------------------------------------------------------------


class AlpacaReadTokenBucket:
    """Thread-safe sliding-window token bucket enforcing ``<= 10 rpm`` in any 60s window."""

    def __init__(
        self,
        *,
        max_rpm: Decimal = HARD_MAX_TOKEN_BUCKET_RPM,
        burst_capacity: Decimal | None = None,
        clock_fn: Callable[[], float] | None = None,
        sleep_fn: Callable[[float], None] | None = None,
        max_wait_attempts: int = 128,
    ) -> None:
        rpm_dec = _parse_decimal(max_rpm, field_name="max_rpm", strictly_positive=True)
        if rpm_dec > HARD_MAX_TOKEN_BUCKET_RPM:
            raise ValueError(
                f"max_rpm ({rpm_dec}) exceeds hard steady-state ceiling {HARD_MAX_TOKEN_BUCKET_RPM}"
            )
        cap_dec = (
            _parse_decimal(burst_capacity, field_name="burst_capacity", strictly_positive=True)
            if burst_capacity is not None
            else rpm_dec
        )
        if cap_dec > rpm_dec:
            raise ValueError(f"burst_capacity ({cap_dec}) cannot exceed max_rpm ({rpm_dec})")
        if max_wait_attempts < 1:
            raise ValueError(f"max_wait_attempts must be >= 1, got {max_wait_attempts}")

        self._max_rpm = float(rpm_dec)
        self._window_sec = 60.0
        self._rate_per_sec = self._max_rpm / self._window_sec
        self._capacity = float(cap_dec)
        self._tokens = self._capacity
        self._clock_fn = clock_fn or time.monotonic
        self._sleep_fn = sleep_fn or time.sleep
        self._max_wait_attempts = int(max_wait_attempts)
        self._last_refill = self._clock_fn()
        self._window_events: deque[tuple[float, float]] = deque()
        self._lock = threading.Lock()
        self.requests_acquired: int = 0
        self.throttle_waits: int = 0
        self.total_wait_sec: float = 0.0

    @property
    def max_rpm(self) -> float:
        return self._max_rpm

    def _refill_and_prune_locked(self, now: float) -> None:
        elapsed = max(0.0, now - self._last_refill)
        if elapsed > 0.0:
            self._tokens = min(self._capacity, self._tokens + elapsed * self._rate_per_sec)
            self._last_refill = now
        cutoff = now - self._window_sec
        while self._window_events and self._window_events[0][0] < cutoff - 1e-12:
            self._window_events.popleft()

    def _required_wait_locked(self, now: float, cost: float) -> float:
        token_wait = 0.0
        if self._tokens + 1e-12 < cost:
            token_wait = (cost - self._tokens) / self._rate_per_sec
        used_in_window = sum(c for _, c in self._window_events)
        window_wait = 0.0
        if used_in_window + cost > self._max_rpm + 1e-12:
            needed_to_free = (used_in_window + cost) - self._max_rpm
            freed = 0.0
            for ts, c in self._window_events:
                freed += c
                if freed + 1e-12 >= needed_to_free:
                    window_wait = max(0.0, (ts + self._window_sec) - now) + 1e-9
                    break
        return max(token_wait, window_wait)

    def try_acquire(self, cost: float = 1.0) -> bool:
        """Consume ``cost`` tokens immediately without waiting, or return ``False``."""
        if not math.isfinite(cost) or cost <= 0.0 or cost > self._capacity:
            raise ValueError(f"cost must be in (0, {self._capacity}], got {cost!r}")
        with self._lock:
            now = self._clock_fn()
            self._refill_and_prune_locked(now)
            if self._required_wait_locked(now, cost) <= 1e-12:
                self._tokens = max(0.0, self._tokens - cost)
                self._window_events.append((now, cost))
                self.requests_acquired += 1
                return True
            return False

    def acquire(self, cost: float = 1.0) -> float:
        """Acquire ``cost`` tokens, never exceeding ``max_rpm`` inside any 60s sliding window."""
        if not math.isfinite(cost) or cost <= 0.0 or cost > self._capacity:
            raise ValueError(f"cost must be in (0, {self._capacity}], got {cost!r}")
        waited_total = 0.0
        for _ in range(self._max_wait_attempts):
            wait_sec = 0.0
            with self._lock:
                now = self._clock_fn()
                self._refill_and_prune_locked(now)
                wait_sec = self._required_wait_locked(now, cost)
                if wait_sec <= 1e-12:
                    self._tokens = max(0.0, self._tokens - cost)
                    self._window_events.append((now, cost))
                    self.requests_acquired += 1
                    return waited_total
                self.throttle_waits += 1
                self.total_wait_sec += wait_sec
            self._sleep_fn(wait_sec)
            waited_total += wait_sec
        raise RuntimeError(
            f"AlpacaReadTokenBucket exhausted max_wait_attempts={self._max_wait_attempts}"
        )


_SHARED_ALPACA_TOKEN_BUCKET: AlpacaReadTokenBucket = AlpacaReadTokenBucket(
    max_rpm=HARD_MAX_TOKEN_BUCKET_RPM
)


def validate_entry_nbbo_quote(
    *,
    event_id: str,
    feed: str,
    bid: Any,
    ask: Any,
    quote_ts_utc: datetime | None,
    alert_ts_utc: datetime,
    last: Any = None,
    max_quote_age_sec: Decimal = DEFAULT_MAX_QUOTE_AGE_SEC,
    max_clock_skew_sec: Decimal = _ZERO,
    natr_pct: Any = None,
    ssr_active: bool | None = None,
    shortable: bool | None = None,
    easy_to_borrow: bool | None = None,
    htb_borrow_bps: Any = None,
) -> EntrySipQuote:
    """Validate alert-time SIP NBBO freshness (``<= 60s``), causality, and two-sidedness."""
    alert_dt = assert_not_sealed_holdout(alert_ts_utc, context="validate_quote.alert_ts_utc")
    age_cap = _parse_decimal(
        max_quote_age_sec, field_name="max_quote_age_sec", strictly_positive=True
    )
    if age_cap > HARD_MAX_QUOTE_AGE_SEC:
        raise ValueError(
            f"max_quote_age_sec ({age_cap}) exceeds hard freshness cap {HARD_MAX_QUOTE_AGE_SEC}"
        )
    skew_cap = _parse_decimal(
        max_clock_skew_sec, field_name="max_clock_skew_sec", non_negative=True
    )
    if skew_cap > DEFAULT_LIVE_CLOCK_SKEW_SEC:
        raise ValueError(
            f"max_clock_skew_sec ({skew_cap}) exceeds maximum {DEFAULT_LIVE_CLOCK_SKEW_SEC}s"
        )

    parsed_last = _parse_optional_decimal(last, field_name="last", strictly_positive=True)
    parsed_natr = _validate_natr_fractional(natr_pct) if natr_pct is not None else None
    parsed_borrow = _parse_optional_decimal(
        htb_borrow_bps, field_name="htb_borrow_bps", non_negative=True
    )

    if quote_ts_utc is None:
        return EntrySipQuote(
            event_id=event_id,
            feed=feed,
            last=parsed_last,
            quote_book_state="MISSING",
            natr_pct=parsed_natr,
            ssr_active=ssr_active,
            shortable=shortable,
            easy_to_borrow=easy_to_borrow,
            htb_borrow_bps=parsed_borrow,
        )

    q_dt = assert_not_sealed_holdout(quote_ts_utc, context="validate_quote.quote_ts_utc")
    age_sec = _decimal_elapsed_seconds(q_dt, alert_dt)

    bid_dec = _parse_optional_decimal(bid, field_name="bid", non_negative=True)
    ask_dec = _parse_optional_decimal(ask, field_name="ask", non_negative=True)

    # Causality check FIRST: quote strictly after alert_ts beyond allowed live NTP skew is lookahead
    if age_sec < -skew_cap:
        return EntrySipQuote(
            event_id=event_id,
            feed=feed,
            bid=_q6(bid_dec) if bid_dec is not None else None,
            ask=_q6(ask_dec) if ask_dec is not None else None,
            last=parsed_last,
            quote_age_sec=_q4(age_sec),
            quote_book_state="CAUSAL_LOOKAHEAD_REJECTED",
            quote_ts_utc=q_dt,
            natr_pct=parsed_natr,
            ssr_active=ssr_active,
            shortable=shortable,
            easy_to_borrow=easy_to_borrow,
            htb_borrow_bps=parsed_borrow,
        )

    if age_sec > age_cap:
        return EntrySipQuote(
            event_id=event_id,
            feed=feed,
            bid=_q6(bid_dec) if bid_dec is not None else None,
            ask=_q6(ask_dec) if ask_dec is not None else None,
            last=parsed_last,
            quote_age_sec=_q4(age_sec),
            quote_book_state="STALE",
            quote_ts_utc=q_dt,
            natr_pct=parsed_natr,
            ssr_active=ssr_active,
            shortable=shortable,
            easy_to_borrow=easy_to_borrow,
            htb_borrow_bps=parsed_borrow,
        )

    if bid_dec is None or ask_dec is None or bid_dec <= _ZERO or ask_dec <= _ZERO:
        state: QuoteBookState = "ONE_SIDED"
        mid_dec: Decimal | None = None
        spread_dec: Decimal | None = None
    elif ask_dec < bid_dec:
        state = "CROSSED"
        mid_dec = None
        spread_dec = None
    elif ask_dec == bid_dec:
        state = "LOCKED"
        mid_dec = _q6(bid_dec)
        spread_dec = _ZERO
    else:
        nbbo = NbboQuote(bid=bid_dec, ask=ask_dec)
        state = "CLOCK_SKEW_CLAMPED" if age_sec < _ZERO else "TWO_SIDED_VALID"
        mid_dec = _q6(nbbo.mid)
        spread_dec = _q4(nbbo.spread_bps)

    return EntrySipQuote(
        event_id=event_id,
        feed=feed,
        bid=_q6(bid_dec) if bid_dec is not None else None,
        ask=_q6(ask_dec) if ask_dec is not None else None,
        mid=mid_dec,
        last=parsed_last,
        spread_bps=spread_dec,
        quote_age_sec=_q4(age_sec),
        quote_book_state=state,
        quote_ts_utc=q_dt,
        natr_pct=parsed_natr,
        ssr_active=ssr_active,
        shortable=shortable,
        easy_to_borrow=easy_to_borrow,
        htb_borrow_bps=parsed_borrow,
    )


class XnysCalendarLookupResult(BaseModel):
    """Explicit fail-closed telemetry for XNYS calendar session lookups (zero silent swallows)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    status: CalendarLookupStatus
    prior_session: date | None = None
    error_type: str | None = None
    error_detail: str | None = None


def lookup_previous_xnys_session(day: date) -> XnysCalendarLookupResult:
    """Look up the immediately preceding XNYS session with explicit degraded-status telemetry."""
    try:
        cal = get_xnys_calendar()
        if cal.is_session(day.isoformat()):
            prior = cal.previous_session(day.isoformat()).date()
        else:
            prior = cal.date_to_session(day.isoformat(), direction="previous").date()
        return XnysCalendarLookupResult(status="OK", prior_session=prior)
    except (ImportError, ModuleNotFoundError, OSError) as exc:
        detail = f"{type(exc).__name__}: {exc}"[:240]
        _LOGGER.warning(
            "XNYS calendar unavailable for %s (fail-closed): %s", day.isoformat(), detail
        )
        return XnysCalendarLookupResult(
            status="DEGRADED_CALENDAR_UNAVAILABLE",
            prior_session=None,
            error_type=type(exc).__name__,
            error_detail=detail,
        )
    except (CalendarError, ValueError, KeyError, LookupError, IndexError) as exc:
        detail = f"{type(exc).__name__}: {exc}"[:240]
        _LOGGER.warning(
            "XNYS calendar lookup out-of-range/invalid for %s (fail-closed): %s",
            day.isoformat(),
            detail,
        )
        return XnysCalendarLookupResult(
            status="DEGRADED_OUT_OF_RANGE",
            prior_session=None,
            error_type=type(exc).__name__,
            error_detail=detail,
        )


def _expected_previous_xnys_session(day: date) -> date | None:
    return lookup_previous_xnys_session(day).prior_session


def _count_xnys_sessions(et_dates: set[date]) -> tuple[int, XnysCalendarLookupResult]:
    """Count distinct valid XNYS trading sessions with explicit fail-closed calendar telemetry."""
    if not et_dates:
        return 0, XnysCalendarLookupResult(status="OK", prior_session=None)
    try:
        cal = get_xnys_calendar()
        lo = min(et_dates).isoformat()
        hi = max(et_dates).isoformat()
        valid_sessions = {ts.date() for ts in cal.sessions_in_range(lo, hi)}
        return len(et_dates & valid_sessions), XnysCalendarLookupResult(
            status="OK", prior_session=None
        )
    except (ImportError, ModuleNotFoundError, OSError) as exc:
        detail = f"{type(exc).__name__}: {exc}"[:240]
        _LOGGER.warning("XNYS calendar unavailable during session count (fail-closed): %s", detail)
        return 0, XnysCalendarLookupResult(
            status="DEGRADED_CALENDAR_UNAVAILABLE",
            prior_session=None,
            error_type=type(exc).__name__,
            error_detail=detail,
        )
    except (CalendarError, ValueError, KeyError, LookupError, IndexError) as exc:
        detail = f"{type(exc).__name__}: {exc}"[:240]
        _LOGGER.warning(
            "XNYS calendar out-of-range/invalid during session count (fail-closed): %s", detail
        )
        return 0, XnysCalendarLookupResult(
            status="DEGRADED_OUT_OF_RANGE",
            prior_session=None,
            error_type=type(exc).__name__,
            error_detail=detail,
        )


def _compute_causal_daily_natr_and_ssr_with_telemetry(
    daily_bars: Sequence[Any],
    *,
    alert_ts_utc: datetime,
    same_day_rth_bars: Sequence[Any] = (),
    same_day_required: bool = False,
    same_day_checked: bool = True,
    alert_observed_prices: Sequence[Decimal] = (),
) -> tuple[Decimal | None, bool | None, XnysCalendarLookupResult]:
    """Compute strictly causal prior-session NATR(14), Rule-201 SSR, and XNYS telemetry."""
    alert_dt = assert_not_sealed_holdout(alert_ts_utc, context="daily_ctx.alert_ts_utc")
    alert_et = alert_dt.astimezone(_NY_TZ)
    alert_et_date = alert_et.date()
    alert_sess = _eng.classify_us_equity_session_et(_utc_to_epoch_ns(alert_dt))

    rows: list[dict[str, Any]] = []
    for raw in daily_bars:
        ts = _extract_attr_or_key(raw, "timestamp")
        if not isinstance(ts, datetime) or ts.tzinfo is None:
            continue
        utc_ts = ts.astimezone(UTC)
        bar_et_date = utc_ts.astimezone(_NY_TZ).date()
        if bar_et_date >= alert_et_date:
            continue
        # Record sealed-holdout bars as opaque sentinels (never inspect holdout OHLC) so SSR
        # (which only needs the 2 immediately preceding sessions) is not blacked out for 45 days.
        if is_sealed_holdout_timestamp(utc_ts):
            rows.append({"et_date": bar_et_date, "in_holdout": True})
            continue
        high_v = _parse_decimal(
            _extract_attr_or_key(raw, "high"), field_name="daily.high", strictly_positive=True
        )
        low_v = _parse_decimal(
            _extract_attr_or_key(raw, "low"), field_name="daily.low", strictly_positive=True
        )
        close_v = _parse_decimal(
            _extract_attr_or_key(raw, "close"), field_name="daily.close", strictly_positive=True
        )
        rows.append(
            {
                "et_date": bar_et_date,
                "in_holdout": False,
                "high": float(high_v),
                "low": float(low_v),
                "close": float(close_v),
                "low_dec": low_v,
                "close_dec": close_v,
            }
        )
    if not rows:
        return None, None, XnysCalendarLookupResult(status="OK", prior_session=None)
    rows.sort(key=lambda r: r["et_date"])

    # Verify rows[-1] & rows[-2] are immediately preceding consecutive XNYS sessions outside holdout
    ssr_active: bool | None = None
    prior_lookup = lookup_previous_xnys_session(alert_et_date)
    cal_telemetry = prior_lookup
    expected_prior = prior_lookup.prior_session
    if (
        len(rows) >= 2
        and prior_lookup.status == "OK"
        and expected_prior is not None
        and rows[-1]["et_date"] == expected_prior
        and not rows[-1]["in_holdout"]
    ):
        prior2_lookup = lookup_previous_xnys_session(expected_prior)
        if prior2_lookup.status != "OK":
            cal_telemetry = prior2_lookup
        expected_prior2 = prior2_lookup.prior_session
        if (
            prior2_lookup.status == "OK"
            and expected_prior2 is not None
            and rows[-2]["et_date"] == expected_prior2
            and not rows[-2]["in_holdout"]
        ):
            prev_close = rows[-2]["close_dec"]
            prior_low = rows[-1]["low_dec"]
            prior_close = rows[-1]["close_dec"]
            prior_day_triggered = prior_low <= Decimal("0.90") * prev_close

            # Same-day RTH Rule-201 trigger: any causal same-day RTH bar low <= 0.90 * prior_close
            rth_open_utc = alert_et.replace(hour=9, minute=30, second=0, microsecond=0).astimezone(
                UTC
            )
            rth_last_bar_utc = alert_et.replace(
                hour=15, minute=59, second=0, microsecond=0
            ).astimezone(UTC)
            rth_prior_end_utc = min(
                rth_last_bar_utc,
                alert_dt.replace(second=0, microsecond=0) - timedelta(minutes=1),
            )
            same_day_bars_expected = same_day_required and rth_prior_end_utc >= rth_open_utc
            same_day_triggered = False
            valid_same_day_bar_count = 0
            for ibar in same_day_rth_bars:
                its = _extract_attr_or_key(ibar, "timestamp")
                if not isinstance(its, datetime) or its.tzinfo is None:
                    continue
                i_utc = its.astimezone(UTC)
                if is_sealed_holdout_timestamp(i_utc) or i_utc + timedelta(seconds=60) > alert_dt:
                    continue
                i_et = i_utc.astimezone(_NY_TZ)
                if i_et.date() != alert_et_date:
                    continue
                i_sess = _eng.classify_us_equity_session_et(_utc_to_epoch_ns(i_utc))
                if i_sess != "RTH":
                    continue
                valid_same_day_bar_count += 1
                ilow = _parse_decimal(
                    _extract_attr_or_key(ibar, "low"),
                    field_name="intraday.low",
                    strictly_positive=True,
                )
                if ilow <= Decimal("0.90") * prior_close:
                    same_day_triggered = True
                    break

            # R4 P1-3: Check alert-time RTH observed bid/last against 0.90 * prior_close
            alert_minute_triggered = False
            pos_obs = (
                [p for p in alert_observed_prices if p > _ZERO] if alert_observed_prices else []
            )
            if alert_sess == "RTH" and pos_obs and min(pos_obs) <= Decimal("0.90") * prior_close:
                alert_minute_triggered = True

            same_day_evidence_sufficient = (
                (valid_same_day_bar_count > 0)
                if same_day_bars_expected
                else (bool(pos_obs) or valid_same_day_bar_count > 0)
            )

            if prior_day_triggered or same_day_triggered or alert_minute_triggered:
                ssr_active = True
            elif same_day_required and (not same_day_checked or not same_day_evidence_sufficient):
                # Fail closed as unknown (None) when same-day RTH check was skipped or empty!
                ssr_active = None
            else:
                ssr_active = False

    # Causal ATR(14)/close via vectorized Polars expressions (refuse if trailing 15 touch holdout)
    natr_pct: Decimal | None = None
    natr_window = rows[-(DAILY_NATR_PERIOD + 1) :]
    if len(natr_window) == DAILY_NATR_PERIOD + 1 and not any(r["in_holdout"] for r in natr_window):
        df = pl.DataFrame(
            {
                "high": [r["high"] for r in natr_window],
                "low": [r["low"] for r in natr_window],
                "close": [r["close"] for r in natr_window],
            }
        )
        tr_df = df.with_columns(pl.col("close").shift(1).alias("prev_close")).with_columns(
            pl.max_horizontal(
                pl.col("high") - pl.col("low"),
                (pl.col("high") - pl.col("prev_close")).abs(),
                (pl.col("low") - pl.col("prev_close")).abs(),
            ).alias("tr")
        )
        atr_series = tr_df.select(
            pl.col("tr").rolling_mean(window_size=DAILY_NATR_PERIOD)
        ).to_series()
        last_atr = atr_series[-1]
        last_close = natr_window[-1]["close"]
        if (
            last_atr is not None
            and math.isfinite(float(last_atr))
            and last_atr > 0.0
            and last_close > 0.0
        ):
            raw_natr = Decimal(str(float(last_atr) / float(last_close)))
            if _ZERO < raw_natr <= MAX_FRACTIONAL_NATR:
                natr_pct = _q6(raw_natr)
    return natr_pct, ssr_active, cal_telemetry


def _compute_causal_daily_natr_and_ssr(
    daily_bars: Sequence[Any],
    *,
    alert_ts_utc: datetime,
    same_day_rth_bars: Sequence[Any] = (),
    same_day_required: bool = False,
    same_day_checked: bool = True,
    alert_observed_prices: Sequence[Decimal] = (),
) -> tuple[Decimal | None, bool | None]:
    """Compute strictly causal prior-session NATR(14) + consecutive & same-day Rule-201 SSR."""
    natr_pct, ssr_active, _ = _compute_causal_daily_natr_and_ssr_with_telemetry(
        daily_bars,
        alert_ts_utc=alert_ts_utc,
        same_day_rth_bars=same_day_rth_bars,
        same_day_required=same_day_required,
        same_day_checked=same_day_checked,
        alert_observed_prices=alert_observed_prices,
    )
    return natr_pct, ssr_active


class AlpacaSipCaptureAdapter:
    """Read-only ``alpaca-py`` SIP entry/exit NBBO + 1m forward bar capture (``<= 10 rpm``)."""

    def __init__(
        self,
        *,
        data_client: Any,
        trading_client: Any | None = None,
        token_bucket: AlpacaReadTokenBucket | None = None,
        max_quote_age_sec: Decimal = DEFAULT_MAX_QUOTE_AGE_SEC,
        live_clock_skew_sec: Decimal = DEFAULT_LIVE_CLOCK_SKEW_SEC,
    ) -> None:
        if data_client is None:
            raise ValueError("data_client is required")
        self._data_client = data_client
        self._trading_client = trading_client
        self._bucket = token_bucket if token_bucket is not None else _SHARED_ALPACA_TOKEN_BUCKET
        self._max_quote_age_sec = _parse_decimal(
            max_quote_age_sec, field_name="max_quote_age_sec", strictly_positive=True
        )
        if self._max_quote_age_sec > HARD_MAX_QUOTE_AGE_SEC:
            raise ValueError(
                f"max_quote_age_sec ({self._max_quote_age_sec}) exceeds {HARD_MAX_QUOTE_AGE_SEC}"
            )
        self._live_clock_skew_sec = _parse_decimal(
            live_clock_skew_sec, field_name="live_clock_skew_sec", non_negative=True
        )
        if self._live_clock_skew_sec > DEFAULT_LIVE_CLOCK_SKEW_SEC:
            raise ValueError(
                f"live_clock_skew_sec ({self._live_clock_skew_sec}) exceeds "
                f"maximum {DEFAULT_LIVE_CLOCK_SKEW_SEC}s"
            )
        self._last_xnys_calendar_lookup: XnysCalendarLookupResult | None = None

    @property
    def token_bucket(self) -> AlpacaReadTokenBucket:
        return self._bucket

    @property
    def last_xnys_calendar_lookup(self) -> XnysCalendarLookupResult | None:
        return self._last_xnys_calendar_lookup

    def _extract_response_list(self, resp: Any, symbol: str) -> list[Any]:
        data_map = _extract_attr_or_key(resp, "data")
        if not isinstance(data_map, Mapping):
            data_map = resp if isinstance(resp, Mapping) else {}
        return list(data_map.get(symbol, ()) or ())

    def _capture_entry_context(
        self,
        *,
        sym: str,
        alert_dt: datetime,
        sess: SipSessionName,
        include_daily_context: bool,
        include_same_day_ssr: bool,
        include_borrow_status: bool,
        alert_observed_prices: Sequence[Decimal] = (),
        now_utc: datetime | None = None,
        pit_borrow_provider: Callable[[str, datetime], tuple[bool | None, bool | None]]
        | None = None,
    ) -> tuple[Decimal | None, bool | None, bool | None, bool | None]:
        """Capture split-adjusted causal NATR(14), Rule-201 SSR, and PIT shortable/ETB flags."""
        self._last_xnys_calendar_lookup = None
        natr_pct: Decimal | None = None
        ssr_active: bool | None = None
        if include_daily_context and hasattr(self._data_client, "get_stock_bars"):
            self._bucket.acquire()
            alert_et = alert_dt.astimezone(_NY_TZ)
            prior_day_end = alert_et.replace(hour=0, minute=0, second=0, microsecond=0).astimezone(
                UTC
            ) - timedelta(seconds=1)
            daily_start = prior_day_end - timedelta(days=45)
            d_req = StockBarsRequest(
                symbol_or_symbols=sym,
                timeframe=TimeFrame.Day,
                start=daily_start,
                end=prior_day_end,
                feed=DataFeed.SIP,
                adjustment=Adjustment.SPLIT,
            )
            d_resp = self._data_client.get_stock_bars(d_req)
            d_list = self._extract_response_list(d_resp, sym)

            same_day_rth_bars: list[Any] = []
            # Same-day RTH Rule-201 check is required for RTH, AFTER_HOURS, and pre-midnight
            # OVERNIGHT (>= 16:00 ET, e.g., 20:30 ET Dec 16 after Dec 16 RTH -10% drop).
            same_day_required = sess in ("RTH", "AFTER_HOURS") or (
                sess == "OVERNIGHT" and alert_et.hour >= 16
            )
            same_day_checked = False
            if same_day_required and include_same_day_ssr:
                rth_open_utc = alert_et.replace(
                    hour=9, minute=30, second=0, microsecond=0
                ).astimezone(UTC)
                rth_last_bar_utc = alert_et.replace(
                    hour=15, minute=59, second=0, microsecond=0
                ).astimezone(UTC)
                rth_end_utc = min(
                    rth_last_bar_utc,
                    alert_dt.replace(second=0, microsecond=0) - timedelta(minutes=1),
                )
                if rth_end_utc >= rth_open_utc:
                    self._bucket.acquire()
                    s_req = StockBarsRequest(
                        symbol_or_symbols=sym,
                        timeframe=TimeFrame.Minute,
                        start=rth_open_utc,
                        end=rth_end_utc,
                        feed=DataFeed.SIP,
                        adjustment=Adjustment.SPLIT,
                        sort=Sort.ASC,
                    )
                    s_resp = self._data_client.get_stock_bars(s_req)
                    same_day_rth_bars = self._extract_response_list(s_resp, sym)
                    # Only mark checked if actual same-day bar evidence was returned!
                    same_day_checked = len(same_day_rth_bars) > 0
                else:
                    # First RTH minute (09:30 ET) before any closed 1m bar: checked via alert obs
                    same_day_checked = bool(alert_observed_prices)

            natr_pct, ssr_active, cal_lookup = _compute_causal_daily_natr_and_ssr_with_telemetry(
                d_list,
                alert_ts_utc=alert_dt,
                same_day_rth_bars=same_day_rth_bars,
                same_day_required=same_day_required,
                same_day_checked=same_day_checked,
                alert_observed_prices=alert_observed_prices,
            )
            self._last_xnys_calendar_lookup = cal_lookup

        shortable: bool | None = None
        easy_to_borrow: bool | None = None
        if include_borrow_status:
            if pit_borrow_provider is not None:
                pit_shortable, pit_etb = pit_borrow_provider(sym, alert_dt)
                if type(pit_shortable) is bool:
                    shortable = pit_shortable
                if type(pit_etb) is bool:
                    easy_to_borrow = pit_etb
            elif self._trading_client is not None:
                wall_clock_now = datetime.now(UTC)
                wall_clock_lag = abs(_decimal_elapsed_seconds(alert_dt, wall_clock_now))
                caller_lag_ok = True
                if now_utc is not None:
                    now_dt = assert_not_sealed_holdout(now_utc, context="borrow_status.now_utc")
                    caller_lag_ok = (
                        abs(_decimal_elapsed_seconds(alert_dt, now_dt)) <= self._max_quote_age_sec
                    )
                # Gate live get_asset() strictly against real wall-clock UTC so historical
                # alerts can never stamp live borrow flags even if caller passes now_utc=alert_ts.
                if wall_clock_lag <= self._max_quote_age_sec and caller_lag_ok:
                    self._bucket.acquire()
                    asset = self._trading_client.get_asset(sym)
                    raw_shortable = _extract_attr_or_key(asset, "shortable")
                    raw_etb = _extract_attr_or_key(asset, "easy_to_borrow")
                    if type(raw_shortable) is bool:
                        shortable = raw_shortable
                    if type(raw_etb) is bool:
                        easy_to_borrow = raw_etb

        return natr_pct, ssr_active, shortable, easy_to_borrow

    def capture_entry_sip_quote(
        self,
        *,
        event_id: str,
        symbol: str,
        alert_ts_utc: datetime,
        include_daily_context: bool = True,
        include_same_day_ssr: bool = True,
        include_borrow_status: bool = True,
        htb_borrow_bps: Decimal | None = None,
        now_utc: datetime | None = None,
        pit_borrow_provider: Callable[[str, datetime], tuple[bool | None, bool | None]]
        | None = None,
    ) -> EntrySipQuote:
        """Capture alert-time SIP NBBO using ``Sort.DESC, limit=1`` within ``[t-60s, t]``."""
        sym = _clean_symbol(symbol)
        alert_dt = assert_not_sealed_holdout(alert_ts_utc, context="capture_entry.alert_ts_utc")
        sess, feed_plan = select_session_feed_plan(alert_dt)

        start_dt = alert_dt - timedelta(seconds=float(self._max_quote_age_sec))
        raw_quote: Any = None
        selected_feed = feed_plan[0]

        for candidate_feed in feed_plan:
            self._bucket.acquire()
            q_req = StockQuotesRequest(
                symbol_or_symbols=sym,
                start=start_dt,
                end=alert_dt,
                feed=candidate_feed,
                sort=Sort.DESC,
                limit=1,
            )
            q_resp = self._data_client.get_stock_quotes(q_req)
            q_list = self._extract_response_list(q_resp, sym)
            if q_list:
                raw_quote = q_list[0]
                selected_feed = candidate_feed
                break

        last_price: Any = None
        if hasattr(self._data_client, "get_stock_trades"):
            self._bucket.acquire()
            t_req = StockTradesRequest(
                symbol_or_symbols=sym,
                start=start_dt,
                end=alert_dt,
                feed=selected_feed,
                sort=Sort.DESC,
                limit=1,
            )
            t_resp = self._data_client.get_stock_trades(t_req)
            t_list = self._extract_response_list(t_resp, sym)
            if t_list:
                last_price = _extract_attr_or_key(t_list[0], "price")

        obs_prices: list[Decimal] = []
        if raw_quote is not None:
            raw_bid_v = _parse_optional_decimal(
                _extract_attr_or_key(raw_quote, "bid_price"),
                field_name="obs.bid",
                non_negative=True,
            )
            if raw_bid_v is not None and raw_bid_v > _ZERO:
                obs_prices.append(raw_bid_v)
        parsed_last_v = _parse_optional_decimal(
            last_price, field_name="obs.last", strictly_positive=True
        )
        if parsed_last_v is not None:
            obs_prices.append(parsed_last_v)

        natr_pct, ssr_active, shortable, easy_to_borrow = self._capture_entry_context(
            sym=sym,
            alert_dt=alert_dt,
            sess=sess,
            include_daily_context=include_daily_context,
            include_same_day_ssr=include_same_day_ssr,
            include_borrow_status=include_borrow_status,
            alert_observed_prices=obs_prices,
            now_utc=now_utc,
            pit_borrow_provider=pit_borrow_provider,
        )

        feed_str = str(getattr(selected_feed, "value", selected_feed)).strip().lower()
        if raw_quote is None:
            return validate_entry_nbbo_quote(
                event_id=event_id,
                feed=feed_str,
                bid=None,
                ask=None,
                quote_ts_utc=None,
                alert_ts_utc=alert_dt,
                last=last_price,
                max_quote_age_sec=self._max_quote_age_sec,
                natr_pct=natr_pct,
                ssr_active=ssr_active,
                shortable=shortable,
                easy_to_borrow=easy_to_borrow,
                htb_borrow_bps=htb_borrow_bps,
            )

        return validate_entry_nbbo_quote(
            event_id=event_id,
            feed=feed_str,
            bid=_extract_attr_or_key(raw_quote, "bid_price"),
            ask=_extract_attr_or_key(raw_quote, "ask_price"),
            quote_ts_utc=_extract_attr_or_key(raw_quote, "timestamp"),
            alert_ts_utc=alert_dt,
            last=last_price,
            max_quote_age_sec=self._max_quote_age_sec,
            natr_pct=natr_pct,
            ssr_active=ssr_active,
            shortable=shortable,
            easy_to_borrow=easy_to_borrow,
            htb_borrow_bps=htb_borrow_bps,
        )

    def resolve_bar_exit_nbbo(
        self,
        symbol: str,
        bar_close_ts_utc: datetime,
    ) -> NbboQuote | None:
        """Capture causal exit NBBO at ``bar_close_ts_utc`` using the bar's own session feed."""
        sym = _clean_symbol(symbol)
        close_dt = assert_not_sealed_holdout(bar_close_ts_utc, context="exit_nbbo.bar_close_ts")
        # Classify session at close_dt - 1us (inside the closing bar) so Friday 20:00 ET close
        # uses AFTER_HOURS/SIP instead of crashing on CLOSED, and weekday 19:59 ET uses SIP!
        bar_inner_dt = close_dt - timedelta(microseconds=1)
        if is_sealed_holdout_timestamp(bar_inner_dt):
            return None
        if _eng.classify_us_equity_session_et(_utc_to_epoch_ns(bar_inner_dt)) == "CLOSED":
            return None
        _, feed_plan = select_session_feed_plan(bar_inner_dt)
        start_dt = close_dt - timedelta(seconds=float(self._max_quote_age_sec))

        for candidate_feed in feed_plan:
            self._bucket.acquire()
            q_req = StockQuotesRequest(
                symbol_or_symbols=sym,
                start=start_dt,
                end=close_dt,
                feed=candidate_feed,
                sort=Sort.DESC,
                limit=1,
            )
            q_resp = self._data_client.get_stock_quotes(q_req)
            q_list = self._extract_response_list(q_resp, sym)
            if not q_list:
                continue
            raw_q = q_list[0]
            feed_str = str(getattr(candidate_feed, "value", candidate_feed)).strip().lower()
            validated = validate_entry_nbbo_quote(
                event_id="exit_nbbo_probe",
                feed=feed_str,
                bid=_extract_attr_or_key(raw_q, "bid_price"),
                ask=_extract_attr_or_key(raw_q, "ask_price"),
                quote_ts_utc=_extract_attr_or_key(raw_q, "timestamp"),
                alert_ts_utc=close_dt,
                max_quote_age_sec=self._max_quote_age_sec,
            )
            if validated.quote_book_state == "TWO_SIDED_VALID":
                return validated.to_nbbo_quote()
        return None

    def capture_live_entry_quotes(
        self,
        *,
        symbol_events: Mapping[str, tuple[str, datetime]],
        now_utc: datetime,
        chunk_size: int = 100,
        include_daily_context: bool = True,
        include_same_day_ssr: bool = True,
        include_borrow_status: bool = True,
        htb_borrow_bps_by_symbol: Mapping[str, Decimal] | None = None,
        pit_borrow_provider: Callable[[str, datetime], tuple[bool | None, bool | None]]
        | None = None,
    ) -> dict[str, EntrySipQuote]:
        """Capture live entry NBBO + causal context aligned to each event's ``fired_at_utc``.

        Events arriving after ``live_clock_skew_sec`` (or whose live quote jumps past
        ``fired_at_utc + live_clock_skew_sec``) automatically fall back to historical
        ``capture_entry_sip_quote(alert_ts_utc=fired_at_utc)`` (``Sort.DESC, limit=1``) so
        evaluator causality rechecks never emit spurious terminal lookahead rejections.
        """
        now_dt = assert_not_sealed_holdout(now_utc, context="live_quote.now_utc")
        htb_map: dict[str, Decimal] = {}
        if htb_borrow_bps_by_symbol is not None:
            for raw_sym, raw_bps in htb_borrow_bps_by_symbol.items():
                htb_map[_clean_symbol(raw_sym)] = _parse_decimal(
                    raw_bps, field_name=f"htb_borrow_bps[{raw_sym!r}]", non_negative=True
                )

        clean_map: dict[str, tuple[str, datetime]] = {}
        for raw_s, ev_info in symbol_events.items():
            if not isinstance(ev_info, tuple) or len(ev_info) != 2:
                raise ValueError(
                    f"symbol_events[{raw_s!r}] must be (event_id, fired_at_utc), got {ev_info!r}"
                )
            eid, raw_fired = ev_info
            if not isinstance(eid, str) or not eid.strip():
                raise ValueError(f"event_id for {raw_s!r} must be non-empty str")
            fired_dt = assert_not_sealed_holdout(
                raw_fired, context=f"live_quote.{raw_s}.fired_at_utc"
            )
            sym = _clean_symbol(raw_s)
            if sym in clean_map and clean_map[sym] != (eid, fired_dt):
                raise ValueError(f"Duplicate normalized symbol in live quote batch: {sym}")
            clean_map[sym] = (eid, fired_dt)

        out: dict[str, EntrySipQuote] = {}
        live_by_feed: dict[DataFeed, list[str]] = defaultdict(list)
        sess_by_sym: dict[str, SipSessionName] = {}
        delayed_syms: list[str] = []

        for sym in sorted(clean_map):
            _, fired_dt = clean_map[sym]
            intake_lag = _decimal_elapsed_seconds(fired_dt, now_dt)
            if intake_lag < -self._live_clock_skew_sec:
                raise ValueError(
                    f"fired_at_utc ({fired_dt.isoformat()}) for {sym} exceeds "
                    f"now_utc ({now_dt.isoformat()}) beyond skew {self._live_clock_skew_sec}s"
                )
            if intake_lag > self._live_clock_skew_sec:
                delayed_syms.append(sym)
            else:
                sess, feed_plan = select_session_feed_plan(fired_dt)
                sess_by_sym[sym] = sess
                live_by_feed[feed_plan[0]].append(sym)

        eff_chunk = max(1, min(100, int(chunk_size)))
        for feed, syms_for_feed in live_by_feed.items():
            feed_str = str(getattr(feed, "value", feed)).strip().lower()
            for idx in range(0, len(syms_for_feed), eff_chunk):
                batch = syms_for_feed[idx : idx + eff_chunk]
                self._bucket.acquire()
                req = StockLatestQuoteRequest(symbol_or_symbols=batch, feed=feed)
                resp = self._data_client.get_stock_latest_quote(req)
                resp_map = resp if isinstance(resp, Mapping) else {}
                for sym in batch:
                    eid, fired_dt = clean_map[sym]
                    raw_q = resp_map.get(sym)
                    sym_htb = htb_map.get(sym)
                    probe = validate_entry_nbbo_quote(
                        event_id=eid,
                        feed=feed_str,
                        bid=(
                            _extract_attr_or_key(raw_q, "bid_price") if raw_q is not None else None
                        ),
                        ask=(
                            _extract_attr_or_key(raw_q, "ask_price") if raw_q is not None else None
                        ),
                        quote_ts_utc=(
                            _extract_attr_or_key(raw_q, "timestamp") if raw_q is not None else None
                        ),
                        alert_ts_utc=fired_dt,
                        max_quote_age_sec=self._max_quote_age_sec,
                        max_clock_skew_sec=self._live_clock_skew_sec,
                    )
                    if probe.quote_book_state == "CAUSAL_LOOKAHEAD_REJECTED":
                        # Latest tick already moved past fired_at + skew; recover causal alert quote
                        out[sym] = self.capture_entry_sip_quote(
                            event_id=eid,
                            symbol=sym,
                            alert_ts_utc=fired_dt,
                            include_daily_context=include_daily_context,
                            include_same_day_ssr=include_same_day_ssr,
                            include_borrow_status=include_borrow_status,
                            htb_borrow_bps=sym_htb,
                            now_utc=now_dt,
                            pit_borrow_provider=pit_borrow_provider,
                        )
                    else:
                        live_obs: list[Decimal] = []
                        if raw_q is not None:
                            live_bid_v = _parse_optional_decimal(
                                _extract_attr_or_key(raw_q, "bid_price"),
                                field_name="live_obs.bid",
                                non_negative=True,
                            )
                            if live_bid_v is not None and live_bid_v > _ZERO:
                                live_obs.append(live_bid_v)
                        natr_pct, ssr_active, shortable, easy_to_borrow = (
                            self._capture_entry_context(
                                sym=sym,
                                alert_dt=fired_dt,
                                sess=sess_by_sym[sym],
                                include_daily_context=include_daily_context,
                                include_same_day_ssr=include_same_day_ssr,
                                include_borrow_status=include_borrow_status,
                                alert_observed_prices=live_obs,
                                now_utc=now_dt,
                                pit_borrow_provider=pit_borrow_provider,
                            )
                        )
                        out[sym] = validate_entry_nbbo_quote(
                            event_id=eid,
                            feed=feed_str,
                            bid=(
                                _extract_attr_or_key(raw_q, "bid_price")
                                if raw_q is not None
                                else None
                            ),
                            ask=(
                                _extract_attr_or_key(raw_q, "ask_price")
                                if raw_q is not None
                                else None
                            ),
                            quote_ts_utc=(
                                _extract_attr_or_key(raw_q, "timestamp")
                                if raw_q is not None
                                else None
                            ),
                            alert_ts_utc=fired_dt,
                            max_quote_age_sec=self._max_quote_age_sec,
                            max_clock_skew_sec=self._live_clock_skew_sec,
                            natr_pct=natr_pct,
                            ssr_active=ssr_active,
                            shortable=shortable,
                            easy_to_borrow=easy_to_borrow,
                            htb_borrow_bps=sym_htb,
                        )

        for sym in delayed_syms:
            eid, fired_dt = clean_map[sym]
            out[sym] = self.capture_entry_sip_quote(
                event_id=eid,
                symbol=sym,
                alert_ts_utc=fired_dt,
                include_daily_context=include_daily_context,
                include_same_day_ssr=include_same_day_ssr,
                include_borrow_status=include_borrow_status,
                htb_borrow_bps=htb_map.get(sym),
                now_utc=now_dt,
                pit_borrow_provider=pit_borrow_provider,
            )
        return out

    def capture_forward_sip_bars(
        self,
        *,
        symbols: Sequence[str],
        start_utc: datetime,
        now_utc: datetime,
        feed: DataFeed | None = None,
        chunk_size: int = DEFAULT_BAR_CHUNK_SIZE,
        attach_exit_nbbo_at_minutes: Sequence[int] = (),
    ) -> dict[str, list[ForwardSipBar]]:
        """Capture closed attested 1m forward SIP/BOATS bars with optional exit NBBO."""
        start_dt = ceil_minute_utc(assert_not_sealed_holdout(start_utc, context="bars.start_utc"))
        now_dt = assert_not_sealed_holdout(now_utc, context="bars.now_utc")
        end_dt = now_dt.replace(second=0, microsecond=0) - timedelta(minutes=1)
        if end_dt < start_dt:
            return {_clean_symbol(s): [] for s in symbols}
        if _eng.classify_us_equity_session_et(_utc_to_epoch_ns(start_dt)) == "CLOSED":
            return {_clean_symbol(s): [] for s in symbols}

        eff_feed = feed if feed is not None else select_session_feed_plan(start_dt)[1][0]
        if eff_feed not in (DataFeed.SIP, DataFeed.BOATS):
            raise ValueError(
                f"Unsupported forward bar feed {eff_feed!r}; only DataFeed.SIP / DataFeed.BOATS"
            )
        clean_syms = sorted({_clean_symbol(s) for s in symbols})
        eff_chunk = max(1, min(DEFAULT_BAR_CHUNK_SIZE, int(chunk_size)))
        feed_str = str(getattr(eff_feed, "value", eff_feed)).strip().lower()
        target_close_times = {
            start_dt + timedelta(minutes=int(m)) for m in attach_exit_nbbo_at_minutes if int(m) >= 1
        }
        out: dict[str, list[ForwardSipBar]] = {s: [] for s in clean_syms}

        for idx in range(0, len(clean_syms), eff_chunk):
            batch = clean_syms[idx : idx + eff_chunk]
            self._bucket.acquire()
            req = StockBarsRequest(
                symbol_or_symbols=batch,
                timeframe=TimeFrame.Minute,
                start=start_dt,
                end=end_dt,
                feed=eff_feed,
                sort=Sort.ASC,
            )
            resp = self._data_client.get_stock_bars(req)
            raw_map = {s: self._extract_response_list(resp, s) for s in batch}
            attested_map = attest_closed_historical_1m_bars(raw_map, now_utc=now_dt, feed=eff_feed)
            for sym, raw_bars in attested_map.items():
                admitted: list[ForwardSipBar] = []
                for b in raw_bars:
                    if (
                        _extract_attr_or_key(b, "finality_source")
                        != "alpaca_historical_bars_closed"
                    ):
                        continue
                    ts = _extract_attr_or_key(b, "timestamp")
                    if not isinstance(ts, datetime) or ts.tzinfo is None:
                        continue
                    open_dt = assert_not_sealed_holdout(ts, context=f"bar:{sym}")
                    close_dt = open_dt + timedelta(seconds=60)
                    if open_dt < start_dt or close_dt > now_dt:
                        continue
                    vol_raw = _extract_attr_or_key(b, "volume")
                    vol_int = int(vol_raw) if vol_raw is not None else 0
                    exit_nbbo: NbboQuote | None = None
                    if close_dt in target_close_times:
                        exit_nbbo = self.resolve_bar_exit_nbbo(sym, close_dt)
                    admitted.append(
                        ForwardSipBar(
                            symbol=sym,
                            bar_open_ts_utc=open_dt,
                            bar_interval_sec=60,
                            open=_parse_decimal(
                                _extract_attr_or_key(b, "open"),
                                field_name="open",
                                strictly_positive=True,
                            ),
                            high=_parse_decimal(
                                _extract_attr_or_key(b, "high"),
                                field_name="high",
                                strictly_positive=True,
                            ),
                            low=_parse_decimal(
                                _extract_attr_or_key(b, "low"),
                                field_name="low",
                                strictly_positive=True,
                            ),
                            close=_parse_decimal(
                                _extract_attr_or_key(b, "close"),
                                field_name="close",
                                strictly_positive=True,
                            ),
                            volume=max(0, vol_int),
                            vwap=_parse_optional_decimal(
                                _extract_attr_or_key(b, "vwap"),
                                field_name="vwap",
                                strictly_positive=True,
                            ),
                            exit_bid=_q6(exit_nbbo.bid) if exit_nbbo is not None else None,
                            exit_ask=_q6(exit_nbbo.ask) if exit_nbbo is not None else None,
                            feed=feed_str,
                            attested=True,
                        )
                    )
                admitted.sort(key=lambda x: x.bar_open_ts_utc)
                out[sym] = admitted
        return out


def _parse_side_token(raw: Any) -> AlertSide | None:
    if not isinstance(raw, str):
        return None
    upper = raw.strip().upper()
    if upper in {"BUY", "LONG"}:
        return "LONG"
    if upper in {"SELL", "SHORT"}:
        return "SHORT"
    return None


def _side_from_parent_config(cfg: Mapping[str, Any]) -> AlertSide | None:
    raw_side = cfg.get("side")
    explicit: AlertSide | None = None
    if raw_side is not None and str(raw_side).strip():
        explicit = _parse_side_token(raw_side)
        if explicit is None:
            return None

    cond = str(cfg.get("condition_type") or "").strip().lower()
    inferred: AlertSide | None = None
    if cond:
        tokens = set(_WORD_TOKEN_RE.findall(cond))
        is_long = bool(tokens & _LONG_CONDITION_TOKENS)
        is_short = bool(tokens & _SHORT_CONDITION_TOKENS)
        if is_long and not is_short:
            inferred = "LONG"
        elif is_short and not is_long:
            inferred = "SHORT"
        elif is_long and is_short:
            # Contradictory directional condition tokens cannot be trusted even with explicit side
            return None
        # Non-directional condition_type (e.g. "crossing") leaves inferred=None so explicit side
        # still works, while missing side fails closed below.

    if explicit is not None and inferred is not None and explicit != inferred:
        return None
    return explicit if explicit is not None else inferred


def resolve_event_side_from_parent_config(
    event: Mapping[str, Any],
    *,
    parent_configs: Sequence[Mapping[str, Any]],
    watchlist_entries: Mapping[str, Sequence[str]] | None = None,
) -> tuple[CanonicalSide, str | None]:
    """Bind per-event ``side`` to parent ``alert_id``; fail closed on dangling/duplicate parent."""
    raw_event_side = event.get("side")
    event_side = _parse_side_token(raw_event_side)
    if raw_event_side is not None and str(raw_event_side).strip() and event_side is None:
        return "UNKNOWN_SIDE", "SIDE_INVALID_EVENT_VALUE"

    configs_by_id: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for cfg in parent_configs:
        cfg_id = cfg.get("alert_id")
        if cfg_id is not None and str(cfg_id).strip():
            configs_by_id[str(cfg_id).strip()].append(cfg)

    parent_ref = (
        event.get("parent_alert_id")
        if event.get("parent_alert_id") is not None
        else (
            event.get("tv_alert_id")
            if event.get("tv_alert_id") is not None
            else event.get("alert_id")
        )
    )

    if parent_ref is not None and str(parent_ref).strip():
        ref_key = str(parent_ref).strip()
        matched_cfgs = configs_by_id.get(ref_key, [])
        if not matched_cfgs:
            # Dangling parent reference MUST fail closed (never fall through to watchlist!)
            return "UNKNOWN_SIDE", "SIDE_PARENT_NOT_FOUND"
        if len(matched_cfgs) > 1:
            # Duplicate parent alert_id configs MUST fail closed
            return "UNKNOWN_SIDE", "SIDE_AMBIGUOUS_DUPLICATE_PARENT_ID"
        parent_side = _side_from_parent_config(matched_cfgs[0])
        if parent_side is None:
            return "UNKNOWN_SIDE", "SIDE_PARENT_CONDITION_UNRESOLVED"
        if event_side is not None and event_side != parent_side:
            return "UNKNOWN_SIDE", "SIDE_CONFLICT_EVENT_VS_PARENT"
        return parent_side, None

    if event_side is not None:
        return event_side, None

    # Watchlist fallback ONLY when parent_alert_id is absent/blank
    raw_sym = event.get("symbol")
    if not isinstance(raw_sym, str) or not raw_sym.strip():
        return "UNKNOWN_SIDE", "SIDE_UNRESOLVED"
    sym = _clean_symbol(raw_sym)
    ev_res = str(event.get("resolution") or "").strip()

    normalized_watchlists: dict[str, set[str]] = {}
    if watchlist_entries is not None:
        for wl_id, members in watchlist_entries.items():
            normalized_watchlists[str(wl_id).strip()] = {
                _clean_symbol(m) for m in members if isinstance(m, str) and m.strip()
            }

    candidate_sides: set[AlertSide] = set()
    matched_any = False
    for cfg in parent_configs:
        cfg_res = str(cfg.get("resolution") or "").strip()
        if ev_res and cfg_res and cfg_res != ev_res:
            continue
        cfg_sym = str(cfg.get("symbol") or "").strip()
        belongs = False
        if cfg_sym.upper().startswith("WATCHLIST:"):
            wl_id = cfg_sym.split(":", 1)[1].strip()
            belongs = sym in normalized_watchlists.get(wl_id, set())
        elif cfg_sym:
            try:
                belongs = _clean_symbol(cfg_sym) == sym
            except ValueError:
                belongs = False
        if not belongs:
            continue
        matched_any = True
        inferred = _side_from_parent_config(cfg)
        if inferred is None:
            return "UNKNOWN_SIDE", "SIDE_AMBIGUOUS_PARENT_CONDITION"
        candidate_sides.add(inferred)

    if not matched_any:
        return "UNKNOWN_SIDE", "SIDE_UNRESOLVED"
    if len(candidate_sides) != 1:
        return "UNKNOWN_SIDE", "SIDE_AMBIGUOUS_MULTIPLE_PARENTS"
    return next(iter(candidate_sides)), None


def resample_forward_bars_polars(
    bars: Sequence[ForwardSipBar],
    *,
    windows: Sequence[Literal["5m", "15m", "30m", "60m"]] = ("5m", "15m", "30m", "60m"),
) -> dict[str, pl.DataFrame]:
    """Resample attested 1m forward SIP bars into ``+5m/+15m/+30m/+60m`` windows via Polars."""
    if not bars:
        empty = pl.DataFrame(
            schema={
                "symbol": pl.Utf8,
                "bar_open_ts_utc": pl.Datetime("us", "UTC"),
                "open": pl.Float64,
                "high": pl.Float64,
                "low": pl.Float64,
                "close": pl.Float64,
                "volume": pl.Int64,
                "bar_count": pl.UInt32,
            }
        )
        return {w: empty for w in windows}

    ordered = sorted(bars, key=lambda b: (b.symbol, b.bar_open_ts_utc))
    for b in ordered:
        if not b.attested:
            raise ValueError(
                f"Unattested bar refused in resampling: {b.symbol} {b.bar_open_ts_utc}"
            )

    df = pl.DataFrame(
        {
            "symbol": [b.symbol for b in ordered],
            "bar_open_ts_utc": [b.bar_open_ts_utc for b in ordered],
            "open": [float(b.open) for b in ordered],
            "high": [float(b.high) for b in ordered],
            "low": [float(b.low) for b in ordered],
            "close": [float(b.close) for b in ordered],
            "volume": [int(b.volume) for b in ordered],
        }
    ).sort(["symbol", "bar_open_ts_utc"])

    out: dict[str, pl.DataFrame] = {}
    for w in windows:
        if w not in HORIZON_MINUTES_MAP:
            raise ValueError(f"Unsupported resampling window: {w!r}")
        out[w] = (
            df.group_by_dynamic(
                "bar_open_ts_utc",
                every=w,
                group_by="symbol",
                start_by="datapoint",
            )
            .agg(
                pl.col("open").first().alias("open"),
                pl.col("high").max().alias("high"),
                pl.col("low").min().alias("low"),
                pl.col("close").last().alias("close"),
                pl.col("volume").sum().alias("volume"),
                pl.len().alias("bar_count"),
            )
            .sort(["symbol", "bar_open_ts_utc"])
        )
    return out


# ---------------------------------------------------------------------------
# P0-1: 4 DuckDB Tables + Terminal Immutability + Atomic Parquet Mirror
# ---------------------------------------------------------------------------


class SipCaptureStore:
    """DuckDB store for the 4 Wave 32 SIP capture tables + atomic Polars Parquet mirrors."""

    def __init__(self, con: duckdb.DuckDBPyConnection) -> None:
        self._con = con
        for ddl in _DUCKDB_DDL:
            self._con.execute(ddl)
        # Idempotent schema migration for pre-existing DuckDB databases lacking `classification`.
        self._con.execute(
            "ALTER TABLE alert_sip_outcomes ADD COLUMN IF NOT EXISTS classification VARCHAR"
        )

    def upsert_alert_event(self, event: CanonicalAlertEvent) -> None:
        assert_not_sealed_holdout(event.fired_at_utc, context="store.alert.fired_at_utc")
        self._con.execute(
            """
            INSERT INTO alert_events_canonical (
                event_id, source, symbol, side, track, fired_at_utc, intake_ts_utc,
                confirm_delay_sec, session, preset_id, parent_alert_id, condition_type,
                data_origin, quarantine_reason
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT (event_id) DO NOTHING
            """,
            [
                event.event_id,
                event.source,
                event.symbol,
                event.side,
                event.track,
                event.fired_at_utc,
                event.intake_ts_utc,
                event.confirm_delay_sec,
                event.resolved_session,
                event.preset_id,
                event.parent_alert_id,
                event.condition_type,
                event.data_origin,
                event.quarantine_reason,
            ],
        )

    def upsert_entry_sip_quote(self, quote: EntrySipQuote) -> None:
        if quote.quote_ts_utc is not None:
            assert_not_sealed_holdout(quote.quote_ts_utc, context="store.quote.quote_ts_utc")
        self._con.execute(
            """
            INSERT INTO alert_entry_sip_quotes (
                event_id, feed, bid, ask, mid, last, spread_bps, quote_age_sec,
                quote_book_state, quote_ts_utc, natr_pct, ssr_active, shortable,
                easy_to_borrow, htb_borrow_bps
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT (event_id) DO UPDATE SET
                last = COALESCE(alert_entry_sip_quotes.last, EXCLUDED.last),
                natr_pct = COALESCE(alert_entry_sip_quotes.natr_pct, EXCLUDED.natr_pct),
                ssr_active = CASE
                    WHEN alert_entry_sip_quotes.ssr_active IS TRUE
                      OR EXCLUDED.ssr_active IS TRUE THEN TRUE
                    ELSE COALESCE(alert_entry_sip_quotes.ssr_active, EXCLUDED.ssr_active)
                END,
                shortable = COALESCE(alert_entry_sip_quotes.shortable, EXCLUDED.shortable),
                easy_to_borrow = COALESCE(
                    alert_entry_sip_quotes.easy_to_borrow, EXCLUDED.easy_to_borrow
                ),
                htb_borrow_bps = COALESCE(
                    alert_entry_sip_quotes.htb_borrow_bps, EXCLUDED.htb_borrow_bps
                )
            WHERE alert_entry_sip_quotes.feed IS NOT DISTINCT FROM EXCLUDED.feed
              AND alert_entry_sip_quotes.bid IS NOT DISTINCT FROM EXCLUDED.bid
              AND alert_entry_sip_quotes.ask IS NOT DISTINCT FROM EXCLUDED.ask
              AND alert_entry_sip_quotes.quote_book_state
                  IS NOT DISTINCT FROM EXCLUDED.quote_book_state
              AND alert_entry_sip_quotes.quote_ts_utc IS NOT DISTINCT FROM EXCLUDED.quote_ts_utc
            """,
            [
                quote.event_id,
                quote.feed,
                quote.bid,
                quote.ask,
                quote.mid,
                quote.last,
                quote.spread_bps,
                quote.quote_age_sec,
                quote.quote_book_state,
                quote.quote_ts_utc,
                quote.natr_pct,
                quote.ssr_active,
                quote.shortable,
                quote.easy_to_borrow,
                quote.htb_borrow_bps,
            ],
        )

    def upsert_forward_sip_bars(self, bars: Sequence[ForwardSipBar]) -> int:
        inserted = 0
        for bar in bars:
            assert_not_sealed_holdout(bar.bar_open_ts_utc, context="store.bar.bar_open_ts_utc")
            before_row = self._con.execute(
                "SELECT 1 FROM alert_forward_sip_bars WHERE symbol = ? AND bar_open_ts_utc = ?",
                [bar.symbol, bar.bar_open_ts_utc],
            ).fetchone()
            self._con.execute(
                """
                INSERT INTO alert_forward_sip_bars (
                    symbol, bar_open_ts_utc, bar_interval_sec, open, high, low, close,
                    volume, vwap, exit_bid, exit_ask, exit_spread_bps, feed, attested
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT (symbol, bar_open_ts_utc) DO UPDATE SET
                    exit_bid = COALESCE(alert_forward_sip_bars.exit_bid, EXCLUDED.exit_bid),
                    exit_ask = COALESCE(alert_forward_sip_bars.exit_ask, EXCLUDED.exit_ask),
                    exit_spread_bps = COALESCE(
                        alert_forward_sip_bars.exit_spread_bps, EXCLUDED.exit_spread_bps
                    )
                WHERE alert_forward_sip_bars.exit_bid IS NULL
                  AND alert_forward_sip_bars.exit_ask IS NULL
                  AND EXCLUDED.exit_bid IS NOT NULL
                  AND EXCLUDED.exit_ask IS NOT NULL
                """,
                [
                    bar.symbol,
                    bar.bar_open_ts_utc,
                    bar.bar_interval_sec,
                    bar.open,
                    bar.high,
                    bar.low,
                    bar.close,
                    bar.volume,
                    bar.vwap,
                    bar.exit_bid,
                    bar.exit_ask,
                    bar.exit_spread_bps,
                    bar.feed,
                    bar.attested,
                ],
            )
            if before_row is None:
                inserted += 1
        return inserted

    def upsert_sip_outcome(self, outcome: SipHorizonOutcomeRecord) -> None:
        """Advance ``PENDING_MATURITY`` to terminal state; terminal rows are strictly immutable."""
        assert_not_sealed_holdout(outcome.graded_at, context="store.outcome.graded_at")
        self._con.execute(
            """
            INSERT INTO alert_sip_outcomes (
                event_id, horizon, maturity_state, bars_evaluated, expected_bars,
                fwd_return_bps, mfe_bps, mae_bps, eff_spread_bps, borrow_cost_bps,
                net_return_bps, execution_state, unfilled_collar_exposure,
                ffill_no_trade, classification, graded_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT (event_id, horizon) DO UPDATE SET
                maturity_state = EXCLUDED.maturity_state,
                bars_evaluated = EXCLUDED.bars_evaluated,
                expected_bars = EXCLUDED.expected_bars,
                fwd_return_bps = EXCLUDED.fwd_return_bps,
                mfe_bps = EXCLUDED.mfe_bps,
                mae_bps = EXCLUDED.mae_bps,
                eff_spread_bps = EXCLUDED.eff_spread_bps,
                borrow_cost_bps = EXCLUDED.borrow_cost_bps,
                net_return_bps = EXCLUDED.net_return_bps,
                execution_state = EXCLUDED.execution_state,
                unfilled_collar_exposure = EXCLUDED.unfilled_collar_exposure,
                ffill_no_trade = EXCLUDED.ffill_no_trade,
                classification = EXCLUDED.classification,
                graded_at = EXCLUDED.graded_at
            WHERE alert_sip_outcomes.maturity_state = 'PENDING_MATURITY'
            """,
            [
                outcome.event_id,
                outcome.horizon,
                outcome.maturity_state,
                outcome.bars_evaluated,
                outcome.expected_bars,
                outcome.fwd_return_bps,
                outcome.mfe_bps,
                outcome.mae_bps,
                outcome.eff_spread_bps,
                outcome.borrow_cost_bps,
                outcome.net_return_bps,
                outcome.execution_state,
                outcome.unfilled_collar_exposure,
                outcome.ffill_no_trade,
                outcome.classification,
                outcome.graded_at,
            ],
        )

    def _query_to_polars(self, sql: str) -> pl.DataFrame:
        cur = self._con.execute(sql)
        cols = [desc[0] for desc in (cur.description or ())]
        rows = cur.fetchall()
        if not rows:
            return pl.DataFrame({c: [] for c in cols})
        return pl.DataFrame(rows, schema=cols, orient="row")

    def mirror_to_parquet(self, parquet_root: Path) -> dict[str, list[Path]]:
        """Atomically mirror all 4 tables to ``<table>/date=.../source=.../part.parquet``."""
        root = Path(parquet_root)
        mirrored: dict[str, list[Path]] = {
            "alert_events_canonical": [],
            "alert_entry_sip_quotes": [],
            "alert_forward_sip_bars": [],
            "alert_sip_outcomes": [],
        }

        events_df = self._query_to_polars(
            """
            SELECT * FROM alert_events_canonical
            WHERE NOT (
                CAST(fired_at_utc AT TIME ZONE 'UTC' AS DATE)
                    BETWEEN DATE '2026-10-02' AND DATE '2026-10-15'
                OR CAST(fired_at_utc AT TIME ZONE 'America/New_York' AS DATE)
                    BETWEEN DATE '2026-10-02' AND DATE '2026-10-15'
            )
            """
        )
        if events_df.height > 0:
            mirrored["alert_events_canonical"] = _write_partitioned_parquet(
                events_df,
                table_dir=root / "alert_events_canonical",
                ts_col="fired_at_utc",
                source_col="source",
            )

        quotes_df = self._query_to_polars(
            """
            SELECT q.*, e.fired_at_utc AS _part_ts, e.source AS _part_source
            FROM alert_entry_sip_quotes q
            JOIN alert_events_canonical e ON q.event_id = e.event_id
            WHERE NOT (
                CAST(e.fired_at_utc AT TIME ZONE 'UTC' AS DATE)
                    BETWEEN DATE '2026-10-02' AND DATE '2026-10-15'
                OR CAST(e.fired_at_utc AT TIME ZONE 'America/New_York' AS DATE)
                    BETWEEN DATE '2026-10-02' AND DATE '2026-10-15'
            )
            """
        )
        if quotes_df.height > 0:
            mirrored["alert_entry_sip_quotes"] = _write_partitioned_parquet(
                quotes_df,
                table_dir=root / "alert_entry_sip_quotes",
                ts_col="_part_ts",
                source_col="_part_source",
                drop_helper_cols=("_part_ts", "_part_source"),
            )

        bars_df = self._query_to_polars(
            """
            SELECT * FROM alert_forward_sip_bars
            WHERE NOT (
                CAST(bar_open_ts_utc AT TIME ZONE 'UTC' AS DATE)
                    BETWEEN DATE '2026-10-02' AND DATE '2026-10-15'
                OR CAST(bar_open_ts_utc AT TIME ZONE 'America/New_York' AS DATE)
                    BETWEEN DATE '2026-10-02' AND DATE '2026-10-15'
            )
            """
        )
        if bars_df.height > 0:
            mirrored["alert_forward_sip_bars"] = _write_partitioned_parquet(
                bars_df,
                table_dir=root / "alert_forward_sip_bars",
                ts_col="bar_open_ts_utc",
                source_col="feed",
            )

        outcomes_df = self._query_to_polars(
            """
            SELECT o.*, e.fired_at_utc AS _part_ts, e.source AS _part_source
            FROM alert_sip_outcomes o
            JOIN alert_events_canonical e ON o.event_id = e.event_id
            WHERE NOT (
                CAST(e.fired_at_utc AT TIME ZONE 'UTC' AS DATE)
                    BETWEEN DATE '2026-10-02' AND DATE '2026-10-15'
                OR CAST(e.fired_at_utc AT TIME ZONE 'America/New_York' AS DATE)
                    BETWEEN DATE '2026-10-02' AND DATE '2026-10-15'
            )
            """
        )
        if outcomes_df.height > 0:
            mirrored["alert_sip_outcomes"] = _write_partitioned_parquet(
                outcomes_df,
                table_dir=root / "alert_sip_outcomes",
                ts_col="_part_ts",
                source_col="_part_source",
                drop_helper_cols=("_part_ts", "_part_source"),
            )

        return mirrored


def _atomic_write_parquet(df: pl.DataFrame, target_path: Path) -> Path:
    target_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(target_path.parent), suffix=".tmp")
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        df.write_parquet(tmp_path)
        os.replace(tmp_path, target_path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise
    return target_path


def _write_partitioned_parquet(
    df: pl.DataFrame,
    *,
    table_dir: Path,
    ts_col: str,
    source_col: str,
    drop_helper_cols: Sequence[str] = (),
) -> list[Path]:
    enriched = df.with_columns(
        pl.col(ts_col).dt.convert_time_zone("UTC").dt.strftime("%Y-%m-%d").alias("_part_date")
    )
    paths: list[Path] = []
    for (part_date, part_src), sub in enriched.group_by(
        ["_part_date", source_col], maintain_order=True
    ):
        safe_date = _sanitize_partition_value(part_date, field_name="date")
        safe_src = _sanitize_partition_value(part_src, field_name="source")
        out_df = sub.drop(["_part_date", *drop_helper_cols])
        final_path = table_dir / f"date={safe_date}" / f"source={safe_src}" / "part.parquet"
        paths.append(_atomic_write_parquet(out_df, final_path))
    return paths


# ---------------------------------------------------------------------------
# P0-5: Real NBBO Spread / Borrow / HTB / SSR Eligibility & Cost Model
# ---------------------------------------------------------------------------


def validate_short_eligibility(
    *,
    shortable: bool | None,
    ssr_active: bool | None,
    easy_to_borrow: bool | None,
    htb_borrow_bps: Decimal | None,
    session: SipSessionName = "RTH",
    venue: Literal["ALPACA", "IBKR"] = "ALPACA",
) -> Decimal:
    """Validate SHORT eligibility fail-closed; return verified annualized ``htb_borrow_bps``."""
    if venue == "ALPACA" and session == "OVERNIGHT":
        raise ShortEligibilityError(
            "ALPACA_OVERNIGHT_SHORT_UNSUPPORTED: short entries refused during OVERNIGHT on ALPACA"
        )
    if shortable is None:
        raise ShortEligibilityError("SHORT_ELIGIBILITY_UNKNOWN: shortable flag is missing")
    if type(shortable) is not bool:
        raise ShortEligibilityError(
            f"SHORT_ELIGIBILITY_INVALID_TYPE: shortable must be strict bool, "
            f"got {type(shortable).__name__}"
        )
    if shortable is False:
        raise ShortEligibilityError("SHORT_REJECTED_NON_SHORTABLE: asset is not shortable")
    if ssr_active is None:
        raise ShortEligibilityError("SHORT_ELIGIBILITY_UNKNOWN: ssr_active flag is missing")
    if type(ssr_active) is not bool:
        raise ShortEligibilityError(
            f"SHORT_ELIGIBILITY_INVALID_TYPE: ssr_active must be strict bool, "
            f"got {type(ssr_active).__name__}"
        )
    if ssr_active is True:
        raise ShortEligibilityError("SHORT_REJECTED_SSR_ACTIVE: SEC Reg SHO Rule 201 SSR is active")
    if easy_to_borrow is not None and type(easy_to_borrow) is not bool:
        raise ShortEligibilityError(
            f"SHORT_ELIGIBILITY_INVALID_TYPE: easy_to_borrow must be strict bool or None, "
            f"got {type(easy_to_borrow).__name__}"
        )
    if venue == "ALPACA" and easy_to_borrow is not True:
        raise ShortEligibilityError(
            "ALPACA_SHORT_REQUIRES_EASY_TO_BORROW: "
            "HTB or unknown-ETB short opening is unsupported on ALPACA (route IBKR)"
        )
    if htb_borrow_bps is None:
        reason = (
            "SHORT_REJECTED_MISSING_HTB_BORROW_RATE"
            if easy_to_borrow is False
            else "SHORT_REJECTED_MISSING_BORROW_RATE"
        )
        raise ShortEligibilityError(f"{reason}: explicit htb_borrow_bps is required")
    return _parse_decimal(htb_borrow_bps, field_name="htb_borrow_bps", non_negative=True)


class RealizedExecutionCosts(BaseModel):
    """Exact ``Decimal`` execution cost breakdown with zero hardcoded fallbacks."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    entry_spread_bps: Decimal
    exit_spread_bps: Decimal
    spread_cost_bps: Decimal
    borrow_cost_bps: Decimal
    venue_fee_bps: Decimal
    total_cost_bps: Decimal
    natr_pct: Decimal


def compute_realized_execution_costs(
    *,
    side: AlertSide,
    entry_quote: NbboQuote,
    exit_quote: NbboQuote,
    holding_seconds: Decimal,
    natr_pct: Decimal,
    shortable: bool | None = None,
    ssr_active: bool | None = None,
    easy_to_borrow: bool | None = None,
    htb_borrow_bps: Decimal | None = None,
    venue_fee_bps_per_side: Decimal = _ZERO,
    session: SipSessionName = "RTH",
    venue: Literal["ALPACA", "IBKR"] = "ALPACA",
) -> RealizedExecutionCosts:
    """Compute real NBBO spread + annualized HTB borrow drag; fail closed on non-shortable/SSR."""
    if side not in ("LONG", "SHORT"):
        raise ValueError(f"Unsupported side {side!r}; expected LONG or SHORT")
    if not isinstance(entry_quote, NbboQuote):
        raise ValueError("entry_quote must be a validated NbboQuote (zero 5bp fallback)")
    if not isinstance(exit_quote, NbboQuote):
        raise ValueError("exit_quote must be a validated NbboQuote (zero 5bp fallback)")

    hold_sec = _parse_decimal(holding_seconds, field_name="holding_seconds", non_negative=True)
    natr_dec = _validate_natr_fractional(natr_pct)
    fee_per_side = _parse_decimal(
        venue_fee_bps_per_side, field_name="venue_fee_bps_per_side", non_negative=True
    )

    if side == "SHORT":
        annual_borrow = validate_short_eligibility(
            shortable=shortable,
            ssr_active=ssr_active,
            easy_to_borrow=easy_to_borrow,
            htb_borrow_bps=htb_borrow_bps,
            session=session,
            venue=venue,
        )
        with localcontext() as ctx:
            ctx.prec = max(ctx.prec, 50)
            borrow_cost = (annual_borrow * hold_sec) / SECONDS_PER_CALENDAR_YEAR
    else:
        borrow_cost = _ZERO

    with localcontext() as ctx:
        ctx.prec = max(ctx.prec, 50)
        entry_sp = entry_quote.spread_bps
        exit_sp = exit_quote.spread_bps
        spread_cost = (entry_sp + exit_sp) / _TWO
        venue_fee_rt = _TWO * fee_per_side
        total_cost = spread_cost + borrow_cost + venue_fee_rt

    return RealizedExecutionCosts(
        entry_spread_bps=entry_sp,
        exit_spread_bps=exit_sp,
        spread_cost_bps=spread_cost,
        borrow_cost_bps=borrow_cost,
        venue_fee_bps=venue_fee_rt,
        total_cost_bps=total_cost,
        natr_pct=natr_dec,
    )


def is_stressed_lossless_breakeven(lock_gross_bps: Decimal, total_cost_bps: Decimal) -> bool:
    """Return ``True`` iff lock proceeds remain strictly positive after all observed costs."""
    gross = _parse_decimal(lock_gross_bps, field_name="lock_gross_bps")
    costs = _parse_decimal(total_cost_bps, field_name="total_cost_bps", non_negative=True)
    return (gross - costs) > _ZERO


# ---------------------------------------------------------------------------
# P0-2: Collared STOP_LIMIT Non-Fill & Strict Integer-Qty Tranche Execution
# ---------------------------------------------------------------------------


class IntegerTrancheAllocation(BaseModel):
    """Exact integer share allocation across exit tranches (zero fractional phantom shares)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    total_qty: int = Field(ge=1)
    tranche_shares: tuple[int, ...]
    partial_tp_shares: int = Field(ge=0)
    runner_shares: int = Field(ge=1)
    tranche_mode: Literal["MULTI_TRANCHE_INTEGER", "SINGLE_TRANCHE_QTY_FLOOR"]
    fractional_shares_eliminated: bool


def allocate_integer_tranches(
    qty: int,
    tranche_fractions: Sequence[Decimal],
    *,
    single_share_policy: SingleSharePolicy = "SINGLE_TRANCHE",
) -> IntegerTrancheAllocation:
    """Allocate integer share quantities via floor rounding; never emit fractional shares."""
    if isinstance(qty, bool) or not isinstance(qty, int) or qty < 1:
        raise IntegerShareAllocationError(
            f"qty must be a strictly positive int >= 1 (no bool/float/fraction), got {qty!r}"
        )
    if not tranche_fractions:
        raise IntegerShareAllocationError("tranche_fractions must be non-empty")

    fracs = [
        _parse_decimal(f, field_name="tranche_fraction", strictly_positive=True)
        for f in tranche_fractions
    ]
    total_frac = sum(fracs, _ZERO)
    if (total_frac - _ONE).copy_abs() > Decimal("1e-9"):
        raise IntegerShareAllocationError(f"tranche_fractions must sum to 1.0, got {total_frac!r}")

    if len(fracs) == 1:
        return IntegerTrancheAllocation(
            total_qty=qty,
            tranche_shares=(qty,),
            partial_tp_shares=0,
            runner_shares=qty,
            tranche_mode="SINGLE_TRANCHE_QTY_FLOOR",
            fractional_shares_eliminated=False,
        )

    partial_floors = [
        int((Decimal(qty) * frac).to_integral_value(rounding=ROUND_FLOOR)) for frac in fracs[:-1]
    ]
    partial_sum = sum(partial_floors)
    runner = qty - partial_sum

    if any(sh < 1 for sh in partial_floors) or runner < 1:
        if single_share_policy == "FAIL_CLOSED":
            raise IntegerShareAllocationError(
                f"qty={qty} cannot be split across {len(fracs)} integer tranches {fracs!r} "
                "without fractional phantom fills"
            )
        return IntegerTrancheAllocation(
            total_qty=qty,
            tranche_shares=(qty,),
            partial_tp_shares=0,
            runner_shares=qty,
            tranche_mode="SINGLE_TRANCHE_QTY_FLOOR",
            fractional_shares_eliminated=True,
        )

    tranches = (*partial_floors, runner)
    if sum(tranches) != qty:
        raise IntegerShareAllocationError(
            f"Integer tranche conservation invariant failed: sum({tranches}) != {qty}"
        )
    return IntegerTrancheAllocation(
        total_qty=qty,
        tranche_shares=tranches,
        partial_tp_shares=partial_sum,
        runner_shares=runner,
        tranche_mode="MULTI_TRANCHE_INTEGER",
        fractional_shares_eliminated=False,
    )


def resolve_stop_limit_collar_bps(
    session: SipSessionName,
    track: TrackId,
    *,
    order_mode: Literal["AUTO", "STOP_MARKET", "STOP_LIMIT"] = "AUTO",
) -> tuple[Literal["STOP_MARKET", "STOP_LIMIT"], Decimal]:
    """Resolve unified session + track stop order mode and ``STOP_LIMIT`` collar width (bps)."""
    sess = _normalize_session_name(session)
    if isinstance(track, bool) or track not in (1, 2):
        raise ValueError(f"track must be 1 or 2, got {track!r}")
    track_collar = TRACK_1_STOP_LIMIT_COLLAR_BPS if track == 1 else TRACK_2_STOP_LIMIT_COLLAR_BPS
    prof = _eng.get_session_protection_profile(sess)

    if order_mode == "STOP_MARKET":
        if sess != "RTH":
            raise ValueError(f"STOP_MARKET is prohibited outside RTH (session={sess})")
        return "STOP_MARKET", _ZERO
    if order_mode == "STOP_LIMIT":
        return "STOP_LIMIT", max(track_collar, prof.limit_collar_bps)
    if sess == "RTH":
        return "STOP_MARKET", _ZERO
    return "STOP_LIMIT", max(track_collar, prof.limit_collar_bps)


class CollaredStopExecutionResult(BaseModel):
    """Exact outcome of session-faithful collared ``STOP_LIMIT`` & integer-qty simulation."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    symbol: str
    side: AlertSide
    track: TrackId
    session: SipSessionName
    session_crossed: bool = False
    order_mode: Literal["STOP_MARKET", "STOP_LIMIT"]
    collar_bps: Decimal
    entry_price: Decimal
    effective_initial_stop: Decimal
    final_active_stop: Decimal
    stop_limit_price: Decimal | None
    execution_state: ExecutionState
    unfilled_collar_exposure: bool
    was_unfilled_collar_exposure: bool
    unfilled_collar_bars_count: int
    filled_exit_price: Decimal | None
    mark_to_market_exit_price: Decimal
    exit_ts_utc: datetime
    holding_seconds: Decimal
    qty: int
    tranche_shares: tuple[int, ...]
    tranche_mode: Literal["MULTI_TRANCHE_INTEGER", "SINGLE_TRANCHE_QTY_FLOOR"]
    gross_return_bps: Decimal
    spread_cost_bps: Decimal
    borrow_cost_bps: Decimal
    venue_fee_bps: Decimal
    total_cost_bps: Decimal
    net_return_bps: Decimal
    mfe_bps: Decimal
    mae_bps: Decimal
    max_r_lock_tier: int
    stressed_lossless_be_verified: bool
    paper_only: Literal[True] = PAPER_ONLY
    live_execution_enabled: Literal[False] = LIVE_EXECUTION_ENABLED
    order_eligible: Literal[False] = ORDER_ELIGIBLE
    semi_auto_confirmed: Literal[False] = SEMI_AUTO_CONFIRMED
    mac_broker_ports: Literal[0] = MAC_BROKER_PORTS


def simulate_collared_stop_execution(
    *,
    symbol: str,
    side: AlertSide,
    track: TrackId,
    session: SipSessionName,
    entry_price: Decimal,
    stop_price: Decimal | None,
    qty: int,
    forward_bars: Sequence[ForwardSipBar],
    entry_quote: NbboQuote,
    natr_pct: Decimal,
    alert_ts_utc: datetime | None = None,
    exit_quote_override: NbboQuote | None = None,
    horizon_exit_quote: NbboQuote | None = None,
    horizon_end_ts_utc: datetime | None = None,
    exit_quote_resolver: Callable[[str, datetime], NbboQuote | None] | None = None,
    tranche_fractions: Sequence[Decimal] = (Decimal("0.50"), Decimal("0.50")),
    single_share_policy: SingleSharePolicy = "SINGLE_TRANCHE",
    order_mode: Literal["AUTO", "STOP_MARKET", "STOP_LIMIT"] = "AUTO",
    shortable: bool | None = None,
    ssr_active: bool | None = None,
    easy_to_borrow: bool | None = None,
    htb_borrow_bps: Decimal | None = None,
    venue_fee_bps_per_side: Decimal = _ZERO,
    venue: Literal["ALPACA", "IBKR"] = "ALPACA",
) -> CollaredStopExecutionResult:
    """Simulate session-faithful collared ``STOP_LIMIT`` non-fill, cost-aware ratchet & int qty."""
    verify_risk_kernel_sha256()
    sym = _clean_symbol(symbol)
    if side not in ("LONG", "SHORT"):
        raise ValueError(f"Unsupported side {side!r}; expected LONG or SHORT")
    sess = _normalize_session_name(session)
    entry_dec = _parse_decimal(entry_price, field_name="entry_price", strictly_positive=True)
    natr_dec = _validate_natr_fractional(natr_pct)
    fee_per_side = _parse_decimal(
        venue_fee_bps_per_side, field_name="venue_fee_bps_per_side", non_negative=True
    )

    # P0-2: Enforce integer share floors (no fractional phantom splits)
    alloc = allocate_integer_tranches(
        qty, tranche_fractions, single_share_policy=single_share_policy
    )

    if not forward_bars:
        raise ValueError("forward_bars must be non-empty for collared stop simulation")
    ordered_bars = sorted(forward_bars, key=lambda b: b.bar_open_ts_utc)
    start_ts_for_hold = (
        assert_not_sealed_holdout(alert_ts_utc, context="sim.alert_ts_utc")
        if alert_ts_utc is not None
        else ordered_bars[0].bar_open_ts_utc
    )
    horizon_end_dt = (
        assert_not_sealed_holdout(horizon_end_ts_utc, context="sim.horizon_end_ts_utc")
        if horizon_end_ts_utc is not None
        else None
    )
    if (
        horizon_end_dt is not None
        and alert_ts_utc is not None
        and horizon_end_dt < start_ts_for_hold
    ):
        raise ValueError(
            f"horizon_end_ts_utc ({horizon_end_dt.isoformat()}) precedes "
            f"alert_ts_utc ({start_ts_for_hold.isoformat()})"
        )
    seen_ts: set[datetime] = set()
    bar_sessions: list[SipSessionName] = []
    for b in ordered_bars:
        if b.symbol != sym:
            raise ValueError(f"Mismatched bar symbol {b.symbol!r} for {sym!r}")
        if not b.attested:
            raise ValueError(f"Unattested forward bar refused: {b.symbol} {b.bar_open_ts_utc}")
        if b.bar_open_ts_utc in seen_ts:
            raise ValueError(f"Duplicate forward bar timestamp: {b.bar_open_ts_utc.isoformat()}")
        if alert_ts_utc is not None and b.bar_open_ts_utc < start_ts_for_hold:
            raise ValueError(
                f"Pre-alert forward bar refused: bar_open_ts_utc ({b.bar_open_ts_utc.isoformat()}) "
                f"< alert_ts_utc ({start_ts_for_hold.isoformat()})"
            )
        if horizon_end_dt is not None and b.bar_close_ts_utc > horizon_end_dt:
            raise ValueError(
                f"Post-horizon forward bar refused: bar_close_ts_utc "
                f"({b.bar_close_ts_utc.isoformat()}) > horizon_end_ts_utc "
                f"({horizon_end_dt.isoformat()})"
            )
        raw_bar_sess = _eng.classify_us_equity_session_et(_utc_to_epoch_ns(b.bar_open_ts_utc))
        if raw_bar_sess == "CLOSED":
            raise ValueError(
                f"Forward bar at {b.bar_open_ts_utc.isoformat()} falls in CLOSED market session"
            )
        bar_sessions.append(raw_bar_sess)
        seen_ts.add(b.bar_open_ts_utc)

    distinct_sessions: set[SipSessionName] = {sess, *bar_sessions}
    session_crossed = len(distinct_sessions) > 1
    if order_mode == "STOP_MARKET" and any(s != "RTH" for s in distinct_sessions):
        raise ValueError(
            "STOP_MARKET is prohibited when horizon bars enter extended/overnight sessions "
            f"(sessions={sorted(distinct_sessions)})"
        )

    # P0-5: Validate SHORT eligibility upfront (fail closed on non-shortable / SSR / HTB-on-Alpaca)
    annual_borrow_bps = _ZERO
    if side == "SHORT":
        annual_borrow_bps = validate_short_eligibility(
            shortable=shortable,
            ssr_active=ssr_active,
            easy_to_borrow=easy_to_borrow,
            htb_borrow_bps=htb_borrow_bps,
            session=sess,
            venue=venue,
        )

    # Session cap & initial hard stop delegated directly to immutable risk.py + engine.py;
    # across session-crossing horizons use the strictest initial_max_loss_pct across all sessions.
    strictest_loss_pct = min(
        _eng.get_session_protection_profile(s).initial_max_loss_pct for s in distinct_sessions
    )
    eff_cap = min(_risk.MAX_STOP_LOSS_PCT, strictest_loss_pct)
    hard_stop = _risk.compute_capped_stop_price(entry_dec, side, max_loss_pct=eff_cap)
    if stop_price is not None:
        raw_stop = _parse_decimal(stop_price, field_name="stop_price", strictly_positive=True)
        if side == "LONG" and raw_stop >= entry_dec:
            raise ValueError(
                f"LONG stop_price ({raw_stop}) must be strictly below entry ({entry_dec})"
            )
        if side == "SHORT" and raw_stop <= entry_dec:
            raise ValueError(
                f"SHORT stop_price ({raw_stop}) must be strictly above entry ({entry_dec})"
            )
        q_stop = _risk.quantize_rule_612(raw_stop, side=side, is_stop=True)
        effective_initial_stop = (
            max(q_stop, hard_stop) if side == "LONG" else min(q_stop, hard_stop)
        )
    else:
        effective_initial_stop = hard_stop

    # Resolve per-bar order mode/collar and window-wide fallback mode/collar (P1-4 + P2 #10).
    # Resting extended/overnight STOP_LIMIT orders remain STOP_LIMIT across PRE->RTH open gaps.
    base_mode, base_collar = resolve_stop_limit_collar_bps(sess, track, order_mode=order_mode)
    per_bar_modes: list[tuple[Literal["STOP_MARKET", "STOP_LIMIT"], Decimal]] = []
    for bs in bar_sessions:
        raw_bm, raw_bc = resolve_stop_limit_collar_bps(bs, track, order_mode=order_mode)
        if sess != "RTH":
            per_bar_modes.append(("STOP_LIMIT", max(base_collar, raw_bc)))
        else:
            per_bar_modes.append((raw_bm, raw_bc))
    if any(m == "STOP_LIMIT" for m, _ in per_bar_modes) or sess != "RTH":
        window_order_mode: Literal["STOP_MARKET", "STOP_LIMIT"] = "STOP_LIMIT"
        window_collar_bps = max([base_collar, *(c for _, c in per_bar_modes)])
    else:
        window_order_mode, window_collar_bps = base_mode, base_collar
    eff_order_mode: Literal["STOP_MARKET", "STOP_LIMIT"] = window_order_mode
    collar_bps: Decimal = window_collar_bps

    # Wire real observed spread + fee + expected borrow into engine.py's per-side ratchet cost!
    # engine.py:1032 computes fee_buf = (cost_bps * 2 + 2) / 10000, so passing
    # (entry_spread_bps / 2) + venue_fee_bps_per_side + (window_borrow / 2) ensures BE clears
    # real observed spread + fees + borrow (fixing P1-11).
    est_end_ts = (
        min(ordered_bars[-1].bar_close_ts_utc, horizon_end_dt)
        if horizon_end_dt is not None
        else ordered_bars[-1].bar_close_ts_utc
    )
    est_window_sec = max(_ZERO, _decimal_elapsed_seconds(start_ts_for_hold, est_end_ts))
    with localcontext() as ctx:
        ctx.prec = max(ctx.prec, 50)
        est_borrow_bps = (annual_borrow_bps * est_window_sec) / SECONDS_PER_CALENDAR_YEAR
        ratchet_cost_bps_per_side = (
            (entry_quote.spread_bps / _TWO) + fee_per_side + (est_borrow_bps / _TWO)
        )

    is_long = side == "LONG"
    current_stop = effective_initial_stop
    favorable_extreme = entry_dec
    max_tier = 0
    mfe_bps = _ZERO
    mae_bps = _ZERO

    state: ExecutionState = "WORKING"
    active_limit_px: Decimal | None = None
    unfilled_bars = 0
    was_unfilled = False
    filled_exit_px: Decimal | None = None
    exit_bar: ForwardSipBar = ordered_bars[-1]

    for bar, bar_sess, (bar_mode, bar_collar_bps) in zip(
        ordered_bars, bar_sessions, per_bar_modes, strict=True
    ):
        bar_prof = _eng.get_session_protection_profile(bar_sess)
        bar_collar_pct = bar_collar_bps / _BPS_MULT
        if state == "UNFILLED_COLLAR_EXPOSURE":
            if active_limit_px is None:
                raise RuntimeError("UNFILLED_COLLAR_EXPOSURE reached without active_limit_px")
            fillable_recovery = (
                (bar.high >= active_limit_px) if is_long else (bar.low <= active_limit_px)
            )
            if fillable_recovery:
                state = "FILLED_STOP_LIMIT"
                filled_exit_px = active_limit_px
                exit_bar = bar
                exit_adv = min(_ZERO, _signed_return_bps(entry_dec, filled_exit_px, side))
                mae_bps = min(mae_bps, exit_adv)
                break
            adv_px = bar.low if is_long else bar.high
            mae_bps = min(mae_bps, min(_ZERO, _signed_return_bps(entry_dec, adv_px, side)))
            unfilled_bars += 1
            exit_bar = bar
            continue

        # Conservative adverse-first stop trigger check against stop active at bar open
        triggered = (bar.low <= current_stop) if is_long else (bar.high >= current_stop)
        if triggered:
            eff_order_mode = bar_mode
            collar_bps = bar_collar_bps
            if bar_mode == "STOP_MARKET":
                state = "FILLED_STOP_MARKET"
                filled_exit_px = (
                    min(bar.open, current_stop) if is_long else max(bar.open, current_stop)
                )
                exit_bar = bar
                mae_bps = min(
                    mae_bps, min(_ZERO, _signed_return_bps(entry_dec, filled_exit_px, side))
                )
                break

            active_limit_px = _eng.compute_collared_limit_price(current_stop, side, bar_collar_pct)
            if is_long:
                if bar.open >= active_limit_px:
                    state = "FILLED_STOP_LIMIT"
                    filled_exit_px = max(active_limit_px, min(bar.open, current_stop))
                    exit_bar = bar
                    mae_bps = min(
                        mae_bps, min(_ZERO, _signed_return_bps(entry_dec, filled_exit_px, side))
                    )
                    break
                if bar.high >= active_limit_px:
                    state = "FILLED_STOP_LIMIT"
                    filled_exit_px = active_limit_px
                    exit_bar = bar
                    mae_bps = min(
                        mae_bps, min(_ZERO, _signed_return_bps(entry_dec, filled_exit_px, side))
                    )
                    break
                state = "UNFILLED_COLLAR_EXPOSURE"
                was_unfilled = True
                unfilled_bars += 1
                exit_bar = bar
                mae_bps = min(mae_bps, min(_ZERO, _signed_return_bps(entry_dec, bar.low, side)))
                continue

            if bar.open <= active_limit_px:
                state = "FILLED_STOP_LIMIT"
                filled_exit_px = min(active_limit_px, max(bar.open, current_stop))
                exit_bar = bar
                mae_bps = min(
                    mae_bps, min(_ZERO, _signed_return_bps(entry_dec, filled_exit_px, side))
                )
                break
            if bar.low <= active_limit_px:
                state = "FILLED_STOP_LIMIT"
                filled_exit_px = active_limit_px
                exit_bar = bar
                mae_bps = min(
                    mae_bps, min(_ZERO, _signed_return_bps(entry_dec, filled_exit_px, side))
                )
                break
            state = "UNFILLED_COLLAR_EXPOSURE"
            was_unfilled = True
            unfilled_bars += 1
            exit_bar = bar
            mae_bps = min(mae_bps, min(_ZERO, _signed_return_bps(entry_dec, bar.high, side)))
            continue

        # Bar survived current_stop: update pre-exit MFE/MAE & ratchet stop for bar t+1
        fav_px = bar.high if is_long else bar.low
        adv_px = bar.low if is_long else bar.high
        mfe_bps = max(mfe_bps, max(_ZERO, _signed_return_bps(entry_dec, fav_px, side)))
        mae_bps = min(mae_bps, min(_ZERO, _signed_return_bps(entry_dec, adv_px, side)))

        favorable_extreme = (
            max(favorable_extreme, fav_px) if is_long else min(favorable_extreme, fav_px)
        )
        new_stop, tier, _ = _eng.compute_progressive_trailing_stop(
            entry_price=entry_dec,
            side=side,
            favorable_extreme=favorable_extreme,
            current_stop=current_stop,
            profile=bar_prof,
            cost_bps_per_side=ratchet_cost_bps_per_side,
            natr_pct=natr_dec,
            initial_stop=effective_initial_stop,
        )
        # Local monotonic clamp ensures stop can never loosen
        current_stop = max(current_stop, new_stop) if is_long else min(current_stop, new_stop)
        if tier > max_tier:
            max_tier = tier

    if state == "WORKING":
        state = "HELD_TO_HORIZON"
        exit_bar = ordered_bars[-1]

    # Horizon-end ffill quote applies ONLY at horizon end (never mid-window stop fills)
    held_to_end = state in ("HELD_TO_HORIZON", "UNFILLED_COLLAR_EXPOSURE")
    if held_to_end and horizon_exit_quote is not None:
        mtm_exit_px = horizon_exit_quote.mid
        exit_quote: NbboQuote | None = horizon_exit_quote
        exit_ts_utc = horizon_end_dt if horizon_end_dt is not None else exit_bar.bar_close_ts_utc
    else:
        mtm_exit_px = filled_exit_px if filled_exit_px is not None else exit_bar.close
        exit_quote = exit_quote_override or exit_bar.to_exit_nbbo_quote()
        if exit_quote is None and exit_quote_resolver is not None:
            try:
                exit_quote = exit_quote_resolver(sym, exit_bar.bar_close_ts_utc)
            except SealedHoldoutViolationError:
                raise
            except ValueError:
                exit_quote = None
        exit_ts_utc = exit_bar.bar_close_ts_utc

    if exit_quote is None:
        raise MissingExitQuoteError(
            "Observed exit NBBO quote (exit_bid/exit_ask, exit_quote_override, or "
            "exit_quote_resolver) is required (zero hardcoded 5bp fallback)"
        )

    if exit_ts_utc < start_ts_for_hold:
        raise ValueError(
            f"Simulated exit_ts_utc ({exit_ts_utc.isoformat()}) precedes "
            f"alert_ts_utc ({start_ts_for_hold.isoformat()})"
        )
    if horizon_end_dt is not None and exit_ts_utc > horizon_end_dt:
        raise ValueError(
            f"Simulated exit_ts_utc ({exit_ts_utc.isoformat()}) exceeds "
            f"horizon_end_ts_utc ({horizon_end_dt.isoformat()})"
        )
    holding_sec = _decimal_elapsed_seconds(start_ts_for_hold, exit_ts_utc)
    costs = compute_realized_execution_costs(
        side=side,
        entry_quote=entry_quote,
        exit_quote=exit_quote,
        holding_seconds=holding_sec,
        natr_pct=natr_dec,
        shortable=shortable,
        ssr_active=ssr_active,
        easy_to_borrow=easy_to_borrow,
        htb_borrow_bps=htb_borrow_bps,
        venue_fee_bps_per_side=fee_per_side,
        session=sess,
        venue=venue,
    )
    gross_bps = _signed_return_bps(entry_dec, mtm_exit_px, side)
    net_bps = gross_bps - costs.total_cost_bps
    lock_gross_bps = _signed_return_bps(entry_dec, current_stop, side)
    stressed_be_ok = max_tier >= 1 and is_stressed_lossless_breakeven(
        lock_gross_bps, costs.total_cost_bps
    )

    return CollaredStopExecutionResult(
        symbol=sym,
        side=side,
        track=track,
        session=sess,
        session_crossed=session_crossed,
        order_mode=eff_order_mode,
        collar_bps=collar_bps,
        entry_price=entry_dec,
        effective_initial_stop=effective_initial_stop,
        final_active_stop=current_stop,
        stop_limit_price=active_limit_px,
        execution_state=state,
        unfilled_collar_exposure=(state == "UNFILLED_COLLAR_EXPOSURE"),
        was_unfilled_collar_exposure=was_unfilled,
        unfilled_collar_bars_count=unfilled_bars,
        filled_exit_price=filled_exit_px,
        mark_to_market_exit_price=mtm_exit_px,
        exit_ts_utc=exit_ts_utc,
        holding_seconds=holding_sec,
        qty=alloc.total_qty,
        tranche_shares=alloc.tranche_shares,
        tranche_mode=alloc.tranche_mode,
        gross_return_bps=_q4(gross_bps),
        spread_cost_bps=_q4(costs.spread_cost_bps),
        borrow_cost_bps=_q4(costs.borrow_cost_bps),
        venue_fee_bps=_q4(costs.venue_fee_bps),
        total_cost_bps=_q4(costs.total_cost_bps),
        net_return_bps=_q4(net_bps),
        mfe_bps=_q4(mfe_bps),
        mae_bps=_q4(mae_bps),
        max_r_lock_tier=max_tier,
        stressed_lossless_be_verified=stressed_be_ok,
    )


# ---------------------------------------------------------------------------
# P0-1: Horizon Maturity State Machine & Forward Outcome Evaluator
# ---------------------------------------------------------------------------


def _compute_horizon_window(
    alert_dt: datetime, horizon: HorizonName
) -> tuple[datetime, datetime, datetime, int]:
    """Return ``(first_open, window_end_open, maturity_ts, expected_bars)`` for one horizon."""
    first_open = ceil_minute_utc(alert_dt)
    if horizon == "EOD":
        rth_close = compute_et_rth_close_utc(alert_dt)
        maturity_ts = rth_close + timedelta(seconds=60)
        window_end_open = rth_close
        expected_bars = (
            max(0, int((rth_close - first_open).total_seconds() // 60))
            if first_open < rth_close
            else 0
        )
    else:
        h_min = HORIZON_MINUTES_MAP[horizon]
        window_end_open = first_open + timedelta(minutes=h_min)
        maturity_ts = window_end_open + timedelta(seconds=60)
        expected_bars = h_min
    return first_open, window_end_open, maturity_ts, expected_bars


def _last_tradable_close_utc(first_open: datetime, window_end_open: datetime) -> datetime | None:
    """Return the latest minute close in ``(first_open, window_end_open]`` not in CLOSED."""
    if window_end_open <= first_open:
        return None
    cand = window_end_open
    while cand > first_open:
        inner = cand - timedelta(microseconds=1)
        if (
            not is_sealed_holdout_timestamp(inner)
            and _eng.classify_us_equity_session_et(_utc_to_epoch_ns(inner)) != "CLOSED"
        ):
            return cand
        cand -= timedelta(minutes=1)
    return None


def evaluate_horizon_outcome(
    *,
    event: CanonicalAlertEvent,
    entry_quote: EntrySipQuote | None,
    forward_bars: Sequence[ForwardSipBar],
    horizon: HorizonName,
    now_utc: datetime,
    capture_watermark_utc: datetime | None = None,
    shortfall_grace_sec: int = DEFAULT_SHORTFALL_GRACE_SEC,
    allow_ext_no_trade_ffill: bool = False,
    exit_quote_resolver: Callable[[str, datetime], NbboQuote | None] | None = None,
    venue_fee_bps_per_side: Decimal = _ZERO,
    venue: Literal["ALPACA", "IBKR"] = "ALPACA",
    qty: int = 1,
) -> SipHorizonOutcomeRecord:
    """Evaluate strict-causal SIP outcome: Lookahead -> Pending -> Shortfall -> Mature."""
    now_dt = assert_not_sealed_holdout(now_utc, context="outcome.now_utc")
    alert_dt = assert_not_sealed_holdout(event.fired_at_utc, context="outcome.alert_ts_utc")
    if capture_watermark_utc is not None:
        watermark_dt: datetime | None = assert_not_sealed_holdout(
            capture_watermark_utc, context="outcome.capture_watermark_utc"
        )
    else:
        watermark_dt = None
    if shortfall_grace_sec < 0:
        raise ValueError(f"shortfall_grace_sec must be >= 0, got {shortfall_grace_sec}")

    if entry_quote is not None and entry_quote.event_id != event.event_id:
        raise ValueError(
            f"Entry quote event_id ({entry_quote.event_id}) does not match "
            f"event.event_id ({event.event_id})"
        )

    sess = event.resolved_session
    first_open, window_end_open, maturity_ts, expected_bars = _compute_horizon_window(
        alert_dt, horizon
    )

    # 1. Real CAUSAL_LOOKAHEAD_REJECTED checked FIRST on already-observed quote & in-window bars
    recomputed_quote_age: Decimal | None = None
    if entry_quote is not None:
        if entry_quote.quote_book_state == "CAUSAL_LOOKAHEAD_REJECTED":
            return SipHorizonOutcomeRecord(
                event_id=event.event_id,
                horizon=horizon,
                maturity_state="CAUSAL_LOOKAHEAD_REJECTED",
                bars_evaluated=0,
                expected_bars=expected_bars,
                graded_at=now_dt,
            )
        if entry_quote.quote_ts_utc is not None:
            recomputed_quote_age = _decimal_elapsed_seconds(entry_quote.quote_ts_utc, alert_dt)
            if (
                entry_quote.quote_book_state != "CLOCK_SKEW_CLAMPED"
                and recomputed_quote_age < _ZERO
            ) or recomputed_quote_age < -DEFAULT_LIVE_CLOCK_SKEW_SEC:
                return SipHorizonOutcomeRecord(
                    event_id=event.event_id,
                    horizon=horizon,
                    maturity_state="CAUSAL_LOOKAHEAD_REJECTED",
                    bars_evaluated=0,
                    expected_bars=expected_bars,
                    graded_at=now_dt,
                )

    # Filter shared-store bars outside [first_open, window_end_open) cleanly; any unclosed bar
    # inside [first_open, window_end_open) implies now_dt < maturity_ts (e.g. sweep/capture race)
    # and returns right-censored PENDING_MATURITY instead of sealing terminal lookahead (R4 P1-2)!
    sym_bars = [b for b in forward_bars if b.symbol == event.symbol]
    for b in sym_bars:
        assert_not_sealed_holdout(b.bar_open_ts_utc, context=f"outcome.bar:{b.symbol}")
        if first_open <= b.bar_open_ts_utc < window_end_open and b.bar_close_ts_utc > now_dt:
            return SipHorizonOutcomeRecord(
                event_id=event.event_id,
                horizon=horizon,
                maturity_state="PENDING_MATURITY",
                bars_evaluated=0,
                expected_bars=expected_bars,
                graded_at=now_dt,
            )

    # 2. PENDING_MATURITY (right-censored, including alert_dt > now_dt host clock skew — R3 P1-B)
    if alert_dt > now_dt or now_dt < maturity_ts:
        return SipHorizonOutcomeRecord(
            event_id=event.event_id,
            horizon=horizon,
            maturity_state="PENDING_MATURITY",
            bars_evaluated=0,
            expected_bars=expected_bars,
            graded_at=now_dt,
        )

    # 3. Validate entry quote freshness & two-sidedness against event.fired_at_utc (P1-3)
    quote_valid_and_fresh = (
        entry_quote is not None
        and entry_quote.quote_book_state in ("TWO_SIDED_VALID", "CLOCK_SKEW_CLAMPED")
        and entry_quote.mid is not None
        and recomputed_quote_age is not None
        and recomputed_quote_age <= HARD_MAX_QUOTE_AGE_SEC
    )
    if event.side == "UNKNOWN_SIDE" or not quote_valid_and_fresh or expected_bars == 0:
        return SipHorizonOutcomeRecord(
            event_id=event.event_id,
            horizon=horizon,
            maturity_state="MISSING_DATA_SHORTFALL",
            bars_evaluated=0,
            expected_bars=expected_bars,
            graded_at=now_dt,
        )

    # P1-8: Unconditional SHORT eligibility gate BEFORE bar/NATR/exit-quote checks!
    if entry_quote is None:
        return SipHorizonOutcomeRecord(
            event_id=event.event_id,
            horizon=horizon,
            maturity_state="MISSING_DATA_SHORTFALL",
            bars_evaluated=0,
            expected_bars=expected_bars,
            graded_at=now_dt,
        )
    if event.side == "SHORT":
        try:
            validate_short_eligibility(
                shortable=entry_quote.shortable,
                ssr_active=entry_quote.ssr_active,
                easy_to_borrow=entry_quote.easy_to_borrow,
                htb_borrow_bps=entry_quote.htb_borrow_bps,
                session=sess,
                venue=venue,
            )
        except ShortEligibilityError:
            return SipHorizonOutcomeRecord(
                event_id=event.event_id,
                horizon=horizon,
                maturity_state="MATURE_GRADED",
                bars_evaluated=0,
                expected_bars=expected_bars,
                execution_state="REJECTED_EXECUTION_GATE",
                net_return_bps=None,
                graded_at=now_dt,
            )

    window_bars = sorted(
        (b for b in sym_bars if b.attested and first_open <= b.bar_open_ts_utc < window_end_open),
        key=lambda b: b.bar_open_ts_utc,
    )
    deduped: list[ForwardSipBar] = []
    for b in window_bars:
        if deduped and deduped[-1].bar_open_ts_utc == b.bar_open_ts_utc:
            prev = deduped[-1]
            if prev == b:
                continue
            same_core = (
                prev.symbol == b.symbol
                and prev.bar_interval_sec == b.bar_interval_sec
                and prev.open == b.open
                and prev.high == b.high
                and prev.low == b.low
                and prev.close == b.close
                and prev.volume == b.volume
                and prev.vwap == b.vwap
                and prev.feed == b.feed
                and prev.attested == b.attested
            )
            if same_core and prev.exit_bid is None and b.exit_bid is not None:
                deduped[-1] = b
                continue
            if same_core and prev.exit_bid is not None and b.exit_bid is None:
                continue
            return SipHorizonOutcomeRecord(
                event_id=event.event_id,
                horizon=horizon,
                maturity_state="MISSING_DATA_SHORTFALL",
                bars_evaluated=len(deduped),
                expected_bars=expected_bars,
                graded_at=now_dt,
            )
        deduped.append(b)

    ffill_used = False
    if len(deduped) < expected_bars:
        # P1-6: Do NOT seal terminal MISSING_DATA_SHORTFALL before capture watermark catches up!
        watermark_lagging = watermark_dt is not None and watermark_dt < window_end_open
        inside_grace = watermark_dt is None and now_dt < maturity_ts + timedelta(
            seconds=shortfall_grace_sec
        )
        if watermark_lagging or inside_grace:
            return SipHorizonOutcomeRecord(
                event_id=event.event_id,
                horizon=horizon,
                maturity_state="PENDING_MATURITY",
                bars_evaluated=len(deduped),
                expected_bars=expected_bars,
                graded_at=now_dt,
            )

        # P1-12: Extended-hours ffill requires >= 50% observed bars AND explicit exit NBBO at end
        observed_ratio = Decimal(len(deduped)) / Decimal(expected_bars)
        if (
            sess != "RTH"
            and allow_ext_no_trade_ffill
            and observed_ratio >= MIN_EXT_OBSERVED_BAR_RATIO
        ):
            ffill_used = True
        else:
            return SipHorizonOutcomeRecord(
                event_id=event.event_id,
                horizon=horizon,
                maturity_state="MISSING_DATA_SHORTFALL",
                bars_evaluated=len(deduped),
                expected_bars=expected_bars,
                graded_at=now_dt,
            )

    # P0-2: Require real NATR + real exit NBBO before sealing MATURE_GRADED!
    if entry_quote.natr_pct is None:
        return SipHorizonOutcomeRecord(
            event_id=event.event_id,
            horizon=horizon,
            maturity_state="MISSING_DATA_SHORTFALL",
            bars_evaluated=len(deduped),
            expected_bars=expected_bars,
            ffill_no_trade=ffill_used,
            graded_at=now_dt,
        )

    entry_nbbo = entry_quote.to_nbbo_quote()
    entry_px = entry_nbbo.mid
    side: AlertSide = event.side

    # Resolve exit NBBO on demand for ffill horizon end, clamping to last tradable minute (P1-C)
    horizon_exit_override: NbboQuote | None = None
    ffill_exit_ts: datetime | None = None
    if ffill_used:
        ffill_exit_ts = _last_tradable_close_utc(first_open, window_end_open)
        if exit_quote_resolver is None or ffill_exit_ts is None:
            return SipHorizonOutcomeRecord(
                event_id=event.event_id,
                horizon=horizon,
                maturity_state="MISSING_DATA_SHORTFALL",
                bars_evaluated=len(deduped),
                expected_bars=expected_bars,
                ffill_no_trade=True,
                graded_at=now_dt,
            )
        try:
            horizon_exit_override = exit_quote_resolver(event.symbol, ffill_exit_ts)
        except SealedHoldoutViolationError:
            raise
        except ValueError:
            horizon_exit_override = None
        if horizon_exit_override is None:
            return SipHorizonOutcomeRecord(
                event_id=event.event_id,
                horizon=horizon,
                maturity_state="MISSING_DATA_SHORTFALL",
                bars_evaluated=len(deduped),
                expected_bars=expected_bars,
                ffill_no_trade=True,
                graded_at=now_dt,
            )

    try:
        sim = simulate_collared_stop_execution(
            symbol=event.symbol,
            side=side,
            track=event.track,
            session=sess,
            entry_price=entry_px,
            stop_price=None,
            qty=qty,
            forward_bars=deduped,
            entry_quote=entry_nbbo,
            natr_pct=entry_quote.natr_pct,
            alert_ts_utc=alert_dt,
            horizon_exit_quote=horizon_exit_override,
            horizon_end_ts_utc=ffill_exit_ts if ffill_used else window_end_open,
            exit_quote_resolver=exit_quote_resolver,
            shortable=entry_quote.shortable,
            ssr_active=entry_quote.ssr_active,
            easy_to_borrow=entry_quote.easy_to_borrow,
            htb_borrow_bps=entry_quote.htb_borrow_bps,
            venue_fee_bps_per_side=venue_fee_bps_per_side,
            venue=venue,
        )
    except ShortEligibilityError:
        return SipHorizonOutcomeRecord(
            event_id=event.event_id,
            horizon=horizon,
            maturity_state="MATURE_GRADED",
            bars_evaluated=len(deduped),
            expected_bars=expected_bars,
            execution_state="REJECTED_EXECUTION_GATE",
            net_return_bps=None,
            graded_at=now_dt,
        )
    except MissingExitQuoteError:
        # Missing observed exit NBBO -> fail closed to MISSING_DATA_SHORTFALL (never MATURE/None)
        return SipHorizonOutcomeRecord(
            event_id=event.event_id,
            horizon=horizon,
            maturity_state="MISSING_DATA_SHORTFALL",
            bars_evaluated=len(deduped),
            expected_bars=expected_bars,
            ffill_no_trade=ffill_used,
            graded_at=now_dt,
        )

    final_px = horizon_exit_override.mid if horizon_exit_override is not None else deduped[-1].close
    fwd_ret = _signed_return_bps(entry_px, final_px, side)

    if (
        sim.execution_state
        in ("FILLED_STOP_MARKET", "FILLED_STOP_LIMIT", "UNFILLED_COLLAR_EXPOSURE")
        and sim.net_return_bps < _ZERO
        and sim.mfe_bps < Decimal("50")
    ) or (sim.net_return_bps < Decimal("-50") and sim.mfe_bps < Decimal("25")):
        outcome_classification: OutcomeClassification = "POST_INCENTIVE_CHASE_TRAP"
    elif (sim.net_return_bps > _ZERO and sim.mfe_bps >= Decimal("80")) or (
        sim.net_return_bps > _ZERO and sim.max_r_lock_tier >= 1
    ):
        outcome_classification = "TRUE_EARLY_META_TREND"
    else:
        outcome_classification = "FALSE_ALARM_NOISE"

    return SipHorizonOutcomeRecord(
        event_id=event.event_id,
        horizon=horizon,
        maturity_state="MATURE_GRADED",
        bars_evaluated=len(deduped),
        expected_bars=expected_bars,
        fwd_return_bps=_q4(fwd_ret),
        mfe_bps=sim.mfe_bps,
        mae_bps=sim.mae_bps,
        eff_spread_bps=sim.spread_cost_bps,
        borrow_cost_bps=sim.borrow_cost_bps,
        net_return_bps=sim.net_return_bps,
        execution_state=sim.execution_state,
        unfilled_collar_exposure=sim.unfilled_collar_exposure,
        ffill_no_trade=ffill_used,
        classification=outcome_classification,
        graded_at=now_dt,
    )


# ---------------------------------------------------------------------------
# P0-3: Ban Synthetic-Duplicate & Re-Stamped Receipts + Canonical SHA-256 Digest
# ---------------------------------------------------------------------------


class PromotionDatasetGateResult(BaseModel):
    """Fail-closed P0-3 dataset promotion verdict with SHA-256 & content-fingerprint digests."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal["tier0.w32-sip-alert-outcome-capture.v1"] = SCHEMA_VERSION
    passed: bool
    dataset_sha256: str
    content_fingerprint_sha256: str
    event_content_fingerprints: tuple[str, ...] = ()
    event_count: int
    rejection_reasons: tuple[str, ...]
    duplicate_event_triples: tuple[tuple[str, str, str], ...]
    duplicate_event_ids: tuple[str, ...]
    duplicate_symbol_timestamps: tuple[tuple[str, str], ...]
    near_duplicate_symbol_sides: tuple[tuple[str, str, str, str], ...] = ()
    synthetic_markers_found: tuple[str, ...]
    risk_kernel_sha256: str
    paper_only: Literal[True] = PAPER_ONLY
    live_execution_enabled: Literal[False] = LIVE_EXECUTION_ENABLED
    order_eligible: Literal[False] = ORDER_ELIGIBLE
    semi_auto_confirmed: Literal[False] = SEMI_AUTO_CONFIRMED
    mac_broker_ports: Literal[0] = MAC_BROKER_PORTS

    @property
    def ledger_content_fingerprints(self) -> frozenset[str]:
        """Return cohort + per-event content fingerprints for durable prior-receipt ledgers."""
        return frozenset((self.content_fingerprint_sha256, *self.event_content_fingerprints))


def _canonical_event_digest_row(ev: CanonicalAlertEvent) -> dict[str, Any]:
    return {
        "event_id": ev.event_id,
        "symbol": ev.symbol,
        "alert_ts_utc": ev.fired_at_utc.astimezone(UTC).isoformat(),
        "intake_ts_utc": (
            ev.intake_ts_utc.astimezone(UTC).isoformat() if ev.intake_ts_utc is not None else None
        ),
        "confirm_delay_sec": ev.confirm_delay_sec,
        "side": ev.side,
        "track": ev.track,
        "source": ev.source,
        "data_origin": ev.data_origin,
        "session": ev.resolved_session,
        "parent_alert_id": ev.parent_alert_id,
        "preset_id": ev.preset_id,
        "condition_type": ev.condition_type,
        "quarantine_reason": ev.quarantine_reason,
    }


def compute_dataset_sha256(
    events: Sequence[CanonicalAlertEvent],
    *,
    quotes: Sequence[EntrySipQuote] = (),
    bars: Sequence[ForwardSipBar] = (),
    outcomes: Sequence[SipHorizonOutcomeRecord] = (),
) -> str:
    """Compute canonical order-invariant SHA-256 over events, quotes, bars, and outcomes."""
    canonical_events = sorted(
        (_canonical_event_digest_row(ev) for ev in events),
        key=lambda r: (r["symbol"], r["alert_ts_utc"], r["event_id"], r["source"]),
    )
    canonical_quotes = sorted(
        (
            {
                "event_id": q.event_id,
                "feed": q.feed,
                "bid": _canon_px(q.bid),
                "ask": _canon_px(q.ask),
                "mid": _canon_px(q.mid),
                "last": _canon_px(q.last),
                "spread_bps": _canon_bps(q.spread_bps),
                "quote_age_sec": _canon_bps(q.quote_age_sec),
                "quote_book_state": q.quote_book_state,
                "quote_ts_utc": q.quote_ts_utc.isoformat() if q.quote_ts_utc is not None else None,
                "natr_pct": _canon_px(q.natr_pct),
                "ssr_active": q.ssr_active,
                "shortable": q.shortable,
                "easy_to_borrow": q.easy_to_borrow,
                "htb_borrow_bps": _canon_bps(q.htb_borrow_bps),
            }
            for q in quotes
        ),
        key=lambda r: str(r["event_id"]),
    )
    canonical_bars = sorted(
        (
            {
                "symbol": b.symbol,
                "bar_open_ts_utc": b.bar_open_ts_utc.isoformat(),
                "o": _canon_px(b.open),
                "h": _canon_px(b.high),
                "l": _canon_px(b.low),
                "c": _canon_px(b.close),
                "v": b.volume,
                "vwap": _canon_px(b.vwap),
                "exit_bid": _canon_px(b.exit_bid),
                "exit_ask": _canon_px(b.exit_ask),
                "exit_spread_bps": _canon_bps(b.exit_spread_bps),
                "feed": b.feed,
                "attested": b.attested,
            }
            for b in bars
        ),
        key=lambda r: (str(r["symbol"]), str(r["bar_open_ts_utc"])),
    )
    canonical_outcomes = sorted(
        (
            {
                "event_id": o.event_id,
                "horizon": o.horizon,
                "maturity_state": o.maturity_state,
                "bars_evaluated": o.bars_evaluated,
                "expected_bars": o.expected_bars,
                "fwd_return_bps": _canon_bps(o.fwd_return_bps),
                "mfe_bps": _canon_bps(o.mfe_bps),
                "mae_bps": _canon_bps(o.mae_bps),
                "eff_spread_bps": _canon_bps(o.eff_spread_bps),
                "borrow_cost_bps": _canon_bps(o.borrow_cost_bps),
                "net_return_bps": _canon_bps(o.net_return_bps),
                "execution_state": o.execution_state,
                "unfilled_collar_exposure": o.unfilled_collar_exposure,
                "ffill_no_trade": o.ffill_no_trade,
                "classification": o.classification,
            }
            for o in outcomes
        ),
        key=lambda r: (str(r["event_id"]), str(r["horizon"])),
    )
    body: Any = (
        canonical_events
        if not (quotes or bars or outcomes)
        else {
            "events": canonical_events,
            "quotes": canonical_quotes,
            "bars": canonical_bars,
            "outcomes": canonical_outcomes,
        }
    )
    payload = json.dumps(body, sort_keys=True, separators=(",", ":"), allow_nan=False).encode(
        "utf-8"
    )
    return hashlib.sha256(payload).hexdigest()


def compute_evidence_content_tokens(
    events: Sequence[CanonicalAlertEvent],
    *,
    quotes: Sequence[EntrySipQuote] = (),
    bars: Sequence[ForwardSipBar] = (),
) -> dict[str, tuple[str, ...]]:
    """Compute per-bar SHA-256 evidence tokens (outcome- & timestamp-free) per event.

    Tokens are emitted ONLY for events that carry BOTH an executable entry quote
    (``TWO_SIDED_VALID`` or ``CLOCK_SKEW_CLAMPED``) AND at least one attested bar in
    ``[first_open, first_open + 60m)``. Outcomes are excluded so adding PENDING rows,
    regrading fees, or pruning bar subsets cannot evade re-stamp detection, while
    quote-only / shortfall events never falsely collide across distinct cohorts (R4 P1-1).
    """
    quotes_by_id = {q.event_id: q for q in quotes}
    bars_by_sym: dict[str, list[ForwardSipBar]] = defaultdict(list)
    for b in bars:
        if b.attested:
            bars_by_sym[b.symbol].append(b)
    for sym_bars in bars_by_sym.values():
        sym_bars.sort(key=lambda b: b.bar_open_ts_utc)

    tokens_by_ev: dict[str, tuple[str, ...]] = {}
    for ev in events:
        q = quotes_by_id.get(ev.event_id)
        if q is None or q.quote_book_state not in ("TWO_SIDED_VALID", "CLOCK_SKEW_CLAMPED"):
            continue
        first_open = ceil_minute_utc(ev.fired_at_utc)
        window_end = first_open + timedelta(minutes=60)
        ev_bars = [
            b
            for b in bars_by_sym.get(ev.symbol, ())
            if first_open <= b.bar_open_ts_utc < window_end
        ]
        if not ev_bars:
            continue
        # R5 P1-1: Canonical 6-dp market evidence ONLY (no Decimal scale drift, no mutable labels
        # like track/side/session/symbol that a relabeled replay can flip without changing prices).
        head = [_canon_px(q.bid) or "", _canon_px(q.ask) or ""]
        ev_tokens = sorted(
            {
                hashlib.sha256(
                    json.dumps(
                        [
                            *head,
                            int((b.bar_open_ts_utc - first_open).total_seconds() // 60),
                            _canon_px(b.open) or "",
                            _canon_px(b.high) or "",
                            _canon_px(b.low) or "",
                            _canon_px(b.close) or "",
                            int(b.volume),
                        ],
                        separators=(",", ":"),
                        allow_nan=False,
                    ).encode("utf-8")
                ).hexdigest()
                for b in ev_bars
            }
        )
        tokens_by_ev[ev.event_id] = tuple(ev_tokens)
    return tokens_by_ev


def compute_per_event_content_fingerprints(
    events: Sequence[CanonicalAlertEvent],
    *,
    quotes: Sequence[EntrySipQuote] = (),
    bars: Sequence[ForwardSipBar] = (),
    outcomes: Sequence[SipHorizonOutcomeRecord] = (),
) -> dict[str, str]:
    """Compute per-event SHA-256 summary over outcome-free per-bar evidence tokens."""
    del outcomes  # Derived outcomes are excluded from market-evidence identity (R4 P1-1)
    tokens_by_ev = compute_evidence_content_tokens(events, quotes=quotes, bars=bars)
    return {
        eid: hashlib.sha256(
            json.dumps(list(toks), separators=(",", ":"), allow_nan=False).encode("utf-8")
        ).hexdigest()
        for eid, toks in tokens_by_ev.items()
    }


def compute_date_invariant_content_fingerprint(
    events: Sequence[CanonicalAlertEvent],
    *,
    quotes: Sequence[EntrySipQuote] = (),
    bars: Sequence[ForwardSipBar] = (),
    outcomes: Sequence[SipHorizonOutcomeRecord] = (),
) -> str:
    """Outcome- & timestamp-invariant cohort fingerprint over per-bar market evidence tokens."""
    del outcomes  # Derived outcomes are excluded from market-evidence identity (R4 P1-1)
    tokens_by_ev = compute_evidence_content_tokens(events, quotes=quotes, bars=bars)
    all_tokens = sorted({tok for toks in tokens_by_ev.values() for tok in toks})
    if all_tokens:
        body: Any = all_tokens
    else:
        # Quote-only / shortfall cohorts include exact UTC timestamps so distinct days never
        # falsely collide while exact replays remain blocked by digest & event_id ledgers.
        body = sorted(
            f"{ev.symbol}|{ev.side}|{ev.track}|{ev.resolved_session}|"
            f"{ev.fired_at_utc.astimezone(UTC).isoformat()}"
            for ev in events
        )
    payload = json.dumps(body, sort_keys=True, separators=(",", ":"), allow_nan=False).encode(
        "utf-8"
    )
    return hashlib.sha256(payload).hexdigest()


def _detect_banned_provenance_markers(text: str | None) -> list[str]:
    if not text:
        return []
    upper = text.strip().upper()
    hits: list[str] = []
    tokens = set(re.findall(r"[A-Z0-9]+", upper))
    for marker in sorted(BANNED_PROVENANCE_TOKENS):
        if marker in upper or marker in tokens:
            hits.append(marker)
    return hits


def evaluate_promotion_dataset_gate(
    events: Sequence[CanonicalAlertEvent],
    *,
    prior_dataset_digests: frozenset[str] | None,
    prior_event_ids: frozenset[str] | None,
    prior_content_fingerprints: frozenset[str] | None,
    quotes: Sequence[EntrySipQuote] = (),
    bars: Sequence[ForwardSipBar] = (),
    outcomes: Sequence[SipHorizonOutcomeRecord] = (),
    dataset_metadata: Mapping[str, Any] | None = None,
    near_duplicate_window_sec: Decimal = NEAR_DUPLICATE_WINDOW_SEC,
) -> PromotionDatasetGateResult:
    """Fail-closed P0-3 promotion gate banning duplicates, re-stamps, and synthetic provenance."""
    # P1-2: ALWAYS verify the live imported src/tier0_sota/risk.py (no caller path override!)
    risk_sha = verify_risk_kernel_sha256()
    near_dup_win = _parse_decimal(
        near_duplicate_window_sec, field_name="near_duplicate_window_sec", strictly_positive=True
    )
    if near_dup_win < NEAR_DUPLICATE_WINDOW_SEC:
        raise ValueError(
            f"near_duplicate_window_sec ({near_dup_win}) cannot be relaxed below "
            f"{NEAR_DUPLICATE_WINDOW_SEC}s"
        )

    dataset_sha = compute_dataset_sha256(events, quotes=quotes, bars=bars, outcomes=outcomes)
    tokens_by_ev = compute_evidence_content_tokens(events, quotes=quotes, bars=bars)
    all_evidence_tokens = sorted({tok for toks in tokens_by_ev.values() for tok in toks})
    content_fp = compute_date_invariant_content_fingerprint(events, quotes=quotes, bars=bars)

    reasons: list[str] = []
    dup_triples: list[tuple[str, str, str]] = []
    dup_ids: list[str] = []
    dup_sym_ts: list[tuple[str, str]] = []
    near_dup_sym_sides: list[tuple[str, str, str, str]] = []
    synth_markers: list[str] = []

    if (
        prior_dataset_digests is None
        or prior_event_ids is None
        or prior_content_fingerprints is None
    ):
        reasons.append("PRIOR_RECEIPT_LEDGER_UNAVAILABLE")

    if not events:
        reasons.append("EMPTY_PROMOTION_DATASET")

    if dataset_metadata is not None:
        for k, v in sorted(dataset_metadata.items()):
            for hit in _detect_banned_provenance_markers(str(v)):
                synth_markers.append(f"meta.{k}:{hit}")
        meta_origin = dataset_metadata.get("data_origin")
        if (
            meta_origin is not None
            and str(meta_origin).strip().upper() not in ALLOWED_PROMOTION_DATA_ORIGINS
        ):
            synth_markers.append(f"meta.data_origin:{meta_origin}")

    seen_triples: set[tuple[str, str, str]] = set()
    seen_ids: set[str] = set()
    seen_sym_ts: set[tuple[str, str]] = set()
    by_sym_side: dict[tuple[str, CanonicalSide], list[CanonicalAlertEvent]] = defaultdict(list)
    has_holdout = False
    has_unknown_side = False
    has_non_hex64_id = False
    has_non_canonical_id = False

    for ev in events:
        iso_ts = ev.fired_at_utc.astimezone(UTC).isoformat()
        in_holdout = is_sealed_holdout_timestamp(ev.fired_at_utc)
        if in_holdout:
            has_holdout = True
        if ev.side == "UNKNOWN_SIDE":
            has_unknown_side = True
        if not _HEX64_RE.fullmatch(ev.event_id):
            has_non_hex64_id = True
        elif not in_holdout:
            expected_id = compute_canonical_event_id(
                source=ev.source,
                symbol=ev.symbol,
                side=ev.side,
                fired_at_utc=ev.fired_at_utc,
                parent_alert_id=ev.parent_alert_id,
            )
            if not hmac.compare_digest(ev.event_id, expected_id):
                has_non_canonical_id = True

        triple = (ev.symbol, iso_ts, ev.event_id)
        if triple in seen_triples:
            dup_triples.append(triple)
        else:
            seen_triples.add(triple)

        if ev.event_id in seen_ids:
            dup_ids.append(ev.event_id)
        else:
            seen_ids.add(ev.event_id)

        sym_ts = (ev.symbol, iso_ts)
        if sym_ts in seen_sym_ts:
            dup_sym_ts.append(sym_ts)
        else:
            seen_sym_ts.add(sym_ts)

        by_sym_side[(ev.symbol, ev.side)].append(ev)

        origin_u = ev.data_origin.strip().upper()
        if origin_u not in ALLOWED_PROMOTION_DATA_ORIGINS:
            synth_markers.append(f"event:{ev.event_id}:data_origin={origin_u}")
        for field_name, field_val in (
            ("data_origin", ev.data_origin),
            ("source", ev.source),
            ("preset_id", ev.preset_id),
            ("parent_alert_id", ev.parent_alert_id),
            ("condition_type", ev.condition_type),
            ("quarantine_reason", ev.quarantine_reason),
        ):
            for hit in _detect_banned_provenance_markers(field_val):
                synth_markers.append(f"event:{ev.event_id}:{field_name}={hit}")

    # P1-6: Reject sub-second near-duplicate (symbol, side) ingestions across sources
    for (sym, side), grp in sorted(by_sym_side.items()):
        ordered_grp = sorted(grp, key=lambda e: e.fired_at_utc)
        for prev_ev, cur_ev in zip(ordered_grp, ordered_grp[1:], strict=False):
            delta_sec = _decimal_elapsed_seconds(prev_ev.fired_at_utc, cur_ev.fired_at_utc)
            if _ZERO < delta_sec <= near_dup_win:
                near_dup_sym_sides.append(
                    (
                        sym,
                        side,
                        prev_ev.fired_at_utc.astimezone(UTC).isoformat(),
                        cur_ev.fired_at_utc.astimezone(UTC).isoformat(),
                    )
                )

    # P2 #1 + R3 P1-D + R5 P1-2 + R5 P2 #3/#6: Referential integrity, duplicate rows,
    # intra-cohort re-stamp detection, holdout cleanliness, and mandatory MATURE evidence.
    events_by_id = {ev.event_id: ev for ev in events}
    quotes_by_id: dict[str, EntrySipQuote] = {}
    has_dup_quote = False
    for q in quotes:
        if q.event_id in quotes_by_id:
            has_dup_quote = True
        quotes_by_id[q.event_id] = q

    seen_outcome_keys: set[tuple[str, HorizonName]] = set()
    has_dup_outcome = False
    for o in outcomes:
        okey = (o.event_id, o.horizon)
        if okey in seen_outcome_keys:
            has_dup_outcome = True
        seen_outcome_keys.add(okey)

    bars_by_sym: dict[str, list[ForwardSipBar]] = defaultdict(list)
    seen_bar_core: dict[tuple[str, datetime], tuple[Any, ...]] = {}
    has_conflicting_bar = False
    for b in bars:
        bars_by_sym[b.symbol].append(b)
        bkey = (b.symbol, b.bar_open_ts_utc)
        bcore = (
            _canon_px(b.open),
            _canon_px(b.high),
            _canon_px(b.low),
            _canon_px(b.close),
            int(b.volume),
            b.feed,
            b.attested,
        )
        if bkey in seen_bar_core and seen_bar_core[bkey] != bcore:
            has_conflicting_bar = True
        seen_bar_core[bkey] = bcore

    # R5 P1-2: Reject duplicate re-stamped content WITHIN the same cohort (even on genesis ledger!)
    token_owners: dict[str, set[str]] = defaultdict(set)
    for eid, toks in tokens_by_ev.items():
        for tok in toks:
            token_owners[tok].add(eid)
    has_intra_cohort_dup_content = any(len(owners) > 1 for owners in token_owners.values())

    has_orphan_ref = any(q.event_id not in seen_ids for q in quotes) or any(
        o.event_id not in seen_ids for o in outcomes
    )
    has_unsupported_mature = False
    for o in outcomes:
        if o.maturity_state != "MATURE_GRADED" or o.execution_state == "REJECTED_EXECUTION_GATE":
            continue
        ev_for_o = events_by_id.get(o.event_id)
        if ev_for_o is None:
            continue  # already flagged by has_orphan_ref
        q_for_o = quotes_by_id.get(o.event_id)
        if (
            q_for_o is None
            or q_for_o.quote_book_state not in ("TWO_SIDED_VALID", "CLOCK_SKEW_CLAMPED")
            or q_for_o.quote_ts_utc is None
            or q_for_o.natr_pct is None
        ):
            has_unsupported_mature = True
            break
        q_age = _decimal_elapsed_seconds(q_for_o.quote_ts_utc, ev_for_o.fired_at_utc)
        if (
            (q_for_o.quote_book_state != "CLOCK_SKEW_CLAMPED" and q_age < _ZERO)
            or q_age < -DEFAULT_LIVE_CLOCK_SKEW_SEC
            or q_age > HARD_MAX_QUOTE_AGE_SEC
        ):
            has_unsupported_mature = True
            break
        w_start, w_end, mat_ts, exp_bars = _compute_horizon_window(ev_for_o.fired_at_utc, o.horizon)
        if o.graded_at < mat_ts or o.expected_bars != exp_bars:
            has_unsupported_mature = True
            break
        obs_bar_ts = {
            b.bar_open_ts_utc
            for b in bars_by_sym.get(ev_for_o.symbol, ())
            if b.attested and w_start <= b.bar_open_ts_utc < w_end
        }
        if exp_bars <= 0:
            has_unsupported_mature = True
            break
        if o.ffill_no_trade:
            # Allow late SIP backfill bars (> bars_evaluated) while enforcing >= 50% floor
            if (
                o.bars_evaluated < 1
                or o.bars_evaluated > len(obs_bar_ts)
                or Decimal(o.bars_evaluated) / Decimal(exp_bars) < MIN_EXT_OBSERVED_BAR_RATIO
            ):
                has_unsupported_mature = True
                break
        elif o.bars_evaluated != len(obs_bar_ts) or len(obs_bar_ts) < exp_bars:
            has_unsupported_mature = True
            break

    if (
        any(
            q.quote_ts_utc is not None and is_sealed_holdout_timestamp(q.quote_ts_utc)
            for q in quotes
        )
        or any(is_sealed_holdout_timestamp(b.bar_open_ts_utc) for b in bars)
        or any(is_sealed_holdout_timestamp(o.graded_at) for o in outcomes)
    ):
        has_holdout = True

    if dup_triples:
        reasons.append("DUPLICATE_EVENT_TRIPLE")
    if dup_ids:
        reasons.append("DUPLICATE_EVENT_ID")
    if dup_sym_ts:
        reasons.append("DUPLICATE_SYMBOL_TIMESTAMP")
    if near_dup_sym_sides:
        reasons.append("NEAR_DUPLICATE_SYMBOL_SIDE")
    if has_dup_quote:
        reasons.append("DUPLICATE_QUOTE_EVENT_ID")
    if has_dup_outcome:
        reasons.append("DUPLICATE_OUTCOME_EVENT_HORIZON")
    if has_conflicting_bar:
        reasons.append("CONFLICTING_DUPLICATE_BAR")
    if has_intra_cohort_dup_content:
        reasons.append("DUPLICATE_INTRA_COHORT_EVENT_CONTENT")
    if synth_markers:
        reasons.append("SYNTHETIC_OR_REPLAYED_PROVENANCE")
    if has_holdout:
        reasons.append("SEALED_HOLDOUT_CONTAMINATION")
    if has_unknown_side:
        reasons.append("UNRESOLVED_SIDE_IN_PROMOTION_DATASET")
    if has_non_hex64_id:
        reasons.append("INVALID_NON_HEX64_EVENT_ID")
    if has_non_canonical_id:
        reasons.append("NON_CANONICAL_EVENT_ID")
    if has_orphan_ref:
        reasons.append("ORPHAN_QUOTE_OR_OUTCOME_EVENT_ID")
    if has_unsupported_mature:
        reasons.append("UNSUPPORTED_MATURE_OUTCOME_EVIDENCE")
    if prior_dataset_digests is not None and dataset_sha in prior_dataset_digests:
        reasons.append("DUPLICATE_CROSS_RECEIPT_DATASET_DIGEST")
    if prior_event_ids is not None and (seen_ids & set(prior_event_ids)):
        reasons.append("OVERLAPPING_COHORT_EVENT_IDS")
    if prior_content_fingerprints is not None:
        if content_fp in prior_content_fingerprints:
            reasons.append("DUPLICATE_RESTAMPED_CONTENT_FINGERPRINT")
        if set(all_evidence_tokens) & set(prior_content_fingerprints):
            reasons.append("DUPLICATE_RESTAMPED_EVENT_CONTENT")

    return PromotionDatasetGateResult(
        passed=(len(reasons) == 0),
        dataset_sha256=dataset_sha,
        content_fingerprint_sha256=content_fp,
        event_content_fingerprints=tuple(all_evidence_tokens),
        event_count=len(events),
        rejection_reasons=tuple(dict.fromkeys(reasons)),
        duplicate_event_triples=tuple(sorted(set(dup_triples))),
        duplicate_event_ids=tuple(sorted(set(dup_ids))),
        duplicate_symbol_timestamps=tuple(sorted(set(dup_sym_ts))),
        near_duplicate_symbol_sides=tuple(sorted(set(near_dup_sym_sides))),
        synthetic_markers_found=tuple(sorted(set(synth_markers))),
        risk_kernel_sha256=risk_sha,
    )


def assert_promotion_dataset_accepted(
    events: Sequence[CanonicalAlertEvent],
    *,
    prior_dataset_digests: frozenset[str] | None,
    prior_event_ids: frozenset[str] | None,
    prior_content_fingerprints: frozenset[str] | None,
    quotes: Sequence[EntrySipQuote] = (),
    bars: Sequence[ForwardSipBar] = (),
    outcomes: Sequence[SipHorizonOutcomeRecord] = (),
    dataset_metadata: Mapping[str, Any] | None = None,
    near_duplicate_window_sec: Decimal = NEAR_DUPLICATE_WINDOW_SEC,
) -> PromotionDatasetGateResult:
    """Fail-closed wrapper raising ``PromotionGateRejectedError`` unless all P0-3 checks pass."""
    res = evaluate_promotion_dataset_gate(
        events,
        prior_dataset_digests=prior_dataset_digests,
        prior_event_ids=prior_event_ids,
        prior_content_fingerprints=prior_content_fingerprints,
        quotes=quotes,
        bars=bars,
        outcomes=outcomes,
        dataset_metadata=dataset_metadata,
        near_duplicate_window_sec=near_duplicate_window_sec,
    )
    if not res.passed:
        raise PromotionGateRejectedError(
            f"Promotion dataset rejected (sha256={res.dataset_sha256}): "
            f"{', '.join(res.rejection_reasons)}"
        )
    return res


# ---------------------------------------------------------------------------
# P0-4: Wilson 95% CI, Per-Track Readiness, Quarantine n>=3 + TTL, PA1/PA3 Hard Block
# ---------------------------------------------------------------------------


def compute_wilson_ci(
    successes: int,
    trials: int,
    *,
    z: Decimal = WILSON_Z_95,
) -> tuple[Decimal, Decimal]:
    """Compute conservative two-sided 95% Wilson CI (floor lower, ceiling upper)."""
    if isinstance(successes, bool) or isinstance(trials, bool):
        raise ValueError("successes and trials must be integers, not bool")
    if trials < 1:
        raise ValueError(f"trials must be >= 1, got {trials}")
    if successes < 0 or successes > trials:
        raise ValueError(f"successes ({successes}) must be in [0, {trials}]")
    z_dec = _parse_decimal(z, field_name="z", strictly_positive=True)

    with localcontext() as ctx:
        ctx.prec = 50
        n = Decimal(trials)
        p = Decimal(successes) / n
        z2 = z_dec * z_dec
        denom = _ONE + (z2 / n)
        center = (p + (z2 / (_TWO * n))) / denom
        radicand = (p * (_ONE - p)) / n + (z2 / (_FOUR * n * n))
        half = (z_dec * radicand.sqrt()) / denom
        lo = max(_ZERO, center - half).quantize(_QUANT_6, rounding=ROUND_FLOOR)
        hi = min(_ONE, center + half).quantize(_QUANT_6, rounding=ROUND_CEILING)
        return lo, hi


class TrackReadinessVerdict(BaseModel):
    """Independent per-track readiness and Wilson-gated confirm-window decision."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    track: TrackName
    track_id: TrackId
    horizon: HorizonName
    optuna_ready: bool
    mature_n: int
    nyse_sessions_observed: int
    pending_maturity_n: int
    missing_shortfall_n: int
    causal_rejected_n: int
    execution_rejected_n: int
    ffill_excluded_n: int
    eligible_n: int
    coverage: Decimal
    mean_net_return_bps: Decimal | None
    optuna_objective_bps: Decimal | None
    cpcv_pbo: float | None
    xnys_calendar_status: CalendarLookupStatus
    xnys_calendar_error_detail: str | None = None
    chase_count: int
    chase_rate: Decimal | None
    chase_wilson_ci_lower: Decimal | None
    chase_wilson_ci_upper: Decimal | None
    false_alarm_count: int
    false_alarm_rate: Decimal | None
    false_alarm_wilson_ci_lower: Decimal | None
    false_alarm_wilson_ci_upper: Decimal | None
    direction: Literal[
        "HOLD_INSUFFICIENT_DATA",
        "HOLD_INSUFFICIENT_CI_SEPARATION",
        "TIGHTEN_ANTI_CHASE",
        "WIDEN_NOISE_FILTER",
        "MAINTAIN_CURRENT",
    ]
    delta_sec: int
    baseline_confirm_sec: int
    recommended_confirm_sec: int
    failure_reasons: tuple[str, ...]
    paper_only: Literal[True] = PAPER_ONLY
    live_execution_enabled: Literal[False] = LIVE_EXECUTION_ENABLED
    order_eligible: Literal[False] = ORDER_ELIGIBLE
    semi_auto_confirmed: Literal[False] = SEMI_AUTO_CONFIRMED
    mac_broker_ports: Literal[0] = MAC_BROKER_PORTS


def _resolve_track_id(raw_track: Any) -> TrackId:
    if type(raw_track) is int:
        if raw_track == 1:
            return 1
        if raw_track == 2:
            return 2
    if isinstance(raw_track, str):
        if raw_track == TRACK_1_TECHNICAL_SECTOR_MID_LARGE:
            return 1
        if raw_track == TRACK_2_SMALL_CAP_EARLY_EXTREME:
            return 2
    raise ValueError(f"Unsupported track identifier: {raw_track!r}")


def _parse_optional_bool_flag(raw: Any, *, field_name: str) -> bool:
    if raw is None:
        return False
    return _coerce_strict_bool(raw, field_name=field_name)


def _filter_and_dedupe_horizon_rows(
    outcomes: Sequence[Mapping[str, Any]],
    *,
    horizon: HorizonName,
    window_start_utc: datetime | None = None,
    window_end_utc: datetime | None = None,
) -> list[tuple[str, datetime, Mapping[str, Any]]]:
    """Filter outcomes to one ``horizon``, enforce holdout ban, and dedupe by ``event_id``."""
    ws = _ensure_utc(window_start_utc, field_name="window_start_utc") if window_start_utc else None
    we = _ensure_utc(window_end_utc, field_name="window_end_utc") if window_end_utc else None

    by_event_id: dict[str, tuple[datetime, Mapping[str, Any]]] = {}
    for row in outcomes:
        row_horizon = row.get("horizon")
        if row_horizon is None:
            raise ValueError("Every outcome row must carry explicit 'horizon'")
        if row_horizon != horizon:
            continue

        raw_fired = row.get("fired_at_utc")
        if raw_fired is None:
            raise ValueError("Every outcome row must carry explicit 'fired_at_utc' (holdout guard)")
        fired_dt = assert_not_sealed_holdout(
            _parse_utc_value(raw_fired, field_name="row.fired_at_utc"),
            context="outcome_row.fired_at_utc",
        )
        raw_graded = row.get("graded_at")
        graded_dt: datetime | None = None
        if raw_graded is not None:
            graded_dt = assert_not_sealed_holdout(
                _parse_utc_value(raw_graded, field_name="row.graded_at"),
                context="outcome_row.graded_at",
            )
        _, _, maturity_ts, _ = _compute_horizon_window(fired_dt, horizon)
        if row.get("maturity_state") == "MATURE_GRADED" and is_sealed_holdout_timestamp(
            maturity_ts
        ):
            raise SealedHoldoutViolationError(
                f"Outcome row horizon maturity ({maturity_ts.isoformat()}) enters sealed holdout"
            )
        if ws is not None and fired_dt < ws:
            continue
        if we is not None:
            if fired_dt > we:
                continue
            if graded_dt is not None and graded_dt > we:
                continue
            if row.get("maturity_state") == "MATURE_GRADED" and maturity_ts > we:
                continue

        raw_eid = row.get("event_id")
        if not isinstance(raw_eid, str) or not raw_eid.strip():
            raise ValueError("Every outcome row must carry non-empty 'event_id'")
        eid = raw_eid.strip()

        if eid in by_event_id:
            prev_dt, prev_row = by_event_id[eid]
            if prev_dt != fired_dt or dict(prev_row) != dict(row):
                raise ValueError(
                    f"CONFLICTING_DUPLICATE_EVENT_ID_OUTCOME: duplicate event_id={eid!r} "
                    f"for horizon={horizon!r} disagrees across rows"
                )
            continue
        by_event_id[eid] = (fired_dt, row)

    return [(eid, dt, row) for eid, (dt, row) in sorted(by_event_id.items())]


def _coerce_finite_non_bool_float(raw: Any) -> float | None:
    if raw is None or isinstance(raw, bool):
        return None
    if not isinstance(raw, (numbers.Real, Decimal)):
        return None
    try:
        val = float(raw)
    except (TypeError, ValueError, OverflowError):
        return None
    return val if math.isfinite(val) else None


def _parse_optional_net_return_bps(raw: Any) -> Decimal | None:
    if raw is None or isinstance(raw, bool):
        return None
    dec: Decimal | None = None
    if isinstance(raw, Decimal):
        dec = raw
    elif isinstance(raw, int):
        dec = Decimal(raw)
    elif isinstance(raw, float):
        if math.isfinite(raw):
            dec = Decimal(str(raw))
    elif isinstance(raw, str):
        cleaned = raw.strip()
        if cleaned:
            try:
                dec = Decimal(cleaned)
            except InvalidOperation:
                return None
    if dec is None or not dec.is_finite():
        return None
    try:
        if not math.isfinite(float(dec)):
            return None
    except (OverflowError, ValueError):
        return None
    return dec


def _resolve_track_cpcv_pbo(
    cpcv_pbo_by_track: Mapping[TrackName | TrackId, float | None] | None,
    *,
    tid: TrackId,
    tname: TrackName,
) -> float | None:
    if cpcv_pbo_by_track is None:
        return None
    has_name = False
    has_id = False
    raw_name: Any = None
    raw_id: Any = None
    for key, val in cpcv_pbo_by_track.items():
        if isinstance(key, bool):
            raise ValueError(f"Boolean key {key!r} is forbidden in cpcv_pbo_by_track")
        if type(key) is int and key == tid:
            has_id = True
            raw_id = val
        elif type(key) is str and key == tname:
            has_name = True
            raw_name = val
    if not has_name and not has_id:
        return None
    if has_name and has_id:
        if raw_name != raw_id or type(raw_name) is not type(raw_id):
            raise ValueError(
                f"Conflicting cpcv_pbo_by_track entries for {tname!r} and {tid!r}: "
                f"{raw_name!r} vs {raw_id!r}"
            )
        raw_val = raw_name
    else:
        raw_val = raw_name if has_name else raw_id
    val = _coerce_finite_non_bool_float(raw_val)
    if val is None or not (0.0 <= val <= 1.0):
        return None
    return val


def evaluate_per_track_readiness(
    outcomes: Sequence[Mapping[str, Any]],
    *,
    horizon: HorizonName,
    track_baselines_sec: Mapping[TrackId, int],
    min_mature_n: int = MIN_PER_TRACK_MATURE_N,
    min_nyse_sessions: int = MIN_PER_TRACK_NYSE_SESSIONS,
    min_coverage: Decimal = MIN_PER_TRACK_COVERAGE,
    cpcv_pbo_by_track: Mapping[TrackName | TrackId, float | None] | None = None,
    max_cpcv_pbo: float = MAX_CPCV_PBO_EXCLUSIVE,
    chase_threshold: Decimal = CHASE_TIGHTEN_THRESHOLD,
    false_alarm_threshold: Decimal = FALSE_ALARM_WIDEN_THRESHOLD,
    window_start_utc: datetime | None = None,
    window_end_utc: datetime | None = None,
) -> dict[TrackName, TrackReadinessVerdict]:
    """Evaluate Track 1 and Track 2 readiness strictly per-track and per-event for one horizon.

    Aligned fail-closed with canonical ``post_alert_grader.py`` (#468): ``optuna_ready`` is
    ``True`` ONLY when ALL gates pass simultaneously:
      1. ``mature_n >= min_mature_n`` (floor ``>= 30``)
      2. ``nyse_sessions_observed >= min_nyse_sessions`` (floor ``>= 20`` distinct XNYS sessions)
      3. ``coverage >= min_coverage`` (floor ``>= 0.60``)
      4. ``causal_rejected_n == 0``
      5. Strictly positive net & chase-penalized expectancy: ``mean_net_return_bps > 0`` AND
         canonical ``compute_monotonic_optuna_objective_bps(mean_net, chase_rate) > 0``
      6. Verified OOS CPCV PBO supplied and strictly valid: ``0.0 <= cpcv_pbo < max_cpcv_pbo``
         (ceiling ``<= 0.50``; missing/None/bool/NaN/Inf/out-of-range fails closed).
    """
    if type(min_mature_n) is not int or min_mature_n < MIN_PER_TRACK_MATURE_N:
        raise ValueError(
            f"min_mature_n ({min_mature_n!r}) cannot be relaxed below floor "
            f"{MIN_PER_TRACK_MATURE_N}"
        )
    if type(min_nyse_sessions) is not int or min_nyse_sessions < MIN_PER_TRACK_NYSE_SESSIONS:
        raise ValueError(
            f"min_nyse_sessions ({min_nyse_sessions!r}) cannot be relaxed below floor "
            f"{MIN_PER_TRACK_NYSE_SESSIONS}"
        )
    cov_floor = _parse_decimal(min_coverage, field_name="min_coverage", strictly_positive=True)
    if cov_floor < MIN_PER_TRACK_COVERAGE or cov_floor > _ONE:
        raise ValueError(f"min_coverage ({cov_floor}) must lie in [{MIN_PER_TRACK_COVERAGE}, 1.0]")
    max_pbo = _coerce_finite_non_bool_float(max_cpcv_pbo)
    if max_pbo is None or not (0.0 < max_pbo <= MAX_CPCV_PBO_EXCLUSIVE):
        raise ValueError(
            f"max_cpcv_pbo ({max_cpcv_pbo!r}) must be finite non-bool in "
            f"(0.0, {MAX_CPCV_PBO_EXCLUSIVE}]"
        )

    deduped_rows = _filter_and_dedupe_horizon_rows(
        outcomes,
        horizon=horizon,
        window_start_utc=window_start_utc,
        window_end_utc=window_end_utc,
    )

    grouped: dict[TrackId, list[tuple[datetime, Mapping[str, Any]]]] = {1: [], 2: []}
    for _, fired_dt, row in deduped_rows:
        tid = _resolve_track_id(row.get("track"))
        state = row.get("maturity_state")
        if state not in ALL_MATURITY_STATES:
            raise ValueError(f"Unknown maturity_state {state!r}; refusing silent drop")
        grouped[tid].append((fired_dt, row))

    if any(isinstance(k, bool) for k in track_baselines_sec):
        raise ValueError("Boolean keys are forbidden in track_baselines_sec")

    verdicts: dict[TrackName, TrackReadinessVerdict] = {}
    for tid in (1, 2):
        tname = TRACK_ID_TO_NAME[tid]
        lo_bound, hi_bound = TRACK_CONFIRM_BOUNDS_SEC[tid]
        if tid not in track_baselines_sec:
            raise ValueError(
                f"Explicit baseline confirm window required for track {tid} "
                "(zero hardcoded synthetic 87s/83s defaults)"
            )
        baseline_sec = int(track_baselines_sec[tid])
        if not (lo_bound <= baseline_sec <= hi_bound):
            raise ValueError(
                f"Track {tid} baseline_confirm_sec ({baseline_sec}) "
                f"outside bounds [{lo_bound}, {hi_bound}]"
            )

        items = grouped[tid]
        pending_n = sum(1 for _, r in items if r.get("maturity_state") == "PENDING_MATURITY")
        shortfall_n = sum(
            1 for _, r in items if r.get("maturity_state") == "MISSING_DATA_SHORTFALL"
        )
        causal_rej_n = sum(
            1 for _, r in items if r.get("maturity_state") == "CAUSAL_LOOKAHEAD_REJECTED"
        )

        raw_mature = [(dt, r) for dt, r in items if r.get("maturity_state") == "MATURE_GRADED"]
        exec_rej_n = sum(
            1 for _, r in raw_mature if r.get("execution_state") == "REJECTED_EXECUTION_GATE"
        )
        ffill_excl_n = sum(
            1
            for _, r in raw_mature
            if r.get("execution_state") != "REJECTED_EXECUTION_GATE"
            and _parse_optional_bool_flag(r.get("ffill_no_trade"), field_name="ffill_no_trade")
        )
        candidate_mature = [
            (dt, r)
            for dt, r in raw_mature
            if r.get("execution_state") != "REJECTED_EXECUTION_GATE"
            and not _parse_optional_bool_flag(r.get("ffill_no_trade"), field_name="ffill_no_trade")
        ]
        tradable_mature: list[tuple[datetime, Mapping[str, Any]]] = []
        premature_or_ungraded_n = 0
        for dt, r in candidate_mature:
            raw_graded = r.get("graded_at")
            if raw_graded is None:
                premature_or_ungraded_n += 1
                continue
            graded_dt = _parse_utc_value(raw_graded, field_name="row.graded_at")
            _, _, maturity_ts, _ = _compute_horizon_window(dt, horizon)
            if graded_dt < maturity_ts:
                premature_or_ungraded_n += 1
                continue
            tradable_mature.append((dt, r))

        mature_n = len(tradable_mature)
        eligible_n = (
            mature_n
            + premature_or_ungraded_n
            + ffill_excl_n
            + exec_rej_n
            + shortfall_n
            + causal_rej_n
        )
        coverage = _q6(Decimal(mature_n) / Decimal(eligible_n)) if eligible_n > 0 else _ZERO

        et_dates = {dt.astimezone(_NY_TZ).date() for dt, _ in tradable_mature}
        nyse_sessions_observed, cal_result = _count_xnys_sessions(et_dates)

        classification_complete = mature_n > 0 and all(
            isinstance(r.get("classification"), str)
            and r.get("classification") in _VALID_MATURE_CLASSIFICATIONS
            for _, r in tradable_mature
        )
        # Preserve observed chase/noise counts even when other mature rows lack classification.
        chase_cnt = sum(
            1 for _, r in tradable_mature if r.get("classification") == "POST_INCENTIVE_CHASE_TRAP"
        )
        noise_cnt = sum(
            1 for _, r in tradable_mature if r.get("classification") == "FALSE_ALARM_NOISE"
        )
        if classification_complete:
            chase_rate = _q6(Decimal(chase_cnt) / Decimal(mature_n))
            chase_lo, chase_hi = compute_wilson_ci(chase_cnt, mature_n)
            noise_rate = _q6(Decimal(noise_cnt) / Decimal(mature_n))
            noise_lo, noise_hi = compute_wilson_ci(noise_cnt, mature_n)
        else:
            chase_rate = chase_lo = chase_hi = None
            noise_rate = noise_lo = noise_hi = None

        parsed_nets: list[Decimal] = []
        net_expectancy_complete = mature_n > 0
        for _, r in tradable_mature:
            net_val = _parse_optional_net_return_bps(r.get("net_return_bps"))
            if net_val is None:
                net_expectancy_complete = False
                break
            parsed_nets.append(net_val)

        mean_net_return_bps: Decimal | None = None
        optuna_objective_bps: Decimal | None = None
        if net_expectancy_complete:
            mean_net_return_bps = _q4(sum(parsed_nets, _ZERO) / Decimal(mature_n))
            if classification_complete and chase_rate is not None:
                obj_val = compute_monotonic_optuna_objective_bps(
                    float(mean_net_return_bps), float(chase_rate)
                )
                optuna_objective_bps = _q4(Decimal(str(obj_val)))

        valid_pbo = _resolve_track_cpcv_pbo(cpcv_pbo_by_track, tid=tid, tname=tname)

        failures: list[str] = []
        if premature_or_ungraded_n > 0:
            failures.append("MISSING_OR_PREMATURE_GRADED_AT")
        if mature_n < min_mature_n:
            failures.append(f"MATURE_N_BELOW_{min_mature_n}")
        if cal_result.status != "OK":
            failures.append("XNYS_CALENDAR_DEGRADED")
        if nyse_sessions_observed < min_nyse_sessions:
            failures.append(f"NYSE_SESSIONS_BELOW_{min_nyse_sessions}")
        if coverage < cov_floor:
            failures.append("COVERAGE_BELOW_60_PCT")
        if causal_rej_n > 0:
            failures.append("CAUSAL_LOOKAHEAD_CONTAMINATION")
        if mature_n > 0 and not classification_complete:
            failures.append("MISSING_OR_INVALID_CLASSIFICATION")
        if mean_net_return_bps is None or optuna_objective_bps is None:
            failures.append("MISSING_NET_RETURN_EXPECTANCY")
        else:
            if mean_net_return_bps <= _ZERO:
                failures.append("NON_POSITIVE_MEAN_NET_EXPECTANCY")
            if optuna_objective_bps <= _ZERO:
                failures.append("NON_POSITIVE_CHASE_PENALIZED_EXPECTANCY")
        if valid_pbo is None:
            failures.append("CPCV_PBO_MISSING_OR_INVALID")
        elif valid_pbo >= max_pbo:
            failures.append("CPCV_PBO_NOT_BELOW_THRESHOLD")

        optuna_ready = len(failures) == 0
        if not optuna_ready:
            direction: Literal[
                "HOLD_INSUFFICIENT_DATA",
                "HOLD_INSUFFICIENT_CI_SEPARATION",
                "TIGHTEN_ANTI_CHASE",
                "WIDEN_NOISE_FILTER",
                "MAINTAIN_CURRENT",
            ] = "HOLD_INSUFFICIENT_DATA"
            delta_sec = 0
        elif chase_lo is not None and chase_lo > chase_threshold:
            direction = "TIGHTEN_ANTI_CHASE"
            delta_sec = -15
        elif (
            noise_lo is not None
            and chase_hi is not None
            and noise_lo > false_alarm_threshold
            and chase_hi < FALSE_ALARM_CHASE_UPPER_CEILING
        ):
            direction = "WIDEN_NOISE_FILTER"
            delta_sec = 10
        elif (chase_rate is not None and chase_rate >= chase_threshold) or (
            noise_rate is not None and noise_rate >= false_alarm_threshold
        ):
            direction = "HOLD_INSUFFICIENT_CI_SEPARATION"
            delta_sec = 0
        else:
            direction = "MAINTAIN_CURRENT"
            delta_sec = 0

        recommended = max(lo_bound, min(hi_bound, baseline_sec + delta_sec))
        verdicts[tname] = TrackReadinessVerdict(
            track=tname,
            track_id=tid,
            horizon=horizon,
            optuna_ready=optuna_ready,
            mature_n=mature_n,
            nyse_sessions_observed=nyse_sessions_observed,
            pending_maturity_n=pending_n,
            missing_shortfall_n=shortfall_n,
            causal_rejected_n=causal_rej_n,
            execution_rejected_n=exec_rej_n,
            ffill_excluded_n=ffill_excl_n,
            eligible_n=eligible_n,
            coverage=coverage,
            mean_net_return_bps=mean_net_return_bps,
            optuna_objective_bps=optuna_objective_bps,
            cpcv_pbo=valid_pbo,
            xnys_calendar_status=cal_result.status,
            xnys_calendar_error_detail=cal_result.error_detail,
            chase_count=chase_cnt,
            chase_rate=chase_rate,
            chase_wilson_ci_lower=chase_lo,
            chase_wilson_ci_upper=chase_hi,
            false_alarm_count=noise_cnt,
            false_alarm_rate=noise_rate,
            false_alarm_wilson_ci_lower=noise_lo,
            false_alarm_wilson_ci_upper=noise_hi,
            direction=direction,
            delta_sec=delta_sec,
            baseline_confirm_sec=baseline_sec,
            recommended_confirm_sec=recommended,
            failure_reasons=tuple(failures),
        )
    return verdicts


class SymbolQuarantineEntry(BaseModel):
    """Time-bounded per-``(track, symbol)`` quarantine anchored to latest contributing event."""

    model_config = ConfigDict(extra="forbid", frozen=True, revalidate_instances="always")

    symbol: str = Field(min_length=1)
    track: TrackId
    horizon: HorizonName
    mature_n: int = Field(ge=MIN_SYMBOL_QUARANTINE_N)
    mean_net_return_bps: Decimal
    chase_trap_count: int = Field(ge=0)
    pre_be_stopouts: int = Field(ge=0)
    reasons: tuple[str, ...]
    evidence_sha256: str = Field(min_length=64, max_length=64)
    quarantined_at_utc: datetime
    ttl_hours: int = Field(ge=1, le=MAX_QUARANTINE_TTL_HOURS)
    expires_at_utc: datetime

    @field_validator("symbol", mode="before")
    @classmethod
    def _validate_sym(cls, value: Any) -> str:
        return _clean_symbol(value)

    @field_validator("quarantined_at_utc")
    @classmethod
    def _validate_quarantined_at(cls, value: datetime) -> datetime:
        return assert_not_sealed_holdout(value, context="quarantine.quarantined_at_utc")

    @field_validator("expires_at_utc")
    @classmethod
    def _validate_expires_at(cls, value: datetime) -> datetime:
        return _ensure_utc(value, field_name="quarantine.expires_at_utc")

    @model_validator(mode="after")
    def _validate_ttl_consistency(self) -> SymbolQuarantineEntry:
        expected_expiry = self.quarantined_at_utc + timedelta(hours=self.ttl_hours)
        if self.expires_at_utc != expected_expiry:
            raise ValueError(
                f"expires_at_utc ({self.expires_at_utc.isoformat()}) must equal "
                f"quarantined_at_utc + {self.ttl_hours}h ({expected_expiry.isoformat()})"
            )
        if not self.reasons:
            raise ValueError("quarantine entry must include at least one reason")
        if not _HEX64_RE.fullmatch(self.evidence_sha256):
            raise ValueError("evidence_sha256 must be 64-char lowercase hex")
        return self

    def is_active(self, as_of_utc: datetime) -> bool:
        now_dt = assert_not_sealed_holdout(as_of_utc, context="quarantine.as_of_utc")
        return self.quarantined_at_utc <= now_dt < self.expires_at_utc


def evaluate_symbol_quarantines(
    outcomes: Sequence[Mapping[str, Any]],
    *,
    horizon: HorizonName,
    as_of_utc: datetime,
    min_symbol_n: int = MIN_SYMBOL_QUARANTINE_N,
    ttl_hours: int = DEFAULT_QUARANTINE_TTL_HOURS,
    lookback_hours: int | None = None,
    superseded_evidence_digests: frozenset[str] = frozenset(),
) -> tuple[SymbolQuarantineEntry, ...]:
    """Identify toxic ``(track, symbol)`` pairs with ``mature_n >= 3`` & non-self-renewing TTL."""
    if min_symbol_n < MIN_SYMBOL_QUARANTINE_N:
        raise ValueError(
            f"min_symbol_n ({min_symbol_n}) cannot be below floor {MIN_SYMBOL_QUARANTINE_N}"
        )
    if not (1 <= ttl_hours <= MAX_QUARANTINE_TTL_HOURS):
        raise ValueError(f"ttl_hours ({ttl_hours}) must lie in [1, {MAX_QUARANTINE_TTL_HOURS}]")
    now_dt = assert_not_sealed_holdout(as_of_utc, context="quarantines.as_of_utc")
    eff_lookback = ttl_hours if lookback_hours is None else int(lookback_hours)
    if eff_lookback < 1:
        raise ValueError(f"lookback_hours must be >= 1, got {eff_lookback}")
    window_start = now_dt - timedelta(hours=eff_lookback)

    # Deduplicate by event_id for the exact horizon, ban holdout timestamps, and enforce
    # causal cutoff window_end_utc=now_dt so post-cutoff grades never trigger retrospective
    # quarantines!
    deduped_all = _filter_and_dedupe_horizon_rows(outcomes, horizon=horizon, window_end_utc=now_dt)

    by_track_symbol: dict[tuple[TrackId, str], list[tuple[str, datetime, Mapping[str, Any]]]] = (
        defaultdict(list)
    )
    for eid, fired_dt, row in deduped_all:
        if fired_dt > now_dt or fired_dt < window_start:
            continue
        if row.get("maturity_state") != "MATURE_GRADED":
            continue
        raw_graded = row.get("graded_at")
        if raw_graded is None:
            continue
        graded_dt = _parse_utc_value(raw_graded, field_name="row.graded_at")
        _, _, maturity_ts, _ = _compute_horizon_window(fired_dt, horizon)
        if graded_dt < maturity_ts or graded_dt > now_dt:
            continue
        if row.get("execution_state") == "REJECTED_EXECUTION_GATE":
            continue
        if _parse_optional_bool_flag(row.get("ffill_no_trade"), field_name="ffill_no_trade"):
            continue
        raw_sym = row.get("symbol")
        if not isinstance(raw_sym, str) or not raw_sym.strip():
            raise ValueError("Mature outcome row missing symbol")
        # Require explicit track (P1-17: never default to 1, never pool Track 1 & Track 2!)
        tid = _resolve_track_id(row.get("track"))
        by_track_symbol[(tid, _clean_symbol(raw_sym))].append((eid, fired_dt, row))

    entries: list[SymbolQuarantineEntry] = []
    for tid, sym in sorted(by_track_symbol):
        sym_tuples = by_track_symbol[(tid, sym)]
        sym_n = len(sym_tuples)
        if sym_n < min_symbol_n:
            continue

        nets = [
            _parse_decimal(r["net_return_bps"], field_name="net_return_bps")
            for _, _, r in sym_tuples
            if r.get("net_return_bps") is not None
        ]
        if len(nets) < min_symbol_n:
            continue
        mean_net = _q4(sum(nets, _ZERO) / Decimal(len(nets)))
        chase_cnt = sum(
            1 for _, _, r in sym_tuples if r.get("classification") == "POST_INCENTIVE_CHASE_TRAP"
        )
        noise_cnt = sum(
            1 for _, _, r in sym_tuples if r.get("classification") == "FALSE_ALARM_NOISE"
        )
        unclassified_loss_cnt = sum(
            1
            for _, _, r in sym_tuples
            if (
                not isinstance(r.get("classification"), str)
                or r.get("classification") not in _VALID_MATURE_CLASSIFICATIONS
            )
            and r.get("net_return_bps") is not None
            and _parse_decimal(r["net_return_bps"], field_name="net_return_bps") < _ZERO
        )
        pre_be_stops = sum(
            1
            for _, _, r in sym_tuples
            if _parse_optional_bool_flag(
                r.get("stopped_out_before_be"), field_name="stopped_out_before_be"
            )
        )
        adverse_share = Decimal(chase_cnt + noise_cnt + unclassified_loss_cnt) / Decimal(sym_n)

        reasons: list[str] = []
        if chase_cnt >= 2 and mean_net <= Decimal("-100"):
            reasons.append("CHASE_TRAP_DEEP_NEGATIVE_NET_BPS")
        if adverse_share >= Decimal("0.75") and mean_net < Decimal("-50"):
            reasons.append("HIGH_ADVERSE_FAILURE_RATE")
        if unclassified_loss_cnt >= 2 and mean_net <= Decimal("-100"):
            reasons.append("UNCLASSIFIED_DEEP_NEGATIVE_NET_BPS")
        if pre_be_stops >= 3:
            reasons.append("REPEATED_PRE_BE_STOPOUTS")

        if reasons:
            # P1-16: Anchor TTL to latest contributing event's fired_at_utc (never self-renewing!)
            latest_fired = max(dt for _, dt, _ in sym_tuples)
            ev_digest = hashlib.sha256(
                json.dumps(
                    {
                        "track": tid,
                        "symbol": sym,
                        "horizon": horizon,
                        "event_ids": sorted(eid for eid, _, _ in sym_tuples),
                    },
                    sort_keys=True,
                    separators=(",", ":"),
                ).encode("utf-8")
            ).hexdigest()
            if ev_digest in superseded_evidence_digests:
                continue
            entries.append(
                SymbolQuarantineEntry(
                    symbol=sym,
                    track=tid,
                    horizon=horizon,
                    mature_n=sym_n,
                    mean_net_return_bps=mean_net,
                    chase_trap_count=chase_cnt,
                    pre_be_stopouts=pre_be_stops,
                    reasons=tuple(reasons),
                    evidence_sha256=ev_digest,
                    quarantined_at_utc=latest_fired,
                    ttl_hours=ttl_hours,
                    expires_at_utc=latest_fired + timedelta(hours=ttl_hours),
                )
            )
    return tuple(entries)


class PaperLaneQuarantinePolicy(BaseModel):
    """Fail-closed quarantine policy for ``ALPACA_PA1`` / ``ALPACA_PA3`` (never record-only)."""

    model_config = ConfigDict(extra="forbid", frozen=True, revalidate_instances="always")

    enforced_lanes: tuple[str, ...] = ("ALPACA_PA1", "ALPACA_PA3")
    record_only: Literal[False] = False
    paper_breaker_record_only: Literal[False] = False
    paper_only: Literal[True] = PAPER_ONLY
    live_execution_enabled: Literal[False] = LIVE_EXECUTION_ENABLED
    order_eligible: Literal[False] = ORDER_ELIGIBLE
    semi_auto_confirmed: Literal[False] = SEMI_AUTO_CONFIRMED
    mac_broker_ports: Literal[0] = MAC_BROKER_PORTS

    @model_validator(mode="after")
    def _ensure_required_lanes_enforced(self) -> PaperLaneQuarantinePolicy:
        raw_lanes = [lane.strip().upper() for lane in self.enforced_lanes]
        if any(not ln for ln in raw_lanes):
            raise ValueError("enforced_lanes cannot contain blank lane names")
        lane_set = set(raw_lanes)
        for ln in lane_set:
            if "LIVE" in ln:
                raise ValueError(f"Live lane forbidden in paper quarantine policy: {ln!r}")
        if lane_set != ENFORCED_PAPER_LANES:
            missing = sorted(ENFORCED_PAPER_LANES - lane_set)
            unauthorized = sorted(lane_set - ENFORCED_PAPER_LANES)
            raise ValueError(
                f"enforced_lanes must equal exact ENFORCED_PAPER_LANES "
                f"{sorted(ENFORCED_PAPER_LANES)} (missing={missing}, unauthorized={unauthorized})"
            )
        object.__setattr__(self, "enforced_lanes", tuple(sorted(lane_set)))
        return self

    def model_copy(self, *, update: Mapping[str, Any] | None = None, deep: bool = False) -> Self:
        copied = super().model_copy(update=update, deep=deep)
        return self.__class__.model_validate(copied.model_dump())


class PaperLaneEntryDecision(BaseModel):
    """Fail-closed entry gate decision for ``ALPACA_PA1`` / ``ALPACA_PA3``."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    lane_account: str
    symbol: str
    allowed: bool
    action: Literal[
        "ALLOW",
        "ALLOW_PROTECTIVE_EXIT",
        "ALLOW_EXPIRED_QUARANTINE",
        "BLOCK",
    ]
    enforcement_mode: Literal["HARD_BLOCK"] = "HARD_BLOCK"
    reason: str
    expires_at_utc: datetime | None = None
    paper_only: Literal[True] = PAPER_ONLY
    live_execution_enabled: Literal[False] = LIVE_EXECUTION_ENABLED
    order_eligible: Literal[False] = ORDER_ELIGIBLE
    semi_auto_confirmed: Literal[False] = SEMI_AUTO_CONFIRMED
    mac_broker_ports: Literal[0] = MAC_BROKER_PORTS


def _scan_record_only_config(obj: Any, *, _seen: set[int] | None = None) -> str | None:
    """Recursively scan nested config mappings/sequences with cycle guard for record-only."""
    seen = _seen if _seen is not None else set()
    if isinstance(obj, Mapping):
        oid = id(obj)
        if oid in seen:
            return "CYCLIC_LANE_CONFIG_FAIL_CLOSED"
        seen.add(oid)
        try:
            for raw_key, raw_val in obj.items():
                norm_key = re.sub(r"[^A-Z]", "", str(raw_key).upper())
                if "RECORDONLY" in norm_key and raw_val is not None:
                    try:
                        flag_val = _coerce_strict_bool(raw_val, field_name=str(raw_key))
                    except ValueError:
                        return "MALFORMED_RECORD_ONLY_FLAG_FAIL_CLOSED"
                    if flag_val is True:
                        return "PAPER_BREAKER_RECORD_ONLY_FORBIDDEN"
                nested = _scan_record_only_config(raw_val, _seen=seen)
                if nested is not None:
                    return nested
        finally:
            seen.discard(oid)
    elif isinstance(obj, str):
        if "RECORDONLY" in re.sub(r"[^A-Z]", "", obj.upper()):
            return "PAPER_BREAKER_RECORD_ONLY_FORBIDDEN"
    elif isinstance(obj, Sequence) and not isinstance(obj, (bytes, bytearray)):
        oid = id(obj)
        if oid in seen:
            return "CYCLIC_LANE_CONFIG_FAIL_CLOSED"
        seen.add(oid)
        try:
            for item in obj:
                nested = _scan_record_only_config(item, _seen=seen)
                if nested is not None:
                    return nested
        finally:
            seen.discard(oid)
    return None


def evaluate_paper_lane_entry_gate(
    *,
    lane_account: str,
    symbol: str,
    as_of_utc: datetime,
    quarantine_entries: Sequence[SymbolQuarantineEntry] | None,
    track: TrackId | None = None,
    policy: PaperLaneQuarantinePolicy | None = None,
    raw_lane_config: Mapping[str, Any] | None = None,
    is_protective_exit: bool = False,
) -> PaperLaneEntryDecision:
    """Enforce fail-closed blocks on exact paper lanes FIRST (never ``record_only`` or live)."""
    eff_policy = (
        PaperLaneQuarantinePolicy.model_validate(policy)
        if policy is not None
        else PaperLaneQuarantinePolicy()
    )
    lane_u = lane_account.strip().upper() if isinstance(lane_account, str) else ""
    sym = _clean_symbol(symbol)
    now_dt = assert_not_sealed_holdout(as_of_utc, context="paper_lane.as_of_utc")

    # P0-1 + R2 P1-1: Validate exact module ENFORCED_PAPER_LANES FIRST (never policy superset!)
    if "LIVE" in lane_u:
        return PaperLaneEntryDecision(
            lane_account=lane_u,
            symbol=sym,
            allowed=False,
            action="BLOCK",
            reason="LIVE_LANE_FORBIDDEN_PAPER_ONLY",
        )
    if not lane_u or lane_u not in ENFORCED_PAPER_LANES or lane_u not in eff_policy.enforced_lanes:
        return PaperLaneEntryDecision(
            lane_account=lane_u,
            symbol=sym,
            allowed=False,
            action="BLOCK",
            reason="UNRECOGNIZED_PAPER_LANE_FAIL_CLOSED",
        )

    # Protective exits on a VERIFIED paper lane are never blocked by entry quarantine
    if is_protective_exit:
        return PaperLaneEntryDecision(
            lane_account=lane_u,
            symbol=sym,
            allowed=True,
            action="ALLOW_PROTECTIVE_EXIT",
            reason="PROTECTIVE_EXIT_ALWAYS_PERMITTED",
        )

    # Reject any attempt to operate enforced paper lanes in record_only mode FAIL-CLOSED!
    if raw_lane_config is not None:
        ro_reason = _scan_record_only_config(raw_lane_config)
        if ro_reason is not None:
            return PaperLaneEntryDecision(
                lane_account=lane_u,
                symbol=sym,
                allowed=False,
                action="BLOCK",
                reason=ro_reason,
            )

    if quarantine_entries is None:
        return PaperLaneEntryDecision(
            lane_account=lane_u,
            symbol=sym,
            allowed=False,
            action="BLOCK",
            reason="QUARANTINE_REGISTRY_UNAVAILABLE_FAIL_CLOSED",
        )

    matched = [
        e for e in quarantine_entries if e.symbol == sym and (track is None or e.track == track)
    ]
    active_entries = [e for e in matched if e.is_active(now_dt)]
    if active_entries:
        latest_expiry = max(e.expires_at_utc for e in active_entries)
        return PaperLaneEntryDecision(
            lane_account=lane_u,
            symbol=sym,
            allowed=False,
            action="BLOCK",
            reason="SYMBOL_QUARANTINED_ACTIVE",
            expires_at_utc=latest_expiry,
        )

    if matched:
        latest_expiry = max(e.expires_at_utc for e in matched)
        return PaperLaneEntryDecision(
            lane_account=lane_u,
            symbol=sym,
            allowed=True,
            action="ALLOW_EXPIRED_QUARANTINE",
            reason="SYMBOL_QUARANTINE_TTL_EXPIRED",
            expires_at_utc=latest_expiry,
        )

    return PaperLaneEntryDecision(
        lane_account=lane_u,
        symbol=sym,
        allowed=True,
        action="ALLOW",
        reason="SYMBOL_CLEAR_FOR_PAPER_LANE",
    )


__all__ = [
    "ALLOWED_PROMOTION_DATA_ORIGINS",
    "ALLOWED_SIP_FEEDS",
    "ALL_MATURITY_STATES",
    "ALL_TRACKS",
    "BANNED_PROVENANCE_TOKENS",
    "CHASE_TIGHTEN_THRESHOLD",
    "DEFAULT_BAR_CHUNK_SIZE",
    "DEFAULT_LIVE_CLOCK_SKEW_SEC",
    "DEFAULT_MAX_QUOTE_AGE_SEC",
    "DEFAULT_QUARANTINE_TTL_HOURS",
    "DEFAULT_SHORTFALL_GRACE_SEC",
    "ENFORCED_PAPER_LANES",
    "EXPECTED_RISK_KERNEL_SHA256",
    "FALSE_ALARM_WIDEN_THRESHOLD",
    "HARD_MAX_QUOTE_AGE_SEC",
    "HARD_MAX_TOKEN_BUCKET_RPM",
    "LIVE_EXECUTION_ENABLED",
    "MAC_BROKER_PORTS",
    "MAX_CPCV_PBO_EXCLUSIVE",
    "MIN_EXT_OBSERVED_BAR_RATIO",
    "MIN_PER_TRACK_COVERAGE",
    "MIN_PER_TRACK_MATURE_N",
    "MIN_PER_TRACK_NYSE_SESSIONS",
    "MIN_SYMBOL_QUARANTINE_N",
    "NEAR_DUPLICATE_WINDOW_SEC",
    "ORDER_ELIGIBLE",
    "PAPER_ONLY",
    "SCHEMA_VERSION",
    "SEMI_AUTO_CONFIRMED",
    "TRACK_1_STOP_LIMIT_COLLAR_BPS",
    "TRACK_1_TECHNICAL_SECTOR_MID_LARGE",
    "TRACK_2_SMALL_CAP_EARLY_EXTREME",
    "TRACK_2_STOP_LIMIT_COLLAR_BPS",
    "TRACK_CONFIRM_BOUNDS_SEC",
    "WILSON_Z_95",
    "AlpacaReadTokenBucket",
    "AlpacaSipCaptureAdapter",
    "CalendarLookupStatus",
    "CanonicalAlertEvent",
    "CollaredStopExecutionResult",
    "EntrySipQuote",
    "ForwardSipBar",
    "IntegerShareAllocationError",
    "IntegerTrancheAllocation",
    "MissingExitQuoteError",
    "NbboQuote",
    "PaperLaneEntryDecision",
    "PaperLaneQuarantinePolicy",
    "PromotionDatasetGateResult",
    "PromotionGateRejectedError",
    "RealizedExecutionCosts",
    "RiskKernelImmutabilityError",
    "SealedHoldoutViolationError",
    "ShortEligibilityError",
    "SipCaptureStore",
    "SipHorizonOutcomeRecord",
    "SymbolQuarantineEntry",
    "TrackReadinessVerdict",
    "XnysCalendarLookupResult",
    "allocate_integer_tranches",
    "assert_not_sealed_holdout",
    "assert_promotion_dataset_accepted",
    "ceil_minute_utc",
    "compute_canonical_event_id",
    "compute_dataset_sha256",
    "compute_date_invariant_content_fingerprint",
    "compute_et_rth_close_utc",
    "compute_evidence_content_tokens",
    "compute_per_event_content_fingerprints",
    "compute_realized_execution_costs",
    "compute_wilson_ci",
    "evaluate_horizon_outcome",
    "evaluate_paper_lane_entry_gate",
    "evaluate_per_track_readiness",
    "evaluate_promotion_dataset_gate",
    "evaluate_symbol_quarantines",
    "is_stressed_lossless_breakeven",
    "lookup_previous_xnys_session",
    "resample_forward_bars_polars",
    "resolve_event_side_from_parent_config",
    "resolve_stop_limit_collar_bps",
    "select_session_feed_plan",
    "simulate_collared_stop_execution",
    "validate_entry_nbbo_quote",
    "validate_short_eligibility",
    "verify_risk_kernel_sha256",
]
