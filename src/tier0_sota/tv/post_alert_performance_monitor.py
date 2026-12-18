"""True SOTA Post-Alert Performance Monitor & Early-Meta-Trend Grading Engine.

Implements schema ``tier0.alert-after-performance.v1`` as a strictly read-only,
paper-only diagnostic and compounding calibration feed:

- Immutable safety invariants:
  ``paper_only=True``, ``live_execution_enabled=False``, ``order_eligible=False``,
  ``semi_auto_confirmed=False``, ``mac_broker_ports=0``, plus fail-closed
  SHA-256 verification of immutable ``src/tier0_sota/risk.py``.
- Strict point-in-time causal & denominator hygiene (aligned with Desk Item 977):
  - Never copies post-alert or unstamped mover context fields onto alerts
    (requires explicit per-observation timestamp ``obs_ts_utc <= alert_ts_utc``).
  - Never inherits manifest ``generated_at_utc`` for unstamped mover prices or
    alert timestamps; unstamped price rows fail closed and are counted.
  - Enforces explicit min/max/future horizon window bounds
    (``min_horizon_sec > 0``, bounded ``max_horizon_sec``, rejects snapshots and
    alerts with timestamps after ``generated_at_utc``).
  - Clips OHLC bars that straddle ``alert_ts_utc`` (``bar_open_ts_utc < alert_ts_utc``
    or unknown ``bar_open_ts_utc``) to close-only so pre-alert extremes never leak.
  - Fails closed on missing/invalid ``side`` or wrong-side/invalid ``stop_price``
    (never guesses ``BUY`` or silently falls back to synthetic 150bp stops).
  - Keeps ``causal_rejected_count`` / ``causal_rejected_alerts_count`` strictly
    alert-scoped so ``usable_denominator + missing_horizon_count +
    causal_rejected_alerts_count == total_alerts_ingested`` ALWAYS holds (raising
    fail-closed on any violation), tracking rejected bar observations separately.
  - Full ingestion audit accounting raw, skipped, exact-deduplicated, and
    colliding ``alert_id`` events without silently dropping distinct alerts.
- Exact ``Decimal`` stop-aware realized excursion/return math, same-bar
  arm-and-reverse handling, gap-through stop fill realism, T1 breakeven lock
  flooring, 4-tier lossless ladder progression (``NONE``, ``T1_BE_10BP``,
  ``T2_1R_LOCK_045R``, ``T3_2R_LOCK_135R``, ``T4_3R_CLIMAX_REV``), Track 1 vs
  Track 2 segmentation honoring explicit ``opportunity_track``, Optuna-ready
  per-track ``compounding_tuning_signals``, and canonical SHA-256 seal.
"""

from __future__ import annotations

import argparse
import functools
import hashlib
import hmac
import io
import json
import math
import os
import re
import stat
import sys
import tempfile
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta, timezone
from decimal import Decimal, InvalidOperation, localcontext
from pathlib import Path
from typing import Any, Final, Literal
from zoneinfo import ZoneInfo

import duckdb
import pandas_market_calendars as mcal
import polars as pl

from tier0_sota import risk as _risk
from tier0_sota.tv.post_alert_grader import (
    FIT_CUTOFF_DATE,
    MAX_CPCV_PBO_EXCLUSIVE,
    MIN_COVERAGE_RATIO_PER_TRACK,
    MIN_MATURE_ALERTS_PER_TRACK,
    MIN_NYSE_SESSIONS_PER_TRACK,
    SEALED_HOLDOUT_END,
    SEALED_HOLDOUT_START,
    GradingMode,
    HoldoutLeakageError,
    assert_temporal_wall_allowed,
    compute_monotonic_optuna_objective_bps,
)
from tier0_sota.tv.subsecond_ignition import (
    TRACK_1_MIN_DOLLAR_VOL_USD,
    TRACK_1_MIN_PRICE_USD,
)

SCHEMA_VERSION: Final[Literal["tier0.alert-after-performance.v1"]] = (
    "tier0.alert-after-performance.v1"
)
EXPECTED_RISK_KERNEL_SHA256: Final[str] = (
    "ad8071dcd4196c4c529c02107114ebfdda6692bc9d7c220031f1b19ea3e4d847"
)

PAPER_ONLY: Final[Literal[True]] = True
LIVE_EXECUTION_ENABLED: Final[Literal[False]] = False
ORDER_ELIGIBLE: Final[Literal[False]] = False
SEMI_AUTO_CONFIRMED: Final[Literal[False]] = False
MAC_BROKER_PORTS: Final[Literal[0]] = 0

SEALED_HOLDOUT_START_DATE: Final[date] = SEALED_HOLDOUT_START
SEALED_HOLDOUT_END_DATE: Final[date] = SEALED_HOLDOUT_END


def _is_sealed_holdout_dt(dt: datetime) -> bool:
    """Return ``True`` if ``dt`` falls inside sealed holdout ``2026-10-02..2026-10-15`` (UTC/ET)."""
    utc_dt = dt.astimezone(UTC)
    utc_d = utc_dt.date()
    try:
        ny_d = utc_dt.astimezone(_NY_TZ).date()
    except (OverflowError, ValueError):
        ny_d = utc_d
    return (SEALED_HOLDOUT_START <= utc_d <= SEALED_HOLDOUT_END) or (
        SEALED_HOLDOUT_START <= ny_d <= SEALED_HOLDOUT_END
    )


def _record_touches_sealed_holdout(rec: Mapping[str, Any]) -> bool:
    """Return ``True`` if a graded record carries any sealed-holdout timestamp or rejection."""
    if rec.get("pending_reason") == "SEALED_HOLDOUT_WINDOW_REJECTED":
        return True
    for ts_key in ("alert_ts_utc", "eval_ts_utc", "stop_exit_ts_utc"):
        raw = rec.get(ts_key)
        if isinstance(raw, str) and raw.strip():
            try:
                parsed = _parse_utc_dt(raw, field_name=ts_key)
            except (CausalGuardViolationError, ValueError):
                continue
            if _is_sealed_holdout_dt(parsed):
                return True
        elif isinstance(raw, datetime) and raw.tzinfo is not None and _is_sealed_holdout_dt(raw):
            return True
    return False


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
AlertSide = Literal["LONG", "SHORT"]
AlertClassification = Literal[
    "TRUE_EARLY_META_TREND",
    "EXTENDED_ENTRY_WINNER",
    "POST_INCENTIVE_CHASE_TRAP",
    "FALSE_ALARM_NOISE",
    "PENDING_OUTCOME",
]
LosslessTier = Literal[
    "NONE",
    "T1_BE_10BP",
    "T2_1R_LOCK_045R",
    "T3_2R_LOCK_135R",
    "T4_3R_CLIMAX_REV",
]

ALL_CLASSIFICATIONS: Final[tuple[AlertClassification, ...]] = (
    "TRUE_EARLY_META_TREND",
    "EXTENDED_ENTRY_WINNER",
    "POST_INCENTIVE_CHASE_TRAP",
    "FALSE_ALARM_NOISE",
    "PENDING_OUTCOME",
)
ALL_LOSSLESS_TIERS: Final[tuple[LosslessTier, ...]] = (
    "NONE",
    "T1_BE_10BP",
    "T2_1R_LOCK_045R",
    "T3_2R_LOCK_135R",
    "T4_3R_CLIMAX_REV",
)
ALL_TRACKS: Final[tuple[TrackName, ...]] = (
    TRACK_1_TECHNICAL_SECTOR_MID_LARGE,
    TRACK_2_SMALL_CAP_EARLY_EXTREME,
)

_ZERO: Final[Decimal] = Decimal("0")
_ONE: Final[Decimal] = Decimal("1")
_TWO: Final[Decimal] = Decimal("2")
_BPS_MULT: Final[Decimal] = Decimal("10000")
_QUANT_4: Final[Decimal] = Decimal("0.0001")
_MAX_ABS_DECIMAL: Final[Decimal] = Decimal("1e15")
_MIN_POSITIVE_DECIMAL: Final[Decimal] = Decimal("1e-12")
_MIN_RELATIVE_RISK: Final[Decimal] = Decimal("1e-8")
_MAX_ABS_INT: Final[int] = 10**15
_DEFAULT_RULE612_STOP_PCT: Final[Decimal] = Decimal("0.015")
DEFAULT_COST_BPS_PER_SIDE: Final[Decimal] = Decimal("4.0")
DEFAULT_MIN_HORIZON_SEC: Final[int] = 60
DEFAULT_MAX_HORIZON_SEC: Final[int] = 28_800
DEFAULT_MAX_MOVER_CONTEXT_AGE_SEC: Final[int] = 14_400
DEFAULT_MIN_OPTUNA_USABLE_ALERTS: Final[int] = MIN_MATURE_ALERTS_PER_TRACK
DEFAULT_MIN_NYSE_SESSIONS: Final[int] = MIN_NYSE_SESSIONS_PER_TRACK
DEFAULT_MIN_COVERAGE_RATIO: Final[float] = MIN_COVERAGE_RATIO_PER_TRACK
DEFAULT_MAX_CPCV_PBO_EXCLUSIVE: Final[float] = MAX_CPCV_PBO_EXCLUSIVE
DEFAULT_GRADING_MODE: Final[GradingMode] = "LIVE_RECORD_SHADOW"
HOLDOUT_ROWS_OPENED: Final[Literal[0]] = 0
DEFAULT_FORWARD_SNAPSHOTS_FILENAME: Final[str] = "forward_snapshots.jsonl"
FORWARD_SNAPSHOT_RECORD_SCHEMA: Final[str] = "tier0.sip-forward-snapshot.v1"

_ISO_STRICT_EXT_TZ_RE: Final[re.Pattern[str]] = re.compile(
    r"^(?P<year>\d{4})-(?P<month>\d{2})-(?P<day>\d{2})[Tt ]"
    r"(?P<hour>\d{2}):(?P<minute>\d{2})(?::(?P<second>\d{2})(?:[.,](?P<frac>\d+))?)?"
    r"(?P<tz>[Zz]|[+-](?:[01]\d|2[0-3])(?::?[0-5]\d)?)\Z",
    re.ASCII,
)
_ISO_STRICT_BASIC_TZ_RE: Final[re.Pattern[str]] = re.compile(
    r"^(?P<year>\d{4})(?P<month>\d{2})(?P<day>\d{2})[Tt ]"
    r"(?P<hour>\d{2})(?P<minute>\d{2})(?:(?P<second>\d{2})(?:[.,](?P<frac>\d+))?)?"
    r"(?P<tz>[Zz]|[+-](?:[01]\d|2[0-3])(?::?[0-5]\d)?)\Z",
    re.ASCII,
)
_MAX_EPOCH_NS: Final[int] = 9_999_999_999 * 1_000_000_000
_MIN_EPOCH_NS: Final[int] = 1_000_000_000_000_000_000

_NY_TZ: Final[ZoneInfo] = ZoneInfo("America/New_York")
_EPOCH_UTC: Final[datetime] = datetime(1970, 1, 1, tzinfo=UTC)
_NS_PER_SEC: Final[int] = 1_000_000_000
_VALID_GRADING_MODES: Final[frozenset[str]] = frozenset({"FIT_PREWALL", "LIVE_RECORD_SHADOW"})
_CANONICAL_TRACK1_MIN_PRICE_USD: Final[Decimal] = Decimal(str(TRACK_1_MIN_PRICE_USD))
_CANONICAL_TRACK1_MIN_DOLLAR_VOL_USD: Final[Decimal] = Decimal(str(TRACK_1_MIN_DOLLAR_VOL_USD))

_T1_BE_BPS_THRESHOLD: Final[Decimal] = Decimal("10")
_T1_BE_LOCK_PCT: Final[Decimal] = Decimal("0.0010")
_T2_TRIGGER_R: Final[Decimal] = Decimal("1.0")
_T2_LOCK_R: Final[Decimal] = Decimal("0.45")
_T3_TRIGGER_R: Final[Decimal] = Decimal("2.0")
_T3_LOCK_R: Final[Decimal] = Decimal("1.35")
_T4_TRIGGER_R: Final[Decimal] = Decimal("3.0")
_T4_LOCK_R: Final[Decimal] = Decimal("2.35")

_EARLY_META_MAX_ADVERSE_R: Final[Decimal] = Decimal("-0.75")
_IMMEDIATE_FADE_MAX_MFE_BPS: Final[Decimal] = Decimal("5")
_IMMEDIATE_FADE_MIN_ADVERSE_R: Final[Decimal] = Decimal("-1.0")
_IMMEDIATE_FADE_MIN_ADVERSE_BPS: Final[Decimal] = Decimal("-75")

_TRACK1_BASELINE_CONFIRM_SEC: Final[int] = 87
_TRACK2_BASELINE_CONFIRM_SEC: Final[int] = 83
_TRACK1_CHASE_DAILY_PCT: Final[Decimal] = Decimal("25.0")
_TRACK2_CHASE_DAILY_PCT: Final[Decimal] = Decimal("40.0")
_TRACK2_MAX_PRICE_USD: Final[Decimal] = Decimal("15.0")
_TRACK2_MAX_DOLLAR_VOL_USD: Final[Decimal] = Decimal("50000000")

_PARABOLIC_STAGES: Final[frozenset[str]] = frozenset(
    {"PARABOLIC_CLIMAX_SURGE", "CLIMAX_EXHAUSTION"}
)
_SMALLCAP_STAGES: Final[frozenset[str]] = frozenset(
    {
        "EARLY_STAGE_IGNITION",
        "EARLY_RUNNER_SCOUT",
        "ACTIVE_EXTREME_EXPANSION",
        "PARABOLIC_CLIMAX_SURGE",
    }
)
_TRACK1_LIQUIDITY_TIERS: Final[frozenset[str]] = frozenset(
    {"FLAGSHIP_LIQUID", "LARGE_CAP_LIQUID", "MID_CAP_LIQUID", "SECTOR_ETF"}
)
_HEX_CHARS: Final[frozenset[str]] = frozenset("0123456789abcdef")
_MOVER_SECTIONS: Final[tuple[str, ...]] = (
    "entries",
    "first_hint_unusual_volume_movers",
    "early_stage_ignition_movers",
    "unusual_volume_anomalies",
    "full_market_top_movers",
)
_MOVER_SECTION_PRIORITY: Final[dict[str, int]] = {
    name: idx for idx, name in enumerate(_MOVER_SECTIONS)
}
_DUCKDB_SESSION_LOCKDOWN: Final[tuple[str, ...]] = (
    "SET enable_external_access = false",
    "SET autoload_known_extensions = false",
    "SET autoinstall_known_extensions = false",
    "SET lock_configuration = true",
)
_DUCKDB_STAGED_PRESETS_QUERY: Final[str] = (
    "SELECT alert_id, symbol, side, session, trigger_price, stop_price, staged_at_utc, "
    "setup_archetype, rvol, darkpool_trf_ratio, hidden_volume_ratio, peak_confirmed, status "
    "FROM tv_staged_presets"
)
_UTC_MIN: Final[datetime] = datetime(1, 1, 1, tzinfo=UTC)


class RiskKernelImmutabilityError(RuntimeError):
    """Raised fail-closed when immutable ``src/tier0_sota/risk.py`` SHA-256 diverges."""


class CausalGuardViolationError(ValueError):
    """Raised fail-closed when required timestamps or safety invariants are malformed."""


def verify_risk_kernel_sha256(risk_path: Path | None = None) -> str:
    """Verify immutable ``src/tier0_sota/risk.py`` SHA-256 digest before emitting output."""
    target = risk_path if risk_path is not None else Path(_risk.__file__).resolve()
    if not target.is_file():
        raise RiskKernelImmutabilityError(f"Risk kernel file not found at {target}")
    digest = hashlib.sha256(target.read_bytes()).hexdigest()
    if not hmac.compare_digest(digest, EXPECTED_RISK_KERNEL_SHA256):
        raise RiskKernelImmutabilityError(
            f"Risk kernel SHA-256 mismatch: expected {EXPECTED_RISK_KERNEL_SHA256}, got {digest}"
        )
    return digest


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _is_macos_private_root_alias(ancestor: Path) -> bool:
    return (
        len(ancestor.parts) == 2
        and ancestor.is_symlink()
        and str(ancestor.resolve()) == f"/private{ancestor}"
    )


def _assert_no_symlink_path(path: Path, *, field_name: str) -> None:
    """Reject symlinks on target path and non-OS ancestor directories fail-closed."""
    expanded = path.expanduser()
    if expanded.is_symlink():
        raise CausalGuardViolationError(f"{field_name} cannot be a symlink: {expanded}")
    for ancestor in expanded.parents:
        if ancestor == Path("/") or _is_macos_private_root_alias(ancestor):
            continue
        if ancestor.is_symlink():
            raise CausalGuardViolationError(
                f"{field_name} parent directory cannot be a symlink: {ancestor}"
            )


def _read_regular_file_bytes_nofollow(path: Path, *, field_name: str) -> bytes:
    """Read an existing regular file with O_NOFOLLOW + S_ISREG hygiene."""
    expanded = path.expanduser()
    _assert_no_symlink_path(expanded, field_name=field_name)
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    try:
        fd = os.open(expanded, flags)
    except OSError as exc:
        raise CausalGuardViolationError(
            f"Unable to safely open {field_name} ({path}): {exc}"
        ) from exc
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise CausalGuardViolationError(f"{field_name} must be a regular file: {path}")
        chunks: list[bytes] = []
        while True:
            block = os.read(fd, 65536)
            if not block:
                break
            chunks.append(block)
        return b"".join(chunks)
    finally:
        os.close(fd)


def _read_bytes_and_sha256(path: Path) -> tuple[bytes, str]:
    raw = _read_regular_file_bytes_nofollow(path, field_name="input_file")
    return raw, hashlib.sha256(raw).hexdigest()


def _parse_strict_optional_bool(value: Any, *, field_name: str) -> bool | None:
    if value is None or value == "":
        return None
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered == "true":
            return True
        if lowered == "false":
            return False
    raise ValueError(f"{field_name} must be boolean, got {value!r}")


def _resolve_alert_id(raw_id: Any, fallback: str) -> str:
    if raw_id is not None:
        cleaned = str(raw_id).strip()
        if cleaned:
            return cleaned
    return fallback


def _normalize_symbol(raw: str) -> tuple[str, str | None]:
    """Return ``(canonical_symbol, tv_symbol_or_none)`` stripping exchange prefixes."""
    cleaned = raw.strip().upper()
    if not cleaned:
        raise ValueError("symbol must be non-empty")
    if ":" in cleaned:
        _, sym = cleaned.rsplit(":", 1)
        sym = sym.strip()
        if not sym:
            raise ValueError(f"malformed exchange-prefixed symbol: {raw!r}")
        return sym, cleaned
    return cleaned, None


def _normalize_side(raw: str) -> AlertSide:
    upper = raw.strip().upper()
    if upper in {"BUY", "LONG"}:
        return "LONG"
    if upper in {"SELL", "SHORT"}:
        return "SHORT"
    raise ValueError(f"unsupported alert side {raw!r}; expected BUY/LONG or SELL/SHORT")


def _parse_optional_int(
    value: Any,
    *,
    field_name: str,
    min_value: int | None = None,
) -> int | None:
    if value is None or value == "":
        return None
    if isinstance(value, bool):
        raise ValueError(f"{field_name} cannot be bool")
    if isinstance(value, int):
        parsed = value
    elif isinstance(value, float):
        if not math.isfinite(value) or not value.is_integer():
            raise ValueError(f"{field_name} must be an exact integer, got {value!r}")
        parsed = int(value)
    else:
        try:
            dec = value if isinstance(value, Decimal) else Decimal(str(value).strip())
        except (InvalidOperation, ValueError) as exc:
            raise ValueError(f"{field_name} must be an integer, got {value!r}") from exc
        if not dec.is_finite():
            raise ValueError(f"{field_name} must be finite, got {value!r}")
        if dec.copy_abs() > _MAX_ABS_DECIMAL:
            raise ValueError(f"{field_name} magnitude exceeds {_MAX_ABS_INT}: {value!r}")
        if dec != dec.to_integral_value():
            raise ValueError(f"{field_name} must be an exact integer, got {value!r}")
        parsed = int(dec)
    if abs(parsed) > _MAX_ABS_INT:
        raise ValueError(f"{field_name} magnitude exceeds {_MAX_ABS_INT}: {value!r}")
    if min_value is not None and parsed < min_value:
        raise ValueError(f"{field_name} must be >= {min_value}, got {parsed}")
    return parsed


def _parse_strict_iso_utc_dt_and_ns(
    raw_value: str,
    *,
    field_name: str,
) -> tuple[datetime, int]:
    """Parse strict ASCII calendar ISO-8601 timezone-aware string into (UTC dt, exact ns).

    Supports extended (``YYYY-MM-DD[Tt ]HH:MM[:SS[.,frac]]TZ``) and basic
    (``YYYYMMDD[Tt ]HHMM[SS[.,frac]]TZ``) calendar forms with ``Z``/``z`` or
    ``[+-]HH`` / ``[+-]HHMM`` / ``[+-]HH:MM`` offsets. Never falls back to
    ``datetime.fromisoformat`` and never silently truncates sub-microsecond
    nanoseconds (week-dates, ordinal dates, naive strings, >9 fractional digits,
    and malformed offsets fail closed).
    """
    raw = raw_value.strip()
    if not raw:
        raise CausalGuardViolationError(f"{field_name} cannot be empty")
    match = _ISO_STRICT_EXT_TZ_RE.match(raw) or _ISO_STRICT_BASIC_TZ_RE.match(raw)
    if match is None:
        raise CausalGuardViolationError(
            f"{field_name} is not a valid timezone-aware ISO-8601 timestamp: {raw_value!r}"
        )
    frac = match.group("frac") or ""
    if len(frac) > 9:
        raise CausalGuardViolationError(f"{field_name} exceeds nanosecond precision: {raw_value!r}")
    sub_ns = int(frac.ljust(9, "0")) if frac else 0

    tz_str = match.group("tz")
    if tz_str in {"Z", "z"}:
        offset_td = timedelta(0)
    else:
        sign = 1 if tz_str[0] == "+" else -1
        tz_body = tz_str[1:].replace(":", "")
        tz_h = int(tz_body[:2])
        tz_m = int(tz_body[2:4]) if len(tz_body) == 4 else 0
        offset_td = timedelta(minutes=sign * (tz_h * 60 + tz_m))

    year = int(match.group("year"))
    month = int(match.group("month"))
    day = int(match.group("day"))
    hour = int(match.group("hour"))
    minute = int(match.group("minute"))
    second = int(match.group("second")) if match.group("second") is not None else 0
    try:
        local_dt = datetime(
            year,
            month,
            day,
            hour,
            minute,
            second,
            tzinfo=timezone(offset_td),
        )
        base_utc = local_dt.astimezone(UTC)
    except (ValueError, OverflowError) as exc:
        raise CausalGuardViolationError(
            f"{field_name} is not a valid ISO-8601 timestamp: {raw_value!r}"
        ) from exc

    dt_utc = base_utc.replace(microsecond=sub_ns // 1_000)
    ts_ns = _dt_to_epoch_ns(base_utc, field_name=field_name) + sub_ns
    return dt_utc, ts_ns


def _parse_utc_dt(value: datetime | str | int, *, field_name: str) -> datetime:
    """Parse timezone-aware ISO-8601 string, datetime, or integer epoch-ms/ns into UTC."""
    if isinstance(value, (bool, float)):
        raise CausalGuardViolationError(f"{field_name} cannot be {type(value).__name__}: {value!r}")
    if isinstance(value, datetime):
        dt = value
    elif isinstance(value, int):
        if value <= 0 or value > _MAX_EPOCH_NS:
            raise CausalGuardViolationError(
                f"{field_name} epoch must be finite and positive, got {value!r}"
            )
        if _MIN_EPOCH_NS <= value <= _MAX_EPOCH_NS:
            sec, sub_ns = divmod(value, _NS_PER_SEC)
            return _EPOCH_UTC + timedelta(seconds=sec, microseconds=sub_ns // 1_000)
        if value >= 10**15:
            raise CausalGuardViolationError(f"{field_name} epoch out of range: {value!r}")
        try:
            if value > 10**11:
                sec, ms = divmod(value, 1_000)
                return _EPOCH_UTC + timedelta(seconds=sec, milliseconds=ms)
            return _EPOCH_UTC + timedelta(seconds=value)
        except (OverflowError, OSError, ValueError) as exc:
            raise CausalGuardViolationError(f"{field_name} epoch out of range: {value!r}") from exc
    elif isinstance(value, str):
        dt_utc, _ = _parse_strict_iso_utc_dt_and_ns(value, field_name=field_name)
        return dt_utc
    else:
        raise CausalGuardViolationError(
            f"{field_name} must be a timezone-aware datetime, ISO-8601 string, or int epoch"
        )
    if dt.tzinfo is None or dt.utcoffset() is None:
        raise CausalGuardViolationError(f"{field_name} must be timezone-aware, got {value!r}")
    try:
        return dt.astimezone(UTC)
    except OverflowError as exc:
        raise CausalGuardViolationError(f"{field_name} UTC conversion overflow: {value!r}") from exc


def _dt_to_epoch_ns(dt: datetime, *, field_name: str = "timestamp") -> int:
    """Convert any timezone-aware datetime (year 0001..9999) to exact signed epoch ns."""
    if dt.tzinfo is None or dt.utcoffset() is None:
        raise CausalGuardViolationError(f"{field_name} must be timezone-aware")
    try:
        utc_dt = dt.astimezone(UTC)
    except OverflowError as exc:
        raise CausalGuardViolationError(f"{field_name} UTC conversion overflow: {dt!r}") from exc
    delta = utc_dt - _EPOCH_UTC
    return (delta.days * 86_400 + delta.seconds) * _NS_PER_SEC + delta.microseconds * 1_000


def _parse_utc_dt_and_ns(
    value: Any,
    *,
    field_name: str,
) -> tuple[datetime, int]:
    """Parse timezone-aware timestamp into (UTC datetime, exact integer epoch ns)."""
    if isinstance(value, (bool, float)):
        raise CausalGuardViolationError(f"{field_name} cannot be {type(value).__name__}: {value!r}")
    if isinstance(value, str):
        return _parse_strict_iso_utc_dt_and_ns(value, field_name=field_name)
    if isinstance(value, int):
        if value <= 0 or value > _MAX_EPOCH_NS:
            raise CausalGuardViolationError(
                f"{field_name} epoch must be finite and positive, got {value!r}"
            )
        if _MIN_EPOCH_NS <= value <= _MAX_EPOCH_NS:
            sec, sub_ns = divmod(value, _NS_PER_SEC)
            dt_utc = _EPOCH_UTC + timedelta(seconds=sec, microseconds=sub_ns // 1_000)
            return dt_utc, value
        if value >= 10**15:
            raise CausalGuardViolationError(f"{field_name} epoch out of range: {value!r}")
        try:
            if value > 10**11:
                sec, ms = divmod(value, 1_000)
                dt_utc = _EPOCH_UTC + timedelta(seconds=sec, milliseconds=ms)
                return dt_utc, value * 1_000_000
            dt_utc = _EPOCH_UTC + timedelta(seconds=value)
            return dt_utc, value * _NS_PER_SEC
        except (OverflowError, OSError, ValueError) as exc:
            raise CausalGuardViolationError(f"{field_name} epoch out of range: {value!r}") from exc
    dt_utc = _parse_utc_dt(value, field_name=field_name)
    return dt_utc, _dt_to_epoch_ns(dt_utc, field_name=field_name)


def _polars_frame_to_dicts_preserving_ns(df: pl.DataFrame) -> list[dict[str, Any]]:
    """Convert a Polars DataFrame to row dicts without truncating ``Datetime('ns', tz)``.

    ``pl.DataFrame.to_dicts()`` converts Polars ``Datetime('ns', tz)`` to Python
    ``datetime``, silently truncating sub-microsecond nanoseconds. Extract exact
    integer epoch nanoseconds via ``dt.epoch('ns')`` in Polars for every
    timezone-aware nanosecond Datetime column before ``.to_dicts()`` and render
    non-null entries as exact nanosecond UTC ISO strings. Timezone-naive Datetime
    columns are left untouched so downstream timezone validation fails closed.
    """
    ns_cols: list[str] = [
        name
        for name, dtype in df.schema.items()
        if isinstance(dtype, pl.Datetime)
        and dtype.time_unit == "ns"
        and dtype.time_zone is not None
    ]
    if not ns_cols:
        return [dict(row) for row in df.to_dicts()]
    converted = df.with_columns(pl.col(col).dt.epoch("ns").alias(col) for col in ns_cols)
    rows: list[dict[str, Any]] = []
    for row in converted.to_dicts():
        for col in ns_cols:
            raw_ns = row.get(col)
            if isinstance(raw_ns, int) and not isinstance(raw_ns, bool):
                row[col] = _format_utc_ns(raw_ns)
        rows.append(row)
    return rows


def _format_utc(dt: datetime) -> str:
    return dt.astimezone(UTC).isoformat()


def _format_utc_exact(dt: datetime, ts_ns: int) -> str:
    """Format UTC ISO timestamp preserving sub-microsecond nanoseconds when present."""
    sub_ns = ts_ns % _NS_PER_SEC
    if sub_ns % 1_000 == 0:
        return _format_utc(dt)
    base = dt.astimezone(UTC).replace(microsecond=0).isoformat()
    return f"{base[:-6]}.{sub_ns:09d}+00:00"


def _first_non_none(mapping: Mapping[str, Any], keys: Sequence[str]) -> Any:
    """Return the first key's value that is explicitly not ``None`` (never uses truthiness)."""
    for key in keys:
        val = mapping.get(key)
        if val is not None:
            return val
    return None


def _split_jsonl_lines(text: str) -> list[str]:
    """Split JSONL strictly on LF (``\\n``), stripping one optional trailing CR (``\\r``)."""
    if not text:
        return []
    return [line[:-1] if line.endswith("\r") else line for line in text.split("\n")]


def _resolve_snapshot_dt_and_ns(
    raw_dt: Any,
    explicit_ns: int | None,
    *,
    field_name: str,
) -> tuple[datetime, int]:
    """Resolve and cross-validate a snapshot timestamp + optional exact integer ns."""
    if explicit_ns is not None and (
        isinstance(explicit_ns, bool) or not isinstance(explicit_ns, int)
    ):
        raise CausalGuardViolationError(
            f"{field_name}_ns must be an exact integer, got {explicit_ns!r}"
        )
    if isinstance(raw_dt, datetime):
        dt_utc = _parse_utc_dt(raw_dt, field_name=field_name)
        dt_ns = _dt_to_epoch_ns(dt_utc, field_name=field_name)
        if explicit_ns is not None:
            if not (0 <= explicit_ns - dt_ns < 1_000):
                raise CausalGuardViolationError(
                    f"{field_name} ({dt_ns} ns) disagrees with {field_name}_ns ({explicit_ns})"
                )
            return dt_utc, explicit_ns
        return dt_utc, dt_ns
    dt_utc, parsed_ns = _parse_utc_dt_and_ns(raw_dt, field_name=field_name)
    if explicit_ns is not None:
        if explicit_ns != parsed_ns:
            raise CausalGuardViolationError(
                f"{field_name} ({parsed_ns} ns) disagrees with {field_name}_ns ({explicit_ns})"
            )
        return dt_utc, explicit_ns
    return dt_utc, parsed_ns


def _parse_optional_decimal(
    value: Any,
    *,
    field_name: str,
    strictly_positive: bool = False,
) -> Decimal | None:
    if value is None or value == "":
        return None
    if isinstance(value, bool):
        raise ValueError(f"{field_name} must be numeric, got bool")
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
    if strictly_positive and dec < _MIN_POSITIVE_DECIMAL:
        raise ValueError(
            f"{field_name} below minimum positive bound {_MIN_POSITIVE_DECIMAL}: {value!r}"
        )
    return dec


def _q4(value: Decimal) -> Decimal:
    with localcontext() as ctx:
        ctx.prec = max(ctx.prec, 50)
        return value.quantize(_QUANT_4)


def _dec_str(value: Decimal | None) -> str | None:
    if value is None:
        return None
    return str(_q4(value))


def _canonical_json_bytes(payload: Mapping[str, Any]) -> bytes:
    return json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")


def compute_manifest_sha256(payload: Mapping[str, Any]) -> str:
    """Compute canonical SHA-256 hex seal over payload excluding ``manifest_sha256``."""
    unsigned = {k: v for k, v in payload.items() if k != "manifest_sha256"}
    return hashlib.sha256(_canonical_json_bytes(unsigned)).hexdigest()


def verify_manifest_sha256(manifest: Mapping[str, Any]) -> bool:
    """Verify canonical ``manifest_sha256`` seal integrity, schema, and immutable safety locks."""
    if not isinstance(manifest, Mapping):
        return False
    recorded = manifest.get("manifest_sha256")
    if (
        not isinstance(recorded, str)
        or len(recorded) != 64
        or not all(ch in _HEX_CHARS for ch in recorded)
    ):
        return False
    if manifest.get("schema_version") != SCHEMA_VERSION:
        return False
    if (
        manifest.get("paper_only") is not PAPER_ONLY
        or manifest.get("live_execution_enabled") is not LIVE_EXECUTION_ENABLED
        or manifest.get("order_eligible") is not ORDER_ELIGIBLE
        or manifest.get("semi_auto_confirmed") is not SEMI_AUTO_CONFIRMED
        or type(manifest.get("mac_broker_ports")) is not int
        or manifest.get("mac_broker_ports") != MAC_BROKER_PORTS
        or type(manifest.get("holdout_rows_opened")) is not int
        or manifest.get("holdout_rows_opened") != HOLDOUT_ROWS_OPENED
        or manifest.get("risk_kernel_immutable_verified") is not True
    ):
        return False
    recorded_risk = manifest.get("risk_kernel_sha256")
    if (
        not isinstance(recorded_risk, str)
        or len(recorded_risk) != 64
        or not all(ch in _HEX_CHARS for ch in recorded_risk)
        or not hmac.compare_digest(recorded_risk, EXPECTED_RISK_KERNEL_SHA256)
    ):
        return False
    safety_guards = manifest.get("safety_guards")
    if not isinstance(safety_guards, Mapping) or (
        safety_guards.get("paper_only") is not PAPER_ONLY
        or safety_guards.get("live_execution_enabled") is not LIVE_EXECUTION_ENABLED
        or safety_guards.get("order_eligible") is not ORDER_ELIGIBLE
        or safety_guards.get("semi_auto_confirmed") is not SEMI_AUTO_CONFIRMED
        or type(safety_guards.get("mac_broker_ports")) is not int
        or safety_guards.get("mac_broker_ports") != MAC_BROKER_PORTS
        or type(safety_guards.get("holdout_rows_opened")) is not int
        or safety_guards.get("holdout_rows_opened") != HOLDOUT_ROWS_OPENED
        or safety_guards.get("risk_kernel_immutable_verified") is not True
        or safety_guards.get("risk_kernel_sha256") != EXPECTED_RISK_KERNEL_SHA256
    ):
        return False
    try:
        expected = compute_manifest_sha256(manifest)
    except (TypeError, ValueError):
        return False
    return hmac.compare_digest(recorded, expected)


@dataclass(frozen=True, slots=True)
class AlertEventRecord:
    """Normalized post-alert record from TV cloud cache, grand rank, or staged presets."""

    alert_id: str
    symbol: str
    side: AlertSide | None
    alert_ts_utc: datetime
    entry_price: Decimal | None = None
    stop_price: Decimal | None = None
    source: str = "unknown"
    tv_symbol: str | None = None
    session: str | None = None
    alert_type: str | None = None
    setup_archetype: str | None = None
    opportunity_track: str | None = None
    stage: str | None = None
    early_ignition_detected: bool | None = None
    early_momentum_rocket: bool | None = None
    peak_confirmed: bool | None = None
    daily_change_pct: Decimal | None = None
    intraday_from_open_pct: Decimal | None = None
    liquidity_tier: str | None = None
    price_tier: str | None = None
    is_flagship_liquid: bool | None = None
    dollar_vol: Decimal | None = None
    rvol: Decimal | None = None
    natr_pct: Decimal | None = None
    list_memberships: tuple[str, ...] = ()
    confirm_delay_sec: int | None = None
    explicit_track: TrackName | None = None
    causal_ref_price: Decimal | None = None
    mover_context_status: str = "NONE"
    mover_context_fields: frozenset[str] = frozenset()
    rejected_stop_price: Decimal | None = None
    ingestion_invalid_reason: str | None = None
    alert_ts_ns: int | None = None
    signal_ts_utc: datetime | None = None
    signal_ts_ns: int | None = None

    def __post_init__(self) -> None:
        if not self.alert_id.strip():
            raise ValueError("alert_id must be non-empty")
        sym, parsed_tv = _normalize_symbol(self.symbol)
        object.__setattr__(self, "symbol", sym)
        if self.tv_symbol is None and parsed_tv is not None:
            object.__setattr__(self, "tv_symbol", parsed_tv)
        if self.side is not None:
            object.__setattr__(self, "side", _normalize_side(self.side))
        alert_dt, alert_ns = _resolve_snapshot_dt_and_ns(
            self.alert_ts_utc,
            self.alert_ts_ns,
            field_name="alert_ts_utc",
        )
        object.__setattr__(self, "alert_ts_utc", alert_dt)
        object.__setattr__(self, "alert_ts_ns", alert_ns)
        if self.signal_ts_utc is not None or self.signal_ts_ns is not None:
            if self.signal_ts_utc is not None:
                sig_dt, sig_ns = _resolve_snapshot_dt_and_ns(
                    self.signal_ts_utc,
                    self.signal_ts_ns,
                    field_name="signal_ts_utc",
                )
            else:
                sig_dt, sig_ns = _parse_exact_utc_dt_and_ns(
                    None,
                    field_name="signal_ts_utc",
                    explicit_ns=self.signal_ts_ns,
                )
            object.__setattr__(self, "signal_ts_utc", sig_dt)
            object.__setattr__(self, "signal_ts_ns", sig_ns)
        entry = _parse_optional_decimal(
            self.entry_price, field_name="entry_price", strictly_positive=True
        )
        stop = _parse_optional_decimal(
            self.stop_price, field_name="stop_price", strictly_positive=True
        )
        rej_stop = _parse_optional_decimal(
            self.rejected_stop_price, field_name="rejected_stop_price"
        )
        object.__setattr__(self, "entry_price", entry)
        object.__setattr__(self, "stop_price", stop)
        object.__setattr__(self, "rejected_stop_price", rej_stop)
        if self.side is not None and entry is not None and stop is not None:
            if self.side == "LONG" and (
                stop >= entry or (entry - stop) / entry < _MIN_RELATIVE_RISK
            ):
                raise ValueError(
                    f"LONG stop_price ({stop}) must be strictly below entry_price ({entry}) "
                    f"by at least {_MIN_RELATIVE_RISK} relative risk"
                )
            if self.side == "SHORT" and (
                stop <= entry or (stop - entry) / entry < _MIN_RELATIVE_RISK
            ):
                raise ValueError(
                    f"SHORT stop_price ({stop}) must be strictly above entry_price ({entry}) "
                    f"by at least {_MIN_RELATIVE_RISK} relative risk"
                )
        if self.explicit_track is not None and self.explicit_track not in ALL_TRACKS:
            raise ValueError(
                f"unsupported explicit_track {self.explicit_track!r}; expected one of {ALL_TRACKS}"
            )
        object.__setattr__(
            self,
            "confirm_delay_sec",
            _parse_optional_int(
                self.confirm_delay_sec, field_name="confirm_delay_sec", min_value=0
            ),
        )
        object.__setattr__(
            self,
            "causal_ref_price",
            _parse_optional_decimal(
                self.causal_ref_price, field_name="causal_ref_price", strictly_positive=True
            ),
        )
        object.__setattr__(
            self,
            "daily_change_pct",
            _parse_optional_decimal(self.daily_change_pct, field_name="daily_change_pct"),
        )
        object.__setattr__(
            self,
            "intraday_from_open_pct",
            _parse_optional_decimal(
                self.intraday_from_open_pct, field_name="intraday_from_open_pct"
            ),
        )
        object.__setattr__(
            self,
            "dollar_vol",
            _parse_optional_decimal(self.dollar_vol, field_name="dollar_vol"),
        )
        object.__setattr__(self, "rvol", _parse_optional_decimal(self.rvol, field_name="rvol"))
        object.__setattr__(
            self,
            "natr_pct",
            _parse_optional_decimal(self.natr_pct, field_name="natr_pct"),
        )


@dataclass(frozen=True, slots=True)
class ForwardPriceSnapshot:
    """Strictly timestamped price or OHLC bar snapshot for causal post-alert evaluation.

    For OHLC bars, ``eval_ts_utc`` is the bar close timestamp and ``bar_open_ts_utc``
    (or ``bar_interval_sec``) establishes the bar start time. OHLC extremes are ONLY
    used when ``bar_open_ts_utc >= alert_ts_utc``; straddling or start-unbounded OHLC
    bars are clipped fail-closed to close-only (``price``).
    """

    symbol: str
    eval_ts_utc: datetime
    price: Decimal
    open: Decimal | None = None
    high: Decimal | None = None
    low: Decimal | None = None
    bar_open_ts_utc: datetime | None = None
    bar_interval_sec: int | None = None
    source: str = "forward_snapshot"
    bid: Decimal | None = None
    ask: Decimal | None = None
    eval_ts_ns: int | None = None
    bar_open_ts_ns: int | None = None

    def __post_init__(self) -> None:
        sym, _ = _normalize_symbol(self.symbol)
        object.__setattr__(self, "symbol", sym)
        eval_dt, eval_ns = _resolve_snapshot_dt_and_ns(
            self.eval_ts_utc,
            self.eval_ts_ns,
            field_name="eval_ts_utc",
        )
        object.__setattr__(self, "eval_ts_utc", eval_dt)
        object.__setattr__(self, "eval_ts_ns", eval_ns)

        interval_sec = _parse_optional_int(
            self.bar_interval_sec, field_name="bar_interval_sec", min_value=1
        )
        object.__setattr__(self, "bar_interval_sec", interval_sec)

        open_dt: datetime | None
        open_ns: int | None
        if self.bar_open_ts_utc is not None:
            open_dt, open_ns = _resolve_snapshot_dt_and_ns(
                self.bar_open_ts_utc,
                self.bar_open_ts_ns,
                field_name="bar_open_ts_utc",
            )
            if interval_sec is not None:
                try:
                    _ = timedelta(seconds=interval_sec)
                except OverflowError as exc:
                    raise CausalGuardViolationError(
                        f"bar_interval_sec out of range: {interval_sec!r}"
                    ) from exc
                if eval_ns - open_ns != interval_sec * _NS_PER_SEC:
                    raise CausalGuardViolationError(
                        f"bar_open_ts_utc ({_format_utc_exact(open_dt, open_ns)}) and eval_ts_utc "
                        f"({_format_utc_exact(eval_dt, eval_ns)}) disagree with "
                        f"bar_interval_sec={interval_sec}"
                    )
        elif self.bar_open_ts_ns is not None:
            open_dt, open_ns = _parse_exact_utc_dt_and_ns(
                None,
                field_name="bar_open_ts_utc",
                explicit_ns=self.bar_open_ts_ns,
            )
            if interval_sec is not None:
                try:
                    _ = timedelta(seconds=interval_sec)
                except OverflowError as exc:
                    raise CausalGuardViolationError(
                        f"bar_interval_sec out of range: {interval_sec!r}"
                    ) from exc
                if eval_ns - open_ns != interval_sec * _NS_PER_SEC:
                    raise CausalGuardViolationError(
                        f"bar_open_ts_utc ({_format_utc_exact(open_dt, open_ns)}) and eval_ts_utc "
                        f"({_format_utc_exact(eval_dt, eval_ns)}) disagree with "
                        f"bar_interval_sec={interval_sec}"
                    )
        elif interval_sec is not None:
            try:
                open_dt = eval_dt - timedelta(seconds=interval_sec)
            except OverflowError as exc:
                raise CausalGuardViolationError(
                    f"bar_interval_sec out of range: {interval_sec!r}"
                ) from exc
            open_ns = eval_ns - interval_sec * _NS_PER_SEC
        else:
            open_dt = None
            open_ns = None

        if open_dt is not None and open_ns is not None and open_ns > eval_ns:
            raise CausalGuardViolationError(
                f"bar_open_ts_utc ({_format_utc_exact(open_dt, open_ns)}) cannot exceed "
                f"eval_ts_utc ({_format_utc_exact(eval_dt, eval_ns)})"
            )
        object.__setattr__(self, "bar_open_ts_utc", open_dt)
        object.__setattr__(self, "bar_open_ts_ns", open_ns)

        px = _parse_optional_decimal(self.price, field_name="price", strictly_positive=True)
        if px is None:
            raise ValueError("ForwardPriceSnapshot.price must be strictly positive")
        object.__setattr__(self, "price", px)
        op = _parse_optional_decimal(self.open, field_name="open", strictly_positive=True)
        hi = _parse_optional_decimal(self.high, field_name="high", strictly_positive=True)
        lo = _parse_optional_decimal(self.low, field_name="low", strictly_positive=True)
        bid_px = _parse_optional_decimal(self.bid, field_name="bid", strictly_positive=True)
        ask_px = _parse_optional_decimal(self.ask, field_name="ask", strictly_positive=True)
        if bid_px is not None and ask_px is not None and bid_px > ask_px:
            raise CausalGuardViolationError(
                f"Inverted NBBO quote for {sym}: bid ({bid_px}) > ask ({ask_px})"
            )
        if hi is not None and lo is not None and hi < lo:
            raise ValueError(f"ForwardPriceSnapshot.high ({hi}) cannot be below low ({lo})")
        if hi is not None and hi < px:
            raise ValueError(f"ForwardPriceSnapshot.high ({hi}) cannot be below price ({px})")
        if lo is not None and lo > px:
            raise ValueError(f"ForwardPriceSnapshot.low ({lo}) cannot be above price ({px})")
        if op is not None and hi is not None and hi < op:
            raise ValueError(f"ForwardPriceSnapshot.high ({hi}) cannot be below open ({op})")
        if op is not None and lo is not None and lo > op:
            raise ValueError(f"ForwardPriceSnapshot.low ({lo}) cannot be above open ({op})")
        object.__setattr__(self, "open", op)
        object.__setattr__(self, "high", hi)
        object.__setattr__(self, "low", lo)
        object.__setattr__(self, "bid", bid_px)
        object.__setattr__(self, "ask", ask_px)
        if (
            open_ns is not None
            and open_ns == eval_ns
            and self.has_ohlc
            and self.effective_high != self.effective_low
        ):
            raise CausalGuardViolationError(
                "zero-duration OHLC bar (bar_open_ts_utc == eval_ts_utc) cannot carry a price range"
            )

    @property
    def has_ohlc(self) -> bool:
        return self.open is not None or self.high is not None or self.low is not None

    @property
    def has_complete_hl(self) -> bool:
        return self.high is not None and self.low is not None

    @property
    def effective_high(self) -> Decimal:
        vals = [self.price]
        if self.open is not None:
            vals.append(self.open)
        if self.high is not None:
            vals.append(self.high)
        return max(vals)

    @property
    def effective_low(self) -> Decimal:
        vals = [self.price]
        if self.open is not None:
            vals.append(self.open)
        if self.low is not None:
            vals.append(self.low)
        return min(vals)


@dataclass(frozen=True, slots=True)
class _MoverContextObservation:
    """Single stamped or unstamped row observation from ``live_whole_market_movers_manifest``."""

    section: str
    obs_ts_utc: datetime | None
    last_price: Decimal | None
    stage: str | None
    price_tier: str | None
    liquidity_tier: str | None
    is_flagship_liquid: bool | None
    dollar_vol: Decimal | None
    daily_change_pct: Decimal | None
    intraday_from_open_pct: Decimal | None
    early_ignition_detected: bool | None
    early_momentum_rocket: bool | None
    rvol: Decimal | None
    natr_pct: Decimal | None
    obs_ts_ns: int | None = None


@dataclass(frozen=True, slots=True)
class _MoverContext:
    """All per-row observations for one symbol from ``live_whole_market_movers_manifest.json``."""

    symbol: str
    observations: tuple[_MoverContextObservation, ...]


def _signed_return_bps(entry: Decimal, target: Decimal, side: AlertSide) -> Decimal:
    if side == "LONG":
        return ((target - entry) / entry) * _BPS_MULT
    return ((entry - target) / entry) * _BPS_MULT


def classify_track(alert: AlertEventRecord, *, ref_price: Decimal | None = None) -> TrackName:
    """Segment cleanly into Track 1 (Mid/Large Sector) vs Track 2 (Small-Cap Early Extreme)."""
    if alert.explicit_track is not None:
        return alert.explicit_track

    opp = (alert.opportunity_track or "").strip().upper()
    if opp == TRACK_1_TECHNICAL_SECTOR_MID_LARGE:
        return TRACK_1_TECHNICAL_SECTOR_MID_LARGE
    if opp == TRACK_2_SMALL_CAP_EARLY_EXTREME:
        return TRACK_2_SMALL_CAP_EARLY_EXTREME
    is_t1_opp = any(tok in opp for tok in ("TRACK_1", "TRACK1", "MID_LARGE", "TECHNICAL_SECTOR"))
    is_t2_opp = any(
        tok in opp for tok in ("TRACK_2", "TRACK2", "SMALLCAP", "SMALL_CAP", "EARLY_EXTREME")
    )
    if is_t1_opp and not is_t2_opp:
        return TRACK_1_TECHNICAL_SECTOR_MID_LARGE
    if is_t2_opp and not is_t1_opp:
        return TRACK_2_SMALL_CAP_EARLY_EXTREME

    price_tier = (alert.price_tier or "").strip().upper()
    liq_tier = (alert.liquidity_tier or "").strip().upper()
    if price_tier.startswith(("SMALLCAP", "MICROCAP", "LOW_PRICE")) or liq_tier.startswith(
        ("SMALLCAP", "MICROCAP", "LOW_PRICE")
    ):
        return TRACK_2_SMALL_CAP_EARLY_EXTREME

    memberships = {m.strip().lower() for m in alert.list_memberships if m.strip()}
    if "lossless_high_liq_mid_large_caps" in memberships or alert.is_flagship_liquid is True:
        return TRACK_1_TECHNICAL_SECTOR_MID_LARGE
    if liq_tier in _TRACK1_LIQUIDITY_TIERS:
        return TRACK_1_TECHNICAL_SECTOR_MID_LARGE

    px = (
        alert.entry_price
        if alert.entry_price is not None
        else (alert.causal_ref_price if alert.causal_ref_price is not None else ref_price)
    )
    meets_t1_price = px is not None and px >= _CANONICAL_TRACK1_MIN_PRICE_USD
    meets_t1_dollar_vol = (
        alert.dollar_vol is not None and alert.dollar_vol >= _CANONICAL_TRACK1_MIN_DOLLAR_VOL_USD
    )
    low_price = px is not None and px < _TRACK2_MAX_PRICE_USD

    if (
        alert.alert_type == "EARLY_EXTREME_VOL_BREAKPOINT" or alert.early_momentum_rocket is True
    ) and (not meets_t1_price or not meets_t1_dollar_vol or low_price):
        return TRACK_2_SMALL_CAP_EARLY_EXTREME

    if ("landscape_extreme_movers" in memberships or "early_momentum" in memberships) and (
        not meets_t1_price or not meets_t1_dollar_vol or low_price
    ):
        return TRACK_2_SMALL_CAP_EARLY_EXTREME

    stage = (alert.stage or "").strip().upper()
    if stage in _SMALLCAP_STAGES and (not meets_t1_price or not meets_t1_dollar_vol or low_price):
        return TRACK_2_SMALL_CAP_EARLY_EXTREME

    if meets_t1_price and meets_t1_dollar_vol:
        return TRACK_1_TECHNICAL_SECTOR_MID_LARGE

    # Fail closed to Track 2 whenever canonical Track 1 ($10 price & $15M dollar vol) is unverified.
    return TRACK_2_SMALL_CAP_EARLY_EXTREME


def _is_extended_chase_entry(alert: AlertEventRecord, track: TrackName) -> bool:
    stage = (alert.stage or "").strip().upper()
    if stage in _PARABOLIC_STAGES:
        return True
    if alert.peak_confirmed is True:
        return True
    confirm_ceiling = (
        _TRACK1_BASELINE_CONFIRM_SEC
        if track == TRACK_1_TECHNICAL_SECTOR_MID_LARGE
        else _TRACK2_BASELINE_CONFIRM_SEC
    )
    if alert.confirm_delay_sec is not None and alert.confirm_delay_sec > confirm_ceiling:
        return True
    if alert.daily_change_pct is not None:
        abs_chg = abs(alert.daily_change_pct)
        if (
            track == TRACK_1_TECHNICAL_SECTOR_MID_LARGE
            and abs_chg >= _TRACK1_CHASE_DAILY_PCT
            and alert.early_ignition_detected is not True
        ):
            return True
        if (
            track == TRACK_2_SMALL_CAP_EARLY_EXTREME
            and abs_chg >= _TRACK2_CHASE_DAILY_PCT
            and stage != "EARLY_STAGE_IGNITION"
        ):
            return True
    return False


def _tier_from_rank(rank: int) -> LosslessTier:
    if rank >= 4:
        return "T4_3R_CLIMAX_REV"
    if rank == 3:
        return "T3_2R_LOCK_135R"
    if rank == 2:
        return "T2_1R_LOCK_045R"
    if rank == 1:
        return "T1_BE_10BP"
    return "NONE"


def _stop_fill_price(
    bar: ForwardPriceSnapshot,
    active_stop: Decimal,
    side: AlertSide,
    *,
    bar_is_point_or_clipped: bool,
) -> Decimal:
    """Compute realistic stop fill price, honoring gap-throughs at open or point quote."""
    if bar_is_point_or_clipped:
        return min(active_stop, bar.price) if side == "LONG" else max(active_stop, bar.price)
    if bar.open is not None:
        return min(active_stop, bar.open) if side == "LONG" else max(active_stop, bar.open)
    if side == "LONG":
        return min(active_stop, bar.effective_high)
    return max(active_stop, bar.effective_low)


def _snapshot_source_priority(source: str) -> int:
    lower = source.strip().lower()
    if lower.startswith("forward_snapshots:"):
        return 0
    if lower in {"forward_bar", "forward_snapshot"}:
        return 1
    if lower.startswith("live_whole_market_movers:"):
        section = lower.split(":", 1)[1]
        return 10 + _MOVER_SECTION_PRIORITY.get(section, 50)
    return 5


def _alert_ts_ns(alert: AlertEventRecord) -> int:
    return (
        alert.alert_ts_ns
        if alert.alert_ts_ns is not None
        else _dt_to_epoch_ns(alert.alert_ts_utc, field_name="alert_ts_utc")
    )


def _snap_eval_ts_ns(snap: ForwardPriceSnapshot) -> int:
    return (
        snap.eval_ts_ns
        if snap.eval_ts_ns is not None
        else _dt_to_epoch_ns(snap.eval_ts_utc, field_name="eval_ts_utc")
    )


def _snap_bar_open_ts_ns(snap: ForwardPriceSnapshot) -> int | None:
    if snap.bar_open_ts_ns is not None:
        return snap.bar_open_ts_ns
    if snap.bar_open_ts_utc is not None:
        return _dt_to_epoch_ns(snap.bar_open_ts_utc, field_name="bar_open_ts_utc")
    return None


def _canonicalize_symbol_snapshots(
    snapshots: Sequence[ForwardPriceSnapshot],
) -> list[ForwardPriceSnapshot]:
    """Deterministically deduplicate tied (eval_ts_ns, bar_open_ts_ns) intervals and order."""
    by_interval: dict[tuple[int, int | None], list[ForwardPriceSnapshot]] = defaultdict(list)
    for snap in snapshots:
        by_interval[(_snap_eval_ts_ns(snap), _snap_bar_open_ts_ns(snap))].append(snap)

    ordered: list[ForwardPriceSnapshot] = []
    # Sort by eval_ts_ns ascending; for bars sharing the same close time, put wider
    # (earlier bar_open_ts_ns) OHLC bars before narrower OHLC bars and point quotes last.
    sorted_keys = sorted(
        by_interval.keys(),
        key=lambda k: (
            k[0],
            0 if k[1] is not None else 1,
            k[1] if k[1] is not None else 0,
        ),
    )
    for key in sorted_keys:
        candidates = by_interval[key]
        candidates.sort(
            key=lambda s: (
                0 if (s.has_complete_hl and s.bar_open_ts_utc is not None) else 1,
                _snapshot_source_priority(s.source),
                s.source,
                s.price,
                s.open if s.open is not None else _ZERO,
                s.high if s.high is not None else _ZERO,
                s.low if s.low is not None else _ZERO,
            )
        )
        ordered.append(candidates[0])
    return ordered


def _alert_event_uid(alert: AlertEventRecord) -> str:
    key = "|".join(
        [
            alert.alert_id,
            alert.symbol,
            _format_utc_exact(alert.alert_ts_utc, _alert_ts_ns(alert)),
            alert.source,
            alert.side or "",
            str(alert.entry_price) if alert.entry_price is not None else "",
            str(alert.stop_price) if alert.stop_price is not None else "",
            str(alert.rejected_stop_price) if alert.rejected_stop_price is not None else "",
            alert.ingestion_invalid_reason or "",
        ]
    )
    return hashlib.sha256(key.encode("utf-8")).hexdigest()[:16]


def _contiguous_ohlc_coverage(
    start: int,
    intervals: Sequence[tuple[int, int, Decimal]],
    *,
    strictly_before: int,
    side: AlertSide,
) -> tuple[int, Decimal | None]:
    """Return ``(covered_through_ns, worst_adverse_px)`` over surviving bars (< strictly_before)."""
    eligible = sorted(
        (iv for iv in intervals if iv[1] < strictly_before and iv[1] > start),
        key=lambda iv: (iv[0], iv[1]),
    )
    covered = start
    for iv_open, iv_close, _ in eligible:
        if iv_open <= covered and iv_close > covered:
            covered = iv_close
    if covered <= start:
        return start, None
    covering_advs = [
        iv_adv
        for iv_open, iv_close, iv_adv in eligible
        if iv_open < covered and iv_close <= covered
    ]
    if not covering_advs:
        return covered, None
    worst_adv = min(covering_advs) if side == "LONG" else max(covering_advs)
    return covered, worst_adv


def _grade_single_alert(
    alert: AlertEventRecord,
    *,
    candidate_snapshots: Sequence[ForwardPriceSnapshot],
    cost_bps_per_side: Decimal,
    generated_at_utc: datetime,
    generated_at_ns: int | None = None,
    min_horizon_sec: int,
    max_horizon_sec: int,
    alert_id_collision: bool = False,
    metadata_conflicts: Sequence[str] = (),
    mover_ref_price: Decimal | None = None,
) -> tuple[dict[str, Any], int, bool, bool]:
    """Grade one alert strictly causally.

    Returns ``(record_dict, causal_rejected_bars_count, is_usable, is_causal_rejected_alert)``.
    """
    track = classify_track(alert, ref_price=mover_ref_price)
    extended_chase = _is_extended_chase_entry(alert, track)

    lookahead_bars: list[ForwardPriceSnapshot] = []
    future_clock_bars: list[ForwardPriceSnapshot] = []
    over_horizon_bars: list[ForwardPriceSnapshot] = []
    in_window_bars: list[ForwardPriceSnapshot] = []

    gen_ns = (
        generated_at_ns
        if generated_at_ns is not None
        else _dt_to_epoch_ns(generated_at_utc, field_name="generated_at_utc")
    )
    alert_ts_ns = _alert_ts_ns(alert)
    max_horizon_ns = max_horizon_sec * _NS_PER_SEC
    min_horizon_ns = min_horizon_sec * _NS_PER_SEC
    holdout_bars: list[ForwardPriceSnapshot] = []
    for snap in candidate_snapshots:
        snap_eval_ns = _snap_eval_ts_ns(snap)
        if _is_sealed_holdout_dt(snap.eval_ts_utc) or (
            snap.bar_open_ts_utc is not None and _is_sealed_holdout_dt(snap.bar_open_ts_utc)
        ):
            holdout_bars.append(snap)
        elif snap_eval_ns > gen_ns:
            future_clock_bars.append(snap)
        elif snap_eval_ns <= alert_ts_ns:
            lookahead_bars.append(snap)
        elif snap_eval_ns - alert_ts_ns > max_horizon_ns:
            over_horizon_bars.append(snap)
        else:
            in_window_bars.append(snap)

    in_window_bars.sort(
        key=lambda s: (
            _snap_eval_ts_ns(s),
            0 if _snap_bar_open_ts_ns(s) is not None else 1,
            open_ns if (open_ns := _snap_bar_open_ts_ns(s)) is not None else 0,
        )
    )
    rejected_bars_count = len(lookahead_bars) + len(future_clock_bars) + len(holdout_bars)

    base_record: dict[str, Any] = {
        "event_uid": _alert_event_uid(alert),
        "alert_id": alert.alert_id,
        "alert_id_collision": alert_id_collision,
        "metadata_conflicts": list(metadata_conflicts),
        "symbol": alert.symbol,
        "tv_symbol": alert.tv_symbol,
        "side": alert.side,
        "source": alert.source,
        "session": alert.session,
        "alert_type": alert.alert_type,
        "setup_archetype": alert.setup_archetype,
        "opportunity_track": alert.opportunity_track,
        "track": track,
        "alert_ts_utc": _format_utc_exact(alert.alert_ts_utc, alert_ts_ns),
        "entry_price": _dec_str(alert.entry_price),
        "stop_price": _dec_str(alert.stop_price),
        "rejected_stop_price": _dec_str(alert.rejected_stop_price),
        "stop_source": "EXPLICIT_ALERT_STOP" if alert.stop_price is not None else None,
        "stage": alert.stage,
        "early_ignition_detected": alert.early_ignition_detected,
        "peak_confirmed": alert.peak_confirmed,
        "daily_change_pct": _dec_str(alert.daily_change_pct),
        "confirm_delay_sec": alert.confirm_delay_sec,
        "mover_context_status": alert.mover_context_status,
        "extended_chase_entry": extended_chase,
        "causal_rejected": False,
        "causal_rejected_bars_count": rejected_bars_count,
        "lookahead_rejected_bars_count": len(lookahead_bars),
        "future_clock_rejected_bars_count": len(future_clock_bars),
        "over_horizon_bars_excluded_count": len(over_horizon_bars),
        "straddling_bars_clipped_count": 0,
        "forward_bars_evaluated": 0,
        "eval_ts_utc": None,
        "eval_price": None,
        "realized_exit_price": None,
        "stop_exit_ts_utc": None,
        "horizon_sec": None,
        "mfe_bps": None,
        "mae_bps": None,
        "full_horizon_mfe_bps": None,
        "full_horizon_mae_bps": None,
        "gross_bps": None,
        "net_bps": None,
        "r_multiple": None,
        "gross_r_multiple": None,
        "mark_to_horizon_gross_bps": None,
        "mark_to_horizon_net_bps": None,
        "mark_to_horizon_r_multiple": None,
        "mfe_r": None,
        "mae_r": None,
        "risk_bps": None,
        "highest_lossless_tier_reached": "NONE",
        "stopped_out": False,
        "stopped_out_before_be10bp": False,
        "lossless_ladder_exit_bps": None,
        "classification": "PENDING_OUTCOME",
        "pending_reason": None,
    }

    # 1. Reject alerts inside the sealed holdout window (2026-10-02..2026-10-15, UTC/ET)
    #    on EITHER staging/effective time OR original signal time, or future vs manifest clock.
    if _is_sealed_holdout_dt(alert.alert_ts_utc) or (
        alert.signal_ts_utc is not None and _is_sealed_holdout_dt(alert.signal_ts_utc)
    ):
        # Strip all sealed-holdout price/stop/return/signal fields so holdout_rows_opened=0
        # truly retains zero sealed-holdout market data inside the emitted manifest.
        base_record["entry_price"] = None
        base_record["stop_price"] = None
        base_record["rejected_stop_price"] = None
        base_record["stop_source"] = None
        base_record["stage"] = None
        base_record["early_ignition_detected"] = False
        base_record["peak_confirmed"] = False
        base_record["daily_change_pct"] = None
        base_record["confirm_delay_sec"] = None
        base_record["mover_context_status"] = "SEALED_HOLDOUT_REDACTED"
        base_record["extended_chase_entry"] = False
        base_record["causal_rejected"] = True
        base_record["pending_reason"] = "SEALED_HOLDOUT_WINDOW_REJECTED"
        return base_record, rejected_bars_count, False, True

    if alert_ts_ns > gen_ns:
        base_record["causal_rejected"] = True
        base_record["pending_reason"] = "FUTURE_ALERT_TIMESTAMP_AFTER_GENERATED_AT"
        return base_record, rejected_bars_count, False, True

    # 2. Fail closed on missing/invalid side (never guess BUY/LONG).
    if alert.ingestion_invalid_reason in {"MISSING_ALERT_SIDE", "INVALID_ALERT_SIDE"}:
        base_record["pending_reason"] = alert.ingestion_invalid_reason
        return base_record, rejected_bars_count, False, False
    if alert.side is None:
        base_record["pending_reason"] = "MISSING_ALERT_SIDE"
        return base_record, rejected_bars_count, False, False

    # 3. Fail closed on invalid/wrong-side stop prices (never fall back to synthetic 150bp).
    if alert.ingestion_invalid_reason in {
        "INVALID_STOP_PRICE_GEOMETRY",
        "INVALID_STOP_PRICE_VALUE",
    }:
        base_record["stop_source"] = "REJECTED_INVALID_STOP"
        base_record["pending_reason"] = alert.ingestion_invalid_reason
        return base_record, rejected_bars_count, False, False

    # 4. Fail closed on missing or invalid entry price.
    if alert.ingestion_invalid_reason == "INVALID_ENTRY_PRICE_VALUE":
        base_record["pending_reason"] = "INVALID_ENTRY_PRICE_VALUE"
        return base_record, rejected_bars_count, False, False
    if alert.entry_price is None:
        base_record["pending_reason"] = "MISSING_ENTRY_PRICE_AT_ALERT_TS"
        return base_record, rejected_bars_count, False, False

    side: AlertSide = alert.side
    entry = alert.entry_price
    if alert.stop_price is not None:
        effective_stop = alert.stop_price
        stop_source = "EXPLICIT_ALERT_STOP"
    else:
        effective_stop = (
            entry * (_ONE - _DEFAULT_RULE612_STOP_PCT)
            if side == "LONG"
            else entry * (_ONE + _DEFAULT_RULE612_STOP_PCT)
        )
        stop_source = "DEFAULT_RULE612_150BP"
    base_record["stop_price"] = _dec_str(effective_stop)
    base_record["stop_source"] = stop_source

    risk_abs = abs(entry - effective_stop)
    if risk_abs <= _ZERO or (risk_abs / entry) < _MIN_RELATIVE_RISK:
        base_record["stop_source"] = "REJECTED_INVALID_STOP"
        base_record["pending_reason"] = "INVALID_STOP_PRICE_GEOMETRY"
        return base_record, rejected_bars_count, False, False
    risk_bps = (risk_abs / entry) * _BPS_MULT
    base_record["risk_bps"] = _dec_str(risk_bps)

    # 5. Enforce horizon window availability and causal bar gating.
    if not in_window_bars:
        if rejected_bars_count > 0:
            base_record["causal_rejected"] = True
            if future_clock_bars and not lookahead_bars:
                base_record["pending_reason"] = "FUTURE_CLOCK_SNAPSHOT_REJECTED_NO_FORWARD_HORIZON"
            else:
                base_record["pending_reason"] = "CAUSAL_LOOKAHEAD_REJECTED_NO_FORWARD_HORIZON"
            return base_record, rejected_bars_count, False, True
        if over_horizon_bars:
            base_record["pending_reason"] = "HORIZON_EXPIRED_NO_IN_WINDOW_QUOTE"
            return base_record, 0, False, False
        base_record["pending_reason"] = "MISSING_FORWARD_HORIZON_QUOTE"
        return base_record, 0, False, False

    def _bar_is_full_ohlc(snap: ForwardPriceSnapshot) -> bool:
        open_ns = _snap_bar_open_ts_ns(snap)
        return snap.has_complete_hl and open_ns is not None and open_ns >= alert_ts_ns

    # Per-alert ordering: at any shared close timestamp, evaluate post-alert full-OHLC
    # bars (earliest open first) BEFORE clipped straddling/partial bars and point quotes.
    in_window_bars.sort(
        key=lambda b: (
            _snap_eval_ts_ns(b),
            0 if _bar_is_full_ohlc(b) else 1,
            open_ns if (open_ns := _snap_bar_open_ts_ns(b)) is not None else 0,
        )
    )
    full_ohlc_close_timestamps: set[int] = {
        _snap_eval_ts_ns(b) for b in in_window_bars if _bar_is_full_ohlc(b)
    }
    max_eval_ns = _snap_eval_ts_ns(in_window_bars[-1])
    max_ts_full_ohlc = [
        b for b in in_window_bars if _snap_eval_ts_ns(b) == max_eval_ns and _bar_is_full_ohlc(b)
    ]
    final_bar = max_ts_full_ohlc[-1] if max_ts_full_ohlc else in_window_bars[-1]
    elapsed_ns = _snap_eval_ts_ns(final_bar) - alert_ts_ns
    if elapsed_ns < min_horizon_ns:
        base_record["pending_reason"] = "IMMATURE_HORIZON_BELOW_MIN_SEC"
        return base_record, rejected_bars_count, False, False
    horizon_sec = int(elapsed_ns // _NS_PER_SEC)

    # 6. Run strictly causal bar-by-bar excursion & lossless ladder simulation.
    # Track full surviving state after every observation (ts_ns, stop, tier_rank,
    # pre_stop_mfe_abs, pre_stop_mae_abs) plus surviving full-OHLC bar intervals and
    # adverse extremes so overlapping aggregate bars respect contiguous finer coverage.
    sign = _ONE if side == "LONG" else Decimal("-1")
    t1_be_move = entry * _T1_BE_LOCK_PCT
    be_px = entry + sign * t1_be_move
    t2_trigger_move = _T2_TRIGGER_R * risk_abs
    t3_trigger_move = _T3_TRIGGER_R * risk_abs
    t4_trigger_move = _T4_TRIGGER_R * risk_abs

    active_stop = effective_stop
    active_stop_changed_ns: int = alert_ts_ns
    # Record full surviving state after EVERY surviving observation so overlapping bars
    # restore exact stop, tier_rank, MFE, and MAE without staleness. Also track surviving
    # full-OHLC bar intervals + adverse extremes (excluding point quotes) so aggregate
    # bars respect contiguous finer-bar coverage proven before the aggregate's tail.
    stop_history: list[tuple[int, Decimal, int, Decimal, Decimal]] = [
        (alert_ts_ns, effective_stop, 0, _ZERO, _ZERO)
    ]
    surviving_ohlc_intervals: list[tuple[int, int, Decimal]] = []
    tier_rank = 0
    stopped_out = False
    stopped_out_before_be10bp = False
    ladder_exit_price: Decimal | None = None
    stop_exit_ts_utc: datetime | None = None
    stop_exit_ts_ns: int | None = None
    straddling_clipped_count = 0

    full_horizon_mfe_bps = _ZERO
    full_horizon_mae_bps = _ZERO
    pre_stop_mfe_abs = _ZERO
    pre_stop_mae_abs = _ZERO

    # Stop-check-only open events for every post-alert full-OHLC bar, merged chronologically
    # with bar closes (closes at timestamp t run BEFORE opens at timestamp t). Never arm tiers
    # from open events; exit at ev_open_px using the stop/tier/MFE/MAE already in force at t.
    open_events: list[tuple[int, int, Decimal, datetime]] = sorted(
        (
            (open_ns, _snap_eval_ts_ns(b), b.open, b.bar_open_ts_utc)
            for b in in_window_bars
            if _bar_is_full_ohlc(b)
            and (open_ns := _snap_bar_open_ts_ns(b)) is not None
            and b.bar_open_ts_utc is not None
            and b.open is not None
        ),
        key=lambda ev: (ev[0], ev[1], ev[2]),
    )
    open_ev_idx = 0

    for bar_idx, bar in enumerate(in_window_bars):
        bar_eval_ns = _snap_eval_ts_ns(bar)
        bar_open_ns = _snap_bar_open_ts_ns(bar)
        # Drain all full-OHLC bar-open stop checks strictly before this bar's close timestamp.
        while open_ev_idx < len(open_events) and open_events[open_ev_idx][0] < bar_eval_ns:
            ev_open_ns, _, ev_open_px, ev_open_dt = open_events[open_ev_idx]
            open_ev_idx += 1
            if stopped_out:
                continue
            open_hit = (
                (ev_open_px <= active_stop) if side == "LONG" else (ev_open_px >= active_stop)
            )
            if open_hit:
                stopped_out = True
                ladder_exit_price = ev_open_px
                stop_exit_ts_utc = ev_open_dt
                stop_exit_ts_ns = ev_open_ns
                if tier_rank == 0:
                    stopped_out_before_be10bp = True
                exit_adv_move = min(
                    _ZERO, (ev_open_px - entry) if side == "LONG" else (entry - ev_open_px)
                )
                if exit_adv_move < pre_stop_mae_abs:
                    pre_stop_mae_abs = exit_adv_move

        # Use OHLC extremes ONLY when BOTH high and low are present AND
        # bar_open_ts_ns is proven >= alert_ts_ns; otherwise clip fail-closed to close.
        use_full_ohlc = _bar_is_full_ohlc(bar)
        if bar.has_ohlc and not use_full_ohlc:
            straddling_clipped_count += 1

        if use_full_ohlc:
            fav_px = bar.effective_high if side == "LONG" else bar.effective_low
            adv_px = bar.effective_low if side == "LONG" else bar.effective_high
        else:
            fav_px = bar.price
            adv_px = bar.price

        bar_fav_move = max(_ZERO, (fav_px - entry) if side == "LONG" else (entry - fav_px))
        bar_adv_move = min(_ZERO, (adv_px - entry) if side == "LONG" else (entry - adv_px))
        bar_fav_bps = (bar_fav_move / entry) * _BPS_MULT
        bar_adv_bps = (bar_adv_move / entry) * _BPS_MULT

        if bar_fav_bps > full_horizon_mfe_bps:
            full_horizon_mfe_bps = bar_fav_bps
        if bar_adv_bps < full_horizon_mae_bps:
            full_horizon_mae_bps = bar_adv_bps

        if stopped_out:
            continue

        # When a post-alert full-OHLC bar closes at this exact timestamp, skip clipped
        # straddling/partial bars and same-close point quotes for stop simulation so they
        # never pre-empt the finer bar or re-test a lock the sibling just armed.
        if not use_full_ohlc and bar_eval_ns in full_ohlc_close_timestamps:
            continue

        overlaps_later_state = (
            use_full_ohlc and bar_open_ns is not None and bar_open_ns < stop_history[-1][0]
        )

        if overlaps_later_state and bar_open_ns is not None:
            covered_through, covered_adv_px = _contiguous_ohlc_coverage(
                bar_open_ns,
                surviving_ohlc_intervals,
                strictly_before=bar_eval_ns,
                side=side,
            )
            # If surviving finer OHLC bars cover from bar_open_ts_ns up to a finer sibling
            # full-OHLC bar closing at the same eval_ts_ns, the aggregate bar is completely
            # partitioned by finer bars; defer to the finer sibling bar for the tail interval.
            if covered_through > bar_open_ns and any(
                _snap_eval_ts_ns(other) == bar_eval_ns
                and _bar_is_full_ohlc(other)
                and (other_open_ns := _snap_bar_open_ts_ns(other)) is not None
                and bar_open_ns < other_open_ns <= covered_through
                for other in in_window_bars[bar_idx + 1 :]
            ):
                continue

            # Apply the tighter covered_through lock ONLY when the aggregate's adverse
            # extreme strictly exceeds the covering bars' worst adverse extreme, proving
            # the breach occurred in the uncovered tail after covered_through.
            tail_proven_new_adverse = (
                covered_through > bar_open_ns
                and covered_adv_px is not None
                and ((adv_px < covered_adv_px) if side == "LONG" else (adv_px > covered_adv_px))
            )
            effective_open = covered_through if tail_proven_new_adverse else bar_open_ns
            # Find the exact surviving state in force at effective_open.
            bar_open_stop = effective_stop
            bar_open_tier_rank = 0
            bar_open_mfe_abs = _ZERO
            bar_open_mae_abs = _ZERO
            for hist_ts, hist_stop, hist_rank, hist_mfe, hist_mae in stop_history:
                if hist_ts <= effective_open:
                    bar_open_stop = hist_stop
                    bar_open_tier_rank = hist_rank
                    bar_open_mfe_abs = hist_mfe
                    bar_open_mae_abs = hist_mae

            hit_open_stop = (
                (adv_px <= bar_open_stop) if side == "LONG" else (adv_px >= bar_open_stop)
            )
            if hit_open_stop:
                # If bar.open itself breaches the pre-bar stop (when not using a later
                # covered_through lock), the stop-out is already proven at bar_open_ts_ns
                # before any finer bars armed later locks; never defer that proven breach.
                open_proves_breach = (
                    not tail_proven_new_adverse
                    and bar.open is not None
                    and (
                        (bar.open <= bar_open_stop)
                        if side == "LONG"
                        else (bar.open >= bar_open_stop)
                    )
                )
                # Otherwise, if a nested same-close full-OHLC sibling directly accounts for
                # this aggregate bar's adverse extreme, defer stop simulation to that finer
                # sibling regardless of earlier missing-bar gaps so later locks persist.
                if not open_proves_breach and any(
                    _snap_eval_ts_ns(other) == bar_eval_ns
                    and _bar_is_full_ohlc(other)
                    and (other_open_ns := _snap_bar_open_ts_ns(other)) is not None
                    and bar_open_ns < other_open_ns
                    and (
                        (other.effective_low <= adv_px)
                        if side == "LONG"
                        else (other.effective_high >= adv_px)
                    )
                    for other in in_window_bars[bar_idx + 1 :]
                ):
                    continue
                stopped_out = True
                if tail_proven_new_adverse:
                    # Contiguous finer bars proved the position survived past bar.open and
                    # the new adverse extreme happened in the tail; fill at the lock in
                    # force at covered_through, not the stale bar.open.
                    fill_px = bar_open_stop
                else:
                    fill_px = _stop_fill_price(
                        bar,
                        bar_open_stop,
                        side,
                        bar_is_point_or_clipped=False,
                    )
                ladder_exit_price = fill_px
                stop_exit_ts_utc = bar.eval_ts_utc
                stop_exit_ts_ns = bar_eval_ns
                tier_rank = bar_open_tier_rank
                pre_stop_mfe_abs = bar_open_mfe_abs
                pre_stop_mae_abs = bar_open_mae_abs
                stopped_out_before_be10bp = bar_open_tier_rank == 0
                exit_adv_move = min(
                    _ZERO, (fill_px - entry) if side == "LONG" else (entry - fill_px)
                )
                if exit_adv_move < pre_stop_mae_abs:
                    pre_stop_mae_abs = exit_adv_move
                continue

            # Bar's earlier extremes survived bar_open_stop; test bar.price (strictly at
            # eval_ts_ns >= stop_history[-1][0]) against the later armed active_stop.
            # When active_stop was armed at this exact timestamp, require strict breach
            # so equal-price same-instant observations never falsely stop out a new lock.
            same_instant_lock = bar_eval_ns == active_stop_changed_ns
            if same_instant_lock:
                close_hit_active = (
                    (bar.price < active_stop) if side == "LONG" else (bar.price > active_stop)
                )
            else:
                close_hit_active = (
                    (bar.price <= active_stop) if side == "LONG" else (bar.price >= active_stop)
                )
            if close_hit_active:
                # Defer to a nested same-close full-OHLC sibling that also breaches
                # active_stop so its finer open price governs gap-through fill realism.
                if any(
                    _snap_eval_ts_ns(other) == bar_eval_ns
                    and _bar_is_full_ohlc(other)
                    and (other_open_ns := _snap_bar_open_ts_ns(other)) is not None
                    and bar_open_ns < other_open_ns
                    and (
                        (other.effective_low <= active_stop)
                        if side == "LONG"
                        else (other.effective_high >= active_stop)
                    )
                    for other in in_window_bars[bar_idx + 1 :]
                ):
                    continue
                stopped_out = True
                ladder_exit_price = active_stop
                stop_exit_ts_utc = bar.eval_ts_utc
                stop_exit_ts_ns = bar_eval_ns
                if tier_rank == 0:
                    stopped_out_before_be10bp = True
                exit_adv_move = min(
                    _ZERO, (active_stop - entry) if side == "LONG" else (entry - active_stop)
                )
                if exit_adv_move < pre_stop_mae_abs:
                    pre_stop_mae_abs = exit_adv_move
                continue
        else:
            same_instant_lock = bar_eval_ns == active_stop_changed_ns
            if same_instant_lock:
                hit_stop = (adv_px < active_stop) if side == "LONG" else (adv_px > active_stop)
            else:
                hit_stop = (adv_px <= active_stop) if side == "LONG" else (adv_px >= active_stop)
            if hit_stop:
                stopped_out = True
                fill_px = _stop_fill_price(
                    bar,
                    active_stop,
                    side,
                    bar_is_point_or_clipped=not use_full_ohlc,
                )
                ladder_exit_price = fill_px
                stop_exit_ts_utc = bar.eval_ts_utc
                stop_exit_ts_ns = bar_eval_ns
                if tier_rank == 0:
                    stopped_out_before_be10bp = True
                exit_adv_move = min(
                    _ZERO, (fill_px - entry) if side == "LONG" else (entry - fill_px)
                )
                if exit_adv_move < pre_stop_mae_abs:
                    pre_stop_mae_abs = exit_adv_move
                continue

        if bar_fav_move > pre_stop_mfe_abs:
            pre_stop_mfe_abs = bar_fav_move
        if bar_adv_move < pre_stop_mae_abs:
            pre_stop_mae_abs = bar_adv_move

        prev_active_stop = active_stop
        # Exact division-free price-distance triggers (zero Decimal rounding loss at 1R/2R/3R).
        if bar_fav_move >= t4_trigger_move and tier_rank < 4:
            tier_rank = 4
            lock_px = entry + sign * _T4_LOCK_R * risk_abs
            active_stop = max(active_stop, lock_px) if side == "LONG" else min(active_stop, lock_px)
        elif bar_fav_move >= t3_trigger_move and tier_rank < 3:
            tier_rank = 3
            lock_px = entry + sign * _T3_LOCK_R * risk_abs
            active_stop = max(active_stop, lock_px) if side == "LONG" else min(active_stop, lock_px)
        elif bar_fav_move >= t2_trigger_move and tier_rank < 2:
            tier_rank = 2
            lock_px = entry + sign * _T2_LOCK_R * risk_abs
            active_stop = max(active_stop, lock_px) if side == "LONG" else min(active_stop, lock_px)
        elif bar_fav_move >= t1_be_move and tier_rank < 1:
            tier_rank = 1
            active_stop = max(active_stop, be_px) if side == "LONG" else min(active_stop, be_px)

        # Path-independent T1 breakeven floor: whenever price clears +10 bps, ensure the
        # active stop is at least be_px even if T2+ previously armed on a sub-10bp stop.
        if bar_fav_move >= t1_be_move:
            active_stop = max(active_stop, be_px) if side == "LONG" else min(active_stop, be_px)

        if active_stop != prev_active_stop:
            active_stop_changed_ns = bar_eval_ns
            # Same-bar arm-and-reverse: bar reached fav_px (arming a tighter stop) and
            # subsequently closed at or through the newly armed lock level.
            reversed_through_new_stop = (
                (bar.price < fav_px and bar.price <= active_stop)
                if side == "LONG"
                else (bar.price > fav_px and bar.price >= active_stop)
            )
            if reversed_through_new_stop:
                stopped_out = True
                ladder_exit_price = active_stop
                stop_exit_ts_utc = bar.eval_ts_utc
                stop_exit_ts_ns = bar_eval_ns

        if not stopped_out:
            stop_history.append(
                (bar_eval_ns, active_stop, tier_rank, pre_stop_mfe_abs, pre_stop_mae_abs)
            )
            if use_full_ohlc and bar_open_ns is not None:
                surviving_ohlc_intervals.append((bar_open_ns, bar_eval_ns, adv_px))

    roundtrip_cost_bps = _TWO * cost_bps_per_side
    cost_price_equiv = (roundtrip_cost_bps / _BPS_MULT) * entry

    # Mark-to-horizon counterfactual metrics (always based on final_bar.price).
    mth_gross_move = (final_bar.price - entry) if side == "LONG" else (entry - final_bar.price)
    mth_gross_bps = (mth_gross_move / entry) * _BPS_MULT
    mth_net_bps = mth_gross_bps - roundtrip_cost_bps
    mth_net_r = (mth_gross_move - cost_price_equiv) / risk_abs

    # Stop-aware realized metrics (feed portfolio means, R-multiples, quarantine, taxonomy).
    realized_exit_price = ladder_exit_price if ladder_exit_price is not None else final_bar.price
    realized_gross_move = (
        (realized_exit_price - entry) if side == "LONG" else (entry - realized_exit_price)
    )
    realized_gross_bps = (realized_gross_move / entry) * _BPS_MULT
    realized_net_bps = realized_gross_bps - roundtrip_cost_bps
    realized_gross_r = realized_gross_move / risk_abs
    realized_net_r = (realized_gross_move - cost_price_equiv) / risk_abs
    ladder_exit_bps = realized_net_bps

    pre_stop_mfe_bps = (pre_stop_mfe_abs / entry) * _BPS_MULT
    pre_stop_mae_bps = (pre_stop_mae_abs / entry) * _BPS_MULT
    mfe_r = pre_stop_mfe_abs / risk_abs
    mae_r = pre_stop_mae_abs / risk_abs

    highest_tier = _tier_from_rank(tier_rank)
    classification = _classify_graded_alert(
        extended_chase=extended_chase,
        pre_stop_mfe_abs=pre_stop_mfe_abs,
        pre_stop_mae_abs=pre_stop_mae_abs,
        risk_abs=risk_abs,
        pre_stop_mfe_bps=pre_stop_mfe_bps,
        gross_bps=realized_gross_bps,
        net_bps=realized_net_bps,
        stopped_out_before_be10bp=stopped_out_before_be10bp,
    )

    base_record.update(
        {
            "straddling_bars_clipped_count": straddling_clipped_count,
            "forward_bars_evaluated": len(in_window_bars),
            "eval_ts_utc": _format_utc_exact(final_bar.eval_ts_utc, _snap_eval_ts_ns(final_bar)),
            "eval_price": _dec_str(final_bar.price),
            "realized_exit_price": _dec_str(realized_exit_price),
            "stop_exit_ts_utc": (
                _format_utc_exact(stop_exit_ts_utc, stop_exit_ts_ns)
                if stop_exit_ts_utc is not None and stop_exit_ts_ns is not None
                else None
            ),
            "horizon_sec": horizon_sec,
            "mfe_bps": _dec_str(pre_stop_mfe_bps),
            "mae_bps": _dec_str(pre_stop_mae_bps),
            "full_horizon_mfe_bps": _dec_str(full_horizon_mfe_bps),
            "full_horizon_mae_bps": _dec_str(full_horizon_mae_bps),
            "gross_bps": _dec_str(realized_gross_bps),
            "net_bps": _dec_str(realized_net_bps),
            "r_multiple": _dec_str(realized_net_r),
            "gross_r_multiple": _dec_str(realized_gross_r),
            "mark_to_horizon_gross_bps": _dec_str(mth_gross_bps),
            "mark_to_horizon_net_bps": _dec_str(mth_net_bps),
            "mark_to_horizon_r_multiple": _dec_str(mth_net_r),
            "mfe_r": _dec_str(mfe_r),
            "mae_r": _dec_str(mae_r),
            "highest_lossless_tier_reached": highest_tier,
            "stopped_out": stopped_out,
            "stopped_out_before_be10bp": stopped_out_before_be10bp,
            "lossless_ladder_exit_bps": _dec_str(ladder_exit_bps),
            "classification": classification,
        }
    )
    return base_record, rejected_bars_count, True, False


def _classify_graded_alert(
    *,
    extended_chase: bool,
    pre_stop_mfe_abs: Decimal,
    pre_stop_mae_abs: Decimal,
    risk_abs: Decimal,
    pre_stop_mfe_bps: Decimal,
    gross_bps: Decimal,
    net_bps: Decimal,
    stopped_out_before_be10bp: bool,
) -> AlertClassification:
    """Deterministic taxonomy separating early trends, extended winners, chase traps, and noise."""
    reached_1r = pre_stop_mfe_abs >= _ONE * risk_abs
    within_early_mae = pre_stop_mae_abs >= _EARLY_META_MAX_ADVERSE_R * risk_abs
    hit_fade_mae = pre_stop_mae_abs <= _IMMEDIATE_FADE_MIN_ADVERSE_R * risk_abs

    if (
        not extended_chase
        and not stopped_out_before_be10bp
        and reached_1r
        and within_early_mae
        and net_bps > _ZERO
    ):
        return "TRUE_EARLY_META_TREND"

    if extended_chase:
        if not stopped_out_before_be10bp and reached_1r and net_bps > _ZERO:
            return "EXTENDED_ENTRY_WINNER"
        if net_bps < _ZERO or stopped_out_before_be10bp:
            return "POST_INCENTIVE_CHASE_TRAP"
        return "FALSE_ALARM_NOISE"

    if (
        pre_stop_mfe_bps < _IMMEDIATE_FADE_MAX_MFE_BPS
        and hit_fade_mae
        and gross_bps <= _IMMEDIATE_FADE_MIN_ADVERSE_BPS
        and net_bps < _ZERO
    ):
        return "POST_INCENTIVE_CHASE_TRAP"

    return "FALSE_ALARM_NOISE"


def _mean_decimal(values: Sequence[Decimal]) -> Decimal | None:
    if not values:
        return None
    return sum(values, _ZERO) / Decimal(len(values))


def _summarize_group(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    usable_records = [r for r in records if r["classification"] != "PENDING_OUTCOME"]
    missing_records = [
        r for r in records if r["classification"] == "PENDING_OUTCOME" and not r["causal_rejected"]
    ]
    causal_rejected_alerts = [r for r in records if r["causal_rejected"]]

    cls_counts: dict[str, int] = {label: 0 for label in ALL_CLASSIFICATIONS}
    tier_counts: dict[str, int] = {tier: 0 for tier in ALL_LOSSLESS_TIERS}
    for rec in records:
        cls_counts[rec["classification"]] += 1
        tier_counts[rec["highest_lossless_tier_reached"]] += 1

    mfe_vals = [Decimal(r["mfe_bps"]) for r in usable_records if r["mfe_bps"] is not None]
    mae_vals = [Decimal(r["mae_bps"]) for r in usable_records if r["mae_bps"] is not None]
    net_vals = [Decimal(r["net_bps"]) for r in usable_records if r["net_bps"] is not None]
    r_vals = [Decimal(r["r_multiple"]) for r in usable_records if r["r_multiple"] is not None]

    return {
        "total_alerts": len(records),
        "usable_denominator": len(usable_records),
        "missing_horizon_count": len(missing_records),
        "causal_rejected_alerts_count": len(causal_rejected_alerts),
        "classification_counts": cls_counts,
        "highest_lossless_tier_counts": tier_counts,
        "mean_mfe_bps": _dec_str(_mean_decimal(mfe_vals)),
        "mean_mae_bps": _dec_str(_mean_decimal(mae_vals)),
        "mean_net_bps": _dec_str(_mean_decimal(net_vals)),
        "mean_r_multiple": _dec_str(_mean_decimal(r_vals)),
    }


def _confirm_adjustment_for_rates(
    *,
    usable_count: int,
    min_sample_size: int,
    chase_rate: Decimal | None,
    false_alarm_rate: Decimal | None,
    baseline_sec: int,
    min_sec: int,
    max_sec: int,
) -> dict[str, Any]:
    if usable_count == 0 or chase_rate is None or false_alarm_rate is None:
        return {
            "direction": "HOLD_INSUFFICIENT_DATA",
            "delta_sec": 0,
            "baseline_confirm_sec": baseline_sec,
            "recommended_confirm_sec": baseline_sec,
            "sample_size_sufficient": False,
            "rationale": "Zero usable graded post-alert records; hold baseline confirm window.",
        }
    if usable_count < min_sample_size:
        return {
            "direction": "HOLD_INSUFFICIENT_SAMPLE",
            "delta_sec": 0,
            "baseline_confirm_sec": baseline_sec,
            "recommended_confirm_sec": baseline_sec,
            "sample_size_sufficient": False,
            "rationale": (
                f"Only {usable_count} usable alert(s) (< minimum {min_sample_size}); "
                "hold baseline confirm window until sufficient support."
            ),
        }
    if chase_rate >= Decimal("0.40"):
        direction = "TIGHTEN_ANTI_CHASE"
        delta_sec = -15
        rationale = (
            f"Chase-trap share {_dec_str(chase_rate)} >= 0.4000; tighten confirm window by 15s "
            "to reject late post-incentive entries."
        )
    elif false_alarm_rate >= Decimal("0.50") and chase_rate < Decimal("0.25"):
        direction = "WIDEN_NOISE_FILTER"
        delta_sec = 10
        rationale = (
            f"False-alarm noise rate {_dec_str(false_alarm_rate)} >= 0.5000 with low chase share "
            f"{_dec_str(chase_rate)}; widen confirm window by 10s to filter whipsaw."
        )
    else:
        direction = "MAINTAIN_CURRENT"
        delta_sec = 0
        rationale = (
            "Chase-trap and false-alarm rates remain within balanced Optuna calibration band."
        )
    recommended = max(min_sec, min(max_sec, baseline_sec + delta_sec))
    return {
        "direction": direction,
        "delta_sec": delta_sec,
        "baseline_confirm_sec": baseline_sec,
        "recommended_confirm_sec": recommended,
        "sample_size_sufficient": True,
        "rationale": rationale,
    }


def _validate_grading_mode(mode: Any) -> GradingMode:
    if not isinstance(mode, str) or mode not in _VALID_GRADING_MODES:
        raise ValueError(
            f"grading_mode must be one of {sorted(_VALID_GRADING_MODES)}, got {mode!r}"
        )
    return "FIT_PREWALL" if mode == "FIT_PREWALL" else "LIVE_RECORD_SHADOW"


def _assert_dual_utc_et_temporal_wall(
    dt_utc: datetime,
    *,
    mode: GradingMode,
    label: str = "timestamp",
    ts_ns: int | None = None,
) -> None:
    """Enforce dual UTC + America/New_York sealed-holdout firewall (2026-10-02..2026-10-15).

    Always delegates to canonical ``post_alert_grader.assert_temporal_wall_allowed`` for
    standard epoch timestamps while independently enforcing BOTH UTC and ``America/New_York``
    calendar dates so UTC/ET midnight boundary rows can never breach the sealed holdout window
    or the ``FIT_PREWALL <= 2026-10-01`` cutoff.
    """
    utc_d = dt_utc.date()
    if SEALED_HOLDOUT_START <= utc_d <= SEALED_HOLDOUT_END:
        raise HoldoutLeakageError(
            f"Refused {label} on sealed holdout UTC date {utc_d.isoformat()} "
            f"(blocked window {SEALED_HOLDOUT_START}..{SEALED_HOLDOUT_END})"
        )
    if mode == "FIT_PREWALL" and utc_d > FIT_CUTOFF_DATE:
        raise HoldoutLeakageError(
            f"Refused {label} on UTC date {utc_d.isoformat()} under FIT_PREWALL "
            f"(strict cutoff <= {FIT_CUTOFF_DATE.isoformat()})"
        )

    if 1970 <= dt_utc.year <= 2200:
        effective_ns = ts_ns if ts_ns is not None else _dt_to_epoch_ns(dt_utc, field_name=label)
        assert_temporal_wall_allowed(effective_ns, mode=mode, label=label)
        return

    # Extreme out-of-epoch timestamps (e.g. year 9999 stress fixtures): still check ET date safely.
    try:
        ny_d = dt_utc.astimezone(_NY_TZ).date()
    except (OverflowError, ValueError):
        ny_d = utc_d
    if SEALED_HOLDOUT_START <= ny_d <= SEALED_HOLDOUT_END:
        raise HoldoutLeakageError(
            f"Refused {label} on sealed holdout ET date {ny_d.isoformat()} "
            f"(blocked window {SEALED_HOLDOUT_START}..{SEALED_HOLDOUT_END})"
        )
    if mode == "FIT_PREWALL" and ny_d > FIT_CUTOFF_DATE:
        raise HoldoutLeakageError(
            f"Refused {label} on ET date {ny_d.isoformat()} under FIT_PREWALL "
            f"(strict cutoff <= {FIT_CUTOFF_DATE.isoformat()})"
        )


def _coerce_non_bool_finite_float(raw: Any) -> float | None:
    if raw is None or isinstance(raw, bool):
        return None
    try:
        numeric = float(raw)
    except (TypeError, ValueError):
        return None
    return numeric if math.isfinite(numeric) else None


def _validate_cpcv_pbo(raw_pbo: Any) -> float | None:
    """Validate out-of-sample CPCV PBO strictly in [0.0, 1.0], rejecting bool/NaN/Inf/None."""
    val = _coerce_non_bool_finite_float(raw_pbo)
    if val is None or not (0.0 <= val <= 1.0):
        return None
    return val


def _normalize_cpcv_pbo_by_track(
    raw_map: Mapping[str, float | None] | None,
) -> dict[TrackName, float | None]:
    if raw_map is None:
        return {}
    if not isinstance(raw_map, Mapping):
        raise ValueError("cpcv_pbo_by_track must be a mapping when provided")
    normalized: dict[TrackName, float | None] = {}
    for key, val in raw_map.items():
        if type(key) is not str or key not in ALL_TRACKS:
            raise ValueError(f"Unknown or non-string track key in cpcv_pbo_by_track: {key!r}")
        track_key: TrackName = (
            TRACK_1_TECHNICAL_SECTOR_MID_LARGE
            if key == TRACK_1_TECHNICAL_SECTOR_MID_LARGE
            else TRACK_2_SMALL_CAP_EARLY_EXTREME
        )
        normalized[track_key] = _validate_cpcv_pbo(val)
    return normalized


@functools.lru_cache(maxsize=1)
def _get_nyse_calendar() -> Any:
    return mcal.get_calendar("NYSE")


def _count_nyse_sessions_with_status(
    usable: Sequence[Mapping[str, Any]],
) -> tuple[int, Literal["OK", "DEGRADED_CALENDAR_UNAVAILABLE", "DEGRADED_OUT_OF_RANGE"]]:
    """Count distinct real NYSE trading sessions (America/New_York) via pandas_market_calendars."""
    mature_dates: set[date] = set()
    for rec in usable:
        raw_ts = rec.get("alert_ts_utc")
        if not isinstance(raw_ts, str) or not raw_ts.strip():
            continue
        try:
            dt = _parse_utc_dt(raw_ts, field_name="record.alert_ts_utc")
            mature_dates.add(dt.astimezone(_NY_TZ).date())
        except (CausalGuardViolationError, OverflowError, ValueError):
            return 0, "DEGRADED_OUT_OF_RANGE"
    if not mature_dates:
        return 0, "OK"
    lo = min(mature_dates)
    hi = max(mature_dates)
    if lo.year < 1990 or hi.year > 2099:
        return 0, "DEGRADED_OUT_OF_RANGE"
    try:
        cal = _get_nyse_calendar()
        valid_days = cal.valid_days(start_date=lo.isoformat(), end_date=hi.isoformat())
        valid = {ts.date() for ts in valid_days}
    except (ImportError, ModuleNotFoundError, OSError):
        return 0, "DEGRADED_CALENDAR_UNAVAILABLE"
    except (ValueError, KeyError, LookupError, IndexError, OverflowError):
        return 0, "DEGRADED_OUT_OF_RANGE"
    return len(mature_dates & valid), "OK"


def _evaluate_canonical_optuna_gates(
    group_records: Sequence[Mapping[str, Any]],
    *,
    min_mature_alerts: int,
    min_nyse_sessions: int,
    min_coverage_ratio: float,
    max_cpcv_pbo: float,
    cpcv_pbo: float | None,
    holdout_contaminated: bool = False,
) -> dict[str, Any]:
    """Evaluate all canonical #468 fail-closed gates on a portfolio or per-track record slice."""
    total_n = len(group_records)
    group_holdout_contaminated = holdout_contaminated or any(
        _record_touches_sealed_holdout(r) for r in group_records
    )
    usable = [
        r
        for r in group_records
        if r["classification"] != "PENDING_OUTCOME" and not _record_touches_sealed_holdout(r)
    ]
    mature_n = len(usable)
    coverage_ratio = (mature_n / float(total_n)) if total_n > 0 else 0.0
    nyse_sessions, nyse_cal_status = _count_nyse_sessions_with_status(usable)

    net_vals = [Decimal(r["net_bps"]) for r in usable if r.get("net_bps") is not None]
    mean_net_dec = _mean_decimal(net_vals)
    mean_net_float = _coerce_non_bool_finite_float(mean_net_dec)

    chase_cnt = sum(1 for r in usable if r["classification"] == "POST_INCENTIVE_CHASE_TRAP")
    chase_rate_float = (chase_cnt / float(mature_n)) if mature_n > 0 else None

    monotonic_obj_bps: float | None = None
    if mean_net_float is not None and chase_rate_float is not None:
        monotonic_obj_bps = compute_monotonic_optuna_objective_bps(mean_net_float, chase_rate_float)

    valid_pbo = _validate_cpcv_pbo(cpcv_pbo)
    refusal_reasons: list[str] = []
    if group_holdout_contaminated:
        refusal_reasons.append("SEALED_HOLDOUT_CONTAMINATION")
    if mature_n < min_mature_alerts:
        refusal_reasons.append("INSUFFICIENT_MATURE_ALERTS")
    if nyse_cal_status != "OK":
        refusal_reasons.append("DEGRADED_NYSE_CALENDAR")
    if nyse_sessions < min_nyse_sessions:
        refusal_reasons.append("INSUFFICIENT_NYSE_SESSIONS")
    if total_n == 0 or coverage_ratio < min_coverage_ratio:
        refusal_reasons.append("LOW_MATURE_COVERAGE")
    if mean_net_float is None or mean_net_float <= 0.0:
        refusal_reasons.append("NON_POSITIVE_MEAN_NET_BPS")
    if monotonic_obj_bps is None or monotonic_obj_bps <= 0.0:
        refusal_reasons.append("NON_POSITIVE_OPTUNA_OBJECTIVE_BPS")
    if valid_pbo is None:
        refusal_reasons.append("MISSING_OR_INVALID_CPCV_PBO")
    elif valid_pbo >= max_cpcv_pbo:
        refusal_reasons.append("CPCV_PBO_ABOVE_THRESHOLD")

    return {
        "total_alerts": total_n,
        "mature_n": mature_n,
        "coverage_ratio": round(coverage_ratio, 6),
        "nyse_sessions_observed": nyse_sessions,
        "nyse_calendar_status": nyse_cal_status,
        "mean_net_bps": _dec_str(mean_net_dec),
        "monotonic_optuna_objective_bps": monotonic_obj_bps,
        "cpcv_pbo": round(valid_pbo, 6) if valid_pbo is not None else None,
        "optuna_ready": len(refusal_reasons) == 0,
        "optuna_refusal_reasons": refusal_reasons,
    }


def _build_track_tuning_signal(
    track: TrackName,
    track_records: Sequence[Mapping[str, Any]],
    *,
    min_track_sample: int,
    min_nyse_sessions: int,
    min_coverage_ratio: float,
    max_cpcv_pbo: float,
    cpcv_pbo: float | None,
    holdout_contaminated: bool = False,
) -> dict[str, Any]:
    baseline = (
        _TRACK1_BASELINE_CONFIRM_SEC
        if track == TRACK_1_TECHNICAL_SECTOR_MID_LARGE
        else _TRACK2_BASELINE_CONFIRM_SEC
    )
    min_bound, max_bound = (45, 120) if track == TRACK_1_TECHNICAL_SECTOR_MID_LARGE else (35, 110)
    usable = [
        r
        for r in track_records
        if r["classification"] != "PENDING_OUTCOME" and not _record_touches_sealed_holdout(r)
    ]
    gate = _evaluate_canonical_optuna_gates(
        track_records,
        min_mature_alerts=min_track_sample,
        min_nyse_sessions=min_nyse_sessions,
        min_coverage_ratio=min_coverage_ratio,
        max_cpcv_pbo=max_cpcv_pbo,
        cpcv_pbo=cpcv_pbo,
        holdout_contaminated=holdout_contaminated,
    )
    denom = len(usable)
    if denom == 0:
        adj = _confirm_adjustment_for_rates(
            usable_count=0,
            min_sample_size=min_track_sample,
            chase_rate=None,
            false_alarm_rate=None,
            baseline_sec=baseline,
            min_sec=min_bound,
            max_sec=max_bound,
        )
        return {
            "total_alerts": gate["total_alerts"],
            "usable_denominator": 0,
            "coverage_ratio": gate["coverage_ratio"],
            "nyse_sessions_observed": gate["nyse_sessions_observed"],
            "nyse_calendar_status": gate["nyse_calendar_status"],
            "mean_net_bps": gate["mean_net_bps"],
            "monotonic_optuna_objective_bps": gate["monotonic_optuna_objective_bps"],
            "cpcv_pbo": gate["cpcv_pbo"],
            "optuna_ready": False,
            "optuna_refusal_reasons": gate["optuna_refusal_reasons"],
            "early_meta_trend_rate": None,
            "extended_entry_winner_rate": None,
            "chase_trap_rate": None,
            "false_alarm_rate": None,
            "mean_confirm_delay_sec": None,
            "recommended_confirm_window_adjustment": adj,
        }

    denom_dec = Decimal(denom)
    early_cnt = sum(1 for r in usable if r["classification"] == "TRUE_EARLY_META_TREND")
    ext_win_cnt = sum(1 for r in usable if r["classification"] == "EXTENDED_ENTRY_WINNER")
    chase_cnt = sum(1 for r in usable if r["classification"] == "POST_INCENTIVE_CHASE_TRAP")
    noise_cnt = sum(1 for r in usable if r["classification"] == "FALSE_ALARM_NOISE")
    delays = [
        Decimal(r["confirm_delay_sec"]) for r in usable if r.get("confirm_delay_sec") is not None
    ]

    chase_rate = Decimal(chase_cnt) / denom_dec
    noise_rate = Decimal(noise_cnt) / denom_dec
    adj = _confirm_adjustment_for_rates(
        usable_count=denom,
        min_sample_size=min_track_sample,
        chase_rate=chase_rate,
        false_alarm_rate=noise_rate,
        baseline_sec=baseline,
        min_sec=min_bound,
        max_sec=max_bound,
    )
    if not gate["optuna_ready"]:
        adj["direction"] = (
            "HOLD_INSUFFICIENT_SAMPLE"
            if denom < min_track_sample
            else "HOLD_CANONICAL_GATE_BLOCKED"
        )
        adj["delta_sec"] = 0
        adj["recommended_confirm_sec"] = baseline
        adj["sample_size_sufficient"] = False
        adj["rationale"] = (
            "Canonical #468 Optuna gates refused promotion "
            f"({', '.join(gate['optuna_refusal_reasons'])}); hold baseline confirm window."
        )
    return {
        "total_alerts": gate["total_alerts"],
        "usable_denominator": denom,
        "coverage_ratio": gate["coverage_ratio"],
        "nyse_sessions_observed": gate["nyse_sessions_observed"],
        "nyse_calendar_status": gate["nyse_calendar_status"],
        "mean_net_bps": gate["mean_net_bps"],
        "monotonic_optuna_objective_bps": gate["monotonic_optuna_objective_bps"],
        "cpcv_pbo": gate["cpcv_pbo"],
        "optuna_ready": gate["optuna_ready"],
        "optuna_refusal_reasons": gate["optuna_refusal_reasons"],
        "early_meta_trend_rate": _dec_str(Decimal(early_cnt) / denom_dec),
        "extended_entry_winner_rate": _dec_str(Decimal(ext_win_cnt) / denom_dec),
        "chase_trap_rate": _dec_str(chase_rate),
        "false_alarm_rate": _dec_str(noise_rate),
        "mean_confirm_delay_sec": _dec_str(_mean_decimal(delays)),
        "recommended_confirm_window_adjustment": adj,
    }


def _build_compounding_tuning_signals(
    records: Sequence[Mapping[str, Any]],
    *,
    min_optuna_sample_size: int = DEFAULT_MIN_OPTUNA_USABLE_ALERTS,
    min_nyse_sessions: int = DEFAULT_MIN_NYSE_SESSIONS,
    min_coverage_ratio: float = DEFAULT_MIN_COVERAGE_RATIO,
    max_cpcv_pbo: float = DEFAULT_MAX_CPCV_PBO_EXCLUSIVE,
    cpcv_pbo: float | None = None,
    cpcv_pbo_by_track: Mapping[str, float | None] | None = None,
    holdout_contaminated: bool = False,
) -> dict[str, Any]:
    record_holdout_contaminated = holdout_contaminated or any(
        _record_touches_sealed_holdout(r) for r in records
    )
    usable = [
        r
        for r in records
        if r["classification"] != "PENDING_OUTCOME" and not _record_touches_sealed_holdout(r)
    ]
    denom = len(usable)
    normalized_track_pbos = _normalize_cpcv_pbo_by_track(cpcv_pbo_by_track)
    populated_tracks = [track for track in ALL_TRACKS if any(r["track"] == track for r in usable)]

    effective_track_pbos: dict[TrackName, float | None] = {}
    for track in ALL_TRACKS:
        if cpcv_pbo_by_track is not None:
            effective_track_pbos[track] = normalized_track_pbos.get(track)
        elif len(populated_tracks) == 1 and populated_tracks[0] == track and cpcv_pbo is not None:
            effective_track_pbos[track] = _validate_cpcv_pbo(cpcv_pbo)
        else:
            effective_track_pbos[track] = None

    by_track_signals = {
        track: _build_track_tuning_signal(
            track,
            [r for r in records if r["track"] == track],
            min_track_sample=min_optuna_sample_size,
            min_nyse_sessions=min_nyse_sessions,
            min_coverage_ratio=min_coverage_ratio,
            max_cpcv_pbo=max_cpcv_pbo,
            cpcv_pbo=effective_track_pbos[track],
            holdout_contaminated=record_holdout_contaminated,
        )
        for track in ALL_TRACKS
    }

    effective_portfolio_pbo: float | None
    if cpcv_pbo is not None:
        effective_portfolio_pbo = _validate_cpcv_pbo(cpcv_pbo)
    elif cpcv_pbo_by_track is not None and populated_tracks:
        pop_pbos = [effective_track_pbos[t] for t in populated_tracks]
        effective_portfolio_pbo = (
            max(p for p in pop_pbos if p is not None)
            if all(p is not None for p in pop_pbos)
            else None
        )
    else:
        effective_portfolio_pbo = None

    portfolio_gate = _evaluate_canonical_optuna_gates(
        records,
        min_mature_alerts=min_optuna_sample_size,
        min_nyse_sessions=min_nyse_sessions,
        min_coverage_ratio=min_coverage_ratio,
        max_cpcv_pbo=max_cpcv_pbo,
        cpcv_pbo=effective_portfolio_pbo,
        holdout_contaminated=record_holdout_contaminated,
    )
    any_track_optuna_ready = (
        False
        if record_holdout_contaminated
        else any(bool(by_track_signals[track]["optuna_ready"]) for track in ALL_TRACKS)
    )

    if denom == 0:
        return {
            "optuna_ready": False,
            "any_track_optuna_ready": False,
            "holdout_contaminated": record_holdout_contaminated,
            "optuna_refusal_reasons": portfolio_gate["optuna_refusal_reasons"],
            "min_optuna_sample_size": min_optuna_sample_size,
            "min_nyse_sessions": min_nyse_sessions,
            "min_coverage_ratio": min_coverage_ratio,
            "max_cpcv_pbo": max_cpcv_pbo,
            "usable_denominator": 0,
            "coverage_ratio": portfolio_gate["coverage_ratio"],
            "nyse_sessions_observed": 0,
            "nyse_calendar_status": portfolio_gate["nyse_calendar_status"],
            "monotonic_optuna_objective_bps": None,
            "cpcv_pbo": portfolio_gate["cpcv_pbo"],
            "early_vs_chase_ratio": None,
            "early_vs_chase_status": "UNAVAILABLE_ZERO_EVENTS",
            "early_share_of_early_plus_chase": None,
            "early_meta_trend_rate": None,
            "extended_entry_winner_rate": None,
            "chase_trap_rate": None,
            "false_alarm_rate": None,
            "t1_plus_reach_rate": None,
            "t2_plus_reach_rate": None,
            "mean_net_bps": None,
            "mean_r_multiple": None,
            "mean_confirm_delay_sec": None,
            "toxic_symbol_quarantine_symbols": [],
            "toxic_symbol_quarantine_candidates": [],
            "by_track_signals": by_track_signals,
            "recommended_confirm_window_adjustment": {
                "direction": "HOLD_INSUFFICIENT_DATA",
                "delta_sec": 0,
                "baseline_track1_confirm_sec": _TRACK1_BASELINE_CONFIRM_SEC,
                "baseline_track2_confirm_sec": _TRACK2_BASELINE_CONFIRM_SEC,
                "recommended_track1_confirm_sec": _TRACK1_BASELINE_CONFIRM_SEC,
                "recommended_track2_confirm_sec": _TRACK2_BASELINE_CONFIRM_SEC,
                "rationale": (
                    "Zero usable graded post-alert records; hold baseline confirm windows."
                ),
            },
            "optuna_param_bounds": {
                TRACK_1_TECHNICAL_SECTOR_MID_LARGE: {
                    "early_to_after_confirm_window_sec": [45, 110],
                    "lossless_be_arm_r": ["0.4000", "0.8500"],
                    "tier1_partial_tp_r": ["1.0000", "1.7500"],
                    "tier2_trail_natr_mult": ["0.2500", "0.6000"],
                },
                TRACK_2_SMALL_CAP_EARLY_EXTREME: {
                    "early_to_after_confirm_window_sec": [35, 95],
                    "lossless_be_arm_r": ["0.6000", "1.3500"],
                    "tier1_partial_tp_r": ["1.5000", "2.6000"],
                    "tier2_trail_natr_mult": ["0.3500", "0.7500"],
                },
            },
        }

    denom_dec = Decimal(denom)
    early_cnt = sum(1 for r in usable if r["classification"] == "TRUE_EARLY_META_TREND")
    ext_win_cnt = sum(1 for r in usable if r["classification"] == "EXTENDED_ENTRY_WINNER")
    chase_cnt = sum(1 for r in usable if r["classification"] == "POST_INCENTIVE_CHASE_TRAP")
    noise_cnt = sum(1 for r in usable if r["classification"] == "FALSE_ALARM_NOISE")

    t1_plus = sum(1 for r in usable if r["highest_lossless_tier_reached"] != "NONE")
    t2_plus = sum(
        1
        for r in usable
        if r["highest_lossless_tier_reached"]
        in {"T2_1R_LOCK_045R", "T3_2R_LOCK_135R", "T4_3R_CLIMAX_REV"}
    )

    if chase_cnt > 0:
        early_vs_chase_ratio: str | None = _dec_str(Decimal(early_cnt) / Decimal(chase_cnt))
        early_vs_chase_status = "FINITE"
    elif early_cnt > 0:
        early_vs_chase_ratio = None
        early_vs_chase_status = "INFINITE_ZERO_CHASE"
    else:
        early_vs_chase_ratio = None
        early_vs_chase_status = "UNAVAILABLE_ZERO_EARLY_AND_CHASE"

    early_plus_chase = early_cnt + chase_cnt
    early_share = (
        _dec_str(Decimal(early_cnt) / Decimal(early_plus_chase)) if early_plus_chase > 0 else None
    )

    early_rate = Decimal(early_cnt) / denom_dec
    ext_win_rate = Decimal(ext_win_cnt) / denom_dec
    chase_rate = Decimal(chase_cnt) / denom_dec
    false_alarm_rate = Decimal(noise_cnt) / denom_dec

    net_vals = [Decimal(r["net_bps"]) for r in usable if r["net_bps"] is not None]
    r_vals = [Decimal(r["r_multiple"]) for r in usable if r["r_multiple"] is not None]
    delay_vals = [
        Decimal(r["confirm_delay_sec"]) for r in usable if r.get("confirm_delay_sec") is not None
    ]

    by_symbol: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for rec in usable:
        by_symbol[str(rec["symbol"])].append(rec)

    quarantine_candidates: list[dict[str, Any]] = []
    for sym in sorted(by_symbol):
        sym_rows = by_symbol[sym]
        sym_n = len(sym_rows)
        sym_chase = sum(1 for r in sym_rows if r["classification"] == "POST_INCENTIVE_CHASE_TRAP")
        sym_noise = sum(1 for r in sym_rows if r["classification"] == "FALSE_ALARM_NOISE")
        sym_early = sum(1 for r in sym_rows if r["classification"] == "TRUE_EARLY_META_TREND")
        sym_ext_win = sum(1 for r in sym_rows if r["classification"] == "EXTENDED_ENTRY_WINNER")
        sym_pre_be_stops = sum(1 for r in sym_rows if r["stopped_out_before_be10bp"])
        sym_nets = [Decimal(r["net_bps"]) for r in sym_rows if r["net_bps"] is not None]
        sym_maes = [Decimal(r["mae_bps"]) for r in sym_rows if r["mae_bps"] is not None]
        sym_mean_net = _mean_decimal(sym_nets) or _ZERO
        sym_worst_mae = min(sym_maes) if sym_maes else _ZERO
        adverse_share = Decimal(sym_chase + sym_noise) / Decimal(sym_n)

        reasons: list[str] = []
        if sym_chase >= 1 and sym_mean_net <= Decimal("-100"):
            reasons.append("CHASE_TRAP_DEEP_NEGATIVE_NET_BPS")
        if adverse_share >= Decimal("0.75") and sym_mean_net < Decimal("-50"):
            reasons.append("HIGH_ADVERSE_FAILURE_RATE")
        if sym_pre_be_stops >= 2:
            reasons.append("REPEATED_PRE_BE10BP_STOPOUTS")

        if reasons:
            quarantine_candidates.append(
                {
                    "symbol": sym,
                    "track": str(sym_rows[0]["track"]),
                    "usable_alerts": sym_n,
                    "early_meta_trend_count": sym_early,
                    "extended_entry_winner_count": sym_ext_win,
                    "chase_trap_count": sym_chase,
                    "false_alarm_count": sym_noise,
                    "pre_be10bp_stopouts": sym_pre_be_stops,
                    "mean_net_bps": _dec_str(sym_mean_net),
                    "worst_mae_bps": _dec_str(sym_worst_mae),
                    "reasons": reasons,
                }
            )

    portfolio_adj = _confirm_adjustment_for_rates(
        usable_count=denom,
        min_sample_size=min_optuna_sample_size,
        chase_rate=chase_rate,
        false_alarm_rate=false_alarm_rate,
        baseline_sec=_TRACK1_BASELINE_CONFIRM_SEC,
        min_sec=45,
        max_sec=120,
    )
    direction = str(portfolio_adj["direction"])
    delta_sec = int(portfolio_adj["delta_sec"])
    rationale = str(portfolio_adj["rationale"])

    optuna_ready = bool(portfolio_gate["optuna_ready"]) and not record_holdout_contaminated
    if optuna_ready:
        t1_adj = by_track_signals[TRACK_1_TECHNICAL_SECTOR_MID_LARGE][
            "recommended_confirm_window_adjustment"
        ]
        t2_adj = by_track_signals[TRACK_2_SMALL_CAP_EARLY_EXTREME][
            "recommended_confirm_window_adjustment"
        ]
        rec_t1 = int(t1_adj["recommended_confirm_sec"])
        rec_t2 = int(t2_adj["recommended_confirm_sec"])
        t1_bounds = (
            [max(35, rec_t1 - 20), min(120, rec_t1 + 20)]
            if by_track_signals[TRACK_1_TECHNICAL_SECTOR_MID_LARGE]["optuna_ready"]
            else [45, 110]
        )
        t2_bounds = (
            [max(30, rec_t2 - 20), min(110, rec_t2 + 20)]
            if by_track_signals[TRACK_2_SMALL_CAP_EARLY_EXTREME]["optuna_ready"]
            else [35, 95]
        )
    else:
        direction = (
            "HOLD_INSUFFICIENT_SAMPLE"
            if denom < min_optuna_sample_size
            else "HOLD_CANONICAL_GATE_BLOCKED"
        )
        delta_sec = 0
        rationale = (
            "Canonical #468 Optuna gates refused promotion "
            f"({', '.join(portfolio_gate['optuna_refusal_reasons'])}); "
            "hold baseline confirm windows."
        )
        rec_t1 = _TRACK1_BASELINE_CONFIRM_SEC
        rec_t2 = _TRACK2_BASELINE_CONFIRM_SEC
        t1_bounds = [45, 110]
        t2_bounds = [35, 95]
        for track_key, baseline_val in (
            (TRACK_1_TECHNICAL_SECTOR_MID_LARGE, _TRACK1_BASELINE_CONFIRM_SEC),
            (TRACK_2_SMALL_CAP_EARLY_EXTREME, _TRACK2_BASELINE_CONFIRM_SEC),
        ):
            track_adj = by_track_signals[track_key]["recommended_confirm_window_adjustment"]
            if track_adj["direction"] not in {
                "HOLD_INSUFFICIENT_DATA",
                "HOLD_INSUFFICIENT_SAMPLE",
                "HOLD_CANONICAL_GATE_BLOCKED",
            }:
                track_adj["direction"] = direction
                track_adj["delta_sec"] = 0
                track_adj["recommended_confirm_sec"] = baseline_val
                track_adj["sample_size_sufficient"] = False
                track_adj["rationale"] = rationale

    return {
        "optuna_ready": optuna_ready,
        "any_track_optuna_ready": any_track_optuna_ready,
        "holdout_contaminated": record_holdout_contaminated,
        "optuna_refusal_reasons": portfolio_gate["optuna_refusal_reasons"],
        "min_optuna_sample_size": min_optuna_sample_size,
        "min_nyse_sessions": min_nyse_sessions,
        "min_coverage_ratio": min_coverage_ratio,
        "max_cpcv_pbo": max_cpcv_pbo,
        "usable_denominator": denom,
        "coverage_ratio": portfolio_gate["coverage_ratio"],
        "nyse_sessions_observed": portfolio_gate["nyse_sessions_observed"],
        "nyse_calendar_status": portfolio_gate["nyse_calendar_status"],
        "monotonic_optuna_objective_bps": portfolio_gate["monotonic_optuna_objective_bps"],
        "cpcv_pbo": portfolio_gate["cpcv_pbo"],
        "early_vs_chase_ratio": early_vs_chase_ratio,
        "early_vs_chase_status": early_vs_chase_status,
        "early_share_of_early_plus_chase": early_share,
        "early_meta_trend_rate": _dec_str(early_rate),
        "extended_entry_winner_rate": _dec_str(ext_win_rate),
        "chase_trap_rate": _dec_str(chase_rate),
        "false_alarm_rate": _dec_str(false_alarm_rate),
        "t1_plus_reach_rate": _dec_str(Decimal(t1_plus) / denom_dec),
        "t2_plus_reach_rate": _dec_str(Decimal(t2_plus) / denom_dec),
        "mean_net_bps": _dec_str(_mean_decimal(net_vals)),
        "mean_r_multiple": _dec_str(_mean_decimal(r_vals)),
        "mean_confirm_delay_sec": _dec_str(_mean_decimal(delay_vals)),
        "toxic_symbol_quarantine_symbols": [c["symbol"] for c in quarantine_candidates],
        "toxic_symbol_quarantine_candidates": quarantine_candidates,
        "by_track_signals": by_track_signals,
        "recommended_confirm_window_adjustment": {
            "direction": direction,
            "delta_sec": delta_sec,
            "baseline_track1_confirm_sec": _TRACK1_BASELINE_CONFIRM_SEC,
            "baseline_track2_confirm_sec": _TRACK2_BASELINE_CONFIRM_SEC,
            "recommended_track1_confirm_sec": rec_t1,
            "recommended_track2_confirm_sec": rec_t2,
            "rationale": rationale,
        },
        "optuna_param_bounds": {
            TRACK_1_TECHNICAL_SECTOR_MID_LARGE: {
                "early_to_after_confirm_window_sec": t1_bounds,
                "lossless_be_arm_r": ["0.4000", "0.8500"],
                "tier1_partial_tp_r": ["1.0000", "1.7500"],
                "tier2_trail_natr_mult": ["0.2500", "0.6000"],
            },
            TRACK_2_SMALL_CAP_EARLY_EXTREME: {
                "early_to_after_confirm_window_sec": t2_bounds,
                "lossless_be_arm_r": ["0.6000", "1.3500"],
                "tier1_partial_tp_r": ["1.5000", "2.6000"],
                "tier2_trail_natr_mult": ["0.3500", "0.7500"],
            },
        },
    }


_MERGEABLE_OPTIONAL_ALERT_FIELDS: Final[tuple[str, ...]] = (
    "tv_symbol",
    "session",
    "alert_type",
    "setup_archetype",
    "opportunity_track",
    "explicit_track",
    "stage",
    "early_ignition_detected",
    "early_momentum_rocket",
    "peak_confirmed",
    "daily_change_pct",
    "intraday_from_open_pct",
    "liquidity_tier",
    "price_tier",
    "is_flagship_liquid",
    "dollar_vol",
    "rvol",
    "natr_pct",
    "confirm_delay_sec",
    "causal_ref_price",
)


def _merge_duplicate_alert(
    primary: AlertEventRecord,
    incoming: AlertEventRecord,
) -> tuple[AlertEventRecord, list[str]]:
    """Merge metadata from a lower-precedence duplicate; alert-native beats mover backfill."""
    updates: dict[str, Any] = {}
    conflicts: list[str] = []
    merged_mover_fields = set(primary.mover_context_fields)

    for field in _MERGEABLE_OPTIONAL_ALERT_FIELDS:
        p_val = getattr(primary, field)
        i_val = getattr(incoming, field)
        p_from_mover = field in primary.mover_context_fields
        i_from_mover = field in incoming.mover_context_fields

        if p_val is None and i_val is not None:
            updates[field] = i_val
            if i_from_mover:
                merged_mover_fields.add(field)
            else:
                merged_mover_fields.discard(field)
        elif p_from_mover and not i_from_mover and i_val is not None:
            # Alert-native metadata on duplicate always outranks older mover context backfill.
            updates[field] = i_val
            merged_mover_fields.discard(field)
        elif not p_from_mover and i_from_mover:
            # Keep alert-native primary value without treating mover backfill as a conflict.
            continue
        elif p_val is not None and i_val is not None and p_val != i_val:
            conflicts.append(f"{field}:{p_val}!={i_val}")

    merged_memberships = tuple(
        sorted(set(primary.list_memberships) | set(incoming.list_memberships))
    )
    if merged_memberships != primary.list_memberships:
        updates["list_memberships"] = merged_memberships

    if primary.mover_context_status == "NONE" and incoming.mover_context_status != "NONE":
        updates["mover_context_status"] = incoming.mover_context_status

    merged_signal_utc = primary.signal_ts_utc
    merged_signal_ns = primary.signal_ts_ns
    if incoming.signal_ts_utc is not None and (
        merged_signal_utc is None
        or (
            _is_sealed_holdout_dt(incoming.signal_ts_utc)
            and not _is_sealed_holdout_dt(merged_signal_utc)
        )
    ):
        merged_signal_utc = incoming.signal_ts_utc
        merged_signal_ns = incoming.signal_ts_ns
        updates["signal_ts_utc"] = merged_signal_utc

    new_mover_frozenset = frozenset(merged_mover_fields)
    if not updates and new_mover_frozenset == primary.mover_context_fields:
        return primary, conflicts

    merged = AlertEventRecord(
        alert_id=primary.alert_id,
        symbol=primary.symbol,
        side=primary.side,
        alert_ts_utc=primary.alert_ts_utc,
        entry_price=primary.entry_price,
        stop_price=primary.stop_price,
        source=primary.source,
        tv_symbol=updates.get("tv_symbol", primary.tv_symbol),
        session=updates.get("session", primary.session),
        alert_type=updates.get("alert_type", primary.alert_type),
        setup_archetype=updates.get("setup_archetype", primary.setup_archetype),
        opportunity_track=updates.get("opportunity_track", primary.opportunity_track),
        stage=updates.get("stage", primary.stage),
        early_ignition_detected=updates.get(
            "early_ignition_detected", primary.early_ignition_detected
        ),
        early_momentum_rocket=updates.get("early_momentum_rocket", primary.early_momentum_rocket),
        peak_confirmed=updates.get("peak_confirmed", primary.peak_confirmed),
        daily_change_pct=updates.get("daily_change_pct", primary.daily_change_pct),
        intraday_from_open_pct=updates.get(
            "intraday_from_open_pct", primary.intraday_from_open_pct
        ),
        liquidity_tier=updates.get("liquidity_tier", primary.liquidity_tier),
        price_tier=updates.get("price_tier", primary.price_tier),
        is_flagship_liquid=updates.get("is_flagship_liquid", primary.is_flagship_liquid),
        dollar_vol=updates.get("dollar_vol", primary.dollar_vol),
        rvol=updates.get("rvol", primary.rvol),
        natr_pct=updates.get("natr_pct", primary.natr_pct),
        list_memberships=updates.get("list_memberships", primary.list_memberships),
        confirm_delay_sec=updates.get("confirm_delay_sec", primary.confirm_delay_sec),
        explicit_track=updates.get("explicit_track", primary.explicit_track),
        causal_ref_price=updates.get("causal_ref_price", primary.causal_ref_price),
        mover_context_status=updates.get("mover_context_status", primary.mover_context_status),
        mover_context_fields=new_mover_frozenset,
        rejected_stop_price=primary.rejected_stop_price,
        ingestion_invalid_reason=primary.ingestion_invalid_reason,
        alert_ts_ns=_alert_ts_ns(primary),
        signal_ts_utc=merged_signal_utc,
        signal_ts_ns=merged_signal_ns,
    )
    return merged, conflicts


def build_post_alert_performance_manifest(
    *,
    alerts: Sequence[AlertEventRecord],
    forward_snapshots: Sequence[ForwardPriceSnapshot],
    cost_bps_per_side: Decimal = DEFAULT_COST_BPS_PER_SIDE,
    min_horizon_sec: int = DEFAULT_MIN_HORIZON_SEC,
    max_horizon_sec: int = DEFAULT_MAX_HORIZON_SEC,
    min_optuna_sample_size: int = DEFAULT_MIN_OPTUNA_USABLE_ALERTS,
    min_nyse_sessions: int = DEFAULT_MIN_NYSE_SESSIONS,
    min_coverage_ratio: float = DEFAULT_MIN_COVERAGE_RATIO,
    max_cpcv_pbo: float = DEFAULT_MAX_CPCV_PBO_EXCLUSIVE,
    cpcv_pbo: float | None = None,
    cpcv_pbo_by_track: Mapping[str, float | None] | None = None,
    grading_mode: GradingMode = DEFAULT_GRADING_MODE,
    strict_holdout_raise: bool = False,
    generated_at_utc: datetime | str | int | None = None,
    generated_at_ns: int | None = None,
    source_provenance: Mapping[str, Any] | None = None,
    ingestion_summary: Mapping[str, Any] | None = None,
    mover_ref_prices: Mapping[str, Decimal] | None = None,
    risk_kernel_path: Path | None = None,
) -> dict[str, Any]:
    """Build and SHA-256 seal a ``tier0.alert-after-performance.v1`` manifest."""
    risk_digest = verify_risk_kernel_sha256(risk_kernel_path)
    validated_mode = _validate_grading_mode(grading_mode)
    if type(strict_holdout_raise) is not bool:
        raise ValueError(f"strict_holdout_raise must be a bool, got {strict_holdout_raise!r}")
    cost_dec = _parse_optional_decimal(cost_bps_per_side, field_name="cost_bps_per_side")
    if cost_dec is None or cost_dec < _ZERO:
        raise ValueError(f"cost_bps_per_side must be non-negative, got {cost_bps_per_side!r}")

    validated_min_h = _parse_optional_int(
        min_horizon_sec, field_name="min_horizon_sec", min_value=1
    )
    validated_max_h = _parse_optional_int(
        max_horizon_sec, field_name="max_horizon_sec", min_value=1
    )
    validated_min_optuna = _parse_optional_int(
        min_optuna_sample_size,
        field_name="min_optuna_sample_size",
        min_value=1,
    )
    if validated_min_optuna is None:
        raise ValueError(
            f"min_optuna_sample_size must be a positive int, got {min_optuna_sample_size!r}"
        )
    if validated_mode == "FIT_PREWALL" and validated_min_optuna < MIN_MATURE_ALERTS_PER_TRACK:
        raise ValueError(
            f"min_optuna_sample_size must be >= {MIN_MATURE_ALERTS_PER_TRACK} under "
            f"FIT_PREWALL, got {min_optuna_sample_size!r}"
        )
    effective_min_optuna = max(MIN_MATURE_ALERTS_PER_TRACK, validated_min_optuna)
    validated_min_sessions = _parse_optional_int(
        min_nyse_sessions,
        field_name="min_nyse_sessions",
        min_value=MIN_NYSE_SESSIONS_PER_TRACK,
    )
    validated_min_cov = _coerce_non_bool_finite_float(min_coverage_ratio)
    validated_max_pbo = _coerce_non_bool_finite_float(max_cpcv_pbo)
    if (
        validated_min_h is None
        or validated_max_h is None
        or validated_min_sessions is None
        or validated_max_h < validated_min_h
    ):
        raise ValueError(
            f"horizon bounds must satisfy 1 <= min_horizon_sec ({min_horizon_sec}) "
            f"<= max_horizon_sec ({max_horizon_sec})"
        )
    if validated_min_cov is None or not (MIN_COVERAGE_RATIO_PER_TRACK <= validated_min_cov <= 1.0):
        raise ValueError(
            "min_coverage_ratio must be finite non-bool in "
            f"[{MIN_COVERAGE_RATIO_PER_TRACK}, 1.0], got {min_coverage_ratio!r}"
        )
    if validated_max_pbo is None or not (0.0 < validated_max_pbo <= MAX_CPCV_PBO_EXCLUSIVE):
        raise ValueError(
            "max_cpcv_pbo must be finite non-bool in "
            f"(0.0, {MAX_CPCV_PBO_EXCLUSIVE}], got {max_cpcv_pbo!r}"
        )

    # Dual UTC + America/New_York sealed-holdout firewall BEFORE touching or grading any rows.
    # FIT_PREWALL and strict_holdout_raise=True raise HoldoutLeakageError immediately;
    # default LIVE_RECORD_SHADOW quarantines holdout rows ungraded (holdout_rows_opened=0)
    # and forces optuna_ready=False via holdout_contaminated=True.
    if validated_mode == "FIT_PREWALL" or strict_holdout_raise:
        for alert in alerts:
            _assert_dual_utc_et_temporal_wall(
                alert.alert_ts_utc,
                mode=validated_mode,
                label=f"alert:{alert.alert_id}",
                ts_ns=_alert_ts_ns(alert),
            )
            if alert.signal_ts_utc is not None:
                _assert_dual_utc_et_temporal_wall(
                    alert.signal_ts_utc,
                    mode=validated_mode,
                    label=f"alert_signal:{alert.alert_id}",
                    ts_ns=alert.signal_ts_ns,
                )
        for snap in forward_snapshots:
            _assert_dual_utc_et_temporal_wall(
                snap.eval_ts_utc,
                mode=validated_mode,
                label=f"forward_snapshot:{snap.symbol}",
                ts_ns=_snap_eval_ts_ns(snap),
            )
            if snap.bar_open_ts_utc is not None:
                _assert_dual_utc_et_temporal_wall(
                    snap.bar_open_ts_utc,
                    mode=validated_mode,
                    label=f"forward_snapshot_open:{snap.symbol}",
                    ts_ns=_snap_bar_open_ts_ns(snap),
                )

    if generated_at_utc is not None:
        gen_dt, gen_ns = _resolve_snapshot_dt_and_ns(
            generated_at_utc,
            generated_at_ns,
            field_name="generated_at_utc",
        )
    elif generated_at_ns is not None:
        gen_dt, gen_ns = _parse_exact_utc_dt_and_ns(
            None,
            field_name="generated_at_utc",
            explicit_ns=generated_at_ns,
        )
    else:
        gen_dt = datetime.now(tz=UTC)
        gen_ns = _dt_to_epoch_ns(gen_dt, field_name="generated_at_utc")

    raw_snaps_by_symbol: dict[str, list[ForwardPriceSnapshot]] = defaultdict(list)
    for snap in forward_snapshots:
        raw_snaps_by_symbol[snap.symbol].append(snap)
    snaps_by_symbol: dict[str, list[ForwardPriceSnapshot]] = {
        sym: _canonicalize_symbol_snapshots(sym_snaps)
        for sym, sym_snaps in raw_snaps_by_symbol.items()
    }

    # Deduplicate events matching exact event identity (alert_id, symbol, alert_ts_utc,
    # side, entry_price, stop_price, rejected_stop_price, ingestion_invalid_reason) while
    # merging richer optional metadata from lower-precedence copies and flagging any
    # non-null metadata disagreements. Distinct colliding alert_ids are PRESERVED.
    retained_by_key: dict[tuple[Any, ...], AlertEventRecord] = {}
    conflicts_by_key: dict[tuple[Any, ...], list[str]] = {}
    retained_keys: list[tuple[Any, ...]] = []
    exact_duplicates_deduplicated_count = 0
    duplicate_metadata_conflicts_count = 0
    for alert in alerts:
        exact_key = (
            alert.alert_id,
            alert.symbol,
            _alert_ts_ns(alert),
            alert.side,
            alert.entry_price,
            alert.stop_price,
            alert.rejected_stop_price,
            alert.ingestion_invalid_reason,
        )
        if exact_key in retained_by_key:
            exact_duplicates_deduplicated_count += 1
            merged, new_conflicts = _merge_duplicate_alert(retained_by_key[exact_key], alert)
            retained_by_key[exact_key] = merged
            if new_conflicts:
                duplicate_metadata_conflicts_count += len(new_conflicts)
                conflicts_by_key[exact_key].extend(new_conflicts)
            continue
        retained_by_key[exact_key] = alert
        conflicts_by_key[exact_key] = []
        retained_keys.append(exact_key)

    retained_entries = [(retained_by_key[k], tuple(conflicts_by_key[k])) for k in retained_keys]

    alert_id_counts: dict[str, int] = defaultdict(int)
    for alert, _ in retained_entries:
        alert_id_counts[alert.alert_id] += 1
    colliding_alert_ids = {aid for aid, cnt in alert_id_counts.items() if cnt > 1}
    conflicting_alert_id_groups_count = len(colliding_alert_ids)
    conflicting_alert_id_events_count = sum(cnt - 1 for cnt in alert_id_counts.values() if cnt > 1)

    ordered_entries = sorted(
        retained_entries,
        key=lambda pair: (
            _alert_ts_ns(pair[0]),
            pair[0].symbol,
            pair[0].source,
            pair[0].alert_id,
            pair[0].side or "",
            pair[0].entry_price if pair[0].entry_price is not None else _ZERO,
            pair[0].stop_price if pair[0].stop_price is not None else _ZERO,
            pair[0].rejected_stop_price if pair[0].rejected_stop_price is not None else _ZERO,
            pair[0].ingestion_invalid_reason or "",
        ),
    )

    records: list[dict[str, Any]] = []
    usable_denominator = 0
    missing_horizon_count = 0
    causal_rejected_alerts_count = 0
    causal_rejected_bar_observations_count = 0
    straddling_bars_clipped_total = 0

    missing_side_count = 0
    invalid_stop_geometry_count = 0
    missing_entry_price_count = 0
    immature_horizon_count = 0
    expired_horizon_count = 0
    missing_forward_quote_count = 0

    for alert, meta_conflicts in ordered_entries:
        ref_px = mover_ref_prices.get(alert.symbol) if mover_ref_prices is not None else None
        rec, rej_bars, is_usable, is_causal_rejected_alert = _grade_single_alert(
            alert,
            candidate_snapshots=snaps_by_symbol.get(alert.symbol, ()),
            cost_bps_per_side=cost_dec,
            generated_at_utc=gen_dt,
            generated_at_ns=gen_ns,
            min_horizon_sec=validated_min_h,
            max_horizon_sec=validated_max_h,
            alert_id_collision=alert.alert_id in colliding_alert_ids,
            metadata_conflicts=meta_conflicts,
            mover_ref_price=ref_px,
        )
        records.append(rec)
        causal_rejected_bar_observations_count += rej_bars
        straddling_bars_clipped_total += int(rec["straddling_bars_clipped_count"])

        if is_usable:
            usable_denominator += 1
        elif is_causal_rejected_alert:
            causal_rejected_alerts_count += 1
        else:
            missing_horizon_count += 1
            reason = rec["pending_reason"]
            if reason in {"MISSING_ALERT_SIDE", "INVALID_ALERT_SIDE"}:
                missing_side_count += 1
            elif reason in {"INVALID_STOP_PRICE_GEOMETRY", "INVALID_STOP_PRICE_VALUE"}:
                invalid_stop_geometry_count += 1
            elif reason in {"MISSING_ENTRY_PRICE_AT_ALERT_TS", "INVALID_ENTRY_PRICE_VALUE"}:
                missing_entry_price_count += 1
            elif reason == "IMMATURE_HORIZON_BELOW_MIN_SEC":
                immature_horizon_count += 1
            elif reason == "HORIZON_EXPIRED_NO_IN_WINDOW_QUOTE":
                expired_horizon_count += 1
            else:
                missing_forward_quote_count += 1

    portfolio_summary = _summarize_group(records)
    by_track: dict[str, dict[str, Any]] = {
        track: _summarize_group([r for r in records if r["track"] == track]) for track in ALL_TRACKS
    }
    holdout_contaminated = (
        bool(ingestion_summary and ingestion_summary.get("holdout_contaminated_skipped_rows"))
        or any(_record_touches_sealed_holdout(r) for r in records)
        or any(
            a.signal_ts_utc is not None and _is_sealed_holdout_dt(a.signal_ts_utc) for a in alerts
        )
        or any(
            _is_sealed_holdout_dt(snap.eval_ts_utc)
            or (snap.bar_open_ts_utc is not None and _is_sealed_holdout_dt(snap.bar_open_ts_utc))
            for snap in forward_snapshots
        )
    )
    tuning_signals = _build_compounding_tuning_signals(
        records,
        min_optuna_sample_size=effective_min_optuna,
        min_nyse_sessions=validated_min_sessions,
        min_coverage_ratio=validated_min_cov,
        max_cpcv_pbo=validated_max_pbo,
        cpcv_pbo=cpcv_pbo,
        cpcv_pbo_by_track=cpcv_pbo_by_track,
        holdout_contaminated=holdout_contaminated,
    )

    alerts_received_before_dedup = len(alerts)
    raw_source_rows_seen = (
        int(ingestion_summary["raw_source_rows_seen"])
        if ingestion_summary is not None and "raw_source_rows_seen" in ingestion_summary
        else alerts_received_before_dedup
    )
    skipped_malformed_source_rows = (
        int(ingestion_summary["skipped_malformed_source_rows"])
        if ingestion_summary is not None and "skipped_malformed_source_rows" in ingestion_summary
        else 0
    )
    degraded_reasons = (
        list(ingestion_summary["degraded_reasons"])
        if ingestion_summary is not None and "degraded_reasons" in ingestion_summary
        else []
    )
    if conflicting_alert_id_events_count > 0:
        degraded_reasons.append(f"CONFLICTING_ALERT_ID_EVENTS:{conflicting_alert_id_events_count}")
    if duplicate_metadata_conflicts_count > 0:
        degraded_reasons.append(
            f"DUPLICATE_METADATA_CONFLICTS:{duplicate_metadata_conflicts_count}"
        )

    # Fail-closed invariant verification before sealing manifest.
    denom_identity_ok = (
        len(records) == usable_denominator + missing_horizon_count + causal_rejected_alerts_count
    )
    missing_breakdown_ok = missing_horizon_count == (
        missing_side_count
        + invalid_stop_geometry_count
        + missing_entry_price_count
        + immature_horizon_count
        + expired_horizon_count
        + missing_forward_quote_count
    )
    cls_sum_ok = sum(portfolio_summary["classification_counts"].values()) == len(records)
    pending_match_ok = (
        portfolio_summary["classification_counts"]["PENDING_OUTCOME"]
        == missing_horizon_count + causal_rejected_alerts_count
    )
    ingestion_identity_ok = (
        raw_source_rows_seen == skipped_malformed_source_rows + alerts_received_before_dedup
        and alerts_received_before_dedup == len(records) + exact_duplicates_deduplicated_count
    )
    if not (denom_identity_ok and missing_breakdown_ok and cls_sum_ok and pending_match_ok):
        raise CausalGuardViolationError(
            "Denominator accounting identity violation: "
            f"total={len(records)}, usable={usable_denominator}, "
            f"missing={missing_horizon_count}, causal_rejected={causal_rejected_alerts_count}"
        )
    if not ingestion_identity_ok:
        raise CausalGuardViolationError(
            "Ingestion accounting identity violation: "
            f"raw={raw_source_rows_seen}, skipped={skipped_malformed_source_rows}, "
            f"received={alerts_received_before_dedup}, retained={len(records)}, "
            f"deduped={exact_duplicates_deduplicated_count}"
        )

    sealed_window_str = f"{SEALED_HOLDOUT_START.isoformat()}..{SEALED_HOLDOUT_END.isoformat()}"
    manifest: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "generated_at_utc": _format_utc_exact(gen_dt, gen_ns),
        "grading_mode": validated_mode,
        "fit_cutoff_date": FIT_CUTOFF_DATE.isoformat(),
        "sealed_holdout_window": sealed_window_str,
        "holdout_rows_opened": HOLDOUT_ROWS_OPENED,
        "paper_only": PAPER_ONLY,
        "live_execution_enabled": LIVE_EXECUTION_ENABLED,
        "order_eligible": ORDER_ELIGIBLE,
        "semi_auto_confirmed": SEMI_AUTO_CONFIRMED,
        "mac_broker_ports": MAC_BROKER_PORTS,
        "risk_kernel_sha256": risk_digest,
        "risk_kernel_immutable_verified": True,
        "safety_guards": {
            "paper_only": PAPER_ONLY,
            "live_execution_enabled": LIVE_EXECUTION_ENABLED,
            "order_eligible": ORDER_ELIGIBLE,
            "semi_auto_confirmed": SEMI_AUTO_CONFIRMED,
            "mac_broker_ports": MAC_BROKER_PORTS,
            "holdout_rows_opened": HOLDOUT_ROWS_OPENED,
            "sealed_holdout_window": sealed_window_str,
            "risk_kernel_sha256": risk_digest,
            "risk_kernel_immutable_verified": True,
        },
        "horizon_window": {
            "min_horizon_sec": validated_min_h,
            "max_horizon_sec": validated_max_h,
        },
        "cost_model": {
            "cost_bps_per_side": _dec_str(cost_dec),
            "roundtrip_cost_bps": _dec_str(_TWO * cost_dec),
        },
        "ingestion_degraded": len(degraded_reasons) > 0,
        "degraded_reasons": degraded_reasons,
        "total_alerts_ingested": len(records),
        "usable_denominator": usable_denominator,
        "missing_horizon_count": missing_horizon_count,
        "causal_rejected_count": causal_rejected_alerts_count,
        "causal_rejected_alerts_count": causal_rejected_alerts_count,
        "causal_rejected_bar_observations_count": causal_rejected_bar_observations_count,
        "ingestion_audit": {
            "raw_source_rows_seen": raw_source_rows_seen,
            "skipped_malformed_source_rows": skipped_malformed_source_rows,
            "alerts_received_before_dedup": alerts_received_before_dedup,
            "exact_duplicates_deduplicated_count": exact_duplicates_deduplicated_count,
            "duplicate_metadata_conflicts_count": duplicate_metadata_conflicts_count,
            "conflicting_alert_id_groups_count": conflicting_alert_id_groups_count,
            "conflicting_alert_id_events_count": conflicting_alert_id_events_count,
            "total_alerts_ingested": len(records),
            "ingestion_identity_holds": ingestion_identity_ok,
        },
        "denominator_audit": {
            "total_alerts_ingested": len(records),
            "usable_denominator": usable_denominator,
            "missing_horizon_count": missing_horizon_count,
            "missing_side_count": missing_side_count,
            "invalid_stop_geometry_count": invalid_stop_geometry_count,
            "missing_entry_price_count": missing_entry_price_count,
            "immature_horizon_count": immature_horizon_count,
            "expired_horizon_count": expired_horizon_count,
            "missing_forward_quote_count": missing_forward_quote_count,
            "causal_rejected_count": causal_rejected_alerts_count,
            "causal_rejected_alerts_count": causal_rejected_alerts_count,
            "causal_rejected_bar_observations_count": causal_rejected_bar_observations_count,
            "causal_rejected_snapshot_observations_count": causal_rejected_bar_observations_count,
            "straddling_bars_clipped_total": straddling_bars_clipped_total,
            "identity_holds": denom_identity_ok,
        },
        "classification_counts": portfolio_summary["classification_counts"],
        "highest_lossless_tier_counts": portfolio_summary["highest_lossless_tier_counts"],
        "portfolio_metrics": {
            "mean_mfe_bps": portfolio_summary["mean_mfe_bps"],
            "mean_mae_bps": portfolio_summary["mean_mae_bps"],
            "mean_net_bps": portfolio_summary["mean_net_bps"],
            "mean_r_multiple": portfolio_summary["mean_r_multiple"],
        },
        "by_track": by_track,
        "compounding_tuning_signals": tuning_signals,
        "source_provenance": dict(source_provenance) if source_provenance is not None else {},
        "records": records,
    }
    manifest["manifest_sha256"] = compute_manifest_sha256(manifest)
    return manifest


def _normalize_forward_snapshot_payload(
    item: ForwardPriceSnapshot | Mapping[str, Any],
    *,
    default_source: str,
    grading_mode: GradingMode,
) -> dict[str, Any]:
    if isinstance(item, ForwardPriceSnapshot):
        raw_sym = item.symbol
        eval_dt = item.eval_ts_utc
        eval_ns = _snap_eval_ts_ns(item)
        if eval_ns <= 0 or eval_ns > _MAX_EPOCH_NS:
            raise CausalGuardViolationError(f"eval_ts_utc timestamp out of bounds: {eval_dt!r}")
        open_dt: datetime | None = item.bar_open_ts_utc
        open_ns: int | None = _snap_bar_open_ts_ns(item)
        if open_ns is not None and (open_ns <= 0 or open_ns > _MAX_EPOCH_NS):
            raise CausalGuardViolationError(f"bar_open_ts_utc timestamp out of bounds: {open_dt!r}")
        interval_sec = item.bar_interval_sec
        px_dec: Decimal | None = item.price
        op_dec = item.open
        hi_dec = item.high
        lo_dec = item.low
        bid_dec = item.bid
        ask_dec = item.ask
        source_val = str(item.source or default_source).strip() or default_source
    elif isinstance(item, Mapping):
        raw_sym = _first_non_none(item, ("symbol", "tv_symbol"))
        if not isinstance(raw_sym, str) or not raw_sym.strip():
            raise CausalGuardViolationError("Forward snapshot record requires non-empty symbol")
        if "paper_only" in item and item["paper_only"] is not True:
            raise CausalGuardViolationError(
                f"Forward snapshot paper_only must be True, got {item['paper_only']!r}"
            )
        if "order_eligible" in item and item["order_eligible"] is not False:
            raise CausalGuardViolationError(
                f"Forward snapshot order_eligible must be False, got {item['order_eligible']!r}"
            )
        if "live_execution_enabled" in item and item["live_execution_enabled"] is not False:
            raise CausalGuardViolationError(
                "Forward snapshot live_execution_enabled must be False, "
                f"got {item['live_execution_enabled']!r}"
            )
        if "semi_auto_confirmed" in item and item["semi_auto_confirmed"] is not False:
            raise CausalGuardViolationError(
                "Forward snapshot semi_auto_confirmed must be False, "
                f"got {item['semi_auto_confirmed']!r}"
            )
        eval_valid, eval_err = _scan_parseable_ts_aliases(
            item,
            ("eval_ts_utc", "bar_close_utc", "bar_close_ts_utc", "quote_ts_utc", "ts_utc"),
            explicit_ns_key="eval_ts_ns",
            field_name="eval_ts_utc",
        )
        open_valid, open_err = _scan_parseable_ts_aliases(
            item,
            ("bar_open_ts_utc", "bar_start_utc", "bar_open_utc"),
            explicit_ns_key="bar_open_ts_ns",
            field_name="bar_open_ts_utc",
        )
        # Scan all parseable aliases for sealed holdout FIRST so a malformed/disagreeing
        # sibling alias can never mask HoldoutLeakageError.
        for dt_e, ns_e in eval_valid:
            if _is_sealed_holdout_dt(dt_e):
                raise HoldoutLeakageError(
                    f"Forward snapshot violates sealed holdout "
                    f"({SEALED_HOLDOUT_START}..{SEALED_HOLDOUT_END})"
                )
            if grading_mode == "FIT_PREWALL":
                assert_temporal_wall_allowed(ns_e, mode=grading_mode, label="forward_snapshot")
        for dt_o, ns_o in open_valid:
            if _is_sealed_holdout_dt(dt_o):
                raise HoldoutLeakageError(
                    f"Forward snapshot bar_open violates sealed holdout "
                    f"({SEALED_HOLDOUT_START}..{SEALED_HOLDOUT_END})"
                )
            if grading_mode == "FIT_PREWALL":
                assert_temporal_wall_allowed(ns_o, mode=grading_mode, label="forward_snapshot_open")
        if eval_err is not None:
            raise eval_err
        if not eval_valid:
            raise CausalGuardViolationError("eval_ts_utc is required")
        if len({ns for _, ns in eval_valid}) > 1:
            raise CausalGuardViolationError(
                f"eval_ts_utc supplied timestamp aliases disagree: {[ns for _, ns in eval_valid]}"
            )
        eval_dt, eval_ns = eval_valid[0]
        interval_raw = _first_non_none(
            item,
            ("bar_interval_sec", "interval_sec", "resolution_sec"),
        )
        interval_sec = _parse_optional_int(interval_raw, field_name="bar_interval_sec", min_value=1)
        if open_err is not None:
            raise open_err
        if len({ns for _, ns in open_valid}) > 1:
            raise CausalGuardViolationError(
                "bar_open_ts_utc supplied timestamp aliases disagree: "
                f"{[ns for _, ns in open_valid]}"
            )
        if open_valid:
            open_dt, open_ns = open_valid[0]
        elif interval_sec is not None:
            open_ns = eval_ns - interval_sec * _NS_PER_SEC
            if open_ns <= 0:
                raise CausalGuardViolationError(
                    f"bar_interval_sec out of range for eval_ts_ns: {interval_sec}"
                )
            try:
                open_dt = eval_dt - timedelta(seconds=interval_sec)
            except OverflowError as exc:
                raise CausalGuardViolationError(
                    f"bar_interval_sec out of range for eval_ts_ns: {interval_sec}"
                ) from exc
        else:
            open_dt, open_ns = None, None

        px_raw = (
            item.get("price")
            if item.get("price") is not None
            else (item.get("close") if item.get("close") is not None else item.get("last_price"))
        )
        px_dec = _parse_optional_decimal(px_raw, field_name="price", strictly_positive=True)
        if px_dec is None:
            raise CausalGuardViolationError("Forward snapshot price must be strictly positive")
        op_dec = _parse_optional_decimal(
            item.get("open"), field_name="open", strictly_positive=True
        )
        hi_dec = _parse_optional_decimal(
            item.get("high"), field_name="high", strictly_positive=True
        )
        lo_dec = _parse_optional_decimal(item.get("low"), field_name="low", strictly_positive=True)
        bid_dec = _parse_optional_decimal(item.get("bid"), field_name="bid", strictly_positive=True)
        ask_dec = _parse_optional_decimal(item.get("ask"), field_name="ask", strictly_positive=True)
        raw_src = item.get("source")
        source_val = str(raw_src).strip() if raw_src is not None else default_source
        if not source_val:
            source_val = default_source
    else:
        raise CausalGuardViolationError(
            f"Unsupported forward snapshot record type: {type(item).__name__}"
        )

    if open_ns is not None:
        if open_ns > eval_ns:
            raise CausalGuardViolationError(
                f"bar_open_ts_ns ({open_ns}) cannot exceed eval_ts_ns ({eval_ns})"
            )
        if interval_sec is not None and (eval_ns - open_ns) != interval_sec * _NS_PER_SEC:
            raise CausalGuardViolationError(
                f"bar_open_ts_ns ({open_ns}) and eval_ts_ns ({eval_ns}) disagree with "
                f"bar_interval_sec={interval_sec}"
            )

    if _is_sealed_holdout_dt(eval_dt):
        raise HoldoutLeakageError(
            f"Sealed holdout timestamp refused in forward snapshot ({raw_sym} "
            f"{_format_utc_ns(eval_ns)}; blocked {SEALED_HOLDOUT_START}..{SEALED_HOLDOUT_END})"
        )
    if open_dt is not None and _is_sealed_holdout_dt(open_dt):
        open_label = _format_utc_ns(open_ns) if open_ns is not None else _format_utc(open_dt)
        raise HoldoutLeakageError(
            f"Sealed holdout bar_open timestamp refused in forward snapshot ({raw_sym} "
            f"{open_label}; blocked {SEALED_HOLDOUT_START}..{SEALED_HOLDOUT_END})"
        )

    if grading_mode == "FIT_PREWALL":
        assert_temporal_wall_allowed(
            eval_ns, mode=grading_mode, label=f"append_forward_snapshot:{raw_sym}"
        )
        if open_ns is not None:
            assert_temporal_wall_allowed(
                open_ns, mode=grading_mode, label=f"append_forward_snapshot_open:{raw_sym}"
            )

    validated = ForwardPriceSnapshot(
        symbol=raw_sym,
        eval_ts_utc=eval_dt,
        price=px_dec,
        open=op_dec,
        high=hi_dec,
        low=lo_dec,
        bar_open_ts_utc=open_dt,
        bar_interval_sec=interval_sec,
        source=source_val,
        bid=bid_dec,
        ask=ask_dec,
        eval_ts_ns=eval_ns,
        bar_open_ts_ns=open_ns,
    )
    if (
        open_ns is not None
        and open_ns == eval_ns
        and validated.has_ohlc
        and validated.effective_high != validated.effective_low
    ):
        raise CausalGuardViolationError(
            "zero-duration OHLC bar (bar_open_ts_ns == eval_ts_ns) cannot carry a price range"
        )

    payload: dict[str, Any] = {
        "schema_version": FORWARD_SNAPSHOT_RECORD_SCHEMA,
        "symbol": validated.symbol,
        "eval_ts_utc": _format_utc_ns(eval_ns),
        "eval_ts_ns": eval_ns,
        "price": _canonical_decimal_str(validated.price),
        "source": validated.source,
        "paper_only": PAPER_ONLY,
        "order_eligible": ORDER_ELIGIBLE,
        "live_execution_enabled": LIVE_EXECUTION_ENABLED,
    }
    if validated.open is not None:
        payload["open"] = _canonical_decimal_str(validated.open)
    if validated.high is not None:
        payload["high"] = _canonical_decimal_str(validated.high)
    if validated.low is not None:
        payload["low"] = _canonical_decimal_str(validated.low)
    if validated.bid is not None:
        payload["bid"] = _canonical_decimal_str(validated.bid)
    if validated.ask is not None:
        payload["ask"] = _canonical_decimal_str(validated.ask)
    if open_ns is not None:
        payload["bar_open_ts_utc"] = _format_utc_ns(open_ns)
        payload["bar_open_ts_ns"] = open_ns
    if validated.bar_interval_sec is not None:
        payload["bar_interval_sec"] = validated.bar_interval_sec
    payload["record_sha256"] = hashlib.sha256(_canonical_json_bytes(payload)).hexdigest()
    return payload


def _snapshot_dedup_key(row: Mapping[str, Any]) -> str:
    rec_sha = row.get("record_sha256")
    if isinstance(rec_sha, str) and len(rec_sha) == 64:
        return rec_sha
    unsigned = {k: v for k, v in row.items() if k != "record_sha256"}
    return hashlib.sha256(_canonical_json_bytes(unsigned)).hexdigest()


def append_forward_snapshot_records(
    *,
    records: Sequence[ForwardPriceSnapshot | Mapping[str, Any]],
    out_path: Path,
    default_source: str = "alpaca_sip",
    grading_mode: GradingMode = DEFAULT_GRADING_MODE,
    deduplicate: bool = True,
    risk_kernel_path: Path | None = None,
) -> dict[str, Any]:
    """Validate and atomically append integer-ns SIP forward snapshots to JSONL.

    Enforces dual UTC + ``America/New_York`` sealed-holdout firewall
    (``2026-10-02..2026-10-15``), strict positive finite Decimal pricing and
    ``bid <= ask`` invariants, exact integer-ns timestamps, symlink/``O_NOFOLLOW``
    regular-file hygiene, immutable ``risk.py`` verification, and atomic temp+fsync
    ``os.replace`` persistence with ``paper_only=True`` and ``order_eligible=False``.
    """
    validated_mode = _validate_grading_mode(grading_mode)
    if type(deduplicate) is not bool:
        raise CausalGuardViolationError(f"deduplicate must be a bool, got {deduplicate!r}")
    clean_source = str(default_source).strip()
    if not clean_source:
        raise CausalGuardViolationError("default_source must be non-empty")

    risk_sha = verify_risk_kernel_sha256(risk_kernel_path)
    expanded = Path(out_path).expanduser()
    _assert_no_symlink_path(expanded, field_name="out_path")
    target_parent = expanded.parent.resolve()
    target = target_parent / expanded.name

    normalized_new = [
        _normalize_forward_snapshot_payload(
            rec,
            default_source=clean_source,
            grading_mode=validated_mode,
        )
        for rec in records
    ]

    existing_lines: list[str] = []
    seen_keys: set[str] = set()
    if target.exists() or target.is_symlink():
        raw_existing = _read_regular_file_bytes_nofollow(target, field_name="out_path")
        for idx, raw_line in enumerate(_split_jsonl_lines(raw_existing.decode("utf-8")), start=1):
            stripped = raw_line.strip(" \t")
            if not stripped:
                continue
            try:
                parsed_existing = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise CausalGuardViolationError(
                    f"Existing JSONL line {idx} in {target} is malformed JSON"
                ) from exc
            if not isinstance(parsed_existing, Mapping):
                raise CausalGuardViolationError(
                    f"Existing JSONL line {idx} in {target} must be a JSON object"
                )
            existing_eval_aliases, existing_eval_err = _scan_parseable_ts_aliases(
                parsed_existing,
                ("eval_ts_utc", "bar_close_utc", "bar_close_ts_utc", "quote_ts_utc", "ts_utc"),
                explicit_ns_key="eval_ts_ns",
                field_name=f"existing[{idx}].eval_ts_utc",
            )
            existing_open_aliases, existing_open_err = _scan_parseable_ts_aliases(
                parsed_existing,
                ("bar_open_ts_utc", "bar_start_utc", "bar_open_utc"),
                explicit_ns_key="bar_open_ts_ns",
                field_name=f"existing[{idx}].bar_open_ts_utc",
            )
            for dt_e, ns_e in existing_eval_aliases:
                if _is_sealed_holdout_dt(dt_e):
                    raise HoldoutLeakageError(
                        f"Existing JSONL line {idx} in {target} violates sealed holdout "
                        f"({SEALED_HOLDOUT_START}..{SEALED_HOLDOUT_END})"
                    )
                if validated_mode == "FIT_PREWALL":
                    assert_temporal_wall_allowed(
                        ns_e,
                        mode=validated_mode,
                        label=f"existing_forward_snapshot[{idx}]",
                    )
            for dt_o, ns_o in existing_open_aliases:
                if _is_sealed_holdout_dt(dt_o):
                    raise HoldoutLeakageError(
                        f"Existing JSONL line {idx} bar_open in {target} violates sealed holdout "
                        f"({SEALED_HOLDOUT_START}..{SEALED_HOLDOUT_END})"
                    )
                if validated_mode == "FIT_PREWALL":
                    assert_temporal_wall_allowed(
                        ns_o,
                        mode=validated_mode,
                        label=f"existing_forward_snapshot_open[{idx}]",
                    )
            if existing_eval_err is not None:
                raise existing_eval_err
            if not existing_eval_aliases:
                raise CausalGuardViolationError(
                    f"Existing JSONL line {idx} in {target} missing eval_ts_utc"
                )
            if len({ns_e for _, ns_e in existing_eval_aliases}) > 1:
                raise CausalGuardViolationError(
                    f"Existing JSONL line {idx} in {target} has conflicting eval_ts aliases"
                )
            if existing_open_err is not None:
                raise existing_open_err
            if len({ns_o for _, ns_o in existing_open_aliases}) > 1:
                raise CausalGuardViolationError(
                    f"Existing JSONL line {idx} in {target} has conflicting bar_open aliases"
                )
            existing_lines.append(stripped)
            seen_keys.add(_snapshot_dedup_key(parsed_existing))

    appended_lines: list[str] = []
    skipped_duplicate_count = 0
    for rec in normalized_new:
        key = _snapshot_dedup_key(rec)
        if deduplicate and key in seen_keys:
            skipped_duplicate_count += 1
            continue
        seen_keys.add(key)
        appended_lines.append(_canonical_json_bytes(rec).decode("utf-8"))

    all_lines = [*existing_lines, *appended_lines]
    rendered_bytes = ("\n".join(all_lines) + "\n").encode("utf-8") if all_lines else b""

    target_parent.mkdir(parents=True, exist_ok=True)
    _assert_no_symlink_path(target, field_name="out_path")
    fd, tmp_name = tempfile.mkstemp(
        dir=str(target_parent),
        prefix=f".{target.name}.",
        suffix=".tmp",
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(rendered_bytes)
            handle.flush()
            os.fsync(handle.fileno())
        _assert_no_symlink_path(target, field_name="out_path")
        os.replace(tmp_path, target)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise

    file_sha = hashlib.sha256(rendered_bytes).hexdigest()
    return {
        "schema_version": FORWARD_SNAPSHOT_RECORD_SCHEMA,
        "out_path": str(target),
        "file_sha256": file_sha,
        "written_count": len(appended_lines),
        "skipped_duplicate_count": skipped_duplicate_count,
        "existing_count": len(existing_lines),
        "total_records_after": len(all_lines),
        "holdout_rows_opened": HOLDOUT_ROWS_OPENED,
        "paper_only": PAPER_ONLY,
        "order_eligible": ORDER_ELIGIBLE,
        "live_execution_enabled": LIVE_EXECUTION_ENABLED,
        "semi_auto_confirmed": SEMI_AUTO_CONFIRMED,
        "mac_broker_ports": MAC_BROKER_PORTS,
        "risk_kernel_sha256": risk_sha,
        "risk_kernel_immutable_verified": True,
    }


def _load_raw_snapshot_inputs(path: Path) -> list[Mapping[str, Any]]:
    _assert_no_symlink_path(path, field_name="snapshot_input")
    resolved = path.expanduser().resolve()
    raw_bytes, _ = _read_bytes_and_sha256(resolved)
    suffix = resolved.suffix.lower()
    if suffix == ".parquet":
        parquet_rows: list[Mapping[str, Any]] = list(
            _polars_frame_to_dicts_preserving_ns(pl.read_parquet(io.BytesIO(raw_bytes)))
        )
        return parquet_rows
    if suffix == ".jsonl":
        items: list[Mapping[str, Any]] = []
        for idx, line in enumerate(_split_jsonl_lines(raw_bytes.decode("utf-8")), start=1):
            stripped = line.strip(" \t")
            if not stripped:
                continue
            parsed = json.loads(stripped)
            if not isinstance(parsed, Mapping):
                raise CausalGuardViolationError(
                    f"snapshot_input JSONL line {idx} must be a JSON object"
                )
            items.append(parsed)
        return items
    parsed_json = json.loads(raw_bytes.decode("utf-8"))
    if isinstance(parsed_json, list):
        if any(not isinstance(item, Mapping) for item in parsed_json):
            raise CausalGuardViolationError("snapshot_input JSON array entries must be objects")
        return list(parsed_json)
    if isinstance(parsed_json, Mapping):
        for key in ("snapshots", "bars", "records"):
            container = parsed_json.get(key)
            if isinstance(container, list):
                if any(not isinstance(item, Mapping) for item in container):
                    raise CausalGuardViolationError(
                        f"snapshot_input[{key!r}] entries must be objects"
                    )
                return list(container)
    raise CausalGuardViolationError(
        "snapshot_input must contain a JSON list, object container, or JSONL"
    )


def _resolve_manifest_file(manifest_dir: Path, filename: str) -> Path | None:
    candidates = (
        manifest_dir / "tv_sota_pack" / filename,
        manifest_dir / filename,
    )
    for path in candidates:
        if path.is_file():
            return path
    return None


def _load_json_dict_with_sha256(path: Path) -> tuple[dict[str, Any], str]:
    raw_bytes, file_sha = _read_bytes_and_sha256(path)
    parsed = json.loads(raw_bytes.decode("utf-8"))
    if not isinstance(parsed, dict):
        raise ValueError(f"Expected JSON object in {path}")
    return parsed, file_sha


def _parse_movers_manifest(
    path: Path | None,
    *,
    grading_mode: GradingMode = DEFAULT_GRADING_MODE,
    strict_holdout_raise: bool = True,
) -> tuple[dict[str, _MoverContext], list[ForwardPriceSnapshot], dict[str, Any]]:
    if path is None:
        return {}, [], {"present": False}

    payload, file_sha = _load_json_dict_with_sha256(path)
    manifest_ts_raw = payload.get("generated_at_utc")
    manifest_ts: datetime | None = None
    manifest_ts_ns: int | None = None
    if manifest_ts_raw is not None and manifest_ts_raw != "":
        manifest_ts, manifest_ts_ns = _parse_utc_dt_and_ns(
            manifest_ts_raw, field_name="movers.generated_at_utc"
        )

    obs_by_sym: dict[str, list[_MoverContextObservation]] = defaultdict(list)
    snapshots_by_sym: dict[str, list[ForwardPriceSnapshot]] = defaultdict(list)
    unstamped_price_rows_rejected = 0
    malformed_rows_quarantined = 0
    raw_rows_seen = 0
    movers_holdout_contaminated = False
    schema_drift_sections: list[str] = []
    mover_ts_keys = ("bar_close_utc", "quote_ts_utc", "price_ts_utc", "eval_ts_utc")

    for section in _MOVER_SECTIONS:
        if section not in payload or payload[section] is None:
            continue
        rows = payload.get(section)
        if not isinstance(rows, list):
            schema_drift_sections.append(section)
            continue
        for item in rows:
            raw_rows_seen += 1
            if not isinstance(item, Mapping):
                malformed_rows_quarantined += 1
                continue
            raw_sym = item.get("symbol") or item.get("tv_symbol")
            sym_label = (
                raw_sym.strip().upper()
                if isinstance(raw_sym, str) and raw_sym.strip()
                else "UNKNOWN"
            )
            # Scan ALL parseable timestamp aliases for sealed-holdout contamination FIRST —
            # before symbol/price/malformed/disagreeing quarantine can swallow HoldoutLeakageError!
            parsed_aliases, alias_err = _scan_parseable_ts_aliases(
                item,
                mover_ts_keys,
                explicit_ns_key="eval_ts_ns",
                field_name="movers",
                allow_epoch_ms=True,
            )
            if _enforce_aliases_holdout_guard(
                parsed_aliases,
                grading_mode=grading_mode,
                strict_holdout_raise=strict_holdout_raise,
                label=f"mover:{sym_label}",
            ):
                movers_holdout_contaminated = True
                malformed_rows_quarantined += 1
                continue
            if not isinstance(raw_sym, str) or not raw_sym.strip():
                malformed_rows_quarantined += 1
                continue
            try:
                sym, _ = _normalize_symbol(raw_sym)
            except ValueError:
                malformed_rows_quarantined += 1
                continue

            raw_px = (
                item.get("last_price") if item.get("last_price") is not None else item.get("price")
            )
            try:
                px = _parse_optional_decimal(
                    raw_px, field_name="last_price", strictly_positive=True
                )
                dollar_vol_val = _parse_optional_decimal(
                    item.get("dollar_vol"), field_name="dollar_vol"
                )
                daily_chg_val = _parse_optional_decimal(
                    item.get("daily_change_pct"), field_name="daily_change_pct"
                )
                intraday_val = _parse_optional_decimal(
                    item.get("intraday_from_open_pct"), field_name="intraday_from_open_pct"
                )
                rvol_val = _parse_optional_decimal(item.get("rvol"), field_name="rvol")
                natr_val = _parse_optional_decimal(item.get("natr_pct"), field_name="natr_pct")
                flagship_val = _parse_strict_optional_bool(
                    item.get("is_flagship_liquid"), field_name="is_flagship_liquid"
                )
                early_ign_val = _parse_strict_optional_bool(
                    item.get("early_ignition_detected"), field_name="early_ignition_detected"
                )
                early_rocket_val = _parse_strict_optional_bool(
                    item.get("early_momentum_rocket"), field_name="early_momentum_rocket"
                )
            except ValueError:
                malformed_rows_quarantined += 1
                continue

            eval_ts: datetime | None = None
            eval_ts_ns: int | None = None
            eval_ns_raw = item.get("eval_ts_ns")
            has_any_mover_ts = eval_ns_raw is not None or any(
                item.get(k) is not None for k in mover_ts_keys
            )
            if has_any_mover_ts:
                if alias_err is not None or len({ns_k for _, ns_k in parsed_aliases}) > 1:
                    malformed_rows_quarantined += 1
                    continue
                if parsed_aliases:
                    eval_ts, eval_ts_ns = parsed_aliases[0]

            obs_by_sym[sym].append(
                _MoverContextObservation(
                    section=section,
                    obs_ts_utc=eval_ts,
                    last_price=px,
                    stage=str(item["stage"]) if item.get("stage") else None,
                    price_tier=str(item["price_tier"]) if item.get("price_tier") else None,
                    liquidity_tier=(
                        str(item["liquidity_tier"]) if item.get("liquidity_tier") else None
                    ),
                    is_flagship_liquid=flagship_val,
                    dollar_vol=dollar_vol_val,
                    daily_change_pct=daily_chg_val,
                    intraday_from_open_pct=intraday_val,
                    early_ignition_detected=early_ign_val,
                    early_momentum_rocket=early_rocket_val,
                    rvol=rvol_val,
                    natr_pct=natr_val,
                    obs_ts_ns=eval_ts_ns,
                )
            )

            if px is not None:
                if eval_ts is None or eval_ts_ns is None:
                    unstamped_price_rows_rejected += 1
                else:
                    snapshots_by_sym[sym].append(
                        ForwardPriceSnapshot(
                            symbol=sym,
                            eval_ts_utc=eval_ts,
                            eval_ts_ns=eval_ts_ns,
                            price=px,
                            source=f"live_whole_market_movers:{section}",
                        )
                    )

    contexts = {
        sym: _MoverContext(symbol=sym, observations=tuple(obs_list))
        for sym, obs_list in obs_by_sym.items()
    }
    snapshots: list[ForwardPriceSnapshot] = []
    for sym in sorted(snapshots_by_sym):
        snapshots.extend(_canonicalize_symbol_snapshots(snapshots_by_sym[sym]))

    meta: dict[str, Any] = {
        "present": True,
        "path": str(path),
        "sha256": file_sha,
        "generated_at_utc": (
            _format_utc_exact(manifest_ts, manifest_ts_ns)
            if manifest_ts is not None and manifest_ts_ns is not None
            else None
        ),
        "raw_rows_seen": raw_rows_seen,
        "symbols_indexed": len(contexts),
        "forward_snapshots_extracted": len(snapshots),
        "unstamped_price_rows_rejected": unstamped_price_rows_rejected,
        "malformed_rows_quarantined": malformed_rows_quarantined,
    }
    if schema_drift_sections:
        meta["schema_drift_sections"] = schema_drift_sections
    if movers_holdout_contaminated:
        meta["holdout_contaminated"] = True
    return contexts, snapshots, meta


def _resolve_causal_mover_context(
    mover_ctx: _MoverContext | None,
    alert_ts_utc: datetime,
    *,
    alert_ts_ns: int | None = None,
    max_context_age_sec: int = DEFAULT_MAX_MOVER_CONTEXT_AGE_SEC,
) -> tuple[dict[str, Any], str]:
    """Attach mover context fields ONLY when ``alert_ts - max_age <= obs_ts <= alert_ts``."""
    empty: dict[str, Any] = {
        "last_price": None,
        "stage": None,
        "price_tier": None,
        "liquidity_tier": None,
        "is_flagship_liquid": None,
        "dollar_vol": None,
        "daily_change_pct": None,
        "intraday_from_open_pct": None,
        "early_ignition_detected": None,
        "early_momentum_rocket": None,
        "rvol": None,
        "natr_pct": None,
    }
    if mover_ctx is None or not mover_ctx.observations:
        return empty, "NONE"

    effective_alert_ns = (
        alert_ts_ns
        if alert_ts_ns is not None
        else _dt_to_epoch_ns(alert_ts_utc, field_name="alert_ts_utc")
    )
    max_age_ns = max_context_age_sec * _NS_PER_SEC
    causal_obs: list[tuple[int, _MoverContextObservation]] = []
    has_post_alert = False
    has_unstamped = False
    has_stale = False
    for obs in mover_ctx.observations:
        obs_ns = (
            obs.obs_ts_ns
            if obs.obs_ts_ns is not None
            else (
                _dt_to_epoch_ns(obs.obs_ts_utc, field_name="mover.obs_ts_utc")
                if obs.obs_ts_utc is not None
                else None
            )
        )
        if obs_ns is None:
            has_unstamped = True
        elif obs_ns > effective_alert_ns:
            has_post_alert = True
        elif effective_alert_ns - obs_ns > max_age_ns:
            has_stale = True
        else:
            causal_obs.append((obs_ns, obs))

    if not causal_obs:
        if has_post_alert:
            return empty, "OMITTED_POST_ALERT_LOOKAHEAD"
        if has_stale:
            return empty, "OMITTED_STALE_CONTEXT"
        return empty, "OMITTED_UNSTAMPED_CONTEXT"

    # Prefer the most recent point-in-time observation (<= alert_ts_ns),
    # breaking ties by canonical mover section priority.
    causal_obs.sort(
        key=lambda pair: (
            -pair[0],
            _MOVER_SECTION_PRIORITY.get(pair[1].section, 50),
        )
    )
    ordered_obs = [obs for _, obs in causal_obs]

    resolved = dict(empty)
    for field in (
        "last_price",
        "stage",
        "price_tier",
        "liquidity_tier",
        "dollar_vol",
        "daily_change_pct",
        "intraday_from_open_pct",
        "early_ignition_detected",
        "rvol",
        "natr_pct",
    ):
        for obs in ordered_obs:
            val = getattr(obs, field)
            if val is not None:
                resolved[field] = val
                break

    for bool_field in ("is_flagship_liquid", "early_momentum_rocket"):
        for obs in ordered_obs:
            bval = getattr(obs, bool_field)
            if bval is not None:
                resolved[bool_field] = bool(bval)
                break

    status = (
        "ATTACHED_CAUSAL_WITH_LATER_OMITTED"
        if (has_post_alert or has_unstamped or has_stale)
        else "ATTACHED_CAUSAL"
    )
    return resolved, status


def _validate_ingested_side_and_prices(
    *,
    raw_side: Any,
    raw_entry: Any,
    raw_stop: Any,
) -> tuple[AlertSide | None, Decimal | None, Decimal | None, Decimal | None, str | None]:
    """Fail-closed validation for ingested alert side, entry price, and stop price."""
    side: AlertSide | None = None
    invalid_reason: str | None = None

    if raw_side is None or (isinstance(raw_side, str) and not raw_side.strip()):
        invalid_reason = "MISSING_ALERT_SIDE"
    elif isinstance(raw_side, str):
        try:
            side = _normalize_side(raw_side)
        except ValueError:
            invalid_reason = "INVALID_ALERT_SIDE"
    else:
        invalid_reason = "INVALID_ALERT_SIDE"

    entry: Decimal | None = None
    if raw_entry is not None and raw_entry != "":
        try:
            entry = _parse_optional_decimal(
                raw_entry, field_name="entry_price", strictly_positive=True
            )
        except ValueError:
            if invalid_reason is None:
                invalid_reason = "INVALID_ENTRY_PRICE_VALUE"

    stop: Decimal | None = None
    rejected_stop: Decimal | None = None
    if raw_stop is not None and raw_stop != "":
        try:
            parsed_stop = _parse_optional_decimal(
                raw_stop, field_name="stop_price", strictly_positive=True
            )
        except ValueError:
            try:
                rejected_stop = _parse_optional_decimal(raw_stop, field_name="stop_price")
            except ValueError:
                rejected_stop = None
            if invalid_reason is None:
                invalid_reason = "INVALID_STOP_PRICE_VALUE"
        else:
            if parsed_stop is not None:
                if side is not None and entry is not None:
                    if (
                        side == "LONG"
                        and (
                            parsed_stop >= entry
                            or (entry - parsed_stop) / entry < _MIN_RELATIVE_RISK
                        )
                    ) or (
                        side == "SHORT"
                        and (
                            parsed_stop <= entry
                            or (parsed_stop - entry) / entry < _MIN_RELATIVE_RISK
                        )
                    ):
                        rejected_stop = parsed_stop
                        if invalid_reason is None:
                            invalid_reason = "INVALID_STOP_PRICE_GEOMETRY"
                    else:
                        stop = parsed_stop
                else:
                    # Preserve stop visibility when side or entry is missing.
                    stop = parsed_stop

    return side, entry, stop, rejected_stop, invalid_reason


def _safe_optional_decimal(
    value: Any,
    *,
    field_name: str,
    malformed_counter: list[int] | None = None,
) -> Decimal | None:
    try:
        return _parse_optional_decimal(value, field_name=field_name)
    except ValueError:
        if malformed_counter is not None:
            malformed_counter[0] += 1
        return None


def _safe_optional_int(
    value: Any,
    *,
    field_name: str,
    min_value: int = 0,
    malformed_counter: list[int] | None = None,
) -> int | None:
    try:
        return _parse_optional_int(value, field_name=field_name, min_value=min_value)
    except ValueError:
        if malformed_counter is not None:
            malformed_counter[0] += 1
        return None


def _safe_optional_bool(
    value: Any,
    *,
    field_name: str,
    malformed_counter: list[int] | None = None,
) -> bool | None:
    try:
        return _parse_strict_optional_bool(value, field_name=field_name)
    except ValueError:
        if malformed_counter is not None:
            malformed_counter[0] += 1
        return None


def _coerce_track_name(
    raw: Any,
    *,
    malformed_counter: list[int] | None = None,
) -> TrackName | None:
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        return None
    if isinstance(raw, str):
        cleaned = raw.strip()
        if cleaned == TRACK_1_TECHNICAL_SECTOR_MID_LARGE:
            return TRACK_1_TECHNICAL_SECTOR_MID_LARGE
        if cleaned == TRACK_2_SMALL_CAP_EARLY_EXTREME:
            return TRACK_2_SMALL_CAP_EARLY_EXTREME
    if malformed_counter is not None:
        malformed_counter[0] += 1
    return None


def _build_alert_with_context(
    *,
    alert_id: str,
    raw_symbol: str,
    raw_side: Any,
    alert_ts_utc: datetime,
    alert_ts_ns: int | None = None,
    signal_ts_utc: datetime | None = None,
    signal_ts_ns: int | None = None,
    raw_entry_price: Any,
    raw_stop_price: Any,
    source: str,
    mover_ctx: _MoverContext | None,
    session: str | None = None,
    alert_type: str | None = None,
    setup_archetype: str | None = None,
    opportunity_track: str | None = None,
    explicit_track: str | None = None,
    stage: str | None = None,
    early_ignition_detected: bool | None = None,
    peak_confirmed: bool | None = None,
    early_momentum_rocket: bool | None = None,
    daily_change_pct: Decimal | None = None,
    intraday_from_open_pct: Decimal | None = None,
    liquidity_tier: str | None = None,
    price_tier: str | None = None,
    is_flagship_liquid: bool | None = None,
    dollar_vol: Decimal | None = None,
    list_memberships: tuple[str, ...] = (),
    rvol: Decimal | None = None,
    natr_pct: Decimal | None = None,
    confirm_delay_sec: int | None = None,
    malformed_counter: list[int] | None = None,
) -> AlertEventRecord:
    side, entry, stop, rejected_stop, invalid_reason = _validate_ingested_side_and_prices(
        raw_side=raw_side,
        raw_entry=raw_entry_price,
        raw_stop=raw_stop_price,
    )
    causal_ctx, ctx_status = _resolve_causal_mover_context(
        mover_ctx, alert_ts_utc, alert_ts_ns=alert_ts_ns
    )

    validated_explicit_track = _coerce_track_name(
        explicit_track, malformed_counter=malformed_counter
    )

    mover_filled_fields: set[str] = set()

    def _pick(field_name: str, native_val: Any, ctx_key: str) -> Any:
        if native_val is not None:
            return native_val
        ctx_val = causal_ctx[ctx_key]
        if ctx_val is not None:
            mover_filled_fields.add(field_name)
        return ctx_val

    resolved_stage = _pick("stage", stage, "stage")
    resolved_early_ign = _pick(
        "early_ignition_detected", early_ignition_detected, "early_ignition_detected"
    )
    resolved_rocket = _pick("early_momentum_rocket", early_momentum_rocket, "early_momentum_rocket")
    resolved_daily_chg = _pick("daily_change_pct", daily_change_pct, "daily_change_pct")
    resolved_intraday = _pick(
        "intraday_from_open_pct", intraday_from_open_pct, "intraday_from_open_pct"
    )
    resolved_liq_tier = _pick("liquidity_tier", liquidity_tier, "liquidity_tier")
    resolved_price_tier = _pick("price_tier", price_tier, "price_tier")
    resolved_flagship = _pick("is_flagship_liquid", is_flagship_liquid, "is_flagship_liquid")
    resolved_dvol = _pick("dollar_vol", dollar_vol, "dollar_vol")
    resolved_rvol = _pick("rvol", rvol, "rvol")
    resolved_natr = _pick("natr_pct", natr_pct, "natr_pct")
    resolved_ref_px = causal_ctx["last_price"]
    if resolved_ref_px is not None:
        mover_filled_fields.add("causal_ref_price")

    return AlertEventRecord(
        alert_id=alert_id,
        symbol=raw_symbol,
        side=side,
        alert_ts_utc=alert_ts_utc,
        entry_price=entry,
        stop_price=stop,
        source=source,
        session=session,
        alert_type=alert_type,
        setup_archetype=setup_archetype,
        opportunity_track=opportunity_track,
        explicit_track=validated_explicit_track,
        stage=resolved_stage,
        early_ignition_detected=resolved_early_ign,
        early_momentum_rocket=resolved_rocket,
        peak_confirmed=peak_confirmed,
        daily_change_pct=resolved_daily_chg,
        intraday_from_open_pct=resolved_intraday,
        liquidity_tier=resolved_liq_tier,
        price_tier=resolved_price_tier,
        is_flagship_liquid=resolved_flagship,
        dollar_vol=resolved_dvol,
        rvol=resolved_rvol,
        natr_pct=resolved_natr,
        list_memberships=list_memberships,
        confirm_delay_sec=confirm_delay_sec,
        causal_ref_price=resolved_ref_px,
        mover_context_status=ctx_status,
        mover_context_fields=frozenset(mover_filled_fields),
        rejected_stop_price=rejected_stop,
        ingestion_invalid_reason=invalid_reason,
        alert_ts_ns=alert_ts_ns,
        signal_ts_utc=signal_ts_utc,
        signal_ts_ns=signal_ts_ns,
    )


def _parse_consistent_alert_timestamp(
    mappings: Sequence[Mapping[str, Any]],
    *,
    signal_ts_keys: Sequence[str],
    signal_ns_keys: Sequence[str],
    staging_ts_keys: Sequence[str] = (),
    staging_ns_keys: Sequence[str] = (),
    field_name: str,
    grading_mode: GradingMode | None = None,
    strict_holdout_raise: bool = False,
    holdout_flag: list[bool] | None = None,
) -> tuple[datetime, int, datetime | None, int | None] | None:
    """Parse ALL explicitly supplied alert timestamp fields cleanly in two semantic groups.

    - **Group A (signal/bar/fire time):** `alert_ts_ns`, `alert_ts_utc`, `ts_utc_ms`,
      `fired_at`, `fired_at_ns`. All supplied fields within Group A MUST agree to the exact ns.
    - **Group B (staging time):** `staged_at_ns`, `staged_at_utc`. All supplied fields within
      Group B MUST agree to the exact ns.
    - **Cross-group causality & holdout:** Always scans ALL parseable signal & staging timestamps
      for sealed-holdout contamination FIRST so malformed or backdated siblings can never mask
      `HoldoutLeakageError`. Returns `(effective_dt, effective_ns, signal_dt, signal_ns)` so
      delayed staging crossing Oct 15 23:59:59 ET -> Oct 16 00:00:00 ET preserves and enforces
      the signal's holdout timestamp too. Floats are strictly rejected fail-closed; integer epoch
      seconds/ms/ns are accepted on non-`ts_utc_ms` keys.
    """

    def _scan_group(
        ts_keys: Sequence[str], ns_keys: Sequence[str], group_label: str
    ) -> tuple[list[tuple[datetime, int]], CausalGuardViolationError | None]:
        valid: list[tuple[datetime, int]] = []
        first_err: CausalGuardViolationError | None = None

        for m in mappings:
            for key in ns_keys:
                if key not in m or m[key] is None:
                    continue
                try:
                    valid.append(
                        _parse_exact_utc_dt_and_ns(
                            None, field_name=f"{field_name}.{key}", explicit_ns=m[key]
                        )
                    )
                except CausalGuardViolationError as exc:
                    if first_err is None:
                        first_err = exc
            for key in ts_keys:
                if key not in m or m[key] is None:
                    continue
                raw_v = m[key]
                if raw_v == "":
                    continue
                try:
                    if isinstance(raw_v, (bool, float)):
                        raise CausalGuardViolationError(
                            f"{field_name}.{key} cannot be {type(raw_v).__name__}: {raw_v!r}"
                        )
                    if key == "ts_utc_ms":
                        if not isinstance(raw_v, int):
                            raise CausalGuardViolationError(
                                f"{field_name}.ts_utc_ms must be integer epoch milliseconds, "
                                f"got {raw_v!r}"
                            )
                        ms_ns = raw_v * 1_000_000
                        if ms_ns < _MIN_EPOCH_NS or ms_ns > _MAX_EPOCH_NS:
                            raise CausalGuardViolationError(
                                f"{field_name}.ts_utc_ms out of bounds: {raw_v!r}"
                            )
                        sec, sub_ns = divmod(ms_ns, _NS_PER_SEC)
                        dt_v = _EPOCH_UTC + timedelta(seconds=sec, microseconds=sub_ns // 1_000)
                        valid.append((dt_v, ms_ns))
                    else:
                        valid.append(
                            _parse_exact_utc_dt_and_ns(
                                raw_v,
                                field_name=f"{field_name}.{key}",
                                allow_epoch_ms=True,
                                allow_epoch_sec=True,
                            )
                        )
                except CausalGuardViolationError as exc:
                    if first_err is None:
                        first_err = exc
        if first_err is None and len({ns_v for _, ns_v in valid}) > 1:
            first_err = CausalGuardViolationError(
                f"{field_name}.{group_label} supplied timestamps disagree: "
                f"{[ns_v for _, ns_v in valid]}"
            )
        return valid, first_err

    sig_valid, sig_err = _scan_group(signal_ts_keys, signal_ns_keys, "signal")
    stg_valid, stg_err = _scan_group(staging_ts_keys, staging_ns_keys, "staging")

    # Enforce sealed-holdout firewall across ALL parseable signal & staging timestamps FIRST!
    all_valid = [*sig_valid, *stg_valid]
    if (
        _enforce_aliases_holdout_guard(
            all_valid,
            grading_mode=grading_mode,
            strict_holdout_raise=strict_holdout_raise,
            label=field_name,
        )
        and holdout_flag is not None
    ):
        holdout_flag[0] = True

    if sig_err is not None:
        raise sig_err
    if stg_err is not None:
        raise stg_err

    sig = sig_valid[0] if sig_valid else None
    stg = stg_valid[0] if stg_valid else None
    if sig is None and stg is None:
        return None
    if sig is not None and stg is not None:
        if stg[1] < sig[1]:
            raise CausalGuardViolationError(
                f"{field_name} staging timestamp ({stg[1]} ns) precedes alert signal timestamp "
                f"({sig[1]} ns)"
            )
        return stg[0], stg[1], sig[0], sig[1]
    if stg is not None:
        return stg[0], stg[1], None, None
    if sig is None:
        return None
    return sig[0], sig[1], sig[0], sig[1]


def _ingest_staged_presets_json(
    path: Path | None,
    mover_contexts: Mapping[str, _MoverContext],
    *,
    grading_mode: GradingMode | None = None,
    strict_holdout_raise: bool = False,
) -> tuple[list[AlertEventRecord], dict[str, Any]]:
    if path is None:
        return [], {
            "present": False,
            "raw_rows_seen": 0,
            "alerts_loaded": 0,
            "skipped_malformed_rows": 0,
            "malformed_metadata_fields_count": 0,
        }
    payload, file_sha = _load_json_dict_with_sha256(path)
    raw_presets = payload.get("presets")
    schema_drift: str | None = None
    if isinstance(raw_presets, list):
        presets = raw_presets
    else:
        presets = []
        schema_drift = "PRESETS_NOT_LIST"

    out: list[AlertEventRecord] = []
    skipped_reasons: dict[str, int] = defaultdict(int)
    malformed_meta = [0]
    holdout_flag = [False]
    for idx, item in enumerate(presets):
        if not isinstance(item, Mapping):
            skipped_reasons["non_mapping_row"] += 1
            continue
        try:
            parsed_alert_ts = _parse_consistent_alert_timestamp(
                (item,),
                signal_ts_keys=("ts_utc_ms", "alert_ts_utc"),
                signal_ns_keys=("alert_ts_ns",),
                staging_ts_keys=("staged_at_utc",),
                staging_ns_keys=("staged_at_ns",),
                field_name="staged_preset",
                grading_mode=grading_mode,
                strict_holdout_raise=strict_holdout_raise,
                holdout_flag=holdout_flag,
            )
        except HoldoutLeakageError:
            raise
        except CausalGuardViolationError:
            raw_sym_check = item.get("symbol")
            if not isinstance(raw_sym_check, str) or not raw_sym_check.strip():
                skipped_reasons["missing_symbol"] += 1
            else:
                skipped_reasons["invalid_timestamp"] += 1
            continue
        raw_sym = item.get("symbol")
        if not isinstance(raw_sym, str) or not raw_sym.strip():
            skipped_reasons["missing_symbol"] += 1
            continue
        try:
            sym, _ = _normalize_symbol(raw_sym)
        except ValueError:
            skipped_reasons["invalid_symbol"] += 1
            continue
        if parsed_alert_ts is None:
            skipped_reasons["missing_timestamp"] += 1
            continue
        alert_ts, alert_ts_ns, sig_ts, sig_ts_ns = parsed_alert_ts
        alert_id = _resolve_alert_id(item.get("alert_id"), f"staged_{sym}_{idx}")
        raw_entry = (
            item.get("trigger_price")
            if item.get("trigger_price") is not None
            else item.get("entry_price")
        )
        out.append(
            _build_alert_with_context(
                alert_id=alert_id,
                raw_symbol=raw_sym,
                raw_side=item.get("side"),
                alert_ts_utc=alert_ts,
                alert_ts_ns=alert_ts_ns,
                signal_ts_utc=sig_ts,
                signal_ts_ns=sig_ts_ns,
                raw_entry_price=raw_entry,
                raw_stop_price=item.get("stop_price"),
                source="staged_tv_presets",
                mover_ctx=mover_contexts.get(sym),
                session=str(item["session"]) if item.get("session") else None,
                setup_archetype=(
                    str(item["setup_archetype"]) if item.get("setup_archetype") else None
                ),
                opportunity_track=(
                    str(item["opportunity_track"]) if item.get("opportunity_track") else None
                ),
                explicit_track=(
                    str(item["explicit_track"]) if item.get("explicit_track") is not None else None
                ),
                stage=str(item["stage"]) if item.get("stage") else None,
                early_ignition_detected=_safe_optional_bool(
                    item.get("early_ignition_detected"),
                    field_name="early_ignition_detected",
                    malformed_counter=malformed_meta,
                ),
                early_momentum_rocket=_safe_optional_bool(
                    item.get("early_momentum_rocket"),
                    field_name="early_momentum_rocket",
                    malformed_counter=malformed_meta,
                ),
                peak_confirmed=_safe_optional_bool(
                    item.get("peak_confirmed"),
                    field_name="peak_confirmed",
                    malformed_counter=malformed_meta,
                ),
                daily_change_pct=_safe_optional_decimal(
                    item.get("daily_change_pct"),
                    field_name="daily_change_pct",
                    malformed_counter=malformed_meta,
                ),
                intraday_from_open_pct=_safe_optional_decimal(
                    item.get("intraday_from_open_pct"),
                    field_name="intraday_from_open_pct",
                    malformed_counter=malformed_meta,
                ),
                liquidity_tier=(
                    str(item["liquidity_tier"]) if item.get("liquidity_tier") else None
                ),
                price_tier=str(item["price_tier"]) if item.get("price_tier") else None,
                is_flagship_liquid=_safe_optional_bool(
                    item.get("is_flagship_liquid"),
                    field_name="is_flagship_liquid",
                    malformed_counter=malformed_meta,
                ),
                dollar_vol=_safe_optional_decimal(
                    item.get("dollar_vol"),
                    field_name="dollar_vol",
                    malformed_counter=malformed_meta,
                ),
                rvol=_safe_optional_decimal(
                    item.get("rvol"),
                    field_name="rvol",
                    malformed_counter=malformed_meta,
                ),
                natr_pct=_safe_optional_decimal(
                    item.get("natr_pct"),
                    field_name="natr_pct",
                    malformed_counter=malformed_meta,
                ),
                confirm_delay_sec=_safe_optional_int(
                    item.get("confirm_delay_sec")
                    if item.get("confirm_delay_sec") is not None
                    else item.get("confirm_window_sec"),
                    field_name="confirm_delay_sec",
                    malformed_counter=malformed_meta,
                ),
                malformed_counter=malformed_meta,
            )
        )
    skipped_total = sum(skipped_reasons.values())
    meta: dict[str, Any] = {
        "present": True,
        "path": str(path),
        "sha256": file_sha,
        "updated_at_utc": payload.get("updated_at_utc"),
        "raw_rows_seen": len(presets),
        "alerts_loaded": len(out),
        "skipped_malformed_rows": skipped_total,
        "skipped_reasons": dict(sorted(skipped_reasons.items())),
        "malformed_metadata_fields_count": malformed_meta[0],
    }
    if schema_drift is not None:
        meta["schema_drift"] = schema_drift
    if holdout_flag[0]:
        meta["holdout_contaminated"] = True
    return out, meta


def _ingest_archived_staged_presets(
    manifest_dir: Path,
    mover_contexts: Mapping[str, _MoverContext],
    *,
    grading_mode: GradingMode | None = None,
    strict_holdout_raise: bool = False,
) -> tuple[list[AlertEventRecord], dict[str, Any]]:
    """Read optional archived staged presets from Parquet (preferred) or read-only DuckDB."""
    pq_path = _resolve_manifest_file(manifest_dir, "tv_staged_presets.parquet")
    rows: list[dict[str, Any]] = []
    archive_source = "none"
    archive_path: str | None = None
    file_sha: str | None = None
    concurrent_mod = False

    if pq_path is not None:
        archive_source = "tv_staged_presets.parquet"
        archive_path = str(pq_path)
        raw_bytes, file_sha = _read_bytes_and_sha256(pq_path)
        try:
            df = pl.read_parquet(io.BytesIO(raw_bytes))
            rows = _polars_frame_to_dicts_preserving_ns(df)
        except Exception as exc:  # noqa: BLE001
            return [], {
                "present": True,
                "source": archive_source,
                "path": archive_path,
                "sha256": file_sha,
                "raw_rows_seen": 0,
                "alerts_loaded": 0,
                "skipped_malformed_rows": 0,
                "malformed_metadata_fields_count": 0,
                "read_error": type(exc).__name__,
            }
    else:
        db_path = _resolve_manifest_file(manifest_dir, "tv_half_auto_audit.duckdb")
        if db_path is not None:
            archive_source = "tv_half_auto_audit.duckdb"
            archive_path = str(db_path)
            sha_before = _file_sha256(db_path)
            file_sha = sha_before
            try:
                con = duckdb.connect(str(db_path), read_only=True)
                try:
                    for stmt in _DUCKDB_SESSION_LOCKDOWN:
                        con.execute(stmt)
                    cur = con.execute(_DUCKDB_STAGED_PRESETS_QUERY)
                    cols = [desc[0] for desc in (cur.description or ())]
                    for tup in cur.fetchall():
                        rows.append(dict(zip(cols, tup, strict=True)))
                finally:
                    con.close()
            except duckdb.Error as exc:
                return [], {
                    "present": True,
                    "source": archive_source,
                    "path": archive_path,
                    "sha256": file_sha,
                    "raw_rows_seen": 0,
                    "alerts_loaded": 0,
                    "skipped_malformed_rows": 0,
                    "malformed_metadata_fields_count": 0,
                    "read_error": type(exc).__name__,
                }
            sha_after = _file_sha256(db_path)
            if not hmac.compare_digest(sha_before, sha_after):
                concurrent_mod = True

    if not rows:
        meta_empty: dict[str, Any] = {
            "present": archive_path is not None,
            "source": archive_source,
            "path": archive_path,
            "sha256": file_sha,
            "raw_rows_seen": 0,
            "alerts_loaded": 0,
            "skipped_malformed_rows": 0,
            "skipped_reasons": {},
            "malformed_metadata_fields_count": 0,
        }
        if concurrent_mod:
            meta_empty["concurrent_modification_detected"] = True
        return [], meta_empty

    out: list[AlertEventRecord] = []
    skipped_reasons: dict[str, int] = defaultdict(int)
    malformed_meta = [0]
    holdout_flag = [False]
    for idx, item in enumerate(rows):
        try:
            parsed_alert_ts = _parse_consistent_alert_timestamp(
                (item,),
                signal_ts_keys=("ts_utc_ms", "alert_ts_utc"),
                signal_ns_keys=("alert_ts_ns",),
                staging_ts_keys=("staged_at_utc",),
                staging_ns_keys=("staged_at_ns",),
                field_name="archive",
                grading_mode=grading_mode,
                strict_holdout_raise=strict_holdout_raise,
                holdout_flag=holdout_flag,
            )
        except HoldoutLeakageError:
            raise
        except CausalGuardViolationError:
            raw_sym_check = item.get("symbol")
            if not isinstance(raw_sym_check, str) or not raw_sym_check.strip():
                skipped_reasons["missing_symbol"] += 1
            else:
                skipped_reasons["invalid_timestamp"] += 1
            continue
        raw_sym = item.get("symbol")
        if not isinstance(raw_sym, str) or not raw_sym.strip():
            skipped_reasons["missing_symbol"] += 1
            continue
        try:
            sym, _ = _normalize_symbol(raw_sym)
        except ValueError:
            skipped_reasons["invalid_symbol"] += 1
            continue
        if parsed_alert_ts is None:
            skipped_reasons["missing_timestamp"] += 1
            continue
        alert_ts, alert_ts_ns, sig_ts, sig_ts_ns = parsed_alert_ts
        alert_id = _resolve_alert_id(item.get("alert_id"), f"archive_{sym}_{idx}")
        out.append(
            _build_alert_with_context(
                alert_id=alert_id,
                raw_symbol=raw_sym,
                raw_side=item.get("side"),
                alert_ts_utc=alert_ts,
                alert_ts_ns=alert_ts_ns,
                signal_ts_utc=sig_ts,
                signal_ts_ns=sig_ts_ns,
                raw_entry_price=item.get("trigger_price"),
                raw_stop_price=item.get("stop_price"),
                source="staged_tv_presets_archive",
                mover_ctx=mover_contexts.get(sym),
                session=str(item["session"]) if item.get("session") else None,
                setup_archetype=(
                    str(item["setup_archetype"]) if item.get("setup_archetype") else None
                ),
                opportunity_track=(
                    str(item["opportunity_track"]) if item.get("opportunity_track") else None
                ),
                explicit_track=(
                    str(item["explicit_track"]) if item.get("explicit_track") is not None else None
                ),
                peak_confirmed=_safe_optional_bool(
                    item.get("peak_confirmed"),
                    field_name="peak_confirmed",
                    malformed_counter=malformed_meta,
                ),
                rvol=_safe_optional_decimal(
                    item.get("rvol"),
                    field_name="rvol",
                    malformed_counter=malformed_meta,
                ),
                confirm_delay_sec=_safe_optional_int(
                    item.get("confirm_delay_sec"),
                    field_name="confirm_delay_sec",
                    malformed_counter=malformed_meta,
                ),
                malformed_counter=malformed_meta,
            )
        )
    skipped_total = sum(skipped_reasons.values())
    meta_out: dict[str, Any] = {
        "present": True,
        "source": archive_source,
        "path": archive_path,
        "sha256": file_sha,
        "raw_rows_seen": len(rows),
        "alerts_loaded": len(out),
        "skipped_malformed_rows": skipped_total,
        "skipped_reasons": dict(sorted(skipped_reasons.items())),
        "malformed_metadata_fields_count": malformed_meta[0],
    }
    if concurrent_mod:
        meta_out["concurrent_modification_detected"] = True
    if holdout_flag[0]:
        meta_out["holdout_contaminated"] = True
    return out, meta_out


def _ingest_grand_rank_alerts(
    path: Path | None,
    mover_contexts: Mapping[str, _MoverContext],
    *,
    grading_mode: GradingMode | None = None,
    strict_holdout_raise: bool = False,
) -> tuple[list[AlertEventRecord], dict[str, Any]]:
    if path is None:
        return [], {
            "present": False,
            "raw_rows_seen": 0,
            "alerts_loaded": 0,
            "skipped_malformed_rows": 0,
            "malformed_metadata_fields_count": 0,
        }
    payload, file_sha = _load_json_dict_with_sha256(path)
    raw_alerts = payload.get("alerts")
    schema_drift: str | None = None
    if isinstance(raw_alerts, list):
        alerts_list = raw_alerts
    else:
        alerts_list = []
        schema_drift = "ALERTS_NOT_LIST"

    outer_gen_ns: int | None = None
    outer_gen_raw = payload.get("generated_at_utc")
    if outer_gen_raw is not None and outer_gen_raw != "":
        try:
            _, outer_gen_ns = _parse_utc_dt_and_ns(
                outer_gen_raw, field_name="grand_rank.generated_at_utc"
            )
        except CausalGuardViolationError:
            outer_gen_ns = None

    out: list[AlertEventRecord] = []
    skipped_reasons: dict[str, int] = defaultdict(int)
    malformed_meta = [0]
    holdout_flag = [False]
    for idx, item in enumerate(alerts_list):
        if not isinstance(item, Mapping):
            skipped_reasons["non_mapping_row"] += 1
            continue
        inner = item.get("payload")
        inner_map: Mapping[str, Any] = inner if isinstance(inner, Mapping) else {}
        stops = item.get("lossless_trailing_stops")
        stops_map: Mapping[str, Any] = stops if isinstance(stops, Mapping) else {}

        try:
            parsed_alert_ts = _parse_consistent_alert_timestamp(
                (inner_map, item),
                signal_ts_keys=("ts_utc_ms", "alert_ts_utc"),
                signal_ns_keys=("alert_ts_ns",),
                staging_ts_keys=("staged_at_utc",),
                staging_ns_keys=("staged_at_ns",),
                field_name="grand_rank",
                grading_mode=grading_mode,
                strict_holdout_raise=strict_holdout_raise,
                holdout_flag=holdout_flag,
            )
        except HoldoutLeakageError:
            raise
        except CausalGuardViolationError:
            raw_sym_check = item.get("tv_symbol") or item.get("symbol") or inner_map.get("symbol")
            if not isinstance(raw_sym_check, str) or not raw_sym_check.strip():
                skipped_reasons["missing_symbol"] += 1
            else:
                skipped_reasons["invalid_timestamp"] += 1
            continue
        raw_sym = item.get("tv_symbol") or item.get("symbol") or inner_map.get("symbol")
        if not isinstance(raw_sym, str) or not raw_sym.strip():
            skipped_reasons["missing_symbol"] += 1
            continue
        try:
            sym, _ = _normalize_symbol(raw_sym)
        except ValueError:
            skipped_reasons["invalid_symbol"] += 1
            continue
        if parsed_alert_ts is None:
            skipped_reasons["missing_timestamp"] += 1
            continue
        alert_ts, alert_ts_ns, sig_ts, sig_ts_ns = parsed_alert_ts

        fallback_key = (
            f"{sym}|{item.get('alert_type')}|{_format_utc_exact(alert_ts, alert_ts_ns)}|{idx}"
        )
        fallback_id = f"gr_{hashlib.sha256(fallback_key.encode('utf-8')).hexdigest()[:16]}"
        alert_id = _resolve_alert_id(
            inner_map.get("alert_id")
            if inner_map.get("alert_id") is not None
            else item.get("alert_id"),
            fallback_id,
        )

        # Prefer alert-time inner payload over outer wrapper for ALL wrapper fields;
        # fall back to outer wrapper ONLY when outer generated_at_ns <= alert_ts_ns.
        outer_is_causal = outer_gen_ns is not None and outer_gen_ns <= alert_ts_ns

        raw_entry = (
            inner_map.get("trigger_price")
            if inner_map.get("trigger_price") is not None
            else (stops_map.get("entry_px") if outer_is_causal else None)
        )
        raw_stop = (
            inner_map.get("stop_price")
            if inner_map.get("stop_price") is not None
            else (stops_map.get("initial_stop_px") if outer_is_causal else None)
        )
        raw_side = (
            inner_map.get("side")
            if inner_map.get("side") is not None
            else (item.get("side") if outer_is_causal else None)
        )

        raw_memberships = (
            inner_map.get("list_memberships")
            if inner_map.get("list_memberships") is not None
            else (item.get("list_memberships") if outer_is_causal else None)
        )
        memberships = (
            tuple(str(m) for m in raw_memberships if str(m).strip())
            if isinstance(raw_memberships, list)
            else ()
        )

        raw_peak = (
            inner_map.get("peak_confirmed")
            if inner_map.get("peak_confirmed") is not None
            else (item.get("peak_confirmed") if outer_is_causal else None)
        )
        raw_delay = (
            inner_map.get("confirm_delay_sec")
            if inner_map.get("confirm_delay_sec") is not None
            else (item.get("confirm_delay_sec") if outer_is_causal else None)
        )
        stage_val = (
            str(inner_map["stage"])
            if inner_map.get("stage")
            else (str(item["stage"]) if (outer_is_causal and item.get("stage")) else None)
        )
        raw_early_ign = (
            inner_map.get("early_ignition_detected")
            if inner_map.get("early_ignition_detected") is not None
            else (item.get("early_ignition_detected") if outer_is_causal else None)
        )
        raw_early_rocket = (
            inner_map.get("early_momentum_rocket")
            if inner_map.get("early_momentum_rocket") is not None
            else (item.get("early_momentum_rocket") if outer_is_causal else None)
        )
        raw_daily_chg = (
            inner_map.get("daily_change_pct")
            if inner_map.get("daily_change_pct") is not None
            else (item.get("daily_change_pct") if outer_is_causal else None)
        )
        raw_liq_tier = (
            str(inner_map["liquidity_tier"])
            if inner_map.get("liquidity_tier")
            else (
                str(item["liquidity_tier"])
                if (outer_is_causal and item.get("liquidity_tier"))
                else None
            )
        )
        raw_price_tier = (
            str(inner_map["price_tier"])
            if inner_map.get("price_tier")
            else (str(item["price_tier"]) if (outer_is_causal and item.get("price_tier")) else None)
        )
        raw_flagship = (
            inner_map.get("is_flagship_liquid")
            if inner_map.get("is_flagship_liquid") is not None
            else (item.get("is_flagship_liquid") if outer_is_causal else None)
        )
        raw_dollar_vol = (
            inner_map.get("dollar_vol")
            if inner_map.get("dollar_vol") is not None
            else (item.get("dollar_vol") if outer_is_causal else None)
        )
        out.append(
            _build_alert_with_context(
                alert_id=alert_id,
                raw_symbol=raw_sym,
                raw_side=raw_side,
                alert_ts_utc=alert_ts,
                alert_ts_ns=alert_ts_ns,
                signal_ts_utc=sig_ts,
                signal_ts_ns=sig_ts_ns,
                raw_entry_price=raw_entry,
                raw_stop_price=raw_stop,
                source="tv_grand_rank_alerts",
                mover_ctx=mover_contexts.get(sym),
                session=(
                    str(inner_map["session"])
                    if inner_map.get("session")
                    else (
                        str(payload["active_session"])
                        if (outer_is_causal and payload.get("active_session"))
                        else None
                    )
                ),
                alert_type=(
                    str(inner_map["alert_type"])
                    if inner_map.get("alert_type")
                    else (
                        str(item["alert_type"])
                        if (outer_is_causal and item.get("alert_type"))
                        else None
                    )
                ),
                setup_archetype=(
                    str(inner_map["setup_archetype"]) if inner_map.get("setup_archetype") else None
                ),
                opportunity_track=(
                    str(inner_map["opportunity_track"])
                    if inner_map.get("opportunity_track")
                    else (
                        str(item["opportunity_track"])
                        if (outer_is_causal and item.get("opportunity_track"))
                        else None
                    )
                ),
                explicit_track=(
                    str(inner_map["explicit_track"])
                    if inner_map.get("explicit_track") is not None
                    else (
                        str(item["explicit_track"])
                        if (outer_is_causal and item.get("explicit_track") is not None)
                        else None
                    )
                ),
                stage=stage_val,
                early_ignition_detected=_safe_optional_bool(
                    raw_early_ign,
                    field_name="early_ignition_detected",
                    malformed_counter=malformed_meta,
                ),
                peak_confirmed=_safe_optional_bool(
                    raw_peak,
                    field_name="peak_confirmed",
                    malformed_counter=malformed_meta,
                ),
                early_momentum_rocket=_safe_optional_bool(
                    raw_early_rocket,
                    field_name="early_momentum_rocket",
                    malformed_counter=malformed_meta,
                ),
                daily_change_pct=_safe_optional_decimal(
                    raw_daily_chg,
                    field_name="daily_change_pct",
                    malformed_counter=malformed_meta,
                ),
                liquidity_tier=raw_liq_tier,
                price_tier=raw_price_tier,
                is_flagship_liquid=_safe_optional_bool(
                    raw_flagship,
                    field_name="is_flagship_liquid",
                    malformed_counter=malformed_meta,
                ),
                dollar_vol=_safe_optional_decimal(
                    raw_dollar_vol,
                    field_name="dollar_vol",
                    malformed_counter=malformed_meta,
                ),
                list_memberships=memberships,
                rvol=_safe_optional_decimal(
                    inner_map.get("rvol"),
                    field_name="rvol",
                    malformed_counter=malformed_meta,
                ),
                natr_pct=_safe_optional_decimal(
                    inner_map.get("natr_pct"),
                    field_name="natr_pct",
                    malformed_counter=malformed_meta,
                ),
                confirm_delay_sec=_safe_optional_int(
                    raw_delay,
                    field_name="confirm_delay_sec",
                    malformed_counter=malformed_meta,
                ),
                malformed_counter=malformed_meta,
            )
        )

    skipped_total = sum(skipped_reasons.values())
    meta: dict[str, Any] = {
        "present": True,
        "path": str(path),
        "sha256": file_sha,
        "generated_at_utc": payload.get("generated_at_utc"),
        "raw_rows_seen": len(alerts_list),
        "alerts_loaded": len(out),
        "skipped_malformed_rows": skipped_total,
        "skipped_reasons": dict(sorted(skipped_reasons.items())),
        "malformed_metadata_fields_count": malformed_meta[0],
    }
    if schema_drift is not None:
        meta["schema_drift"] = schema_drift
    if holdout_flag[0]:
        meta["holdout_contaminated"] = True
    return out, meta


def _resolve_cloud_config_side(cfg: Mapping[str, Any] | None) -> str | None:
    if cfg is None:
        return None
    if cfg.get("side") is not None and str(cfg.get("side")).strip():
        return str(cfg["side"])
    cond = str(cfg.get("condition_type") or "").strip().lower()
    if not cond:
        return None
    tokens = set(re.findall(r"[a-z0-9]+", cond))
    is_short = bool(tokens & {"down", "below", "short", "bear", "bearish"})
    is_long = bool(tokens & {"up", "above", "long", "bull", "bullish"})
    if is_short and not is_long:
        return "SHORT"
    if is_long and not is_short:
        return "LONG"
    return None


def _ingest_tv_cloud_alerts(
    path: Path | None,
    mover_contexts: Mapping[str, _MoverContext],
    *,
    grading_mode: GradingMode | None = None,
    strict_holdout_raise: bool = False,
) -> tuple[list[AlertEventRecord], dict[str, Any]]:
    if path is None:
        return [], {
            "present": False,
            "raw_rows_seen": 0,
            "alerts_loaded": 0,
            "skipped_malformed_rows": 0,
            "malformed_metadata_fields_count": 0,
        }
    payload, file_sha = _load_json_dict_with_sha256(path)

    # Index active alert configs STRICTLY by alert_id (zero symbol-level fallback) so
    # an event with an unknown or absent reference ID never borrows an unrelated config's side.
    configs_by_id: dict[str, Mapping[str, Any]] = {}
    schema_drifts: list[str] = []
    if "alerts" in payload and payload["alerts"] is not None:
        active_alerts = payload["alerts"]
        if isinstance(active_alerts, list):
            for cfg in active_alerts:
                if not isinstance(cfg, Mapping):
                    continue
                cfg_id = cfg.get("alert_id")
                if cfg_id is not None and str(cfg_id).strip():
                    configs_by_id[str(cfg_id).strip()] = cfg
        else:
            schema_drifts.append("ALERTS_NOT_LIST")

    raw_events = payload.get("recent_alert_log_events")
    if isinstance(raw_events, list):
        events = raw_events
    else:
        events = []
        schema_drifts.append("RECENT_ALERT_LOG_EVENTS_NOT_LIST")

    out: list[AlertEventRecord] = []
    skipped_reasons: dict[str, int] = defaultdict(int)
    malformed_meta = [0]
    holdout_flag = [False]
    for idx, evt in enumerate(events):
        if not isinstance(evt, Mapping):
            skipped_reasons["non_mapping_row"] += 1
            continue
        try:
            parsed_alert_ts = _parse_consistent_alert_timestamp(
                (evt,),
                signal_ts_keys=("fired_at", "alert_ts_utc"),
                signal_ns_keys=("fired_at_ns", "alert_ts_ns"),
                field_name="tv_cloud",
                grading_mode=grading_mode,
                strict_holdout_raise=strict_holdout_raise,
                holdout_flag=holdout_flag,
            )
        except HoldoutLeakageError:
            raise
        except CausalGuardViolationError:
            raw_sym_check = evt.get("symbol")
            if not isinstance(raw_sym_check, str) or not raw_sym_check.strip():
                skipped_reasons["missing_symbol"] += 1
            else:
                skipped_reasons["invalid_timestamp"] += 1
            continue
        raw_sym = evt.get("symbol")
        if not isinstance(raw_sym, str) or not raw_sym.strip():
            skipped_reasons["missing_symbol"] += 1
            continue
        try:
            sym, _ = _normalize_symbol(raw_sym)
        except ValueError:
            skipped_reasons["invalid_symbol"] += 1
            continue
        if parsed_alert_ts is None:
            skipped_reasons["missing_timestamp"] += 1
            continue
        alert_ts, alert_ts_ns, sig_ts, sig_ts_ns = parsed_alert_ts

        res = str(evt.get("resolution") or "1")
        if evt.get("alert_id") is not None and str(evt.get("alert_id")).strip():
            alert_id = str(evt["alert_id"]).strip()
        elif evt.get("fire_id") is not None and str(evt.get("fire_id")).strip():
            alert_id = f"cloud_fire_{str(evt['fire_id']).strip()}"
        else:
            key = f"{raw_sym}|{_format_utc_exact(alert_ts, alert_ts_ns)}|{res}|{idx}"
            alert_id = f"cloud_{hashlib.sha256(key.encode('utf-8')).hexdigest()[:16]}"

        # Per-event side resolution: explicit side -> exact ID config match -> None (fail closed).
        raw_side: Any = evt.get("side")
        if raw_side is None or (isinstance(raw_side, str) and not raw_side.strip()):
            matched_cfg: Mapping[str, Any] | None = None
            ref_id = (
                evt.get("tv_alert_id")
                if evt.get("tv_alert_id") is not None
                else evt.get("alert_id")
            )
            if ref_id is not None and str(ref_id).strip() in configs_by_id:
                matched_cfg = configs_by_id[str(ref_id).strip()]
            raw_side = _resolve_cloud_config_side(matched_cfg)

        # Strict Desk Item 977 hygiene: NEVER fabricate entry_price from a later mover snapshot.
        raw_entry = (
            evt.get("entry_price")
            if evt.get("entry_price") is not None
            else (
                evt.get("trigger_price")
                if evt.get("trigger_price") is not None
                else evt.get("price")
            )
        )
        out.append(
            _build_alert_with_context(
                alert_id=alert_id,
                raw_symbol=raw_sym,
                raw_side=raw_side,
                alert_ts_utc=alert_ts,
                alert_ts_ns=alert_ts_ns,
                signal_ts_utc=sig_ts,
                signal_ts_ns=sig_ts_ns,
                raw_entry_price=raw_entry,
                raw_stop_price=evt.get("stop_price"),
                source="tv_cloud_alerts_live_cache",
                mover_ctx=mover_contexts.get(sym),
                alert_type="TV_CLOUD_ALERT_LOG",
                opportunity_track=(
                    str(evt["opportunity_track"]) if evt.get("opportunity_track") else None
                ),
                explicit_track=(
                    str(evt["explicit_track"]) if evt.get("explicit_track") is not None else None
                ),
                confirm_delay_sec=_safe_optional_int(
                    evt.get("confirm_delay_sec"),
                    field_name="confirm_delay_sec",
                    malformed_counter=malformed_meta,
                ),
                malformed_counter=malformed_meta,
            )
        )

    skipped_total = sum(skipped_reasons.values())
    meta: dict[str, Any] = {
        "present": True,
        "path": str(path),
        "sha256": file_sha,
        "fetched_at_utc": payload.get("fetched_at_utc"),
        "raw_rows_seen": len(events),
        "alerts_loaded": len(out),
        "skipped_malformed_rows": skipped_total,
        "skipped_reasons": dict(sorted(skipped_reasons.items())),
        "malformed_metadata_fields_count": malformed_meta[0],
    }
    if schema_drifts:
        meta["schema_drift"] = ",".join(schema_drifts)
    if holdout_flag[0]:
        meta["holdout_contaminated"] = True
    return out, meta


def _exact_dt_to_ns(dt: datetime, *, field_name: str) -> int:
    ts_ns = _dt_to_epoch_ns(dt, field_name=field_name)
    if ts_ns <= 0 or ts_ns > _MAX_EPOCH_NS:
        raise CausalGuardViolationError(f"{field_name} timestamp out of bounds: {dt!r}")
    return ts_ns


def _parse_exact_utc_dt_and_ns(
    value: Any,
    *,
    field_name: str,
    explicit_ns: Any = None,
    allow_epoch_ms: bool = False,
    allow_epoch_sec: bool = False,
) -> tuple[datetime, int]:
    """Parse exact UTC datetime + integer epoch nanoseconds without float loss."""
    parsed_ns: int | None = None
    if explicit_ns is not None:
        if isinstance(explicit_ns, bool) or not isinstance(explicit_ns, int):
            raise CausalGuardViolationError(
                f"{field_name}_ns must be an exact integer, got {explicit_ns!r}"
            )
        if explicit_ns < _MIN_EPOCH_NS or explicit_ns > _MAX_EPOCH_NS:
            raise CausalGuardViolationError(
                f"{field_name}_ns out of nanosecond epoch bounds: {explicit_ns!r}"
            )
        parsed_ns = explicit_ns

    if value is None:
        if parsed_ns is None:
            raise CausalGuardViolationError(f"{field_name} is required")
        sec, sub_ns = divmod(parsed_ns, _NS_PER_SEC)
        dt_utc = _EPOCH_UTC + timedelta(seconds=sec, microseconds=sub_ns // 1_000)
        return dt_utc, parsed_ns

    if isinstance(value, (bool, float)):
        raise CausalGuardViolationError(
            f"{field_name} must be timezone-aware datetime, ISO-8601 string, or int epoch ns, "
            f"got {type(value).__name__}"
        )

    if isinstance(value, int):
        if _MIN_EPOCH_NS <= value <= _MAX_EPOCH_NS:
            ts_ns = value
        elif allow_epoch_ms and 10**11 < value < 10**15:
            ts_ns = value * 1_000_000
        elif allow_epoch_sec and 1 <= value <= 10**11:
            ts_ns = value * _NS_PER_SEC
        else:
            raise CausalGuardViolationError(
                f"{field_name} integer timestamp must be UTC epoch nanoseconds "
                f"(>= {_MIN_EPOCH_NS}), got {value!r}"
            )
        if ts_ns < _MIN_EPOCH_NS or ts_ns > _MAX_EPOCH_NS:
            raise CausalGuardViolationError(
                f"{field_name} integer timestamp out of valid UTC epoch bounds: {value!r}"
            )
        if parsed_ns is not None and parsed_ns != ts_ns:
            raise CausalGuardViolationError(
                f"{field_name} ({ts_ns} ns) disagrees with {field_name}_ns ({parsed_ns})"
            )
        sec, sub_ns = divmod(ts_ns, _NS_PER_SEC)
        dt_utc = _EPOCH_UTC + timedelta(seconds=sec, microseconds=sub_ns // 1_000)
        return dt_utc, ts_ns

    if isinstance(value, datetime):
        if value.tzinfo is None or value.utcoffset() is None:
            raise CausalGuardViolationError(f"{field_name} must be timezone-aware")
        try:
            dt_utc = value.astimezone(UTC)
        except OverflowError as exc:
            raise CausalGuardViolationError(
                f"{field_name} UTC conversion overflow: {value!r}"
            ) from exc
        ts_ns = _exact_dt_to_ns(dt_utc, field_name=field_name)
        if parsed_ns is not None and parsed_ns != ts_ns:
            raise CausalGuardViolationError(
                f"{field_name} ({ts_ns} ns) disagrees with {field_name}_ns ({parsed_ns})"
            )
        return dt_utc, ts_ns

    if isinstance(value, str):
        dt_utc, ts_ns = _parse_strict_iso_utc_dt_and_ns(value, field_name=field_name)
        if ts_ns <= 0 or ts_ns > _MAX_EPOCH_NS:
            raise CausalGuardViolationError(f"{field_name} timestamp out of bounds: {value!r}")
        if parsed_ns is not None and parsed_ns != ts_ns:
            raise CausalGuardViolationError(
                f"{field_name} ({ts_ns} ns) disagrees with {field_name}_ns ({parsed_ns})"
            )
        return dt_utc, ts_ns

    raise CausalGuardViolationError(f"Unsupported timestamp type for {field_name}: {value!r}")


def _scan_parseable_ts_aliases(
    mapping: Mapping[str, Any],
    ts_keys: Sequence[str],
    *,
    explicit_ns_key: str | None = None,
    field_name: str,
    allow_epoch_ms: bool = False,
    allow_epoch_sec: bool = False,
) -> tuple[list[tuple[datetime, int]], CausalGuardViolationError | None]:
    """Parse every supplied timestamp alias independently so bad siblings never mask holdout."""
    parsed: list[tuple[datetime, int]] = []
    first_err: CausalGuardViolationError | None = None
    if explicit_ns_key is not None and mapping.get(explicit_ns_key) is not None:
        try:
            parsed.append(
                _parse_exact_utc_dt_and_ns(
                    None,
                    field_name=f"{field_name}.{explicit_ns_key}",
                    explicit_ns=mapping[explicit_ns_key],
                )
            )
        except CausalGuardViolationError as exc:
            first_err = exc
    for k in ts_keys:
        if k not in mapping or mapping[k] is None:
            continue
        try:
            parsed.append(
                _parse_exact_utc_dt_and_ns(
                    mapping[k],
                    field_name=f"{field_name}.{k}",
                    allow_epoch_ms=allow_epoch_ms,
                    allow_epoch_sec=allow_epoch_sec,
                )
            )
        except CausalGuardViolationError as exc:
            if first_err is None:
                first_err = exc
    return parsed, first_err


def _enforce_aliases_holdout_guard(
    parsed_aliases: Sequence[tuple[datetime, int]],
    *,
    grading_mode: GradingMode | None,
    strict_holdout_raise: bool,
    label: str,
) -> bool:
    """Check EVERY parseable alias for sealed-holdout/pre-wall violations before any skip.

    Raises ``HoldoutLeakageError`` when ``grading_mode == "FIT_PREWALL"`` or
    ``strict_holdout_raise=True``; returns ``True`` if any alias touches sealed holdout under
    ``LIVE_RECORD_SHADOW`` (non-raising shadow mode) so callers propagate
    ``holdout_contaminated=True`` -> ``optuna_ready=False``.
    """
    enforce_raise = grading_mode == "FIT_PREWALL" or strict_holdout_raise
    eff_mode: GradingMode = grading_mode if grading_mode is not None else DEFAULT_GRADING_MODE
    touched_holdout = False
    for dt_k, ns_k in parsed_aliases:
        if enforce_raise:
            _assert_dual_utc_et_temporal_wall(dt_k, mode=eff_mode, label=label, ts_ns=ns_k)
        elif _is_sealed_holdout_dt(dt_k):
            touched_holdout = True
    return touched_holdout


def _parse_all_ts_aliases(
    mapping: Mapping[str, Any],
    ts_keys: Sequence[str],
    *,
    explicit_ns_key: str | None = None,
    field_name: str,
    allow_epoch_ms: bool = False,
) -> list[tuple[datetime, int]]:
    """Parse ALL supplied timestamp aliases with exact ns (fail closed on any invalid value)."""
    parsed, first_err = _scan_parseable_ts_aliases(
        mapping,
        ts_keys,
        explicit_ns_key=explicit_ns_key,
        field_name=field_name,
        allow_epoch_ms=allow_epoch_ms,
    )
    if first_err is not None:
        raise first_err
    return parsed


def _parse_consistent_ts_aliases(
    mapping: Mapping[str, Any],
    ts_keys: Sequence[str],
    *,
    explicit_ns_key: str | None = None,
    field_name: str,
    allow_epoch_ms: bool = False,
) -> tuple[datetime, int] | None:
    """Parse ALL supplied timestamp aliases and require exact ns agreement."""
    parsed = _parse_all_ts_aliases(
        mapping,
        ts_keys,
        explicit_ns_key=explicit_ns_key,
        field_name=field_name,
        allow_epoch_ms=allow_epoch_ms,
    )
    if not parsed:
        return None
    if len({ns for _, ns in parsed}) > 1:
        raise CausalGuardViolationError(
            f"{field_name} supplied timestamp aliases disagree: {[ns for _, ns in parsed]}"
        )
    return parsed[0]


def _format_utc_ns(ts_ns: int) -> str:
    sec, sub_ns = divmod(ts_ns, _NS_PER_SEC)
    dt = _EPOCH_UTC + timedelta(seconds=sec)
    base = (
        f"{dt.year:04d}-{dt.month:02d}-{dt.day:02d}T{dt.hour:02d}:{dt.minute:02d}:{dt.second:02d}"
    )
    if sub_ns == 0:
        return f"{base}+00:00"
    if sub_ns % 1_000 == 0:
        return f"{base}.{sub_ns // 1_000:06d}+00:00"
    return f"{base}.{sub_ns:09d}+00:00"


def _canonical_decimal_str(dec: Decimal) -> str:
    rendered = format(dec, "f")
    if "." in rendered:
        rendered = rendered.rstrip("0").rstrip(".")
    return rendered or "0"


def _load_forward_snapshots_with_meta(
    path: Path,
    *,
    grading_mode: GradingMode | None = None,
    strict_holdout_raise: bool = False,
) -> tuple[list[ForwardPriceSnapshot], dict[str, Any]]:
    _assert_no_symlink_path(path, field_name="forward_snapshots_path")
    suffix = path.suffix.lower()
    raw_bytes, file_sha = _read_bytes_and_sha256(path)
    raw_items: list[Any] = []
    schema_drift: str | None = None
    if suffix == ".parquet":
        df = pl.read_parquet(io.BytesIO(raw_bytes))
        raw_items = _polars_frame_to_dicts_preserving_ns(df)
    elif suffix == ".jsonl":
        for line in _split_jsonl_lines(raw_bytes.decode("utf-8")):
            stripped = line.strip(" \t")
            if stripped:
                raw_items.append(json.loads(stripped))
    else:
        parsed = json.loads(raw_bytes.decode("utf-8"))
        if isinstance(parsed, list):
            raw_items = list(parsed)
        elif isinstance(parsed, Mapping):
            matched_key = next(
                (k for k in ("snapshots", "bars", "records") if k in parsed),
                None,
            )
            if matched_key is None:
                schema_drift = "MISSING_SNAPSHOTS_CONTAINER_KEY"
            elif isinstance(parsed[matched_key], list):
                raw_items = list(parsed[matched_key])
            else:
                schema_drift = "SNAPSHOTS_CONTAINER_NOT_LIST"
        else:
            schema_drift = "TOP_LEVEL_JSON_NOT_LIST_OR_OBJECT"

    snapshots: list[ForwardPriceSnapshot] = []
    skipped_malformed = 0
    fwd_holdout_contaminated = False
    all_eval_scan_keys: tuple[str, ...] = (
        "eval_ts_utc",
        "bar_close_utc",
        "bar_close_ts_utc",
        "quote_ts_utc",
        "ts_utc",
    )
    open_ts_keys: tuple[str, ...] = ("bar_open_ts_utc", "bar_start_utc", "bar_open_utc")
    for row in raw_items:
        if not isinstance(row, Mapping):
            skipped_malformed += 1
            continue
        raw_sym = _first_non_none(row, ("symbol", "tv_symbol"))
        sym_label = (
            raw_sym.strip().upper() if isinstance(raw_sym, str) and raw_sym.strip() else "UNKNOWN"
        )
        # Scan ALL parseable timestamp aliases for sealed-holdout contamination FIRST —
        # before missing symbol/price, malformed sibling alias, or disagreement quarantine!
        eval_scan_valid, _ = _scan_parseable_ts_aliases(
            row,
            all_eval_scan_keys,
            explicit_ns_key="eval_ts_ns",
            field_name="eval_ts_utc",
        )
        open_scan_valid, _ = _scan_parseable_ts_aliases(
            row,
            open_ts_keys,
            explicit_ns_key="bar_open_ts_ns",
            field_name="bar_open_ts_utc",
        )
        if _enforce_aliases_holdout_guard(
            [*eval_scan_valid, *open_scan_valid],
            grading_mode=grading_mode,
            strict_holdout_raise=strict_holdout_raise,
            label=f"forward_snapshot:{sym_label}",
        ):
            fwd_holdout_contaminated = True
        has_ohlc_fields = any(row.get(k) is not None for k in ("open", "high", "low"))
        eval_ts_keys: tuple[str, ...] = (
            ("eval_ts_utc", "bar_close_utc", "bar_close_ts_utc", "quote_ts_utc")
            if has_ohlc_fields
            else all_eval_scan_keys
        )
        px_raw = _first_non_none(row, ("price", "close", "last_price"))
        eval_ns_raw = row.get("eval_ts_ns")
        has_any_eval_ts = eval_ns_raw is not None or any(
            row.get(k) is not None for k in eval_ts_keys
        )
        if (
            not isinstance(raw_sym, str)
            or not raw_sym.strip()
            or not has_any_eval_ts
            or px_raw is None
        ):
            skipped_malformed += 1
            continue
        interval_raw = _first_non_none(row, ("bar_interval_sec", "interval_sec", "resolution_sec"))
        try:
            px_dec = _parse_optional_decimal(px_raw, field_name="price", strictly_positive=True)
            if px_dec is None:
                skipped_malformed += 1
                continue
            eval_parsed = _parse_consistent_ts_aliases(
                row,
                eval_ts_keys,
                explicit_ns_key="eval_ts_ns",
                field_name="eval_ts_utc",
            )
            if eval_parsed is None:
                skipped_malformed += 1
                continue
            eval_dt, eval_ns = eval_parsed
            open_parsed = _parse_consistent_ts_aliases(
                row,
                open_ts_keys,
                explicit_ns_key="bar_open_ts_ns",
                field_name="bar_open_ts_utc",
            )
            open_dt, open_ns = open_parsed if open_parsed is not None else (None, None)
            interval_sec = _parse_optional_int(
                interval_raw, field_name="bar_interval_sec", min_value=1
            )
            snapshots.append(
                ForwardPriceSnapshot(
                    symbol=raw_sym,
                    eval_ts_utc=eval_dt,
                    price=px_dec,
                    open=_parse_optional_decimal(
                        row.get("open"), field_name="open", strictly_positive=True
                    ),
                    high=_parse_optional_decimal(
                        row.get("high"), field_name="high", strictly_positive=True
                    ),
                    low=_parse_optional_decimal(
                        row.get("low"), field_name="low", strictly_positive=True
                    ),
                    bar_open_ts_utc=open_dt,
                    bar_interval_sec=interval_sec,
                    source=str(row.get("source") or f"forward_snapshots:{path.name}"),
                    bid=_parse_optional_decimal(
                        row.get("bid"), field_name="bid", strictly_positive=True
                    ),
                    ask=_parse_optional_decimal(
                        row.get("ask"), field_name="ask", strictly_positive=True
                    ),
                    eval_ts_ns=eval_ns,
                    bar_open_ts_ns=open_ns,
                )
            )
        except HoldoutLeakageError:
            raise
        except (CausalGuardViolationError, ValueError, OverflowError):
            skipped_malformed += 1
            continue

    meta: dict[str, Any] = {
        "present": True,
        "path": str(path),
        "sha256": file_sha,
        "raw_rows_seen": len(raw_items),
        "snapshots_loaded": len(snapshots),
        "skipped_malformed_rows": skipped_malformed,
    }
    if schema_drift is not None:
        meta["schema_drift"] = schema_drift
    if fwd_holdout_contaminated:
        meta["holdout_contaminated"] = True
    return snapshots, meta


def load_forward_snapshots_file(path: Path) -> list[ForwardPriceSnapshot]:
    """Load optional forward bar/price snapshots from JSON, JSONL, or Parquet."""
    snapshots, _ = _load_forward_snapshots_with_meta(path)
    return snapshots


def run_monitor_from_manifest_dir(
    *,
    manifest_dir: Path,
    forward_snapshots_path: Path | None = None,
    extra_forward_snapshots: Sequence[ForwardPriceSnapshot] = (),
    cost_bps_per_side: Decimal = DEFAULT_COST_BPS_PER_SIDE,
    min_horizon_sec: int = DEFAULT_MIN_HORIZON_SEC,
    max_horizon_sec: int = DEFAULT_MAX_HORIZON_SEC,
    min_optuna_sample_size: int = DEFAULT_MIN_OPTUNA_USABLE_ALERTS,
    min_nyse_sessions: int = DEFAULT_MIN_NYSE_SESSIONS,
    min_coverage_ratio: float = DEFAULT_MIN_COVERAGE_RATIO,
    max_cpcv_pbo: float = DEFAULT_MAX_CPCV_PBO_EXCLUSIVE,
    cpcv_pbo: float | None = None,
    cpcv_pbo_by_track: Mapping[str, float | None] | None = None,
    grading_mode: GradingMode = DEFAULT_GRADING_MODE,
    strict_holdout_raise: bool = True,
    include_archived_presets: bool = True,
    generated_at_utc: datetime | str | int | None = None,
    generated_at_ns: int | None = None,
    risk_kernel_path: Path | None = None,
) -> dict[str, Any]:
    """Read-only ingestion across TV alert & mover manifests, emitting a sealed manifest."""
    validated_mode = _validate_grading_mode(grading_mode)
    if type(strict_holdout_raise) is not bool:
        raise ValueError(f"strict_holdout_raise must be a bool, got {strict_holdout_raise!r}")
    root = manifest_dir.expanduser().resolve()

    movers_path = _resolve_manifest_file(root, "live_whole_market_movers_manifest.json")
    mover_contexts, mover_snapshots, movers_meta = _parse_movers_manifest(
        movers_path,
        grading_mode=validated_mode,
        strict_holdout_raise=strict_holdout_raise,
    )

    staged_path = _resolve_manifest_file(root, "staged_tv_presets.json")
    staged_alerts, staged_meta = _ingest_staged_presets_json(
        staged_path,
        mover_contexts,
        grading_mode=validated_mode,
        strict_holdout_raise=strict_holdout_raise,
    )

    archived_alerts: list[AlertEventRecord] = []
    archived_meta: dict[str, Any] = {
        "present": False,
        "enabled": include_archived_presets,
        "raw_rows_seen": 0,
        "alerts_loaded": 0,
        "skipped_malformed_rows": 0,
    }
    if include_archived_presets:
        archived_alerts, archived_meta = _ingest_archived_staged_presets(
            root,
            mover_contexts,
            grading_mode=validated_mode,
            strict_holdout_raise=strict_holdout_raise,
        )
        archived_meta["enabled"] = True

    gr_path = _resolve_manifest_file(root, "tv_grand_rank_alerts.json")
    gr_alerts, gr_meta = _ingest_grand_rank_alerts(
        gr_path,
        mover_contexts,
        grading_mode=validated_mode,
        strict_holdout_raise=strict_holdout_raise,
    )

    cloud_path = _resolve_manifest_file(root, "tv_cloud_alerts_live_cache.json")
    cloud_alerts, cloud_meta = _ingest_tv_cloud_alerts(
        cloud_path,
        mover_contexts,
        grading_mode=validated_mode,
        strict_holdout_raise=strict_holdout_raise,
    )

    file_snapshots: list[ForwardPriceSnapshot] = []
    fwd_meta: dict[str, Any] = {"present": False}
    resolved_fwd: Path | None = None
    auto_discovered = False
    if forward_snapshots_path is not None:
        resolved_fwd = forward_snapshots_path.expanduser()
    else:
        resolved_fwd = _resolve_manifest_file(root, DEFAULT_FORWARD_SNAPSHOTS_FILENAME)
        auto_discovered = resolved_fwd is not None
    if resolved_fwd is not None:
        _assert_no_symlink_path(resolved_fwd, field_name="forward_snapshots_path")
        resolved_fwd = resolved_fwd.resolve()
        file_snapshots, fwd_meta = _load_forward_snapshots_with_meta(
            resolved_fwd,
            grading_mode=validated_mode,
            strict_holdout_raise=strict_holdout_raise,
        )
        fwd_meta["auto_discovered"] = auto_discovered

    # Exact-duplicate dedup precedence: live staged -> archive -> grand rank -> cloud
    all_alerts = [*staged_alerts, *archived_alerts, *gr_alerts, *cloud_alerts]
    all_snapshots = [*mover_snapshots, *file_snapshots, *extra_forward_snapshots]

    raw_source_rows_seen = sum(
        int(m.get("raw_rows_seen", 0)) for m in (staged_meta, archived_meta, gr_meta, cloud_meta)
    )
    skipped_malformed_source_rows = sum(
        int(m.get("skipped_malformed_rows", 0))
        for m in (staged_meta, archived_meta, gr_meta, cloud_meta)
    )

    degraded_reasons: list[str] = []
    if archived_meta.get("read_error"):
        degraded_reasons.append(f"ARCHIVE_READ_ERROR:{archived_meta['read_error']}")
    if archived_meta.get("concurrent_modification_detected"):
        degraded_reasons.append("ARCHIVE_CONCURRENT_MODIFICATION")
    if movers_meta.get("malformed_rows_quarantined", 0) > 0:
        degraded_reasons.append(
            f"MOVERS_MALFORMED_ROWS_QUARANTINED:{movers_meta['malformed_rows_quarantined']}"
        )
    if movers_meta.get("schema_drift_sections"):
        degraded_reasons.append(
            f"MOVERS_SCHEMA_DRIFT:{','.join(movers_meta['schema_drift_sections'])}"
        )
    for src_tag, src_meta in (
        ("STAGED", staged_meta),
        ("ARCHIVE", archived_meta),
        ("GRAND_RANK", gr_meta),
        ("CLOUD", cloud_meta),
        ("FORWARD_SNAPSHOTS", fwd_meta),
    ):
        if src_meta.get("schema_drift"):
            degraded_reasons.append(f"{src_tag}_SCHEMA_DRIFT:{src_meta['schema_drift']}")
    malformed_meta_total = sum(
        int(m.get("malformed_metadata_fields_count", 0))
        for m in (staged_meta, archived_meta, gr_meta, cloud_meta)
    )
    if malformed_meta_total > 0:
        degraded_reasons.append(f"MALFORMED_METADATA_FIELDS:{malformed_meta_total}")
    if skipped_malformed_source_rows > 0:
        degraded_reasons.append(
            f"ALERT_SOURCE_MALFORMED_ROWS_SKIPPED:{skipped_malformed_source_rows}"
        )
    if fwd_meta.get("skipped_malformed_rows", 0) > 0:
        degraded_reasons.append(
            f"FORWARD_SNAPSHOTS_MALFORMED_ROWS_SKIPPED:{fwd_meta['skipped_malformed_rows']}"
        )

    provenance = {
        "manifest_dir": str(root),
        "live_whole_market_movers_manifest": movers_meta,
        "staged_tv_presets": staged_meta,
        "staged_tv_presets_archive": archived_meta,
        "tv_grand_rank_alerts": gr_meta,
        "tv_cloud_alerts_live_cache": cloud_meta,
        "forward_snapshots_file": fwd_meta,
    }
    ingestion_summary = {
        "raw_source_rows_seen": raw_source_rows_seen,
        "skipped_malformed_source_rows": skipped_malformed_source_rows,
        "degraded_reasons": degraded_reasons,
        "holdout_contaminated_skipped_rows": any(
            bool(m.get("holdout_contaminated"))
            for m in (movers_meta, staged_meta, archived_meta, gr_meta, cloud_meta, fwd_meta)
        ),
    }
    return build_post_alert_performance_manifest(
        alerts=all_alerts,
        forward_snapshots=all_snapshots,
        cost_bps_per_side=cost_bps_per_side,
        min_horizon_sec=min_horizon_sec,
        max_horizon_sec=max_horizon_sec,
        min_optuna_sample_size=min_optuna_sample_size,
        min_nyse_sessions=min_nyse_sessions,
        min_coverage_ratio=min_coverage_ratio,
        max_cpcv_pbo=max_cpcv_pbo,
        cpcv_pbo=cpcv_pbo,
        cpcv_pbo_by_track=cpcv_pbo_by_track,
        grading_mode=validated_mode,
        strict_holdout_raise=strict_holdout_raise,
        generated_at_utc=generated_at_utc,
        generated_at_ns=generated_at_ns,
        source_provenance=provenance,
        ingestion_summary=ingestion_summary,
        mover_ref_prices=None,
        risk_kernel_path=risk_kernel_path,
    )


def write_manifest_atomic(manifest: Mapping[str, Any], out_path: Path) -> Path:
    """Persist sealed JSON manifest atomically without partial writes."""
    target = out_path.expanduser().resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    rendered = json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False) + "\n"
    fd, tmp_name = tempfile.mkstemp(
        dir=str(target.parent),
        prefix=f".{target.name}.",
        suffix=".tmp",
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(rendered)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, target)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise
    return target


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m tier0_sota.tv.post_alert_performance_monitor",
        description=(
            "Strictly read-only, paper-only post-alert performance monitor & "
            "early-meta-trend grading engine (tier0.alert-after-performance.v1)."
        ),
    )
    parser.add_argument(
        "--manifest-dir",
        type=Path,
        default=Path.home() / "sota-data" / "manifests",
        help="Directory containing live/archived TV and mover manifests.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Destination path for sealed alert_after_performance_manifest.json.",
    )
    parser.add_argument(
        "--forward-snapshots",
        type=Path,
        default=None,
        help="Optional JSON, JSONL, or Parquet file of forward price/OHLCV snapshots.",
    )
    parser.add_argument(
        "--write-forward-snapshots",
        type=Path,
        default=None,
        help=(
            "Append validated, integer-ns SIP forward snapshots atomically to target JSONL "
            "(defaults to stamped movers from --manifest-dir unless --snapshot-input is given)."
        ),
    )
    parser.add_argument(
        "--snapshot-input",
        type=Path,
        default=None,
        help="Optional JSON, JSONL, or Parquet input file used with --write-forward-snapshots.",
    )
    parser.add_argument(
        "--snapshot-source",
        type=str,
        default="alpaca_sip",
        help="Default source tag recorded by --write-forward-snapshots (default: alpaca_sip).",
    )
    parser.add_argument(
        "--cost-bps-per-side",
        type=str,
        default=str(DEFAULT_COST_BPS_PER_SIDE),
        help="Per-side transaction cost in bps (default: 4.0 -> 8.0 bps roundtrip).",
    )
    parser.add_argument(
        "--min-horizon-sec",
        type=int,
        default=DEFAULT_MIN_HORIZON_SEC,
        help="Minimum elapsed seconds after alert_ts_utc before grading (default: 60).",
    )
    parser.add_argument(
        "--max-horizon-sec",
        type=int,
        default=DEFAULT_MAX_HORIZON_SEC,
        help=(
            "Maximum elapsed seconds after alert_ts_utc included in grading window "
            "(default: 28800)."
        ),
    )
    parser.add_argument(
        "--no-archived-presets",
        action="store_true",
        help="Disable optional read-only ingestion of archived staged presets parquet/duckdb.",
    )
    parser.add_argument(
        "--grading-mode",
        type=str,
        choices=["LIVE_RECORD_SHADOW", "FIT_PREWALL"],
        default=DEFAULT_GRADING_MODE,
        help=(
            "Temporal firewall mode (unconditionally blocks sealed holdout 2026-10-02..2026-10-15)."
        ),
    )
    parser.add_argument(
        "--generated-at-utc",
        type=str,
        default=None,
        help="Optional explicit UTC ISO-8601 timestamp for deterministic manifest seals.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for ``python -m tier0_sota.tv.post_alert_performance_monitor``."""
    parser = _build_arg_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    cost_dec = _parse_optional_decimal(args.cost_bps_per_side, field_name="--cost-bps-per-side")
    if cost_dec is None or cost_dec < _ZERO:
        raise ValueError("--cost-bps-per-side must be a non-negative Decimal")
    gen_dt: datetime | None = None
    gen_ns: int | None = None
    if args.generated_at_utc:
        gen_dt, gen_ns = _parse_utc_dt_and_ns(
            args.generated_at_utc, field_name="--generated-at-utc"
        )
    validated_mode = _validate_grading_mode(args.grading_mode)

    if args.write_forward_snapshots is not None:
        raw_records: Sequence[ForwardPriceSnapshot | Mapping[str, Any]]
        if args.snapshot_input is not None:
            raw_records = _load_raw_snapshot_inputs(args.snapshot_input)
        elif not sys.stdin.isatty():
            raw_stdin = sys.stdin.read()
            if raw_stdin.strip(" \t\r\n"):
                try:
                    parsed_stdin: Any = json.loads(raw_stdin)
                except json.JSONDecodeError:
                    jsonl_rows: list[Mapping[str, Any]] = []
                    for line_no, ln in enumerate(_split_jsonl_lines(raw_stdin), start=1):
                        stripped_ln = ln.strip(" \t")
                        if not stripped_ln:
                            continue
                        try:
                            line_obj = json.loads(stripped_ln)
                        except json.JSONDecodeError as exc:
                            raise CausalGuardViolationError(
                                f"stdin snapshot JSONL line {line_no} is malformed JSON: {exc.msg}"
                            ) from exc
                        if not isinstance(line_obj, Mapping):
                            raise CausalGuardViolationError(
                                f"stdin snapshot JSONL line {line_no} must be a JSON object"
                            ) from None
                        jsonl_rows.append(line_obj)
                    raw_records = jsonl_rows
                else:
                    if isinstance(parsed_stdin, list):
                        raw_records = parsed_stdin
                    elif isinstance(parsed_stdin, Mapping):
                        container = next(
                            (
                                parsed_stdin[k]
                                for k in ("snapshots", "bars", "records")
                                if isinstance(parsed_stdin.get(k), list)
                            ),
                            None,
                        )
                        raw_records = container if container is not None else [parsed_stdin]
                    else:
                        raise CausalGuardViolationError(
                            "stdin snapshot payload must be a JSON object, array, "
                            "or snapshots container"
                        )
            else:
                movers_path = _resolve_manifest_file(
                    args.manifest_dir.expanduser().resolve(),
                    "live_whole_market_movers_manifest.json",
                )
                _, raw_records, _ = _parse_movers_manifest(movers_path, grading_mode=validated_mode)
        else:
            movers_path = _resolve_manifest_file(
                args.manifest_dir.expanduser().resolve(),
                "live_whole_market_movers_manifest.json",
            )
            _, raw_records, _ = _parse_movers_manifest(movers_path, grading_mode=validated_mode)

        append_summary = append_forward_snapshot_records(
            records=raw_records,
            out_path=args.write_forward_snapshots,
            default_source=args.snapshot_source,
            grading_mode=validated_mode,
        )
        if args.out is None:
            print(json.dumps(append_summary, indent=2, sort_keys=True, allow_nan=False))
            return 0

    manifest = run_monitor_from_manifest_dir(
        manifest_dir=args.manifest_dir,
        forward_snapshots_path=(
            args.forward_snapshots
            if args.forward_snapshots is not None
            else args.write_forward_snapshots
        ),
        cost_bps_per_side=cost_dec,
        min_horizon_sec=args.min_horizon_sec,
        max_horizon_sec=args.max_horizon_sec,
        grading_mode=validated_mode,
        include_archived_presets=not args.no_archived_presets,
        generated_at_utc=gen_dt,
        generated_at_ns=gen_ns,
    )
    if args.out is not None:
        write_manifest_atomic(manifest, args.out)
    else:
        print(json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
