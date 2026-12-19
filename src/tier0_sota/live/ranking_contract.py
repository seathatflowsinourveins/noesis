"""Shared ranking contract of the scanner, the publisher and the reader (Item 400 Stage 1).

One importable gate for what a ranking scan may be used for: who produced it (release
digest), how old it provably is (source-stamped clock evidence), which bars are attributably
closed, whether calibration evidence qualifies a side, and which symbols are disarmed.

Every function here is pure except the two ``capture_*`` helpers, which read the host clock,
and ``verify_release_code_digest``, which reads the release files. Nothing reads a market
data lake, a calibration artifact on disk or a broker. Absent or unproven evidence always
yields an unavailable or abstaining result, never a default that passes.
"""

from __future__ import annotations

import hashlib
import json
import re
import time
from collections.abc import Mapping, Sequence
from dataclasses import asdict
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal, InvalidOperation
from functools import lru_cache
from pathlib import Path
from typing import Any, Final, Literal
from zoneinfo import ZoneInfo

import pandas_market_calendars as mcal
from pydantic import BaseModel, ConfigDict, Field, field_validator
from pydantic.dataclasses import dataclass

from tier0_sota import risk as _risk
from tier0_sota.live.stage_manifest import (
    GRAND_RANKING_ROW_COLLECTION_KEYS,
    SCAN_CODE_DIGEST_FIELD,
    SCAN_ROW_COLLECTION_KEYS,
    is_valid_sha256_hex,
    resolve_release_digest,
    resolve_running_code_digest,
)

RANKING_CONTRACT_VERSION: Final[str] = "tier0.ranking-contract.v1"
GRAND_MARKET_RANKING_SCHEMA: Final[str] = "tier0.grand-market-ranking.v1"
WHOLE_MARKET_MOVERS_SCHEMA: Final[str] = "tier0.whole-market-movers.v2"
RISK_KERNEL_SHA256: Final[str] = "ad8071dcd4196c4c529c02107114ebfdda6692bc9d7c220031f1b19ea3e4d847"
SOURCE_FRESHNESS_CEILING_SECONDS: Final[int] = 180
PUBLICATION_FRESHNESS_CEILING_SECONDS: Final[int] = 60
SOURCE_FRESHNESS_CEILING_US: Final[int] = 180_000_000
PUBLICATION_FRESHNESS_CEILING_US: Final[int] = 60_000_000

MTF_TIMEFRAME_SLOTS: Final[tuple[str, ...]] = ("1m", "5m", "15m", "1h", "1D")
INTRADAY_TIMEFRAME_SLOTS: Final[tuple[str, ...]] = ("1m", "5m", "15m", "1h")
DAILY_TIMEFRAME_SLOT: Final[str] = "1D"
_INTRADAY_SECONDS: Final[dict[str, int]] = {"1m": 60, "5m": 300, "15m": 900, "1h": 3600}
VALID_VOTES: Final[tuple[int, ...]] = (1, 0, -1)
VOTE_LABEL_TO_INT: Final[dict[str, int]] = {"LONG": 1, "NEUTRAL": 0, "SHORT": -1}
VOTE_INT_TO_LABEL: Final[dict[int, str]] = {1: "LONG", 0: "NEUTRAL", -1: "SHORT"}
CALIBRATION_SIDES: Final[tuple[str, ...]] = ("LONG", "SHORT")
_SIDE_DIRECTION: Final[dict[str, int]] = {"LONG": 1, "SHORT": -1}

UNAVAILABLE_MISSING: Final[str] = "UNAVAILABLE_MISSING"
UNAVAILABLE_STALE: Final[str] = "UNAVAILABLE_STALE"
UNAVAILABLE_INVALID: Final[str] = "UNAVAILABLE_INVALID"
UNAVAILABLE_DIGEST_MISMATCH: Final[str] = "UNAVAILABLE_DIGEST_MISMATCH"
UNAVAILABLE_PUBLISHER_DIGEST_MISMATCH: Final[str] = "UNAVAILABLE_PUBLISHER_DIGEST_MISMATCH"
UNAVAILABLE_CLOCK_UNVERIFIED: Final[str] = "UNAVAILABLE_CLOCK_UNVERIFIED"
RANKING_STATUS_CURRENT: Final[str] = "CURRENT"
FRESHNESS_AVAILABLE: Final[str] = "AVAILABLE"

CALIBRATION_EVIDENCE_NOT_SUPPLIED: Final[str] = "CALIBRATION_EVIDENCE_NOT_SUPPLIED"
CALIBRATION_EVIDENCE_INVALID: Final[str] = "CALIBRATION_EVIDENCE_INVALID"
NO_QUALIFYING_ENTRY_RULE: Final[str] = "NO_QUALIFYING_ENTRY_RULE"
CALIBRATION_QUALIFIED: Final[str] = "QUALIFIED"
CALIBRATION_NOT_QUALIFIED: Final[str] = "NOT_QUALIFIED"
CALIBRATION_UNAVAILABLE: Final[str] = "UNAVAILABLE"
CALIBRATION_AVAILABLE: Final[str] = "AVAILABLE"

BAR_STATE_CLOSED: Final[str] = "CLOSED"
BAR_STATE_FORMING: Final[str] = "FORMING"
BAR_STATE_UNAVAILABLE: Final[str] = "UNAVAILABLE"
BAR_STATE_PENDING: Final[str] = "PENDING"
SOURCE_BAR_CLOSE_NOT_PUBLISHED: Final[str] = "SOURCE_BAR_CLOSE_NOT_PUBLISHED"
SOURCE_BAR_FORMING: Final[str] = "SOURCE_BAR_FORMING"
SOURCE_BAR_CLOSE_INVALID: Final[str] = "SOURCE_BAR_CLOSE_INVALID"
SOURCE_VOTE_MISSING: Final[str] = "SOURCE_VOTE_MISSING"
SOURCE_BAR_FINALITY_NOT_ATTESTED: Final[str] = "SOURCE_BAR_FINALITY_NOT_ATTESTED"
SOURCE_PRIOR_SESSION_NOT_PUBLISHED: Final[str] = "SOURCE_PRIOR_SESSION_NOT_PUBLISHED"
SOURCE_PRIOR_CLOSE_FALLBACK_USED: Final[str] = "SOURCE_PRIOR_CLOSE_FALLBACK_USED"
DEPENDS_ON_1M_UNAVAILABLE: Final[str] = "DEPENDS_ON_1M_UNAVAILABLE"
INTRADAY_BAR_REASONS: Final[tuple[str, ...]] = (
    SOURCE_BAR_CLOSE_NOT_PUBLISHED,
    SOURCE_BAR_FORMING,
    SOURCE_BAR_CLOSE_INVALID,
    SOURCE_VOTE_MISSING,
    SOURCE_BAR_FINALITY_NOT_ATTESTED,
)
DAILY_BAR_REASONS: Final[tuple[str, ...]] = (
    SOURCE_PRIOR_SESSION_NOT_PUBLISHED,
    SOURCE_PRIOR_CLOSE_FALLBACK_USED,
    SOURCE_BAR_CLOSE_INVALID,
    SOURCE_VOTE_MISSING,
    DEPENDS_ON_1M_UNAVAILABLE,
)
MALFORMED_SYMBOL_IDENTITY: Final[str] = "MALFORMED_SYMBOL_IDENTITY"

OFFSET_MODE_SAME_TIMEBASE: Final[str] = "same_timebase"
OFFSET_MODE_ABSOLUTE_BOUND: Final[str] = "absolute_bound"
OFFSET_MODE_SIGNED_INTERVAL: Final[str] = "signed_offset_interval"
OFFSET_MODE_MIDPOINT_RADIUS: Final[str] = "corrected_midpoint_radius"
OFFSET_MODE_UNVERIFIED: Final[str] = "unverified"
SAME_BOOT_BOUND_PROVENANCE: Final[str] = "same-boot-continuous-boottime"
BOUND_KIND_SAME_BOOT_BOOTTIME: Final[str] = "SAME_BOOT_BOOTTIME"
BOUND_KIND_PAIRED_TWO_WAY_EXCHANGE: Final[str] = "PAIRED_TWO_WAY_EXCHANGE"
BOUND_KIND_SYMMETRIC_MEASURED_BOUND: Final[str] = "SYMMETRIC_MEASURED_BOUND"
BOUND_KIND_ONE_WAY_TIMESTAMP: Final[str] = "ONE_WAY_TIMESTAMP"
_ACCEPTED_BOUND_EVIDENCE_KINDS: Final[frozenset[str]] = frozenset(
    {
        BOUND_KIND_SAME_BOOT_BOOTTIME,
        BOUND_KIND_PAIRED_TWO_WAY_EXCHANGE,
        BOUND_KIND_SYMMETRIC_MEASURED_BOUND,
    }
)
# Feeds the scanner itself reads from a broker or a regulator; a display platform is not one.
PERMITTED_MARKET_DATA_FEEDS: Final[frozenset[str]] = frozenset(
    {"sip", "boats", "iex", "overnight", "delayed_sip"}
)
PERMITTED_FEED_SOURCE_PREFIXES: Final[tuple[str, ...]] = ("alpaca_", "finra_", "ibkr_")
_PROHIBITED_FEED_ORIGIN_MARKS: Final[tuple[str, ...]] = ("tradingview", "tv_", "tv:")
_PRIMARY_EQUITY_SOURCES_BY_FEED: Final[dict[str, frozenset[str]]] = {
    "sip": frozenset({"alpaca_sip"}),
    "boats": frozenset({"alpaca_boats"}),
    "iex": frozenset({"alpaca_iex"}),
    "overnight": frozenset({"alpaca_overnight", "alpaca_boats", "ibkr_overnight"}),
    "delayed_sip": frozenset({"alpaca_delayed_sip", "alpaca_sip"}),
}
_SUPPLEMENTAL_FEED_SOURCES: Final[frozenset[str]] = frozenset(
    {
        "finra_trf_exchange_d",
        "alpaca_opra_options",
        "alpaca_news_fiscal_ai",
        "alpaca_corporate_actions",
        "alpaca_screener",
        "ibkr_paper_4002",
    }
)
_RECOGNIZED_FEED_SOURCES: Final[frozenset[str]] = (
    frozenset().union(*_PRIMARY_EQUITY_SOURCES_BY_FEED.values()) | _SUPPLEMENTAL_FEED_SOURCES
)
_READER_VALIDITY_CLOCKS: Final[frozenset[str]] = frozenset({"reader_wall_utc", "observer_wall_utc"})
_PRODUCER_VALIDITY_CLOCKS: Final[frozenset[str]] = frozenset({"producer_wall_utc"})
_SUPPORTED_VALIDITY_CLOCKS: Final[frozenset[str]] = (
    _READER_VALIDITY_CLOCKS | _PRODUCER_VALIDITY_CLOCKS
)
TV_ALERT_EVENT_ID_PREFIX: Final[str] = "tier0.tv-alert-event.v1"

# Typed primitives are Pydantic v2 dataclasses: frozen, and strict so nothing is coerced.
_STRICT_FROZEN: Final[ConfigDict] = ConfigDict(strict=True, extra="forbid")
_LINUX_BOOT_ID_PATH: Final[Path] = Path("/proc/sys/kernel/random/boot_id")
_EPOCH: Final[datetime] = datetime(1970, 1, 1, tzinfo=UTC)
_ONE_US: Final[timedelta] = timedelta(microseconds=1)
_MAX_SOURCE_REF_CHARS: Final[int] = 128
_SESSION_DATE_RE: Final[re.Pattern[str]] = re.compile(r"\d{4}-\d{2}-\d{2}")
_EVIDENCE_ID_RE: Final[re.Pattern[str]] = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:/-]{0,127}")
# What a producer may not name as the source of a bar's finality: the scanner asserting it
# about itself, a quote time floored to a bar boundary, or a relabelled observation.
_UNATTRIBUTABLE_FINALITY_SOURCES: Final[frozenset[str]] = frozenset(
    {"", "self_asserted", "floored_quote", "relabelled", "relabeled", "unattested"}
)
# A host name, a UTC spelling or a synchronisation setting is not a measurement of a bound.
_NON_MEASUREMENT_PROVENANCE: Final[frozenset[str]] = frozenset(
    {
        "assumed",
        "chrony",
        "chronyd",
        "host",
        "host_name",
        "hostname",
        "none",
        "ntp",
        "ntp_enabled",
        "ntp_synchronized",
        "same_host",
        "self_asserted",
        "sync_config",
        "synchronization_setting",
        "synchronisation_setting",
        "systemd_timesyncd",
        "timedatectl",
        "timesyncd",
        "timezone",
        "unknown",
        "utc",
        "utc_format",
        "utc_string",
    }
)


# --------------------------------------------------------------------------------------
# Small strict parsers
# --------------------------------------------------------------------------------------


@lru_cache(maxsize=8192)
def _parse_utc_text(raw: str) -> datetime | None:
    try:
        parsed = datetime.fromisoformat(raw)
    except ValueError:
        return None
    if parsed.tzinfo is None or parsed.utcoffset() != timedelta(0):
        return None
    return parsed.astimezone(UTC)


def _parse_utc_instant(raw: Any) -> datetime | None:
    """A strict ISO-8601 UTC instant, or None for anything naive, offset or malformed."""
    if not isinstance(raw, str) or not raw or raw != raw.strip():
        return None
    return _parse_utc_text(raw)


def _instant_us(instant: datetime) -> int:
    return (instant - _EPOCH) // _ONE_US


def _parse_session_date(raw: Any) -> date | None:
    if not isinstance(raw, str) or _SESSION_DATE_RE.fullmatch(raw) is None:
        return None
    try:
        return date.fromisoformat(raw)
    except ValueError:
        return None


def _nonneg_int(raw: Any) -> int | None:
    """A whole number of at least zero; bool, float and text are not one."""
    if isinstance(raw, bool) or not isinstance(raw, int) or raw < 0:
        return None
    return raw


def _plain_int(raw: Any) -> int | None:
    if isinstance(raw, bool) or not isinstance(raw, int):
        return None
    return raw


def _nonblank_text(raw: Any) -> str | None:
    if not isinstance(raw, str) or not raw.strip():
        return None
    return raw.strip()


def _diagnostic_text(raw: Any) -> str | None:
    if raw is None:
        return None
    return raw if isinstance(raw, str) else repr(raw)


def normalize_vote(raw: Any) -> int | None:
    """A vote as ``1`` (LONG), ``0`` (NEUTRAL) or ``-1`` (SHORT); None for anything else."""
    if isinstance(raw, bool):
        return None
    if isinstance(raw, int):
        return raw if raw in VALID_VOTES else None
    if isinstance(raw, str):
        return VOTE_LABEL_TO_INT.get(raw.strip().upper())
    return None


def build_scan_id(generated_at_utc: str, scan_code_digest: str) -> str:
    """The identity of one scan as a producer names it when attesting a bar for that scan."""
    return f"{scan_code_digest}@{generated_at_utc}"


def compute_tv_alert_event_id(
    *,
    alert_type: str,
    symbol: str,
    side: str,
    bar_timeframe: str,
    bar_close_utc_ms: int,
    event_disposition: str,
) -> str:
    """The six-part TV alert event ID: lowercase SHA-256 over the pipe-joined parts."""
    for name, value in (
        ("alert_type", alert_type),
        ("symbol", symbol),
        ("side", side),
        ("bar_timeframe", bar_timeframe),
        ("event_disposition", event_disposition),
    ):
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{name} must be a non-blank string")
    if _nonneg_int(bar_close_utc_ms) is None:
        raise ValueError("bar_close_utc_ms must be a non-negative integer")
    text = (
        f"{TV_ALERT_EVENT_ID_PREFIX}|{alert_type}|{symbol}|{side}|{bar_timeframe}"
        f"|{int(bar_close_utc_ms)}|{event_disposition}"
    )
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


# --------------------------------------------------------------------------------------
# Source-stamped clock evidence
# --------------------------------------------------------------------------------------


@dataclass(frozen=True, config=_STRICT_FROZEN)
class ClockObservation:
    """One reading of a clock: wall time paired with the boot's continuous elapsed time.

    ``timebase_id`` is set only when both the boot identity and the boot-time reading are
    present. An observation without it proves nothing about another observation's clock.
    """

    wall_utc: str | None
    wall_ns: int | None
    boot_id: str | None
    boottime_ns: int | None
    monotonic_ns: int | None
    clock_resolution_us: int | None
    timebase_id: str | None
    relative_error_bound_us: int | None = None
    bound_provenance: str | None = None
    bound_measured_at_utc: str | None = None
    bound_valid_for_seconds: int | None = None
    bound_expires_at_utc: str | None = None
    host_clock_read: bool = False

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, config=_STRICT_FROZEN)
class ClockOffsetEvidence:
    """A measured relation between the producer's wall clock and the reader's.

    The offset is producer wall minus reader wall, as an interval ``[offset_lo_us,
    offset_hi_us]`` or as ``offset_midpoint_us`` with ``residual_radius_us``; a symmetric
    measured bound carries no offset and qualifies the caller's absolute bound instead.
    ``includes_drift_and_resolution`` says whether the offset already contains drift and
    resolution: when it does, ``drift_resolution_us`` must be absent or zero so nothing is
    counted twice, and when it does not, ``drift_resolution_us`` must be stated. The bound
    holds on ``[bound_valid_from_utc, bound_valid_until_utc]``, and both compared instants
    must lie inside it. The optional exchange points pair a wall reading with the boot-time
    reading of the same side at the measurement, so a stepped wall clock is detected.
    """

    bound_evidence_kind: str
    bound_provenance: str
    measurement_start_utc: str
    measurement_end_utc: str
    bound_valid_from_utc: str
    bound_valid_until_utc: str
    bound_validity_clock: str
    includes_drift_and_resolution: bool
    bound_record_sha256: str | None = None
    offset_lo_us: int | None = None
    offset_hi_us: int | None = None
    offset_midpoint_us: int | None = None
    residual_radius_us: int | None = None
    drift_resolution_us: int | None = None
    producer_exchange_wall_utc: str | None = None
    producer_exchange_boottime_ns: int | None = None
    producer_exchange_boot_id: str | None = None
    observer_exchange_wall_utc: str | None = None
    observer_exchange_boottime_ns: int | None = None
    observer_exchange_boot_id: str | None = None
    continuity_tolerance_us: int | None = None

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def _read_host_boot_id() -> str | None:
    try:
        text = _LINUX_BOOT_ID_PATH.read_text(encoding="ascii").strip()
    except (OSError, ValueError):
        return None
    return text or None


def _resolution_us(clock_id: int | None) -> int:
    """A clock's resolution in whole microseconds, rounded outward and never below one."""
    seconds: float | None = None
    if clock_id is not None and hasattr(time, "clock_getres"):
        try:
            seconds = time.clock_getres(clock_id)
        except OSError:
            seconds = None
    if seconds is None:
        try:
            seconds = float(time.get_clock_info("time").resolution)
        except (OSError, ValueError):
            return 1
    whole = int(seconds * 1_000_000)
    return max(1, whole + (1 if whole < seconds * 1_000_000 else 0))


def _read_host_clock() -> tuple[int, int | None, int, int]:
    """One paired host reading: wall ns, boot-time ns (or None), monotonic ns, resolution.

    The wall reading sits between two boot-time readings; the earlier one is reported and
    the width of the bracket is added to the resolution, so the pairing error is inside it.
    """
    boottime_clock = getattr(time, "CLOCK_BOOTTIME", None)
    first: int | None = None
    bracket_ns = 0
    if boottime_clock is not None and hasattr(time, "clock_gettime_ns"):
        try:
            first = time.clock_gettime_ns(boottime_clock)
        except OSError:
            first = None
    wall_ns = time.time_ns()
    if boottime_clock is not None and first is not None and hasattr(time, "clock_gettime_ns"):
        bracket_ns = max(0, time.clock_gettime_ns(boottime_clock) - first)
    monotonic_ns = time.monotonic_ns()
    realtime_clock = getattr(time, "CLOCK_REALTIME", None)
    resolution_us = _resolution_us(realtime_clock)
    if boottime_clock is not None and first is not None:
        resolution_us = max(resolution_us, _resolution_us(boottime_clock))
    resolution_us += -(-bracket_ns // 1000)
    return wall_ns, first, monotonic_ns, resolution_us


def _observe_clock(
    *,
    wall_utc: str | None,
    boot_id: str | None,
    boottime_ns: int | None,
    monotonic_ns: int | None,
    clock_resolution_us: int | None,
    relative_error_bound_us: int | None,
    bound_provenance: str | None,
    bound_measured_at_utc: str | None,
    bound_valid_for_seconds: int | None,
    bound_expires_at_utc: str | None,
    read_host_clock: bool,
) -> ClockObservation:
    wall_ns: int | None = None
    if read_host_clock:
        host_wall_ns, host_boottime, host_monotonic, host_resolution = _read_host_clock()
        if wall_utc is None:
            wall_ns = host_wall_ns
            # Always six fractional digits, also on an exact whole second.
            wall_utc = (_EPOCH + timedelta(microseconds=host_wall_ns // 1000)).isoformat(
                timespec="microseconds"
            )
        boot_id = _read_host_boot_id() if boot_id is None else boot_id
        boottime_ns = host_boottime if boottime_ns is None else boottime_ns
        monotonic_ns = host_monotonic if monotonic_ns is None else monotonic_ns
        clock_resolution_us = (
            host_resolution if clock_resolution_us is None else clock_resolution_us
        )
    if wall_ns is None:
        supplied = _parse_utc_instant(wall_utc)
        wall_ns = _instant_us(supplied) * 1000 if supplied is not None else None
    boot_text = _nonblank_text(boot_id)
    timebase_id = (
        f"linux-boottime:{boot_text}"
        if boot_text is not None and _nonneg_int(boottime_ns) is not None
        else None
    )
    return ClockObservation(
        wall_utc=wall_utc,
        wall_ns=wall_ns,
        boot_id=boot_text,
        boottime_ns=boottime_ns,
        monotonic_ns=monotonic_ns,
        clock_resolution_us=clock_resolution_us,
        timebase_id=timebase_id,
        relative_error_bound_us=relative_error_bound_us,
        bound_provenance=bound_provenance,
        bound_measured_at_utc=bound_measured_at_utc,
        bound_valid_for_seconds=bound_valid_for_seconds,
        bound_expires_at_utc=bound_expires_at_utc,
        host_clock_read=bool(read_host_clock),
    )


def capture_scan_clock_evidence(
    *,
    generated_at_utc: str,
    scan_code_digest: str,
    wall_utc: str | None = None,
    boot_id: str | None = None,
    boottime_ns: int | None = None,
    monotonic_ns: int | None = None,
    clock_resolution_us: int | None = None,
    relative_error_bound_us: int | None = None,
    bound_provenance: str | None = None,
    bound_measured_at_utc: str | None = None,
    bound_valid_for_seconds: int | None = None,
    bound_expires_at_utc: str | None = None,
    read_host_clock: bool = True,
) -> dict[str, Any]:
    """Clock evidence of one scan, bound to its ``(generated_at_utc, scan_code_digest)``.

    With ``read_host_clock`` (the default) every reading that is not supplied is taken from
    this host now: the boot identity, ``CLOCK_BOOTTIME``, the monotonic clock, wall time and
    the clock resolution. Pass ``read_host_clock=False`` when ``generated_at_utc`` was handed
    in from elsewhere rather than read from this clock at this moment: the evidence then
    carries no readings, has no ``timebase_id`` and proves no age. A relative-error bound is
    stored only as given; none is ever derived from a host name, a UTC spelling or a
    synchronisation setting.
    """
    if not isinstance(generated_at_utc, str) or not generated_at_utc:
        raise ValueError("generated_at_utc must be a non-empty string")
    if not is_valid_sha256_hex(scan_code_digest):
        raise ValueError("scan_code_digest must be a 64-char lowercase SHA-256 hex digest")
    observation = _observe_clock(
        wall_utc=wall_utc,
        boot_id=boot_id,
        boottime_ns=boottime_ns,
        monotonic_ns=monotonic_ns,
        clock_resolution_us=clock_resolution_us,
        relative_error_bound_us=relative_error_bound_us,
        bound_provenance=bound_provenance,
        bound_measured_at_utc=bound_measured_at_utc,
        bound_valid_for_seconds=bound_valid_for_seconds,
        bound_expires_at_utc=bound_expires_at_utc,
        read_host_clock=read_host_clock,
    )
    return {
        "generated_at_utc": generated_at_utc,
        SCAN_CODE_DIGEST_FIELD: scan_code_digest,
        **observation.as_dict(),
    }


def capture_observer_clock_evidence(
    *,
    observer_id: str | None = None,
    wall_utc: str | None = None,
    boot_id: str | None = None,
    boottime_ns: int | None = None,
    monotonic_ns: int | None = None,
    clock_resolution_us: int | None = None,
    relative_error_bound_us: int | None = None,
    bound_provenance: str | None = None,
    bound_measured_at_utc: str | None = None,
    bound_valid_for_seconds: int | None = None,
    bound_expires_at_utc: str | None = None,
    read_host_clock: bool = True,
) -> dict[str, Any]:
    """Clock evidence of an observer (publisher or reader) for its own observation instant.

    It is not bound to a scan and uses the same host readings as
    ``capture_scan_clock_evidence``.
    """
    observation = _observe_clock(
        wall_utc=wall_utc,
        boot_id=boot_id,
        boottime_ns=boottime_ns,
        monotonic_ns=monotonic_ns,
        clock_resolution_us=clock_resolution_us,
        relative_error_bound_us=relative_error_bound_us,
        bound_provenance=bound_provenance,
        bound_measured_at_utc=bound_measured_at_utc,
        bound_valid_for_seconds=bound_valid_for_seconds,
        bound_expires_at_utc=bound_expires_at_utc,
        read_host_clock=read_host_clock,
    )
    return {"observer_id": observer_id, **observation.as_dict()}


def _provenance_is_measurement(raw: Any) -> bool:
    """A named paired or two-way measurement; not a host name, a setting or a one-way stamp."""
    text = _nonblank_text(raw)
    if text is None:
        return False
    norm = re.sub(r"[\s\-]+", "_", text.lower())
    if norm in _NON_MEASUREMENT_PROVENANCE:
        return False
    return "one_way" not in norm and "oneway" not in norm


def _bound_window_covers(
    measured_raw: Any,
    valid_for_seconds: Any,
    expires_raw: Any,
    instant: datetime,
) -> bool:
    """Whether an endpoint's bound was measured at or before the instant and still holds."""
    measured = _parse_utc_instant(measured_raw)
    if measured is None:
        return False
    expiries: list[datetime] = []
    if valid_for_seconds is not None:
        seconds = _nonneg_int(valid_for_seconds)
        if seconds is None or seconds == 0:
            return False
        try:
            expiry = measured + timedelta(seconds=seconds)
        except (OverflowError, ValueError):
            return False
        expiries.append(expiry)
    if expires_raw is not None:
        expires = _parse_utc_instant(expires_raw)
        if expires is None:
            return False
        expiries.append(expires)
    return bool(expiries) and measured <= instant < min(expiries)


def _endpoint_bound(clock: Mapping[str, Any], instant: datetime) -> tuple[int | None, bool]:
    """An endpoint's own error bound for a cross-clock comparison: (bound or None, usable)."""
    raw = clock.get("relative_error_bound_us")
    if raw is None:
        return None, True
    bound = _nonneg_int(raw)
    usable = (
        bound is not None
        and _provenance_is_measurement(clock.get("bound_provenance"))
        and _bound_window_covers(
            clock.get("bound_measured_at_utc"),
            clock.get("bound_valid_for_seconds"),
            clock.get("bound_expires_at_utc"),
            instant,
        )
    )
    return bound, usable


def _clock_wall_ns(clock: Mapping[str, Any], wall_at: datetime) -> int | None:
    """The wall reading in nanoseconds; None when ``wall_ns`` contradicts ``wall_utc``."""
    wall_us = _instant_us(wall_at)
    raw = clock.get("wall_ns")
    if raw is None:
        return wall_us * 1000
    wall_ns = _nonneg_int(raw)
    if wall_ns is None or wall_ns // 1000 != wall_us:
        return None
    return wall_ns


def _wall_continuity_discrepancy_us(
    evidence: Mapping[str, Any],
    side: str,
    clock: Mapping[str, Any],
    clock_wall_ns: int | None,
) -> int | None:
    """Observed wall-versus-boottime discrepancy in whole microseconds, or None if unverified.

    With no exchange point for the side, returns ``0`` (nothing to check). With one, the
    side's own observation must share its boot and carry a boot-time reading, and wall
    elapsed must equal boot-time elapsed within ``continuity_tolerance_us``: a stepped wall
    clock fails. Otherwise the observed ``|delta_wall - delta_boottime|`` discrepancy is
    rounded outward conservatively to whole microseconds so it is folded into the enclosing
    age interval.
    """
    wall_raw = evidence.get(f"{side}_exchange_wall_utc")
    boottime_raw = evidence.get(f"{side}_exchange_boottime_ns")
    boot_raw = evidence.get(f"{side}_exchange_boot_id")
    if wall_raw is None and boottime_raw is None and boot_raw is None:
        return 0
    exchange_at = _parse_utc_instant(wall_raw)
    exchange_boottime = _nonneg_int(boottime_raw)
    exchange_boot = _nonblank_text(boot_raw)
    tolerance_us = _nonneg_int(evidence.get("continuity_tolerance_us"))
    clock_boottime = _nonneg_int(clock.get("boottime_ns"))
    if (
        exchange_at is None
        or exchange_boottime is None
        or exchange_boot is None
        or tolerance_us is None
        or clock_boottime is None
        or clock_wall_ns is None
        or _nonblank_text(clock.get("boot_id")) != exchange_boot
    ):
        return None
    wall_elapsed_ns = clock_wall_ns - _instant_us(exchange_at) * 1000
    discrepancy_ns = abs(wall_elapsed_ns - (clock_boottime - exchange_boottime))
    if discrepancy_ns > tolerance_us * 1000:
        return None
    return -(-discrepancy_ns // 1000)


def evaluate_clock_freshness(
    produced_clock: Mapping[str, Any] | None,
    observed_clock: Mapping[str, Any] | None,
    *,
    ceiling_seconds: int = SOURCE_FRESHNESS_CEILING_SECONDS,
    explicit_relative_error_bound_us: int | None = None,
    bound_provenance: str | None = None,
    offset_evidence: ClockOffsetEvidence | Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Whether what was produced is provably fresh at the observation, in whole microseconds.

    The two instants are the producer's label (``generated_at_utc``, else its wall reading)
    and the observer's wall reading. Their difference is taken in nanoseconds, and the age
    interval is rounded outward: the lower bound down, the upper bound up. It is built in
    one of four ways:

    * ``same_timebase``: both observations name the same boot and timebase and carry a
      boot-time reading. The age is the boot-time elapsed plus the gap between the producer's
      label and its own capture; the bound is both clock resolutions, that gap, any
      divergence between wall and boot-time elapsed (a stepped wall clock) and any bounds
      supplied on top.
    * ``absolute_bound``: ``[a - d, a + d]`` around the raw wall age ``a``. ``d`` sums the
      producer's and the observer's own measured bounds, the explicit relative bound, the
      clock resolutions and stated drift.
    * ``signed_offset_interval``: ``[a + offset_lo - drift, a + offset_hi + drift]`` for a
      measured producer-minus-reader offset interval.
    * ``corrected_midpoint_radius``: the same interval given as a midpoint and a radius.

    Outside the same timebase a bound must be measured: an endpoint's own bound needs its
    provenance, when it was measured and how long it holds; an explicit bound or an offset
    needs ``offset_evidence`` of a two-way or symmetric measured kind with its record digest
    and a validity span that contains both instants. That span is compared with the two
    instants only, never with the time of evaluation, so a receipt checked later keeps its
    verdict. A one-way timestamp, an unknown kind or a zero-width cross-clock bound is
    ``UNAVAILABLE_CLOCK_UNVERIFIED``.

    Verdicts come from the interval alone: ``upper < 0`` is ``UNAVAILABLE_INVALID`` (proven
    future), ``lower >= ceiling`` is ``UNAVAILABLE_STALE`` (proven expired), ``lower >= 0 and
    upper < ceiling`` is ``AVAILABLE``, and an interval that crosses either edge is
    ``UNAVAILABLE_CLOCK_UNVERIFIED``. ``[observed_age_us - bound_us, observed_age_us +
    bound_us]`` always encloses the interval.
    """
    ceiling = _nonneg_int(ceiling_seconds)
    if ceiling is None or ceiling == 0:
        raise ValueError("ceiling_seconds must be a positive integer")
    ceiling_us = ceiling * 1_000_000
    result: dict[str, Any] = {
        "available": False,
        "verdict": UNAVAILABLE_CLOCK_UNVERIFIED,
        "reason": UNAVAILABLE_CLOCK_UNVERIFIED,
        "unavailable_reason": UNAVAILABLE_CLOCK_UNVERIFIED,
        "observed_age_us": None,
        "bound_us": None,
        "lower_bound_us": None,
        "upper_bound_us": None,
        "ceiling_us": ceiling_us,
        "same_timebase": False,
        "bound_provenance": None,
        "produced_timebase_id": None,
        "observed_timebase_id": None,
        "local_clock_name": "wall_utc",
        "offset_convention": "producer_wall_minus_reader_wall",
        "produced_wall_utc": None,
        "observed_wall_utc": None,
        "produced_local_us": None,
        "observed_local_us": None,
        "raw_age_us": None,
        "offset_mode": OFFSET_MODE_UNVERIFIED,
        "offset_lo_us": None,
        "offset_hi_us": None,
        "offset_midpoint_us": None,
        "residual_radius_us": None,
        "drift_resolution_us": None,
        "includes_drift_and_resolution": None,
        "bound_evidence_kind": None,
        "bound_record_sha256": None,
        "bound_measured_at_utc": None,
        "bound_valid_for_seconds": None,
        "bound_valid_from_utc": None,
        "bound_valid_until_utc": None,
    }

    def _fail(reason: str) -> dict[str, Any]:
        result.update(available=False, verdict=reason, reason=reason, unavailable_reason=reason)
        return result

    def _decide(lower_ns: int, upper_ns: int) -> dict[str, Any]:
        lower_us = lower_ns // 1000
        upper_us = -(-upper_ns // 1000)
        age_us = (lower_us + upper_us) // 2
        result.update(
            observed_age_us=age_us,
            bound_us=max(age_us - lower_us, upper_us - age_us),
            lower_bound_us=lower_us,
            upper_bound_us=upper_us,
        )
        if upper_us < 0:
            return _fail(UNAVAILABLE_INVALID)
        if lower_us >= ceiling_us:
            return _fail(UNAVAILABLE_STALE)
        if lower_us >= 0 and upper_us < ceiling_us:
            result.update(
                available=True, verdict=FRESHNESS_AVAILABLE, reason=None, unavailable_reason=None
            )
            return result
        return _fail(UNAVAILABLE_CLOCK_UNVERIFIED)

    if not isinstance(produced_clock, Mapping) or not isinstance(observed_clock, Mapping):
        return _fail(UNAVAILABLE_CLOCK_UNVERIFIED)
    produced_timebase = _nonblank_text(produced_clock.get("timebase_id"))
    observed_timebase = _nonblank_text(observed_clock.get("timebase_id"))
    result.update(produced_timebase_id=produced_timebase, observed_timebase_id=observed_timebase)

    label_raw = produced_clock.get("generated_at_utc")
    capture_raw = produced_clock.get("wall_utc")
    observed_raw = observed_clock.get("wall_utc")
    if (label_raw is None and capture_raw is None) or observed_raw is None:
        return _fail(UNAVAILABLE_MISSING)
    label_at = _parse_utc_instant(label_raw) if label_raw is not None else None
    capture_at = _parse_utc_instant(capture_raw) if capture_raw is not None else None
    observed_at = _parse_utc_instant(observed_raw)
    capture_ns = _clock_wall_ns(produced_clock, capture_at) if capture_at is not None else None
    observed_ns = _clock_wall_ns(observed_clock, observed_at) if observed_at is not None else None
    if (
        (label_raw is not None and label_at is None)
        or (capture_raw is not None and capture_ns is None)
        or observed_at is None
        or observed_ns is None
    ):
        return _fail(UNAVAILABLE_INVALID)
    event_at = label_at if label_at is not None else capture_at
    event_ns = _instant_us(label_at) * 1000 if label_at is not None else capture_ns
    if event_at is None or event_ns is None:
        return _fail(UNAVAILABLE_INVALID)
    raw_diff_ns = observed_ns - event_ns
    result.update(
        produced_wall_utc=event_at.isoformat(),
        observed_wall_utc=observed_at.isoformat(),
        produced_local_us=event_ns // 1000,
        observed_local_us=observed_ns // 1000,
        raw_age_us=raw_diff_ns // 1000,
        observed_age_us=raw_diff_ns // 1000,
    )

    evidence: Mapping[str, Any] | None
    if offset_evidence is None:
        evidence = None
    elif isinstance(offset_evidence, ClockOffsetEvidence):
        evidence = offset_evidence.as_dict()
    elif isinstance(offset_evidence, Mapping):
        evidence = offset_evidence
    else:
        return _fail(UNAVAILABLE_CLOCK_UNVERIFIED)
    kind = evidence.get("bound_evidence_kind") if evidence is not None else None
    if evidence is not None:
        result["bound_evidence_kind"] = kind if isinstance(kind, str) else None
        if not isinstance(kind, str) or kind not in _ACCEPTED_BOUND_EVIDENCE_KINDS:
            # A one-way timestamp or an unknown kind establishes no bound.
            return _fail(UNAVAILABLE_CLOCK_UNVERIFIED)
    explicit_us = 0
    if explicit_relative_error_bound_us is not None:
        explicit = _nonneg_int(explicit_relative_error_bound_us)
        if explicit is None:
            return _fail(UNAVAILABLE_CLOCK_UNVERIFIED)
        explicit_us = explicit

    produced_boot = _nonblank_text(produced_clock.get("boot_id"))
    produced_boottime = _nonneg_int(produced_clock.get("boottime_ns"))
    observed_boottime = _nonneg_int(observed_clock.get("boottime_ns"))
    same_timebase = (
        produced_boot is not None
        and produced_boot == _nonblank_text(observed_clock.get("boot_id"))
        and produced_timebase is not None
        and produced_timebase == observed_timebase == f"linux-boottime:{produced_boot}"
        and produced_boottime is not None
        and observed_boottime is not None
        and capture_ns is not None
    )
    if (
        same_timebase
        and produced_boottime is not None
        and observed_boottime is not None
        and capture_ns is not None
    ):
        result.update(same_timebase=True, offset_mode=OFFSET_MODE_SAME_TIMEBASE)
        elapsed_ns = observed_boottime - produced_boottime
        if elapsed_ns < 0:
            return _fail(UNAVAILABLE_INVALID)
        label_gap_ns = capture_ns - event_ns
        produced_res = _nonneg_int(produced_clock.get("clock_resolution_us"))
        observed_res = _nonneg_int(observed_clock.get("clock_resolution_us"))
        if label_gap_ns < 0 or produced_res is None or observed_res is None:
            # A label later than its own capture, or a reading of unknown resolution.
            return _fail(UNAVAILABLE_CLOCK_UNVERIFIED)
        endpoint_us = 0
        for clock in (produced_clock, observed_clock):
            raw = clock.get("relative_error_bound_us")
            if raw is None:
                continue
            bound = _nonneg_int(raw)
            if bound is None:
                return _fail(UNAVAILABLE_CLOCK_UNVERIFIED)
            endpoint_us += bound
        step_ns = abs((observed_ns - capture_ns) - elapsed_ns)
        age_ns = elapsed_ns + label_gap_ns
        bound_ns = (
            (produced_res + observed_res + endpoint_us + explicit_us) * 1000
            + label_gap_ns
            + step_ns
        )
        result["bound_provenance"] = SAME_BOOT_BOUND_PROVENANCE
        return _decide(age_ns - bound_ns, age_ns + bound_ns)
    if kind == BOUND_KIND_SAME_BOOT_BOOTTIME:
        return _fail(UNAVAILABLE_CLOCK_UNVERIFIED)

    produced_bound, produced_ok = _endpoint_bound(produced_clock, event_at)
    observed_bound, observed_ok = _endpoint_bound(observed_clock, observed_at)
    if not produced_ok or not observed_ok:
        return _fail(UNAVAILABLE_CLOCK_UNVERIFIED)
    endpoint_us = (produced_bound or 0) + (observed_bound or 0)
    resolution_us = (_nonneg_int(produced_clock.get("clock_resolution_us")) or 0) + (
        _nonneg_int(observed_clock.get("clock_resolution_us")) or 0
    )
    has_explicit = explicit_relative_error_bound_us is not None
    provenance_parts: list[str] = [
        text
        for text in (
            _nonblank_text(produced_clock.get("bound_provenance"))
            if produced_bound is not None
            else None,
            _nonblank_text(observed_clock.get("bound_provenance"))
            if observed_bound is not None
            else None,
        )
        if text is not None
    ]

    if evidence is None:
        # No relation between the clocks was measured: only each side's own bound can stand.
        if has_explicit or produced_bound is None or observed_bound is None:
            return _fail(UNAVAILABLE_CLOCK_UNVERIFIED)
        bound_us = endpoint_us + resolution_us
        if bound_us == 0:
            # A zero bound needs demonstrated comparability, which only a shared timebase gives.
            return _fail(UNAVAILABLE_CLOCK_UNVERIFIED)
        result.update(
            offset_mode=OFFSET_MODE_ABSOLUTE_BOUND,
            bound_provenance=" + ".join(dict.fromkeys(provenance_parts)),
        )
        return _decide(raw_diff_ns - bound_us * 1000, raw_diff_ns + bound_us * 1000)

    evidence_provenance = evidence.get("bound_provenance")
    stated_provenance = bound_provenance if bound_provenance is not None else evidence_provenance
    measured_from = _parse_utc_instant(evidence.get("measurement_start_utc"))
    measured_until = _parse_utc_instant(evidence.get("measurement_end_utc"))
    valid_from = _parse_utc_instant(evidence.get("bound_valid_from_utc"))
    valid_until = _parse_utc_instant(evidence.get("bound_valid_until_utc"))
    validity_clock = evidence.get("bound_validity_clock")
    includes = evidence.get("includes_drift_and_resolution")
    drift_raw = evidence.get("drift_resolution_us")
    producer_discrepancy_us = _wall_continuity_discrepancy_us(
        evidence, "producer", produced_clock, capture_ns
    )
    observer_discrepancy_us = _wall_continuity_discrepancy_us(
        evidence, "observer", observed_clock, observed_ns
    )
    if (
        not _provenance_is_measurement(evidence_provenance)
        or not _provenance_is_measurement(stated_provenance)
        or not is_valid_sha256_hex(evidence.get("bound_record_sha256"))
        or measured_from is None
        or measured_until is None
        or measured_from > measured_until
        or valid_from is None
        or valid_until is None
        or valid_from > valid_until
        or not isinstance(validity_clock, str)
        or validity_clock not in _SUPPORTED_VALIDITY_CLOCKS
        or not isinstance(includes, bool)
        or (includes and drift_raw not in (None, 0))
        or (not includes and _nonneg_int(drift_raw) is None)
        or isinstance(drift_raw, bool)
        or producer_discrepancy_us is None
        or observer_discrepancy_us is None
    ):
        return _fail(UNAVAILABLE_CLOCK_UNVERIFIED)
    drift_us = 0 if includes else int(drift_raw or 0)
    continuity_discrepancy_us = producer_discrepancy_us + observer_discrepancy_us
    valid_from_ns = _instant_us(valid_from) * 1000
    valid_until_ns = _instant_us(valid_until) * 1000

    def _validity_span_covers(eff_lo_us: int, eff_hi_us: int) -> bool:
        if validity_clock in _READER_VALIDITY_CLOCKS:
            observer_margin_ns = observer_discrepancy_us * 1000
            reader_in_span = (
                valid_from_ns <= observed_ns - observer_margin_ns
                and observed_ns + observer_margin_ns <= valid_until_ns
            )
            producer_on_reader_lo_ns = event_ns - eff_hi_us * 1000
            producer_on_reader_hi_ns = event_ns - eff_lo_us * 1000
            producer_in_span = (
                valid_from_ns <= producer_on_reader_lo_ns
                and producer_on_reader_hi_ns <= valid_until_ns
            )
            return reader_in_span and producer_in_span
        producer_margin_ns = producer_discrepancy_us * 1000
        producer_in_span = (
            valid_from_ns <= event_ns - producer_margin_ns
            and event_ns + producer_margin_ns <= valid_until_ns
        )
        reader_on_producer_lo_ns = observed_ns + eff_lo_us * 1000
        reader_on_producer_hi_ns = observed_ns + eff_hi_us * 1000
        reader_in_span = (
            valid_from_ns <= reader_on_producer_lo_ns and reader_on_producer_hi_ns <= valid_until_ns
        )
        return producer_in_span and reader_in_span

    has_interval = (
        evidence.get("offset_lo_us") is not None or evidence.get("offset_hi_us") is not None
    )
    has_midpoint = (
        evidence.get("offset_midpoint_us") is not None
        or evidence.get("residual_radius_us") is not None
    )
    if has_interval or has_midpoint:
        if has_interval and has_midpoint:
            return _fail(UNAVAILABLE_CLOCK_UNVERIFIED)
        if has_interval:
            lo = _plain_int(evidence.get("offset_lo_us"))
            hi = _plain_int(evidence.get("offset_hi_us"))
            if lo is None or hi is None or lo > hi:
                return _fail(UNAVAILABLE_CLOCK_UNVERIFIED)
            midpoint = (lo + hi) // 2
            radius = -(-(hi - lo) // 2)
            mode = OFFSET_MODE_SIGNED_INTERVAL
        else:
            mid = _plain_int(evidence.get("offset_midpoint_us"))
            rad = _nonneg_int(evidence.get("residual_radius_us"))
            if mid is None or rad is None:
                return _fail(UNAVAILABLE_CLOCK_UNVERIFIED)
            midpoint, radius = mid, rad
            lo, hi = mid - rad, mid + rad
            mode = OFFSET_MODE_MIDPOINT_RADIUS
        base_widening_us = drift_us + explicit_us + endpoint_us
        if (hi - lo) + base_widening_us == 0:
            return _fail(UNAVAILABLE_CLOCK_UNVERIFIED)
        widening_us = base_widening_us + continuity_discrepancy_us
        eff_lo_us = lo - widening_us
        eff_hi_us = hi + widening_us
        if not _validity_span_covers(eff_lo_us, eff_hi_us):
            return _fail(UNAVAILABLE_CLOCK_UNVERIFIED)
        provenance_parts.insert(0, str(_nonblank_text(stated_provenance)))
        result.update(
            bound_provenance=" + ".join(dict.fromkeys(provenance_parts)),
            bound_record_sha256=evidence.get("bound_record_sha256"),
            bound_measured_at_utc=measured_until.isoformat(),
            bound_valid_for_seconds=(valid_until - valid_from) // timedelta(seconds=1),
            bound_valid_from_utc=valid_from.isoformat(),
            bound_valid_until_utc=valid_until.isoformat(),
            includes_drift_and_resolution=includes,
            drift_resolution_us=drift_us,
            offset_mode=mode,
            offset_lo_us=lo,
            offset_hi_us=hi,
            offset_midpoint_us=midpoint,
            residual_radius_us=radius,
        )
        return _decide(raw_diff_ns + eff_lo_us * 1000, raw_diff_ns + eff_hi_us * 1000)
    if not has_explicit and (produced_bound is None or observed_bound is None):
        return _fail(UNAVAILABLE_CLOCK_UNVERIFIED)
    # A bound that already includes drift and resolution is not widened by them again.
    base_bound_us = endpoint_us + explicit_us + drift_us + (0 if includes else resolution_us)
    if base_bound_us == 0:
        return _fail(UNAVAILABLE_CLOCK_UNVERIFIED)
    bound_us = base_bound_us + continuity_discrepancy_us
    if not _validity_span_covers(-bound_us, bound_us):
        return _fail(UNAVAILABLE_CLOCK_UNVERIFIED)
    provenance_parts.insert(0, str(_nonblank_text(stated_provenance)))
    result.update(
        bound_provenance=" + ".join(dict.fromkeys(provenance_parts)),
        bound_record_sha256=evidence.get("bound_record_sha256"),
        bound_measured_at_utc=measured_until.isoformat(),
        bound_valid_for_seconds=(valid_until - valid_from) // timedelta(seconds=1),
        bound_valid_from_utc=valid_from.isoformat(),
        bound_valid_until_utc=valid_until.isoformat(),
        includes_drift_and_resolution=includes,
        drift_resolution_us=drift_us,
        offset_mode=OFFSET_MODE_ABSOLUTE_BOUND,
    )
    return _decide(raw_diff_ns - bound_us * 1000, raw_diff_ns + bound_us * 1000)


def evaluate_two_stage_freshness(
    *,
    source_clock: Mapping[str, Any] | None,
    publication_clock: Mapping[str, Any] | None,
    reader_clock: Mapping[str, Any] | None,
    source_offset_evidence: ClockOffsetEvidence | Mapping[str, Any] | None = None,
    publication_offset_evidence: ClockOffsetEvidence | Mapping[str, Any] | None = None,
    source_explicit_bound_us: int | None = None,
    publication_explicit_bound_us: int | None = None,
    source_bound_provenance: str | None = None,
    publication_bound_provenance: str | None = None,
) -> dict[str, Any]:
    """Both freshness checks of a read, and the content age they add up to, reported apart.

    The source must be fresh at publication (180 s) and the publication fresh at the complete
    read (60 s). One ``publication_clock`` is the observation of the first check and the
    production of the second, so the two age intervals share that instant and add up to the
    content age. The content age has no ceiling of its own and decides nothing.
    """
    source = evaluate_clock_freshness(
        source_clock,
        publication_clock,
        ceiling_seconds=SOURCE_FRESHNESS_CEILING_SECONDS,
        explicit_relative_error_bound_us=source_explicit_bound_us,
        bound_provenance=source_bound_provenance,
        offset_evidence=source_offset_evidence,
    )
    publication = evaluate_clock_freshness(
        publication_clock,
        reader_clock,
        ceiling_seconds=PUBLICATION_FRESHNESS_CEILING_SECONDS,
        explicit_relative_error_bound_us=publication_explicit_bound_us,
        bound_provenance=publication_bound_provenance,
        offset_evidence=publication_offset_evidence,
    )
    bounds = [
        stage[key]
        for stage in (source, publication)
        for key in ("lower_bound_us", "upper_bound_us")
    ]
    lower = upper = midpoint = None
    if all(isinstance(value, int) for value in bounds):
        lower = bounds[0] + bounds[2]
        upper = bounds[1] + bounds[3]
        midpoint = (lower + upper) // 2
    return {
        "source_freshness": source,
        "publication_freshness": publication,
        "both_available": source["available"] is True and publication["available"] is True,
        "content_age_lower_us": lower,
        "content_age_upper_us": upper,
        "content_age_midpoint_us": midpoint,
    }


# --------------------------------------------------------------------------------------
# Attributable closed bars
# --------------------------------------------------------------------------------------


def _finality_join(
    slot: Mapping[str, Any],
    *,
    symbol: str,
    interval: str,
    close_at: datetime,
    scan_id: str | None,
    close_key: str,
) -> str | None:
    """The source reference of an attributable producer finality receipt, or None.

    The receipt must be affirmative, name a source other than the scanner's own word, and be
    for this symbol, interval, close and scan. Without an expected scan there is no join.
    """
    receipt = slot.get("producer_finality")
    expected_scan = _nonblank_text(scan_id)
    if not isinstance(receipt, Mapping) or expected_scan is None:
        return None
    if receipt.get("attested") is not True:
        return None
    source_raw = receipt.get("finality_source", receipt.get("source_kind"))
    source = (
        re.sub(r"[\s\-]+", "_", source_raw.strip().lower()) if isinstance(source_raw, str) else ""
    )
    if source in _UNATTRIBUTABLE_FINALITY_SOURCES:
        return None
    receipt_symbol = _nonblank_text(receipt.get("symbol"))
    if receipt_symbol is None or receipt_symbol.upper() != symbol:
        return None
    if receipt.get("interval") != interval or receipt.get("scan_id") != expected_scan:
        return None
    receipt_close = _parse_utc_instant(receipt.get(close_key, receipt.get("bar_close_utc")))
    if receipt_close is None or receipt_close != close_at:
        return None
    ref = _nonblank_text(slot.get("source_ref", receipt.get("source_ref")))
    if ref is None or len(ref) > _MAX_SOURCE_REF_CHARS or "\n" in ref or "\r" in ref:
        return None
    return ref


def _intraday_result(
    interval: str,
    *,
    bar_state: str,
    reason: str | None,
    vote: int | None = None,
    source_vote: int | None = None,
    bar_close_utc: str | None = None,
    source_bar_close_utc: str | None = None,
    source_ref: str | None = None,
    finality_attested: bool = False,
    diagnostic_raw_timestamp: str | None = None,
) -> dict[str, Any]:
    return {
        "interval": interval,
        "vote": vote,
        "source_vote": source_vote,
        "bar_state": bar_state,
        "bar_complete": bar_state == BAR_STATE_CLOSED and finality_attested,
        "bar_close_utc": bar_close_utc,
        "source_bar_close_utc": source_bar_close_utc,
        "source_ref": source_ref,
        "finality_attested": finality_attested,
        "reason": reason,
        "diagnostic_raw_timestamp": diagnostic_raw_timestamp,
    }


def evaluate_bar_finality(
    slot: Mapping[str, Any] | None,
    *,
    expected_symbol: str,
    expected_interval: str,
    expected_scan_id: str | None = None,
    as_of_utc: str | None = None,
) -> dict[str, Any]:
    """Decide one intraday bar (1m, 5m, 15m or 1h) on its own evidence.

    A counted ``CLOSED`` bar needs a valid close on the interval's grid that is not after
    ``as_of_utc``, the producer's ``bar_state == "CLOSED"`` and ``bar_complete is True``, and an
    attributable finality receipt for the same symbol, interval, close and scan. A valid
    observed time without that receipt is kept only as ``source_bar_close_utc`` with
    ``SOURCE_BAR_FINALITY_NOT_ATTESTED``; a malformed, off-grid or future time is kept only as
    a raw diagnostic. Without ``as_of_utc`` or ``expected_scan_id`` nothing can be counted.
    """
    if expected_interval not in INTRADAY_TIMEFRAME_SLOTS:
        raise ValueError(
            f"expected_interval must be one of {INTRADAY_TIMEFRAME_SLOTS}; "
            "the 1D slot is decided by evaluate_daily_bar_finality"
        )
    symbol = (_nonblank_text(expected_symbol) or "").upper()
    if not isinstance(slot, Mapping):
        return _intraday_result(
            expected_interval,
            bar_state=BAR_STATE_UNAVAILABLE,
            reason=SOURCE_BAR_CLOSE_NOT_PUBLISHED,
        )
    observed_vote = normalize_vote(slot.get("source_vote", slot.get("vote")))
    if slot.get("bar_state") == BAR_STATE_FORMING:
        return _intraday_result(
            expected_interval,
            bar_state=BAR_STATE_FORMING,
            reason=SOURCE_BAR_FORMING,
            source_vote=observed_vote,
        )
    counted_raw = slot.get("bar_close_utc")
    source_raw = slot.get("source_bar_close_utc")
    close_raw = counted_raw if counted_raw is not None else source_raw
    if close_raw is None:
        return _intraday_result(
            expected_interval,
            bar_state=BAR_STATE_UNAVAILABLE,
            reason=SOURCE_BAR_CLOSE_NOT_PUBLISHED,
            source_vote=observed_vote,
        )
    close_at = _parse_utc_instant(close_raw)
    as_of = _parse_utc_instant(as_of_utc)
    valid = (
        close_at is not None
        and as_of is not None
        and symbol != ""
        and slot.get("interval", expected_interval) == expected_interval
        and close_at.microsecond == 0
        and int(close_at.timestamp()) % _INTRADAY_SECONDS[expected_interval] == 0
        and close_at <= as_of
        and (
            counted_raw is None or source_raw is None or _parse_utc_instant(source_raw) == close_at
        )
    )
    if not valid or close_at is None:
        return _intraday_result(
            expected_interval,
            bar_state=BAR_STATE_UNAVAILABLE,
            reason=SOURCE_BAR_CLOSE_INVALID,
            diagnostic_raw_timestamp=_diagnostic_text(close_raw),
        )
    close_iso = close_at.isoformat()
    source_ref = (
        _finality_join(
            slot,
            symbol=symbol,
            interval=expected_interval,
            close_at=close_at,
            scan_id=expected_scan_id,
            close_key="bar_close_utc",
        )
        if slot.get("bar_state") == BAR_STATE_CLOSED and slot.get("bar_complete") is True
        else None
    )
    if source_ref is None:
        return _intraday_result(
            expected_interval,
            bar_state=BAR_STATE_UNAVAILABLE,
            reason=SOURCE_BAR_FINALITY_NOT_ATTESTED,
            source_vote=observed_vote,
            source_bar_close_utc=close_iso,
        )
    vote = normalize_vote(slot.get("vote"))
    if vote is None:
        return _intraday_result(
            expected_interval,
            bar_state=BAR_STATE_CLOSED,
            reason=SOURCE_VOTE_MISSING,
            bar_close_utc=close_iso,
            source_ref=source_ref,
            finality_attested=True,
        )
    return _intraday_result(
        expected_interval,
        bar_state=BAR_STATE_CLOSED,
        reason=None,
        vote=vote,
        source_vote=observed_vote if observed_vote is not None else vote,
        bar_close_utc=close_iso,
        source_ref=source_ref,
        finality_attested=True,
    )


def evaluate_daily_bar_finality(
    slot: Mapping[str, Any] | None,
    *,
    expected_symbol: str,
    expected_scan_id: str | None = None,
    as_of_utc: str | None = None,
    one_minute_slot: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Decide the 1D slot: the prior completed session and the vote that stands on the 1m close.

    The daily vote compares the last closed 1m bar with the prior session's close, so it
    needs the decided 1m slot (``one_minute_slot``, the result of ``evaluate_bar_finality``)
    to carry a vote: without one the reason is ``DEPENDS_ON_1M_UNAVAILABLE`` whatever else is
    true. The prior session is carried when its date and close are attributably published,
    even when the vote is unavailable. Only daily fields are returned.
    """
    symbol = (_nonblank_text(expected_symbol) or "").upper()
    one_minute_vote = (
        normalize_vote(one_minute_slot.get("vote"))
        if isinstance(one_minute_slot, Mapping)
        else None
    )
    one_minute_close = (
        _parse_utc_instant(one_minute_slot.get("bar_close_utc"))
        if isinstance(one_minute_slot, Mapping)
        else None
    )
    result: dict[str, Any] = {
        "prior_bar_state": BAR_STATE_UNAVAILABLE,
        "prior_session_date": None,
        "prior_close_utc": None,
        "current_bar_state": BAR_STATE_UNAVAILABLE,
        "current_session_date": None,
        "vote": None,
        "source_vote": None,
        "source_ref": None,
        "reason": SOURCE_PRIOR_SESSION_NOT_PUBLISHED,
    }
    depends = one_minute_vote is None
    if not isinstance(slot, Mapping):
        if depends:
            result["reason"] = DEPENDS_ON_1M_UNAVAILABLE
        return result
    evidence = slot.get("prior_session_evidence")
    facts: Mapping[str, Any] = evidence if isinstance(evidence, Mapping) else {}

    def _fact(key: str) -> Any:
        return slot[key] if key in slot else facts.get(key)

    result["source_vote"] = normalize_vote(slot.get("source_vote", slot.get("vote")))
    prior_date_raw = _fact("prior_session_date")
    prior_close_raw = _fact("prior_close_utc")
    as_of = _parse_utc_instant(as_of_utc)
    prior_date = _parse_session_date(prior_date_raw)
    prior_close = _parse_utc_instant(prior_close_raw)
    current_date = _parse_session_date(slot.get("current_session_date"))
    reason: str | None = None
    if prior_date_raw is None or prior_close_raw is None:
        reason = SOURCE_PRIOR_SESSION_NOT_PUBLISHED
    elif (
        prior_date is None
        or prior_close is None
        or as_of is None
        or symbol == ""
        or prior_close > as_of
        # A regular or extended session closes on its own date or in the first UTC hours of
        # the next one.
        or not timedelta(0) <= prior_close.date() - prior_date <= timedelta(days=1)
        or (current_date is not None and current_date <= prior_date)
    ):
        reason = SOURCE_BAR_CLOSE_INVALID
        result["source_vote"] = None
    elif prior_close is not None and prior_date is not None:
        source_ref = (
            _finality_join(
                slot,
                symbol=symbol,
                interval=DAILY_TIMEFRAME_SLOT,
                close_at=prior_close,
                scan_id=expected_scan_id,
                close_key="prior_close_utc",
            )
            if _fact("prior_bar_state") == BAR_STATE_CLOSED
            else None
        )
        if source_ref is None:
            reason = SOURCE_PRIOR_SESSION_NOT_PUBLISHED
        else:
            result.update(
                prior_bar_state=BAR_STATE_CLOSED,
                prior_session_date=prior_date.isoformat(),
                prior_close_utc=prior_close.isoformat(),
                source_ref=source_ref,
            )
    if reason != SOURCE_BAR_CLOSE_INVALID and current_date is not None:
        current_state = slot.get("current_bar_state")
        if current_state in (BAR_STATE_PENDING, BAR_STATE_CLOSED):
            result.update(
                current_bar_state=current_state, current_session_date=current_date.isoformat()
            )
    if depends:
        result["reason"] = DEPENDS_ON_1M_UNAVAILABLE
        return result
    if reason is not None:
        result["reason"] = reason
        return result
    if _fact("prior_close_fallback_used") is True:
        result["reason"] = SOURCE_PRIOR_CLOSE_FALLBACK_USED
        return result
    vote = normalize_vote(slot.get("vote"))
    input_close = _parse_utc_instant(slot.get("current_session_1m_bar_close_utc"))
    if vote is None or input_close is None or input_close != one_minute_close:
        # No vote, or a vote that does not stand on the 1m bar this inventory attests.
        result.update(reason=SOURCE_VOTE_MISSING, source_vote=None)
        return result
    result.update(vote=vote, reason=None)
    if result["source_vote"] is None:
        result["source_vote"] = vote
    return result


def _is_placeholder_slot(slot: Mapping[str, Any]) -> bool:
    """A record that says of itself that it was generated to fill a slot."""
    marker = slot.get("placeholder")
    return marker is not None and marker is not False


def _slot_is_accounted_for(slot: Any, interval: str) -> bool:
    """Whether the source itself accounted for this timeframe slot.

    A slot is accounted for when its record states a source state or reason, or carries a
    producer observation or finality record. A missing slot, an empty record, a record that
    only names its interval and a record marked ``placeholder`` say nothing about the source.
    """
    if not isinstance(slot, Mapping) or _is_placeholder_slot(slot):
        return False
    receipt = slot.get("producer_finality")
    if isinstance(receipt, Mapping) and receipt:
        return True
    if interval == DAILY_TIMEFRAME_SLOT:
        evidence = slot.get("prior_session_evidence")
        return bool(
            slot.get("prior_bar_state") in (BAR_STATE_CLOSED, BAR_STATE_UNAVAILABLE)
            or slot.get("current_bar_state")
            in (BAR_STATE_PENDING, BAR_STATE_CLOSED, BAR_STATE_UNAVAILABLE)
            or slot.get("reason") in DAILY_BAR_REASONS
            or slot.get("prior_session_date") is not None
            or slot.get("prior_close_utc") is not None
            or (isinstance(evidence, Mapping) and evidence)
        )
    return bool(
        slot.get("bar_state") in (BAR_STATE_CLOSED, BAR_STATE_FORMING, BAR_STATE_UNAVAILABLE)
        or slot.get("reason") in INTRADAY_BAR_REASONS
        or slot.get("bar_close_utc") is not None
        or slot.get("source_bar_close_utc") is not None
    )


def evaluate_mtf_bar_inventory(
    slots: Mapping[str, Mapping[str, Any]] | None,
    *,
    symbol: str,
    scan_id: str | None = None,
    as_of_utc: str | None = None,
) -> dict[str, Any]:
    """Decide all five timeframe slots independently and count the substantiated votes.

    The inventory is complete only when the source accounted for every one of the five
    slots, a stated unavailable reason included. When any slot is unaccounted for,
    ``inventory_complete`` is False, the three counts are null and nothing is unanimous; the
    slots that were supplied are still decided and reported, and ``unaccounted_slots`` names
    the others. A record marked ``placeholder`` is decided as an absent slot.

    In a complete inventory ``substantiated_count`` counts the slots that carry a vote, a
    substantiated neutral vote included. ``mega_trend_unanimous`` and
    ``can_emit_unanimity_entry`` remain strictly ``5/5`` (all five slots substantiated and
    agreeing directionally). ``four_of_five_actionable`` reflects causal
    ``STRONG_4_OF_5_MEGA_TREND``: True only when ``inventory_complete`` is True,
    ``substantiated_count >= 4``, at least four attested closed bars agree directionally, and
    the ``1D`` slot is aligned in that same direction; fail-closed False otherwise.
    """
    given: Mapping[str, Any] = slots if isinstance(slots, Mapping) else {}
    unaccounted = [
        interval
        for interval in MTF_TIMEFRAME_SLOTS
        if not _slot_is_accounted_for(given.get(interval), interval)
    ]

    def _input(interval: str) -> Any:
        slot = given.get(interval)
        return None if isinstance(slot, Mapping) and _is_placeholder_slot(slot) else slot

    decided: dict[str, dict[str, Any]] = {
        interval: evaluate_bar_finality(
            _input(interval),
            expected_symbol=symbol,
            expected_interval=interval,
            expected_scan_id=scan_id,
            as_of_utc=as_of_utc,
        )
        for interval in INTRADAY_TIMEFRAME_SLOTS
    }
    decided[DAILY_TIMEFRAME_SLOT] = evaluate_daily_bar_finality(
        _input(DAILY_TIMEFRAME_SLOT),
        expected_symbol=symbol,
        expected_scan_id=scan_id,
        as_of_utc=as_of_utc,
        one_minute_slot=decided["1m"],
    )
    complete = not unaccounted
    substantiated: int | None = None
    aligned: int | None = None
    direction: int | None = None
    four_of_five_actionable = False
    if complete:
        votes = [decided[interval]["vote"] for interval in MTF_TIMEFRAME_SLOTS]
        substantiated = sum(1 for vote in votes if vote is not None)
        daily_vote = decided[DAILY_TIMEFRAME_SLOT]["vote"]
        if substantiated == len(MTF_TIMEFRAME_SLOTS):
            long_n = sum(1 for vote in votes if vote == 1)
            short_n = sum(1 for vote in votes if vote == -1)
            aligned = max(long_n, short_n)
            direction = (1 if long_n > short_n else -1) if aligned >= 4 else 0
            four_of_five_actionable = bool(
                aligned >= 4 and direction in (1, -1) and daily_vote == direction
            )
        elif substantiated >= 4 and daily_vote in (1, -1):
            long_n = sum(1 for vote in votes if vote == 1)
            short_n = sum(1 for vote in votes if vote == -1)
            best = max(long_n, short_n)
            best_dir = (1 if long_n > short_n else -1) if best >= 4 else 0
            four_of_five_actionable = bool(best >= 4 and best_dir == daily_vote)
    unanimous = aligned == len(MTF_TIMEFRAME_SLOTS)
    return {
        "substantiated_count": substantiated,
        "aligned_intervals_count": aligned,
        "direction": direction,
        "total_intervals": len(MTF_TIMEFRAME_SLOTS),
        "inventory_complete": complete,
        "unaccounted_slots": unaccounted,
        "mega_trend_unanimous": unanimous,
        "can_emit_unanimity_entry": unanimous,
        "four_of_five_observed": aligned == 4,
        "four_of_five_actionable": four_of_five_actionable,
        "slots": decided,
    }


def _unpublished_slot(
    interval: str,
    *,
    observed_close_utc: Any = None,
    observed_vote: Any = None,
    one_minute_forwarded: bool = False,
) -> dict[str, Any]:
    """The scanner's own accounting of a slot it publishes no counted bar for.

    The scanner publishes no closed 5m, 15m or 1h bar and no prior-session record, and its
    live 1m bar is an observation: a time and a vote, never a counted close.
    """
    if interval == DAILY_TIMEFRAME_SLOT:
        return {
            "interval": interval,
            "prior_bar_state": BAR_STATE_UNAVAILABLE,
            "current_bar_state": BAR_STATE_UNAVAILABLE,
            "reason": (
                SOURCE_PRIOR_SESSION_NOT_PUBLISHED
                if one_minute_forwarded
                else DEPENDS_ON_1M_UNAVAILABLE
            ),
        }
    slot: dict[str, Any] = {
        "interval": interval,
        "bar_state": BAR_STATE_UNAVAILABLE,
        "reason": SOURCE_BAR_CLOSE_NOT_PUBLISHED,
    }
    if observed_close_utc is not None or observed_vote is not None:
        slot.update(source_bar_close_utc=observed_close_utc, source_vote=observed_vote)
        if observed_close_utc is not None:
            slot["reason"] = SOURCE_BAR_FINALITY_NOT_ATTESTED
    return slot


def build_unattested_scanner_bar_inventory(
    *,
    symbol: str,
    observed_1m_close_utc: str | None = None,
    observed_1m_vote: int | str | None = None,
    attested_slots: Mapping[str, Mapping[str, Any]] | None = None,
    scan_id: str | None = None,
    as_of_utc: str | None = None,
) -> dict[str, Any]:
    """The scanner's honest five-slot inventory.

    A slot record a producer supplied in ``attested_slots`` is forwarded as given and decided
    on its own evidence. For every other slot the scanner states what it knows of its own
    acquisition: no counted bar is published (``bar_state`` ``UNAVAILABLE`` with the reason),
    and the live 1m bar carries only its observed time and vote. No bare placeholder is
    generated, so the inventory is complete unless a forwarded record is itself one.
    """
    supplied: Mapping[str, Any] = attested_slots if isinstance(attested_slots, Mapping) else {}
    one_minute_forwarded = isinstance(supplied.get("1m"), Mapping)
    slots: dict[str, Mapping[str, Any]] = {}
    for interval in MTF_TIMEFRAME_SLOTS:
        forwarded = supplied.get(interval)
        if isinstance(forwarded, Mapping):
            slots[interval] = forwarded
        elif interval == "1m":
            slots[interval] = _unpublished_slot(
                interval, observed_close_utc=observed_1m_close_utc, observed_vote=observed_1m_vote
            )
        else:
            slots[interval] = _unpublished_slot(interval, one_minute_forwarded=one_minute_forwarded)
    return evaluate_mtf_bar_inventory(slots, symbol=symbol, scan_id=scan_id, as_of_utc=as_of_utc)


def _ranking_row_bar_slots(ranking_row: Any) -> dict[str, Mapping[str, Any]]:
    """The slot records a ranking row accounts for, read without trusting a stamped decision.

    A record the row forwards in ``mtf_bar_slots`` is taken as given. A slot the scanner
    decided and stamped in ``mtf_bar_inventory`` is taken as the scanner's accounting of an
    unpublished bar, carrying its observed time and vote only (a malformed observed time
    travels as the raw text it was stamped with). A slot the row says nothing about, a
    stamped record that is itself bare or marked as a placeholder, and a slot the stamped
    inventory lists as unaccounted for all stay absent.
    """
    if not isinstance(ranking_row, Mapping):
        return {}
    raw = ranking_row.get("mtf_bar_slots")
    forwarded: Mapping[str, Any] = raw if isinstance(raw, Mapping) else {}
    stamped = ranking_row.get("mtf_bar_inventory")
    stamped_slots = stamped.get("slots") if isinstance(stamped, Mapping) else None
    decided: Mapping[str, Any] = stamped_slots if isinstance(stamped_slots, Mapping) else {}
    listed = stamped.get("unaccounted_slots") if isinstance(stamped, Mapping) else None
    unaccounted = (
        {item for item in listed if isinstance(item, str)} if isinstance(listed, list) else set()
    )
    one_minute_forwarded = isinstance(forwarded.get("1m"), Mapping)
    slots: dict[str, Mapping[str, Any]] = {}
    for interval in MTF_TIMEFRAME_SLOTS:
        record = forwarded.get(interval)
        if isinstance(record, Mapping):
            slots[interval] = record
            continue
        stamp = decided.get(interval)
        if (
            interval in unaccounted
            or not isinstance(stamp, Mapping)
            or not _slot_is_accounted_for(stamp, interval)
        ):
            continue
        if interval == DAILY_TIMEFRAME_SLOT:
            slots[interval] = _unpublished_slot(interval, one_minute_forwarded=one_minute_forwarded)
            continue
        observed_close = next(
            (
                stamp[key]
                for key in ("source_bar_close_utc", "bar_close_utc", "diagnostic_raw_timestamp")
                if stamp.get(key) is not None
            ),
            None,
        )
        slots[interval] = _unpublished_slot(
            interval, observed_close_utc=observed_close, observed_vote=stamp.get("source_vote")
        )
    return slots


# --------------------------------------------------------------------------------------
# Calibration pin
# --------------------------------------------------------------------------------------


def _calibration_side(
    status: str,
    reason: str | None,
    *,
    evidence_id: str | None = None,
    evidence_sha256: str | None = None,
    data_cutoff_date: str | None = None,
    qualified_count: int | None = None,
    cohort_count: int | None = None,
) -> dict[str, Any]:
    return {
        "status": status,
        "reason": reason,
        "evidence_id": evidence_id,
        "evidence_sha256": evidence_sha256,
        "data_cutoff_date": data_cutoff_date,
        "qualified_count": qualified_count,
        "cohort_count": cohort_count,
    }


def _calibration_unavailable(
    reason: str,
    *,
    evidence_matches_pin: bool | None,
    observed_sha256: str | None,
    diagnostic: str,
) -> dict[str, Any]:
    return {
        "status": CALIBRATION_UNAVAILABLE,
        "reason": reason,
        "evidence_matches_pin": evidence_matches_pin,
        "observed_sha256": observed_sha256,
        "diagnostic": diagnostic,
        "sides": {
            side: _calibration_side(CALIBRATION_UNAVAILABLE, reason) for side in CALIBRATION_SIDES
        },
        "qualified_by_side": dict.fromkeys(CALIBRATION_SIDES, False),
        "abstain_by_side": dict.fromkeys(CALIBRATION_SIDES, True),
    }


def _calibration_cohorts(
    payload: Mapping[str, Any],
    *,
    expected_cohorts_per_side: int,
    expected_cohort_ids_by_side: Mapping[str, Sequence[str]] | None,
) -> dict[str, tuple[int, int]] | str:
    """Per side (qualified count, cohort count), or the name of what is wrong."""
    cohorts = payload.get("cohorts")
    if not isinstance(cohorts, list) or not cohorts:
        return "COHORTS_MISSING"
    seen: dict[str, set[tuple[str, str, str, str]]] = {side: set() for side in CALIBRATION_SIDES}
    ids: dict[str, set[str]] = {side: set() for side in CALIBRATION_SIDES}
    qualified: dict[str, int] = dict.fromkeys(CALIBRATION_SIDES, 0)
    for cohort in cohorts:
        if not isinstance(cohort, Mapping):
            return "COHORT_MALFORMED"
        parts = [
            _nonblank_text(cohort.get(key))
            for key in ("direction", "kind", "session", "quality_tier")
        ]
        if any(part is None for part in parts) or not isinstance(cohort.get("qualified"), bool):
            return "COHORT_MALFORMED"
        direction, kind, session, tier = (str(part) for part in parts)
        if direction not in CALIBRATION_SIDES:
            return "COHORT_MALFORMED"
        identity = (direction, kind, session, tier)
        cohort_id = (
            _nonblank_text(cohort.get("cohort_id")) if "cohort_id" in cohort else "|".join(identity)
        )
        if cohort_id is None or identity in seen[direction] or cohort_id in ids[direction]:
            return "COHORT_DUPLICATE_OR_UNNAMED"
        seen[direction].add(identity)
        ids[direction].add(cohort_id)
        qualified[direction] += 1 if cohort["qualified"] else 0
    for side in CALIBRATION_SIDES:
        if len(seen[side]) != expected_cohorts_per_side:
            return "COHORT_SET_INCOMPLETE"
        if expected_cohort_ids_by_side is not None:
            expected = expected_cohort_ids_by_side.get(side)
            if (
                isinstance(expected, (str, bytes))
                or not isinstance(expected, Sequence)
                or any(_nonblank_text(item) is None for item in expected)
                or len(set(expected)) != len(expected)
                or set(expected) != ids[side]
            ):
                return "COHORT_IDENTITIES_MISMATCH"
    return {side: (qualified[side], len(seen[side])) for side in CALIBRATION_SIDES}


def evaluate_calibration_pin(
    pin_payload: Mapping[str, Any] | None = None,
    *,
    raw_bytes: bytes | None = None,
    expected_sha256: str | None = None,
    expected_cohorts_per_side: int = 15,
    expected_cohort_ids_by_side: Mapping[str, Sequence[str]] | None = None,
    as_of_utc: str | None = None,
) -> dict[str, Any]:
    """Verify supplied calibration evidence against its pin and derive each side's result.

    The evidence is ``raw_bytes`` (the artifact's exact bytes) and/or its parsed
    ``pin_payload``; the pin is ``expected_sha256``. Order of the checks: evidence supplied,
    pin supplied, exact byte digest, schema, point-in-time applicability
    (``fit_end_exclusive_utc`` or ``cutoff_utc`` not after ``as_of_utc``, which is required),
    and the complete set of distinct ``(direction, kind, session, quality_tier)`` cohorts per
    side. ``evidence_matches_pin`` is None while the match is unknown, False on an unequal
    digest and True once the bytes match, even when a later check fails. An unavailable or
    unqualified side abstains. Nothing is read from disk here.
    """
    if pin_payload is None and raw_bytes is None:
        return _calibration_unavailable(
            CALIBRATION_EVIDENCE_NOT_SUPPLIED,
            evidence_matches_pin=None,
            observed_sha256=None,
            diagnostic="EVIDENCE_NOT_SUPPLIED",
        )
    if raw_bytes is not None and not isinstance(raw_bytes, (bytes, bytearray)):
        return _calibration_unavailable(
            CALIBRATION_EVIDENCE_INVALID,
            evidence_matches_pin=None,
            observed_sha256=None,
            diagnostic="RAW_BYTES_NOT_BYTES",
        )
    if pin_payload is not None and not isinstance(pin_payload, Mapping):
        return _calibration_unavailable(
            CALIBRATION_EVIDENCE_INVALID,
            evidence_matches_pin=None,
            observed_sha256=None,
            diagnostic="PAYLOAD_NOT_A_MAPPING",
        )
    try:
        evidence_bytes = (
            bytes(raw_bytes)
            if raw_bytes is not None
            else json.dumps(
                pin_payload,
                sort_keys=True,
                separators=(",", ":"),
                ensure_ascii=False,
                allow_nan=False,
            ).encode("utf-8")
        )
    except (TypeError, ValueError):
        return _calibration_unavailable(
            CALIBRATION_EVIDENCE_INVALID,
            evidence_matches_pin=None,
            observed_sha256=None,
            diagnostic="PAYLOAD_NOT_CANONICAL_JSON",
        )
    observed = hashlib.sha256(evidence_bytes).hexdigest()
    if expected_sha256 is None:
        return _calibration_unavailable(
            CALIBRATION_EVIDENCE_NOT_SUPPLIED,
            evidence_matches_pin=None,
            observed_sha256=observed,
            diagnostic="PIN_NOT_SUPPLIED",
        )
    if not is_valid_sha256_hex(expected_sha256):
        return _calibration_unavailable(
            CALIBRATION_EVIDENCE_INVALID,
            evidence_matches_pin=None,
            observed_sha256=observed,
            diagnostic="PIN_NOT_SHA256_HEX",
        )
    if observed != expected_sha256:
        return _calibration_unavailable(
            CALIBRATION_EVIDENCE_INVALID,
            evidence_matches_pin=False,
            observed_sha256=observed,
            diagnostic="DIGEST_MISMATCH",
        )

    def _invalid(diagnostic: str) -> dict[str, Any]:
        return _calibration_unavailable(
            CALIBRATION_EVIDENCE_INVALID,
            evidence_matches_pin=True,
            observed_sha256=observed,
            diagnostic=diagnostic,
        )

    payload: Any = pin_payload
    if raw_bytes is not None:
        try:
            parsed = json.loads(evidence_bytes.decode("utf-8"))
        except (UnicodeDecodeError, ValueError):
            return _invalid("RAW_BYTES_NOT_JSON")
        if pin_payload is not None and parsed != dict(pin_payload):
            return _invalid("PAYLOAD_IS_NOT_THE_PINNED_BYTES")
        payload = parsed
    if not isinstance(payload, Mapping):
        return _invalid("PAYLOAD_NOT_A_MAPPING")
    evidence_id = payload.get("evidence_id")
    cutoff_date = _parse_session_date(payload.get("data_cutoff_date"))
    cutoff_raw = payload.get("fit_end_exclusive_utc", payload.get("cutoff_utc"))
    cutoff_at = _parse_utc_instant(cutoff_raw)
    per_side_expected = _nonneg_int(expected_cohorts_per_side)
    if (
        _nonblank_text(payload.get("schema_version")) is None
        or not isinstance(evidence_id, str)
        or _EVIDENCE_ID_RE.fullmatch(evidence_id) is None
        or cutoff_date is None
        or cutoff_at is None
        or per_side_expected is None
        or per_side_expected == 0
    ):
        return _invalid("SCHEMA_INVALID")
    as_of = _parse_utc_instant(as_of_utc)
    last_data_day_start = datetime(cutoff_date.year, cutoff_date.month, cutoff_date.day, tzinfo=UTC)
    if as_of is None or cutoff_at > as_of or last_data_day_start >= cutoff_at:
        # The fit must end at or before the decision instant, and its last data date must lie
        # before the exclusive cutoff.
        return _invalid("POINT_IN_TIME_NOT_APPLICABLE")
    cohorts = _calibration_cohorts(
        payload,
        expected_cohorts_per_side=per_side_expected,
        expected_cohort_ids_by_side=expected_cohort_ids_by_side,
    )
    if isinstance(cohorts, str):
        return _invalid(cohorts)
    sides: dict[str, dict[str, Any]] = {}
    for side in CALIBRATION_SIDES:
        qualified_count, cohort_count = cohorts[side]
        sides[side] = _calibration_side(
            CALIBRATION_QUALIFIED if qualified_count > 0 else CALIBRATION_NOT_QUALIFIED,
            None if qualified_count > 0 else NO_QUALIFYING_ENTRY_RULE,
            evidence_id=evidence_id,
            evidence_sha256=observed,
            data_cutoff_date=cutoff_date.isoformat(),
            qualified_count=qualified_count,
            cohort_count=cohort_count,
        )
    return {
        "status": CALIBRATION_AVAILABLE,
        "reason": None,
        "evidence_matches_pin": True,
        "observed_sha256": observed,
        "diagnostic": None,
        "sides": sides,
        "qualified_by_side": {side: cohorts[side][0] > 0 for side in CALIBRATION_SIDES},
        "abstain_by_side": {side: cohorts[side][0] <= 0 for side in CALIBRATION_SIDES},
    }


# --------------------------------------------------------------------------------------
# Symbol identity, release digest and the shared gate
# --------------------------------------------------------------------------------------


@dataclass(frozen=True, config=_STRICT_FROZEN)
class SymbolIdentityResult:
    """The one canonical symbol of a row, or every symbol a malformed row names."""

    canonical_symbol: str | None
    named_symbols: tuple[str, ...]
    malformed_reason: str | None


def resolve_canonical_symbol_identity(row: Mapping[str, Any]) -> SymbolIdentityResult:
    """One canonical symbol from ``symbol`` and/or ``id``.

    Each of the two that is present must be a non-blank string, at least one must be present
    and both must name the same symbol once stripped and upper-cased. Otherwise the row has
    no symbol, and ``named_symbols`` lists every symbol it does name so each can be closed.
    """
    if not isinstance(row, Mapping):
        return SymbolIdentityResult(None, (), MALFORMED_SYMBOL_IDENTITY)
    named: set[str] = set()
    well_formed = True
    present = 0
    for key in ("symbol", "id"):
        if key not in row:
            continue
        present += 1
        text = _nonblank_text(row[key])
        if text is None:
            well_formed = False
        else:
            named.add(text.upper())
    ordered = tuple(sorted(named))
    if well_formed and present and len(named) == 1:
        return SymbolIdentityResult(ordered[0], ordered, None)
    return SymbolIdentityResult(None, ordered, MALFORMED_SYMBOL_IDENTITY)


def verify_release_code_digest(*, release_dir: Path | None = None) -> tuple[str | None, str | None]:
    """The verified digest of the publisher's own release: ``(digest, None)`` or ``(None, reason)``.

    With ``release_dir`` the frozen release is verified: its ``RELEASE_MANIFEST.sha256`` and
    every file its ``files_sha256`` covers against the files on disk. Without one the running
    code's digest is computed. An unreadable, mismatched or malformed release fails closed.
    """
    try:
        digest = (
            resolve_release_digest(release_dir)
            if release_dir is not None
            else resolve_running_code_digest()
        )
    except (OSError, ValueError):
        return None, UNAVAILABLE_PUBLISHER_DIGEST_MISMATCH
    if not is_valid_sha256_hex(digest):
        return None, UNAVAILABLE_PUBLISHER_DIGEST_MISMATCH
    return digest, None


def _reason_list(raw: Any) -> list[str]:
    """Disarm reasons as clean strings: a list, a ", "-joined text, or one other value."""
    if isinstance(raw, list):
        parts = raw
    elif isinstance(raw, str):
        parts = raw.split(", ")
    else:
        parts = [raw] if raw else []
    return [str(part).strip() for part in parts if str(part).strip()]


def _doc_rows(doc: Mapping[str, Any], keys: Sequence[str], *, tracks: bool) -> list[Any] | None:
    """Every row of a document's collections in order, or None when one is not a list."""
    rows: list[Any] = []
    for key in keys:
        value = doc.get(key)
        if value is None:
            continue
        if not isinstance(value, list):
            return None
        rows.extend(value)
    if tracks and doc.get("tracks") is not None:
        track_map = doc["tracks"]
        if not isinstance(track_map, Mapping):
            return None
        for track_rows in track_map.values():
            if track_rows is None:
                continue
            if not isinstance(track_rows, list):
                return None
            rows.extend(track_rows)
    return rows


def _json_strict_equal(left: Any, right: Any) -> bool:
    """Recursive type-sensitive equality so JSON booleans never match JSON numbers."""
    if isinstance(left, Mapping) and isinstance(right, Mapping):
        if len(left) != len(right):
            return False
        right_typed = {(type(k), k): v for k, v in right.items()}
        if len(right_typed) != len(right):
            return False
        for key, left_val in left.items():
            typed_key = (type(key), key)
            if typed_key not in right_typed:
                return False
            if not _json_strict_equal(left_val, right_typed[typed_key]):
                return False
        return True
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(
            _json_strict_equal(a, b) for a, b in zip(left, right, strict=True)
        )
    if isinstance(left, tuple) and isinstance(right, tuple):
        return len(left) == len(right) and all(
            _json_strict_equal(a, b) for a, b in zip(left, right, strict=True)
        )
    if type(left) is not type(right):
        return False
    return bool(left == right)


def _scan_pair(
    ranking_doc: Mapping[str, Any],
    movers_doc: Mapping[str, Any] | None,
    standalone_ranking_doc: Mapping[str, Any] | None,
) -> dict[str, Any]:
    """Whether the documents handed in are one scan: one code digest, one instant, one content."""
    digest = ranking_doc.get(SCAN_CODE_DIGEST_FIELD)
    generated_raw = ranking_doc.get("generated_at_utc")
    generated_at = _parse_utc_instant(generated_raw)
    result: dict[str, Any] = {
        "matches": False,
        "reason": None,
        "scan_code_digest": digest if is_valid_sha256_hex(digest) else None,
        "generated_at_utc": generated_raw if generated_at is not None else None,
        "movers_supplied": movers_doc is not None,
        "movers_matches_ranking": None,
        "standalone_matches_embedded": None,
        "standalone_mismatch_reason": None,
    }
    reasons: list[str] = []
    if not is_valid_sha256_hex(digest):
        reasons.append(UNAVAILABLE_DIGEST_MISMATCH)
    if generated_raw is None:
        reasons.append(UNAVAILABLE_MISSING)
    elif generated_at is None:
        reasons.append(UNAVAILABLE_INVALID)
    if not _ranking_structure_ok(ranking_doc):
        reasons.append(UNAVAILABLE_INVALID)
    if movers_doc is not None:
        movers_reason: str | None = None
        if not isinstance(movers_doc, Mapping):
            movers_reason = UNAVAILABLE_INVALID
        elif (
            not is_valid_sha256_hex(movers_doc.get(SCAN_CODE_DIGEST_FIELD))
            or movers_doc.get(SCAN_CODE_DIGEST_FIELD) != digest
        ):
            movers_reason = UNAVAILABLE_DIGEST_MISMATCH
        else:
            movers_at = _parse_utc_instant(movers_doc.get("generated_at_utc"))
            movers_clock = movers_doc.get("scan_clock_evidence")
            if (
                movers_at is None
                or movers_at != generated_at
                or (
                    movers_clock is not None
                    and ranking_doc.get("scan_clock_evidence") is not None
                    and not _json_strict_equal(movers_clock, ranking_doc.get("scan_clock_evidence"))
                )
            ):
                movers_reason = UNAVAILABLE_INVALID
        result["movers_matches_ranking"] = movers_reason is None
        if movers_reason is not None:
            reasons.append(movers_reason)
    if standalone_ranking_doc is not None:
        standalone_reason: str | None = None
        if not isinstance(standalone_ranking_doc, Mapping):
            standalone_reason = UNAVAILABLE_INVALID
        elif (
            not is_valid_sha256_hex(standalone_ranking_doc.get(SCAN_CODE_DIGEST_FIELD))
            or standalone_ranking_doc.get(SCAN_CODE_DIGEST_FIELD) != digest
        ):
            standalone_reason = UNAVAILABLE_DIGEST_MISMATCH
        elif (
            _parse_utc_instant(standalone_ranking_doc.get("generated_at_utc")) != generated_at
            or generated_at is None
            or not _ranking_structure_ok(ranking_doc)
            or not _ranking_structure_ok(standalone_ranking_doc)
            or not _json_strict_equal(standalone_ranking_doc, ranking_doc)
        ):
            standalone_reason = UNAVAILABLE_INVALID
        result["standalone_matches_embedded"] = standalone_reason is None
        result["standalone_mismatch_reason"] = standalone_reason
        if standalone_reason is not None:
            reasons.append(standalone_reason)
    # A different code digest names another release; it outranks a differing instant.
    for candidate in (UNAVAILABLE_DIGEST_MISMATCH, UNAVAILABLE_MISSING, UNAVAILABLE_INVALID):
        if candidate in reasons:
            result["reason"] = candidate
            break
    result["matches"] = result["reason"] is None
    return result


def _acquisition_evidence(movers: Mapping[str, Any]) -> dict[str, Any]:
    """Where the scan's market data came from, as the movers manifest states it.

    ``entitled_source_present`` is True only for a permitted broker or regulator feed with a
    non-empty list of recognized feed sources (none from prohibited origins) that includes at
    least one recognized primary equity-bar source compatible with ``market_data_feed``.
    """
    feed = movers.get("market_data_feed")
    sources = movers.get("feed_sources")
    sweep = movers.get("full_market_sweep_summary")
    universe = movers.get("universe_scanned")
    if universe is None and isinstance(sweep, Mapping):
        universe = sweep.get("universe_scanned")
    feed_text = _nonblank_text(feed)
    feed_lower = feed_text.lower() if feed_text is not None else None
    source_texts = (
        [_nonblank_text(item) for item in sources] if isinstance(sources, list) and sources else []
    )
    compatible_primary = (
        _PRIMARY_EQUITY_SOURCES_BY_FEED.get(feed_lower, frozenset())
        if feed_lower is not None
        else frozenset()
    )
    normalized_sources = (
        [text.lower() for text in source_texts if text is not None]
        if source_texts and all(text is not None for text in source_texts)
        else []
    )
    entitled = (
        feed_lower in PERMITTED_MARKET_DATA_FEEDS
        and bool(normalized_sources)
        and all(
            src.startswith(PERMITTED_FEED_SOURCE_PREFIXES)
            and not any(mark in src for mark in _PROHIBITED_FEED_ORIGIN_MARKS)
            and src in _RECOGNIZED_FEED_SOURCES
            for src in normalized_sources
        )
        and any(src in compatible_primary for src in normalized_sources)
    )
    return {
        "market_data_feed": feed,
        "feed_sources": sources,
        "market_data_budgeter": movers.get("market_data_budgeter"),
        "universe_scanned": universe,
        "generated_at_utc": movers.get("generated_at_utc"),
        SCAN_CODE_DIGEST_FIELD: movers.get(SCAN_CODE_DIGEST_FIELD),
        "entitled_source_present": bool(entitled),
    }


def _ranking_structure_ok(ranking_doc: Mapping[str, Any]) -> bool:
    universe = ranking_doc.get("universe_scanned")
    return (
        ranking_doc.get("schema_version") == GRAND_MARKET_RANKING_SCHEMA
        and ranking_doc.get("paper_only") is True
        and ranking_doc.get("live_execution_enabled") is False
        and ranking_doc.get("risk_kernel_sha256") == RISK_KERNEL_SHA256
        and _nonneg_int(universe) is not None
        and isinstance(ranking_doc.get("top_candidates"), list)
        and isinstance(ranking_doc.get("disarmed_symbols"), list)
        and isinstance(ranking_doc.get("disarmed_candidates"), list)
        and all(_nonblank_text(sym) is not None for sym in ranking_doc["disarmed_symbols"])
    )


def evaluate_shared_ranking_gate(
    *,
    ranking_doc: Mapping[str, Any],
    movers_doc: Mapping[str, Any] | None = None,
    standalone_ranking_doc: Mapping[str, Any] | None = None,
    expected_code_digest: str | None = None,
    release_dir: Path | None = None,
    observed_clock: Mapping[str, Any] | None = None,
    source_ceiling_seconds: int = SOURCE_FRESHNESS_CEILING_SECONDS,
    explicit_relative_error_bound_us: int | None = None,
    bound_provenance: str | None = None,
    offset_evidence: ClockOffsetEvidence | Mapping[str, Any] | None = None,
    calibration_pin: Mapping[str, Any] | None = None,
    calibration_raw_bytes: bytes | None = None,
    calibration_expected_sha256: str | None = None,
    calibration_expected_cohort_ids_by_side: Mapping[str, Sequence[str]] | None = None,
) -> dict[str, Any]:
    """The one fail-closed gate over a ranking scan: source, disarm union, rows and entries.

    ``ranking_doc`` is the ranking the caller reads (the copy embedded in the movers manifest
    when it reads that); ``standalone_ranking_doc``, when given, must be the same document.
    The source is unavailable, with one exact reason, when the documents are not one scan,
    the ranking is structurally unsafe, the scan was not produced by the publisher's own
    verified release, or its age at ``observed_clock`` is not proven under the ceiling.

    A row is ``eligible`` only when it has one canonical symbol, is outside the complete
    disarm union, the source is available, no occurrence forces it ineligible and its raw
    ``extreme_mover_eligible`` is literally True. Calibration, bar finality and the
    acquisition evidence never change eligibility; they decide ``entry_authorized_by_side``
    only.

    ``entry_authorized_by_side`` is the mega-trend unanimity entry and nothing else. A side is
    authorised only when the row is eligible (so not disarmed), all five timeframe slots
    carry closed, substantiated votes that agree on that side, the calibration pin marks the
    side ``QUALIFIED`` and the scan's acquisition evidence names an entitled source
    (``acquisition_evidence["entitled_source_present"]``); a missing movers document or an
    unentitled feed authorises no entry. Four agreeing votes of five authorise nothing. An
    extreme-mover entry type that is authorised separately follows the common predicates of
    Decision 22 and its own verified trigger; this field does not speak for it.
    """
    if expected_code_digest is None:
        publisher_digest, publisher_reason = verify_release_code_digest(release_dir=release_dir)
    elif is_valid_sha256_hex(expected_code_digest):
        publisher_digest, publisher_reason = expected_code_digest, None
    else:
        publisher_digest, publisher_reason = None, UNAVAILABLE_PUBLISHER_DIGEST_MISMATCH

    ranking: Mapping[str, Any] = ranking_doc if isinstance(ranking_doc, Mapping) else {}
    movers: Mapping[str, Any] = movers_doc if isinstance(movers_doc, Mapping) else {}
    scan_pair = _scan_pair(ranking, movers_doc, standalone_ranking_doc)
    digest = scan_pair["scan_code_digest"]
    generated_raw = scan_pair["generated_at_utc"]
    scan_id = build_scan_id(generated_raw, digest) if digest and generated_raw else None

    ranking_rows = _doc_rows(ranking, GRAND_RANKING_ROW_COLLECTION_KEYS, tracks=True)
    mover_rows = _doc_rows(movers, SCAN_ROW_COLLECTION_KEYS, tracks=False)
    structure_ok = (
        isinstance(ranking_doc, Mapping)
        and _ranking_structure_ok(ranking)
        and ranking_rows is not None
        and mover_rows is not None
        and (movers_doc is None or movers.get("schema_version") == WHOLE_MARKET_MOVERS_SCHEMA)
    )

    evidence = ranking.get("scan_clock_evidence")
    evidence_bound = (
        isinstance(evidence, Mapping)
        and digest is not None
        and evidence.get(SCAN_CODE_DIGEST_FIELD) == digest
        and _parse_utc_instant(evidence.get("generated_at_utc")) is not None
        and _parse_utc_instant(evidence.get("generated_at_utc"))
        == _parse_utc_instant(generated_raw)
    )
    freshness = evaluate_clock_freshness(
        evidence if evidence_bound and isinstance(evidence, Mapping) else None,
        observed_clock,
        ceiling_seconds=source_ceiling_seconds,
        explicit_relative_error_bound_us=explicit_relative_error_bound_us,
        bound_provenance=bound_provenance,
        offset_evidence=offset_evidence,
    )

    source_reason: str | None
    if not isinstance(ranking_doc, Mapping):
        source_reason = UNAVAILABLE_MISSING
    elif scan_pair["reason"] is not None:
        source_reason = scan_pair["reason"]
    elif not structure_ok:
        source_reason = UNAVAILABLE_INVALID
    elif publisher_reason is not None or publisher_digest != digest:
        source_reason = UNAVAILABLE_PUBLISHER_DIGEST_MISMATCH
    elif not freshness["available"]:
        source_reason = freshness["reason"]
    else:
        source_reason = None

    calibration = evaluate_calibration_pin(
        calibration_pin,
        raw_bytes=calibration_raw_bytes,
        expected_sha256=calibration_expected_sha256,
        expected_cohort_ids_by_side=calibration_expected_cohort_ids_by_side,
        as_of_utc=generated_raw,
    )

    # ---- complete disarm union and per-symbol evidence -------------------------------
    union: set[str] = set()
    reasons_by_sym: dict[str, list[str]] = {}
    first_ranking_row: dict[str, Mapping[str, Any]] = {}
    occurrences: dict[str, list[Mapping[str, Any]]] = {}
    forced: set[str] = set()
    symbols: set[str] = set()
    scan_instant = _parse_utc_instant(generated_raw)

    def _add_reasons(sym: str, new: Sequence[str]) -> None:
        kept = reasons_by_sym.setdefault(sym, [])
        kept.extend(reason for reason in new if reason not in kept)

    raw_disarmed = ranking.get("disarmed_symbols")
    for sym_raw in raw_disarmed if isinstance(raw_disarmed, list) else ():
        text = _nonblank_text(sym_raw)
        if text is not None:
            union.add(text.upper())
    disarmed_candidates = ranking.get("disarmed_candidates")
    quarantined_rows = {
        id(row) for row in (disarmed_candidates if isinstance(disarmed_candidates, list) else ())
    }
    for from_movers, rows in ((False, ranking_rows or []), (True, mover_rows or [])):
        for row in rows:
            identity = resolve_canonical_symbol_identity(row)
            sym = identity.canonical_symbol
            if sym is None:
                # Which symbol the row is about cannot be told: close every one it names.
                for named in identity.named_symbols:
                    union.add(named)
                    _add_reasons(named, [MALFORMED_SYMBOL_IDENTITY])
                continue
            symbols.add(sym)
            row_reasons = _reason_list(row.get("disarm_reasons"))
            if id(row) in quarantined_rows or row.get("disarmed") or row_reasons:
                union.add(sym)
            _add_reasons(sym, row_reasons)
            if from_movers:
                occurrences.setdefault(sym, []).append(row)
            else:
                first_ranking_row.setdefault(sym, row)
            stamped_other_scan = (
                SCAN_CODE_DIGEST_FIELD in row and row[SCAN_CODE_DIGEST_FIELD] != digest
            ) or (
                "generated_at_utc" in row
                and (
                    scan_instant is None
                    or _parse_utc_instant(row["generated_at_utc"]) != scan_instant
                )
            )
            if stamped_other_scan or row.get("extreme_mover_eligible") is False:
                forced.add(sym)
    symbols |= union

    entries_raw = movers.get("entries")
    entry_rows = {
        resolve_canonical_symbol_identity(row).canonical_symbol: row
        for row in (entries_raw if isinstance(entries_raw, list) else [])
    }
    # An entry is never authorised on a scan whose market data is not shown to be entitled.
    acquisition = _acquisition_evidence(movers)
    entitled_acquisition = acquisition["entitled_source_present"] is True
    rows_out: list[dict[str, Any]] = []
    for sym in sorted(symbols):
        occs = occurrences.get(sym, [])
        ranking_row = first_ranking_row.get(sym)
        # As the display contract merges a mover: the first occurrence's flag, else the one of
        # its entries row. Only a literal True counts.
        flag_source: Mapping[str, Any] = {}
        if occs and "extreme_mover_eligible" in occs[0]:
            flag_source = occs[0]
        elif isinstance(entry_rows.get(sym), Mapping):
            flag_source = entry_rows[sym]
        raw_flag = flag_source.get("extreme_mover_eligible") is True and sym not in forced
        disarmed = sym in union
        eligible = raw_flag and not disarmed and source_reason is None
        inventory = evaluate_mtf_bar_inventory(
            _ranking_row_bar_slots(ranking_row),
            symbol=sym,
            scan_id=scan_id,
            as_of_utc=generated_raw,
        )
        authorized = {
            side: bool(
                eligible
                and entitled_acquisition
                and inventory["can_emit_unanimity_entry"]
                and inventory["direction"] == _SIDE_DIRECTION[side]
                and calibration["sides"][side]["status"] == CALIBRATION_QUALIFIED
            )
            for side in CALIBRATION_SIDES
        }
        rows_out.append(
            {
                "symbol": sym,
                "eligible": bool(eligible),
                "extreme_mover_eligible": bool(raw_flag),
                "disarmed": disarmed,
                "disarm_reasons": list(reasons_by_sym.get(sym, [])),
                "unavailable_reason": source_reason,
                "forced_ineligible": sym in forced,
                "mtf_inventory": inventory,
                "four_of_five_observed": inventory["four_of_five_observed"],
                "mega_trend_unanimous": inventory["mega_trend_unanimous"],
                "entry_authorized_by_side": authorized,
            }
        )
    return {
        "ranking_contract_version": RANKING_CONTRACT_VERSION,
        "source_unavailable_reason": source_reason,
        "ranking_status": RANKING_STATUS_CURRENT if source_reason is None else source_reason,
        "scan_pair_result": scan_pair,
        "freshness_result": freshness,
        "publisher_code_digest": publisher_digest,
        "acquisition_evidence": acquisition,
        "calibration": calibration,
        "disarmed_symbols_union": frozenset(union),
        "disarmed_symbols": sorted(union),
        "rows": rows_out,
        "counts": {
            "total": len(rows_out),
            "eligible": sum(1 for row in rows_out if row["eligible"]),
            "disarmed": sum(1 for row in rows_out if row["disarmed"]),
        },
    }


CLOSING_INCENTIVE_ENTRY_CONTRACT_SCHEMA: Final[str] = "tier0.large-cap-closing-incentive-entry.v1"
DESIGNATED_CLOSING_INCENTIVE_PAPER_ACCOUNT: Final[str] = "ALPACA_PA2"
DESIGNATED_CLOSING_INCENTIVE_LANE_ID: Final[str] = "L2_STRUCTURAL_TREND"
CLOSING_INCENTIVE_ALLOWED_SESSIONS: Final[tuple[str, ...]] = (
    "POWER_HOUR",
    "MOC_IMBALANCE",
    "AFTER_HOURS",
)
CLOSING_INCENTIVE_LARGE_CAP_TIERS: Final[tuple[str, ...]] = (
    "TIER_1_MEGA_FLAGSHIP_LIQUID",
    "TIER_2_MID_INSTITUTIONAL_LIQUID",
)
CLOSING_INCENTIVE_MIN_PRICE_USD: Final[Decimal] = Decimal("10.00")
CLOSING_INCENTIVE_MIN_ADV_USD: Final[Decimal] = Decimal("25000000")
CLOSING_INCENTIVE_MIN_MARKET_CAP_USD: Final[Decimal] = Decimal("10000000000")
CLOSING_INCENTIVE_MAX_SPREAD_BPS: Final[Decimal] = Decimal("18")
CLOSING_INCENTIVE_MAX_GRAND_RANK: Final[int] = 25
CLOSING_INCENTIVE_MIN_QUALITY_SCORE: Final[Decimal] = Decimal("75.0")
CLOSING_INCENTIVE_H128_MAX_CHASE_BPS: Final[Decimal] = Decimal("250")
CLOSING_INCENTIVE_REQUIRED_FINALITY_SLOTS: Final[tuple[str, ...]] = ("1m", "5m")
CLOSING_INCENTIVE_AFTER_HOURS_COLLAR_BPS: Final[Decimal] = Decimal("35")
CLOSING_INCENTIVE_RTH_CLOSE_COLLAR_BPS: Final[Decimal] = Decimal("15")
CLOSING_INCENTIVE_RISK_PER_TRADE_PCT: Final[Decimal] = Decimal("0.0050")
CLOSING_INCENTIVE_MAX_NOTIONAL_PCT: Final[Decimal] = Decimal("0.35")
_FORBIDDEN_LANE_ACCOUNT_TOKENS: Final[tuple[str, ...]] = ("live", "funded", "prod", "real")
_H128_ADMITTED_BANDS: Final[frozenset[str]] = frozenset(
    {"CALM_FOLLOW_THROUGH", "NORMAL_CONTINUATION", "EARLY_NON_CHASED"}
)
_ALLOWED_US_EXCHANGES: Final[frozenset[str]] = frozenset(
    {"NASDAQ", "NYSE", "AMEX", "ARCA", "BATS", "IEX"}
)
_CANONICAL_SYMBOL_RE: Final[re.Pattern[str]] = re.compile(r"^[A-Z][A-Z0-9.\-]{0,14}$")
_CLOSING_INCENTIVE_NY_TZ: Final[ZoneInfo] = ZoneInfo("America/New_York")
_BPS_DIVISOR: Final[Decimal] = Decimal("10000")
_MAX_PRICE_USD: Final[Decimal] = Decimal("1000000")


def _is_in_dual_sealed_holdout(ts_utc: datetime) -> bool:
    """Return True if timestamp falls inside 2026-10-02..2026-10-15 in UTC or ET."""
    utc_dt = ts_utc.astimezone(UTC)
    utc_d = utc_dt.date()
    ny_d = utc_dt.astimezone(_CLOSING_INCENTIVE_NY_TZ).date()
    return (date(2026, 10, 2) <= utc_d <= date(2026, 10, 15)) or (
        date(2026, 10, 2) <= ny_d <= date(2026, 10, 15)
    )


def _derive_nyse_closing_window(ts_utc: datetime) -> str | None:
    """Derive authoritative NYSE closing-incentive window from a UTC timestamp.

    Uses ``pandas_market_calendars`` NYSE schedule (handles holidays & early closes):
    - ``POWER_HOUR``: ``[market_close - 60m, market_close - 10m)``
    - ``MOC_IMBALANCE``: ``[market_close - 10m, market_close)``
    - ``AFTER_HOURS``: ``[market_close, 20:00 ET)``
    """
    utc_dt = ts_utc.astimezone(UTC)
    et_dt = utc_dt.astimezone(_CLOSING_INCENTIVE_NY_TZ)
    ny_d = et_dt.date()
    nyse = mcal.get_calendar("NYSE")
    sched = nyse.schedule(start_date=ny_d, end_date=ny_d)
    if sched.empty:
        return None
    market_close_utc = sched.iloc[0]["market_close"].to_pydatetime().astimezone(UTC)
    ah_end_et = datetime(ny_d.year, ny_d.month, ny_d.day, 20, 0, tzinfo=_CLOSING_INCENTIVE_NY_TZ)
    ah_end_utc = ah_end_et.astimezone(UTC)
    if (
        market_close_utc - timedelta(minutes=60)
        <= utc_dt
        < market_close_utc - timedelta(minutes=10)
    ):
        return "POWER_HOUR"
    if market_close_utc - timedelta(minutes=10) <= utc_dt < market_close_utc:
        return "MOC_IMBALANCE"
    if market_close_utc <= utc_dt < ah_end_utc:
        return "AFTER_HOURS"
    return None


def _coerce_finite_decimal(value: Any, *, field_name: str) -> Decimal:
    """Strictly convert numeric input to finite ``Decimal`` (rejects ``bool``, NaN, Inf)."""
    if isinstance(value, bool):
        raise ValueError(f"{field_name} rejects bool")
    if isinstance(value, Decimal):
        dec = value
    elif isinstance(value, int):
        dec = Decimal(value)
    elif isinstance(value, str) and value.strip() and "_" not in value:
        try:
            dec = Decimal(value.strip())
        except InvalidOperation as exc:
            raise ValueError(f"{field_name} invalid Decimal: {value!r}") from exc
    else:
        raise ValueError(f"{field_name} requires Decimal, int, or decimal string, got {value!r}")
    if not dec.is_finite():
        raise ValueError(f"{field_name} must be finite, got {value!r}")
    return dec


def _verify_live_risk_kernel_sha256() -> bool:
    """Hash the actual imported ``tier0_sota.risk`` module file (zero caller override)."""
    risk_mod_file = getattr(_risk, "__file__", None)
    if not isinstance(risk_mod_file, str) or not risk_mod_file:
        return False
    target = Path(risk_mod_file).resolve()
    try:
        actual = hashlib.sha256(target.read_bytes()).hexdigest()
    except OSError:
        return False
    return actual == RISK_KERNEL_SHA256


class ClosingIncentiveEntryCandidate(BaseModel):
    """Fail-closed input contract for designated ``ALPACA_PA2`` large-cap closing entries."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    symbol: str = Field(min_length=1)
    exchange: str = Field(min_length=1)
    side: Literal["LONG", "SHORT"]
    designated_account: str = Field(min_length=1)
    designated_lane_id: str = Field(min_length=1)
    session_window: str = Field(min_length=1)
    entry_price: Decimal
    market_cap_usd: Decimal
    adv_usd: Decimal
    spread_bps: Decimal
    grand_rank: int | None = None
    opportunity_quality_score: Decimal
    symbol_quality_tier: str = Field(min_length=1)
    halted: bool
    luld_paused: bool
    ssr_active: bool
    nbbo_verified: bool
    disarmed: bool
    h128_advisory_band: str
    h128_chase_excursion_bps: Decimal
    mtf_bar_slots: Mapping[str, Mapping[str, Any]]
    scan_id: str | None = None
    as_of_utc: str | None = None
    account_equity_usd: Decimal
    unprotected_shares_count: int
    extended_hours_protected_ratio: Decimal
    desired_stop_price: Decimal | None = None
    desired_take_profit_price: Decimal | None = None
    paper_only: bool = True
    live_execution_enabled: bool = False
    semi_auto_confirmed: bool = False
    order_eligible: bool = False
    risk_kernel_sha256: str = RISK_KERNEL_SHA256

    @field_validator(
        "entry_price",
        "market_cap_usd",
        "adv_usd",
        "spread_bps",
        "opportunity_quality_score",
        "h128_chase_excursion_bps",
        "account_equity_usd",
        "extended_hours_protected_ratio",
        mode="before",
    )
    @classmethod
    def _validate_required_decimal(cls, value: Any, info: Any) -> Decimal:
        return _coerce_finite_decimal(value, field_name=str(info.field_name))

    @field_validator("desired_stop_price", "desired_take_profit_price", mode="before")
    @classmethod
    def _validate_optional_decimal(cls, value: Any, info: Any) -> Decimal | None:
        if value is None:
            return None
        return _coerce_finite_decimal(value, field_name=str(info.field_name))

    @field_validator("unprotected_shares_count", mode="before")
    @classmethod
    def _validate_strict_int(cls, value: Any) -> int:
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError("unprotected_shares_count must be strict int")
        return value

    @field_validator("grand_rank", mode="before")
    @classmethod
    def _validate_optional_int(cls, value: Any) -> int | None:
        if value is None:
            return None
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError("grand_rank must be strict int or None")
        return value

    @field_validator(
        "halted",
        "luld_paused",
        "ssr_active",
        "nbbo_verified",
        "disarmed",
        "paper_only",
        "live_execution_enabled",
        "semi_auto_confirmed",
        "order_eligible",
        mode="before",
    )
    @classmethod
    def _validate_strict_bool(cls, value: Any, info: Any) -> bool:
        if type(value) is not bool:
            raise ValueError(f"{info.field_name} must be strict bool")
        return value


class ClosingIncentiveProtectionSpec(BaseModel):
    """Atomic 100% Rule-612 bracket / stop-limit protection envelope."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    protection_mode: Literal["NATIVE_BRACKET_STOP", "COLLARED_STOP_LIMIT_SUPERVISED"]
    entry_price_rule612: Decimal
    stop_price_rule612: Decimal
    stop_limit_price_rule612: Decimal
    take_profit_price_rule612: Decimal | None
    stop_loss_pct: Decimal
    qty_shares: int = Field(gt=0)
    unprotected_shares_count: Literal[0] = 0
    extended_hours_protected_ratio: Decimal
    outside_rth: bool
    risk_kernel_sha256: str


class ClosingIncentiveEntryDecision(BaseModel):
    """Deterministic fail-closed verdict emitted by the closing-incentive entry gate."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal["tier0.large-cap-closing-incentive-entry.v1"] = (
        CLOSING_INCENTIVE_ENTRY_CONTRACT_SCHEMA
    )
    admitted: bool
    designated_account: str
    designated_lane_id: str
    canonical_symbol: str | None
    exchange: str
    canonical_instrument_id: str | None
    side: Literal["LONG", "SHORT"]
    session_window: str
    blocking_reasons: tuple[str, ...]
    protection: ClosingIncentiveProtectionSpec | None
    paper_only: Literal[True] = True
    live_execution_enabled: Literal[False] = False
    semi_auto_confirmed: Literal[False] = False
    order_eligible: Literal[False] = False
    risk_kernel_sha256: str
    decision_sha256: str


def _compute_decision_sha256(payload: Mapping[str, Any]) -> str:
    canonical = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
        default=str,
    ).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def evaluate_large_cap_closing_incentive_entry(
    candidate: ClosingIncentiveEntryCandidate,
) -> ClosingIncentiveEntryDecision:
    """Evaluate a large-cap closing-incentive candidate strictly for ``ALPACA_PA2``.

    Enforces imported ``tier0_sota.risk`` SHA-256 verification (no caller path override),
    paper-only custody locks, canonical symbol + exchange allowlist, NYSE schedule-verified
    closing window, liquidity/ADV/market-cap/spread/Rule-612/halt-free filters, attested
    ``1m`` & ``5m`` closed-bar finality, strict ``H128`` allowlist + anti-chase collar, and
    atomic 100% Rule-612 stop-limit worst-case loss-bounded sizing with zero runtime ``assert``.
    """
    reasons: list[str] = []
    acct_u = candidate.designated_account.strip().upper()
    lane_u = candidate.designated_lane_id.strip().upper()
    sess_u = candidate.session_window.strip().upper()
    exch_u = candidate.exchange.strip().upper()
    tier_u = candidate.symbol_quality_tier.strip().upper()
    h128_u = candidate.h128_advisory_band.strip().upper()

    # 1. Immutable risk kernel SHA-256 — fail IMMEDIATELY before calling any _risk function.
    if candidate.risk_kernel_sha256 != RISK_KERNEL_SHA256 or not _verify_live_risk_kernel_sha256():
        tamper_payload = {
            "schema_version": CLOSING_INCENTIVE_ENTRY_CONTRACT_SCHEMA,
            "admitted": False,
            "designated_account": acct_u,
            "designated_lane_id": lane_u,
            "canonical_symbol": None,
            "exchange": exch_u,
            "canonical_instrument_id": None,
            "side": candidate.side,
            "session_window": sess_u,
            "blocking_reasons": ("RISK_KERNEL_SHA256_MISMATCH",),
            "protection": None,
            "paper_only": True,
            "live_execution_enabled": False,
            "semi_auto_confirmed": False,
            "order_eligible": False,
            "risk_kernel_sha256": RISK_KERNEL_SHA256,
        }
        return ClosingIncentiveEntryDecision(
            admitted=False,
            designated_account=acct_u,
            designated_lane_id=lane_u,
            canonical_symbol=None,
            exchange=exch_u,
            canonical_instrument_id=None,
            side=candidate.side,
            session_window=sess_u,
            blocking_reasons=("RISK_KERNEL_SHA256_MISMATCH",),
            protection=None,
            paper_only=True,
            live_execution_enabled=False,
            semi_auto_confirmed=False,
            order_eligible=False,
            risk_kernel_sha256=RISK_KERNEL_SHA256,
            decision_sha256=_compute_decision_sha256(tamper_payload),
        )
    if candidate.paper_only is not True:
        reasons.append("PAPER_ONLY_REQUIRED")
    if candidate.live_execution_enabled is not False:
        reasons.append("LIVE_EXECUTION_FORBIDDEN")
    if candidate.semi_auto_confirmed is not False:
        reasons.append("SEMI_AUTO_CONFIRMED_MUST_BE_FALSE")
    if candidate.order_eligible is not False:
        reasons.append("ORDER_ELIGIBLE_MUST_BE_FALSE")

    lowered_target = f"{acct_u}:{lane_u}".lower()
    if any(tok in lowered_target for tok in _FORBIDDEN_LANE_ACCOUNT_TOKENS):
        reasons.append("FORBIDDEN_LIVE_OR_FUNDED_LANE_TOKEN")
    if acct_u != DESIGNATED_CLOSING_INCENTIVE_PAPER_ACCOUNT:
        reasons.append("DESIGNATED_ACCOUNT_MISMATCH")
    if lane_u != DESIGNATED_CLOSING_INCENTIVE_LANE_ID:
        reasons.append("DESIGNATED_LANE_ID_MISMATCH")

    # 2. Canonical symbol + exchange identity & market microstructure / Rule-612 / halt filters
    sym_id = resolve_canonical_symbol_identity({"symbol": candidate.symbol})
    canonical_sym = sym_id.canonical_symbol
    if (
        canonical_sym is None
        or sym_id.malformed_reason is not None
        or not _CANONICAL_SYMBOL_RE.match(canonical_sym)
    ):
        reasons.append(MALFORMED_SYMBOL_IDENTITY)
    if exch_u not in _ALLOWED_US_EXCHANGES:
        reasons.append("UNSUPPORTED_EXCHANGE")
    canonical_instrument_id = (
        f"{exch_u}:{canonical_sym}"
        if (
            canonical_sym is not None
            and sym_id.malformed_reason is None
            and _CANONICAL_SYMBOL_RE.match(canonical_sym)
            and exch_u in _ALLOWED_US_EXCHANGES
        )
        else None
    )

    if candidate.disarmed:
        reasons.append("SYMBOL_DISARMED")
    if candidate.halted or candidate.luld_paused:
        reasons.append("SYMBOL_HALTED_OR_LULD_PAUSED")
    if candidate.side == "SHORT" and candidate.ssr_active and not candidate.nbbo_verified:
        reasons.append("SSR_SHORT_NBBO_UNVERIFIED")
    if candidate.side == "SHORT" and sess_u == "OVERNIGHT":
        reasons.append("ALPACA_OVERNIGHT_SHORT_UNSUPPORTED")

    if candidate.entry_price < CLOSING_INCENTIVE_MIN_PRICE_USD:
        reasons.append("PRICE_BELOW_LARGE_CAP_FLOOR")
    if candidate.entry_price <= Decimal("0") or candidate.entry_price > _MAX_PRICE_USD:
        reasons.append("ENTRY_PRICE_OUT_OF_RANGE")
    else:
        q_entry = _risk.quantize_rule_612(candidate.entry_price, side=candidate.side, is_stop=False)
        if candidate.entry_price != q_entry:
            reasons.append("ENTRY_PRICE_OFF_RULE_612_GRID")

    if candidate.market_cap_usd < CLOSING_INCENTIVE_MIN_MARKET_CAP_USD:
        reasons.append("MARKET_CAP_BELOW_LARGE_CAP_FLOOR")
    if candidate.adv_usd < CLOSING_INCENTIVE_MIN_ADV_USD:
        reasons.append("ADV_BELOW_LIQUIDITY_FLOOR")
    if candidate.spread_bps < Decimal("0") or (
        candidate.spread_bps > CLOSING_INCENTIVE_MAX_SPREAD_BPS
    ):
        reasons.append("SPREAD_ABOVE_MAX_BPS")
    if tier_u not in CLOSING_INCENTIVE_LARGE_CAP_TIERS:
        reasons.append("SYMBOL_QUALITY_TIER_INELIGIBLE")

    # 3. Closing-incentive signal gate (authoritative NYSE schedule, rank, quality, 1m+5m, H128)
    holdout_hit = False
    if sess_u not in CLOSING_INCENTIVE_ALLOWED_SESSIONS:
        reasons.append("SESSION_OUTSIDE_CLOSING_INCENTIVE_WINDOW")
    as_of_dt = _parse_utc_instant(candidate.as_of_utc) if candidate.as_of_utc else None
    if as_of_dt is None:
        reasons.append("AS_OF_UTC_MISSING_OR_INVALID")
    else:
        if _is_in_dual_sealed_holdout(as_of_dt):
            holdout_hit = True
        derived_window = _derive_nyse_closing_window(as_of_dt)
        if derived_window is None:
            reasons.append("TIMESTAMP_OUTSIDE_NYSE_CLOSING_SCHEDULE")
        elif sess_u != derived_window:
            reasons.append("SESSION_WINDOW_TIMESTAMP_MISMATCH")

    # Firewall every supplied bar timestamp (incl. nested producer_finality) against holdout.
    _ts_field_keys = ("bar_close_utc", "source_bar_close_utc")
    for slot_data in candidate.mtf_bar_slots.values():
        if not isinstance(slot_data, Mapping):
            continue
        mappings_to_check: list[Mapping[str, Any]] = [slot_data]
        pf = slot_data.get("producer_finality")
        if isinstance(pf, Mapping):
            mappings_to_check.append(pf)
        for m in mappings_to_check:
            for ts_key in _ts_field_keys:
                raw_ts = m.get(ts_key)
                if raw_ts is None:
                    continue
                parsed = _parse_utc_instant(raw_ts)
                if parsed is None:
                    reasons.append("MALFORMED_BAR_TIMESTAMP")
                elif _is_in_dual_sealed_holdout(parsed):
                    holdout_hit = True
    if holdout_hit:
        reasons.append("SEALED_HOLDOUT_WINDOW_REJECTED")

    if candidate.desired_stop_price is not None and (
        candidate.desired_stop_price <= Decimal("0")
        or candidate.desired_stop_price > _MAX_PRICE_USD
    ):
        reasons.append("DESIRED_STOP_PRICE_OUT_OF_RANGE")
    if candidate.desired_take_profit_price is not None and (
        candidate.desired_take_profit_price <= Decimal("0")
        or candidate.desired_take_profit_price > _MAX_PRICE_USD
    ):
        reasons.append("DESIRED_TAKE_PROFIT_PRICE_OUT_OF_RANGE")

    if candidate.account_equity_usd <= Decimal("0"):
        reasons.append("ACCOUNT_EQUITY_NON_POSITIVE")

    if (
        candidate.grand_rank is None
        or candidate.grand_rank < 1
        or candidate.grand_rank > CLOSING_INCENTIVE_MAX_GRAND_RANK
    ):
        reasons.append("GRAND_RANK_OUT_OF_BOUNDS")
    if candidate.opportunity_quality_score < CLOSING_INCENTIVE_MIN_QUALITY_SCORE:
        reasons.append("OPPORTUNITY_QUALITY_BELOW_FLOOR")

    expected_vote = 1 if candidate.side == "LONG" else -1
    for iv in CLOSING_INCENTIVE_REQUIRED_FINALITY_SLOTS:
        slot = candidate.mtf_bar_slots.get(iv)
        verdict = evaluate_bar_finality(
            slot,
            expected_symbol=canonical_sym or "",
            expected_interval=iv,
            expected_scan_id=candidate.scan_id,
            as_of_utc=candidate.as_of_utc,
        )
        if (
            verdict.get("bar_state") != BAR_STATE_CLOSED
            or verdict.get("finality_attested") is not True
        ):
            reasons.append(f"BAR_FINALITY_UNATTESTED_{iv.upper()}")
        elif verdict.get("vote") != expected_vote:
            reasons.append(f"BAR_DIRECTION_MISMATCH_{iv.upper()}")
        else:
            pf = slot.get("producer_finality") if isinstance(slot, Mapping) else None
            pf_exch = (
                pf.get("exchange").strip().upper()
                if isinstance(pf, Mapping) and isinstance(pf.get("exchange"), str)
                else ""
            )
            if not pf_exch or pf_exch != exch_u:
                reasons.append(f"BAR_EXCHANGE_MISMATCH_{iv.upper()}")

    # Strict allowlist: empty/unknown/misspelled/climax H128 bands ALL fail closed.
    if (
        h128_u not in _H128_ADMITTED_BANDS
        or candidate.h128_chase_excursion_bps < Decimal("0")
        or candidate.h128_chase_excursion_bps > CLOSING_INCENTIVE_H128_MAX_CHASE_BPS
    ):
        reasons.append("H128_ANTI_CHASE_COLLAR_BREACH")

    # 4. Atomic 100% Rule-612 stop-limit worst-case loss-bounded sizing
    if candidate.unprotected_shares_count != 0:
        reasons.append("UNPROTECTED_SHARES_NONZERO")
    if candidate.extended_hours_protected_ratio != Decimal("1.0"):
        reasons.append("EXTENDED_HOURS_PROTECTION_INCOMPLETE")

    protection: ClosingIncentiveProtectionSpec | None = None
    if not reasons:
        try:
            collar_bps = (
                CLOSING_INCENTIVE_AFTER_HOURS_COLLAR_BPS
                if sess_u == "AFTER_HOURS"
                else CLOSING_INCENTIVE_RTH_CLOSE_COLLAR_BPS
            )
            collar_frac = collar_bps / _BPS_DIVISOR
            effective_max_loss_pct = (
                _risk.MAX_STOP_LOSS_PCT
                if candidate.desired_stop_price is not None
                else max(
                    Decimal("0.0010"),
                    _risk.MAX_STOP_LOSS_PCT - collar_frac - Decimal("0.0005"),
                )
            )
            stop_px = _risk.compute_capped_stop_price(
                candidate.entry_price,
                candidate.side,
                max_loss_pct=effective_max_loss_pct,
                desired_stop=candidate.desired_stop_price,
            )
            trigger_loss_pct = abs(candidate.entry_price - stop_px) / candidate.entry_price
            if (
                trigger_loss_pct <= Decimal("0")
                or trigger_loss_pct > _risk.MAX_STOP_LOSS_PCT
                or _risk.quantize_rule_612(stop_px, side=candidate.side, is_stop=True) != stop_px
            ):
                reasons.append("RULE_612_STOP_INVARIANT_VIOLATION")
            else:
                raw_limit = (
                    stop_px * (Decimal("1") - collar_frac)
                    if candidate.side == "LONG"
                    else stop_px * (Decimal("1") + collar_frac)
                )
                # Quantize limit strictly outward-safe relative to stop trigger.
                stop_limit_px = _risk.quantize_rule_612(
                    max(_risk.TICK_SUB_DOLLAR, raw_limit),
                    side=candidate.side,
                    is_stop=False,
                )
                # Enforce trigger-to-limit ordering and worst-case loss <= MAX_STOP_LOSS_PCT.
                ordering_ok = (
                    stop_limit_px <= stop_px
                    if candidate.side == "LONG"
                    else stop_limit_px >= stop_px
                )
                worst_case_loss_pct = (
                    abs(candidate.entry_price - stop_limit_px) / candidate.entry_price
                )
                if not ordering_ok:
                    reasons.append("STOP_LIMIT_COLLAR_ORDERING_VIOLATION")
                elif (
                    worst_case_loss_pct <= Decimal("0")
                    or worst_case_loss_pct > _risk.MAX_STOP_LOSS_PCT
                ):
                    reasons.append("COLLARED_STOP_LIMIT_EXCEEDS_MAX_LOSS")
                tp_px: Decimal | None = None
                if candidate.desired_take_profit_price is not None:
                    tp_px = _risk.quantize_rule_612(
                        candidate.desired_take_profit_price,
                        side=candidate.side,
                        is_stop=False,
                    )
                    if (candidate.side == "LONG" and tp_px <= candidate.entry_price) or (
                        candidate.side == "SHORT" and tp_px >= candidate.entry_price
                    ):
                        reasons.append("TAKE_PROFIT_WRONG_SIDE")
                if not reasons:
                    qty = _risk.size_position_by_risk(
                        equity=candidate.account_equity_usd,
                        entry_price=candidate.entry_price,
                        stop_price=stop_limit_px,
                        risk_per_trade_pct=CLOSING_INCENTIVE_RISK_PER_TRADE_PCT,
                        max_notional_pct=CLOSING_INCENTIVE_MAX_NOTIONAL_PCT,
                    )
                    if qty <= 0:
                        reasons.append("SIZED_QTY_ZERO")
                    else:
                        outside_rth = sess_u == "AFTER_HOURS"
                        prot_mode: Literal[
                            "NATIVE_BRACKET_STOP", "COLLARED_STOP_LIMIT_SUPERVISED"
                        ] = (
                            "COLLARED_STOP_LIMIT_SUPERVISED"
                            if outside_rth
                            else "NATIVE_BRACKET_STOP"
                        )
                        protection = ClosingIncentiveProtectionSpec(
                            protection_mode=prot_mode,
                            entry_price_rule612=candidate.entry_price,
                            stop_price_rule612=stop_px,
                            stop_limit_price_rule612=stop_limit_px,
                            take_profit_price_rule612=tp_px,
                            stop_loss_pct=worst_case_loss_pct,
                            qty_shares=qty,
                            unprotected_shares_count=0,
                            extended_hours_protected_ratio=Decimal("1.0"),
                            outside_rth=outside_rth,
                            risk_kernel_sha256=RISK_KERNEL_SHA256,
                        )
        except ValueError as exc:
            reasons.append(f"RISK_KERNEL_REJECTED:{exc.__class__.__name__}")

    admitted = len(reasons) == 0 and protection is not None
    core_payload = {
        "schema_version": CLOSING_INCENTIVE_ENTRY_CONTRACT_SCHEMA,
        "admitted": admitted,
        "designated_account": acct_u,
        "designated_lane_id": lane_u,
        "canonical_symbol": canonical_sym,
        "exchange": exch_u,
        "canonical_instrument_id": canonical_instrument_id,
        "side": candidate.side,
        "session_window": sess_u,
        "blocking_reasons": tuple(reasons),
        "protection": protection.model_dump(mode="json") if protection is not None else None,
        "paper_only": True,
        "live_execution_enabled": False,
        "semi_auto_confirmed": False,
        "order_eligible": False,
        "risk_kernel_sha256": RISK_KERNEL_SHA256,
    }
    return ClosingIncentiveEntryDecision(
        admitted=admitted,
        designated_account=acct_u,
        designated_lane_id=lane_u,
        canonical_symbol=canonical_sym,
        exchange=exch_u,
        canonical_instrument_id=canonical_instrument_id,
        side=candidate.side,
        session_window=sess_u,
        blocking_reasons=tuple(reasons),
        protection=protection,
        paper_only=True,
        live_execution_enabled=False,
        semi_auto_confirmed=False,
        order_eligible=False,
        risk_kernel_sha256=RISK_KERNEL_SHA256,
        decision_sha256=_compute_decision_sha256(core_payload),
    )


__all__ = [
    "BAR_STATE_CLOSED",
    "BAR_STATE_FORMING",
    "BAR_STATE_PENDING",
    "BAR_STATE_UNAVAILABLE",
    "BOUND_KIND_ONE_WAY_TIMESTAMP",
    "BOUND_KIND_PAIRED_TWO_WAY_EXCHANGE",
    "BOUND_KIND_SAME_BOOT_BOOTTIME",
    "BOUND_KIND_SYMMETRIC_MEASURED_BOUND",
    "CALIBRATION_AVAILABLE",
    "CALIBRATION_EVIDENCE_INVALID",
    "CALIBRATION_EVIDENCE_NOT_SUPPLIED",
    "CALIBRATION_NOT_QUALIFIED",
    "CALIBRATION_QUALIFIED",
    "CALIBRATION_SIDES",
    "CALIBRATION_UNAVAILABLE",
    "CLOSING_INCENTIVE_AFTER_HOURS_COLLAR_BPS",
    "CLOSING_INCENTIVE_ALLOWED_SESSIONS",
    "CLOSING_INCENTIVE_ENTRY_CONTRACT_SCHEMA",
    "CLOSING_INCENTIVE_H128_MAX_CHASE_BPS",
    "CLOSING_INCENTIVE_LARGE_CAP_TIERS",
    "CLOSING_INCENTIVE_MAX_GRAND_RANK",
    "CLOSING_INCENTIVE_MAX_NOTIONAL_PCT",
    "CLOSING_INCENTIVE_MAX_SPREAD_BPS",
    "CLOSING_INCENTIVE_MIN_ADV_USD",
    "CLOSING_INCENTIVE_MIN_MARKET_CAP_USD",
    "CLOSING_INCENTIVE_MIN_PRICE_USD",
    "CLOSING_INCENTIVE_MIN_QUALITY_SCORE",
    "CLOSING_INCENTIVE_REQUIRED_FINALITY_SLOTS",
    "CLOSING_INCENTIVE_RISK_PER_TRADE_PCT",
    "CLOSING_INCENTIVE_RTH_CLOSE_COLLAR_BPS",
    "DAILY_BAR_REASONS",
    "DAILY_TIMEFRAME_SLOT",
    "DEPENDS_ON_1M_UNAVAILABLE",
    "DESIGNATED_CLOSING_INCENTIVE_LANE_ID",
    "DESIGNATED_CLOSING_INCENTIVE_PAPER_ACCOUNT",
    "FRESHNESS_AVAILABLE",
    "GRAND_MARKET_RANKING_SCHEMA",
    "INTRADAY_BAR_REASONS",
    "INTRADAY_TIMEFRAME_SLOTS",
    "MALFORMED_SYMBOL_IDENTITY",
    "MTF_TIMEFRAME_SLOTS",
    "NO_QUALIFYING_ENTRY_RULE",
    "OFFSET_MODE_ABSOLUTE_BOUND",
    "OFFSET_MODE_MIDPOINT_RADIUS",
    "OFFSET_MODE_SAME_TIMEBASE",
    "OFFSET_MODE_SIGNED_INTERVAL",
    "OFFSET_MODE_UNVERIFIED",
    "PERMITTED_FEED_SOURCE_PREFIXES",
    "PERMITTED_MARKET_DATA_FEEDS",
    "PUBLICATION_FRESHNESS_CEILING_SECONDS",
    "PUBLICATION_FRESHNESS_CEILING_US",
    "RANKING_CONTRACT_VERSION",
    "RANKING_STATUS_CURRENT",
    "RISK_KERNEL_SHA256",
    "SAME_BOOT_BOUND_PROVENANCE",
    "SOURCE_BAR_CLOSE_INVALID",
    "SOURCE_BAR_CLOSE_NOT_PUBLISHED",
    "SOURCE_BAR_FINALITY_NOT_ATTESTED",
    "SOURCE_BAR_FORMING",
    "SOURCE_FRESHNESS_CEILING_SECONDS",
    "SOURCE_FRESHNESS_CEILING_US",
    "SOURCE_PRIOR_CLOSE_FALLBACK_USED",
    "SOURCE_PRIOR_SESSION_NOT_PUBLISHED",
    "SOURCE_VOTE_MISSING",
    "TV_ALERT_EVENT_ID_PREFIX",
    "UNAVAILABLE_CLOCK_UNVERIFIED",
    "UNAVAILABLE_DIGEST_MISMATCH",
    "UNAVAILABLE_INVALID",
    "UNAVAILABLE_MISSING",
    "UNAVAILABLE_PUBLISHER_DIGEST_MISMATCH",
    "UNAVAILABLE_STALE",
    "VALID_VOTES",
    "VOTE_INT_TO_LABEL",
    "VOTE_LABEL_TO_INT",
    "WHOLE_MARKET_MOVERS_SCHEMA",
    "ClockObservation",
    "ClockOffsetEvidence",
    "ClosingIncentiveEntryCandidate",
    "ClosingIncentiveEntryDecision",
    "ClosingIncentiveProtectionSpec",
    "SymbolIdentityResult",
    "build_scan_id",
    "build_unattested_scanner_bar_inventory",
    "capture_observer_clock_evidence",
    "capture_scan_clock_evidence",
    "compute_tv_alert_event_id",
    "evaluate_bar_finality",
    "evaluate_calibration_pin",
    "evaluate_clock_freshness",
    "evaluate_daily_bar_finality",
    "evaluate_large_cap_closing_incentive_entry",
    "evaluate_mtf_bar_inventory",
    "evaluate_shared_ranking_gate",
    "evaluate_two_stage_freshness",
    "normalize_vote",
    "resolve_canonical_symbol_identity",
    "verify_release_code_digest",
]
