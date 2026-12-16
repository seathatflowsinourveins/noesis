"""14-Field Prospective PAPER Schema Bridge & Deterministic `$0`-Token Pre-Gate (Item 717).

Ports and hardens the proven deterministic `DetPreGate` (`25d6ebae`) with dual-mode
PIT / prospective-paper enforcement and the unified 14-field `AlertTelemetryPacketV3`
(`schema="tier0.alert-after-perf-h128.v3"`) schema bridge:
- BOTH `mode="prewall_pit"` and `mode="prospective_paper"` unconditionally HARD-BLOCK
  the Oct 2-15, 2026 sealed holdout (`2026-10-02T00:00:00Z .. 2026-10-15T23:59:59Z`)
  with reason `SEALED_HOLDOUT_VIOLATION`.
- `mode="prewall_pit"` blocks timestamps `> 2026-10-01T23:59:59Z`.
- `mode="prospective_paper"` requires timestamps `>= 2026-12-01T00:00:00Z` (rejecting
  Oct 2-Nov 30 and pre-Oct 2 as out-of-window).
- Preserves all Priority-1 fail-closed governance/safety guards and exact SEC filing
  exemption constants (`STRAIGHT_DEBT_424B5`, `WKSI_S3ASR_ROUTINE`).
- Enforces `order_eligible: Literal[False] = False` at both Pydantic schema and pre-gate
  decision layers.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal, InvalidOperation
from typing import Any, Final, Literal
from zoneinfo import ZoneInfo

import polars as pl
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from tier0_sota.live.xs_ranker import (
    DEFAULT_MIN_COHORT_SIZE,
    H128_ORIENTATION,
    H128AdvisoryBand,
    H128Orientation,
    classify_h128_advisory_band,
    compute_xs_ranks_polars,
)

PreGateMode = Literal["prewall_pit", "prospective_paper"]

ALERT_PACKET_V3_SCHEMA: Final[Literal["tier0.alert-after-perf-h128.v3"]] = (
    "tier0.alert-after-perf-h128.v3"
)
ALLOWED_PAPER_PORT: Final[int] = 4002
FORBIDDEN_LIVE_PORTS: Final[frozenset[int]] = frozenset({4001, 7496, 8798, 8796})
ALLOWED_PAPER_LANE: Final[Literal["PAPER_OBSERVATIONAL_UNGATED"]] = "PAPER_OBSERVATIONAL_UNGATED"

MAX_ALERT_AGE_SEC: Final[float] = 45.0
MAX_ABS_CLOCK_SKEW_SEC: Final[float] = 5.0
MAX_RULE612_RISK_PCT: Final[Decimal] = Decimal("2.00")
DAILY_DD_FUSE_PCT: Final[Decimal] = Decimal("-1.50")

NY_TZ: Final[ZoneInfo] = ZoneInfo("America/New_York")
PREWALL_MAX_UTC: Final[datetime] = datetime(2026, 10, 1, 23, 59, 59, 999999, tzinfo=UTC)
SEALED_HOLDOUT_START_UTC: Final[datetime] = datetime(2026, 10, 2, 0, 0, 0, tzinfo=UTC)
SEALED_HOLDOUT_END_EXCLUSIVE_UTC: Final[datetime] = datetime(2026, 10, 16, 0, 0, 0, tzinfo=UTC)
SEALED_HOLDOUT_START_DATE: Final[date] = date(2026, 10, 2)
SEALED_HOLDOUT_END_DATE: Final[date] = date(2026, 10, 15)
PROSPECTIVE_PAPER_START_UTC: Final[datetime] = datetime(2026, 12, 1, 0, 0, 0, tzinfo=UTC)

EXEMPT_SEC_FLAGS: Final[frozenset[str]] = frozenset(
    {
        "STRAIGHT_DEBT_424B5",
        "WKSI_S3ASR_ROUTINE",
    }
)
ADVERSE_DILUTION_SEC_FLAGS: Final[frozenset[str]] = frozenset(
    {
        "ATM_424B5_DILUTION",
        "EQUITY_OFFERING_424B5",
        "SHELF_TAKEDOWN_DILUTIVE",
        "S1_RESALE_OVERHANG",
        "S3_BABY_SHELF_DILUTION",
        "CONVERTIBLE_TOXIC_PIPE",
        "WARRANT_INDUCEMENT_8K",
        "GOING_CONCERN_10K_10Q",
        "REVERSE_SPLIT_8K",
    }
)

# The 14 prospective PAPER fields discovered absent from Dec 2026 PAPER logs (Wave 14-T4 Slice 3).
PROSPECTIVE_14_FIELDS: Final[tuple[str, ...]] = (
    "xs_pct_rank_1m",
    "xs_rank_jump_3m",
    "xs_pct_rank_sec",
    "rvol_at_time",
    "vwap_dist_atr",
    "spread_bps",
    "sec_flag",
    "halt_proximity_flag",
    "day_event_crowding_count",
    "barstate_isconfirmed",
    "alert_age_sec",
    "clock_skew_sec",
    "coverage_manifest_readable",
    "port",
)

_REQUIRED_RAW_FIELDS: Final[frozenset[str]] = frozenset(
    {
        "case_id",
        "symbol",
        "filed_at_utc",
        "bar_ts_utc",
        "session_bucket",
        "trigger_family",
        "lane",
        "xs_pct_rank_1m",
        "xs_rank_jump_3m",
        "xs_rank_jump",
        "rvol_at_time",
        "vwap_dist_atr",
        "spread_bps",
        "sec_flag",
        "halt_proximity_flag",
        "day_event_crowding_count",
        "barstate_isconfirmed",
        "alert_age_sec",
        "clock_skew_sec",
        "coverage_manifest_readable",
        "port",
        "daily_change_pct",
        "ret_from_open_pct",
        "upper_wick_frac",
        "rule612_risk_pct",
        "daily_dd_pct",
    }
)


def _parse_utc_timestamp(value: Any, *, field_name: str) -> datetime:
    if isinstance(value, datetime):
        dt = value
    elif isinstance(value, str):
        raw = value.strip()
        if not raw:
            raise ValueError(f"{field_name} must be a non-empty ISO-8601 UTC timestamp")
        if raw.endswith(("Z", "z")):
            raw = raw[:-1] + "+00:00"
        dt = datetime.fromisoformat(raw)
    else:
        raise ValueError(f"{field_name} must be datetime or ISO-8601 string, got {value!r}")
    if dt.tzinfo is None or dt.utcoffset() is None:
        raise ValueError(f"{field_name} must be timezone-aware, got {value!r}")
    return dt.astimezone(UTC)


def _parse_finite_decimal(value: Any, *, field_name: str) -> Decimal:
    if isinstance(value, bool):
        raise ValueError(f"{field_name} must be a finite Decimal, got bool {value!r}")
    if isinstance(value, Decimal):
        dec = value
    elif isinstance(value, (int, float, str)):
        try:
            dec = Decimal(str(value))
        except InvalidOperation as exc:
            raise ValueError(f"{field_name} is not a valid Decimal: {value!r}") from exc
    else:
        raise ValueError(f"{field_name} must be a finite Decimal, got {value!r}")
    if not dec.is_finite():
        raise ValueError(f"{field_name} must be finite, got {value!r}")
    return dec


def _require_finite_float(value: Any, *, field_name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field_name} must be a finite float, got {value!r}")
    out = float(value)
    if not math.isfinite(out):
        raise ValueError(f"{field_name} must be finite, got {value!r}")
    return out


def is_sealed_holdout_timestamp(ts_utc: datetime) -> bool:
    """Return True if timestamp falls inside the Oct 2-15, 2026 sealed holdout (UTC or ET)."""
    utc_dt = _parse_utc_timestamp(ts_utc, field_name="ts_utc")
    if SEALED_HOLDOUT_START_UTC <= utc_dt < SEALED_HOLDOUT_END_EXCLUSIVE_UTC:
        return True
    et_date = utc_dt.astimezone(NY_TZ).date()
    return SEALED_HOLDOUT_START_DATE <= et_date <= SEALED_HOLDOUT_END_DATE


def is_exempt_sec_flag(sec_flag: str) -> bool:
    """Return True iff `sec_flag` is an explicitly exempt non-dilutive SEC filing tag."""
    return sec_flag.strip().upper() in EXEMPT_SEC_FLAGS


def is_adverse_dilution_sec_flag(sec_flag: str) -> bool:
    """Return True iff `sec_flag` is a known adverse dilution/distress SEC filing tag."""
    normalized = sec_flag.strip().upper()
    if normalized in EXEMPT_SEC_FLAGS:
        return False
    return normalized in ADVERSE_DILUTION_SEC_FLAGS


class AlertTelemetryPacketV3(BaseModel):
    """Unified 14-field + ranker telemetry schema (`tier0.alert-after-perf-h128.v3`).

    Pydantic strictly enforces `order_eligible: Literal[False] = False`.
    """

    model_config = ConfigDict(extra="forbid", frozen=True, populate_by_name=True)

    schema_version: Literal["tier0.alert-after-perf-h128.v3"] = Field(
        default=ALERT_PACKET_V3_SCHEMA,
        alias="schema",
    )
    case_id: str = Field(min_length=1)
    symbol: str = Field(min_length=1)
    filed_at_utc: datetime
    bar_ts_utc: datetime
    session_bucket: str = Field(min_length=1)
    trigger_family: str = Field(min_length=1)
    lane: str = Field(min_length=1)

    # 14 prospective PAPER fields (Wave 14-T4 Slice 3)
    xs_pct_rank_1m: float
    xs_rank_jump_3m: float
    xs_pct_rank_sec: float | None = None
    rvol_at_time: float
    vwap_dist_atr: float
    spread_bps: float
    sec_flag: str
    halt_proximity_flag: bool
    day_event_crowding_count: int = Field(ge=0)
    barstate_isconfirmed: bool
    alert_age_sec: float
    clock_skew_sec: float
    coverage_manifest_readable: bool
    port: int

    # Additional owner-mandated candle & cross-sectional jump fields
    daily_change_pct: float
    ret_from_open_pct: float
    upper_wick_frac: float
    xs_rank_jump: float

    # Priority-1 governance & risk guard fields
    rule612_risk_pct: Decimal
    daily_dd_pct: Decimal
    live_execution_enabled: bool = False
    semi_auto_confirmed: bool = False
    h128_orientation: H128Orientation = H128_ORIENTATION
    order_eligible: Literal[False] = False

    @field_validator("filed_at_utc", "bar_ts_utc", mode="before")
    @classmethod
    def _validate_timestamps(cls, value: Any) -> datetime:
        return _parse_utc_timestamp(value, field_name="timestamp")

    @field_validator("rule612_risk_pct", "daily_dd_pct", mode="before")
    @classmethod
    def _validate_decimals(cls, value: Any) -> Decimal:
        return _parse_finite_decimal(value, field_name="decimal_field")

    @field_validator(
        "xs_pct_rank_1m",
        "xs_rank_jump_3m",
        "xs_rank_jump",
        "rvol_at_time",
        "vwap_dist_atr",
        "spread_bps",
        "alert_age_sec",
        "clock_skew_sec",
        "daily_change_pct",
        "ret_from_open_pct",
        "upper_wick_frac",
    )
    @classmethod
    def _validate_finite_floats(cls, value: float) -> float:
        return _require_finite_float(value, field_name="float_field")

    @field_validator("xs_pct_rank_1m", "upper_wick_frac")
    @classmethod
    def _validate_unit_interval(cls, value: float) -> float:
        if not (0.0 <= value <= 1.0):
            raise ValueError(f"Expected value in [0.0, 1.0], got {value!r}")
        return value

    @field_validator("xs_rank_jump_3m", "xs_rank_jump")
    @classmethod
    def _validate_jump_bounds(cls, value: float) -> float:
        if not (-1.0 <= value <= 1.0):
            raise ValueError(f"Expected jump in [-1.0, 1.0], got {value!r}")
        return value

    @field_validator("xs_pct_rank_sec")
    @classmethod
    def _validate_optional_rank_sec(cls, value: float | None) -> float | None:
        if value is None:
            return None
        v = _require_finite_float(value, field_name="xs_pct_rank_sec")
        if not (0.0 <= v <= 1.0):
            raise ValueError(f"xs_pct_rank_sec must lie in [0.0, 1.0], got {v!r}")
        return v

    @model_validator(mode="after")
    def _validate_jump_match(self) -> AlertTelemetryPacketV3:
        if abs(self.xs_rank_jump - self.xs_rank_jump_3m) > 1e-12:
            raise ValueError(
                "xs_rank_jump and xs_rank_jump_3m must match "
                f"(got {self.xs_rank_jump!r} vs {self.xs_rank_jump_3m!r})"
            )
        return self


class PreGateDecision(BaseModel):
    """Deterministic `$0`-token pre-gate output (always `order_eligible=False`)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    mode: PreGateMode
    case_id: str
    blocked: bool
    pregate_bypass: bool
    verdict: Literal["BLOCK_GOVERNANCE_OR_PIT_VIOLATION"] | None = None
    reason_codes: tuple[str, ...] = ()
    sec_flag_exempt: bool = False
    sec_flag_adverse: bool = False
    packet: AlertTelemetryPacketV3 | None = None
    order_eligible: Literal[False] = False


class DetPreGate:
    """Fail-closed `$0`-token deterministic governance & PIT pre-gate (`25d6ebae`)."""

    def __init__(self, *, mode: PreGateMode = "prewall_pit") -> None:
        if mode not in ("prewall_pit", "prospective_paper"):
            raise ValueError(f"Unsupported DetPreGate mode: {mode!r}")
        self._mode: PreGateMode = mode

    @property
    def mode(self) -> PreGateMode:
        return self._mode

    def evaluate(
        self,
        raw_payload: Mapping[str, Any] | str | bytes | AlertTelemetryPacketV3,
        *,
        mode: PreGateMode | None = None,
    ) -> PreGateDecision:
        """Evaluate raw JSON/mapping/packet against all Priority-1 fail-closed guards."""
        active_mode: PreGateMode = self._mode if mode is None else mode
        if active_mode not in ("prewall_pit", "prospective_paper"):
            raise ValueError(f"Unsupported DetPreGate mode: {active_mode!r}")

        if isinstance(raw_payload, AlertTelemetryPacketV3):
            payload: dict[str, Any] = raw_payload.model_dump(by_alias=True)
        elif isinstance(raw_payload, (str, bytes)):
            try:
                decoded = json.loads(raw_payload)
            except (json.JSONDecodeError, UnicodeDecodeError):
                return PreGateDecision(
                    mode=active_mode,
                    case_id="MALFORMED_JSON",
                    blocked=True,
                    pregate_bypass=True,
                    verdict="BLOCK_GOVERNANCE_OR_PIT_VIOLATION",
                    reason_codes=("MALFORMED_JSON",),
                )
            if not isinstance(decoded, Mapping):
                return PreGateDecision(
                    mode=active_mode,
                    case_id="MALFORMED_JSON",
                    blocked=True,
                    pregate_bypass=True,
                    verdict="BLOCK_GOVERNANCE_OR_PIT_VIOLATION",
                    reason_codes=("MALFORMED_JSON_NON_OBJECT",),
                )
            payload = dict(decoded)
        elif isinstance(raw_payload, Mapping):
            payload = dict(raw_payload)
        else:
            return PreGateDecision(
                mode=active_mode,
                case_id="INVALID_PAYLOAD_TYPE",
                blocked=True,
                pregate_bypass=True,
                verdict="BLOCK_GOVERNANCE_OR_PIT_VIOLATION",
                reason_codes=("INVALID_PAYLOAD_TYPE",),
            )

        case_id_raw = payload.get("case_id")
        case_id = (
            case_id_raw.strip()
            if isinstance(case_id_raw, str) and case_id_raw.strip()
            else "UNKNOWN_CASE"
        )

        reasons: list[str] = []

        # 1. Missing required fields check.
        missing = sorted(k for k in _REQUIRED_RAW_FIELDS if k not in payload or payload[k] is None)
        if missing:
            reasons.append("MISSING_REQUIRED_FIELDS")

        # 2. Explicit order_eligible fail-closed guard even before Pydantic validation.
        if "order_eligible" in payload and payload["order_eligible"] is not False:
            reasons.append("ORDER_ELIGIBLE_MUST_BE_FALSE")

        # 3. Validate packet with Pydantic v2 (strict schema).
        packet: AlertTelemetryPacketV3 | None = None
        if not missing:
            try:
                packet = AlertTelemetryPacketV3.model_validate(payload)
            except ValidationError:
                reasons.append("SCHEMA_VALIDATION_FAILED")

        # 4. Run Priority-1 governance, PIT/holdout, and risk checks (even if schema had minor
        # issues we still extract explicit reason codes for maximum observability).
        port_val = payload.get("port")
        if isinstance(port_val, bool) or not isinstance(port_val, int):
            reasons.append("INVALID_PAPER_PORT")
        elif port_val in FORBIDDEN_LIVE_PORTS:
            reasons.append("FORBIDDEN_LIVE_PORT")
        elif port_val != ALLOWED_PAPER_PORT:
            reasons.append("INVALID_PAPER_PORT")

        if payload.get("lane") != ALLOWED_PAPER_LANE:
            reasons.append("INVALID_PAPER_LANE")

        if payload.get("barstate_isconfirmed") is not True:
            reasons.append("UNCONFIRMED_BAR")

        if payload.get("live_execution_enabled") is True:
            reasons.append("LIVE_EXECUTION_ENABLED_FORBIDDEN")

        if payload.get("semi_auto_confirmed") is True:
            reasons.append("SEMI_AUTO_CONFIRMED_FORBIDDEN")

        if payload.get("coverage_manifest_readable") is not True:
            reasons.append("COVERAGE_MANIFEST_UNREADABLE")

        # Alert freshness and clock skew checks.
        try:
            age_val = _require_finite_float(
                payload.get("alert_age_sec"), field_name="alert_age_sec"
            )
            if age_val < 0.0 or age_val > MAX_ALERT_AGE_SEC:
                reasons.append("ALERT_AGE_OUT_OF_BOUNDS")
        except ValueError:
            reasons.append("ALERT_AGE_OUT_OF_BOUNDS")

        try:
            skew_val = _require_finite_float(
                payload.get("clock_skew_sec"), field_name="clock_skew_sec"
            )
            if abs(skew_val) > MAX_ABS_CLOCK_SKEW_SEC:
                reasons.append("CLOCK_SKEW_OUT_OF_BOUNDS")
        except ValueError:
            reasons.append("CLOCK_SKEW_OUT_OF_BOUNDS")

        # Exact Decimal risk & drawdown fuse checks.
        try:
            risk_pct = _parse_finite_decimal(
                payload.get("rule612_risk_pct"), field_name="rule612_risk_pct"
            )
            if risk_pct < Decimal("0") or risk_pct > MAX_RULE612_RISK_PCT:
                reasons.append("RULE612_RISK_LIMIT_EXCEEDED")
        except ValueError:
            reasons.append("RULE612_RISK_LIMIT_EXCEEDED")

        try:
            dd_pct = _parse_finite_decimal(payload.get("daily_dd_pct"), field_name="daily_dd_pct")
            if dd_pct <= DAILY_DD_FUSE_PCT:
                reasons.append("DAILY_DRAWDOWN_FUSE_BREACHED")
        except ValueError:
            reasons.append("DAILY_DRAWDOWN_FUSE_BREACHED")

        # Mode-aware PIT & unconditional Oct 2-15 sealed holdout checks on timestamps.
        for ts_field in ("filed_at_utc", "bar_ts_utc"):
            raw_ts = payload.get(ts_field)
            if raw_ts is None:
                continue
            try:
                ts_utc = _parse_utc_timestamp(raw_ts, field_name=ts_field)
            except ValueError:
                reasons.append("INVALID_TIMESTAMP")
                continue

            if is_sealed_holdout_timestamp(ts_utc):
                reasons.append("SEALED_HOLDOUT_VIOLATION")
            elif active_mode == "prewall_pit" and ts_utc > PREWALL_MAX_UTC:
                reasons.append("POST_PREWALL_CUTOFF_VIOLATION")
            elif active_mode == "prospective_paper" and ts_utc < PROSPECTIVE_PAPER_START_UTC:
                reasons.append("PROSPECTIVE_PAPER_OUT_OF_WINDOW")

        # Deduplicate while preserving deterministic order.
        dedup_reasons = tuple(dict.fromkeys(reasons))

        sec_flag_raw = payload.get("sec_flag")
        sec_flag_str = sec_flag_raw if isinstance(sec_flag_raw, str) else ""
        sec_exempt = is_exempt_sec_flag(sec_flag_str)
        sec_adverse = is_adverse_dilution_sec_flag(sec_flag_str)

        if dedup_reasons or packet is None:
            return PreGateDecision(
                mode=active_mode,
                case_id=case_id,
                blocked=True,
                pregate_bypass=True,
                verdict="BLOCK_GOVERNANCE_OR_PIT_VIOLATION",
                reason_codes=dedup_reasons or ("SCHEMA_VALIDATION_FAILED",),
                sec_flag_exempt=sec_exempt,
                sec_flag_adverse=sec_adverse,
                packet=None,
            )

        return PreGateDecision(
            mode=active_mode,
            case_id=packet.case_id,
            blocked=False,
            pregate_bypass=False,
            verdict=None,
            reason_codes=(),
            sec_flag_exempt=sec_exempt,
            sec_flag_adverse=sec_adverse,
            packet=packet,
        )


H128_DETPREGATE_PROJECTION_SCHEMA: Final[Literal["tier0.h128-detpregate-projection.v1"]] = (
    "tier0.h128-detpregate-projection.v1"
)


class H128DetPreGateRowProjectionV1(BaseModel):
    """Strict ``extra="forbid"`` additive H128 + DetPreGate projection for one NMS symbol."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal["tier0.h128-detpregate-projection.v1"] = (
        H128_DETPREGATE_PROJECTION_SCHEMA
    )
    symbol: str = Field(min_length=1)
    h128_orientation: H128Orientation = H128_ORIENTATION
    h128_advisory_band: H128AdvisoryBand | None = None
    xs_pct_rank_1m: float | None = None
    xs_rank_jump: float | None = None
    xs_rank_jump_3m: float | None = None
    xs_pct_rank_sec: float | None = None
    daily_change_pct: float | None = None
    ret_from_open_pct: float | None = None
    upper_wick_frac: float | None = None
    cohort_size: int = Field(ge=0)
    cohort_valid: bool
    pregate_mode: PreGateMode
    pregate_passed: bool
    pregate_verdict: Literal["BLOCK_GOVERNANCE_OR_PIT_VIOLATION"] | None = None
    pregate_reason_codes: tuple[str, ...] = ()
    sec_flag: str = "NONE"
    order_eligible: Literal[False] = False

    @model_validator(mode="after")
    def _validate_semantic_invariants(self) -> H128DetPreGateRowProjectionV1:
        sym = self.symbol.strip().upper()
        if not sym or sym != self.symbol:
            raise ValueError("symbol must be canonical stripped uppercase")
        for fname in (
            "xs_pct_rank_1m",
            "xs_rank_jump",
            "xs_rank_jump_3m",
            "xs_pct_rank_sec",
            "daily_change_pct",
            "ret_from_open_pct",
            "upper_wick_frac",
        ):
            val = getattr(self, fname)
            if val is not None and not math.isfinite(val):
                raise ValueError(f"{fname} must be finite")
        if self.xs_pct_rank_1m is not None and not (0.0 <= self.xs_pct_rank_1m <= 1.0):
            raise ValueError("xs_pct_rank_1m must lie in [0.0, 1.0]")
        if self.xs_pct_rank_sec is not None and not (0.0 <= self.xs_pct_rank_sec <= 1.0):
            raise ValueError("xs_pct_rank_sec must lie in [0.0, 1.0]")
        if self.xs_rank_jump is not None and not (-1.0 <= self.xs_rank_jump <= 1.0):
            raise ValueError("xs_rank_jump must lie in [-1.0, 1.0]")
        if self.xs_rank_jump_3m is not None and not (-1.0 <= self.xs_rank_jump_3m <= 1.0):
            raise ValueError("xs_rank_jump_3m must lie in [-1.0, 1.0]")
        if self.upper_wick_frac is not None and not (0.0 <= self.upper_wick_frac <= 1.0):
            raise ValueError("upper_wick_frac must lie in [0.0, 1.0]")
        if not self.cohort_valid and self.pregate_passed:
            raise ValueError("pregate_passed cannot be True when cohort_valid is False")
        if self.pregate_passed:
            if self.pregate_verdict is not None:
                raise ValueError("pregate_verdict must be None when pregate_passed is True")
            if self.pregate_reason_codes:
                raise ValueError("pregate_reason_codes must be empty when pregate_passed is True")
            if self.h128_advisory_band is None or self.xs_pct_rank_1m is None:
                raise ValueError("passing projection requires band and xs_pct_rank_1m")
        else:
            if self.pregate_verdict != "BLOCK_GOVERNANCE_OR_PIT_VIOLATION":
                raise ValueError(
                    "blocked projection requires pregate_verdict=BLOCK_GOVERNANCE_OR_PIT_VIOLATION"
                )
            if not self.pregate_reason_codes:
                raise ValueError("blocked projection requires at least one pregate_reason_code")
        return self


class H128DetPreGateSummaryV1(BaseModel):
    """Strict ``extra="forbid"`` additive H128 + DetPreGate summary for a whole NMS scan."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal["tier0.h128-detpregate-projection.v1"] = (
        H128_DETPREGATE_PROJECTION_SCHEMA
    )
    h128_orientation: H128Orientation = H128_ORIENTATION
    pregate_mode: PreGateMode
    cohort_size: int = Field(ge=0)
    cohort_valid: bool
    evaluated_count: int = Field(ge=0)
    pregate_passed_count: int = Field(ge=0)
    pregate_blocked_count: int = Field(ge=0)
    climax_exhaustion_count: int = Field(ge=0)
    antichase_caution_count: int = Field(ge=0)
    crowded_day_defer_count: int = Field(ge=0)
    daemon_5s_defer_count: int = Field(ge=0)
    calm_admit_count: int = Field(ge=0)
    order_eligible: Literal[False] = False

    @model_validator(mode="after")
    def _validate_summary_invariants(self) -> H128DetPreGateSummaryV1:
        if self.evaluated_count != self.pregate_passed_count + self.pregate_blocked_count:
            raise ValueError(
                "evaluated_count must equal pregate_passed_count + pregate_blocked_count"
            )
        band_sum = (
            self.climax_exhaustion_count
            + self.antichase_caution_count
            + self.crowded_day_defer_count
            + self.daemon_5s_defer_count
            + self.calm_admit_count
        )
        if band_sum > self.evaluated_count:
            raise ValueError("sum of advisory band counts cannot exceed evaluated_count")
        if not self.cohort_valid and self.pregate_passed_count > 0:
            raise ValueError("pregate_passed_count must be 0 when cohort_valid is False")
        return self


def _opt_finite_float(raw: Any) -> float | None:
    if raw is None or isinstance(raw, bool):
        return None
    try:
        val = float(raw)
    except (TypeError, ValueError):
        return None
    return val if math.isfinite(val) else None


def _bar_field(bar: Any, *names: str) -> Any:
    if isinstance(bar, Mapping):
        for name in names:
            if name in bar and bar[name] is not None:
                return bar[name]
        return None
    for name in names:
        val = getattr(bar, name, None)
        if val is not None:
            return val
    return None


def _resolve_projection_mode(as_of_dt: datetime, explicit_mode: PreGateMode | None) -> PreGateMode:
    if explicit_mode is not None:
        return explicit_mode
    return "prewall_pit" if as_of_dt <= PREWALL_MAX_UTC else "prospective_paper"


def _derive_row_sec_flag(row: Mapping[str, Any]) -> str:
    raw_flag = str(row.get("sec_flag") or "").strip().upper()
    if raw_flag in ADVERSE_DILUTION_SEC_FLAGS:
        return raw_flag
    if row.get("dilution_risk_flag") is True:
        return "SHELF_TAKEDOWN_DILUTIVE"
    fund = row.get("fundamental_quality")
    if isinstance(fund, Mapping) and fund.get("dilution_risk_flag") is True:
        return "SHELF_TAKEDOWN_DILUTIVE"
    if raw_flag in EXEMPT_SEC_FLAGS or raw_flag == "NONE":
        return raw_flag
    return "NONE"


def evaluate_nms_cross_section_h128_pregate(
    *,
    candidates: Sequence[Mapping[str, Any]],
    snap_meta: Mapping[str, Mapping[str, Any]] | None = None,
    bars_map: Mapping[str, Sequence[Any]] | None = None,
    as_of_utc: str | datetime,
    session_bucket: str = "RTH_CORE",
    scan_code_digest: str | None = None,
    mode: PreGateMode | None = None,
    min_cohort_size: int = DEFAULT_MIN_COHORT_SIZE,
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    """Run ``xs_ranker`` H128 + ``$0``-token ``DetPreGate`` over a live NMS cross-section.

    Strictly advisory and anti-chase (`order_eligible=False`, never boosts momentum scores).
    Returns ``(by_symbol_projections, summary_projection)`` validated against ``extra="forbid"``
    Pydantic v2 models (`tier0.h128-detpregate-projection.v1`).
    """
    # Merge candidate rows + NMS sweep snapshot metadata (candidates take precedence).
    meta_by_sym: dict[str, dict[str, Any]] = {}
    if isinstance(snap_meta, Mapping):
        for raw_sym, raw_val in snap_meta.items():
            if not isinstance(raw_val, Mapping):
                continue
            sym = str(raw_sym or "").strip().upper()
            if sym:
                meta_by_sym[sym] = dict(raw_val)
    for item in candidates:
        if not isinstance(item, Mapping):
            continue
        sym = str(item.get("symbol") or "").strip().upper()
        if not sym:
            continue
        if sym in meta_by_sym:
            meta_by_sym[sym] = {**meta_by_sym[sym], **dict(item)}
        else:
            meta_by_sym[sym] = dict(item)

    try:
        as_of_dt = _parse_utc_timestamp(as_of_utc, field_name="as_of_utc")
    except ValueError:
        invalid_mode: PreGateMode = (
            mode if mode in ("prewall_pit", "prospective_paper") else "prospective_paper"
        )
        blocked_projs = {
            sym: H128DetPreGateRowProjectionV1(
                symbol=sym,
                cohort_size=0,
                cohort_valid=False,
                pregate_mode=invalid_mode,
                pregate_passed=False,
                pregate_verdict="BLOCK_GOVERNANCE_OR_PIT_VIOLATION",
                pregate_reason_codes=("INVALID_DECISION_TIMESTAMP",),
                sec_flag=_derive_row_sec_flag(meta),
            ).model_dump(mode="json")
            for sym, meta in sorted(meta_by_sym.items())
        }
        invalid_summary = H128DetPreGateSummaryV1(
            pregate_mode=invalid_mode,
            cohort_size=0,
            cohort_valid=False,
            evaluated_count=len(blocked_projs),
            pregate_passed_count=0,
            pregate_blocked_count=len(blocked_projs),
            climax_exhaustion_count=0,
            antichase_caution_count=0,
            crowded_day_defer_count=0,
            daemon_5s_defer_count=0,
            calm_admit_count=0,
        ).model_dump(mode="json")
        return blocked_projs, invalid_summary

    active_mode = _resolve_projection_mode(as_of_dt, mode)
    gate = DetPreGate(mode=active_mode)
    eff_session = str(session_bucket or "RTH_CORE").strip().upper() or "RTH_CORE"
    digest_tok = (
        str(scan_code_digest).strip().lower()
        if isinstance(scan_code_digest, str) and scan_code_digest.strip()
        else "nodigest"
    )
    stamp_tok = as_of_dt.strftime("%Y%m%dT%H%M%SZ")

    if not meta_by_sym:
        empty_summary = H128DetPreGateSummaryV1(
            pregate_mode=active_mode,
            cohort_size=0,
            cohort_valid=False,
            evaluated_count=0,
            pregate_passed_count=0,
            pregate_blocked_count=0,
            climax_exhaustion_count=0,
            antichase_caution_count=0,
            crowded_day_defer_count=0,
            daemon_5s_defer_count=0,
            calm_admit_count=0,
        ).model_dump(mode="json")
        return {}, empty_summary

    # Build multi-bar Polars frame when 1m bars_map is populated across a valid cohort;
    # otherwise construct a single-timestamp cross-section snapshot frame at as_of_dt.
    bar_rows: list[dict[str, Any]] = []
    bars_map_syms_used: set[str] = set()
    if isinstance(bars_map, Mapping):
        for sym, meta in sorted(meta_by_sym.items()):
            seq = bars_map.get(sym)
            if not isinstance(seq, Sequence) or isinstance(seq, (str, bytes)) or not seq:
                continue
            prev_close = _opt_finite_float(meta.get("prev_close") or meta.get("previous_close"))
            sess_open = _opt_finite_float(
                meta.get("session_open") or meta.get("daily_open") or meta.get("open")
            )
            parsed_sym_bars: list[tuple[datetime, float, float, float, float]] = []
            for bar in seq:
                raw_ts = _bar_field(bar, "timestamp", "bar_ts_utc", "t")
                try:
                    b_ts = _parse_utc_timestamp(raw_ts, field_name="bar_ts_utc")
                except ValueError:
                    continue
                if b_ts > as_of_dt:
                    continue
                o_px = _opt_finite_float(_bar_field(bar, "open", "o"))
                h_px = _opt_finite_float(_bar_field(bar, "high", "h"))
                l_px = _opt_finite_float(_bar_field(bar, "low", "l"))
                c_px = _opt_finite_float(_bar_field(bar, "close", "c"))
                if (
                    o_px is None
                    or h_px is None
                    or l_px is None
                    or c_px is None
                    or c_px <= 0.0
                    or o_px <= 0.0
                ):
                    continue
                parsed_sym_bars.append((b_ts, o_px, h_px, l_px, c_px))
            if not parsed_sym_bars:
                continue
            parsed_sym_bars.sort(key=lambda item: item[0])
            # Deduplicate exact timestamps keeping the latest bar record.
            dedup_bars: dict[datetime, tuple[datetime, float, float, float, float]] = {
                item[0]: item for item in parsed_sym_bars
            }
            ordered = [dedup_bars[k] for k in sorted(dedup_bars)]
            eff_open = sess_open if sess_open is not None and sess_open > 0.0 else ordered[0][1]
            if prev_close is None or prev_close <= 0.0:
                chg_pct = _opt_finite_float(
                    meta.get("daily_change_pct")
                    if meta.get("daily_change_pct") is not None
                    else meta.get("change_pct")
                )
                last_c = ordered[-1][4]
                if chg_pct is not None and (1.0 + chg_pct / 100.0) > 0.0:
                    prev_close = last_c / (1.0 + chg_pct / 100.0)
                else:
                    prev_close = eff_open
            rank_sec = _opt_finite_float(meta.get("xs_pct_rank_sec"))
            if rank_sec is not None and not (0.0 <= rank_sec <= 1.0):
                rank_sec = None
            for b_ts, o_px, h_px, l_px, c_px in ordered[-10:]:
                bar_rows.append(
                    {
                        "symbol": sym,
                        "bar_ts_utc": b_ts,
                        "open": o_px,
                        "high": h_px,
                        "low": l_px,
                        "close": c_px,
                        "prev_close": prev_close,
                        "session_open": eff_open,
                        "xs_pct_rank_sec": rank_sec,
                    }
                )
            bars_map_syms_used.add(sym)

    ranked_by_sym: dict[str, dict[str, Any]] = {}
    cohort_size = 0
    cohort_valid = False

    used_real_bars = False
    if len(bars_map_syms_used) >= min_cohort_size and bar_rows:
        df_bars = pl.DataFrame(bar_rows)
        ranked_df = compute_xs_ranks_polars(df_bars, min_cohort_size=min_cohort_size)
        valid_df = ranked_df.filter(pl.col("cohort_valid") & pl.col("xs_pct_rank_1m").is_not_null())
        if valid_df.height > 0:
            latest_bar_ts = valid_df["bar_ts_utc"].max()
            for r in valid_df.filter(pl.col("bar_ts_utc") == latest_bar_ts).to_dicts():
                ranked_by_sym[str(r["symbol"])] = r
            cohort_size = len(ranked_by_sym)
            cohort_valid = cohort_size >= min_cohort_size
            used_real_bars = cohort_valid

    # Snapshot-cross-section fallback when bars_map has fewer than min_cohort_size symbols.
    # Requires explicit real 1m return (`ret_1m_pct`); never fabricates from daily_change_pct.
    if not cohort_valid:
        snap_rows: list[dict[str, Any]] = []
        for sym, meta in sorted(meta_by_sym.items()):
            close_px = _opt_finite_float(
                meta.get("last_price")
                if meta.get("last_price") is not None
                else (meta.get("price") if meta.get("price") is not None else meta.get("close"))
            )
            ret_1m = _opt_finite_float(meta.get("ret_1m_pct"))
            if close_px is None or close_px <= 0.0 or ret_1m is None:
                continue
            open_px = _opt_finite_float(
                meta.get("open") or meta.get("session_open") or meta.get("daily_open")
            )
            if open_px is None or open_px <= 0.0:
                open_px = close_px
            high_px = _opt_finite_float(meta.get("high") or meta.get("daily_high"))
            low_px = _opt_finite_float(meta.get("low") or meta.get("daily_low"))
            eff_high = (
                max(open_px, close_px, high_px) if high_px is not None else max(open_px, close_px)
            )
            eff_low = (
                min(open_px, close_px, low_px) if low_px is not None else min(open_px, close_px)
            )
            chg_pct = _opt_finite_float(
                meta.get("daily_change_pct")
                if meta.get("daily_change_pct") is not None
                else (
                    meta.get("change_pct")
                    if meta.get("change_pct") is not None
                    else meta.get("session_move_pct")
                )
            )
            prev_close = _opt_finite_float(meta.get("prev_close") or meta.get("previous_close"))
            if prev_close is None or prev_close <= 0.0:
                if chg_pct is not None and (1.0 + chg_pct / 100.0) > 0.0:
                    prev_close = close_px / (1.0 + chg_pct / 100.0)
                else:
                    prev_close = open_px
            rank_sec = _opt_finite_float(meta.get("xs_pct_rank_sec"))
            if rank_sec is not None and not (0.0 <= rank_sec <= 1.0):
                rank_sec = None
            raw_bar_ts = meta.get("bar_ts_utc")
            if raw_bar_ts is None:
                continue
            try:
                snap_bar_ts = _parse_utc_timestamp(raw_bar_ts, field_name="bar_ts_utc")
            except ValueError:
                continue
            if snap_bar_ts > as_of_dt:
                continue
            snap_rows.append(
                {
                    "symbol": sym,
                    "bar_ts_utc": snap_bar_ts,
                    "open": open_px,
                    "high": eff_high,
                    "low": eff_low,
                    "close": close_px,
                    "prev_close": prev_close,
                    "session_open": open_px,
                    "ret_1m_pct": ret_1m,
                    "xs_pct_rank_sec": rank_sec,
                }
            )
        if snap_rows:
            ranked_df = compute_xs_ranks_polars(
                pl.DataFrame(snap_rows), min_cohort_size=min_cohort_size
            )
            for r in ranked_df.to_dicts():
                ranked_by_sym[str(r["symbol"])] = r
            valid_snap_count = sum(
                1
                for r in ranked_by_sym.values()
                if r.get("cohort_valid") is True
                and _opt_finite_float(r.get("xs_pct_rank_1m")) is not None
            )
            cohort_size = (
                valid_snap_count if valid_snap_count >= min_cohort_size else len(snap_rows)
            )
            cohort_valid = valid_snap_count >= min_cohort_size

    projections: dict[str, dict[str, Any]] = {}
    passed_n = 0
    blocked_n = 0
    band_counts: dict[str, int] = {
        "CLIMAX_CHASE_EXHAUSTION": 0,
        "ANTICHASE_CAUTION": 0,
        "CROWDED_DAY_DEFER": 0,
        "DAEMON_5S_DEFER": 0,
        "CALM_NON_CHASED_ADMIT": 0,
    }

    for sym in sorted(meta_by_sym):
        meta = meta_by_sym[sym]
        ranked_row = ranked_by_sym.get(sym)
        raw_rank_1m = (
            _opt_finite_float(ranked_row.get("xs_pct_rank_1m"))
            if isinstance(ranked_row, Mapping)
            else None
        )
        row_cohort_valid = bool(
            isinstance(ranked_row, Mapping)
            and ranked_row.get("cohort_valid") is True
            and raw_rank_1m is not None
        )
        if not row_cohort_valid or ranked_row is None or raw_rank_1m is None:
            proj = H128DetPreGateRowProjectionV1(
                symbol=sym,
                cohort_size=cohort_size,
                cohort_valid=False,
                pregate_mode=active_mode,
                pregate_passed=False,
                pregate_verdict="BLOCK_GOVERNANCE_OR_PIT_VIOLATION",
                pregate_reason_codes=("COHORT_SIZE_BELOW_MINIMUM",),
                sec_flag=_derive_row_sec_flag(meta),
            ).model_dump(mode="json")
            projections[sym] = proj
            blocked_n += 1
            continue

        raw_jump_3m = _opt_finite_float(ranked_row.get("xs_rank_jump_3m"))
        if raw_jump_3m is None:
            raw_jump_3m = _opt_finite_float(meta.get("xs_rank_jump_3m"))
        missing_reasons: list[str] = []
        if raw_jump_3m is None:
            missing_reasons.append("MISSING_XS_RANK_JUMP_3M")
        eff_jump = max(-1.0, min(1.0, raw_jump_3m)) if raw_jump_3m is not None else 0.0
        daily_chg = _opt_finite_float(ranked_row.get("daily_change_pct")) or 0.0
        ret_open = _opt_finite_float(ranked_row.get("ret_from_open_pct")) or 0.0
        wick = _opt_finite_float(ranked_row.get("upper_wick_frac")) or 0.0
        wick = max(0.0, min(1.0, wick))
        rank_sec = _opt_finite_float(ranked_row.get("xs_pct_rank_sec"))
        if rank_sec is not None and not (0.0 <= rank_sec <= 1.0):
            rank_sec = None

        raw_trigger = str(
            meta.get("trigger_family")
            or meta.get("setup_mode")
            or meta.get("stage")
            or "BREAKOUT_1M_V3"
        ).strip()
        trigger_family = raw_trigger or "BREAKOUT_1M_V3"
        rvol_val = _opt_finite_float(
            meta.get("tod_rvol")
            if meta.get("tod_rvol") is not None
            else (
                meta.get("rvol_normalized")
                if meta.get("rvol_normalized") is not None
                else meta.get("rvol")
            )
        )
        if rvol_val is None:
            missing_reasons.append("MISSING_RVOL_TELEMETRY")
        eff_rvol = max(0.0, rvol_val) if rvol_val is not None else 0.0
        vwap_atr = _opt_finite_float(meta.get("vwap_dist_atr"))
        if vwap_atr is None:
            vwap_pct = _opt_finite_float(meta.get("vwap_dist_pct"))
            natr_pct = _opt_finite_float(meta.get("natr_pct"))
            if vwap_pct is not None and natr_pct is not None and natr_pct > 0.0:
                vwap_atr = max(-20.0, min(20.0, vwap_pct / (natr_pct * 100.0)))
            else:
                vwap_atr = 0.0
                missing_reasons.append("MISSING_VWAP_DIST_TELEMETRY")
        raw_crowd = meta.get("day_event_crowding_count")
        if isinstance(raw_crowd, int) and not isinstance(raw_crowd, bool) and raw_crowd >= 0:
            crowding = raw_crowd
        else:
            crowding = 0
            missing_reasons.append("MISSING_CROWDING_TELEMETRY")
        spread_val = _opt_finite_float(meta.get("spread_bps"))
        if spread_val is None or spread_val <= 0.0:
            missing_reasons.append("MISSING_SPREAD_TELEMETRY")
            eff_spread = 0.0
        else:
            eff_spread = spread_val
        skew_val = _opt_finite_float(meta.get("clock_skew_sec"))
        if skew_val is None:
            missing_reasons.append("MISSING_CLOCK_SKEW_TELEMETRY")
            eff_skew = 0.0
        else:
            eff_skew = skew_val
        sec_flag = _derive_row_sec_flag(meta)
        bar_ts_raw = ranked_row.get("bar_ts_utc")
        try:
            bar_ts_dt = _parse_utc_timestamp(bar_ts_raw, field_name="bar_ts_utc")
        except ValueError:
            missing_reasons.append("INVALID_BAR_TIMESTAMP")
            bar_ts_dt = as_of_dt

        if bar_ts_dt > as_of_dt:
            missing_reasons.append("FUTURE_BAR_TIMESTAMP")

        raw_filed = meta.get("sec_filing_ts_utc") or meta.get("filed_at_utc")
        filed_dt: datetime | None = None
        if raw_filed is not None:
            try:
                filed_dt = _parse_utc_timestamp(raw_filed, field_name="filed_at_utc")
            except ValueError:
                missing_reasons.append("INVALID_SEC_FILING_TIMESTAMP")
        if meta.get("sec_pit_safe") is False:
            missing_reasons.append("SEC_PROVENANCE_UNVERIFIED")
        if filed_dt is not None and filed_dt > as_of_dt:
            missing_reasons.append("FUTURE_SEC_FILING_TIMESTAMP")
        if sec_flag != "NONE" and filed_dt is None:
            missing_reasons.append("MISSING_SEC_FILING_TIMESTAMP")
        eff_filed_dt = filed_dt if filed_dt is not None else bar_ts_dt

        bar_boundary_closed = bar_ts_dt + timedelta(minutes=1) <= as_of_dt
        if "barstate_isconfirmed" in meta:
            bar_confirmed = meta.get("barstate_isconfirmed") is True
        else:
            bar_confirmed = used_real_bars and bar_boundary_closed
        if not bar_boundary_closed:
            if bar_confirmed:
                missing_reasons.append("UNCONFIRMED_BAR_BOUNDARY")
            bar_confirmed = False
        if "coverage_manifest_readable" in meta:
            cov_readable = meta.get("coverage_manifest_readable") is True
        else:
            cov_readable = False
            missing_reasons.append("MISSING_COVERAGE_READABILITY")

        measured_age = (
            (as_of_dt - (bar_ts_dt + timedelta(minutes=1))).total_seconds()
            if bar_boundary_closed
            else (as_of_dt - bar_ts_dt).total_seconds()
        )
        explicit_age = _opt_finite_float(meta.get("alert_age_sec"))
        if explicit_age is not None:
            if explicit_age < 0.0:
                missing_reasons.append("NEGATIVE_ALERT_AGE")
                alert_age = explicit_age
            else:
                # Fail closed: supplied alert_age_sec cannot mask an older bar timestamp.
                alert_age = max(explicit_age, measured_age)
        else:
            alert_age = measured_age

        band: H128AdvisoryBand | None = None
        if raw_jump_3m is not None:
            band = classify_h128_advisory_band(
                trigger_family=trigger_family,
                session_bucket=eff_session,
                xs_pct_rank_1m=raw_rank_1m,
                xs_rank_jump_3m=eff_jump,
                vwap_dist_atr=vwap_atr,
                rvol_at_time=eff_rvol,
                day_event_crowding_count=crowding,
                xs_pct_rank_sec=rank_sec,
            )
            band_counts[band] += 1

        packet_payload: dict[str, Any] = {
            "schema": ALERT_PACKET_V3_SCHEMA,
            "case_id": f"nms_{active_mode}_{sym}_{stamp_tok}_{digest_tok}",
            "symbol": sym,
            "filed_at_utc": eff_filed_dt.isoformat(),
            "bar_ts_utc": bar_ts_dt.isoformat(),
            "session_bucket": eff_session,
            "trigger_family": trigger_family,
            "lane": ALLOWED_PAPER_LANE,
            "xs_pct_rank_1m": raw_rank_1m,
            "xs_rank_jump_3m": eff_jump,
            "xs_rank_jump": eff_jump,
            "xs_pct_rank_sec": rank_sec,
            "rvol_at_time": eff_rvol,
            "vwap_dist_atr": vwap_atr,
            "spread_bps": eff_spread,
            "sec_flag": sec_flag,
            "halt_proximity_flag": bool(meta.get("halt_proximity_flag", False)),
            "day_event_crowding_count": crowding,
            "barstate_isconfirmed": bar_confirmed,
            "alert_age_sec": round(max(0.0, alert_age), 6),
            "clock_skew_sec": round(eff_skew, 6),
            "coverage_manifest_readable": cov_readable,
            "port": ALLOWED_PAPER_PORT,
            "daily_change_pct": daily_chg,
            "ret_from_open_pct": ret_open,
            "upper_wick_frac": wick,
            "rule612_risk_pct": "1.00",
            "daily_dd_pct": "-0.25",
            "live_execution_enabled": False,
            "semi_auto_confirmed": False,
            "h128_orientation": H128_ORIENTATION,
            "order_eligible": False,
        }
        decision = gate.evaluate(packet_payload)
        all_reasons = tuple(dict.fromkeys([*missing_reasons, *decision.reason_codes]))
        row_blocked = bool(decision.blocked or missing_reasons)
        if row_blocked:
            blocked_n += 1
        else:
            passed_n += 1
        proj = H128DetPreGateRowProjectionV1(
            symbol=sym,
            h128_advisory_band=band,
            xs_pct_rank_1m=round(raw_rank_1m, 6),
            xs_rank_jump=round(eff_jump, 6) if raw_jump_3m is not None else None,
            xs_rank_jump_3m=round(raw_jump_3m, 6) if raw_jump_3m is not None else None,
            xs_pct_rank_sec=round(rank_sec, 6) if rank_sec is not None else None,
            daily_change_pct=round(daily_chg, 6),
            ret_from_open_pct=round(ret_open, 6),
            upper_wick_frac=round(wick, 6),
            cohort_size=cohort_size,
            cohort_valid=True,
            pregate_mode=active_mode,
            pregate_passed=not row_blocked,
            pregate_verdict="BLOCK_GOVERNANCE_OR_PIT_VIOLATION" if row_blocked else None,
            pregate_reason_codes=all_reasons,
            sec_flag=sec_flag,
        ).model_dump(mode="json")
        projections[sym] = proj

    summary = H128DetPreGateSummaryV1(
        pregate_mode=active_mode,
        cohort_size=cohort_size,
        cohort_valid=cohort_valid,
        evaluated_count=len(projections),
        pregate_passed_count=passed_n,
        pregate_blocked_count=blocked_n,
        climax_exhaustion_count=band_counts["CLIMAX_CHASE_EXHAUSTION"],
        antichase_caution_count=band_counts["ANTICHASE_CAUTION"],
        crowded_day_defer_count=band_counts["CROWDED_DAY_DEFER"],
        daemon_5s_defer_count=band_counts["DAEMON_5S_DEFER"],
        calm_admit_count=band_counts["CALM_NON_CHASED_ADMIT"],
    ).model_dump(mode="json")
    return projections, summary


__all__ = [
    "ADVERSE_DILUTION_SEC_FLAGS",
    "ALERT_PACKET_V3_SCHEMA",
    "ALLOWED_PAPER_LANE",
    "ALLOWED_PAPER_PORT",
    "DAILY_DD_FUSE_PCT",
    "EXEMPT_SEC_FLAGS",
    "FORBIDDEN_LIVE_PORTS",
    "MAX_ABS_CLOCK_SKEW_SEC",
    "MAX_ALERT_AGE_SEC",
    "MAX_RULE612_RISK_PCT",
    "PREWALL_MAX_UTC",
    "PROSPECTIVE_14_FIELDS",
    "PROSPECTIVE_PAPER_START_UTC",
    "SEALED_HOLDOUT_END_DATE",
    "SEALED_HOLDOUT_END_EXCLUSIVE_UTC",
    "SEALED_HOLDOUT_START_DATE",
    "SEALED_HOLDOUT_START_UTC",
    "AlertTelemetryPacketV3",
    "DetPreGate",
    "PreGateDecision",
    "H128_DETPREGATE_PROJECTION_SCHEMA",
    "H128DetPreGateRowProjectionV1",
    "H128DetPreGateSummaryV1",
    "PreGateMode",
    "evaluate_nms_cross_section_h128_pregate",
    "is_adverse_dilution_sec_flag",
    "is_exempt_sec_flag",
    "is_sealed_holdout_timestamp",
]
