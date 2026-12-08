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
from collections.abc import Mapping
from datetime import UTC, date, datetime
from decimal import Decimal, InvalidOperation
from typing import Any, Final, Literal
from zoneinfo import ZoneInfo

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from tier0_sota.live.xs_ranker import H128_ORIENTATION, H128Orientation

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
    "PreGateMode",
    "is_adverse_dilution_sec_flag",
    "is_exempt_sec_flag",
    "is_sealed_holdout_timestamp",
]
