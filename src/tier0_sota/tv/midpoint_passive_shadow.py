"""Opt-In Direct-Upstream Track-2 Midpoint Passive (E2_MID_15S + B0) Shadow Telemetry Adapter.

Operationalizes Wave 38A's pre-wall OOS empirical finding strictly as an opt-in shadow telemetry
adapter without mutating production paper defaults, exit ladders, or ``src/tier0_sota/risk.py``:

- **Track 1 (``TRACK_1_TECHNICAL_SECTOR_MID_LARGE``):** Fail-closed aggressive-only
  (``passive_mode_allowed=False`` -> ``TRACK1_AGGRESSIVE_ONLY_PASSIVE_BLOCKED``), codifying
  Wave 38A's ``RIVN +647.99 bps`` Reg-NMS Rule-612 ``ROUND_FLOOR`` adverse-selection proof
  (``-665.85 bps`` OOS26 gap on ``E4_P75_30S``).
- **Track 2 (``TRACK_2_SMALL_CAP_EARLY_EXTREME``):** Pre-registered pure ``E2_MID_15S + B0``
  midpoint passive shadow plan quantized strictly via ``tier0_sota.risk.quantize_rule_612``
  and stopped via immutable ``tier0_sota.risk.compute_capped_stop_price``, ``ttl_seconds=15``,
  zero maker rebate, baseline ``B0`` exit only (``A1``/``A2`` exit overrides blocked fail-closed).
- **Causal SIP Tape Evaluator:** Evaluates qualifying post-alert SIP trades strictly in
  ``(alert_ts_ns, alert_ts_ns + 15s]``, excluding non-last-sale SIP conditions ``Z/U/W/4/9``,
  reporting BOTH primary ``strict_through`` (``trade_px < limit_px``) and sensitivity
  ``at_or_through`` (``trade_px <= limit_px``), queue-priority illusion delta, fill latency,
  effective round-trip cost, and unfilled adverse-selection tracking via upstream ``polars``.
- **Locked-Down DuckDB Sink:** Applies ``_DUCKDB_SESSION_LOCKDOWN``, SQL ``CHECK`` safety locks
  (``paper_only=True``, ``live_execution_enabled=False``, ``order_eligible=False``,
  ``semi_auto_confirmed=False``, ``mac_broker_ports=0``, ``exit_mode='B0'``), UTC and
  ``America/New_York`` sealed holdout exclusion (``2026-10-02..2026-10-15``), and runtime
  ``src/tier0_sota/risk.py`` SHA-256 verification.
"""

from __future__ import annotations

import hashlib
import hmac
from collections.abc import Sequence
from datetime import UTC, date, datetime
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path
from typing import Any, Final, Literal
from zoneinfo import ZoneInfo

import duckdb
import polars as pl
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from tier0_sota import risk as _risk

SCHEMA_VERSION: Final[Literal["tier0.w39-midpoint-passive-shadow.v1"]] = (
    "tier0.w39-midpoint-passive-shadow.v1"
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
OpportunityTrack = Literal[
    "TRACK_1_TECHNICAL_SECTOR_MID_LARGE",
    "TRACK_2_SMALL_CAP_EARLY_EXTREME",
]

PRE_REGISTERED_POLICY_ID: Final[Literal["E2_MID_15S_B0"]] = "E2_MID_15S_B0"
PRE_REGISTERED_TTL_SECONDS: Final[Literal[15]] = 15
PRE_REGISTERED_EXIT_MODE: Final[Literal["B0"]] = "B0"
WAVE30_B0_T1_ARM_BPS: Final[Literal[10]] = 10
WAVE30_B0_T1_LOCK_BPS: Final[Literal[10]] = 10

EXCLUDED_SIP_TRADE_CONDITIONS: Final[frozenset[str]] = frozenset({"4", "9", "U", "W", "Z"})

SEALED_HOLDOUT_START_DATE: Final[date] = date(2026, 10, 2)
SEALED_HOLDOUT_END_DATE: Final[date] = date(2026, 10, 15)

TRACK1_PASSIVE_BLOCK_REASON: Final[str] = (
    "Wave 38A pre-wall OOS proof: Track 1 tight NBBO (9.28 bps mean) suffers catastrophic "
    "runaway-winner adverse selection under Reg-NMS Rule-612 ROUND_FLOOR passive resting "
    "(2026-07-02 RIVN +647.99 bps missed by every passive policy; E4_P75_30S OOS26 "
    "advB0=-665.85 bps). Track 1 stays aggressive-only."
)

_NS_PER_SECOND: Final[int] = 1_000_000_000
_NS_PER_MS: Final[float] = 1_000_000.0
_NY_TZ: Final[ZoneInfo] = ZoneInfo("America/New_York")
_ZERO: Final[Decimal] = Decimal("0")
_TWO: Final[Decimal] = Decimal("2")
_HALF: Final[Decimal] = Decimal("0.5")
_BPS_MULT: Final[Decimal] = Decimal("10000")
_FEE_RT_BPS: Final[Decimal] = Decimal("4.0")
_QUANT_4: Final[Decimal] = Decimal("0.0001")

_DUCKDB_SESSION_LOCKDOWN: Final[tuple[str, ...]] = (
    "SET enable_external_access = false",
    "SET autoload_known_extensions = false",
    "SET autoinstall_known_extensions = false",
    "SET lock_configuration = true",
)

_SHADOW_TELEMETRY_DDL: Final[str] = """
CREATE TABLE IF NOT EXISTS w39_midpoint_passive_shadow_telemetry (
    event_id VARCHAR(128) PRIMARY KEY,
    schema_version VARCHAR NOT NULL
        CHECK (schema_version = 'tier0.w39-midpoint-passive-shadow.v1'),
    symbol VARCHAR(32) NOT NULL CHECK (length(trim(symbol)) > 0),
    side VARCHAR(8) NOT NULL CHECK (side = 'LONG'),
    track VARCHAR(48) NOT NULL CHECK (
        track IN (
            'TRACK_1_TECHNICAL_SECTOR_MID_LARGE',
            'TRACK_2_SMALL_CAP_EARLY_EXTREME'
        )
    ),
    status VARCHAR(48) NOT NULL CHECK (
        status IN (
            'TRACK1_AGGRESSIVE_ONLY_PASSIVE_BLOCKED',
            'TRACK2_SHADOW_EVALUATED',
            'SHADOW_OPT_IN_DISABLED'
        )
    ),
    passive_mode_allowed BOOLEAN NOT NULL,
    policy_id VARCHAR(32) NOT NULL CHECK (policy_id = 'E2_MID_15S_B0'),
    exit_mode VARCHAR(8) NOT NULL CHECK (exit_mode = 'B0'),
    ttl_seconds INTEGER NOT NULL CHECK (ttl_seconds IN (0, 15)),
    maker_rebate_assumed BOOLEAN NOT NULL CHECK (maker_rebate_assumed = FALSE),
    alert_ts_ns BIGINT NOT NULL CHECK (alert_ts_ns > 0),
    alert_ts_utc TIMESTAMPTZ NOT NULL CHECK (
        NOT (
            CAST(alert_ts_utc AT TIME ZONE 'UTC' AS DATE)
                BETWEEN DATE '2026-10-02' AND DATE '2026-10-15'
            OR CAST(alert_ts_utc AT TIME ZONE 'America/New_York' AS DATE)
                BETWEEN DATE '2026-10-02' AND DATE '2026-10-15'
        )
    ),
    nbbo_ts_ns BIGINT NOT NULL CHECK (nbbo_ts_ns > 0 AND nbbo_ts_ns < alert_ts_ns),
    nbbo_bid VARCHAR(32) NOT NULL,
    nbbo_ask VARCHAR(32) NOT NULL,
    nbbo_spread_bps DOUBLE NOT NULL CHECK (nbbo_spread_bps > 0.0),
    limit_price VARCHAR(32),
    stop_price VARCHAR(32),
    entry_improvement_vs_ask_bps DOUBLE,
    effective_rt_cost_bps DOUBLE,
    aggressive_e0_rt_cost_bps DOUBLE NOT NULL,
    strict_through_filled BOOLEAN NOT NULL,
    strict_fill_ts_ns BIGINT CHECK (
        strict_fill_ts_ns IS NULL
        OR (
            strict_fill_ts_ns > alert_ts_ns
            AND strict_fill_ts_ns <= alert_ts_ns + CAST(ttl_seconds AS BIGINT) * 1000000000
        )
    ),
    strict_fill_ts_utc TIMESTAMPTZ CHECK (
        strict_fill_ts_utc IS NULL
        OR NOT (
            CAST(strict_fill_ts_utc AT TIME ZONE 'UTC' AS DATE)
                BETWEEN DATE '2026-10-02' AND DATE '2026-10-15'
            OR CAST(strict_fill_ts_utc AT TIME ZONE 'America/New_York' AS DATE)
                BETWEEN DATE '2026-10-02' AND DATE '2026-10-15'
        )
    ),
    strict_fill_latency_ms DOUBLE,
    at_or_through_filled BOOLEAN NOT NULL,
    touch_fill_ts_ns BIGINT CHECK (
        touch_fill_ts_ns IS NULL
        OR (
            touch_fill_ts_ns > alert_ts_ns
            AND touch_fill_ts_ns <= alert_ts_ns + CAST(ttl_seconds AS BIGINT) * 1000000000
        )
    ),
    touch_fill_ts_utc TIMESTAMPTZ CHECK (
        touch_fill_ts_utc IS NULL
        OR NOT (
            CAST(touch_fill_ts_utc AT TIME ZONE 'UTC' AS DATE)
                BETWEEN DATE '2026-10-02' AND DATE '2026-10-15'
            OR CAST(touch_fill_ts_utc AT TIME ZONE 'America/New_York' AS DATE)
                BETWEEN DATE '2026-10-02' AND DATE '2026-10-15'
        )
    ),
    touch_fill_latency_ms DOUBLE,
    queue_priority_fill_delta INTEGER NOT NULL CHECK (queue_priority_fill_delta IN (0, 1)),
    queue_priority_latency_delta_ms DOUBLE,
    tape_coverage_sec DOUBLE NOT NULL CHECK (tape_coverage_sec >= 0.0),
    full_ttl_tape_covered BOOLEAN NOT NULL,
    qualifying_trades_in_ttl INTEGER NOT NULL CHECK (qualifying_trades_in_ttl >= 0),
    excluded_condition_trades INTEGER NOT NULL CHECK (excluded_condition_trades >= 0),
    invalid_price_or_size_trades INTEGER NOT NULL CHECK (invalid_price_or_size_trades >= 0),
    pre_alert_trades_ignored INTEGER NOT NULL CHECK (pre_alert_trades_ignored >= 0),
    post_ttl_trades_ignored INTEGER NOT NULL CHECK (post_ttl_trades_ignored >= 0),
    e0_baseline_net_bps DOUBLE,
    e0_baseline_classification VARCHAR(48),
    strict_realized_net_bps DOUBLE,
    touch_realized_net_bps DOUBLE,
    block_reason VARCHAR(512),
    paper_only BOOLEAN NOT NULL CHECK (paper_only = TRUE),
    live_execution_enabled BOOLEAN NOT NULL CHECK (live_execution_enabled = FALSE),
    order_eligible BOOLEAN NOT NULL CHECK (order_eligible = FALSE),
    semi_auto_confirmed BOOLEAN NOT NULL CHECK (semi_auto_confirmed = FALSE),
    mac_broker_ports INTEGER NOT NULL CHECK (mac_broker_ports = 0),
    risk_kernel_sha256 VARCHAR(64) NOT NULL CHECK (
        risk_kernel_sha256 = 'ad8071dcd4196c4c529c02107114ebfdda6692bc9d7c220031f1b19ea3e4d847'
    ),
    CHECK (
        track != 'TRACK_1_TECHNICAL_SECTOR_MID_LARGE'
        OR (
            passive_mode_allowed = FALSE
            AND status = 'TRACK1_AGGRESSIVE_ONLY_PASSIVE_BLOCKED'
            AND strict_through_filled = FALSE
            AND at_or_through_filled = FALSE
            AND limit_price IS NULL
            AND stop_price IS NULL
        )
    ),
    CHECK (
        status != 'TRACK2_SHADOW_EVALUATED'
        OR (
            track = 'TRACK_2_SMALL_CAP_EARLY_EXTREME'
            AND passive_mode_allowed = TRUE
            AND ttl_seconds = 15
            AND limit_price IS NOT NULL
            AND stop_price IS NOT NULL
        )
    ),
    CHECK (NOT (strict_through_filled = TRUE AND at_or_through_filled = FALSE)),
    CHECK (strict_through_filled = (strict_fill_ts_ns IS NOT NULL)),
    CHECK (at_or_through_filled = (touch_fill_ts_ns IS NOT NULL))
);
"""


def _quant4(value: Decimal) -> Decimal:
    return value.quantize(_QUANT_4, rounding=ROUND_HALF_UP)


def ns_to_utc_datetime(ts_ns: int) -> datetime:
    """Convert epoch nanoseconds to a timezone-aware UTC datetime."""
    if ts_ns <= 0:
        raise ValueError(f"ts_ns must be strictly positive, got {ts_ns}")
    secs, rem_ns = divmod(ts_ns, _NS_PER_SECOND)
    return datetime.fromtimestamp(secs, tz=UTC).replace(microsecond=rem_ns // 1_000)


def utc_datetime_to_ns(dt: datetime) -> int:
    """Convert a timezone-aware datetime to integer epoch nanoseconds."""
    if dt.tzinfo is None or dt.utcoffset() is None:
        raise ValueError("Timestamp must be timezone-aware UTC/offset datetime")
    dt_utc = dt.astimezone(UTC)
    epoch = datetime(1970, 1, 1, tzinfo=UTC)
    delta = dt_utc - epoch
    return (delta.days * 86_400 + delta.seconds) * _NS_PER_SECOND + delta.microseconds * 1_000


def is_in_sealed_holdout(ts_utc: datetime) -> bool:
    """Return True if ``ts_utc`` falls in sealed holdout 2026-10-02..2026-10-15 (UTC or ET)."""
    if ts_utc.tzinfo is None or ts_utc.utcoffset() is None:
        raise ValueError("ts_utc must be timezone-aware for sealed holdout check")
    d_utc = ts_utc.astimezone(UTC).date()
    d_et = ts_utc.astimezone(_NY_TZ).date()
    return (SEALED_HOLDOUT_START_DATE <= d_utc <= SEALED_HOLDOUT_END_DATE) or (
        SEALED_HOLDOUT_START_DATE <= d_et <= SEALED_HOLDOUT_END_DATE
    )


def validate_not_in_sealed_holdout(ts_utc: datetime, *, label: str = "timestamp") -> None:
    """Fail closed if ``ts_utc`` lands inside the sealed holdout window in UTC or ET."""
    if is_in_sealed_holdout(ts_utc):
        d_utc = ts_utc.astimezone(UTC).date().isoformat()
        d_et = ts_utc.astimezone(_NY_TZ).date().isoformat()
        raise ValueError(
            f"Sealed holdout firewall violation on {label}: UTC date {d_utc} / ET date {d_et} "
            f"intersects sealed holdout {SEALED_HOLDOUT_START_DATE.isoformat()}.."
            f"{SEALED_HOLDOUT_END_DATE.isoformat()}"
        )


def verify_risk_kernel_sha256(risk_path: Path | None = None) -> str:
    """Verify immutable ``src/tier0_sota/risk.py`` SHA-256 at runtime (fail closed)."""
    target = Path(_risk.__file__).resolve() if risk_path is None else Path(risk_path).resolve()
    if not target.is_file():
        raise RuntimeError(f"Immutable risk kernel missing at {target}")
    digest = hashlib.sha256(target.read_bytes()).hexdigest()
    if not hmac.compare_digest(digest, EXPECTED_RISK_KERNEL_SHA256):
        raise RuntimeError(
            f"Immutable risk.py SHA-256 tamper detected at {target}: "
            f"expected {EXPECTED_RISK_KERNEL_SHA256}, observed {digest}"
        )
    return digest


class CausalNbboQuote(BaseModel):
    """Strictly causal prevailing NBBO quote snapshot observed before alert firing."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    symbol: str = Field(min_length=1, max_length=32)
    ts_ns: int = Field(gt=0)
    bid: Decimal
    ask: Decimal

    @field_validator("symbol")
    @classmethod
    def _normalize_symbol(cls, value: str) -> str:
        cleaned = value.strip().upper()
        if not cleaned:
            raise ValueError("symbol must be non-empty")
        return cleaned

    @field_validator("bid", "ask")
    @classmethod
    def _validate_positive_decimal(cls, value: Decimal) -> Decimal:
        if not value.is_finite() or value <= _ZERO:
            raise ValueError(f"NBBO price must be finite and > 0, got {value!r}")
        return value

    @model_validator(mode="after")
    def _validate_uncrossed_unlocked_and_firewall(self) -> CausalNbboQuote:
        if self.bid >= self.ask:
            raise ValueError(
                f"NBBO quote must be uncrossed/unlocked (bid < ask): {self.bid}/{self.ask}"
            )
        validate_not_in_sealed_holdout(ns_to_utc_datetime(self.ts_ns), label="nbbo_ts_ns")
        return self

    @property
    def midpoint(self) -> Decimal:
        return (self.bid + self.ask) / _TWO

    @property
    def spread_bps(self) -> Decimal:
        return ((self.ask - self.bid) / self.midpoint) * _BPS_MULT


class SipTradeEvent(BaseModel):
    """Single consolidated SIP trade print for causal post-alert passive fill simulation."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    ts_ns: int = Field(gt=0)
    price: Decimal
    size: Decimal
    conditions: tuple[str, ...] = ()

    @field_validator("price", "size")
    @classmethod
    def _validate_finite(cls, value: Decimal) -> Decimal:
        if not value.is_finite():
            raise ValueError(f"SIP trade numeric field must be finite, got {value!r}")
        return value

    @field_validator("conditions", mode="before")
    @classmethod
    def _normalize_conditions(cls, value: Any) -> tuple[str, ...]:
        if value is None:
            return ()
        if isinstance(value, str):
            return tuple(ch for ch in value if ch.strip())
        return tuple(str(c).strip() for c in value if str(c).strip())

    @model_validator(mode="after")
    def _check_holdout(self) -> SipTradeEvent:
        validate_not_in_sealed_holdout(ns_to_utc_datetime(self.ts_ns), label="trade_ts_ns")
        return self


class TrackAlertInput(BaseModel):
    """Canonical early-ignition alert input routed into the opt-in shadow telemetry adapter."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    event_id: str = Field(min_length=1, max_length=128)
    symbol: str = Field(min_length=1, max_length=32)
    track: OpportunityTrack
    side: Literal["LONG"] = "LONG"
    alert_ts_ns: int = Field(gt=0)
    nbbo: CausalNbboQuote
    initial_stop_cap_pct: Decimal = _risk.MAX_STOP_LOSS_PCT
    exit_mode: Literal["B0"] = PRE_REGISTERED_EXIT_MODE

    @field_validator("symbol")
    @classmethod
    def _normalize_symbol(cls, value: str) -> str:
        cleaned = value.strip().upper()
        if not cleaned:
            raise ValueError("symbol must be non-empty")
        return cleaned

    @field_validator("initial_stop_cap_pct")
    @classmethod
    def _validate_stop_cap(cls, value: Decimal) -> Decimal:
        if not value.is_finite() or value <= _ZERO or value > _risk.MAX_STOP_LOSS_PCT:
            raise ValueError(
                f"initial_stop_cap_pct={value!r} must be in (0, {_risk.MAX_STOP_LOSS_PCT}]"
            )
        return value

    @model_validator(mode="after")
    def _validate_causality_and_symbol_match(self) -> TrackAlertInput:
        if self.nbbo.symbol != self.symbol:
            raise ValueError(
                f"NBBO symbol mismatch: alert={self.symbol!r} vs nbbo={self.nbbo.symbol!r}"
            )
        if self.nbbo.ts_ns >= self.alert_ts_ns:
            raise ValueError(
                "Strict causality violation: prevailing NBBO timestamp must be strictly < "
                f"alert_ts_ns (nbbo_ts_ns={self.nbbo.ts_ns}, alert_ts_ns={self.alert_ts_ns})"
            )
        validate_not_in_sealed_holdout(ns_to_utc_datetime(self.alert_ts_ns), label="alert_ts_ns")
        return self


class MidpointShadowConfig(BaseModel):
    """Opt-in configuration locking Wave 38A pre-registered Track-2 E2_MID_15S + B0 parameters."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    shadow_opt_in: bool = False
    track1_passive_mode_allowed: Literal[False] = False
    policy_id: Literal["E2_MID_15S_B0"] = PRE_REGISTERED_POLICY_ID
    ttl_seconds: Literal[15] = PRE_REGISTERED_TTL_SECONDS
    exit_mode: Literal["B0"] = PRE_REGISTERED_EXIT_MODE
    maker_rebate_assumed: Literal[False] = False
    max_nbbo_age_ms: float | None = Field(default=None, gt=0.0)
    paper_only: Literal[True] = PAPER_ONLY
    live_execution_enabled: Literal[False] = LIVE_EXECUTION_ENABLED
    order_eligible: Literal[False] = ORDER_ELIGIBLE
    semi_auto_confirmed: Literal[False] = SEMI_AUTO_CONFIRMED
    mac_broker_ports: Literal[0] = MAC_BROKER_PORTS


class MidpointShadowPlan(BaseModel):
    """Immutable decision & quantized Rule-612 plan emitted before observing any post-alert tape."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: Literal["tier0.w39-midpoint-passive-shadow.v1"] = SCHEMA_VERSION
    event_id: str
    symbol: str
    side: Literal["LONG"] = "LONG"
    track: OpportunityTrack
    status: Literal[
        "TRACK1_AGGRESSIVE_ONLY_PASSIVE_BLOCKED",
        "TRACK2_SHADOW_PLAN_READY",
        "SHADOW_OPT_IN_DISABLED",
    ]
    passive_mode_allowed: bool
    policy_id: Literal["E2_MID_15S_B0"] = PRE_REGISTERED_POLICY_ID
    exit_mode: Literal["B0"] = PRE_REGISTERED_EXIT_MODE
    t1_arm_bps: Literal[10] = WAVE30_B0_T1_ARM_BPS
    t1_lock_bps: Literal[10] = WAVE30_B0_T1_LOCK_BPS
    ttl_seconds: Literal[0, 15]
    maker_rebate_assumed: Literal[False] = False
    alert_ts_ns: int
    alert_ts_utc: datetime
    nbbo_ts_ns: int
    nbbo_age_ms: float
    nbbo_bid: Decimal
    nbbo_ask: Decimal
    nbbo_midpoint: Decimal
    nbbo_spread_bps: Decimal
    limit_price: Decimal | None = None
    stop_price: Decimal | None = None
    entry_improvement_vs_ask_bps: Decimal | None = None
    effective_rt_cost_bps: Decimal | None = None
    aggressive_e0_rt_cost_bps: Decimal
    rt_cost_savings_bps: Decimal | None = None
    block_reason: str | None = None
    paper_only: Literal[True] = PAPER_ONLY
    live_execution_enabled: Literal[False] = LIVE_EXECUTION_ENABLED
    order_eligible: Literal[False] = ORDER_ELIGIBLE
    semi_auto_confirmed: Literal[False] = SEMI_AUTO_CONFIRMED
    mac_broker_ports: Literal[0] = MAC_BROKER_PORTS
    risk_kernel_sha256: str = EXPECTED_RISK_KERNEL_SHA256

    @model_validator(mode="after")
    def _enforce_track1_block_and_rule612(self) -> MidpointShadowPlan:
        if self.track == TRACK_1_TECHNICAL_SECTOR_MID_LARGE and (
            self.passive_mode_allowed
            or self.status != "TRACK1_AGGRESSIVE_ONLY_PASSIVE_BLOCKED"
            or self.limit_price is not None
            or self.stop_price is not None
            or self.ttl_seconds != 0
        ):
            raise ValueError(
                "Track 1 passive mode must remain fail-closed blocked "
                "(TRACK1_AGGRESSIVE_ONLY_PASSIVE_BLOCKED)"
            )
        if self.status == "TRACK2_SHADOW_PLAN_READY":
            if (
                self.track != TRACK_2_SMALL_CAP_EARLY_EXTREME
                or not self.passive_mode_allowed
                or self.limit_price is None
                or self.stop_price is None
                or self.ttl_seconds != PRE_REGISTERED_TTL_SECONDS
            ):
                raise ValueError("Invalid Track 2 midpoint shadow plan state")
            expected_limit = _risk.quantize_rule_612(self.nbbo_midpoint, side="LONG", is_stop=False)
            if self.limit_price != expected_limit:
                raise ValueError(
                    f"limit_price={self.limit_price} does not match immutable Reg-NMS Rule-612 "
                    f"midpoint quantization {expected_limit}"
                )
            if self.stop_price >= self.limit_price:
                raise ValueError("LONG stop_price must be strictly < limit_price")
            loss_pct = (self.limit_price - self.stop_price) / self.limit_price
            if loss_pct > _risk.MAX_STOP_LOSS_PCT:
                raise ValueError(
                    f"Rule-612 stop loss {loss_pct} exceeds hard cap {_risk.MAX_STOP_LOSS_PCT}"
                )
        return self


class MidpointFillModeOutcome(BaseModel):
    """Per-fill-mode (strict_through or at_or_through) causal SIP fill result."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    fill_mode: Literal["strict_through", "at_or_through"]
    filled: bool
    fill_ts_ns: int | None = None
    fill_ts_utc: datetime | None = None
    fill_latency_ms: float | None = None
    fill_price: Decimal | None = None
    trigger_trade_price: Decimal | None = None
    trigger_trade_size: Decimal | None = None
    unfilled_reason: str | None = None


class MidpointFillEvaluation(BaseModel):
    """Complete causal evaluation of a shadow plan against post-alert SIP trades."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: Literal["tier0.w39-midpoint-passive-shadow.v1"] = SCHEMA_VERSION
    plan: MidpointShadowPlan
    status: Literal[
        "TRACK1_AGGRESSIVE_ONLY_PASSIVE_BLOCKED",
        "TRACK2_SHADOW_EVALUATED",
        "SHADOW_OPT_IN_DISABLED",
    ]
    strict_through: MidpointFillModeOutcome
    at_or_through: MidpointFillModeOutcome
    queue_priority_fill_delta: Literal[0, 1]
    queue_priority_latency_delta_ms: float | None = None
    tape_coverage_sec: float = Field(ge=0.0)
    full_ttl_tape_covered: bool
    qualifying_trades_in_ttl: int = Field(ge=0)
    excluded_condition_trades: int = Field(ge=0)
    invalid_price_or_size_trades: int = Field(ge=0)
    pre_alert_trades_ignored: int = Field(ge=0)
    post_ttl_trades_ignored: int = Field(ge=0)
    e0_baseline_net_bps: float | None = None
    e0_baseline_classification: str | None = None
    strict_realized_net_bps: float | None = None
    touch_realized_net_bps: float | None = None
    paper_only: Literal[True] = PAPER_ONLY
    live_execution_enabled: Literal[False] = LIVE_EXECUTION_ENABLED
    order_eligible: Literal[False] = ORDER_ELIGIBLE
    semi_auto_confirmed: Literal[False] = SEMI_AUTO_CONFIRMED
    mac_broker_ports: Literal[0] = MAC_BROKER_PORTS

    @model_validator(mode="after")
    def _enforce_fill_consistency(self) -> MidpointFillEvaluation:
        if self.strict_through.filled and not self.at_or_through.filled:
            raise ValueError("strict_through fill cannot occur without at_or_through fill")
        if self.plan.track == TRACK_1_TECHNICAL_SECTOR_MID_LARGE and (
            self.strict_through.filled or self.at_or_through.filled
        ):
            raise ValueError("Track 1 blocked alerts must never record passive fills")
        ttl_end_ns = self.plan.alert_ts_ns + self.plan.ttl_seconds * _NS_PER_SECOND
        for outcome in (self.strict_through, self.at_or_through):
            if outcome.filled:
                if outcome.fill_ts_ns is None or outcome.fill_price is None:
                    raise ValueError(f"{outcome.fill_mode} filled outcome missing ts/price")
                if not (self.plan.alert_ts_ns < outcome.fill_ts_ns <= ttl_end_ns):
                    raise ValueError(
                        f"{outcome.fill_mode} fill_ts_ns={outcome.fill_ts_ns} outside causal "
                        f"window ({self.plan.alert_ts_ns}, {ttl_end_ns}]"
                    )
                if outcome.fill_price != self.plan.limit_price:
                    raise ValueError(
                        f"{outcome.fill_mode} fill_price={outcome.fill_price} must equal "
                        f"limit_price={self.plan.limit_price} (never better)"
                    )
        if (
            self.strict_through.filled
            and self.at_or_through.filled
            and self.strict_through.fill_ts_ns is not None
            and self.at_or_through.fill_ts_ns is not None
            and self.at_or_through.fill_ts_ns > self.strict_through.fill_ts_ns
        ):
            raise ValueError("at_or_through fill_ts_ns cannot occur later than strict_through")
        return self


class MidpointAdverseSelectionSummary(BaseModel):
    """Polars-aggregated batch telemetry for fill rates, queue illusion, and adverse selection."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    total_events: int
    track1_blocked_n: int
    track2_evaluated_n: int
    opt_in_disabled_n: int
    strict_through_filled_n: int
    strict_through_fill_rate: float | None
    strict_through_full_ttl_covered_n: int
    strict_through_full_ttl_fill_rate: float | None
    strict_through_median_latency_ms: float | None
    at_or_through_filled_n: int
    at_or_through_fill_rate: float | None
    at_or_through_median_latency_ms: float | None
    queue_priority_fill_rate_illusion: float | None
    mean_entry_improvement_vs_ask_bps: float | None
    mean_effective_rt_cost_bps: float | None
    mean_aggressive_e0_rt_cost_bps: float | None
    strict_filled_e0_mean_net_bps: float | None
    strict_unfilled_e0_mean_net_bps: float | None
    strict_adverse_selection_gap_b0_bps: float | None
    at_or_through_adverse_selection_gap_b0_bps: float | None
    strict_unfilled_true_early_missed_n: int
    at_or_through_unfilled_true_early_missed_n: int
    queue_priority_realized_net_bps_illusion: float | None


class MidpointPassiveShadowAdapter:
    """Opt-in direct-upstream Track-2 E2_MID_15S + B0 shadow telemetry adapter."""

    def __init__(
        self,
        config: MidpointShadowConfig | None = None,
        *,
        risk_path: Path | None = None,
    ) -> None:
        self._config = config if config is not None else MidpointShadowConfig()
        self._risk_path = risk_path
        self._risk_sha256 = verify_risk_kernel_sha256(risk_path)

    @property
    def config(self) -> MidpointShadowConfig:
        return self._config

    @property
    def risk_kernel_sha256(self) -> str:
        return self._risk_sha256

    def build_shadow_plan(self, alert: TrackAlertInput) -> MidpointShadowPlan:
        """Build a fail-closed Track-1 block or Track-2 Rule-612 midpoint shadow plan."""
        risk_sha = verify_risk_kernel_sha256(self._risk_path)
        alert_dt = ns_to_utc_datetime(alert.alert_ts_ns)
        nbbo_age_ms = round((alert.alert_ts_ns - alert.nbbo.ts_ns) / _NS_PER_MS, 4)

        if self._config.max_nbbo_age_ms is not None and nbbo_age_ms > self._config.max_nbbo_age_ms:
            raise ValueError(
                f"Stale causal NBBO quote: age {nbbo_age_ms} ms > "
                f"max {self._config.max_nbbo_age_ms} ms"
            )

        nbbo_mid = alert.nbbo.midpoint
        spread_bps = _quant4(alert.nbbo.spread_bps)
        aggressive_e0_rt_bps = _quant4(spread_bps + _FEE_RT_BPS)

        if alert.track == TRACK_1_TECHNICAL_SECTOR_MID_LARGE:
            return MidpointShadowPlan(
                event_id=alert.event_id,
                symbol=alert.symbol,
                track=alert.track,
                status="TRACK1_AGGRESSIVE_ONLY_PASSIVE_BLOCKED",
                passive_mode_allowed=False,
                ttl_seconds=0,
                alert_ts_ns=alert.alert_ts_ns,
                alert_ts_utc=alert_dt,
                nbbo_ts_ns=alert.nbbo.ts_ns,
                nbbo_age_ms=nbbo_age_ms,
                nbbo_bid=alert.nbbo.bid,
                nbbo_ask=alert.nbbo.ask,
                nbbo_midpoint=nbbo_mid,
                nbbo_spread_bps=spread_bps,
                aggressive_e0_rt_cost_bps=aggressive_e0_rt_bps,
                block_reason=TRACK1_PASSIVE_BLOCK_REASON,
                risk_kernel_sha256=risk_sha,
            )

        if not self._config.shadow_opt_in:
            return MidpointShadowPlan(
                event_id=alert.event_id,
                symbol=alert.symbol,
                track=alert.track,
                status="SHADOW_OPT_IN_DISABLED",
                passive_mode_allowed=False,
                ttl_seconds=0,
                alert_ts_ns=alert.alert_ts_ns,
                alert_ts_utc=alert_dt,
                nbbo_ts_ns=alert.nbbo.ts_ns,
                nbbo_age_ms=nbbo_age_ms,
                nbbo_bid=alert.nbbo.bid,
                nbbo_ask=alert.nbbo.ask,
                nbbo_midpoint=nbbo_mid,
                nbbo_spread_bps=spread_bps,
                aggressive_e0_rt_cost_bps=aggressive_e0_rt_bps,
                block_reason="Shadow midpoint telemetry disabled (shadow_opt_in=False).",
                risk_kernel_sha256=risk_sha,
            )

        # Immutable Reg-NMS Rule-612 midpoint quantization & capped stop via risk.py
        limit_px = _risk.quantize_rule_612(nbbo_mid, side="LONG", is_stop=False)
        stop_px = _risk.compute_capped_stop_price(
            limit_px,
            "LONG",
            max_loss_pct=alert.initial_stop_cap_pct,
        )
        entry_impr_bps = _quant4(((alert.nbbo.ask - limit_px) / nbbo_mid) * _BPS_MULT)
        # Zero maker rebate: entry spread=0 + 2 bps fee; exit = 0.5*spread + 2 bps fee
        effective_rt_bps = _quant4(_HALF * spread_bps + _FEE_RT_BPS)
        savings_bps = _quant4(aggressive_e0_rt_bps - effective_rt_bps)

        return MidpointShadowPlan(
            event_id=alert.event_id,
            symbol=alert.symbol,
            track=alert.track,
            status="TRACK2_SHADOW_PLAN_READY",
            passive_mode_allowed=True,
            ttl_seconds=PRE_REGISTERED_TTL_SECONDS,
            alert_ts_ns=alert.alert_ts_ns,
            alert_ts_utc=alert_dt,
            nbbo_ts_ns=alert.nbbo.ts_ns,
            nbbo_age_ms=nbbo_age_ms,
            nbbo_bid=alert.nbbo.bid,
            nbbo_ask=alert.nbbo.ask,
            nbbo_midpoint=nbbo_mid,
            nbbo_spread_bps=spread_bps,
            limit_price=limit_px,
            stop_price=stop_px,
            entry_improvement_vs_ask_bps=entry_impr_bps,
            effective_rt_cost_bps=effective_rt_bps,
            aggressive_e0_rt_cost_bps=aggressive_e0_rt_bps,
            rt_cost_savings_bps=savings_bps,
            block_reason=None,
            risk_kernel_sha256=risk_sha,
        )

    def evaluate_sip_trades(
        self,
        plan: MidpointShadowPlan,
        trades: Sequence[SipTradeEvent],
        *,
        reject_pre_alert_trades: bool = False,
        tape_end_ts_ns: int | None = None,
        e0_baseline_net_bps: float | None = None,
        e0_baseline_classification: str | None = None,
        strict_realized_net_bps: float | None = None,
        touch_realized_net_bps: float | None = None,
    ) -> MidpointFillEvaluation:
        """Evaluate causal SIP trades in ``(alert_ts_ns, alert_ts_ns + 15s]`` across fill modes."""
        if tape_end_ts_ns is not None:
            if tape_end_ts_ns < plan.alert_ts_ns:
                raise ValueError(
                    f"tape_end_ts_ns ({tape_end_ts_ns}) cannot precede alert_ts_ns "
                    f"({plan.alert_ts_ns})"
                )
            validate_not_in_sealed_holdout(
                ns_to_utc_datetime(tape_end_ts_ns), label="tape_end_ts_ns"
            )

        if plan.status != "TRACK2_SHADOW_PLAN_READY":
            eval_status: Literal[
                "TRACK1_AGGRESSIVE_ONLY_PASSIVE_BLOCKED",
                "SHADOW_OPT_IN_DISABLED",
            ] = (
                "TRACK1_AGGRESSIVE_ONLY_PASSIVE_BLOCKED"
                if plan.status == "TRACK1_AGGRESSIVE_ONLY_PASSIVE_BLOCKED"
                else "SHADOW_OPT_IN_DISABLED"
            )
            unfilled_reason = eval_status
            return MidpointFillEvaluation(
                plan=plan,
                status=eval_status,
                strict_through=MidpointFillModeOutcome(
                    fill_mode="strict_through", filled=False, unfilled_reason=unfilled_reason
                ),
                at_or_through=MidpointFillModeOutcome(
                    fill_mode="at_or_through", filled=False, unfilled_reason=unfilled_reason
                ),
                queue_priority_fill_delta=0,
                tape_coverage_sec=0.0,
                full_ttl_tape_covered=False,
                qualifying_trades_in_ttl=0,
                excluded_condition_trades=0,
                invalid_price_or_size_trades=0,
                pre_alert_trades_ignored=0,
                post_ttl_trades_ignored=0,
                e0_baseline_net_bps=e0_baseline_net_bps,
                e0_baseline_classification=e0_baseline_classification,
                strict_realized_net_bps=None,
                touch_realized_net_bps=None,
            )

        limit_px = plan.limit_price
        if limit_px is None:
            raise ValueError("TRACK2_SHADOW_PLAN_READY requires non-null limit_price")

        alert_ts_ns = plan.alert_ts_ns
        ttl_end_ns = alert_ts_ns + plan.ttl_seconds * _NS_PER_SECOND

        prev_ts_ns = 0
        max_observed_ts_ns = alert_ts_ns
        qualifying_in_ttl = 0
        excluded_cond_cnt = 0
        invalid_px_sz_cnt = 0
        pre_alert_cnt = 0
        post_ttl_cnt = 0

        strict_fill: MidpointFillModeOutcome | None = None
        touch_fill: MidpointFillModeOutcome | None = None

        for tr in trades:
            if tr.ts_ns < prev_ts_ns:
                raise ValueError(
                    f"SIP trades must be non-decreasing in timestamp: {tr.ts_ns} < {prev_ts_ns}"
                )
            prev_ts_ns = tr.ts_ns
            if tr.ts_ns > max_observed_ts_ns:
                max_observed_ts_ns = tr.ts_ns

            if tr.ts_ns <= alert_ts_ns:
                if reject_pre_alert_trades:
                    raise ValueError(
                        "Strict causality violation: pre-alert or equal-timestamp trade supplied "
                        f"(trade_ts_ns={tr.ts_ns} <= alert_ts_ns={alert_ts_ns})"
                    )
                pre_alert_cnt += 1
                continue

            if tr.ts_ns > ttl_end_ns:
                post_ttl_cnt += 1
                continue

            if tr.price <= _ZERO or tr.size <= _ZERO:
                invalid_px_sz_cnt += 1
                continue

            if any(c in EXCLUDED_SIP_TRADE_CONDITIONS for c in tr.conditions):
                excluded_cond_cnt += 1
                continue

            qualifying_in_ttl += 1

            if touch_fill is None and tr.price <= limit_px:
                touch_fill = MidpointFillModeOutcome(
                    fill_mode="at_or_through",
                    filled=True,
                    fill_ts_ns=tr.ts_ns,
                    fill_ts_utc=ns_to_utc_datetime(tr.ts_ns),
                    fill_latency_ms=round((tr.ts_ns - alert_ts_ns) / _NS_PER_MS, 4),
                    fill_price=limit_px,
                    trigger_trade_price=tr.price,
                    trigger_trade_size=tr.size,
                    unfilled_reason=None,
                )

            if strict_fill is None and tr.price < limit_px:
                strict_fill = MidpointFillModeOutcome(
                    fill_mode="strict_through",
                    filled=True,
                    fill_ts_ns=tr.ts_ns,
                    fill_ts_utc=ns_to_utc_datetime(tr.ts_ns),
                    fill_latency_ms=round((tr.ts_ns - alert_ts_ns) / _NS_PER_MS, 4),
                    fill_price=limit_px,
                    trigger_trade_price=tr.price,
                    trigger_trade_size=tr.size,
                    unfilled_reason=None,
                )

        if strict_fill is None:
            strict_fill = MidpointFillModeOutcome(
                fill_mode="strict_through",
                filled=False,
                unfilled_reason="TTL_EXPIRED_NO_STRICT_THROUGH_TRADE",
            )
        if touch_fill is None:
            touch_fill = MidpointFillModeOutcome(
                fill_mode="at_or_through",
                filled=False,
                unfilled_reason="TTL_EXPIRED_NO_AT_OR_THROUGH_TRADE",
            )

        effective_end_ns = max(
            max_observed_ts_ns,
            tape_end_ts_ns if tape_end_ts_ns is not None else alert_ts_ns,
        )
        tape_cov_sec = round(max(0.0, (effective_end_ns - alert_ts_ns) / _NS_PER_SECOND), 4)
        full_ttl_covered = tape_cov_sec >= float(plan.ttl_seconds) - 1e-6

        qp_fill_delta: Literal[0, 1] = 1 if (touch_fill.filled and not strict_fill.filled) else 0
        qp_lat_delta: float | None = None
        if (
            strict_fill.filled
            and touch_fill.filled
            and strict_fill.fill_latency_ms is not None
            and touch_fill.fill_latency_ms is not None
        ):
            qp_lat_delta = round(strict_fill.fill_latency_ms - touch_fill.fill_latency_ms, 4)

        return MidpointFillEvaluation(
            plan=plan,
            status="TRACK2_SHADOW_EVALUATED",
            strict_through=strict_fill,
            at_or_through=touch_fill,
            queue_priority_fill_delta=qp_fill_delta,
            queue_priority_latency_delta_ms=qp_lat_delta,
            tape_coverage_sec=tape_cov_sec,
            full_ttl_tape_covered=full_ttl_covered,
            qualifying_trades_in_ttl=qualifying_in_ttl,
            excluded_condition_trades=excluded_cond_cnt,
            invalid_price_or_size_trades=invalid_px_sz_cnt,
            pre_alert_trades_ignored=pre_alert_cnt,
            post_ttl_trades_ignored=post_ttl_cnt,
            e0_baseline_net_bps=e0_baseline_net_bps,
            e0_baseline_classification=e0_baseline_classification,
            strict_realized_net_bps=strict_realized_net_bps if strict_fill.filled else None,
            touch_realized_net_bps=touch_realized_net_bps if touch_fill.filled else None,
        )

    def evaluate_sip_trades_polars(
        self,
        plan: MidpointShadowPlan,
        trades_df: pl.DataFrame,
        *,
        reject_pre_alert_trades: bool = False,
        tape_end_ts_ns: int | None = None,
        e0_baseline_net_bps: float | None = None,
        e0_baseline_classification: str | None = None,
        strict_realized_net_bps: float | None = None,
        touch_realized_net_bps: float | None = None,
    ) -> MidpointFillEvaluation:
        """Ingest a Polars SIP trade DataFrame (``ts_ns``, ``price``, ``size``, ``conditions``)."""
        required_cols = {"ts_ns", "price", "size"}
        missing = required_cols - set(trades_df.columns)
        if missing:
            raise ValueError(f"Polars trades DataFrame missing required columns: {sorted(missing)}")

        has_conds = "conditions" in trades_df.columns
        events: list[SipTradeEvent] = []
        for row in trades_df.iter_rows(named=True):
            conds = row["conditions"] if has_conds else ()
            events.append(
                SipTradeEvent(
                    ts_ns=int(row["ts_ns"]),
                    price=Decimal(str(row["price"])),
                    size=Decimal(str(row["size"])),
                    conditions=conds,
                )
            )
        return self.evaluate_sip_trades(
            plan,
            events,
            reject_pre_alert_trades=reject_pre_alert_trades,
            tape_end_ts_ns=tape_end_ts_ns,
            e0_baseline_net_bps=e0_baseline_net_bps,
            e0_baseline_classification=e0_baseline_classification,
            strict_realized_net_bps=strict_realized_net_bps,
            touch_realized_net_bps=touch_realized_net_bps,
        )


def _pl_opt_float(series: pl.Series, *, use_median: bool = False) -> float | None:
    clean = series.drop_nulls()
    if clean.len() == 0:
        return None
    val = clean.median() if use_median else clean.mean()
    if val is None:
        return None
    if not isinstance(val, (int, float, Decimal)):
        raise TypeError(f"Expected numeric Polars aggregate, got {type(val).__name__}")
    return round(float(val), 4)


def summarize_shadow_batch_polars(
    evaluations: Sequence[MidpointFillEvaluation],
) -> MidpointAdverseSelectionSummary:
    """Aggregate fill rates, queue-priority illusion, and adverse selection via upstream Polars."""
    if not evaluations:
        return MidpointAdverseSelectionSummary(
            total_events=0,
            track1_blocked_n=0,
            track2_evaluated_n=0,
            opt_in_disabled_n=0,
            strict_through_filled_n=0,
            strict_through_fill_rate=None,
            strict_through_full_ttl_covered_n=0,
            strict_through_full_ttl_fill_rate=None,
            strict_through_median_latency_ms=None,
            at_or_through_filled_n=0,
            at_or_through_fill_rate=None,
            at_or_through_median_latency_ms=None,
            queue_priority_fill_rate_illusion=None,
            mean_entry_improvement_vs_ask_bps=None,
            mean_effective_rt_cost_bps=None,
            mean_aggressive_e0_rt_cost_bps=None,
            strict_filled_e0_mean_net_bps=None,
            strict_unfilled_e0_mean_net_bps=None,
            strict_adverse_selection_gap_b0_bps=None,
            at_or_through_adverse_selection_gap_b0_bps=None,
            strict_unfilled_true_early_missed_n=0,
            at_or_through_unfilled_true_early_missed_n=0,
            queue_priority_realized_net_bps_illusion=None,
        )

    rows = [
        {
            "status": ev.status,
            "strict_filled": ev.strict_through.filled,
            "strict_lat_ms": ev.strict_through.fill_latency_ms,
            "touch_filled": ev.at_or_through.filled,
            "touch_lat_ms": ev.at_or_through.fill_latency_ms,
            "full_ttl_cov": ev.full_ttl_tape_covered,
            "entry_impr_bps": (
                float(ev.plan.entry_improvement_vs_ask_bps)
                if ev.plan.entry_improvement_vs_ask_bps is not None
                else None
            ),
            "eff_rt_bps": (
                float(ev.plan.effective_rt_cost_bps)
                if ev.plan.effective_rt_cost_bps is not None
                else None
            ),
            "agg_rt_bps": float(ev.plan.aggressive_e0_rt_cost_bps),
            "e0_net_bps": ev.e0_baseline_net_bps,
            "e0_cls": ev.e0_baseline_classification,
            "strict_net_bps": ev.strict_realized_net_bps,
            "touch_net_bps": ev.touch_realized_net_bps,
        }
        for ev in evaluations
    ]
    df = pl.DataFrame(
        rows,
        schema={
            "status": pl.String,
            "strict_filled": pl.Boolean,
            "strict_lat_ms": pl.Float64,
            "touch_filled": pl.Boolean,
            "touch_lat_ms": pl.Float64,
            "full_ttl_cov": pl.Boolean,
            "entry_impr_bps": pl.Float64,
            "eff_rt_bps": pl.Float64,
            "agg_rt_bps": pl.Float64,
            "e0_net_bps": pl.Float64,
            "e0_cls": pl.String,
            "strict_net_bps": pl.Float64,
            "touch_net_bps": pl.Float64,
        },
    )

    t1_blocked = df.filter(pl.col("status") == "TRACK1_AGGRESSIVE_ONLY_PASSIVE_BLOCKED").height
    opt_disabled = df.filter(pl.col("status") == "SHADOW_OPT_IN_DISABLED").height
    t2 = df.filter(pl.col("status") == "TRACK2_SHADOW_EVALUATED")
    t2_n = t2.height

    if t2_n == 0:
        return MidpointAdverseSelectionSummary(
            total_events=df.height,
            track1_blocked_n=t1_blocked,
            track2_evaluated_n=0,
            opt_in_disabled_n=opt_disabled,
            strict_through_filled_n=0,
            strict_through_fill_rate=None,
            strict_through_full_ttl_covered_n=0,
            strict_through_full_ttl_fill_rate=None,
            strict_through_median_latency_ms=None,
            at_or_through_filled_n=0,
            at_or_through_fill_rate=None,
            at_or_through_median_latency_ms=None,
            queue_priority_fill_rate_illusion=None,
            mean_entry_improvement_vs_ask_bps=None,
            mean_effective_rt_cost_bps=None,
            mean_aggressive_e0_rt_cost_bps=_pl_opt_float(df["agg_rt_bps"]),
            strict_filled_e0_mean_net_bps=None,
            strict_unfilled_e0_mean_net_bps=None,
            strict_adverse_selection_gap_b0_bps=None,
            at_or_through_adverse_selection_gap_b0_bps=None,
            strict_unfilled_true_early_missed_n=0,
            at_or_through_unfilled_true_early_missed_n=0,
            queue_priority_realized_net_bps_illusion=None,
        )

    strict_df = t2.filter(pl.col("strict_filled"))
    strict_unfilled_df = t2.filter(~pl.col("strict_filled"))
    touch_df = t2.filter(pl.col("touch_filled"))
    touch_unfilled_df = t2.filter(~pl.col("touch_filled"))
    cov_df = t2.filter(pl.col("full_ttl_cov"))

    strict_fill_rate = round(strict_df.height / t2_n, 4)
    touch_fill_rate = round(touch_df.height / t2_n, 4)
    cov_fill_rate = (
        round(cov_df.filter(pl.col("strict_filled")).height / cov_df.height, 4)
        if cov_df.height > 0
        else None
    )

    s_f_e0 = _pl_opt_float(strict_df["e0_net_bps"])
    s_u_e0 = _pl_opt_float(strict_unfilled_df["e0_net_bps"])
    s_adv = round(s_f_e0 - s_u_e0, 4) if (s_f_e0 is not None and s_u_e0 is not None) else None

    t_f_e0 = _pl_opt_float(touch_df["e0_net_bps"])
    t_u_e0 = _pl_opt_float(touch_unfilled_df["e0_net_bps"])
    t_adv = round(t_f_e0 - t_u_e0, 4) if (t_f_e0 is not None and t_u_e0 is not None) else None

    s_missed_te = strict_unfilled_df.filter(pl.col("e0_cls") == "TRUE_EARLY_META_TREND").height
    t_missed_te = touch_unfilled_df.filter(pl.col("e0_cls") == "TRUE_EARLY_META_TREND").height

    s_real = _pl_opt_float(strict_df["strict_net_bps"])
    t_real = _pl_opt_float(touch_df["touch_net_bps"])
    qp_net_illusion = (
        round(t_real - s_real, 4) if (s_real is not None and t_real is not None) else None
    )

    return MidpointAdverseSelectionSummary(
        total_events=df.height,
        track1_blocked_n=t1_blocked,
        track2_evaluated_n=t2_n,
        opt_in_disabled_n=opt_disabled,
        strict_through_filled_n=strict_df.height,
        strict_through_fill_rate=strict_fill_rate,
        strict_through_full_ttl_covered_n=cov_df.height,
        strict_through_full_ttl_fill_rate=cov_fill_rate,
        strict_through_median_latency_ms=_pl_opt_float(strict_df["strict_lat_ms"], use_median=True),
        at_or_through_filled_n=touch_df.height,
        at_or_through_fill_rate=touch_fill_rate,
        at_or_through_median_latency_ms=_pl_opt_float(touch_df["touch_lat_ms"], use_median=True),
        queue_priority_fill_rate_illusion=round(touch_fill_rate - strict_fill_rate, 4),
        mean_entry_improvement_vs_ask_bps=_pl_opt_float(strict_df["entry_impr_bps"]),
        mean_effective_rt_cost_bps=_pl_opt_float(strict_df["eff_rt_bps"]),
        mean_aggressive_e0_rt_cost_bps=_pl_opt_float(t2["agg_rt_bps"]),
        strict_filled_e0_mean_net_bps=s_f_e0,
        strict_unfilled_e0_mean_net_bps=s_u_e0,
        strict_adverse_selection_gap_b0_bps=s_adv,
        at_or_through_adverse_selection_gap_b0_bps=t_adv,
        strict_unfilled_true_early_missed_n=s_missed_te,
        at_or_through_unfilled_true_early_missed_n=t_missed_te,
        queue_priority_realized_net_bps_illusion=qp_net_illusion,
    )


class MidpointShadowTelemetryStore:
    """Locked-down DuckDB shadow telemetry sink enforcing safety locks & sealed holdout checks."""

    def __init__(self, db_path: Path | str, *, risk_path: Path | None = None) -> None:
        self._risk_path = risk_path
        verify_risk_kernel_sha256(risk_path)
        self._db_target = str(db_path)
        if self._db_target != ":memory:":
            Path(self._db_target).parent.mkdir(parents=True, exist_ok=True)
        self._con = duckdb.connect(self._db_target)
        try:
            for stmt in _DUCKDB_SESSION_LOCKDOWN:
                self._con.execute(stmt)
            self._con.execute(_SHADOW_TELEMETRY_DDL)
        except Exception:
            self._con.close()
            raise

    def close(self) -> None:
        self._con.close()

    def __enter__(self) -> MidpointShadowTelemetryStore:
        return self

    def __exit__(self, exc_type: object, exc_val: object, exc_tb: object) -> None:
        self.close()

    @property
    def connection(self) -> duckdb.DuckDBPyConnection:
        return self._con

    def record(self, evaluation: MidpointFillEvaluation) -> None:
        """Persist a verified shadow evaluation row under all SQL CHECK & holdout constraints."""
        risk_sha = verify_risk_kernel_sha256(self._risk_path)
        plan = evaluation.plan
        validate_not_in_sealed_holdout(plan.alert_ts_utc, label="alert_ts_utc")
        if evaluation.strict_through.fill_ts_utc is not None:
            validate_not_in_sealed_holdout(
                evaluation.strict_through.fill_ts_utc, label="strict_fill_ts_utc"
            )
        if evaluation.at_or_through.fill_ts_utc is not None:
            validate_not_in_sealed_holdout(
                evaluation.at_or_through.fill_ts_utc, label="touch_fill_ts_utc"
            )

        self._con.execute(
            """
            INSERT INTO w39_midpoint_passive_shadow_telemetry (
                event_id,
                schema_version,
                symbol,
                side,
                track,
                status,
                passive_mode_allowed,
                policy_id,
                exit_mode,
                ttl_seconds,
                maker_rebate_assumed,
                alert_ts_ns,
                alert_ts_utc,
                nbbo_ts_ns,
                nbbo_bid,
                nbbo_ask,
                nbbo_spread_bps,
                limit_price,
                stop_price,
                entry_improvement_vs_ask_bps,
                effective_rt_cost_bps,
                aggressive_e0_rt_cost_bps,
                strict_through_filled,
                strict_fill_ts_ns,
                strict_fill_ts_utc,
                strict_fill_latency_ms,
                at_or_through_filled,
                touch_fill_ts_ns,
                touch_fill_ts_utc,
                touch_fill_latency_ms,
                queue_priority_fill_delta,
                queue_priority_latency_delta_ms,
                tape_coverage_sec,
                full_ttl_tape_covered,
                qualifying_trades_in_ttl,
                excluded_condition_trades,
                invalid_price_or_size_trades,
                pre_alert_trades_ignored,
                post_ttl_trades_ignored,
                e0_baseline_net_bps,
                e0_baseline_classification,
                strict_realized_net_bps,
                touch_realized_net_bps,
                block_reason,
                paper_only,
                live_execution_enabled,
                order_eligible,
                semi_auto_confirmed,
                mac_broker_ports,
                risk_kernel_sha256
            ) VALUES (
                ?, ?, ?, ?, ?, ?, ?, ?, ?, ?,
                ?, ?, ?, ?, ?, ?, ?, ?, ?, ?,
                ?, ?, ?, ?, ?, ?, ?, ?, ?, ?,
                ?, ?, ?, ?, ?, ?, ?, ?, ?, ?,
                ?, ?, ?, ?, ?, ?, ?, ?, ?, ?
            )
            """,
            [
                plan.event_id,
                evaluation.schema_version,
                plan.symbol,
                plan.side,
                plan.track,
                evaluation.status,
                plan.passive_mode_allowed,
                plan.policy_id,
                plan.exit_mode,
                plan.ttl_seconds,
                plan.maker_rebate_assumed,
                plan.alert_ts_ns,
                plan.alert_ts_utc,
                plan.nbbo_ts_ns,
                str(plan.nbbo_bid),
                str(plan.nbbo_ask),
                float(plan.nbbo_spread_bps),
                str(plan.limit_price) if plan.limit_price is not None else None,
                str(plan.stop_price) if plan.stop_price is not None else None,
                (
                    float(plan.entry_improvement_vs_ask_bps)
                    if plan.entry_improvement_vs_ask_bps is not None
                    else None
                ),
                (
                    float(plan.effective_rt_cost_bps)
                    if plan.effective_rt_cost_bps is not None
                    else None
                ),
                float(plan.aggressive_e0_rt_cost_bps),
                evaluation.strict_through.filled,
                evaluation.strict_through.fill_ts_ns,
                evaluation.strict_through.fill_ts_utc,
                evaluation.strict_through.fill_latency_ms,
                evaluation.at_or_through.filled,
                evaluation.at_or_through.fill_ts_ns,
                evaluation.at_or_through.fill_ts_utc,
                evaluation.at_or_through.fill_latency_ms,
                evaluation.queue_priority_fill_delta,
                evaluation.queue_priority_latency_delta_ms,
                evaluation.tape_coverage_sec,
                evaluation.full_ttl_tape_covered,
                evaluation.qualifying_trades_in_ttl,
                evaluation.excluded_condition_trades,
                evaluation.invalid_price_or_size_trades,
                evaluation.pre_alert_trades_ignored,
                evaluation.post_ttl_trades_ignored,
                evaluation.e0_baseline_net_bps,
                evaluation.e0_baseline_classification,
                evaluation.strict_realized_net_bps,
                evaluation.touch_realized_net_bps,
                plan.block_reason,
                PAPER_ONLY,
                LIVE_EXECUTION_ENABLED,
                ORDER_ELIGIBLE,
                SEMI_AUTO_CONFIRMED,
                MAC_BROKER_PORTS,
                risk_sha,
            ],
        )

    def read_as_polars(self) -> pl.DataFrame:
        """Read stored shadow telemetry rows directly into an upstream Polars DataFrame."""
        verify_risk_kernel_sha256(self._risk_path)
        return self._con.sql(
            "SELECT * FROM w39_midpoint_passive_shadow_telemetry ORDER BY alert_ts_ns ASC"
        ).pl()


__all__ = [
    "EXCLUDED_SIP_TRADE_CONDITIONS",
    "EXPECTED_RISK_KERNEL_SHA256",
    "LIVE_EXECUTION_ENABLED",
    "MAC_BROKER_PORTS",
    "ORDER_ELIGIBLE",
    "PAPER_ONLY",
    "PRE_REGISTERED_EXIT_MODE",
    "PRE_REGISTERED_POLICY_ID",
    "PRE_REGISTERED_TTL_SECONDS",
    "SCHEMA_VERSION",
    "SEALED_HOLDOUT_END_DATE",
    "SEALED_HOLDOUT_START_DATE",
    "SEMI_AUTO_CONFIRMED",
    "TRACK1_PASSIVE_BLOCK_REASON",
    "TRACK_1_TECHNICAL_SECTOR_MID_LARGE",
    "TRACK_2_SMALL_CAP_EARLY_EXTREME",
    "WAVE30_B0_T1_ARM_BPS",
    "WAVE30_B0_T1_LOCK_BPS",
    "CausalNbboQuote",
    "MidpointAdverseSelectionSummary",
    "MidpointFillEvaluation",
    "MidpointFillModeOutcome",
    "MidpointPassiveShadowAdapter",
    "MidpointShadowConfig",
    "MidpointShadowPlan",
    "MidpointShadowTelemetryStore",
    "OpportunityTrack",
    "SipTradeEvent",
    "TrackAlertInput",
    "is_in_sealed_holdout",
    "ns_to_utc_datetime",
    "summarize_shadow_batch_polars",
    "utc_datetime_to_ns",
    "validate_not_in_sealed_holdout",
    "verify_risk_kernel_sha256",
]
