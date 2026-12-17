"""Strict-PIT Causal Paired A/B Pruning Engine: Pure TV Upstream vs Legacy Custom Composite.

Compares:
- **Arm A (`ARM_A_PURE_UPSTREAM`)**: Pure official TradingView upstream signals
  (`TradingView/ta/10`, `TradingView/TechnicalRating/3`, native
  `ta.vwap`/`ta.supertrend`/`ta.atr`/`ta.roc`).
- **Arm B (`ARM_B_LEGACY_CUSTOM`)**: Legacy custom `tier0_omni_sota` composite archetypes.

Evaluates **Track 1 (`TRACK_1_TECHNICAL_SECTOR_MID_LARGE`)** and
**Track 2 (`TRACK_2_SMALL_CAP_EARLY_EXTREME`)** independently under strict fail-closed
point-in-time causality, net-of-spread/borrow exact `Decimal` expectancy in an isolated
50-digit context, horizon-bound non-overlapping forward windows across all lifecycle
statuses (`MATURE`, `PENDING`, `EXPIRED_UNRESOLVED`), explicit attrition accounting,
and pinned upstream scientific primitives (Zero-Self-Invention Q1/Q2):
- `pandas_market_calendars` (`NYSE`) for US 24x5 trading session dates (20:00 ET rollover
  mapped onto valid NYSE trading sessions, handling weekends & exchange holidays);
- `scipy.sparse.csgraph.connected_components` to union same-session observations with any
  cross-day overlapping forward windows (always clustered at least by NYSE session date,
  strictly monotone in session count, requiring ``>= 20`` independent session clusters);
- `numpy.random.default_rng` + `scipy.stats.bootstrap(..., paired=True, vectorized=True,
  method="percentile")` for deterministic paired cluster-ratio bootstrap CIs with
  Bonferroni FWER control across the 2 evaluated tracks (family 95% -> per-track 97.5%;
  within each track the 3 keep-custom criteria are conjunctive under Intersection-Union
  testing, with raw chase-trap / attrition non-increase intentionally conservative toward
  pruning custom code);
- `scipy.stats.binomtest(...).proportion_ci(method="wilson")` for Wilson 95% CIs on
  per-opportunity (`mature_n`, including abstentions) early-ignition rates.

Immutable safety locks:
``paper_only=True``, ``live_execution_enabled=False``, ``order_eligible=False``,
``semi_auto_confirmed=False``, ``mac_broker_ports=0``, and verified immutable
``src/tier0_sota/risk.py`` SHA-256 digest & loaded-module constants.
"""

from __future__ import annotations

import bisect
import hashlib
import hmac
import json
import math
import re
from collections import defaultdict
from collections.abc import Mapping, Sequence
from datetime import UTC, date, datetime, timedelta
from decimal import (
    ROUND_CEILING,
    ROUND_FLOOR,
    ROUND_HALF_EVEN,
    Context,
    Decimal,
    DivisionByZero,
    InvalidOperation,
    Overflow,
    localcontext,
)
from functools import lru_cache
from pathlib import Path
from typing import Any, Final, Literal, TypeGuard
from zoneinfo import ZoneInfo

import numpy as np
import pandas_market_calendars as mcal
from pydantic import BaseModel, ConfigDict, ValidationError, field_validator, model_validator
from scipy import stats as scipy_stats
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

from tier0_sota import risk as _risk

SCHEMA_VERSION: Final[Literal["tier0.tv-upstream-vs-custom-ab.v1"]] = (
    "tier0.tv-upstream-vs-custom-ab.v1"
)
EXPECTED_RISK_KERNEL_SHA256: Final[str] = (
    "ad8071dcd4196c4c529c02107114ebfdda6692bc9d7c220031f1b19ea3e4d847"
)

PAPER_ONLY: Final[Literal[True]] = True
LIVE_EXECUTION_ENABLED: Final[Literal[False]] = False
ORDER_ELIGIBLE: Final[Literal[False]] = False
SEMI_AUTO_CONFIRMED: Final[Literal[False]] = False
MAC_BROKER_PORTS: Final[Literal[0]] = 0

ARM_A_PURE_UPSTREAM: Final[Literal["ARM_A_PURE_UPSTREAM"]] = "ARM_A_PURE_UPSTREAM"
ARM_B_LEGACY_CUSTOM: Final[Literal["ARM_B_LEGACY_CUSTOM"]] = "ARM_B_LEGACY_CUSTOM"

TRACK_1_TECHNICAL_SECTOR_MID_LARGE: Final[Literal["TRACK_1_TECHNICAL_SECTOR_MID_LARGE"]] = (
    "TRACK_1_TECHNICAL_SECTOR_MID_LARGE"
)
TRACK_2_SMALL_CAP_EARLY_EXTREME: Final[Literal["TRACK_2_SMALL_CAP_EARLY_EXTREME"]] = (
    "TRACK_2_SMALL_CAP_EARLY_EXTREME"
)
ALL_TRACKS: Final[tuple[TrackName, ...]] = (
    TRACK_1_TECHNICAL_SECTOR_MID_LARGE,
    TRACK_2_SMALL_CAP_EARLY_EXTREME,
)

OUTCOME_MATURE: Final[Literal["MATURE"]] = "MATURE"
OUTCOME_PENDING: Final[Literal["PENDING"]] = "PENDING"
OUTCOME_EXPIRED_UNRESOLVED: Final[Literal["EXPIRED_UNRESOLVED"]] = "EXPIRED_UNRESOLVED"

INSUFFICIENT_SAMPLE: Final[Literal["INSUFFICIENT_SAMPLE"]] = "INSUFFICIENT_SAMPLE"
PRUNE_CUSTOM_USE_PURE_UPSTREAM: Final[Literal["PRUNE_CUSTOM_USE_PURE_UPSTREAM"]] = (
    "PRUNE_CUSTOM_USE_PURE_UPSTREAM"
)
KEEP_CUSTOM_PROVEN_EDGE: Final[Literal["KEEP_CUSTOM_PROVEN_EDGE"]] = "KEEP_CUSTOM_PROVEN_EDGE"

MIN_MATURE_N: Final[int] = 30
MIN_COVERAGE_PCT_INT: Final[int] = 60
MIN_INDEPENDENT_CLUSTERS: Final[int] = 20
SESSION_DATE_CLUSTER_MIN_DAYS: Final[int] = 20
FAMILY_CONFIDENCE_LEVEL_STR: Final[str] = "0.95"
PER_TRACK_BONFERRONI_CONFIDENCE_LEVEL: Final[float] = 1.0 - (0.05 / len(ALL_TRACKS))
PER_TRACK_BONFERRONI_CONFIDENCE_LEVEL_STR: Final[str] = "0.975"
DEFAULT_BOOTSTRAP_RESAMPLES: Final[int] = 2000
MIN_BOOTSTRAP_RESAMPLES: Final[int] = 1000
MAX_BOOTSTRAP_RESAMPLES: Final[int] = 10_000
MAX_BOOTSTRAP_ITERATIONS: Final[int] = 20_000_000
DEFAULT_BOOTSTRAP_SEED: Final[int] = 20261216
MAX_RECORDS_PER_RUN: Final[int] = 10_000
DEFAULT_MAX_CLOCK_SKEW_SEC: Final[int] = 60
MAX_ALLOWED_CLOCK_SKEW_SEC: Final[int] = 300
MAX_BAR_DECISION_LAG_SEC: Final[int] = 3600
MAX_INPUT_DECIMAL_SCALE: Final[int] = 12

ArmName = Literal["ARM_A_PURE_UPSTREAM", "ARM_B_LEGACY_CUSTOM"]
TrackName = Literal[
    "TRACK_1_TECHNICAL_SECTOR_MID_LARGE",
    "TRACK_2_SMALL_CAP_EARLY_EXTREME",
]
SignalSide = Literal["LONG", "SHORT"]
OutcomeStatus = Literal["MATURE", "PENDING", "EXPIRED_UNRESOLVED"]
OutcomeLabel = Literal[
    "EARLY_IGNITION",
    "CHASE_TRAP",
    "FALSE_ALARM",
    "NEUTRAL_FLAT",
    "ABSTAINED",
]
GovernanceVerdict = Literal[
    "INSUFFICIENT_SAMPLE",
    "PRUNE_CUSTOM_USE_PURE_UPSTREAM",
    "KEEP_CUSTOM_PROVEN_EDGE",
]
BootstrapMode = Literal["none", "session_date_cluster"]

_NY_TZ: Final[ZoneInfo] = ZoneInfo("America/New_York")
_ZERO: Final[Decimal] = Decimal("0")
_ONE: Final[Decimal] = Decimal("1")
_HUNDRED: Final[Decimal] = Decimal("100")
_QUANT_4: Final[Decimal] = Decimal("0.0001")
_QUANT_6: Final[Decimal] = Decimal("0.000001")
_MAX_ABS_BPS: Final[Decimal] = Decimal("1e9")
_MAX_ABS_DELTA_BPS: Final[Decimal] = Decimal("5e9")
_HEX_CHARS: Final[frozenset[str]] = frozenset("0123456789abcdef")
_SYMBOL_RE: Final[re.Pattern[str]] = re.compile(r"^[A-Z0-9._-]+(?::[A-Z0-9._-]+)?$")


def _clean_decimal_context() -> Context:
    """Return a fresh isolated 50-digit Decimal context immune to ambient traps/precision."""
    return Context(
        prec=50,
        rounding=ROUND_HALF_EVEN,
        traps=[InvalidOperation, DivisionByZero, Overflow],
    )


def _wall_clock_utc() -> datetime:
    """Private wall-clock accessor (monkeypatched in deterministic tests only)."""
    return datetime.now(UTC)


class RiskKernelImmutabilityError(RuntimeError):
    """Raised fail-closed when immutable ``src/tier0_sota/risk.py`` SHA-256 or constants diverge."""


class CausalABValidationError(ValueError):
    """Raised fail-closed on non-causal, duplicate, missing-timestamp, or malformed data."""


def verify_risk_kernel_sha256() -> str:
    """Verify loaded ``tier0_sota.risk`` file SHA-256 and runtime safety constants."""
    risk_file = getattr(_risk, "__file__", None)
    if not isinstance(risk_file, str) or not risk_file:
        raise RiskKernelImmutabilityError("Loaded tier0_sota.risk module has no __file__")
    target = Path(risk_file)
    if target.is_symlink() or not target.is_file():
        raise RiskKernelImmutabilityError(f"Risk kernel file invalid or symlink at {target}")
    digest = hashlib.sha256(target.read_bytes()).hexdigest()
    if not hmac.compare_digest(digest, EXPECTED_RISK_KERNEL_SHA256):
        raise RiskKernelImmutabilityError(
            f"Risk kernel SHA-256 mismatch: expected {EXPECTED_RISK_KERNEL_SHA256}, got {digest}"
        )
    if (
        getattr(_risk, "MAX_STOP_LOSS_PCT", None) != Decimal("0.0200")
        or getattr(_risk, "MAX_STOP_LOSS_BPS", None) != 200
        or getattr(_risk, "DAILY_DRAWDOWN_BREAKER_PCT", None) != Decimal("0.0150")
    ):
        raise RiskKernelImmutabilityError(
            "Loaded tier0_sota.risk runtime constants diverged from immutable Tier-0 bounds"
        )
    return digest


def _parse_strict_bool(value: Any, *, field_name: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"{field_name} must be a strict bool, got {type(value).__name__}")
    return value


def _parse_decimal(
    value: Any,
    *,
    field_name: str,
    allow_none: bool = False,
    non_negative: bool = False,
    max_abs: Decimal = _MAX_ABS_BPS,
) -> Decimal | None:
    if value is None:
        if allow_none:
            return None
        raise ValueError(f"{field_name} is required and cannot be None")
    if isinstance(value, bool):
        raise ValueError(f"{field_name} cannot be bool")
    if isinstance(value, float):
        raise ValueError(
            f"{field_name} cannot be float (pass Decimal, int, or canonical decimal str): {value!r}"
        )
    if isinstance(value, str):
        stripped = value.strip()
        if not stripped or "_" in stripped:
            raise ValueError(f"{field_name} is not a canonical decimal string: {value!r}")
        raw_str: Any = stripped
    elif isinstance(value, (Decimal, int)):
        raw_str = value
    else:
        raise ValueError(
            f"{field_name} must be Decimal, int, or canonical decimal str, got "
            f"{type(value).__name__}"
        )
    try:
        with localcontext(_clean_decimal_context()):
            dec = raw_str if isinstance(raw_str, Decimal) else Decimal(str(raw_str).strip())
            if not dec.is_finite():
                raise ValueError(f"{field_name} must be finite, got {value!r}")
            exp = dec.as_tuple().exponent
            if isinstance(exp, int) and -exp > MAX_INPUT_DECIMAL_SCALE:
                raise ValueError(
                    f"{field_name} precision exceeds {MAX_INPUT_DECIMAL_SCALE} decimal places: "
                    f"{value!r}"
                )
            if dec.copy_abs() > max_abs:
                raise ValueError(f"{field_name} magnitude exceeds {max_abs}: {value!r}")
            if non_negative and dec < _ZERO:
                raise ValueError(f"{field_name} must be >= 0, got {dec}")
            return _ZERO if dec == _ZERO else dec
    except InvalidOperation as exc:
        raise ValueError(f"{field_name} is not a valid finite Decimal: {value!r}") from exc


def _canonical_dec_str(value: Decimal | None) -> str | None:
    """Scale-invariant decimal string so ``40.0`` and ``40.00`` hash identically."""
    if value is None:
        return None
    with localcontext(_clean_decimal_context()):
        if value == _ZERO:
            return "0"
        rendered = format(value.normalize(), "f")
        if "." in rendered:
            rendered = rendered.rstrip("0").rstrip(".")
        return "0" if rendered in {"", "-0"} else rendered


def _parse_utc_dt(value: Any, *, field_name: str) -> datetime:
    """Parse strictly timezone-aware datetime or ISO-8601 string into UTC."""
    if value is None or isinstance(value, bool):
        raise CausalABValidationError(f"{field_name} must be a timezone-aware datetime or ISO str")
    if isinstance(value, datetime):
        dt = value
    elif isinstance(value, str) and value.strip():
        raw = value.strip()
        if raw.endswith(("Z", "z")):
            raw = f"{raw[:-1]}+00:00"
        try:
            dt = datetime.fromisoformat(raw)
        except ValueError as exc:
            raise CausalABValidationError(
                f"{field_name} is not a valid ISO-8601 timestamp: {value!r}"
            ) from exc
    else:
        raise CausalABValidationError(
            f"{field_name} must be a timezone-aware datetime or ISO-8601 string, got {value!r}"
        )
    if dt.tzinfo is None or dt.utcoffset() is None:
        raise CausalABValidationError(f"{field_name} must be timezone-aware, got {value!r}")
    try:
        return dt.astimezone(UTC)
    except OverflowError as exc:
        raise CausalABValidationError(f"{field_name} UTC conversion overflow: {value!r}") from exc


def _quant(value: Decimal, quantum: Decimal, *, rounding: str = ROUND_HALF_EVEN) -> Decimal:
    with localcontext(_clean_decimal_context()):
        q = value.quantize(quantum, rounding=rounding)
        return _ZERO.quantize(quantum) if q == _ZERO else q


def _q4_str(value: Decimal | None) -> str | None:
    if value is None:
        return None
    return str(_quant(value, _QUANT_4))


def _q6_str(value: Decimal | None) -> str | None:
    if value is None:
        return None
    return str(_quant(value, _QUANT_6))


def _is_hex64(value: Any) -> TypeGuard[str]:
    return isinstance(value, str) and len(value) == 64 and all(ch in _HEX_CHARS for ch in value)


def _is_nonneg_int(val: Any) -> TypeGuard[int]:
    return type(val) is int and val >= 0


class ArmObservation(BaseModel):
    """Single-arm causal outcome & cost observation on a paired decision opportunity."""

    model_config = ConfigDict(extra="forbid", frozen=True, revalidate_instances="always")

    arm: ArmName
    triggered: bool
    gross_return_bps: Decimal | None = None
    spread_bps: Decimal = _ZERO
    borrow_bps: Decimal = _ZERO
    fee_slippage_bps: Decimal = _ZERO
    outcome_label: OutcomeLabel | None = None

    @field_validator("triggered", mode="before")
    @classmethod
    def _v_triggered(cls, value: Any) -> bool:
        return _parse_strict_bool(value, field_name="triggered")

    @field_validator("gross_return_bps", mode="before")
    @classmethod
    def _v_gross(cls, value: Any) -> Decimal | None:
        return _parse_decimal(value, field_name="gross_return_bps", allow_none=True)

    @field_validator("spread_bps", mode="before")
    @classmethod
    def _v_spread(cls, value: Any) -> Decimal:
        parsed = _parse_decimal(value, field_name="spread_bps", allow_none=False, non_negative=True)
        if parsed is None:
            raise ValueError("spread_bps cannot be None")
        return parsed

    @field_validator("borrow_bps", mode="before")
    @classmethod
    def _v_borrow(cls, value: Any) -> Decimal:
        parsed = _parse_decimal(value, field_name="borrow_bps", allow_none=False, non_negative=True)
        if parsed is None:
            raise ValueError("borrow_bps cannot be None")
        return parsed

    @field_validator("fee_slippage_bps", mode="before")
    @classmethod
    def _v_fee(cls, value: Any) -> Decimal:
        parsed = _parse_decimal(
            value, field_name="fee_slippage_bps", allow_none=False, non_negative=True
        )
        if parsed is None:
            raise ValueError("fee_slippage_bps cannot be None")
        return parsed

    @model_validator(mode="after")
    def _v_arm_semantics(self) -> ArmObservation:
        if not self.triggered:
            if self.gross_return_bps is not None and self.gross_return_bps != _ZERO:
                raise ValueError("untriggered arm cannot have non-zero gross_return_bps")
            if (
                self.spread_bps != _ZERO
                or self.borrow_bps != _ZERO
                or self.fee_slippage_bps != _ZERO
            ):
                raise ValueError("untriggered arm cannot carry non-zero execution/borrow costs")
            if self.outcome_label not in (None, "ABSTAINED"):
                raise ValueError(
                    "untriggered arm must have outcome_label in (None, 'ABSTAINED'), "
                    f"got {self.outcome_label!r}"
                )
        else:
            if self.outcome_label == "ABSTAINED":
                raise ValueError("triggered arm cannot have outcome_label='ABSTAINED'")
            if self.gross_return_bps is not None:
                net = self.net_bps()
                if self.outcome_label == "EARLY_IGNITION" and net <= _ZERO:
                    raise ValueError(f"EARLY_IGNITION label contradicts non-positive net_bps={net}")
                if self.outcome_label == "CHASE_TRAP" and net > _ZERO:
                    raise ValueError(f"CHASE_TRAP label contradicts positive net_bps={net}")
                if self.outcome_label == "FALSE_ALARM" and net > _ZERO:
                    raise ValueError(f"FALSE_ALARM label contradicts positive net_bps={net}")
        return self

    def net_bps(self) -> Decimal:
        """Exact net-of-spread/borrow/fee expectancy in basis points (isolated 50-digit context)."""
        if not self.triggered:
            return _ZERO
        if self.gross_return_bps is None:
            raise CausalABValidationError(f"triggered arm {self.arm} missing gross_return_bps")
        with localcontext(_clean_decimal_context()):
            net = self.gross_return_bps - self.spread_bps - self.borrow_bps - self.fee_slippage_bps
            return _ZERO if net == _ZERO else net


class PairedSignalRecord(BaseModel):
    """Strict-PIT paired A/B evaluation record for Arm A (Upstream) vs Arm B (Custom)."""

    model_config = ConfigDict(extra="forbid", frozen=True, revalidate_instances="always")

    pair_id: str
    symbol: str
    track: TrackName
    side: SignalSide
    bar_close_ts_utc: datetime
    decision_ts_utc: datetime
    outcome_due_ts_utc: datetime
    mature: bool
    outcome_status: OutcomeStatus | None = None
    outcome_ts_utc: datetime | None = None
    is_synthetic_duplicate: bool = False
    arm_a: ArmObservation
    arm_b: ArmObservation

    @field_validator("pair_id", mode="before")
    @classmethod
    def _v_pair_id(cls, value: Any) -> str:
        if not isinstance(value, str) or not value.strip():
            raise ValueError("pair_id must be a non-empty string")
        return value.strip()

    @field_validator("symbol", mode="before")
    @classmethod
    def _v_symbol(cls, value: Any) -> str:
        if not isinstance(value, str) or not value.strip():
            raise ValueError("symbol must be a non-empty string")
        cleaned = value.strip().upper()
        if not _SYMBOL_RE.match(cleaned):
            raise ValueError(f"malformed symbol: {value!r}")
        return cleaned

    @field_validator("mature", mode="before")
    @classmethod
    def _v_mature(cls, value: Any) -> bool:
        return _parse_strict_bool(value, field_name="mature")

    @field_validator("is_synthetic_duplicate", mode="before")
    @classmethod
    def _v_synthetic_dup(cls, value: Any) -> bool:
        return _parse_strict_bool(value, field_name="is_synthetic_duplicate")

    @field_validator("bar_close_ts_utc", mode="before")
    @classmethod
    def _v_bar_close(cls, value: Any) -> datetime:
        return _parse_utc_dt(value, field_name="bar_close_ts_utc")

    @field_validator("decision_ts_utc", mode="before")
    @classmethod
    def _v_decision_ts(cls, value: Any) -> datetime:
        return _parse_utc_dt(value, field_name="decision_ts_utc")

    @field_validator("outcome_due_ts_utc", mode="before")
    @classmethod
    def _v_outcome_due_ts(cls, value: Any) -> datetime:
        return _parse_utc_dt(value, field_name="outcome_due_ts_utc")

    @field_validator("outcome_ts_utc", mode="before")
    @classmethod
    def _v_outcome_ts(cls, value: Any) -> datetime | None:
        if value is None:
            return None
        return _parse_utc_dt(value, field_name="outcome_ts_utc")

    @property
    def resolved_status(self) -> OutcomeStatus:
        """Canonical lifecycle status (``MATURE``, ``PENDING``, or ``EXPIRED_UNRESOLVED``)."""
        if self.outcome_status is not None:
            return self.outcome_status
        return OUTCOME_MATURE if self.mature else OUTCOME_PENDING

    @model_validator(mode="after")
    def _v_causal_record(self) -> PairedSignalRecord:
        if self.is_synthetic_duplicate:
            raise ValueError(f"synthetic duplicate record rejected fail-closed: {self.pair_id}")
        if self.arm_a.arm != ARM_A_PURE_UPSTREAM:
            raise ValueError(f"arm_a.arm must be {ARM_A_PURE_UPSTREAM}, got {self.arm_a.arm}")
        if self.arm_b.arm != ARM_B_LEGACY_CUSTOM:
            raise ValueError(f"arm_b.arm must be {ARM_B_LEGACY_CUSTOM}, got {self.arm_b.arm}")
        if not self.arm_a.triggered and not self.arm_b.triggered:
            raise ValueError(
                "paired signal record requires at least one arm triggered "
                "(neither-arm abstention cannot pad mature_n)"
            )
        if self.bar_close_ts_utc > self.decision_ts_utc:
            raise ValueError(
                f"bar_close_ts_utc ({self.bar_close_ts_utc.isoformat()}) cannot be after "
                f"decision_ts_utc ({self.decision_ts_utc.isoformat()})"
            )
        if self.decision_ts_utc - self.bar_close_ts_utc > timedelta(
            seconds=MAX_BAR_DECISION_LAG_SEC
        ):
            raise ValueError(
                f"stale feature bar rejected fail-closed: bar_close_ts_utc->decision_ts_utc lag "
                f"exceeds MAX_BAR_DECISION_LAG_SEC ({MAX_BAR_DECISION_LAG_SEC}s)"
            )
        if self.outcome_due_ts_utc <= self.decision_ts_utc:
            raise ValueError(
                f"outcome_due_ts_utc ({self.outcome_due_ts_utc.isoformat()}) must be strictly "
                f"after decision_ts_utc ({self.decision_ts_utc.isoformat()})"
            )

        status = self.resolved_status
        if self.mature and status != OUTCOME_MATURE:
            raise ValueError(f"mature=True conflicts with outcome_status={status!r}")
        if not self.mature and status == OUTCOME_MATURE:
            raise ValueError("mature=False conflicts with outcome_status='MATURE'")

        if status == OUTCOME_MATURE:
            if self.outcome_ts_utc is None:
                raise ValueError("mature record missing required outcome_ts_utc")
            if self.outcome_ts_utc <= self.decision_ts_utc:
                raise ValueError(
                    f"outcome_ts_utc ({self.outcome_ts_utc.isoformat()}) must be strictly after "
                    f"decision_ts_utc ({self.decision_ts_utc.isoformat()})"
                )
            if self.outcome_ts_utc < self.outcome_due_ts_utc:
                raise ValueError(
                    f"outcome_ts_utc ({self.outcome_ts_utc.isoformat()}) must be >= "
                    f"outcome_due_ts_utc ({self.outcome_due_ts_utc.isoformat()}) to prevent "
                    "horizon truncation / early-exit cherry-picking"
                )
            for arm_obs in (self.arm_a, self.arm_b):
                if arm_obs.triggered:
                    if arm_obs.gross_return_bps is None:
                        raise ValueError(
                            f"mature triggered arm {arm_obs.arm} missing gross_return_bps"
                        )
                    if arm_obs.outcome_label is None:
                        raise ValueError(
                            f"mature triggered arm {arm_obs.arm} missing outcome_label"
                        )
        else:
            if self.outcome_ts_utc is not None:
                raise ValueError(f"{status} (mature=False) record cannot carry outcome_ts_utc")
            for arm_obs in (self.arm_a, self.arm_b):
                if arm_obs.gross_return_bps is not None:
                    raise ValueError(
                        f"{status} record arm {arm_obs.arm} cannot carry gross_return_bps"
                    )
                if arm_obs.outcome_label is not None:
                    raise ValueError(
                        f"{status} record arm {arm_obs.arm} cannot carry outcome_label"
                    )
                if (
                    arm_obs.spread_bps != _ZERO
                    or arm_obs.borrow_bps != _ZERO
                    or arm_obs.fee_slippage_bps != _ZERO
                ):
                    raise ValueError(
                        f"{status} record arm {arm_obs.arm} cannot carry realized costs"
                    )
        return self


def wilson_ci_95(successes: int, total: int) -> tuple[Decimal | None, Decimal | None]:
    """Compute conservative Wilson score 95% CI in ``[0, 1]`` via upstream ``scipy.stats``."""
    if isinstance(successes, bool) or not isinstance(successes, int):
        raise CausalABValidationError(f"successes must be int, got {successes!r}")
    if isinstance(total, bool) or not isinstance(total, int):
        raise CausalABValidationError(f"total must be int, got {total!r}")
    if total < 0 or successes < 0 or successes > total:
        raise CausalABValidationError(
            f"Invalid binomial counts: successes={successes}, total={total}"
        )
    if total == 0:
        return (None, None)

    ci = scipy_stats.binomtest(successes, total).proportion_ci(
        confidence_level=0.95,
        method="wilson",
    )
    raw_lo_f = float(ci.low)
    raw_hi_f = float(ci.high)
    if not (math.isfinite(raw_lo_f) and math.isfinite(raw_hi_f)):
        raise CausalABValidationError("scipy.stats Wilson CI returned non-finite bounds")

    with localcontext(_clean_decimal_context()):
        raw_lo = max(_ZERO, Decimal(str(raw_lo_f)))
        raw_hi = min(_ONE, Decimal(str(raw_hi_f)))

    lo = max(_ZERO, _quant(raw_lo, _QUANT_6, rounding=ROUND_FLOOR))
    hi = min(_ONE, _quant(raw_hi, _QUANT_6, rounding=ROUND_CEILING))
    return (lo, hi)


def _validate_bootstrap_params(
    n_resamples: int,
    seed: int,
    confidence_level: float = 0.95,
) -> None:
    if (
        isinstance(n_resamples, bool)
        or not isinstance(n_resamples, int)
        or not (MIN_BOOTSTRAP_RESAMPLES <= n_resamples <= MAX_BOOTSTRAP_RESAMPLES)
    ):
        raise CausalABValidationError(
            f"n_resamples must be int in [{MIN_BOOTSTRAP_RESAMPLES}, {MAX_BOOTSTRAP_RESAMPLES}], "
            f"got {n_resamples!r}"
        )
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise CausalABValidationError(f"seed must be int, got {seed!r}")
    if (
        isinstance(confidence_level, bool)
        or not isinstance(confidence_level, (int, float))
        or not math.isfinite(float(confidence_level))
        or not (0.5 < float(confidence_level) < 1.0)
    ):
        raise CausalABValidationError(
            f"confidence_level must be finite float in (0.5, 1.0), got {confidence_level!r}"
        )


def _cluster_ratio_stat(
    sums: np.ndarray,
    sizes: np.ndarray,
    *,
    axis: int = -1,
) -> np.ndarray:
    """Vectorized cluster-ratio mean statistic for ``scipy.stats.bootstrap(..., paired=True)``."""
    return np.sum(sums, axis=axis) / np.sum(sizes, axis=axis)


def clustered_paired_bootstrap_ci_95(
    clusters_bps: Sequence[Sequence[Decimal]],
    *,
    n_resamples: int = DEFAULT_BOOTSTRAP_RESAMPLES,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
    domain: str = "global",
    confidence_level: float = 0.95,
) -> tuple[Decimal | None, Decimal | None]:
    """Deterministic cluster-ratio bootstrap CI via ``numpy`` + ``scipy.stats``."""
    _validate_bootstrap_params(n_resamples, seed, confidence_level)
    if len(clusters_bps) == 0:
        return (None, None)

    clean_clusters: list[list[Decimal]] = []
    for c_idx, cluster in enumerate(clusters_bps):
        if len(cluster) == 0:
            raise CausalABValidationError(f"clusters_bps[{c_idx}] cannot be empty")
        clean_c: list[Decimal] = []
        for i_idx, raw in enumerate(cluster):
            try:
                dec = _parse_decimal(
                    raw,
                    field_name=f"clusters_bps[{c_idx}][{i_idx}]",
                    allow_none=False,
                    max_abs=_MAX_ABS_DELTA_BPS,
                )
            except ValueError as exc:
                raise CausalABValidationError(str(exc)) from exc
            if dec is None:
                raise CausalABValidationError(f"clusters_bps[{c_idx}][{i_idx}] cannot be None")
            clean_c.append(dec)
        clean_clusters.append(clean_c)

    g = len(clean_clusters)
    if g < MIN_INDEPENDENT_CLUSTERS:
        return (None, None)
    if n_resamples * g > MAX_BOOTSTRAP_ITERATIONS:
        raise CausalABValidationError(
            f"bootstrap work n_resamples*clusters ({n_resamples}*{g}) exceeds "
            f"MAX_BOOTSTRAP_ITERATIONS ({MAX_BOOTSTRAP_ITERATIONS})"
        )

    with localcontext(_clean_decimal_context()):
        cluster_sums_dec = [sum(c, _ZERO) for c in clean_clusters]
        cluster_sizes_int = [len(c) for c in clean_clusters]
        s0, m0 = cluster_sums_dec[0], Decimal(cluster_sizes_int[0])
        if all(
            s * m0 == s0 * Decimal(m)
            for s, m in zip(cluster_sums_dec, cluster_sizes_int, strict=True)
        ):
            exact_mean = s0 / m0
            return (
                _quant(exact_mean, _QUANT_4, rounding=ROUND_FLOOR),
                _quant(exact_mean, _QUANT_4, rounding=ROUND_CEILING),
            )
        total_obs = sum(cluster_sizes_int)
        shift_dec = sum(cluster_sums_dec, _ZERO) / Decimal(total_obs)
        residual_sums = np.array(
            [
                float(s - shift_dec * Decimal(m))
                for s, m in zip(cluster_sums_dec, cluster_sizes_int, strict=True)
            ],
            dtype=np.float64,
        )
    sizes_arr = np.array(cluster_sizes_int, dtype=np.float64)

    seed_digest = hashlib.sha256(
        f"tier0.ab.cluster.v2:{seed}:{domain}:{g}:{total_obs}:{confidence_level:.6f}".encode()
    ).digest()
    rng = np.random.default_rng(int.from_bytes(seed_digest[:16], "big"))

    boot = scipy_stats.bootstrap(
        (residual_sums, sizes_arr),
        statistic=_cluster_ratio_stat,
        paired=True,
        vectorized=True,
        batch=min(n_resamples, 500),
        confidence_level=float(confidence_level),
        n_resamples=n_resamples,
        method="percentile",
        rng=rng,
    )
    lo_f = float(boot.confidence_interval.low)
    hi_f = float(boot.confidence_interval.high)
    if not (math.isfinite(lo_f) and math.isfinite(hi_f)):
        raise CausalABValidationError("scipy.stats.bootstrap returned non-finite CI bounds")

    with localcontext(_clean_decimal_context()):
        raw_lo = shift_dec + Decimal(str(lo_f))
        raw_hi = shift_dec + Decimal(str(hi_f))

    return (
        _quant(raw_lo, _QUANT_4, rounding=ROUND_FLOOR),
        _quant(raw_hi, _QUANT_4, rounding=ROUND_CEILING),
    )


def paired_bootstrap_ci_95(
    deltas_bps: Sequence[Decimal],
    *,
    n_resamples: int = DEFAULT_BOOTSTRAP_RESAMPLES,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
    domain: str = "global",
    confidence_level: float = 0.95,
) -> tuple[Decimal | None, Decimal | None]:
    """Deterministic paired bootstrap CI over independent (Arm B - Arm A) bps via SciPy."""
    _validate_bootstrap_params(n_resamples, seed, confidence_level)
    if len(deltas_bps) < MIN_INDEPENDENT_CLUSTERS:
        for idx, raw in enumerate(deltas_bps):
            try:
                _parse_decimal(
                    raw,
                    field_name=f"deltas_bps[{idx}]",
                    allow_none=False,
                    max_abs=_MAX_ABS_DELTA_BPS,
                )
            except ValueError as exc:
                raise CausalABValidationError(str(exc)) from exc
        return (None, None)
    return clustered_paired_bootstrap_ci_95(
        [[d] for d in deltas_bps],
        n_resamples=n_resamples,
        seed=seed,
        domain=domain,
        confidence_level=confidence_level,
    )


def _canonical_json_bytes(payload: Mapping[str, Any]) -> bytes:
    return json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")


def _unsigned_manifest_view(payload: Mapping[str, Any]) -> dict[str, Any]:
    return {
        k: v for k, v in payload.items() if k not in {"manifest_sha256", "manifest_hmac_sha256"}
    }


def compute_manifest_sha256(payload: Mapping[str, Any]) -> str:
    """Compute canonical content-integrity SHA-256 hex digest excluding seal fields."""
    return hashlib.sha256(_canonical_json_bytes(_unsigned_manifest_view(payload))).hexdigest()


def compute_manifest_hmac_sha256(payload: Mapping[str, Any], hmac_key: bytes) -> str:
    """Compute keyed tamper-evident HMAC-SHA256 over canonical unsigned manifest bytes."""
    if not isinstance(hmac_key, bytes) or len(hmac_key) == 0:
        raise CausalABValidationError("hmac_key must be non-empty bytes")
    return hmac.new(
        hmac_key,
        _canonical_json_bytes(_unsigned_manifest_view(payload)),
        hashlib.sha256,
    ).hexdigest()


def _canonical_input_records_sha256(records: Sequence[PairedSignalRecord]) -> str:
    ordered = sorted(records, key=lambda r: (r.track, r.decision_ts_utc, r.pair_id))
    serialized: list[dict[str, Any]] = []
    for r in ordered:
        serialized.append(
            {
                "pair_id": r.pair_id,
                "symbol": r.symbol,
                "track": r.track,
                "side": r.side,
                "bar_close_ts_utc": r.bar_close_ts_utc.isoformat(),
                "decision_ts_utc": r.decision_ts_utc.isoformat(),
                "outcome_due_ts_utc": r.outcome_due_ts_utc.isoformat(),
                "mature": r.mature,
                "outcome_status": r.resolved_status,
                "outcome_ts_utc": (
                    r.outcome_ts_utc.isoformat() if r.outcome_ts_utc is not None else None
                ),
                "arm_a": {
                    "arm": r.arm_a.arm,
                    "triggered": r.arm_a.triggered,
                    "gross_return_bps": _canonical_dec_str(r.arm_a.gross_return_bps),
                    "spread_bps": _canonical_dec_str(r.arm_a.spread_bps),
                    "borrow_bps": _canonical_dec_str(r.arm_a.borrow_bps),
                    "fee_slippage_bps": _canonical_dec_str(r.arm_a.fee_slippage_bps),
                    "outcome_label": r.arm_a.outcome_label,
                },
                "arm_b": {
                    "arm": r.arm_b.arm,
                    "triggered": r.arm_b.triggered,
                    "gross_return_bps": _canonical_dec_str(r.arm_b.gross_return_bps),
                    "spread_bps": _canonical_dec_str(r.arm_b.spread_bps),
                    "borrow_bps": _canonical_dec_str(r.arm_b.borrow_bps),
                    "fee_slippage_bps": _canonical_dec_str(r.arm_b.fee_slippage_bps),
                    "outcome_label": r.arm_b.outcome_label,
                },
            }
        )
    return hashlib.sha256(
        json.dumps(serialized, sort_keys=True, separators=(",", ":"), allow_nan=False).encode(
            "utf-8"
        )
    ).hexdigest()


def _derive_track_verdict(
    *,
    mature_n: int,
    total_n: int,
    cluster_count: int,
    ci_low_bps: Decimal | None,
    arm_a_chase_count: int,
    arm_b_chase_count: int,
    arm_a_expired_triggered_n: int,
    arm_b_expired_triggered_n: int,
) -> tuple[GovernanceVerdict, list[str]]:
    sample_ok = mature_n >= MIN_MATURE_N
    coverage_ok = total_n > 0 and (mature_n * 100 >= MIN_COVERAGE_PCT_INT * total_n)
    clusters_ok = cluster_count >= MIN_INDEPENDENT_CLUSTERS

    reasons: list[str] = []
    if not sample_ok or not coverage_ok or not clusters_ok:
        if not sample_ok:
            reasons.append(f"MATURE_N_BELOW_{MIN_MATURE_N}")
        if not coverage_ok:
            reasons.append(f"COVERAGE_BELOW_{MIN_COVERAGE_PCT_INT}_PCT")
        if sample_ok and coverage_ok and not clusters_ok:
            reasons.append(f"INDEPENDENT_CLUSTERS_BELOW_{MIN_INDEPENDENT_CLUSTERS}")
        return (INSUFFICIENT_SAMPLE, reasons)

    ci_positive = ci_low_bps is not None and ci_low_bps > _ZERO
    chase_increased = arm_b_chase_count > arm_a_chase_count
    attrition_increased = arm_b_expired_triggered_n > arm_a_expired_triggered_n
    if not ci_positive or chase_increased or attrition_increased:
        if not ci_positive:
            reasons.append("PAIRED_DELTA_CI_LOW_NON_POSITIVE")
        if chase_increased:
            reasons.append("CUSTOM_INCREASES_CHASE_TRAP_RATE")
        if attrition_increased:
            reasons.append("CUSTOM_INCREASES_UNRESOLVED_ATTRITION")
        return (PRUNE_CUSTOM_USE_PURE_UPSTREAM, reasons)

    return (
        KEEP_CUSTOM_PROVEN_EDGE,
        ["PROVEN_POSITIVE_NET_EDGE_AND_NON_INCREASING_CHASE_TRAPS"],
    )


def _verify_track_semantics(
    track_name: TrackName,
    track_doc: Mapping[str, Any],
    *,
    expected_resamples: int,
    expected_seed: int,
) -> bool:
    if track_doc.get("track") != track_name:
        return False
    total_n = track_doc.get("total_n")
    mature_n = track_doc.get("mature_n")
    pending_n = track_doc.get("pending_n")
    expired_n = track_doc.get("expired_unresolved_n")
    cluster_count = track_doc.get("cluster_count")
    arm_a_exp = track_doc.get("arm_a_expired_triggered_n")
    arm_b_exp = track_doc.get("arm_b_expired_triggered_n")
    if not (
        _is_nonneg_int(total_n)
        and _is_nonneg_int(mature_n)
        and _is_nonneg_int(pending_n)
        and _is_nonneg_int(expired_n)
        and _is_nonneg_int(cluster_count)
        and _is_nonneg_int(arm_a_exp)
        and _is_nonneg_int(arm_b_exp)
    ):
        return False
    if total_n != mature_n + pending_n + expired_n:
        return False
    if arm_a_exp > expired_n or arm_b_exp > expired_n:
        return False
    if mature_n == 0 and cluster_count != 0:
        return False
    if mature_n > 0 and (cluster_count < 1 or cluster_count > mature_n):
        return False
    bootstrap_mode = track_doc.get("bootstrap_mode")
    if mature_n == 0:
        if bootstrap_mode != "none":
            return False
    elif bootstrap_mode != "session_date_cluster":
        return False

    with localcontext(_clean_decimal_context()):
        expected_cov = _q6_str((Decimal(mature_n) / Decimal(total_n)) if total_n > 0 else _ZERO)
    if track_doc.get("coverage_ratio") != expected_cov:
        return False

    arm_a = track_doc.get("arm_a")
    arm_b = track_doc.get("arm_b")
    paired_delta = track_doc.get("paired_delta")
    if not (
        isinstance(arm_a, Mapping)
        and isinstance(arm_b, Mapping)
        and isinstance(paired_delta, Mapping)
    ):
        return False
    if (
        paired_delta.get("n_resamples") != expected_resamples
        or paired_delta.get("bootstrap_seed") != expected_seed
        or paired_delta.get("confidence_level") != PER_TRACK_BONFERRONI_CONFIDENCE_LEVEL_STR
    ):
        return False

    for expected_arm, arm_doc in ((ARM_A_PURE_UPSTREAM, arm_a), (ARM_B_LEGACY_CUSTOM, arm_b)):
        if arm_doc.get("arm") != expected_arm or arm_doc.get("mature_n") != mature_n:
            return False
        trig = arm_doc.get("triggered_n")
        early = arm_doc.get("early_ignition_count")
        chase = arm_doc.get("chase_trap_count")
        false_n = arm_doc.get("false_alarm_count")
        neutral = arm_doc.get("neutral_flat_count")
        abstained = arm_doc.get("abstained_count")
        if not (
            _is_nonneg_int(trig)
            and _is_nonneg_int(early)
            and _is_nonneg_int(chase)
            and _is_nonneg_int(false_n)
            and _is_nonneg_int(neutral)
            and _is_nonneg_int(abstained)
        ):
            return False
        if early + chase + false_n + neutral != trig or trig + abstained != mature_n:
            return False
        wilson = arm_doc.get("early_ignition_wilson_ci_95")
        if not isinstance(wilson, Mapping):
            return False
        w_lo, w_hi = wilson_ci_95(early, mature_n)
        if wilson.get("low") != _q6_str(w_lo) or wilson.get("high") != _q6_str(w_hi):
            return False
        if mature_n == 0:
            if (
                arm_doc.get("early_ignition_rate") is not None
                or arm_doc.get("chase_trap_rate") is not None
                or arm_doc.get("false_alarm_rate") is not None
            ):
                return False
        else:
            with localcontext(_clean_decimal_context()):
                n_dec = Decimal(mature_n)
                if (
                    arm_doc.get("early_ignition_rate") != _q6_str(Decimal(early) / n_dec)
                    or arm_doc.get("chase_trap_rate") != _q6_str(Decimal(chase) / n_dec)
                    or arm_doc.get("false_alarm_rate") != _q6_str(Decimal(false_n) / n_dec)
                ):
                    return False

    ci_low_raw = paired_delta.get("ci_low_bps")
    ci_high_raw = paired_delta.get("ci_high_bps")
    ci_low_dec: Decimal | None
    if mature_n == 0 or cluster_count < MIN_INDEPENDENT_CLUSTERS:
        if ci_low_raw is not None or ci_high_raw is not None:
            return False
        ci_low_dec = None
    else:
        if not isinstance(ci_low_raw, str) or not isinstance(ci_high_raw, str):
            return False
        try:
            ci_low_dec = _parse_decimal(
                ci_low_raw, field_name="ci_low_bps", max_abs=_MAX_ABS_DELTA_BPS
            )
            ci_high_dec = _parse_decimal(
                ci_high_raw, field_name="ci_high_bps", max_abs=_MAX_ABS_DELTA_BPS
            )
        except ValueError:
            return False
        if ci_low_dec is None or ci_high_dec is None or ci_low_dec > ci_high_dec:
            return False

    if mature_n == 0:
        if (
            paired_delta.get("chase_trap_rate_delta") is not None
            or paired_delta.get("early_ignition_rate_delta") is not None
            or paired_delta.get("false_alarm_rate_delta") is not None
        ):
            return False
    else:
        with localcontext(_clean_decimal_context()):
            n_dec = Decimal(mature_n)
            exp_chase_d = _q6_str(
                Decimal(arm_b["chase_trap_count"] - arm_a["chase_trap_count"]) / n_dec
            )
            exp_early_d = _q6_str(
                Decimal(arm_b["early_ignition_count"] - arm_a["early_ignition_count"]) / n_dec
            )
            exp_false_d = _q6_str(
                Decimal(arm_b["false_alarm_count"] - arm_a["false_alarm_count"]) / n_dec
            )
        if (
            paired_delta.get("chase_trap_rate_delta") != exp_chase_d
            or paired_delta.get("early_ignition_rate_delta") != exp_early_d
            or paired_delta.get("false_alarm_rate_delta") != exp_false_d
        ):
            return False

    expected_verdict, expected_reasons = _derive_track_verdict(
        mature_n=mature_n,
        total_n=total_n,
        cluster_count=cluster_count,
        ci_low_bps=ci_low_dec,
        arm_a_chase_count=arm_a["chase_trap_count"],
        arm_b_chase_count=arm_b["chase_trap_count"],
        arm_a_expired_triggered_n=arm_a_exp,
        arm_b_expired_triggered_n=arm_b_exp,
    )
    if track_doc.get("verdict") != expected_verdict:
        return False
    return track_doc.get("verdict_reasons") == expected_reasons


def verify_manifest_sha256(
    manifest: Mapping[str, Any],
    *,
    hmac_key: bytes | None = None,
    require_hmac: bool = True,
) -> bool:
    """Verify canonical SHA-256, keyed HMAC-SHA256 (default required), safety locks & verdicts."""
    if not isinstance(manifest, Mapping):
        return False
    if not isinstance(require_hmac, bool):
        return False
    recorded = manifest.get("manifest_sha256")
    if not _is_hex64(recorded):
        return False
    if not _is_hex64(manifest.get("input_records_sha256")):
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
        or manifest.get("risk_kernel_immutable_verified") is not True
    ):
        return False
    recorded_risk = manifest.get("risk_kernel_sha256")
    if not _is_hex64(recorded_risk) or not hmac.compare_digest(
        recorded_risk, EXPECTED_RISK_KERNEL_SHA256
    ):
        return False
    safety_guards = manifest.get("safety_guards")
    if not isinstance(safety_guards, Mapping):
        return False
    sg_risk = safety_guards.get("risk_kernel_sha256")
    if (
        safety_guards.get("paper_only") is not PAPER_ONLY
        or safety_guards.get("live_execution_enabled") is not LIVE_EXECUTION_ENABLED
        or safety_guards.get("order_eligible") is not ORDER_ELIGIBLE
        or safety_guards.get("semi_auto_confirmed") is not SEMI_AUTO_CONFIRMED
        or type(safety_guards.get("mac_broker_ports")) is not int
        or safety_guards.get("mac_broker_ports") != MAC_BROKER_PORTS
        or safety_guards.get("risk_kernel_immutable_verified") is not True
        or not _is_hex64(sg_risk)
        or not hmac.compare_digest(sg_risk, EXPECTED_RISK_KERNEL_SHA256)
    ):
        return False

    try:
        as_of_dt = _parse_utc_dt(manifest.get("evaluation_as_of_utc"), field_name="as_of")
        wall_dt = _parse_utc_dt(manifest.get("observed_wall_utc"), field_name="wall")
    except CausalABValidationError:
        return False
    skew = manifest.get("max_clock_skew_sec")
    if (
        isinstance(skew, bool)
        or not isinstance(skew, int)
        or not (0 <= skew <= MAX_ALLOWED_CLOCK_SKEW_SEC)
    ):
        return False
    if wall_dt > _wall_clock_utc() + timedelta(seconds=skew):
        return False
    if as_of_dt > wall_dt + timedelta(seconds=skew):
        return False

    thresholds = manifest.get("governance_thresholds")
    if not isinstance(thresholds, Mapping):
        return False
    with localcontext(_clean_decimal_context()):
        exp_min_cov = _q6_str(Decimal(MIN_COVERAGE_PCT_INT) / _HUNDRED)
    b_resamples = thresholds.get("bootstrap_resamples")
    b_seed = thresholds.get("bootstrap_seed")
    if (
        isinstance(b_resamples, bool)
        or not isinstance(b_resamples, int)
        or not (MIN_BOOTSTRAP_RESAMPLES <= b_resamples <= MAX_BOOTSTRAP_RESAMPLES)
        or isinstance(b_seed, bool)
        or not isinstance(b_seed, int)
    ):
        return False
    if (
        thresholds.get("min_mature_n") != MIN_MATURE_N
        or thresholds.get("min_coverage_ratio") != exp_min_cov
        or thresholds.get("min_independent_clusters") != MIN_INDEPENDENT_CLUSTERS
        or thresholds.get("session_date_cluster_min_days") != SESSION_DATE_CLUSTER_MIN_DAYS
        or thresholds.get("max_bar_decision_lag_sec") != MAX_BAR_DECISION_LAG_SEC
        or thresholds.get("confidence_level") != FAMILY_CONFIDENCE_LEVEL_STR
        or thresholds.get("per_track_bonferroni_confidence_level")
        != PER_TRACK_BONFERRONI_CONFIDENCE_LEVEL_STR
    ):
        return False

    tracks = manifest.get("tracks")
    if not isinstance(tracks, Mapping) or set(tracks.keys()) != set(ALL_TRACKS):
        return False
    sum_total = 0
    sum_mature = 0
    sum_pending = 0
    sum_expired = 0
    for track_name in ALL_TRACKS:
        track_doc = tracks.get(track_name)
        if not isinstance(track_doc, Mapping) or not _verify_track_semantics(
            track_name,
            track_doc,
            expected_resamples=b_resamples,
            expected_seed=b_seed,
        ):
            return False
        sum_total += track_doc["total_n"]
        sum_mature += track_doc["mature_n"]
        sum_pending += track_doc["pending_n"]
        sum_expired += track_doc["expired_unresolved_n"]

    audit = manifest.get("ingestion_audit")
    if not isinstance(audit, Mapping) or (
        audit.get("total_records_submitted") != sum_total
        or audit.get("mature_pairs_total") != sum_mature
        or audit.get("pending_pairs_total") != sum_pending
        or audit.get("expired_unresolved_pairs_total") != sum_expired
    ):
        return False

    try:
        expected = compute_manifest_sha256(manifest)
    except (TypeError, ValueError):
        return False
    if not hmac.compare_digest(recorded, expected):
        return False

    recorded_hmac = manifest.get("manifest_hmac_sha256")
    if require_hmac or hmac_key is not None:
        if not isinstance(hmac_key, bytes) or len(hmac_key) == 0:
            return False
        if not _is_hex64(recorded_hmac):
            return False
        try:
            expected_hmac = compute_manifest_hmac_sha256(manifest, hmac_key)
        except (CausalABValidationError, TypeError, ValueError):
            return False
        return hmac.compare_digest(recorded_hmac, expected_hmac)
    return recorded_hmac is None


def verify_manifest_against_records(
    manifest: Mapping[str, Any],
    records: Sequence[PairedSignalRecord | Mapping[str, Any]],
    *,
    hmac_key: bytes | None = None,
    require_hmac: bool = True,
) -> bool:
    """Recompute manifest from raw records and verify exact cryptographic & statistical match."""
    if not verify_manifest_sha256(manifest, hmac_key=hmac_key, require_hmac=require_hmac):
        return False
    try:
        thresholds = manifest["governance_thresholds"]
        recomputed = _evaluate_with_wall_clock(
            records,
            evaluation_as_of_utc=manifest["evaluation_as_of_utc"],
            observed_wall_utc=_parse_utc_dt(
                manifest["observed_wall_utc"], field_name="observed_wall_utc"
            ),
            n_resamples=thresholds["bootstrap_resamples"],
            bootstrap_seed=thresholds["bootstrap_seed"],
            hmac_key=hmac_key,
            max_clock_skew_sec=manifest["max_clock_skew_sec"],
        )
    except (CausalABValidationError, RiskKernelImmutabilityError, KeyError, TypeError, ValueError):
        return False

    if not hmac.compare_digest(
        recomputed["input_records_sha256"], manifest["input_records_sha256"]
    ):
        return False
    if not hmac.compare_digest(recomputed["manifest_sha256"], manifest["manifest_sha256"]):
        return False
    if hmac_key is not None:
        return hmac.compare_digest(
            recomputed["manifest_hmac_sha256"], manifest["manifest_hmac_sha256"]
        )
    return True


def _summarize_arm(arm: ArmName, obs_list: Sequence[ArmObservation]) -> dict[str, Any]:
    """Summarize arm outcomes per paired opportunity (denominator = ``mature_n``)."""
    mature_n = len(obs_list)
    if mature_n == 0:
        return {
            "arm": arm,
            "mature_n": 0,
            "triggered_n": 0,
            "mean_net_bps": None,
            "mean_gross_bps": None,
            "mean_spread_bps": None,
            "mean_borrow_bps": None,
            "mean_fee_slippage_bps": None,
            "early_ignition_count": 0,
            "early_ignition_rate": None,
            "early_ignition_wilson_ci_95": {"low": None, "high": None},
            "chase_trap_count": 0,
            "chase_trap_rate": None,
            "false_alarm_count": 0,
            "false_alarm_rate": None,
            "neutral_flat_count": 0,
            "abstained_count": 0,
        }

    n_dec = Decimal(mature_n)
    triggered_n = 0
    sum_net = _ZERO
    sum_gross = _ZERO
    sum_spread = _ZERO
    sum_borrow = _ZERO
    sum_fee = _ZERO
    early_n = 0
    chase_n = 0
    false_n = 0
    neutral_n = 0
    abstained_n = 0

    with localcontext(_clean_decimal_context()):
        for obs in obs_list:
            if obs.triggered:
                triggered_n += 1
                gross = obs.gross_return_bps if obs.gross_return_bps is not None else _ZERO
                sum_gross += gross
                sum_spread += obs.spread_bps
                sum_borrow += obs.borrow_bps
                sum_fee += obs.fee_slippage_bps
                sum_net += obs.net_bps()
                if obs.outcome_label == "EARLY_IGNITION":
                    early_n += 1
                elif obs.outcome_label == "CHASE_TRAP":
                    chase_n += 1
                elif obs.outcome_label == "FALSE_ALARM":
                    false_n += 1
                elif obs.outcome_label == "NEUTRAL_FLAT":
                    neutral_n += 1
            else:
                abstained_n += 1

        mean_net = sum_net / n_dec
        mean_gross = sum_gross / n_dec
        mean_spread = sum_spread / n_dec
        mean_borrow = sum_borrow / n_dec
        mean_fee = sum_fee / n_dec
        # Per-opportunity rates (denominator = mature_n including abstentions)
        early_rate = Decimal(early_n) / n_dec
        chase_rate = Decimal(chase_n) / n_dec
        false_rate = Decimal(false_n) / n_dec

    w_lo, w_hi = wilson_ci_95(early_n, mature_n)
    return {
        "arm": arm,
        "mature_n": mature_n,
        "triggered_n": triggered_n,
        "mean_net_bps": _q4_str(mean_net),
        "mean_gross_bps": _q4_str(mean_gross),
        "mean_spread_bps": _q4_str(mean_spread),
        "mean_borrow_bps": _q4_str(mean_borrow),
        "mean_fee_slippage_bps": _q4_str(mean_fee),
        "early_ignition_count": early_n,
        "early_ignition_rate": _q6_str(early_rate),
        "early_ignition_wilson_ci_95": {"low": _q6_str(w_lo), "high": _q6_str(w_hi)},
        "chase_trap_count": chase_n,
        "chase_trap_rate": _q6_str(chase_rate),
        "false_alarm_count": false_n,
        "false_alarm_rate": _q6_str(false_rate),
        "neutral_flat_count": neutral_n,
        "abstained_count": abstained_n,
    }


def _record_window_end(rec: PairedSignalRecord) -> datetime:
    if rec.outcome_ts_utc is not None:
        return max(rec.outcome_ts_utc, rec.outcome_due_ts_utc)
    return rec.outcome_due_ts_utc


@lru_cache(maxsize=1)
def _nyse_calendar() -> Any:
    return mcal.get_calendar("NYSE")


@lru_cache(maxsize=8)
def _nyse_valid_days_span(start_year: int, end_year: int) -> tuple[date, ...]:
    valid = _nyse_calendar().valid_days(
        start_date=f"{start_year}-01-01",
        end_date=f"{end_year}-12-31",
    )
    return tuple(ts.date() for ts in valid)


def _ny_24x5_session_date(ts_utc: datetime) -> date:
    """Map UTC instant to valid NYSE 24x5 trading session date via ``pandas_market_calendars``.

    US 24x5 equities overnight sessions open at 20:00 America/New_York and belong to the next
    valid NYSE trading session (skipping weekends and exchange holidays).
    """
    cand = (ts_utc.astimezone(_NY_TZ) + timedelta(hours=4)).date()
    if 2010 <= cand.year <= 2038:
        days = _nyse_valid_days_span(2010, 2040)
    else:
        days = _nyse_valid_days_span(cand.year - 1, cand.year + 1)
    idx = bisect.bisect_left(days, cand)
    if idx >= len(days):
        raise CausalABValidationError(
            f"Timestamp outside NYSE calendar range: {ts_utc.isoformat()}"
        )
    return days[idx]


def _build_dependence_clusters(
    mature_recs: Sequence[PairedSignalRecord],
    deltas_bps: Sequence[Decimal],
) -> tuple[BootstrapMode, list[list[Decimal]]]:
    """Always cluster by NYSE 24x5 session date unioned with overlapping forward windows.

    Uses ``scipy.sparse.csgraph.connected_components`` so cluster counts are strictly monotone
    in the number of distinct non-overlapping trading sessions (no intraday fallback).
    """
    m = len(mature_recs)
    if m == 0:
        return ("none", [])

    rows: list[int] = []
    cols: list[int] = []

    # 1. Connect all observations sharing the same NYSE 24x5 trading session date
    last_idx_by_session: dict[date, int] = {}
    for idx, rec in enumerate(mature_recs):
        sess_date = _ny_24x5_session_date(rec.decision_ts_utc)
        prev_idx = last_idx_by_session.get(sess_date)
        if prev_idx is not None:
            rows.append(prev_idx)
            cols.append(idx)
        last_idx_by_session[sess_date] = idx

    # 2. Connect observations whose forward windows overlap (interval-graph spanning edges)
    max_end: datetime | None = None
    max_owner = -1
    for idx, rec in enumerate(mature_recs):
        win_end = _record_window_end(rec)
        if max_end is not None and rec.decision_ts_utc < max_end:
            rows.append(max_owner)
            cols.append(idx)
        if max_end is None or win_end > max_end:
            max_end = win_end
            max_owner = idx

    adj = csr_matrix(
        (np.ones(len(rows), dtype=np.int8), (rows, cols)),
        shape=(m, m),
    )
    _, labels = connected_components(adj, directed=False, return_labels=True)

    grouped: dict[int, list[Decimal]] = defaultdict(list)
    order: list[int] = []
    for lbl_raw, delta in zip(labels.tolist(), deltas_bps, strict=True):
        lbl = int(lbl_raw)
        if lbl not in grouped:
            order.append(lbl)
        grouped[lbl].append(delta)
    return ("session_date_cluster", [grouped[k] for k in order])


def _evaluate_track(
    track: TrackName,
    track_records: Sequence[PairedSignalRecord],
    *,
    n_resamples: int,
    bootstrap_seed: int,
) -> dict[str, Any]:
    ordered = sorted(track_records, key=lambda r: (r.decision_ts_utc, r.pair_id))
    mature_recs = [r for r in ordered if r.resolved_status == OUTCOME_MATURE]
    pending_recs = [r for r in ordered if r.resolved_status == OUTCOME_PENDING]
    expired_recs = [r for r in ordered if r.resolved_status == OUTCOME_EXPIRED_UNRESOLVED]

    # Enforce strict non-overlap per (symbol, track, side) across ALL lifecycle statuses
    last_window_end_by_key: dict[tuple[str, SignalSide], tuple[datetime, str]] = {}
    for rec in ordered:
        key = (rec.symbol, rec.side)
        prev = last_window_end_by_key.get(key)
        if prev is not None and rec.decision_ts_utc < prev[0]:
            raise CausalABValidationError(
                f"overlapping forward outcome window for {rec.symbol}/{track}/{rec.side}: "
                f"{rec.pair_id} decision_ts_utc ({rec.decision_ts_utc.isoformat()}) < "
                f"prior {prev[1]} window_end ({prev[0].isoformat()})"
            )
        last_window_end_by_key[key] = (_record_window_end(rec), rec.pair_id)

    total_n = len(ordered)
    mature_n = len(mature_recs)
    pending_n = len(pending_recs)
    expired_n = len(expired_recs)
    arm_a_exp = sum(1 for r in expired_recs if r.arm_a.triggered)
    arm_b_exp = sum(1 for r in expired_recs if r.arm_b.triggered)

    with localcontext(_clean_decimal_context()):
        coverage = (Decimal(mature_n) / Decimal(total_n)) if total_n > 0 else _ZERO
        deltas_bps = [r.arm_b.net_bps() - r.arm_a.net_bps() for r in mature_recs]

    arm_a_summary = _summarize_arm(ARM_A_PURE_UPSTREAM, [r.arm_a for r in mature_recs])
    arm_b_summary = _summarize_arm(ARM_B_LEGACY_CUSTOM, [r.arm_b for r in mature_recs])

    bootstrap_mode, clusters = _build_dependence_clusters(mature_recs, deltas_bps)
    cluster_count = len(clusters)

    ci_low_bps, ci_high_bps = clustered_paired_bootstrap_ci_95(
        clusters,
        n_resamples=n_resamples,
        seed=bootstrap_seed,
        domain=track,
        confidence_level=PER_TRACK_BONFERRONI_CONFIDENCE_LEVEL,
    )

    if mature_n > 0:
        n_dec = Decimal(mature_n)
        with localcontext(_clean_decimal_context()):
            mean_delta_bps: Decimal | None = sum(deltas_bps, _ZERO) / n_dec
            chase_rate_delta: Decimal | None = (
                Decimal(arm_b_summary["chase_trap_count"] - arm_a_summary["chase_trap_count"])
                / n_dec
            )
            early_rate_delta: Decimal | None = (
                Decimal(
                    arm_b_summary["early_ignition_count"] - arm_a_summary["early_ignition_count"]
                )
                / n_dec
            )
            false_rate_delta: Decimal | None = (
                Decimal(arm_b_summary["false_alarm_count"] - arm_a_summary["false_alarm_count"])
                / n_dec
            )
    else:
        mean_delta_bps = None
        chase_rate_delta = None
        early_rate_delta = None
        false_rate_delta = None

    verdict, reasons = _derive_track_verdict(
        mature_n=mature_n,
        total_n=total_n,
        cluster_count=cluster_count,
        ci_low_bps=ci_low_bps,
        arm_a_chase_count=arm_a_summary["chase_trap_count"],
        arm_b_chase_count=arm_b_summary["chase_trap_count"],
        arm_a_expired_triggered_n=arm_a_exp,
        arm_b_expired_triggered_n=arm_b_exp,
    )

    return {
        "track": track,
        "total_n": total_n,
        "mature_n": mature_n,
        "pending_n": pending_n,
        "expired_unresolved_n": expired_n,
        "arm_a_expired_triggered_n": arm_a_exp,
        "arm_b_expired_triggered_n": arm_b_exp,
        "cluster_count": cluster_count,
        "bootstrap_mode": bootstrap_mode,
        "coverage_ratio": _q6_str(coverage),
        "arm_a": arm_a_summary,
        "arm_b": arm_b_summary,
        "paired_delta": {
            "definition": f"{ARM_B_LEGACY_CUSTOM} - {ARM_A_PURE_UPSTREAM}",
            "confidence_level": PER_TRACK_BONFERRONI_CONFIDENCE_LEVEL_STR,
            "mean_delta_bps": _q4_str(mean_delta_bps),
            "ci_low_bps": _q4_str(ci_low_bps),
            "ci_high_bps": _q4_str(ci_high_bps),
            "chase_trap_rate_delta": _q6_str(chase_rate_delta),
            "early_ignition_rate_delta": _q6_str(early_rate_delta),
            "false_alarm_rate_delta": _q6_str(false_rate_delta),
            "n_resamples": n_resamples,
            "bootstrap_seed": bootstrap_seed,
        },
        "verdict": verdict,
        "verdict_reasons": reasons,
    }


def _extract_model_mapping(model: BaseModel) -> dict[str, Any]:
    """Extract raw field dict without serializer warnings (catches model_construct bypasses)."""
    data = dict(model.__dict__)
    extras = getattr(model, "__pydantic_extra__", None)
    if isinstance(extras, Mapping):
        data.update(extras)
    return data


def _normalize_record_input(raw: PairedSignalRecord | Mapping[str, Any]) -> Any:
    """Recursively unwrap BaseModel instances (including nested arms) for full re-validation."""
    if isinstance(raw, PairedSignalRecord):
        payload: dict[str, Any] = _extract_model_mapping(raw)
    elif isinstance(raw, Mapping):
        payload = dict(raw)
    else:
        return raw
    for arm_key in ("arm_a", "arm_b"):
        arm_val = payload.get(arm_key)
        if isinstance(arm_val, ArmObservation):
            payload[arm_key] = _extract_model_mapping(arm_val)
    return payload


def _evaluate_with_wall_clock(
    records: Sequence[PairedSignalRecord | Mapping[str, Any]],
    *,
    evaluation_as_of_utc: datetime | str,
    observed_wall_utc: datetime,
    n_resamples: int,
    bootstrap_seed: int,
    hmac_key: bytes | None,
    max_clock_skew_sec: int,
) -> dict[str, Any]:
    risk_sha = verify_risk_kernel_sha256()
    if (
        isinstance(max_clock_skew_sec, bool)
        or not isinstance(max_clock_skew_sec, int)
        or not (0 <= max_clock_skew_sec <= MAX_ALLOWED_CLOCK_SKEW_SEC)
    ):
        raise CausalABValidationError(
            f"max_clock_skew_sec must be int in [0, {MAX_ALLOWED_CLOCK_SKEW_SEC}], "
            f"got {max_clock_skew_sec!r}"
        )
    wall_utc = _parse_utc_dt(observed_wall_utc, field_name="observed_wall_utc")
    as_of_utc = _parse_utc_dt(evaluation_as_of_utc, field_name="evaluation_as_of_utc")
    if as_of_utc > wall_utc + timedelta(seconds=max_clock_skew_sec):
        raise CausalABValidationError(
            f"evaluation_as_of_utc ({as_of_utc.isoformat()}) exceeds wall clock "
            f"({wall_utc.isoformat()}) + {max_clock_skew_sec}s skew"
        )

    _validate_bootstrap_params(n_resamples, bootstrap_seed)
    if hmac_key is not None and (not isinstance(hmac_key, bytes) or len(hmac_key) == 0):
        raise CausalABValidationError("hmac_key must be non-empty bytes when provided")
    if len(records) > MAX_RECORDS_PER_RUN:
        raise CausalABValidationError(
            f"records count ({len(records)}) exceeds MAX_RECORDS_PER_RUN ({MAX_RECORDS_PER_RUN})"
        )

    validated: list[PairedSignalRecord] = []
    seen_pair_ids: set[str] = set()
    seen_event_keys: set[tuple[str, SignalSide, datetime]] = set()
    seen_bar_keys: set[tuple[str, SignalSide, datetime]] = set()

    for idx, raw in enumerate(records):
        try:
            rec = PairedSignalRecord.model_validate(_normalize_record_input(raw))
        except (ValidationError, ValueError, TypeError) as exc:
            raise CausalABValidationError(f"record[{idx}] rejected fail-closed: {exc}") from exc

        if rec.bar_close_ts_utc > as_of_utc:
            raise CausalABValidationError(
                f"record[{idx}] bar_close_ts_utc is in the future relative to evaluation_as_of_utc"
            )
        if rec.decision_ts_utc > as_of_utc:
            raise CausalABValidationError(
                f"record[{idx}] decision_ts_utc is in the future relative to evaluation_as_of_utc"
            )
        if rec.outcome_ts_utc is not None and rec.outcome_ts_utc > as_of_utc:
            raise CausalABValidationError(
                f"record[{idx}] outcome_ts_utc is in the future relative to evaluation_as_of_utc"
            )

        status = rec.resolved_status
        if status == OUTCOME_PENDING and rec.outcome_due_ts_utc <= as_of_utc:
            raise CausalABValidationError(
                f"record[{idx}] stale PENDING record rejected fail-closed: "
                f"outcome_due_ts_utc ({rec.outcome_due_ts_utc.isoformat()}) <= "
                f"evaluation_as_of_utc ({as_of_utc.isoformat()}); classify explicitly as "
                "EXPIRED_UNRESOLVED or resolve to MATURE"
            )
        if status == OUTCOME_EXPIRED_UNRESOLVED and rec.outcome_due_ts_utc > as_of_utc:
            raise CausalABValidationError(
                f"record[{idx}] premature EXPIRED_UNRESOLVED record rejected fail-closed: "
                f"outcome_due_ts_utc ({rec.outcome_due_ts_utc.isoformat()}) > "
                f"evaluation_as_of_utc ({as_of_utc.isoformat()})"
            )

        if rec.pair_id in seen_pair_ids:
            raise CausalABValidationError(
                f"record[{idx}] duplicate pair_id rejected fail-closed: {rec.pair_id}"
            )
        seen_pair_ids.add(rec.pair_id)

        event_key = (rec.symbol, rec.side, rec.decision_ts_utc)
        if event_key in seen_event_keys:
            raise CausalABValidationError(
                f"record[{idx}] synthetic duplicate event rejected fail-closed: "
                f"{rec.symbol}/{rec.side}@{rec.decision_ts_utc.isoformat()}"
            )
        seen_event_keys.add(event_key)

        bar_key = (rec.symbol, rec.side, rec.bar_close_ts_utc)
        if bar_key in seen_bar_keys:
            raise CausalABValidationError(
                f"record[{idx}] synthetic duplicate bar replay rejected fail-closed: "
                f"{rec.symbol}/{rec.side}@{rec.bar_close_ts_utc.isoformat()}"
            )
        seen_bar_keys.add(bar_key)
        validated.append(rec)

    by_track: dict[TrackName, list[PairedSignalRecord]] = {t: [] for t in ALL_TRACKS}
    for rec in validated:
        by_track[rec.track].append(rec)

    tracks_doc = {
        track: _evaluate_track(
            track,
            by_track[track],
            n_resamples=n_resamples,
            bootstrap_seed=bootstrap_seed,
        )
        for track in ALL_TRACKS
    }

    safety_guards: dict[str, Any] = {
        "paper_only": PAPER_ONLY,
        "live_execution_enabled": LIVE_EXECUTION_ENABLED,
        "order_eligible": ORDER_ELIGIBLE,
        "semi_auto_confirmed": SEMI_AUTO_CONFIRMED,
        "mac_broker_ports": MAC_BROKER_PORTS,
        "risk_kernel_sha256": risk_sha,
        "risk_kernel_immutable_verified": True,
    }

    with localcontext(_clean_decimal_context()):
        min_cov_str = _q6_str(Decimal(MIN_COVERAGE_PCT_INT) / _HUNDRED)

    manifest: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "evaluation_as_of_utc": as_of_utc.isoformat(),
        "observed_wall_utc": wall_utc.isoformat(),
        "max_clock_skew_sec": max_clock_skew_sec,
        "paper_only": PAPER_ONLY,
        "live_execution_enabled": LIVE_EXECUTION_ENABLED,
        "order_eligible": ORDER_ELIGIBLE,
        "semi_auto_confirmed": SEMI_AUTO_CONFIRMED,
        "mac_broker_ports": MAC_BROKER_PORTS,
        "risk_kernel_sha256": risk_sha,
        "risk_kernel_immutable_verified": True,
        "safety_guards": safety_guards,
        "governance_thresholds": {
            "min_mature_n": MIN_MATURE_N,
            "min_coverage_ratio": min_cov_str,
            "min_independent_clusters": MIN_INDEPENDENT_CLUSTERS,
            "session_date_cluster_min_days": SESSION_DATE_CLUSTER_MIN_DAYS,
            "max_bar_decision_lag_sec": MAX_BAR_DECISION_LAG_SEC,
            "confidence_level": FAMILY_CONFIDENCE_LEVEL_STR,
            "per_track_bonferroni_confidence_level": PER_TRACK_BONFERRONI_CONFIDENCE_LEVEL_STR,
            "bootstrap_resamples": n_resamples,
            "bootstrap_seed": bootstrap_seed,
        },
        "input_records_sha256": _canonical_input_records_sha256(validated),
        "ingestion_audit": {
            "total_records_submitted": len(validated),
            "mature_pairs_total": sum(1 for r in validated if r.resolved_status == OUTCOME_MATURE),
            "pending_pairs_total": sum(
                1 for r in validated if r.resolved_status == OUTCOME_PENDING
            ),
            "expired_unresolved_pairs_total": sum(
                1 for r in validated if r.resolved_status == OUTCOME_EXPIRED_UNRESOLVED
            ),
        },
        "tracks": tracks_doc,
    }
    manifest["manifest_sha256"] = compute_manifest_sha256(manifest)
    if hmac_key is not None:
        manifest["manifest_hmac_sha256"] = compute_manifest_hmac_sha256(manifest, hmac_key)
    return manifest


def evaluate_upstream_vs_custom_ab(
    records: Sequence[PairedSignalRecord | Mapping[str, Any]],
    *,
    evaluation_as_of_utc: datetime | str,
    n_resamples: int = DEFAULT_BOOTSTRAP_RESAMPLES,
    bootstrap_seed: int = DEFAULT_BOOTSTRAP_SEED,
    hmac_key: bytes | None = None,
    max_clock_skew_sec: int = DEFAULT_MAX_CLOCK_SKEW_SEC,
) -> dict[str, Any]:
    """Run strict-PIT paired A/B evaluation and return a sealed governance manifest."""
    return _evaluate_with_wall_clock(
        records,
        evaluation_as_of_utc=evaluation_as_of_utc,
        observed_wall_utc=_wall_clock_utc(),
        n_resamples=n_resamples,
        bootstrap_seed=bootstrap_seed,
        hmac_key=hmac_key,
        max_clock_skew_sec=max_clock_skew_sec,
    )
