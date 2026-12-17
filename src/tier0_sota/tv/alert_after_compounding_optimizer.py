"""Offline walk-forward optimizer for early-alert -> alert-after tiered lossless trailing.

Strictly read-only / paper-only research & calibration (`paper_only=True`,
`order_eligible=False`, `live_execution_enabled=False`):
- Never submits orders, never mutates broker/supervisor state, and verifies immutable
  `src/tier0_sota/risk.py` SHA-256 before emitting any calibration receipt.
- Enforces strict causal purged walk-forward splits (zero lookahead, rejects unsorted,
  overlapping, future, or sealed-holdout `2026-10-02..2026-10-15` UTC + ET timestamps/folds)
  via canonical `tier0_sota.tv.post_alert_grader.assert_temporal_wall_allowed`.
- Uses upstream `optuna.samplers.TPESampler` (deterministically seeded, bounded trials) to
  optimize tiered auto-handle lossless trailing + early->after confirmation parameters on
  exact `Decimal` net-of-fee expectancy, profit factor, drawdown, and canonical `#468`
  monotonic chase-trap-penalized objective (`compute_monotonic_optuna_objective_bps`).
- Enforces mandatory fail-closed out-of-sample (OOS) falsification & anti-overfitting gates
  (`>= 30` OOS trades, `>= 20` independent NYSE trading sessions via `pandas_market_calendars`,
  `>= 60%` mature coverage, strictly positive OOS net & monotonic objective, worst-fold
  `skfolio` `CombinatorialPurgedCV` + `ml4t` `0.0 <= cpcv_pbo < 0.50` with
  `allow_pbo_unavailable=False`, and canonical `build_compounding_tuner_payload` parity), with
  optional local file-backed MLflow logging (zero network egress).
"""

from __future__ import annotations

import functools
import hashlib
import json
import math
import numbers
import os
import re
import tempfile
from collections import defaultdict
from collections.abc import Mapping, Sequence
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any, Final, Literal, Protocol
from urllib.parse import unquote, urlsplit
from zoneinfo import ZoneInfo

import numpy as np
import optuna
import pandas_market_calendars as mcal
import polars as pl
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator
from scipy import stats as scipy_stats

from tier0_sota import risk as _risk
from tier0_sota.engine import (
    TCA_CALIBRATED_COST_BPS_1X,
    get_session_protection_profile,
)
from tier0_sota.live.alert_pregate import (
    PREWALL_MAX_UTC,
    PROSPECTIVE_PAPER_START_UTC,
    PreGateMode,
    is_sealed_holdout_timestamp,
)
from tier0_sota.live.ranking_contract import compute_tv_alert_event_id
from tier0_sota.live.workflow_manifest import validate_operational_data_root_filesystem
from tier0_sota.tv.post_alert_grader import (
    CHASE_TRAP_FLOOR_PENALTY_BPS,
    MAX_CPCV_PBO_EXCLUSIVE,
    MIN_COVERAGE_RATIO_PER_TRACK,
    MIN_MATURE_ALERTS_PER_TRACK,
    MIN_NYSE_SESSIONS_PER_TRACK,
    AlertDirection,
    CompoundingTunerPayload,
    HoldoutLeakageError,
    PostAlertGraderManifest,
    assert_temporal_wall_allowed,
    build_compounding_tuner_payload,
    compute_monotonic_optuna_objective_bps,
)
from tier0_sota.tv.publisher import SubMinuteAlertReceipt
from tier0_sota.tv.subsecond_ignition import TrackName

AlertSide = AlertDirection
SessionName = Literal["RTH", "PRE_MARKET", "AFTER_HOURS", "OVERNIGHT"]
SipSessionName = SessionName

OPTIMIZER_RECEIPT_SCHEMA: Final[Literal["tier0.tv-alert-after-compounding-calibration.v1"]] = (
    "tier0.tv-alert-after-compounding-calibration.v1"
)
EXPECTED_RISK_KERNEL_SHA256: Final[str] = (
    "ad8071dcd4196c4c529c02107114ebfdda6692bc9d7c220031f1b19ea3e4d847"
)
PAPER_ONLY: Final[Literal[True]] = True
ORDER_ELIGIBLE: Final[Literal[False]] = False
LIVE_EXECUTION_ENABLED: Final[Literal[False]] = False

BPS_MULTIPLIER: Final[Decimal] = Decimal("10000")
ZERO_DECIMAL: Final[Decimal] = Decimal("0")
TWO_DECIMAL: Final[Decimal] = Decimal("2")
_ONE: Final[Decimal] = Decimal("1")
_HUNDRED: Final[Decimal] = Decimal("100")
_NY_TZ: Final[ZoneInfo] = ZoneInfo("America/New_York")
_EPOCH_UTC: Final[datetime] = datetime(1970, 1, 1, tzinfo=UTC)
_RTH_CLOSE_HOUR: Final[int] = 16
_MIN_NOISE_FLOOR_PCT: Final[Decimal] = Decimal("0.0010")
_QUARANTINED_VERDICTS: Final[frozenset[str]] = frozenset({"BLOCK_GOVERNANCE_OR_PIT_VIOLATION"})
_ALLOWED_QUOTE_STATE: Final[str] = "TWO_SIDED_VALID"
_MIN_CPCV_OBSERVATIONS: Final[int] = 16
_DEFAULT_MIN_OOS_TRADES: Final[int] = MIN_MATURE_ALERTS_PER_TRACK
_DEFAULT_MIN_CONSENSUS_OOS_TRADES: Final[int] = MIN_MATURE_ALERTS_PER_TRACK // 2
_DEFAULT_MIN_OOS_NYSE_SESSIONS: Final[int] = MIN_NYSE_SESSIONS_PER_TRACK
_DEFAULT_MIN_OOS_COVERAGE_RATIO: Final[Decimal] = Decimal(str(MIN_COVERAGE_RATIO_PER_TRACK))
_DEFAULT_MAX_CPCV_PBO: Final[float] = MAX_CPCV_PBO_EXCLUSIVE
EXPECTED_FALSIFICATION_CHECK_KEYS: Final[frozenset[str]] = frozenset(
    {
        "min_oos_trades",
        "min_oos_nyse_sessions",
        "min_oos_coverage",
        "positive_oos_expectancy",
        "positive_oos_monotonic_objective",
        "min_oos_profit_factor",
        "max_oos_drawdown",
        "oos_degradation_within_bound",
        "beats_static_baseline",
        "min_train_trades_per_fold",
        "consensus_params_oos_passed",
        "cpcv_pbo_available",
        "cpcv_pbo_credible",
    }
)


class BarSnapshotLike(Protocol):
    """Read-only duck-typed causal OHLC bar interface decoupled from legacy grader classes."""

    @property
    def symbol(self) -> str: ...
    @property
    def bar_ts_utc(self) -> datetime: ...
    @property
    def close(self) -> Decimal: ...
    @property
    def open(self) -> Decimal | None: ...
    @property
    def high(self) -> Decimal | None: ...
    @property
    def low(self) -> Decimal | None: ...


class CausalSplitViolationError(ValueError):
    """Raised fail-closed when temporal causality, fold ordering, purge, or holdout fails."""


class FalsificationRejectionError(ValueError):
    """Raised fail-closed when OOS falsification gates reject calibrated parameters."""


class RiskKernelImmutabilityError(RuntimeError):
    """Raised fail-closed when `src/tier0_sota/risk.py` SHA-256 diverges."""


class GovernanceSafetyError(ValueError):
    """Raised fail-closed on non-paper, order-eligible, or network-egress configurations."""


def _ensure_utc_dt(value: datetime | str, *, field_name: str) -> datetime:
    if isinstance(value, datetime):
        dt = value
    elif isinstance(value, str) and value.strip():
        raw = value.strip()
        if raw.endswith(("Z", "z")):
            raw = raw[:-1] + "+00:00"
        dt = datetime.fromisoformat(raw)
    else:
        raise ValueError(f"{field_name} must be a timezone-aware datetime or ISO-8601 string")
    if dt.tzinfo is None or dt.utcoffset() is None:
        raise ValueError(f"{field_name} must be timezone-aware, got {value!r}")
    return dt.astimezone(UTC)


def _ensure_decimal(
    value: Decimal | str | int | float,
    *,
    field_name: str,
    strictly_positive: bool = False,
) -> Decimal:
    if isinstance(value, bool):
        raise ValueError(f"{field_name} must be numeric, got bool")
    dec = value if isinstance(value, Decimal) else Decimal(str(value))
    if not dec.is_finite():
        raise ValueError(f"{field_name} must be finite, got {value!r}")
    if strictly_positive and dec <= ZERO_DECIMAL:
        raise ValueError(f"{field_name} must be strictly positive, got {value!r}")
    if not strictly_positive and dec < ZERO_DECIMAL:
        raise ValueError(f"{field_name} must be non-negative, got {value!r}")
    return dec


def _quantize_dec(value: Decimal, places: int = 4) -> Decimal:
    return value.quantize(Decimal(10) ** (-places))


def _compute_et_rth_close_utc(alert_ts_utc: datetime) -> datetime:
    """Return the `16:00:00 America/New_York` RTH close UTC instant for `alert_ts_utc`'s ET day."""
    utc_dt = _ensure_utc_dt(alert_ts_utc, field_name="alert_ts_utc")
    et_dt = utc_dt.astimezone(_NY_TZ)
    rth_close_et = datetime(
        et_dt.year, et_dt.month, et_dt.day, _RTH_CLOSE_HOUR, 0, 0, tzinfo=_NY_TZ
    )
    return rth_close_et.astimezone(UTC)


def _compute_exact_decimal_return_bps(
    entry_price: Decimal,
    exit_price: Decimal,
    *,
    side: AlertSide = "LONG",
) -> Decimal:
    """Compute exact Decimal directional return in basis points."""
    entry = _ensure_decimal(entry_price, field_name="entry_price", strictly_positive=True)
    exit_px = _ensure_decimal(exit_price, field_name="exit_price", strictly_positive=True)
    raw_bps = ((exit_px - entry) / entry) * BPS_MULTIPLIER
    return -raw_bps if side == "SHORT" else raw_bps


def _compute_decimal_profit_factor(returns_bps: Sequence[Decimal | None]) -> Decimal | None:
    """Compute exact Decimal `sum(positive_bps) / abs(sum(negative_bps))` (`None` if no losses)."""
    gross_profit = ZERO_DECIMAL
    gross_loss = ZERO_DECIMAL
    for val in returns_bps:
        if val is None:
            continue
        if isinstance(val, bool) or not isinstance(val, Decimal) or not val.is_finite():
            raise ValueError(f"return_bps must be finite Decimal or None, got {val!r}")
        if val > ZERO_DECIMAL:
            gross_profit += val
        elif val < ZERO_DECIMAL:
            gross_loss += -val
    if gross_loss == ZERO_DECIMAL:
        return None
    return gross_profit / gross_loss


def _validate_strict_cpcv_pbo(raw_pbo: Any) -> float | None:
    """Validate OOS CPCV PBO strictly in `[0.0, 1.0]`, rejecting `bool`/`NaN`/`Inf`/`None`."""
    if raw_pbo is None or isinstance(raw_pbo, bool):
        return None
    if not isinstance(raw_pbo, (numbers.Real, Decimal)):
        return None
    try:
        numeric = float(raw_pbo)
    except (TypeError, ValueError, OverflowError):
        return None
    if not math.isfinite(numeric) or not (0.0 <= numeric <= 1.0):
        return None
    return numeric


@functools.lru_cache(maxsize=1)
def _get_nyse_calendar() -> Any:
    return mcal.get_calendar("NYSE")


def _count_nyse_sessions_from_trades(trades: Sequence[SimulatedTradeResult]) -> int:
    """Count distinct valid NYSE trading sessions across admitted simulated trades."""
    trade_dates: set[date] = {tr.entry_ts_utc.astimezone(_NY_TZ).date() for tr in trades}
    if not trade_dates:
        return 0
    lo = min(trade_dates)
    hi = max(trade_dates)
    cal = _get_nyse_calendar()
    valid_days = {
        ts.date() for ts in cal.valid_days(start_date=lo.isoformat(), end_date=hi.isoformat())
    }
    return len(trade_dates & valid_days)


def _canonical_json_bytes(payload: Mapping[str, Any]) -> bytes:
    return (json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)).encode(
        "utf-8"
    )


def verify_risk_kernel_sha256(risk_path: Path | None = None) -> str:
    """Verify immutable `src/tier0_sota/risk.py` SHA-256 digest before calibration."""
    target = risk_path if risk_path is not None else Path(_risk.__file__).resolve()
    if not target.is_file():
        raise RiskKernelImmutabilityError(f"Risk kernel file not found at {target}")
    digest = hashlib.sha256(target.read_bytes()).hexdigest()
    if digest != EXPECTED_RISK_KERNEL_SHA256:
        raise RiskKernelImmutabilityError(
            f"Risk kernel SHA-256 mismatch: expected {EXPECTED_RISK_KERNEL_SHA256}, got {digest}"
        )
    return digest


class AlertBarSnapshot(BaseModel):
    """Strict causal OHLC + spread bar decoupled from legacy grader classes."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    symbol: str = Field(min_length=1, max_length=16)
    bar_ts_utc: datetime
    bar_open_ts_utc: datetime | None = None
    bar_interval_sec: int | None = Field(default=None, ge=1, le=86_400)
    close: Decimal
    open: Decimal | None = None
    high: Decimal | None = None
    low: Decimal | None = None
    spread_bps: Decimal | None = None
    natr_pct: Decimal | None = None

    @field_validator("symbol")
    @classmethod
    def _norm_symbol(cls, value: str) -> str:
        cleaned = value.strip().upper()
        if not cleaned:
            raise ValueError("symbol must be non-empty")
        return cleaned

    @field_validator("bar_ts_utc", mode="before")
    @classmethod
    def _norm_ts(cls, value: Any) -> datetime:
        return _ensure_utc_dt(value, field_name="bar_ts_utc")

    @field_validator("bar_open_ts_utc", mode="before")
    @classmethod
    def _norm_open_ts(cls, value: Any) -> datetime | None:
        if value is None:
            return None
        return _ensure_utc_dt(value, field_name="bar_open_ts_utc")

    @field_validator("close", mode="before")
    @classmethod
    def _norm_close(cls, value: Any) -> Decimal:
        return _ensure_decimal(value, field_name="close", strictly_positive=True)

    @field_validator("open", "high", "low", mode="before")
    @classmethod
    def _norm_opt_px(cls, value: Any) -> Decimal | None:
        if value is None:
            return None
        return _ensure_decimal(value, field_name="bar_price", strictly_positive=True)

    @field_validator("spread_bps", "natr_pct", mode="before")
    @classmethod
    def _norm_opt_nonneg(cls, value: Any) -> Decimal | None:
        if value is None:
            return None
        return _ensure_decimal(value, field_name="bar_metric", strictly_positive=False)

    @model_validator(mode="after")
    def _validate_ohlc(self) -> AlertBarSnapshot:
        eff_open = self.open if self.open is not None else self.close
        hi_floor = max(eff_open, self.close)
        lo_ceil = min(eff_open, self.close)
        eff_high = self.high if self.high is not None else hi_floor
        eff_low = self.low if self.low is not None else lo_ceil
        if eff_high < hi_floor:
            raise ValueError(f"bar high={eff_high} must be >= max(open, close)={hi_floor}")
        if eff_low > lo_ceil:
            raise ValueError(f"bar low={eff_low} must be <= min(open, close)={lo_ceil}")
        if self.bar_open_ts_utc is not None:
            if self.bar_open_ts_utc >= self.bar_ts_utc:
                raise CausalSplitViolationError(
                    f"bar_open_ts_utc ({self.bar_open_ts_utc.isoformat()}) must precede "
                    f"bar_ts_utc ({self.bar_ts_utc.isoformat()})"
                )
            if self.bar_interval_sec is not None and (
                self.bar_ts_utc - self.bar_open_ts_utc
            ) != timedelta(seconds=self.bar_interval_sec):
                raise CausalSplitViolationError(
                    "bar_ts_utc - bar_open_ts_utc must match bar_interval_sec"
                )
        return self

    @property
    def effective_open_ts_utc(self) -> datetime | None:
        if self.bar_open_ts_utc is not None:
            return self.bar_open_ts_utc
        if self.bar_interval_sec is not None:
            return self.bar_ts_utc - timedelta(seconds=self.bar_interval_sec)
        return None

    @property
    def eff_open(self) -> Decimal:
        return self.open if self.open is not None else self.close

    @property
    def eff_high(self) -> Decimal:
        return self.high if self.high is not None else max(self.eff_open, self.close)

    @property
    def eff_low(self) -> Decimal:
        return self.low if self.low is not None else min(self.eff_open, self.close)

    @classmethod
    def from_existing_bar(
        cls,
        bar: AlertBarSnapshot | BarSnapshotLike,
        *,
        default_bar_interval_sec: int | None = None,
    ) -> AlertBarSnapshot:
        """Normalize an existing bar, preserving open/interval bounds without guessing."""
        if isinstance(bar, AlertBarSnapshot):
            if bar.effective_open_ts_utc is not None or default_bar_interval_sec is None:
                return bar
            return bar.model_copy(update={"bar_interval_sec": default_bar_interval_sec})
        spread = getattr(bar, "spread_bps", None)
        bar_open = getattr(bar, "bar_open_ts_utc", None)
        bar_interval = getattr(bar, "bar_interval_sec", None)
        if bar_open is None and bar_interval is None:
            bar_interval = default_bar_interval_sec
        return cls(
            symbol=bar.symbol,
            bar_ts_utc=bar.bar_ts_utc,
            bar_open_ts_utc=bar_open,
            bar_interval_sec=bar_interval,
            open=bar.open,
            high=bar.high,
            low=bar.low,
            close=bar.close,
            spread_bps=spread,
        )


class AlertAfterPlaybackRecord(BaseModel):
    """Historical/playback early-alert -> alert-after record (strictly non-executable)."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    case_id: str = Field(min_length=1)
    event_id: str = Field(min_length=64, max_length=64, pattern=r"^[0-9a-f]{64}$")
    symbol: str = Field(min_length=1, max_length=16)
    side: AlertSide
    early_alert_ts_utc: datetime
    alert_after_ts_utc: datetime
    entry_price: Decimal
    rule612_stop_price: Decimal | None = None
    natr_pct: Decimal = Decimal("0.0150")
    entry_spread_bps: Decimal = Decimal("5.0")
    cost_bps_per_side: Decimal = TCA_CALIBRATED_COST_BPS_1X
    session: SipSessionName = "RTH"
    max_hold_minutes: int = Field(default=60, ge=1, le=390)
    r5_verdict: str = Field(default="ADMIT_HIGH_PF_FOLLOWTHROUGH", min_length=1)
    quote_book_state: str = Field(default=_ALLOWED_QUOTE_STATE, min_length=1)
    fault_delivery_quarantined: bool = False
    h128_advisory_band: str = Field(default="UNSPECIFIED", min_length=1)
    track: TrackName | None = None
    chase_flagged: bool = False
    order_eligible: Literal[False] = False
    live_execution_enabled: Literal[False] = False
    paper_only: Literal[True] = True

    @field_validator("symbol")
    @classmethod
    def _norm_symbol(cls, value: str) -> str:
        cleaned = value.strip().upper()
        if not cleaned:
            raise ValueError("symbol must be non-empty")
        return cleaned

    @field_validator("side", mode="before")
    @classmethod
    def _norm_side(cls, value: Any) -> AlertSide:
        side_label = str(value).strip().upper()
        if side_label in {"LONG", "BUY"}:
            return "LONG"
        if side_label in {"SHORT", "SELL"}:
            return "SHORT"
        raise ValueError(f"Unsupported side {value!r}; expected LONG/SHORT or BUY/SELL")

    @field_validator("early_alert_ts_utc", "alert_after_ts_utc", mode="before")
    @classmethod
    def _norm_ts(cls, value: Any) -> datetime:
        return _ensure_utc_dt(value, field_name="alert_timestamp")

    @field_validator("entry_price", mode="before")
    @classmethod
    def _norm_entry(cls, value: Any) -> Decimal:
        return _ensure_decimal(value, field_name="entry_price", strictly_positive=True)

    @field_validator("rule612_stop_price", mode="before")
    @classmethod
    def _norm_stop(cls, value: Any) -> Decimal | None:
        if value is None:
            return None
        return _ensure_decimal(value, field_name="rule612_stop_price", strictly_positive=True)

    @field_validator("natr_pct", "entry_spread_bps", "cost_bps_per_side", mode="before")
    @classmethod
    def _norm_nonneg(cls, value: Any) -> Decimal:
        return _ensure_decimal(value, field_name="nonneg_decimal", strictly_positive=False)

    @model_validator(mode="after")
    def _validate_causality_and_safety(self) -> AlertAfterPlaybackRecord:
        if self.alert_after_ts_utc < self.early_alert_ts_utc:
            raise CausalSplitViolationError(
                f"{self.case_id}: alert_after_ts_utc ({self.alert_after_ts_utc.isoformat()}) "
                f"precedes early_alert_ts_utc ({self.early_alert_ts_utc.isoformat()})"
            )
        if self.rule612_stop_price is not None:
            valid_dir = (
                self.rule612_stop_price < self.entry_price
                if self.side == "LONG"
                else self.rule612_stop_price > self.entry_price
            )
            if not valid_dir:
                raise ValueError(
                    f"{self.case_id}: wrong-side rule612_stop_price={self.rule612_stop_price} "
                    f"for side={self.side} at entry_price={self.entry_price}"
                )
        if self.order_eligible is not False or self.live_execution_enabled is not False:
            raise GovernanceSafetyError("Offline optimizer records cannot authorize live execution")
        if self.paper_only is not True:
            raise GovernanceSafetyError("Offline optimizer records must enforce paper_only=True")
        return self

    @property
    def confirm_delay_sec(self) -> float:
        """Elapsed seconds from early alert to confirmed alert-after trigger."""
        return (self.alert_after_ts_utc - self.early_alert_ts_utc).total_seconds()

    @property
    def effective_horizon_end_utc(self) -> datetime:
        """Maximum forward observation boundary for this record."""
        horizon = self.alert_after_ts_utc + timedelta(minutes=self.max_hold_minutes)
        if self.session == "RTH":
            rth_close = _compute_et_rth_close_utc(self.alert_after_ts_utc)
            if self.alert_after_ts_utc < rth_close:
                return min(horizon, rth_close)
        return horizon


class TieredLosslessTrailingParams(BaseModel):
    """Parameter vector for early->after confirmation and 3-tier lossless auto-handle trail."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    early_to_after_confirm_window_sec: int = Field(default=60, ge=0, le=300)
    lossless_be_arm_r: Decimal = Field(default=Decimal("0.7500"))
    tier1_partial_tp_r: Decimal = Field(default=Decimal("1.1000"))
    tier1_partial_fraction: Decimal = Field(default=Decimal("0.3000"))
    tier2_trail_natr_mult: Decimal = Field(default=Decimal("0.9000"))
    tier3_arm_r: Decimal = Field(default=Decimal("2.5000"))
    tier3_trail_natr_mult: Decimal = Field(default=Decimal("0.4500"))

    @field_validator(
        "lossless_be_arm_r",
        "tier1_partial_tp_r",
        "tier1_partial_fraction",
        "tier2_trail_natr_mult",
        "tier3_arm_r",
        "tier3_trail_natr_mult",
        mode="before",
    )
    @classmethod
    def _norm_param_dec(cls, value: Any) -> Decimal:
        return _ensure_decimal(value, field_name="trailing_param", strictly_positive=True)

    @model_validator(mode="after")
    def _validate_ordering_bounds(self) -> TieredLosslessTrailingParams:
        if not (Decimal("0.20") <= self.lossless_be_arm_r <= Decimal("1.80")):
            raise ValueError(f"lossless_be_arm_r out of [0.20, 1.80]: {self.lossless_be_arm_r}")
        if not (Decimal("0.50") <= self.tier1_partial_tp_r <= Decimal("3.00")):
            raise ValueError(f"tier1_partial_tp_r out of [0.50, 3.00]: {self.tier1_partial_tp_r}")
        if self.tier1_partial_tp_r < self.lossless_be_arm_r:
            raise ValueError("tier1_partial_tp_r must be >= lossless_be_arm_r")
        if not (Decimal("0.10") <= self.tier1_partial_fraction <= Decimal("0.75")):
            raise ValueError(
                f"tier1_partial_fraction out of [0.10, 0.75]: {self.tier1_partial_fraction}"
            )
        if not (Decimal("0.15") <= self.tier2_trail_natr_mult <= Decimal("3.00")):
            raise ValueError(
                f"tier2_trail_natr_mult out of [0.15, 3.00]: {self.tier2_trail_natr_mult}"
            )
        if not (Decimal("1.50") <= self.tier3_arm_r <= Decimal("6.00")):
            raise ValueError(f"tier3_arm_r out of [1.50, 6.00]: {self.tier3_arm_r}")
        if self.tier3_arm_r <= self.tier1_partial_tp_r:
            raise ValueError("tier3_arm_r must be strictly > tier1_partial_tp_r")
        if not (Decimal("0.10") <= self.tier3_trail_natr_mult <= Decimal("2.00")):
            raise ValueError(
                f"tier3_trail_natr_mult out of [0.10, 2.00]: {self.tier3_trail_natr_mult}"
            )
        if self.tier3_trail_natr_mult > self.tier2_trail_natr_mult:
            raise ValueError("tier3_trail_natr_mult must be <= tier2_trail_natr_mult")
        return self


DEFAULT_STATIC_TRAILING_PARAMS: Final[TieredLosslessTrailingParams] = TieredLosslessTrailingParams(
    early_to_after_confirm_window_sec=120,
    lossless_be_arm_r=Decimal("0.8500"),
    tier1_partial_tp_r=Decimal("1.1000"),
    tier1_partial_fraction=Decimal("0.2000"),
    tier2_trail_natr_mult=Decimal("1.3500"),
    tier3_arm_r=Decimal("2.8000"),
    tier3_trail_natr_mult=Decimal("0.9500"),
)


class OptimizerSearchSpace(BaseModel):
    """Bounded Optuna TPE search specification."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    n_trials: int = Field(default=24, ge=4, le=200)
    seed: int = Field(default=42, ge=0)
    confirm_window_min_sec: int = Field(default=10, ge=0, le=300)
    confirm_window_max_sec: int = Field(default=180, ge=1, le=300)
    be_arm_r_bounds: tuple[float, float] = (0.35, 1.25)
    tier1_tp_delta_bounds: tuple[float, float] = (0.15, 1.30)
    tier1_fraction_bounds: tuple[float, float] = (0.15, 0.55)
    tier2_natr_mult_bounds: tuple[float, float] = (0.30, 1.80)
    tier3_arm_delta_bounds: tuple[float, float] = (0.60, 2.20)
    tier3_natr_ratio_bounds: tuple[float, float] = (0.25, 0.85)

    @model_validator(mode="after")
    def _validate_bounds(self) -> OptimizerSearchSpace:
        if self.confirm_window_min_sec > self.confirm_window_max_sec:
            raise ValueError("confirm_window_min_sec must be <= confirm_window_max_sec")
        for name in (
            "be_arm_r_bounds",
            "tier1_tp_delta_bounds",
            "tier1_fraction_bounds",
            "tier2_natr_mult_bounds",
            "tier3_arm_delta_bounds",
            "tier3_natr_ratio_bounds",
        ):
            lo, hi = getattr(self, name)
            if not (math.isfinite(lo) and math.isfinite(hi)) or lo <= 0.0 or lo >= hi:
                raise ValueError(f"{name} must satisfy 0 < lo < hi, got {(lo, hi)!r}")
        if self.be_arm_r_bounds[0] < 0.20 or self.be_arm_r_bounds[1] > 1.80:
            raise ValueError("be_arm_r_bounds must lie within [0.20, 1.80]")
        if self.tier1_fraction_bounds[0] < 0.10 or self.tier1_fraction_bounds[1] > 0.75:
            raise ValueError("tier1_fraction_bounds must lie within [0.10, 0.75]")
        if self.tier2_natr_mult_bounds[0] < 0.15 or self.tier2_natr_mult_bounds[1] > 3.00:
            raise ValueError("tier2_natr_mult_bounds must lie within [0.15, 3.00]")
        if self.tier3_natr_ratio_bounds[1] > 1.0:
            raise ValueError("tier3_natr_ratio_bounds upper bound must be <= 1.0")
        return self


class CausalWalkForwardFold(BaseModel):
    """Purged causal walk-forward train/validation fold boundaries."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    fold_index: int = Field(ge=0)
    train_start_utc: datetime
    train_end_utc: datetime
    purge_gap_sec: int = Field(default=3600, ge=0)
    embargo_sec: int = Field(default=0, ge=0)
    val_start_utc: datetime
    val_end_utc: datetime

    @field_validator(
        "train_start_utc", "train_end_utc", "val_start_utc", "val_end_utc", mode="before"
    )
    @classmethod
    def _norm_dt(cls, value: Any) -> datetime:
        return _ensure_utc_dt(value, field_name="fold_timestamp")

    @model_validator(mode="after")
    def _validate_fold_ordering(self) -> CausalWalkForwardFold:
        if self.train_start_utc >= self.train_end_utc:
            raise CausalSplitViolationError(
                f"Fold {self.fold_index}: train_start_utc >= train_end_utc"
            )
        if self.val_start_utc >= self.val_end_utc:
            raise CausalSplitViolationError(f"Fold {self.fold_index}: val_start_utc >= val_end_utc")
        purged_train_end = self.train_end_utc + timedelta(seconds=self.purge_gap_sec)
        if purged_train_end > self.val_start_utc:
            raise CausalSplitViolationError(
                f"Fold {self.fold_index}: overlapping/non-purged train_end+purge "
                f"({purged_train_end.isoformat()}) > val_start ({self.val_start_utc.isoformat()})"
            )
        return self


class OosFalsificationConfig(BaseModel):
    """Mandatory anti-overfitting & OOS falsification gate thresholds."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    min_oos_trades: int = Field(default=_DEFAULT_MIN_OOS_TRADES, ge=_DEFAULT_MIN_OOS_TRADES)
    min_consensus_oos_trades: int = Field(
        default=_DEFAULT_MIN_CONSENSUS_OOS_TRADES, ge=_DEFAULT_MIN_CONSENSUS_OOS_TRADES
    )
    min_oos_nyse_sessions: int = Field(
        default=_DEFAULT_MIN_OOS_NYSE_SESSIONS, ge=_DEFAULT_MIN_OOS_NYSE_SESSIONS
    )
    min_oos_coverage_ratio: Decimal = Field(default=_DEFAULT_MIN_OOS_COVERAGE_RATIO)
    min_train_trades_per_fold: int = Field(default=8, ge=1)
    min_oos_net_expectancy_bps: Decimal = Field(default=Decimal("0.01"))
    min_oos_profit_factor: Decimal = Field(default=Decimal("1.05"))
    max_oos_drawdown_bps: Decimal = Field(default=Decimal("450.0"))
    max_oos_degradation_ratio: Decimal = Field(default=Decimal("0.65"))
    require_beat_baseline: bool = True
    max_cpcv_pbo: float = Field(default=_DEFAULT_MAX_CPCV_PBO, gt=0.0, le=_DEFAULT_MAX_CPCV_PBO)
    allow_pbo_unavailable: Literal[False] = False

    @field_validator(
        "min_oos_trades",
        "min_consensus_oos_trades",
        "min_oos_nyse_sessions",
        "min_train_trades_per_fold",
        mode="before",
    )
    @classmethod
    def _reject_bool_ints(cls, value: Any) -> int:
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError(f"integer falsification bound cannot be bool/non-int: {value!r}")
        return value

    @field_validator("max_cpcv_pbo", mode="before")
    @classmethod
    def _validate_max_pbo(cls, value: Any) -> float:
        if isinstance(value, bool) or not isinstance(value, (numbers.Real, Decimal)):
            raise ValueError(f"max_cpcv_pbo must be a finite non-bool float, got {value!r}")
        numeric = float(value)
        if not math.isfinite(numeric) or not (0.0 < numeric <= _DEFAULT_MAX_CPCV_PBO):
            raise ValueError(
                f"max_cpcv_pbo must lie in (0.0, {_DEFAULT_MAX_CPCV_PBO}], got {value!r}"
            )
        return numeric

    @field_validator(
        "min_oos_coverage_ratio",
        "min_oos_net_expectancy_bps",
        "min_oos_profit_factor",
        "max_oos_drawdown_bps",
        "max_oos_degradation_ratio",
        mode="before",
    )
    @classmethod
    def _norm_dec(cls, value: Any) -> Decimal:
        if isinstance(value, bool):
            raise ValueError("falsification bound must be numeric")
        dec = value if isinstance(value, Decimal) else Decimal(str(value))
        if not dec.is_finite():
            raise ValueError(f"falsification bound must be finite, got {value!r}")
        return dec

    @model_validator(mode="after")
    def _check_positive_bounds(self) -> OosFalsificationConfig:
        if not (_DEFAULT_MIN_OOS_COVERAGE_RATIO <= self.min_oos_coverage_ratio <= _ONE):
            raise ValueError(
                f"min_oos_coverage_ratio must lie in [{_DEFAULT_MIN_OOS_COVERAGE_RATIO}, 1]"
            )
        if self.min_oos_net_expectancy_bps <= ZERO_DECIMAL:
            raise ValueError("min_oos_net_expectancy_bps must be strictly > 0")
        if self.min_oos_profit_factor <= ZERO_DECIMAL:
            raise ValueError("min_oos_profit_factor must be > 0")
        if self.max_oos_drawdown_bps <= ZERO_DECIMAL:
            raise ValueError("max_oos_drawdown_bps must be > 0")
        if not (ZERO_DECIMAL <= self.max_oos_degradation_ratio <= _ONE):
            raise ValueError("max_oos_degradation_ratio must lie in [0, 1]")
        return self


class SimulatedTradeResult(BaseModel):
    """Causal net-of-fee trade replay outcome for a single alert record."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    case_id: str
    symbol: str
    side: AlertSide
    entry_ts_utc: datetime
    exit_ts_utc: datetime
    entry_price: Decimal
    initial_stop_price: Decimal
    final_stop_price: Decimal
    exit_price: Decimal
    exit_reason: Literal[
        "INITIAL_STOP",
        "LOSSLESS_BE_STOP",
        "TIER2_TRAIL_STOP",
        "TIER3_TRAIL_STOP",
        "HOLD_HORIZON_CLOSE",
    ]
    max_tier_reached: int = Field(ge=0, le=3)
    tier1_partial_taken: bool
    lossless_be_armed: bool
    is_chase_trap: bool = False
    gross_return_bps: Decimal
    total_cost_bps: Decimal
    net_return_bps: Decimal
    net_r_multiple: Decimal


class CohortEvaluationMetrics(BaseModel):
    """Aggregate exact-Decimal performance metrics over a cohort of records."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    total_records: int = Field(ge=0)
    admitted_trades: int = Field(ge=0)
    coverage_ratio: Decimal = ZERO_DECIMAL
    rejected_stale_confirmations: int = Field(ge=0)
    quarantined_rejected: int = Field(default=0, ge=0)
    ungraded_no_bars: int = Field(ge=0)
    win_count: int = Field(ge=0)
    loss_count: int = Field(ge=0)
    win_rate: Decimal
    gross_expectancy_bps: Decimal
    total_cost_mean_bps: Decimal
    net_expectancy_bps: Decimal
    net_total_pnl_bps: Decimal
    chase_trap_count: int = Field(default=0, ge=0)
    chase_trap_rate: Decimal = ZERO_DECIMAL
    monotonic_optuna_objective_bps: Decimal | None = None
    net_profit_factor: Decimal | None = None
    all_winning_no_loss: bool = False
    max_drawdown_bps: Decimal
    sharpe_like_ratio: float
    lossless_be_armed_count: int = Field(ge=0)
    tier1_partial_count: int = Field(ge=0)
    tier3_reached_count: int = Field(ge=0)


class WalkForwardFoldResult(BaseModel):
    """Per-fold IS Optuna calibration and pure OOS validation result."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    fold: CausalWalkForwardFold
    purged_train_count: int = Field(ge=0)
    train_records_count: int = Field(ge=0)
    val_records_count: int = Field(ge=0)
    n_trials: int = Field(ge=4)
    best_train_objective: float
    best_params: TieredLosslessTrailingParams
    train_metrics: CohortEvaluationMetrics
    val_metrics: CohortEvaluationMetrics
    baseline_val_metrics: CohortEvaluationMetrics


class OosFalsificationReport(BaseModel):
    """Detailed OOS anti-overfitting gate outcomes."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    passed: bool
    rejection_reasons: tuple[str, ...]
    checks: dict[str, bool]
    oos_admitted_trades: int = Field(ge=0)
    oos_nyse_sessions_observed: int = Field(default=0, ge=0)
    consensus_oos_nyse_sessions_observed: int = Field(default=0, ge=0)
    oos_coverage_ratio: Decimal = ZERO_DECIMAL
    consensus_oos_coverage_ratio: Decimal = ZERO_DECIMAL
    oos_chase_trap_rate: Decimal = ZERO_DECIMAL
    oos_monotonic_objective_bps: Decimal | None = None
    consensus_oos_monotonic_objective_bps: Decimal | None = None
    mean_train_net_expectancy_bps: Decimal
    oos_net_expectancy_bps: Decimal
    baseline_oos_net_expectancy_bps: Decimal
    expectancy_improvement_vs_baseline_bps: Decimal
    oos_to_is_expectancy_ratio: Decimal | None = None
    oos_degradation_ratio: Decimal | None = None
    oos_profit_factor: Decimal | None = None
    baseline_oos_profit_factor: Decimal | None = None
    oos_max_drawdown_bps: Decimal
    baseline_oos_max_drawdown_bps: Decimal
    oos_one_sided_t_stat: float | None = None
    oos_one_sided_p_value: float | None = None
    oos_dsr: float | None = None
    fold_cpcv_pbo: float | None = None
    pbo_unavailable_allowed: bool = False
    consensus_oos_passed: bool = False


class MlflowLocalRunReceipt(BaseModel):
    """Receipt from optional local file-backed MLflow tracking (zero network egress)."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    tracking_uri: str
    experiment_id: str
    experiment_name: str
    run_id: str
    artifact_name: str
    artifact_sha256: str = Field(min_length=64, max_length=64, pattern=r"^[0-9a-f]{64}$")
    order_eligible: Literal[False] = False
    live_execution_enabled: Literal[False] = False


class WalkForwardCalibrationReceipt(BaseModel):
    """Versioned calibration receipt for early->after & tiered lossless auto-handle params."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    schema_version: Literal["tier0.tv-alert-after-compounding-calibration.v1"] = (
        OPTIMIZER_RECEIPT_SCHEMA
    )
    generated_at_utc: str
    mode: PreGateMode
    as_of_utc: str
    paper_only: Literal[True] = True
    order_eligible: Literal[False] = False
    live_execution_enabled: Literal[False] = False
    verdict: Literal["ACCEPTED", "REJECTED"]
    accepted: bool
    risk_kernel_sha256: str = Field(min_length=64, max_length=64, pattern=r"^[0-9a-f]{64}$")
    input_records_sha256: str = Field(min_length=64, max_length=64, pattern=r"^[0-9a-f]{64}$")
    input_bars_sha256: str = Field(min_length=64, max_length=64, pattern=r"^[0-9a-f]{64}$")
    sampler: Literal["optuna.samplers.TPESampler"] = "optuna.samplers.TPESampler"
    seed: int = Field(ge=0)
    n_trials_per_fold: int = Field(ge=4)
    n_folds: int = Field(ge=1)
    search_space: OptimizerSearchSpace
    falsification_config: OosFalsificationConfig
    baseline_params: TieredLosslessTrailingParams
    recommended_params: TieredLosslessTrailingParams | None = None
    oos_metrics: CohortEvaluationMetrics
    consensus_oos_metrics: CohortEvaluationMetrics
    baseline_consensus_oos_metrics: CohortEvaluationMetrics
    baseline_oos_metrics: CohortEvaluationMetrics
    fold_results: tuple[WalkForwardFoldResult, ...]
    falsification: OosFalsificationReport
    mlflow_run: MlflowLocalRunReceipt | None = None

    @model_validator(mode="after")
    def _validate_acceptance_consistency(self) -> WalkForwardCalibrationReceipt:
        if self.risk_kernel_sha256 != EXPECTED_RISK_KERNEL_SHA256:
            raise RiskKernelImmutabilityError(
                f"Risk kernel SHA-256 mismatch in receipt: {self.risk_kernel_sha256}"
            )
        if set(self.falsification.checks) != EXPECTED_FALSIFICATION_CHECK_KEYS:
            raise ValueError(
                "falsification.checks keys mismatch: "
                f"{sorted(self.falsification.checks)} != "
                f"{sorted(EXPECTED_FALSIFICATION_CHECK_KEYS)}"
            )
        if self.accepted != self.falsification.passed:
            raise ValueError("accepted must match falsification.passed")
        if self.accepted:
            eff_min_trades = max(self.falsification_config.min_oos_trades, _DEFAULT_MIN_OOS_TRADES)
            eff_min_sessions = max(
                self.falsification_config.min_oos_nyse_sessions, _DEFAULT_MIN_OOS_NYSE_SESSIONS
            )
            eff_min_cov = max(
                self.falsification_config.min_oos_coverage_ratio, _DEFAULT_MIN_OOS_COVERAGE_RATIO
            )
            raw_cfg_max_pbo = _validate_strict_cpcv_pbo(self.falsification_config.max_cpcv_pbo)
            eff_max_pbo = (
                min(raw_cfg_max_pbo, _DEFAULT_MAX_CPCV_PBO)
                if (raw_cfg_max_pbo is not None and raw_cfg_max_pbo > 0.0)
                else 0.0
            )
            pbo_val = _validate_strict_cpcv_pbo(self.falsification.fold_cpcv_pbo)
            pbo_gate_ok = (
                pbo_val is not None
                and eff_max_pbo > 0.0
                and 0.0 <= pbo_val < eff_max_pbo
                and self.falsification_config.allow_pbo_unavailable is False
                and self.falsification.pbo_unavailable_allowed is False
            )
            checks_strictly_true = set(
                self.falsification.checks
            ) == EXPECTED_FALSIFICATION_CHECK_KEYS and all(
                type(self.falsification.checks.get(k)) is bool
                and self.falsification.checks[k] is True
                for k in EXPECTED_FALSIFICATION_CHECK_KEYS
            )
            fold_indices = [fr.fold.fold_index for fr in self.fold_results]
            fold_oos_sum = sum(fr.val_metrics.admitted_trades for fr in self.fold_results)
            fold_val_records_sum = sum(fr.val_records_count for fr in self.fold_results)
            folds_capacity_ok = all(
                0
                <= fr.val_metrics.admitted_trades
                <= fr.val_metrics.total_records
                <= fr.val_records_count
                and 0
                <= fr.train_metrics.admitted_trades
                <= fr.train_metrics.total_records
                <= fr.train_records_count
                for fr in self.fold_results
            )
            folds_consistent = (
                len(self.fold_results) == self.n_folds
                and len(self.fold_results) >= 1
                and len(set(fold_indices)) == len(fold_indices)
                and folds_capacity_ok
                and fold_oos_sum >= eff_min_trades
                and fold_val_records_sum >= eff_min_trades
                and 0
                <= self.oos_metrics.admitted_trades
                <= self.oos_metrics.total_records
                <= fold_val_records_sum
                and self.oos_metrics.admitted_trades <= fold_oos_sum
                and self.falsification.oos_admitted_trades == self.oos_metrics.admitted_trades
            )
            if (
                self.verdict != "ACCEPTED"
                or self.recommended_params is None
                or self.falsification.rejection_reasons
                or not checks_strictly_true
                or not folds_consistent
                or not self.falsification.consensus_oos_passed
                or self.oos_metrics.admitted_trades < eff_min_trades
                or self.falsification.oos_admitted_trades < eff_min_trades
                or self.falsification.oos_nyse_sessions_observed < eff_min_sessions
                or self.oos_metrics.coverage_ratio < eff_min_cov
                or self.oos_metrics.net_expectancy_bps <= ZERO_DECIMAL
                or self.oos_metrics.monotonic_optuna_objective_bps is None
                or self.oos_metrics.monotonic_optuna_objective_bps <= ZERO_DECIMAL
                or not pbo_gate_ok
            ):
                raise ValueError("ACCEPTED calibration must satisfy all falsification checks")
        elif (
            self.verdict != "REJECTED"
            or self.recommended_params is not None
            or not self.falsification.rejection_reasons
        ):
            raise ValueError("REJECTED calibration must omit recommended_params and list reasons")
        if (
            self.paper_only is not True
            or self.order_eligible is not False
            or self.live_execution_enabled is not False
        ):
            raise GovernanceSafetyError("Calibration receipt must remain strictly paper-only")
        return self


def _normalize_session_name(raw: str) -> SipSessionName:
    session_label = raw.strip().upper()
    if session_label == "PRE_MARKET":
        return "PRE_MARKET"
    if session_label == "AFTER_HOURS":
        return "AFTER_HOURS"
    if session_label == "OVERNIGHT":
        return "OVERNIGHT"
    return "RTH"


def _match_subminute_receipt(
    symbol: str,
    side: AlertSide,
    alert_ts: datetime,
    receipts_by_key: Mapping[tuple[str, str], Sequence[SubMinuteAlertReceipt]],
) -> SubMinuteAlertReceipt | None:
    wire_side = "BUY" if side == "LONG" else "SELL"
    cands = receipts_by_key.get((symbol, wire_side), ())
    best: SubMinuteAlertReceipt | None = None
    best_lag = float("inf")
    for receipt in cands:
        early_ts = _ensure_utc_dt(receipt.bar_close_utc, field_name="bar_close_utc")
        emitted_ts = _ensure_utc_dt(receipt.emitted_at_utc, field_name="emitted_at_utc")
        if emitted_ts > alert_ts:
            continue
        lag = (alert_ts - early_ts).total_seconds()
        if 0.0 <= lag <= 300.0 and lag < best_lag:
            best = receipt
            best_lag = lag
    return best


def build_playback_records_from_manifest(
    manifest: Mapping[str, Any] | PostAlertGraderManifest,
    *,
    track: TrackName | None = None,
    include_pending: bool = False,
    subminute_receipts: Sequence[SubMinuteAlertReceipt | Mapping[str, Any]] = (),
    default_natr_pct: Decimal = Decimal("0.0150"),
    default_entry_spread_bps: Decimal = Decimal("5.0"),
    cost_bps_per_side: Decimal = TCA_CALIBRATED_COST_BPS_1X,
    max_hold_minutes: int = 60,
    default_session: SessionName = "RTH",
) -> tuple[AlertAfterPlaybackRecord, ...]:
    """Convert canonical `PostAlertGraderManifest` + optional `SubMinuteAlertReceipt`s cleanly.

    Preserves canonical `POST_INCENTIVE_CHASE_TRAP` attribution and track routing from
    `post_alert_grader.py`, while quarantining faulty or non-two-sided sub-minute quote
    deliveries.
    """
    validated_manifest = (
        manifest
        if isinstance(manifest, PostAlertGraderManifest)
        else PostAlertGraderManifest.model_validate(manifest)
    )
    receipts_by_key: dict[tuple[str, str], list[SubMinuteAlertReceipt]] = defaultdict(list)
    for raw in subminute_receipts:
        rec = (
            raw
            if isinstance(raw, SubMinuteAlertReceipt)
            else SubMinuteAlertReceipt.model_validate(raw)
        )
        receipts_by_key[(rec.symbol, rec.side)].append(rec)

    records: list[AlertAfterPlaybackRecord] = []
    for row in validated_manifest.records:
        if track is not None and row.track != track:
            continue
        if not include_pending and row.classification == "PENDING_OUTCOME":
            continue
        alert_ts = _ensure_utc_dt(row.alert_ts_utc, field_name="alert_ts_utc")
        matched = _match_subminute_receipt(row.symbol, row.side, alert_ts, receipts_by_key)
        if matched is not None:
            if (
                matched.fault_delivery_quarantined
                or matched.quote_book_state != _ALLOWED_QUOTE_STATE
            ):
                continue
            early_ts = _ensure_utc_dt(matched.bar_close_utc, field_name="bar_close_utc")
            session = _normalize_session_name(matched.session_bucket)
            quote_state = matched.quote_book_state
        else:
            early_ts = alert_ts
            session = default_session
            quote_state = _ALLOWED_QUOTE_STATE

        event_id = row.alert_id
        if not re.fullmatch(r"[0-9a-f]{64}", event_id):
            event_id = compute_tv_alert_event_id(
                alert_type="POST_ALERT_GRADER_PLAYBACK",
                symbol=row.symbol,
                side="BUY" if row.side == "LONG" else "SELL",
                bar_timeframe="1m",
                bar_close_utc_ms=max(0, int(alert_ts.timestamp() * 1000)),
                event_disposition="DIAGNOSTIC",
            )
        records.append(
            AlertAfterPlaybackRecord(
                case_id=row.alert_id,
                event_id=event_id,
                symbol=row.symbol,
                side=row.side,
                early_alert_ts_utc=early_ts,
                alert_after_ts_utc=alert_ts,
                entry_price=_ensure_decimal(
                    row.entry_price, field_name="entry_price", strictly_positive=True
                ),
                rule612_stop_price=_ensure_decimal(
                    row.rule612_stop_price,
                    field_name="rule612_stop_price",
                    strictly_positive=True,
                ),
                natr_pct=default_natr_pct,
                entry_spread_bps=default_entry_spread_bps,
                cost_bps_per_side=cost_bps_per_side,
                session=session,
                max_hold_minutes=max_hold_minutes,
                r5_verdict=row.classification,
                quote_book_state=quote_state,
                fault_delivery_quarantined=False,
                h128_advisory_band=row.mtf_agreement,
                track=row.track,
                chase_flagged=bool(row.chase_flagged),
            )
        )
    records.sort(key=lambda r: (r.alert_after_ts_utc, r.case_id))
    return tuple(records)


def build_playback_cohort_frame(records: Sequence[AlertAfterPlaybackRecord]) -> pl.DataFrame:
    """Project `AlertAfterPlaybackRecord` items into a typed Polars DataFrame."""
    rows = [
        {
            "case_id": rec.case_id,
            "symbol": rec.symbol,
            "side": rec.side,
            "early_alert_ts_utc": rec.early_alert_ts_utc.isoformat(),
            "alert_after_ts_utc": rec.alert_after_ts_utc.isoformat(),
            "confirm_delay_sec": rec.confirm_delay_sec,
            "entry_price": float(rec.entry_price),
            "natr_pct": float(rec.natr_pct),
            "entry_spread_bps": float(rec.entry_spread_bps),
            "cost_bps_per_side": float(rec.cost_bps_per_side),
            "session": rec.session,
            "r5_verdict": rec.r5_verdict,
            "order_eligible": False,
        }
        for rec in records
    ]
    schema = {
        "case_id": pl.String(),
        "symbol": pl.String(),
        "side": pl.String(),
        "early_alert_ts_utc": pl.String(),
        "alert_after_ts_utc": pl.String(),
        "confirm_delay_sec": pl.Float64(),
        "entry_price": pl.Float64(),
        "natr_pct": pl.Float64(),
        "entry_spread_bps": pl.Float64(),
        "cost_bps_per_side": pl.Float64(),
        "session": pl.String(),
        "r5_verdict": pl.String(),
        "order_eligible": pl.Boolean(),
    }
    return pl.DataFrame(rows, schema=schema)


def _datetime_to_utc_ns(ts: datetime) -> int:
    utc_dt = _ensure_utc_dt(ts, field_name="timestamp")
    delta = utc_dt - _EPOCH_UTC
    total_us = (delta.days * 86_400 + delta.seconds) * 1_000_000 + delta.microseconds
    return total_us * 1_000


def _check_ts_boundary(
    ts: datetime,
    *,
    label: str,
    mode: PreGateMode,
    as_of_dt: datetime | None,
) -> None:
    utc_dt = _ensure_utc_dt(ts, field_name=label)
    if is_sealed_holdout_timestamp(utc_dt):
        raise CausalSplitViolationError(
            f"SEALED_HOLDOUT_VIOLATION: {label} ({utc_dt.isoformat()}) "
            "inside 2026-10-02..2026-10-15"
        )
    if as_of_dt is not None and utc_dt > as_of_dt:
        raise CausalSplitViolationError(
            f"FUTURE_TIMESTAMP_VIOLATION: {label} ({utc_dt.isoformat()}) > as_of_utc "
            f"({as_of_dt.isoformat()})"
        )
    grader_mode: Literal["FIT_PREWALL", "LIVE_RECORD_SHADOW"] = (
        "FIT_PREWALL" if mode == "prewall_pit" else "LIVE_RECORD_SHADOW"
    )
    try:
        assert_temporal_wall_allowed(
            _datetime_to_utc_ns(utc_dt),
            mode=grader_mode,
            label=label,
        )
    except HoldoutLeakageError as exc:
        raise CausalSplitViolationError(f"SEALED_HOLDOUT_VIOLATION: {exc}") from exc
    if mode == "prewall_pit" and utc_dt > PREWALL_MAX_UTC:
        raise CausalSplitViolationError(
            f"POST_PREWALL_CUTOFF_VIOLATION: {label} ({utc_dt.isoformat()}) exceeds "
            f"prewall_pit cutoff {PREWALL_MAX_UTC.isoformat()}"
        )
    if mode == "prospective_paper" and utc_dt < PROSPECTIVE_PAPER_START_UTC:
        raise CausalSplitViolationError(
            f"PRE_PROSPECTIVE_CUTOFF_VIOLATION: {label} ({utc_dt.isoformat()}) precedes "
            f"prospective_paper start {PROSPECTIVE_PAPER_START_UTC.isoformat()}"
        )


def validate_temporal_causality(
    records: Sequence[AlertAfterPlaybackRecord],
    bars: Sequence[AlertBarSnapshot | BarSnapshotLike],
    *,
    mode: PreGateMode = "prewall_pit",
    as_of_utc: datetime | str | None = None,
    require_sorted: bool = True,
    default_bar_interval_sec: int | None = None,
) -> dict[str, list[AlertBarSnapshot]]:
    """Validate PIT/holdout/future bounds and chronological ordering for records and bars."""
    if not records:
        raise CausalSplitViolationError("records must be non-empty")
    as_of_dt = _ensure_utc_dt(as_of_utc, field_name="as_of_utc") if as_of_utc is not None else None

    seen_cases: set[str] = set()
    prev_alert_ts: datetime | None = None
    for idx, rec in enumerate(records):
        if rec.case_id in seen_cases:
            raise CausalSplitViolationError(f"Duplicate case_id: {rec.case_id}")
        seen_cases.add(rec.case_id)
        _check_ts_boundary(
            rec.early_alert_ts_utc,
            label=f"record[{idx}].early_alert_ts_utc",
            mode=mode,
            as_of_dt=as_of_dt,
        )
        _check_ts_boundary(
            rec.alert_after_ts_utc,
            label=f"record[{idx}].alert_after_ts_utc",
            mode=mode,
            as_of_dt=as_of_dt,
        )
        if require_sorted and prev_alert_ts is not None and rec.alert_after_ts_utc < prev_alert_ts:
            raise CausalSplitViolationError(
                f"UNSORTED_RECORDS: record[{idx}] alert_after_ts_utc "
                f"({rec.alert_after_ts_utc.isoformat()}) < prior ({prev_alert_ts.isoformat()})"
            )
        prev_alert_ts = rec.alert_after_ts_utc

    bars_by_sym: dict[str, list[AlertBarSnapshot]] = defaultdict(list)
    seen_bars: set[tuple[str, datetime]] = set()
    for idx, raw_bar in enumerate(bars):
        bar = AlertBarSnapshot.from_existing_bar(
            raw_bar, default_bar_interval_sec=default_bar_interval_sec
        )
        if bar.effective_open_ts_utc is None:
            raise CausalSplitViolationError(
                f"MISSING_BAR_OPEN_BOUND: bar[{idx}]({bar.symbol}) requires "
                "bar_open_ts_utc or bar_interval_sec"
            )
        _check_ts_boundary(
            bar.bar_ts_utc,
            label=f"bar[{idx}]({bar.symbol})",
            mode=mode,
            as_of_dt=as_of_dt,
        )
        key = (bar.symbol, bar.bar_ts_utc)
        if key in seen_bars:
            raise CausalSplitViolationError(
                f"DUPLICATE_BAR: {bar.symbol} at {bar.bar_ts_utc.isoformat()}"
            )
        seen_bars.add(key)
        sym_list = bars_by_sym[bar.symbol]
        if require_sorted and sym_list and bar.bar_ts_utc <= sym_list[-1].bar_ts_utc:
            raise CausalSplitViolationError(
                f"UNSORTED_BARS: {bar.symbol} bar {bar.bar_ts_utc.isoformat()} <= "
                f"prior {sym_list[-1].bar_ts_utc.isoformat()}"
            )
        sym_list.append(bar)
    if not require_sorted:
        for sym_list in bars_by_sym.values():
            sym_list.sort(key=lambda b: b.bar_ts_utc)
    return dict(bars_by_sym)


def validate_walk_forward_folds(
    folds: Sequence[CausalWalkForwardFold],
    *,
    mode: PreGateMode = "prewall_pit",
    as_of_utc: datetime | str | None = None,
) -> tuple[CausalWalkForwardFold, ...]:
    """Fail-closed validation of fold chronology, purge gaps, embargo, and future boundaries."""
    if not folds:
        raise CausalSplitViolationError("Walk-forward folds must be non-empty")
    as_of_dt = _ensure_utc_dt(as_of_utc, field_name="as_of_utc") if as_of_utc is not None else None
    prev: CausalWalkForwardFold | None = None
    for idx, fold in enumerate(folds):
        if fold.fold_index != idx:
            raise CausalSplitViolationError(
                f"UNSORTED_FOLDS: expected fold_index={idx}, got {fold.fold_index}"
            )
        for name, dt in (
            ("train_start_utc", fold.train_start_utc),
            ("train_end_utc", fold.train_end_utc),
            ("val_start_utc", fold.val_start_utc),
            ("val_end_utc", fold.val_end_utc),
        ):
            _check_ts_boundary(dt, label=f"fold[{idx}].{name}", mode=mode, as_of_dt=as_of_dt)
        if prev is not None:
            if fold.train_start_utc < prev.train_start_utc:
                raise CausalSplitViolationError(
                    f"UNSORTED_FOLDS: fold[{idx}].train_start_utc < fold[{idx - 1}].train_start_utc"
                )
            min_next_val = prev.val_end_utc + timedelta(seconds=prev.embargo_sec)
            if fold.val_start_utc < min_next_val:
                raise CausalSplitViolationError(
                    f"OVERLAPPING_FOLDS: fold[{idx}].val_start_utc "
                    f"({fold.val_start_utc.isoformat()}) < prior val_end+embargo "
                    f"({min_next_val.isoformat()})"
                )
        prev = fold
    return tuple(folds)


def validate_train_val_split(
    train_records: Sequence[AlertAfterPlaybackRecord],
    val_records: Sequence[AlertAfterPlaybackRecord],
    *,
    purge_gap_sec: int = 3600,
    mode: PreGateMode = "prewall_pit",
    as_of_utc: datetime | str | None = None,
) -> None:
    """Direct fail-closed validator rejecting lookahead, overlapping, or future splits."""
    if not train_records or not val_records:
        raise CausalSplitViolationError("train_records and val_records must be non-empty")
    if purge_gap_sec < 0:
        raise CausalSplitViolationError(f"purge_gap_sec must be >= 0, got {purge_gap_sec}")
    as_of_dt = _ensure_utc_dt(as_of_utc, field_name="as_of_utc") if as_of_utc is not None else None
    for split_name, subset in (("train", train_records), ("val", val_records)):
        for i, rec in enumerate(subset):
            _check_ts_boundary(
                rec.alert_after_ts_utc,
                label=f"{split_name}[{i}].alert_after_ts_utc",
                mode=mode,
                as_of_dt=as_of_dt,
            )
    train_ids = {r.case_id for r in train_records}
    val_ids = {r.case_id for r in val_records}
    if overlap := (train_ids & val_ids):
        raise CausalSplitViolationError(f"OVERLAPPING_CASES: {sorted(overlap)[:5]}")
    max_train_ts = max(r.alert_after_ts_utc for r in train_records)
    min_val_ts = min(r.alert_after_ts_utc for r in val_records)
    if max_train_ts >= min_val_ts:
        raise CausalSplitViolationError(
            f"LOOKAHEAD_SPLIT_VIOLATION: train max {max_train_ts.isoformat()} >= "
            f"val min {min_val_ts.isoformat()}"
        )
    max_train_horizon = max(r.effective_horizon_end_utc for r in train_records)
    if max_train_horizon + timedelta(seconds=purge_gap_sec) > min_val_ts:
        raise CausalSplitViolationError(
            "PURGE_GAP_VIOLATION: training trade outcome horizon bleeds into validation window"
        )


def build_purged_walk_forward_folds(
    records: Sequence[AlertAfterPlaybackRecord],
    *,
    n_folds: int = 3,
    purge_gap_sec: int = 3600,
    embargo_sec: int = 60,
    min_train_fraction: float = 0.40,
    expanding: bool = True,
    mode: PreGateMode = "prewall_pit",
    as_of_utc: datetime | str | None = None,
    require_sorted: bool = True,
) -> tuple[CausalWalkForwardFold, ...]:
    """Generate chronologically expanding or rolling purged walk-forward folds."""
    if n_folds < 1:
        raise ValueError(f"n_folds must be >= 1, got {n_folds}")
    if purge_gap_sec < 0 or embargo_sec < 0:
        raise ValueError("purge_gap_sec and embargo_sec must be >= 0")
    if not (0.20 <= min_train_fraction <= 0.80):
        raise ValueError(f"min_train_fraction must lie in [0.20, 0.80], got {min_train_fraction}")

    validate_temporal_causality(
        records, (), mode=mode, as_of_utc=as_of_utc, require_sorted=require_sorted
    )
    ordered = sorted(records, key=lambda r: r.alert_after_ts_utc)
    n_rec = len(ordered)
    min_needed = max(n_folds + 2, int(n_folds * 3))
    if n_rec < min_needed:
        raise CausalSplitViolationError(
            f"Insufficient records ({n_rec}) for {n_folds} causal walk-forward folds"
        )

    init_train_n = max(2, int(n_rec * min_train_fraction))
    rem = n_rec - init_train_n
    val_block = rem // n_folds
    if val_block < 1:
        raise CausalSplitViolationError(
            f"Insufficient OOS records ({rem}) for {n_folds} walk-forward folds"
        )

    folds: list[CausalWalkForwardFold] = []
    purge_delta = timedelta(seconds=purge_gap_sec)
    embargo_delta = timedelta(seconds=embargo_sec)
    cursor_val_start = init_train_n
    for k in range(n_folds):
        remaining_folds = n_folds - k
        if cursor_val_start >= n_rec:
            raise CausalSplitViolationError(
                f"Fold {k}: exhausted records while building {n_folds} disjoint folds"
            )
        val_start_idx = cursor_val_start
        remaining_records = n_rec - val_start_idx
        step = max(1, remaining_records // remaining_folds)
        val_end_idx = (n_rec - 1) if k == n_folds - 1 else (val_start_idx + step - 1)
        while (
            val_end_idx < n_rec - 1
            and ordered[val_end_idx + 1].alert_after_ts_utc
            <= ordered[val_end_idx].alert_after_ts_utc
        ):
            val_end_idx += 1

        val_start_ts = ordered[val_start_idx].alert_after_ts_utc
        ideal_val_end = ordered[val_end_idx].effective_horizon_end_utc + timedelta(seconds=1)
        if val_end_idx < n_rec - 1:
            next_alert_ts = ordered[val_end_idx + 1].alert_after_ts_utc
            max_disjoint_end = next_alert_ts - max(timedelta(seconds=1), embargo_delta)
            if ideal_val_end <= max_disjoint_end:
                val_end_ts = ideal_val_end
            elif max_disjoint_end > ordered[val_end_idx].alert_after_ts_utc:
                val_end_ts = max_disjoint_end
            else:
                val_end_ts = ordered[val_end_idx].alert_after_ts_utc + timedelta(seconds=1)
        else:
            val_end_ts = ideal_val_end

        cursor_val_start = val_end_idx + 1
        while (
            cursor_val_start < n_rec
            and ordered[cursor_val_start].alert_after_ts_utc < val_end_ts + embargo_delta
        ):
            cursor_val_start += 1

        train_cutoff_ts = val_start_ts - purge_delta
        eligible_train = [
            rec
            for rec in ordered[:val_start_idx]
            if rec.alert_after_ts_utc <= train_cutoff_ts
            and rec.effective_horizon_end_utc + purge_delta <= val_start_ts
        ]
        if not eligible_train:
            raise CausalSplitViolationError(
                f"Fold {k}: purge_gap_sec={purge_gap_sec} eliminated all training records"
            )
        train_start_idx = 0 if expanding else max(0, len(eligible_train) - init_train_n)
        train_start_ts = eligible_train[train_start_idx].alert_after_ts_utc
        train_end_ts = min(
            train_cutoff_ts,
            max(rec.effective_horizon_end_utc for rec in eligible_train[train_start_idx:]),
        )
        if train_end_ts <= train_start_ts:
            train_end_ts = train_cutoff_ts

        folds.append(
            CausalWalkForwardFold(
                fold_index=k,
                train_start_utc=train_start_ts,
                train_end_utc=train_end_ts,
                purge_gap_sec=purge_gap_sec,
                embargo_sec=embargo_sec,
                val_start_utc=val_start_ts,
                val_end_utc=val_end_ts,
            )
        )
    return validate_walk_forward_folds(folds, mode=mode, as_of_utc=as_of_utc)


def _round_trip_fee_and_spread_bps(
    *,
    entry_spread_bps: Decimal,
    partial_exit_spread_bps: Decimal | None,
    final_exit_spread_bps: Decimal | None,
    partial_weight: Decimal,
    cost_bps_per_side: Decimal,
) -> Decimal:
    """Exact Decimal round-trip spread + commission drag matching canonical TCA conventions."""
    entry_half = entry_spread_bps / TWO_DECIMAL
    final_half = (
        (final_exit_spread_bps / TWO_DECIMAL) if final_exit_spread_bps is not None else entry_half
    )
    if partial_weight > ZERO_DECIMAL:
        part_half = (
            (partial_exit_spread_bps / TWO_DECIMAL)
            if partial_exit_spread_bps is not None
            else entry_half
        )
        rem_weight = _ONE - partial_weight
        weighted_exit_half = partial_weight * part_half + rem_weight * final_half
    else:
        weighted_exit_half = final_half
    return entry_half + weighted_exit_half + (TWO_DECIMAL * cost_bps_per_side)


def simulate_record_with_tiered_params(
    record: AlertAfterPlaybackRecord,
    bars_for_symbol: Sequence[AlertBarSnapshot],
    params: TieredLosslessTrailingParams,
    *,
    observation_cutoff_utc: datetime,
    clamp_to_et_rth: bool = True,
) -> SimulatedTradeResult | None:
    """Replay one alert-after record strictly causally through tiered lossless auto-handles."""
    if record.r5_verdict in _QUARANTINED_VERDICTS or record.fault_delivery_quarantined:
        return None
    if record.quote_book_state != _ALLOWED_QUOTE_STATE:
        return None
    if record.confirm_delay_sec > float(params.early_to_after_confirm_window_sec):
        return None

    profile = get_session_protection_profile(record.session)
    eff_cap = min(_risk.MAX_STOP_LOSS_PCT, profile.initial_max_loss_pct)
    desired_stop: Decimal | None = None
    if record.rule612_stop_price is not None:
        valid_dir = (
            record.rule612_stop_price < record.entry_price
            if record.side == "LONG"
            else record.rule612_stop_price > record.entry_price
        )
        if valid_dir:
            desired_stop = record.rule612_stop_price
    initial_stop = _risk.compute_capped_stop_price(
        record.entry_price,
        record.side,
        desired_stop=desired_stop,
        max_loss_pct=eff_cap,
    )
    risk_unit = abs(record.entry_price - initial_stop)
    is_long = record.side == "LONG"
    sign = _ONE if is_long else -_ONE
    q_stop = lambda px: _risk.quantize_rule_612(px, side=record.side, is_stop=True)  # noqa: E731
    q_target = lambda px: _risk.quantize_rule_612(px, side=record.side, is_stop=False)  # noqa: E731
    better_stop = max if is_long else min
    behind = (lambda a, b: a < b) if is_long else (lambda a, b: a > b)

    expected_horizon_end = record.alert_after_ts_utc + timedelta(minutes=record.max_hold_minutes)
    if clamp_to_et_rth:
        rth_close = _compute_et_rth_close_utc(record.alert_after_ts_utc)
        if record.alert_after_ts_utc < rth_close:
            expected_horizon_end = min(expected_horizon_end, rth_close)
    window_end = min(expected_horizon_end, observation_cutoff_utc)

    causal_bars: list[AlertBarSnapshot] = []
    for bar in bars_for_symbol:
        open_ts = bar.effective_open_ts_utc
        if open_ts is None:
            raise CausalSplitViolationError(
                f"MISSING_BAR_OPEN_BOUND: {bar.symbol} at {bar.bar_ts_utc.isoformat()} requires "
                "bar_open_ts_utc or bar_interval_sec"
            )
        if bar.bar_ts_utc <= window_end and open_ts >= record.alert_after_ts_utc:
            causal_bars.append(bar)
    if not causal_bars:
        return None

    current_stop = initial_stop
    favorable_extreme = record.entry_price
    max_tier = 0
    be_armed = False
    partial_taken = False
    partial_weight = ZERO_DECIMAL
    partial_exit_px: Decimal | None = None
    partial_exit_spread_bps: Decimal | None = None
    partial_target_px = q_target(
        max(
            _risk.TICK_SUB_DOLLAR, record.entry_price + sign * params.tier1_partial_tp_r * risk_unit
        )
    )
    be_fee_frac = (
        record.cost_bps_per_side * TWO_DECIMAL + record.entry_spread_bps + _ONE
    ) / BPS_MULTIPLIER

    exit_reason: Literal[
        "INITIAL_STOP",
        "LOSSLESS_BE_STOP",
        "TIER2_TRAIL_STOP",
        "TIER3_TRAIL_STOP",
        "HOLD_HORIZON_CLOSE",
    ] = "HOLD_HORIZON_CLOSE"
    exit_price: Decimal | None = None
    exit_ts: datetime | None = None
    exit_bar: AlertBarSnapshot | None = None

    def _stop_exit_reason(
        tier: int,
    ) -> Literal["INITIAL_STOP", "LOSSLESS_BE_STOP", "TIER2_TRAIL_STOP", "TIER3_TRAIL_STOP"]:
        if tier >= 3:
            return "TIER3_TRAIL_STOP"
        if tier == 2:
            return "TIER2_TRAIL_STOP"
        if tier == 1:
            return "LOSSLESS_BE_STOP"
        return "INITIAL_STOP"

    for bar in causal_bars:
        bar_open = bar.eff_open
        bar_high = bar.eff_high
        bar_low = bar.eff_low

        # 1. Conservative adverse-first check against active stop.
        hit_stop = (bar_low <= current_stop) if is_long else (bar_high >= current_stop)
        if hit_stop:
            exit_price = min(bar_open, current_stop) if is_long else max(bar_open, current_stop)
            exit_ts = bar.bar_ts_utc
            exit_bar = bar
            exit_reason = _stop_exit_reason(max_tier)
            break

        # 2. Update favorable extreme & R-multiple.
        favorable_extreme = (
            max(favorable_extreme, bar_high) if is_long else min(favorable_extreme, bar_low)
        )
        fav_gain = (
            (favorable_extreme - record.entry_price)
            if is_long
            else (record.entry_price - favorable_extreme)
        )
        fav_r = fav_gain / risk_unit if risk_unit > ZERO_DECIMAL else ZERO_DECIMAL
        bar_natr = bar.natr_pct if bar.natr_pct is not None else record.natr_pct

        # 3. Tier-1 partial profit take-off.
        if not partial_taken and fav_r >= params.tier1_partial_tp_r:
            partial_taken = True
            partial_weight = params.tier1_partial_fraction
            partial_exit_px = partial_target_px
            partial_exit_spread_bps = bar.spread_bps

        # 4. Monotonic tiered lossless trailing ratchet.
        if fav_r >= params.lossless_be_arm_r:
            raw_be = max(
                _risk.TICK_SUB_DOLLAR,
                record.entry_price * (_ONE + be_fee_frac if is_long else _ONE - be_fee_frac),
            )
            be_stop = q_stop(raw_be)
            if behind(be_stop, favorable_extreme):
                current_stop = better_stop(current_stop, be_stop)
                be_armed = True
                max_tier = max(max_tier, 1)

        if fav_r >= params.tier1_partial_tp_r:
            t2_dist = min(
                eff_cap,
                max(_MIN_NOISE_FLOOR_PCT, params.tier2_trail_natr_mult * bar_natr),
            )
            t2_raw = max(
                _risk.TICK_SUB_DOLLAR,
                favorable_extreme * (_ONE - t2_dist if is_long else _ONE + t2_dist),
            )
            t2_stop = q_stop(t2_raw)
            lock_t2 = q_stop(
                max(
                    _risk.TICK_SUB_DOLLAR,
                    record.entry_price
                    + sign * Decimal("0.25") * params.tier1_partial_tp_r * risk_unit,
                )
            )
            t2_applied = False
            for cand in (t2_stop, lock_t2):
                if behind(cand, favorable_extreme):
                    current_stop = better_stop(current_stop, cand)
                    t2_applied = True
            if t2_applied:
                max_tier = max(max_tier, 2)

        if fav_r >= params.tier3_arm_r:
            t3_dist = min(
                eff_cap,
                max(_MIN_NOISE_FLOOR_PCT, params.tier3_trail_natr_mult * bar_natr),
            )
            t3_raw = max(
                _risk.TICK_SUB_DOLLAR,
                favorable_extreme * (_ONE - t3_dist if is_long else _ONE + t3_dist),
            )
            t3_stop = q_stop(t3_raw)
            lock_t3 = q_stop(
                max(
                    _risk.TICK_SUB_DOLLAR,
                    record.entry_price + sign * Decimal("0.55") * params.tier3_arm_r * risk_unit,
                )
            )
            t3_applied = False
            for cand in (t3_stop, lock_t3):
                if behind(cand, favorable_extreme):
                    current_stop = better_stop(current_stop, cand)
                    t3_applied = True
            if t3_applied:
                max_tier = 3

        # 5. Intra-bar closing leg check after ratchet.
        closing_hit = (bar.close <= current_stop) if is_long else (bar.close >= current_stop)
        if closing_hit:
            exit_price = current_stop
            exit_ts = bar.bar_ts_utc
            exit_bar = bar
            exit_reason = _stop_exit_reason(max_tier)
            break

    if exit_price is None or exit_ts is None or exit_bar is None:
        last_bar = causal_bars[-1]
        if observation_cutoff_utc < expected_horizon_end or (
            last_bar.bar_ts_utc < expected_horizon_end
        ):
            return None
        exit_price = last_bar.close
        exit_ts = last_bar.bar_ts_utc
        exit_bar = last_bar
        exit_reason = "HOLD_HORIZON_CLOSE"

    rem_weight = _ONE - partial_weight
    rem_gross_bps = _compute_exact_decimal_return_bps(
        record.entry_price, exit_price, side=record.side
    )
    if partial_taken and partial_exit_px is not None:
        part_gross_bps = _compute_exact_decimal_return_bps(
            record.entry_price, partial_exit_px, side=record.side
        )
        gross_bps = partial_weight * part_gross_bps + rem_weight * rem_gross_bps
    else:
        gross_bps = rem_gross_bps

    total_cost_bps = _round_trip_fee_and_spread_bps(
        entry_spread_bps=record.entry_spread_bps,
        partial_exit_spread_bps=partial_exit_spread_bps,
        final_exit_spread_bps=exit_bar.spread_bps,
        partial_weight=partial_weight,
        cost_bps_per_side=record.cost_bps_per_side,
    )
    net_bps = gross_bps - total_cost_bps
    risk_bps = (risk_unit / record.entry_price) * BPS_MULTIPLIER
    net_r = net_bps / risk_bps if risk_bps > ZERO_DECIMAL else ZERO_DECIMAL
    is_chase_trap = (
        record.chase_flagged and (exit_reason == "INITIAL_STOP" or net_bps < ZERO_DECIMAL)
    ) or (exit_reason == "INITIAL_STOP" and max_tier == 0 and net_bps < ZERO_DECIMAL)

    return SimulatedTradeResult(
        case_id=record.case_id,
        symbol=record.symbol,
        side=record.side,
        entry_ts_utc=record.alert_after_ts_utc,
        exit_ts_utc=exit_ts,
        entry_price=record.entry_price,
        initial_stop_price=initial_stop,
        final_stop_price=current_stop,
        exit_price=exit_price,
        exit_reason=exit_reason,
        max_tier_reached=max_tier,
        tier1_partial_taken=partial_taken,
        lossless_be_armed=be_armed,
        is_chase_trap=is_chase_trap,
        gross_return_bps=_quantize_dec(gross_bps),
        total_cost_bps=_quantize_dec(total_cost_bps),
        net_return_bps=_quantize_dec(net_bps),
        net_r_multiple=_quantize_dec(net_r),
    )


def summarize_trade_results(
    results: Sequence[SimulatedTradeResult],
    *,
    total_records: int,
    rejected_stale: int,
    ungraded_no_bars: int,
    quarantined_rejected: int = 0,
) -> CohortEvaluationMetrics:
    """Aggregate simulated trade outcomes into exact Decimal cohort metrics."""
    n = len(results)
    if n == 0:
        return CohortEvaluationMetrics(
            total_records=total_records,
            admitted_trades=0,
            coverage_ratio=ZERO_DECIMAL,
            rejected_stale_confirmations=rejected_stale,
            quarantined_rejected=quarantined_rejected,
            ungraded_no_bars=ungraded_no_bars,
            win_count=0,
            loss_count=0,
            win_rate=ZERO_DECIMAL,
            gross_expectancy_bps=ZERO_DECIMAL,
            total_cost_mean_bps=ZERO_DECIMAL,
            net_expectancy_bps=ZERO_DECIMAL,
            net_total_pnl_bps=ZERO_DECIMAL,
            chase_trap_count=0,
            chase_trap_rate=ZERO_DECIMAL,
            monotonic_optuna_objective_bps=None,
            net_profit_factor=None,
            all_winning_no_loss=False,
            max_drawdown_bps=ZERO_DECIMAL,
            sharpe_like_ratio=0.0,
            lossless_be_armed_count=0,
            tier1_partial_count=0,
            tier3_reached_count=0,
        )

    ordered = sorted(results, key=lambda r: (r.exit_ts_utc, r.case_id))
    net_list = [r.net_return_bps for r in ordered]
    gross_sum = sum((r.gross_return_bps for r in ordered), ZERO_DECIMAL)
    cost_sum = sum((r.total_cost_bps for r in ordered), ZERO_DECIMAL)
    net_sum = sum(net_list, ZERO_DECIMAL)
    wins = sum(1 for v in net_list if v > ZERO_DECIMAL)
    losses = sum(1 for v in net_list if v < ZERO_DECIMAL)
    chase_traps = sum(1 for r in ordered if r.is_chase_trap)

    cum_pnl = ZERO_DECIMAL
    peak_pnl = ZERO_DECIMAL
    max_dd = ZERO_DECIMAL
    for v in net_list:
        cum_pnl += v
        if cum_pnl > peak_pnl:
            peak_pnl = cum_pnl
        dd = peak_pnl - cum_pnl
        if dd > max_dd:
            max_dd = dd

    pf = _compute_decimal_profit_factor(net_list)
    net_arr = np.asarray([float(v) for v in net_list], dtype=float)
    sharpe = 0.0
    if n >= 2:
        sd = float(np.std(net_arr, ddof=1))
        if sd > 1e-9:
            sharpe = round(float(np.mean(net_arr)) / sd, 6)

    n_dec = Decimal(n)
    cov_ratio = _quantize_dec(n_dec / Decimal(total_records)) if total_records > 0 else ZERO_DECIMAL
    net_exp_dec = _quantize_dec(net_sum / n_dec)
    trap_rate_dec = _quantize_dec(Decimal(chase_traps) / n_dec)
    monotonic_obj_float = compute_monotonic_optuna_objective_bps(
        float(net_exp_dec),
        float(trap_rate_dec),
        floor_penalty_bps=CHASE_TRAP_FLOOR_PENALTY_BPS,
    )
    return CohortEvaluationMetrics(
        total_records=total_records,
        admitted_trades=n,
        coverage_ratio=cov_ratio,
        rejected_stale_confirmations=rejected_stale,
        quarantined_rejected=quarantined_rejected,
        ungraded_no_bars=ungraded_no_bars,
        win_count=wins,
        loss_count=losses,
        win_rate=_quantize_dec(Decimal(wins) / n_dec),
        gross_expectancy_bps=_quantize_dec(gross_sum / n_dec),
        total_cost_mean_bps=_quantize_dec(cost_sum / n_dec),
        net_expectancy_bps=net_exp_dec,
        net_total_pnl_bps=_quantize_dec(net_sum),
        chase_trap_count=chase_traps,
        chase_trap_rate=trap_rate_dec,
        monotonic_optuna_objective_bps=_quantize_dec(Decimal(str(monotonic_obj_float))),
        net_profit_factor=_quantize_dec(pf) if pf is not None else None,
        all_winning_no_loss=(pf is None and net_sum > ZERO_DECIMAL),
        max_drawdown_bps=_quantize_dec(max_dd),
        sharpe_like_ratio=sharpe,
        lossless_be_armed_count=sum(1 for r in ordered if r.lossless_be_armed),
        tier1_partial_count=sum(1 for r in ordered if r.tier1_partial_taken),
        tier3_reached_count=sum(1 for r in ordered if r.max_tier_reached >= 3),
    )


def evaluate_params_on_records(
    records: Sequence[AlertAfterPlaybackRecord],
    bars_by_symbol: Mapping[str, Sequence[AlertBarSnapshot]],
    params: TieredLosslessTrailingParams,
    *,
    observation_cutoff_utc: datetime,
    clamp_to_et_rth: bool = True,
) -> tuple[CohortEvaluationMetrics, tuple[SimulatedTradeResult, ...]]:
    """Simulate and summarize a cohort under fixed `params` with zero future bar leakage."""
    results: list[SimulatedTradeResult] = []
    rejected_stale = 0
    quarantined_rejected = 0
    ungraded_no_bars = 0
    for rec in records:
        if (
            rec.r5_verdict in _QUARANTINED_VERDICTS
            or rec.fault_delivery_quarantined
            or rec.quote_book_state != _ALLOWED_QUOTE_STATE
        ):
            quarantined_rejected += 1
            continue
        if rec.confirm_delay_sec > float(params.early_to_after_confirm_window_sec):
            rejected_stale += 1
            continue
        sym_bars = bars_by_symbol.get(rec.symbol, ())
        res = simulate_record_with_tiered_params(
            rec,
            sym_bars,
            params,
            observation_cutoff_utc=observation_cutoff_utc,
            clamp_to_et_rth=clamp_to_et_rth,
        )
        if res is None:
            ungraded_no_bars += 1
        else:
            results.append(res)
    summary = summarize_trade_results(
        results,
        total_records=len(records),
        rejected_stale=rejected_stale,
        quarantined_rejected=quarantined_rejected,
        ungraded_no_bars=ungraded_no_bars,
    )
    return summary, tuple(results)


def _score_cohort_objective(
    metrics: CohortEvaluationMetrics,
    *,
    min_trades: int,
    min_coverage_ratio: Decimal = _DEFAULT_MIN_OOS_COVERAGE_RATIO,
) -> float:
    if metrics.admitted_trades < min_trades or metrics.coverage_ratio < min_coverage_ratio:
        return -10_000.0 + float(metrics.admitted_trades) + 100.0 * float(metrics.coverage_ratio)
    monotonic_exp = compute_monotonic_optuna_objective_bps(
        float(metrics.net_expectancy_bps),
        float(metrics.chase_trap_rate),
        floor_penalty_bps=CHASE_TRAP_FLOOR_PENALTY_BPS,
    )
    if metrics.net_profit_factor is not None:
        pf_val = min(5.0, max(0.0, float(metrics.net_profit_factor)))
    else:
        pf_val = 5.0 if float(metrics.net_expectancy_bps) > 0.0 else 0.0
    dd_bps = float(metrics.max_drawdown_bps)
    return monotonic_exp + 18.0 * (pf_val - 1.0) - 0.30 * dd_bps


def _params_from_raw_map(
    raw: Mapping[str, Any],
    space: OptimizerSearchSpace,
) -> TieredLosslessTrailingParams:
    confirm_sec = int(raw["early_to_after_confirm_window_sec"])
    be_arm = round(float(raw["lossless_be_arm_r"]), 4)
    tp_delta = round(float(raw["tier1_tp_delta"]), 4)
    t1_frac = round(float(raw["tier1_partial_fraction"]), 4)
    t2_mult = min(3.0, max(0.15, round(float(raw["tier2_trail_natr_mult"]), 4)))
    t3_delta = round(float(raw["tier3_arm_delta"]), 4)
    t3_ratio = round(float(raw["tier3_natr_ratio"]), 4)

    if not (space.confirm_window_min_sec <= confirm_sec <= space.confirm_window_max_sec):
        raise ValueError(f"confirm_window out of search bounds: {confirm_sec}")

    t1_tp = min(3.0, max(0.50, be_arm, round(be_arm + tp_delta, 4)))
    t3_arm = min(6.0, max(1.50, round(t1_tp + max(0.15, t3_delta), 4)))
    t3_mult = max(0.10, min(2.00, t2_mult, round(t2_mult * t3_ratio, 4)))

    return TieredLosslessTrailingParams(
        early_to_after_confirm_window_sec=confirm_sec,
        lossless_be_arm_r=_quantize_dec(Decimal(str(be_arm))),
        tier1_partial_tp_r=_quantize_dec(Decimal(str(t1_tp))),
        tier1_partial_fraction=_quantize_dec(Decimal(str(t1_frac))),
        tier2_trail_natr_mult=_quantize_dec(Decimal(str(t2_mult))),
        tier3_arm_r=_quantize_dec(Decimal(str(t3_arm))),
        tier3_trail_natr_mult=_quantize_dec(Decimal(str(t3_mult))),
    )


def _suggest_params_from_trial(
    trial: optuna.Trial, space: OptimizerSearchSpace
) -> TieredLosslessTrailingParams:
    raw = {
        "early_to_after_confirm_window_sec": trial.suggest_int(
            "early_to_after_confirm_window_sec",
            space.confirm_window_min_sec,
            space.confirm_window_max_sec,
        ),
        "lossless_be_arm_r": trial.suggest_float("lossless_be_arm_r", *space.be_arm_r_bounds),
        "tier1_tp_delta": trial.suggest_float("tier1_tp_delta", *space.tier1_tp_delta_bounds),
        "tier1_partial_fraction": trial.suggest_float(
            "tier1_partial_fraction", *space.tier1_fraction_bounds
        ),
        "tier2_trail_natr_mult": trial.suggest_float(
            "tier2_trail_natr_mult", *space.tier2_natr_mult_bounds
        ),
        "tier3_arm_delta": trial.suggest_float("tier3_arm_delta", *space.tier3_arm_delta_bounds),
        "tier3_natr_ratio": trial.suggest_float("tier3_natr_ratio", *space.tier3_natr_ratio_bounds),
    }
    return _params_from_raw_map(raw, space)


def _aggregate_consensus_params(
    fold_params: Sequence[TieredLosslessTrailingParams],
) -> TieredLosslessTrailingParams:
    """Compute invariant-preserving median consensus parameters across walk-forward folds."""
    if len(fold_params) == 1:
        return fold_params[0]
    confirm_sec = int(
        round(float(np.median([p.early_to_after_confirm_window_sec for p in fold_params])))
    )
    be_arm = Decimal(
        str(round(float(np.median([float(p.lossless_be_arm_r) for p in fold_params])), 4))
    )
    t1_delta = Decimal(
        str(
            round(
                float(
                    np.median(
                        [float(p.tier1_partial_tp_r - p.lossless_be_arm_r) for p in fold_params]
                    )
                ),
                4,
            )
        )
    )
    t1_frac = Decimal(
        str(round(float(np.median([float(p.tier1_partial_fraction) for p in fold_params])), 4))
    )
    t2_mult = Decimal(
        str(round(float(np.median([float(p.tier2_trail_natr_mult) for p in fold_params])), 4))
    )
    t3_delta = Decimal(
        str(
            round(
                float(
                    np.median([float(p.tier3_arm_r - p.tier1_partial_tp_r) for p in fold_params])
                ),
                4,
            )
        )
    )
    t3_ratio = Decimal(
        str(
            round(
                float(
                    np.median(
                        [
                            float(p.tier3_trail_natr_mult / p.tier2_trail_natr_mult)
                            for p in fold_params
                        ]
                    )
                ),
                4,
            )
        )
    )
    t1_tp = min(Decimal("3.0000"), max(Decimal("0.5000"), be_arm, _quantize_dec(be_arm + t1_delta)))
    t3_arm = min(
        Decimal("6.0000"),
        max(Decimal("1.5000"), _quantize_dec(t1_tp + max(Decimal("0.1500"), t3_delta))),
    )
    t3_mult = max(
        Decimal("0.1000"), min(Decimal("2.0000"), t2_mult, _quantize_dec(t2_mult * t3_ratio))
    )
    return TieredLosslessTrailingParams(
        early_to_after_confirm_window_sec=confirm_sec,
        lossless_be_arm_r=_quantize_dec(be_arm),
        tier1_partial_tp_r=t1_tp,
        tier1_partial_fraction=_quantize_dec(t1_frac),
        tier2_trail_natr_mult=_quantize_dec(t2_mult),
        tier3_arm_r=t3_arm,
        tier3_trail_natr_mult=t3_mult,
    )


def _compute_oos_diagnostics(
    oos_trades: Sequence[SimulatedTradeResult],
    *,
    n_trials_total: int,
) -> tuple[float | None, float | None, float | None]:
    if len(oos_trades) < 3:
        return None, None, None
    arr = np.asarray([float(t.net_return_bps) for t in oos_trades], dtype=float)
    sd = float(np.std(arr, ddof=1))
    if not math.isfinite(sd) or sd <= 1e-12:
        return None, None, None
    t_res = scipy_stats.ttest_1samp(arr, popmean=0.0, alternative="greater")
    t_stat = float(t_res.statistic)
    p_val = float(t_res.pvalue)
    dsr_prob: float | None = None
    if len(arr) >= _MIN_CPCV_OBSERVATIONS:
        from ml4t.diagnostic.evaluation import stats as mstats

        sr = float(np.mean(arr)) / sd
        dsr_res = mstats.deflated_sharpe_ratio_from_statistics(
            sr,
            len(arr),
            max(1, n_trials_total),
            0.25,
            skewness=float(scipy_stats.skew(arr)),
            excess_kurtosis=float(scipy_stats.kurtosis(arr)),
            frequency="daily",
        )
        prob = float(dsr_res.probability)
        if math.isfinite(prob):
            dsr_prob = round(prob, 6)
    return (
        round(t_stat, 6) if math.isfinite(t_stat) else None,
        round(p_val, 6) if math.isfinite(p_val) else None,
        dsr_prob,
    )


def _compute_cpcv_pbo_for_trials(trial_return_vectors: Sequence[np.ndarray]) -> float | None:
    """Compute skfolio CombinatorialPurgedCV PBO across distinct Optuna candidate trials."""
    eligible = [
        arr
        for vec in trial_return_vectors
        if (arr := np.asarray(vec, dtype=float)).size >= _MIN_CPCV_OBSERVATIONS
        and bool(np.all(np.isfinite(arr)))
        and float(np.std(arr)) > 1e-9
    ]
    if len(eligible) < 4:
        return None
    m_len = min(arr.size for arr in eligible)
    mat = np.column_stack([arr[:m_len] for arr in eligible])
    from ml4t.diagnostic.evaluation import stats as mstats
    from skfolio.model_selection import CombinatorialPurgedCV

    cv = CombinatorialPurgedCV(n_folds=8, n_test_folds=3)
    is_means: list[np.ndarray] = []
    oos_means: list[np.ndarray] = []
    for tr_idx, te_idx in cv.split(mat):
        tr = np.concatenate(tr_idx) if isinstance(tr_idx, (list, tuple)) else tr_idx
        te = np.concatenate(te_idx) if isinstance(te_idx, (list, tuple)) else te_idx
        is_means.append(np.mean(mat[tr], axis=0))
        oos_means.append(np.mean(mat[te], axis=0))
    raw_pbo = mstats.compute_pbo(np.vstack(is_means), np.vstack(oos_means)).pbo
    valid_pbo = _validate_strict_cpcv_pbo(raw_pbo)
    return round(valid_pbo, 4) if valid_pbo is not None else None


def _check_cohort_against_oos_bounds(
    *,
    cohort: CohortEvaluationMetrics,
    baseline: CohortEvaluationMetrics,
    mean_train_exp: Decimal,
    config: OosFalsificationConfig,
    min_trades_override: int | None = None,
) -> dict[str, bool]:
    oos_exp = cohort.net_expectancy_bps
    base_exp = baseline.net_expectancy_bps
    degrad_ok = False
    if mean_train_exp > ZERO_DECIMAL:
        degradation = _ONE - (oos_exp / mean_train_exp)
        degrad_ok = degradation <= config.max_oos_degradation_ratio
    pf_ok = (
        cohort.net_profit_factor >= config.min_oos_profit_factor
        if cohort.net_profit_factor is not None
        else cohort.all_winning_no_loss
    )
    beats_base = oos_exp > base_exp or (
        oos_exp == base_exp and cohort.max_drawdown_bps < baseline.max_drawdown_bps
    )
    eff_min_trades = (
        max(config.min_oos_trades, _DEFAULT_MIN_OOS_TRADES)
        if min_trades_override is None
        else max(min_trades_override, _DEFAULT_MIN_CONSENSUS_OOS_TRADES)
    )
    eff_min_cov = max(config.min_oos_coverage_ratio, _DEFAULT_MIN_OOS_COVERAGE_RATIO)
    mono_ok = (
        cohort.monotonic_optuna_objective_bps is not None
        and cohort.monotonic_optuna_objective_bps > ZERO_DECIMAL
    )
    return {
        "min_oos_trades": cohort.admitted_trades >= eff_min_trades,
        "min_oos_coverage": cohort.coverage_ratio >= eff_min_cov,
        "positive_oos_expectancy": oos_exp >= config.min_oos_net_expectancy_bps
        and oos_exp > ZERO_DECIMAL,
        "positive_oos_monotonic_objective": mono_ok,
        "min_oos_profit_factor": pf_ok,
        "max_oos_drawdown": cohort.max_drawdown_bps <= config.max_oos_drawdown_bps,
        "oos_degradation_within_bound": degrad_ok,
        "beats_static_baseline": True if not config.require_beat_baseline else beats_base,
    }


def _evaluate_oos_falsification(
    *,
    fold_results: Sequence[WalkForwardFoldResult],
    oos_metrics: CohortEvaluationMetrics,
    consensus_oos_metrics: CohortEvaluationMetrics,
    baseline_consensus_oos_metrics: CohortEvaluationMetrics,
    baseline_oos_metrics: CohortEvaluationMetrics,
    oos_trades: Sequence[SimulatedTradeResult],
    consensus_oos_trades: Sequence[SimulatedTradeResult],
    config: OosFalsificationConfig,
    n_trials_per_fold: int,
    fold_cpcv_pbo: Any = None,
    consensus_unseen_folds: int = 1,
) -> OosFalsificationReport:
    train_exps = [
        fr.train_metrics.net_expectancy_bps
        for fr in fold_results
        if fr.train_metrics.admitted_trades > 0
    ]
    mean_train_exp = (
        sum(train_exps, ZERO_DECIMAL) / Decimal(len(train_exps)) if train_exps else ZERO_DECIMAL
    )
    oos_exp = oos_metrics.net_expectancy_bps
    base_exp = baseline_oos_metrics.net_expectancy_bps
    exp_improvement = _quantize_dec(oos_exp - base_exp)

    oos_to_is_ratio: Decimal | None = None
    degradation_ratio: Decimal | None = None
    if mean_train_exp > ZERO_DECIMAL:
        oos_to_is_ratio = _quantize_dec(oos_exp / mean_train_exp)
        degradation_ratio = _quantize_dec(_ONE - oos_to_is_ratio)

    oos_nyse_sessions = _count_nyse_sessions_from_trades(oos_trades)
    cons_nyse_sessions = _count_nyse_sessions_from_trades(consensus_oos_trades)

    wf_checks = _check_cohort_against_oos_bounds(
        cohort=oos_metrics,
        baseline=baseline_oos_metrics,
        mean_train_exp=mean_train_exp,
        config=config,
    )
    n_folds_total = max(1, len(fold_results))
    eff_min_oos_trades = max(config.min_oos_trades, _DEFAULT_MIN_OOS_TRADES)
    eff_min_cons_trades = max(config.min_consensus_oos_trades, _DEFAULT_MIN_CONSENSUS_OOS_TRADES)
    if consensus_unseen_folds < 1:
        consensus_oos_passed = False
    else:
        proportional_cons_min = math.ceil(
            eff_min_oos_trades * consensus_unseen_folds / n_folds_total
        )
        cons_floor = min(eff_min_oos_trades, eff_min_cons_trades)
        cons_min_trades = (
            eff_min_oos_trades
            if consensus_unseen_folds >= n_folds_total
            else min(eff_min_oos_trades, max(cons_floor, proportional_cons_min))
        )
        consensus_checks = _check_cohort_against_oos_bounds(
            cohort=consensus_oos_metrics,
            baseline=baseline_consensus_oos_metrics,
            mean_train_exp=mean_train_exp,
            config=config,
            min_trades_override=cons_min_trades,
        )
        consensus_oos_passed = consensus_oos_metrics.admitted_trades > 0 and all(
            consensus_checks.values()
        )
    train_trades_ok = all(
        fr.train_metrics.admitted_trades >= config.min_train_trades_per_fold for fr in fold_results
    )
    valid_pbo = _validate_strict_cpcv_pbo(fold_cpcv_pbo)
    raw_cfg_max_pbo = _validate_strict_cpcv_pbo(config.max_cpcv_pbo)
    effective_max_pbo = (
        min(raw_cfg_max_pbo, _DEFAULT_MAX_CPCV_PBO)
        if (raw_cfg_max_pbo is not None and raw_cfg_max_pbo > 0.0)
        else _DEFAULT_MAX_CPCV_PBO
    )
    if valid_pbo is None:
        # Fail closed unconditionally whenever OOS CPCV PBO is missing or invalid.
        pbo_available_ok = False
        pbo_credible_ok = False
    else:
        pbo_available_ok = True
        pbo_credible_ok = 0.0 <= valid_pbo < effective_max_pbo

    checks = {
        **wf_checks,
        "min_oos_nyse_sessions": oos_nyse_sessions
        >= max(config.min_oos_nyse_sessions, _DEFAULT_MIN_OOS_NYSE_SESSIONS),
        "min_train_trades_per_fold": train_trades_ok,
        "consensus_params_oos_passed": consensus_oos_passed,
        "cpcv_pbo_available": pbo_available_ok,
        "cpcv_pbo_credible": pbo_credible_ok,
    }
    reason_map = {
        "min_oos_trades": "INSUFFICIENT_OOS_TRADES",
        "min_oos_nyse_sessions": "INSUFFICIENT_OOS_NYSE_SESSIONS",
        "min_oos_coverage": "LOW_OOS_MATURE_COVERAGE",
        "positive_oos_expectancy": "NON_POSITIVE_OOS_EXPECTANCY",
        "positive_oos_monotonic_objective": "NON_POSITIVE_OOS_MONOTONIC_OBJECTIVE",
        "min_oos_profit_factor": "OOS_PROFIT_FACTOR_BELOW_MIN",
        "max_oos_drawdown": "OOS_DRAWDOWN_BREACH",
        "oos_degradation_within_bound": "OOS_DEGRADATION_BOUND_BREACHED",
        "beats_static_baseline": "FAILED_TO_BEAT_STATIC_BASELINE",
        "min_train_trades_per_fold": "INSUFFICIENT_TRAIN_TRADES_IN_FOLD",
        "consensus_params_oos_passed": "CONSENSUS_PARAMS_FAILED_OOS_GATES",
        "cpcv_pbo_available": "CPCV_PBO_UNAVAILABLE",
        "cpcv_pbo_credible": "CPCV_PBO_OVERFIT_RISK",
    }
    reasons = tuple(reason_map[k] for k, ok in checks.items() if not ok)
    t_stat, p_val, dsr = _compute_oos_diagnostics(
        oos_trades, n_trials_total=len(fold_results) * n_trials_per_fold
    )
    return OosFalsificationReport(
        passed=all(checks.values()),
        rejection_reasons=reasons,
        checks=checks,
        oos_admitted_trades=oos_metrics.admitted_trades,
        oos_nyse_sessions_observed=oos_nyse_sessions,
        consensus_oos_nyse_sessions_observed=cons_nyse_sessions,
        oos_coverage_ratio=oos_metrics.coverage_ratio,
        consensus_oos_coverage_ratio=consensus_oos_metrics.coverage_ratio,
        oos_chase_trap_rate=oos_metrics.chase_trap_rate,
        oos_monotonic_objective_bps=oos_metrics.monotonic_optuna_objective_bps,
        consensus_oos_monotonic_objective_bps=consensus_oos_metrics.monotonic_optuna_objective_bps,
        mean_train_net_expectancy_bps=_quantize_dec(mean_train_exp),
        oos_net_expectancy_bps=oos_exp,
        baseline_oos_net_expectancy_bps=base_exp,
        expectancy_improvement_vs_baseline_bps=exp_improvement,
        oos_to_is_expectancy_ratio=oos_to_is_ratio,
        oos_degradation_ratio=degradation_ratio,
        oos_profit_factor=oos_metrics.net_profit_factor,
        baseline_oos_profit_factor=baseline_oos_metrics.net_profit_factor,
        oos_max_drawdown_bps=oos_metrics.max_drawdown_bps,
        baseline_oos_max_drawdown_bps=baseline_oos_metrics.max_drawdown_bps,
        oos_one_sided_t_stat=t_stat,
        oos_one_sided_p_value=p_val,
        oos_dsr=dsr,
        fold_cpcv_pbo=round(valid_pbo, 4) if valid_pbo is not None else None,
        pbo_unavailable_allowed=config.allow_pbo_unavailable,
        consensus_oos_passed=consensus_oos_passed,
    )


def _disable_mlflow_telemetry_env() -> None:
    os.environ["MLFLOW_DISABLE_TELEMETRY"] = "true"
    os.environ["DO_NOT_TRACK"] = "true"
    os.environ["MLFLOW_DISABLE_AGENT_HINT"] = "1"


def _validate_offline_file_mlflow_uri(uri: str) -> tuple[str, Path]:
    """Validate strictly local file-backed MLflow URI without MLflow import or egress."""
    _disable_mlflow_telemetry_env()
    if not uri or uri != uri.strip() or any(ord(ch) < 32 for ch in uri):
        raise GovernanceSafetyError("MLflow tracking URI must be a clean local file URI or path")
    parts = urlsplit(uri)
    raw_path = unquote(parts.path)
    if "\\" in unquote(uri) or raw_path.startswith("//") or parts.query or parts.fragment:
        raise GovernanceSafetyError("MLflow tracking URI contains disallowed characters or query")
    if parts.scheme in {"http", "https"} or uri in {"databricks", "databricks-uc", "uc"}:
        raise GovernanceSafetyError("Network/remote MLflow URIs are forbidden in offline optimizer")
    if not parts.scheme and not parts.netloc and "://" not in uri:
        local_dir = Path(uri).expanduser().resolve()
        resolved_uri = local_dir.as_uri()
    elif parts.scheme == "file" and parts.netloc.lower() in {"", "localhost", "127.0.0.1"}:
        if not raw_path.startswith("/"):
            raise GovernanceSafetyError(f"Unsupported relative file URI: {uri!r}")
        local_dir = Path(raw_path).resolve()
        resolved_uri = local_dir.as_uri()
    else:
        raise GovernanceSafetyError(f"Unsupported non-file MLflow URI: {uri!r}")

    if re.match(r"^/mnt/[a-z](?:/|$)", str(local_dir), re.IGNORECASE):
        raise GovernanceSafetyError("MLflow tracking directory must reside on native local storage")
    mount_check = validate_operational_data_root_filesystem(local_dir)
    if not mount_check["ok"]:
        raise GovernanceSafetyError(
            f"MLflow directory failed native storage validation: {mount_check['reason']}"
        )
    return resolved_uri, local_dir


def _assert_local_artifact_uri_under(uri: str | None, *, root_dir: Path) -> Path:
    _, art_dir = _validate_offline_file_mlflow_uri(str(uri or ""))
    resolved_root = root_dir.resolve()
    resolved_art = art_dir.resolve()
    if resolved_art != resolved_root and resolved_root not in resolved_art.parents:
        raise GovernanceSafetyError(
            f"MLflow artifact location ({resolved_art}) escapes local tracking root "
            f"({resolved_root})"
        )
    return resolved_art


def _log_receipt_to_local_mlflow(
    receipt_payload: Mapping[str, Any],
    *,
    tracking_uri: str,
    experiment_name: str,
) -> MlflowLocalRunReceipt:
    _disable_mlflow_telemetry_env()
    resolved_uri, local_dir = _validate_offline_file_mlflow_uri(tracking_uri)
    local_dir.mkdir(parents=True, exist_ok=True)
    prev_allow = os.environ.get("MLFLOW_ALLOW_FILE_STORE")
    os.environ["MLFLOW_ALLOW_FILE_STORE"] = "true"
    try:
        from mlflow import MlflowClient

        client = MlflowClient(tracking_uri=resolved_uri)
        exp = client.get_experiment_by_name(experiment_name)
        if exp is None:
            exp_slug = hashlib.sha256(experiment_name.encode("utf-8")).hexdigest()[:16]
            exp_art_dir = local_dir / "artifacts" / exp_slug
            exp_art_dir.mkdir(parents=True, exist_ok=True)
            exp_id = client.create_experiment(
                experiment_name, artifact_location=exp_art_dir.as_uri()
            )
        else:
            if exp.lifecycle_stage != "active":
                raise GovernanceSafetyError("Cannot log to a deleted MLflow experiment")
            _assert_local_artifact_uri_under(exp.artifact_location, root_dir=local_dir)
            exp_id = exp.experiment_id

        run = client.create_run(
            exp_id,
            run_name=f"wfo-{receipt_payload['verdict'].lower()}-seed{receipt_payload['seed']}",
            tags={
                "schema_version": OPTIMIZER_RECEIPT_SCHEMA,
                "paper_only": "true",
                "order_eligible": "false",
                "live_execution_enabled": "false",
                "verdict": str(receipt_payload["verdict"]),
                "risk_kernel_sha256": str(receipt_payload["risk_kernel_sha256"]),
            },
        )
        run_id = run.info.run_id
        try:
            _assert_local_artifact_uri_under(run.info.artifact_uri, root_dir=local_dir)
            oos = receipt_payload["oos_metrics"]
            base_oos = receipt_payload["baseline_oos_metrics"]
            metrics = {
                "oos_admitted_trades": float(oos["admitted_trades"]),
                "oos_net_expectancy_bps": float(oos["net_expectancy_bps"]),
                "oos_max_drawdown_bps": float(oos["max_drawdown_bps"]),
                "baseline_oos_net_expectancy_bps": float(base_oos["net_expectancy_bps"]),
                "baseline_oos_max_drawdown_bps": float(base_oos["max_drawdown_bps"]),
                "expectancy_improvement_bps": float(
                    receipt_payload["falsification"]["expectancy_improvement_vs_baseline_bps"]
                ),
            }
            if oos["net_profit_factor"] is not None:
                metrics["oos_net_profit_factor"] = float(oos["net_profit_factor"])
            for k, v in metrics.items():
                client.log_metric(run_id, k, v, synchronous=True)
            client.log_param(run_id, "seed", str(receipt_payload["seed"]))
            client.log_param(run_id, "n_folds", str(receipt_payload["n_folds"]))
            client.log_param(run_id, "accepted", str(receipt_payload["accepted"]))

            artifact_name = "alert_after_compounding_calibration.json"
            raw_bytes = _canonical_json_bytes(receipt_payload)
            artifact_sha = hashlib.sha256(raw_bytes).hexdigest()
            with tempfile.TemporaryDirectory(dir=local_dir) as tmpdir:
                art_file = Path(tmpdir) / artifact_name
                art_file.write_bytes(raw_bytes)
                client.log_artifact(run_id, str(art_file))
                dl_dir = Path(tmpdir) / "readback"
                dl_dir.mkdir(parents=True, exist_ok=True)
                downloaded = Path(
                    client.download_artifacts(run_id, artifact_name, dst_path=str(dl_dir))
                )
                if hashlib.sha256(downloaded.read_bytes()).hexdigest() != artifact_sha:
                    raise GovernanceSafetyError("MLflow artifact SHA-256 readback mismatch")
            client.set_terminated(run_id)
            return MlflowLocalRunReceipt(
                tracking_uri=resolved_uri,
                experiment_id=exp_id,
                experiment_name=experiment_name,
                run_id=run_id,
                artifact_name=artifact_name,
                artifact_sha256=artifact_sha,
            )
        except Exception:
            client.set_terminated(run_id, status="FAILED")
            raise
    finally:
        if prev_allow is None:
            os.environ.pop("MLFLOW_ALLOW_FILE_STORE", None)
        else:
            os.environ["MLFLOW_ALLOW_FILE_STORE"] = prev_allow


def assert_calibration_accepted(receipt: WalkForwardCalibrationReceipt) -> None:
    """Fail-closed helper raising on unaccepted or tampered calibration receipts."""
    if receipt.risk_kernel_sha256 != EXPECTED_RISK_KERNEL_SHA256:
        raise RiskKernelImmutabilityError(
            f"Risk kernel SHA-256 mismatch in receipt: {receipt.risk_kernel_sha256}"
        )
    if (
        receipt.paper_only is not True
        or receipt.order_eligible is not False
        or receipt.live_execution_enabled is not False
    ):
        raise GovernanceSafetyError("Calibration receipt violates non-executable paper lock")
    eff_min_trades = max(receipt.falsification_config.min_oos_trades, _DEFAULT_MIN_OOS_TRADES)
    eff_min_sessions = max(
        receipt.falsification_config.min_oos_nyse_sessions, _DEFAULT_MIN_OOS_NYSE_SESSIONS
    )
    eff_min_cov = max(
        receipt.falsification_config.min_oos_coverage_ratio, _DEFAULT_MIN_OOS_COVERAGE_RATIO
    )
    raw_cfg_max_pbo = _validate_strict_cpcv_pbo(receipt.falsification_config.max_cpcv_pbo)
    if raw_cfg_max_pbo is None or raw_cfg_max_pbo <= 0.0:
        raise FalsificationRejectionError(
            "Calibration rejected by OOS falsification: INVALID_MAX_CPCV_PBO"
        )
    eff_max_pbo = min(raw_cfg_max_pbo, _DEFAULT_MAX_CPCV_PBO)
    checks_strictly_true = set(
        receipt.falsification.checks
    ) == EXPECTED_FALSIFICATION_CHECK_KEYS and all(
        type(receipt.falsification.checks.get(k)) is bool
        and receipt.falsification.checks[k] is True
        for k in EXPECTED_FALSIFICATION_CHECK_KEYS
    )
    fold_indices = [fr.fold.fold_index for fr in receipt.fold_results]
    fold_oos_sum = sum(fr.val_metrics.admitted_trades for fr in receipt.fold_results)
    fold_val_records_sum = sum(fr.val_records_count for fr in receipt.fold_results)
    folds_capacity_ok = all(
        0 <= fr.val_metrics.admitted_trades <= fr.val_metrics.total_records <= fr.val_records_count
        and 0
        <= fr.train_metrics.admitted_trades
        <= fr.train_metrics.total_records
        <= fr.train_records_count
        for fr in receipt.fold_results
    )
    folds_consistent = (
        len(receipt.fold_results) == receipt.n_folds
        and len(receipt.fold_results) >= 1
        and len(set(fold_indices)) == len(fold_indices)
        and folds_capacity_ok
        and fold_oos_sum >= eff_min_trades
        and fold_val_records_sum >= eff_min_trades
        and 0
        <= receipt.oos_metrics.admitted_trades
        <= receipt.oos_metrics.total_records
        <= fold_val_records_sum
        and receipt.oos_metrics.admitted_trades <= fold_oos_sum
        and receipt.falsification.oos_admitted_trades == receipt.oos_metrics.admitted_trades
    )
    if (
        not receipt.accepted
        or receipt.verdict != "ACCEPTED"
        or receipt.recommended_params is None
        or not receipt.falsification.passed
        or bool(receipt.falsification.rejection_reasons)
        or not checks_strictly_true
        or not folds_consistent
        or not receipt.falsification.consensus_oos_passed
        or receipt.falsification_config.allow_pbo_unavailable is not False
        or receipt.falsification.pbo_unavailable_allowed is not False
        or receipt.oos_metrics.admitted_trades < eff_min_trades
        or receipt.falsification.oos_admitted_trades < eff_min_trades
        or receipt.falsification.oos_nyse_sessions_observed < eff_min_sessions
        or receipt.oos_metrics.coverage_ratio < eff_min_cov
        or receipt.oos_metrics.net_expectancy_bps <= ZERO_DECIMAL
        or receipt.oos_metrics.monotonic_optuna_objective_bps is None
        or receipt.oos_metrics.monotonic_optuna_objective_bps <= ZERO_DECIMAL
    ):
        reasons = ", ".join(receipt.falsification.rejection_reasons) or "REJECTED"
        raise FalsificationRejectionError(f"Calibration rejected by OOS falsification: {reasons}")
    valid_pbo = _validate_strict_cpcv_pbo(receipt.falsification.fold_cpcv_pbo)
    if valid_pbo is None:
        raise FalsificationRejectionError(
            "Calibration rejected by OOS falsification: CPCV_PBO_UNAVAILABLE"
        )
    if not (0.0 <= valid_pbo < eff_max_pbo):
        raise FalsificationRejectionError(
            "Calibration rejected by OOS falsification: CPCV_PBO_OVERFIT_RISK"
        )


def write_calibration_receipt_json(
    receipt: WalkForwardCalibrationReceipt,
    output_path: Path | str,
    *,
    allow_rejected: bool = False,
) -> dict[str, Any]:
    """Atomically write versioned calibration receipt JSON with readback SHA-256 verification."""
    if not allow_rejected:
        assert_calibration_accepted(receipt)
    target = Path(output_path)
    if target.is_symlink() or not validate_operational_data_root_filesystem(target)["ok"]:
        raise GovernanceSafetyError(f"Non-native or symlink output path refused: {target}")
    doc = receipt.model_dump(mode="json")
    raw_bytes = (json.dumps(doc, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")
    expected_sha = hashlib.sha256(raw_bytes).hexdigest()
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as tmpdir:
        staged = Path(tmpdir) / target.name
        staged.write_bytes(raw_bytes)
        staged.replace(target)
    actual_sha = hashlib.sha256(target.read_bytes()).hexdigest()
    if actual_sha != expected_sha:
        raise OSError("Calibration receipt readback SHA-256 mismatch")
    return {
        "schema_version": OPTIMIZER_RECEIPT_SCHEMA,
        "path": str(target),
        "sha256": expected_sha,
        "verdict": receipt.verdict,
        "accepted": receipt.accepted,
        "paper_only": True,
        "order_eligible": False,
        "live_execution_enabled": False,
    }


def optimize_alert_after_compounding(
    records: Sequence[AlertAfterPlaybackRecord],
    bars: Sequence[AlertBarSnapshot | BarSnapshotLike],
    *,
    folds: Sequence[CausalWalkForwardFold] | None = None,
    n_folds: int = 3,
    purge_gap_sec: int = 3600,
    embargo_sec: int = 60,
    search_space: OptimizerSearchSpace | None = None,
    falsification_config: OosFalsificationConfig | None = None,
    baseline_params: TieredLosslessTrailingParams = DEFAULT_STATIC_TRAILING_PARAMS,
    mode: PreGateMode = "prewall_pit",
    as_of_utc: datetime | str | None = None,
    require_sorted: bool = True,
    clamp_to_et_rth: bool = True,
    default_bar_interval_sec: int | None = None,
    raise_on_rejection: bool = False,
    mlflow_tracking_uri: str | None = None,
    mlflow_experiment_name: str = "tier0-tv-alert-after-compounding",
    generated_at_utc: datetime | str | None = None,
) -> WalkForwardCalibrationReceipt:
    """Run causal purged walk-forward Optuna TPE calibration with OOS falsification gates."""
    risk_sha = verify_risk_kernel_sha256()
    eff_space = search_space if search_space is not None else OptimizerSearchSpace()
    eff_falsif = (
        falsification_config if falsification_config is not None else OosFalsificationConfig()
    )
    as_of_dt = _ensure_utc_dt(as_of_utc, field_name="as_of_utc") if as_of_utc is not None else None
    now_dt = datetime.now(UTC)
    gen_dt = (
        _ensure_utc_dt(generated_at_utc, field_name="generated_at_utc")
        if generated_at_utc is not None
        else now_dt
    )
    if gen_dt > now_dt + timedelta(seconds=5):
        raise CausalSplitViolationError(
            f"FUTURE_TIMESTAMP_VIOLATION: generated_at_utc ({gen_dt.isoformat()}) > "
            f"now ({now_dt.isoformat()})"
        )
    if as_of_dt is not None and as_of_dt > gen_dt:
        raise CausalSplitViolationError(
            f"FUTURE_TIMESTAMP_VIOLATION: as_of_utc ({as_of_dt.isoformat()}) > "
            f"generated_at_utc ({gen_dt.isoformat()})"
        )
    causal_ceiling = as_of_dt if as_of_dt is not None else gen_dt

    bars_by_sym = validate_temporal_causality(
        records,
        bars,
        mode=mode,
        as_of_utc=causal_ceiling,
        require_sorted=require_sorted,
        default_bar_interval_sec=default_bar_interval_sec,
    )
    eff_folds = (
        validate_walk_forward_folds(folds, mode=mode, as_of_utc=causal_ceiling)
        if folds is not None
        else build_purged_walk_forward_folds(
            records,
            n_folds=n_folds,
            purge_gap_sec=purge_gap_sec,
            embargo_sec=embargo_sec,
            mode=mode,
            as_of_utc=causal_ceiling,
            require_sorted=require_sorted,
        )
    )
    eff_as_of_dt = as_of_dt
    if eff_as_of_dt is None:
        max_rec_ts = max(r.alert_after_ts_utc for r in records)
        max_bar_ts = max(
            (b.bar_ts_utc for sym_bars in bars_by_sym.values() for b in sym_bars),
            default=max_rec_ts,
        )
        max_fold_ts = max(f.val_end_utc for f in eff_folds)
        eff_as_of_dt = max(max_rec_ts, max_bar_ts, max_fold_ts)
    if eff_as_of_dt > gen_dt:
        raise CausalSplitViolationError(
            f"FUTURE_TIMESTAMP_VIOLATION: data/fold ceiling ({eff_as_of_dt.isoformat()}) > "
            f"generated_at_utc ({gen_dt.isoformat()})"
        )

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    fold_results: list[WalkForwardFoldResult] = []
    fold_val_pairs: list[tuple[CausalWalkForwardFold, list[AlertAfterPlaybackRecord]]] = []
    pooled_oos_trades: list[SimulatedTradeResult] = []
    pooled_base_trades: list[SimulatedTradeResult] = []
    total_val_records = 0
    oos_rejected_stale = 0
    oos_quarantined = 0
    oos_ungraded_no_bars = 0
    base_rejected_stale = 0
    base_quarantined = 0
    base_ungraded_no_bars = 0
    fold_pbos: list[float] = []

    for fold in eff_folds:
        purge_delta = timedelta(seconds=fold.purge_gap_sec)
        raw_train = [
            rec
            for rec in records
            if fold.train_start_utc <= rec.alert_after_ts_utc <= fold.train_end_utc
        ]
        train_recs = [
            rec
            for rec in raw_train
            if rec.effective_horizon_end_utc + purge_delta <= fold.val_start_utc
        ]
        purged_count = len(raw_train) - len(train_recs)
        val_recs = [
            rec
            for rec in records
            if fold.val_start_utc <= rec.alert_after_ts_utc <= fold.val_end_utc
        ]
        validate_train_val_split(
            train_recs,
            val_recs,
            purge_gap_sec=fold.purge_gap_sec,
            mode=mode,
            as_of_utc=eff_as_of_dt,
        )

        fold_trial_vectors: list[np.ndarray] = []
        seen_trial_keys: set[tuple[Any, ...]] = set()
        strict_min_train = eff_falsif.min_train_trades_per_fold

        def _objective(
            trial: optuna.Trial,
            *,
            _train_recs: Sequence[AlertAfterPlaybackRecord] = train_recs,
            _cutoff: datetime = fold.train_end_utc,
            _min_n: int = strict_min_train,
            _vecs: list[np.ndarray] = fold_trial_vectors,
            _seen: set[tuple[Any, ...]] = seen_trial_keys,
        ) -> float:
            cand = _suggest_params_from_trial(trial, eff_space)
            m, trade_results = evaluate_params_on_records(
                _train_recs,
                bars_by_sym,
                cand,
                observation_cutoff_utc=_cutoff,
                clamp_to_et_rth=clamp_to_et_rth,
            )
            key = (
                cand.early_to_after_confirm_window_sec,
                cand.lossless_be_arm_r,
                cand.tier1_partial_tp_r,
                cand.tier1_partial_fraction,
                cand.tier2_trail_natr_mult,
                cand.tier3_arm_r,
                cand.tier3_trail_natr_mult,
            )
            if (
                m.admitted_trades >= _min_n
                and key not in _seen
                and len(_train_recs) >= _MIN_CPCV_OBSERVATIONS
            ):
                _seen.add(key)
                ret_by_case = {tr.case_id: float(tr.net_return_bps) for tr in trade_results}
                _vecs.append(
                    np.asarray([ret_by_case.get(r.case_id, 0.0) for r in _train_recs], dtype=float)
                )
            return _score_cohort_objective(
                m,
                min_trades=_min_n,
                min_coverage_ratio=eff_falsif.min_oos_coverage_ratio,
            )

        study = optuna.create_study(
            direction="maximize",
            sampler=optuna.samplers.TPESampler(seed=eff_space.seed + fold.fold_index),
        )
        study.optimize(_objective, n_trials=eff_space.n_trials)
        fold_pbo = _compute_cpcv_pbo_for_trials(fold_trial_vectors)
        if fold_pbo is not None:
            fold_pbos.append(fold_pbo)
        best_params = _params_from_raw_map(study.best_params, eff_space)

        train_metrics, _ = evaluate_params_on_records(
            train_recs,
            bars_by_sym,
            best_params,
            observation_cutoff_utc=fold.train_end_utc,
            clamp_to_et_rth=clamp_to_et_rth,
        )
        val_metrics, val_trades = evaluate_params_on_records(
            val_recs,
            bars_by_sym,
            best_params,
            observation_cutoff_utc=fold.val_end_utc,
            clamp_to_et_rth=clamp_to_et_rth,
        )
        base_val_metrics, base_val_trades = evaluate_params_on_records(
            val_recs,
            bars_by_sym,
            baseline_params,
            observation_cutoff_utc=fold.val_end_utc,
            clamp_to_et_rth=clamp_to_et_rth,
        )
        fold_results.append(
            WalkForwardFoldResult(
                fold=fold,
                purged_train_count=purged_count,
                train_records_count=len(train_recs),
                val_records_count=len(val_recs),
                n_trials=eff_space.n_trials,
                best_train_objective=round(float(study.best_value), 6),
                best_params=best_params,
                train_metrics=train_metrics,
                val_metrics=val_metrics,
                baseline_val_metrics=base_val_metrics,
            )
        )
        fold_val_pairs.append((fold, val_recs))
        total_val_records += len(val_recs)
        pooled_oos_trades.extend(val_trades)
        pooled_base_trades.extend(base_val_trades)
        oos_rejected_stale += val_metrics.rejected_stale_confirmations
        oos_quarantined += val_metrics.quarantined_rejected
        oos_ungraded_no_bars += val_metrics.ungraded_no_bars
        base_rejected_stale += base_val_metrics.rejected_stale_confirmations
        base_quarantined += base_val_metrics.quarantined_rejected
        base_ungraded_no_bars += base_val_metrics.ungraded_no_bars

    candidate_params = _aggregate_consensus_params([fr.best_params for fr in fold_results])
    max_fold_train_end = max(fr.fold.train_end_utc for fr in fold_results)
    unseen_tail_pairs = [
        (
            fold,
            [
                rec
                for rec in val_recs
                if rec.alert_after_ts_utc
                >= max_fold_train_end + timedelta(seconds=fold.purge_gap_sec)
            ],
        )
        for fold, val_recs in fold_val_pairs
        if fold.val_start_utc >= max_fold_train_end + timedelta(seconds=fold.purge_gap_sec)
    ]
    unseen_tail_pairs = [(f, vr) for f, vr in unseen_tail_pairs if vr]

    cons_oos_trades: list[SimulatedTradeResult] = []
    cons_rejected_stale = 0
    cons_quarantined = 0
    cons_ungraded = 0
    cons_total_records = 0

    base_cons_trades: list[SimulatedTradeResult] = []
    base_cons_rejected_stale = 0
    base_cons_quarantined = 0
    base_cons_ungraded = 0

    for fold, val_recs in unseen_tail_pairs:
        cons_total_records += len(val_recs)
        c_m, c_trades = evaluate_params_on_records(
            val_recs,
            bars_by_sym,
            candidate_params,
            observation_cutoff_utc=fold.val_end_utc,
            clamp_to_et_rth=clamp_to_et_rth,
        )
        cons_oos_trades.extend(c_trades)
        cons_rejected_stale += c_m.rejected_stale_confirmations
        cons_quarantined += c_m.quarantined_rejected
        cons_ungraded += c_m.ungraded_no_bars

        bc_m, bc_trades = evaluate_params_on_records(
            val_recs,
            bars_by_sym,
            baseline_params,
            observation_cutoff_utc=fold.val_end_utc,
            clamp_to_et_rth=clamp_to_et_rth,
        )
        base_cons_trades.extend(bc_trades)
        base_cons_rejected_stale += bc_m.rejected_stale_confirmations
        base_cons_quarantined += bc_m.quarantined_rejected
        base_cons_ungraded += bc_m.ungraded_no_bars

    oos_metrics = summarize_trade_results(
        pooled_oos_trades,
        total_records=total_val_records,
        rejected_stale=oos_rejected_stale,
        quarantined_rejected=oos_quarantined,
        ungraded_no_bars=oos_ungraded_no_bars,
    )
    consensus_oos_metrics = summarize_trade_results(
        cons_oos_trades,
        total_records=cons_total_records,
        rejected_stale=cons_rejected_stale,
        quarantined_rejected=cons_quarantined,
        ungraded_no_bars=cons_ungraded,
    )
    baseline_consensus_oos_metrics = summarize_trade_results(
        base_cons_trades,
        total_records=cons_total_records,
        rejected_stale=base_cons_rejected_stale,
        quarantined_rejected=base_cons_quarantined,
        ungraded_no_bars=base_cons_ungraded,
    )
    baseline_oos_metrics = summarize_trade_results(
        pooled_base_trades,
        total_records=total_val_records,
        rejected_stale=base_rejected_stale,
        quarantined_rejected=base_quarantined,
        ungraded_no_bars=base_ungraded_no_bars,
    )
    fold_cpcv_pbo = max(fold_pbos) if len(fold_pbos) == len(eff_folds) else None
    falsif_report = _evaluate_oos_falsification(
        fold_results=fold_results,
        oos_metrics=oos_metrics,
        consensus_oos_metrics=consensus_oos_metrics,
        baseline_consensus_oos_metrics=baseline_consensus_oos_metrics,
        baseline_oos_metrics=baseline_oos_metrics,
        oos_trades=pooled_oos_trades,
        consensus_oos_trades=cons_oos_trades,
        config=eff_falsif,
        n_trials_per_fold=eff_space.n_trials,
        fold_cpcv_pbo=fold_cpcv_pbo,
        consensus_unseen_folds=len(unseen_tail_pairs),
    )

    records_sha = hashlib.sha256(
        _canonical_json_bytes(
            {
                "records": [
                    {
                        "case_id": r.case_id,
                        "event_id": r.event_id,
                        "symbol": r.symbol,
                        "side": r.side,
                        "early_alert_ts_utc": r.early_alert_ts_utc.isoformat(),
                        "alert_after_ts_utc": r.alert_after_ts_utc.isoformat(),
                        "entry_price": str(r.entry_price),
                        "rule612_stop_price": (
                            str(r.rule612_stop_price) if r.rule612_stop_price is not None else None
                        ),
                        "natr_pct": str(r.natr_pct),
                        "entry_spread_bps": str(r.entry_spread_bps),
                        "cost_bps_per_side": str(r.cost_bps_per_side),
                        "session": r.session,
                        "max_hold_minutes": r.max_hold_minutes,
                        "r5_verdict": r.r5_verdict,
                        "quote_book_state": r.quote_book_state,
                        "fault_delivery_quarantined": r.fault_delivery_quarantined,
                        "h128_advisory_band": r.h128_advisory_band,
                        "track": r.track,
                        "chase_flagged": r.chase_flagged,
                    }
                    for r in sorted(records, key=lambda x: (x.alert_after_ts_utc, x.case_id))
                ]
            }
        )
    ).hexdigest()
    bars_sha = hashlib.sha256(
        _canonical_json_bytes(
            {
                "bars": [
                    {
                        "symbol": b.symbol,
                        "bar_ts_utc": b.bar_ts_utc.isoformat(),
                        "bar_open_ts_utc": (
                            b.bar_open_ts_utc.isoformat() if b.bar_open_ts_utc is not None else None
                        ),
                        "bar_interval_sec": b.bar_interval_sec,
                        "open": str(b.eff_open),
                        "high": str(b.eff_high),
                        "low": str(b.eff_low),
                        "close": str(b.close),
                        "spread_bps": str(b.spread_bps) if b.spread_bps is not None else None,
                        "natr_pct": str(b.natr_pct) if b.natr_pct is not None else None,
                    }
                    for sym in sorted(bars_by_sym)
                    for b in bars_by_sym[sym]
                ]
            }
        )
    ).hexdigest()

    accepted = falsif_report.passed
    recommended = candidate_params if accepted else None
    receipt = WalkForwardCalibrationReceipt(
        generated_at_utc=gen_dt.isoformat(),
        mode=mode,
        as_of_utc=eff_as_of_dt.isoformat(),
        paper_only=PAPER_ONLY,
        order_eligible=ORDER_ELIGIBLE,
        live_execution_enabled=LIVE_EXECUTION_ENABLED,
        verdict="ACCEPTED" if accepted else "REJECTED",
        accepted=accepted,
        risk_kernel_sha256=risk_sha,
        input_records_sha256=records_sha,
        input_bars_sha256=bars_sha,
        seed=eff_space.seed,
        n_trials_per_fold=eff_space.n_trials,
        n_folds=len(fold_results),
        search_space=eff_space,
        falsification_config=eff_falsif,
        baseline_params=baseline_params,
        recommended_params=recommended,
        oos_metrics=oos_metrics,
        consensus_oos_metrics=consensus_oos_metrics,
        baseline_consensus_oos_metrics=baseline_consensus_oos_metrics,
        baseline_oos_metrics=baseline_oos_metrics,
        fold_results=tuple(fold_results),
        falsification=falsif_report,
        mlflow_run=None,
    )

    if mlflow_tracking_uri is not None:
        mlflow_receipt = _log_receipt_to_local_mlflow(
            receipt.model_dump(mode="json"),
            tracking_uri=mlflow_tracking_uri,
            experiment_name=mlflow_experiment_name,
        )
        receipt = receipt.model_copy(update={"mlflow_run": mlflow_receipt})

    if raise_on_rejection:
        assert_calibration_accepted(receipt)
    return receipt


class PostAlertCompoundingResult(BaseModel):
    """Joint result combining walk-forward calibration receipt & canonical `#468` tuner payload."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    track: TrackName
    calibration_receipt: WalkForwardCalibrationReceipt
    tuner_payload: CompoundingTunerPayload
    promotion_authorized: bool
    promotion_refusal_reasons: tuple[str, ...]
    paper_only: Literal[True] = True
    order_eligible: Literal[False] = False
    live_execution_enabled: Literal[False] = False

    @model_validator(mode="after")
    def _validate_joint_promotion_consistency(self) -> PostAlertCompoundingResult:
        if self.track not in self.tuner_payload.by_track:
            raise ValueError(f"tuner_payload.by_track missing track {self.track!r}")
        track_slice = self.tuner_payload.by_track[self.track]
        expected_ok = self.calibration_receipt.accepted and track_slice.promotion_authorized
        if self.promotion_authorized != expected_ok:
            raise ValueError(
                "promotion_authorized must equal calibration_receipt.accepted "
                "and tuner_payload.by_track[track].promotion_authorized"
            )
        if self.promotion_authorized and self.promotion_refusal_reasons:
            raise ValueError("authorized promotion cannot carry refusal reasons")
        if not self.promotion_authorized and not self.promotion_refusal_reasons:
            raise ValueError("refused promotion must list explicit refusal reasons")
        return self


def optimize_from_post_alert_manifest(
    manifest: Mapping[str, Any] | PostAlertGraderManifest,
    bars: Sequence[AlertBarSnapshot | BarSnapshotLike],
    *,
    track: TrackName,
    subminute_receipts: Sequence[SubMinuteAlertReceipt | Mapping[str, Any]] = (),
    folds: Sequence[CausalWalkForwardFold] | None = None,
    n_folds: int = 3,
    purge_gap_sec: int = 3600,
    embargo_sec: int = 60,
    search_space: OptimizerSearchSpace | None = None,
    falsification_config: OosFalsificationConfig | None = None,
    baseline_params: TieredLosslessTrailingParams = DEFAULT_STATIC_TRAILING_PARAMS,
    as_of_utc: datetime | str | None = None,
    require_sorted: bool = True,
    clamp_to_et_rth: bool = True,
    default_bar_interval_sec: int | None = None,
    mlflow_tracking_uri: str | None = None,
    mlflow_experiment_name: str = "tier0-tv-alert-after-compounding",
    generated_at_utc: datetime | str | None = None,
) -> PostAlertCompoundingResult:
    """Run walk-forward calibration directly on canonical `PostAlertGraderManifest` (`#468`).

    Verifies BOTH walk-forward OOS falsification AND canonical
    `post_alert_grader.build_compounding_tuner_payload` with the observed worst-fold CPCV PBO
    before authorizing paper-only parameter promotion.
    """
    validated_manifest = (
        manifest
        if isinstance(manifest, PostAlertGraderManifest)
        else PostAlertGraderManifest.model_validate(manifest)
    )
    eff_falsif = (
        falsification_config if falsification_config is not None else OosFalsificationConfig()
    )
    mode: PreGateMode = (
        "prewall_pit" if validated_manifest.mode == "FIT_PREWALL" else "prospective_paper"
    )
    playback_records = build_playback_records_from_manifest(
        validated_manifest,
        track=track,
        subminute_receipts=subminute_receipts,
    )
    receipt = optimize_alert_after_compounding(
        playback_records,
        bars,
        folds=folds,
        n_folds=n_folds,
        purge_gap_sec=purge_gap_sec,
        embargo_sec=embargo_sec,
        search_space=search_space,
        falsification_config=eff_falsif,
        baseline_params=baseline_params,
        mode=mode,
        as_of_utc=as_of_utc,
        require_sorted=require_sorted,
        clamp_to_et_rth=clamp_to_et_rth,
        default_bar_interval_sec=default_bar_interval_sec,
        raise_on_rejection=False,
        mlflow_tracking_uri=mlflow_tracking_uri,
        mlflow_experiment_name=mlflow_experiment_name,
        generated_at_utc=generated_at_utc,
    )
    tuner_payload = build_compounding_tuner_payload(
        validated_manifest,
        cpcv_pbo_by_track={track: receipt.falsification.fold_cpcv_pbo},
        min_coverage_ratio=float(eff_falsif.min_oos_coverage_ratio),
        max_cpcv_pbo=eff_falsif.max_cpcv_pbo,
    )
    track_slice = tuner_payload.by_track[track]
    promo_ok = receipt.accepted and track_slice.promotion_authorized
    combined_reasons = tuple(
        dict.fromkeys(
            (*receipt.falsification.rejection_reasons, *track_slice.promotion_refusal_reasons)
        )
    )
    return PostAlertCompoundingResult(
        track=track,
        calibration_receipt=receipt,
        tuner_payload=tuner_payload,
        promotion_authorized=promo_ok,
        promotion_refusal_reasons=combined_reasons,
    )


__all__ = [
    "BPS_MULTIPLIER",
    "DEFAULT_STATIC_TRAILING_PARAMS",
    "EXPECTED_FALSIFICATION_CHECK_KEYS",
    "EXPECTED_RISK_KERNEL_SHA256",
    "LIVE_EXECUTION_ENABLED",
    "OPTIMIZER_RECEIPT_SCHEMA",
    "ORDER_ELIGIBLE",
    "PAPER_ONLY",
    "TWO_DECIMAL",
    "ZERO_DECIMAL",
    "AlertAfterPlaybackRecord",
    "AlertBarSnapshot",
    "AlertSide",
    "BarSnapshotLike",
    "CausalSplitViolationError",
    "CausalWalkForwardFold",
    "CohortEvaluationMetrics",
    "FalsificationRejectionError",
    "GovernanceSafetyError",
    "MlflowLocalRunReceipt",
    "OosFalsificationConfig",
    "OosFalsificationReport",
    "OptimizerSearchSpace",
    "PostAlertCompoundingResult",
    "RiskKernelImmutabilityError",
    "SessionName",
    "SimulatedTradeResult",
    "SipSessionName",
    "TieredLosslessTrailingParams",
    "WalkForwardCalibrationReceipt",
    "WalkForwardFoldResult",
    "assert_calibration_accepted",
    "build_playback_cohort_frame",
    "build_playback_records_from_manifest",
    "build_purged_walk_forward_folds",
    "evaluate_params_on_records",
    "optimize_alert_after_compounding",
    "optimize_from_post_alert_manifest",
    "simulate_record_with_tiered_params",
    "summarize_trade_results",
    "validate_temporal_causality",
    "validate_train_val_split",
    "validate_walk_forward_folds",
    "verify_risk_kernel_sha256",
    "write_calibration_receipt_json",
]
