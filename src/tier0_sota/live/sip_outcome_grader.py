"""Strict-Causal SIP Post-Alert Forward Outcome Grader (+1m/+5m/+15m/+60m/+EOD) (Wave 2).

Enforces:
- Strict causality: ONLY SIP bars with `bar_ts_utc > alert_ts_utc` (never `>=`) enter
  forward outcomes, MFE/MAE, counterfactual Rule-612 / 4-tier R-lock simulation, and
  alpha half-life; pre-alert bars in `[-5m, 0)` strictly feed the leakage baseline only.
- `America/New_York` XNYS calendar-aware RTH close clamp (`16:00 ET` regular sessions and
  authoritative early closes such as `13:00 ET` / `18:00Z` on Dec 24, 2026 via locked
  `exchange_calendars.get_calendar("XNYS")`, matching `engine.py` session bounds); bars after
  the day's XNYS RTH close or on non-session/subsequent trading dates are strictly excluded.
- Full OHLCV + NBBO `spread_bps` bars (`open, high, low, close, volume, spread_bps`) with
  backward-compatible close-only construction.
- Exact `Decimal` forward returns (`+1m/+5m/+15m/+60m/+EOD`), MFE/MAE bps & elapsed
  seconds, counterfactual Rule-612 hard stop & 4-tier progressive R-lock exit delegating
  directly to immutable `src/tier0_sota/risk.py` and `engine.compute_progressive_trailing_stop`,
  Huang-Stoll spread decomposition (`effective == realized + price_impact`),
  net return bps, TCA shortfall bps, and alpha half-life.
- Strict temporal walls: pre-wall (`<= 2026-10-01`, right-censored after `2026-09-24` in
  `mode="prewall_pit"`), unconditional holdout ban (`2026-10-02..2026-10-15`), and
  prospective paper floor (`>= 2026-12-01` in `mode="prospective_paper"`).
"""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections import defaultdict
from collections.abc import Mapping, Sequence
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal, localcontext
from functools import lru_cache
from typing import Any, Final, Literal
from zoneinfo import ZoneInfo

import exchange_calendars as xcals
from exchange_calendars.errors import DateOutOfBounds
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from tier0_sota import risk as _risk
from tier0_sota.engine import (
    R_LOCK_TIER_PRESETS,
    compute_progressive_trailing_stop,
    get_session_protection_profile,
)
from tier0_sota.live.alert_pregate import (
    PREWALL_MAX_UTC,
    PROSPECTIVE_PAPER_START_UTC,
    PreGateMode,
    is_sealed_holdout_timestamp,
)

NY_TZ: Final[ZoneInfo] = ZoneInfo("America/New_York")
RTH_CLOSE_HOUR: Final[int] = 16
PREWALL_RIGHT_CENSOR_DATE: Final[date] = date(2026, 9, 24)
HORIZON_BAR_SPACING_TOLERANCE: Final[timedelta] = timedelta(seconds=60)
PRE_ALERT_LOOKBACK: Final[timedelta] = timedelta(minutes=5)
BPS_MULTIPLIER: Final[Decimal] = Decimal("10000")
ZERO_DECIMAL: Final[Decimal] = Decimal("0")
TWO_DECIMAL: Final[Decimal] = Decimal("2")

AlertSide = Literal["LONG", "SHORT"]
HorizonMinutes = Literal[1, 5, 15, 60]
HorizonLabel = Literal["+1m", "+5m", "+15m", "+60m", "+EOD"]
CounterfactualExitReason = Literal[
    "RULE_612_STOP", "R_LOCK_TRAIL_STOP", "EOD_CLOSE", "TRUNCATED_INCOMPLETE", "NO_BARS"
]
RLockPresetName = Literal["default_tight", "breathing_compound"]
SipSessionName = Literal["RTH", "PRE_MARKET", "AFTER_HOURS", "OVERNIGHT"]


class SipHoldoutViolationError(ValueError):
    """Fail-closed error raised when any alert or bar violates temporal walls / holdout."""


def _ensure_utc(ts: datetime, *, field_name: str) -> datetime:
    if ts.tzinfo is None or ts.utcoffset() is None:
        raise ValueError(f"{field_name} must be timezone-aware, got {ts!r}")
    return ts.astimezone(UTC)


def _ensure_positive_decimal(value: Decimal, *, field_name: str) -> Decimal:
    if isinstance(value, bool) or not isinstance(value, Decimal) or not value.is_finite():
        raise ValueError(f"{field_name} must be a finite positive Decimal, got {value!r}")
    if value <= ZERO_DECIMAL:
        raise ValueError(f"{field_name} must be strictly positive, got {value!r}")
    return value


def _ensure_nonneg_decimal(value: Decimal, *, field_name: str) -> Decimal:
    if isinstance(value, bool) or not isinstance(value, Decimal) or not value.is_finite():
        raise ValueError(f"{field_name} must be a finite non-negative Decimal, got {value!r}")
    if value < ZERO_DECIMAL:
        raise ValueError(f"{field_name} must be non-negative, got {value!r}")
    return value


def _decimal_elapsed_seconds(start_utc: datetime, end_utc: datetime) -> Decimal:
    delta = end_utc - start_utc
    total_us = (delta.days * 86_400 + delta.seconds) * 1_000_000 + delta.microseconds
    return Decimal(total_us) / Decimal(1_000_000)


def assert_sip_timestamp_allowed(
    ts_utc: datetime,
    *,
    mode: PreGateMode,
    context: str,
) -> datetime:
    """Reject Oct 2-15 holdout in ALL modes; enforce prewall <= Oct 1 & prospective >= Dec 1."""
    utc_dt = _ensure_utc(ts_utc, field_name=context)
    if is_sealed_holdout_timestamp(utc_dt):
        raise SipHoldoutViolationError(
            f"SEALED_HOLDOUT_VIOLATION: {context} timestamp {utc_dt.isoformat()} falls inside "
            "sealed holdout 2026-10-02..2026-10-15"
        )
    if mode == "prewall_pit" and utc_dt > PREWALL_MAX_UTC:
        raise SipHoldoutViolationError(
            f"POST_PREWALL_CUTOFF_VIOLATION: {context} timestamp {utc_dt.isoformat()} exceeds "
            f"prewall_pit cutoff {PREWALL_MAX_UTC.isoformat()}"
        )
    if mode == "prospective_paper" and utc_dt < PROSPECTIVE_PAPER_START_UTC:
        raise SipHoldoutViolationError(
            f"PRE_PROSPECTIVE_CUTOFF_VIOLATION: {context} timestamp {utc_dt.isoformat()} precedes "
            f"prospective_paper start {PROSPECTIVE_PAPER_START_UTC.isoformat()}"
        )
    return utc_dt


@lru_cache(maxsize=1)
def _get_xnys_calendar() -> Any:
    """Return the locked `exchange_calendars` XNYS calendar matching `engine.py`."""
    return xcals.get_calendar("XNYS")


@lru_cache(maxsize=64)
def _get_xnys_calendar_for_year(year: int) -> Any:
    """Return an XNYS calendar covering the full calendar `year` (with boundary padding)."""
    if year <= 1 or year >= 9999:
        raise ValueError(f"XNYS calendar year out of supported bounds: {year}")
    try:
        return xcals.get_calendar("XNYS", start=f"{year - 1}-12-20", end=f"{year + 1}-01-10")
    except Exception as exc:
        raise ValueError(f"XNYS calendar does not cover year {year}: {exc}") from exc


@lru_cache(maxsize=2048)
def _xnys_rth_close_utc_for_et_date(et_date: date) -> datetime:
    """Resolve authoritative XNYS RTH close in UTC for an ET calendar date.

    Matches `engine.py`'s XNYS calendar semantics fail-closed:
    - Regular XNYS session -> authoritative `session_close` (16:00 ET regular / 13:00 ET early
      close such as Christmas Eve `2026-12-24T18:00:00+00:00`).
    - Non-session XNYS day (NYSE holiday or weekend) -> ET midnight (`00:00:00 ET`) so any alert
      on a closed day satisfies `alert_ts_utc >= rth_close_utc` and grades zero RTH bars.
    - Date outside the default XNYS coverage window -> constructs a cached per-year XNYS calendar
      (so historical holidays such as `2000-12-25` and future dates such as `2028-12-25` are
      resolved authoritatively), or raises `ValueError` fail-closed if unsupported by
      `exchange_calendars` (never synthesizes a fallback `16:00 ET` close on unverified dates).
    """
    xnys = _get_xnys_calendar()
    if not (xnys.first_session.date() <= et_date <= xnys.last_session.date()):
        xnys = _get_xnys_calendar_for_year(et_date.year)
        if not (xnys.first_session.date() <= et_date <= xnys.last_session.date()):
            raise ValueError(f"XNYS calendar does not cover ET date {et_date.isoformat()}")
    iso = et_date.isoformat()
    try:
        if not xnys.is_session(iso):
            return datetime(
                et_date.year, et_date.month, et_date.day, 0, 0, 0, tzinfo=NY_TZ
            ).astimezone(UTC)
        close_ts = xnys.session_close(iso).to_pydatetime()
        return close_ts.astimezone(UTC)
    except DateOutOfBounds as exc:
        raise ValueError(f"XNYS calendar out of bounds for ET date {iso}: {exc}") from exc


def compute_et_rth_close_utc(alert_ts_utc: datetime) -> datetime:
    """Return the XNYS calendar-aware RTH close UTC instant for `alert_ts_utc`'s ET day."""
    try:
        utc_dt = _ensure_utc(alert_ts_utc, field_name="alert_ts_utc")
        et_dt = utc_dt.astimezone(NY_TZ)
    except OverflowError as exc:
        raise ValueError(
            f"XNYS calendar timestamp out of supported bounds: {alert_ts_utc.isoformat()}"
        ) from exc
    return _xnys_rth_close_utc_for_et_date(et_dt.date())


class SipAlertEvent(BaseModel):
    """Alert event submitted for post-alert SIP forward outcome grading."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    case_id: str = Field(min_length=1)
    symbol: str = Field(min_length=1)
    alert_ts_utc: datetime
    entry_price: Decimal
    side: AlertSide = "LONG"
    entry_spread_bps: Decimal | None = None
    natr_pct: Decimal = ZERO_DECIMAL
    cost_bps_per_side: Decimal = ZERO_DECIMAL
    r_lock_preset: RLockPresetName = "default_tight"
    session: SipSessionName = "RTH"

    @field_validator("alert_ts_utc")
    @classmethod
    def _validate_ts(cls, value: datetime) -> datetime:
        return _ensure_utc(value, field_name="alert_ts_utc")

    @field_validator("entry_price")
    @classmethod
    def _validate_entry_price(cls, value: Decimal) -> Decimal:
        return _ensure_positive_decimal(value, field_name="entry_price")

    @field_validator("entry_spread_bps")
    @classmethod
    def _validate_entry_spread(cls, value: Decimal | None) -> Decimal | None:
        if value is None:
            return None
        return _ensure_nonneg_decimal(value, field_name="entry_spread_bps")

    @field_validator("natr_pct", "cost_bps_per_side")
    @classmethod
    def _validate_nonneg(cls, value: Decimal) -> Decimal:
        return _ensure_nonneg_decimal(value, field_name="nonneg_param")


class SipBar(BaseModel):
    """1m (or finer) SIP OHLCV + NBBO spread bar for strict-causal grading."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    symbol: str = Field(min_length=1)
    bar_ts_utc: datetime
    close: Decimal
    open: Decimal | None = None
    high: Decimal | None = None
    low: Decimal | None = None
    volume: Decimal = ZERO_DECIMAL
    spread_bps: Decimal | None = None

    @field_validator("bar_ts_utc")
    @classmethod
    def _validate_ts(cls, value: datetime) -> datetime:
        return _ensure_utc(value, field_name="bar_ts_utc")

    @field_validator("close")
    @classmethod
    def _validate_close(cls, value: Decimal) -> Decimal:
        return _ensure_positive_decimal(value, field_name="close")

    @field_validator("open", "high", "low")
    @classmethod
    def _validate_opt_price(cls, value: Decimal | None) -> Decimal | None:
        if value is None:
            return None
        return _ensure_positive_decimal(value, field_name="ohlc_price")

    @field_validator("volume")
    @classmethod
    def _validate_volume(cls, value: Decimal) -> Decimal:
        return _ensure_nonneg_decimal(value, field_name="volume")

    @field_validator("spread_bps")
    @classmethod
    def _validate_spread_bps(cls, value: Decimal | None) -> Decimal | None:
        if value is None:
            return None
        return _ensure_nonneg_decimal(value, field_name="spread_bps")

    @model_validator(mode="after")
    def _normalize_and_validate_ohlc(self) -> SipBar:
        o = self.open if self.open is not None else self.close
        hi_default = max(o, self.close)
        lo_default = min(o, self.close)
        h = self.high if self.high is not None else hi_default
        lo = self.low if self.low is not None else lo_default
        if h < hi_default:
            raise ValueError(f"bar high={h} must be >= max(open={o}, close={self.close})")
        if lo > lo_default:
            raise ValueError(f"bar low={lo} must be <= min(open={o}, close={self.close})")
        object.__setattr__(self, "open", o)
        object.__setattr__(self, "high", h)
        object.__setattr__(self, "low", lo)
        return self

    @property
    def effective_open(self) -> Decimal:
        return self.open if self.open is not None else self.close

    @property
    def effective_high(self) -> Decimal:
        return self.high if self.high is not None else max(self.effective_open, self.close)

    @property
    def effective_low(self) -> Decimal:
        return self.low if self.low is not None else min(self.effective_open, self.close)


class HuangStollDecomposition(BaseModel):
    """Exact Decimal Huang-Stoll spread decomposition (`effective == realized + price_impact`)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    effective_spread_bps: Decimal
    realized_spread_bps: Decimal
    price_impact_bps: Decimal
    benchmark_horizon: HorizonLabel


class CounterfactualRule612Exit(BaseModel):
    """Counterfactual Rule-612 hard stop & 4-tier R-lock exit path via immutable risk.py."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    rule612_initial_stop: Decimal
    rule612_stopped_out: bool
    rule612_survival: bool | None
    exit_reason: CounterfactualExitReason
    exit_price: Decimal | None = None
    exit_ts_utc: datetime | None = None
    max_r_lock_tier: int = Field(default=0, ge=0, le=4)
    final_stop_price: Decimal
    gross_return_bps: Decimal | None = None
    net_return_bps: Decimal | None = None


class SipForwardOutcome(BaseModel):
    """Graded strict-causal post-alert forward outcome + pre-alert leakage baseline."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    case_id: str
    symbol: str
    alert_ts_utc: datetime
    rth_close_utc: datetime
    side: AlertSide
    entry_price: Decimal
    right_censored: bool
    fwd_1m_bps: Decimal | None = None
    fwd_5m_bps: Decimal | None = None
    fwd_15m_bps: Decimal | None = None
    fwd_60m_bps: Decimal | None = None
    fwd_eod_bps: Decimal | None = None
    fwd_1m_bar_ts_utc: datetime | None = None
    fwd_5m_bar_ts_utc: datetime | None = None
    fwd_15m_bar_ts_utc: datetime | None = None
    fwd_60m_bar_ts_utc: datetime | None = None
    fwd_eod_bar_ts_utc: datetime | None = None
    rth_clamped_1m: bool = False
    rth_clamped_5m: bool = False
    rth_clamped_15m: bool = False
    rth_clamped_60m: bool = False
    rth_clamped_eod: bool = False
    horizon_shortfall: tuple[str, ...] = ()
    eod_shortfall: bool = False
    # Pre-alert -5m..-1m leakage baseline (strictly bar_ts < alert_ts, same ET date)
    pre_5m_bps: Decimal | None = None
    pre_1m_bps: Decimal | None = None
    pre_alert_runup_bps: Decimal | None = None
    pre_alert_bar_count: int = 0
    # Path excursion metrics across strictly causal forward bars (alert_ts, rth_close]
    mfe_bps: Decimal | None = None
    mae_bps: Decimal | None = None
    time_to_mfe_sec: Decimal | None = None
    time_to_mae_sec: Decimal | None = None
    # Counterfactual Rule-612 stop-out & 4-tier progressive R-lock exit (immutable risk.py)
    rule612_initial_stop: Decimal | None = None
    rule612_stopped_out: bool | None = None
    rule612_survival: bool | None = None
    counterfactual_exit_reason: CounterfactualExitReason | None = None
    counterfactual_exit_price: Decimal | None = None
    counterfactual_exit_ts_utc: datetime | None = None
    counterfactual_max_r_lock_tier: int | None = None
    counterfactual_gross_return_bps: Decimal | None = None
    counterfactual_net_return_bps: Decimal | None = None
    # Huang-Stoll spread decomposition (`effective == realized + price_impact`)
    effective_spread_bps: Decimal | None = None
    realized_spread_bps: Decimal | None = None
    price_impact_bps: Decimal | None = None
    huang_stoll_horizon: HorizonLabel | None = None
    # Net returns & TCA shortfall
    tca_shortfall_bps: Decimal | None = None
    net_1m_bps: Decimal | None = None
    net_5m_bps: Decimal | None = None
    net_15m_bps: Decimal | None = None
    net_60m_bps: Decimal | None = None
    net_eod_bps: Decimal | None = None
    net_return_bps: Decimal | None = None
    # Alpha decay half-life (seconds from peak MFE to <= 50% close decay)
    alpha_half_life_sec: Decimal | None = None
    order_eligible: Literal[False] = False


class SipHorizonStats(BaseModel):
    """Exact Decimal cohort metrics for a single forward horizon."""

    model_config = ConfigDict(extra="forbid", frozen=True, revalidate_instances="always")

    horizon_minutes: HorizonMinutes | Literal[0]
    horizon_label: HorizonLabel = "+5m"
    n_graded: int
    n_wins: int
    n_losses: int
    gross_profit_bps: Decimal
    gross_loss_bps: Decimal
    mean_bps: Decimal | None
    profit_factor: Decimal | None

    @model_validator(mode="before")
    @classmethod
    def _derive_and_verify_horizon_label(cls, data: Any) -> Any:
        # R13 #8 + R14 #9: Always snapshot all fields ONCE into a plain dict (even for existing
        # instances produced via model_copy) so revalidate_instances='always' rechecks every field!
        if isinstance(data, Mapping):
            snapshot: dict[str, Any] = dict(data)
        else:
            _missing = object()
            snapshot = {}
            for f in cls.model_fields:
                val = getattr(data, f, _missing)
                if val is not _missing:
                    snapshot[f] = val
            if "horizon_minutes" not in snapshot:
                raise ValueError(
                    f"SipHorizonStats input must be a mapping or object with horizon_minutes, "
                    f"got {type(data).__name__}"
                )
        hm = snapshot.get("horizon_minutes")
        if isinstance(hm, bool) or not isinstance(hm, int):
            raise ValueError(
                f"horizon_minutes must be an exact integer in (0, 1, 5, 15, 60), "
                f"got {type(hm).__name__} {hm!r}"
            )
        if hm not in (0, 1, 5, 15, 60):
            raise ValueError(f"horizon_minutes must be one of (0, 1, 5, 15, 60), got {hm!r}")
        expected = "+EOD" if hm == 0 else f"+{hm}m"
        explicit = snapshot.get("horizon_label")
        if explicit is None:
            snapshot["horizon_label"] = expected
            return snapshot
        if explicit != expected:
            raise ValueError(
                f"horizon_label {explicit!r} disagrees with horizon_minutes={hm!r} "
                f"(expected {expected!r})"
            )
        return snapshot


class SipCohortSummary(BaseModel):
    """Aggregated exact-Decimal SIP forward outcome summary across +1m/+5m/+15m/+60m/+EOD."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    mode: PreGateMode
    n_total: int
    n_right_censored: int
    n_horizon_shortfall: int = 0
    horizon_1m: SipHorizonStats | None = None
    horizon_5m: SipHorizonStats
    horizon_15m: SipHorizonStats
    horizon_60m: SipHorizonStats
    horizon_eod: SipHorizonStats | None = None
    mean_mfe_bps: Decimal | None = None
    mean_mae_bps: Decimal | None = None
    mean_net_expectancy_bps: Decimal | None = None
    net_profit_factor: Decimal | None = None
    rule612_survival_rate: Decimal | None = None
    mean_tca_shortfall_bps: Decimal | None = None
    mean_effective_spread_bps: Decimal | None = None
    mean_realized_spread_bps: Decimal | None = None
    mean_price_impact_bps: Decimal | None = None
    median_alpha_half_life_sec: Decimal | None = None
    order_eligible: Literal[False] = False


def compute_exact_decimal_return_bps(
    entry_price: Decimal,
    exit_price: Decimal,
    *,
    side: AlertSide = "LONG",
) -> Decimal:
    """Compute exact Decimal directional return in basis points."""
    entry = _ensure_positive_decimal(entry_price, field_name="entry_price")
    exit_px = _ensure_positive_decimal(exit_price, field_name="exit_price")
    raw_bps = ((exit_px - entry) / entry) * BPS_MULTIPLIER
    return -raw_bps if side == "SHORT" else raw_bps


def compute_decimal_profit_factor(returns_bps: Sequence[Decimal | None]) -> Decimal | None:
    """Compute exact Decimal `sum(positive_bps) / abs(sum(negative_bps))`.

    Returns `None` when `gross_loss == 0` (including empty or all-winning cohorts) —
    never returns `inf` or `NaN`.
    """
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


def compute_huang_stoll_decomposition(
    *,
    entry_price: Decimal,
    post_mid_price: Decimal,
    entry_spread_bps: Decimal,
    side: AlertSide = "LONG",
    benchmark_horizon: HorizonLabel = "+5m",
) -> HuangStollDecomposition:
    """Compute exact Decimal Huang-Stoll spread decomposition.

    Uses an unrounded exact Decimal context wide enough that
    `realized_spread_bps + price_impact_bps == effective_spread_bps` holds exactly.
    """
    effective = _ensure_nonneg_decimal(entry_spread_bps, field_name="entry_spread_bps")
    price_impact = TWO_DECIMAL * compute_exact_decimal_return_bps(
        entry_price, post_mid_price, side=side
    )
    # Widen precision dynamically so subtraction never rounds either operand under active context.
    eff_t = effective.as_tuple()
    imp_t = price_impact.as_tuple()
    eff_exp = int(eff_t.exponent) if isinstance(eff_t.exponent, int) else 0
    imp_exp = int(imp_t.exponent) if isinstance(imp_t.exponent, int) else 0
    hi_exp = max(eff_exp + len(eff_t.digits), imp_exp + len(imp_t.digits))
    lo_exp = min(eff_exp, imp_exp)
    needed_prec = max(64, (hi_exp - lo_exp) + 16)
    with localcontext() as ctx:
        ctx.prec = needed_prec
        realized = effective - price_impact
        # Verify exact algebraic identity under full exact precision
        if realized + price_impact != effective:
            raise ArithmeticError("Huang-Stoll Decimal identity rounding drift detected")
    return HuangStollDecomposition(
        effective_spread_bps=effective,
        realized_spread_bps=realized,
        price_impact_bps=price_impact,
        benchmark_horizon=benchmark_horizon,
    )


def _mean_decimal(values: Sequence[Decimal | None]) -> Decimal | None:
    clean = [v for v in values if v is not None]
    if not clean:
        return None
    return sum(clean, ZERO_DECIMAL) / Decimal(len(clean))


def _median_decimal(values: Sequence[Decimal | None]) -> Decimal | None:
    clean = sorted(v for v in values if v is not None)
    if not clean:
        return None
    mid = len(clean) // 2
    if len(clean) % 2 == 1:
        return clean[mid]
    return (clean[mid - 1] + clean[mid]) / TWO_DECIMAL


def _select_causal_horizon_bar(
    *,
    alert_ts_utc: datetime,
    rth_close_utc: datetime,
    horizon_minutes: HorizonMinutes,
    sorted_bar_ts: Sequence[datetime],
    sorted_bars: Sequence[SipBar],
) -> tuple[SipBar | None, bool, bool]:
    """Select the latest bar strictly after `alert_ts_utc` within 60s of `effective_target`."""
    raw_target = alert_ts_utc + timedelta(minutes=horizon_minutes)
    clamped = raw_target > rth_close_utc or alert_ts_utc >= rth_close_utc
    effective_target = min(raw_target, rth_close_utc)

    if alert_ts_utc >= rth_close_utc:
        return None, True, True

    idx = bisect_right(sorted_bar_ts, effective_target) - 1
    if idx < 0:
        return None, clamped, True

    candidate = sorted_bars[idx]
    if candidate.bar_ts_utc <= alert_ts_utc:
        return None, clamped, True

    if candidate.bar_ts_utc < effective_target - HORIZON_BAR_SPACING_TOLERANCE:
        return None, clamped, True

    return candidate, clamped, False


def _select_causal_eod_bar(
    *,
    alert_ts_utc: datetime,
    rth_close_utc: datetime,
    sorted_bar_ts: Sequence[datetime],
    sorted_bars: Sequence[SipBar],
) -> tuple[SipBar | None, bool, bool]:
    """Select strictly causal bar reaching within 60s of `rth_close_utc` (XNYS close) for +EOD."""
    if alert_ts_utc >= rth_close_utc:
        return None, True, True

    idx = bisect_right(sorted_bar_ts, rth_close_utc) - 1
    if idx < 0:
        return None, False, True

    candidate = sorted_bars[idx]
    if candidate.bar_ts_utc <= alert_ts_utc:
        return None, False, True

    if candidate.bar_ts_utc < rth_close_utc - HORIZON_BAR_SPACING_TOLERANCE:
        return None, False, True

    return candidate, False, False


def _collect_causal_forward_bars(
    *,
    alert_ts_utc: datetime,
    rth_close_utc: datetime,
    sorted_bar_ts: Sequence[datetime],
    sorted_bars: Sequence[SipBar],
) -> list[SipBar]:
    """Return all bars strictly satisfying `alert_ts_utc < bar_ts_utc <= rth_close_utc`."""
    if alert_ts_utc >= rth_close_utc or not sorted_bars:
        return []
    start_idx = bisect_right(sorted_bar_ts, alert_ts_utc)
    end_idx = bisect_right(sorted_bar_ts, rth_close_utc)
    if start_idx >= end_idx:
        return []
    return list(sorted_bars[start_idx:end_idx])


def _compute_pre_alert_leakage(
    *,
    alert: SipAlertEvent,
    alert_et_date: date,
    sorted_bar_ts: Sequence[datetime],
    sorted_bars: Sequence[SipBar],
) -> tuple[Decimal | None, Decimal | None, Decimal | None, int, Decimal | None]:
    """Compute strict pre-alert (-5m..-1m) leakage baseline and observed entry spread.

    Strictly inspects bars with `bar_ts_utc < alert_ts_utc` on the same ET date (and
    accepts `spread_bps` from `bar_ts_utc <= alert_ts_utc` only, never future bars).
    """
    window_start = alert.alert_ts_utc - PRE_ALERT_LOOKBACK
    lo_idx = bisect_left(sorted_bar_ts, window_start)
    hi_idx = bisect_left(sorted_bar_ts, alert.alert_ts_utc)
    pre_bars = [
        b
        for b in sorted_bars[lo_idx:hi_idx]
        if b.bar_ts_utc.astimezone(NY_TZ).date() == alert_et_date
    ]

    # Entry spread strictly from alert metadata or exact alert-instant bar (bar_ts == alert_ts).
    # Pre-alert bars (`bar_ts < alert_ts`) NEVER leak into forward economics, TCA, or Huang-Stoll.
    observed_spread: Decimal | None = alert.entry_spread_bps
    if observed_spread is None:
        eq_lo = bisect_left(sorted_bar_ts, alert.alert_ts_utc)
        eq_hi = bisect_right(sorted_bar_ts, alert.alert_ts_utc)
        for b in reversed(sorted_bars[eq_lo:eq_hi]):
            if b.spread_bps is not None:
                observed_spread = b.spread_bps
                break

    if not pre_bars:
        return None, None, None, 0, observed_spread

    def _nearest_pre_bar(target: datetime) -> SipBar | None:
        best: SipBar | None = None
        best_dist: timedelta | None = None
        for b in pre_bars:
            dist = abs(b.bar_ts_utc - target)
            if dist <= HORIZON_BAR_SPACING_TOLERANCE and (best_dist is None or dist < best_dist):
                best = b
                best_dist = dist
        return best

    bar_m5 = _nearest_pre_bar(alert.alert_ts_utc - timedelta(minutes=5))
    bar_m1 = _nearest_pre_bar(alert.alert_ts_utc - timedelta(minutes=1))
    pre_5m_bps = (
        compute_exact_decimal_return_bps(bar_m5.close, alert.entry_price, side=alert.side)
        if bar_m5 is not None
        else None
    )
    pre_1m_bps = (
        compute_exact_decimal_return_bps(bar_m1.close, alert.entry_price, side=alert.side)
        if bar_m1 is not None
        else None
    )
    pre_runup_bps = compute_exact_decimal_return_bps(
        pre_bars[0].effective_open, alert.entry_price, side=alert.side
    )
    return pre_5m_bps, pre_1m_bps, pre_runup_bps, len(pre_bars), observed_spread


def _round_trip_cost_bps(
    *,
    entry_spread_bps: Decimal | None,
    exit_spread_bps: Decimal | None,
    cost_bps_per_side: Decimal,
) -> Decimal | None:
    has_cost = (
        entry_spread_bps is not None
        or exit_spread_bps is not None
        or cost_bps_per_side > ZERO_DECIMAL
    )
    if not has_cost:
        return None
    entry_half = (entry_spread_bps / TWO_DECIMAL) if entry_spread_bps is not None else ZERO_DECIMAL
    exit_half = exit_spread_bps / TWO_DECIMAL if exit_spread_bps is not None else entry_half
    return entry_half + exit_half + (TWO_DECIMAL * cost_bps_per_side)


def simulate_counterfactual_rule612_exit(
    *,
    alert: SipAlertEvent,
    causal_bars: Sequence[SipBar],
    entry_spread_bps: Decimal | None = None,
    rth_close_utc: datetime | None = None,
    mode: PreGateMode | None = None,
) -> CounterfactualRule612Exit:
    """Simulate counterfactual Rule-612 stop-out & 4-tier R-lock exit via immutable risk.py."""
    # P1-5: Unconditionally ban sealed holdout 2026-10-02..2026-10-15 (and enforce mode when given).
    if mode is not None:
        assert_sip_timestamp_allowed(
            alert.alert_ts_utc, mode=mode, context=f"simulator_alert:{alert.case_id}"
        )
    elif is_sealed_holdout_timestamp(alert.alert_ts_utc):
        raise SipHoldoutViolationError(
            f"SEALED_HOLDOUT_VIOLATION: simulator_alert:{alert.case_id} "
            f"{alert.alert_ts_utc.isoformat()} falls inside sealed holdout 2026-10-02..2026-10-15"
        )
    profile = get_session_protection_profile(alert.session)
    eff_cap = min(_risk.MAX_STOP_LOSS_PCT, profile.initial_max_loss_pct)
    initial_stop = _risk.compute_capped_stop_price(
        alert.entry_price,
        alert.side,
        max_loss_pct=eff_cap,
    )
    canonical_rth_close = compute_et_rth_close_utc(alert.alert_ts_utc)
    eff_rth_close = (
        min(_ensure_utc(rth_close_utc, field_name="rth_close_utc"), canonical_rth_close)
        if rth_close_utc is not None
        else canonical_rth_close
    )
    target_sym = alert.symbol.strip().upper()
    for b in causal_bars:
        if mode is not None:
            assert_sip_timestamp_allowed(
                b.bar_ts_utc, mode=mode, context=f"simulator_bar:{b.symbol}"
            )
        elif is_sealed_holdout_timestamp(b.bar_ts_utc):
            raise SipHoldoutViolationError(
                f"SEALED_HOLDOUT_VIOLATION: simulator_bar:{b.symbol} "
                f"{b.bar_ts_utc.isoformat()} falls inside sealed holdout 2026-10-02..2026-10-15"
            )
    # Clamp strictly to matching symbol and (alert_ts_utc, eff_rth_close] even on direct calls.
    clamped_bars = sorted(
        (
            b
            for b in causal_bars
            if b.symbol.strip().upper() == target_sym
            and alert.alert_ts_utc < b.bar_ts_utc <= eff_rth_close
        ),
        key=lambda b: b.bar_ts_utc,
    )
    if not clamped_bars:
        return CounterfactualRule612Exit(
            rule612_initial_stop=initial_stop,
            rule612_stopped_out=False,
            rule612_survival=None,
            exit_reason="NO_BARS",
            exit_price=None,
            exit_ts_utc=None,
            max_r_lock_tier=0,
            final_stop_price=initial_stop,
            gross_return_bps=None,
            net_return_bps=None,
        )
    r_lock_tiers = R_LOCK_TIER_PRESETS[alert.r_lock_preset]
    current_stop = initial_stop
    favorable_extreme = alert.entry_price
    max_tier = 0
    is_long = alert.side == "LONG"

    stopped = False
    stopped_on_initial = False
    exit_reason: CounterfactualExitReason = "TRUNCATED_INCOMPLETE"
    exit_price: Decimal | None = None
    exit_ts: datetime | None = None
    exit_bar: SipBar | None = None

    for bar in clamped_bars:
        bar_open = bar.effective_open
        bar_high = bar.effective_high
        bar_low = bar.effective_low
        # Conservative intra-bar ordering: adverse touch evaluated before favorable ratchet.
        hit_stop = (bar_low <= current_stop) if is_long else (bar_high >= current_stop)
        if hit_stop:
            stopped = True
            exit_price = min(bar_open, current_stop) if is_long else max(bar_open, current_stop)
            exit_ts = bar.bar_ts_utc
            exit_bar = bar
            if max_tier == 0:
                stopped_on_initial = True
                exit_reason = "RULE_612_STOP"
            else:
                exit_reason = "R_LOCK_TRAIL_STOP"
            break

        favorable_extreme = (
            max(favorable_extreme, bar_high) if is_long else min(favorable_extreme, bar_low)
        )
        new_stop, tier, _eff_trail = compute_progressive_trailing_stop(
            entry_price=alert.entry_price,
            side=alert.side,
            favorable_extreme=favorable_extreme,
            current_stop=current_stop,
            profile=profile,
            cost_bps_per_side=alert.cost_bps_per_side,
            natr_pct=alert.natr_pct,
            initial_stop=initial_stop,
            r_lock_tiers=r_lock_tiers,
        )
        current_stop = new_stop
        if tier > max_tier:
            max_tier = tier
        # PR #411 review: Check the closing leg against the newly ratcheted stop.
        # Even under adverse-first ordering, moving from the bar's favorable extreme to
        # bar.close necessarily crosses current_stop when close finishes beyond it.
        closing_hit = (bar.close <= current_stop) if is_long else (bar.close >= current_stop)
        if closing_hit:
            stopped = True
            exit_price = current_stop
            exit_ts = bar.bar_ts_utc
            exit_bar = bar
            if max_tier == 0:
                stopped_on_initial = True
                exit_reason = "RULE_612_STOP"
            else:
                exit_reason = "R_LOCK_TRAIL_STOP"
            break

    if not stopped:
        last_bar = clamped_bars[-1]
        # P1-5 + R8 #4: Effective observation cutoff MUST reach canonical 16:00 ET close before
        # applying final-bar spacing tolerance (prevents 15:59:30 ET cutoff masquerading as EOD).
        if (
            eff_rth_close >= canonical_rth_close
            and canonical_rth_close - HORIZON_BAR_SPACING_TOLERANCE
            <= last_bar.bar_ts_utc
            <= canonical_rth_close
        ):
            exit_reason = "EOD_CLOSE"
            exit_price = last_bar.close
            exit_ts = last_bar.bar_ts_utc
            exit_bar = last_bar
        else:
            # Feed truncated before 16:00 ET without triggering a stop: do NOT grade as EOD_CLOSE!
            return CounterfactualRule612Exit(
                rule612_initial_stop=initial_stop,
                rule612_stopped_out=False,
                rule612_survival=None,
                exit_reason="TRUNCATED_INCOMPLETE",
                exit_price=None,
                exit_ts_utc=None,
                max_r_lock_tier=max_tier,
                final_stop_price=current_stop,
                gross_return_bps=None,
                net_return_bps=None,
            )

    if exit_price is None or exit_bar is None:
        raise RuntimeError("Missing counterfactual exit state")
    gross_bps = compute_exact_decimal_return_bps(alert.entry_price, exit_price, side=alert.side)
    rt_cost = _round_trip_cost_bps(
        entry_spread_bps=entry_spread_bps,
        exit_spread_bps=exit_bar.spread_bps,
        cost_bps_per_side=alert.cost_bps_per_side,
    )
    net_bps = (gross_bps - rt_cost) if rt_cost is not None else gross_bps

    return CounterfactualRule612Exit(
        rule612_initial_stop=initial_stop,
        rule612_stopped_out=stopped_on_initial,
        rule612_survival=not stopped_on_initial,
        exit_reason=exit_reason,
        exit_price=exit_price,
        exit_ts_utc=exit_ts,
        max_r_lock_tier=max_tier,
        final_stop_price=current_stop,
        gross_return_bps=gross_bps,
        net_return_bps=net_bps,
    )


def _compute_excursions_and_half_life(
    *,
    alert: SipAlertEvent,
    causal_bars: Sequence[SipBar],
) -> tuple[Decimal | None, Decimal | None, Decimal | None, Decimal | None, Decimal | None]:
    """Compute exact Decimal MFE/MAE bps, elapsed times, and post-peak alpha half-life."""
    if not causal_bars:
        return None, None, None, None, None

    is_long = alert.side == "LONG"
    best_mfe: Decimal | None = None
    best_mfe_ts: datetime | None = None
    worst_mae: Decimal | None = None
    worst_mae_ts: datetime | None = None

    for bar in causal_bars:
        fav_px = bar.effective_high if is_long else bar.effective_low
        adv_px = bar.effective_low if is_long else bar.effective_high
        fav_bps = max(
            ZERO_DECIMAL,
            compute_exact_decimal_return_bps(alert.entry_price, fav_px, side=alert.side),
        )
        adv_bps = min(
            ZERO_DECIMAL,
            compute_exact_decimal_return_bps(alert.entry_price, adv_px, side=alert.side),
        )
        if best_mfe is None or fav_bps > best_mfe:
            best_mfe = fav_bps
            best_mfe_ts = bar.bar_ts_utc
        if worst_mae is None or adv_bps < worst_mae:
            worst_mae = adv_bps
            worst_mae_ts = bar.bar_ts_utc

    time_to_mfe = (
        _decimal_elapsed_seconds(alert.alert_ts_utc, best_mfe_ts)
        if best_mfe_ts is not None
        else None
    )
    time_to_mae = (
        _decimal_elapsed_seconds(alert.alert_ts_utc, worst_mae_ts)
        if worst_mae_ts is not None
        else None
    )

    alpha_half_life_sec: Decimal | None = None
    if best_mfe is not None and best_mfe > ZERO_DECIMAL and best_mfe_ts is not None:
        half_target = best_mfe / TWO_DECIMAL
        for bar in causal_bars:
            if bar.bar_ts_utc <= best_mfe_ts:
                continue
            close_bps = compute_exact_decimal_return_bps(
                alert.entry_price, bar.close, side=alert.side
            )
            if close_bps <= half_target:
                alpha_half_life_sec = _decimal_elapsed_seconds(best_mfe_ts, bar.bar_ts_utc)
                break

    return best_mfe, worst_mae, time_to_mfe, time_to_mae, alpha_half_life_sec


def grade_sip_forward_outcomes(
    alerts: Sequence[SipAlertEvent],
    bars: Sequence[SipBar],
    *,
    mode: PreGateMode = "prewall_pit",
) -> tuple[tuple[SipForwardOutcome, ...], SipCohortSummary]:
    """Grade alerts against SIP bars with strict causality, XNYS RTH close clamp, and PIT seal."""
    if mode not in ("prewall_pit", "prospective_paper"):
        raise ValueError(f"Unsupported SIP grader mode: {mode!r}")

    # Validate EVERY bar against holdout/mode first (fail-closed even on unused symbols!).
    bars_by_symbol: dict[str, list[SipBar]] = defaultdict(list)
    for bar in bars:
        assert_sip_timestamp_allowed(bar.bar_ts_utc, mode=mode, context=f"bar:{bar.symbol}")
        bars_by_symbol[bar.symbol].append(bar)

    indexed_bars: dict[str, tuple[list[datetime], list[SipBar]]] = {}
    for sym, sym_bars in bars_by_symbol.items():
        ordered = sorted(sym_bars, key=lambda b: b.bar_ts_utc)
        indexed_bars[sym] = ([b.bar_ts_utc for b in ordered], ordered)

    outcomes: list[SipForwardOutcome] = []
    for alert in alerts:
        assert_sip_timestamp_allowed(
            alert.alert_ts_utc, mode=mode, context=f"alert:{alert.case_id}"
        )
        rth_close_utc = compute_et_rth_close_utc(alert.alert_ts_utc)
        alert_et_date = alert.alert_ts_utc.astimezone(NY_TZ).date()

        # Pre-wall right-censor after 2026-09-24 (no uncensored forward outcomes).
        if mode == "prewall_pit" and alert_et_date > PREWALL_RIGHT_CENSOR_DATE:
            outcomes.append(
                SipForwardOutcome(
                    case_id=alert.case_id,
                    symbol=alert.symbol,
                    alert_ts_utc=alert.alert_ts_utc,
                    rth_close_utc=rth_close_utc,
                    side=alert.side,
                    entry_price=alert.entry_price,
                    right_censored=True,
                )
            )
            continue

        ts_list, sym_bars = indexed_bars.get(alert.symbol, ([], []))

        pre_5m_bps, pre_1m_bps, pre_runup_bps, pre_count, entry_spread_bps = (
            _compute_pre_alert_leakage(
                alert=alert,
                alert_et_date=alert_et_date,
                sorted_bar_ts=ts_list,
                sorted_bars=sym_bars,
            )
        )

        bar_1m, clamped_1m, _ = _select_causal_horizon_bar(
            alert_ts_utc=alert.alert_ts_utc,
            rth_close_utc=rth_close_utc,
            horizon_minutes=1,
            sorted_bar_ts=ts_list,
            sorted_bars=sym_bars,
        )
        bar_5m, clamped_5m, shortfall_5m = _select_causal_horizon_bar(
            alert_ts_utc=alert.alert_ts_utc,
            rth_close_utc=rth_close_utc,
            horizon_minutes=5,
            sorted_bar_ts=ts_list,
            sorted_bars=sym_bars,
        )
        bar_15m, clamped_15m, shortfall_15m = _select_causal_horizon_bar(
            alert_ts_utc=alert.alert_ts_utc,
            rth_close_utc=rth_close_utc,
            horizon_minutes=15,
            sorted_bar_ts=ts_list,
            sorted_bars=sym_bars,
        )
        bar_60m, clamped_60m, shortfall_60m = _select_causal_horizon_bar(
            alert_ts_utc=alert.alert_ts_utc,
            rth_close_utc=rth_close_utc,
            horizon_minutes=60,
            sorted_bar_ts=ts_list,
            sorted_bars=sym_bars,
        )
        bar_eod, clamped_eod, shortfall_eod = _select_causal_eod_bar(
            alert_ts_utc=alert.alert_ts_utc,
            rth_close_utc=rth_close_utc,
            sorted_bar_ts=ts_list,
            sorted_bars=sym_bars,
        )

        shortfalls: list[str] = []
        if shortfall_5m:
            shortfalls.append("+5m")
        if shortfall_15m:
            shortfalls.append("+15m")
        if shortfall_60m:
            shortfalls.append("+60m")

        causal_bars = _collect_causal_forward_bars(
            alert_ts_utc=alert.alert_ts_utc,
            rth_close_utc=rth_close_utc,
            sorted_bar_ts=ts_list,
            sorted_bars=sym_bars,
        )
        mfe_bps, mae_bps, time_to_mfe_sec, time_to_mae_sec, alpha_half_life_sec = (
            _compute_excursions_and_half_life(alert=alert, causal_bars=causal_bars)
        )
        cf_exit = simulate_counterfactual_rule612_exit(
            alert=alert,
            causal_bars=causal_bars,
            entry_spread_bps=entry_spread_bps,
            rth_close_utc=rth_close_utc,
            mode=mode,
        )

        fwd_1m = (
            compute_exact_decimal_return_bps(alert.entry_price, bar_1m.close, side=alert.side)
            if bar_1m is not None
            else None
        )
        fwd_5m = (
            compute_exact_decimal_return_bps(alert.entry_price, bar_5m.close, side=alert.side)
            if bar_5m is not None
            else None
        )
        fwd_15m = (
            compute_exact_decimal_return_bps(alert.entry_price, bar_15m.close, side=alert.side)
            if bar_15m is not None
            else None
        )
        fwd_60m = (
            compute_exact_decimal_return_bps(alert.entry_price, bar_60m.close, side=alert.side)
            if bar_60m is not None
            else None
        )
        fwd_eod = (
            compute_exact_decimal_return_bps(alert.entry_price, bar_eod.close, side=alert.side)
            if bar_eod is not None
            else None
        )

        def _net_for_bar(
            gross: Decimal | None,
            b: SipBar | None,
            *,
            entry_sp: Decimal | None = entry_spread_bps,
            side_cost: Decimal = alert.cost_bps_per_side,
        ) -> Decimal | None:
            if gross is None or b is None:
                return None
            cost = _round_trip_cost_bps(
                entry_spread_bps=entry_sp,
                exit_spread_bps=b.spread_bps,
                cost_bps_per_side=side_cost,
            )
            return (gross - cost) if cost is not None else gross

        hs_decomp: HuangStollDecomposition | None = None
        if entry_spread_bps is not None:
            hs_candidates: tuple[tuple[HorizonLabel, SipBar | None], ...] = (
                ("+5m", bar_5m),
                ("+1m", bar_1m),
                ("+15m", bar_15m),
                ("+EOD", bar_eod),
            )
            for label, ref_bar in hs_candidates:
                if ref_bar is not None:
                    hs_decomp = compute_huang_stoll_decomposition(
                        entry_price=alert.entry_price,
                        post_mid_price=ref_bar.close,
                        entry_spread_bps=entry_spread_bps,
                        side=alert.side,
                        benchmark_horizon=label,
                    )
                    break

        exit_bar_for_tca = next(
            (b for b in causal_bars if b.bar_ts_utc == cf_exit.exit_ts_utc),
            bar_eod,
        )
        tca_shortfall = (
            _round_trip_cost_bps(
                entry_spread_bps=entry_spread_bps,
                exit_spread_bps=exit_bar_for_tca.spread_bps if exit_bar_for_tca else None,
                cost_bps_per_side=alert.cost_bps_per_side,
            )
            if causal_bars
            else None
        )

        outcomes.append(
            SipForwardOutcome(
                case_id=alert.case_id,
                symbol=alert.symbol,
                alert_ts_utc=alert.alert_ts_utc,
                rth_close_utc=rth_close_utc,
                side=alert.side,
                entry_price=alert.entry_price,
                right_censored=False,
                fwd_1m_bps=fwd_1m,
                fwd_5m_bps=fwd_5m,
                fwd_15m_bps=fwd_15m,
                fwd_60m_bps=fwd_60m,
                fwd_eod_bps=fwd_eod,
                fwd_1m_bar_ts_utc=bar_1m.bar_ts_utc if bar_1m is not None else None,
                fwd_5m_bar_ts_utc=bar_5m.bar_ts_utc if bar_5m is not None else None,
                fwd_15m_bar_ts_utc=bar_15m.bar_ts_utc if bar_15m is not None else None,
                fwd_60m_bar_ts_utc=bar_60m.bar_ts_utc if bar_60m is not None else None,
                fwd_eod_bar_ts_utc=bar_eod.bar_ts_utc if bar_eod is not None else None,
                rth_clamped_1m=clamped_1m,
                rth_clamped_5m=clamped_5m,
                rth_clamped_15m=clamped_15m,
                rth_clamped_60m=clamped_60m,
                rth_clamped_eod=clamped_eod,
                horizon_shortfall=tuple(shortfalls),
                eod_shortfall=shortfall_eod,
                pre_5m_bps=pre_5m_bps,
                pre_1m_bps=pre_1m_bps,
                pre_alert_runup_bps=pre_runup_bps,
                pre_alert_bar_count=pre_count,
                mfe_bps=mfe_bps,
                mae_bps=mae_bps,
                time_to_mfe_sec=time_to_mfe_sec,
                time_to_mae_sec=time_to_mae_sec,
                rule612_initial_stop=cf_exit.rule612_initial_stop,
                rule612_stopped_out=(
                    cf_exit.rule612_stopped_out if cf_exit.rule612_survival is not None else None
                ),
                rule612_survival=cf_exit.rule612_survival,
                counterfactual_exit_reason=cf_exit.exit_reason,
                counterfactual_exit_price=cf_exit.exit_price,
                counterfactual_exit_ts_utc=cf_exit.exit_ts_utc,
                counterfactual_max_r_lock_tier=cf_exit.max_r_lock_tier if causal_bars else None,
                counterfactual_gross_return_bps=cf_exit.gross_return_bps,
                counterfactual_net_return_bps=cf_exit.net_return_bps,
                effective_spread_bps=hs_decomp.effective_spread_bps if hs_decomp else None,
                realized_spread_bps=hs_decomp.realized_spread_bps if hs_decomp else None,
                price_impact_bps=hs_decomp.price_impact_bps if hs_decomp else None,
                huang_stoll_horizon=hs_decomp.benchmark_horizon if hs_decomp else None,
                tca_shortfall_bps=tca_shortfall,
                net_1m_bps=_net_for_bar(fwd_1m, bar_1m),
                net_5m_bps=_net_for_bar(fwd_5m, bar_5m),
                net_15m_bps=_net_for_bar(fwd_15m, bar_15m),
                net_60m_bps=_net_for_bar(fwd_60m, bar_60m),
                net_eod_bps=_net_for_bar(fwd_eod, bar_eod),
                net_return_bps=cf_exit.net_return_bps,
                alpha_half_life_sec=alpha_half_life_sec,
            )
        )

    def _build_horizon_stats(
        attr: str,
        horizon_minutes: HorizonMinutes | Literal[0],
        horizon_label: HorizonLabel,
    ) -> SipHorizonStats:
        vals: list[Decimal] = []
        for row in outcomes:
            if row.right_censored:
                continue
            val = getattr(row, attr)
            if val is not None:
                vals.append(val)
        gross_profit = sum((v for v in vals if v > ZERO_DECIMAL), ZERO_DECIMAL)
        gross_loss = sum((-v for v in vals if v < ZERO_DECIMAL), ZERO_DECIMAL)
        mean_bps = (sum(vals, ZERO_DECIMAL) / Decimal(len(vals))) if vals else None
        return SipHorizonStats(
            horizon_minutes=horizon_minutes,
            horizon_label=horizon_label,
            n_graded=len(vals),
            n_wins=sum(1 for v in vals if v > ZERO_DECIMAL),
            n_losses=sum(1 for v in vals if v < ZERO_DECIMAL),
            gross_profit_bps=gross_profit,
            gross_loss_bps=gross_loss,
            mean_bps=mean_bps,
            profit_factor=compute_decimal_profit_factor(vals),
        )

    active_rows = [r for r in outcomes if not r.right_censored]
    survival_vals = [r.rule612_survival for r in active_rows if r.rule612_survival is not None]
    survival_rate = (
        Decimal(sum(1 for s in survival_vals if s)) / Decimal(len(survival_vals))
        if survival_vals
        else None
    )
    net_returns = [r.counterfactual_net_return_bps for r in active_rows]

    summary = SipCohortSummary(
        mode=mode,
        n_total=len(outcomes),
        n_right_censored=sum(1 for r in outcomes if r.right_censored),
        n_horizon_shortfall=sum(
            1 for r in outcomes if (not r.right_censored) and bool(r.horizon_shortfall)
        ),
        horizon_1m=_build_horizon_stats("fwd_1m_bps", 1, "+1m"),
        horizon_5m=_build_horizon_stats("fwd_5m_bps", 5, "+5m"),
        horizon_15m=_build_horizon_stats("fwd_15m_bps", 15, "+15m"),
        horizon_60m=_build_horizon_stats("fwd_60m_bps", 60, "+60m"),
        horizon_eod=_build_horizon_stats("fwd_eod_bps", 0, "+EOD"),
        mean_mfe_bps=_mean_decimal([r.mfe_bps for r in active_rows]),
        mean_mae_bps=_mean_decimal([r.mae_bps for r in active_rows]),
        mean_net_expectancy_bps=_mean_decimal(net_returns),
        net_profit_factor=compute_decimal_profit_factor(net_returns),
        rule612_survival_rate=survival_rate,
        mean_tca_shortfall_bps=_mean_decimal([r.tca_shortfall_bps for r in active_rows]),
        mean_effective_spread_bps=_mean_decimal([r.effective_spread_bps for r in active_rows]),
        mean_realized_spread_bps=_mean_decimal([r.realized_spread_bps for r in active_rows]),
        mean_price_impact_bps=_mean_decimal([r.price_impact_bps for r in active_rows]),
        median_alpha_half_life_sec=_median_decimal([r.alpha_half_life_sec for r in active_rows]),
    )
    return tuple(outcomes), summary


__all__ = [
    "AlertSide",
    "BPS_MULTIPLIER",
    "CounterfactualExitReason",
    "CounterfactualRule612Exit",
    "HORIZON_BAR_SPACING_TOLERANCE",
    "HorizonLabel",
    "HorizonMinutes",
    "HuangStollDecomposition",
    "NY_TZ",
    "PREWALL_RIGHT_CENSOR_DATE",
    "PRE_ALERT_LOOKBACK",
    "RLockPresetName",
    "RTH_CLOSE_HOUR",
    "SipAlertEvent",
    "SipBar",
    "SipCohortSummary",
    "SipForwardOutcome",
    "SipHoldoutViolationError",
    "SipHorizonStats",
    "SipSessionName",
    "assert_sip_timestamp_allowed",
    "compute_decimal_profit_factor",
    "compute_et_rth_close_utc",
    "compute_exact_decimal_return_bps",
    "compute_huang_stoll_decomposition",
    "grade_sip_forward_outcomes",
    "simulate_counterfactual_rule612_exit",
]
