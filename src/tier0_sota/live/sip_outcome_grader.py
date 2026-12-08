"""Strict-Causal SIP Post-Alert Forward Outcome Grader (+5m, +15m, +60m) (Item 717).

Enforces:
- Strict causality: ONLY SIP bars with `bar_ts_utc > alert_ts_utc` (never `>=`).
- `America/New_York` 16:00:00 RTH clamp per alert's ET trading date (handles both EDT/EST
  automatically via `zoneinfo.ZoneInfo("America/New_York")`); bars after 16:00 ET or on
  subsequent trading dates are strictly excluded.
- Exact `Decimal` return (`fwd_5m_bps`, `fwd_15m_bps`, `fwd_60m_bps`) and cohort
  `profit_factor: Decimal | None` (`gross_profit / abs(gross_loss)`, returning `None`
  when `gross_loss == 0`, never `inf` or `NaN`).
- Pre-wall right-censoring (`right_censored=True` for alerts after `2026-09-24` in
  `mode="prewall_pit"`) and unconditional hard rejection (`SipHoldoutViolationError`) of
  any alert or bar timestamp inside the sealed holdout (`2026-10-02 .. 2026-10-15`).
"""

from __future__ import annotations

from bisect import bisect_right
from collections import defaultdict
from collections.abc import Sequence
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal
from typing import Final, Literal
from zoneinfo import ZoneInfo

from pydantic import BaseModel, ConfigDict, Field, field_validator

from tier0_sota.live.alert_pregate import (
    PREWALL_MAX_UTC,
    PreGateMode,
    is_sealed_holdout_timestamp,
)

NY_TZ: Final[ZoneInfo] = ZoneInfo("America/New_York")
RTH_CLOSE_HOUR: Final[int] = 16
PREWALL_RIGHT_CENSOR_DATE: Final[date] = date(2026, 9, 24)
HORIZON_BAR_SPACING_TOLERANCE: Final[timedelta] = timedelta(seconds=60)
BPS_MULTIPLIER: Final[Decimal] = Decimal("10000")
ZERO_DECIMAL: Final[Decimal] = Decimal("0")

AlertSide = Literal["LONG", "SHORT"]
HorizonMinutes = Literal[1, 5, 15, 60]


class SipHoldoutViolationError(ValueError):
    """Fail-closed error raised when any alert or bar touches the Oct 2-15 sealed holdout."""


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


def assert_sip_timestamp_allowed(
    ts_utc: datetime,
    *,
    mode: PreGateMode,
    context: str,
) -> datetime:
    """Reject any Oct 2-15 sealed holdout timestamp in ALL modes; enforce prewall cutoff."""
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
    return utc_dt


def compute_et_rth_close_utc(alert_ts_utc: datetime) -> datetime:
    """Return the `16:00:00 America/New_York` RTH close UTC instant for `alert_ts_utc`'s ET day."""
    utc_dt = _ensure_utc(alert_ts_utc, field_name="alert_ts_utc")
    et_dt = utc_dt.astimezone(NY_TZ)
    rth_close_et = datetime(et_dt.year, et_dt.month, et_dt.day, RTH_CLOSE_HOUR, 0, 0, tzinfo=NY_TZ)
    return rth_close_et.astimezone(UTC)


class SipAlertEvent(BaseModel):
    """Alert event submitted for post-alert SIP forward outcome grading."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    case_id: str = Field(min_length=1)
    symbol: str = Field(min_length=1)
    alert_ts_utc: datetime
    entry_price: Decimal
    side: AlertSide = "LONG"

    @field_validator("alert_ts_utc")
    @classmethod
    def _validate_ts(cls, value: datetime) -> datetime:
        return _ensure_utc(value, field_name="alert_ts_utc")

    @field_validator("entry_price")
    @classmethod
    def _validate_entry_price(cls, value: Decimal) -> Decimal:
        return _ensure_positive_decimal(value, field_name="entry_price")


class SipBar(BaseModel):
    """1m (or finer) SIP market bar used strictly for forward grading (`bar_ts > alert_ts`)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    symbol: str = Field(min_length=1)
    bar_ts_utc: datetime
    close: Decimal

    @field_validator("bar_ts_utc")
    @classmethod
    def _validate_ts(cls, value: datetime) -> datetime:
        return _ensure_utc(value, field_name="bar_ts_utc")

    @field_validator("close")
    @classmethod
    def _validate_close(cls, value: Decimal) -> Decimal:
        return _ensure_positive_decimal(value, field_name="close")


class SipForwardOutcome(BaseModel):
    """Graded strict-causal post-alert forward outcome record."""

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
    fwd_1m_bar_ts_utc: datetime | None = None
    fwd_5m_bar_ts_utc: datetime | None = None
    fwd_15m_bar_ts_utc: datetime | None = None
    fwd_60m_bar_ts_utc: datetime | None = None
    rth_clamped_1m: bool = False
    rth_clamped_5m: bool = False
    rth_clamped_15m: bool = False
    rth_clamped_60m: bool = False
    horizon_shortfall: tuple[str, ...] = ()
    order_eligible: Literal[False] = False


class SipHorizonStats(BaseModel):
    """Exact Decimal cohort metrics for a single forward horizon."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    horizon_minutes: HorizonMinutes
    n_graded: int
    n_wins: int
    n_losses: int
    gross_profit_bps: Decimal
    gross_loss_bps: Decimal
    mean_bps: Decimal | None
    profit_factor: Decimal | None


class SipCohortSummary(BaseModel):
    """Aggregated exact-Decimal SIP forward outcome summary across +5m, +15m, +60m."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    mode: PreGateMode
    n_total: int
    n_right_censored: int
    n_horizon_shortfall: int = 0
    horizon_5m: SipHorizonStats
    horizon_15m: SipHorizonStats
    horizon_60m: SipHorizonStats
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


def _select_causal_horizon_bar(
    *,
    alert_ts_utc: datetime,
    rth_close_utc: datetime,
    horizon_minutes: HorizonMinutes,
    sorted_bar_ts: Sequence[datetime],
    sorted_bars: Sequence[SipBar],
) -> tuple[SipBar | None, bool, bool]:
    """Select the latest bar strictly after `alert_ts_utc` within 60s of `effective_target`.

    Returns `(selected_bar, rth_clamped, horizon_shortfall)`.
    If no strictly causal bar reaches within `HORIZON_BAR_SPACING_TOLERANCE` (60 seconds) of
    `min(alert_ts_utc + delta, rth_close_utc)`, returns `(None, clamped, True)` so truncated
    feeds right-censor missing horizons instead of duplicating an earlier bar.
    """
    raw_target = alert_ts_utc + timedelta(minutes=horizon_minutes)
    clamped = raw_target > rth_close_utc or alert_ts_utc >= rth_close_utc
    effective_target = min(raw_target, rth_close_utc)

    if alert_ts_utc >= rth_close_utc:
        return None, True, True

    # Rightmost bar with bar_ts_utc <= effective_target.
    idx = bisect_right(sorted_bar_ts, effective_target) - 1
    if idx < 0:
        return None, clamped, True

    candidate = sorted_bars[idx]
    # STRICT causality: exclude same-bar (`bar_ts_utc == alert_ts_utc`) and any earlier bar.
    if candidate.bar_ts_utc <= alert_ts_utc:
        return None, clamped, True

    # Truncated-feed guard: bar must reach within one bar-spacing tolerance (60s) of target.
    if candidate.bar_ts_utc < effective_target - HORIZON_BAR_SPACING_TOLERANCE:
        return None, clamped, True

    return candidate, clamped, False


def grade_sip_forward_outcomes(
    alerts: Sequence[SipAlertEvent],
    bars: Sequence[SipBar],
    *,
    mode: PreGateMode = "prewall_pit",
) -> tuple[tuple[SipForwardOutcome, ...], SipCohortSummary]:
    """Grade all alerts against SIP bars with strict causality, ET 16:00 clamp, and PIT seal."""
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

        shortfalls: list[str] = []
        if shortfall_5m:
            shortfalls.append("+5m")
        if shortfall_15m:
            shortfalls.append("+15m")
        if shortfall_60m:
            shortfalls.append("+60m")

        outcomes.append(
            SipForwardOutcome(
                case_id=alert.case_id,
                symbol=alert.symbol,
                alert_ts_utc=alert.alert_ts_utc,
                rth_close_utc=rth_close_utc,
                side=alert.side,
                entry_price=alert.entry_price,
                right_censored=False,
                fwd_1m_bps=(
                    compute_exact_decimal_return_bps(
                        alert.entry_price, bar_1m.close, side=alert.side
                    )
                    if bar_1m is not None
                    else None
                ),
                fwd_5m_bps=(
                    compute_exact_decimal_return_bps(
                        alert.entry_price, bar_5m.close, side=alert.side
                    )
                    if bar_5m is not None
                    else None
                ),
                fwd_15m_bps=(
                    compute_exact_decimal_return_bps(
                        alert.entry_price, bar_15m.close, side=alert.side
                    )
                    if bar_15m is not None
                    else None
                ),
                fwd_60m_bps=(
                    compute_exact_decimal_return_bps(
                        alert.entry_price, bar_60m.close, side=alert.side
                    )
                    if bar_60m is not None
                    else None
                ),
                fwd_1m_bar_ts_utc=bar_1m.bar_ts_utc if bar_1m is not None else None,
                fwd_5m_bar_ts_utc=bar_5m.bar_ts_utc if bar_5m is not None else None,
                fwd_15m_bar_ts_utc=bar_15m.bar_ts_utc if bar_15m is not None else None,
                fwd_60m_bar_ts_utc=bar_60m.bar_ts_utc if bar_60m is not None else None,
                rth_clamped_1m=clamped_1m,
                rth_clamped_5m=clamped_5m,
                rth_clamped_15m=clamped_15m,
                rth_clamped_60m=clamped_60m,
                horizon_shortfall=tuple(shortfalls),
            )
        )

    def _build_horizon_stats(horizon: HorizonMinutes) -> SipHorizonStats:
        attr = f"fwd_{horizon}m_bps"
        vals: list[Decimal] = []
        for row in outcomes:
            if row.right_censored:
                continue
            v = getattr(row, attr)
            if v is not None:
                vals.append(v)
        gross_profit = sum((v for v in vals if v > ZERO_DECIMAL), ZERO_DECIMAL)
        gross_loss = sum((-v for v in vals if v < ZERO_DECIMAL), ZERO_DECIMAL)
        n_wins = sum(1 for v in vals if v > ZERO_DECIMAL)
        n_losses = sum(1 for v in vals if v < ZERO_DECIMAL)
        mean_bps = (sum(vals, ZERO_DECIMAL) / Decimal(len(vals))) if vals else None
        pf = compute_decimal_profit_factor(vals)
        return SipHorizonStats(
            horizon_minutes=horizon,
            n_graded=len(vals),
            n_wins=n_wins,
            n_losses=n_losses,
            gross_profit_bps=gross_profit,
            gross_loss_bps=gross_loss,
            mean_bps=mean_bps,
            profit_factor=pf,
        )

    summary = SipCohortSummary(
        mode=mode,
        n_total=len(outcomes),
        n_right_censored=sum(1 for r in outcomes if r.right_censored),
        n_horizon_shortfall=sum(
            1 for r in outcomes if (not r.right_censored) and bool(r.horizon_shortfall)
        ),
        horizon_5m=_build_horizon_stats(5),
        horizon_15m=_build_horizon_stats(15),
        horizon_60m=_build_horizon_stats(60),
    )
    return tuple(outcomes), summary


__all__ = [
    "AlertSide",
    "BPS_MULTIPLIER",
    "HORIZON_BAR_SPACING_TOLERANCE",
    "HorizonMinutes",
    "NY_TZ",
    "PREWALL_RIGHT_CENSOR_DATE",
    "RTH_CLOSE_HOUR",
    "SipAlertEvent",
    "SipBar",
    "SipCohortSummary",
    "SipForwardOutcome",
    "SipHoldoutViolationError",
    "SipHorizonStats",
    "assert_sip_timestamp_allowed",
    "compute_decimal_profit_factor",
    "compute_et_rth_close_utc",
    "compute_exact_decimal_return_bps",
    "grade_sip_forward_outcomes",
]
