"""Large-Cap Closing-Market-Incentive Auto-Entry Gate for ALPACA_PA2 (PR-1).

Fail-closed, pure-upstream eligibility, sizing, atomic 100% 24/5 protection spec,
Perold TCA attribution, and alert-after-performance bridge for large-cap
closing-incentive movers (``RTH_POWER_HOUR_MOC`` and ``AFTER_HOURS_CATALYST``)
strictly designated to paper lane ``ALPACA_PA2`` (``L2_STRUCTURAL_TREND``).

Custody & safety invariants enforced fail-closed without ``assert``:
- ``paper_only = True``, ``live_execution_enabled = False``, ``l06_hard_locked = True``.
- ``order_eligible = False`` on all emitted telemetry & verdict receipts.
- ``holdout_outcome_reads = 0`` / ``holdout_rows_opened = 0`` (Oct 2-15, 2026 blocked).
- Immutable ``tier0_sota.risk`` kernel verified by SHA-256 and never bypassed.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal, InvalidOperation
from typing import Any, Final, Literal
from zoneinfo import ZoneInfo

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from tier0_sota.discovery import get_xnys_calendar
from tier0_sota.engine import (
    FORBIDDEN_LIVE_IBKR_PORTS,
    classify_us_equity_session_et,
    compute_collared_entry_limit_price,
    compute_collared_limit_price,
    compute_non_noise_min_trail_spec,
    get_session_protection_profile,
    select_pooled_trailing_schedule,
    us_equity_session_bounds_et,
)
from tier0_sota.live.alert_after_manifest import AlertAfterEventInput
from tier0_sota.live.alert_pregate import (
    ALLOWED_PAPER_PORT,
    FORBIDDEN_LIVE_PORTS,
    MAX_ABS_CLOCK_SKEW_SEC,
    MAX_ALERT_AGE_SEC,
    SEALED_HOLDOUT_END_DATE,
    SEALED_HOLDOUT_START_DATE,
    AlertTelemetryPacketV3,
    is_adverse_dilution_sec_flag,
    is_sealed_holdout_timestamp,
)
from tier0_sota.live.ranking_contract import (
    RISK_KERNEL_SHA256,
    SOURCE_FRESHNESS_CEILING_SECONDS,
    compute_tv_alert_event_id,
)
from tier0_sota.live.xs_ranker import classify_h128_advisory_band
from tier0_sota.risk import (
    DAILY_DRAWDOWN_BREAKER_PCT,
    MAX_STOP_LOSS_PCT,
    TICK_DOLLAR,
    compute_capped_stop_price,
    quantize_rule_612,
    size_position_by_risk,
)

ClosingWindow = Literal["RTH_POWER_HOUR_MOC", "AFTER_HOURS_CATALYST"]
Side = Literal["LONG", "SHORT"]
VenueProfile = Literal["ALPACA_PAPER_200", "ALPACA_PAPER_1000"]
AlpacaOrderClass = Literal["BRACKET", "OTO", "COLLARED_EXTENDED_LIMIT"]
ProtectionMode = Literal[
    "NATIVE_BRACKET_STOP",
    "NATIVE_OTO_STOP",
    "COLLARED_STOP_LIMIT_SUPERVISED",
]

DESIGNATED_ACCOUNT: Final[Literal["ALPACA_PA2"]] = "ALPACA_PA2"
DESIGNATED_LANE_ID: Final[Literal["L2_STRUCTURAL_TREND"]] = "L2_STRUCTURAL_TREND"
DESIGNATED_AGGRESSIVENESS_PROFILE: Final[str] = "PA2_BALANCED_META_TREND_LEVERAGE"
DESIGNATED_RISK_PER_TRADE_PCT: Final[Decimal] = Decimal("0.0050")
DESIGNATED_MAX_NOTIONAL_PCT: Final[Decimal] = Decimal("0.35")

MIN_LARGE_CAP_PRICE: Final[Decimal] = Decimal("20.00")
MIN_LARGE_CAP_DOLLAR_VOL: Final[Decimal] = Decimal("100000000")
MAX_LARGE_CAP_SPREAD_BPS: Final[Decimal] = Decimal("18.0")
MAX_H128_ABS_CHANGE_PCT: Final[Decimal] = Decimal("12.0")
MIN_OPPORTUNITY_QUALITY_SCORE: Final[Decimal] = Decimal("65.0")
MIN_CONFIDENCE_SCORE: Final[Decimal] = Decimal("60.0")
MIN_TOD_RVOL: Final[Decimal] = Decimal("1.50")
MAX_GRAND_RANK: Final[int] = 25
POWER_HOUR_LOOKBACK_MINUTES: Final[int] = 60
COMPULSORY_TRIM_LOOKBACK_MINUTES: Final[int] = 10
MIN_MTF_ALIGNED_COUNT: Final[int] = 4
DEFAULT_MIN_NYSE_SESSIONS: Final[int] = 20

_NY_TZ: Final[ZoneInfo] = ZoneInfo("America/New_York")
_EPOCH_UTC: Final[datetime] = datetime(1970, 1, 1, tzinfo=UTC)
_BPS_SCALE: Final[Decimal] = Decimal("10000")
_Q6: Final[Decimal] = Decimal("0.000001")
_Q4: Final[Decimal] = Decimal("0.0001")
_MAX_SAFE_DECIMAL: Final[Decimal] = Decimal("1e18")
_MAX_SCAN_SOURCE_AGE_SECS: Final[Decimal] = Decimal(SOURCE_FRESHNESS_CEILING_SECONDS)
_MAX_ALERT_AGE_DEC: Final[Decimal] = Decimal(str(MAX_ALERT_AGE_SEC))
_MAX_ABS_CLOCK_SKEW_DEC: Final[Decimal] = Decimal(str(MAX_ABS_CLOCK_SKEW_SEC))
_DAILY_DD_FUSE_PCT_POINTS: Final[Decimal] = -(DAILY_DRAWDOWN_BREAKER_PCT * Decimal("100"))
_ALLOWED_ACTIVE_STATUSES: Final[frozenset[str]] = frozenset({"ACTIVE", "T"})
_ALLOWED_PAPER_PORTS: Final[frozenset[int]] = frozenset({0, 443, ALLOWED_PAPER_PORT})
_FORBIDDEN_PORTS: Final[frozenset[int]] = FORBIDDEN_LIVE_PORTS | FORBIDDEN_LIVE_IBKR_PORTS


def _q6(value: Decimal) -> Decimal:
    return value.quantize(_Q6)


def _utc_ns(dt: datetime) -> int:
    delta = dt.astimezone(UTC) - _EPOCH_UTC
    return (delta.days * 86_400 + delta.seconds) * 1_000_000_000 + delta.microseconds * 1_000


def _is_tz_aware(dt: datetime) -> bool:
    return dt.tzinfo is not None and dt.utcoffset() is not None


def _is_safe_decimal_and_float(value: Decimal) -> bool:
    if not value.is_finite() or abs(value) > _MAX_SAFE_DECIMAL:
        return False
    try:
        as_float = float(value)
    except (OverflowError, ValueError):
        return False
    return math.isfinite(as_float)


class ClosingIncentiveCandidateInput(BaseModel):
    """Strict input contract for large-cap closing-incentive ALPACA_PA2 admission."""

    model_config = ConfigDict(strict=True, extra="forbid", allow_inf_nan=False, frozen=True)

    # Identity & timing
    case_id: str
    symbol: str
    side: Side
    as_of_utc: datetime
    filed_at_utc: datetime
    bar_ts_utc: datetime
    bar_timeframe: str = "1m"
    scan_source_age_secs: Decimal
    alert_age_sec: Decimal
    clock_skew_sec: Decimal

    # Custody & lane state
    paper_only: bool
    live_execution_enabled: bool
    l06_hard_locked: bool
    semi_auto_confirmed: bool
    risk_kernel_sha256: str
    pa2_equity_usd: Decimal
    pa2_breaker_latched: bool
    pa2_exit_reserve_intact: bool
    daily_dd_pct: Decimal
    existing_lock_account: str | None
    venue_profile: VenueProfile
    port: int
    coverage_manifest_readable: bool

    # Large-cap liquidity, microstructure & halt checks
    last_price: Decimal
    take_profit_price: Decimal | None = None
    dollar_vol: Decimal
    adv_20_shares: Decimal
    spread_bps: Decimal
    natr_pct: Decimal
    halted: bool
    halt_proximity_flag: bool
    trading_status: str
    ssr_active: bool
    etb_available: bool
    sec_flag: str
    rule612_boundary_crossed: bool
    barstate_isconfirmed: bool

    # Closing-incentive, H128, & AlertTelemetryPacketV3 fields
    grand_rank: int
    opportunity_track: str
    trigger_family: str
    session_bucket: str
    lane: str
    opportunity_quality_score: Decimal
    confidence_score: Decimal
    tod_rvol: Decimal
    daily_change_pct: Decimal
    ret_from_open_pct: Decimal
    vwap_dist_atr: Decimal
    upper_wick_frac: Decimal = Field(ge=Decimal("0"), le=Decimal("1"))
    xs_pct_rank_1m: Decimal = Field(ge=Decimal("0"), le=Decimal("1"))
    xs_rank_jump_3m: Decimal = Field(ge=Decimal("-1"), le=Decimal("1"))
    xs_rank_jump: Decimal = Field(ge=Decimal("-1"), le=Decimal("1"))
    day_event_crowding_count: int = Field(ge=0)
    mtf_aligned_count: int
    mtf_substantiated_count: int
    closed_bar_finality_attested: bool
    closed_bar_source_refs: tuple[str, ...]


class ClosingIncentiveProtectionSpec(BaseModel):
    """Atomic 100%-protected ALPACA_PA2 order and handover specification."""

    model_config = ConfigDict(strict=True, extra="forbid", allow_inf_nan=False, frozen=True)

    account: Literal["ALPACA_PA2"] = DESIGNATED_ACCOUNT
    lane_id: Literal["L2_STRUCTURAL_TREND"] = DESIGNATED_LANE_ID
    closing_window: ClosingWindow
    sized_shares: int = Field(ge=1)
    entry_limit_price: Decimal
    stop_price: Decimal
    take_profit_price: Decimal | None = None
    stop_limit_price: Decimal
    min_trailing_pct: Decimal
    alpaca_order_class: AlpacaOrderClass
    protection_mode: ProtectionMode
    compulsory_trim_1550_guard_active: bool
    rth_to_after_hours_handover_ready: bool
    natively_protected_shares: int = Field(ge=0)
    synthetically_supervised_shares: int = Field(ge=0)
    unprotected_shares_count: Literal[0] = 0


class ClosingIncentiveEligibilityVerdict(BaseModel):
    """Fail-closed eligibility verdict for ALPACA_PA2 closing-incentive entry."""

    model_config = ConfigDict(strict=True, extra="forbid", allow_inf_nan=False, frozen=True)

    schema_version: Literal["tier0.closing-incentive-gate.v1"] = "tier0.closing-incentive-gate.v1"
    admitted: bool
    designated_account: Literal["ALPACA_PA2"] | None
    designated_lane_id: Literal["L2_STRUCTURAL_TREND"] | None
    closing_window: ClosingWindow | None
    h128_advisory_band: str
    rejection_reasons: tuple[str, ...]
    protection_spec: ClosingIncentiveProtectionSpec | None
    paper_only: Literal[True] = True
    live_execution_enabled: Literal[False] = False
    l06_hard_locked: Literal[True] = True
    holdout_outcome_reads: Literal[0] = 0
    order_eligible: Literal[False] = False


class ClosingIncentiveTcaAttribution(BaseModel):
    """Exact Decimal Perold implementation-shortfall attribution."""

    model_config = ConfigDict(strict=True, extra="forbid", allow_inf_nan=False, frozen=True)

    symbol: str = Field(min_length=1)
    side: Side
    account: Literal["ALPACA_PA2"] = DESIGNATED_ACCOUNT
    lane_id: Literal["L2_STRUCTURAL_TREND"] = DESIGNATED_LANE_ID
    filled_qty: int = Field(ge=1)
    decision_price: Decimal
    arrival_price: Decimal
    fill_price: Decimal
    decision_notional_usd: Decimal
    delay_usd: Decimal
    execution_usd: Decimal
    delay_bps: Decimal
    execution_bps: Decimal
    implementation_shortfall_bps: Decimal


class NyseSessionMaturityStatus(BaseModel):
    """XNYS session maturity status for Optuna tuning readiness (1/20 -> 20/20)."""

    model_config = ConfigDict(strict=True, extra="forbid", allow_inf_nan=False, frozen=True)

    nyse_sessions_observed: int = Field(ge=0)
    min_nyse_sessions: int = Field(ge=1)
    maturity_progress: str
    optuna_ready: bool
    optuna_refusal_reasons: tuple[str, ...]
    valid_session_dates: tuple[date, ...]
    rejected_holdout_dates: tuple[date, ...]
    rejected_non_session_dates: tuple[date, ...]
    holdout_rows_opened: Literal[0] = 0


def _fail_verdict(
    *,
    reasons: Sequence[str],
    closing_window: ClosingWindow | None = None,
    h128_advisory_band: str = "UNCLASSIFIED",
) -> ClosingIncentiveEligibilityVerdict:
    dedup = tuple(dict.fromkeys(reasons)) or ("INVALID_OR_MISSING_INPUT",)
    return ClosingIncentiveEligibilityVerdict(
        admitted=False,
        designated_account=None,
        designated_lane_id=None,
        closing_window=closing_window,
        h128_advisory_band=h128_advisory_band,
        rejection_reasons=dedup,
        protection_spec=None,
    )


def evaluate_closing_incentive_pa2_gate(
    candidate: ClosingIncentiveCandidateInput | Mapping[str, Any],
) -> ClosingIncentiveEligibilityVerdict:
    """Evaluate a large-cap closing-incentive candidate fail-closed for ALPACA_PA2."""
    if isinstance(candidate, ClosingIncentiveCandidateInput):
        cand = candidate
    elif isinstance(candidate, Mapping):
        try:
            cand = ClosingIncentiveCandidateInput.model_validate(candidate)
        except ValidationError:
            return _fail_verdict(reasons=("INVALID_OR_MISSING_INPUT",))
    else:
        return _fail_verdict(reasons=("INVALID_OR_MISSING_INPUT",))

    reasons: list[str] = []
    sym = cand.symbol.strip().upper()
    if (
        not sym
        or not cand.case_id.strip()
        or not cand.bar_timeframe.strip()
        or not cand.opportunity_track.strip()
        or not cand.trigger_family.strip()
        or not cand.session_bucket.strip()
        or not cand.lane.strip()
    ):
        reasons.append("INVALID_OR_MISSING_INPUT")

    # 0. Guard every Decimal field against float overflow and Decimal precision overflow.
    decimal_fields: tuple[Decimal, ...] = (
        cand.scan_source_age_secs,
        cand.alert_age_sec,
        cand.clock_skew_sec,
        cand.pa2_equity_usd,
        cand.daily_dd_pct,
        cand.last_price,
        cand.dollar_vol,
        cand.adv_20_shares,
        cand.spread_bps,
        cand.natr_pct,
        cand.opportunity_quality_score,
        cand.confidence_score,
        cand.tod_rvol,
        cand.daily_change_pct,
        cand.ret_from_open_pct,
        cand.vwap_dist_atr,
        cand.upper_wick_frac,
        cand.xs_pct_rank_1m,
        cand.xs_rank_jump_3m,
        cand.xs_rank_jump,
    )
    all_decimals = (
        (*decimal_fields, cand.take_profit_price)
        if cand.take_profit_price is not None
        else decimal_fields
    )
    numeric_overflow = any(not _is_safe_decimal_and_float(val) for val in all_decimals)
    if numeric_overflow:
        reasons.append("OUT_OF_RANGE_FLOAT_OVERFLOW")

    # 1. Custody, paper-only, L06, risk kernel digest, and port locks.
    if cand.paper_only is not True:
        reasons.append("PAPER_ONLY_REQUIRED")
    if cand.live_execution_enabled is not False:
        reasons.append("LIVE_EXECUTION_DISABLED_REQUIRED")
    if cand.l06_hard_locked is not True:
        reasons.append("L06_HARD_LOCK_REQUIRED")
    if cand.semi_auto_confirmed is not False:
        reasons.append("SEMI_AUTO_CONFIRMED_FORBIDDEN")
    if cand.risk_kernel_sha256 != RISK_KERNEL_SHA256:
        reasons.append("RISK_KERNEL_SHA256_MISMATCH")
    if cand.port in _FORBIDDEN_PORTS:
        reasons.append("FORBIDDEN_LIVE_PORT")
    elif cand.port not in _ALLOWED_PAPER_PORTS:
        reasons.append("INVALID_PAPER_PORT")

    # 2. Timestamps, sealed holdout block, causality, freshness & confirmation.
    closing_window: ClosingWindow | None = None
    compulsory_trim_1550_guard_active = False
    if (
        not _is_tz_aware(cand.as_of_utc)
        or not _is_tz_aware(cand.filed_at_utc)
        or not _is_tz_aware(cand.bar_ts_utc)
    ):
        reasons.append("NAIVE_TIMESTAMP_FORBIDDEN")
    else:
        try:
            as_of = cand.as_of_utc.astimezone(UTC)
            filed = cand.filed_at_utc.astimezone(UTC)
            bar_ts = cand.bar_ts_utc.astimezone(UTC)
            as_of_ns = _utc_ns(as_of)
            filed_ns = _utc_ns(filed)
            bar_ts_ns = _utc_ns(bar_ts)
            if as_of_ns < 0 or filed_ns < 0 or bar_ts_ns < 0:
                reasons.append("INVALID_TIMESTAMP")
            else:
                if (
                    is_sealed_holdout_timestamp(as_of)
                    or is_sealed_holdout_timestamp(filed)
                    or is_sealed_holdout_timestamp(bar_ts)
                ):
                    reasons.append("SEALED_HOLDOUT_VIOLATION")
                if bar_ts > as_of or filed > as_of:
                    reasons.append("FUTURE_TIMESTAMP_VIOLATION")

                session_label = classify_us_equity_session_et(as_of_ns)
                as_of_et = as_of.astimezone(_NY_TZ)
                bounds = us_equity_session_bounds_et(as_of_et.date())
                if bounds is None:
                    reasons.append("OUTSIDE_CLOSING_INCENTIVE_WINDOW")
                elif session_label == "RTH":
                    power_hour_start = bounds.regular_close - timedelta(
                        minutes=POWER_HOUR_LOOKBACK_MINUTES
                    )
                    if power_hour_start <= as_of_et < bounds.regular_close:
                        closing_window = "RTH_POWER_HOUR_MOC"
                        trim_guard_start = bounds.regular_close - timedelta(
                            minutes=COMPULSORY_TRIM_LOOKBACK_MINUTES
                        )
                        compulsory_trim_1550_guard_active = as_of_et >= trim_guard_start
                    else:
                        reasons.append("OUTSIDE_CLOSING_INCENTIVE_WINDOW")
                elif session_label == "AFTER_HOURS":
                    if bounds.regular_close <= as_of_et < bounds.post_close:
                        closing_window = "AFTER_HOURS_CATALYST"
                    else:
                        reasons.append("OUTSIDE_CLOSING_INCENTIVE_WINDOW")
                else:
                    reasons.append("OUTSIDE_CLOSING_INCENTIVE_WINDOW")
        except (ValueError, OverflowError):
            reasons.append("INVALID_TIMESTAMP")

    if cand.barstate_isconfirmed is not True:
        reasons.append("UNCONFIRMED_BAR")
    if cand.coverage_manifest_readable is not True:
        reasons.append("COVERAGE_MANIFEST_UNREADABLE")
    if (
        cand.scan_source_age_secs < Decimal("0")
        or cand.scan_source_age_secs > _MAX_SCAN_SOURCE_AGE_SECS
    ):
        reasons.append("STALE_SCAN_SOURCE")
    if cand.alert_age_sec < Decimal("0") or cand.alert_age_sec > _MAX_ALERT_AGE_DEC:
        reasons.append("ALERT_AGE_OUT_OF_BOUNDS")
    if abs(cand.clock_skew_sec) > _MAX_ABS_CLOCK_SKEW_DEC:
        reasons.append("CLOCK_SKEW_OUT_OF_BOUNDS")

    # 3. ALPACA_PA2 lane health, drawdown breaker, and cross-lane symbol lock.
    if cand.pa2_breaker_latched is True:
        reasons.append("PA2_BREAKER_LATCHED")
    if cand.pa2_exit_reserve_intact is not True:
        reasons.append("PA2_EXIT_RESERVE_BREACHED")
    if cand.pa2_equity_usd <= Decimal("0"):
        reasons.append("INVALID_PA2_EQUITY")
    if cand.daily_dd_pct <= _DAILY_DD_FUSE_PCT_POINTS:
        reasons.append("DAILY_DRAWDOWN_FUSE_BREACHED")
    if (
        cand.existing_lock_account is not None
        and cand.existing_lock_account.strip().upper() != DESIGNATED_ACCOUNT
    ):
        reasons.append("CROSS_LANE_SYMBOL_LOCK")

    # 4. Large-cap liquidity, microstructure, halt, SEC, and Rule-612 checks.
    if cand.last_price <= Decimal("0"):
        reasons.append("INVALID_PRICE")
    elif cand.last_price < MIN_LARGE_CAP_PRICE:
        reasons.append("PRICE_BELOW_LARGE_CAP_MIN")
    if cand.dollar_vol < MIN_LARGE_CAP_DOLLAR_VOL:
        reasons.append("DOLLAR_VOL_BELOW_LARGE_CAP_MIN")
    if cand.adv_20_shares <= Decimal("0"):
        reasons.append("INVALID_ADV_20")
    if cand.spread_bps < Decimal("0") or cand.spread_bps > MAX_LARGE_CAP_SPREAD_BPS:
        reasons.append("SPREAD_BPS_TOO_WIDE")
    if cand.natr_pct < Decimal("0"):
        reasons.append("INVALID_NATR")
    if (
        cand.halted is True
        or cand.halt_proximity_flag is True
        or cand.trading_status.strip().upper() not in _ALLOWED_ACTIVE_STATUSES
    ):
        reasons.append("HALT_OR_TRADING_STATUS_BLOCKED")
    if cand.side == "SHORT" and (cand.ssr_active is True or cand.etb_available is not True):
        reasons.append("SHORT_SSR_OR_NOT_ETB")
    if not cand.sec_flag.strip():
        reasons.append("INVALID_SEC_FLAG")
    elif is_adverse_dilution_sec_flag(cand.sec_flag):
        reasons.append("ADVERSE_DILUTION_SEC_FLAG")
    if cand.rule612_boundary_crossed is True:
        reasons.append("RULE612_BOUNDARY_CROSSED")

    # 5. Closing-incentive signal quality, H128 anti-chase collar, and MTF finality.
    if cand.grand_rank < 1 or cand.grand_rank > MAX_GRAND_RANK:
        reasons.append("GRAND_RANK_OUT_OF_RANGE")
    if cand.opportunity_quality_score < MIN_OPPORTUNITY_QUALITY_SCORE:
        reasons.append("OPPORTUNITY_QUALITY_BELOW_MIN")
    if cand.confidence_score < MIN_CONFIDENCE_SCORE:
        reasons.append("CONFIDENCE_SCORE_BELOW_MIN")
    if cand.tod_rvol < MIN_TOD_RVOL:
        reasons.append("TOD_RVOL_BELOW_MIN")
    if abs(cand.daily_change_pct) >= MAX_H128_ABS_CHANGE_PCT:
        reasons.append("H128_DAILY_CHANGE_EXHAUSTED")
    if abs(cand.xs_rank_jump - cand.xs_rank_jump_3m) > Decimal("1e-12"):
        reasons.append("XS_RANK_JUMP_MISMATCH")

    h128_band: str = "UNCLASSIFIED"
    h128_inputs_safe = all(
        _is_safe_decimal_and_float(v)
        for v in (cand.xs_pct_rank_1m, cand.xs_rank_jump_3m, cand.vwap_dist_atr, cand.tod_rvol)
    )
    if h128_inputs_safe:
        try:
            h128_band = classify_h128_advisory_band(
                trigger_family=cand.trigger_family,
                session_bucket=cand.session_bucket,
                xs_pct_rank_1m=float(cand.xs_pct_rank_1m),
                xs_rank_jump_3m=float(cand.xs_rank_jump_3m),
                vwap_dist_atr=float(cand.vwap_dist_atr),
                rvol_at_time=float(cand.tod_rvol),
                day_event_crowding_count=cand.day_event_crowding_count,
            )
            if h128_band == "CLIMAX_CHASE_EXHAUSTION":
                reasons.append("H128_CLIMAX_CHASE_EXHAUSTION")
        except (ValueError, OverflowError):
            reasons.append("OUT_OF_RANGE_FLOAT_OVERFLOW")

    if (
        cand.mtf_substantiated_count < MIN_MTF_ALIGNED_COUNT
        or cand.mtf_aligned_count < MIN_MTF_ALIGNED_COUNT
        or cand.mtf_aligned_count > cand.mtf_substantiated_count
    ):
        reasons.append("MTF_ALIGNMENT_INSUFFICIENT")
    if (
        cand.closed_bar_finality_attested is not True
        or not cand.closed_bar_source_refs
        or any(not ref.strip() for ref in cand.closed_bar_source_refs)
    ):
        reasons.append("CLOSED_BAR_FINALITY_UNATTESTED")

    # Validate take_profit_price before short-circuiting so invalid targets are always surfaced.
    if cand.take_profit_price is not None:
        if cand.take_profit_price <= Decimal("0"):
            reasons.append("INVALID_TAKE_PROFIT_PRICE")
        elif closing_window == "AFTER_HOURS_CATALYST":
            reasons.append("BRACKET_REQUIRES_RTH")

    if reasons or closing_window is None:
        return _fail_verdict(
            reasons=reasons,
            closing_window=closing_window,
            h128_advisory_band=h128_band,
        )

    # 6. Atomic 100%-protected pricing, sizing, and RTH->AFTER_HOURS handover spec.
    try:
        _, schedule_map = select_pooled_trailing_schedule(cand.natr_pct)
        prof_rth = get_session_protection_profile("RTH", schedule_map)
        prof_after = get_session_protection_profile("AFTER_HOURS", schedule_map)
        prof_active = prof_rth if closing_window == "RTH_POWER_HOUR_MOC" else prof_after

        entry_limit_price = compute_collared_entry_limit_price(
            cand.last_price,
            cand.side,
            prof_active.limit_collar_pct,
        )
        loss_cap = min(prof_active.initial_max_loss_pct, MAX_STOP_LOSS_PCT)
        raw_stop = compute_capped_stop_price(
            entry_limit_price,
            cand.side,
            max_loss_pct=loss_cap,
        )
        stop_price = quantize_rule_612(raw_stop, side=cand.side, is_stop=True)

        if stop_price <= Decimal("0"):
            return _fail_verdict(
                reasons=("INVALID_PROTECTION_SPEC",),
                closing_window=closing_window,
                h128_advisory_band=h128_band,
            )
        if cand.side == "LONG" and (
            stop_price >= entry_limit_price
            or (entry_limit_price - stop_price) / entry_limit_price > MAX_STOP_LOSS_PCT
        ):
            return _fail_verdict(
                reasons=("STOP_LOSS_CAP_VIOLATION",),
                closing_window=closing_window,
                h128_advisory_band=h128_band,
            )
        if cand.side == "SHORT" and (
            stop_price <= entry_limit_price
            or (stop_price - entry_limit_price) / entry_limit_price > MAX_STOP_LOSS_PCT
        ):
            return _fail_verdict(
                reasons=("STOP_LOSS_CAP_VIOLATION",),
                closing_window=closing_window,
                h128_advisory_band=h128_band,
            )

        stop_limit_price = compute_collared_limit_price(
            stop_price,
            cand.side,
            prof_after.limit_collar_pct,
        )
        if stop_limit_price <= Decimal("0"):
            return _fail_verdict(
                reasons=("INVALID_PROTECTION_SPEC",),
                closing_window=closing_window,
                h128_advisory_band=h128_band,
            )

        take_profit_out: Decimal | None = None
        alpaca_order_class: AlpacaOrderClass
        protection_mode: ProtectionMode
        if closing_window == "RTH_POWER_HOUR_MOC":
            if cand.take_profit_price is not None:
                tp_q = quantize_rule_612(cand.take_profit_price, side=cand.side, is_stop=False)
                favorable_entry = (
                    tp_q > entry_limit_price if cand.side == "LONG" else tp_q < entry_limit_price
                )
                stop_gap = (tp_q - stop_price) if cand.side == "LONG" else (stop_price - tp_q)
                if not favorable_entry or stop_gap < TICK_DOLLAR:
                    return _fail_verdict(
                        reasons=("INVALID_TAKE_PROFIT_PRICE",),
                        closing_window=closing_window,
                        h128_advisory_band=h128_band,
                    )
                take_profit_out = tp_q
                alpaca_order_class = "BRACKET"
                protection_mode = "NATIVE_BRACKET_STOP"
            else:
                alpaca_order_class = "OTO"
                protection_mode = "NATIVE_OTO_STOP"
        else:
            alpaca_order_class = "COLLARED_EXTENDED_LIMIT"
            protection_mode = "COLLARED_STOP_LIMIT_SUPERVISED"

        sized_shares = size_position_by_risk(
            equity=cand.pa2_equity_usd,
            entry_price=entry_limit_price,
            stop_price=stop_price,
            risk_per_trade_pct=DESIGNATED_RISK_PER_TRADE_PCT,
            max_notional_pct=DESIGNATED_MAX_NOTIONAL_PCT,
        )
        if sized_shares < 1:
            return _fail_verdict(
                reasons=("SIZED_SHARES_ZERO",),
                closing_window=closing_window,
                h128_advisory_band=h128_band,
            )

        trail_spec = compute_non_noise_min_trail_spec(
            symbol=sym,
            entry_price=entry_limit_price,
            side=cand.side,
            session="RTH" if closing_window == "RTH_POWER_HOUR_MOC" else "AFTER_HOURS",
            natr_pct=cand.natr_pct,
            spread_bps=cand.spread_bps,
            archetype=cand.opportunity_track,
            venue_profile=cand.venue_profile,
        )
        min_trailing_pct = Decimal(str(trail_spec["non_noise_min_trail_pct"]))
    except (ValueError, InvalidOperation, OverflowError):
        return _fail_verdict(
            reasons=("OUT_OF_RANGE_FLOAT_OVERFLOW",),
            closing_window=closing_window,
            h128_advisory_band=h128_band,
        )

    natively_protected = sized_shares if closing_window == "RTH_POWER_HOUR_MOC" else 0
    synthetically_supervised = 0 if closing_window == "RTH_POWER_HOUR_MOC" else sized_shares
    if natively_protected + synthetically_supervised != sized_shares:
        return _fail_verdict(
            reasons=("UNPROTECTED_SHARES_VIOLATION",),
            closing_window=closing_window,
            h128_advisory_band=h128_band,
        )

    protection_spec = ClosingIncentiveProtectionSpec(
        closing_window=closing_window,
        sized_shares=sized_shares,
        entry_limit_price=entry_limit_price,
        stop_price=stop_price,
        take_profit_price=take_profit_out,
        stop_limit_price=stop_limit_price,
        min_trailing_pct=min_trailing_pct,
        alpaca_order_class=alpaca_order_class,
        protection_mode=protection_mode,
        compulsory_trim_1550_guard_active=compulsory_trim_1550_guard_active,
        rth_to_after_hours_handover_ready=stop_limit_price > Decimal("0"),
        natively_protected_shares=natively_protected,
        synthetically_supervised_shares=synthetically_supervised,
        unprotected_shares_count=0,
    )
    return ClosingIncentiveEligibilityVerdict(
        admitted=True,
        designated_account=DESIGNATED_ACCOUNT,
        designated_lane_id=DESIGNATED_LANE_ID,
        closing_window=closing_window,
        h128_advisory_band=h128_band,
        rejection_reasons=(),
        protection_spec=protection_spec,
    )


def compute_closing_incentive_tca_attribution(
    *,
    symbol: str,
    side: Side,
    filled_qty: int,
    decision_price: Decimal,
    arrival_price: Decimal,
    fill_price: Decimal,
) -> ClosingIncentiveTcaAttribution:
    """Compute exact Decimal Perold delay_bps, execution_bps, and implementation shortfall."""
    sym = symbol.strip().upper()
    if not sym:
        raise ValueError("symbol must be non-empty")
    if side not in ("LONG", "SHORT"):
        raise ValueError(f"Unsupported side: {side!r}")
    if isinstance(filled_qty, bool) or not isinstance(filled_qty, int) or filled_qty < 1:
        raise ValueError(f"filled_qty must be an integer >= 1, got {filled_qty!r}")

    for name, px in (
        ("decision_price", decision_price),
        ("arrival_price", arrival_price),
        ("fill_price", fill_price),
    ):
        if not isinstance(px, Decimal) or not px.is_finite() or px <= Decimal("0"):
            raise ValueError(f"{name} must be a finite positive Decimal, got {px!r}")

    sign = Decimal("1") if side == "LONG" else Decimal("-1")
    qty_dec = Decimal(filled_qty)
    decision_notional = decision_price * qty_dec
    raw_delay_usd = sign * (arrival_price - decision_price) * qty_dec
    raw_execution_usd = sign * (fill_price - arrival_price) * qty_dec
    delay_usd = _q6(raw_delay_usd)
    execution_usd = _q6(raw_execution_usd)
    delay_bps = _q6((raw_delay_usd / decision_notional) * _BPS_SCALE)
    execution_bps = _q6((raw_execution_usd / decision_notional) * _BPS_SCALE)
    is_bps = delay_bps + execution_bps

    return ClosingIncentiveTcaAttribution(
        symbol=sym,
        side=side,
        filled_qty=filled_qty,
        decision_price=_q6(decision_price),
        arrival_price=_q6(arrival_price),
        fill_price=_q6(fill_price),
        decision_notional_usd=_q6(decision_notional),
        delay_usd=delay_usd,
        execution_usd=execution_usd,
        delay_bps=delay_bps,
        execution_bps=execution_bps,
        implementation_shortfall_bps=is_bps,
    )


def build_closing_incentive_alert_after_event(
    candidate: ClosingIncentiveCandidateInput,
    verdict: ClosingIncentiveEligibilityVerdict,
    *,
    entry_price_ref: Decimal | None = None,
    rule612_stop_ref: Decimal | None = None,
    market_data_feed: str = "alpaca_sip",
    quote_book_state: str = "TWO_SIDED_VALID",
    bar_close_to_scan_ms: int | None = None,
    scan_to_publish_ms: int | None = None,
    publish_to_intake_ms: int | None = None,
    intake_to_submit_ms: int | None = None,
    submit_to_fill_ms: int | None = None,
) -> AlertAfterEventInput:
    """Build an AlertAfterEventInput bridging closing-incentive telemetry to AlertAfterManifest."""
    sym = candidate.symbol.strip().upper()
    if not sym or not candidate.case_id.strip():
        raise ValueError("candidate symbol and case_id must be non-empty")
    if not _is_tz_aware(candidate.filed_at_utc) or not _is_tz_aware(candidate.bar_ts_utc):
        raise ValueError("candidate filed_at_utc and bar_ts_utc must be timezone-aware")

    resolved_entry = (
        entry_price_ref
        if entry_price_ref is not None
        else (
            verdict.protection_spec.entry_limit_price
            if verdict.protection_spec is not None
            else candidate.last_price
        )
    )
    resolved_stop = (
        rule612_stop_ref
        if rule612_stop_ref is not None
        else (verdict.protection_spec.stop_price if verdict.protection_spec is not None else None)
    )

    if resolved_stop is not None and resolved_entry > Decimal("0"):
        rule612_risk_pct = (
            (abs(resolved_entry - resolved_stop) / resolved_entry) * Decimal("100")
        ).quantize(_Q4)
    else:
        rule612_risk_pct = (MAX_STOP_LOSS_PCT * Decimal("100")).quantize(_Q4)

    packet = AlertTelemetryPacketV3(
        case_id=candidate.case_id,
        symbol=sym,
        filed_at_utc=candidate.filed_at_utc.astimezone(UTC),
        bar_ts_utc=candidate.bar_ts_utc.astimezone(UTC),
        session_bucket=candidate.session_bucket,
        trigger_family=candidate.trigger_family,
        lane=candidate.lane,
        xs_pct_rank_1m=float(candidate.xs_pct_rank_1m),
        xs_rank_jump_3m=float(candidate.xs_rank_jump_3m),
        xs_pct_rank_sec=None,
        rvol_at_time=float(candidate.tod_rvol),
        vwap_dist_atr=float(candidate.vwap_dist_atr),
        spread_bps=float(candidate.spread_bps),
        sec_flag=candidate.sec_flag,
        halt_proximity_flag=candidate.halt_proximity_flag,
        day_event_crowding_count=candidate.day_event_crowding_count,
        barstate_isconfirmed=candidate.barstate_isconfirmed,
        alert_age_sec=float(candidate.alert_age_sec),
        clock_skew_sec=float(candidate.clock_skew_sec),
        coverage_manifest_readable=candidate.coverage_manifest_readable,
        port=candidate.port,
        daily_change_pct=float(candidate.daily_change_pct),
        ret_from_open_pct=float(candidate.ret_from_open_pct),
        upper_wick_frac=float(candidate.upper_wick_frac),
        xs_rank_jump=float(candidate.xs_rank_jump),
        rule612_risk_pct=rule612_risk_pct,
        daily_dd_pct=candidate.daily_dd_pct,
        live_execution_enabled=candidate.live_execution_enabled,
        semi_auto_confirmed=candidate.semi_auto_confirmed,
        order_eligible=False,
    )

    bar_close_ms = max(0, int(candidate.bar_ts_utc.astimezone(UTC).timestamp() * 1000))
    wire_side = "BUY" if candidate.side == "LONG" else "SELL"
    event_id = compute_tv_alert_event_id(
        alert_type=candidate.trigger_family,
        symbol=sym,
        side=wire_side,
        bar_timeframe=candidate.bar_timeframe,
        bar_close_utc_ms=bar_close_ms,
        event_disposition="DIAGNOSTIC",
    )

    return AlertAfterEventInput(
        packet=packet,
        side=candidate.side,
        entry_price_ref=resolved_entry,
        rule612_stop_ref=resolved_stop,
        event_id=event_id,
        bar_timeframe=candidate.bar_timeframe,
        bar_close_to_scan_ms=bar_close_to_scan_ms,
        scan_to_publish_ms=scan_to_publish_ms,
        publish_to_intake_ms=publish_to_intake_ms,
        intake_to_submit_ms=intake_to_submit_ms,
        submit_to_fill_ms=submit_to_fill_ms,
        market_data_feed=market_data_feed,
        venue_profile=candidate.venue_profile,
        session_window=verdict.closing_window or "OUTSIDE_CLOSING_WINDOW",
        entry_origin="CLOSING_MARKET_INCENTIVE_PA2",
        quote_book_state=quote_book_state,
        disarmed_score_lt_70=candidate.confidence_score < Decimal("70.0"),
    )


def _coerce_ny_date(raw: date | datetime | str) -> date:
    if isinstance(raw, datetime):
        if not _is_tz_aware(raw):
            raise ValueError("datetime in observed_dates must be timezone-aware")
        return raw.astimezone(_NY_TZ).date()
    if isinstance(raw, date):
        return raw
    if isinstance(raw, str):
        text = raw.strip()
        if len(text) == 10:
            return date.fromisoformat(text)
        dt = datetime.fromisoformat(text.replace("Z", "+00:00"))
        if not _is_tz_aware(dt):
            raise ValueError("datetime string in observed_dates must be timezone-aware")
        return dt.astimezone(_NY_TZ).date()
    raise ValueError(f"Unsupported observed date value: {raw!r}")


def evaluate_nyse_session_maturity(
    observed_dates: Sequence[date | datetime | str],
    *,
    min_nyse_sessions: int = DEFAULT_MIN_NYSE_SESSIONS,
) -> NyseSessionMaturityStatus:
    """Count valid XNYS sessions (1/20 -> 20/20) while strictly blocking sealed holdout dates."""
    if (
        isinstance(min_nyse_sessions, bool)
        or not isinstance(min_nyse_sessions, int)
        or min_nyse_sessions < 1
    ):
        raise ValueError(f"min_nyse_sessions must be an int >= 1, got {min_nyse_sessions!r}")

    xnys = get_xnys_calendar()
    first_session = xnys.first_session.date()
    last_session = xnys.last_session.date()

    valid_dates: set[date] = set()
    holdout_dates: set[date] = set()
    non_session_dates: set[date] = set()

    for raw_item in observed_dates:
        ny_day = _coerce_ny_date(raw_item)
        if SEALED_HOLDOUT_START_DATE <= ny_day <= SEALED_HOLDOUT_END_DATE:
            holdout_dates.add(ny_day)
            continue
        if first_session <= ny_day <= last_session and xnys.is_session(ny_day.isoformat()):
            valid_dates.add(ny_day)
        else:
            non_session_dates.add(ny_day)

    refusals: list[str] = []
    if holdout_dates:
        refusals.append("SEALED_HOLDOUT_CONTAMINATION")
    observed_count = len(valid_dates)
    if observed_count < min_nyse_sessions:
        refusals.append("INSUFFICIENT_NYSE_SESSIONS")

    return NyseSessionMaturityStatus(
        nyse_sessions_observed=observed_count,
        min_nyse_sessions=min_nyse_sessions,
        maturity_progress=f"{observed_count}/{min_nyse_sessions}",
        optuna_ready=len(refusals) == 0,
        optuna_refusal_reasons=tuple(refusals),
        valid_session_dates=tuple(sorted(valid_dates)),
        rejected_holdout_dates=tuple(sorted(holdout_dates)),
        rejected_non_session_dates=tuple(sorted(non_session_dates)),
        holdout_rows_opened=0,
    )


def get_closing_incentive_verdict_json_schema() -> dict[str, Any]:
    """Return the Pydantic v2 JSON Schema for ClosingIncentiveEligibilityVerdict."""
    return ClosingIncentiveEligibilityVerdict.model_json_schema()


__all__ = [
    "COMPULSORY_TRIM_LOOKBACK_MINUTES",
    "DEFAULT_MIN_NYSE_SESSIONS",
    "DESIGNATED_ACCOUNT",
    "DESIGNATED_AGGRESSIVENESS_PROFILE",
    "DESIGNATED_LANE_ID",
    "DESIGNATED_MAX_NOTIONAL_PCT",
    "DESIGNATED_RISK_PER_TRADE_PCT",
    "MAX_GRAND_RANK",
    "MAX_H128_ABS_CHANGE_PCT",
    "MAX_LARGE_CAP_SPREAD_BPS",
    "MIN_CONFIDENCE_SCORE",
    "MIN_LARGE_CAP_DOLLAR_VOL",
    "MIN_LARGE_CAP_PRICE",
    "MIN_MTF_ALIGNED_COUNT",
    "MIN_OPPORTUNITY_QUALITY_SCORE",
    "MIN_TOD_RVOL",
    "POWER_HOUR_LOOKBACK_MINUTES",
    "AlpacaOrderClass",
    "ClosingIncentiveCandidateInput",
    "ClosingIncentiveEligibilityVerdict",
    "ClosingIncentiveProtectionSpec",
    "ClosingIncentiveTcaAttribution",
    "ClosingWindow",
    "NyseSessionMaturityStatus",
    "ProtectionMode",
    "Side",
    "VenueProfile",
    "build_closing_incentive_alert_after_event",
    "compute_closing_incentive_tca_attribution",
    "evaluate_closing_incentive_pa2_gate",
    "evaluate_nyse_session_maturity",
    "get_closing_incentive_verdict_json_schema",
]
