"""Offline, non-executable post-alert diagnostics for original synthetic fixtures.

Consolidation note: canonical DuckDB ASOF JOIN forward-decay grading (T+5s..T+60m) and Track 1 /
Track 2 promotion-gate summaries live in ``tier0_sota.tv.post_alert_grader``; this module retains
the ADR-0050 synthetic fixture contract.

SIP outcomes retain the upstream RTH clamp. The separate path metrics can
describe the first hour after an extended-hours event without fabricating a
SIP grade. The zero read count concerns only this in-memory builder.
"""

from __future__ import annotations

import hashlib
import json
import math
import tempfile
from collections import defaultdict
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any, Final, Literal

import polars as pl
from pydantic import BaseModel, ConfigDict, Field, field_validator

from tier0_sota.live.alert_pregate import (
    ALERT_PACKET_V3_SCHEMA,
    AlertTelemetryPacketV3,
    DetPreGate,
    PreGateMode,
    is_exempt_sec_flag,
    is_sealed_holdout_timestamp,
)
from tier0_sota.live.durable_alert_grader import (
    FROZEN_R5_PROGRAM_SHA256,
    DurableAlertBatchGrader,
    GradedVerdictLabel,
    PostAlertGradedVerdict,
    SemanticClassifierFn,
    classify_r5_deterministic_offline,
)
from tier0_sota.live.ranking_contract import compute_tv_alert_event_id
from tier0_sota.live.sip_outcome_grader import (
    BPS_MULTIPLIER,
    ZERO_DECIMAL,
    AlertSide,
    SipAlertEvent,
    SipBar,
    SipForwardOutcome,
    SipHoldoutViolationError,
    assert_sip_timestamp_allowed,
    compute_decimal_profit_factor,
    compute_et_rth_close_utc,
    compute_exact_decimal_return_bps,
    grade_sip_forward_outcomes,
)
from tier0_sota.live.xs_ranker import classify_h128_advisory_band

ALERT_AFTER_MANIFEST_SCHEMA: Final[Literal["tier0.alert-after-performance-manifest.v1"]] = (
    "tier0.alert-after-performance-manifest.v1"
)
ALERT_AFTER_MANIFEST_FILENAME: Final[str] = "alert_after_performance_manifest.json"
ALERT_AFTER_PARQUET_FILENAME: Final[str] = "alert_after_performance.parquet"
FP_ALARM_CEILING_RATIO: Final[float] = 10.0
DEFAULT_RULE612_STOP_PCT: Final[Decimal] = Decimal("0.02")
_TWO_MIN_CONTROL_DELTA: Final[timedelta] = timedelta(minutes=2)
_MAX_EXCURSION_WINDOW: Final[timedelta] = timedelta(minutes=60)
_RETRACE_HALF: Final[Decimal] = Decimal("0.5")

FP_ROOT_CAUSE_KEYS: Final[tuple[str, ...]] = (
    "H128_CLIMAX_EXHAUSTION",
    "DAEMON_5S_DEFER",
    "CROWDED_DAY_DEFER",
    "WIDE_SPREAD_TRAP",
    "HALT_PROXIMITY_TRAP",
    "ADVERSE_DILUTION_SEC_FLAG",
    "ONE_SIDED_QUOTE",
    "UNCONFIRMED_BAR",
    "ALERT_AGE_OUT_OF_BOUNDS",
    "DISARMED_SCORE_LT_70",
)

ReversalTriggerType = Literal["NONE", "STOP_BREACH", "PEAK_RETRACE_50PCT"]


def _dec_str(val: Decimal | None, *, places: int = 2) -> str | None:
    if val is None:
        return None
    q = Decimal(10) ** (-places)
    return str(val.quantize(q))


def _ensure_utc_dt(value: datetime | str, *, field_name: str) -> datetime:
    if isinstance(value, datetime):
        dt = value
    elif isinstance(value, str) and value.strip():
        dt = datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
    else:
        raise ValueError(f"{field_name} must be a timezone-aware datetime or ISO-8601 string")
    if dt.tzinfo is None or dt.utcoffset() is None:
        raise ValueError(f"{field_name} must be timezone-aware")
    return dt.astimezone(UTC)


def _positive_decimal(value: Decimal | str | int | float, *, field_name: str) -> Decimal:
    if isinstance(value, bool):
        raise ValueError(f"{field_name} must be a positive Decimal, got bool")
    dec = value if isinstance(value, Decimal) else Decimal(str(value))
    if not dec.is_finite() or dec <= ZERO_DECIMAL:
        raise ValueError(f"{field_name} must be finite and strictly positive, got {value!r}")
    return dec


class AlertAfterBar(BaseModel):
    """Strict-causal OHLC bar used for post-alert MFE/MAE & reversal timing."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    symbol: str = Field(min_length=1)
    bar_ts_utc: datetime
    close: Decimal
    open: Decimal | None = None
    high: Decimal | None = None
    low: Decimal | None = None

    @field_validator("symbol")
    @classmethod
    def _norm_sym(cls, value: str) -> str:
        return value.strip().upper()

    @field_validator("bar_ts_utc", mode="before")
    @classmethod
    def _norm_ts(cls, value: Any) -> datetime:
        return _ensure_utc_dt(value, field_name="bar_ts_utc")

    @field_validator("close", mode="before")
    @classmethod
    def _norm_close(cls, value: Any) -> Decimal:
        return _positive_decimal(value, field_name="close")

    @field_validator("open", "high", "low", mode="before")
    @classmethod
    def _norm_opt_px(cls, value: Any) -> Decimal | None:
        if value is None:
            return None
        return _positive_decimal(value, field_name="bar_price")

    def eff_high(self) -> Decimal:
        vals = [self.close]
        if self.open is not None:
            vals.append(self.open)
        if self.high is not None:
            vals.append(self.high)
        return max(vals)

    def eff_low(self) -> Decimal:
        vals = [self.close]
        if self.open is not None:
            vals.append(self.open)
        if self.low is not None:
            vals.append(self.low)
        return min(vals)


class AlertAfterEventInput(BaseModel):
    """Input event unifying telemetry packet, reference prices, and delay/venue metadata."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    packet: AlertTelemetryPacketV3 | dict[str, Any]
    side: AlertSide = "LONG"
    entry_price_ref: Decimal
    rule612_stop_ref: Decimal | None = None
    event_id: str | None = None
    bar_timeframe: str = "1m"
    bar_close_to_scan_ms: int | None = Field(default=None, ge=0)
    scan_to_publish_ms: int | None = Field(default=None, ge=0)
    publish_to_intake_ms: int | None = Field(default=None, ge=0)
    intake_to_submit_ms: int | None = Field(default=None, ge=0)
    submit_to_fill_ms: int | None = Field(default=None, ge=0)
    market_data_feed: str = "ORIGINAL_SYNTHETIC"
    venue_profile: str = "UNKNOWN"
    session_window: str = "UNKNOWN"
    entry_origin: str = "ORIGINAL_SYNTHETIC"
    quote_book_state: str = "UNKNOWN"
    disarmed_score_lt_70: bool = False

    @field_validator("entry_price_ref", mode="before")
    @classmethod
    def _val_entry(cls, value: Any) -> Decimal:
        return _positive_decimal(value, field_name="entry_price_ref")

    @field_validator("rule612_stop_ref", mode="before")
    @classmethod
    def _val_stop(cls, value: Any) -> Decimal | None:
        if value is None:
            return None
        return _positive_decimal(value, field_name="rule612_stop_ref")


class HorizonSummaryRow(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    n_graded: int = Field(ge=0)
    mean_bps: str | None = None
    profit_factor: str | None = None


class FalsePositiveAuditSummary(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    admit_high_pf_followthrough: int = Field(ge=0)
    defer_low_pf_noise_filter: int = Field(ge=0)
    suppress_exhaustion_or_microstructure_trap: int = Field(ge=0)
    block_governance_or_pit_violation: int = Field(ge=0)
    true_followthrough_count: int = Field(ge=0)
    non_followthrough_count: int = Field(ge=0)
    false_positive_ratio: float | None = None
    alarm_ceiling_ratio: float = FP_ALARM_CEILING_RATIO
    fp_ratio_breach_10_to_1: bool = False
    by_fp_root_cause: dict[str, int]
    exempt_sec_flags_passed: dict[str, int]


class AlertAfterCohortSummary(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    alerts_total: int = Field(ge=0)
    graded_count: int = Field(ge=0)
    right_censored_count: int = Field(ge=0)
    by_horizon_decimal_pf: dict[Literal["1m", "5m", "15m", "60m"], HorizonSummaryRow]
    false_positive_audit: FalsePositiveAuditSummary


class ExcursionsAndReturns(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    fwd_1m_bps: str | None = None
    fwd_5m_bps: str | None = None
    fwd_15m_bps: str | None = None
    fwd_60m_bps: str | None = None
    mfe_bps: str | None = None
    mfe_r: str | None = None
    mae_bps: str | None = None
    mae_r: str | None = None
    mfe_capture_ratio: str | None = None
    mae_adverse_ratio: str | None = None
    time_to_mfe_sec: int | None = None
    time_to_mae_sec: int | None = None
    stop_first_adverse_ordering: bool = False
    stop_first_favorable_ordering: bool = False
    rth_clamped_60m: bool = False


class ReversalTiming(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    time_to_first_reversal_sec: int | None = None
    reversal_trigger_type: ReversalTriggerType = "NONE"
    post_reversal_excursion_bps: str | None = None
    paired_2m_late_control_edge_bps: str | None = None


class DelayAndVenueAttribution(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    bar_close_to_scan_ms: int | None = Field(ge=0)
    scan_to_publish_ms: int | None = Field(ge=0)
    publish_to_intake_ms: int | None = Field(ge=0)
    intake_to_submit_ms: int | None = None
    submit_to_fill_ms: int | None = None
    alert_age_sec: float
    clock_skew_sec: float
    market_data_feed: str
    venue_profile: str
    session_window: str
    entry_origin: str
    quote_book_state: str


class AlertAfterPerformanceRow(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    case_id: str = Field(min_length=1)
    event_id: str = Field(min_length=64, max_length=64)
    symbol: str = Field(min_length=1)
    side: AlertSide
    alert_ts_utc: str | None
    entry_price_ref: str
    rule612_stop_ref: str
    r5_verdict: GradedVerdictLabel
    h128_advisory_band: str
    excursions_and_returns: ExcursionsAndReturns
    reversal_timing: ReversalTiming
    delay_and_venue_attribution: DelayAndVenueAttribution
    order_eligible: Literal[False] = False


class AlertAfterPerformanceManifest(BaseModel):
    """Unified `tier0.alert-after-performance-manifest.v1` contract (GAP-TV-09)."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    schema_version: Literal["tier0.alert-after-performance-manifest.v1"] = (
        ALERT_AFTER_MANIFEST_SCHEMA
    )
    base_telemetry_schema: Literal["tier0.alert-after-perf-h128.v3"] = ALERT_PACKET_V3_SCHEMA
    r5_program_sha256: str = Field(default=FROZEN_R5_PROGRAM_SHA256, min_length=64, max_length=64)
    mode: PreGateMode
    generated_at_utc: str
    order_eligible: Literal[False] = False
    live_execution_enabled: Literal[False] = False
    holdout_outcome_reads: Literal[0] = 0
    cohort_summary: AlertAfterCohortSummary
    rows: tuple[AlertAfterPerformanceRow, ...]


def _resolve_rule612_stop_ref(
    entry_price: Decimal,
    side: AlertSide,
    explicit_stop: Decimal | None,
    rule612_risk_pct: Decimal | None,
) -> Decimal:
    if explicit_stop is not None:
        return explicit_stop
    pct_val = DEFAULT_RULE612_STOP_PCT
    if rule612_risk_pct is not None and ZERO_DECIMAL < rule612_risk_pct <= Decimal("2.00"):
        pct_val = rule612_risk_pct / Decimal("100")
    mult = (Decimal("1") - pct_val) if side == "LONG" else (Decimal("1") + pct_val)
    return max(Decimal("0.0001"), (entry_price * mult).quantize(Decimal("0.0001")))


def _extract_packet_field(packet: AlertTelemetryPacketV3 | Mapping[str, Any], key: str) -> Any:
    if isinstance(packet, AlertTelemetryPacketV3):
        return getattr(packet, key, None)
    return packet.get(key)


def _compute_excursions_and_reversal(
    *,
    alert_ts_utc: datetime | None,
    side: AlertSide,
    entry_price: Decimal,
    stop_price: Decimal,
    outcome: SipForwardOutcome | None,
    causal_bars: Sequence[AlertAfterBar],
) -> tuple[ExcursionsAndReturns, ReversalTiming]:
    risk_unit = abs(entry_price - stop_price)
    risk_bps = (risk_unit / entry_price) * BPS_MULTIPLIER if risk_unit > ZERO_DECIMAL else None

    if alert_ts_utc is None or outcome is None:
        return (
            ExcursionsAndReturns(
                fwd_1m_bps=_dec_str(outcome.fwd_1m_bps) if outcome else None,
                fwd_5m_bps=_dec_str(outcome.fwd_5m_bps) if outcome else None,
                fwd_15m_bps=_dec_str(outcome.fwd_15m_bps) if outcome else None,
                fwd_60m_bps=_dec_str(outcome.fwd_60m_bps) if outcome else None,
                rth_clamped_60m=bool(outcome.rth_clamped_60m) if outcome else False,
            ),
            ReversalTiming(),
        )

    rth_close_utc = compute_et_rth_close_utc(alert_ts_utc)
    window_end = alert_ts_utc + _MAX_EXCURSION_WINDOW
    if alert_ts_utc < rth_close_utc:
        window_end = min(window_end, rth_close_utc)
    window_bars = [bar for bar in causal_bars if alert_ts_utc < bar.bar_ts_utc <= window_end]

    if not window_bars:
        return (
            ExcursionsAndReturns(
                fwd_1m_bps=_dec_str(outcome.fwd_1m_bps),
                fwd_5m_bps=_dec_str(outcome.fwd_5m_bps),
                fwd_15m_bps=_dec_str(outcome.fwd_15m_bps),
                fwd_60m_bps=_dec_str(outcome.fwd_60m_bps),
                rth_clamped_60m=outcome.rth_clamped_60m,
            ),
            ReversalTiming(),
        )

    mfe_bps = ZERO_DECIMAL
    mae_bps = ZERO_DECIMAL
    time_to_mfe_sec = 0
    time_to_mae_sec = 0
    stop_hit_idx: int | None = None
    first_favorable_idx: int | None = None
    stop_first_adverse = False
    stop_first_favorable = False

    running_peak_bps = ZERO_DECIMAL
    first_reversal_sec: int | None = None
    reversal_type: ReversalTriggerType = "NONE"
    reversal_ref_price: Decimal | None = None
    post_rev_excursion_bps: Decimal | None = None

    for idx, bar in enumerate(window_bars):
        elapsed_sec = int((bar.bar_ts_utc - alert_ts_utc).total_seconds())
        fav_px = bar.eff_high() if side == "LONG" else bar.eff_low()
        adv_px = bar.eff_low() if side == "LONG" else bar.eff_high()
        fav_bps = compute_exact_decimal_return_bps(entry_price, fav_px, side=side)
        adv_bps = compute_exact_decimal_return_bps(entry_price, adv_px, side=side)
        close_bps = compute_exact_decimal_return_bps(entry_price, bar.close, side=side)

        if fav_bps > mfe_bps:
            mfe_bps = fav_bps
            time_to_mfe_sec = elapsed_sec
        if adv_bps < mae_bps:
            mae_bps = adv_bps
            time_to_mae_sec = elapsed_sec

        stop_breached = (adv_px <= stop_price) if side == "LONG" else (adv_px >= stop_price)
        favorable_reached = risk_bps is not None and risk_bps > ZERO_DECIMAL and fav_bps >= risk_bps
        if stop_breached and stop_hit_idx is None:
            stop_hit_idx = idx
            if first_favorable_idx is None:
                stop_first_adverse = True
                if not favorable_reached:
                    stop_first_favorable = True
        if favorable_reached and first_favorable_idx is None:
            first_favorable_idx = idx

        if first_reversal_sec is None:
            if stop_breached:
                first_reversal_sec = elapsed_sec
                reversal_type = "STOP_BREACH"
                reversal_ref_price = bar.close
            elif running_peak_bps > ZERO_DECIMAL and close_bps <= running_peak_bps * _RETRACE_HALF:
                first_reversal_sec = elapsed_sec
                reversal_type = "PEAK_RETRACE_50PCT"
                reversal_ref_price = bar.close
        elif reversal_ref_price is not None:
            # Measure post-reversal move in the opposite direction of the initial alert.
            opp_side: AlertSide = "SHORT" if side == "LONG" else "LONG"
            opp_bps = compute_exact_decimal_return_bps(reversal_ref_price, bar.close, side=opp_side)
            if post_rev_excursion_bps is None or opp_bps > post_rev_excursion_bps:
                post_rev_excursion_bps = opp_bps

        if fav_bps > running_peak_bps:
            running_peak_bps = fav_bps

    mfe_r = (mfe_bps / risk_bps) if (risk_bps is not None and risk_bps > ZERO_DECIMAL) else None
    mae_r = (mae_bps / risk_bps) if (risk_bps is not None and risk_bps > ZERO_DECIMAL) else None
    final_fwd = outcome.fwd_60m_bps
    if final_fwd is None:
        final_fwd = outcome.fwd_15m_bps
    if final_fwd is None:
        final_fwd = outcome.fwd_5m_bps
    mfe_capture = (
        (final_fwd / mfe_bps)
        if (final_fwd is not None and mfe_bps > ZERO_DECIMAL)
        else ZERO_DECIMAL
    )
    mae_adverse = (abs(mae_bps) / mfe_bps) if mfe_bps > ZERO_DECIMAL else ZERO_DECIMAL

    paired_2m_edge: Decimal | None = None
    two_min_target = alert_ts_utc + _TWO_MIN_CONTROL_DELTA
    two_min_bars = [b for b in window_bars if b.bar_ts_utc == two_min_target]
    if two_min_bars:
        late_entry_px = two_min_bars[0].close
        paired_2m_edge = compute_exact_decimal_return_bps(entry_price, late_entry_px, side=side)

    return (
        ExcursionsAndReturns(
            fwd_1m_bps=_dec_str(outcome.fwd_1m_bps),
            fwd_5m_bps=_dec_str(outcome.fwd_5m_bps),
            fwd_15m_bps=_dec_str(outcome.fwd_15m_bps),
            fwd_60m_bps=_dec_str(outcome.fwd_60m_bps),
            mfe_bps=_dec_str(mfe_bps),
            mfe_r=_dec_str(mfe_r, places=4),
            mae_bps=_dec_str(mae_bps),
            mae_r=_dec_str(mae_r, places=4),
            mfe_capture_ratio=_dec_str(mfe_capture, places=4),
            mae_adverse_ratio=_dec_str(mae_adverse, places=4),
            time_to_mfe_sec=time_to_mfe_sec,
            time_to_mae_sec=time_to_mae_sec,
            stop_first_adverse_ordering=stop_first_adverse,
            stop_first_favorable_ordering=stop_first_favorable,
            rth_clamped_60m=outcome.rth_clamped_60m,
        ),
        ReversalTiming(
            time_to_first_reversal_sec=first_reversal_sec,
            reversal_trigger_type=reversal_type,
            post_reversal_excursion_bps=_dec_str(post_rev_excursion_bps),
            paired_2m_late_control_edge_bps=_dec_str(paired_2m_edge),
        ),
    )


def _record_fp_root_causes(
    counts: dict[str, int],
    *,
    verdict: PostAlertGradedVerdict,
    event: AlertAfterEventInput,
) -> None:
    reasons = set(verdict.reason_codes)
    for key in (
        "H128_CLIMAX_EXHAUSTION",
        "DAEMON_5S_DEFER",
        "CROWDED_DAY_DEFER",
        "WIDE_SPREAD_TRAP",
        "HALT_PROXIMITY_TRAP",
        "ADVERSE_DILUTION_SEC_FLAG",
    ):
        if key in reasons:
            counts[key] += 1
    if any(r.startswith("UNCONFIRMED_BAR") for r in reasons):
        counts["UNCONFIRMED_BAR"] += 1
    if any(r.startswith("ALERT_AGE") for r in reasons):
        counts["ALERT_AGE_OUT_OF_BOUNDS"] += 1
    if event.quote_book_state in {
        "ONE_SIDED_BID_ONLY",
        "ONE_SIDED_ASK_ONLY",
        "CROSSED_OR_LOCKED_QUOTE",
        "NO_BID_NO_ASK",
    }:
        counts["ONE_SIDED_QUOTE"] += 1
    if event.disarmed_score_lt_70:
        counts["DISARMED_SCORE_LT_70"] += 1


def build_alert_after_performance_manifest(
    events: Sequence[AlertAfterEventInput],
    bars: Sequence[AlertAfterBar | SipBar],
    *,
    mode: PreGateMode = "prospective_paper",
    generated_at_utc: datetime | str | None = None,
    checkpoint_db_path: Path | str | None = None,
    workflow_id: str = "alert_after_performance_v1",
    classifier: SemanticClassifierFn | None = None,
    r5_sha256: str = FROZEN_R5_PROGRAM_SHA256,
) -> dict[str, Any]:
    """Build unified `tier0.alert-after-performance-manifest.v1` dict from all 3 graders."""
    gen_dt = (
        datetime.now(UTC)
        if generated_at_utc is None
        else _ensure_utc_dt(generated_at_utc, field_name="generated_at_utc")
    )

    if r5_sha256 != FROZEN_R5_PROGRAM_SHA256:
        raise ValueError("unexpected R5 program digest")
    case_ids = [
        str(_extract_packet_field(ev.packet, "case_id") or f"CASE_{idx}")
        for idx, ev in enumerate(events)
    ]
    if len(set(case_ids)) != len(case_ids):
        raise ValueError("duplicate case_id")
    seen_bars: set[tuple[str, datetime]] = set()
    sip_bars: list[SipBar] = []
    bars_by_sym: dict[str, list[AlertAfterBar]] = defaultdict(list)
    for raw_bar in bars:
        if isinstance(raw_bar, AlertAfterBar):
            bar = raw_bar
        else:
            bar = AlertAfterBar(
                symbol=raw_bar.symbol,
                bar_ts_utc=raw_bar.bar_ts_utc,
                close=raw_bar.close,
            )
        assert_sip_timestamp_allowed(bar.bar_ts_utc, mode=mode, context=f"bar:{bar.symbol}")
        identity = (bar.symbol, bar.bar_ts_utc)
        if identity in seen_bars or bar.bar_ts_utc > gen_dt:
            raise ValueError("duplicate or future bar")
        seen_bars.add(identity)
        sip_bars.append(SipBar(symbol=bar.symbol, bar_ts_utc=bar.bar_ts_utc, close=bar.close))
        bars_by_sym[bar.symbol].append(bar)
    for sym_list in bars_by_sym.values():
        sym_list.sort(key=lambda b: b.bar_ts_utc)

    # Step 1 & 2: Grade every packet via DetPreGate + Frozen R5 (durable WAL if DB path supplied).
    raw_packets = [ev.packet for ev in events]
    verdicts: tuple[PostAlertGradedVerdict, ...]
    if checkpoint_db_path is not None:
        grader = DurableAlertBatchGrader(
            checkpoint_db_path,
            mode=mode,
            classifier=classifier or classify_r5_deterministic_offline,
            r5_sha256=r5_sha256,
        )
        batch_report = grader.grade_batch(workflow_id=workflow_id, payloads=raw_packets)
        verdicts = batch_report.verdicts
    else:
        pregate = DetPreGate(mode=mode)
        clf = classifier or classify_r5_deterministic_offline
        built_verdicts: list[PostAlertGradedVerdict] = []
        for idx, pkt in enumerate(raw_packets):
            pg = pregate.evaluate(pkt)
            if pg.blocked or pg.packet is None:
                cid = str(_extract_packet_field(pkt, "case_id") or f"CASE_{idx}")
                built_verdicts.append(
                    PostAlertGradedVerdict(
                        verdict="BLOCK_GOVERNANCE_OR_PIT_VIOLATION",
                        order_eligible=False,
                        rationale="; ".join(pg.reason_codes) or "DetPreGate fail-closed block",
                        pregate_bypass=True,
                        case_id=cid,
                        r5_sha256=r5_sha256,
                        reason_codes=pg.reason_codes,
                    )
                )
            else:
                built_verdicts.append(clf(pg.packet))
        verdicts = tuple(built_verdicts)

    if len({v.case_id for v in verdicts}) != len(events):
        raise ValueError("duplicate case_id after grading")

    # Step 3: Build strict-causal SIP outcome events ONLY for non-holdout, parseable alerts.
    sip_alerts: list[SipAlertEvent] = []
    event_ts_by_case: dict[str, datetime] = {}
    for ev, verdict in zip(events, verdicts, strict=True):
        if verdict.verdict == "BLOCK_GOVERNANCE_OR_PIT_VIOLATION":
            continue
        raw_bar_ts = _extract_packet_field(ev.packet, "bar_ts_utc")
        raw_filed_ts = _extract_packet_field(ev.packet, "filed_at_utc")
        if raw_bar_ts is None:
            continue
        alert_ts = _ensure_utc_dt(raw_bar_ts, field_name="bar_ts_utc")
        if alert_ts > gen_dt:
            raise ValueError("future event")
        if is_sealed_holdout_timestamp(alert_ts):
            continue
        if raw_filed_ts is not None:
            filed_ts = _ensure_utc_dt(raw_filed_ts, field_name="filed_at_utc")
            if filed_ts > gen_dt:
                raise ValueError("future filing")
            if is_sealed_holdout_timestamp(filed_ts):
                continue
        if mode == "prewall_pit":
            try:
                assert_sip_timestamp_allowed(
                    alert_ts, mode=mode, context=f"alert:{verdict.case_id}"
                )
            except SipHoldoutViolationError:
                continue
        event_ts_by_case[verdict.case_id] = alert_ts
        sym = str(_extract_packet_field(ev.packet, "symbol") or "").strip().upper()
        if not sym:
            continue
        sip_alerts.append(
            SipAlertEvent(
                case_id=verdict.case_id,
                symbol=sym,
                alert_ts_utc=alert_ts,
                entry_price=ev.entry_price_ref,
                side=ev.side,
            )
        )

    outcomes_tuple, _ = grade_sip_forward_outcomes(sip_alerts, sip_bars, mode=mode)
    outcome_by_case: dict[str, SipForwardOutcome] = {o.case_id: o for o in outcomes_tuple}

    # Step 4: Assemble rows, excursion metrics, reversal timing, and 10:1 FP audit.
    rows: list[AlertAfterPerformanceRow] = []
    verdict_counts: dict[str, int] = {
        "ADMIT_HIGH_PF_FOLLOWTHROUGH": 0,
        "DEFER_LOW_PF_NOISE_FILTER": 0,
        "SUPPRESS_EXHAUSTION_OR_MICROSTRUCTURE_TRAP": 0,
        "BLOCK_GOVERNANCE_OR_PIT_VIOLATION": 0,
    }
    fp_root_causes: dict[str, int] = {k: 0 for k in FP_ROOT_CAUSE_KEYS}
    exempt_sec_passed: dict[str, int] = {"STRAIGHT_DEBT_424B5": 0, "WKSI_S3ASR_ROUTINE": 0}
    horizon_vals: dict[Literal["1m", "5m", "15m", "60m"], list[Decimal]] = {
        "1m": [],
        "5m": [],
        "15m": [],
        "60m": [],
    }
    true_followthrough = 0
    non_followthrough = 0
    graded_count = 0
    right_censored_count = 0

    for ev, verdict in zip(events, verdicts, strict=True):
        verdict_counts[verdict.verdict] += 1
        _record_fp_root_causes(fp_root_causes, verdict=verdict, event=ev)

        pkt = ev.packet
        sym = str(_extract_packet_field(pkt, "symbol") or "UNKNOWN").strip().upper()
        alert_ts = event_ts_by_case.get(verdict.case_id)
        raw_risk_pct = _extract_packet_field(pkt, "rule612_risk_pct") if alert_ts else None
        risk_pct_dec = (
            raw_risk_pct
            if isinstance(raw_risk_pct, Decimal)
            else (Decimal(str(raw_risk_pct)) if raw_risk_pct is not None else None)
        )
        stop_ref = _resolve_rule612_stop_ref(
            ev.entry_price_ref, ev.side, ev.rule612_stop_ref, risk_pct_dec
        )
        sec_flag = str(_extract_packet_field(pkt, "sec_flag") or "").strip().upper()
        if (
            verdict.verdict == "ADMIT_HIGH_PF_FOLLOWTHROUGH"
            and is_exempt_sec_flag(sec_flag)
            and sec_flag in exempt_sec_passed
        ):
            exempt_sec_passed[sec_flag] += 1

        if isinstance(pkt, AlertTelemetryPacketV3):
            h128_band = classify_h128_advisory_band(
                trigger_family=pkt.trigger_family,
                session_bucket=pkt.session_bucket,
                xs_pct_rank_1m=pkt.xs_pct_rank_1m,
                xs_rank_jump_3m=pkt.xs_rank_jump_3m,
                vwap_dist_atr=pkt.vwap_dist_atr,
                rvol_at_time=pkt.rvol_at_time,
                day_event_crowding_count=pkt.day_event_crowding_count,
                xs_pct_rank_sec=pkt.xs_pct_rank_sec,
            )
            alert_age_sec = pkt.alert_age_sec
            clock_skew_sec = pkt.clock_skew_sec
            trigger_family = pkt.trigger_family
        else:
            h128_band = verdict.reason_codes[0] if verdict.reason_codes else "PREGATE_BLOCKED"
            raw_age = _extract_packet_field(pkt, "alert_age_sec")
            raw_skew = _extract_packet_field(pkt, "clock_skew_sec")
            alert_age_sec = float(raw_age) if isinstance(raw_age, (int, float)) else 0.0
            clock_skew_sec = float(raw_skew) if isinstance(raw_skew, (int, float)) else 0.0
            trigger_family = (
                str(_extract_packet_field(pkt, "trigger_family") or "UNKNOWN_TRIGGER")
                .strip()
                .upper()
            )

        outcome = outcome_by_case.get(verdict.case_id)
        if outcome is not None:
            if outcome.right_censored:
                right_censored_count += 1
            else:
                graded_count += 1
                if outcome.fwd_1m_bps is not None:
                    horizon_vals["1m"].append(outcome.fwd_1m_bps)
                if outcome.fwd_5m_bps is not None:
                    horizon_vals["5m"].append(outcome.fwd_5m_bps)
                if outcome.fwd_15m_bps is not None:
                    horizon_vals["15m"].append(outcome.fwd_15m_bps)
                if outcome.fwd_60m_bps is not None:
                    horizon_vals["60m"].append(outcome.fwd_60m_bps)
                eval_ret = (
                    outcome.fwd_15m_bps if outcome.fwd_15m_bps is not None else outcome.fwd_5m_bps
                )
                if eval_ret is not None:
                    if eval_ret > ZERO_DECIMAL:
                        true_followthrough += 1
                    else:
                        non_followthrough += 1

        excursions, reversal = _compute_excursions_and_reversal(
            alert_ts_utc=alert_ts,
            side=ev.side,
            entry_price=ev.entry_price_ref,
            stop_price=stop_ref,
            outcome=outcome,
            causal_bars=bars_by_sym.get(sym, ()),
        )

        bar_close_ms = int(alert_ts.timestamp() * 1000) if alert_ts else None
        wire_side = "BUY" if ev.side == "LONG" else "SELL"
        event_id = ev.event_id or (
            hashlib.sha256(f"blocked:{verdict.case_id}".encode()).hexdigest()
            if bar_close_ms is None
            else compute_tv_alert_event_id(
                alert_type=trigger_family,
                symbol=sym,
                side=wire_side,
                bar_timeframe=ev.bar_timeframe,
                bar_close_utc_ms=max(0, bar_close_ms),
                event_disposition="DIAGNOSTIC",
            )
        )

        rows.append(
            AlertAfterPerformanceRow(
                case_id=verdict.case_id,
                event_id=event_id,
                symbol=sym,
                side=ev.side,
                alert_ts_utc=alert_ts.isoformat() if alert_ts else None,
                entry_price_ref=_dec_str(ev.entry_price_ref) or str(ev.entry_price_ref),
                rule612_stop_ref=_dec_str(stop_ref) or str(stop_ref),
                r5_verdict=verdict.verdict,
                h128_advisory_band=h128_band,
                excursions_and_returns=excursions,
                reversal_timing=reversal,
                delay_and_venue_attribution=DelayAndVenueAttribution(
                    bar_close_to_scan_ms=ev.bar_close_to_scan_ms,
                    scan_to_publish_ms=ev.scan_to_publish_ms,
                    publish_to_intake_ms=ev.publish_to_intake_ms,
                    intake_to_submit_ms=ev.intake_to_submit_ms,
                    submit_to_fill_ms=ev.submit_to_fill_ms,
                    alert_age_sec=alert_age_sec if math.isfinite(alert_age_sec) else 0.0,
                    clock_skew_sec=clock_skew_sec if math.isfinite(clock_skew_sec) else 0.0,
                    market_data_feed=ev.market_data_feed,
                    venue_profile=ev.venue_profile,
                    session_window=ev.session_window,
                    entry_origin=ev.entry_origin,
                    quote_book_state=ev.quote_book_state,
                ),
                order_eligible=False,
            )
        )

    def _horizon_summary(key: Literal["1m", "5m", "15m", "60m"]) -> HorizonSummaryRow:
        vals = horizon_vals[key]
        if not vals:
            return HorizonSummaryRow(n_graded=0, mean_bps=None, profit_factor=None)
        mean_val = sum(vals, ZERO_DECIMAL) / Decimal(len(vals))
        pf_val = compute_decimal_profit_factor(vals)
        return HorizonSummaryRow(
            n_graded=len(vals),
            mean_bps=_dec_str(mean_val),
            profit_factor=_dec_str(pf_val, places=4),
        )

    fp_ratio: float | None = (
        round(non_followthrough / true_followthrough, 4) if true_followthrough > 0 else None
    )
    fp_breach = non_followthrough > FP_ALARM_CEILING_RATIO * true_followthrough

    manifest = AlertAfterPerformanceManifest(
        mode=mode,
        r5_program_sha256=r5_sha256,
        generated_at_utc=gen_dt.isoformat(),
        order_eligible=False,
        live_execution_enabled=False,
        holdout_outcome_reads=0,
        cohort_summary=AlertAfterCohortSummary(
            alerts_total=len(events),
            graded_count=graded_count,
            right_censored_count=right_censored_count,
            by_horizon_decimal_pf={
                "1m": _horizon_summary("1m"),
                "5m": _horizon_summary("5m"),
                "15m": _horizon_summary("15m"),
                "60m": _horizon_summary("60m"),
            },
            false_positive_audit=FalsePositiveAuditSummary(
                admit_high_pf_followthrough=verdict_counts["ADMIT_HIGH_PF_FOLLOWTHROUGH"],
                defer_low_pf_noise_filter=verdict_counts["DEFER_LOW_PF_NOISE_FILTER"],
                suppress_exhaustion_or_microstructure_trap=verdict_counts[
                    "SUPPRESS_EXHAUSTION_OR_MICROSTRUCTURE_TRAP"
                ],
                block_governance_or_pit_violation=verdict_counts[
                    "BLOCK_GOVERNANCE_OR_PIT_VIOLATION"
                ],
                true_followthrough_count=true_followthrough,
                non_followthrough_count=non_followthrough,
                false_positive_ratio=fp_ratio,
                alarm_ceiling_ratio=FP_ALARM_CEILING_RATIO,
                fp_ratio_breach_10_to_1=fp_breach,
                by_fp_root_cause=fp_root_causes,
                exempt_sec_flags_passed=exempt_sec_passed,
            ),
        ),
        rows=tuple(rows),
    )
    return manifest.model_dump(mode="json")


_PARQUET_SCHEMA: Final[dict[str, pl.DataType]] = {
    "case_id": pl.String(),
    "event_id": pl.String(),
    "symbol": pl.String(),
    "side": pl.String(),
    "alert_ts_utc": pl.String(),
    "entry_price_ref": pl.String(),
    "rule612_stop_ref": pl.String(),
    "r5_verdict": pl.String(),
    "h128_advisory_band": pl.String(),
    "fwd_1m_bps": pl.Float64(),
    "fwd_5m_bps": pl.Float64(),
    "fwd_15m_bps": pl.Float64(),
    "fwd_60m_bps": pl.Float64(),
    "mfe_bps": pl.Float64(),
    "mfe_r": pl.Float64(),
    "mae_bps": pl.Float64(),
    "mae_r": pl.Float64(),
    "mfe_capture_ratio": pl.Float64(),
    "mae_adverse_ratio": pl.Float64(),
    "time_to_mfe_sec": pl.Int64(),
    "time_to_mae_sec": pl.Int64(),
    "stop_first_adverse_ordering": pl.Boolean(),
    "stop_first_favorable_ordering": pl.Boolean(),
    "rth_clamped_60m": pl.Boolean(),
    "time_to_first_reversal_sec": pl.Int64(),
    "reversal_trigger_type": pl.String(),
    "post_reversal_excursion_bps": pl.Float64(),
    "paired_2m_late_control_edge_bps": pl.Float64(),
    "bar_close_to_scan_ms": pl.Int64(),
    "scan_to_publish_ms": pl.Int64(),
    "publish_to_intake_ms": pl.Int64(),
    "intake_to_submit_ms": pl.Int64(),
    "submit_to_fill_ms": pl.Int64(),
    "alert_age_sec": pl.Float64(),
    "clock_skew_sec": pl.Float64(),
    "market_data_feed": pl.String(),
    "venue_profile": pl.String(),
    "session_window": pl.String(),
    "entry_origin": pl.String(),
    "quote_book_state": pl.String(),
    "order_eligible": pl.Boolean(),
}


def _opt_float_str(val: Any) -> float | None:
    if val is None:
        return None
    result = float(val)
    if not math.isfinite(result):
        raise ValueError("non-finite metric")
    return result


def build_alert_after_performance_parquet_frame(manifest: Mapping[str, Any]) -> pl.DataFrame:
    """Flatten `tier0.alert-after-performance-manifest.v1` rows into a typed Polars DataFrame."""
    validated = AlertAfterPerformanceManifest.model_validate(manifest)
    flat_rows: list[dict[str, Any]] = []
    for row in validated.rows:
        exc = row.excursions_and_returns
        rev = row.reversal_timing
        dly = row.delay_and_venue_attribution
        flat_rows.append(
            {
                "case_id": row.case_id,
                "event_id": row.event_id,
                "symbol": row.symbol,
                "side": row.side,
                "alert_ts_utc": row.alert_ts_utc,
                "entry_price_ref": row.entry_price_ref,
                "rule612_stop_ref": row.rule612_stop_ref,
                "r5_verdict": row.r5_verdict,
                "h128_advisory_band": row.h128_advisory_band,
                "fwd_1m_bps": _opt_float_str(exc.fwd_1m_bps),
                "fwd_5m_bps": _opt_float_str(exc.fwd_5m_bps),
                "fwd_15m_bps": _opt_float_str(exc.fwd_15m_bps),
                "fwd_60m_bps": _opt_float_str(exc.fwd_60m_bps),
                "mfe_bps": _opt_float_str(exc.mfe_bps),
                "mfe_r": _opt_float_str(exc.mfe_r),
                "mae_bps": _opt_float_str(exc.mae_bps),
                "mae_r": _opt_float_str(exc.mae_r),
                "mfe_capture_ratio": _opt_float_str(exc.mfe_capture_ratio),
                "mae_adverse_ratio": _opt_float_str(exc.mae_adverse_ratio),
                "time_to_mfe_sec": exc.time_to_mfe_sec,
                "time_to_mae_sec": exc.time_to_mae_sec,
                "stop_first_adverse_ordering": exc.stop_first_adverse_ordering,
                "stop_first_favorable_ordering": exc.stop_first_favorable_ordering,
                "rth_clamped_60m": exc.rth_clamped_60m,
                "time_to_first_reversal_sec": rev.time_to_first_reversal_sec,
                "reversal_trigger_type": rev.reversal_trigger_type,
                "post_reversal_excursion_bps": _opt_float_str(rev.post_reversal_excursion_bps),
                "paired_2m_late_control_edge_bps": _opt_float_str(
                    rev.paired_2m_late_control_edge_bps
                ),
                "bar_close_to_scan_ms": dly.bar_close_to_scan_ms,
                "scan_to_publish_ms": dly.scan_to_publish_ms,
                "publish_to_intake_ms": dly.publish_to_intake_ms,
                "intake_to_submit_ms": dly.intake_to_submit_ms,
                "submit_to_fill_ms": dly.submit_to_fill_ms,
                "alert_age_sec": dly.alert_age_sec,
                "clock_skew_sec": dly.clock_skew_sec,
                "market_data_feed": dly.market_data_feed,
                "venue_profile": dly.venue_profile,
                "session_window": dly.session_window,
                "entry_origin": dly.entry_origin,
                "quote_book_state": dly.quote_book_state,
                "order_eligible": False,
            }
        )
    return pl.DataFrame(flat_rows, schema=_PARQUET_SCHEMA)


def write_alert_after_performance_artifacts(
    manifest: Mapping[str, Any],
    out_dir: Path | str,
    *,
    json_filename: str = ALERT_AFTER_MANIFEST_FILENAME,
    parquet_filename: str = ALERT_AFTER_PARQUET_FILENAME,
) -> dict[str, Any]:
    """Stage both members before replacement. The publisher commits their shared receipt last."""
    from tier0_sota.live.workflow_manifest import validate_operational_data_root_filesystem

    validated = AlertAfterPerformanceManifest.model_validate(manifest)
    if (json_filename, parquet_filename) != (
        ALERT_AFTER_MANIFEST_FILENAME,
        ALERT_AFTER_PARQUET_FILENAME,
    ):
        raise ValueError("unexpected after-alert filenames")
    out_path = Path(out_dir)
    if not validate_operational_data_root_filesystem(out_path)["ok"]:
        raise ValueError("non-native output")
    out_path.mkdir(parents=True, exist_ok=True)
    json_path = out_path / json_filename
    parquet_path = out_path / parquet_filename
    doc = validated.model_dump(mode="json")
    json_bytes = (json.dumps(doc, indent=2, allow_nan=False) + "\n").encode()
    frame = build_alert_after_performance_parquet_frame(doc)
    with tempfile.TemporaryDirectory(dir=out_path) as staging:
        tmp_json, tmp_pq = Path(staging) / json_filename, Path(staging) / parquet_filename
        tmp_json.write_bytes(json_bytes)
        frame.write_parquet(tmp_pq)
        parquet_bytes = tmp_pq.read_bytes()
        tmp_pq.replace(parquet_path)
        tmp_json.replace(json_path)
    if json_path.read_bytes() != json_bytes or parquet_path.read_bytes() != parquet_bytes:
        raise ValueError("after-alert readback mismatch")

    return {
        "schema_version": ALERT_AFTER_MANIFEST_SCHEMA,
        "json_path": str(json_path),
        "parquet_path": str(parquet_path),
        "json_sha256": hashlib.sha256(json_bytes).hexdigest(),
        "parquet_sha256": hashlib.sha256(parquet_bytes).hexdigest(),
        "row_count": len(validated.rows),
        "fp_ratio_breach_10_to_1": (
            validated.cohort_summary.false_positive_audit.fp_ratio_breach_10_to_1
        ),
        "order_eligible": False,
        "live_execution_enabled": False,
        "holdout_outcome_reads": 0,
    }


__all__ = [
    "ALERT_AFTER_MANIFEST_FILENAME",
    "ALERT_AFTER_MANIFEST_SCHEMA",
    "ALERT_AFTER_PARQUET_FILENAME",
    "FP_ALARM_CEILING_RATIO",
    "FP_ROOT_CAUSE_KEYS",
    "AlertAfterBar",
    "AlertAfterCohortSummary",
    "AlertAfterEventInput",
    "AlertAfterPerformanceManifest",
    "AlertAfterPerformanceRow",
    "DelayAndVenueAttribution",
    "ExcursionsAndReturns",
    "FalsePositiveAuditSummary",
    "HorizonSummaryRow",
    "ReversalTiming",
    "ReversalTriggerType",
    "build_alert_after_performance_manifest",
    "build_alert_after_performance_parquet_frame",
    "write_alert_after_performance_artifacts",
]
