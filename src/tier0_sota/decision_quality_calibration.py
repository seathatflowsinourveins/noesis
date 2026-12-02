"""Offline FIT-only decision attribution. No staging, execution or market-data discovery."""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import tempfile
from collections import defaultdict
from collections.abc import Mapping, Sequence
from datetime import date, datetime
from decimal import Decimal
from importlib.metadata import version
from math import isfinite
from pathlib import Path
from typing import Annotated, Any, Literal
from zoneinfo import ZoneInfo

import numpy as np
from jsonschema import Draft202012Validator
from pydantic import BaseModel, ConfigDict, Field, FiniteFloat, model_validator

from tier0_sota.engine import get_session_protection_profile, select_pooled_trailing_schedule
from tier0_sota.research import cpcv_min_samples, falsify_trade_returns
from tier0_sota.risk import MAX_STOP_LOSS_PCT

NY = ZoneInfo("America/New_York")
FIT_DAY = date(2026, 10, 1)
FIT_NS: Literal[1790899200000000000] = 1790899200000000000
if int(datetime(2026, 10, 1, 20, tzinfo=NY).timestamp()) * 10**9 != FIT_NS:
    raise RuntimeError("FIT timezone contract mismatch")
WALL = "2026-10-15"
MINUTE = 60 * 10**9
MISSING = "UNCALIBRATED_MISSING_ENRICHED_EVIDENCE"
COST_BPS = Decimal("8")  # round trip
Direction = Literal["LONG", "SHORT"]
Session = Literal["PRE_MARKET", "RTH", "AFTER_HOURS", "OVERNIGHT"]
Kind = Literal["IGNITION", "REVERSAL", "REENTRY"]
Metric = FiniteFloat | None
Exact = Annotated[str, Field(pattern=r"^(0|[1-9][0-9]*)(\.[0-9]+)?$")]


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False, frozen=True)


def fit_ns(value: object) -> int:
    if type(value) is not int or not 0 < value <= FIT_NS:
        raise ValueError("expected UTC int64 epoch nanoseconds inside FIT")
    return value


def seal(rows: Sequence[Mapping[str, Any]]) -> None:
    """Read only clocks until every row has passed, including optional feature clocks."""
    for row in rows:
        signal = fit_ns(row["signal_bar_close_ns"])
        end = fit_ns(row["label_end_ns"])
        if signal >= end:
            raise ValueError("label must follow signal")
        for key in ("feature_asof_ns", "trf_available_ns", "prior_exit_ns"):
            if (ts := row.get(key)) is not None and fit_ns(ts) > signal:
                raise ValueError(f"{key} after signal")
        if (ts := row.get("delayed_entry_ns")) is not None and not signal < fit_ns(ts) < end:
            raise ValueError("delayed entry outside paired label horizon")


class Bar(Strict):
    close_ns: int
    open: FiniteFloat = Field(gt=0)
    high: FiniteFloat = Field(gt=0)
    low: FiniteFloat = Field(gt=0)
    close: FiniteFloat = Field(gt=0)
    volume: FiniteFloat = Field(ge=0)

    @model_validator(mode="after")
    def bounds(self) -> Bar:
        fit_ns(self.close_ns)
        if self.low > min(self.open, self.close) or self.high < max(self.open, self.close):
            raise ValueError("inverted OHLC")
        return self


def canonical_bars(rows: Sequence[Mapping[str, Any]]) -> list[Bar]:
    for row in rows:
        fit_ns(row["close_ns"])
    bars: dict[int, Bar] = {}
    for row in rows:
        bar = Bar.model_validate(row)
        if bars.setdefault(bar.close_ns, bar) != bar:
            raise ValueError("conflicting duplicate bar")
    return sorted(bars.values(), key=lambda bar: bar.close_ns)


def natr_at_close(rows: Sequence[Mapping[str, Any]], period: int = 14) -> dict[int, float]:
    """Trailing simple average true range divided by the current close (fraction)."""
    if period < 1:
        raise ValueError("positive NATR period required")
    bars = canonical_bars(rows)
    prev = bars[0].close if bars else 0.0
    tr: list[float] = []
    out: dict[int, float] = {}
    for i, bar in enumerate(bars):
        tr.append(max(bar.high - bar.low, abs(bar.high - prev), abs(bar.low - prev)))
        if i + 1 >= period:
            out[bar.close_ns] = sum(tr[-period:]) / period / bar.close
        prev = bar.close
    return out


class Event(Strict):
    event_id: str = Field(min_length=1)
    symbol: str = Field(pattern=r"^[A-Z][A-Z0-9.\-]{0,14}$")
    event_kind: Kind
    direction: Direction
    session: Session
    liq_cohort: str = Field(min_length=1)
    signal_bar_close_ns: int
    label_end_ns: int
    entry_price: FiniteFloat = Field(gt=0)
    natr_pit: FiniteFloat = Field(gt=0)
    hit_1r: bool
    mfe_r: FiniteFloat = Field(ge=0)
    feature_asof_ns: int | None = None
    trf_available_ns: int | None = None
    trf_session: str | None = None
    trf_ratio: FiniteFloat | None = Field(default=None, ge=0, le=1)
    volume_buildup_ratio: FiniteFloat | None = Field(default=None, ge=0)
    mtf_1m: Direction | None = None
    mtf_5m: Direction | None = None
    mtf_15m: Direction | None = None
    mtf_1h: Direction | None = None
    delayed_entry_ns: int | None = None
    delayed_entry_price: FiniteFloat | None = Field(default=None, gt=0)
    exit_price: FiniteFloat | None = Field(default=None, gt=0)
    lead_bars: int | None = Field(default=None, ge=0)
    wick_fraction: FiniteFloat | None = Field(default=None, ge=0, le=1)
    extension_natr: FiniteFloat | None = Field(default=None, ge=0)
    climax_idx: int | None = Field(default=None, ge=0)
    brk_idx: int | None = Field(default=None, ge=0)
    entry_idx: int | None = Field(default=None, ge=0)
    prior_exit_ns: int | None = None
    cooldown_bars: int | None = Field(default=None, ge=0)
    realized_r: FiniteFloat | None = None
    mae_r: FiniteFloat | None = Field(default=None, ge=0)
    gain_protect_triggered: bool | None = None
    gain_protect_saved_bps: Metric = None
    adverse_cut_saved_bps: Metric = None
    fast_sell: bool | None = None
    adverse_flip: bool | None = None
    disarmed: bool | None = None
    stop_first: bool | None = None
    spread_bps: Exact | None = None
    trail_required_pct: Exact | None = None
    ema_vwap_break_bars: int | None = Field(default=None, ge=1, le=60)
    adverse_cut_r: Exact | None = None
    fast_sell_trigger_r: Exact | None = None
    gain_arm_r: Exact | None = None
    gain_lock_r: Exact | None = None

    @model_validator(mode="after")
    def clocks(self) -> Event:
        seal([self.model_dump()])
        return self


class Metrics(Strict):
    status: Literal["CALIBRATED", "UNCALIBRATED_MISSING_ENRICHED_EVIDENCE"]
    control_mean_bps_2x: Metric
    edge_vs_control_bps_2x: Metric
    edge_vs_control_hac_t: Metric
    trigger_precision: Metric
    lead_time_p05_bars: Metric
    lead_time_p50_bars: Metric
    mfe_capture_ratio: Metric
    mae_adverse_ratio: Metric
    gain_protect_capture_bps: Metric
    gain_protect_trigger_rate: Metric
    adverse_cut_savings_bps: Metric
    fast_sell_precision: Metric
    fast_sell_recall: Metric
    disarm_precision: Metric
    stop_first_rate: Metric


def qualifies(e: Event) -> bool | None:
    """Predeclared candidate rules; never select on the paired outcome."""
    if e.feature_asof_ns is None:
        return None
    if e.event_kind == "IGNITION":
        values = (e.mtf_1m, e.mtf_5m, e.mtf_15m, e.mtf_1h)
        if None in (
            *values,
            e.trf_ratio,
            e.trf_available_ns,
            e.trf_session,
            e.volume_buildup_ratio,
        ):
            return None
        from tier0_sota.discovery import get_xnys_calendar

        day = datetime.fromtimestamp(e.signal_bar_close_ns // 10**9, NY).date()
        cal = get_xnys_calendar()
        prior = (
            cal.previous_session(day)
            if cal.is_session(day)
            else cal.date_to_session(day, direction="previous")
        )
        return bool(
            e.trf_session == prior.date().isoformat()
            and e.trf_available_ns is not None
            and datetime.fromtimestamp(e.trf_available_ns // 10**9, NY).date() >= prior.date()
            and e.trf_ratio is not None
            and e.trf_ratio >= 0.30
            and e.volume_buildup_ratio is not None
            and e.volume_buildup_ratio >= 2
            and all(value == e.direction for value in values)
        )
    if (
        e.wick_fraction is None
        or e.extension_natr is None
        or e.climax_idx is None
        or e.brk_idx is None
        or e.entry_idx is None
    ):
        return None
    confirmed = (
        e.wick_fraction >= 0.35
        and e.extension_natr >= 2
        and e.climax_idx < e.brk_idx <= e.entry_idx
    )
    if e.prior_exit_ns is None or e.cooldown_bars is None:
        return None
    elapsed = e.signal_bar_close_ns - e.prior_exit_ns
    return confirmed and e.cooldown_bars >= 1 and elapsed >= e.cooldown_bars * MINUTE


def returns(e: Event, cost: int, *, delayed: bool = False) -> float | None:
    entry = e.delayed_entry_price if delayed else e.entry_price
    if entry is None or e.exit_price is None:
        return None
    if delayed and (e.delayed_entry_ns != e.signal_bar_close_ns + 2 * MINUTE):
        return None
    return (1 if e.direction == "LONG" else -1) * (e.exit_price / entry - 1) * 10_000 - float(
        cost * COST_BPS
    )


def _mean(values: Sequence[float | None]) -> float | None:
    if not values or any(v is None for v in values):
        return None
    return float(np.mean([v for v in values if v is not None]))


def _ratio(numerator: Sequence[float | None], denominator: Sequence[float | None]) -> float | None:
    n, d = _mean(numerator), _mean(denominator)
    return n / d if n is not None and d else None


def _conditional(
    rows: Sequence[Event], condition: str, outcome: str, *, invert: bool = False
) -> float | None:
    if any(getattr(e, condition) is None or getattr(e, outcome) is None for e in rows):
        return None
    return _mean([float(getattr(e, outcome) != invert) for e in rows if getattr(e, condition)])


def metrics(rows: Sequence[Event]) -> Metrics:
    import statsmodels.api as sm

    states = [qualifies(e) for e in rows]
    triggered = (
        [e for e, flag in zip(rows, states, strict=True) if flag] if None not in states else []
    )
    control = _mean([returns(e, 2, delayed=True) for e in triggered])
    primary = _mean([returns(e, 2) for e in triggered])
    paired = []
    if primary is not None and control is not None:
        for e in triggered:
            early, late = returns(e, 2), returns(e, 2, delayed=True)
            if early is None or late is None:
                raise ValueError("incomplete paired return")
            paired.append(early - late)
    hac = None
    if len(paired) >= 3 and np.std(paired) > 1e-12:
        fit = sm.OLS(paired, np.ones((len(paired), 1))).fit(
            cov_type="HAC", cov_kwds={"maxlags": max(1, int(4 * (len(paired) / 100) ** (2 / 9)))}
        )
        hac = float(fit.tvalues[0]) if isfinite(fit.tvalues[0]) else None
    leads = [e.lead_bars for e in triggered]
    quantiles = (
        [float(x) for x in np.percentile([x for x in leads if x is not None], [5, 50])]
        if leads and None not in leads
        else [None, None]
    )
    values = dict(
        control_mean_bps_2x=control,
        edge_vs_control_bps_2x=primary - control
        if primary is not None and control is not None
        else None,
        edge_vs_control_hac_t=hac,
        trigger_precision=_mean([float(e.hit_1r) for e in triggered]),
        lead_time_p05_bars=quantiles[0],
        lead_time_p50_bars=quantiles[1],
        mfe_capture_ratio=_ratio([e.realized_r for e in rows], [e.mfe_r for e in rows]),
        mae_adverse_ratio=_ratio(
            [max(0.0, -e.realized_r) if e.realized_r is not None else None for e in rows],
            [e.mae_r for e in rows],
        ),
        gain_protect_capture_bps=_mean([e.gain_protect_saved_bps for e in rows]),
        gain_protect_trigger_rate=_mean(
            [
                None if e.gain_protect_triggered is None else float(e.gain_protect_triggered)
                for e in rows
            ]
        ),
        adverse_cut_savings_bps=_mean([e.adverse_cut_saved_bps for e in rows]),
        fast_sell_precision=_conditional(rows, "fast_sell", "adverse_flip"),
        fast_sell_recall=_conditional(rows, "adverse_flip", "fast_sell"),
        disarm_precision=_conditional(rows, "disarmed", "stop_first", invert=True),
        stop_first_rate=_mean(
            [None if e.stop_first is None else float(e.stop_first) for e in rows]
        ),
    )
    return Metrics.model_validate(
        {"status": MISSING if None in values.values() else "CALIBRATED", **values}
    )


class EB(Strict):
    alpha: FiniteFloat
    beta: FiniteFloat
    vhm: FiniteFloat
    k_bs: Metric
    fallback: Literal["NONE", "NONPOSITIVE_VHM", "MLE_DID_NOT_CONVERGE"]
    posterior_hit_rate: FiniteFloat


def empirical_bayes(groups: Sequence[tuple[int, int]]) -> list[EB]:
    from scipy.optimize import minimize
    from scipy.stats import betabinom

    if not groups or any(not 0 <= s <= n or n <= 0 for s, n in groups):
        raise ValueError("expected valid nonempty success/exposure groups")
    s, n = np.asarray(groups).T
    pooled = float(s.sum() / n.sum())
    p = s / n
    df = len(groups) - 1
    epv = float(np.sum(n * p * (1 - p)) / (n.sum() - len(n))) if n.sum() > len(n) else 0.0
    correction = float(n.sum() - np.sum(n**2) / n.sum())
    vhm = float((np.sum(n * (p - pooled) ** 2) - df * epv) / correction) if correction else 0.0
    fallback = "NONE"
    k_bs = None
    if vhm <= 0:
        fallback = "NONPOSITIVE_VHM"
    else:
        k_bs = epv / vhm
    result = minimize(
        lambda x: -float(betabinom.logpmf(s, n, *np.exp(x)).sum()),
        np.zeros(2),
        bounds=[(-10.0, 10.0)] * 2,
        method="L-BFGS-B",
    )
    if vhm <= 0 or not result.success or not isfinite(result.fun):
        if vhm > 0:
            fallback = "MLE_DID_NOT_CONVERGE"
        # Predeclared neutral pseudocount fallback with smoothed pooled mean.
        center = (float(s.sum()) + 0.5) / (float(n.sum()) + 1)
        alpha, beta = 15 * center, 15 * (1 - center)
    else:
        alpha, beta = (float(x) for x in np.exp(result.x))
    return [
        EB(
            alpha=alpha,
            beta=beta,
            vhm=vhm,
            k_bs=k_bs,
            fallback=fallback,
            posterior_hit_rate=(success + alpha) / (total + alpha + beta),
        )
        for success, total in groups
    ]


class Shadow(Strict):
    mode: Literal["SHADOW_ONLY"] = "SHADOW_ONLY"
    threshold: Metric = None
    reference_ucb: Metric = None
    online_lcb: Metric = None
    harmful_shift_detected: bool | None = None


def shadow(rows: Sequence[Event]) -> Shadow:
    from mapie.exchangeability_testing import RiskMonitoring

    if len(rows) < 16:
        return Shadow()
    mid = len(rows) // 2
    if max(e.label_end_ns for e in rows[:mid]) >= rows[mid].signal_bar_close_ns:
        return Shadow()  # Reference labels were not yet known at the monitoring boundary.
    hit = np.asarray([e.hit_1r for e in rows], dtype=int)
    monitor = RiskMonitoring(risk="accuracy", warn=False)
    monitor.compute_threshold(np.ones_like(hit[:mid]), hit[:mid])
    monitor.update(np.ones_like(hit[mid:]), hit[mid:])
    return Shadow(
        threshold=monitor.threshold,
        reference_ucb=monitor.reference_risk_upper_bound,
        online_lcb=monitor.online_risk_lower_bound_latest,
        harmful_shift_detected=monitor.harmful_shift_detected,
    )


class L1(Strict):
    side: Literal["BUY", "SELL"]
    queue_model: Literal["RiskAdverseQueueModel"] = "RiskAdverseQueueModel"
    orders_evaluated: int = Field(gt=0)
    passive_orders_submitted: int = Field(ge=0)
    passive_fills: int = Field(ge=0)
    partial_fills: int = Field(ge=0)
    markout_bps: FiniteFloat


def replay_l1(rows: Sequence[Event], feeds: Mapping[str, tuple[Any, Any]]) -> L1 | None:
    """Only complete signal-conditioned slices are replayed; all clocks precede price access."""
    import polars as pl

    from tier0_sota.research import evaluate_hftbacktest_queue_markout

    if not rows or any(e.event_id not in feeds for e in rows):
        return None
    tasks = [(e, *feeds[e.event_id]) for e in rows]
    for e, quotes, trades in tasks:
        for frame in (quotes, trades):
            if frame.is_empty() or frame.schema.get("t_ns") != pl.Int64:
                return None
            for ts in frame["t_ns"]:
                if fit_ns(ts) > e.label_end_ns:
                    raise ValueError("L1 extends past the decision label")
    for e, quotes, trades in tasks:
        for frame, names in ((quotes, ("bp", "bs", "ap", "as")), (trades, ("p", "s"))):
            for col in names:
                if (
                    col not in frame.columns
                    or not frame[col].dtype.is_numeric()
                    or not all(v is not None and isfinite(v) and v > 0 for v in frame[col])
                ):
                    return None
        if (
            quotes.select((pl.col("bp") > pl.col("ap")).any()).item()
            or not min(quotes["t_ns"]) < e.signal_bar_close_ns < max(quotes["t_ns"])
            or max(quotes["t_ns"]) != e.label_end_ns
        ):
            return None
    side = "BUY" if rows[0].direction == "LONG" else "SELL"
    markouts = []
    submitted = partial = 0
    for e, quotes, trades in tasks:
        r = evaluate_hftbacktest_queue_markout(
            quotes,
            trades,
            symbol=e.symbol,
            side=side,
            entry_ts_ns=e.signal_bar_close_ns,
            horizon_ns=e.label_end_ns - e.signal_bar_close_ns,
        )
        submitted += int(r["passive_order_submitted"])
        partial += int(r["partially_filled"])
        if r["passive_filled"]:
            if not isfinite(r["markout_bps"]) or not r["fill_price"]:
                return None
            markouts.append(r["markout_bps"])
    return (
        L1(
            side=side,
            orders_evaluated=len(rows),
            passive_orders_submitted=submitted,
            partial_fills=partial,
            passive_fills=len(markouts),
            markout_bps=float(np.mean(markouts)),
        )
        if markouts
        else None
    )


class Gates(Strict):
    hftbacktest_l1_markout: bool
    return_positive: bool
    cpcv_oos_positive: bool
    dsr_pbo_credible: bool
    hansen_spa_significant: bool
    hac_t_stat_significant: bool


class Falsification(Strict):
    cost_mult: Literal[1, 2]
    round_trip_cost_bps: Exact
    n_trials_total: int = Field(ge=1)
    cpcv_splits: int
    cpcv_oos_paths: int
    cpcv_min_samples: Literal[48]
    gates: Gates
    promoted: bool


def falsification(rows: Sequence[Event], l1: L1 | None, cost: Literal[1, 2]) -> Falsification:

    values = [returns(e, cost) for e in rows]
    sample = [v / 10_000 for v in values if v is not None] if None not in values else []
    if cpcv_min_samples() != 48:
        raise ValueError("unexpected upstream CPCV contract")
    result = falsify_trade_returns(np.asarray(sample), n_trials_total=1)
    raw = result["gate_checks"]
    # The upstream optional-L1 wrapper treats None as passing. Never use it here.
    gate1 = (
        l1 is not None
        and bool(rows)
        and l1.orders_evaluated == len(rows)
        and l1.passive_fills >= 16
        and l1.partial_fills == 0
        and l1.passive_fills <= l1.passive_orders_submitted == len(rows)
        and l1.side == ("BUY" if rows[0].direction == "LONG" else "SELL")
        and isfinite(l1.markout_bps)
        and l1.markout_bps >= -20.0
    )
    gates = Gates(
        hftbacktest_l1_markout=gate1, **{k.split("_", 1)[1]: bool(v) for k, v in raw.items()}
    )
    # No honest PBO estimate from one predeclared rule. Upstream Gate 4 stays closed.
    return Falsification(
        cost_mult=cost,
        round_trip_cost_bps=str(COST_BPS * cost),
        n_trials_total=1,
        cpcv_min_samples=48,
        cpcv_splits=int(result["cpcv_splits"]),
        cpcv_oos_paths=int(result["cpcv_oos_paths"]),
        gates=gates,
        promoted=all(gates.model_dump().values()),
    )


class Slice(Strict):
    symbol: str
    kind: Kind
    direction: Direction
    session: Session
    liq_cohort: str
    samples: int
    metrics: Metrics
    empirical_bayes: EB
    risk_monitoring: Shadow
    l1: L1 | None
    falsification: list[Falsification]


class Manifest(Strict):
    window: Literal["FIT"] = "FIT"
    fit_cutoff_ns: Literal[1790899200000000000] = FIT_NS
    wall_date: Literal["2026-10-15"] = WALL
    holdout_outcome_reads: Literal[0] = 0
    broker_calls: Literal[0] = 0
    promotion_eligible: Literal[False] = False
    source: Literal["TABLE2", "SYNTHETIC"]


class PilotContract(Strict):
    schema_version: Literal["tier0.node-pilot-receipt.v1"] = "tier0.node-pilot-receipt.v1"
    installed_nautilus: Literal["2.0.0rc9"]
    status: Literal["SCHEMA_ONLY_NO_FIT_RECEIPT"] = "SCHEMA_ONLY_NO_FIT_RECEIPT"
    live_activation_evidence: Literal[False] = False


class Scorecard(Manifest):
    schema_version: Literal["tier0.decision-quality-scorecard.v1"] = (
        "tier0.decision-quality-scorecard.v1"
    )
    nautilus_pilot: PilotContract
    slices: list[Slice]


class StagePreset(Strict):
    symbol: str
    side: Direction
    session: Session
    order_type: Literal["STOP_MARKET", "STOP_LIMIT"]
    limit_collar_bps: Exact
    natr_pct: Exact
    spread_bps: Exact
    entry_price: Exact
    qty: Literal[1] = 1
    auto_reverse: Literal[False] = False
    auto_reentry: Literal[False] = False

    @model_validator(mode="after")
    def session_guard(self) -> StagePreset:
        _, schedules = select_pooled_trailing_schedule(Decimal(self.natr_pct))
        profile = get_session_protection_profile(self.session, schedules)
        if (
            self.order_type != profile.order_mode
            or Decimal(self.limit_collar_bps) != profile.limit_collar_bps
        ):
            raise ValueError("unsafe session order type or collar")
        if self.session != "RTH" and Decimal(self.spread_bps) > Decimal(self.limit_collar_bps):
            raise ValueError("spread exceeds outside-hours collar")
        return self


class StageKwargs(Strict):
    preset: StagePreset
    live_intake: Literal[False] = False


class FastSell(Strict):
    ema_vwap_break_bars: int = Field(ge=1, le=60)
    adverse_cut_r: Exact
    trigger_r: Exact


class CalibrationMetadata(Strict):
    min_trailing_pct: Exact
    gain_protect_arm_r: Exact
    gain_protect_lock_floor_r: Exact
    fast_sell_trend_change_threshold: FastSell
    outside_hours_max_spread_bps: Exact
    outside_hours_extended_hours: bool


class Preset(Strict):
    symbol: str
    direction: Direction
    session: Session
    liq_cohort: str
    natr_bucket: Literal["LOW", "MEDIUM", "HIGH"]
    last_evidence_ns: int
    samples: int = Field(ge=1)
    status: Literal["CALIBRATED_SHADOW", "UNCALIBRATED_MISSING_ENRICHED_EVIDENCE"]
    promotion_eligible: Literal[False] = False
    stage_kwargs: StageKwargs | None
    calibration_metadata: CalibrationMetadata | None

    @model_validator(mode="after")
    def invariants(self) -> Preset:
        fit_ns(self.last_evidence_ns)
        stage, meta = self.stage_kwargs, self.calibration_metadata
        if self.status == MISSING:
            if stage is not None or meta is not None:
                raise ValueError("uncalibrated preset cannot carry an actionable payload")
            return self
        if stage is None or meta is None:
            raise ValueError("missing preset data")
        p = stage.preset
        if (p.symbol, p.side, p.session, bucket(Decimal(p.natr_pct))) != (
            self.symbol,
            self.direction,
            self.session,
            self.natr_bucket,
        ):
            raise ValueError("preset lookup key mismatch")
        _, schedules = select_pooled_trailing_schedule(Decimal(p.natr_pct))
        prof = get_session_protection_profile(self.session, schedules)
        if (
            not 0
            < Decimal(meta.min_trailing_pct)
            <= min(prof.initial_max_loss_pct, MAX_STOP_LOSS_PCT)
        ):
            raise ValueError("trailing floor outside risk bounds")
        if not 0 <= Decimal(meta.gain_protect_lock_floor_r) < Decimal(meta.gain_protect_arm_r):
            raise ValueError("invalid gain-protect lock")
        if (
            not 0 < Decimal(meta.fast_sell_trend_change_threshold.adverse_cut_r) <= 1
            or not 0 < Decimal(meta.fast_sell_trend_change_threshold.trigger_r) <= 1
        ):
            raise ValueError("fast-sell thresholds outside (0, 1] R")
        if meta.outside_hours_extended_hours != (self.session != "RTH"):
            raise ValueError("extended-hours flag mismatch")
        if (
            self.session != "RTH"
            and not 0 <= Decimal(meta.outside_hours_max_spread_bps) <= prof.limit_collar_bps
        ):
            raise ValueError("spread bound exceeds collar")
        return self


class Presets(Manifest):
    schema_version: Literal["tier0.lossless-24x5-preset-calibration.v1"] = (
        "tier0.lossless-24x5-preset-calibration.v1"
    )
    presets: list[Preset]


def bucket(natr: Decimal) -> Literal["LOW", "MEDIUM", "HIGH"]:
    if not natr.is_finite() or natr <= 0:
        raise ValueError("invalid NATR fraction")
    return "LOW" if natr < Decimal(".01") else "MEDIUM" if natr < Decimal(".025") else "HIGH"


def _decimal_str(d: Decimal) -> str:
    return format(d, "f")


def calibrate_preset(rows: Sequence[Event]) -> Preset:
    """Conservative empirical order statistics; require eight complete observations."""
    e = rows[-1]
    natr = Decimal(str(e.natr_pit))
    _, schedules = select_pooled_trailing_schedule(natr)
    prof = get_session_protection_profile(e.session, schedules)
    key = dict(
        symbol=e.symbol,
        direction=e.direction,
        session=e.session,
        liq_cohort=e.liq_cohort,
        natr_bucket=bucket(natr),
        last_evidence_ns=max(x.label_end_ns for x in rows),
        samples=len(rows),
    )
    empty = Preset.model_validate(
        key | dict(status=MISSING, stage_kwargs=None, calibration_metadata=None)
    )
    columns = (
        "spread_bps",
        "trail_required_pct",
        "gain_arm_r",
        "gain_lock_r",
        "ema_vwap_break_bars",
        "adverse_cut_r",
        "fast_sell_trigger_r",
    )
    if len(rows) < 8 or any(getattr(x, col) is None for x in rows for col in columns):
        return empty

    def quantile(col: str, percentile: int) -> Decimal:
        values = sorted(Decimal(getattr(x, col)) for x in rows)
        return values[max(0, (len(values) * percentile + 99) // 100 - 1)]

    spread = quantile("spread_bps", 95)
    collar = prof.limit_collar_bps
    trail = quantile("trail_required_pct", 95)
    arm, lock = quantile("gain_arm_r", 95), quantile("gain_lock_r", 5)
    if (
        not 0 < trail <= min(prof.initial_max_loss_pct, MAX_STOP_LOSS_PCT)
        or (e.session != "RTH" and spread > collar)
        or not 0 <= lock < arm
    ):
        return empty
    return Preset.model_validate(
        key
        | dict(
            status="CALIBRATED_SHADOW",
            stage_kwargs=StageKwargs(
                preset=StagePreset(
                    symbol=e.symbol,
                    side=e.direction,
                    session=e.session,
                    order_type=prof.order_mode,
                    limit_collar_bps=_decimal_str(collar),
                    natr_pct=_decimal_str(natr),
                    spread_bps=_decimal_str(spread),
                    entry_price=_decimal_str(Decimal(str(e.entry_price))),
                )
            ),
            calibration_metadata=CalibrationMetadata(
                min_trailing_pct=_decimal_str(trail),
                gain_protect_arm_r=_decimal_str(arm),
                gain_protect_lock_floor_r=_decimal_str(lock),
                fast_sell_trend_change_threshold=FastSell(
                    ema_vwap_break_bars=int(quantile("ema_vwap_break_bars", 95)),
                    adverse_cut_r=_decimal_str(quantile("adverse_cut_r", 95)),
                    trigger_r=_decimal_str(quantile("fast_sell_trigger_r", 95)),
                ),
                outside_hours_max_spread_bps=_decimal_str(spread),
                outside_hours_extended_hours=e.session != "RTH",
            ),
        )
    )


def select_preset(
    manifest: Presets,
    *,
    symbol: str,
    direction: Direction,
    session: Session,
    liq_cohort: str,
    natr_pit: Exact,
    spread_bps: Exact,
    asof_ns: int,
) -> StageKwargs | None:
    asof = fit_ns(asof_ns)
    natr, spread = Decimal(natr_pit), Decimal(spread_bps)
    key = (symbol, direction, session, liq_cohort, bucket(natr))
    if not spread.is_finite() or spread < 0 or manifest.source == "SYNTHETIC":
        return None
    matched = [
        p
        for p in manifest.presets
        if (p.symbol, p.direction, p.session, p.liq_cohort, p.natr_bucket) == key
    ]
    if len(matched) != 1:
        return None
    p = matched[0]
    if (
        p.stage_kwargs is None
        or p.calibration_metadata is None
        or not 0 <= asof - p.last_evidence_ns <= 7 * 24 * 60 * MINUTE
        or spread > Decimal(p.calibration_metadata.outside_hours_max_spread_bps)
    ):
        return None
    _, schedules = select_pooled_trailing_schedule(natr)
    prof = get_session_protection_profile(session, schedules)
    if Decimal(p.calibration_metadata.min_trailing_pct) > min(
        prof.initial_max_loss_pct, MAX_STOP_LOSS_PCT
    ) or (session != "RTH" and spread > prof.limit_collar_bps):
        return None
    payload = p.stage_kwargs.preset.model_dump() | dict(
        natr_pct=_decimal_str(natr),
        spread_bps=_decimal_str(spread),
        limit_collar_bps=_decimal_str(prof.limit_collar_bps),
    )
    return StageKwargs(preset=StagePreset.model_validate(payload))


def build(
    rows: Sequence[Mapping[str, Any]],
    *,
    source: Literal["TABLE2", "SYNTHETIC"],
    l1_feeds: Mapping[str, tuple[Any, Any]] | None = None,
) -> tuple[Scorecard, Presets]:
    seal(rows)
    events = sorted(
        (Event.model_validate(row) for row in rows),
        key=lambda e: (e.signal_bar_close_ns, e.event_id),
    )
    if not events or len({e.event_id for e in events}) != len(events):
        raise ValueError("expected unique, nonempty decisions")
    groups: dict[tuple[str, Kind, Direction, Session, str], list[Event]] = defaultdict(list)
    preset_groups: dict[tuple[str, Direction, Session, str, str], list[Event]] = defaultdict(list)
    for e in events:
        groups[e.symbol, e.event_kind, e.direction, e.session, e.liq_cohort].append(e)
        preset_groups[
            e.symbol, e.direction, e.session, e.liq_cohort, bucket(Decimal(str(e.natr_pit)))
        ].append(e)
    cohort_keys: dict[
        tuple[Kind, Direction, Session, str], list[tuple[str, Kind, Direction, Session, str]]
    ] = defaultdict(list)
    for key in sorted(groups):
        cohort_keys[key[1:]].append(key)
    eb: dict[tuple[str, Kind, Direction, Session, str], EB] = {}
    for keys in cohort_keys.values():
        fits = empirical_bayes([(sum(e.hit_1r for e in groups[k]), len(groups[k])) for k in keys])
        eb.update(zip(keys, fits, strict=True))
    slices = []
    for key, part in sorted(groups.items()):
        sym, kind, direction, session, liq = key
        l1 = replay_l1(part, l1_feeds) if l1_feeds is not None else None
        slices.append(
            Slice(
                symbol=sym,
                kind=kind,
                direction=direction,
                session=session,
                liq_cohort=liq,
                samples=len(part),
                metrics=metrics(part),
                empirical_bayes=eb[key],
                risk_monitoring=shadow(part),
                l1=l1,
                falsification=[falsification(part, l1, 1), falsification(part, l1, 2)],
            )
        )
    return Scorecard(
        source=source,
        nautilus_pilot=PilotContract.model_validate(
            {"installed_nautilus": version("nautilus_trader")}
        ),
        slices=slices,
    ), Presets(
        source=source, presets=[calibrate_preset(part) for _, part in sorted(preset_groups.items())]
    )


def gauge_points(scorecard: Scorecard) -> list[tuple[str, dict[str, str], float]]:
    """One point per fixed label tuple; arithmetic aggregation of slice gate outcomes."""
    values: dict[tuple[Kind, Direction, Session, int], list[float]] = defaultdict(list)
    for s in scorecard.slices:
        for f in s.falsification:
            values[s.kind, s.direction, s.session, f.cost_mult].append(float(f.promoted))
    return [
        (
            "tier0_decision_quality_slice_pass_rate",
            dict(kind=k, direction=d, session=s, cost_mult=str(c)),
            sum(v) / len(v),
        )
        for (k, d, s, c), v in sorted(values.items())
    ]


def log_local_mlflow(path: Path, *, tracking_uri: str | None = None) -> str | None:
    if tracking_uri is None:
        return None
    from urllib.parse import urlsplit

    from mlflow.tracking import MlflowClient

    uri = urlsplit(tracking_uri)
    if (
        uri.scheme != "file"
        or uri.netloc
        or not uri.path.startswith("/")
        or uri.query
        or uri.fragment
    ):
        raise ValueError("select an explicit local file:// MLflow store")
    client = MlflowClient(tracking_uri=tracking_uri)
    name = "tier0-decision-quality"
    experiment = client.get_experiment_by_name(name)
    experiment_id = (
        experiment.experiment_id
        if experiment
        else client.create_experiment(
            name, artifact_location=(Path(uri.path) / "artifacts").as_uri()
        )
    )
    run = client.create_run(experiment_id)
    try:
        client.log_artifact(run.info.run_id, str(path))
    except Exception:
        client.set_terminated(run.info.run_id, status="FAILED")
        raise
    client.set_terminated(run.info.run_id)
    return run.info.run_id


SCHEMA_FILES: dict[str, tuple[type[Scorecard] | type[Presets], str]] = {
    "tier0.decision-quality-scorecard.v1": (Scorecard, "decision_quality_scorecard.v1.schema.json"),
    "tier0.lossless-24x5-preset-calibration.v1": (
        Presets,
        "lossless_24x5_preset_calibration.v1.schema.json",
    ),
}


def _validate(data: dict[str, Any], schema_dir: Path) -> Scorecard | Presets:
    model, file = SCHEMA_FILES[data["schema_version"]]
    schema = json.loads((schema_dir / file).read_text())
    Draft202012Validator.check_schema(schema)
    Draft202012Validator(schema).validate(data)
    return model.model_validate(data)


def _hash(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _private_file(directory: Path, payload: bytes) -> Path:
    fd, name = tempfile.mkstemp(dir=directory, prefix=".decision-quality-")
    path = Path(name)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
    except BaseException:
        path.unlink(missing_ok=True)
        raise
    return path


def _sidecar(path: Path) -> Path:
    return path.with_name(path.name + ".sha256")


def publish(path: Path, manifest: Scorecard | Presets, *, schema_dir: Path) -> str:
    """Cooperating readers see a consistent pair; crash mismatches fail readback."""
    data = manifest.model_dump(mode="json")
    _validate(data, schema_dir)
    payload = (json.dumps(data, sort_keys=True, allow_nan=False, indent=2) + "\n").encode()
    with path.with_suffix(".lock").open("a+b") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        tmp = _private_file(path.parent, payload)
        side = None
        try:
            digest = _hash(tmp)
            side = _private_file(path.parent, (digest + "\n").encode())
            os.replace(tmp, path)
            os.replace(side, _sidecar(path))
            dir_fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
            try:
                os.fsync(dir_fd)
            finally:
                os.close(dir_fd)
        finally:
            tmp.unlink(missing_ok=True)
            if side is not None:
                side.unlink(missing_ok=True)
    return digest


def verify(path: Path, *, schema_dir: Path, expected_schema: str) -> Scorecard | Presets:
    with path.with_suffix(".lock").open("a+b") as lock:
        fcntl.flock(lock, fcntl.LOCK_SH)
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != _sidecar(path).read_text().strip():
            raise ValueError("manifest SHA-256 mismatch")
        decoded = json.loads(data)
        if decoded.get("schema_version") != expected_schema:
            raise ValueError("unexpected manifest contract")
        return _validate(decoded, schema_dir)
