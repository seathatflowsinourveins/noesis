"""Offline FIT-only decision attribution. No staging, execution or market-data discovery.

Input rows are Table-2 playback events, optionally joined with the columns of
`tier0_sota.table2_event_enrichment` on `event_id`. The two manifests built here, the
decision-quality scorecard and the 24/5 preset calibration, are shadow-only evidence:
`promotion_eligible` and `live_intake` are always false, no code on main reads either
contract, and no preset field changes an order today.
"""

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
from pydantic import BaseModel, ConfigDict, Field, FiniteFloat, model_validator

from tier0_sota.conviction import (
    DEFAULT_CLIMAX_EXTENSION_NATR_MIN,
    DEFAULT_CLIMAX_VOL_RATIO_MIN,
    DEFAULT_CLIMAX_WICK_REJECTION_MIN,
    DEFAULT_MAX_MARGIN_LEVERAGE,
    DEFAULT_MIN_EVENTS_FOR_MAX_LEVERAGE,
    DEFAULT_REGT_OVERNIGHT_MULT,
    DEFAULT_RTH_INTRADAY_MAX_MULT,
    DEFAULT_SCARCITY_PRIOR_STRENGTH,
    VERIFIED_LEVERAGED_PROXY_MAP,
)
from tier0_sota.engine import (
    TCA_CALIBRATED_COST_BPS_1X,
    get_session_protection_profile,
    select_pooled_trailing_schedule,
)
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
# Historical Table-2 rows carry no verified native managed exits until a separate
# preregistered native-engine study produces them.
UNAVAILABLE = "MANAGED_EXIT_UNAVAILABLE"
COST_BPS = TCA_CALIBRATED_COST_BPS_1X * 2  # round trip at the engine's calibrated TCA cost
MIN_EVENTS = DEFAULT_MIN_EVENTS_FOR_MAX_LEVERAGE  # 8
K_PRIOR = DEFAULT_SCARCITY_PRIOR_STRENGTH  # 15
DISARM_BELOW = 65.0  # ADR-0039 decisive confidence below which a setup is a false alarm
CLIMAX_BVR_MIN = float(DEFAULT_CLIMAX_VOL_RATIO_MIN)  # 3.50
CLIMAX_WICK_MIN = float(DEFAULT_CLIMAX_WICK_REJECTION_MIN)  # 0.35
CLIMAX_EXTENSION_NATR_MIN = float(DEFAULT_CLIMAX_EXTENSION_NATR_MIN)  # 2.00
SMALL_CAP_LEVERAGE_CAP = Decimal("0.50")
Direction = Literal["LONG", "SHORT"]
Session = Literal["PRE_MARKET", "RTH", "AFTER_HOURS", "OVERNIGHT"]
Kind = Literal["IGNITION", "REVERSAL", "REENTRY"]
Tier = Literal[
    "TIER_1_MEGA_FLAGSHIP_LIQUID",
    "TIER_2_MID_INSTITUTIONAL_LIQUID",
    "TIER_3_SMALL_CAP_OR_WIDE_SPREAD",
]
T1: Tier = "TIER_1_MEGA_FLAGSHIP_LIQUID"
T2: Tier = "TIER_2_MID_INSTITUTIONAL_LIQUID"
T3: Tier = "TIER_3_SMALL_CAP_OR_WIDE_SPREAD"
TIERS: Mapping[str, Tier] = {T1: T1, T2: T2, T3: T3}
SESSIONS: tuple[Session, ...] = ("PRE_MARKET", "RTH", "AFTER_HOURS", "OVERNIGHT")
# ADR-0039 spread limit per tier; ADR-0044 quarantines anything wider than 35 bps.
TIER_SPREAD_LIMIT_BPS: Mapping[str, Decimal] = {
    T1: Decimal("8"),
    T2: Decimal("18"),
    T3: Decimal("35"),
}
Metric = FiniteFloat | None
Exact = Annotated[str, Field(pattern=r"^(0|[1-9][0-9]*)(\.[0-9]+)?$")]


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False, frozen=True)


def fit_ns(value: object) -> int:
    if type(value) is not int or not 0 < value <= FIT_NS:
        raise ValueError("expected UTC int64 epoch nanoseconds inside FIT")
    return value


# Outcome columns of a managed exit (SYNTHETIC fixtures only). A row that carries any of
# them must also carry `exit_ns`, so the exit can be placed inside the row's label window.
MANAGED_OUTCOMES = (
    "exit_price", "realized_r", "mae_r", "gain_protect_triggered", "gain_protect_saved_bps",
    "adverse_cut_saved_bps", "fast_sell", "adverse_flip",
)  # fmt: skip
OUTCOME_CLOCKS = ("label_end_ns", "delayed_entry_ns", "exit_ns")

# Exact partition of Event fields for historical TABLE2 rows:
# - HISTORICAL_EVENT_FIELDS: admissible on TABLE2 rows (exporter columns + decision-time
#   enrichment + observed 2-minute control open).
# - ASSUMED_PATH_FIELDS: withheld from TABLE2 rows (18 fields from the deleted bar walk
#   plus prior_exit_ns, cooldown_bars and spread_bps, which no historical producer emits).
HISTORICAL_EVENT_FIELDS: tuple[str, ...] = (
    "event_id",
    "symbol",
    "event_kind",
    "direction",
    "session",
    "liq_cohort",
    "quality_tier",
    "signal_bar_close_ns",
    "label_end_ns",
    "entry_price",
    "hit_1r",
    "reversal_hit",
    "mfe_r",
    "natr_daily_pit",
    "feature_asof_ns",
    "trf_available_ns",
    "trf_session",
    "trf_ratio",
    "volume_buildup_ratio",
    "mtf_1m",
    "mtf_5m",
    "mtf_15m",
    "mtf_1h",
    "mtf_1d",
    "bar_vol_ratio",
    "decisive_score",
    "delayed_entry_ns",
    "delayed_entry_price",
    "wick_fraction",
    "extension_natr",
    "climax_idx",
    "brk_idx",
    "entry_idx",
    "disarmed",
)
ASSUMED_PATH_FIELDS: tuple[str, ...] = (
    # Deleted bar-walk outcomes & winner-noise fields (18)
    "replay_mfe_r",
    "exit_price",
    "exit_ns",
    "lead_bars",
    "realized_r",
    "mae_r",
    "gain_protect_triggered",
    "gain_protect_saved_bps",
    "adverse_cut_saved_bps",
    "fast_sell",
    "adverse_flip",
    "stop_first",
    "trail_required_pct",
    "ema_vwap_break_bars",
    "adverse_cut_r",
    "fast_sell_trigger_r",
    "gain_arm_r",
    "gain_lock_r",
    # Supplied by no historical TABLE2 producer (3)
    "prior_exit_ns",
    "cooldown_bars",
    "spread_bps",
)
ASSUMED_PATH_COLUMNS: tuple[str, ...] = ASSUMED_PATH_FIELDS + (
    "exit_cause",
    "managed_stop_frac",
    "replay_hit_1r",
    "same_bar_booking",
    "same_bar_rule_dependent",
    "exit_depends_on_booking",
    "label_hit_depends_on_booking",
)
FILL_DERIVED_METRICS: tuple[str, ...] = (
    "control_mean_bps_2x",
    "edge_vs_control_bps_2x",
    "edge_vs_control_hac_t",
    "lead_time_p05_bars",
    "lead_time_p50_bars",
    "mfe_capture_ratio",
    "mae_adverse_ratio",
    "gain_protect_capture_bps",
    "gain_protect_trigger_rate",
    "adverse_cut_savings_bps",
    "fast_sell_precision",
    "fast_sell_recall",
    "disarm_precision",
    "stop_first_rate",
)


def seal(rows: Sequence[Mapping[str, Any]]) -> None:
    """Read only clocks until every row has passed, including optional feature clocks.

    A managed exit lies inside its row's label window: at or after the signal bar's close
    (an exit at the next bar's open carries that same time) and at or before the label end,
    which is itself inside FIT.
    """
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
        if (ts := row.get("exit_ns")) is not None:
            if type(ts) is not int or not 0 < ts <= FIT_NS:
                raise ValueError("managed exit is not a clock inside FIT")
            if not signal <= ts <= end:
                raise ValueError("managed exit outside its label window")
    for row in rows:
        if row.get("exit_ns") is None and any(row.get(k) is not None for k in MANAGED_OUTCOMES):
            raise ValueError("managed outcome without its exit clock")


def is_leveraged_etf(symbol: str) -> bool:
    return any(
        symbol in (spec.long_proxy, spec.short_proxy)
        for spec in VERIFIED_LEVERAGED_PROXY_MAP.values()
    )


def leverage_ceiling(
    *,
    tier: str,
    session: str,
    symbol: str = "",
    macro_aligned: bool = True,
    stressed: bool = False,
) -> Decimal:
    """Highest notional multiple a tier may reach. Calibration may only land at or below it.

    Small-cap or wide-spread names and stressed markets stop at 0.50x. A leveraged or
    inverse ETF never stacks margin. Only a regime-aligned Tier 1 name in regular hours
    reaches the 4.00x intraday bound; every other liquid case stops at Reg-T 2.00x, and a
    liquid name against the regime at 1.00x.
    """
    if tier not in TIERS or session not in SESSIONS:
        raise ValueError("unknown tier or session")
    if tier == T3 or stressed:
        return SMALL_CAP_LEVERAGE_CAP
    if is_leveraged_etf(symbol):
        return Decimal("1.00")
    if not macro_aligned:
        return Decimal("1.00")
    if tier == T1 and session == "RTH":
        return DEFAULT_RTH_INTRADAY_MAX_MULT
    return min(DEFAULT_REGT_OVERNIGHT_MULT, DEFAULT_MAX_MARGIN_LEVERAGE)


class Event(Strict):
    """One Table-2 playback event, optionally joined with its enrichment columns on `event_id`.

    The exporter's columns keep its names and meanings. It leaves `hit_1r` and `mfe_r` null on
    REVERSAL rows, whose outcome flag is `reversal_hit`. Its `natr_pit` is a 1-minute measure
    and is not read here: schedule buckets use the enrichment's daily `natr_daily_pit`.
    R is the exporter's `entry_price * stop_frac` throughout.
    """

    event_id: str = Field(min_length=1)
    symbol: str = Field(pattern=r"^[A-Z][A-Z0-9.\-]{0,14}$")
    event_kind: Kind
    direction: Direction
    session: Session
    liq_cohort: str = Field(min_length=1)
    quality_tier: Tier | None = None
    signal_bar_close_ns: int
    label_end_ns: int
    entry_price: FiniteFloat = Field(gt=0)
    hit_1r: bool | None = None
    reversal_hit: bool | None = None
    mfe_r: FiniteFloat | None = Field(default=None, ge=0)
    replay_mfe_r: FiniteFloat | None = Field(default=None, ge=0)
    natr_daily_pit: FiniteFloat | None = Field(default=None, gt=0)
    feature_asof_ns: int | None = None
    trf_available_ns: int | None = None
    trf_session: str | None = None
    trf_ratio: FiniteFloat | None = Field(default=None, ge=0, le=1)
    volume_buildup_ratio: FiniteFloat | None = Field(default=None, ge=0)
    mtf_1m: Direction | None = None
    mtf_5m: Direction | None = None
    mtf_15m: Direction | None = None
    mtf_1h: Direction | None = None
    mtf_1d: Direction | None = None
    bar_vol_ratio: FiniteFloat | None = Field(default=None, ge=0)
    decisive_score: FiniteFloat | None = Field(default=None, ge=0, le=100)
    delayed_entry_ns: int | None = None
    delayed_entry_price: FiniteFloat | None = Field(default=None, gt=0)
    exit_price: FiniteFloat | None = Field(default=None, gt=0)
    exit_ns: int | None = None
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
        if (self.reversal_hit if self.event_kind == "REVERSAL" else self.hit_1r) is None:
            raise ValueError("event lacks the outcome flag of its kind")
        return self

    @property
    def won(self) -> bool:
        """Reached +1R before its stop: `reversal_hit` on a REVERSAL row, else `hit_1r`."""
        return bool(self.reversal_hit if self.event_kind == "REVERSAL" else self.hit_1r)

    @property
    def mfe(self) -> float | None:
        """Favorable excursion in R: the exporter's `mfe_r`, else the enrichment's replay."""
        return self.mfe_r if self.mfe_r is not None else self.replay_mfe_r


def holdout_outcome_reads(events: Sequence[Event]) -> int:
    """Decisions with an outcome clock after the FIT cutoff. A manifest can only publish 0."""
    return sum(
        any((ts := getattr(e, key)) is not None and ts > FIT_NS for key in OUTCOME_CLOCKS)
        for e in events
    )


ControlState = Literal[
    "EXECUTABLE", "AT_EXIT", "AFTER_EXIT", "NO_CONTROL_BAR", "NO_MANAGED_EXIT", "REFUSED"
]
CONTROL_DELAY_NS = 2 * MINUTE  # the control enters two minutes after the signal bar's close


def control_state(e: Event) -> ControlState:
    """Whether a decision has a paired control. Every control number is decided here.

    The control is the same decision entered two minutes late, at the open of the 1-minute
    bar opening exactly two minutes after the signal bar's close.

    - NO_CONTROL_BAR: no clock and no price; no bar opens at the control minute.
    - REFUSED: malformed control (price without clock, clock without price, non-finite or
      non-positive price, clock not two minutes after signal, or half an exit). Never priced.
    - NO_MANAGED_EXIT: well-formed control on a decision with neither exit clock nor exit
      price (historical TABLE2 rows carry no managed exits).
    - AFTER_EXIT, AT_EXIT: a valid control whose entry is after, or at, the exit's time.
    - EXECUTABLE: a valid control that enters strictly before the exit's time.
    """
    clock, price = e.delayed_entry_ns, e.delayed_entry_price
    if clock is None and price is None:
        return "NO_CONTROL_BAR"
    if (
        clock is None
        or price is None
        or not isfinite(price)
        or price <= 0
        or clock != e.signal_bar_close_ns + CONTROL_DELAY_NS
    ):
        return "REFUSED"
    if e.exit_ns is None and e.exit_price is None:
        return "NO_MANAGED_EXIT"
    if e.exit_ns is None or e.exit_price is None:
        return "REFUSED"
    if clock < e.exit_ns:
        return "EXECUTABLE"
    return "AT_EXIT" if clock == e.exit_ns else "AFTER_EXIT"


class Pairing(Strict):
    """Early entry against the two-minute control, over one set of pairs."""

    pairs: int = Field(ge=0)
    control_mean_bps_2x: Metric
    edge_vs_control_bps_2x: Metric
    edge_vs_control_hac_t: Metric


class TimingSensitivity(Strict):
    """The control numbers under three rules for which pairs count. A sensitivity only.

    `exit_after_control_entry` is the committed rule of `control_state` and equals the
    headline. `exit_at_or_after_control_entry` also counts an exit stamped at the control's
    own clock. `all_pairs` counts every valid control, whenever its decision exited.
    """

    all_pairs: Pairing
    exit_at_or_after_control_entry: Pairing
    exit_after_control_entry: Pairing


class Metrics(Strict):
    """Decision metrics of one slice or cell.

    The control is the same decision entered two minutes late, at the open of the bar that
    opens at exactly that minute. Triggered decisions fall into six states: `control_pairs`
    executable, `control_at_exit`, `control_after_exit`, `control_without_managed_exit`
    (valid control with no managed exit), `triggered_without_control` (no bar at the control
    minute) and `control_refused`. Historical Table-2 rows report MANAGED_EXIT_UNAVAILABLE
    where triggered decisions lack native managed exits; `trigger_precision` is a research
    input from the exporter's adverse-first one-minute +1R labels, carries no per-row
    ambiguity mark, and supplies no promotion evidence.
    """

    status: Literal[
        "CALIBRATED",
        "UNCALIBRATED_MISSING_ENRICHED_EVIDENCE",
        "MANAGED_EXIT_UNAVAILABLE",
    ]
    control_mean_bps_2x: Metric
    edge_vs_control_bps_2x: Metric
    edge_vs_control_hac_t: Metric
    control_pairs: int = Field(ge=0)
    control_at_exit: int = Field(ge=0)
    control_after_exit: int = Field(ge=0)
    control_without_managed_exit: int = Field(
        ge=0,
        description=(
            "Triggered decisions with a valid two-minute control open but no managed exit (count)."
        ),
    )
    triggered_without_control: int = Field(ge=0)
    control_refused: int = Field(ge=0)
    control_timing_sensitivity: TimingSensitivity
    trigger_precision: Metric = Field(
        description=(
            "Research input from the exporter's adverse-first one-minute +1R labels (hit_1r / "
            "reversal_hit) over triggered decisions (ratio); carries no per-row ambiguity mark "
            "and supplies no promotion evidence."
        )
    )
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


def _prior_session_trf(e: Event) -> bool:
    """FINRA facility volume of the prior XNYS session, usable from that session's date on."""
    if e.trf_ratio is None or e.trf_available_ns is None or e.trf_session is None:
        return False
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
        and datetime.fromtimestamp(e.trf_available_ns // 10**9, NY).date() >= prior.date()
        and e.trf_ratio >= 0.30
    )


def _cooled_down(e: Event) -> bool:
    if e.prior_exit_ns is None or e.cooldown_bars is None:
        return False
    elapsed = e.signal_bar_close_ns - e.prior_exit_ns
    return e.cooldown_bars >= 1 and elapsed >= e.cooldown_bars * MINUTE


def qualifies(e: Event) -> bool | None:
    """Predeclared trigger rules; never select on the paired outcome.

    None means the export carries no enrichment. With enrichment present, an absent vote,
    TRF reading or climax measure counts against the trigger. A reversal confirmed on its own
    climax bar does not qualify: confirmation must come on a later bar. The exporter emits
    reversals standalone, so the cooldown applies only to a row that names a prior exit.
    """
    if e.feature_asof_ns is None:
        return None
    if e.event_kind in ("IGNITION", "REENTRY"):
        # Unanimous 1m/5m/15m/1h/1D momentum, first-hint volume and dark-pool share.
        early = bool(
            all(v == e.direction for v in (e.mtf_1m, e.mtf_5m, e.mtf_15m, e.mtf_1h, e.mtf_1d))
            and e.volume_buildup_ratio is not None
            and e.volume_buildup_ratio >= 2
            and _prior_session_trf(e)
        )
        return early and (e.event_kind == "IGNITION" or _cooled_down(e))
    # Post-exhaustion climax auto-reverse, flatten first.
    return bool(
        e.bar_vol_ratio is not None
        and e.bar_vol_ratio >= CLIMAX_BVR_MIN
        and e.wick_fraction is not None
        and e.wick_fraction >= CLIMAX_WICK_MIN
        and e.extension_natr is not None
        and e.extension_natr >= CLIMAX_EXTENSION_NATR_MIN
        and e.climax_idx is not None
        and e.brk_idx is not None
        and e.entry_idx is not None
        and e.climax_idx < e.brk_idx <= e.entry_idx
        and ((e.prior_exit_ns is None and e.cooldown_bars is None) or _cooled_down(e))
    )


def returns(e: Event, cost: int, *, delayed: bool = False) -> float | None:
    """Net return in bps of the decision, or of its two-minute control when `delayed`."""
    if delayed and control_state(e) in ("NO_CONTROL_BAR", "NO_MANAGED_EXIT", "REFUSED"):
        return None
    entry = e.delayed_entry_price if delayed else e.entry_price
    if entry is None or e.exit_price is None:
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


def _conditional(rows: Sequence[Event], condition: str, outcome: str) -> float | None:
    """Share of rows with `outcome` among those with `condition`."""
    if any(getattr(e, condition) is None or getattr(e, outcome) is None for e in rows):
        return None
    return _mean([float(getattr(e, outcome)) for e in rows if getattr(e, condition)])


def _pairing(pairs: Sequence[Event]) -> Pairing:
    """Control mean, early-minus-late edge and its HAC t over `pairs`, each a valid control."""
    import statsmodels.api as sm

    early = [returns(e, 2) for e in pairs]
    late = [returns(e, 2, delayed=True) for e in pairs]
    paired = []
    for a, b in zip(early, late, strict=True):
        if a is None or b is None:
            raise ValueError("incomplete paired return")
        paired.append(a - b)
    primary, control = _mean(early), _mean(late)
    hac = None
    if len(paired) >= 3 and np.std(paired) > 1e-12:
        fit = sm.OLS(paired, np.ones((len(paired), 1))).fit(
            cov_type="HAC", cov_kwds={"maxlags": max(1, int(4 * (len(paired) / 100) ** (2 / 9)))}
        )
        hac = float(fit.tvalues[0]) if isfinite(fit.tvalues[0]) else None
    return Pairing(
        pairs=len(paired),
        control_mean_bps_2x=control,
        edge_vs_control_bps_2x=primary - control
        if primary is not None and control is not None
        else None,
        edge_vs_control_hac_t=hac,
    )


def metrics(rows: Sequence[Event]) -> Metrics:
    states = [qualifies(e) for e in rows]
    triggered = (
        [e for e, flag in zip(rows, states, strict=True) if flag] if None not in states else []
    )
    # Early and late entry are compared on the same decisions. `control_state` alone says
    # which of them have a control and which of those controls is executable.
    controls = [control_state(e) for e in triggered]

    def over(*kept: ControlState) -> Pairing:
        return _pairing([e for e, state in zip(triggered, controls, strict=True) if state in kept])

    headline = over("EXECUTABLE")
    leads = [e.lead_bars for e in triggered]
    quantiles = (
        [float(x) for x in np.percentile([x for x in leads if x is not None], [5, 50])]
        if leads and None not in leads
        else [None, None]
    )
    values = dict(
        control_mean_bps_2x=headline.control_mean_bps_2x,
        edge_vs_control_bps_2x=headline.edge_vs_control_bps_2x,
        edge_vs_control_hac_t=headline.edge_vs_control_hac_t,
        trigger_precision=_mean([float(e.won) for e in triggered]),
        lead_time_p05_bars=quantiles[0],
        lead_time_p50_bars=quantiles[1],
        mfe_capture_ratio=_ratio([e.realized_r for e in rows], [e.mfe for e in rows]),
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
        disarm_precision=_conditional(rows, "disarmed", "stop_first"),
        stop_first_rate=_mean(
            [None if e.stop_first is None else float(e.stop_first) for e in rows]
        ),
    )
    counts = dict(
        control_pairs=headline.pairs,
        control_at_exit=controls.count("AT_EXIT"),
        control_after_exit=controls.count("AFTER_EXIT"),
        control_without_managed_exit=controls.count("NO_MANAGED_EXIT"),
        triggered_without_control=controls.count("NO_CONTROL_BAR"),
        control_refused=controls.count("REFUSED"),
    )
    sensitivity = TimingSensitivity(
        all_pairs=over("EXECUTABLE", "AT_EXIT", "AFTER_EXIT"),
        exit_at_or_after_control_entry=over("EXECUTABLE", "AT_EXIT"),
        exit_after_control_entry=headline,
    )
    if None in states:
        status: Literal[
            "CALIBRATED",
            "UNCALIBRATED_MISSING_ENRICHED_EVIDENCE",
            "MANAGED_EXIT_UNAVAILABLE",
        ] = MISSING
    elif triggered and all(e.exit_ns is None and e.exit_price is None for e in triggered):
        status = UNAVAILABLE
    elif None in values.values():
        status = MISSING
    else:
        status = "CALIBRATED"
    return Metrics.model_validate(
        {"status": status} | values | counts | {"control_timing_sensitivity": sensitivity}
    )


class EB(Strict):
    """Empirical-Bayes prior fit on the exporter's adverse-first one-minute +1R labels.

    Research input only: carries no per-row ambiguity mark and supplies no promotion evidence.
    """

    alpha: FiniteFloat = Field(
        description=(
            "Empirical-Bayes Beta alpha parameter fitted on exporter adverse-first +1R labels "
            "(research input)."
        )
    )
    beta: FiniteFloat = Field(
        description=(
            "Empirical-Bayes Beta beta parameter fitted on exporter adverse-first +1R labels "
            "(research input)."
        )
    )
    vhm: FiniteFloat = Field(
        description=(
            "Between-group variance estimate over exporter adverse-first +1R labels "
            "(research input)."
        )
    )
    k_bs: Metric = Field(
        description=(
            "Buhlmann-Straub shrinkage constant over exporter adverse-first +1R labels "
            "(research input)."
        )
    )
    fallback: Literal["NONE", "NONPOSITIVE_VHM", "MLE_DID_NOT_CONVERGE"]
    posterior_hit_rate: FiniteFloat = Field(
        description=(
            "Posterior hit-rate research input from exporter adverse-first +1R labels (ratio); "
            "supplies no promotion evidence."
        )
    )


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
    """Online shift monitor over the exporter's adverse-first one-minute +1R labels.

    Research input only: carries no per-row ambiguity mark and supplies no promotion evidence.
    """

    mode: Literal["SHADOW_ONLY"] = "SHADOW_ONLY"
    threshold: Metric = Field(
        default=None,
        description=(
            "MAPIE risk-monitoring threshold on exporter adverse-first +1R labels (research input)."
        ),
    )
    reference_ucb: Metric = Field(
        default=None,
        description=(
            "Reference upper confidence bound on exporter adverse-first +1R labels "
            "(research input)."
        ),
    )
    online_lcb: Metric = Field(
        default=None,
        description=(
            "Online lower confidence bound on exporter adverse-first +1R labels (research input)."
        ),
    )
    harmful_shift_detected: bool | None = Field(
        default=None,
        description=(
            "Whether shift monitor flagged exporter adverse-first +1R labels (research input); "
            "supplies no promotion evidence."
        ),
    )


def shadow(rows: Sequence[Event]) -> Shadow:
    from mapie.exchangeability_testing import RiskMonitoring

    if len(rows) < 16:
        return Shadow()
    mid = len(rows) // 2
    if max(e.label_end_ns for e in rows[:mid]) >= rows[mid].signal_bar_close_ns:
        return Shadow()  # Reference labels were not yet known at the monitoring boundary.
    hit = np.asarray([e.won for e in rows], dtype=int)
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
        sent, part, markout = research_l1_fill(r)
        submitted += int(sent)
        partial += int(part)
        if r["passive_filled"]:
            if markout is None:
                return None
            markouts.append(markout)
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


class SharedGate1Eligibility(Strict):
    """The shared Gate 1 eligibility check's answer for one L1 replay. Today: unavailable.

    An L1 markout counts as promotion evidence only when the shared eligibility check
    passes its replay. That check belongs to `tier0_sota.research` and does not exist there
    yet. Until it does this type holds one value, and no input, argument or setting
    produces another.
    """

    model_config = ConfigDict(revalidate_instances="always")

    eligible: Literal[False] = Field(
        description=(
            "Whether the shared Gate 1 eligibility check passed this L1 replay. Always false: "
            "the check does not exist in tier0_sota.research yet, so nothing can pass it."
        )
    )
    reason: Literal["SHARED_GATE1_ELIGIBILITY_CHECK_UNAVAILABLE"] = Field(
        description=(
            "Why not eligible. SHARED_GATE1_ELIGIBILITY_CHECK_UNAVAILABLE: the shared check "
            "is missing, whatever the L1 data. It says nothing about whether L1 data was "
            "supplied; own_conditions says that."
        )
    )


def shared_gate1_eligibility() -> SharedGate1Eligibility:
    """The one place this module decides shared Gate 1 eligibility. It takes no input.

    Until `tier0_sota.research` has the shared check, Gate 1 is closed for every L1 feed.
    The change that reopens it replaces this body with a call to that check and widens the
    type above to what the check reports.
    """
    return SharedGate1Eligibility(
        eligible=False, reason="SHARED_GATE1_ELIGIBILITY_CHECK_UNAVAILABLE"
    )


def own_gate1_conditions(
    rows: Sequence[Event], l1: L1 | None
) -> Literal["NO_L1_REPLAY", "NOT_MET", "MET"]:
    """This module's nine conditions on an L1 replay: necessary for Gate 1, never sufficient."""
    if l1 is None:
        return "NO_L1_REPLAY"
    met = (
        bool(rows)
        and l1.orders_evaluated == len(rows)
        and l1.passive_fills >= 16
        and l1.partial_fills == 0
        and l1.passive_fills <= l1.passive_orders_submitted == len(rows)
        and l1.side == ("BUY" if rows[0].direction == "LONG" else "SELL")
        and isfinite(l1.markout_bps)
        and l1.markout_bps >= -20.0
    )
    return "MET" if met else "NOT_MET"


class Gate1(Strict):
    """How the L1 markout gate was decided for one set of triggered decisions."""

    model_config = ConfigDict(revalidate_instances="always")

    own_conditions: Literal["NO_L1_REPLAY", "NOT_MET", "MET"] = Field(
        description=(
            "Diagnostic: the nine conditions the scorecard's own code puts on the L1 replay. "
            "NO_L1_REPLAY: there is no replay, because no L1 data was supplied for these "
            "decisions or the replay refused it. NOT_MET or MET: every order replayed and "
            "submitted, at least 16 full passive fills and no partial one, the order side of "
            "the decisions, and a finite mean markout of at least -20 bps. MET alone never "
            "opens the gate."
        )
    )
    shared_eligibility: SharedGate1Eligibility = Field(
        description="The shared Gate 1 eligibility check's answer for the same replay."
    )

    @property
    def open(self) -> bool:
        return self.own_conditions == "MET" and self.shared_eligibility.eligible


class Gates(Strict):
    hftbacktest_l1_markout: bool
    return_positive: bool
    cpcv_oos_positive: bool
    dsr_pbo_credible: bool
    hansen_spa_significant: bool
    hac_t_stat_significant: bool


# The only place this module names a gate key or an L1 result key of `tier0_sota.research`.
# Gates 2 to 6 come from `falsify_trade_returns(...)["gate_checks"]`; Gate 1 is decided here
# (`Gate1.open`) and never taken from research's optional-L1 wrapper. The statistics
# reported beside the gates (CPCV, DSR, HAC t, SPA p, verdict) are read in `falsification`
# and decide nothing.
RESEARCH_GATE_KEYS: Mapping[str, str] = {
    "return_positive": "2_return_positive",
    "cpcv_oos_positive": "3_cpcv_oos_positive",
    "dsr_pbo_credible": "4_dsr_pbo_credible",
    "hansen_spa_significant": "5_hansen_spa_significant",
    "hac_t_stat_significant": "6_hac_t_stat_significant",
}
RESEARCH_VERDICTS = (
    "PROMOTE",
    "DISCARD",
    "DISCARD_INSUFFICIENT_PATHS",
    "DISCARD_INSUFFICIENT_TRADES",
)
Verdict = Literal[
    "PROMOTE",
    "DISCARD",
    "DISCARD_INSUFFICIENT_PATHS",
    "DISCARD_INSUFFICIENT_TRADES",
    "DISCARD_GATE1_CLOSED",
    "MANAGED_EXIT_UNAVAILABLE",
]
RESEARCH_L1_KEYS = ("passive_order_submitted", "partially_filled", "passive_filled")


def research_gates(result: Mapping[str, Any]) -> dict[str, bool]:
    """Gates 2 to 6 of one `falsify_trade_returns` result; a missing or non-bool key fails."""
    checks = result["gate_checks"]
    if any(type(checks.get(key)) is not bool for key in RESEARCH_GATE_KEYS.values()):
        raise ValueError("research gate_checks no longer carries the expected gate keys")
    return {name: checks[key] for name, key in RESEARCH_GATE_KEYS.items()}


def research_l1_fill(result: Mapping[str, Any]) -> tuple[bool, bool, float | None]:
    """(submitted, partial, markout of a fill) from one `evaluate_hftbacktest_queue_markout`.

    The markout is None when there was no fill or the result gives no finite markout and
    fill price for it, whether research reports that as a number or as None.
    """
    if any(type(result.get(key)) is not bool for key in RESEARCH_L1_KEYS):
        raise ValueError("research L1 markout result no longer carries the expected keys")
    markout, price = result.get("markout_bps"), result.get("fill_price")
    observed = (
        result["passive_filled"]
        and isinstance(markout, (int, float))
        and not isinstance(markout, bool)
        and isfinite(markout)
        and bool(price)
    )
    return (
        result["passive_order_submitted"],
        result["partially_filled"],
        float(markout) if observed and markout is not None else None,
    )


def _finite(value: Any) -> float | None:
    return float(value) if isinstance(value, (int, float)) and isfinite(value) else None


class Falsification(Strict):
    cost_mult: Literal[1, 2]
    round_trip_cost_bps: Exact
    n_trials_total: int = Field(ge=1)
    n_trades: int = Field(ge=0)
    mean_bps: Metric
    cpcv_oos_mean_bps: Metric
    dsr: Metric
    hac_t: Metric
    spa_p: Metric
    verdict: Verdict = Field(
        description=(
            "Final six-gate verdict: PROMOTE iff all six gates pass; DISCARD_GATE1_CLOSED iff "
            "research gates 2-6 pass while Gate 1 stays closed; MANAGED_EXIT_UNAVAILABLE when "
            "triggered decisions lack verified native exits; else research discard reason."
        )
    )
    cpcv_splits: int
    cpcv_oos_paths: int
    cpcv_min_samples: Literal[48]
    gate1: Gate1
    gates: Gates
    promoted: bool

    @model_validator(mode="after")
    def gates_agree(self) -> Falsification:
        if self.gates.hftbacktest_l1_markout != self.gate1.open:
            raise ValueError("Gate 1 needs its own conditions met and shared eligibility")
        if self.promoted != all(self.gates.model_dump().values()):
            raise ValueError("promoted must say exactly whether all six gates are open")
        research_open = all(getattr(self.gates, k) for k in RESEARCH_GATE_KEYS)
        if self.verdict == UNAVAILABLE:
            if (
                self.n_trades != 0
                or any(
                    v is not None
                    for v in (
                        self.mean_bps,
                        self.cpcv_oos_mean_bps,
                        self.dsr,
                        self.hac_t,
                        self.spa_p,
                    )
                )
                or self.cpcv_splits != 0
                or self.cpcv_oos_paths != 0
                or any(getattr(self.gates, k) for k in RESEARCH_GATE_KEYS)
                or self.promoted
            ):
                raise ValueError(
                    "MANAGED_EXIT_UNAVAILABLE requires zero trades, null statistics "
                    "and false research gates"
                )
            return self
        if (self.verdict == "PROMOTE") != self.promoted:
            raise ValueError("verdict PROMOTE requires six-gate promoted=True")
        if (self.verdict == "DISCARD_GATE1_CLOSED") != (research_open and not self.promoted):
            raise ValueError(
                "DISCARD_GATE1_CLOSED requires all five research gates open with promoted=False"
            )
        return self


def falsification(
    rows: Sequence[Event], l1: L1 | None, cost: Literal[1, 2], *, n_trials_total: int = 1
) -> Falsification:
    values = [returns(e, cost) for e in rows]
    missing = sum(v is None for v in values)
    if cpcv_min_samples() != 48:
        raise ValueError("unexpected upstream CPCV contract")
    # The upstream optional-L1 wrapper treats None as passing. Never use it here.
    gate1 = Gate1(
        own_conditions=own_gate1_conditions(rows, l1),
        shared_eligibility=shared_gate1_eligibility(),
    )
    if rows and missing == len(rows):
        gates = Gates(
            hftbacktest_l1_markout=gate1.open,
            **dict.fromkeys(RESEARCH_GATE_KEYS, False),
        )
        return Falsification(
            cost_mult=cost,
            round_trip_cost_bps=str(COST_BPS * cost),
            n_trials_total=n_trials_total,
            n_trades=0,
            mean_bps=None,
            cpcv_oos_mean_bps=None,
            dsr=None,
            hac_t=None,
            spa_p=None,
            verdict=UNAVAILABLE,
            cpcv_min_samples=48,
            cpcv_splits=0,
            cpcv_oos_paths=0,
            gate1=gate1,
            gates=gates,
            promoted=False,
        )
    if missing:
        raise ValueError(
            f"{missing} of {len(rows)} triggered decisions carry no return at {cost}x cost"
        )
    sample = [v / 10_000 for v in values if v is not None]
    result = falsify_trade_returns(np.asarray(sample), n_trials_total=n_trials_total)
    raw_verdict = result.get("verdict")
    if raw_verdict not in RESEARCH_VERDICTS:
        raise ValueError(f"unexpected research verdict: {raw_verdict!r}")
    r_gates = research_gates(result)
    gates = Gates(hftbacktest_l1_markout=gate1.open, **r_gates)
    promoted = all(gates.model_dump().values())
    research_open = all(r_gates.values())
    if promoted:
        verdict: Verdict = "PROMOTE"
    elif research_open:
        verdict = "DISCARD_GATE1_CLOSED"
    else:
        verdict = raw_verdict
    # No honest PBO estimate from one predeclared rule. Upstream Gate 4 stays closed.
    return Falsification(
        cost_mult=cost,
        round_trip_cost_bps=str(COST_BPS * cost),
        n_trials_total=n_trials_total,
        n_trades=len(sample),
        mean_bps=float(np.mean(sample)) * 10_000 if sample else None,
        cpcv_oos_mean_bps=_finite(result.get("cpcv_oos_mean_bps")),
        dsr=_finite(result.get("dsr")),
        hac_t=_finite(result.get("hac_t")),
        spa_p=_finite(result.get("spa_p")),
        verdict=verdict,
        cpcv_min_samples=48,
        cpcv_splits=int(result["cpcv_splits"]),
        cpcv_oos_paths=int(result["cpcv_oos_paths"]),
        gate1=gate1,
        gates=gates,
        promoted=promoted,
    )


class Slice(Strict):
    symbol: str
    kind: Kind
    direction: Direction
    session: Session
    liq_cohort: str
    samples: int
    triggered: int = Field(ge=0)
    metrics: Metrics
    empirical_bayes: EB
    risk_monitoring: Shadow
    l1: L1 | None
    falsification: list[Falsification]


class Leverage(Strict):
    """Notional multiple a tier cell has earned on FIT evidence. Never above `ceiling`.

    A cell earns a multiple only on full eligibility: promoted through all six gates at both
    costs, with at least `MIN_EVENTS` triggers and a positive mean after 2x cost. Every other
    cell earns 0 and `basis` names the first condition it failed.
    """

    ceiling: Exact
    credibility_weight: FiniteFloat = Field(ge=0, le=1)
    calibrated_multiple: Exact
    basis: Literal[
        "SIX_GATE_PROMOTED",
        "NOT_SIX_GATE_PROMOTED",
        "SCARCE_EVENTS",
        "NO_POSITIVE_EDGE_AFTER_2X_COST",
        "MANAGED_EXIT_UNAVAILABLE",
    ]

    @model_validator(mode="after")
    def bounded(self) -> Leverage:
        if Decimal(self.calibrated_multiple) > Decimal(self.ceiling):
            raise ValueError("calibrated leverage above its ceiling")
        if Decimal(self.calibrated_multiple) != 0 and self.basis != "SIX_GATE_PROMOTED":
            raise ValueError("leverage earned without six-gate promotion")
        return self


def calibrate_leverage(
    *, tier: Tier, session: Session, triggered: int, mean_bps_2x: float | None, promoted: bool
) -> Leverage:
    """Empirical-Bayes credibility n / (n + 15) of the tier ceiling, on full eligibility only."""
    if mean_bps_2x is not None and not isfinite(mean_bps_2x):
        raise ValueError("leverage needs a finite mean return, or none")
    ceiling = leverage_ceiling(tier=tier, session=session)
    weight = Decimal(triggered) / (Decimal(triggered) + K_PRIOR)
    multiple = Decimal("0")
    if mean_bps_2x is None or mean_bps_2x <= 0:
        basis = "NO_POSITIVE_EDGE_AFTER_2X_COST"
    elif triggered < MIN_EVENTS:
        basis = "SCARCE_EVENTS"
    elif not promoted:
        basis = "NOT_SIX_GATE_PROMOTED"
    else:
        basis, multiple = "SIX_GATE_PROMOTED", ceiling * weight
    return Leverage(
        ceiling=_decimal_str(ceiling),
        credibility_weight=float(weight),
        calibrated_multiple=_decimal_str(multiple.quantize(Decimal("0.0001"))),
        basis=basis,
    )


class Cohort(Strict):
    """Every decision of one kind, direction, session and quality tier, pooled over symbols.

    `leverage` is the cell's ceiling and what the cell has earned. A leveraged or inverse
    ETF inside the cell is still capped at 1.00x by `leverage_ceiling(symbol=...)`;
    `leveraged_etf_samples` says how much of the cell's evidence comes from such symbols.

    Shadow only. Historical Table-2 cells carry no managed exits (MANAGED_EXIT_UNAVAILABLE).
    Hit-rate and Empirical-Bayes prior fields are research inputs from the exporter's
    adverse-first one-minute +1R labels, carry no per-row ambiguity mark, and supply no
    promotion evidence. The cells support no ranking of sessions.
    """

    kind: Kind
    direction: Direction
    session: Session
    quality_tier: Tier
    samples: int = Field(ge=1)
    symbols: int = Field(ge=1)
    leveraged_etf_samples: int = Field(ge=0)
    triggered: int = Field(ge=0)
    disarmed: int = Field(ge=0)
    candidate_mean_bps_2x: Metric
    metrics: Metrics
    prior_hit_rate: EB = Field(
        description=(
            "Empirical-Bayes prior research input from the exporter's adverse-first one-minute "
            "+1R labels; carries no per-row ambiguity mark and supplies no promotion evidence."
        )
    )
    falsification: list[Falsification]
    leverage: Leverage

    @model_validator(mode="after")
    def promoted_basis_has_its_gates(self) -> Cohort:
        promoted = {f.cost_mult for f in self.falsification if f.promoted}
        if self.leverage.basis == "SIX_GATE_PROMOTED" and promoted != {1, 2}:
            raise ValueError("leverage basis claims a promotion the gates do not show")
        if len(self.falsification) == 2 and (self.leverage.basis == UNAVAILABLE) != (
            self.falsification[1].verdict == UNAVAILABLE
        ):
            raise ValueError(
                "leverage basis MANAGED_EXIT_UNAVAILABLE must agree with the 2x "
                "falsification verdict"
            )
        return self


def _doc(text: str, default: Any = ...) -> Any:
    """A field that differs from a bare annotation only by its published description."""
    return Field(default=default, description=text)


class Manifest(Strict):
    window: Literal["FIT"] = _doc(
        "Evidence window. Always FIT: every decision and label is at or before the FIT cutoff.",
        "FIT",
    )
    fit_cutoff_ns: Literal[1790899200000000000] = _doc(
        "FIT cutoff, 2026-10-01 20:00 America/New_York, in UTC epoch nanoseconds.", FIT_NS
    )
    wall_date: Literal["2026-10-15"] = _doc(
        "Pre-wall data wall, an ISO date in America/New_York. Nothing stamped after it is read.",
        WALL,
    )
    holdout_outcome_reads: Literal[0] = _doc(
        "Decisions in this file whose label end, control entry or fixture exit clock is stamped "
        "after the FIT cutoff (count). Counted when the file is built; a build whose count "
        "is not 0 cannot be published."
    )
    broker_calls: Literal[0] = _doc(
        "Broker or live-service calls made to build this file (count). Always 0.", 0
    )
    promotion_eligible: Literal[False] = _doc(
        "Always false. This file is offline, shadow-only evidence; it promotes nothing to a "
        "live lane and no code on main reads it.",
        False,
    )
    source: Literal["TABLE2", "SYNTHETIC"] = _doc(
        "TABLE2 for historical events of the Table-2 playback export (which carry no managed "
        "exits); SYNTHETIC for generated fixture events that substantiate nothing historical."
    )


class PilotContract(Strict):
    schema_version: Literal["tier0.node-pilot-receipt.v1"] = "tier0.node-pilot-receipt.v1"
    installed_nautilus: Literal["2.0.0rc10"]
    status: Literal["SCHEMA_ONLY_NO_FIT_RECEIPT"] = "SCHEMA_ONLY_NO_FIT_RECEIPT"
    live_activation_evidence: Literal[False] = False


class Scorecard(Manifest):
    schema_version: Literal["tier0.decision-quality-scorecard.v2"] = (
        "tier0.decision-quality-scorecard.v2"
    )
    nautilus_pilot: PilotContract
    n_trials_total: int = Field(ge=1)
    slices: list[Slice]
    cohorts: list[Cohort]

    @model_validator(mode="after")
    def historical_carries_no_simulated_fills(self) -> Scorecard:
        if self.source != "TABLE2":
            return self
        for s in self.slices:
            _refuse_table2_metrics(s.metrics)
            for f in s.falsification:
                if f.n_trades > 0 or (s.triggered > 0 and f.verdict != UNAVAILABLE):
                    raise ValueError("TABLE2 scorecard cannot carry fill-derived falsification")
        for c in self.cohorts:
            _refuse_table2_metrics(c.metrics)
            if c.candidate_mean_bps_2x is not None:
                raise ValueError("TABLE2 cohort cannot carry fill-derived candidate_mean_bps_2x")
            for f in c.falsification:
                if f.n_trades > 0 or (c.triggered > 0 and f.verdict != UNAVAILABLE):
                    raise ValueError("TABLE2 cohort cannot carry fill-derived falsification")
            if c.triggered > 0 and c.leverage.basis != UNAVAILABLE:
                raise ValueError("TABLE2 cohort leverage must report MANAGED_EXIT_UNAVAILABLE")
        return self


def _refuse_table2_metrics(m: Metrics) -> None:
    if m.status == "CALIBRATED":
        raise ValueError("TABLE2 metrics cannot carry CALIBRATED status")
    if any(getattr(m, name) is not None for name in FILL_DERIVED_METRICS):
        raise ValueError("TABLE2 metrics cannot carry fill-derived numbers")
    if m.control_pairs > 0 or m.control_at_exit > 0 or m.control_after_exit > 0:
        raise ValueError("TABLE2 metrics cannot carry paired managed-exit control counts")


class StagePreset(Strict):
    """One unconfirmed one-share ticket in the shape `stage_semi_auto_order_preset` takes.

    Shadow only. No code on main reads it and it changes no order today.
    """

    symbol: str = _doc("Ticker symbol.")
    side: Direction = _doc("LONG or SHORT leg of the ticket.")
    session: Session = _doc("24/5 session the ticket is for.")
    order_type: Literal["STOP_MARKET", "STOP_LIMIT"] = _doc(
        "Protective order mode of the engine session profile, copied unchanged. STOP_MARKET in "
        "RTH. Outside RTH the value STOP_LIMIT stands for a supervised in-memory stop whose "
        "exit is a collared DAY limit order with extended_hours set, sent when the stop "
        "triggers. It is never a stop-limit order resting at the broker: outside RTH the "
        "broker fills only extended-hours DAY or GTC limit orders."
    )
    limit_collar_bps: Exact = _doc(
        "Width of the outside-RTH exit limit collar in basis points (35 = 0.35% of price), "
        "copied from the engine session profile; 0 in RTH. The live lane's counterpart, "
        "limit_collar_pct, is a fraction (0.0035)."
    )
    natr_pct: Exact = _doc(
        "Daily NATR as a fraction of price (0.02 = 2%): mean true range over close of the "
        "prior 14 sessions. Not the Table-2 export's 1-minute natr_pit."
    )
    spread_bps: Exact = _doc("Quoted spread assumed for the ticket, in basis points.")
    entry_price: Exact = _doc(
        "Entry price of the latest decision behind the preset, in dollars per share."
    )
    qty: Literal[1] = _doc("Share count. Always 1.", 1)
    auto_reverse: Literal[False] = _doc(
        "Always false: the ticket never reverses automatically.", False
    )
    auto_reentry: Literal[False] = _doc(
        "Always false: the ticket never re-enters automatically.", False
    )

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
    """Arguments for staging one unconfirmed ticket. Shadow only."""

    preset: StagePreset = _doc("The staged one-share ticket.")
    live_intake: Literal[False] = _doc(
        "Always false: nothing in this file is taken in by a live lane.", False
    )


class FastSell(Strict):
    """Fast-sell thresholds for the first non-noise trend change, in R multiples and bars.

    1R is the entry price times the Table-2 export's stop fraction. The live guard's
    fast-sell and adverse cut are percent-of-price thresholds, not R.
    """

    ema_vwap_break_bars: int = Field(
        ge=1,
        le=60,
        description=(
            "Consecutive 1-minute closes on the wrong side of both the 5-bar EMA and session "
            "VWAP that a winner absorbed, plus one (bar count)."
        ),
    )
    adverse_cut_r: Exact = _doc(
        "Adverse move from entry, before any profit lock, that a winner absorbed "
        "(R multiple, within (0, 1])."
    )
    trigger_r: Exact = _doc(
        "Pullback from the favorable extreme, once armed, that a winner absorbed "
        "(R multiple, within (0, 1])."
    )


class CalibrationMetadata(Strict):
    """Calibrated exit parameters of one preset. Shadow only; no code on main reads them."""

    winners: int = Field(
        ge=8,
        description="Decisions that reached +1R and supplied every calibration input (count).",
    )
    min_trailing_pct: Exact = _doc(
        "Minimum trailing distance as a fraction of price (0.0100 = 1.00%): the smaller of "
        "min_trailing_evidence_q95 and the session risk cap, min(MAX_STOP_LOSS_PCT, session "
        "initial_max_loss_pct). It is keyed per session here. The live lane's guard takes one "
        "calibrated value per symbol with no session branch, then clamps it per session to at "
        "least two ticks and 1.5 x spread and at most that same cap, so the value the lane "
        "would use can differ from this one."
    )
    min_trailing_evidence_q95: Exact = _doc(
        "95th percentile, over the winners, of the largest pullback from the running "
        "favorable extreme on the way to the peak (fraction of price). min_trailing_pct is "
        "this value capped."
    )
    spread_evidence: Literal["FIT_L1", "NONE_TIER_OR_COLLAR_CEILING"] = _doc(
        "FIT_L1 when at least 8 decisions carry a quoted spread. NONE_TIER_OR_COLLAR_CEILING "
        "when none do: the spread bound is then the tier or collar ceiling, not a measurement."
    )
    gain_protect_arm_r: Exact = _doc(
        "Favorable move at which gain-protect arms, as an R multiple (1R = entry price x the "
        "Table-2 export's stop fraction). The live guard's profit lock is in percent and "
        "ratios, not R."
    )
    gain_protect_lock_floor_r: Exact = _doc(
        "Profit kept once armed, as an R multiple: 5th percentile of the deepest pullback "
        "after +1R. At least 0 and below gain_protect_arm_r."
    )
    fast_sell_trend_change_threshold: FastSell = _doc(
        "Fast-sell thresholds for the first non-noise trend change (R multiples and bars)."
    )
    outside_hours_max_spread_bps: Exact = _doc(
        "Largest quoted spread this preset accepts, in basis points; outside RTH never above "
        "the session collar. No exit-side gate on main reads it."
    )
    outside_hours_extended_hours: bool = _doc(
        "True outside RTH and false in RTH: whether the exit is an extended-hours order. The "
        "lane's supervised exit sets extended_hours only outside RTH."
    )


def _check_metadata(meta: CalibrationMetadata, session: Session, natr: Decimal) -> None:
    _, schedules = select_pooled_trailing_schedule(natr)
    prof = get_session_protection_profile(session, schedules)
    cap = min(prof.initial_max_loss_pct, MAX_STOP_LOSS_PCT)
    if not 0 < Decimal(meta.min_trailing_pct) <= cap:
        raise ValueError("trailing floor outside risk bounds")
    if Decimal(meta.min_trailing_pct) > Decimal(meta.min_trailing_evidence_q95):
        raise ValueError("trailing floor above its own evidence")
    if not 0 <= Decimal(meta.gain_protect_lock_floor_r) < Decimal(meta.gain_protect_arm_r):
        raise ValueError("invalid gain-protect lock")
    if (
        not 0 < Decimal(meta.fast_sell_trend_change_threshold.adverse_cut_r) <= 1
        or not 0 < Decimal(meta.fast_sell_trend_change_threshold.trigger_r) <= 1
    ):
        raise ValueError("fast-sell thresholds outside (0, 1] R")
    if meta.outside_hours_extended_hours != (session != "RTH"):
        raise ValueError("extended-hours flag mismatch")
    if (
        session != "RTH"
        and not 0 <= Decimal(meta.outside_hours_max_spread_bps) <= prof.limit_collar_bps
    ):
        raise ValueError("spread bound exceeds collar")


class SituationPreset(Strict):
    """Exit parameters of one market situation, pooled over the symbols of a quality tier.

    Shadow only. Historical Table-2 cells with samples report MANAGED_EXIT_UNAVAILABLE;
    sessions with no pre-wall bars keep NOT_VALIDATED_NO_PREWALL_BARS.
    """

    quality_tier: Tier = _doc("ADR-0039 liquidity and quality tier of the pooled symbols.")
    direction: Direction = _doc("LONG or SHORT leg.")
    session: Session = _doc("24/5 session of the entry.")
    natr_bucket: Literal["LOW", "MEDIUM", "HIGH"] = _doc(
        "Pooled schedule bucket by daily NATR: LOW at or below 0.015, MEDIUM "
        "at or below 0.030, HIGH above (fractions of price)."
    )
    samples: int = Field(ge=0, description="Decisions in this situation (count).")
    status: Literal[
        "CALIBRATED_SHADOW",
        "UNCALIBRATED_MISSING_ENRICHED_EVIDENCE",
        "MANAGED_EXIT_UNAVAILABLE",
        "NOT_VALIDATED_NO_PREWALL_BARS",
    ] = _doc(
        "CALIBRATED_SHADOW on synthetic fixtures when at least 8 winners carry every calibration "
        "input and the bounds hold. MANAGED_EXIT_UNAVAILABLE on historical Table-2 cells with "
        "samples. NOT_VALIDATED_NO_PREWALL_BARS when the pre-wall lake has no bars in this "
        "session at all (OVERNIGHT): nothing about it is validated on real data."
    )
    promotion_eligible: Literal[False] = _doc("Always false: shadow only.", False)
    calibration_metadata: CalibrationMetadata | None = _doc(
        "Calibrated exit parameters; null unless the status is CALIBRATED_SHADOW."
    )

    @model_validator(mode="after")
    def invariants(self) -> SituationPreset:
        if (self.status == "CALIBRATED_SHADOW") != (self.calibration_metadata is not None):
            raise ValueError("only a calibrated situation carries parameters")
        if self.calibration_metadata is not None:
            _check_metadata(self.calibration_metadata, self.session, _BUCKET_NATR[self.natr_bucket])
        return self


class Preset(Strict):
    """Exit parameters of one symbol in one situation. Offline and shadow only.

    The key is symbol, direction, session, liquidity cohort and daily-NATR bucket. The live
    lane's guard is keyed differently: it holds one calibrated `min_trailing_pct` per symbol
    with no session branch and clamps it per session afterwards (at least two ticks and
    1.5 x spread; at most the smaller of `MAX_STOP_LOSS_PCT` and the session's
    `initial_max_loss_pct`). A per-session preset value and the value the lane would use can
    therefore differ. No code on main reads a preset, and nothing here changes an order.
    """

    symbol: str = _doc("Ticker symbol (part of the preset key).")
    direction: Direction = _doc("LONG or SHORT leg (part of the key).")
    session: Session = _doc(
        "24/5 session of the entry (part of the key). The live lane's calibrated minimum "
        "trail has no session key; see calibration_metadata.min_trailing_pct."
    )
    liq_cohort: str = _doc(
        "20-day dollar-volume bucket of the Table-2 export: LT_10M, 10M_50M, 50M_200M, "
        "GE_200M or UNKNOWN (part of the key)."
    )
    natr_bucket: Literal["LOW", "MEDIUM", "HIGH"] = _doc(
        "Pooled trailing schedule of the engine by daily NATR: LOW at or below 0.015, MEDIUM "
        "at or below 0.030, HIGH above (fractions of price). Part of the key."
    )
    last_evidence_ns: int = _doc(
        "Latest label end among the decisions behind this preset, in UTC epoch nanoseconds."
    )
    samples: int = Field(ge=1, description="Decisions behind this preset (count).")
    status: Literal[
        "CALIBRATED_SHADOW",
        "UNCALIBRATED_MISSING_ENRICHED_EVIDENCE",
        "MANAGED_EXIT_UNAVAILABLE",
    ] = _doc(
        "CALIBRATED_SHADOW on synthetic fixtures when at least 8 winners carry every calibration "
        "input and the bounds hold; MANAGED_EXIT_UNAVAILABLE on historical Table-2 rows; "
        "otherwise uncalibrated, with no parameters."
    )
    promotion_eligible: Literal[False] = _doc("Always false: shadow only.", False)
    stage_kwargs: StageKwargs | None = _doc(
        "Arguments for staging one unconfirmed one-share ticket; null when uncalibrated."
    )
    calibration_metadata: CalibrationMetadata | None = _doc(
        "Calibrated exit parameters; null when uncalibrated."
    )

    @model_validator(mode="after")
    def invariants(self) -> Preset:
        fit_ns(self.last_evidence_ns)
        stage, meta = self.stage_kwargs, self.calibration_metadata
        if self.status in (MISSING, UNAVAILABLE):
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
        _check_metadata(meta, self.session, Decimal(p.natr_pct))
        return self


class Presets(Manifest):
    """Offline, shadow-only 24/5 exit preset manifest contract.

    No code on main reads `tier0.lossless-24x5-preset-calibration.v2`. Historical TABLE2
    manifests carry no calibrated parameters (MANAGED_EXIT_UNAVAILABLE); `promotion_eligible`
    and every `live_intake` are false, and nothing here changes an order today.
    """

    schema_version: Literal["tier0.lossless-24x5-preset-calibration.v2"] = _doc(
        "Contract name of this file.", "tier0.lossless-24x5-preset-calibration.v2"
    )
    presets: list[Preset] = _doc(
        "Per-symbol presets, one per symbol, direction, session, liquidity cohort and "
        "daily-NATR bucket."
    )
    situations: list[SituationPreset] = _doc(
        "Per-situation presets pooled over the symbols of a quality tier, one per tier, "
        "direction, session and daily-NATR bucket, including the cells with no evidence."
    )

    @model_validator(mode="after")
    def historical_carries_no_calibrated_presets(self) -> Presets:
        if self.source != "TABLE2":
            return self
        for p in self.presets:
            if (
                p.status == "CALIBRATED_SHADOW"
                or p.calibration_metadata is not None
                or p.stage_kwargs is not None
            ):
                raise ValueError("TABLE2 preset manifest cannot carry calibrated presets")
        for s in self.situations:
            if s.status == "CALIBRATED_SHADOW" or s.calibration_metadata is not None:
                raise ValueError("TABLE2 preset manifest cannot carry calibrated situations")
        return self


_SCHEDULE_BUCKET: Mapping[str, Literal["LOW", "MEDIUM", "HIGH"]] = {
    "tight_near_lossless": "LOW",
    "baseline": "MEDIUM",
    "wide_natr_adaptive": "HIGH",
}
# One NATR inside each bucket, to look up that bucket's pooled trailing schedule.
_BUCKET_NATR: Mapping[str, Decimal] = {
    "LOW": Decimal("0.010"),
    "MEDIUM": Decimal("0.020"),
    "HIGH": Decimal("0.040"),
}


def bucket(natr: Decimal) -> Literal["LOW", "MEDIUM", "HIGH"]:
    """One bucket per pooled trailing schedule of the engine (edges 0.015 and 0.030)."""
    if not natr.is_finite() or natr <= 0:
        raise ValueError("invalid NATR fraction")
    return _SCHEDULE_BUCKET[select_pooled_trailing_schedule(natr)[0]]


def _decimal_str(d: Decimal) -> str:
    return format(d, "f")


EVIDENCE = (
    "trail_required_pct",
    "gain_arm_r",
    "gain_lock_r",
    "ema_vwap_break_bars",
    "adverse_cut_r",
    "fast_sell_trigger_r",
)


def calibrate_metadata(
    rows: Sequence[Event], *, session: Session, natr: Decimal, tier: str | None
) -> tuple[CalibrationMetadata, Decimal] | None:
    """Conservative order statistics over decisions that reached +1R; at least eight of them.

    A winner is a decision whose own win flag is true (`reversal_hit` on a REVERSAL row,
    else `hit_1r`) and that carries every calibration input. A known loss is never one,
    whatever it carries. Returns the parameters and the spread they assume, or None when
    evidence is short.
    """
    winners = [x for x in rows if x.won and all(getattr(x, c) is not None for c in EVIDENCE)]
    if len(winners) < MIN_EVENTS:
        return None

    def quantile(col: str, percentile: int) -> Decimal:
        values = sorted(Decimal(getattr(x, col)) for x in winners)
        return values[max(0, (len(values) * percentile + 99) // 100 - 1)]

    _, schedules = select_pooled_trailing_schedule(natr)
    prof = get_session_protection_profile(session, schedules)
    cap = min(prof.initial_max_loss_pct, MAX_STOP_LOSS_PCT)
    evidence = quantile("trail_required_pct", 95)
    trail = min(cap, evidence)  # the risk cap is a ceiling: calibrate at or below it
    arm, lock = quantile("gain_arm_r", 95), quantile("gain_lock_r", 5)
    if trail <= 0 or not 0 <= lock < arm:
        return None
    spreads = sorted(Decimal(x.spread_bps) for x in rows if x.spread_bps is not None)
    ceiling = TIER_SPREAD_LIMIT_BPS.get(tier or "", TIER_SPREAD_LIMIT_BPS[T3])
    if session != "RTH":
        ceiling = min(ceiling, prof.limit_collar_bps)
    if len(spreads) >= MIN_EVENTS:
        spread = spreads[max(0, (len(spreads) * 95 + 99) // 100 - 1)]
        if spread > ceiling:
            return None
        spread_evidence: Literal["FIT_L1", "NONE_TIER_OR_COLLAR_CEILING"] = "FIT_L1"
    else:
        spread, spread_evidence = ceiling, "NONE_TIER_OR_COLLAR_CEILING"
    return CalibrationMetadata(
        winners=len(winners),
        min_trailing_pct=_decimal_str(trail),
        min_trailing_evidence_q95=_decimal_str(evidence),
        spread_evidence=spread_evidence,
        gain_protect_arm_r=_decimal_str(arm),
        gain_protect_lock_floor_r=_decimal_str(lock),
        fast_sell_trend_change_threshold=FastSell(
            ema_vwap_break_bars=int(quantile("ema_vwap_break_bars", 95)),
            adverse_cut_r=_decimal_str(quantile("adverse_cut_r", 95)),
            trigger_r=_decimal_str(quantile("fast_sell_trigger_r", 95)),
        ),
        outside_hours_max_spread_bps=_decimal_str(spread),
        outside_hours_extended_hours=session != "RTH",
    ), spread


def calibrate_preset(rows: Sequence[Event]) -> Preset:
    """One symbol in one situation; the staged ticket stays one share, shadow only."""
    e = rows[-1]
    natr = Decimal(str(e.natr_daily_pit))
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
    fitted = calibrate_metadata(rows, session=e.session, natr=natr, tier=e.quality_tier)
    if fitted is None:
        uncal_status = (
            UNAVAILABLE
            if all(
                x.feature_asof_ns is not None and x.exit_ns is None and x.exit_price is None
                for x in rows
            )
            else MISSING
        )
        return Preset.model_validate(
            key | dict(status=uncal_status, stage_kwargs=None, calibration_metadata=None)
        )
    meta, spread = fitted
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
                    limit_collar_bps=_decimal_str(prof.limit_collar_bps),
                    natr_pct=_decimal_str(natr),
                    spread_bps=_decimal_str(spread),
                    entry_price=_decimal_str(Decimal(str(e.entry_price))),
                )
            ),
            calibration_metadata=meta,
        )
    )


def calibrate_situations(events: Sequence[Event]) -> list[SituationPreset]:
    """One row per tier, direction, session and NATR bucket, including what has no evidence."""
    groups: dict[tuple[str, str, str, str], list[Event]] = defaultdict(list)
    for e in events:
        if e.quality_tier is not None and e.natr_daily_pit is not None:
            natr_bucket = bucket(Decimal(str(e.natr_daily_pit)))
            groups[e.quality_tier, e.direction, e.session, natr_bucket].append(e)
    seen = {session for _, _, session, _ in groups}
    out = []
    for tier in TIERS.values():
        for direction in ("LONG", "SHORT"):
            for session in SESSIONS:
                for natr_bucket in ("LOW", "MEDIUM", "HIGH"):
                    rows = groups.get((tier, direction, session, natr_bucket), [])
                    fitted = (
                        calibrate_metadata(
                            rows, session=session, natr=_BUCKET_NATR[natr_bucket], tier=tier
                        )
                        if rows
                        else None
                    )
                    if fitted:
                        sit_status: Literal[
                            "CALIBRATED_SHADOW",
                            "UNCALIBRATED_MISSING_ENRICHED_EVIDENCE",
                            "MANAGED_EXIT_UNAVAILABLE",
                            "NOT_VALIDATED_NO_PREWALL_BARS",
                        ] = "CALIBRATED_SHADOW"
                    elif session not in seen:
                        sit_status = "NOT_VALIDATED_NO_PREWALL_BARS"
                    elif rows and all(
                        x.feature_asof_ns is not None and x.exit_ns is None and x.exit_price is None
                        for x in rows
                    ):
                        sit_status = UNAVAILABLE
                    else:
                        sit_status = MISSING
                    out.append(
                        SituationPreset(
                            quality_tier=tier,
                            direction=direction,
                            session=session,
                            natr_bucket=natr_bucket,
                            samples=len(rows),
                            status=sit_status,
                            calibration_metadata=fitted[0] if fitted else None,
                        )
                    )
    return out


def _triggered(rows: Sequence[Event]) -> list[Event]:
    return [e for e in rows if qualifies(e)]


def _cohort(
    key: tuple[Kind, Direction, Session, Tier], rows: Sequence[Event], n_trials_total: int
) -> Cohort:
    kind, direction, session, tier = key
    by_symbol: dict[str, list[Event]] = defaultdict(list)
    for e in rows:
        by_symbol[e.symbol].append(e)
    fits = empirical_bayes([(sum(e.won for e in part), len(part)) for part in by_symbol.values()])
    prior = fits[0].model_copy(
        update={"posterior_hit_rate": fits[0].alpha / (fits[0].alpha + fits[0].beta)}
    )
    taken = _triggered(rows)
    # No L1 quote lake covers these decisions, so Gate 1 stays closed.
    gates = [
        falsification(taken, None, 1, n_trials_total=n_trials_total),
        falsification(taken, None, 2, n_trials_total=n_trials_total),
    ]
    lev = calibrate_leverage(
        tier=tier,
        session=session,
        triggered=len(taken),
        mean_bps_2x=gates[1].mean_bps,
        promoted=gates[0].promoted and gates[1].promoted,
    )
    if gates[1].verdict == UNAVAILABLE:
        lev = Leverage(
            ceiling=lev.ceiling,
            credibility_weight=lev.credibility_weight,
            calibrated_multiple=lev.calibrated_multiple,
            basis=UNAVAILABLE,
        )
    return Cohort(
        kind=kind,
        direction=direction,
        session=session,
        quality_tier=tier,
        samples=len(rows),
        symbols=len(by_symbol),
        leveraged_etf_samples=sum(is_leveraged_etf(e.symbol) for e in rows),
        triggered=len(taken),
        disarmed=sum(bool(e.disarmed) for e in rows),
        candidate_mean_bps_2x=_mean([returns(e, 2) for e in rows]),
        metrics=metrics(rows),
        prior_hit_rate=prior,
        falsification=gates,
        leverage=lev,
    )


def build(
    rows: Sequence[Mapping[str, Any]],
    *,
    source: Literal["TABLE2", "SYNTHETIC"],
    l1_feeds: Mapping[str, tuple[Any, Any]] | None = None,
    n_trials_total: int = 1,
) -> tuple[Scorecard, Presets]:
    """Score every decision per symbol slice and per pooled tier cell; calibrate presets."""
    seal(rows)
    if source == "TABLE2":
        forbidden = sorted(
            {field for row in rows for field in ASSUMED_PATH_FIELDS if row.get(field) is not None}
        )
        if forbidden:
            raise ValueError(
                "TABLE2 rows cannot carry assumed-path or non-historical fields: "
                f"{', '.join(forbidden)}"
            )
    events = sorted(
        (Event.model_validate(row) for row in rows),
        key=lambda e: (e.signal_bar_close_ns, e.event_id),
    )
    if not events or len({e.event_id for e in events}) != len(events):
        raise ValueError("expected unique, nonempty decisions")
    late = holdout_outcome_reads(events)
    if late != 0:  # the manifests below can state nothing but 0
        raise ValueError(f"{late} decisions carry an outcome clock after the FIT cutoff")
    groups: dict[tuple[str, Kind, Direction, Session, str], list[Event]] = defaultdict(list)
    preset_groups: dict[tuple[str, Direction, Session, str, str], list[Event]] = defaultdict(list)
    cells: dict[tuple[Kind, Direction, Session, Tier], list[Event]] = defaultdict(list)
    for e in events:
        groups[e.symbol, e.event_kind, e.direction, e.session, e.liq_cohort].append(e)
        if e.natr_daily_pit is not None:
            # No daily NATR, no schedule bucket and no preset: never a fallback bucket.
            daily = bucket(Decimal(str(e.natr_daily_pit)))
            preset_groups[e.symbol, e.direction, e.session, e.liq_cohort, daily].append(e)
        if e.quality_tier is not None:
            cells[e.event_kind, e.direction, e.session, e.quality_tier].append(e)
    cohort_keys: dict[
        tuple[Kind, Direction, Session, str], list[tuple[str, Kind, Direction, Session, str]]
    ] = defaultdict(list)
    for key in sorted(groups):
        cohort_keys[key[1:]].append(key)
    eb: dict[tuple[str, Kind, Direction, Session, str], EB] = {}
    for keys in cohort_keys.values():
        fits = empirical_bayes([(sum(e.won for e in groups[k]), len(groups[k])) for k in keys])
        eb.update(zip(keys, fits, strict=True))
    slices = []
    for key, part in sorted(groups.items()):
        sym, kind, direction, session, liq = key
        taken = _triggered(part)
        # Gate 1 judges the triggered decisions, so only those are replayed against L1.
        l1 = replay_l1(taken, l1_feeds) if l1_feeds is not None else None
        slices.append(
            Slice(
                symbol=sym,
                kind=kind,
                direction=direction,
                session=session,
                liq_cohort=liq,
                samples=len(part),
                triggered=len(taken),
                metrics=metrics(part),
                empirical_bayes=eb[key],
                risk_monitoring=shadow(part),
                l1=l1,
                falsification=[
                    falsification(taken, l1, 1, n_trials_total=n_trials_total),
                    falsification(taken, l1, 2, n_trials_total=n_trials_total),
                ],
            )
        )
    return Scorecard(
        source=source,
        holdout_outcome_reads=late,
        nautilus_pilot=PilotContract.model_validate(
            {"installed_nautilus": version("nautilus_trader")}
        ),
        n_trials_total=n_trials_total,
        slices=slices,
        cohorts=[_cohort(key, part, n_trials_total) for key, part in sorted(cells.items())],
    ), Presets(
        source=source,
        holdout_outcome_reads=late,
        presets=[calibrate_preset(part) for _, part in sorted(preset_groups.items())],
        situations=calibrate_situations(events),
    )


SCHEMA_FILES: dict[str, tuple[type[Scorecard] | type[Presets], str]] = {
    "tier0.decision-quality-scorecard.v2": (Scorecard, "decision_quality_scorecard.v2.schema.json"),
    "tier0.lossless-24x5-preset-calibration.v2": (
        Presets,
        "lossless_24x5_preset_calibration.v2.schema.json",
    ),
}


def canonical_schema(schema_version: str) -> dict[str, Any]:
    """The published JSON Schema of a manifest: every property required, as serialized."""
    model, file = SCHEMA_FILES[schema_version]
    schema = model.model_json_schema(mode="serialization")

    def require_all(node: Any) -> None:
        if isinstance(node, dict):
            if node.get("type") == "object" and "properties" in node:
                node["required"] = sorted(node["properties"])
            for child in node.values():
                require_all(child)
        elif isinstance(node, list):
            for child in node:
                require_all(child)

    require_all(schema)
    return {
        "$id": f"https://noesis.invalid/schemas/{file}",
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        **schema,
    }


def _validate(data: dict[str, Any], schema_dir: Path) -> Scorecard | Presets:
    """Strict model validation, after proving the published schema still matches the model."""
    version_key = data["schema_version"]
    model, file = SCHEMA_FILES[version_key]
    if json.loads((schema_dir / file).read_text()) != canonical_schema(version_key):
        raise ValueError(f"published schema {file} drifted from its model")
    if any(key not in data for key in model.model_fields):
        raise ValueError("manifest omits a required field")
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
