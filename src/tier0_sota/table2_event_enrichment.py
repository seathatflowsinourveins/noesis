"""Offline enrichment of Table-2 playback events. It adds columns keyed on `event_id`.

The events come from the Table-2 exporter (`scripts/build_persymbol_mtf_playback_manifest.py
--events-parquet`), the only producer of them. This module detects no event, drops none,
moves no event's time and never recomputes a column the exporter emits: every output column
has a name the exporter does not use. `natr_pit` stays the exporter's 1-minute measure; the
daily-scale measure the trailing schedules need is the separate column `natr_daily_pit`.

Each decision-time column is read from bars that closed at or before the event's signal
bar and from sessions before its trade date. Each outcome column is read from bars after
the signal bar, up to the event's own `label_end_ns`. No broker or scanner state is read.

R is the exporter's: `entry_price * stop_frac`. The managed path starts from the engine's
session stop, which is never looser than the exporter's `stop_frac`, and is reported in
that same R.

Same-bar booking. One-minute bars cannot order a stop and a favorable level touched in the
same minute. Outcomes are labelled adverse first, the exporter's own convention. Every event
is also replayed favorable first, as a sensitivity only: `same_bar_rule_dependent` marks the
events with any outcome column that differs between the two (often only the excursion of
the stop bar), `exit_depends_on_booking` those whose managed exit differs, and
`label_hit_depends_on_booking` those whose +1R label does. Nothing is calibrated or chosen
from the favorable-first replay, and these labels support no ranking of sessions.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from typing import Any, Literal

import numpy as np
import polars as pl

from tier0_sota import discovery as disc
from tier0_sota.decision_quality_calibration import (
    CLIMAX_BVR_MIN,
    CLIMAX_EXTENSION_NATR_MIN,
    CLIMAX_WICK_MIN,
    DISARM_BELOW,
    FIT_DAY,
    FIT_NS,
    MINUTE,
    T3,
    TIER_SPREAD_LIMIT_BPS,
    TIERS,
    WALL,
    Direction,
    Tier,
    fit_ns,
)
from tier0_sota.engine import (
    DEFAULT_R_LOCK_TIERS,
    TCA_CALIBRATED_COST_BPS_1X,
    compute_non_noise_min_trail_spec,
    compute_progressive_trailing_stop,
    get_session_protection_profile,
    select_pooled_trailing_schedule,
)
from tier0_sota.risk import MAX_STOP_LOSS_PCT, compute_capped_stop_price

Cause = Literal["HARD_STOP", "TRAIL_STOP", "FAST_SELL_GAIN_PROTECT", "ADVERSE_CUT", "LABEL_END"]
Status = Literal[
    "OK",
    "THIN_HISTORY",
    "NO_BARS",
    "PARTITION_REJECTED",
    "NO_SIGNAL_BAR",
    "ENTRY_PRICE_MISMATCH",
    "SESSION_CLOSED",
    # Nothing to replay: no bar after the signal bar closes inside the label window, or the
    # row states no positive risk unit. `replay_exit` alone decides it.
    "NO_REPLAY_PATH",
]
TRADABLE_SESSIONS = ("PRE_MARKET", "RTH", "AFTER_HOURS")
MIN_PRIOR_SESSIONS = 20  # sessions behind the 20-day volume baseline
NATR_SESSIONS = 14  # sessions behind the daily true-range ratio
CONTROL_DELAY_BARS = 2  # the paired control enters two minutes after the signal
ADVERSE_CUT_MIN_CLOSES = 3  # execution.ADVERSE_BELOW_ENTRY_MIN_TICKS, counted in 1m closes
CLIMAX_CONFIRM_MAX_BARS = 3  # the exporter confirms a climax on the bar itself or the next three
# Every column this module adds. `event_id` is the join key and the only name shared with
# the exporter's schema.
ENRICHMENT_SCHEMA: dict[str, Any] = {
    "event_id": pl.String, "enrichment_status": pl.String, "feature_asof_ns": pl.Int64,
    "quality_tier": pl.String, "natr_daily_pit": pl.Float64, "trf_available_ns": pl.Int64,
    "trf_session": pl.String, "trf_ratio": pl.Float64, "volume_buildup_ratio": pl.Float64,
    "bar_vol_ratio": pl.Float64, "mtf_1m": pl.String, "mtf_5m": pl.String,
    "mtf_15m": pl.String, "mtf_1h": pl.String, "mtf_1d": pl.String,
    "decisive_score": pl.Float64, "disarmed": pl.Boolean, "wick_fraction": pl.Float64,
    "extension_natr": pl.Float64, "climax_idx": pl.Int64, "brk_idx": pl.Int64,
    "entry_idx": pl.Int64, "delayed_entry_ns": pl.Int64, "delayed_entry_price": pl.Float64,
    "managed_stop_frac": pl.Float64, "exit_price": pl.Float64, "exit_ns": pl.Int64,
    "exit_cause": pl.String, "replay_mfe_r": pl.Float64, "replay_hit_1r": pl.Boolean,
    "mae_r": pl.Float64,
    "realized_r": pl.Float64, "lead_bars": pl.Int64, "stop_first": pl.Boolean,
    "gain_protect_triggered": pl.Boolean, "gain_protect_saved_bps": pl.Float64,
    "adverse_cut_saved_bps": pl.Float64, "fast_sell": pl.Boolean, "adverse_flip": pl.Boolean,
    "trail_required_pct": pl.String, "ema_vwap_break_bars": pl.Int64,
    "adverse_cut_r": pl.String, "fast_sell_trigger_r": pl.String, "gain_arm_r": pl.String,
    "gain_lock_r": pl.String, "same_bar_booking": pl.String,
    "same_bar_rule_dependent": pl.Boolean, "exit_depends_on_booking": pl.Boolean,
    "label_hit_depends_on_booking": pl.Boolean,
    "enrichment_code_commit": pl.String,
}  # fmt: skip
# Outcome columns that can change with the same-bar booking. Winner-noise columns are left
# out: they feed presets only, and presets are never built from the opposite booking.
BOOKING_SENSITIVE = (
    "exit_price", "exit_ns", "exit_cause", "replay_mfe_r", "replay_hit_1r", "mae_r",
    "realized_r", "lead_bars", "stop_first", "gain_protect_triggered",
    "gain_protect_saved_bps", "adverse_cut_saved_bps", "fast_sell", "adverse_flip",
)  # fmt: skip


@dataclass(frozen=True)
class PitContext:
    """What was known about one symbol before its trade date opened."""

    symbol: str
    trade_date: date
    prior_close: float
    mean_20d_vol: float
    natr_daily_pit: float
    prior_sessions: int
    trf_ratio: float | None = None
    trf_session: str | None = None
    trf_available_ns: int | None = None


def quality_tier(*, symbol: str, price: float, dvol_20d_pit: float | None) -> Tier:
    """ADR-0039 tier from the signal price and the exporter's point-in-time dollar volume.

    Spread is not observable pre-wall. A missing dollar volume is thin history: Tier 3.
    """
    from tier0_sota.live.scanner import classify_symbol_liquidity_quality

    if dvol_20d_pit is None or not np.isfinite(dvol_20d_pit):
        return T3
    tier, _, _ = classify_symbol_liquidity_quality(
        {"symbol": symbol, "price": price, "dollar_vol": float(dvol_20d_pit)}, manifest_dir=None
    )
    return TIERS[tier]


def decision_frame(bars_1m: pl.DataFrame, *, ctx: PitContext) -> pl.DataFrame:
    """discovery's closed-bar feature frame, plus a direction per timeframe on every row.

    `bars_1m` holds the trade date and may hold earlier sessions of the same symbol, which
    only warm the rolling baselines and moving averages. Nothing after the trade date and
    nothing closing after the FIT cutoff is accepted.
    """
    frame = bars_1m.with_columns(pl.lit(float(ctx.mean_20d_vol)).alias("mean_20d_vol"))
    norm, _ = disc._normalize_mtf_playback_bars(
        frame,
        symbol=ctx.symbol,
        prewall_cutoff_date=WALL,
        fail_closed_postwall=True,
        max_close_ns=FIT_NS,
    )
    fit_ns(int(norm.select(pl.col("t_close_ns").max()).item()))
    days = norm["ny_day"].unique().to_list()
    if ctx.trade_date > FIT_DAY or ctx.trade_date not in days or max(days) != ctx.trade_date:
        raise ValueError("expected bars ending on the context trade date inside FIT")
    mtf, _, _ = disc._attach_causal_mtf_intervals(norm)
    feat = disc._add_causal_playback_features(mtf)
    c = pl.col
    none = pl.lit(None, dtype=pl.String)

    def vote(val: pl.Expr, fast: pl.Expr, slow: pl.Expr, opened: pl.Expr, ok: pl.Expr) -> pl.Expr:
        # Same rule as discovery.evaluate_causal_mtf_mega_trend, per row instead of last row.
        bull = (val > c("vwap")) & ((fast >= slow) | (val > opened))
        bear = (val < c("vwap")) & ((fast <= slow) | (val < opened))
        return pl.when(ok & bull).then(pl.lit("LONG")).when(ok & bear).then(pl.lit("SHORT"))

    votes = [vote(c("c"), c("ema5_1m"), c("ema13_1m"), c("o"), pl.lit(True)).alias("mtf_1m")]
    for lbl in ("5m", "15m", "1h"):
        # A higher-timeframe bar votes only once it has closed, and only on its own day.
        closed_today = c(f"iv_close_ns_{lbl}").is_not_null() & (c(f"iv_day_{lbl}") == c("ny_day"))
        votes.append(
            vote(
                c(f"c_{lbl}"), c(f"ema5_{lbl}"), c(f"ema13_{lbl}"), c(f"o_{lbl}"), closed_today
            ).alias(f"mtf_{lbl}")
        )
    votes.append(
        pl.when(c("c") > ctx.prior_close)
        .then(pl.lit("LONG"))
        .when(c("c") < ctx.prior_close)
        .then(pl.lit("SHORT"))
        .otherwise(none)
        .alias("mtf_1d")
    )
    return feat.with_columns(votes)


def replay_exit(
    *,
    symbol: str,
    side: Direction,
    signal_idx: int,
    entry: float,
    stop_frac: float,
    session: str,
    natr_daily: float,
    spread_bps: Decimal,
    arrays: Mapping[str, np.ndarray],
    end_excl: int,
    favorable_first: bool = False,
) -> dict[str, Any] | None:
    """Replay the engine's lossless trailing schedule over the bars after the signal bar.

    `entry` and `stop_frac` are the exporter's: entry at the signal bar's close, 1R equal to
    `entry * stop_frac`. Bars at or after `end_excl` are never read.

    A 1-minute bar does not say whether its high or its low printed first. The booking that
    labels outcomes is adverse first: inside a bar the stop is tested before the favorable
    extreme counts, as in the exporter's own labels, and a stop raised by a bar takes effect
    on the next bar. `favorable_first=True` is the opposite booking, a sensitivity only: the
    favorable extreme counts first, raises the stop at once, and the adverse extreme is then
    tested against the raised stop. An open beyond the stop exits at the open either way.
    """
    o, h, low, c = (arrays[k] for k in ("o", "h", "l", "c"))
    t_ns, t_close = arrays["t_ns"], arrays["t_close_ns"]
    first, last = signal_idx + 1, end_excl - 1
    sign = 1.0 if side == "LONG" else -1.0
    risk = entry * stop_frac
    if first > last or risk <= 0.0:
        return None
    entry_d, natr_d = Decimal(str(entry)), Decimal(str(natr_daily))
    _, profiles = select_pooled_trailing_schedule(natr_d)
    prof = get_session_protection_profile(session, profiles)
    cap = min(prof.initial_max_loss_pct, MAX_STOP_LOSS_PCT)
    hard_d = compute_capped_stop_price(entry_d, side, max_loss_pct=cap)
    hard = float(hard_d)
    spec = compute_non_noise_min_trail_spec(
        symbol=symbol,
        entry_price=entry_d,
        side=side,
        session=session,
        natr_pct=natr_d,
        spread_bps=spread_bps,
        cost_bps_per_side=TCA_CALIBRATED_COST_BPS_1X,
    )
    nn_d: Decimal = spec["non_noise_min_trail_pct"]
    nn = float(nn_d)
    arm_gain = float(prof.breakeven_trigger_pct) * entry

    def adverse(j: int) -> float:
        return float(low[j] if side == "LONG" else h[j])

    def favorable(j: int) -> float:
        return float(h[j] if side == "LONG" else low[j])

    def beyond(px: float, level: float) -> bool:
        return px <= level if side == "LONG" else px >= level

    # Baseline: the exporter's own label path, its stop alone, held to the label end.
    label_stop = entry * (1.0 - sign * stop_frac)
    base_exit, mfe_r, peak_idx, first_1r, stopped = float(c[last]), 0.0, signal_idx, -1, False
    for j in range(first, end_excl):
        hit_stop = beyond(adverse(j), label_stop)
        if hit_stop and not favorable_first:
            base_exit, stopped = label_stop, True
            break
        fav_r = sign * (favorable(j) - entry) / risk
        if fav_r > mfe_r:
            mfe_r, peak_idx = fav_r, j
        if first_1r < 0 and fav_r >= 1.0:
            first_1r = j
        if hit_stop:
            base_exit, stopped = label_stop, True
            break

    # Managed path.
    stop_d, stop, tier, fav = hard_d, hard, 0, entry
    armed_ever, adverse_run, mae = False, 0, 0.0
    out_px, out_ns = float(c[last]), int(t_close[last])
    cause: Cause = "LABEL_END"

    def trail(extreme: float, current: Decimal) -> tuple[Decimal, int]:
        raised, reached, _ = compute_progressive_trailing_stop(
            entry_price=entry_d,
            side=side,
            favorable_extreme=Decimal(str(extreme)),
            current_stop=current,
            profile=prof,
            cost_bps_per_side=TCA_CALIBRATED_COST_BPS_1X,
            natr_pct=natr_d,
            initial_stop=hard_d,
            non_noise_min_trail_pct=nn_d,
        )
        return raised, reached

    for j in range(first, end_excl):
        stop_cause: Cause = "TRAIL_STOP" if tier >= 1 else "HARD_STOP"
        if beyond(float(o[j]), stop):
            out_px, out_ns, cause = float(o[j]), int(t_ns[j]), stop_cause
            mae = max(mae, sign * (entry - out_px))
            break
        improved = sign * (favorable(j) - fav) > 0.0
        if improved and favorable_first:
            fav = favorable(j)
            stop_d, tier = trail(fav, stop_d)
            stop, stop_cause = float(stop_d), "TRAIL_STOP" if tier >= 1 else "HARD_STOP"
        if beyond(adverse(j), stop):
            out_px, out_ns, cause = stop, int(t_close[j]), stop_cause
            mae = max(mae, sign * (entry - stop))
            break
        mae = max(mae, sign * (entry - adverse(j)))
        if improved and not favorable_first:
            fav = favorable(j)
            stop_d, tier = trail(fav, stop_d)
            stop = float(stop_d)
        armed_ever = armed_ever or tier >= 1
        close = float(c[j])
        if j == last:
            break
        if tier >= 1 and sign * (fav - close) / fav >= nn:
            out_px, out_ns = close, int(t_close[j])
            cause = "FAST_SELL_GAIN_PROTECT"
            break
        adverse_run = adverse_run + 1 if tier == 0 and sign * (entry - close) / entry >= nn else 0
        if adverse_run >= ADVERSE_CUT_MIN_CLOSES:
            out_px, out_ns, cause = close, int(t_close[j]), "ADVERSE_CUT"
            break

    protected = cause in ("TRAIL_STOP", "FAST_SELL_GAIN_PROTECT")
    versus_baseline_bps = sign * (out_px - base_exit) / entry * 10_000.0
    fields: dict[str, Any] = dict(
        managed_stop_frac=float(cap),
        exit_price=out_px,
        exit_ns=out_ns,
        exit_cause=cause,
        replay_mfe_r=mfe_r,
        replay_hit_1r=first_1r >= 0,
        mae_r=mae / risk,
        realized_r=sign * (out_px - entry) / risk,
        lead_bars=int(peak_idx - signal_idx),
        stop_first=bool(stopped and first_1r < 0),
        gain_protect_triggered=bool(protected),
        gain_protect_saved_bps=versus_baseline_bps if protected else 0.0,
        adverse_cut_saved_bps=versus_baseline_bps if cause == "ADVERSE_CUT" else 0.0,
        fast_sell=cause == "FAST_SELL_GAIN_PROTECT",
        adverse_flip=bool(armed_ever and sign * (float(c[last]) - entry) <= 0.0),
    )
    if first_1r >= 0:
        fields.update(_winner_noise(side, entry, risk, arm_gain, first, peak_idx, first_1r, arrays))
    return fields


def _winner_noise(
    side: Direction,
    entry: float,
    risk: float,
    arm_gain: float,
    first: int,
    peak_idx: int,
    first_1r: int,
    arrays: Mapping[str, np.ndarray],
) -> dict[str, Any]:
    """How much noise a decision that reached +1R absorbed on the way to its peak."""
    h, low, c, ema5, vwap = (arrays[k] for k in ("h", "l", "c", "ema5_1m", "vwap"))
    sign = 1.0 if side == "LONG" else -1.0
    fav, armed, heat, pullback_px, pullback_frac, trough = entry, False, 0.0, 0.0, 0.0, None
    run, longest = 0, 0
    for j in range(first, peak_idx + 1):
        adverse = float(low[j] if side == "LONG" else h[j])
        if armed:
            pullback_px = max(pullback_px, sign * (fav - adverse))
            pullback_frac = max(pullback_frac, sign * (fav - adverse) / fav)
            against = (
                sign * (float(c[j]) - float(ema5[j])) < 0
                and sign * (float(c[j]) - float(vwap[j])) < 0
            )
            run = run + 1 if against else 0
            longest = max(longest, run)
        else:
            heat = max(heat, sign * (entry - adverse))
        if j > first_1r >= 0:
            depth = sign * (adverse - entry) / risk
            trough = depth if trough is None else min(trough, depth)
        fav = max(fav, float(h[j])) if side == "LONG" else min(fav, float(low[j]))
        armed = armed or sign * (fav - entry) >= arm_gain

    def unit(value: float) -> str:
        return format(Decimal(str(round(min(1.0, max(0.01, value)), 4))), "f")

    out: dict[str, Any] = dict(
        trail_required_pct=format(Decimal(str(round(max(0.0, pullback_frac), 6))), "f"),
        # Not fitted: the engine's first profit-lock tier, carried so a preset can state it.
        gain_arm_r=format(DEFAULT_R_LOCK_TIERS[-1][0], "f"),
        adverse_cut_r=unit(heat / risk),
        fast_sell_trigger_r=unit(pullback_px / risk),
        ema_vwap_break_bars=int(min(60, longest + 1)),
    )
    if trough is not None:
        out["gain_lock_r"] = format(Decimal(str(round(min(0.99, max(0.0, trough)), 4))), "f")
    return out


def locate_climax_bar(
    arrays: Mapping[str, np.ndarray], sessions: Sequence[str], signal_idx: int, side: Direction
) -> tuple[int, float, float, float] | None:
    """Find the climax bar behind an exported reversal: (index, wick, extension, bvr).

    The exporter emits a reversal at its confirmation bar and does not say which bar was
    the climax. This applies the exporter's own climax and confirmation tests to the signal
    bar and the three bars before it, and returns the earliest bar that passes for this
    reversal side and first confirms on the signal bar. The extension is the distance from
    session VWAP in units of the climax bar's 1m NATR. None when no bar reproduces, which
    is counted, never guessed. It reads no bar after the signal bar.
    """
    o, h, low, c = (arrays[k] for k in ("o", "h", "l", "c"))
    vwap, ema1, ema5, natr, bvr = (
        arrays[k] for k in ("vwap", "ema5_1m", "ema5_5m", "natr_frac", "bar_vol_ratio")
    )
    for i in range(max(0, signal_idx - CLIMAX_CONFIRM_MAX_BARS), signal_idx + 1):
        hi, li, oi, ci = float(h[i]), float(low[i]), float(o[i]), float(c[i])
        rng = hi - li
        if float(bvr[i]) < CLIMAX_BVR_MIN or rng <= 0.0:
            continue
        vw, natr_i = max(1e-6, float(vwap[i])), float(natr[i])
        two_r = 2.0 * (0.0150 if sessions[i] == "PRE_MARKET" else 0.0200)
        ext_up, ext_down = (hi - vw) / vw, (vw - li) / vw
        wick_up, wick_down = (hi - max(oi, ci)) / rng, (min(oi, ci) - li) / rng
        need = CLIMAX_EXTENSION_NATR_MIN * natr_i
        bull = (ext_up >= need or ext_up >= two_r) and wick_up >= CLIMAX_WICK_MIN
        bear = (ext_down >= need or ext_down >= two_r) and wick_down >= CLIMAX_WICK_MIN
        reverse: Direction | None = "SHORT" if bull else ("LONG" if bear else None)
        if reverse != side:
            continue
        s = 1.0 if side == "LONG" else -1.0
        confirmed = -1
        for k in range(i, signal_idx + 1):
            ck = float(c[k])
            turned = s * (ck - float(o[k])) > 0 or s * (ck - ci) > 0
            broke = (
                (k > i and s * (ck - (hi if side == "LONG" else li)) > 0)
                or s * (ck - float(ema1[k])) > 0
                or s * (ck - float(ema5[k])) > 0
                or s * (ck - float(vwap[k])) > 0
            )
            if turned and broke:
                confirmed = k
                break
        if confirmed != signal_idx:
            continue
        ext, wick = (ext_down, wick_down) if side == "LONG" else (ext_up, wick_up)
        return i, wick, ext / max(natr_i, 1e-12), float(bvr[i])
    return None


def decisive_score(
    *,
    symbol: str,
    side: Direction,
    row: Mapping[str, Any],
    dvol_20d_pit: float | None,
    trf_ratio: float | None,
    climax: bool,
) -> float:
    """ADR-0039 decisive confidence (0..100) from the scanner's own scorer, fed PIT values."""
    from tier0_sota.live.scanner import MTF_INTERVALS, evaluate_decisive_moment_and_quality

    weights = {name.lower(): weight for name, _, weight in MTF_INTERVALS}
    long_w = sum(w for k, w in weights.items() if row[f"mtf_{k}"] == "LONG")
    short_w = sum(w for k, w in weights.items() if row[f"mtf_{k}"] == "SHORT")
    meta = {
        "symbol": symbol,
        "price": float(row["c"]),
        "dollar_vol": dvol_20d_pit,
        "session_move_pct": float(row["move_from_open_pct"]),
        "tod_rvol": float(row["eff_tod_rvol"]),
        "vol_buildup_ratio": float(row["vol_buildup_ratio"]),
        "darkpool_trf_ratio": trf_ratio,
        "vwap_dist_pct": (float(row["c"]) / float(row["vwap"]) - 1.0) * 100.0,
        "first_hint_uv_ignition": not climax,
        "peak_confirmed": climax,
        "mtf_summary": {
            "mtf_alignment_score": 50.0 + (long_w - short_w) / sum(weights.values()) * 50.0,
            "intervals_aligned_long": sum(row[f"mtf_{k}"] == "LONG" for k in weights),
            "intervals_aligned_short": sum(row[f"mtf_{k}"] == "SHORT" for k in weights),
        },
    }
    return float(
        evaluate_decisive_moment_and_quality(meta, side=side, manifest_dir=None)[
            "decisive_confidence_score"
        ]
    )


def unenriched(event_id: str, status: Status, code_commit: str = "") -> dict[str, Any]:
    """The row of an event that could not be enriched: its id, the reason, nothing else."""
    row: dict[str, Any] = dict.fromkeys(ENRICHMENT_SCHEMA)
    return row | dict(
        event_id=event_id, enrichment_status=status, enrichment_code_commit=code_commit
    )


def enrich_symbol_day(
    events: Sequence[Mapping[str, Any]],
    bars_1m: pl.DataFrame,
    *,
    ctx: PitContext,
    code_commit: str = "",
) -> list[dict[str, Any]]:
    """One output row per input event of one symbol and trade date, in input order.

    Outcomes are booked adverse first; see `enrich_symbol_day_both_bookings`.
    """
    return enrich_symbol_day_both_bookings(events, bars_1m, ctx=ctx, code_commit=code_commit)[0]


def enrich_symbol_day_both_bookings(
    events: Sequence[Mapping[str, Any]],
    bars_1m: pl.DataFrame,
    *,
    ctx: PitContext,
    code_commit: str = "",
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """The enriched rows of one symbol-day, booked adverse first and favorable first.

    The first list labels outcomes. The second is the sensitivity: same events, same
    decision-time columns, outcome columns from the opposite same-bar booking. Both carry
    `same_bar_booking` and the two dependence flags.

    `events` are exporter rows. Only their identity, direction, kind, session, clocks,
    `entry_price`, `stop_frac` and `dvol_20d_pit` are read; no outcome column is.
    """
    if any(e["symbol"] != ctx.symbol or e["trade_date"] != ctx.trade_date for e in events):
        raise ValueError("events of another symbol or trade date")
    feat = decision_frame(bars_1m, ctx=ctx).filter(pl.col("ny_day") == ctx.trade_date)
    names = ("o", "h", "l", "c", "t_ns", "t_close_ns", "vwap", "ema5_1m", "natr_frac")
    arrays: dict[str, np.ndarray] = {k: feat[k].to_numpy() for k in names}
    arrays["ema5_5m"] = feat["ema5_5m"].fill_null(feat["ema5_1m"]).to_numpy()
    arrays["bar_vol_ratio"] = feat["bar_vol_ratio"].to_numpy()
    sessions = feat["sess"].to_list()
    rows = feat.select(
        "c", "vwap", "eff_tod_rvol", "vol_buildup_ratio", "bar_vol_ratio", "move_from_open_pct",
        "mtf_1m", "mtf_5m", "mtf_15m", "mtf_1h", "mtf_1d",
    )  # fmt: skip
    t_close, t_open = arrays["t_close_ns"], arrays["t_ns"]
    out: list[dict[str, Any]] = []
    opposite: list[dict[str, Any]] = []

    def skip(event_id: str, status: Status) -> None:
        out.append(unenriched(event_id, status, code_commit))
        opposite.append(unenriched(event_id, status, code_commit))

    for e in events:
        event_id, side = str(e["event_id"]), e["direction"]
        signal_ns, label_end = fit_ns(e["signal_bar_close_ns"]), fit_ns(e["label_end_ns"])
        entry, stop_frac = float(e["entry_price"]), float(e["stop_frac"])
        k = int(np.searchsorted(t_close, signal_ns, "left"))
        if e["session"] not in TRADABLE_SESSIONS:
            skip(event_id, "SESSION_CLOSED")
            continue
        if k >= len(t_close) or int(t_close[k]) != signal_ns:
            skip(event_id, "NO_SIGNAL_BAR")
            continue
        if abs(float(arrays["c"][k]) - entry) > 1e-9 * max(1.0, abs(entry)):
            skip(event_id, "ENTRY_PRICE_MISMATCH")
            continue
        end_excl = int(np.searchsorted(t_close, label_end, "right"))
        dvol = e.get("dvol_20d_pit")
        tier = quality_tier(symbol=ctx.symbol, price=entry, dvol_20d_pit=dvol)
        booked = [
            replay_exit(
                symbol=ctx.symbol,
                side=side,
                signal_idx=k,
                entry=entry,
                stop_frac=stop_frac,
                session=e["session"],
                natr_daily=ctx.natr_daily_pit,
                spread_bps=TIER_SPREAD_LIMIT_BPS[tier],
                arrays=arrays,
                end_excl=end_excl,
                favorable_first=favorable_first,
            )
            for favorable_first in (False, True)
        ]
        fields, other = booked
        if fields is None or other is None:
            skip(event_id, "NO_REPLAY_PATH")
            continue
        # Whether the decision is scored was the replay's call alone. The control is priced
        # separately: it enters at the open of the bar that opens exactly at the delay and
        # closes inside the label window. When there is no such bar the decision is kept and
        # has no control: a later bar's open is not a price at that clock.
        delayed_ns = signal_ns + CONTROL_DELAY_BARS * MINUTE
        delayed = int(np.searchsorted(t_open, delayed_ns, "left"))
        at_delay = delayed < end_excl and int(t_open[delayed]) == delayed_ns
        flags = dict(
            same_bar_rule_dependent=any(fields[key] != other[key] for key in BOOKING_SENSITIVE),
            exit_depends_on_booking=any(
                fields[key] != other[key] for key in ("exit_price", "exit_ns", "exit_cause")
            ),
            label_hit_depends_on_booking=fields["replay_hit_1r"] != other["replay_hit_1r"],
        )
        row = rows.row(k, named=True)
        reversal = e["event_kind"] == "REVERSAL"
        measures: dict[str, Any] = dict(bar_vol_ratio=float(row["bar_vol_ratio"]))
        if reversal:
            # The climax measures replace the signal bar's; absent when the bar is not found.
            found = locate_climax_bar(arrays, sessions, k, side)
            measures = dict(brk_idx=k, entry_idx=k)
            if found is not None:
                climax_idx, wick, extension, bvr = found
                measures |= dict(
                    climax_idx=climax_idx,
                    wick_fraction=min(1.0, wick),
                    extension_natr=extension,
                    bar_vol_ratio=bvr,
                )
        score = decisive_score(
            symbol=ctx.symbol,
            side=side,
            row=row,
            dvol_20d_pit=float(dvol) if dvol is not None else None,
            trf_ratio=ctx.trf_ratio,
            climax=reversal,
        )
        common = (
            unenriched(event_id, "OK", code_commit)
            | dict(
                feature_asof_ns=signal_ns,
                quality_tier=tier,
                natr_daily_pit=ctx.natr_daily_pit,
                trf_available_ns=ctx.trf_available_ns,
                trf_session=ctx.trf_session,
                trf_ratio=ctx.trf_ratio,
                volume_buildup_ratio=float(row["vol_buildup_ratio"]),
                mtf_1m=row["mtf_1m"],
                mtf_5m=row["mtf_5m"],
                mtf_15m=row["mtf_15m"],
                mtf_1h=row["mtf_1h"],
                mtf_1d=row["mtf_1d"],
                decisive_score=score,
                disarmed=score < DISARM_BELOW,
                delayed_entry_ns=delayed_ns if at_delay else None,
                delayed_entry_price=float(arrays["o"][delayed]) if at_delay else None,
            )
            | measures
            | flags
        )
        out.append(common | fields | dict(same_bar_booking="ADVERSE_FIRST"))
        opposite.append(common | other | dict(same_bar_booking="FAVORABLE_FIRST"))
    return out, opposite


__all__ = [
    "BOOKING_SENSITIVE",
    "ENRICHMENT_SCHEMA",
    "PitContext",
    "decision_frame",
    "decisive_score",
    "enrich_symbol_day",
    "enrich_symbol_day_both_bookings",
    "locate_climax_bar",
    "quality_tier",
    "replay_exit",
    "unenriched",
]
