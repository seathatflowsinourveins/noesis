"""Offline pre-wall replay of early-entry decisions. No broker, scanner state or data discovery.

Callers pass the 1m bars of one symbol and one ET day plus point-in-time scalars. Every
feature of a decision is read from bars that closed at or before the decision bar; outcomes
come only from later bars of the same day.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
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
    MINUTE,
    TIER_SPREAD_LIMIT_BPS,
    TIERS,
    WALL,
    Direction,
    Tier,
    fit_ns,
)
from tier0_sota.engine import (
    DEFAULT_R_LOCK_TIERS,
    REENTRY_MAX_ATTEMPTS_PER_SESSION,
    TCA_CALIBRATED_COST_BPS_1X,
    compute_non_noise_min_trail_spec,
    compute_progressive_trailing_stop,
    get_session_protection_profile,
    select_pooled_trailing_schedule,
)
from tier0_sota.risk import MAX_STOP_LOSS_PCT, compute_capped_stop_price

Cause = Literal[
    "HARD_STOP",
    "TRAIL_STOP",
    "FAST_SELL_GAIN_PROTECT",
    "ADVERSE_CUT",
    "CLIMAX_FLATTEN",
    "LABEL_END",
]
TRADABLE_SESSIONS = ("PRE_MARKET", "RTH", "AFTER_HOURS")
WARMUP_BARS = 20  # prior same-day bars behind the 20-bar volume baseline
MIN_PRIOR_SESSIONS = 20
MIN_PRICE = 2.0  # ADR-0044 landscape floor
MIN_DVOL_20D = 5_000_000.0  # scanner FIRST_HINT_MIN_DOLLAR_VOL
CONTROL_DELAY_BARS = 2
REENTRY_COOLDOWN_BARS = 1  # 5 s and 60 s cooldowns both round up to one 1m bar
ADVERSE_CUT_MIN_CLOSES = 3  # execution.ADVERSE_BELOW_ENTRY_MIN_TICKS, counted in 1m closes
CONFIRM_MAX_BARS = 3
CLIMAX_SPACING_BARS = 5
CLIMAX_VOL_ZSCORE_MIN = 3.0  # conviction.evaluate_extreme_volume_reconcile_reverse co-gate


@dataclass(frozen=True)
class PitContext:
    """What was known about one symbol before its trade date opened."""

    symbol: str
    trade_date: date
    prior_close: float
    dvol_20d_pit: float
    mean_20d_vol: float
    natr_pit: float
    prior_sessions: int
    trf_ratio: float | None = None
    trf_session: str | None = None
    trf_available_ns: int | None = None


def liq_cohort(dvol_20d_pit: float) -> str:
    """The $10M / $50M / $200M buckets of the Table-2 playback export."""
    if dvol_20d_pit >= 200_000_000.0:
        return "GE_200M"
    if dvol_20d_pit >= 50_000_000.0:
        return "50M_200M"
    return "10M_50M" if dvol_20d_pit >= 10_000_000.0 else "LT_10M"


def quality_tier(*, symbol: str, price: float, dvol_20d_pit: float) -> Tier:
    """ADR-0039 tier from point-in-time price and dollar volume; spread is not observable."""
    from tier0_sota.live.scanner import classify_symbol_liquidity_quality

    tier, _, _ = classify_symbol_liquidity_quality(
        {"symbol": symbol, "price": price, "dollar_vol": dvol_20d_pit}, manifest_dir=None
    )
    return TIERS[tier]


def decision_frame(bars_1m: pl.DataFrame, *, ctx: PitContext) -> pl.DataFrame:
    """discovery's closed-bar frame for one symbol-day, plus a direction per timeframe."""
    frame = bars_1m.with_columns(pl.lit(float(ctx.mean_20d_vol)).alias("mean_20d_vol"))
    norm, _ = disc._normalize_mtf_playback_bars(
        frame, symbol=ctx.symbol, prewall_cutoff_date=WALL, fail_closed_postwall=True
    )
    fit_ns(int(norm.select(pl.col("t_close_ns").max()).item()))
    if norm["ny_day"].unique().to_list() != [ctx.trade_date] or ctx.trade_date > FIT_DAY:
        raise ValueError("expected bars of exactly the context trade date inside FIT")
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


@dataclass(frozen=True)
class Exit:
    idx: int
    ns: int
    price: float
    cause: Cause
    fields: dict[str, Any]


def replay_exit(
    *,
    symbol: str,
    side: Direction,
    entry_idx: int,
    signal_idx: int,
    session: str,
    natr_pit: float,
    spread_bps: Decimal,
    arrays: Mapping[str, np.ndarray],
    flatten_at: np.ndarray | None = None,
) -> Exit | None:
    """Replay the engine's lossless trailing schedule bar by bar after a next-open entry.

    Inside a bar the adverse extreme is read before the favorable one, and a stop raised by
    a bar takes effect on the next bar. `flatten_at[j]` exits at the open of bar j.
    """
    o, h, low, c = (arrays[k] for k in ("o", "h", "l", "c"))
    t_ns, t_close = arrays["t_ns"], arrays["t_close_ns"]
    n, sign = len(c), (1.0 if side == "LONG" else -1.0)
    entry = float(o[entry_idx])
    entry_d, natr_d = Decimal(str(entry)), Decimal(str(natr_pit))
    _, profiles = select_pooled_trailing_schedule(natr_d)
    prof = get_session_protection_profile(session, profiles)
    cap = min(prof.initial_max_loss_pct, MAX_STOP_LOSS_PCT)
    hard_d = compute_capped_stop_price(entry_d, side, max_loss_pct=cap)
    hard = float(hard_d)
    risk = abs(entry - hard)
    if risk <= 0.0:
        return None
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

    # Baseline: the hard stop alone, held to the end of the label window.
    base_exit, mfe, peak_idx, first_1r, stopped = float(c[n - 1]), 0.0, entry_idx, -1, False
    for j in range(entry_idx, n):
        if j > entry_idx and beyond(float(o[j]), hard):
            base_exit, stopped = float(o[j]), True
            break
        if beyond(adverse(j), hard):
            base_exit, stopped = hard, True
            break
        gain = sign * (favorable(j) - entry)
        if gain > mfe:
            mfe, peak_idx = gain, j
        if first_1r < 0 and gain >= risk:
            first_1r = j
    hit_1r = first_1r >= 0

    # Managed path.
    stop_d, stop, tier, fav = hard_d, hard, 0, entry
    armed_ever, adverse_run, mae = False, 0, 0.0
    out_idx, out_px, out_ns = n - 1, float(c[n - 1]), int(t_close[n - 1])
    cause: Cause = "LABEL_END"
    for j in range(entry_idx, n):
        if j > entry_idx and flatten_at is not None and bool(flatten_at[j]):
            out_idx, out_px, out_ns, cause = j, float(o[j]), int(t_ns[j]), "CLIMAX_FLATTEN"
            break
        stop_cause: Cause = "TRAIL_STOP" if tier >= 1 else "HARD_STOP"
        if j > entry_idx and beyond(float(o[j]), stop):
            out_idx, out_px, out_ns, cause = j, float(o[j]), int(t_ns[j]), stop_cause
            mae = max(mae, sign * (entry - out_px))
            break
        if beyond(adverse(j), stop):
            out_idx, out_px, out_ns, cause = j, stop, int(t_close[j]), stop_cause
            mae = max(mae, sign * (entry - stop))
            break
        mae = max(mae, sign * (entry - adverse(j)))
        if sign * (favorable(j) - fav) > 0.0:
            fav = favorable(j)
            stop_d, tier, _ = compute_progressive_trailing_stop(
                entry_price=entry_d,
                side=side,
                favorable_extreme=Decimal(str(fav)),
                current_stop=stop_d,
                profile=prof,
                cost_bps_per_side=TCA_CALIBRATED_COST_BPS_1X,
                natr_pct=natr_d,
                initial_stop=hard_d,
                non_noise_min_trail_pct=nn_d,
            )
            stop = float(stop_d)
        armed_ever = armed_ever or tier >= 1
        close = float(c[j])
        if j == n - 1:
            break
        if tier >= 1 and sign * (fav - close) / fav >= nn:
            out_idx, out_px, out_ns = j, close, int(t_close[j])
            cause = "FAST_SELL_GAIN_PROTECT"
            break
        adverse_run = adverse_run + 1 if tier == 0 and sign * (entry - close) / entry >= nn else 0
        if adverse_run >= ADVERSE_CUT_MIN_CLOSES:
            out_idx, out_px, out_ns, cause = j, close, int(t_close[j]), "ADVERSE_CUT"
            break

    realized = sign * (out_px - entry)
    protected = cause in ("TRAIL_STOP", "FAST_SELL_GAIN_PROTECT") or (
        cause == "CLIMAX_FLATTEN" and realized > 0.0
    )
    versus_baseline_bps = sign * (out_px - base_exit) / entry * 10_000.0
    fields: dict[str, Any] = dict(
        entry_price=entry,
        exit_price=out_px,
        hit_1r=hit_1r,
        mfe_r=mfe / risk,
        mae_r=mae / risk,
        realized_r=realized / risk,
        stop_first=bool(stopped and not hit_1r),
        lead_bars=int(peak_idx - signal_idx),
        gain_protect_triggered=bool(protected),
        gain_protect_saved_bps=versus_baseline_bps if protected else 0.0,
        adverse_cut_saved_bps=versus_baseline_bps if cause == "ADVERSE_CUT" else 0.0,
        fast_sell=cause == "FAST_SELL_GAIN_PROTECT",
        adverse_flip=bool(armed_ever and sign * (float(c[n - 1]) - entry) <= 0.0),
        exit_cause=cause,
        stop_frac=float(cap),
    )
    if hit_1r:
        fields.update(
            _winner_noise(side, entry, risk, arm_gain, entry_idx, peak_idx, first_1r, arrays)
        )
    return Exit(idx=out_idx, ns=out_ns, price=out_px, cause=cause, fields=fields)


def _winner_noise(
    side: Direction,
    entry: float,
    risk: float,
    arm_gain: float,
    entry_idx: int,
    peak_idx: int,
    first_1r: int,
    arrays: Mapping[str, np.ndarray],
) -> dict[str, Any]:
    """How much noise a decision that reached +1R absorbed on the way to its peak."""
    h, low, c, ema5, vwap = (arrays[k] for k in ("h", "l", "c", "ema5_1m", "vwap"))
    sign = 1.0 if side == "LONG" else -1.0
    fav, armed, heat, pullback_px, pullback_frac, trough = entry, False, 0.0, 0.0, 0.0, None
    run, longest = 0, 0
    for j in range(entry_idx, peak_idx + 1):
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
        gain_arm_r=format(DEFAULT_R_LOCK_TIERS[-1][0], "f"),
        adverse_cut_r=unit(heat / risk),
        fast_sell_trigger_r=unit(pullback_px / risk),
        ema_vwap_break_bars=int(min(60, longest + 1)),
    )
    if trough is not None:
        out["gain_lock_r"] = format(Decimal(str(round(min(0.99, max(0.0, trough)), 4))), "f")
    return out


def decisive_score(
    *, ctx: PitContext, side: Direction, row: Mapping[str, Any], climax: bool
) -> float:
    """ADR-0039 decisive confidence (0..100) from the scanner's own scorer, fed PIT values."""
    from tier0_sota.live.scanner import MTF_INTERVALS, evaluate_decisive_moment_and_quality

    weights = {name.lower(): weight for name, _, weight in MTF_INTERVALS}
    long_w = sum(w for k, w in weights.items() if row[f"mtf_{k}"] == "LONG")
    short_w = sum(w for k, w in weights.items() if row[f"mtf_{k}"] == "SHORT")
    meta = {
        "symbol": ctx.symbol,
        "price": float(row["c"]),
        "dollar_vol": ctx.dvol_20d_pit,
        "session_move_pct": float(row["move_from_open_pct"]),
        "tod_rvol": float(row["eff_tod_rvol"]),
        "vol_buildup_ratio": float(row["vol_buildup_ratio"]),
        "darkpool_trf_ratio": ctx.trf_ratio,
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


def _confirmed_reversals(
    arrays: Mapping[str, np.ndarray], n: int
) -> dict[int, tuple[int, Direction, float, float, float]]:
    """Map confirmation bar -> (climax bar, reversal side, wick, extension in NATR, bvr).

    A climax bar needs bvr >= 3.50 with time-of-day RVOL >= 3.50 or a volume z-score
    >= 3.00, a rejection wick >= 0.35 of its range and an extension from session VWAP
    >= 2.00 x 1m NATR. It confirms on one of the next three bars.
    """
    o, h, low, c = (arrays[k] for k in ("o", "h", "l", "c"))
    vwap, ema1, ema5, natr, bvr = (
        arrays[k] for k in ("vwap", "ema5_1m", "ema5_5m", "natr_frac", "bar_vol_ratio")
    )
    out: dict[int, tuple[int, Direction, float, float, float]] = {}
    last = -CLIMAX_SPACING_BARS
    for i in range(WARMUP_BARS, n - 2):
        rng = float(h[i] - low[i])
        if i - last < CLIMAX_SPACING_BARS or rng <= 0.0:
            continue
        if float(bvr[i]) < CLIMAX_BVR_MIN or not (
            float(arrays["eff_tod_rvol"][i]) >= CLIMAX_BVR_MIN
            or float(arrays["vol_zscore"][i]) >= CLIMAX_VOL_ZSCORE_MIN
        ):
            continue
        vw, body_hi, body_lo = max(1e-6, float(vwap[i])), max(o[i], c[i]), min(o[i], c[i])
        unit = vw * max(1e-6, float(natr[i]))
        up = ((float(h[i]) - vw) / unit, (float(h[i]) - float(body_hi)) / rng)
        down = ((vw - float(low[i])) / unit, (float(body_lo) - float(low[i])) / rng)
        need_ext, need_wick = CLIMAX_EXTENSION_NATR_MIN, CLIMAX_WICK_MIN
        side: Direction | None = (
            "SHORT"
            if up[0] >= need_ext and up[1] >= need_wick
            else ("LONG" if down[0] >= need_ext and down[1] >= need_wick else None)
        )
        if side is None:
            continue
        s = 1.0 if side == "LONG" else -1.0
        for k in range(i + 1, min(i + CONFIRM_MAX_BARS, n - 2) + 1):
            ck = float(c[k])
            turned = s * (ck - float(o[k])) > 0 or s * (ck - float(c[i])) > 0
            broke = (
                s * (ck - float(h[i] if side == "LONG" else low[i])) > 0
                or s * (ck - float(ema1[k])) > 0
                or s * (ck - float(ema5[k])) > 0
                or s * (ck - float(vwap[k])) > 0
            )
            if turned and broke:
                ext, wick = down if side == "LONG" else up
                out.setdefault(k, (i, side, wick, ext, float(bvr[i])))
                last = k
                break
    return out


def replay_symbol_day(
    bars_1m: pl.DataFrame, *, ctx: PitContext, code_commit: str = ""
) -> list[dict[str, Any]]:
    """Every early-entry, re-entry and flatten-first climax-reversal decision of one symbol-day.

    A reversal is entered only as the reverse leg of a position that a confirmed climax just
    flattened. ADR-0044 discarded standalone counter-trend climax entries.
    """
    from tier0_sota.live.scanner import (
        FIRST_HINT_MAX_ABS_MOVE_PCT,
        FIRST_HINT_MIN_TOD_RVOL,
        FIRST_HINT_MIN_VOL_BUILDUP_MOVE_PCT,
        FIRST_HINT_MIN_VOL_BUILDUP_RATIO,
    )

    if (
        ctx.prior_sessions < MIN_PRIOR_SESSIONS
        or ctx.prior_close < MIN_PRICE
        or ctx.dvol_20d_pit < MIN_DVOL_20D
        or not ctx.natr_pit > 0.0
    ):
        return []
    feat = decision_frame(bars_1m, ctx=ctx)
    n = feat.height
    if n < WARMUP_BARS + CONTROL_DELAY_BARS + 3:
        return []
    names = ("o", "h", "l", "c", "t_ns", "t_close_ns", "vwap", "ema5_1m", "natr_frac")
    arrays: dict[str, np.ndarray] = {k: feat[k].to_numpy() for k in names}
    arrays["ema5_5m"] = feat["ema5_5m"].fill_null(feat["ema5_1m"]).to_numpy()
    for k in ("bar_vol_ratio", "vol_buildup_ratio", "move_from_open_pct", "eff_tod_rvol"):
        arrays[k] = feat[k].to_numpy()
    arrays["vol_zscore"] = feat["vol_zscore"].to_numpy()
    sess = feat["sess"].to_list()
    rows = feat.select(
        "c", "vwap", "eff_tod_rvol", "vol_buildup_ratio", "move_from_open_pct",
        "mtf_1m", "mtf_5m", "mtf_15m", "mtf_1h", "mtf_1d",
    )  # fmt: skip
    t_close, t_open = arrays["t_close_ns"], arrays["t_ns"]
    label_end = int(t_close[n - 1])
    tier = quality_tier(symbol=ctx.symbol, price=ctx.prior_close, dvol_20d_pit=ctx.dvol_20d_pit)
    spread = TIER_SPREAD_LIMIT_BPS[tier]
    reversals = _confirmed_reversals(arrays, n)
    events: list[dict[str, Any]] = []
    free_from, prior, forced = WARMUP_BARS, None, None  # prior: (side, exit ns) of last trade
    reentries: dict[str, int] = {}

    def emit(
        kind: str, side: Direction, signal: int, extra: dict[str, Any], flatten: np.ndarray | None
    ) -> Exit | None:
        entry_idx = signal + 1
        signal_ns = int(t_close[signal])
        delayed = int(np.searchsorted(t_open, signal_ns + CONTROL_DELAY_BARS * MINUTE, "left"))
        if entry_idx >= n - 1 or delayed >= n - 1 or sess[entry_idx] not in TRADABLE_SESSIONS:
            return None
        out = replay_exit(
            symbol=ctx.symbol,
            side=side,
            entry_idx=entry_idx,
            signal_idx=signal,
            session=sess[entry_idx],
            natr_pit=ctx.natr_pit,
            spread_bps=spread,
            arrays=arrays,
            flatten_at=flatten,
        )
        if out is None:
            return None
        row = rows.row(signal, named=True)
        score = decisive_score(ctx=ctx, side=side, row=row, climax=kind == "REVERSAL")
        events.append(
            dict(
                event_id=event_id(ctx.symbol, kind, side, signal_ns),
                symbol=ctx.symbol,
                event_kind=kind,
                direction=side,
                session=sess[entry_idx],
                liq_cohort=liq_cohort(ctx.dvol_20d_pit),
                quality_tier=tier,
                signal_bar_close_ns=signal_ns,
                label_end_ns=label_end,
                natr_pit=ctx.natr_pit,
                dvol_20d_pit=ctx.dvol_20d_pit,
                feature_asof_ns=signal_ns,
                trf_available_ns=ctx.trf_available_ns,
                trf_session=ctx.trf_session,
                trf_ratio=ctx.trf_ratio,
                volume_buildup_ratio=float(row["vol_buildup_ratio"]),
                mtf_1m=row["mtf_1m"],
                mtf_5m=row["mtf_5m"],
                mtf_15m=row["mtf_15m"],
                mtf_1h=row["mtf_1h"],
                mtf_1d=row["mtf_1d"],
                delayed_entry_ns=signal_ns + CONTROL_DELAY_BARS * MINUTE,
                delayed_entry_price=float(arrays["o"][delayed]),
                entry_idx=entry_idx,
                decisive_score=score,
                disarmed=score < DISARM_BELOW,
                trade_date=ctx.trade_date,
                window="FIT",
                wall_date=date.fromisoformat(WALL),
                fit_end_date=FIT_DAY,
                label_truncated_at_wall=False,
                code_commit=code_commit,
                **extra,
                **out.fields,
            )
        )
        return out

    i = WARMUP_BARS
    while i < n - 2:
        if forced is not None and i == forced[0]:
            # Flatten-first: the reverse leg is decided one bar after the flatten.
            _, side, extra = forced
            forced = None
            out = emit("REVERSAL", side, i, extra, None)
            if out is not None:
                prior, free_from = (side, out.ns), out.idx + REENTRY_COOLDOWN_BARS
        if i < free_from or sess[i] not in TRADABLE_SESSIONS:
            i += 1
            continue
        move = float(arrays["move_from_open_pct"][i])
        # First hint: volume building now on a day already unusually active for the hour.
        if not (
            float(arrays["vol_buildup_ratio"][i]) >= FIRST_HINT_MIN_VOL_BUILDUP_RATIO
            and float(arrays["eff_tod_rvol"][i]) >= FIRST_HINT_MIN_TOD_RVOL
            and FIRST_HINT_MIN_VOL_BUILDUP_MOVE_PCT <= abs(move) <= FIRST_HINT_MAX_ABS_MOVE_PCT
        ):
            i += 1
            continue
        side: Direction = "LONG" if move >= 0.0 else "SHORT"
        kind = "REENTRY" if prior is not None and prior[0] == side else "IGNITION"
        extra: dict[str, Any] = dict(bar_vol_ratio=float(arrays["bar_vol_ratio"][i]))
        if kind == "REENTRY" and prior is not None:
            if reentries.get(sess[i], 0) >= REENTRY_MAX_ATTEMPTS_PER_SESSION:
                i += 1
                continue
            extra |= dict(prior_exit_ns=prior[1], cooldown_bars=REENTRY_COOLDOWN_BARS)
        # A confirmed climax against the open position flattens it at the next open.
        flatten = np.zeros(n, dtype=bool)
        for k, (_, rev_side, *_rest) in reversals.items():
            if k > i and rev_side != side and k + 1 < n:
                flatten[k + 1] = True
        out = emit(kind, side, i, extra, flatten)
        if out is None:
            i += 1
            continue
        prior, free_from = (side, out.ns), out.idx + REENTRY_COOLDOWN_BARS
        if kind == "REENTRY":
            reentries[sess[i]] = reentries.get(sess[i], 0) + 1
        if out.cause == "CLIMAX_FLATTEN" and out.idx < n - 2:
            climax, rev_side, wick, ext, bvr = reversals[out.idx - 1]
            forced = (
                out.idx,
                rev_side,
                dict(
                    wick_fraction=min(1.0, wick), extension_natr=ext, bar_vol_ratio=bvr,
                    climax_idx=climax, brk_idx=out.idx - 1,
                    prior_exit_ns=out.ns, cooldown_bars=REENTRY_COOLDOWN_BARS,
                ),
            )  # fmt: skip
            free_from = out.idx  # the reverse leg owns the next decision
        i = max(i + 1, out.idx)
    return events


def event_id(symbol: str, kind: str, direction: str, signal_bar_close_ns: int) -> str:
    """Same digest as the Table-2 playback export: sha256 of symbol:kind:direction:signal."""
    raw = f"{symbol}:{kind}:{direction}:{signal_bar_close_ns}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


__all__ = [
    "PitContext",
    "decision_frame",
    "event_id",
    "liq_cohort",
    "quality_tier",
    "replay_exit",
    "replay_symbol_day",
]
