"""Offline enrichment of Table-2 playback events. It adds columns keyed on `event_id`.

The events come from the Table-2 exporter (`scripts/build_persymbol_mtf_playback_manifest.py
--events-parquet`), the only producer of them. This module detects no event, drops none,
moves no event's time and never recomputes a column the exporter emits: every output column
has a name the exporter does not use. `natr_pit` stays the exporter's 1-minute measure; the
daily-scale measure the schedule buckets need is the separate column `natr_daily_pit`.

Each decision-time column is read from bars that closed at or before the event's signal
bar and from sessions before its trade date. The two-minute paired control price is the
observed open of the bar opening exactly two minutes after the signal bar inside the label
window, or null when no such bar exists. No managed exit, simulated fill, or outcome label
is computed here, and no broker or scanner state is read.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date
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
    TIERS,
    WALL,
    Direction,
    Tier,
    fit_ns,
)

Status = Literal[
    "OK",
    "THIN_HISTORY",
    "NO_BARS",
    "PARTITION_REJECTED",
    "NO_SIGNAL_BAR",
    "ENTRY_PRICE_MISMATCH",
    "SESSION_CLOSED",
    # No bar after the signal bar closes inside the label window, or the row states no
    # positive finite risk unit. Decided from indices and entry * stop_frac only.
    "NO_FORWARD_WINDOW",
]
TRADABLE_SESSIONS = ("PRE_MARKET", "RTH", "AFTER_HOURS")
MIN_PRIOR_SESSIONS = 20  # sessions behind the 20-day volume baseline
NATR_SESSIONS = 14  # sessions behind the daily true-range ratio
CONTROL_DELAY_BARS = 2  # the paired control enters two minutes after the signal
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
    "enrichment_code_commit": pl.String,
}  # fmt: skip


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
        two_r = 2.0 * (0.015 if sessions[i] == "PRE_MARKET" else 0.02)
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

    `events` are exporter rows. Only their identity, direction, kind, session, clocks,
    `entry_price`, `stop_frac` and `dvol_20d_pit` are read; no outcome column is read and
    no simulated exit or fill is computed.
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

    def skip(event_id: str, status: Status) -> None:
        out.append(unenriched(event_id, status, code_commit))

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
        risk = entry * stop_frac
        if k + 1 > end_excl - 1 or not (np.isfinite(risk) and risk > 0.0):
            skip(event_id, "NO_FORWARD_WINDOW")
            continue
        dvol = e.get("dvol_20d_pit")
        tier = quality_tier(symbol=ctx.symbol, price=entry, dvol_20d_pit=dvol)
        # The two-minute control enters at the observed open of the bar that opens exactly
        # at the delay and closes inside the label window, or null when no such bar exists.
        delayed_ns = signal_ns + CONTROL_DELAY_BARS * MINUTE
        delayed = int(np.searchsorted(t_open, delayed_ns, "left"))
        at_delay = delayed < end_excl and int(t_open[delayed]) == delayed_ns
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
        out.append(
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
        )
    return out


__all__ = [
    "ENRICHMENT_SCHEMA",
    "PitContext",
    "Status",
    "decision_frame",
    "decisive_score",
    "enrich_symbol_day",
    "locate_climax_bar",
    "quality_tier",
    "unenriched",
]
