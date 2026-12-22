"""Server-computed zero-lookahead SSOT chart overlays (Item 629A / Item 631).

Provides strictly causal overlays shared across all 5 chart surfaces (1m/5m/15m/1h/1D):
- Session & anchored VWAP using NautilusTrader with per-bar HLC/3 and volume.
  No output precedes the first positive observation.
- Closed 15m / 1h / 1D Meta-Trend bands & EMAs projected onto lower-TF charts with
  zero lookahead (higher-TF bar visible only for ``t >= bar_close_utc``).
- Anchored VWAPs: ``rth_open``, ``confirmed_swing``, ``known_at_catalyst`` with full
  provenance (``anchor_time``, ``knowable_at``, ``price_basis``, ``volume_basis``, ``source``).
- ATR bands, Wilder RSI, anchored Volume-by-Price (VBP with volume conservation,
  deterministic tie-breaking, POC, Value Area bounds, or honest ``UNAVAILABLE``).
- Causal pivot S/R zones and read-only NautilusTrader fill markers.
"""

from __future__ import annotations

import math
from bisect import bisect_right
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from typing import Any, Final
from zoneinfo import ZoneInfo

import exchange_calendars as xcals
import polars as pl
import pyarrow as pa
from alpaca.data.mappings import BAR_MAPPING
from nautilus_trader.indicators import (
    AverageTrueRange,
    MovingAverageType,
    RelativeStrengthIndex,
    VolumeWeightedAveragePrice,
)

from tier0_sota.live.terminal_feed_store import INTRADAY_INTERVAL_SECONDS

_NY_TZ: Final[ZoneInfo] = ZoneInfo("America/New_York")
_VWAP_SOURCE: Final = "nautilus_trader.indicators.VolumeWeightedAveragePrice"
_UTC_NS: Final = pa.timestamp("ns", tz="UTC")
_NS_PER_S: Final = 1_000_000_000
_OPEN_FIELDS: Final = (
    "open_s",
    "time",
    "bar_open_utc",
    "timestamp",
    "t",
    "timestamp_ns",
    "t_ns",
    "bucket_start_ns",
)
_CLOSE_FIELDS: Final = ("close_s", "bar_close_utc", "prior_close_utc")
_BAR_FIELDS: Final = (*BAR_MAPPING, *BAR_MAPPING.values(), "revision_count")


def _parse_epoch_ns(raw: Any) -> int | None:
    """Keep Nautilus UnixNanos exact. Arrow requires an offset for zoned ISO casts."""
    try:
        if isinstance(raw, (int, float)) and not isinstance(raw, bool):
            # Same epoch units as terminal_feed_store. Never round integer nanos via float.
            if isinstance(raw, float) and (not raw.is_integer() or raw >= 2**53):
                return None
            unit = "ns" if raw >= 10**16 else "ms" if raw >= 10**12 else "s"
            instant = pa.scalar(int(raw), type=pa.timestamp(unit, tz="UTC"))
        elif isinstance(raw, datetime) and raw.utcoffset() is not None:
            instant = pa.scalar(raw.astimezone(UTC))
        elif isinstance(raw, str):
            instant = pa.scalar(raw.strip())
        else:
            return None
        ns = instant.cast(_UTC_NS, safe=True).value
    except (OverflowError, TypeError, ValueError):
        return None
    return ns if ns > 0 else None


def _iso_from_s(ts: int) -> str:
    return datetime.fromtimestamp(ts, tz=UTC).isoformat()


def _normalize_bars(
    bars: Sequence[Mapping[str, Any]], *, asof_ns: int | None = None, timeframe: str | None = None
) -> list[dict[str, Any]]:
    """Only admit real closes on the terminal's whole-second grid."""
    daily = timeframe == "1D"
    interval = INTRADAY_INTERVAL_SECONDS.get(timeframe) if timeframe is not None else None
    if timeframe is not None and not daily and interval is None:
        return []
    by_close: dict[int, tuple[float, dict[str, Any]]] = {}
    for source in bars:
        # Never mask a corrupt or conflicting time with a different alias.
        opens = {_parse_epoch_ns(source[k]) for k in _OPEN_FIELDS if k in source}
        closes = {_parse_epoch_ns(source[k]) for k in _CLOSE_FIELDS if k in source}
        if len(closes) != 1 or len(opens) > 1:
            continue
        close_ns = closes.pop()
        open_ns = opens.pop() if opens else close_ns
        if (
            open_ns is None
            or close_ns is None
            or open_ns > close_ns
            or close_ns % _NS_PER_S
            or open_ns % _NS_PER_S
            or (asof_ns is not None and close_ns > asof_ns)
        ):
            continue
        open_s, close_s = open_ns // _NS_PER_S, close_ns // _NS_PER_S
        if interval is not None and (close_s - open_s != interval or close_s % interval):
            continue
        # Use the SDK's REST aliases after checking timestamps at full precision.
        # Check the original values since True == 1 and False == 0 in Python.
        if any(isinstance(source.get(k), bool) for k in _BAR_FIELDS):
            continue
        aliases = {
            name: source[key]
            for key, name in BAR_MAPPING.items()
            if key in source and name != "timestamp"
        }
        if any(name in source and source[name] != value for name, value in aliases.items()):
            continue
        b = {**source, **aliases} if aliases else source
        try:
            counts = {
                k: float(b[k]) for k in ("revision_count", "trade_count") if b.get(k) is not None
            }
            # The feed adapter converts counts to float and then int. Do not truncate.
            if any(not n.is_integer() or not 0 <= n < 2**53 for n in counts.values()):
                continue
            c = float(b["close"])
            if daily and not any(k in b for k in ("open", "high", "low")):
                # Only a prior close was supplied. It becomes observable at the close.
                o = h = l_val = c
            else:
                o, h, l_val = float(b["open"]), float(b["high"]), float(b["low"])
            v = float(b.get("volume", 0.0))
            vwap = float(b["vwap"]) if b.get("vwap") is not None else None
        except (KeyError, TypeError, ValueError, OverflowError):
            continue
        if (
            not all(math.isfinite(x) for x in (o, h, l_val, c, v))
            or l_val <= 0
            or not l_val <= c <= h
            or not l_val <= o <= h
            or v < 0
            or (vwap is not None and (not math.isfinite(vwap) or vwap <= 0))
        ):
            continue
        # Mirror the feed reader's highest-revision rule for direct and daily input.
        revision = counts.get("revision_count", 0.0)
        if close_s in by_close and revision < by_close[close_s][0]:
            continue
        by_close[close_s] = (
            revision,
            {
                "time": open_s,
                "open_s": open_s,
                "close_s": close_s,
                "bar_open_utc": _iso_from_s(open_s),
                "bar_close_utc": _iso_from_s(close_s),
                "open": o,
                "high": h,
                "low": l_val,
                "close": c,
                "volume": v,
                "vwap": vwap,
            },
        )
    return sorted((row for _, row in by_close.values()), key=lambda item: int(item["open_s"]))


def compute_observed_vwap_series(
    bars: Sequence[Mapping[str, Any]],
    *,
    anchor_time_s: int | None = None,
    knowable_at_s: int | None = None,
    price_basis: str = "typical_hlc3",
    volume_basis: str = "bar_volume",
    source: str = _VWAP_SOURCE,
) -> dict[str, Any]:
    """Start a fresh NautilusTrader VWAP at the selected anchor using the HLC/3 price.

    Strictly refuses zero-volume fallback as observed VWAP: whenever cumulative volume
    from the anchor is ``<= 0``, no fabricated price is emitted and status is
    ``UNAVAILABLE`` with reason ``ZERO_VOLUME_OBSERVED_VWAP_REFUSED``.
    """
    norm = _normalize_bars(bars)
    if not norm:
        return {
            "status": "UNAVAILABLE",
            "reason": "NO_CLOSED_BARS",
            "anchor_time": _iso_from_s(anchor_time_s) if anchor_time_s is not None else None,
            "knowable_at": _iso_from_s(knowable_at_s) if knowable_at_s is not None else None,
            "price_basis": price_basis,
            "volume_basis": volume_basis,
            "source": source,
            "points": [],
        }

    eff_anchor = anchor_time_s if anchor_time_s is not None else int(norm[0]["open_s"])
    eff_knowable = max(eff_anchor, knowable_at_s) if knowable_at_s is not None else eff_anchor

    vwap = VolumeWeightedAveragePrice()
    v_sum = 0.0
    points: list[dict[str, Any]] = []
    for bar in norm:
        open_s = int(bar["open_s"])
        close_s = int(bar["close_s"])
        if open_s < eff_anchor:
            continue
        tp = (float(bar["high"]) + float(bar["low"]) + float(bar["close"])) / 3.0
        vol = float(bar["volume"])
        if vol > 0.0:
            vwap.update_raw(tp, vol)
            v_sum += vol
        # Strictly causal visibility: emit only once knowable_at has elapsed AND volume > 0
        if close_s >= eff_knowable and vwap.initialized:
            points.append({"time": open_s, "value": round(vwap.value, 6)})

    if v_sum <= 0.0 or not points:
        return {
            "status": "UNAVAILABLE",
            "reason": "ZERO_VOLUME_OBSERVED_VWAP_REFUSED",
            "anchor_time": _iso_from_s(eff_anchor),
            "knowable_at": _iso_from_s(eff_knowable),
            "price_basis": price_basis,
            "volume_basis": volume_basis,
            "source": source,
            "points": [],
        }

    return {
        "status": "AVAILABLE",
        "reason": None,
        "anchor_time": _iso_from_s(eff_anchor),
        "knowable_at": _iso_from_s(eff_knowable),
        "price_basis": price_basis,
        "volume_basis": volume_basis,
        "source": source,
        "latest_value": points[-1]["value"],
        "cumulative_volume": round(v_sum, 6),
        "points": points,
    }


def compute_meta_trend_higher_tf_projection(
    lower_tf_bars: Sequence[Mapping[str, Any]],
    higher_tf_bars: Sequence[Mapping[str, Any]],
    *,
    higher_tf: str,
    fast_period: int = 8,
    slow_period: int = 21,
) -> dict[str, Any]:
    """Project closed higher-TF (15m/1h/1D) Meta-Trend EMAs & bands onto lower-TF timestamps.

    ZERO LOOKAHEAD INVARIANT: A higher-TF bar closing at ``htf_close_s`` is NEVER
    projected onto any lower-TF bar whose ``open_s < htf_close_s``.
    """
    low_norm = _normalize_bars(lower_tf_bars)
    # The daily feed may supply only a prior close, plotted at that instant.
    high_norm = _normalize_bars(higher_tf_bars, timeframe=higher_tf)
    if not low_norm or not high_norm or fast_period <= 0 or slow_period <= 0:
        return {
            "higher_tf": higher_tf,
            "status": "UNAVAILABLE",
            "reason": "INVALID_EMA_PERIOD"
            if fast_period <= 0 or slow_period <= 0
            else "INSUFFICIENT_HIGHER_TF_CLOSED_BARS",
            "fast_ema": [],
            "slow_ema": [],
            "band_upper": [],
            "band_lower": [],
        }

    # Polars adjust=False retains first-close seeding, including the first projection.
    # https://docs.pola.rs/api/python/stable/reference/series/api/polars.Series.ewm_mean.html
    closes = pl.Series([b["close"] for b in high_norm])
    htf_fast = closes.ewm_mean(span=fast_period, adjust=False).to_list()
    htf_slow = closes.ewm_mean(span=slow_period, adjust=False).to_list()
    atr = AverageTrueRange(14, MovingAverageType.Wilder, use_previous=True)

    # Strictly causal pointer: advance h_idx only when high_norm[h_idx].close_s <= l_bar.open_s
    fast_proj: list[dict[str, Any]] = []
    slow_proj: list[dict[str, Any]] = []
    upper_proj: list[dict[str, Any]] = []
    lower_proj: list[dict[str, Any]] = []

    h_idx = -1
    n_high = len(high_norm)
    for l_bar in low_norm:
        lt = int(l_bar["open_s"])
        while (h_idx + 1) < n_high and int(high_norm[h_idx + 1]["close_s"]) <= lt:
            h_idx += 1
            bar = high_norm[h_idx]
            atr.update_raw(bar["high"], bar["low"], bar["close"])
        if h_idx < 0:
            continue
        fv = round(htf_fast[h_idx], 6)
        sv = round(htf_slow[h_idx], 6)
        src_close_s = int(high_norm[h_idx]["close_s"])
        fast_proj.append({"time": lt, "value": fv, "source_htf_close_s": src_close_s})
        slow_proj.append({"time": lt, "value": sv, "source_htf_close_s": src_close_s})
        if not atr.initialized:
            continue
        band_w = atr.value * 1.5
        mid = (fv + sv) / 2.0
        upper_proj.append(
            {"time": lt, "value": round(mid + band_w, 6), "source_htf_close_s": src_close_s}
        )
        lower_proj.append(
            {"time": lt, "value": round(mid - band_w, 6), "source_htf_close_s": src_close_s}
        )

    return {
        "higher_tf": higher_tf,
        "status": "AVAILABLE" if fast_proj else "UNAVAILABLE",
        "reason": None if fast_proj else "NO_CLOSED_HIGHER_TF_PRIOR_TO_LOWER_TF",
        "zero_lookahead_enforced": True,
        "fast_period": fast_period,
        "slow_period": slow_period,
        "fast_ema": fast_proj,
        "slow_ema": slow_proj,
        "band_upper": upper_proj,
        "band_lower": lower_proj,
    }


def _rth_open_vwap(
    bars: Sequence[Mapping[str, Any]], last: int, timeframe: str | None
) -> dict[str, Any]:
    """Keep the most recently opened XNYS session, including its actual closing time."""
    cal = xcals.get_calendar("XNYS")
    cutoff = datetime.fromtimestamp(last, tz=UTC)
    index = int(cal.opens_nanos.searchsorted(last * _NS_PER_S, side="right")) - 1
    source = f"rth_open_anchor:{_VWAP_SOURCE}"
    if index < 0 or cutoff.astimezone(_NY_TZ).date() > cal.last_session.date():
        return {
            **compute_observed_vwap_series([], source=source),
            "reason": "NO_SESSION_HAS_OPENED" if index < 0 else "OUTSIDE_XNYS_CALENDAR",
        }

    opened, closed = cal.session_open_close(cal.sessions[index])
    start = int(opened.timestamp())
    end = min(last, int(closed.timestamp()))
    interval = INTRADAY_INTERVAL_SECONDS.get(timeframe or "1m")
    unavailable = compute_observed_vwap_series(
        [], anchor_time_s=start, knowable_at_s=start, source=source
    )
    if interval is None:
        return {**unavailable, "reason": "INTRADAY_BARS_REQUIRED"}
    expected = range(start, end - interval + 1, interval)
    if not expected:
        return {**unavailable, "reason": "NO_CLOSED_RTH_BARS"}
    by_open = {b["open_s"]: b for b in bars if b["close_s"] - b["open_s"] == interval}
    missing = [_iso_from_s(t) for t in expected if t not in by_open]
    if missing:
        return {**unavailable, "reason": "MISSING_RTH_BARS", "missing_bar_opens": missing}
    return compute_observed_vwap_series(
        [by_open[t] for t in expected], anchor_time_s=start, knowable_at_s=start, source=source
    )


def compute_anchored_vwaps(
    bars: Sequence[Mapping[str, Any]],
    *,
    timeframe: str | None = None,
    rth_asof_utc: str | None = None,
    catalyst_anchor_utc: str | None = None,
    catalyst_knowable_at_utc: str | None = None,
    swing_confirm_bars: int = 2,
) -> dict[str, dict[str, Any]]:
    """Use the snapshot cutoff for RTH, confirmed swing and known-at-catalyst alike."""
    asof_ns = None if rth_asof_utc is None else _parse_epoch_ns(rth_asof_utc) or 0
    norm = _normalize_bars(bars, asof_ns=asof_ns, timeframe=timeframe)
    out: dict[str, dict[str, Any]] = {}

    # A rejected observation can advance the snapshot but cannot fill a gap.
    if asof_ns is None:
        asof_ns = max(
            (
                _parse_epoch_ns(b[k]) or 0
                for b in bars
                for k in (*_OPEN_FIELDS, *_CLOSE_FIELDS)
                if k in b
            ),
            default=0,
        )
    out["rth_open"] = _rth_open_vwap(norm, asof_ns // _NS_PER_S, timeframe)
    if rth_asof_utc is not None and not asof_ns:
        out["rth_open"]["reason"] = "INVALID_SNAPSHOT_TIME"

    # 2. Confirmed-swing anchor (strictly causal: requires swing_confirm_bars to the right)
    swing_anchor_s: int | None = None
    swing_knowable_s: int | None = None
    k = max(1, int(swing_confirm_bars))
    if len(norm) >= (2 * k + 1):
        best_low = math.inf
        for i in range(k, len(norm) - k):
            lo_i = float(norm[i]["low"])
            left_ok = all(lo_i <= float(norm[j]["low"]) for j in range(i - k, i))
            right_ok = all(lo_i <= float(norm[j]["low"]) for j in range(i + 1, i + k + 1))
            if left_ok and right_ok and lo_i <= best_low:
                best_low = lo_i
                swing_anchor_s = int(norm[i]["open_s"])
                swing_knowable_s = int(norm[i + k]["close_s"])
    if swing_anchor_s is None:
        out["confirmed_swing"] = {
            "status": "UNAVAILABLE",
            "reason": "NO_CONFIRMED_SWING_ANCHOR",
            "anchor_time": None,
            "knowable_at": None,
            "price_basis": "typical_hlc3",
            "volume_basis": "bar_volume",
            "source": f"confirmed_swing_anchor:{_VWAP_SOURCE}",
            "points": [],
        }
    else:
        out["confirmed_swing"] = compute_observed_vwap_series(
            norm,
            anchor_time_s=swing_anchor_s,
            knowable_at_s=swing_knowable_s,
            price_basis="typical_hlc3",
            volume_basis="bar_volume",
            source=f"confirmed_swing_anchor:{_VWAP_SOURCE}",
        )

    # 3. Known-at-catalyst anchor (strictly gated on catalyst_knowable_at_utc)
    cat_anchor = _parse_epoch_ns(catalyst_anchor_utc)
    cat_knowable = _parse_epoch_ns(catalyst_knowable_at_utc)
    if cat_anchor is None or cat_knowable is None:
        out["known_at_catalyst"] = {
            "status": "UNAVAILABLE",
            "reason": "NO_PIT_CATALYST_ANCHOR",
            "anchor_time": None,
            "knowable_at": None,
            "price_basis": "typical_hlc3",
            "volume_basis": "bar_volume",
            "source": f"known_at_catalyst_anchor:{_VWAP_SOURCE}",
            "points": [],
        }
    else:
        out["known_at_catalyst"] = compute_observed_vwap_series(
            norm,
            anchor_time_s=(cat_anchor + _NS_PER_S - 1) // _NS_PER_S,
            knowable_at_s=(cat_knowable + _NS_PER_S - 1) // _NS_PER_S,
            price_basis="typical_hlc3",
            volume_basis="bar_volume",
            source=f"known_at_catalyst_anchor:{_VWAP_SOURCE}",
        )

    return out


def compute_atr_bands_and_rsi(
    bars: Sequence[Mapping[str, Any]],
    *,
    atr_period: int = 14,
    atr_mult: float = 2.0,
    rsi_period: int = 14,
) -> dict[str, Any]:
    """Publish each NautilusTrader Wilder series only after its own warm-up."""
    norm = _normalize_bars(bars)
    if len(norm) < 2 or atr_period <= 0 or rsi_period <= 0:
        return {
            "status": "UNAVAILABLE",
            "atr": [],
            "upper_band": [],
            "lower_band": [],
            "rsi": [],
        }

    atr_series: list[dict[str, Any]] = []
    upper_series: list[dict[str, Any]] = []
    lower_series: list[dict[str, Any]] = []
    rsi_series: list[dict[str, Any]] = []

    atr = AverageTrueRange(atr_period, MovingAverageType.Wilder, use_previous=True)
    rsi = RelativeStrengthIndex(rsi_period, MovingAverageType.Wilder)
    for b in norm:
        ts = int(b["open_s"])
        cl = float(b["close"])
        atr.update_raw(b["high"], b["low"], cl)
        rsi.update_raw(cl)
        if atr.initialized:
            atr_series.append({"time": ts, "value": round(atr.value, 6)})
            upper_series.append({"time": ts, "value": round(cl + atr_mult * atr.value, 6)})
            lower_series.append({"time": ts, "value": round(cl - atr_mult * atr.value, 6)})
        if rsi.initialized:
            rsi_series.append({"time": ts, "value": round(rsi.value, 4)})

    return {
        "status": "AVAILABLE" if atr_series or rsi_series else "UNAVAILABLE",
        "atr_period": atr_period,
        "atr_mult": atr_mult,
        "rsi_period": rsi_period,
        "atr": atr_series,
        "upper_band": upper_series,
        "lower_band": lower_series,
        "rsi": rsi_series,
    }


def compute_anchored_vbp(
    bars: Sequence[Mapping[str, Any]],
    *,
    num_bins: int = 24,
    value_area_pct: float = 0.70,
    volume_method: str = "bar_hl_range_uniform_distribution",
    source: str = "licensed_local_bars",
) -> dict[str, Any]:
    """Compute anchored Volume-by-Price (VBP) with strict volume conservation, POC & Value Area.

    Deterministic tie-breaking: on exact tied bin volume, lower bin index (closer to
    volume-weighted midpoint, then lower price) wins deterministically.
    Returns honest ``UNAVAILABLE`` when total positive volume is zero.
    """
    norm = _normalize_bars(bars)
    total_vol = sum(float(b["volume"]) for b in norm)
    if not norm or total_vol <= 0.0:
        return {
            "status": "UNAVAILABLE",
            "reason": "NO_POSITIVE_VOLUME_FOR_VBP",
            "volume_method": volume_method,
            "source": source,
            "total_volume": 0.0,
            "poc_price": None,
            "value_area_low": None,
            "value_area_high": None,
            "bins": [],
        }

    p_min = min(float(b["low"]) for b in norm)
    p_max = max(float(b["high"]) for b in norm)
    eff_bins = max(1, int(num_bins))
    if p_max <= p_min:
        bins = [
            {
                "bin_index": 0,
                "price_low": round(p_min, 6),
                "price_high": round(p_max, 6),
                "price_mid": round(p_min, 6),
                "volume": round(total_vol, 6),
            }
        ]
        return {
            "status": "AVAILABLE",
            "reason": None,
            "volume_method": volume_method,
            "source": source,
            "total_volume": round(total_vol, 6),
            "conserved_volume": round(total_vol, 6),
            "poc_price": round(p_min, 6),
            "poc_bin_index": 0,
            "value_area_pct": value_area_pct,
            "value_area_low": round(p_min, 6),
            "value_area_high": round(p_max, 6),
            "bins": bins,
        }

    step = (p_max - p_min) / float(eff_bins)
    bin_vols = [0.0] * eff_bins

    for b in norm:
        vol = float(b["volume"])
        if vol <= 0.0:
            continue
        lo = float(b["low"])
        hi = float(b["high"])
        if hi <= lo:
            idx = min(eff_bins - 1, max(0, int((lo - p_min) / step)))
            bin_vols[idx] += vol
        else:
            start_idx = min(eff_bins - 1, max(0, int((lo - p_min) / step)))
            end_idx = min(eff_bins - 1, max(0, int((hi - p_min) / step)))
            overlaps: list[tuple[int, float]] = []
            overlap_sum = 0.0
            for idx in range(start_idx, end_idx + 1):
                b_lo = p_min + idx * step
                b_hi = p_max if idx == eff_bins - 1 else (p_min + (idx + 1) * step)
                ov = max(0.0, min(hi, b_hi) - max(lo, b_lo))
                if ov > 0.0:
                    overlaps.append((idx, ov))
                    overlap_sum += ov
            if overlap_sum <= 0.0:
                bin_vols[start_idx] += vol
            else:
                for idx, ov in overlaps:
                    bin_vols[idx] += vol * (ov / overlap_sum)

    # POC with deterministic tie-breaking (highest volume, then lowest bin index)
    poc_idx = min(
        range(eff_bins),
        key=lambda idx: (-round(bin_vols[idx], 10), idx),
    )

    # Value Area expansion around POC until >= value_area_pct * total_vol
    target_vol = total_vol * float(value_area_pct)
    included = {poc_idx}
    acc_vol = bin_vols[poc_idx]
    lo_ptr = poc_idx - 1
    hi_ptr = poc_idx + 1
    while acc_vol < target_vol and (lo_ptr >= 0 or hi_ptr < eff_bins):
        left_v = bin_vols[lo_ptr] if lo_ptr >= 0 else -1.0
        right_v = bin_vols[hi_ptr] if hi_ptr < eff_bins else -1.0
        # Deterministic tie-break: prefer lower bin when equal
        if left_v >= right_v and lo_ptr >= 0:
            included.add(lo_ptr)
            acc_vol += bin_vols[lo_ptr]
            lo_ptr -= 1
        elif hi_ptr < eff_bins:
            included.add(hi_ptr)
            acc_vol += bin_vols[hi_ptr]
            hi_ptr += 1
        else:
            break

    va_min_idx = min(included)
    va_max_idx = max(included)

    bins_out: list[dict[str, Any]] = []
    for idx in range(eff_bins):
        b_lo = p_min + idx * step
        b_hi = p_max if idx == eff_bins - 1 else (p_min + (idx + 1) * step)
        bins_out.append(
            {
                "bin_index": idx,
                "price_low": round(b_lo, 6),
                "price_high": round(b_hi, 6),
                "price_mid": round((b_lo + b_hi) / 2.0, 6),
                "volume": round(bin_vols[idx], 6),
            }
        )

    poc_price = bins_out[poc_idx]["price_mid"]
    val_price = bins_out[va_min_idx]["price_low"]
    vah_price = bins_out[va_max_idx]["price_high"]

    return {
        "status": "AVAILABLE",
        "reason": None,
        "volume_method": volume_method,
        "source": source,
        "total_volume": round(total_vol, 6),
        "conserved_volume": round(sum(bin_vols), 6),
        "poc_price": poc_price,
        "poc_bin_index": poc_idx,
        "value_area_pct": value_area_pct,
        "value_area_coverage": round(acc_vol / total_vol, 6),
        "value_area_low": val_price,
        "value_area_high": vah_price,
        "bins": bins_out,
    }


def compute_pivot_sr_zones(
    bars: Sequence[Mapping[str, Any]],
    *,
    left_bars: int = 3,
    right_bars: int = 3,
    zone_half_width_pct: float = 0.0015,
) -> list[dict[str, Any]]:
    """Compute strictly causal pivot support/resistance zones (knowable after right_bars close)."""
    norm = _normalize_bars(bars)
    if len(norm) < (left_bars + right_bars + 1):
        return []
    zones: list[dict[str, Any]] = []
    for i in range(left_bars, len(norm) - right_bars):
        hi_i = float(norm[i]["high"])
        lo_i = float(norm[i]["low"])
        confirm_s = int(norm[i + right_bars]["close_s"])
        if all(hi_i >= float(norm[j]["high"]) for j in range(i - left_bars, i + right_bars + 1)):
            hw = hi_i * zone_half_width_pct
            zones.append(
                {
                    "kind": "RESISTANCE",
                    "price": round(hi_i, 6),
                    "zone_low": round(hi_i - hw, 6),
                    "zone_high": round(hi_i + hw, 6),
                    "pivot_time": int(norm[i]["open_s"]),
                    "knowable_at": _iso_from_s(confirm_s),
                }
            )
        if all(lo_i <= float(norm[j]["low"]) for j in range(i - left_bars, i + right_bars + 1)):
            hw = lo_i * zone_half_width_pct
            zones.append(
                {
                    "kind": "SUPPORT",
                    "price": round(lo_i, 6),
                    "zone_low": round(lo_i - hw, 6),
                    "zone_high": round(lo_i + hw, 6),
                    "pivot_time": int(norm[i]["open_s"]),
                    "knowable_at": _iso_from_s(confirm_s),
                }
            )
    return zones[-10:]


def build_nautilus_fill_markers(
    bars: Sequence[Mapping[str, Any]],
    fills: Sequence[Mapping[str, Any]] | None = None,
    *,
    asof_ns: int | None = None,
) -> list[dict[str, Any]]:
    """Convert read-only NautilusTrader fill records into lightweight-charts v5 markers."""
    norm = _normalize_bars(bars, asof_ns=asof_ns)
    if not norm or not fills:
        return []
    bar_times = [int(b["open_s"]) for b in norm]
    markers: list[dict[str, Any]] = []
    for f in fills:
        # Optional aliases can be null. All populated clocks must agree to the nanosecond.
        times = {
            _parse_epoch_ns(f[key])
            for key in ("ts_event", "filled_at", "time")
            if f.get(key) is not None
        }
        if len(times) != 1:
            continue
        ts_ns = times.pop()
        if ts_ns is None or (asof_ns is not None and ts_ns > asof_ns):
            continue
        # Do not backdate a fill in a gap or a still-open candle onto the preceding bar.
        i = bisect_right(bar_times, ts_ns // _NS_PER_S) - 1
        if i < 0 or ts_ns > norm[i]["close_s"] * _NS_PER_S:
            continue
        side = str(f.get("side") or "BUY").strip().upper()
        is_buy = side in {"BUY", "LONG"}
        qty = f.get("qty") or f.get("quantity") or 0
        px = f.get("price") or f.get("avg_px") or 0
        markers.append(
            {
                "time": bar_times[i],
                "position": "belowBar" if is_buy else "aboveBar",
                "color": "#26a69a" if is_buy else "#ef5350",
                "shape": "arrowUp" if is_buy else "arrowDown",
                "text": f"{'B' if is_buy else 'S'} {qty}@{px}",
                "side": side,
                "qty": qty,
                "price": px,
                "read_only": True,
                "source": str(f.get("source") or "nautilus_paper_readonly"),
            }
        )
    markers.sort(key=lambda m: int(m["time"]))
    return markers


def build_symbol_overlays_bundle(
    *,
    symbol: str,
    timeframe: str,
    bars_by_tf: Mapping[str, Sequence[Mapping[str, Any]]],
    rth_asof_utc: str | None = None,
    catalyst_anchor_utc: str | None = None,
    catalyst_knowable_at_utc: str | None = None,
    fills: Sequence[Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Use the manifest cutoff for every overlay and fill, including direct callers."""
    sym = str(symbol).strip().upper()
    source_bars = bars_by_tf.get(timeframe, ())
    asof_ns = None if rth_asof_utc is None else _parse_epoch_ns(rth_asof_utc) or 0
    primary_bars = _normalize_bars(source_bars, asof_ns=asof_ns, timeframe=timeframe)
    tf_order = ["1m", "5m", "15m", "1h", "1D"]
    tf_idx = tf_order.index(timeframe) if timeframe in tf_order else 0

    higher_tf_projections: dict[str, dict[str, Any]] = {}
    for htf in ("15m", "1h", "1D"):
        if tf_order.index(htf) > tf_idx:
            higher_tf_projections[htf] = compute_meta_trend_higher_tf_projection(
                primary_bars,
                bars_by_tf.get(htf, ()),
                higher_tf=htf,
            )

    return {
        "symbol": sym,
        "timeframe": timeframe,
        "zero_lookahead": True,
        "read_only": True,
        "session_vwap": compute_observed_vwap_series(primary_bars),
        "anchored_vwaps": compute_anchored_vwaps(
            source_bars,
            timeframe=timeframe,
            rth_asof_utc=rth_asof_utc,
            catalyst_anchor_utc=catalyst_anchor_utc,
            catalyst_knowable_at_utc=catalyst_knowable_at_utc,
        ),
        "higher_tf_meta_trend": higher_tf_projections,
        "atr_rsi": compute_atr_bands_and_rsi(primary_bars),
        "vbp": compute_anchored_vbp(primary_bars),
        "pivot_sr_zones": compute_pivot_sr_zones(primary_bars),
        "nautilus_fill_markers": build_nautilus_fill_markers(
            primary_bars, fills=fills, asof_ns=asof_ns
        ),
    }
