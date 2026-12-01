"""Shared typed builders, constants, and contract resolver for E2E extreme-mover tests."""

from __future__ import annotations

import importlib
from datetime import UTC, datetime
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path
from typing import Any, Final
from zoneinfo import ZoneInfo

import numpy as np
import polars as pl

RISK_KERNEL_SHA256: Final[str] = "ad8071dcd4196c4c529c02107114ebfdda6692bc9d7c220031f1b19ea3e4d847"
DISCOVERY_WALL_ISO: Final[str] = "2026-10-15"
DISCOVERY_WALL_UTC_NS: Final[int] = (
    int(datetime(2026, 10, 15, 23, 59, 59, tzinfo=UTC).timestamp()) * 1_000_000_000 + 999_999_999
)
REPO_ROOT: Final[Path] = Path(__file__).resolve().parent.parent.parent
REAL_PREWALL_LAKE_DIR: Final[Path] = Path("/mnt/z/sota-data/prewall-lake")
_NY_TZ: Final[ZoneInfo] = ZoneInfo("America/New_York")

__all__ = [
    "DISCOVERY_WALL_ISO",
    "DISCOVERY_WALL_UTC_NS",
    "REAL_PREWALL_LAKE_DIR",
    "REPO_ROOT",
    "RISK_KERNEL_SHA256",
    "build_l1_queue_slice",
    "build_mrna_trade_ticks",
    "build_rule612_crossing_bars",
    "build_slgl_trade_ticks",
    "build_synthetic_trade_returns",
    "et_to_utc_ns",
    "require_contract",
]


def require_contract(module_path: str, symbol: str, *, owner: str) -> Any:
    """Resolve an M1-M4 contract symbol at test runtime; fail loudly if absent."""
    try:
        mod = importlib.import_module(module_path)
    except ModuleNotFoundError as exc:
        raise AssertionError(
            f"Missing {owner} contract module: {module_path}.{symbol} ({exc})"
        ) from exc
    obj = getattr(mod, symbol, None)
    assert obj is not None, f"Missing {owner} contract: {module_path}.{symbol}"
    return obj


def et_to_utc_ns(day_iso: str, time_et: str = "09:30:00") -> int:
    """Convert an ET calendar date + HH:MM[:SS] string into UTC epoch nanoseconds."""
    if day_iso > DISCOVERY_WALL_ISO:
        raise ValueError(
            f"Refused post-wall date {day_iso} > {DISCOVERY_WALL_ISO} in pre-wall fixture builder"
        )
    parts = [int(p) for p in time_et.split(":")]
    hour = parts[0]
    minute = parts[1] if len(parts) > 1 else 0
    second = parts[2] if len(parts) > 2 else 0
    dt_ny = datetime.fromisoformat(day_iso).replace(
        hour=hour, minute=minute, second=second, tzinfo=_NY_TZ
    )
    dt_utc = dt_ny.astimezone(UTC)
    ns = int(dt_utc.timestamp()) * 1_000_000_000 + dt_utc.microsecond * 1_000
    if ns > DISCOVERY_WALL_UTC_NS:
        raise ValueError(f"Generated timestamp {ns} exceeds pre-wall boundary")
    return ns


def _quantize_rule612_float(price: float) -> float:
    dec = Decimal(str(price))
    tick = Decimal("0.0001") if dec < Decimal("1.00") else Decimal("0.01")
    return float(dec.quantize(tick, rounding=ROUND_HALF_UP))


def build_slgl_trade_ticks(
    day: str = "2024-12-23",
    *,
    start_et: str = "09:30:00",
    count: int = 120,
    step_ms: int = 500,
    spike_at_idx: int | None = 20,
    cross_rule612: bool = True,
    seed: int = 42,
) -> pl.DataFrame:
    """Build deterministic pre-wall SLGL trade ticks calibrated to historical regimes.

    - ``2024-12-23``: Rule-612 crossing rally ``$0.406 -> $0.9999 -> $1.00 -> $1.65``
    - ``2024-07-25``: Sub-dollar climax ``$0.60 -> $0.4499``
    - ``2025-05-02``: Pre-1:10 reverse-split session ``$0.7748 -> $0.73``
    - ``2025-05-05``: Post-1:10 reverse-split session ``$7.1067 -> $4.42``
    """
    if count < 2:
        raise ValueError("count must be >= 2")
    if step_ms <= 0:
        raise ValueError("step_ms must be > 0")

    base_ns = et_to_utc_ns(day, start_et)
    step_ns = step_ms * 1_000_000
    rng = np.random.default_rng(seed)

    if day == "2024-07-25":
        anchors = np.linspace(0.60, 0.4499, count)
    elif day == "2025-05-02":
        anchors = np.linspace(0.7748, 0.7300, count)
    elif day == "2025-05-05":
        anchors = np.linspace(7.1067, 4.4200, count)
    elif cross_rule612:
        pre_n = max(1, count // 3)
        mid_n = max(1, count // 3)
        post_n = count - pre_n - mid_n
        anchors = np.concatenate(
            [
                np.linspace(0.4060, 0.9999, pre_n, endpoint=True),
                np.linspace(1.00, 1.35, mid_n, endpoint=False),
                np.linspace(1.35, 1.65, post_n, endpoint=True),
            ]
        )
    else:
        anchors = np.linspace(0.4060, 0.9200, count)

    timestamps = [base_ns + i * step_ns for i in range(count)]
    if timestamps[-1] > DISCOVERY_WALL_UTC_NS:
        raise ValueError("Trade tick series exceeds DISCOVERY_WALL_UTC_NS")

    prices: list[float] = []
    sizes: list[float] = []
    exchanges: list[str] = []
    conditions: list[list[str]] = []
    tapes: list[str] = []
    venue_cycle = ("Q", "P", "D", "K")

    for i in range(count):
        jitter = float(rng.normal(0.0, 0.0015))
        raw_px = max(0.05, float(anchors[i]) * (1.0 + jitter))
        if day == "2024-12-23" and cross_rule612:
            if i == max(1, count // 3) - 1:
                raw_px = 0.9999
            elif i == max(1, count // 3):
                raw_px = 1.00
        px = _quantize_rule612_float(raw_px)
        base_sz = float(rng.integers(100, 500))
        if spike_at_idx is not None and i >= spike_at_idx:
            mult = 80.0 if i < spike_at_idx + 12 else 25.0
            base_sz *= mult
        prices.append(px)
        sizes.append(base_sz)
        exchanges.append(venue_cycle[i % len(venue_cycle)])
        conditions.append(["@"])
        tapes.append("C")

    return pl.DataFrame(
        {
            "symbol": pl.Series(["SLGL"] * count, dtype=pl.String),
            "t_ns": pl.Series(timestamps, dtype=pl.Int64),
            "p": pl.Series(prices, dtype=pl.Float64),
            "s": pl.Series(sizes, dtype=pl.Float64),
            "exchange": pl.Series(exchanges, dtype=pl.String),
            "conditions": pl.Series(conditions, dtype=pl.List(pl.String)),
            "tape": pl.Series(tapes, dtype=pl.String),
        }
    )


def build_mrna_trade_ticks(
    day: str = "2026-08-19",
    *,
    start_et: str = "09:30:00",
    count: int = 120,
    step_ms: int = 500,
    spike_at_idx: int | None = 20,
    seed: int = 108,
) -> pl.DataFrame:
    """Build deterministic pre-wall MRNA trade ticks (``$116.02 -> $174.38`` surge)."""
    if count < 2:
        raise ValueError("count must be >= 2")
    if step_ms <= 0:
        raise ValueError("step_ms must be > 0")

    base_ns = et_to_utc_ns(day, start_et)
    step_ns = step_ms * 1_000_000
    rng = np.random.default_rng(seed)
    anchors = np.linspace(116.02, 174.38, count)

    timestamps = [base_ns + i * step_ns for i in range(count)]
    if timestamps[-1] > DISCOVERY_WALL_UTC_NS:
        raise ValueError("Trade tick series exceeds DISCOVERY_WALL_UTC_NS")

    prices: list[float] = []
    sizes: list[float] = []
    exchanges: list[str] = []
    conditions: list[list[str]] = []
    tapes: list[str] = []
    venue_cycle = ("Q", "P", "N", "D")

    for i in range(count):
        jitter = float(rng.normal(0.0, 0.0005))
        px = round(max(1.0, float(anchors[i]) * (1.0 + jitter)), 2)
        base_sz = float(rng.integers(200, 1_200))
        if spike_at_idx is not None and i >= spike_at_idx:
            mult = 60.0 if i < spike_at_idx + 15 else 20.0
            base_sz *= mult
        prices.append(px)
        sizes.append(base_sz)
        exchanges.append(venue_cycle[i % len(venue_cycle)])
        conditions.append(["@"])
        tapes.append("C")

    return pl.DataFrame(
        {
            "symbol": pl.Series(["MRNA"] * count, dtype=pl.String),
            "t_ns": pl.Series(timestamps, dtype=pl.Int64),
            "p": pl.Series(prices, dtype=pl.Float64),
            "s": pl.Series(sizes, dtype=pl.Float64),
            "exchange": pl.Series(exchanges, dtype=pl.String),
            "conditions": pl.Series(conditions, dtype=pl.List(pl.String)),
            "tape": pl.Series(tapes, dtype=pl.String),
        }
    )


def build_rule612_crossing_bars(
    symbol: str = "SLGL",
    *,
    day: str = "2024-12-23",
    interval_ns: int = 60_000_000_000,
    count: int = 60,
    start_et: str = "09:30:00",
) -> pl.DataFrame:
    """Build deterministic pre-wall OHLCV bars crossing the ``$1.00`` Rule-612 boundary."""
    if count < 6:
        raise ValueError("count must be >= 6 to span sub-dollar and >= $1.00 regimes")
    if interval_ns <= 0:
        raise ValueError("interval_ns must be > 0")

    base_ns = et_to_utc_ns(day, start_et)
    sym_u = symbol.strip().upper()
    third = count // 3

    closes = np.concatenate(
        [
            np.linspace(0.4060, 0.9999, third, endpoint=True),
            np.linspace(1.00, 1.32, third, endpoint=False),
            np.linspace(1.32, 1.65, count - 2 * third, endpoint=True),
        ]
    )
    closes[third - 1] = 0.9999
    closes[third] = 1.00

    t_ns_list: list[int] = []
    t_close_list: list[int] = []
    opens: list[float] = []
    highs: list[float] = []
    lows: list[float] = []
    cls_out: list[float] = []
    vols: list[float] = []
    trades: list[int] = []
    vwaps: list[float] = []

    prev_c = 0.4060
    for i in range(count):
        t0 = base_ns + i * interval_ns
        t1 = t0 + interval_ns
        if t1 > DISCOVERY_WALL_UTC_NS:
            raise ValueError("Generated bar exceeds DISCOVERY_WALL_UTC_NS")
        c_val = _quantize_rule612_float(float(closes[i]))
        o_val = _quantize_rule612_float(prev_c)
        hi_raw = max(o_val, c_val) * 1.015
        lo_raw = min(o_val, c_val) * 0.985
        h_val = _quantize_rule612_float(hi_raw)
        l_val = max(0.0001, _quantize_rule612_float(lo_raw))
        h_val = max(h_val, o_val, c_val)
        l_val = min(l_val, o_val, c_val)
        vw_val = _quantize_rule612_float(0.5 * (o_val + c_val))
        vw_val = min(h_val, max(l_val, vw_val))
        vol = 50_000.0 if i < third else (450_000.0 if i < 2 * third else 250_000.0)

        t_ns_list.append(t0)
        t_close_list.append(t1)
        opens.append(o_val)
        highs.append(h_val)
        lows.append(l_val)
        cls_out.append(c_val)
        vols.append(vol)
        trades.append(int(vol // 250) + 1)
        vwaps.append(vw_val)
        prev_c = c_val

    return pl.DataFrame(
        {
            "symbol": pl.Series([sym_u] * count, dtype=pl.String),
            "t_ns": pl.Series(t_ns_list, dtype=pl.Int64),
            "t_close_ns": pl.Series(t_close_list, dtype=pl.Int64),
            "o": pl.Series(opens, dtype=pl.Float64),
            "h": pl.Series(highs, dtype=pl.Float64),
            "l": pl.Series(lows, dtype=pl.Float64),
            "c": pl.Series(cls_out, dtype=pl.Float64),
            "v": pl.Series(vols, dtype=pl.Float64),
            "n": pl.Series(trades, dtype=pl.Int64),
            "vw": pl.Series(vwaps, dtype=pl.Float64),
        }
    )


def build_l1_queue_slice(
    symbol: str = "MRNA",
    *,
    day: str = "2026-08-19",
    mid_price: float | None = None,
    spread_bps: float | None = None,
    n_quotes: int = 120,
    n_trades: int = 60,
    step_ns: int = 100_000_000,
    start_et: str = "09:30:00",
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Build causal L1 ``(quotes_df, trades_df)`` directly usable by ``hftbacktest``."""
    if n_quotes < 10 or n_trades < 4:
        raise ValueError("n_quotes must be >= 10 and n_trades >= 4")
    if step_ns <= 0:
        raise ValueError("step_ns must be > 0")

    sym_u = symbol.strip().upper()
    if mid_price is None:
        mid_price = 0.45 if sym_u == "SLGL" else (116.02 if sym_u == "MRNA" else 100.0)
    if spread_bps is None:
        spread_bps = 25.0 if sym_u == "SLGL" else (5.0 if sym_u == "MRNA" else 10.0)

    tick = 0.0001 if mid_price < 1.0 else 0.01
    half_spread = max(tick, mid_price * (spread_bps / 20_000.0))
    base_ns = et_to_utc_ns(day, start_et)

    q_ts: list[int] = []
    bps: list[float] = []
    bss: list[float] = []
    aps: list[float] = []
    ass: list[float] = []

    for i in range(n_quotes):
        t_ns = base_ns + i * step_ns
        if t_ns > DISCOVERY_WALL_UTC_NS:
            raise ValueError("L1 quote exceeds DISCOVERY_WALL_UTC_NS")
        drift = (i / n_quotes) * (4.0 * tick)
        bp = _quantize_rule612_float(max(tick, mid_price + drift - half_spread))
        ap = _quantize_rule612_float(max(bp + tick, mid_price + drift + half_spread))
        q_ts.append(t_ns)
        bps.append(bp)
        aps.append(ap)
        bss.append(float(200 + (i % 5) * 100))
        ass.append(float(200 + ((i + 2) % 5) * 100))

    t_ts: list[int] = []
    tps: list[float] = []
    tss: list[float] = []
    stride = max(1, (n_quotes - 2) // n_trades)
    for j in range(n_trades):
        q_idx = min(n_quotes - 2, 1 + j * stride)
        ts = q_ts[q_idx] + step_ns // 2
        px = aps[q_idx] if j % 2 == 0 else bps[q_idx]
        t_ts.append(ts)
        tps.append(px)
        tss.append(300.0 if sym_u == "MRNA" else 150.0)

    quotes_df = pl.DataFrame(
        {
            "symbol": pl.Series([sym_u] * n_quotes, dtype=pl.String),
            "t_ns": pl.Series(q_ts, dtype=pl.Int64),
            "bp": pl.Series(bps, dtype=pl.Float64),
            "bs": pl.Series(bss, dtype=pl.Float64),
            "ap": pl.Series(aps, dtype=pl.Float64),
            "as": pl.Series(ass, dtype=pl.Float64),
        }
    )
    trades_df = pl.DataFrame(
        {
            "symbol": pl.Series([sym_u] * n_trades, dtype=pl.String),
            "t_ns": pl.Series(t_ts, dtype=pl.Int64),
            "p": pl.Series(tps, dtype=pl.Float64),
            "s": pl.Series(tss, dtype=pl.Float64),
        }
    )
    return quotes_df, trades_df


def build_synthetic_trade_returns(
    n_per_leg: int = 60,
    *,
    mean_bps: float = 45.0,
    std_bps: float = 35.0,
    seed: int = 42,
) -> dict[str, np.ndarray]:
    """Build raw unrounded finite fractional returns for ``LONG``, ``SHORT``, ``COMBINED``."""
    if n_per_leg < 1:
        raise ValueError("n_per_leg must be >= 1")
    if std_bps <= 0.0:
        raise ValueError("std_bps must be > 0")

    mean_f = float(mean_bps) * 1e-4
    std_f = float(std_bps) * 1e-4
    rng_long = np.random.default_rng(seed)
    rng_short = np.random.default_rng(seed + 1)

    long_rets = np.asarray(rng_long.normal(mean_f, std_f, size=n_per_leg), dtype=np.float64)
    short_rets = np.asarray(rng_short.normal(mean_f, std_f, size=n_per_leg), dtype=np.float64)
    combined_rets = np.concatenate([long_rets, short_rets]).astype(np.float64)

    for leg_arr in (long_rets, short_rets, combined_rets):
        if not np.all(np.isfinite(leg_arr)):
            raise ValueError("Generated non-finite synthetic trade return")

    return {
        "LONG": long_rets,
        "SHORT": short_rets,
        "COMBINED": combined_rets,
    }
