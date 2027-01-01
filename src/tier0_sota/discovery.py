"""Strict causal PIT (<= 2026-10-15, t_ns+60s, XNYS), multi-feed regime & upstream signals."""

from __future__ import annotations

import hashlib
import io
import math
import os
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, date, datetime, timedelta
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, Self, TypedDict
from zoneinfo import ZoneInfo

import numpy as np
import polars as pl
from nautilus_trader import model as nm
from nautilus_trader.common import DataActor, DataActorConfig
from nautilus_trader.indicators import SimpleMovingAverage, VolumeWeightedAveragePrice
from nautilus_trader.persistence import BarDataWrangler

if TYPE_CHECKING:
    from tier0_sota.conviction import EarlySecondBreakingPointSignal

MAX_PREWALL_DATE: date = date(2026, 10, 15)


class PreWallViolationError(ValueError):
    """Raised when a caller attempts to use post-wall (> 2026-10-15) data."""


_RAW_WALL_ISO = os.environ.get("TIER0_PREWALL_CUTOFF", "").strip() or MAX_PREWALL_DATE.isoformat()
DISCOVERY_WALL_DATE: date = date.fromisoformat(_RAW_WALL_ISO)
if DISCOVERY_WALL_DATE > MAX_PREWALL_DATE:
    raise PreWallViolationError(
        f"TIER0_PREWALL_CUTOFF {DISCOVERY_WALL_DATE} exceeds maximum pre-wall date "
        f"{MAX_PREWALL_DATE}"
    )
DISCOVERY_WALL_ISO: str = DISCOVERY_WALL_DATE.isoformat()
DISCOVERY_WALL_UTC_NS: int = (
    int(
        datetime(
            DISCOVERY_WALL_DATE.year,
            DISCOVERY_WALL_DATE.month,
            DISCOVERY_WALL_DATE.day,
            23,
            59,
            59,
            tzinfo=UTC,
        ).timestamp()
    )
    * 1_000_000_000
    + 999_999_999
)


def _default_native_data_root() -> Path:
    return Path("Z:/sota-data") if os.name == "nt" else Path.home() / "sota-data"


DEFAULT_DATA_ROOT: Path = Path(
    os.environ.get("TIER0_DATA_ROOT", "").strip() or str(_default_native_data_root())
)
DEFAULT_MARKET_DATA_ROOT: Path = Path(
    os.environ.get("TIER0_MARKET_DATA_ROOT", "").strip() or str(DEFAULT_DATA_ROOT / "prewall-lake")
)
BAR_DURATION_NS: int = 60_000_000_000
WARMUP_BARS: int = 40
FEATURE_COLS: list[str] = ["roc", "rsi", "natr", "vol_ratio"]
REGIME_BENCHMARK_SYMBOLS: tuple[str, ...] = ("SPY", "QQQ", "SOXX", "RSP", "VIX")
_NY_TZ = ZoneInfo("America/New_York")
FIT_END_DATE: date = date(2026, 10, 1)
FIT_END_ISO: str = FIT_END_DATE.isoformat()
FIT_END_CLOSE_UTC_NS: int = (
    int(datetime(2026, 10, 1, 20, 0, 0, tzinfo=_NY_TZ).timestamp()) * 1_000_000_000
)


class PlaybackEventRecord(TypedDict):
    """Typed causal playback event emitted inside `evaluate_symbol_mtf_volume_playback`."""

    event_id: str
    symbol: str
    event_kind: Literal["IGNITION", "REVERSAL"]
    direction: Literal["LONG", "SHORT"]
    session: Literal["PRE_MARKET", "RTH", "AFTER_HOURS", "CLOSED"]
    trade_date: date
    signal_bar_close_ns: int
    label_end_ns: int
    entry_price: float
    stop_frac: float
    hit_1r: bool | None
    hit_2r: bool | None
    survived: bool | None
    mfe_r: float | None
    reversal_hit: bool | None
    label_truncated_at_wall: bool


def et_session_end_close_ns(day: date | str) -> int:
    """Return UTC ns for `day 20:00:00 America/New_York` (right-inclusive ET close cutoff)."""
    d = parse_iso_date(day)
    dt_et = datetime(d.year, d.month, d.day, 20, 0, 0, tzinfo=_NY_TZ)
    return int(dt_et.timestamp()) * 1_000_000_000


def compute_playback_event_id(
    symbol: str,
    event_kind: Literal["IGNITION", "REVERSAL"],
    direction: Literal["LONG", "SHORT"],
    signal_bar_close_ns: int,
) -> str:
    """Deterministic SHA-256 hex digest of `symbol:event_kind:direction:signal_bar_close_ns`."""
    raw = f"{symbol}:{event_kind}:{direction}:{signal_bar_close_ns}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _coerce_playback_session(
    raw_session: str,
) -> Literal["PRE_MARKET", "RTH", "AFTER_HOURS", "CLOSED"]:
    """Validate playback session token while explicitly preserving `CLOSED` without remapping."""
    if raw_session == "PRE_MARKET":
        return "PRE_MARKET"
    if raw_session == "RTH":
        return "RTH"
    if raw_session == "AFTER_HOURS":
        return "AFTER_HOURS"
    if raw_session == "CLOSED":
        return "CLOSED"
    raise ValueError(f"Unsupported playback session token: {raw_session!r}")


@lru_cache(maxsize=1)
def get_xnys_calendar() -> Any:
    """Lazily load and cache the XNYS exchange calendar to avoid import-time overhead."""
    import warnings

    import exchange_calendars as xcals

    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            category=DeprecationWarning,
            message=r".*DatetimeTZDtype.*",
            module=r"pandas\.core\.series",
        )
        return xcals.get_calendar("XNYS")


@lru_cache(maxsize=1)
def _bar_schema() -> Any:
    """Lazily build and cache the Pandera Polars bar schema on first validation."""
    import pandera.polars as pa

    bs: dict[str, Any] = {
        "symbol": pa.Column(pl.String, nullable=False),
        "t_ns": pa.Column(pl.Int64, checks=pa.Check.le(DISCOVERY_WALL_UTC_NS), nullable=False),
        **{c: pa.Column(pl.Float64, checks=pa.Check.gt(0.0), nullable=False) for c in "ohlc"},
        "v": pa.Column(pl.Float64, checks=pa.Check.ge(0.0), nullable=False),
    }
    return pa.DataFrameSchema(bs, strict=False)


def _env_positive_int(name: str, default: int, *, max_val: int = 32) -> int:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        val = int(raw)
        return max(1, min(val, max_val))
    except ValueError:
        return default


def _catboost_device_kwargs() -> dict[str, Any]:
    """Return CatBoost task_type (and clamped gpu_ram_part in GPU mode only)."""
    task = os.environ.get("TIER0_CATBOOST_TASK_TYPE", "CPU").strip().upper() or "CPU"
    if task != "GPU":
        return {"task_type": task}
    raw_part = os.environ.get("TIER0_CATBOOST_GPU_RAM_PART", "").strip()
    gpu_ram_part = 0.40
    if raw_part:
        try:
            parsed = float(raw_part)
        except ValueError:
            parsed = 0.40
        if math.isfinite(parsed):
            gpu_ram_part = max(0.05, min(0.95, parsed))
    return {"task_type": "GPU", "gpu_ram_part": gpu_ram_part}


def parse_iso_date(value: date | str) -> date:
    """Parse an ISO YYYY-MM-DD date string or datetime to UTC `date`."""
    if isinstance(value, datetime):
        return (value.astimezone(UTC) if value.tzinfo else value).date()
    if isinstance(value, date):
        return value
    dt = datetime.fromisoformat(str(value).strip().replace("Z", "+00:00"))
    return (dt.astimezone(UTC) if dt.tzinfo else dt).date()


def assert_pre_wall_date(value: date | str) -> date:
    """Fail closed if `value` lies after DISCOVERY_WALL_DATE (2026-10-15)."""
    parsed = parse_iso_date(value)
    if parsed > DISCOVERY_WALL_DATE:
        raise PreWallViolationError(f"Refused post-wall date {parsed} > {DISCOVERY_WALL_ISO}")
    return parsed


def assert_pre_wall_ns(ts_utc_ns: int) -> int:
    """Fail closed if a UTC nanosecond timestamp exceeds DISCOVERY_WALL_UTC_NS."""
    if ts_utc_ns > DISCOVERY_WALL_UTC_NS:
        raise PreWallViolationError(f"Refused post-wall timestamp {ts_utc_ns} > wall")
    return ts_utc_ns


def previous_xnys_session(day: date | str) -> date:
    """Return the strictly prior XNYS trading session via exchange_calendars."""
    return get_xnys_calendar().previous_session(assert_pre_wall_date(day)).date()


def validate_causal_bars(
    df: pl.DataFrame, *, validate: bool = True, bar_duration_ns: int = BAR_DURATION_NS
) -> pl.DataFrame:
    """Attach causal `t_close_ns = t_ns + bar_duration_ns` and enforce pre-wall & OHLC checks."""
    c = pl.col
    dur_ns = int(bar_duration_ns)
    if dur_ns <= 0:
        raise ValueError(f"bar_duration_ns must be > 0, got {bar_duration_ns}")
    if "t_ns" not in df.columns or df.height == 0:
        raise ValueError("bars DataFrame missing t_ns or empty")
    out = df.with_columns((c("t_ns") + pl.lit(dur_ns, dtype=pl.Int64)).alias("t_close_ns"))
    if isinstance(mx := out.select(c("t_ns").max()).item(), int):
        assert_pre_wall_ns(mx)
    out = out.filter(c("t_close_ns") <= DISCOVERY_WALL_UTC_NS)
    if out.height > 0 and validate:
        _bar_schema().validate(out)
        fin = pl.all_horizontal(c(k).is_finite() for k in ("o", "h", "l", "c", "v"))
        hi_lo = (c("h") < pl.max_horizontal("o", "c")) | (c("l") > pl.min_horizontal("o", "c"))
        if bad := out.filter(~fin | hi_lo | (c("h") < c("l"))).height:
            raise ValueError(f"Invalid non-finite or OHLC-ordered bars ({bad})")
    return out


def load_minute_bars_day(
    day: date | str,
    *,
    symbols: Sequence[str] | None = None,
    root: Path | None = None,
    validate: bool = True,
) -> pl.DataFrame:
    """Load one pre-wall XNYS session of 1-minute SIP bars with causal `t_close_ns`."""
    d = assert_pre_wall_date(day)
    if root is None:
        if market_root := os.environ.get("TIER0_MARKET_DATA_ROOT", "").strip():
            root = Path(market_root)
        elif data_root := os.environ.get("TIER0_DATA_ROOT", "").strip():
            root = Path(data_root) / "prewall-lake"
        else:
            root = DEFAULT_MARKET_DATA_ROOT
    if not (day_dir := root / "alpaca-sip" / "raw" / "bars-1min" / d.isoformat()).is_dir():
        raise FileNotFoundError(f"No bars-1min directory for {d.isoformat()}: {day_dir}")
    lf = pl.scan_parquet(str(day_dir / "*.parquet"))
    if symbols is not None:
        lf = lf.filter(pl.col("symbol").is_in([s.upper() for s in symbols]))
    return validate_causal_bars(lf.collect(), validate=validate)


def df_to_equity_and_bars(
    sym_df: pl.DataFrame,
    sym: str,
    usd: nm.Currency | None = None,
    *,
    enforce_prewall: bool = True,
    bar_duration_ns: int = BAR_DURATION_NS,
    bar_spec: str = "1-MINUTE-LAST-EXTERNAL",
) -> tuple[nm.Equity, nm.BarType, list[nm.Bar], int]:
    """Convert OHLCV Polars DataFrame to Nautilus Equity & Bars.

    Fails closed on post-wall timestamps (`> 2026-10-15`) by default (`enforce_prewall=True`).
    Setting `enforce_prewall=False` is strictly reserved for observational-only post-wall
    shadow-replay (e.g. live/paper TCA parity reconciliation, zero parameter tuning).
    """
    dur_ns = int(bar_duration_ns)
    if dur_ns <= 0:
        raise ValueError(f"bar_duration_ns must be > 0, got {bar_duration_ns}")
    if "t_ns" not in sym_df.columns or sym_df.height == 0:
        raise ValueError("bars DataFrame missing t_ns or empty")
    if not {"o", "h", "l", "c", "v"}.issubset(sym_df.columns):
        raise ValueError("bars DataFrame missing required OHLCV columns")
    c, ks = pl.col, (("o", "open"), ("h", "high"), ("l", "low"), ("c", "close"))
    fin = pl.all_horizontal(c(k).cast(pl.Float64).is_finite().fill_null(False) for k in "ohlcv")
    agg = [
        c("t_ns").min(),
        c("t_ns").max(),
        c("t_ns").null_count(),
        c("t_ns").n_unique(),
        pl.min_horizontal(*(c(k) for k, _ in ks)).min(),
        c("l").min(),
        c("c").min(),
        (c("h") < c("l")).any(),
        fin.all(),
    ]
    t0_v, tmax_v, tn, tu, mn, lo_v, cl_v, inv, ok_f = sym_df.select(
        [e.alias(f"_{i}") for i, e in enumerate(agg)]
    ).row(0)
    if tn or t0_v is None or tmax_v is None or not ok_f or lo_v is None or cl_v is None:
        raise ValueError("bars DataFrame contains null or non-finite t_ns/OHLCV values")
    if enforce_prewall:
        assert_pre_wall_ns(int(tmax_v))
        assert_pre_wall_ns(int(tmax_v) + dur_ns)
    if int(t0_v) < 0 or int(tu) != sym_df.height or float(mn) <= 0.0 or bool(inv):
        raise ValueError("bars DataFrame has negative, duplicate, or inverted OHLC values")
    prec = 4 if min(float(lo_v), float(cl_v)) < 1.03 else 2
    t0, cur, s = int(t0_v), usd or nm.Currency.from_str("USD"), nm.Symbol(sym)
    inst = nm.Equity(
        instrument_id=nm.InstrumentId(s, nm.Venue("XNAS")),
        raw_symbol=s,
        currency=cur,
        price_precision=prec,
        price_increment=nm.Price(10 ** (-prec), prec),
        lot_size=nm.Quantity.from_int(1),
        ts_event=t0,
        ts_init=t0,
    )
    bt = nm.BarType.from_str(f"{sym}.XNAS-{bar_spec}")
    buf, dec_t = io.BytesIO(), pl.Decimal(38, 16)
    ts_e = c("t_ns").cast(pl.UInt64) + dur_ns
    if prec == 4:
        ohlc = [
            pl.when(c(k).cast(dec_t) >= 1.0)
            .then(c(k).cast(dec_t).round(2))
            .otherwise(c(k).cast(dec_t).round(4))
            .alias(a)
            for k, a in ks
        ]
    else:
        ohlc = [c(k).cast(dec_t).round(prec).alias(a) for k, a in ks]
    vol = c("v").round(0).clip(lower_bound=1.0).cast(dec_t).round(0).alias("volume")
    q_df = sym_df.select(*ohlc, vol, ts_e.alias("ts_event"), ts_e.alias("ts_init"))
    if prec == 4:
        q_df = q_df.with_columns(
            pl.max_horizontal("high", "open", "close").alias("high"),
            pl.min_horizontal("low", "open", "close").alias("low"),
        )
    q_df.write_ipc_stream(buf)
    bars = BarDataWrangler(str(bt), prec, 0).process_record_batch_bytes(buf.getvalue())
    return inst, bt, bars, prec


def step_rth_5m_bar(
    st: dict[str, Any],
    day: date,
    minute_et: int,
    o: float,
    h: float,
    lo: float,
    c: float,
    vw: float,
    *,
    rth_close_hm: int = 960,
) -> None:
    """Update causal RTH (09:30 to XNYS close ET) 5-min ORL5 / FR5 / VWAP-fail state."""
    if not (570 <= minute_et < rth_close_hm):
        st.clear()
        return
    if st.get("day") not in (None, day):
        st.clear()
    st["day"], rl, gl = day, st.get("r_lim"), st.get("g_lim")
    if "orl" not in st:
        st.update(orl=lo, orh=h, red=False, grn=False, orl_brk=False, orh_brk=False)
        st.update(vw_fail=False, vw_rec=False)
        return
    st["orl_brk"], st["orh_brk"] = bool(c < st["orl"]), bool(c > st["orh"])
    st["vw_fail"] = bool((h > vw and c < vw) or (st.get("vw_fail") and c <= vw))
    st["vw_rec"] = bool((lo < vw and c > vw) or (st.get("vw_rec") and c >= vw))
    rp, gp = st.get("r_px"), st.get("g_px")
    r_tr = rp is not None and (lo < rp or c < rp) and c < vw
    g_tr = gp is not None and (h > gp or c > gp) and c > vw
    for kp, flag, arm, trig, rst in (
        ("r", "red", c < o, r_tr, rl is not None and h > rl),
        ("g", "grn", c > o, g_tr, gl is not None and lo < gl),
    ):
        px_k, lim_k = f"{kp}_px", f"{kp}_lim"
        if st.get(lim_k) is not None and rst:
            st[px_k], st[lim_k], st[flag] = None, None, False
        elif st.get(lim_k) is None and arm:
            st[px_k], st[lim_k] = (lo, h) if kp == "r" else (h, lo)
        elif st.get(lim_k) is not None and trig:
            st[flag] = True


def _combine_sym_regimes(vals: Sequence[int]) -> int:
    if not vals:
        return 0
    if max(vals) <= -1 or (min(vals) < 0 and max(vals) <= 0):
        return -1
    if min(vals) >= 0 and sum(1 for v in vals if v >= 1) > len(vals) / 2:
        return 1
    return 0


class MarketRegimeActorConfig(DataActorConfig):
    """Configuration for native multi-feed NautilusTrader market regime actor."""

    def __new__(cls, *args: Any, actor_id: nm.ActorId | None = None, **kwargs: Any) -> Self:
        del args, kwargs
        d: dict[str, Any] = {"actor_id": actor_id or nm.ActorId("TIER0-MARKET-REGIME")}
        return super().__new__(cls, **d)

    def __init__(
        self,
        bar_types: Sequence[nm.BarType | str] = (),
        trend_window: int = 30,
        crash_ret_threshold: float = -0.0035,
        bull_ret_threshold: float = 0.0020,
        actor_id: nm.ActorId | None = None,
    ) -> None:
        del actor_id
        super().__init__()
        self.bar_types = tuple(
            nm.BarType.from_str(b) if isinstance(b, str) else b for b in bar_types
        )
        self.trend_window = int(trend_window)
        self.crash_ret_threshold = float(crash_ret_threshold)
        self.bull_ret_threshold = float(bull_ret_threshold)


class MarketRegimeActor(DataActor):
    """Publishes causal multi-feed `market_regime` (+1 bull, -1 crash, 0 neutral) signals."""

    def __init__(self, config: MarketRegimeActorConfig) -> None:
        super().__init__(config)
        self._cfg, self.bar_types = config, tuple(config.bar_types)
        self.trend_window, self.last_regime = int(config.trend_window), 0
        self._bars: dict[
            nm.BarType, tuple[SimpleMovingAverage, VolumeWeightedAveragePrice, deque[float]]
        ] = {}
        self._days: dict[nm.BarType, date] = {}
        self._sym_reg: dict[nm.BarType, int] = {}

    def on_start(self) -> None:
        for bt in self.bar_types:
            sma = SimpleMovingAverage(self.trend_window)
            dq: deque[float] = deque(maxlen=self.trend_window + 1)
            self._bars[bt] = (sma, VolumeWeightedAveragePrice(), dq)
            self.register_indicator_for_bars(bt, sma)
            self.subscribe_bars(bt)

    def on_bar(self, bar: nm.Bar) -> None:
        if (st := self._bars.get(bt := bar.bar_type)) is None:
            return
        sma, vwap, dq = st
        ny_day = datetime.fromtimestamp(int(bar.ts_event) // 1_000_000_000, tz=_NY_TZ).date()
        if self._days.get(bt) != ny_day:
            vwap.reset()
            self._days[bt] = ny_day
        vwap.handle_bar(bar)
        dq.append(ci := float(bar.close))
        wi = (ci / max(1e-6, dq[0]) - 1.0) if len(dq) > self.trend_window else 0.0
        mi = float(sma.value) if sma.initialized else ci
        vw = float(vwap.value) if vwap.initialized else ci
        reg = (
            -1
            if (ci < mi and ci < vw and wi <= self._cfg.crash_ret_threshold)
            else int(ci > mi and ci > vw and wi >= self._cfg.bull_ret_threshold)
        )
        self._sym_reg[bt] = reg
        self.last_regime = _combine_sym_regimes([self._sym_reg.get(k, 0) for k in self.bar_types])
        self.publish_signal("market_regime", self.last_regime, ts_event=int(bar.ts_event))


def _with_daily_vwap(df: pl.DataFrame) -> pl.DataFrame:
    v_pos, c_f = pl.col("v").cast(pl.Float64).clip(lower_bound=0.0), pl.col("c").cast(pl.Float64)
    pv, vv = (c_f * v_pos).cum_sum().over("ny_day"), v_pos.cum_sum().over("ny_day")
    return df.with_columns(pl.when(vv > 0.0).then(pv / vv).otherwise(c_f).alias("vw"))


def _ny_date_expr(col_name: str, alias: str) -> pl.Expr:
    ep = pl.from_epoch(col_name, time_unit="ns").dt.replace_time_zone("UTC")
    return ep.dt.convert_time_zone("America/New_York").dt.date().alias(alias)


def _pelt_threshold(vals: np.ndarray) -> float:
    if (n := int(vals.size)) < 15:
        return float(np.quantile(vals, 0.90)) if n > 0 else 1e-4
    import ruptures as rpt

    pts = rpt.Pelt(model="rbf", min_size=5).fit(vals.reshape(-1, 1)).predict(pen=1.5)
    bkps = [b for b in pts if b < n]
    return float(np.median(vals[bkps])) if bkps else float(np.quantile(vals, 0.90))


def compute_causal_market_regime(market_bars_df: pl.DataFrame, **o: Any) -> dict[int, int]:
    """Classify causal SPY/QQQ/SOXX/RSP/VIX regime (`+1` bull, `-1` crash/bear, `0` neutral)."""
    from ml4t.engineer.features.regime import market_regime_classifier
    from river.drift import ADWIN

    if market_bars_df.height == 0:
        raise ValueError("Cannot compute market regime on empty market_bars_df")
    tw = int(o.get("trend_window", 30))
    crash_thr = float(o.get("crash_ret_threshold", -0.0035))
    bull_thr = float(o.get("bull_ret_threshold", 0.0020))
    vix_thr = float(o.get("vix_stress_threshold", 25.0))
    c = pl.col
    mdf = market_bars_df.with_columns(c("symbol").cast(pl.Utf8).str.to_uppercase())
    if "t_close_ns" not in mdf.columns:
        mdf = mdf.with_columns((c("t_ns") + BAR_DURATION_NS).alias("t_close_ns"))
    vix_df = mdf.filter(c("symbol") == "VIX").sort("t_close_ns")
    vix_ts = vix_df["t_close_ns"].to_numpy() if vix_df.height else np.array([], dtype=np.int64)
    vix_px = vix_df["c"].to_numpy().astype(float) if vix_df.height else np.array([], dtype=float)
    uniq = set(mdf["symbol"].unique().to_list())
    bms = [s for s in ("SPY", "QQQ", "SOXX") if s in uniq]
    bms = bms or [s for s in sorted(uniq) if s != "VIX"]
    if not bms:
        raise ValueError("No equity benchmark symbols (SPY/QQQ/SOXX) found in market_bars_df")
    w_ret = (c("c") / c("c").shift(tw).clip(lower_bound=1e-6) - 1.0).fill_null(0.0)
    b_ret = (c("c") / c("c").shift(1).clip(lower_bound=1e-6) - 1.0).fill_null(0.0)
    has_hl = {"h", "l"}.issubset(mdf.columns)
    mrc = market_regime_classifier("h", "l", "c", "v").fill_null(0) if has_hl else pl.lit(0)
    exprs = [
        _ny_date_expr("t_close_ns", "ny_day"),
        w_ret.alias("win_ret"),
        b_ret.alias("bar_ret"),
        c("c").rolling_mean(tw, min_samples=1).alias("ma"),
        mrc.alias("mrc"),
    ]
    per_sym: dict[int, list[int]] = {}
    for sym in bms:
        sdf = _with_daily_vwap(mdf.filter(c("symbol") == sym).sort("t_ns").with_columns(exprs))
        ks = ("c", "vw", "ma", "win_ret", "bar_ret")
        cl, vws, mas, wrs, brs = (sdf[k].to_numpy().astype(float) for k in ks)
        mrcs = sdf["mrc"].to_numpy().astype(int)
        t_cl = sdf["t_close_ns"].to_numpy().astype(np.int64)
        wcal = (
            np.abs(wrs[tw:WARMUP_BARS])
            if tw < WARMUP_BARS and (WARMUP_BARS - tw) >= 15
            else np.abs(brs[1:WARMUP_BARS]) * math.sqrt(tw)
        )
        cal_thr = max(1e-4, _pelt_threshold(wcal)) if sdf.height > WARMUP_BARS else 0.0
        ad = ADWIN(delta=0.01)
        dr_dn = np.array([(ad.update(abs(float(b))), ad.drift_detected and b < 0)[1] for b in brs])
        s_hi = ((cl > mas) & (cl > vws) & (wrs >= bull_thr)).astype(int)
        s_reg = np.where((cl < mas) & (cl < vws) & (wrs <= crash_thr), -1, s_hi)
        dn_c = (wrs <= -cal_thr) | ((cl < mas) & (mrcs == 1)) | dr_dn
        eff_bull_thr = min(bull_thr, max(1e-4, 0.5 * cal_thr))
        up_c = (cl > mas) & ((wrs >= eff_bull_thr) | (mrcs == 1))
        p_reg = np.where((cl < vws) & dn_c, -1, ((cl > vws) & up_c).astype(int))
        regs = np.where(np.arange(sdf.height) < WARMUP_BARS, s_reg, p_reg)
        if vix_ts.size:
            vi = np.searchsorted(vix_ts, t_cl, side="right") - 1
            vs = np.where(vi >= 0, vix_px[np.maximum(vi, 0)] >= vix_thr, False)
            regs = np.where(vs & (cl < mas) & (cl < vws), -1, np.where(vs & (regs == 1), 0, regs))
        for ts, reg in zip(t_cl.tolist(), regs.tolist(), strict=True):
            per_sym.setdefault(int(ts), []).append(int(reg))
    return {ts: _combine_sym_regimes(v) for ts, v in sorted(per_sym.items())}


def generate_upstream_reversal_signals(bars_df: pl.DataFrame, **o: Any) -> dict[int, int]:
    """Causal market-aligned short & peak-reversal signals via ml4t/river/ruptures/stumpy."""
    import stumpy
    from ml4t.engineer import StandardScaler, compute_features
    from river.drift import ADWIN

    vol_window, z_thr = int(o.get("vol_window", 15)), float(o.get("z_threshold", 1.5))
    rmap: dict[int, int] = dict(o.get("market_regime_by_ts") or {})
    req_peak = bool(o.get("require_peak_confirmation", True))
    use_5m = bool(o.get("resample_5min_triggers", True))
    df, c = validate_causal_bars(bars_df.sort("t_ns")), pl.col
    if (n := df.height) <= WARMUP_BARS:
        return {}
    t_close = df["t_close_ns"].to_numpy().astype(int)
    opens, highs, lows, closes = (df[k].to_numpy().astype(float) for k in ("o", "h", "l", "c"))
    rets = np.diff(np.log(np.maximum(closes, 1e-6)), prepend=np.log(max(closes[0], 1e-6)))
    ren = (("o", "open"), ("h", "high"), ("l", "low"), ("c", "close"), ("v", "volume"))
    vma = c("v").rolling_mean(vol_window, min_samples=1).clip(lower_bound=1.0)
    ohlcv = df.select(
        pl.from_epoch("t_close_ns", time_unit="ns").alias("timestamp"),
        *(c(k).alias(v) for k, v in ren),
        (c("v") / vma).alias("vol_ratio"),
    )
    fkw: dict[str, Any] = {"timestamp_col": "timestamp", "assume_sorted": True, "calendar": None}
    feat_raw = compute_features(ohlcv, ["roc", "rsi", "natr"], **fkw)
    if not isinstance(feat_raw, pl.DataFrame):
        raise TypeError(f"Expected Polars DataFrame from ml4t-engineer, got {type(feat_raw)!r}")
    f_cols = [c(col).cast(pl.Float64).fill_nan(0.0).fill_null(0.0) for col in FEATURE_COLS]
    feat_df = feat_raw.select(f_cols)
    StandardScaler(columns=FEATURE_COLS).fit(feat_df.slice(0, WARMUP_BARS - 1)).transform(feat_df)
    vol_ratio, natr_arr = feat_df["vol_ratio"].to_numpy(), feat_df["natr"].to_numpy()
    cal_thr = _pelt_threshold(np.abs(rets[:WARMUP_BARS]))
    mp_s = stumpy.stumpi(rets[:WARMUP_BARS], m=max(4, min(8, WARMUP_BARS // 8)), egress=False)
    mp_v = mp_s.left_P_[np.isfinite(mp_s.left_P_)]
    mp_thr, adwin = (float(np.quantile(mp_v, 0.75)) if mp_v.size else 0.0), ADWIN(delta=0.01)
    deque((adwin.update(float(val)) for val in np.abs(rets[:WARMUP_BARS])), maxlen=0)
    df_vw = _with_daily_vwap(df.with_columns(_ny_date_expr("t_ns", "ny_day")))
    vws, b5_rows = df_vw["vw"].to_numpy().astype(float), []
    if use_5m:
        et_t = pl.from_epoch("t_ns", time_unit="ns").dt.replace_time_zone("UTC")
        b5_t = et_t.dt.convert_time_zone("America/New_York").dt.truncate("5m").alias("_b5")
        aggs = (
            c("ny_day").first(),
            c("o").first(),
            c("h").max(),
            c("l").min(),
            c("c").last(),
            c("vw").last(),
        )
        b5_f = df_vw.with_columns(b5_t).group_by("_b5", maintain_order=True).agg(*aggs)
        bd = c("_b5").dt
        b5_f = b5_f.with_columns(
            (bd.hour().cast(pl.Int32) * 60 + bd.minute().cast(pl.Int32)).alias("bm"),
            (bd.epoch("ns") + 300_000_000_000).alias("b5c"),
        ).filter(c("bm").is_between(570, 959))
        b5_rows = list(b5_f.select(["b5c", "ny_day", "bm", "o", "h", "l", "c", "vw"]).iter_rows())
    signals, st, b5_idx, prev_vw = {}, {}, 0, float(closes[0])
    for i in range(n):
        ci, ri, vw_i = closes[i], rets[i], float(vws[i])
        while b5_idx < len(b5_rows) and int(b5_rows[b5_idx][0]) <= int(t_close[i]):
            r5b = b5_rows[b5_idx]
            rth_close_hm = xnys_rth_close_minute_et(r5b[1])
            if int(r5b[2]) < rth_close_hm:
                step_rth_5m_bar(
                    st, r5b[1], int(r5b[2]), *(float(x) for x in r5b[3:]), rth_close_hm=rth_close_hm
                )
            b5_idx += 1
        if i < WARMUP_BARS:
            prev_vw = vw_i
            continue
        mp_s.update(float(ri))
        adwin.update(float(abs(ri)))
        ts_i, reg = int(t_close[i]), rmap.get(int(t_close[i]), 0)
        is_anom = bool(adwin.drift_detected or (abs(ri) >= cal_thr and mp_s.left_P_[-1] > mp_thr))
        vr_ok, natr_ext = vol_ratio[i] >= z_thr, max(1e-4, float(natr_arr[i]) / 100.0)
        if reg == -1 and ci < vw_i and ri < 0.0:
            signals[ts_i] = -1
        elif not req_peak:
            mom = 1 if (vr_ok and ci > vw_i) else (-1 if (vr_ok and ci < vw_i) else 0)
            cand = (-1 if ri > 0.0 else 1) if is_anom else mom
            if cand and cand * reg != -1:
                signals[ts_i] = cand
        else:
            top_5 = any(st.get(k) for k in ("orl_brk", "red", "vw_fail"))
            bot_5 = any(st.get(k) for k in ("orh_brk", "grn", "vw_rec"))
            top_t = top_5 if use_5m else (ci < opens[i] and (ci < lows[i - 1] or ci < vw_i))
            bot_t = bot_5 if use_5m else (ci > opens[i] and (ci > highs[i - 1] or ci > vw_i))
            trig = is_anom or abs(rets[i - 1]) >= cal_thr or vol_ratio[i - 1] >= z_thr
            if closes[i - 1] >= prev_vw * (1.0 + natr_ext) and trig and top_t and reg != 1:
                signals[ts_i] = -1
            elif reg != -1 and closes[i - 1] <= prev_vw * (1.0 - natr_ext) and trig and bot_t:
                signals[ts_i] = 1
        prev_vw = vw_i
    return signals


def fit_causal_gbdt_ranker_with_shap(
    features_df: pl.DataFrame,
    *,
    feature_cols: Sequence[str] = FEATURE_COLS,
    target_col: str = "fwd_return",
    ts_col: str = "t_close_ns",
    train_fraction: float = 0.70,
    purge_rows: int = 0,
    random_state: int = 42,
) -> dict[str, Any]:
    """Fit causal pre-wall LightGBM + CatBoost cross-sectional ranker with TreeExplainer SHAP."""
    fcols = list(feature_cols)
    required = {ts_col, target_col, *fcols}
    if missing := sorted(required - set(features_df.columns)):
        raise ValueError(f"features_df missing required columns: {missing}")
    if not (0.2 <= train_fraction <= 0.9):
        raise ValueError(f"train_fraction must lie in [0.2, 0.9], got {train_fraction}")
    if isinstance(purge_rows, bool) or not isinstance(purge_rows, int) or purge_rows < 0:
        raise ValueError(f"purge_rows must be non-negative int, got {purge_rows!r}")

    ordered = features_df.sort(ts_col)
    n_rows = ordered.height
    if n_rows < 20:
        raise ValueError(f"Need >= 20 pre-wall rows for causal GBDT split, got {n_rows}")

    ts_arr = ordered[ts_col].to_numpy().astype(np.int64)
    assert_pre_wall_ns(int(np.max(ts_arr)))

    split_idx = max(10, min(n_rows - 5, int(n_rows * train_fraction)))
    train_max_ts = int(ts_arr[split_idx - 1])
    oos_start = split_idx + purge_rows
    while oos_start < n_rows and int(ts_arr[oos_start]) <= train_max_ts:
        oos_start += 1
    if oos_start >= n_rows:
        raise ValueError(
            "Insufficient strictly post-train OOS rows after causal purge/timestamp boundary "
            f"(split_idx={split_idx}, purge_rows={purge_rows}, n_rows={n_rows})"
        )
    oos_min_ts = int(ts_arr[oos_start])
    if oos_min_ts <= train_max_ts:
        raise ValueError("Causal timestamp ordering violated across train/OOS split")

    x_all = ordered.select(fcols).to_numpy().astype(float)
    y_all = ordered[target_col].to_numpy().astype(float)
    if not (bool(np.all(np.isfinite(x_all))) and bool(np.all(np.isfinite(y_all)))):
        raise ValueError("features_df contains non-finite feature or target values")

    x_tr, y_tr = x_all[:split_idx], y_all[:split_idx]
    x_oos, y_oos = x_all[oos_start:], y_all[oos_start:]

    import lightgbm as lgb
    import shap
    from catboost import CatBoostRegressor

    lgbm_threads = _env_positive_int("TIER0_LGBM_THREADS", 4)
    cb_threads = _env_positive_int("TIER0_CATBOOST_THREAD_COUNT", 4)

    lgbm_model = lgb.LGBMRegressor(
        n_estimators=24,
        max_depth=3,
        learning_rate=0.05,
        num_leaves=7,
        min_child_samples=5,
        n_jobs=lgbm_threads,
        random_state=random_state,
        verbosity=-1,
    )
    lgbm_model.fit(x_tr, y_tr)
    lgbm_pred = np.asarray(lgbm_model.predict(x_oos), dtype=float)

    cb_model = CatBoostRegressor(
        iterations=24,
        depth=3,
        learning_rate=0.05,
        thread_count=cb_threads,
        random_seed=random_state,
        verbose=False,
        allow_writing_files=False,
        **_catboost_device_kwargs(),
    )
    cb_model.fit(x_tr, y_tr)
    cb_pred = np.asarray(cb_model.predict(x_oos), dtype=float)
    ens_pred = 0.5 * (lgbm_pred + cb_pred)

    explainer = shap.TreeExplainer(lgbm_model)
    shap_vals = np.asarray(explainer.shap_values(x_oos), dtype=float)
    mean_abs = np.mean(np.abs(shap_vals), axis=0)
    shap_map = {col: round(float(val), 6) for col, val in zip(fcols, mean_abs, strict=True)}
    top_feature = max(shap_map, key=lambda k: shap_map[k])

    def _safe_corr(a: np.ndarray, b: np.ndarray) -> float:
        if float(np.std(a)) <= 1e-12 or float(np.std(b)) <= 1e-12:
            return 0.0
        val = float(np.corrcoef(a, b)[0, 1])
        return round(val, 6) if math.isfinite(val) else 0.0

    return {
        "prewall_cutoff_iso": DISCOVERY_WALL_ISO,
        "train_rows": int(split_idx),
        "purged_rows": int(oos_start - split_idx),
        "oos_rows": int(n_rows - oos_start),
        "train_max_ts_ns": train_max_ts,
        "oos_min_ts_ns": oos_min_ts,
        "lgbm_oos_corr": _safe_corr(lgbm_pred, y_oos),
        "catboost_oos_corr": _safe_corr(cb_pred, y_oos),
        "ensemble_oos_corr": _safe_corr(ens_pred, y_oos),
        "ensemble_oos_scores": [round(float(v), 6) for v in ens_pred.tolist()],
        "shap_mean_abs_importance": shap_map,
        "top_feature": top_feature,
    }


def load_causal_fred_vintages(
    *,
    series_ids: Sequence[str] | None = None,
    cutoff_date: date | str = DISCOVERY_WALL_ISO,
    snapshot_path: Path | None = None,
    allow_network: bool = False,
    api_key: str | None = None,
    keep_all_vintages: bool = False,
) -> pl.DataFrame:
    """Load offline-first causal ALFRED/FRED macro vintages strictly <= cutoff_date (PIT)."""
    wall = assert_pre_wall_date(cutoff_date)
    resolved = (
        snapshot_path
        if snapshot_path is not None
        else (DEFAULT_MARKET_DATA_ROOT / "public-tables" / "alfred_macro_vintages.parquet")
    )
    want_ids = [s.strip().upper() for s in series_ids] if series_ids is not None else None

    if resolved.is_file():
        if resolved.suffix.lower() == ".csv":
            raw_df = pl.read_csv(resolved, try_parse_dates=True)
        else:
            raw_df = pl.read_parquet(resolved)
    elif allow_network:
        if not want_ids:
            raise ValueError("series_ids must be provided when fetching live ALFRED vintages")
        resolved_key = api_key or os.environ.get("FRED_API_KEY", "").strip()
        if not resolved_key:
            raise ValueError("FRED_API_KEY required when allow_network=True")
        from fredapi import Fred

        fred_client = Fred(api_key=resolved_key)
        rows: list[dict[str, Any]] = []
        for sid in want_ids:
            if hasattr(fred_client, "get_series_all_releases"):
                ser = fred_client.get_series_all_releases(sid)
            else:
                ser = fred_client.get_series_as_of_date(sid, wall.isoformat())
            for _, rec in ser.dropna().iterrows():
                obs_d = parse_iso_date(rec["date"])
                vin_d = parse_iso_date(rec["realtime_start"])
                if vin_d <= wall and obs_d <= wall:
                    rows.append(
                        {
                            "series_id": sid,
                            "observation_date": obs_d,
                            "vintage_date": vin_d,
                            "value": float(rec["value"]),
                        }
                    )
        raw_df = pl.DataFrame(rows)
    else:
        raise FileNotFoundError(
            f"Offline ALFRED snapshot missing at {resolved} (allow_network=False)"
        )

    required = {"series_id", "observation_date", "vintage_date", "value"}
    if missing := sorted(required - set(raw_df.columns)):
        raise ValueError(f"ALFRED vintage table missing required columns: {missing}")

    c = pl.col
    df = raw_df.with_columns(
        c("series_id").cast(pl.String).str.to_uppercase(),
        c("observation_date").cast(pl.Date),
        c("vintage_date").cast(pl.Date),
        c("value").cast(pl.Float64),
    )
    if want_ids is not None:
        df = df.filter(c("series_id").is_in(want_ids))

    # Strict PIT: keep only releases published on or before wall
    df = df.filter((c("vintage_date") <= wall) & (c("observation_date") <= wall))
    if df.height == 0:
        return df
    ordered = df.sort(["series_id", "observation_date", "vintage_date"]).select(
        ["series_id", "observation_date", "vintage_date", "value"]
    )
    if keep_all_vintages:
        return ordered
    return (
        ordered.group_by(["series_id", "observation_date"], maintain_order=True)
        .last()
        .select(["series_id", "observation_date", "vintage_date", "value"])
    )


def join_causal_fred_asof(
    target_df: pl.DataFrame,
    vintages_df: pl.DataFrame,
    *,
    series_id: str,
    date_col: str = "trade_date",
    output_col: str | None = None,
) -> pl.DataFrame:
    """Attach strictly causal ALFRED values known on or before each decision `date_col`."""
    sid = series_id.strip().upper()
    out_name = output_col or f"fred_{sid.lower()}"
    c = pl.col
    sub = (
        vintages_df.filter(c("series_id").cast(pl.String).str.to_uppercase() == sid)
        .with_columns(
            c("vintage_date").cast(pl.Date),
            c("observation_date").cast(pl.Date),
            c("value").cast(pl.Float64),
        )
        .filter(
            (c("vintage_date") <= DISCOVERY_WALL_DATE)
            & (c("observation_date") <= c("vintage_date"))
        )
        .sort(["vintage_date", "observation_date"])
        .group_by("vintage_date", maintain_order=True)
        .last()
        .select(c("vintage_date"), c("value").alias(out_name))
    )
    left = target_df.with_columns(c(date_col).cast(pl.Date)).sort(date_col)
    if sub.height == 0:
        return left.with_columns(pl.lit(None, dtype=pl.Float64).alias(out_name))
    return left.join_asof(sub, left_on=date_col, right_on="vintage_date", strategy="backward").drop(
        "vintage_date"
    )


EXTREME_MOVER_CATEGORIES: tuple[str, ...] = (
    "PREMARKET_CATALYST_LEADER",
    "SUDDEN_VOLUME_IGNITION",
    "EXTREME_MOVER_CONTINUATION",
    "PARABOLIC_CLIMAX_SHORT_REVERSAL",
    "DARKPOOL_ACCUMULATION_BREAKOUT",
)

CATEGORY_TO_ENGINE_ARCHETYPE: dict[str, str] = {
    "PREMARKET_CATALYST_LEADER": "PREMARKET_EARLY_IGNITION",
    "SUDDEN_VOLUME_IGNITION": "SUDDEN_VOLUME_SURGE",
    "EXTREME_MOVER_CONTINUATION": "EARLY_EP_MOMENTUM_BURST",
    "PARABOLIC_CLIMAX_SHORT_REVERSAL": "PARABOLIC_PEAK_REVERSAL",
    "DARKPOOL_ACCUMULATION_BREAKOUT": "DARKPOOL_ACCUMULATION",
}

CATEGORY_TO_SCANNER_LABEL: dict[str, str] = {
    "PREMARKET_CATALYST_LEADER": "EXTREME_READY",
    "SUDDEN_VOLUME_IGNITION": "SUDDEN_VOLUME_SURGE",
    "EXTREME_MOVER_CONTINUATION": "TECHNICAL_BREAKOUT_LEADER",
    "PARABOLIC_CLIMAX_SHORT_REVERSAL": "CRASH_HEDGE_INVERSE",
    "DARKPOOL_ACCUMULATION_BREAKOUT": "UV_DARKPOOL_OPRA_BUILDUP",
}

EARLY_MOVER_FEATURE_COLS: tuple[str, ...] = (
    "rvol_score",
    "vbr_score",
    "hvr_score",
    "gap_range_score",
    "trf_darkpool_score",
    "momentum_score",
)

DEFAULT_EARLY_MOVER_SIMPLEX_WEIGHTS: dict[str, float] = {
    "rvol_score": 0.24,
    "vbr_score": 0.16,
    "hvr_score": 0.10,
    "gap_range_score": 0.26,
    "trf_darkpool_score": 0.10,
    "momentum_score": 0.14,
}

EARLY_DETECTION_CHECKPOINTS_ET: tuple[tuple[str, int], ...] = (
    ("04:05", 245),
    ("04:30", 270),
    ("06:00", 360),
    ("08:00", 480),
    ("08:55", 535),
    ("09:00", 540),
    ("09:35", 575),
    ("09:45", 585),
    ("10:00", 600),
    ("10:30", 630),
)

EXTREME_MOVER_BASKET_SYMBOLS: tuple[str, ...] = (
    "NVDA",
    "TQQQ",
    "SOXL",
    "SOXS",
    "SQQQ",
    "PLTR",
    "MSTR",
    "INTC",
    "SNDK",
    "AMD",
    "TSLA",
    "SMCI",
    "AVGO",
    "COIN",
    "MU",
    "META",
    "CRWV",
)


def normalize_early_mover_simplex_weights(raw: Mapping[str, float]) -> dict[str, float]:
    """Normalize positive early-mover feature weights onto the unit simplex."""
    clean = {col: max(1e-4, float(raw.get(col, 0.0))) for col in EARLY_MOVER_FEATURE_COLS}
    total = sum(clean.values())
    if not math.isfinite(total) or total <= 0.0:
        return dict(DEFAULT_EARLY_MOVER_SIMPLEX_WEIGHTS)
    return {col: round(val / total, 6) for col, val in clean.items()}


def project_calibrated_weights_to_scanner(
    simplex_weights: Mapping[str, float],
) -> dict[str, float]:
    """Project unit-simplex calibration weights into scanner.py's scoring weight schema."""
    norm = normalize_early_mover_simplex_weights(simplex_weights)
    eq = 1.0 / len(EARLY_MOVER_FEATURE_COLS)

    def _scale(base: float, key: str, *, lo: float = 0.5, hi: float = 25.0) -> float:
        return round(max(lo, min(hi, base * (norm[key] / eq))), 4)

    trf_block_mult = 0.5 * (norm["trf_darkpool_score"] + norm["hvr_score"]) / eq
    lit_iso_mult = 0.5 * (norm["vbr_score"] + norm["momentum_score"]) / eq
    leader_mult = 0.5 * (norm["gap_range_score"] + norm["momentum_score"]) / eq
    return {
        "move_weight": _scale(2.0, "gap_range_score"),
        "rvol_weight": _scale(10.0, "rvol_score"),
        "trf_weight": _scale(8.0, "trf_darkpool_score"),
        "trf_block_weight": round(max(0.5, min(25.0, 6.0 * trf_block_mult)), 4),
        "vol_buildup_weight": _scale(4.0, "vbr_score"),
        "lit_iso_weight": round(max(0.5, min(25.0, 5.0 * lit_iso_mult)), 4),
        "breakout_leader_bonus": round(max(0.5, min(25.0, 8.0 * leader_mult)), 4),
    }


def classify_extreme_mover_category(
    *,
    session: str,
    move_pct: float,
    rvol: float,
    vbr: float,
    hvr: float,
    trf_darkpool_ratio: float | None = None,
    range_expansion: float = 1.0,
    momentum_roc: float = 0.0,
    peak_climax_confirmed: bool = False,
    above_vwap: bool = True,
) -> dict[str, Any]:
    """Causally classify a mover into the 5-tier most-potential taxonomy & engine archetype."""
    sess = str(session).strip().upper()
    abs_mv = abs(float(move_pct))
    trf_val = float(trf_darkpool_ratio) if trf_darkpool_ratio is not None else 0.0
    rules: list[str] = []
    if peak_climax_confirmed:
        category = "PARABOLIC_CLIMAX_SHORT_REVERSAL"
        preferred_side = "SHORT" if move_pct >= 0.0 else "LONG"
        rules.extend(["parabolic_extension", "climax_breakdown_confirmed", "flatten_first_reverse"])
    elif sess == "PRE_MARKET" and (abs_mv >= 3.0 or rvol >= 1.5 or vbr >= 2.0):
        category = "PREMARKET_CATALYST_LEADER"
        preferred_side = "LONG" if (move_pct >= 0.0 and above_vwap) else "SHORT"
        rules.extend(["premarket_0400_0929_et", f"abs_move={abs_mv:.2f}%", f"rvol={rvol:.2f}x"])
    elif vbr >= 2.0 or rvol >= 2.5 or (range_expansion >= 1.8 and rvol >= 1.5):
        category = "SUDDEN_VOLUME_IGNITION"
        preferred_side = "LONG" if (move_pct >= 0.0 and momentum_roc >= -0.25) else "SHORT"
        rules.extend([f"vbr={vbr:.2f}x", f"rvol={rvol:.2f}x", f"range_exp={range_expansion:.2f}x"])
    elif trf_val >= 0.35 and (hvr >= 1.2 or abs_mv >= 2.0):
        category = "DARKPOOL_ACCUMULATION_BREAKOUT"
        preferred_side = "LONG" if (move_pct >= 0.0 and above_vwap) else "SHORT"
        rules.extend([f"trf_ratio={trf_val:.3f}", f"hvr={hvr:.2f}"])
    else:
        category = "EXTREME_MOVER_CONTINUATION"
        preferred_side = "LONG" if (move_pct >= 0.0 and above_vwap) else "SHORT"
        rules.extend([f"abs_move={abs_mv:.2f}%", f"roc={momentum_roc:.2f}%"])
    return {
        "category": category,
        "archetype": CATEGORY_TO_ENGINE_ARCHETYPE[category],
        "scanner_category": CATEGORY_TO_SCANNER_LABEL[category],
        "preferred_side": preferred_side,
        "matched_rules": rules,
    }


def extract_causal_intraday_mover_features(
    bars_df: pl.DataFrame,
    *,
    prior_close_by_sym: Mapping[str, float] | None = None,
    baseline_vol_by_sym: Mapping[str, float] | None = None,
    short_vol_ratio_by_sym: Mapping[str, float] | None = None,
    enforce_prewall: bool = True,
) -> pl.DataFrame:
    """Compute strictly causal 1-min extreme-mover features via Polars + ml4t-engineer.

    When `enforce_prewall=True` (all calibration/CPCV paths), fails closed if any bar
    exceeds `DISCOVERY_WALL_UTC_NS` (<= 2026-10-15). Setting `enforce_prewall=False`
    is strictly reserved for isolated post-wall observational replays and still enforces
    causal `t_close_ns = t_ns + 60s` visibility and finite OHLC ordering.
    """
    from ml4t.engineer import compute_features

    if bars_df.height == 0 or "t_ns" not in bars_df.columns:
        raise ValueError("bars_df must be non-empty and contain t_ns")
    c = pl.col
    base = bars_df.with_columns(c("symbol").cast(pl.String).str.to_uppercase())
    if enforce_prewall:
        base = validate_causal_bars(base, validate=True)
    else:
        base = base.with_columns(
            (c("t_ns").cast(pl.Int64) + pl.lit(BAR_DURATION_NS, dtype=pl.Int64)).alias("t_close_ns")
        )
        fin = pl.all_horizontal(
            c(k).cast(pl.Float64).is_finite() for k in ("o", "h", "l", "c", "v")
        )
        hi_lo = (c("h") < pl.max_horizontal("o", "c")) | (c("l") > pl.min_horizontal("o", "c"))
        if bad := base.filter(~fin | hi_lo | (c("h") < c("l")) | (c("l") <= 0.0)).height:
            raise ValueError(f"Invalid non-finite or OHLC-ordered observational bars ({bad})")
    if base.height == 0:
        raise ValueError("No valid causal bars remaining after validation")

    et_dt = (
        pl.from_epoch("t_ns", time_unit="ns")
        .dt.replace_time_zone("UTC")
        .dt.convert_time_zone("America/New_York")
    )
    df = base.sort(["symbol", "t_ns"]).with_columns(
        et_dt.dt.date().alias("ny_day"),
        (et_dt.dt.hour().cast(pl.Int32) * 60 + et_dt.dt.minute().cast(pl.Int32)).alias("minute_et"),
    )
    df = df.with_columns(
        pl.when(c("minute_et").is_between(240, 569))
        .then(pl.lit("PRE_MARKET"))
        .when(c("minute_et").is_between(570, 959))
        .then(pl.lit("RTH"))
        .when(c("minute_et").is_between(960, 1199))
        .then(pl.lit("AFTER_HOURS"))
        .otherwise(pl.lit("OVERNIGHT"))
        .alias("session_label")
    )

    # Compute ml4t-engineer technicals strictly per symbol in causal order.
    parts: list[pl.DataFrame] = []
    fkw: dict[str, Any] = {"timestamp_col": "timestamp", "assume_sorted": True, "calendar": None}
    for sub in df.partition_by("symbol", maintain_order=True):
        ohlcv = sub.select(
            pl.from_epoch("t_close_ns", time_unit="ns").alias("timestamp"),
            c("o").cast(pl.Float64).alias("open"),
            c("h").cast(pl.Float64).alias("high"),
            c("l").cast(pl.Float64).alias("low"),
            c("c").cast(pl.Float64).alias("close"),
            c("v").cast(pl.Float64).alias("volume"),
        )
        if sub.height >= 16:
            fraw = compute_features(ohlcv, ["roc", "rsi", "natr"], **fkw)
            if not isinstance(fraw, pl.DataFrame):
                raise TypeError(f"Expected Polars DataFrame from ml4t-engineer, got {type(fraw)!r}")
            tech = fraw.select(
                c("roc").cast(pl.Float64).fill_nan(0.0).fill_null(0.0).alias("ml4t_roc"),
                c("rsi").cast(pl.Float64).fill_nan(50.0).fill_null(50.0).alias("ml4t_rsi"),
                c("natr").cast(pl.Float64).fill_nan(0.0).fill_null(0.0).alias("ml4t_natr"),
            )
            parts.append(pl.concat([sub, tech], how="horizontal"))
        else:
            parts.append(
                sub.with_columns(
                    pl.lit(0.0).alias("ml4t_roc"),
                    pl.lit(50.0).alias("ml4t_rsi"),
                    pl.lit(0.0).alias("ml4t_natr"),
                )
            )
    df = pl.concat(parts, how="vertical")

    pclose_map = {str(k).upper(): float(v) for k, v in (prior_close_by_sym or {}).items() if v > 0}
    bvol_map = {str(k).upper(): float(v) for k, v in (baseline_vol_by_sym or {}).items() if v > 0}
    trf_map = {
        str(k).upper(): max(0.0, min(1.0, float(v)))
        for k, v in (short_vol_ratio_by_sym or {}).items()
        if math.isfinite(float(v))
    }

    grp_day = ["symbol", "ny_day"]
    grp_sess = ["symbol", "ny_day", "session_label"]
    v_pos = c("v").cast(pl.Float64).clip(lower_bound=0.0)
    c_f = c("c").cast(pl.Float64)
    h_f = c("h").cast(pl.Float64)
    l_f = c("l").cast(pl.Float64)

    df = df.with_columns(
        c("symbol").replace_strict(pclose_map, default=None, return_dtype=pl.Float64).alias("_pc"),
        c("symbol").replace_strict(bvol_map, default=None, return_dtype=pl.Float64).alias("_bv"),
        c("symbol")
        .replace_strict(trf_map, default=0.0, return_dtype=pl.Float64)
        .alias("trf_darkpool_ratio"),
        (c_f * v_pos).cum_sum().over(grp_day).alias("_pv_cum"),
        v_pos.cum_sum().over(grp_day).alias("cum_vol"),
        c("o").first().over(grp_day).alias("_day_open"),
        h_f.cum_max().over(grp_day).alias("running_high"),
        l_f.cum_min().over(grp_day).alias("running_low"),
        (h_f - l_f).clip(lower_bound=0.0).alias("_bar_rng"),
        pl.int_range(0, pl.len()).over(grp_sess).alias("_s_idx"),
        v_pos.cum_sum().over(grp_sess).alias("_s_v_cum"),
        v_pos.rolling_mean(5, min_samples=1).over(grp_sess).alias("_s_v5"),
        v_pos.rolling_mean(3, min_samples=1).over(grp_sess).alias("_s_v3"),
        v_pos.shift(3).rolling_mean(12, min_samples=1).over(grp_sess).alias("_s_v12_prev"),
        l_f.shift(1).over(grp_day).alias("_prev_low"),
        h_f.shift(1).over(grp_day).alias("_prev_high"),
    )

    prior_sess_v = (
        pl.when(c("_s_idx") > 0)
        .then((c("_s_v_cum") - v_pos) / c("_s_idx").cast(pl.Float64))
        .otherwise(None)
    )
    elapsed_frac = (
        pl.when(c("session_label") == "PRE_MARKET")
        .then(((c("minute_et") - 239).clip(lower_bound=1).cast(pl.Float64) / 330.0) * 0.08)
        .when(c("session_label") == "RTH")
        .then(0.08 + ((c("minute_et") - 569).clip(lower_bound=1).cast(pl.Float64) / 390.0) * 0.92)
        .otherwise(0.05)
        .clip(lower_bound=0.008, upper_bound=1.0)
    )
    prorated_rvol = pl.when(c("_bv").is_not_null() & (c("_bv") > 0.0)).then(
        c("cum_vol") / (c("_bv") * elapsed_frac).clip(lower_bound=1.0)
    )
    same_sess_rvol = pl.when(prior_sess_v.is_not_null() & (prior_sess_v > 0.0)).then(
        c("_s_v5") / prior_sess_v
    )

    df = df.with_columns(
        pl.coalesce([c("_pc"), c("_day_open")]).clip(lower_bound=1e-4).alias("prior_close"),
        pl.when(c("cum_vol") > 0.0).then(c("_pv_cum") / c("cum_vol")).otherwise(c_f).alias("vwap"),
        (c("cum_vol") * c_f).alias("cum_dvol"),
        pl.max_horizontal(same_sess_rvol.fill_null(0.0), prorated_rvol.fill_null(0.0))
        .clip(lower_bound=0.0, upper_bound=100.0)
        .alias("rvol"),
        pl.when(c("_s_v12_prev").is_not_null() & (c("_s_v12_prev") > 0.0))
        .then(c("_s_v3") / c("_s_v12_prev"))
        .otherwise(pl.when(c("_s_idx") == 0).then(1.0).otherwise(0.0))
        .clip(lower_bound=0.0, upper_bound=100.0)
        .alias("vbr"),
        c("_bar_rng").rolling_mean(14, min_samples=1).over(grp_day).alias("_atr14_px"),
        (
            h_f.rolling_max(5, min_samples=1).over(grp_day)
            - l_f.rolling_min(5, min_samples=1).over(grp_day)
        )
        .clip(lower_bound=0.0)
        .alias("_rng5"),
    )

    atr_ref = pl.max_horizontal(
        c_f * (c("ml4t_natr").clip(lower_bound=0.0) / 100.0),
        c("_atr14_px"),
        pl.lit(0.01),
    )
    df = df.with_columns(
        ((c_f / c("prior_close") - 1.0) * 100.0).alias("move_pct"),
        ((c("_day_open") / c("prior_close") - 1.0) * 100.0).alias("gap_pct"),
        (c("rvol") / (c("_bar_rng") / atr_ref).clip(lower_bound=0.25))
        .clip(lower_bound=0.0, upper_bound=100.0)
        .alias("hvr"),
        (c("_rng5") / (atr_ref * 2.5).clip(lower_bound=1e-4))
        .clip(lower_bound=0.0, upper_bound=20.0)
        .alias("range_expansion"),
        ((atr_ref / c_f).clip(lower_bound=0.001, upper_bound=0.25)).alias("natr_frac"),
    )

    dd_from_hi = (c("running_high") - c_f) / c("running_high").clip(lower_bound=1e-4)
    bounce_from_lo = (c_f - c("running_low")) / c("running_low").clip(lower_bound=1e-4)
    pull_thr = pl.max_horizontal(pl.lit(0.0045), c("natr_frac") * 0.25)
    bull_climax = (
        (c("move_pct") >= 5.0)
        & (c_f >= c("vwap") * 1.01)
        & (dd_from_hi >= pull_thr)
        & (c_f < c("o"))
        & (c("_prev_low").is_not_null() & (c_f < c("_prev_low")))
        & (c("rvol") >= 1.5)
    )
    bear_climax = (
        (c("move_pct") <= -5.0)
        & (c_f <= c("vwap") * 0.99)
        & (bounce_from_lo >= pull_thr)
        & (c_f > c("o"))
        & (c("_prev_high").is_not_null() & (c_f > c("_prev_high")))
        & (c("rvol") >= 1.5)
    )
    vwap_aligned = ((c("move_pct") >= 0.0) & (c_f >= c("vwap"))) | (
        (c("move_pct") < 0.0) & (c_f <= c("vwap"))
    )

    df = df.with_columns(
        c("move_pct").abs().alias("abs_move_pct"),
        (bull_climax | bear_climax).alias("peak_climax_confirmed"),
        pl.when(bull_climax)
        .then(pl.lit(-1, dtype=pl.Int8))
        .when(bear_climax)
        .then(pl.lit(1, dtype=pl.Int8))
        .otherwise(pl.lit(0, dtype=pl.Int8))
        .alias("peak_climax_dir"),
        (c("rvol").log1p() / math.log1p(10.0)).clip(0.0, 1.0).alias("rvol_score"),
        (c("vbr").log1p() / math.log1p(8.0)).clip(0.0, 1.0).alias("vbr_score"),
        (c("hvr").log1p() / math.log1p(8.0)).clip(0.0, 1.0).alias("hvr_score"),
        (
            (c("move_pct").abs() / 12.0).clip(0.0, 1.0) * 0.65
            + (c("range_expansion") / 5.0).clip(0.0, 1.0) * 0.35
        )
        .clip(0.0, 1.0)
        .alias("gap_range_score"),
        (c("trf_darkpool_ratio") / 0.65).clip(0.0, 1.0).alias("trf_darkpool_score"),
        (
            (c("ml4t_roc").abs() / 4.0).clip(0.0, 1.0) * 0.50
            + ((c("ml4t_rsi") - 50.0).abs() / 35.0).clip(0.0, 1.0) * 0.30
            + vwap_aligned.cast(pl.Float64) * 0.20
        )
        .clip(0.0, 1.0)
        .alias("momentum_score"),
    ).drop(
        [
            "_pc",
            "_bv",
            "_pv_cum",
            "_day_open",
            "_bar_rng",
            "_s_idx",
            "_s_v_cum",
            "_s_v5",
            "_s_v3",
            "_s_v12_prev",
            "_prev_low",
            "_prev_high",
            "_atr14_px",
            "_rng5",
        ]
    )
    return df


def score_early_mover_features(
    features_df: pl.DataFrame,
    weights: Mapping[str, float] = DEFAULT_EARLY_MOVER_SIMPLEX_WEIGHTS,
) -> pl.DataFrame:
    """Attach strictly causal composite `mover_score` from normalized feature weights."""
    norm = normalize_early_mover_simplex_weights(weights)
    score_expr = sum(
        (pl.col(col).cast(pl.Float64).fill_null(0.0) * float(norm[col]))
        for col in EARLY_MOVER_FEATURE_COLS
    )
    if isinstance(score_expr, int):
        raise ValueError("EARLY_MOVER_FEATURE_COLS cannot be empty")
    return features_df.with_columns(score_expr.alias("mover_score"))


def _fmt_ns_et_utc(ts_ns: int) -> tuple[str, str]:
    dt_utc = datetime.fromtimestamp(ts_ns / 1_000_000_000, tz=UTC)
    dt_et = dt_utc.astimezone(_NY_TZ)
    return dt_et.strftime("%Y-%m-%d %H:%M:%S %Z"), dt_utc.isoformat()


def evaluate_early_mover_detection(
    features_df: pl.DataFrame,
    *,
    weights: Mapping[str, float] = DEFAULT_EARLY_MOVER_SIMPLEX_WEIGHTS,
    score_threshold: float = 0.38,
    top_k: int = 15,
    extreme_move_pct: float = 5.0,
    extreme_rvol: float = 1.5,
    min_dvol: float = 5_000_000.0,
    min_price: float = 10.0,
) -> dict[str, Any]:
    """Measure recall, precision, F1, and exact early-detection latency per (day, symbol)."""
    scored = score_early_mover_features(features_df, weights)
    c = pl.col
    day_sym = (
        scored.sort(["ny_day", "symbol", "t_close_ns"])
        .group_by(["ny_day", "symbol"], maintain_order=True)
        .agg(
            c("abs_move_pct").max().alias("peak_abs_move_pct"),
            c("rvol").max().alias("peak_rvol"),
            c("cum_dvol").max().alias("eod_dvol"),
            c("c").max().alias("max_close"),
            c("h").max().alias("session_high"),
            c("l").min().alias("session_low"),
            c("c").last().alias("eod_close"),
            c("prior_close").first().alias("prior_close"),
            c("move_pct").sort_by("abs_move_pct").last().alias("peak_signed_move_pct"),
            c("t_close_ns").sort_by("abs_move_pct").last().alias("peak_ts_ns"),
            c("minute_et").sort_by("abs_move_pct").last().alias("peak_minute_et"),
            c("c").sort_by("abs_move_pct").last().alias("peak_price"),
            c("mover_score").max().alias("max_score"),
        )
        .with_columns(
            (
                (c("peak_abs_move_pct") >= extreme_move_pct)
                & ((c("peak_rvol") >= extreme_rvol) | (c("eod_dvol") >= min_dvol))
                & (c("max_close") >= min_price)
            ).alias("is_true_extreme_mover")
        )
    )

    first_hits = (
        scored.filter(
            (c("mover_score") >= score_threshold) & (c("c") >= min_price) & (c("minute_et") <= 960)
        )
        .sort(["ny_day", "symbol", "t_close_ns"])
        .group_by(["ny_day", "symbol"], maintain_order=True)
        .first()
        .select(
            "ny_day",
            "symbol",
            c("t_close_ns").alias("detect_ts_ns"),
            c("minute_et").alias("detect_minute_et"),
            c("session_label").alias("detect_session"),
            c("c").alias("detect_price"),
            c("move_pct").alias("detect_move_pct"),
            c("mover_score").alias("detect_score"),
            c("rvol").alias("detect_rvol"),
            c("vbr").alias("detect_vbr"),
            c("hvr").alias("detect_hvr"),
            c("trf_darkpool_ratio").alias("detect_trf_ratio"),
            c("range_expansion").alias("detect_range_exp"),
            c("ml4t_roc").alias("detect_roc"),
            c("natr_frac").alias("detect_natr_frac"),
            (c("c") >= c("vwap")).alias("detect_above_vwap"),
            c("peak_climax_confirmed").alias("detect_peak_climax"),
        )
    )

    reversals = (
        scored.filter(c("peak_climax_confirmed"))
        .sort(["ny_day", "symbol", "t_close_ns"])
        .group_by(["ny_day", "symbol"], maintain_order=True)
        .first()
        .select(
            "ny_day",
            "symbol",
            c("t_close_ns").alias("peak_rev_ts_ns"),
            c("c").alias("peak_rev_price"),
            c("peak_climax_dir").alias("peak_rev_dir"),
        )
    )

    joined = day_sym.join(first_hits, on=["ny_day", "symbol"], how="left").join(
        reversals, on=["ny_day", "symbol"], how="left"
    )

    # Top-K ranking precision/recall per day using max score achieved before 10:30 ET.
    early_rank = (
        scored.filter((c("minute_et") <= 630) & (c("c") >= min_price))
        .group_by(["ny_day", "symbol"])
        .agg(c("mover_score").max().alias("early_max_score"))
        .join(
            day_sym.select("ny_day", "symbol", "is_true_extreme_mover"),
            on=["ny_day", "symbol"],
            how="left",
        )
        .with_columns(c("is_true_extreme_mover").fill_null(False))
    )

    daily_recalls: list[float] = []
    daily_precs: list[float] = []
    daily_f1s: list[float] = []
    daily_scores: list[dict[str, Any]] = []
    for day_sub in early_rank.partition_by("ny_day", maintain_order=True):
        day_iso = str(day_sub["ny_day"][0])
        true_n = int(day_sub.filter(c("is_true_extreme_mover")).height)
        ranked = day_sub.filter(c("early_max_score") >= score_threshold).sort(
            "early_max_score", descending=True
        )
        picked = ranked.head(top_k)
        tp = int(picked.filter(c("is_true_extreme_mover")).height)
        pred_n = int(picked.height)
        rec = (tp / true_n) if true_n > 0 else 1.0
        prec = (tp / pred_n) if pred_n > 0 else 0.0
        f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0.0 else 0.0
        daily_recalls.append(rec)
        daily_precs.append(prec)
        daily_f1s.append(f1)
        daily_scores.append(
            {
                "trade_date": day_iso,
                "true_extreme_count": true_n,
                "predicted_count": pred_n,
                "true_positives": tp,
                "recall_at_k": round(rec, 4),
                "precision_at_k": round(prec, 4),
                "f1_at_k": round(f1, 4),
            }
        )

    checkpoint_metrics: dict[str, dict[str, float]] = {}
    for cp_label, cp_min in EARLY_DETECTION_CHECKPOINTS_ET:
        cp_df = (
            scored.filter((c("minute_et") <= cp_min) & (c("c") >= min_price))
            .group_by(["ny_day", "symbol"])
            .agg(c("mover_score").max().alias("cp_score"))
            .join(
                day_sym.select("ny_day", "symbol", "is_true_extreme_mover"),
                on=["ny_day", "symbol"],
                how="left",
            )
            .with_columns(c("is_true_extreme_mover").fill_null(False))
        )
        recs, precs = [], []
        for sub in cp_df.partition_by("ny_day", maintain_order=True):
            tn = int(sub.filter(c("is_true_extreme_mover")).height)
            pk = (
                sub.filter(c("cp_score") >= score_threshold)
                .sort("cp_score", descending=True)
                .head(top_k)
            )
            tp_c = int(pk.filter(c("is_true_extreme_mover")).height)
            if tn > 0:
                recs.append(tp_c / tn)
            if pk.height > 0:
                precs.append(tp_c / pk.height)
        checkpoint_metrics[cp_label] = {
            "recall_at_k": round(float(np.mean(recs)) if recs else 0.0, 4),
            "precision_at_k": round(float(np.mean(precs)) if precs else 0.0, 4),
        }

    latency_rows: list[dict[str, Any]] = []
    lead_mins_all: list[float] = []
    rem_moves_all: list[float] = []
    for row in joined.filter(
        c("is_true_extreme_mover") | c("detect_ts_ns").is_not_null()
    ).iter_rows(named=True):
        det_ns = row["detect_ts_ns"]
        pk_ns = int(row["peak_ts_ns"])
        pk_et, pk_utc = _fmt_ns_et_utc(pk_ns)
        pk_px = float(row["peak_price"])
        prior_c = float(row["prior_close"])
        det_et = det_utc = None
        lead_min = rem_pct = None
        cat_info: dict[str, Any] = {
            "category": "EXTREME_MOVER_CONTINUATION",
            "archetype": CATEGORY_TO_ENGINE_ARCHETYPE["EXTREME_MOVER_CONTINUATION"],
            "scanner_category": CATEGORY_TO_SCANNER_LABEL["EXTREME_MOVER_CONTINUATION"],
            "preferred_side": "LONG" if float(row["peak_signed_move_pct"]) >= 0.0 else "SHORT",
            "matched_rules": [],
        }
        if det_ns is not None:
            det_et, det_utc = _fmt_ns_et_utc(int(det_ns))
            lead_min = round((pk_ns - int(det_ns)) / 60_000_000_000.0, 2)
            det_px = float(row["detect_price"])
            if float(row["peak_signed_move_pct"]) >= 0.0:
                rem_pct = round(
                    ((float(row["session_high"]) - det_px) / max(det_px, 1e-4)) * 100.0, 3
                )
            else:
                rem_pct = round(
                    ((det_px - float(row["session_low"])) / max(det_px, 1e-4)) * 100.0, 3
                )
            if bool(row["is_true_extreme_mover"]):
                lead_mins_all.append(lead_min)
                rem_moves_all.append(rem_pct)
            cat_info = classify_extreme_mover_category(
                session=str(row["detect_session"]),
                move_pct=float(row["detect_move_pct"]),
                rvol=float(row["detect_rvol"]),
                vbr=float(row["detect_vbr"]),
                hvr=float(row["detect_hvr"]),
                trf_darkpool_ratio=float(row["detect_trf_ratio"]),
                range_expansion=float(row["detect_range_exp"]),
                momentum_roc=float(row["detect_roc"]),
                peak_climax_confirmed=bool(row["detect_peak_climax"]),
                above_vwap=bool(row["detect_above_vwap"]),
            )
        rev_et = rev_utc = None
        if row["peak_rev_ts_ns"] is not None:
            rev_et, rev_utc = _fmt_ns_et_utc(int(row["peak_rev_ts_ns"]))
        latency_rows.append(
            {
                "trade_date": str(row["ny_day"]),
                "symbol": str(row["symbol"]),
                "is_true_extreme_mover": bool(row["is_true_extreme_mover"]),
                "prior_close": round(prior_c, 4),
                "first_detect_et": det_et,
                "first_detect_utc": det_utc,
                "first_detect_session": row["detect_session"],
                "first_detect_price": (
                    round(float(row["detect_price"]), 4) if det_ns is not None else None
                ),
                "first_detect_move_pct": (
                    round(float(row["detect_move_pct"]), 3) if det_ns is not None else None
                ),
                "first_detect_score": (
                    round(float(row["detect_score"]), 4) if det_ns is not None else None
                ),
                "session_high": round(float(row["session_high"]), 4),
                "session_low": round(float(row["session_low"]), 4),
                "session_peak_et": pk_et,
                "session_peak_utc": pk_utc,
                "session_peak_price": round(pk_px, 4),
                "session_peak_move_pct": round(float(row["peak_signed_move_pct"]), 3),
                "lead_minutes_to_peak": lead_min,
                "remaining_move_to_peak_pct": rem_pct,
                "peak_reversal_et": rev_et,
                "peak_reversal_utc": rev_utc,
                "peak_reversal_price": (
                    round(float(row["peak_rev_price"]), 4)
                    if row["peak_rev_price"] is not None
                    else None
                ),
                "category": cat_info["category"],
                "archetype": cat_info["archetype"],
                "scanner_category": cat_info["scanner_category"],
                "preferred_side": cat_info["preferred_side"],
                "rvol_at_detect": (
                    round(float(row["detect_rvol"]), 3) if det_ns is not None else None
                ),
                "vbr_at_detect": (
                    round(float(row["detect_vbr"]), 3) if det_ns is not None else None
                ),
                "hvr_at_detect": (
                    round(float(row["detect_hvr"]), 3) if det_ns is not None else None
                ),
                "trf_ratio": (
                    round(float(row["detect_trf_ratio"]), 4) if det_ns is not None else None
                ),
                "natr_pct_at_detect": (
                    round(float(row["detect_natr_frac"]), 6) if det_ns is not None else 0.015
                ),
                "eod_dvol_usd": round(float(row["eod_dvol"]), 2),
            }
        )

    mean_rec = float(np.mean(daily_recalls)) if daily_recalls else 0.0
    mean_prec = float(np.mean(daily_precs)) if daily_precs else 0.0
    mean_f1 = float(np.mean(daily_f1s)) if daily_f1s else 0.0
    med_lead = float(np.median(lead_mins_all)) if lead_mins_all else 0.0
    med_rem = float(np.median(rem_moves_all)) if rem_moves_all else 0.0
    premarket_hits = sum(
        1
        for r in latency_rows
        if r["is_true_extreme_mover"] and r["first_detect_session"] == "PRE_MARKET"
    )
    true_total = sum(1 for r in latency_rows if r["is_true_extreme_mover"])
    return {
        "n_sessions": len(daily_scores),
        "true_extreme_movers_total": true_total,
        "premarket_early_hits": premarket_hits,
        "recall_at_k": round(mean_rec, 4),
        "precision_at_k": round(mean_prec, 4),
        "f1_at_k": round(mean_f1, 4),
        "median_lead_minutes_to_peak": round(med_lead, 2),
        "median_remaining_move_to_peak_pct": round(med_rem, 3),
        "score_threshold": round(float(score_threshold), 4),
        "top_k": int(top_k),
        "checkpoints_et": checkpoint_metrics,
        "daily_metrics": daily_scores,
        "latency_table": sorted(
            latency_rows,
            key=lambda x: (
                not x["is_true_extreme_mover"],
                -abs(float(x["session_peak_move_pct"] or 0.0)),
            ),
        ),
    }


EARLY_MOVER_WEIGHT_KEYS: tuple[str, ...] = (
    "w_move",
    "w_rvol",
    "w_vol_buildup",
    "w_trf_darkpool",
    "w_hvr",
    "w_tech_breakout",
    "w_premarket_ignition",
)
DEFAULT_EARLY_MOVER_WEIGHTS: dict[str, float] = {
    "w_move": 2.0,
    "w_rvol": 10.0,
    "w_vol_buildup": 4.0,
    "w_trf_darkpool": 8.0,
    "w_hvr": 3.0,
    "w_tech_breakout": 0.15,
    "w_premarket_ignition": 18.0,
}
POTENTIAL_CATEGORIES: tuple[str, ...] = (
    "PREMARKET_EARLY_IGNITION",
    "EP_MOMENTUM_BURST",
    "SUDDEN_VOLUME_SURGE",
    "DARKPOOL_ACCUMULATION",
    "VCP_STAGE2_BREAKOUT",
    "PEAD_DRIFT",
    "PARABOLIC_PEAK_REVERSAL",
    "CRASH_INVERSE_HEDGE",
    "LONG_TERM_CONVICTION_LEADER",
    "CONVICTION_LEVERAGED_ENTRY",
    "EXTREME_MOVER_WATCH",
)
INVERSE_HEDGE_SYMBOLS: frozenset[str] = frozenset({"SOXS", "SQQQ", "SPXS", "SDOW"})
EARLY_MOVER_CHECKPOINTS_ET: tuple[int, ...] = (
    241,
    245,
    255,
    270,
    300,
    330,
    360,
    420,
    480,
    540,
    565,
    575,
    585,
    600,
    615,
    630,
    660,
    720,
    780,
    840,
    900,
    955,
)


def _fmt_minute_et(minute_et: int) -> str:
    h, m = divmod(max(0, int(minute_et)), 60)
    return f"{h:02d}:{m:02d}"


def normalize_early_mover_scoring_weights(raw: Mapping[str, Any] | None) -> dict[str, float]:
    """Validate and clamp early-mover scoring weights with deterministic defaults."""
    out = dict(DEFAULT_EARLY_MOVER_WEIGHTS)
    if not isinstance(raw, Mapping):
        return out
    bounds: dict[str, tuple[float, float]] = {
        "w_move": (0.2, 12.0),
        "w_rvol": (0.5, 30.0),
        "w_vol_buildup": (0.0, 20.0),
        "w_trf_darkpool": (0.0, 30.0),
        "w_hvr": (0.0, 15.0),
        "w_tech_breakout": (0.0, 1.0),
        "w_premarket_ignition": (0.0, 45.0),
    }
    for key in EARLY_MOVER_WEIGHT_KEYS:
        val = raw.get(key)
        if isinstance(val, bool) or val is None:
            continue
        try:
            fval = float(val)
        except (TypeError, ValueError):
            continue
        if math.isfinite(fval):
            lo, hi = bounds[key]
            out[key] = round(max(lo, min(hi, fval)), 6)
    return out


def _causal_ema_last(values: Sequence[float], span: int) -> float:
    if not values:
        return 0.0
    alpha = 2.0 / (max(1, int(span)) + 1.0)
    ema = float(values[0])
    for v in values[1:]:
        ema = alpha * float(v) + (1.0 - alpha) * ema
    return ema


def compute_causal_technical_alignment(
    closes: Sequence[float],
    highs: Sequence[float],
    lows: Sequence[float],
    volumes: Sequence[float],
    *,
    prior_close: float | None = None,
    high_20d_prior: float | None = None,
    rvol: float = 0.0,
    vol_buildup_ratio: float = 0.0,
    trf_block_ratio: float | None = None,
    darkpool_trf_ratio: float | None = None,
    session: str = "RTH",
    move_pct: float | None = None,
) -> dict[str, Any]:
    """Compute strictly causal 0..100 technical alignment & early-ignition signals."""
    n = min(len(closes), len(highs), len(lows), len(volumes))
    if n == 0:
        return {
            "technical_alignment_score": 0.0,
            "vwap": 0.0,
            "ema_fast": 0.0,
            "ema_slow": 0.0,
            "vwap_reclaim": False,
            "ema_aligned": False,
            "breakout_proximity": 0.0,
            "breakout_20d": False,
            "sudden_volume_surge": False,
            "premarket_ignition": False,
            "early_ignition_detected": False,
        }

    cl = [float(closes[i]) for i in range(n)]
    hi = [float(highs[i]) for i in range(n)]
    lo = [float(lows[i]) for i in range(n)]
    vo = [max(0.0, float(volumes[i])) for i in range(n)]

    last_c = cl[-1]
    ref_px = (
        float(prior_close)
        if prior_close is not None and math.isfinite(prior_close) and prior_close > 0.0
        else cl[0]
    )
    eff_move = (
        float(move_pct)
        if move_pct is not None and math.isfinite(move_pct)
        else (((last_c / max(1e-6, ref_px)) - 1.0) * 100.0)
    )
    is_bull = eff_move >= 0.0

    # Causal session VWAP & swing-extreme Anchored VWAP (AVWAP) strictly over bars[0..n-1]
    pv_sum = 0.0
    v_sum = 0.0
    tps: list[float] = []
    anchor_idx = 0
    best_lo = math.inf
    best_hi = -math.inf
    for i in range(n):
        tp = (hi[i] + lo[i] + cl[i]) / 3.0
        tps.append(tp)
        pv_sum += tp * vo[i]
        v_sum += vo[i]
        if is_bull and lo[i] < best_lo:
            best_lo = lo[i]
            anchor_idx = i
        elif (not is_bull) and hi[i] > best_hi:
            best_hi = hi[i]
            anchor_idx = i
    vwap = pv_sum / v_sum if v_sum > 0.0 else last_c
    avwap_pv = sum(tps[j] * vo[j] for j in range(anchor_idx, n))
    avwap_v = sum(vo[j] for j in range(anchor_idx, n))
    avwap = avwap_pv / avwap_v if avwap_v > 0.0 else vwap
    avwap_dist_pct = ((last_c / avwap) - 1.0) * 100.0 if avwap > 0.0 else 0.0
    cum_dvol = v_sum * last_c

    ema_fast = _causal_ema_last(cl, 5)
    ema_slow = _causal_ema_last(cl, 13)
    sess_high = max(hi)
    sess_low = min(lo)

    vwap_aligned = (last_c >= vwap) if is_bull else (last_c <= vwap)
    vwap_reclaim = bool(
        vwap_aligned
        and (
            n == 1
            or (is_bull and (lo[-1] <= vwap * 1.002 or cl[-2] <= vwap))
            or ((not is_bull) and (hi[-1] >= vwap * 0.998 or cl[-2] >= vwap))
        )
    )
    look_lo = min(lo[max(0, n - 5) :])
    look_hi = max(hi[max(0, n - 5) :])
    anchor_ref = max(vwap, avwap) if is_bull else min(vwap, avwap)
    avwap_reclaim_pullback = bool(
        n >= 3
        and (
            (is_bull and last_c >= avwap and last_c >= vwap and look_lo <= anchor_ref * 1.003)
            or (
                (not is_bull)
                and last_c <= avwap
                and last_c <= vwap
                and look_hi >= anchor_ref * 0.997
            )
        )
    )
    ema_aligned = (last_c >= ema_fast >= ema_slow) if is_bull else (last_c <= ema_fast <= ema_slow)

    if is_bull:
        breakout_prox = max(0.0, min(1.0, last_c / max(1e-6, sess_high)))
    else:
        breakout_prox = max(0.0, min(1.0, sess_low / max(1e-6, last_c)))
    breakout_20d = bool(
        high_20d_prior is not None
        and high_20d_prior > 0.0
        and is_bull
        and last_c >= float(high_20d_prior) * 0.995
    )

    last_bar_surge = bool(
        n >= 2
        and (mean_prior := sum(vo[:-1]) / (n - 1)) > 0.0
        and vo[-1] >= 1.8 * mean_prior
        and vo[-1] * last_c >= 5_000_000.0
    )
    sudden_volume_surge = bool(rvol >= 2.2 or vol_buildup_ratio >= 2.0 or last_bar_surge)

    # 5-pillar causal 0..100 technical alignment score
    vwap_pts = (
        25.0
        if vwap_reclaim
        else (
            20.0
            if vwap_aligned
            else (8.0 if abs(last_c - vwap) / max(1e-6, vwap) <= 0.005 else 0.0)
        )
    )
    ema_pts = (
        20.0
        if ema_aligned
        else (12.0 if ((last_c >= ema_fast) if is_bull else (last_c <= ema_fast)) else 0.0)
    )
    brk_pts = max(0.0, min(16.0, (breakout_prox - 0.94) / 0.06 * 16.0)) + (
        4.0 if breakout_20d else 0.0
    )
    vol_pts = min(12.0, math.log1p(max(0.0, rvol)) * 7.5) + min(
        8.0, max(0.0, vol_buildup_ratio - 1.0) * 4.0
    )
    trf_eff = max(
        float(trf_block_ratio) if trf_block_ratio is not None else 0.0,
        (float(darkpool_trf_ratio) * 0.85) if darkpool_trf_ratio is not None else 0.0,
    )
    if trf_eff > 0.0:
        inst_pts = min(15.0, trf_eff * 30.0)
    else:
        inst_pts = min(15.0, math.log1p(max(0.0, cum_dvol) / 5_000_000.0) * 4.5)

    tech_score = round(max(0.0, min(100.0, vwap_pts + ema_pts + brk_pts + vol_pts + inst_pts)), 2)

    sess_norm = str(session).strip().upper()
    premarket_ignition = bool(
        sess_norm == "PRE_MARKET"
        and abs(eff_move) >= 2.5
        and vwap_aligned
        and (
            rvol >= 1.5
            or vol_buildup_ratio >= 1.5
            or sudden_volume_surge
            or cum_dvol >= 25_000_000.0
        )
    )
    early_ignition_detected = bool(
        premarket_ignition or (abs(eff_move) >= 2.0 and sudden_volume_surge and tech_score >= 55.0)
    )
    return {
        "technical_alignment_score": tech_score,
        "vwap": round(vwap, 4),
        "avwap": round(avwap, 4),
        "avwap_dist_pct": round(avwap_dist_pct, 3),
        "avwap_reclaim": avwap_reclaim_pullback or vwap_reclaim,
        "avwap_reclaim_pullback": avwap_reclaim_pullback,
        "ema_fast": round(ema_fast, 4),
        "ema_slow": round(ema_slow, 4),
        "vwap_reclaim": vwap_reclaim,
        "ema_aligned": ema_aligned,
        "breakout_proximity": round(breakout_prox, 4),
        "breakout_20d": breakout_20d,
        "sudden_volume_surge": sudden_volume_surge,
        "premarket_ignition": premarket_ignition,
        "early_ignition_detected": early_ignition_detected,
    }


def classify_potential_category(
    *,
    symbol: str,
    session: str,
    move_pct: float,
    rvol: float,
    vol_buildup_ratio: float,
    hidden_volume_ratio: float,
    darkpool_trf_ratio: float | None,
    trf_block_ratio: float | None,
    macro_regime: int,
    peak_confirmed: bool,
    premarket_ignition: bool,
    sudden_volume_surge: bool,
    technical_alignment_score: float,
    breakout_20d: bool = False,
    coil_ratio: float | None = None,
    post_earnings_gap: bool = False,
    research_conviction_score: float | None = None,
    has_leveraged_proxy: bool = False,
) -> str:
    """Deterministically classify a candidate into one of the Tier-0 potential categories."""
    sym = str(symbol).strip().upper()
    if peak_confirmed:
        return "PARABOLIC_PEAK_REVERSAL"
    if macro_regime == -1 or (sym in INVERSE_HEDGE_SYMBOLS and move_pct >= 1.5):
        return "CRASH_INVERSE_HEDGE"
    if research_conviction_score is not None and float(research_conviction_score) >= 70.0:
        if has_leveraged_proxy:
            return "CONVICTION_LEVERAGED_ENTRY"
        return "LONG_TERM_CONVICTION_LEADER"
    if premarket_ignition or (
        str(session).strip().upper() == "PRE_MARKET"
        and abs(move_pct) >= 3.0
        and (rvol >= 1.5 or vol_buildup_ratio >= 1.5)
    ):
        return "PREMARKET_EARLY_IGNITION"
    if post_earnings_gap:
        return "PEAD_DRIFT"
    if abs(move_pct) >= 3.5 and rvol >= 2.5 and technical_alignment_score >= 55.0:
        return "EP_MOMENTUM_BURST"
    if sudden_volume_surge or rvol >= 2.2 or vol_buildup_ratio >= 2.0:
        return "SUDDEN_VOLUME_SURGE"
    if breakout_20d or (
        coil_ratio is not None
        and coil_ratio <= 0.75
        and technical_alignment_score >= 60.0
        and move_pct >= 1.5
    ):
        return "VCP_STAGE2_BREAKOUT"
    if (
        (darkpool_trf_ratio is not None and darkpool_trf_ratio >= 0.35)
        or (trf_block_ratio is not None and trf_block_ratio >= 0.25)
        or hidden_volume_ratio >= 1.5
    ):
        return "DARKPOOL_ACCUMULATION"
    return "EXTREME_MOVER_WATCH"


def score_early_mover_candidate(
    *,
    move_pct: float,
    rvol: float,
    vol_buildup_ratio: float,
    darkpool_trf_ratio: float | None,
    trf_block_ratio: float | None,
    hidden_volume_ratio: float,
    technical_alignment_score: float,
    premarket_ignition: bool,
    is_extreme_eligible: bool = False,
    is_pinned: bool = False,
    weights: Mapping[str, float] | None = None,
) -> float:
    """Canonical causal early-mover ranking score parameterized by the 7 Optuna weights."""
    w = normalize_early_mover_scoring_weights(weights)
    trf_term = float(darkpool_trf_ratio or 0.0) + 0.75 * float(trf_block_ratio or 0.0)
    score = (
        w["w_move"] * abs(float(move_pct))
        + w["w_rvol"] * math.log1p(max(0.0, float(rvol)))
        + w["w_vol_buildup"] * min(4.0, max(0.0, float(vol_buildup_ratio) - 1.0))
        + w["w_trf_darkpool"] * trf_term
        + w["w_hvr"] * min(5.0, max(0.0, float(hidden_volume_ratio)))
        + w["w_tech_breakout"] * max(0.0, min(100.0, float(technical_alignment_score)))
        + (w["w_premarket_ignition"] if premarket_ignition else 0.0)
        + (25.0 if is_extreme_eligible else 0.0)
        + (15.0 if is_pinned else 0.0)
    )
    return round(float(score), 4)


def list_prewall_bar_days(
    root: Path = DEFAULT_MARKET_DATA_ROOT, *, max_days: int | None = None
) -> list[date]:
    """List sorted pre-wall 1-min bar dates strictly <= DISCOVERY_WALL_DATE."""
    bars_root = root / "alpaca-sip" / "raw" / "bars-1min"
    if not bars_root.is_dir():
        return []
    valid: list[date] = []
    for child in sorted(bars_root.iterdir()):
        if not child.is_dir():
            continue
        try:
            d = assert_pre_wall_date(child.name)
            valid.append(d)
        except ValueError:
            continue
    if max_days is not None and max_days > 0:
        return valid[-int(max_days) :]
    return valid


def _load_causal_t1_short_vol(
    root: Path, target_days_iso: Sequence[str]
) -> dict[str, pl.DataFrame]:
    """Load strictly T-1 FINRA short-volume ratios (day < trade_date) per target day."""
    sv_path = root / "public-tables" / "short_volume.parquet"
    if not sv_path.is_file() or not target_days_iso:
        return {}
    min_d = min(target_days_iso)
    max_d = max(target_days_iso)
    # Keep a 14-day lookback window prior to min_d while strictly excluding >= max_d
    min_lookback = date.fromisoformat(min_d).toordinal() - 14
    lb_iso = date.fromordinal(max(1, min_lookback)).isoformat()
    raw = (
        pl.scan_parquet(sv_path)
        .filter((pl.col("day") >= lb_iso) & (pl.col("day") < max_d) & (pl.col("total_volume") > 0))
        .select(
            pl.col("day").cast(pl.String),
            pl.col("symbol").cast(pl.String).str.to_uppercase(),
            (pl.col("short_volume") / pl.col("total_volume")).clip(0.0, 1.0).alias("t1_trf_proxy"),
        )
        .collect()
    )
    out: dict[str, pl.DataFrame] = {}
    for d_iso in target_days_iso:
        prior = (
            raw.filter(pl.col("day") < d_iso)
            .sort(["symbol", "day"])
            .group_by("symbol", maintain_order=False)
            .last()
            .select(["symbol", "t1_trf_proxy"])
        )
        out[d_iso] = prior
    return out


# Pre-wall (<= 2026-10-15) monotone U-shape ToD cumulative-volume curve (ADR-0028,
# sim_tod_rvol_prewall_study.json). Mirrors `tier0_sota.live.scanner` (bb0eb23) exactly;
# parity is pinned by tests/test_extreme_mover_calibration.py.
TOD_RVOL_RTH_CDF_ONE_MINUS_B: float = 0.823262
TOD_RVOL_RTH_CDF_B: float = 0.176738
TOD_RVOL_RTH_CDF_P: float = 0.596474
TOD_RVOL_RTH_SHARE_OF_FULLDAY: float = 0.83018
TOD_RVOL_PM_SHARE_OF_FULLDAY: float = 0.01871
TOD_RVOL_EARLY_CLOSE_SCALE: float = 0.4026
RTH_OPEN_AUCTION_CLOSE_M: int = 571  # 09:30 ET 1m bar closes at 09:31 ET


@lru_cache(maxsize=2048)
def xnys_rth_close_minute_et(day: date) -> int:
    """XNYS RTH close in ET minutes (960 regular, 780 on 13:00 ET early closes)."""
    from exchange_calendars.errors import DateOutOfBounds

    xnys = get_xnys_calendar()
    try:
        if not (xnys.first_session.date() <= day <= xnys.last_session.date()):
            return 960
        iso = day.isoformat()
        if not xnys.is_session(iso):
            return 960
        close_et = xnys.session_close(iso).to_pydatetime().astimezone(_NY_TZ)
        return close_et.hour * 60 + close_et.minute
    except (DateOutOfBounds, ValueError, TypeError, KeyError):
        return 960


def tod_expected_volume_fraction_expr(
    close_m: pl.Expr, sess: pl.Expr, *, rth_close_m: int
) -> pl.Expr:
    """Polars expected cumulative full-day volume fraction at bar close (scanner parity)."""
    sess_mins = float(max(60, int(rth_close_m) - 570))
    ec_scale = TOD_RVOL_EARLY_CLOSE_SCALE if int(rth_close_m) < 960 else 1.0
    mins = close_m.cast(pl.Float64)
    u = ((mins - 570.0) / sess_mins).clip(1.0 / sess_mins, 1.0)
    cdf = (
        TOD_RVOL_RTH_CDF_ONE_MINUS_B * u.pow(TOD_RVOL_RTH_CDF_P) + TOD_RVOL_RTH_CDF_B * u.pow(6)
    ).clip(1e-6, 1.0)
    rth_frac = (
        ec_scale * (TOD_RVOL_PM_SHARE_OF_FULLDAY + TOD_RVOL_RTH_SHARE_OF_FULLDAY * cdf)
    ).clip(1e-4, 1.0)
    pm_frac = pl.max_horizontal(
        pl.lit(0.002),
        TOD_RVOL_PM_SHARE_OF_FULLDAY * ((mins - 240.0) / 330.0).clip(0.10, 1.0),
    )
    if int(rth_close_m) < 960:
        ah_progress = ((mins - float(rth_close_m)) / 240.0).clip(0.0, 1.0)
        ah_frac = pl.min_horizontal(pl.lit(1.0), TOD_RVOL_EARLY_CLOSE_SCALE + 0.06 * ah_progress)
    else:
        ah_frac = pl.lit(1.0)
    return (
        pl.when(sess == "RTH")
        .then(rth_frac)
        .when(sess == "PRE_MARKET")
        .then(pm_frac)
        .when(sess == "AFTER_HOURS")
        .then(ah_frac)
        .otherwise(pl.lit(0.25))
    )


def compute_causal_session_rvol_frame(
    bars: pl.DataFrame,
    *,
    rth_close_m: int = 960,
    early_fallback_rvol: float = 1.5,
) -> pl.DataFrame:
    """Add live-scanner-parity RVOL columns to causal 1m bars (one trading day).

    Requires `symbol`, `t_ns`, `v`, `close_m` (ET minute at bar close) and `sess`; uses the
    optional causal T-1 `mean_20d_vol` baseline for ToD pace RVOL. Adds:

    - `rvol_same_session`: `scanner._compute_same_session_rvol` incl. the 09:30 ET
      opening-auction exclusion from the RTH prior baseline.
    - `tod_rvol`: cumulative day volume / baseline / pre-wall U-shape expected fraction.
    - `rvol_blend`: scanner rule — ToD pace RVOL dominates during the first 60 RTH minutes,
      otherwise `max(rvol_same_session, tod_rvol)`.
    """
    c = pl.col
    has_base = "mean_20d_vol" in bars.columns
    grp = ["symbol", "sess"]
    is_open = (c("close_m") == RTH_OPEN_AUCTION_CLOSE_M).cast(pl.Float64)
    out = bars.sort(["symbol", "t_ns"]).with_columns(
        pl.int_range(0, pl.len()).over(grp).cast(pl.Float64).alias("_rv_idx"),
        c("v").cum_sum().over(grp).alias("_rv_cum"),
        c("v").rolling_sum(5, min_samples=1).over(grp).alias("_rv_rec5"),
        (c("v") * is_open).cum_sum().shift(5).over(grp).fill_null(0.0).alias("_rv_open_v"),
        is_open.cum_sum().shift(5).over(grp).fill_null(0.0).alias("_rv_open_n"),
        c("v").cum_sum().over("symbol").alias("_rv_day_cum"),
        (c("mean_20d_vol").cast(pl.Float64) if has_base else pl.lit(None, dtype=pl.Float64)).alias(
            "_rv_base"
        ),
    )
    prior_n = c("_rv_idx") - 4.0
    prior_v = c("_rv_cum") - c("_rv_rec5")
    excl = (
        (c("sess") == "RTH")
        & (prior_n >= 3.0)
        & (c("_rv_open_n") >= 1.0)
        & ((prior_n - c("_rv_open_n")) >= 2.0)
    )
    prior_v_x = pl.when(excl).then(prior_v - c("_rv_open_v")).otherwise(prior_v)
    prior_n_x = pl.when(excl).then(prior_n - c("_rv_open_n")).otherwise(prior_n)
    early_prior = c("_rv_cum") - c("v")
    expected = tod_expected_volume_fraction_expr(c("close_m"), c("sess"), rth_close_m=rth_close_m)
    out = out.with_columns(
        pl.when(c("_rv_idx") >= 5.0)
        .then(
            pl.when(prior_v_x > 0.0)
            .then((c("_rv_rec5") / 5.0) / (prior_v_x / prior_n_x))
            .otherwise(0.0)
        )
        .when(c("_rv_idx") >= 1.0)
        .then(pl.when(early_prior > 0.0).then(c("v") / (early_prior / c("_rv_idx"))).otherwise(0.0))
        .otherwise(pl.when(c("v") > 0.0).then(float(early_fallback_rvol)).otherwise(0.0))
        .alias("rvol_same_session"),
        pl.when(
            (c("_rv_day_cum") > 0.0)
            & c("_rv_base").is_not_null()
            & (c("_rv_base") > 0.0)
            & (c("sess") != "CLOSED")
        )
        .then((c("_rv_day_cum") / c("_rv_base")) / expected)
        .otherwise(0.0)
        .alias("tod_rvol"),
    )
    elapsed_rth = c("close_m").cast(pl.Float64) - 570.0
    return out.with_columns(
        pl.when(
            (c("sess") == "RTH")
            & (c("tod_rvol") > 0.0)
            & (elapsed_rth >= 0.0)
            & (elapsed_rth < 60.0)
        )
        .then(c("tod_rvol"))
        .otherwise(pl.max_horizontal(c("rvol_same_session"), c("tod_rvol")))
        .alias("rvol_blend")
    ).drop(
        ["_rv_idx", "_rv_cum", "_rv_rec5", "_rv_open_v", "_rv_open_n", "_rv_day_cum", "_rv_base"]
    )


def build_prewall_early_mover_session_panel(
    days: Sequence[date | str],
    *,
    root: Path = DEFAULT_MARKET_DATA_ROOT,
    min_price: float = 10.0,
    min_daily_dollar_vol: float = 100_000_000.0,
    min_daily_move_pct: float = 6.0,
    min_daily_rvol: float = 1.5,
    max_targets_per_day: int = 15,
    checkpoints_et: Sequence[int] = EARLY_MOVER_CHECKPOINTS_ET,
) -> dict[str, Any]:
    """Build strictly causal pre-wall (<= 2026-10-15) checkpoint panel for early-mover tuning."""
    checked_days = [assert_pre_wall_date(d) for d in days]
    day_isos = sorted({d.isoformat() for d in checked_days})
    if not day_isos:
        raise ValueError("No valid pre-wall days supplied")
    cps = tuple(sorted({int(cp) for cp in checkpoints_et if 240 < int(cp) <= 960}))

    df10_path = root / "derived" / "df10_daily_20d_baselines.parquet"
    has_df10 = df10_path.is_file()
    df10_all = (
        pl.scan_parquet(df10_path)
        .filter(pl.col("trade_date").is_in(day_isos))
        .select(
            pl.col("symbol").cast(pl.String).str.to_uppercase(),
            pl.col("trade_date").cast(pl.String),
            pl.col("prev_raw_close").cast(pl.Float64),
            pl.col("mean_20d_vol").cast(pl.Float64),
            pl.col("mean_20d_dvol").cast(pl.Float64),
            pl.col("high_20d_prior").cast(pl.Float64),
            pl.col("coil_5d_20d_range_ratio").cast(pl.Float64),
        )
        .collect()
        if has_df10
        else pl.DataFrame()
    )
    t1_short_map = _load_causal_t1_short_vol(root, day_isos)

    targets_by_day: dict[str, dict[str, dict[str, Any]]] = {}
    snapshots_by_day: dict[str, dict[int, list[dict[str, Any]]]] = {}
    post_ext_by_day_cp: dict[tuple[str, int, str], tuple[float, float]] = {}
    c = pl.col

    for d_iso in day_isos:
        day_dir = root / "alpaca-sip" / "raw" / "bars-1min" / d_iso
        if not day_dir.is_dir():
            continue
        raw_bars = (
            pl.scan_parquet(str(day_dir / "*.parquet"))
            .select(
                c("symbol").cast(pl.String).str.to_uppercase(),
                c("t_ns").cast(pl.Int64),
                c("o").cast(pl.Float64),
                c("h").cast(pl.Float64),
                c("l").cast(pl.Float64),
                c("c").cast(pl.Float64),
                c("v").cast(pl.Float64).clip(lower_bound=0.0),
            )
            .with_columns((c("t_ns") + pl.lit(BAR_DURATION_NS, dtype=pl.Int64)).alias("t_close_ns"))
            .filter(c("t_close_ns") <= DISCOVERY_WALL_UTC_NS)
            .collect()
        )
        if raw_bars.height == 0:
            continue
        if isinstance(mx_ts := raw_bars.select(c("t_close_ns").max()).item(), int):
            assert_pre_wall_ns(mx_ts)

        et_close = (
            pl.from_epoch("t_close_ns", time_unit="ns")
            .dt.replace_time_zone("UTC")
            .dt.convert_time_zone("America/New_York")
        )
        bars = raw_bars.with_columns(
            (et_close.dt.hour().cast(pl.Int32) * 60 + et_close.dt.minute().cast(pl.Int32)).alias(
                "close_m"
            )
        ).filter((c("close_m") >= 241) & (c("close_m") <= 960))
        if bars.height == 0:
            continue

        # Join strictly causal T-1 baselines
        if df10_all.height > 0:
            d10 = df10_all.filter(c("trade_date") == d_iso).drop("trade_date")
            bars = bars.join(d10, on="symbol", how="left")
        else:
            bars = bars.with_columns(
                pl.lit(None, dtype=pl.Float64).alias("prev_raw_close"),
                pl.lit(None, dtype=pl.Float64).alias("mean_20d_vol"),
                pl.lit(None, dtype=pl.Float64).alias("mean_20d_dvol"),
                pl.lit(None, dtype=pl.Float64).alias("high_20d_prior"),
                pl.lit(None, dtype=pl.Float64).alias("coil_5d_20d_range_ratio"),
            )

        t1_sv = t1_short_map.get(d_iso)
        if t1_sv is not None and t1_sv.height > 0:
            bars = bars.join(t1_sv, on="symbol", how="left")
        else:
            bars = bars.with_columns(pl.lit(0.0, dtype=pl.Float64).alias("t1_trf_proxy"))

        rth_close_m = xnys_rth_close_minute_et(date.fromisoformat(d_iso))
        bars = bars.sort(["symbol", "t_ns"]).with_columns(
            c("prev_raw_close").fill_null(c("o").first().over("symbol")).alias("ref_close"),
            c("t1_trf_proxy").fill_null(0.0).alias("t1_trf_proxy"),
            pl.when(c("close_m") <= 570)
            .then(pl.lit("PRE_MARKET"))
            .when(c("close_m") <= rth_close_m)
            .then(pl.lit("RTH"))
            .otherwise(pl.lit("AFTER_HOURS"))
            .alias("sess"),
        )

        # Restrict universe to liquid equities (using strictly causal ref_close >= min_price)
        bars = bars.filter(c("ref_close") >= float(min_price))
        if bars.height == 0:
            continue

        # Ground-truth daily extreme movers (EVALUATION LABELS ONLY — never fed into features)
        day_summary = (
            bars.group_by("symbol")
            .agg(
                c("ref_close").first().alias("prior_close"),
                c("mean_20d_vol").first().alias("mean_20d_vol"),
                c("o").first().alias("session_open_px"),
                c("h").max().alias("session_high_px"),
                c("l").min().alias("session_low_px"),
                c("c").last().alias("session_close_px"),
                c("v").sum().alias("tot_vol"),
                (c("c") * c("v")).sum().alias("tot_dvol"),
                c("close_m").min().alias("first_bar_m"),
            )
            .with_columns(
                ((c("session_high_px") / c("prior_close") - 1.0) * 100.0).alias("up_max_pct"),
                ((c("session_low_px") / c("prior_close") - 1.0) * 100.0).alias("dn_max_pct"),
                ((c("session_close_px") / c("prior_close") - 1.0) * 100.0).alias("close_move_pct"),
                pl.when(c("mean_20d_vol").is_not_null() & (c("mean_20d_vol") > 0.0))
                .then(c("tot_vol") / c("mean_20d_vol"))
                .otherwise(2.0)
                .alias("daily_rvol"),
            )
            .with_columns(
                pl.max_horizontal(c("up_max_pct").abs(), c("dn_max_pct").abs()).alias(
                    "max_abs_move_pct"
                ),
                pl.when(c("up_max_pct").abs() >= c("dn_max_pct").abs())
                .then(pl.lit("LONG"))
                .otherwise(pl.lit("SHORT"))
                .alias("target_side"),
            )
            .filter(
                (c("tot_dvol") >= float(min_daily_dollar_vol))
                & (c("max_abs_move_pct") >= float(min_daily_move_pct))
                & (c("daily_rvol") >= float(min_daily_rvol))
            )
            .with_columns(
                (c("max_abs_move_pct") * (c("tot_dvol") / 1e7).log1p()).alias("target_priority")
            )
            .sort("target_priority", descending=True)
            .head(int(max_targets_per_day))
        )
        day_targets: dict[str, dict[str, Any]] = {}
        for row in day_summary.iter_rows(named=True):
            day_targets[str(row["symbol"])] = {
                "symbol": str(row["symbol"]),
                "date": d_iso,
                "side": str(row["target_side"]),
                "prior_close": round(float(row["prior_close"]), 4),
                "session_open_px": round(float(row["session_open_px"]), 4),
                "session_high_px": round(float(row["session_high_px"]), 4),
                "session_low_px": round(float(row["session_low_px"]), 4),
                "session_close_px": round(float(row["session_close_px"]), 4),
                "daily_move_pct": round(float(row["close_move_pct"]), 2),
                "max_abs_move_pct": round(float(row["max_abs_move_pct"]), 2),
                "daily_rvol": round(float(row["daily_rvol"]), 2),
                "tot_dvol": round(float(row["tot_dvol"]), 2),
                "first_bar_m": int(row["first_bar_m"]),
            }
        if not day_targets:
            continue
        targets_by_day[d_iso] = day_targets

        # Precompute post-checkpoint high/low STRICTLY for evaluation MFE on target symbols
        tgt_syms = list(day_targets.keys())
        tgt_bars = bars.filter(c("symbol").is_in(tgt_syms)).select(["symbol", "close_m", "h", "l"])
        for cp in cps:
            post_df = (
                tgt_bars.filter(c("close_m") > cp)
                .group_by("symbol")
                .agg(c("h").max().alias("post_h"), c("l").min().alias("post_l"))
            )
            for prow in post_df.iter_rows(named=True):
                post_ext_by_day_cp[(d_iso, cp, str(prow["symbol"]))] = (
                    float(prow["post_h"]),
                    float(prow["post_l"]),
                )

        # Strictly causal running features over bars (ONLY backward-looking over symbol/sess)
        tp = (c("h") + c("l") + c("c")) / 3.0
        bars_feat = (
            compute_causal_session_rvol_frame(bars, rth_close_m=rth_close_m)
            .with_columns(
                c("v").cum_sum().over("symbol").alias("cum_vol"),
                (c("c") * c("v")).cum_sum().over("symbol").alias("cum_dvol"),
                (tp * c("v")).cum_sum().over("symbol").alias("cum_pv"),
                c("h").cum_max().over("symbol").alias("run_high"),
                c("l").cum_min().over("symbol").alias("run_low"),
                c("c").ewm_mean(span=5, adjust=False).over("symbol").alias("ema5"),
                c("c").ewm_mean(span=13, adjust=False).over("symbol").alias("ema13"),
                (c("h") - c("l")).clip(lower_bound=0.0).alias("bar_range"),
                (c("h") - c("l"))
                .clip(lower_bound=0.0)
                .rolling_mean(14, min_samples=1)
                .over("symbol")
                .alias("atr14"),
                pl.int_range(0, pl.len()).over(["symbol", "sess"]).alias("sess_idx"),
                c("v").cum_sum().over(["symbol", "sess"]).alias("sess_cum_vol"),
                c("v").rolling_mean(3, min_samples=1).over(["symbol", "sess"]).alias("v_rec3"),
                c("v")
                .shift(3)
                .rolling_mean(12, min_samples=1)
                .over(["symbol", "sess"])
                .alias("v_prior12"),
                c("v").shift(1).over(["symbol", "sess"]).alias("v_prev1"),
                c("c").shift(1).over("symbol").alias("c_prev1"),
                c("l").shift(1).over("symbol").alias("l_prev1"),
                c("h").shift(1).over("symbol").alias("h_prev1"),
            )
            .with_columns(
                pl.when(c("cum_vol") > 0.0)
                .then(c("cum_pv") / c("cum_vol"))
                .otherwise(c("c"))
                .alias("vwap"),
                ((c("c") / c("ref_close") - 1.0) * 100.0).alias("move_pct"),
                # Live-scanner parity RVOL (bb0eb23): 09:30 auction-excluded same-session RVOL
                # blended with pre-wall U-shape ToD pace RVOL (compute_causal_session_rvol_frame).
                c("rvol_blend").clip(0.0, 25.0).alias("rvol"),
                # Causal same-session volume buildup ratio matching scanner._compute_volume_buildup
                pl.when(c("v_prior12").is_not_null() & (c("v_prior12") > 0.0))
                .then(c("v_rec3") / c("v_prior12"))
                .when((c("sess_idx") >= 1) & ((c("sess_cum_vol") - c("v")) > 0.0))
                .then(c("v") / ((c("sess_cum_vol") - c("v")) / c("sess_idx").cast(pl.Float64)))
                .otherwise(0.0)
                .clip(0.0, 25.0)
                .alias("vol_buildup_ratio"),
            )
            .with_columns(
                (
                    c("rvol")
                    / pl.max_horizontal(
                        pl.lit(0.25), c("bar_range") / pl.max_horizontal(c("atr14"), pl.lit(1e-6))
                    )
                )
                .clip(0.0, 15.0)
                .alias("hidden_volume_ratio"),
                pl.when(c("move_pct") >= 0.0)
                .then(c("c") >= c("vwap"))
                .otherwise(c("c") <= c("vwap"))
                .alias("vwap_ok"),
                pl.when(c("move_pct") >= 0.0)
                .then((c("c") >= c("ema5")) & (c("ema5") >= c("ema13")))
                .otherwise((c("c") <= c("ema5")) & (c("ema5") <= c("ema13")))
                .alias("ema_ok"),
                pl.when(c("move_pct") >= 0.0)
                .then((c("c") / pl.max_horizontal(c("run_high"), pl.lit(1e-6))).clip(0.0, 1.0))
                .otherwise((c("run_low") / pl.max_horizontal(c("c"), pl.lit(1e-6))).clip(0.0, 1.0))
                .alias("brk_prox"),
                (
                    c("high_20d_prior").is_not_null()
                    & (c("high_20d_prior") > 0.0)
                    & (c("move_pct") >= 0.0)
                    & (c("c") >= c("high_20d_prior") * 0.995)
                ).alias("breakout_20d"),
                (
                    (c("rvol") >= 2.2)
                    | (c("vol_buildup_ratio") >= 2.0)
                    | (
                        c("v_prev1").is_not_null()
                        & (c("v_prev1") > 0.0)
                        & (c("v") >= c("v_prev1") * 2.0)
                        & ((c("v") * c("c")) >= 5_000_000.0)
                    )
                ).alias("sudden_volume_surge"),
                # Causal peak exhaustion check
                (
                    (c("rvol") >= 2.0)
                    & c("h_prev1").is_not_null()
                    & c("l_prev1").is_not_null()
                    & (
                        ((c("h_prev1") - c("vwap")) / pl.max_horizontal(c("vwap"), pl.lit(1e-6)))
                        >= 2.0 * (c("atr14") / pl.max_horizontal(c("c"), pl.lit(1e-6)))
                    )
                    & (c("c") < c("o"))
                    & (c("c") < c("l_prev1"))
                ).alias("peak_confirmed"),
            )
            .with_columns(
                (
                    pl.when(c("vwap_ok")).then(25.0).otherwise(0.0)
                    + pl.when(c("ema_ok")).then(20.0).otherwise(6.0)
                    + (((c("brk_prox") - 0.94) / 0.06).clip(0.0, 1.0) * 16.0)
                    + pl.when(c("breakout_20d")).then(4.0).otherwise(0.0)
                    + (c("rvol").log1p() * 7.5).clip(0.0, 12.0)
                    + ((c("vol_buildup_ratio") - 1.0).clip(0.0, 2.0) * 4.0)
                    + (c("t1_trf_proxy") * 25.0).clip(0.0, 15.0)
                )
                .clip(0.0, 100.0)
                .alias("technical_alignment_score"),
                (
                    (c("sess") == "PRE_MARKET")
                    & (c("move_pct").abs() >= 2.5)
                    & c("vwap_ok")
                    & (
                        (c("rvol") >= 1.5)
                        | (c("vol_buildup_ratio") >= 1.5)
                        | (c("cum_dvol") >= 25_000_000.0)
                    )
                ).alias("premarket_ignition"),
                (
                    (c("move_pct").abs() >= 3.5)
                    & (c("rvol") >= 1.5)
                    & (c("cum_dvol") >= 5_000_000.0)
                ).alias("is_ext"),
            )
            .select(
                [
                    "symbol",
                    "close_m",
                    "sess",
                    "c",
                    "move_pct",
                    "rvol",
                    "vol_buildup_ratio",
                    "t1_trf_proxy",
                    "hidden_volume_ratio",
                    "technical_alignment_score",
                    "premarket_ignition",
                    "sudden_volume_surge",
                    "breakout_20d",
                    "coil_5d_20d_range_ratio",
                    "peak_confirmed",
                    "is_ext",
                    "cum_dvol",
                ]
            )
        )

        cp_map: dict[int, list[dict[str, Any]]] = {}
        for cp in cps:
            snap = (
                bars_feat.filter(c("close_m") <= cp)
                .group_by("symbol", maintain_order=False)
                .last()
                .filter(
                    (c("cum_dvol") >= 5_000_000.0)
                    & (
                        (c("move_pct").abs() >= 1.5)
                        | (c("rvol") >= 2.0)
                        | (c("vol_buildup_ratio") >= 2.0)
                        | c("premarket_ignition")
                    )
                )
            )
            if snap.height == 0:
                continue
            rows_cp: list[dict[str, Any]] = []
            for r in snap.iter_rows(named=True):
                cat = classify_potential_category(
                    symbol=str(r["symbol"]),
                    session=str(r["sess"]),
                    move_pct=float(r["move_pct"]),
                    rvol=float(r["rvol"]),
                    vol_buildup_ratio=float(r["vol_buildup_ratio"]),
                    hidden_volume_ratio=float(r["hidden_volume_ratio"]),
                    darkpool_trf_ratio=float(r["t1_trf_proxy"]),
                    trf_block_ratio=float(r["t1_trf_proxy"]) * 0.7,
                    macro_regime=0,
                    peak_confirmed=bool(r["peak_confirmed"]),
                    premarket_ignition=bool(r["premarket_ignition"]),
                    sudden_volume_surge=bool(r["sudden_volume_surge"]),
                    technical_alignment_score=float(r["technical_alignment_score"]),
                    breakout_20d=bool(r["breakout_20d"]),
                    coil_ratio=(
                        float(r["coil_5d_20d_range_ratio"])
                        if r["coil_5d_20d_range_ratio"] is not None
                        else None
                    ),
                )
                rows_cp.append(
                    {
                        "symbol": str(r["symbol"]),
                        "sess": str(r["sess"]),
                        "px": round(float(r["c"]), 4),
                        "move_pct": round(float(r["move_pct"]), 3),
                        "rvol": round(float(r["rvol"]), 3),
                        "vol_buildup_ratio": round(float(r["vol_buildup_ratio"]), 3),
                        "t1_trf_proxy": round(float(r["t1_trf_proxy"]), 4),
                        "hidden_volume_ratio": round(float(r["hidden_volume_ratio"]), 3),
                        "technical_alignment_score": round(
                            float(r["technical_alignment_score"]), 2
                        ),
                        "premarket_ignition": bool(r["premarket_ignition"]),
                        "is_ext": bool(r["is_ext"]),
                        "category": cat,
                    }
                )
            cp_map[cp] = rows_cp
        snapshots_by_day[d_iso] = cp_map

    valid_days = sorted(targets_by_day.keys())
    return {
        "prewall_cutoff_iso": DISCOVERY_WALL_ISO,
        "days": valid_days,
        "checkpoints_et": list(cps),
        "targets_by_day": targets_by_day,
        "snapshots_by_day": snapshots_by_day,
        "post_ext_by_day_cp": post_ext_by_day_cp,
    }


def evaluate_early_mover_weights(
    panel: Mapping[str, Any],
    weights: Mapping[str, float] | None = None,
    *,
    days_subset: Sequence[str] | None = None,
    top_k: int = 15,
) -> dict[str, Any]:
    """Evaluate causal early-mover ranking weights across pre-wall sessions."""
    w = normalize_early_mover_scoring_weights(weights)
    all_days: list[str] = list(panel.get("days") or ())
    use_days = [d for d in all_days if days_subset is None or d in set(days_subset)]
    cps: list[int] = [int(x) for x in (panel.get("checkpoints_et") or ())]
    targets_by_day: Mapping[str, Mapping[str, dict[str, Any]]] = panel.get("targets_by_day") or {}
    snaps_by_day: Mapping[str, Mapping[int, list[dict[str, Any]]]] = (
        panel.get("snapshots_by_day") or {}
    )
    post_ext: Mapping[tuple[str, int, str], tuple[float, float]] = (
        panel.get("post_ext_by_day_cp") or {}
    )

    total_targets = 0
    detected_targets = 0
    early_1030_detected = 0
    ttd_mins: list[float] = []
    mfe_list: list[float] = []
    timeline: list[dict[str, Any]] = []
    cat_counts: dict[str, int] = {}

    for d_iso in use_days:
        day_tgts = targets_by_day.get(d_iso) or {}
        if not day_tgts:
            continue
        total_targets += len(day_tgts)
        first_hit: dict[str, tuple[int, int, dict[str, Any]]] = {}
        day_snaps = snaps_by_day.get(d_iso) or {}
        for cp in cps:
            rows = day_snaps.get(cp)
            if not rows:
                continue
            scored_rows = [
                (
                    score_early_mover_candidate(
                        move_pct=float(r["move_pct"]),
                        rvol=float(r["rvol"]),
                        vol_buildup_ratio=float(r["vol_buildup_ratio"]),
                        darkpool_trf_ratio=float(r["t1_trf_proxy"]),
                        trf_block_ratio=float(r["t1_trf_proxy"]) * 0.7,
                        hidden_volume_ratio=float(r["hidden_volume_ratio"]),
                        technical_alignment_score=float(r["technical_alignment_score"]),
                        premarket_ignition=bool(r["premarket_ignition"]),
                        is_extreme_eligible=bool(r["is_ext"]),
                        is_pinned=False,
                        weights=w,
                    ),
                    str(r["symbol"]),
                    r,
                )
                for r in rows
            ]
            scored_rows.sort(key=lambda item: (-item[0], item[1]))
            for rank_idx, (_, sym, rec) in enumerate(scored_rows[: max(1, int(top_k))], 1):
                if sym in day_tgts and sym not in first_hit:
                    first_hit[sym] = (cp, rank_idx, rec)

        for sym, tgt in day_tgts.items():
            hit = first_hit.get(sym)
            if hit is None:
                continue
            detected_targets += 1
            cp, rank_idx, rec = hit
            if cp <= 630:
                early_1030_detected += 1
            # Measure latency from active session open (04:00 ET for PRE_MARKET, 09:30 ET for RTH)
            sess_open_m = 240 if cp <= 570 else 570
            elapsed_mins = float(max(0, cp - sess_open_m))
            ttd_mins.append(elapsed_mins)

            detect_px = float(rec["px"])
            post_h, post_l = post_ext.get(
                (d_iso, cp, sym),
                (float(tgt["session_high_px"]), float(tgt["session_low_px"])),
            )
            if tgt["side"] == "LONG":
                post_mfe = max(0.0, (max(detect_px, post_h) / max(1e-6, detect_px) - 1.0) * 100.0)
            else:
                post_mfe = max(0.0, (1.0 - min(detect_px, post_l) / max(1e-6, detect_px)) * 100.0)
            mfe_list.append(post_mfe)
            cat = str(rec["category"])
            cat_counts[cat] = cat_counts.get(cat, 0) + 1
            timeline.append(
                {
                    "symbol": sym,
                    "date": d_iso,
                    "side": str(tgt["side"]),
                    "first_detect_et": _fmt_minute_et(cp),
                    "first_detect_session": str(rec["sess"]),
                    "first_detect_px": round(detect_px, 4),
                    "prior_close": float(tgt["prior_close"]),
                    "session_high_px": float(tgt["session_high_px"]),
                    "session_low_px": float(tgt["session_low_px"]),
                    "session_close_px": float(tgt["session_close_px"]),
                    "daily_move_pct": float(tgt["daily_move_pct"]),
                    "post_detect_mfe_pct": round(post_mfe, 2),
                    "category": cat,
                    "rvol": round(float(rec["rvol"]), 2),
                    "vol_buildup_ratio": round(float(rec["vol_buildup_ratio"]), 2),
                    "technical_alignment_score": round(float(rec["technical_alignment_score"]), 2),
                    "detect_rank": int(rank_idx),
                    "time_to_first_detect_mins": round(elapsed_mins, 1),
                }
            )

    recall = (detected_targets / total_targets) if total_targets > 0 else 0.0
    early_recall = (early_1030_detected / total_targets) if total_targets > 0 else 0.0
    med_ttd = float(np.median(ttd_mins)) if ttd_mins else 390.0
    mean_mfe = float(np.mean(mfe_list)) if mfe_list else 0.0
    # Composite objective rewarding high Top-15 recall, early <10:30 ET capture,
    # low detection latency, and strong remaining post-detection MFE.
    latency_score = 1.0 / (1.0 + max(0.0, med_ttd) / 60.0)
    mfe_score = min(1.0, mean_mfe / 12.0)
    objective = round(
        0.40 * recall + 0.25 * early_recall + 0.20 * latency_score + 0.15 * mfe_score,
        6,
    )
    timeline.sort(
        key=lambda r: (str(r["date"]), str(r["first_detect_et"]), -float(r["post_detect_mfe_pct"]))
    )
    return {
        "days_count": len(use_days),
        "actual_extreme_movers_total": int(total_targets),
        "detected_in_top15_count": int(detected_targets),
        "recall_at_top15": round(recall, 4),
        "early_recall_before_1030_et": round(early_recall, 4),
        "median_time_to_first_detect_mins": round(med_ttd, 2),
        "mean_post_detect_mfe_capture_pct": round(mean_mfe, 2),
        "composite_objective": objective,
        "category_breakdown": dict(sorted(cat_counts.items())),
        "timeline": timeline,
    }


_LOOKAHEAD_SQL_FUNCTIONS: frozenset[str] = frozenset(
    {
        "NOW",
        "CURRENT_TIMESTAMP",
        "CURRENT_DATE",
        "CURRENT_TIME",
        "CURRENT_DATETIME",
        "CURRENT_LOCALTIMESTAMP",
        "LOCALTIMESTAMP",
        "LOCALTIME",
        "TODAY",
        "GETDATE",
        "SYSDATE",
        "CLOCK_TIMESTAMP",
        "TRANSACTION_TIMESTAMP",
        "STATEMENT_TIMESTAMP",
        "GET_CURRENT_TIMESTAMP",
        "TIMEOFDAY",
    }
)

_SEC_CATALYST_FORMS: frozenset[str] = frozenset(
    {"8-K", "8-K/A", "10-Q", "10-Q/A", "10-K", "10-K/A", "4", "4/A"}
)
_SEC_EXPANDED_CATALYST_FORMS: frozenset[str] = frozenset(
    {
        *_SEC_CATALYST_FORMS,
        "SC 13D",
        "SC 13D/A",
        "SC 13G",
        "SC 13G/A",
        "13F-HR",
        "13F-HR/A",
        "DEF 14A",
        "DEFA14A",
        "25",
        "25-NSE",
        "S-3",
        "S-3ASR",
        "424B5",
        "S-1",
        "S-1/A",
        "F-1",
        "F-1/A",
        "424B4",
        "CERT",
        "EFFECT",
        "RW",
    }
)
_SEC_MATERIAL_8K_ITEMS: frozenset[str] = frozenset({"1.01", "2.02", "5.02", "7.01", "8.01"})


def _parse_utc_timestamp(value: Any) -> datetime | None:
    """Parse an ISO-8601 timestamp or datetime strictly into timezone-aware UTC."""
    if value is None:
        return None
    if isinstance(value, datetime):
        return value.astimezone(UTC) if value.tzinfo is not None else value.replace(tzinfo=UTC)
    raw = str(value).strip()
    if not raw:
        return None
    try:
        dt = datetime.fromisoformat(raw.replace("Z", "+00:00"))
    except ValueError:
        return None
    return dt.astimezone(UTC) if dt.tzinfo is not None else dt.replace(tzinfo=UTC)


def validate_pit_duckdb_sql(
    sql: str,
    *,
    read_only: bool = True,
    require_pit_safe: bool = True,
) -> dict[str, Any]:
    """Validate DuckDB SQL AST via sqlglot for read-only safety and causal PIT compliance."""
    from importlib.metadata import PackageNotFoundError
    from importlib.metadata import version as pkg_version

    import sqlglot
    from sqlglot import exp
    from sqlglot.errors import ParseError

    try:
        sg_ver = pkg_version("sqlglot")
    except PackageNotFoundError:
        sg_ver = str(getattr(sqlglot, "__version__", "unknown"))

    raw = str(sql).strip()
    if not raw:
        return {
            "ok": False,
            "read_only": bool(read_only),
            "require_pit_safe": bool(require_pit_safe),
            "normalized_sql": "",
            "statement_types": [],
            "tables": [],
            "violations": ["empty_sql"],
            "pit_safe": False,
            "sqlglot_version": sg_ver,
        }

    try:
        parsed_raw = sqlglot.parse(raw, read="duckdb")
    except ParseError as exc:
        return {
            "ok": False,
            "read_only": bool(read_only),
            "require_pit_safe": bool(require_pit_safe),
            "normalized_sql": "",
            "statement_types": [],
            "tables": [],
            "violations": [f"parse_error:{exc}"],
            "pit_safe": False,
            "sqlglot_version": sg_ver,
        }

    stmts = [s for s in parsed_raw if s is not None]
    if not stmts:
        return {
            "ok": False,
            "read_only": bool(read_only),
            "require_pit_safe": bool(require_pit_safe),
            "normalized_sql": "",
            "statement_types": [],
            "tables": [],
            "violations": ["empty_sql"],
            "pit_safe": False,
            "sqlglot_version": sg_ver,
        }

    dml_ddl_names = (
        "Drop",
        "Delete",
        "Update",
        "Insert",
        "Alter",
        "Create",
        "Merge",
        "TruncateTable",
        "Copy",
        "Attach",
        "Detach",
        "Pragma",
        "Set",
        "LoadData",
        "Command",
    )
    dml_ddl_types = tuple(
        cls for name in dml_ddl_names if isinstance(cls := getattr(exp, name, None), type)
    )
    readonly_root_names = ("Query", "Describe", "Show", "Explain")
    readonly_root_types = tuple(
        cls for name in readonly_root_names if isinstance(cls := getattr(exp, name, None), type)
    )
    wall_clock_names = (
        "CurrentTimestamp",
        "CurrentDate",
        "CurrentTime",
        "CurrentDatetime",
        "Localtimestamp",
        "Localtime",
        "GetDate",
        "Sysdate",
    )
    wall_clock_types = tuple(
        cls for name in wall_clock_names if isinstance(cls := getattr(exp, name, None), type)
    )

    violations: list[str] = []
    lookahead_hits: list[str] = []
    stmt_types: list[str] = []
    tables_set: set[str] = set()

    if read_only and len(stmts) > 1:
        violations.append("multi_statement_disallowed_in_read_only")

    for stmt in stmts:
        stmt_types.append(type(stmt).__name__)
        if read_only and not isinstance(stmt, readonly_root_types):
            violations.append(f"disallowed_statement:{type(stmt).__name__}")

        cte_names = {
            cte.alias_or_name.lower() for cte in stmt.find_all(exp.CTE) if cte.alias_or_name
        }
        for tbl in stmt.find_all(exp.Table):
            tname = str(tbl.name or "").strip()
            if tname and tname.lower() not in cte_names:
                tables_set.add(tname)

        for node in stmt.walk():
            if read_only and isinstance(node, dml_ddl_types):
                tag = f"disallowed_mutation:{type(node).__name__}"
                if tag not in violations:
                    violations.append(tag)
            if isinstance(node, wall_clock_types):
                fn_tag = type(node).__name__.upper()
                if fn_tag not in lookahead_hits:
                    lookahead_hits.append(fn_tag)
            elif isinstance(node, exp.Anonymous):
                aname = str(node.name or "").strip().upper()
                if aname in _LOOKAHEAD_SQL_FUNCTIONS and aname not in lookahead_hits:
                    lookahead_hits.append(aname)
            elif isinstance(node, exp.Func):
                fname = str(node.sql_name() or "").strip().upper()
                if fname in _LOOKAHEAD_SQL_FUNCTIONS and fname not in lookahead_hits:
                    lookahead_hits.append(fname)

    if require_pit_safe:
        for fn in lookahead_hits:
            violations.append(f"lookahead_wall_clock_function:{fn}")

    normalized_sql = "; ".join(s.sql(dialect="duckdb") for s in stmts)
    return {
        "ok": len(violations) == 0,
        "read_only": bool(read_only),
        "require_pit_safe": bool(require_pit_safe),
        "normalized_sql": normalized_sql,
        "statement_types": stmt_types,
        "tables": sorted(tables_set),
        "violations": violations,
        "pit_safe": len(lookahead_hits) == 0,
        "sqlglot_version": sg_ver,
    }


def _score_sec_filings_pit(
    records: Sequence[Mapping[str, Any]],
    *,
    as_of_dt: datetime,
    lookback_days: int,
    allowed_forms: frozenset[str] = _SEC_CATALYST_FORMS,
) -> dict[str, Any]:
    """Filter SEC filings strictly by accepted_at_utc <= as_of_utc and score catalysts."""
    window_start = as_of_dt - timedelta(days=max(1, int(lookback_days)))
    accepted_all: list[dict[str, Any]] = []
    excluded_future = 0
    excluded_unparseable = 0

    for rec in records:
        form = str(rec.get("form") or "").strip().upper()
        if form not in allowed_forms:
            continue
        raw_acc = (
            rec.get("accepted_at_utc") or rec.get("accepted") or rec.get("acceptance_datetime")
        )
        acc_dt = _parse_utc_timestamp(raw_acc)
        if acc_dt is None:
            excluded_unparseable += 1
            continue
        if acc_dt > as_of_dt:
            excluded_future += 1
            continue
        items_raw = str(rec.get("items") or "").strip()
        items = [tok.strip() for tok in items_raw.split(",") if tok.strip()]
        accepted_all.append(
            {
                "form": form,
                "accepted_at_utc": acc_dt.isoformat(),
                "filed": str(rec.get("filed") or acc_dt.date().isoformat()),
                "items": items,
                "within_lookback": acc_dt >= window_start,
            }
        )

    accepted_all.sort(key=lambda r: str(r["accepted_at_utc"]), reverse=True)
    recent = [r for r in accepted_all if bool(r["within_lookback"])]
    recent_8k = [r for r in recent if str(r["form"]).startswith("8-K")]
    recent_10 = [r for r in recent if str(r["form"]).startswith(("10-Q", "10-K"))]
    recent_f4 = [r for r in recent if str(r["form"]) in ("4", "4/A")]
    material_8k_hits = sum(
        1 for r in recent_8k if any(it in _SEC_MATERIAL_8K_ITEMS for it in r["items"])
    )

    raw_score = (
        28.0 * len(recent_8k)
        + 10.0 * material_8k_hits
        + 18.0 * len(recent_10)
        + 12.0 * len(recent_f4)
    )
    catalyst_score = round(min(100.0, raw_score), 2)
    latest = accepted_all[0] if accepted_all else None
    return {
        "catalyst_score": catalyst_score,
        "recent_8k_count": len(recent_8k),
        "recent_10q_10k_count": len(recent_10),
        "insider_form4_count": len(recent_f4),
        "material_8k_count": int(material_8k_hits),
        "accepted_filings_count": len(accepted_all),
        "recent_filings_count": len(recent),
        "excluded_future_filings": int(excluded_future),
        "excluded_unparseable_filings": int(excluded_unparseable),
        "latest_form": str(latest["form"]) if latest is not None else None,
        "latest_accepted_utc": str(latest["accepted_at_utc"]) if latest is not None else None,
        "filings": recent[:10],
        "pit_safe": True,
    }


def load_causal_sec_catalysts(
    symbols: list[str],
    *,
    as_of_utc: str | None = None,
    offline_filings: dict[str, list[dict[str, Any]]] | None = None,
    allow_network: bool = False,
    lookback_days: int = 30,
    parquet_dir: Path | None = None,
    include_expanded_forms: bool = False,
) -> dict[str, Any]:
    """Load strictly causal SEC 8-K/10-Q/10-K/Form-4 catalysts via EdgarTools & PIT parquet."""
    from importlib.metadata import PackageNotFoundError
    from importlib.metadata import version as pkg_version

    import edgar

    try:
        edgar_ver = pkg_version("edgartools")
    except PackageNotFoundError:
        edgar_ver = str(getattr(edgar, "__version__", "unknown"))

    active_forms = _SEC_EXPANDED_CATALYST_FORMS if include_expanded_forms else _SEC_CATALYST_FORMS
    as_of_dt = (
        _parse_utc_timestamp(as_of_utc)
        if as_of_utc is not None
        else datetime(
            DISCOVERY_WALL_DATE.year,
            DISCOVERY_WALL_DATE.month,
            DISCOVERY_WALL_DATE.day,
            23,
            59,
            59,
            tzinfo=UTC,
        )
    )
    if as_of_dt is None:
        raise ValueError(f"Invalid as_of_utc ISO timestamp: {as_of_utc!r}")

    norm_symbols = sorted({str(s).strip().upper() for s in symbols if str(s).strip()})
    raw_by_sym: dict[str, list[dict[str, Any]]] = {sym: [] for sym in norm_symbols}
    source = "offline_empty_fail_closed"

    if offline_filings is not None:
        source = "offline_filings_dict"
        norm_in = {str(k).strip().upper(): list(v) for k, v in offline_filings.items()}
        for sym in norm_symbols:
            raw_by_sym[sym] = list(norm_in.get(sym, []))
    else:
        pub_dir = (
            parquet_dir if parquet_dir is not None else (DEFAULT_MARKET_DATA_ROOT / "public-tables")
        )
        filings_pq = pub_dir / "sec_filings.parquet"
        symbols_pq = pub_dir / "sec_symbols.parquet"
        if norm_symbols and filings_pq.is_file() and symbols_pq.is_file():
            source = "prewall_sec_filings_parquet"
            sym_lf = (
                pl.scan_parquet(str(symbols_pq))
                .select(
                    pl.col("cik").cast(pl.Int64),
                    pl.col("symbol").cast(pl.String).str.to_uppercase().alias("symbol"),
                )
                .filter(pl.col("symbol").is_in(norm_symbols))
                .unique(subset=["cik", "symbol"])
            )
            fil_lf = (
                pl.scan_parquet(str(filings_pq))
                .select(
                    pl.col("cik").cast(pl.Int64),
                    pl.col("filed").cast(pl.String),
                    pl.col("accepted").cast(pl.String),
                    pl.col("form").cast(pl.String).str.to_uppercase().alias("form"),
                    pl.col("items").cast(pl.String).fill_null(""),
                )
                .filter(pl.col("form").is_in(sorted(active_forms)))
            )
            joined = fil_lf.join(sym_lf, on="cik", how="inner").collect()
            for row in joined.iter_rows(named=True):
                sym = str(row["symbol"])
                raw_by_sym.setdefault(sym, []).append(
                    {
                        "form": str(row["form"]),
                        "filed": str(row["filed"]),
                        "accepted_at_utc": str(row["accepted"]),
                        "items": str(row["items"]),
                    }
                )
        elif allow_network and norm_symbols:
            source = "edgartools_live_sec_edgar"
            identity = os.environ.get(
                "EDGAR_IDENTITY", "NoesisTier0Research research@noesis.local"
            ).strip()
            if hasattr(edgar, "set_identity"):
                edgar.set_identity(identity)
            for sym in norm_symbols:
                try:
                    company = edgar.Company(sym)
                    filings = company.get_filings(form=sorted(active_forms)).head(25)
                    for filing in filings:
                        acc = getattr(filing, "acceptance_datetime", None) or getattr(
                            filing, "accepted", None
                        )
                        raw_by_sym[sym].append(
                            {
                                "form": str(getattr(filing, "form", "")),
                                "filed": str(getattr(filing, "filing_date", "")),
                                "accepted_at_utc": acc,
                                "items": ",".join(getattr(filing, "items", []) or []),
                            }
                        )
                except Exception:  # noqa: BLE001
                    source = "edgartools_network_fail_closed"
                    raw_by_sym[sym] = []

    by_symbol: dict[str, dict[str, Any]] = {}
    total_accepted = 0
    total_excluded_future = 0
    for sym in norm_symbols:
        scored = _score_sec_filings_pit(
            raw_by_sym.get(sym, []),
            as_of_dt=as_of_dt,
            lookback_days=lookback_days,
            allowed_forms=active_forms,
        )
        by_symbol[sym] = scored
        total_accepted += int(scored["accepted_filings_count"])
        total_excluded_future += int(scored["excluded_future_filings"])

    return {
        "as_of_utc": as_of_dt.isoformat(),
        "prewall_cutoff_iso": DISCOVERY_WALL_ISO,
        "prewall_compliant": as_of_dt.date() <= DISCOVERY_WALL_DATE,
        "lookback_days": int(lookback_days),
        "pit_safe": True,
        "allow_network": bool(allow_network),
        "edgartools_version": edgar_ver,
        "source": source,
        "symbols_count": len(norm_symbols),
        "total_accepted_filings": int(total_accepted),
        "excluded_future_filings": int(total_excluded_future),
        "by_symbol": by_symbol,
    }


def load_causal_sec_events_pit(
    symbols: Sequence[str],
    *,
    as_of_utc: str | None = None,
    allow_network: bool = False,
    lookback_days: int = 30,
    parquet_dir: Path | None = None,
) -> dict[str, Any]:
    """Load causal expanded SEC filing catalysts (8-K, 13D/G, 13F-HR, DEF 14A, 25-NSE, S-3)."""
    return load_causal_sec_catalysts(
        list(symbols),
        as_of_utc=as_of_utc,
        allow_network=allow_network,
        lookback_days=lookback_days,
        parquet_dir=parquet_dir,
        include_expanded_forms=True,
    )


def load_causal_macro_calendar_vintages(
    *,
    series_ids: Sequence[str] | None = None,
    cutoff_date: date | str = DISCOVERY_WALL_ISO,
    snapshot_path: Path | None = None,
    allow_network: bool = False,
) -> dict[str, Any]:
    """Load PIT ALFRED macro vintages paired with XNYS quarterly OPEX calendar dates."""
    wall = assert_pre_wall_date(cutoff_date)
    vintages_df = load_causal_fred_vintages(
        series_ids=series_ids,
        cutoff_date=wall,
        snapshot_path=snapshot_path,
        allow_network=allow_network,
        keep_all_vintages=False,
    )
    xnys = get_xnys_calendar()
    opex_dates: list[str] = []
    for month in (3, 6, 9, 12):
        first_day = date(wall.year, month, 1)
        days_to_fri = (4 - first_day.weekday()) % 7
        third_fri = first_day + timedelta(days=days_to_fri + 14)
        session = xnys.date_to_session(third_fri.isoformat(), direction="previous").date()
        if session <= wall:
            opex_dates.append(session.isoformat())

    return {
        "schema_version": "tier0.causal-macro-calendar-vintages.v1",
        "cutoff_date": wall.isoformat(),
        "prewall_compliant": wall <= DISCOVERY_WALL_DATE,
        "vintages_count": int(vintages_df.height),
        "series_ids": sorted(vintages_df["series_id"].unique().to_list())
        if vintages_df.height > 0
        else [],
        "xnys_quad_opex_dates": opex_dates,
        "vintages_frame": vintages_df,
    }


@lru_cache(maxsize=1)
def _skchange_version() -> str:
    """Resolve the installed skchange version once per process, not once per symbol."""
    from importlib.metadata import PackageNotFoundError
    from importlib.metadata import version as pkg_version

    try:
        return pkg_version("skchange")
    except PackageNotFoundError:
        import skchange

        return str(getattr(skchange, "__version__", "unknown"))


def detect_skchange_regime_anomalies(
    returns: Sequence[float] | np.ndarray,
    *,
    min_segment_length: int = 5,
    recent_window: int | None = None,
) -> dict[str, Any]:
    """Detect structural changepoints & anomaly segments via skchange PELT/MovingWindow/CAPA."""
    from skchange.detectors import CAPA, PELT, MovingWindow
    from skchange.interval_scorers import GaussianCost, GaussianSaving

    sk_ver = _skchange_version()

    min_seg = max(2, int(min_segment_length))
    arr = np.asarray(returns, dtype=float).reshape(-1)
    n = int(arr.size)
    if n == 0:
        raise ValueError("returns series must be non-empty")
    if not bool(np.all(np.isfinite(arr))):
        raise ValueError("returns series contains non-finite values")

    rec_win = (
        max(1, int(recent_window))
        if recent_window is not None
        else max(min_seg * 2, min(15, max(1, n // 5)))
    )
    if n < max(2 * min_seg, 10) or float(np.std(arr)) <= 1e-12:
        return {
            "n_observations": n,
            "min_segment_length": min_seg,
            "changepoints": [],
            "moving_window_changepoints": [],
            "n_changepoints": 0,
            "anomaly_segments": [],
            "n_anomaly_segments": 0,
            "latest_regime_break": False,
            "recent_window": rec_win,
            "detectors": ["PELT(GaussianCost)", "MovingWindow", "CAPA(GaussianSaving)"],
            "skchange_version": sk_ver,
        }

    z = ((arr - float(np.mean(arr))) / float(np.std(arr))).reshape(-1, 1)

    pelt_raw = np.asarray(
        PELT(cost=GaussianCost(), min_segment_length=min_seg).fit_predict(z), dtype=int
    ).reshape(-1)
    changepoints = sorted({int(i) for i in pelt_raw.tolist() if 0 < int(i) < n})

    mw_cps: list[int] = []
    bw = max(min_seg, min(15, n // 4))
    if n >= 2 * bw + 2:
        mw_raw = np.asarray(
            MovingWindow(bandwidth=bw, min_bandwidth=min_seg).fit_predict(z), dtype=int
        ).reshape(-1)
        mw_cps = sorted({int(i) for i in mw_raw.tolist() if 0 < int(i) < n})

    capa = CAPA(segment_saving=GaussianSaving(), min_segment_length=min_seg)
    capa.fit(z)
    seg_raw = np.asarray(capa.predict_segment_anomalies(z), dtype=int)
    anomaly_segments: list[dict[str, Any]] = []
    if seg_raw.ndim == 2 and seg_raw.shape[1] == 2:
        for row in seg_raw.tolist():
            s_idx = max(0, min(n - 1, int(row[0])))
            e_idx = max(s_idx + 1, min(n, int(row[1])))
            sl = arr[s_idx:e_idx]
            anomaly_segments.append(
                {
                    "start": s_idx,
                    "end": e_idx,
                    "length": int(e_idx - s_idx),
                    "mean_return": round(float(np.mean(sl)), 6),
                    "vol": round(float(np.std(sl)), 6),
                }
            )

    latest_regime_break = bool(
        any(cp >= n - rec_win for cp in changepoints)
        or any(int(seg["end"]) >= n - rec_win for seg in anomaly_segments)
    )
    return {
        "n_observations": n,
        "min_segment_length": min_seg,
        "changepoints": changepoints,
        "moving_window_changepoints": mw_cps,
        "n_changepoints": len(changepoints),
        "anomaly_segments": anomaly_segments,
        "n_anomaly_segments": len(anomaly_segments),
        "latest_regime_break": latest_regime_break,
        "recent_window": rec_win,
        "detectors": ["PELT(GaussianCost)", "MovingWindow", "CAPA(GaussianSaving)"],
        "skchange_version": sk_ver,
    }


def compute_shapiq_interactions(
    model: Any,
    x_train: np.ndarray,
    x_eval: np.ndarray,
    feature_names: Sequence[str],
    *,
    max_order: int = 2,
    max_eval_rows: int = 32,
    index: str = "k-SII",
) -> dict[str, Any]:
    """Compute k-SII Shapley feature interactions (order <= max_order) via upstream shapiq."""
    from importlib.metadata import PackageNotFoundError
    from importlib.metadata import version as pkg_version

    import shapiq

    try:
        sq_ver = pkg_version("shapiq")
    except PackageNotFoundError:
        sq_ver = str(getattr(shapiq, "__version__", "unknown"))

    fnames = [str(f) for f in feature_names]
    x_tr = np.asarray(x_train, dtype=float)
    x_ev = np.asarray(x_eval, dtype=float)
    if x_tr.ndim != 2 or x_ev.ndim != 2:
        raise ValueError(f"Expected 2D x_train/x_eval arrays, got {x_tr.shape} and {x_ev.shape}")
    if x_tr.shape[0] < 2 or x_ev.shape[0] < 1:
        raise ValueError("x_train requires >= 2 rows and x_eval requires >= 1 row")
    n_features = int(x_tr.shape[1])
    if x_ev.shape[1] != n_features or len(fnames) != n_features:
        raise ValueError(
            f"Feature count mismatch: x_train={n_features}, x_eval={x_ev.shape[1]}, "
            f"feature_names={len(fnames)}"
        )
    if not (bool(np.all(np.isfinite(x_tr))) and bool(np.all(np.isfinite(x_ev)))):
        raise ValueError("x_train and x_eval must contain only finite values")

    order = max(1, min(int(max_order), n_features))
    x_ev_sub = x_ev[: max(1, int(max_eval_rows))]

    shapiq_mod: Any = shapiq
    index_arg: Any = index
    try:
        explainer: Any = shapiq_mod.TreeExplainer(
            model=model,
            index=index_arg,
            max_order=order,
        )
        backend = "TreeExplainer"
    except (TypeError, ValueError):
        explainer = shapiq_mod.TabularExplainer(
            model=model,
            data=x_tr,
            index=index_arg,
            max_order=order,
            random_state=42,
        )
        backend = "TabularExplainer"

    main_buckets: dict[int, list[float]] = {i: [] for i in range(n_features)}
    pair_buckets: dict[tuple[int, int], list[float]] = {}
    for row in x_ev_sub:
        iv = explainer.explain(row)
        for coalition, raw_val in iv.dict_values.items():
            val = float(raw_val)
            if not math.isfinite(val):
                continue
            if len(coalition) == 1:
                main_buckets[int(coalition[0])].append(val)
            elif len(coalition) == 2:
                i0, i1 = sorted((int(coalition[0]), int(coalition[1])))
                pair_buckets.setdefault((i0, i1), []).append(val)

    main_effects = {
        fnames[i]: round(float(np.mean(np.abs(vals))), 6) if vals else 0.0
        for i, vals in sorted(main_buckets.items())
    }
    pairwise_interactions: list[dict[str, Any]] = []
    for (i0, i1), vals in pair_buckets.items():
        if not vals:
            continue
        arr_v = np.asarray(vals, dtype=float)
        pairwise_interactions.append(
            {
                "features": [fnames[i0], fnames[i1]],
                "pair": f"{fnames[i0]} x {fnames[i1]}",
                "mean_abs_interaction": round(float(np.mean(np.abs(arr_v))), 6),
                "mean_signed_interaction": round(float(np.mean(arr_v)), 6),
            }
        )
    pairwise_interactions.sort(key=lambda r: (-float(r["mean_abs_interaction"]), str(r["pair"])))

    return {
        "index": index,
        "max_order": order,
        "explainer_backend": backend,
        "n_features": n_features,
        "n_eval_rows": int(x_ev_sub.shape[0]),
        "main_effects": main_effects,
        "pairwise_interactions": pairwise_interactions,
        "top_interaction": pairwise_interactions[0] if pairwise_interactions else None,
        "shapiq_version": sq_ver,
    }


H111_FEATURE_COLS: tuple[str, ...] = (
    "open_gap_pct",
    "coil_5d_20d_range_ratio",
    "vdu_5d_20d_ratio",
    "prev_close_to_20d_high",
    "prior_ret_5d",
    "prior_ret_20d",
    "prev_ret_1d",
    "prev_rvol_20d",
    "prev_vol_z_20d",
    "mean_20d_range_pct",
    "mean_5d_range_pct_prior",
    "log_mean_20d_dvol",
    "has_8k_202_ep_pit",
    "has_8k_101_catalyst_pit",
    "has_dilution_30d_pit",
    "prev_short_vol_ratio",
    "prev_short_exempt_ratio",
    "pit_days_to_cover",
    "pit_si_change_pct",
    "pit_si_to_shares",
    "pit_log_mktcap",
    "regsho_restricted_pit",
    "prev_vix",
    "prev_vix_5d_chg",
    "prev_hy_oas",
    "prev_t10y2y",
)

_H111_DILUTION_FORMS: tuple[str, ...] = ("424B5", "S-3", "S-1", "424B3", "S-3ASR")


def _rth_open_utc_epoch_s(trade_date_iso: str) -> int:
    """Exact UTC epoch seconds of 09:30 America/New_York RTH open for `trade_date_iso`."""
    d = date.fromisoformat(trade_date_iso)
    dt_ny = datetime(d.year, d.month, d.day, 9, 30, tzinfo=ZoneInfo("America/New_York"))
    return int(dt_ny.astimezone(UTC).timestamp())


def _exec_validated_duckdb_polars(
    con: Any,
    sql: str,
    params: Sequence[Any] = (),
) -> tuple[pl.DataFrame, dict[str, Any]]:
    """Validate SQL via sqlglot AST guard then execute read-only in DuckDB into Polars."""
    audit = validate_pit_duckdb_sql(sql, read_only=True, require_pit_safe=True)
    if not audit.get("ok") or not audit.get("pit_safe"):
        raise ValueError(f"DuckDB PIT SQL rejected by sqlglot: {audit.get('violations')}")
    rel = con.execute(sql, list(params)) if params else con.execute(sql)
    arrow_tbl = rel.to_arrow_table()
    df_raw = pl.from_arrow(arrow_tbl)
    df = df_raw if isinstance(df_raw, pl.DataFrame) else pl.DataFrame()
    return df, {
        "ok": bool(audit["ok"]),
        "pit_safe": bool(audit["pit_safe"]),
        "sqlglot_version": str(audit.get("sqlglot_version", "unknown")),
        "rows": int(df.height),
    }


def build_h111_pit_event_panel(
    lake_root: Path | None = None,
    *,
    start_date: str | date = "2024-01-31",
    end_date: str | date = DISCOVERY_WALL_ISO,
    min_price: float = 10.0,
    min_20d_dvol: float = 10_000_000.0,
    min_prior_sessions: int = 20,
    symbols: Sequence[str] | None = None,
    dilution_veto_days: int = 30,
    ep_lookback_hours: int = 48,
) -> tuple[pl.DataFrame, dict[str, Any]]:
    """Build strictly causal PIT H111 panel joining all 7 Disk-Z tables via sqlglot DuckDB+Polars.

    Strict PIT guarantees enforced for every `(symbol, trade_date)` decision at `09:30 ET` open:
    - `start_date` and `end_date` must be `<= DISCOVERY_WALL_DATE` (`2026-10-15`).
    - `df10`: lagged `prev_ret_1d`/`prev_rvol_20d`/`prev_vol_z_20d` strictly from prior session;
      same-day close columns are NEVER included in `H111_FEATURE_COLS`.
    - `sec_filings_clean_prewall`: exact `accepted` UTC timestamp `<= 09:30 ET` open UTC;
      post-open filings excluded; `8-K` Item `2.02`/`1.01` vs 30d dilution (`424B5`/`S-3`/`S-1`).
    - `short_volume`, `df8_short_interest_clean_prewall` (`known_from`), `sec_float`/`sec_shares`
      (`filed`), and `alfred_macro_vintages` (`observation_date`) all join strictly backward
      with `allow_exact_matches=False` (`right_date < trade_date`).
    - `df6_regsho_threshold_pit`: matches `effective_trade_date == trade_date` with
      `published_ts_utc <= 09:30 ET` open UTC.
    """
    import duckdb

    d_start = assert_pre_wall_date(start_date)
    d_end = assert_pre_wall_date(end_date)
    if d_start > d_end:
        raise ValueError(f"start_date ({d_start}) > end_date ({d_end})")

    root = Path(lake_root) if lake_root is not None else DEFAULT_MARKET_DATA_ROOT
    df10_pq = root / "derived" / "df10_daily_20d_baselines.parquet"
    if not df10_pq.is_file():
        raise FileNotFoundError(f"Missing required PIT baseline table: {df10_pq}")

    buf_start_iso = (d_start - timedelta(days=14)).isoformat()
    start_iso = d_start.isoformat()
    end_iso = d_end.isoformat()
    sec_start_iso = (d_start - timedelta(days=max(45, int(dilution_veto_days) + 15))).isoformat()
    req_syms = [str(s).strip().upper() for s in symbols if str(s).strip()] if symbols else []

    con = duckdb.connect(":memory:")
    sqlglot_audits: dict[str, dict[str, Any]] = {}
    tables_joined: list[str] = []
    try:
        con.execute("SET threads TO 8")

        # 1. df10_daily_20d_baselines (buffered 14d before start_date so LAG is populated cleanly)
        sym_clause = " AND UPPER(symbol) IN (SELECT UNNEST(?))" if req_syms else ""
        sql_df10 = (
            "SELECT UPPER(symbol) AS symbol, CAST(trade_date AS VARCHAR) AS trade_date, "
            "CAST(raw_open AS DOUBLE) AS raw_open, CAST(split_open AS DOUBLE) AS split_open, "
            "CAST(split_close AS DOUBLE) AS split_close, "
            "CAST(prev_split_close AS DOUBLE) AS prev_split_close, "
            "CAST(prev_raw_close AS DOUBLE) AS prev_raw_close, "
            "CAST(prior_sessions_count AS INTEGER) AS prior_sessions_count, "
            "CAST(mean_20d_vol AS DOUBLE) AS mean_20d_vol, "
            "CAST(mean_20d_dvol AS DOUBLE) AS mean_20d_dvol, "
            "CAST(mean_20d_range_pct AS DOUBLE) AS mean_20d_range_pct, "
            "CAST(mean_5d_range_pct_prior AS DOUBLE) AS mean_5d_range_pct_prior, "
            "CAST(vdu_5d_20d_ratio AS DOUBLE) AS vdu_5d_20d_ratio, "
            "CAST(coil_5d_20d_range_ratio AS DOUBLE) AS coil_5d_20d_range_ratio, "
            "CAST(prev_close_to_20d_high AS DOUBLE) AS prev_close_to_20d_high, "
            "CAST(prior_ret_5d AS DOUBLE) AS prior_ret_5d, "
            "CAST(prior_ret_20d AS DOUBLE) AS prior_ret_20d, "
            "CAST(ret_1d AS DOUBLE) AS _ret_1d_raw, "
            "CAST(rvol_20d AS DOUBLE) AS _rvol_20d_raw, "
            "CAST(vol_z_20d AS DOUBLE) AS _vol_z_20d_raw, "
            "CAST(next1_split_close AS DOUBLE) AS next1_split_close, "
            "CAST(next3_split_close AS DOUBLE) AS next3_split_close, "
            "CAST(next5_split_close AS DOUBLE) AS next5_split_close "
            "FROM read_parquet(?) "
            "WHERE CAST(trade_date AS VARCHAR) >= ? AND CAST(trade_date AS VARCHAR) <= ? "
            "AND raw_open >= ? AND mean_20d_dvol >= ? AND prior_sessions_count >= ? "
            "AND split_open > 0 AND prev_split_close > 0" + sym_clause
        )
        p_df10: list[Any] = [
            str(df10_pq),
            buf_start_iso,
            end_iso,
            float(min_price),
            float(min_20d_dvol),
            int(min_prior_sessions),
        ]
        if req_syms:
            p_df10.append(req_syms)
        panel, sqlglot_audits["df10_daily_20d_baselines"] = _exec_validated_duckdb_polars(
            con, sql_df10, p_df10
        )
        tables_joined.append("df10_daily_20d_baselines")

        if panel.is_empty():
            return panel, {
                "tables_joined": tables_joined,
                "sqlglot_audits": sqlglot_audits,
                "rows": 0,
                "prewall_cutoff_iso": DISCOVERY_WALL_ISO,
            }

        # Strictly lag same-day close features by 1 trading session within symbol, then trim window
        panel = (
            panel.sort(["symbol", "trade_date"])
            .with_columns(
                [
                    pl.col("_ret_1d_raw")
                    .shift(1)
                    .over("symbol")
                    .fill_null(0.0)
                    .alias("prev_ret_1d"),
                    pl.col("_rvol_20d_raw")
                    .shift(1)
                    .over("symbol")
                    .fill_null(1.0)
                    .alias("prev_rvol_20d"),
                    pl.col("_vol_z_20d_raw")
                    .shift(1)
                    .over("symbol")
                    .fill_null(0.0)
                    .alias("prev_vol_z_20d"),
                    ((pl.col("split_open") / pl.col("prev_split_close")) - 1.0).alias(
                        "open_gap_pct"
                    ),
                    pl.col("mean_20d_dvol").clip(lower_bound=1.0).log().alias("log_mean_20d_dvol"),
                    pl.when(pl.col("split_close") > 0)
                    .then(((pl.col("split_close") / pl.col("split_open")) - 1.0) * 10_000.0)
                    .otherwise(None)
                    .alias("fwd1_oc_bps"),
                    pl.when(pl.col("next3_split_close") > 0)
                    .then(((pl.col("next3_split_close") / pl.col("split_open")) - 1.0) * 10_000.0)
                    .otherwise(None)
                    .alias("fwd3_oc_bps"),
                    pl.when(pl.col("next5_split_close") > 0)
                    .then(((pl.col("next5_split_close") / pl.col("split_open")) - 1.0) * 10_000.0)
                    .otherwise(None)
                    .alias("fwd5_oc_bps"),
                ]
            )
            .drop(["_ret_1d_raw", "_rvol_20d_raw", "_vol_z_20d_raw"])
            .filter(pl.col("trade_date") >= start_iso)
            .with_columns(pl.col("trade_date").str.to_date("%Y-%m-%d").alias("trade_date_dt"))
        )

        # Attach exact RTH open UTC epoch seconds for every distinct trade_date
        uniq_dates = sorted(str(d) for d in panel["trade_date"].unique().to_list())
        open_map_df = pl.DataFrame(
            {
                "trade_date": uniq_dates,
                "open_utc_s": [_rth_open_utc_epoch_s(d) for d in uniq_dates],
            }
        )
        panel = panel.join(open_map_df, on="trade_date", how="left")

        # 2. SEC symbols + filings (strict accepted_utc_s <= open_utc_s PIT check)
        sec_sym_pq = root / "public-tables" / "sec_symbols.parquet"
        sec_fil_pq = root / "derived" / "sec_filings_clean_prewall.parquet"
        if not sec_fil_pq.is_file():
            sec_fil_pq = root / "public-tables" / "sec_filings.parquet"

        sec_sym_df = pl.DataFrame(
            schema={"cik": pl.Int64, "symbol": pl.Utf8, "sic": pl.Utf8, "entity_type": pl.Utf8}
        )
        if sec_sym_pq.is_file():
            sql_ss = (
                "SELECT CAST(cik AS BIGINT) AS cik, UPPER(symbol) AS symbol, "
                "CAST(sic AS VARCHAR) AS sic, CAST(entity_type AS VARCHAR) AS entity_type "
                "FROM read_parquet(?) WHERE symbol IS NOT NULL"
            )
            sec_sym_df, sqlglot_audits["sec_symbols"] = _exec_validated_duckdb_polars(
                con, sql_ss, [str(sec_sym_pq)]
            )
            sec_sym_df = sec_sym_df.unique(subset=["symbol"], keep="first")
            tables_joined.append("sec_symbols")
            panel = panel.join(
                sec_sym_df.select(["symbol", "sic", "entity_type"]), on="symbol", how="left"
            )
        else:
            panel = panel.with_columns([pl.lit("").alias("sic"), pl.lit("").alias("entity_type")])

        if sec_fil_pq.is_file() and not sec_sym_df.is_empty():
            sql_sec = (
                "SELECT CAST(cik AS BIGINT) AS cik, CAST(filed AS VARCHAR) AS filed, "
                "CAST(accepted AS VARCHAR) AS accepted, UPPER(CAST(form AS VARCHAR)) AS form, "
                "COALESCE(CAST(items AS VARCHAR), '') AS items "
                "FROM read_parquet(?) "
                "WHERE CAST(filed AS VARCHAR) >= ? AND CAST(filed AS VARCHAR) <= ? "
                "AND UPPER(CAST(form AS VARCHAR)) IN "
                "('8-K', '8-K/A', '424B5', 'S-3', 'S-1', '424B3', 'S-3ASR')"
            )
            sec_df, sqlglot_audits["sec_filings_clean_prewall"] = _exec_validated_duckdb_polars(
                con, sql_sec, [str(sec_fil_pq), sec_start_iso, end_iso]
            )
            tables_joined.append("sec_filings_clean_prewall")
            if not sec_df.is_empty():
                acc_s_list: list[int | None] = []
                for raw_acc in sec_df["accepted"].to_list():
                    dt_acc = _parse_utc_timestamp(raw_acc)
                    acc_s_list.append(int(dt_acc.timestamp()) if dt_acc is not None else None)
                sec_enriched = (
                    sec_df.with_columns(pl.Series("accepted_utc_s", acc_s_list, dtype=pl.Int64))
                    .drop_nulls(subset=["accepted_utc_s"])
                    .join(sec_sym_df.select(["cik", "symbol"]), on="cik", how="inner")
                )
                ep_win_s = int(ep_lookback_hours) * 3600
                dil_win_s = int(dilution_veto_days) * 86400

                # Strict accepted_utc_s <= open_utc_s within lookback window via join_asof
                def _attach_sec_flag(
                    base_df: pl.DataFrame, sub_sec: pl.DataFrame, col_name: str, win_s: int
                ) -> pl.DataFrame:
                    if sub_sec.is_empty():
                        return base_df.with_columns(pl.lit(0).cast(pl.Int8).alias(col_name))
                    ev = (
                        sub_sec.select(["symbol", "accepted_utc_s"])
                        .unique()
                        .sort(["symbol", "accepted_utc_s"])
                        .rename({"accepted_utc_s": "_ev_ts"})
                    )
                    joined = base_df.sort(["symbol", "open_utc_s"]).join_asof(
                        ev,
                        left_on="open_utc_s",
                        right_on="_ev_ts",
                        by="symbol",
                        strategy="backward",
                        allow_exact_matches=True,
                    )
                    return joined.with_columns(
                        pl.when(
                            pl.col("_ev_ts").is_not_null()
                            & ((pl.col("open_utc_s") - pl.col("_ev_ts")) >= 0)
                            & ((pl.col("open_utc_s") - pl.col("_ev_ts")) <= win_s)
                        )
                        .then(1)
                        .otherwise(0)
                        .cast(pl.Int8)
                        .alias(col_name)
                    ).drop("_ev_ts")

                sec_202 = sec_enriched.filter(
                    pl.col("form").is_in(["8-K", "8-K/A"]) & pl.col("items").str.contains("2.02")
                )
                sec_101 = sec_enriched.filter(
                    pl.col("form").is_in(["8-K", "8-K/A"]) & pl.col("items").str.contains("1.01")
                )
                sec_dil = sec_enriched.filter(pl.col("form").is_in(list(_H111_DILUTION_FORMS)))
                panel = _attach_sec_flag(panel, sec_202, "has_8k_202_ep_pit", ep_win_s)
                panel = _attach_sec_flag(panel, sec_101, "has_8k_101_catalyst_pit", ep_win_s)
                panel = _attach_sec_flag(panel, sec_dil, "has_dilution_30d_pit", dil_win_s)
            else:
                panel = panel.with_columns(
                    [
                        pl.lit(0).cast(pl.Int8).alias("has_8k_202_ep_pit"),
                        pl.lit(0).cast(pl.Int8).alias("has_8k_101_catalyst_pit"),
                        pl.lit(0).cast(pl.Int8).alias("has_dilution_30d_pit"),
                    ]
                )
        else:
            panel = panel.with_columns(
                [
                    pl.lit(0).cast(pl.Int8).alias("has_8k_202_ep_pit"),
                    pl.lit(0).cast(pl.Int8).alias("has_8k_101_catalyst_pit"),
                    pl.lit(0).cast(pl.Int8).alias("has_dilution_30d_pit"),
                ]
            )

        # 3. FINRA short_volume (strictly day < trade_date via allow_exact_matches=False)
        sv_pq = root / "public-tables" / "short_volume.parquet"
        if sv_pq.is_file():
            sql_sv = (
                "SELECT UPPER(symbol) AS symbol, CAST(day AS VARCHAR) AS sv_day, "
                "SUM(CAST(short_volume AS DOUBLE)) AS sv_short, "
                "SUM(CAST(short_exempt_volume AS DOUBLE)) AS sv_exempt, "
                "SUM(CAST(total_volume AS DOUBLE)) AS sv_total "
                "FROM read_parquet(?) "
                "WHERE CAST(day AS VARCHAR) >= ? AND CAST(day AS VARCHAR) <= ? "
                "GROUP BY UPPER(symbol), CAST(day AS VARCHAR)"
            )
            sv_df, sqlglot_audits["short_volume"] = _exec_validated_duckdb_polars(
                con, sql_sv, [str(sv_pq), buf_start_iso, end_iso]
            )
            tables_joined.append("short_volume")
            if not sv_df.is_empty():
                sv_ready = (
                    sv_df.with_columns(
                        [
                            pl.col("sv_day").str.to_date("%Y-%m-%d").alias("sv_date_dt"),
                            (pl.col("sv_short") / pl.col("sv_total").clip(lower_bound=1.0))
                            .clip(0.0, 1.0)
                            .alias("prev_short_vol_ratio"),
                            (pl.col("sv_exempt") / pl.col("sv_total").clip(lower_bound=1.0))
                            .clip(0.0, 1.0)
                            .alias("prev_short_exempt_ratio"),
                        ]
                    )
                    .select(
                        ["symbol", "sv_date_dt", "prev_short_vol_ratio", "prev_short_exempt_ratio"]
                    )
                    .sort(["symbol", "sv_date_dt"])
                )
                panel = (
                    panel.sort(["symbol", "trade_date_dt"])
                    .join_asof(
                        sv_ready,
                        left_on="trade_date_dt",
                        right_on="sv_date_dt",
                        by="symbol",
                        strategy="backward",
                        allow_exact_matches=False,
                    )
                    .drop("sv_date_dt")
                    .with_columns(
                        [
                            pl.col("prev_short_vol_ratio").fill_null(0.45),
                            pl.col("prev_short_exempt_ratio").fill_null(0.0),
                        ]
                    )
                )
            else:
                panel = panel.with_columns(
                    [
                        pl.lit(0.45).alias("prev_short_vol_ratio"),
                        pl.lit(0.0).alias("prev_short_exempt_ratio"),
                    ]
                )
        else:
            panel = panel.with_columns(
                [
                    pl.lit(0.45).alias("prev_short_vol_ratio"),
                    pl.lit(0.0).alias("prev_short_exempt_ratio"),
                ]
            )

        # 4. df8_short_interest_clean_prewall (strict lag: known_from > settlement & < trade_date)
        df8_pq = root / "derived" / "df8_short_interest_clean_prewall.parquet"
        if df8_pq.is_file():
            sql_df8 = (
                "SELECT UPPER(symbol) AS symbol, CAST(known_from AS VARCHAR) AS known_from, "
                "CAST(short_shares AS DOUBLE) AS short_shares, "
                "CAST(short_shares_before AS DOUBLE) AS short_shares_before, "
                "CAST(days_to_cover AS DOUBLE) AS days_to_cover "
                "FROM read_parquet(?) "
                "WHERE known_from IS NOT NULL AND CAST(known_from AS VARCHAR) <= ? "
                "AND (settlement IS NULL OR "
                "CAST(known_from AS VARCHAR) > CAST(settlement AS VARCHAR))"
            )
            df8_df, sqlglot_audits["df8_short_interest_clean_prewall"] = (
                _exec_validated_duckdb_polars(con, sql_df8, [str(df8_pq), end_iso])
            )
            tables_joined.append("df8_short_interest_clean_prewall")
            if not df8_df.is_empty():
                si_ready = (
                    df8_df.with_columns(
                        [
                            pl.col("known_from").str.to_date("%Y-%m-%d").alias("kf_dt"),
                            pl.col("short_shares").fill_null(0.0).alias("pit_short_shares"),
                            pl.col("days_to_cover")
                            .fill_null(0.0)
                            .clip(0.0, 50.0)
                            .alias("pit_days_to_cover"),
                            (
                                (pl.col("short_shares") - pl.col("short_shares_before"))
                                / pl.col("short_shares_before").clip(lower_bound=1.0)
                            )
                            .fill_null(0.0)
                            .clip(-1.0, 5.0)
                            .alias("pit_si_change_pct"),
                        ]
                    )
                    .sort(["symbol", "kf_dt"])
                    .unique(subset=["symbol", "kf_dt"], keep="last")
                    .select(
                        [
                            "symbol",
                            "kf_dt",
                            "pit_short_shares",
                            "pit_days_to_cover",
                            "pit_si_change_pct",
                        ]
                    )
                    .sort(["symbol", "kf_dt"])
                )
                panel = (
                    panel.sort(["symbol", "trade_date_dt"])
                    .join_asof(
                        si_ready,
                        left_on="trade_date_dt",
                        right_on="kf_dt",
                        by="symbol",
                        strategy="backward",
                        allow_exact_matches=False,
                    )
                    .drop("kf_dt")
                    .with_columns(
                        [
                            pl.col("pit_short_shares").fill_null(0.0),
                            pl.col("pit_days_to_cover").fill_null(0.0),
                            pl.col("pit_si_change_pct").fill_null(0.0),
                        ]
                    )
                )
            else:
                panel = panel.with_columns(
                    [
                        pl.lit(0.0).alias("pit_short_shares"),
                        pl.lit(0.0).alias("pit_days_to_cover"),
                        pl.lit(0.0).alias("pit_si_change_pct"),
                    ]
                )
        else:
            panel = panel.with_columns(
                [
                    pl.lit(0.0).alias("pit_short_shares"),
                    pl.lit(0.0).alias("pit_days_to_cover"),
                    pl.lit(0.0).alias("pit_si_change_pct"),
                ]
            )

        # 5. sec_shares & sec_float (strict filed < trade_date)
        sec_sh_pq = root / "public-tables" / "sec_shares.parquet"
        sec_fl_pq = root / "public-tables" / "sec_float.parquet"
        if sec_sh_pq.is_file() and not sec_sym_df.is_empty():
            sql_sh = (
                "SELECT CAST(cik AS BIGINT) AS cik, CAST(filed AS VARCHAR) AS filed, "
                "CAST(value AS DOUBLE) AS shares_out "
                "FROM read_parquet(?) "
                "WHERE filed IS NOT NULL AND CAST(filed AS VARCHAR) <= ? AND value > 0"
            )
            sh_df, sqlglot_audits["sec_shares"] = _exec_validated_duckdb_polars(
                con, sql_sh, [str(sec_sh_pq), end_iso]
            )
            tables_joined.append("sec_shares")
            if not sh_df.is_empty():
                sh_ready = (
                    sh_df.join(sec_sym_df.select(["cik", "symbol"]), on="cik", how="inner")
                    .with_columns(pl.col("filed").str.to_date("%Y-%m-%d").alias("sh_dt"))
                    .sort(["symbol", "sh_dt"])
                    .unique(subset=["symbol", "sh_dt"], keep="last")
                    .select(["symbol", "sh_dt", pl.col("shares_out").alias("pit_shares_out")])
                    .sort(["symbol", "sh_dt"])
                )
                panel = (
                    panel.sort(["symbol", "trade_date_dt"])
                    .join_asof(
                        sh_ready,
                        left_on="trade_date_dt",
                        right_on="sh_dt",
                        by="symbol",
                        strategy="backward",
                        allow_exact_matches=False,
                    )
                    .drop("sh_dt")
                )
            else:
                panel = panel.with_columns(pl.lit(None).cast(pl.Float64).alias("pit_shares_out"))
        else:
            panel = panel.with_columns(pl.lit(None).cast(pl.Float64).alias("pit_shares_out"))

        if sec_fl_pq.is_file() and not sec_sym_df.is_empty():
            sql_fl = (
                "SELECT CAST(cik AS BIGINT) AS cik, CAST(filed AS VARCHAR) AS filed, "
                "CAST(value AS DOUBLE) AS float_usd "
                "FROM read_parquet(?) "
                "WHERE filed IS NOT NULL AND CAST(filed AS VARCHAR) <= ? AND value > 0"
            )
            fl_df, sqlglot_audits["sec_float"] = _exec_validated_duckdb_polars(
                con, sql_fl, [str(sec_fl_pq), end_iso]
            )
            tables_joined.append("sec_float")
            if not fl_df.is_empty():
                fl_ready = (
                    fl_df.join(sec_sym_df.select(["cik", "symbol"]), on="cik", how="inner")
                    .with_columns(pl.col("filed").str.to_date("%Y-%m-%d").alias("fl_dt"))
                    .sort(["symbol", "fl_dt"])
                    .unique(subset=["symbol", "fl_dt"], keep="last")
                    .select(["symbol", "fl_dt", pl.col("float_usd").alias("pit_float_usd")])
                    .sort(["symbol", "fl_dt"])
                )
                panel = (
                    panel.sort(["symbol", "trade_date_dt"])
                    .join_asof(
                        fl_ready,
                        left_on="trade_date_dt",
                        right_on="fl_dt",
                        by="symbol",
                        strategy="backward",
                        allow_exact_matches=False,
                    )
                    .drop("fl_dt")
                )
            else:
                panel = panel.with_columns(pl.lit(None).cast(pl.Float64).alias("pit_float_usd"))
        else:
            panel = panel.with_columns(pl.lit(None).cast(pl.Float64).alias("pit_float_usd"))

        panel = panel.with_columns(
            [
                pl.when(pl.col("pit_shares_out").is_not_null() & (pl.col("pit_shares_out") > 0))
                .then((pl.col("pit_short_shares") / pl.col("pit_shares_out")).clip(0.0, 2.0))
                .otherwise(0.0)
                .alias("pit_si_to_shares"),
                pl.when(pl.col("pit_shares_out").is_not_null() & (pl.col("pit_shares_out") > 0))
                .then((pl.col("raw_open") * pl.col("pit_shares_out")).clip(lower_bound=1.0).log())
                .when(pl.col("pit_float_usd").is_not_null() & (pl.col("pit_float_usd") > 0))
                .then(pl.col("pit_float_usd").clip(lower_bound=1.0).log())
                .otherwise(21.0)
                .alias("pit_log_mktcap"),
            ]
        )

        # 6. df6_regsho_threshold_pit (effective_trade_date == trade_date & published <= open_utc_s)
        df6_pq = root / "derived" / "df6_regsho_threshold_pit.parquet"
        if df6_pq.is_file():
            sql_df6 = (
                "SELECT UPPER(symbol) AS symbol, "
                "CAST(effective_trade_date AS VARCHAR) AS trade_date, "
                "CAST(published_ts_utc AS VARCHAR) AS published_ts_utc "
                "FROM read_parquet(?) "
                "WHERE CAST(effective_trade_date AS VARCHAR) >= ? "
                "AND CAST(effective_trade_date AS VARCHAR) <= ?"
            )
            df6_df, sqlglot_audits["df6_regsho_threshold_pit"] = _exec_validated_duckdb_polars(
                con, sql_df6, [str(df6_pq), start_iso, end_iso]
            )
            tables_joined.append("df6_regsho_threshold_pit")
            if not df6_df.is_empty():
                pub_s = [
                    int(dt_p.timestamp()) if (dt_p := _parse_utc_timestamp(x)) is not None else None
                    for x in df6_df["published_ts_utc"].to_list()
                ]
                df6_ready = (
                    df6_df.with_columns(pl.Series("pub_utc_s", pub_s, dtype=pl.Int64))
                    .join(open_map_df, on="trade_date", how="inner")
                    .filter(
                        pl.col("pub_utc_s").is_null()
                        | (pl.col("pub_utc_s") <= pl.col("open_utc_s"))
                    )
                    .select(["symbol", "trade_date"])
                    .unique()
                    .with_columns(pl.lit(1).cast(pl.Int8).alias("regsho_restricted_pit"))
                )
                panel = panel.join(df6_ready, on=["symbol", "trade_date"], how="left").with_columns(
                    pl.col("regsho_restricted_pit").fill_null(0).cast(pl.Int8)
                )
            else:
                panel = panel.with_columns(pl.lit(0).cast(pl.Int8).alias("regsho_restricted_pit"))
        else:
            panel = panel.with_columns(pl.lit(0).cast(pl.Int8).alias("regsho_restricted_pit"))

        # 7. alfred_macro_vintages (strictly observation_date < trade_date & vintage_date <= wall)
        alf_pq = root / "public-tables" / "alfred_macro_vintages.parquet"
        if alf_pq.is_file():
            sql_alf = (
                "SELECT CAST(series_id AS VARCHAR) AS series_id, "
                "CAST(observation_date AS VARCHAR) AS obs_date, "
                "CAST(vintage_date AS VARCHAR) AS vintage_date, "
                "CAST(value AS DOUBLE) AS value "
                "FROM read_parquet(?) "
                "WHERE CAST(observation_date AS VARCHAR) <= ? "
                "AND CAST(vintage_date AS VARCHAR) <= ? AND value IS NOT NULL"
            )
            alf_df, sqlglot_audits["alfred_macro_vintages"] = _exec_validated_duckdb_polars(
                con, sql_alf, [str(alf_pq), end_iso, DISCOVERY_WALL_ISO]
            )
            tables_joined.append("alfred_macro_vintages")
            if not alf_df.is_empty():
                alf_clean = (
                    alf_df.sort(["series_id", "obs_date", "vintage_date"])
                    .unique(subset=["series_id", "obs_date"], keep="last")
                    .with_columns(pl.col("obs_date").str.to_date("%Y-%m-%d").alias("obs_dt"))
                )
                for s_id, col_out, default_v in (
                    ("VIXCLS", "prev_vix", 18.0),
                    ("BAMLH0A0HYM2", "prev_hy_oas", 3.5),
                    ("T10Y2Y", "prev_t10y2y", 0.2),
                ):
                    sub_m = (
                        alf_clean.filter(pl.col("series_id") == s_id)
                        .select(["obs_dt", pl.col("value").alias(col_out)])
                        .sort("obs_dt")
                    )
                    if s_id == "VIXCLS" and not sub_m.is_empty():
                        sub_m = sub_m.with_columns(
                            (
                                (pl.col(col_out) / pl.col(col_out).shift(5).clip(lower_bound=1.0))
                                - 1.0
                            )
                            .fill_null(0.0)
                            .alias("prev_vix_5d_chg")
                        )
                    if not sub_m.is_empty():
                        panel = (
                            panel.sort("trade_date_dt")
                            .join_asof(
                                sub_m,
                                left_on="trade_date_dt",
                                right_on="obs_dt",
                                strategy="backward",
                                allow_exact_matches=False,
                            )
                            .drop("obs_dt")
                            .with_columns(pl.col(col_out).fill_null(default_v))
                        )
                        if s_id == "VIXCLS":
                            panel = panel.with_columns(pl.col("prev_vix_5d_chg").fill_null(0.0))
                    else:
                        panel = panel.with_columns(pl.lit(default_v).alias(col_out))
                        if s_id == "VIXCLS":
                            panel = panel.with_columns(pl.lit(0.0).alias("prev_vix_5d_chg"))
            else:
                panel = panel.with_columns(
                    [
                        pl.lit(18.0).alias("prev_vix"),
                        pl.lit(0.0).alias("prev_vix_5d_chg"),
                        pl.lit(3.5).alias("prev_hy_oas"),
                        pl.lit(0.2).alias("prev_t10y2y"),
                    ]
                )
        else:
            panel = panel.with_columns(
                [
                    pl.lit(18.0).alias("prev_vix"),
                    pl.lit(0.0).alias("prev_vix_5d_chg"),
                    pl.lit(3.5).alias("prev_hy_oas"),
                    pl.lit(0.2).alias("prev_t10y2y"),
                ]
            )
    finally:
        con.close()

    # Fill any missing baseline numeric features cleanly and attach asymmetric eligibility flags
    panel = (
        panel.with_columns(
            [
                pl.col("coil_5d_20d_range_ratio").fill_null(1.0),
                pl.col("vdu_5d_20d_ratio").fill_null(1.0),
                pl.col("prev_close_to_20d_high").fill_null(-0.10),
                pl.col("prior_ret_5d").fill_null(0.0),
                pl.col("prior_ret_20d").fill_null(0.0),
                pl.col("mean_20d_range_pct").fill_null(0.03),
                pl.col("mean_5d_range_pct_prior").fill_null(0.03),
            ]
        )
        .with_columns(
            [
                (
                    (pl.col("has_dilution_30d_pit") == 0)
                    & (pl.col("prev_hy_oas") <= 5.5)
                    & (
                        (pl.col("has_8k_202_ep_pit") == 1)
                        | (pl.col("has_8k_101_catalyst_pit") == 1)
                        | (
                            (pl.col("coil_5d_20d_range_ratio") <= 0.72)
                            & (pl.col("vdu_5d_20d_ratio") <= 0.85)
                            & (pl.col("prev_close_to_20d_high") >= -0.04)
                        )
                        | (
                            (pl.col("open_gap_pct") >= 0.025)
                            & (
                                (pl.col("pit_days_to_cover") >= 3.0)
                                | (pl.col("regsho_restricted_pit") == 1)
                            )
                        )
                    )
                ).alias("long_setup_eligible"),
                (
                    (pl.col("regsho_restricted_pit") == 0)
                    & (
                        (
                            (pl.col("prior_ret_5d") >= 0.18)
                            & ((pl.col("prev_ret_1d") >= 0.04) | (pl.col("open_gap_pct") >= 0.03))
                        )
                        | ((pl.col("has_dilution_30d_pit") == 1) & (pl.col("prior_ret_5d") >= 0.10))
                        | ((pl.col("prev_vix") >= 22.0) & (pl.col("open_gap_pct") <= -0.015))
                    )
                ).alias("short_setup_eligible"),
            ]
        )
        .drop("trade_date_dt")
        .sort(["trade_date", "symbol"])
    )

    meta = {
        "schema_version": "tier0.h111-pit-event-panel.v1",
        "start_date": start_iso,
        "end_date": end_iso,
        "prewall_cutoff_iso": DISCOVERY_WALL_ISO,
        "tables_joined": tables_joined,
        "tables_joined_count": len(tables_joined),
        "sqlglot_audits": sqlglot_audits,
        "rows": int(panel.height),
        "unique_symbols": int(panel["symbol"].n_unique()),
        "long_eligible_rows": int(panel.filter(pl.col("long_setup_eligible")).height),
        "short_eligible_rows": int(panel.filter(pl.col("short_setup_eligible")).height),
        "feature_cols": list(H111_FEATURE_COLS),
    }
    return panel, meta


def _normalize_mtf_playback_bars(
    bars_1m: pl.DataFrame,
    *,
    symbol: str,
    prewall_cutoff_date: str,
    fail_closed_postwall: bool,
    observational_only: bool = False,
    max_close_ns: int | None = None,
) -> tuple[pl.DataFrame, date]:
    """Normalize 1m bars schema and enforce strict causal pre-wall t_close_ns boundary."""
    if not fail_closed_postwall and not observational_only:
        raise PreWallViolationError(
            "fail_closed_postwall=False requires explicit observational_only=True"
        )
    if bars_1m.height == 0:
        raise ValueError("bars_1m DataFrame is empty")
    sym = str(symbol).strip().upper()
    if not sym:
        raise ValueError("symbol must be non-empty")

    c = pl.col
    df = bars_1m
    if "symbol" in df.columns:
        df = df.filter(c("symbol").cast(pl.String).str.strip_chars().str.to_uppercase() == sym)
        if df.height == 0:
            raise ValueError(f"bars_1m contains no rows for symbol={sym!r}")

    if "t_ns" in df.columns:
        ts_expr = c("t_ns").cast(pl.Int64).alias("t_ns")
    elif "timestamp" in df.columns:
        ts_dtype = df.schema["timestamp"]
        if isinstance(ts_dtype, pl.Datetime):
            if ts_dtype.time_zone is None:
                ts_expr = c("timestamp").dt.replace_time_zone("UTC").dt.epoch("ns").alias("t_ns")
            else:
                ts_expr = c("timestamp").dt.convert_time_zone("UTC").dt.epoch("ns").alias("t_ns")
        elif ts_dtype.is_integer():
            ts_expr = c("timestamp").cast(pl.Int64).alias("t_ns")
        else:
            ts_expr = (
                c("timestamp")
                .cast(pl.String)
                .str.to_datetime(time_zone="UTC")
                .dt.epoch("ns")
                .alias("t_ns")
            )
    else:
        raise ValueError("bars_1m must contain 't_ns' or 'timestamp' column")

    ohlcv_exprs: list[pl.Expr] = []
    for short_k, long_k in (
        ("o", "open"),
        ("h", "high"),
        ("l", "low"),
        ("c", "close"),
        ("v", "volume"),
    ):
        src = short_k if short_k in df.columns else (long_k if long_k in df.columns else None)
        if src is None:
            raise ValueError(f"bars_1m missing required column {short_k!r}/{long_k!r}")
        ohlcv_exprs.append(c(src).cast(pl.Float64).alias(short_k))

    extra_cols = [c("mean_20d_vol").cast(pl.Float64)] if "mean_20d_vol" in df.columns else []
    norm = df.select(pl.lit(sym).alias("symbol"), ts_expr, *ohlcv_exprs, *extra_cols)
    fin = pl.all_horizontal(c(k).is_finite().fill_null(False) for k in ("o", "h", "l", "c", "v"))
    bad = norm.filter(
        ~fin
        | (c("o") <= 0.0)
        | (c("h") <= 0.0)
        | (c("l") <= 0.0)
        | (c("c") <= 0.0)
        | (c("v") < 0.0)
        | (c("h") < c("l"))
    ).height
    if bad > 0:
        raise ValueError(f"bars_1m contains {bad} non-finite or invalid OHLCV rows")
    if norm["t_ns"].null_count():
        raise ValueError("bars_1m contains null timestamps")
    norm = (
        norm.sort("t_ns", maintain_order=True)
        .unique(subset=["t_ns"], keep="last", maintain_order=True)
        .with_columns((c("t_ns") + pl.lit(BAR_DURATION_NS, dtype=pl.Int64)).alias("t_close_ns"))
    )

    cutoff_d = (
        assert_pre_wall_date(prewall_cutoff_date)
        if fail_closed_postwall
        else parse_iso_date(prewall_cutoff_date)
    )
    cutoff_ns = (
        int(
            datetime(
                cutoff_d.year, cutoff_d.month, cutoff_d.day, 23, 59, 59, tzinfo=UTC
            ).timestamp()
        )
        * 1_000_000_000
        + 999_999_999
    )
    if fail_closed_postwall:
        hard_wall = (
            min(int(max_close_ns), DISCOVERY_WALL_UTC_NS)
            if max_close_ns is not None
            else min(cutoff_ns, DISCOVERY_WALL_UTC_NS)
        )
        max_close = norm.select(c("t_close_ns").max()).item()
        if isinstance(max_close, int) and max_close > hard_wall:
            raise PreWallViolationError(
                f"Refused post-wall bar close t_close_ns={max_close} > wall={hard_wall}"
            )

    ts_ny_expr = (
        pl.from_epoch("t_ns", time_unit="ns")
        .dt.replace_time_zone("UTC")
        .dt.convert_time_zone("America/New_York")
    )
    ts_close_ny_expr = (
        pl.from_epoch("t_close_ns", time_unit="ns")
        .dt.replace_time_zone("UTC")
        .dt.convert_time_zone("America/New_York")
    )
    norm = norm.with_columns(
        ts_ny_expr.alias("ts_ny"),
        ts_ny_expr.dt.date().alias("ny_day"),
        ts_close_ny_expr.dt.date().alias("ny_close_day"),
        (
            ts_ny_expr.dt.hour().cast(pl.Int32) * 60 + ts_ny_expr.dt.minute().cast(pl.Int32) + 1
        ).alias("close_m"),
    )
    day_rth_close = {
        d: xnys_rth_close_minute_et(d) for d in norm["ny_day"].unique().to_list() if d is not None
    }
    norm = norm.with_columns(
        c("ny_day")
        .replace_strict(day_rth_close, default=960, return_dtype=pl.Int32)
        .alias("rth_close_m")
    ).with_columns(
        pl.when((c("close_m") >= 241) & (c("close_m") <= 570))
        .then(pl.lit("PRE_MARKET"))
        .when((c("close_m") > 570) & (c("close_m") <= c("rth_close_m")))
        .then(pl.lit("RTH"))
        .when((c("close_m") > c("rth_close_m")) & (c("close_m") <= 1200))
        .then(pl.lit("AFTER_HOURS"))
        .otherwise(pl.lit("CLOSED"))
        .alias("sess")
    )
    return norm, cutoff_d


def _attach_causal_mtf_intervals(
    df: pl.DataFrame,
) -> tuple[pl.DataFrame, int, float]:
    """Resample 1m -> 5m/15m/1h/1D via group_by_dynamic(closed='left', label='left') causally."""
    c = pl.col
    max_obs_close_ns = int(df.select(c("t_close_ns").max()).item())
    out = df.sort("t_close_ns").with_columns(
        c("c").ewm_mean(span=5, adjust=False).alias("ema5_1m"),
        c("c").ewm_mean(span=13, adjust=False).alias("ema13_1m"),
    )

    avail_flags: list[bool] = [df.height >= 1]
    avail_cols: list[pl.Expr] = [pl.lit(1, dtype=pl.Int32)]

    for lbl, every, dur_ns in (
        ("5m", "5m", 300_000_000_000),
        ("15m", "15m", 900_000_000_000),
        ("1h", "1h", 3_600_000_000_000),
    ):
        iv = (
            df.sort("ts_ny")
            .group_by_dynamic("ts_ny", every=every, closed="left", label="left")
            .agg(
                c("ny_day").first().alias(f"iv_day_{lbl}"),
                c("o").first().alias(f"o_{lbl}"),
                c("c").last().alias(f"c_{lbl}"),
            )
            .with_columns(
                (c("ts_ny").dt.epoch("ns") + pl.lit(dur_ns, dtype=pl.Int64)).alias(
                    f"iv_close_ns_{lbl}"
                )
            )
            .filter(c(f"iv_close_ns_{lbl}") <= max_obs_close_ns)
            .sort(f"iv_close_ns_{lbl}")
            .with_columns(
                c(f"c_{lbl}").ewm_mean(span=5, adjust=False).alias(f"ema5_{lbl}"),
                c(f"c_{lbl}").ewm_mean(span=13, adjust=False).alias(f"ema13_{lbl}"),
            )
            .select(
                f"iv_close_ns_{lbl}",
                f"iv_day_{lbl}",
                f"o_{lbl}",
                f"c_{lbl}",
                f"ema5_{lbl}",
                f"ema13_{lbl}",
            )
        )
        avail_flags.append(iv.height >= 1)
        if iv.height > 0:
            out = out.join_asof(
                iv,
                left_on="t_close_ns",
                right_on=f"iv_close_ns_{lbl}",
                strategy="backward",
            )
        else:
            out = out.with_columns(
                pl.lit(None, dtype=pl.Int64).alias(f"iv_close_ns_{lbl}"),
                pl.lit(None, dtype=pl.Date).alias(f"iv_day_{lbl}"),
                pl.lit(None, dtype=pl.Float64).alias(f"o_{lbl}"),
                pl.lit(None, dtype=pl.Float64).alias(f"c_{lbl}"),
                pl.lit(None, dtype=pl.Float64).alias(f"ema5_{lbl}"),
                pl.lit(None, dtype=pl.Float64).alias(f"ema13_{lbl}"),
            )
        avail_cols.append(
            (c(f"iv_close_ns_{lbl}").is_not_null() & (c(f"iv_day_{lbl}") == c("ny_day"))).cast(
                pl.Int32
            )
        )

    max_day = df.select(c("ny_day").max()).item()
    iv_1d = (
        df.sort("ts_ny")
        .group_by_dynamic("ts_ny", every="1d", closed="left", label="left")
        .agg(
            c("ny_day").first().alias("iv_day_1D"),
            c("c").last().alias("c_1D"),
            c("t_close_ns").max().alias("iv_close_ns_1D"),
            c("close_m").max().alias("_max_cm_1D"),
            c("rth_close_m").max().alias("_rth_cm_1D"),
        )
        .filter((c("iv_day_1D") < max_day) | (c("_max_cm_1D") >= c("_rth_cm_1D")))
        .sort("iv_close_ns_1D")
        .select("iv_close_ns_1D", "iv_day_1D", "c_1D")
    )
    avail_flags.append(iv_1d.height >= 1)
    if iv_1d.height > 0:
        out = out.join_asof(
            iv_1d,
            left_on="t_close_ns",
            right_on="iv_close_ns_1D",
            strategy="backward",
            allow_exact_matches=False,
        )
    else:
        out = out.with_columns(
            pl.lit(None, dtype=pl.Int64).alias("iv_close_ns_1D"),
            pl.lit(None, dtype=pl.Date).alias("iv_day_1D"),
            pl.lit(None, dtype=pl.Float64).alias("c_1D"),
        )
    avail_cols.append(c("iv_close_ns_1D").is_not_null().cast(pl.Int32))

    out = out.with_columns(pl.sum_horizontal(avail_cols).alias("_sess_iv_avail"))
    iv_count = sum(1 for flag in avail_flags if flag)
    sess_med_raw = out.select(c("_sess_iv_avail").median()).item()
    sess_med = float(sess_med_raw) if sess_med_raw is not None else float(iv_count)
    return out, int(iv_count), round(sess_med, 4)


def _add_causal_playback_features(df: pl.DataFrame) -> pl.DataFrame:
    """Compute strictly causal ToD RVOL, bar_vol_ratio, NATR, VWAP/AVWAP, CLV/CVD & MTF votes."""
    c = pl.col
    has_base = "mean_20d_vol" in df.columns
    if not has_base:
        day_vols = (
            df.group_by("ny_day")
            .agg(c("v").sum().alias("_day_v"))
            .sort("ny_day")
            .with_columns(
                c("_day_v").shift(1).rolling_mean(20, min_samples=1).alias("mean_20d_vol")
            )
            .select("ny_day", "mean_20d_vol")
        )
        df = df.join(day_vols, on="ny_day", how="left")

    grp = ["ny_day", "sess"]
    is_open = (c("close_m") == RTH_OPEN_AUCTION_CLOSE_M).cast(pl.Float64)
    tp = (c("h") + c("l") + c("c")) / 3.0
    rng = (c("h") - c("l")).clip(lower_bound=1e-9)
    clv_expr = (((c("c") - c("l")) - (c("h") - c("c"))) / rng).clip(-1.0, 1.0)
    prev_c = c("c").shift(1).fill_null(c("o"))
    tr = pl.max_horizontal(
        c("h") - c("l"),
        (c("h") - prev_c).abs(),
        (c("l") - prev_c).abs(),
    )

    out = df.sort("t_ns").with_columns(
        pl.int_range(0, pl.len()).over(grp).cast(pl.Float64).alias("_rv_idx"),
        c("v").cum_sum().over(grp).alias("_rv_cum"),
        c("v").rolling_sum(5, min_samples=1).over(grp).alias("_rv_rec5"),
        (c("v") * is_open).cum_sum().shift(5).over(grp).fill_null(0.0).alias("_rv_open_v"),
        is_open.cum_sum().shift(5).over(grp).fill_null(0.0).alias("_rv_open_n"),
        c("v").cum_sum().over("ny_day").alias("_rv_day_cum"),
        (tp * c("v")).cum_sum().over("ny_day").alias("_cum_pv"),
        (tp * c("v")).cum_sum().over(grp).alias("_sess_cum_pv"),
        c("o").first().over("ny_day").alias("day_open"),
        c("v").shift(1).rolling_mean(20, min_samples=1).alias("_v_mean20_prior"),
        c("v").shift(1).rolling_std(20, min_samples=2).alias("_v_std20_prior"),
        tr.rolling_mean(14, min_samples=1).alias("atr14"),
        clv_expr.alias("clv"),
        (c("v") * clv_expr).cum_sum().over("ny_day").alias("cvd"),
    )

    prior_n = c("_rv_idx") - 4.0
    prior_v = c("_rv_cum") - c("_rv_rec5")
    excl = (
        (c("sess") == "RTH")
        & (prior_n >= 3.0)
        & (c("_rv_open_n") >= 1.0)
        & ((prior_n - c("_rv_open_n")) >= 2.0)
    )
    prior_v_x = pl.when(excl).then(prior_v - c("_rv_open_v")).otherwise(prior_v)
    prior_n_x = pl.when(excl).then(prior_n - c("_rv_open_n")).otherwise(prior_n)
    early_prior = c("_rv_cum") - c("v")
    expected = tod_expected_volume_fraction_expr(c("close_m"), c("sess"), rth_close_m=960)

    out = out.with_columns(
        pl.when(c("_rv_idx") >= 5.0)
        .then(
            pl.when(prior_v_x > 0.0)
            .then((c("_rv_rec5") / 5.0) / (prior_v_x / prior_n_x))
            .otherwise(0.0)
        )
        .when(c("_rv_idx") >= 1.0)
        .then(pl.when(early_prior > 0.0).then(c("v") / (early_prior / c("_rv_idx"))).otherwise(0.0))
        .otherwise(pl.when(c("v") > 0.0).then(1.5).otherwise(0.0))
        .alias("rvol_same_session"),
        pl.when(
            (c("_rv_day_cum") > 0.0)
            & c("mean_20d_vol").is_not_null()
            & (c("mean_20d_vol") > 0.0)
            & (c("sess") != "CLOSED")
        )
        .then((c("_rv_day_cum") / c("mean_20d_vol")) / expected)
        .otherwise(0.0)
        .alias("tod_rvol"),
        pl.when(c("_rv_day_cum") > 0.0)
        .then(c("_cum_pv") / c("_rv_day_cum"))
        .otherwise(c("c"))
        .alias("vwap"),
        pl.when(c("_rv_cum") > 0.0)
        .then(c("_sess_cum_pv") / c("_rv_cum"))
        .otherwise(c("c"))
        .alias("avwap"),
        ((c("c") / c("day_open").clip(lower_bound=1e-6) - 1.0) * 100.0).alias("move_from_open_pct"),
        pl.when(c("_v_mean20_prior").is_not_null() & (c("_v_mean20_prior") > 0.0))
        .then(c("v") / c("_v_mean20_prior"))
        .otherwise(1.0)
        .alias("bar_vol_ratio"),
        pl.when(c("_v_mean20_prior").is_not_null() & (c("_v_mean20_prior") > 0.0))
        .then((c("_rv_rec5") / 5.0) / c("_v_mean20_prior"))
        .otherwise(1.0)
        .alias("vol_buildup_ratio"),
        pl.when(c("_v_std20_prior").is_not_null() & (c("_v_std20_prior") > 1e-6))
        .then((c("v") - c("_v_mean20_prior")) / c("_v_std20_prior"))
        .otherwise(0.0)
        .alias("vol_zscore"),
        (c("atr14") / c("c").clip(lower_bound=1e-6)).clip(lower_bound=1e-4).alias("natr_frac"),
    )

    out = out.with_columns(
        pl.when(c("tod_rvol") > 0.0)
        .then(c("tod_rvol"))
        .otherwise(c("rvol_same_session"))
        .alias("eff_tod_rvol"),
    )

    bull_dir = c("move_from_open_pct") >= 0.0
    v_1m = (
        pl.when(bull_dir)
        .then((c("c") > c("vwap")) & (c("ema5_1m") >= c("ema13_1m")))
        .otherwise((c("c") < c("vwap")) & (c("ema5_1m") <= c("ema13_1m")))
        .cast(pl.Int32)
    )
    iv_votes: list[pl.Expr] = [v_1m]
    for lbl in ("5m", "15m", "1h"):
        iv_ok = c(f"iv_close_ns_{lbl}").is_not_null()
        v_iv = (
            pl.when(~iv_ok)
            .then(0)
            .when(bull_dir)
            .then(
                (c(f"c_{lbl}") > c("vwap"))
                & ((c(f"ema5_{lbl}") >= c(f"ema13_{lbl}")) | (c(f"c_{lbl}") > c(f"o_{lbl}")))
            )
            .otherwise(
                (c(f"c_{lbl}") < c("vwap"))
                & ((c(f"ema5_{lbl}") <= c(f"ema13_{lbl}")) | (c(f"c_{lbl}") < c(f"o_{lbl}")))
            )
            .cast(pl.Int32)
        )
        iv_votes.append(v_iv)

    return out.with_columns(pl.sum_horizontal(iv_votes).alias("mtf_1m_1h"))


def _simulate_causal_forward_mfe(
    *,
    start_idx: int,
    end_idx_excl: int,
    entry_px: float,
    side_sign: int,
    stop_pct: float,
    highs: np.ndarray,
    lows: np.ndarray,
) -> tuple[float, bool]:
    """Measure strictly forward (j > start_idx) MFE in R and Rule-612 stop survival."""
    risk_px = max(1e-6, entry_px * stop_pct)
    stop_px = entry_px * (1.0 - stop_pct) if side_sign > 0 else entry_px * (1.0 + stop_pct)
    max_fav_r = 0.0
    survived = True
    for j in range(start_idx + 1, end_idx_excl):
        hj = float(highs[j])
        lj = float(lows[j])
        if not math.isfinite(hj) or not math.isfinite(lj):
            raise ValueError("Non-finite high/low in playback forward window")
        if (side_sign > 0 and lj <= stop_px) or (side_sign < 0 and hj >= stop_px):
            survived = False
            break
        fav_r = ((hj - entry_px) / risk_px) if side_sign > 0 else ((entry_px - lj) / risk_px)
        if fav_r > max_fav_r:
            max_fav_r = fav_r
    return max(0.0, max_fav_r), survived


def _decided_hit_rate(feat: pl.DataFrame, side: np.ndarray) -> float | None:
    """Share of +1R among the entries that reach +1R or their stop by the end of their day.

    `side` has one value per minute: 1 buys at its close, -1 sells short, 0 does nothing.
    Entries that reach neither are left out. Volume spikes cluster on volatile days, where fewer
    entries stay open. If open entries counted as misses, the spikes would beat an entry at any
    minute even on prices without a pattern. A label may not end at `FIT_END_CLOSE_UTC_NS` or
    later (ADR-0046), so only bars that close before it count.
    """
    from ml4t.engineer.config import LabelingConfig
    from ml4t.engineer.labeling import triple_barrier_labels

    days = feat.with_columns(side=pl.Series(side))
    # A step of its own, so that no later bar has a say in the next one.
    days = days.filter(pl.col("t_close_ns") < FIT_END_CLOSE_UTC_NS)
    # The library refuses the whole stock if one bar closes outside its own range.
    days = days.filter(pl.col("c").is_between("l", "h").all().over("ny_day"))
    bars_left = pl.int_range(pl.len() - 1, -1, -1).over("ny_day", "ny_close_day")
    risk = pl.when(pl.col("sess") == "PRE_MARKET").then(0.0150).otherwise(0.0200)
    entries = days.select(
        "c",
        "h",
        "l",
        "t_close_ns",
        "side",
        risk=risk - 1e-12,  # so that a price exactly at the stop or at +1R counts
        bars_left=bars_left,
        event_time=pl.when((pl.col("side") != 0) & (bars_left > 0)).then("t_close_ns"),
    )
    config = LabelingConfig.triple_barrier("risk", "risk", "bars_left", "side")
    label = triple_barrier_labels(entries, config, "c", "h", "l", "t_close_ns")["label"]
    wins, decided = len(label.filter(label == 1)), len(label.filter(label != 0))
    return round(wins / decided, 4) if decided else None


_INTERVAL_BAR_SPEC_NS: dict[str, tuple[int, str]] = {
    "1s": (1_000_000_000, "1-SECOND-LAST-EXTERNAL"),
    "5s": (5_000_000_000, "5-SECOND-LAST-EXTERNAL"),
    "15s": (15_000_000_000, "15-SECOND-LAST-EXTERNAL"),
    "30s": (30_000_000_000, "30-SECOND-LAST-EXTERNAL"),
    "1m": (60_000_000_000, "1-MINUTE-LAST-EXTERNAL"),
    "5m": (300_000_000_000, "5-MINUTE-LAST-EXTERNAL"),
    "15m": (900_000_000_000, "15-MINUTE-LAST-EXTERNAL"),
    "1h": (3_600_000_000_000, "1-HOUR-LAST-EXTERNAL"),
}


def interval_to_bar_spec_and_ns(interval: str) -> tuple[int, str]:
    """Return `(bar_duration_ns, nautilus_bar_spec)` for a supported MTF interval."""
    key = str(interval).strip()
    if key not in _INTERVAL_BAR_SPEC_NS:
        raise ValueError(
            f"Unsupported interval {interval!r}; expected one of {tuple(_INTERVAL_BAR_SPEC_NS)}"
        )
    return _INTERVAL_BAR_SPEC_NS[key]


def _classify_session_from_ns(ts_ns: int) -> str:
    dt_et = datetime.fromtimestamp(ts_ns / 1_000_000_000, tz=UTC).astimezone(_NY_TZ)
    hm = dt_et.hour * 60 + dt_et.minute
    if 240 <= hm < 570:
        return "PRE_MARKET"
    if 570 <= hm < 960:
        return "RTH"
    if 960 <= hm < 1200:
        return "AFTER_HOURS"
    if hm >= 1200 or hm < 240:
        return "OVERNIGHT"
    return "CLOSED"


MODE4_AUTO_BUY_MODE = "PAPER_MODE4_CONSEC_CONCESSION_VOL_BUYIN"
MODE4_PARAMETER_PROVENANCE = "PROSPECTIVE_PAPER_UNFITTED_PRIOR"
_MODE4_INTERVALS: dict[str, tuple[int, int]] = {
    # interval -> (min consecutive 4A bars, min trade_count per bar)
    "15s": (3, 4),
    "30s": (3, 6),
    "1m": (2, 10),
}
_QUALITY_TIER_POINTS: dict[str, float] = {"TIER_1": 15.0, "TIER_2": 10.0, "TIER_3": 4.0}


def _finite_or_none(value: Any) -> float | None:
    if value is None:
        return None
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def compute_high_technical_leader_indicators(
    df: pl.DataFrame,
    *,
    side: Literal["LONG", "SHORT"] = "LONG",
    tsmom_lookback: int = 20,
) -> dict[str, Any]:
    """Return last-closed-bar high-technical-leader indicators from pinned upstream ml4t-engineer.

    Pure delegation to `ml4t.engineer==0.2.2` (`obv`, `ad`, `adosc`, `mfi`, `adx`, `plus_di`,
    `minus_di`, `donchian_channels`, `fractal_efficiency`, `choppiness_index`; none of these
    accept a `calendar` argument in 0.2.2) plus native Polars `CMF(20)`, opening ranges
    `OR5`/`OR15` (first 5/15 minutes of the last ET session when `timestamp_ns` is present,
    else the first 5/15 rows) and `tsmom_20d_aligned` (sign of `close[-1] / close[-1-lookback]`
    vs `side`; pass daily bars for the canonical 20-day definition). Strictly causal: every value
    is read from rows already present in `df` (closed bars only). Fewer than 2 rows -> {}.
    """
    from ml4t.engineer.features.momentum import adx, mfi, minus_di, plus_di
    from ml4t.engineer.features.regime import choppiness_index, fractal_efficiency
    from ml4t.engineer.features.trend import donchian_channels
    from ml4t.engineer.features.volume import ad, adosc, obv

    required = {"open", "high", "low", "close", "volume"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"df missing required columns: {sorted(missing)}")
    work = df
    if "timestamp_ns" in work.columns:
        work = work.sort("timestamp_ns")
    work = work.with_columns(
        pl.col(k).cast(pl.Float64) for k in ("open", "high", "low", "close", "volume")
    )
    n = work.height
    if n < 2:
        return {}

    h = work["high"].to_numpy()
    lo = work["low"].to_numpy()
    c = work["close"].to_numpy()
    v = work["volume"].to_numpy()

    def _last(arr: Any) -> float | None:
        vals = np.asarray(arr, dtype=float)
        return _finite_or_none(vals[-1]) if vals.size else None

    obv_arr = np.asarray(obv(c, v), dtype=float)
    obv_slope_3 = _finite_or_none(obv_arr[-1] - obv_arr[-4]) if obv_arr.size >= 4 else None
    dc_upper, dc_lower, dc_mid = donchian_channels("high", "low", 20)
    rng = (pl.col("high") - pl.col("low")).clip(lower_bound=1e-9)
    mfv = (
        ((pl.col("close") - pl.col("low")) - (pl.col("high") - pl.col("close")))
        / rng
        * pl.col("volume")
    )
    expr_row = work.select(
        dc_upper.alias("donchian_upper_20"),
        dc_lower.alias("donchian_lower_20"),
        dc_mid.alias("donchian_mid_20"),
        fractal_efficiency("close", 10).alias("fractal_efficiency"),
        choppiness_index("high", "low", "close", 14).alias("choppiness_index"),
        (
            mfv.rolling_sum(window_size=20, min_samples=20)
            / pl.col("volume").rolling_sum(window_size=20, min_samples=20).clip(lower_bound=1e-9)
        ).alias("cmf_20"),
    ).tail(1)
    out: dict[str, Any] = {
        "obv": _last(obv_arr),
        "obv_slope_3": obv_slope_3,
        "ad": _last(ad(h, lo, c, v)),
        "adosc": _last(adosc(h, lo, c, v)),
        "mfi": _last(mfi(h, lo, c, v)),
        "adx": _last(adx(h, lo, c)),
        "plus_di": _last(plus_di(h, lo, c)),
        "minus_di": _last(minus_di(h, lo, c)),
    }
    for col_name in expr_row.columns:
        out[col_name] = _finite_or_none(expr_row[col_name][0])

    sess = work
    if "timestamp_ns" in work.columns:
        sess_day = work.with_columns(
            pl.from_epoch(pl.col("timestamp_ns").cast(pl.Int64), time_unit="ns")
            .dt.replace_time_zone("UTC")
            .dt.convert_time_zone(str(_NY_TZ))
            .alias("_et")
        )
        last_day = sess_day["_et"][-1].date()
        sess = sess_day.filter(pl.col("_et").dt.date() == last_day)
        t0 = sess["_et"][0]
        for mins in (5, 15):
            win = sess.filter(pl.col("_et") < t0 + timedelta(minutes=mins))
            out[f"or{mins}_high"] = _finite_or_none(win["high"].max())
            out[f"or{mins}_low"] = _finite_or_none(win["low"].min())
    else:
        for mins in (5, 15):
            win = sess.head(mins)
            out[f"or{mins}_high"] = _finite_or_none(win["high"].max())
            out[f"or{mins}_low"] = _finite_or_none(win["low"].min())
    last_close = float(c[-1])
    for mins in (5, 15):
        or_hi = out[f"or{mins}_high"]
        out[f"above_or{mins}"] = bool(or_hi is not None and last_close > or_hi)

    lb = max(1, int(tsmom_lookback))
    if n > lb and float(c[-1 - lb]) > 0.0:
        tsmom_ret = last_close / float(c[-1 - lb]) - 1.0
        out["tsmom_20d_ret"] = _finite_or_none(tsmom_ret)
        out["tsmom_20d_aligned"] = bool(tsmom_ret > 0.0 if side == "LONG" else tsmom_ret < 0.0)
    else:
        out["tsmom_20d_ret"] = None
        out["tsmom_20d_aligned"] = None
    return out


def _bar_upper_wick_frac(o: float, h: float, lo: float, c: float) -> float:
    return max(0.0, (h - max(o, c)) / max(h - lo, 1e-9))


def detect_consec_concession_volume_buyin(
    bars: pl.DataFrame,
    *,
    interval: str,
    symbol: str | None = None,
    as_of_ns: int | None = None,
    buy_vol_source: Literal["LEE_READY_QUOTE", "TICK_RULE"] = "LEE_READY_QUOTE",
    tod_rvol: float | None = None,
    require_trade_count: bool = True,
) -> dict[str, Any]:
    """Causal LONG-only Mode 4 consecutive / concession-absorption volume buy-in detector.

    PAPER-only, `PROSPECTIVE_PAPER_UNFITTED_PRIOR` thresholds, observational post-wall and
    excluded from any fit. Evaluates the last CLOSED bar (`t_close_ns <= as_of_ns` when both are
    given) of `15s`/`30s`/`1m` Polars bars with `open/high/low/close/volume` and optional
    `timestamp_ns`, `t_close_ns`, `trade_count`, `buy_volume`/`sell_volume` (Lee-Ready quote or
    tick-rule classified; `buy_vol_source` names which) plus optional `vwap`/`avwap` columns.
    Without classified volume the buy share falls back to the bar proxy
    `(close - low) / max(high - low, 1e-9)` (`buy_vol_source="BAR_PROXY"`).

    4A `CONSEC_BUYIN_WAVE`: >=3 closed 15s/30s or >=2 closed 1m green buy-dominant bars.
    4B `CONCESSION_ABSORPTION_BUYIN`: same-session impulse -> 1..4 bar controlled pullback
    toward VWAP/AVWAP/EMA(5..13) on contracting volume -> >=2 buy-dominant reclaim bars.
    Missing `trade_count` with `require_trade_count=True` fails closed (not triggered).
    """
    iv = str(interval).strip()
    if iv not in _MODE4_INTERVALS:
        raise ValueError(f"Unsupported Mode 4 interval {interval!r}; expected 15s/30s/1m")
    min_bars_4a, min_tc = _MODE4_INTERVALS[iv]
    if buy_vol_source not in ("LEE_READY_QUOTE", "TICK_RULE"):
        raise ValueError("buy_vol_source must be LEE_READY_QUOTE or TICK_RULE")
    required = {"open", "high", "low", "close", "volume"}
    missing = required - set(bars.columns)
    if missing:
        raise ValueError(f"bars missing required columns: {sorted(missing)}")

    work = bars
    if symbol is not None and "symbol" in work.columns:
        sym_req = str(symbol).strip().upper()
        work = work.filter(
            pl.col("symbol").cast(pl.String).str.strip_chars().str.to_uppercase() == sym_req
        )
    if as_of_ns is not None:
        if "t_close_ns" not in work.columns:
            raise ValueError("as_of_ns requires a t_close_ns column for closed-bar causality")
        work = work.filter(pl.col("t_close_ns").cast(pl.Int64) <= int(as_of_ns))
    if "timestamp_ns" in work.columns:
        work = work.sort("timestamp_ns")
        et = (
            pl.from_epoch(pl.col("timestamp_ns").cast(pl.Int64), time_unit="ns")
            .dt.replace_time_zone("UTC")
            .dt.convert_time_zone(str(_NY_TZ))
            .dt.date()
        )
        if work.height > 0:
            last_day = work.select(et.last()).item()
            work = work.filter(et == last_day)

    has_classified = {"buy_volume", "sell_volume"} <= set(work.columns)
    src: Literal["LEE_READY_QUOTE", "TICK_RULE", "BAR_PROXY"] = (
        buy_vol_source if has_classified else "BAR_PROXY"
    )
    share_thr_4a = 0.58 if has_classified else 0.60
    result: dict[str, Any] = {
        "triggered": False,
        "auto_buy_mode": MODE4_AUTO_BUY_MODE,
        "side": "LONG",
        "mode4_subpattern": None,
        "buy_vol_source": src,
        "consec_buyin_bars": 0,
        "parameter_provenance": MODE4_PARAMETER_PROVENANCE,
        "observational_postwall_paper": True,
        "excluded_from_fit": True,
        "interval": iv,
        "reasons": [],
    }
    reasons: list[str] = result["reasons"]
    n = work.height
    if n < 6:
        reasons.append("INSUFFICIENT_CLOSED_BARS")
        return result
    has_tc = "trade_count" in work.columns
    if require_trade_count and not has_tc:
        reasons.append("TRADE_COUNT_UNAVAILABLE")
        return result

    work = work.with_columns(
        pl.col(k).cast(pl.Float64) for k in ("open", "high", "low", "close", "volume")
    ).with_columns(
        pl.col("close").ewm_mean(span=5, adjust=False).alias("_ema5"),
        pl.col("close").ewm_mean(span=13, adjust=False).alias("_ema13"),
    )
    o = work["open"].to_numpy()
    h = work["high"].to_numpy()
    lo = work["low"].to_numpy()
    c = work["close"].to_numpy()
    v = work["volume"].to_numpy()
    ema5 = work["_ema5"].to_numpy()
    ema13 = work["_ema13"].to_numpy()
    tc = (
        work["trade_count"].cast(pl.Float64).fill_null(0.0).to_numpy()
        if has_tc
        else np.full(n, float("inf"))
    )
    if has_classified:
        bv = work["buy_volume"].cast(pl.Float64).fill_null(0.0).to_numpy()
        sv = work["sell_volume"].cast(pl.Float64).fill_null(0.0).to_numpy()
        share = np.where((bv + sv) > 0.0, bv / np.maximum(bv + sv, 1e-9), 0.0)
        sell_v = sv
    else:
        share = (c - lo) / np.maximum(h - lo, 1e-9)
        sell_v = v * (1.0 - share)
    if "vwap" in work.columns:
        vwap = work["vwap"].cast(pl.Float64).to_numpy()
    else:
        tp = (h + lo + c) / 3.0
        vwap = np.cumsum(tp * v) / np.maximum(np.cumsum(v), 1e-9)
    if "avwap" in work.columns:
        avwap = work["avwap"].cast(pl.Float64).to_numpy()
    else:
        # Causal AVWAP anchored at the running session low (only bars <= t).
        avwap = np.empty(n)
        tp = (h + lo + c) / 3.0
        anchor = 0
        for t in range(n):
            if lo[t] <= lo[anchor]:
                anchor = t
            w = v[anchor : t + 1]
            avwap[t] = float(np.sum(tp[anchor : t + 1] * w) / max(float(np.sum(w)), 1e-9))
    tr = np.maximum(
        h - lo, np.maximum(np.abs(h - np.r_[o[0], c[:-1]]), np.abs(lo - np.r_[o[0], c[:-1]]))
    )
    atr = np.array([float(np.mean(tr[max(0, t - 13) : t + 1])) for t in range(n)])
    natr = np.maximum(atr / np.maximum(c, 1e-9), 1e-6)
    wick = np.array([_bar_upper_wick_frac(o[t], h[t], lo[t], c[t]) for t in range(n)])
    last = n - 1
    vwap_dist_natr = (c[last] - vwap[last]) / max(natr[last] * c[last], 1e-9)
    result.update(
        {
            "close": float(c[last]),
            "vwap": float(vwap[last]),
            "avwap": float(avwap[last]),
            "vwap_dist_natr": float(vwap_dist_natr),
            "upper_wick_frac": float(wick[last]),
            "buy_vol_share": float(share[last]),
        }
    )

    # --- 4A CONSEC_BUYIN_WAVE -------------------------------------------------------------
    def _wave_bar(t: int) -> bool:
        return bool(
            t >= 1
            and c[t] > o[t]
            and c[t] >= c[t - 1]
            and share[t] >= share_thr_4a
            and tc[t] >= min_tc
            and wick[t] <= 0.35
        )

    k = last
    while k >= 1 and _wave_bar(k):
        k -= 1
    streak_start = k + 1
    quiet_win = v[max(0, streak_start - 20) : streak_start]
    quiet_pos = quiet_win[quiet_win > 0.0]
    eff_quiet = float(np.median(quiet_pos)) if quiet_pos.size >= 3 else 0.0
    if eff_quiet > 0.0:
        j = last
        while j >= streak_start and v[j] >= 1.35 * eff_quiet:
            j -= 1
        streak_start = j + 1
    streak_len = last - streak_start + 1 if eff_quiet > 0.0 else 0
    result["eff_quiet"] = eff_quiet
    if streak_len >= 1:
        sl = slice(streak_start, last + 1)
        streak_vol_ratio = float(np.mean(v[sl])) / eff_quiet
        streak_dollar_vol = float(np.sum(v[sl] * c[sl]))
    else:
        streak_vol_ratio = 0.0
        streak_dollar_vol = 0.0
    result["streak_vol_ratio"] = streak_vol_ratio
    result["streak_dollar_vol"] = streak_dollar_vol
    wave_ok = bool(
        streak_len >= min_bars_4a
        and streak_vol_ratio >= 1.8
        and streak_dollar_vol >= 250_000.0
        and -0.3 <= vwap_dist_natr <= 2.0
        and c[last] >= vwap[last]
        and c[last] >= avwap[last]
    )
    if wave_ok:
        result.update(
            triggered=True, mode4_subpattern="CONSEC_BUYIN_WAVE", consec_buyin_bars=streak_len
        )
        reasons.append("MODE4A_CONSEC_BUYIN_WAVE")
        return result
    reasons.append("MODE4A_NOT_MET")

    # --- 4B CONCESSION_ABSORPTION_BUYIN ---------------------------------------------------
    r = last
    while r >= 1 and share[r] >= 0.60 and c[r] > o[r] and wick[r] <= 0.35 and tc[r] >= min_tc:
        r -= 1
    reclaim_start = r + 1
    reclaim_len = last - reclaim_start + 1
    conc_end = reclaim_start - 1
    q = conc_end
    while q >= 1 and (conc_end - q) < 4 and (c[q] < o[q] or c[q] < c[q - 1]):
        q -= 1
    conc_start = q + 1
    conc_len = conc_end - conc_start + 1
    if reclaim_len < 2 or conc_len < 1 or conc_start < 2:
        reasons.append("MODE4B_NOT_MET")
        return result
    session_open = float(o[0])
    impulse_high = float(np.max(h[:conc_start]))
    ret_from_open_pct = (impulse_high / max(session_open, 1e-9) - 1.0) * 100.0
    impulse_ok = ret_from_open_pct >= 1.0 or (tod_rvol is not None and float(tod_rvol) >= 1.5)
    conc_low = float(np.min(lo[conc_start : conc_end + 1]))
    leg = max(impulse_high - session_open, 1e-9)
    retrace_frac = (impulse_high - conc_low) / leg
    depth_natr = (impulse_high - conc_low) / max(natr[conc_end] * impulse_high, 1e-9)
    controlled = retrace_frac <= 0.382 or depth_natr <= 1.25
    support = max(vwap[conc_end], avwap[conc_end], ema5[conc_end], ema13[conc_end])
    toward_support = conc_low <= support * (1.0 + natr[conc_end])
    impulse_vol = float(np.mean(v[max(0, conc_start - 5) : conc_start]))
    conc_sell_vol = float(np.mean(sell_v[conc_start : conc_end + 1]))
    contracting = conc_sell_vol <= 0.75 * impulse_vol
    conc_red = [t for t in range(conc_start, conc_end + 1) if c[t] < o[t]]
    conc_red_vol = (
        float(np.mean(v[conc_red])) if conc_red else float(np.mean(v[conc_start : conc_end + 1]))
    )
    reclaim_vol = float(np.mean(v[reclaim_start : last + 1]))
    reclaim_dollar_vol = float(np.sum(v[reclaim_start : last + 1] * c[reclaim_start : last + 1]))
    ind = compute_high_technical_leader_indicators(
        work.select("open", "high", "low", "close", "volume")
    )
    obv_s = ind.get("obv_slope_3")
    adosc_v = ind.get("adosc")
    cmf_v = ind.get("cmf_20")
    mfi_v = ind.get("mfi")
    reclaim_ok = bool(
        c[last] >= max(vwap[last], avwap[last])
        and c[last] >= ema5[last]
        and reclaim_vol >= 1.5 * conc_red_vol
        and reclaim_dollar_vol >= 250_000.0
        and obv_s is not None
        and obv_s > 0.0
        and adosc_v is not None
        and adosc_v > 0.0
        and cmf_v is not None
        and cmf_v > 0.05
        and mfi_v is not None
        and 45.0 <= mfi_v <= 82.0
    )
    result.update(
        {
            "ret_from_open_pct": ret_from_open_pct,
            "retrace_frac": retrace_frac,
            "concession_bars": conc_len,
            "reclaim_bars": reclaim_len,
            "reclaim_dollar_vol": reclaim_dollar_vol,
            "obv_slope_3": obv_s,
            "adosc": adosc_v,
            "cmf_20": cmf_v,
            "mfi": mfi_v,
        }
    )
    if impulse_ok and controlled and toward_support and contracting and reclaim_ok:
        result.update(
            triggered=True,
            mode4_subpattern="CONCESSION_ABSORPTION_BUYIN",
            consec_buyin_bars=reclaim_len,
        )
        reasons.append("MODE4B_CONCESSION_ABSORPTION_BUYIN")
    else:
        reasons.append("MODE4B_NOT_MET")
    return result


def compute_potential_priority_score(
    *,
    vel_15s_per_min: float | None = None,
    vel_5m_per_min: float | None = None,
    consec_buyin_bars: int = 0,
    buyin_vol_ratio: float | None = None,
    mode4_triggered: bool = False,
    mtf_alignment_count: int = 0,
    intervals_available_count: int = 5,
    choppiness_index: float | None = None,
    coiled_breakout: bool = False,
    tsmom_20d_aligned: bool | None = None,
    macro_aligned: bool = False,
    quality_tier: str | None = None,
    spread_bps: float | None = None,
    nbbo_age_s: float | None = None,
    anti_climax_state: str | None = None,
    upper_wick_frac: float | None = None,
    fire_num: int = 0,
) -> float:
    """Deterministic, strictly causal 0..100 potential-priority composite (no ranks, no TV).

    P1 early-ignition velocity (0..25) + P2 consecutive/concession buy-in volume (0..25) + P3
    MTF alignment & regime quality (0..20) + P4 quality tier (0..15) + P5 microstructure
    (0..10) + P6 anti-climax / fresh-fire hygiene (0..5), clamped to [0, 100].
    """
    v15 = _finite_or_none(vel_15s_per_min)
    v5 = _finite_or_none(vel_5m_per_min)
    p1 = 0.0
    if v15 is not None and v15 > 0.0:
        p1 += 15.0 * min(1.0, v15 / 1.0)
        if v5 is not None and v15 >= v5:
            p1 += 10.0

    vr = _finite_or_none(buyin_vol_ratio)
    p2 = 10.0 * min(1.0, max(0, int(consec_buyin_bars)) / 4.0)
    if vr is not None:
        p2 += 10.0 * min(1.0, max(0.0, (vr - 1.0) / 2.0))
    if mode4_triggered:
        p2 += 5.0

    denom = max(1, min(5, int(intervals_available_count)))
    mtf = max(0, min(int(mtf_alignment_count), denom))
    if mtf >= 5 or (mtf == denom and denom >= 4):
        p3 = 10.0
    elif mtf >= 4:
        p3 = 6.0
    elif mtf >= 3:
        p3 = 2.0
    else:
        p3 = 0.0
    chop = _finite_or_none(choppiness_index)
    if coiled_breakout or (chop is not None and chop <= 50.0):
        p3 += 5.0
    if tsmom_20d_aligned:
        p3 += 2.5
    if macro_aligned:
        p3 += 2.5

    p4 = _QUALITY_TIER_POINTS.get(str(quality_tier).strip().upper(), 0.0) if quality_tier else 0.0

    p5 = 0.0
    spr = _finite_or_none(spread_bps)
    if spr is not None and spr >= 0.0:
        if spr <= 5.0:
            p5 += 7.0
        elif spr < 35.0:
            p5 += 7.0 * (35.0 - spr) / 30.0
    age = _finite_or_none(nbbo_age_s)
    if age is not None and age >= 0.0:
        if age <= 2.0:
            p5 += 3.0
        elif age <= 5.0:
            p5 += 1.5

    wk = _finite_or_none(upper_wick_frac)
    p6 = 0.0
    if wk is not None:
        if anti_climax_state == "CALM_NON_CHASED_ADMIT" and wk <= 0.25 and int(fire_num) == 0:
            p6 = 5.0
        elif wk <= 0.35 and int(fire_num) == 1:
            p6 = 2.5

    total = p1 + p2 + p3 + p4 + p5 + p6
    return float(max(0.0, min(100.0, total)))


def _velocity_accelerating(vel_15s: float, vel_5m: float, *, is_long: bool) -> bool:
    """Side-aware acceleration: the 15s velocity leads the 5m velocity in the trade direction.

    Velocities are signed (negative while falling), so a SHORT accelerates when the 15s
    velocity is at least as negative as the 5m velocity.
    """
    return bool((vel_15s >= vel_5m) if is_long else (-vel_15s >= -vel_5m))


def detect_early_second_breaking_points(
    mtf_df: pl.DataFrame,
    *,
    symbol: str | None = None,
    prior_20d_high: float | None = None,
    as_of_ns: int | None = None,
    enforce_prewall: bool = True,
    min_impulse_ratio: float = 3.0,
    min_move_pct: float = 0.5,
    trigger_intervals: Sequence[str] = ("1s", "5s", "15s", "30s", "1m"),
    fundamental_quality_by_symbol: Mapping[str, Any] | None = None,
    liquidity_quality_by_symbol: Mapping[str, Any] | None = None,
    macro_regime: int = 1,
    crash_detected: bool = False,
    stress_vix_level: float | None = None,
    session_count_by_symbol: Mapping[str, int] | None = None,
    prewall_cutoff_date: str = DISCOVERY_WALL_ISO,
    enforce_early_ignition_hygiene: bool | None = None,
) -> list[EarlySecondBreakingPointSignal]:
    """Detect causal multi-timeframe early-second breaking points without future leakage.

    Consumes M1's 13-column `MTF_SYNC_SCHEMA` Polars frame across sub-minute (`1s`/`5s`/`15s`)
    and `1m..1D` intervals, strictly enforces pre-wall PIT (`<= 2026-10-15`) and `t_close_ns <=
    as_of_ns` BEFORE any rolling baseline computations, and emits validated
    `EarlySecondBreakingPointSignal` contracts for `EARLY_IGNITION`, `CRITICAL_BREAKOUT`, and
    `POST_CRITICAL_CONTINUATION`.

    Each signal also carries causal `vel_15s_per_min` / `vel_5m_per_min` (% per minute over
    the trailing 15s / 5m of closed trigger bars, elapsed-time normalised), their
    `velocity_accelerating` comparison, signed `vwap_dist_natr` and `upper_wick_frac`. With
    early-ignition hygiene enforced (`enforce_early_ignition_hygiene=None` resolves to
    `not enforce_prewall`: ON for the post-wall PAPER lane, OFF for pre-wall research replays so
    fitted pre-wall behaviour is unchanged) a LONG `EARLY_IGNITION` additionally requires
    `vwap_dist_natr <= 2.0` and `upper_wick_frac <= 0.35` (anti-chase; the bar is skipped and
    ignition may still fire on a later qualifying bar).
    """
    from decimal import ROUND_HALF_UP, Decimal

    from ml4t.engineer.features.regime import choppiness_index, fractal_efficiency

    from tier0_sota.conviction import EarlySecondBreakingPointSignal

    required_cols = {
        "symbol",
        "timestamp_ns",
        "t_close_ns",
        "interval",
        "open",
        "high",
        "low",
        "close",
        "volume",
    }
    missing = required_cols - set(mtf_df.columns)
    if missing:
        raise ValueError(f"mtf_df missing required columns: {sorted(missing)}")
    if enforce_prewall:
        cutoff_d = assert_pre_wall_date(prewall_cutoff_date)
        prewall_cutoff_ns = (
            int(
                datetime(
                    cutoff_d.year,
                    cutoff_d.month,
                    cutoff_d.day,
                    23,
                    59,
                    59,
                    tzinfo=UTC,
                ).timestamp()
            )
            * 1_000_000_000
            + 999_999_999
        )
    else:
        prewall_cutoff_ns = None
    if mtf_df.height == 0:
        return []

    work = mtf_df.with_columns(
        pl.col("symbol").cast(pl.String).str.strip_chars().str.to_uppercase().alias("_sym"),
        pl.col("interval").cast(pl.String).str.strip_chars().alias("_iv"),
        pl.col("timestamp_ns").cast(pl.Int64).alias("_ts_ns"),
        pl.col("t_close_ns").cast(pl.Int64).alias("_tc_ns"),
        pl.col("open").cast(pl.Float64).alias("_o"),
        pl.col("high").cast(pl.Float64).alias("_h"),
        pl.col("low").cast(pl.Float64).alias("_l"),
        pl.col("close").cast(pl.Float64).alias("_c"),
        pl.col("volume").cast(pl.Float64).alias("_v"),
    )

    if symbol is not None:
        sym_req = str(symbol).strip().upper()
        if not sym_req:
            raise ValueError("symbol must be non-empty when provided")
        work = work.filter(pl.col("_sym") == sym_req)
        if work.height == 0:
            return []

    if enforce_prewall:
        for col_name in ("_ts_ns", "_tc_ns"):
            mx = work.select(pl.col(col_name).max()).item()
            if isinstance(mx, int):
                assert_pre_wall_ns(mx)
                if prewall_cutoff_ns is not None and mx > prewall_cutoff_ns:
                    raise PreWallViolationError(
                        f"Refused post-cutoff timestamp {mx} > {prewall_cutoff_date}"
                    )
        if as_of_ns is not None:
            assert_pre_wall_ns(int(as_of_ns))
            if prewall_cutoff_ns is not None and int(as_of_ns) > prewall_cutoff_ns:
                raise PreWallViolationError(
                    f"Refused post-cutoff as_of_ns {as_of_ns} > {prewall_cutoff_date}"
                )

    if as_of_ns is not None:
        cutoff_ns = int(as_of_ns)
        work = work.filter(pl.col("_tc_ns") <= cutoff_ns)
        if work.height == 0:
            return []

    work = work.filter(
        pl.all_horizontal(
            pl.col(k).is_finite().fill_null(False) for k in ("_o", "_h", "_l", "_c", "_v")
        )
        & (pl.col("_o") > 0.0)
        & (pl.col("_h") > 0.0)
        & (pl.col("_l") > 0.0)
        & (pl.col("_c") > 0.0)
        & (pl.col("_h") >= pl.col("_l"))
        & (pl.col("_v") >= 0.0)
    )
    if work.height == 0:
        return []

    eff_early_hygiene = (
        (not enforce_prewall)
        if enforce_early_ignition_hygiene is None
        else bool(enforce_early_ignition_hygiene)
    )
    valid_trig = tuple(iv for iv in trigger_intervals if iv in ("1s", "5s", "15s", "30s", "1m"))
    prior_20d_f = (
        float(prior_20d_high)
        if prior_20d_high is not None
        and math.isfinite(float(prior_20d_high))
        and prior_20d_high > 0
        else None
    )
    eff_macro: Literal[-1, 0, 1] = (
        -1 if int(macro_regime) < 0 else (1 if int(macro_regime) > 0 else 0)
    )
    q4 = Decimal("0.0001")

    all_signals: list[EarlySecondBreakingPointSignal] = []
    symbols_present = sorted(work["_sym"].unique().to_list())

    for sym_u in symbols_present:
        sym_df = work.filter(pl.col("_sym") == sym_u)
        if sym_df.height == 0:
            continue

        # Build causal closed-bar lookup tables per context interval.
        ctx_close_ts: dict[str, np.ndarray] = {}
        ctx_open: dict[str, np.ndarray] = {}
        ctx_close: dict[str, np.ndarray] = {}
        for iv_name in ("1s", "5s", "15s", "30s", "1m", "5m", "15m", "1h", "1D"):
            iv_sub = (
                sym_df.filter(pl.col("_iv") == iv_name)
                .sort(["_ts_ns", "_tc_ns"])
                .unique(subset=["_ts_ns"], keep="last", maintain_order=True)
            )
            if iv_sub.height > 0:
                iv_sorted = iv_sub.sort("_tc_ns")
                ctx_close_ts[iv_name] = iv_sorted["_tc_ns"].to_numpy().astype(np.int64)
                ctx_open[iv_name] = iv_sorted["_o"].to_numpy().astype(float)
                ctx_close[iv_name] = iv_sorted["_c"].to_numpy().astype(float)

        fund_prof = (
            fundamental_quality_by_symbol.get(sym_u)
            if fundamental_quality_by_symbol is not None
            else None
        )
        liq_prof = (
            liquidity_quality_by_symbol.get(sym_u)
            if liquidity_quality_by_symbol is not None
            else None
        )
        sess_cnt = (
            session_count_by_symbol.get(sym_u) if session_count_by_symbol is not None else None
        )

        sym_signals: list[EarlySecondBreakingPointSignal] = []
        for trig_iv in valid_trig:
            if trig_iv not in ctx_close_ts:
                continue
            trig_df = (
                sym_df.filter(pl.col("_iv") == trig_iv)
                .sort(["_ts_ns", "_tc_ns"])
                .unique(subset=["_ts_ns"], keep="last", maintain_order=True)
            )
            n = trig_df.height
            if n < 4:
                continue

            ts_arr = trig_df["_ts_ns"].to_numpy().astype(np.int64)
            tc_arr = trig_df["_tc_ns"].to_numpy().astype(np.int64)
            opens = trig_df["_o"].to_numpy().astype(float)
            highs = trig_df["_h"].to_numpy().astype(float)
            lows = trig_df["_l"].to_numpy().astype(float)
            closes = trig_df["_c"].to_numpy().astype(float)
            vols = trig_df["_v"].to_numpy().astype(float)
            has_sess = "session" in trig_df.columns
            raw_sess = trig_df["session"].to_list() if has_sess else []
            regime_df = trig_df.select(
                fractal_efficiency("_c", 10).alias("fe"),
                choppiness_index("_h", "_l", "_c", 14).alias("chop"),
            )
            fe_arr = regime_df["fe"].cast(pl.Float64).to_numpy()
            chop_arr = regime_df["chop"].cast(pl.Float64).to_numpy()
            day_start_idx = 0

            # Causal per-day state.
            cur_day: date | None = None
            session_open = float(opens[0])
            cum_pv = 0.0
            cum_v = 0.0
            ema5 = float(closes[0])
            ema13 = float(closes[0])
            tr_hist: deque[float] = deque(maxlen=14)
            quiet_base = 0.0
            init_vols: list[float] = []

            running_min_low = float("inf")
            running_max_high = 0.0
            prior_high = float(highs[0])
            prior_low = float(lows[0])
            pre_critical_high = float(highs[0])
            pre_critical_low = float(lows[0])

            early_fired = False
            critical_fired = False
            continuation_count = 0
            last_sig_idx = -100
            last_sig_close = 0.0

            # Track causal completed forward-excursion outcomes for prior signals.
            active_probes: list[dict[str, Any]] = []
            completed_1r = 0
            completed_2r = 0
            completed_surv = 0
            completed_total = 0
            reconcile_events = 0
            session_bars = 0

            for i in range(n):
                ti = int(ts_arr[i])
                tci = int(tc_arr[i])
                oi = float(opens[i])
                hi = float(highs[i])
                li = float(lows[i])
                ci = float(closes[i])
                vi = float(vols[i])
                dt_et = datetime.fromtimestamp(ti / 1_000_000_000, tz=UTC).astimezone(_NY_TZ)
                day_i = dt_et.date()

                if cur_day != day_i:
                    cur_day = day_i
                    day_start_idx = i
                    session_open = oi
                    cum_pv = 0.0
                    cum_v = 0.0
                    session_bars = 0
                    prior_high = hi
                    prior_low = li
                    pre_critical_high = hi
                    pre_critical_low = li
                session_bars += 1

                # Update open outcome probes strictly up to bar i (causal).
                still_open: list[dict[str, Any]] = []
                for pr in active_probes:
                    s_sign = int(pr["sign"])
                    epx = float(pr["entry"])
                    rk_px = max(1e-6, epx * 0.02)
                    stop_px = float(pr["stop"])
                    if (s_sign > 0 and li <= stop_px) or (s_sign < 0 and hi >= stop_px):
                        completed_total += 1
                        if pr["hit_1r"]:
                            completed_1r += 1
                        if pr["hit_2r"]:
                            completed_2r += 1
                        continue
                    fav_r = ((hi - epx) / rk_px) if s_sign > 0 else ((epx - li) / rk_px)
                    if fav_r >= 1.0:
                        pr["hit_1r"] = True
                    if fav_r >= 2.0:
                        pr["hit_2r"] = True
                    if (i - int(pr["idx"])) >= 12:
                        completed_total += 1
                        completed_surv += 1
                        if pr["hit_1r"]:
                            completed_1r += 1
                        if pr["hit_2r"]:
                            completed_2r += 1
                        continue
                    still_open.append(pr)
                active_probes = still_open

                tp = (hi + li + ci) / 3.0
                cum_pv += tp * vi
                cum_v += vi
                vwap_i = (cum_pv / cum_v) if cum_v > 0.0 else ci

                prev_c = float(closes[i - 1]) if i > 0 else oi
                tr_i = max(hi - li, abs(hi - prev_c), abs(li - prev_c))
                tr_hist.append(tr_i)
                atr14_i = sum(tr_hist) / len(tr_hist)
                natr_i = max(0.0005, min(0.45, atr14_i / max(1e-6, ci)))

                if i == 0:
                    ema5 = ci
                    ema13 = ci
                else:
                    ema5 = (2.0 / 6.0) * ci + (1.0 - 2.0 / 6.0) * ema5
                    ema13 = (2.0 / 14.0) * ci + (1.0 - 2.0 / 14.0) * ema13

                running_min_low = min(running_min_low, li)
                running_max_high = max(running_max_high, hi)
                rule612_crossed_i = bool(running_min_low < 1.0 <= running_max_high)

                if i < 3:
                    init_vols.append(vi)
                    if i == 2:
                        pos_v = [x for x in init_vols if x > 0.0]
                        quiet_base = float(np.median(pos_v)) if pos_v else 0.0
                    prior_high = max(prior_high, hi)
                    prior_low = min(prior_low, li)
                    pre_critical_high = max(pre_critical_high, hi)
                    pre_critical_low = min(pre_critical_low, li)
                    continue

                prior_win = vols[max(0, i - 20) : i]
                prior_mean20 = float(np.mean(prior_win)) if prior_win.size > 0 else 0.0
                prior_std20 = float(np.std(prior_win, ddof=1)) if prior_win.size >= 2 else 0.0
                eff_quiet = quiet_base if quiet_base > 0.0 else prior_mean20

                if eff_quiet <= 0.0 or vi <= 0.0:
                    prior_high = max(prior_high, hi)
                    prior_low = min(prior_low, li)
                    continue

                vol_impulse = vi / eff_quiet
                eff_bvr_base = (
                    min(prior_mean20, eff_quiet * 1.25) if prior_mean20 > 0.0 else eff_quiet
                )
                bar_vol_ratio_i = vi / max(1e-9, eff_bvr_base)
                vol_buildup_i = float(np.mean(vols[max(0, i - 4) : i + 1])) / eff_quiet
                if prior_std20 > 1e-6:
                    vol_z_i = (vi - prior_mean20) / prior_std20
                else:
                    vol_z_i = max(0.0, (vol_impulse - 1.0) * 2.0)
                if eff_bvr_base < prior_mean20 and vol_impulse >= float(min_impulse_ratio):
                    vol_z_i = max(vol_z_i, min(12.0, vol_impulse * 0.75))

                # Update clipped causal quiet baseline AFTER measuring impulse.
                clipped_v = min(vi, 2.0 * eff_quiet)
                quiet_base = 0.95 * eff_quiet + 0.05 * clipped_v

                sess_move_pct = (ci / max(1e-6, session_open) - 1.0) * 100.0
                local_move_3 = (ci / max(1e-6, float(closes[max(0, i - 3)])) - 1.0) * 100.0
                local_move_1 = (ci / max(1e-6, prev_c) - 1.0) * 100.0
                if abs(sess_move_pct) <= 12.0:
                    eff_move_pct = sess_move_pct
                elif 1.0 <= abs(local_move_3) <= 12.0:
                    eff_move_pct = local_move_3
                elif 1.0 <= abs(local_move_1) <= 12.0:
                    eff_move_pct = local_move_1
                else:
                    cand_mv = local_move_3 if abs(local_move_3) >= 1.0 else sess_move_pct
                    eff_move_pct = max(-12.0, min(12.0, cand_mv))

                # Check causal higher-timeframe interval availability & directional agreement.
                closed_iv_cnt = 0
                higher_agree = 0
                higher_avail = 0
                is_long = sess_move_pct >= 0.0
                for iv_name, tc_vec in ctx_close_ts.items():
                    pos_iv = int(np.searchsorted(tc_vec, tci, side="right")) - 1
                    if pos_iv >= 0:
                        closed_iv_cnt += 1
                        if iv_name != trig_iv:
                            higher_avail += 1
                            iv_o = float(ctx_open[iv_name][pos_iv])
                            iv_c = float(ctx_close[iv_name][pos_iv])
                            if (is_long and (iv_c >= iv_o or iv_c >= vwap_i)) or (
                                not is_long and (iv_c <= iv_o or iv_c <= vwap_i)
                            ):
                                higher_agree += 1

                intervals_avail_i = min(5, max(1, closed_iv_cnt))

                # 5 causal MTF alignment layers (0..5 matching M3 le=5 contract).
                layer1 = (
                    ((ci >= oi or ci >= prev_c) and ci >= vwap_i)
                    if is_long
                    else ((ci <= oi or ci <= prev_c) and ci <= vwap_i)
                ) and (vol_impulse >= float(min_impulse_ratio))
                layer2 = (ema5 >= ema13) if is_long else (ema5 <= ema13)
                if higher_avail > 0:
                    layer3 = higher_agree >= max(1, (higher_avail + 1) // 2)
                else:
                    c_lag5 = float(closes[max(0, i - 5)])
                    layer3 = (ci > c_lag5) if is_long else (ci < c_lag5)
                layer4 = abs(sess_move_pct) >= float(min_move_pct) and (
                    (ci >= session_open) if is_long else (ci <= session_open)
                )
                layer5 = (vol_impulse >= float(min_impulse_ratio)) and (
                    (hi >= prior_high or ci >= prior_high or bar_vol_ratio_i >= 2.5)
                    if is_long
                    else (li <= prior_low or ci <= prior_low or bar_vol_ratio_i >= 2.5)
                )
                mtf_align_cnt = int(layer1) + int(layer2) + int(layer3) + int(layer4) + int(layer5)

                # Track climax reconcile count causally (no future peek).
                rng_i = hi - li
                if rng_i > 0.0 and bar_vol_ratio_i >= 3.5:
                    wick_u = (hi - max(oi, ci)) / rng_i
                    wick_l = (min(oi, ci) - li) / rng_i
                    ext_vw = abs(ci - vwap_i) / max(1e-6, vwap_i)
                    if ext_vw >= 2.0 * natr_i and max(wick_u, wick_l) >= 0.35:
                        reconcile_events += 1

                qualifies = (
                    vol_impulse >= float(min_impulse_ratio)
                    and abs(sess_move_pct) >= float(min_move_pct)
                    and abs(eff_move_pct) >= float(min_move_pct)
                    and mtf_align_cnt >= 3
                )
                if not qualifies:
                    prior_high = max(prior_high, hi)
                    prior_low = min(prior_low, li)
                    if not critical_fired:
                        pre_critical_high = max(pre_critical_high, hi)
                        pre_critical_low = min(pre_critical_low, li)
                    continue

                if prior_20d_f is not None:
                    at_or_above_critical = (
                        (hi >= prior_20d_f or ci >= prior_20d_f)
                        if is_long
                        else (li <= prior_20d_f or ci <= prior_20d_f)
                    )
                else:
                    at_or_above_critical = early_fired and (
                        (ci > pre_critical_high and abs(sess_move_pct) >= 12.0)
                        if is_long
                        else (ci < pre_critical_low and abs(sess_move_pct) >= 12.0)
                    )

                stage: (
                    Literal["EARLY_IGNITION", "CRITICAL_BREAKOUT", "POST_CRITICAL_CONTINUATION"]
                    | None
                ) = None
                upper_wick_i = _bar_upper_wick_frac(oi, hi, li, ci)
                vwap_dist_natr_i = (ci - vwap_i) / max(natr_i * ci, 1e-9)
                early_hygiene_ok = (
                    (not eff_early_hygiene)
                    or (not is_long)
                    or (vwap_dist_natr_i <= 2.0 and upper_wick_i <= 0.35)
                )
                if not early_fired and not at_or_above_critical:
                    if early_hygiene_ok:
                        stage = "EARLY_IGNITION"
                        early_fired = True
                        pre_critical_high = max(pre_critical_high, hi)
                        pre_critical_low = min(pre_critical_low, li)
                elif not critical_fired and at_or_above_critical:
                    stage = "CRITICAL_BREAKOUT"
                    critical_fired = True
                elif (
                    critical_fired
                    and continuation_count < 3
                    and (i - last_sig_idx) >= 4
                    and ((ci > last_sig_close) if is_long else (ci < last_sig_close))
                ):
                    stage = "POST_CRITICAL_CONTINUATION"
                    continuation_count += 1

                prior_high = max(prior_high, hi)
                prior_low = min(prior_low, li)
                if stage is None:
                    continue

                last_sig_idx = i
                last_sig_close = ci

                sess_raw = str(raw_sess[i]).strip().upper() if has_sess and raw_sess[i] else ""
                if sess_raw not in ("PRE_MARKET", "RTH", "AFTER_HOURS", "OVERNIGHT", "CLOSED"):
                    sess_raw = _classify_session_from_ns(ti)
                sess_lit: Literal["PRE_MARKET", "RTH", "AFTER_HOURS", "OVERNIGHT", "CLOSED"] = (
                    "PRE_MARKET"
                    if sess_raw == "PRE_MARKET"
                    else (
                        "RTH"
                        if sess_raw == "RTH"
                        else (
                            "AFTER_HOURS"
                            if sess_raw == "AFTER_HOURS"
                            else ("OVERNIGHT" if sess_raw == "OVERNIGHT" else "CLOSED")
                        )
                    )
                )

                # Causal Empirical-Bayes rates from completed prior probes only.
                if completed_total > 0:
                    w_eb = completed_total / (completed_total + 15.0)
                    h1_rate = w_eb * (completed_1r / completed_total) + (1.0 - w_eb) * 0.38
                    h2_rate = w_eb * (completed_2r / completed_total) + (1.0 - w_eb) * 0.22
                    surv_rate = w_eb * (completed_surv / completed_total) + (1.0 - w_eb) * 0.45
                else:
                    h1_rate, h2_rate, surv_rate = 0.38, 0.22, 0.45

                n_ign_now = len(sym_signals) + 1
                sess_rvol_i = cum_v / max(1e-9, eff_quiet * max(1, session_bars))
                tod_rvol_i = min(100.0, max(sess_rvol_i, vol_impulse * 0.5))
                trig_lit: Literal["1s", "5s", "15s", "30s", "1m"] = trig_iv  # type: ignore[assignment]

                vel_pair: list[float] = []
                for window_ns in (15_000_000_000, 300_000_000_000):
                    j_w = int(np.searchsorted(tc_arr, tci - window_ns, side="right")) - 1
                    if day_start_idx <= j_w < i:
                        base_px = float(closes[j_w])
                        elapsed_ns = tci - int(tc_arr[j_w])
                    else:
                        base_px = session_open
                        elapsed_ns = tci - int(ts_arr[day_start_idx])
                    elapsed_min = max(elapsed_ns, 1) / 60_000_000_000
                    vel_pair.append(((ci / max(1e-9, base_px)) - 1.0) * 100.0 / elapsed_min)
                vel_15s, vel_5m = vel_pair
                fe_i = _finite_or_none(fe_arr[i])
                chop_i = _finite_or_none(chop_arr[i])
                tsmom_aligned_i: bool | None = None
                if "1D" in ctx_close_ts:
                    pos_d = int(np.searchsorted(ctx_close_ts["1D"], tci, side="right")) - 1
                    if pos_d >= 20 and float(ctx_close["1D"][pos_d - 20]) > 0.0:
                        d_ret = float(ctx_close["1D"][pos_d]) / float(ctx_close["1D"][pos_d - 20])
                        tsmom_aligned_i = (d_ret > 1.0) if is_long else (d_ret < 1.0)
                pps_i = compute_potential_priority_score(
                    vel_15s_per_min=vel_15s if is_long else -vel_15s,
                    vel_5m_per_min=vel_5m if is_long else -vel_5m,
                    mtf_alignment_count=mtf_align_cnt,
                    intervals_available_count=intervals_avail_i,
                    choppiness_index=chop_i,
                    tsmom_20d_aligned=tsmom_aligned_i,
                    macro_aligned=(eff_macro == 1) if is_long else (eff_macro == -1),
                    upper_wick_frac=upper_wick_i,
                    fire_num=n_ign_now - 1,
                )
                side_lit: Literal["LONG", "SHORT"] = "LONG" if is_long else "SHORT"
                as_of_d_str = (
                    datetime.fromtimestamp(tci / 1_000_000_000, tz=UTC)
                    .astimezone(_NY_TZ)
                    .date()
                    .isoformat()
                )
                eff_iv_cov = intervals_avail_i
                eff_mtf_cnt = mtf_align_cnt

                sig = EarlySecondBreakingPointSignal(
                    symbol=sym_u,
                    side=side_lit,
                    session=sess_lit,
                    trigger_interval=trig_lit,
                    breaking_point_stage=stage,
                    volume_impulse_ratio=Decimal(f"{vol_impulse:.4f}").quantize(
                        q4, rounding=ROUND_HALF_UP
                    ),
                    mtf_alignment_count=eff_mtf_cnt,
                    intervals_available_count=eff_iv_cov,
                    n_ignition_events=n_ign_now,
                    n_reconcile_events=reconcile_events,
                    hit_1r_rate=Decimal(f"{min(1.0, max(0.0, h1_rate)):.4f}"),
                    hit_2r_rate=Decimal(f"{min(1.0, max(0.0, h2_rate)):.4f}"),
                    stop_survival_rate=Decimal(f"{min(1.0, max(0.0, surv_rate)):.4f}"),
                    rule612_boundary_crossed=rule612_crossed_i,
                    fundamental_quality=fund_prof,
                    liquidity_quality=liq_prof,
                    natr_pct=Decimal(f"{natr_i:.6f}"),
                    tod_rvol=Decimal(f"{tod_rvol_i:.4f}"),
                    bar_vol_ratio=Decimal(f"{bar_vol_ratio_i:.4f}"),
                    vol_buildup_ratio=Decimal(f"{max(0.0, vol_buildup_i):.4f}"),
                    vol_zscore=Decimal(f"{vol_z_i:.4f}"),
                    move_from_open_pct=Decimal(f"{eff_move_pct:.4f}"),
                    session_count=sess_cnt,
                    macro_regime=eff_macro,
                    crash_detected=bool(crash_detected),
                    stress_vix_level=(
                        Decimal(f"{float(stress_vix_level):.4f}")
                        if stress_vix_level is not None
                        else None
                    ),
                    research_conviction_score=Decimal("75.00"),
                    prewall_cutoff_date=prewall_cutoff_date,
                    as_of_ns=tci,
                    as_of_date=as_of_d_str,
                    enforce_prewall=bool(enforce_prewall),
                    potential_priority_score=round(pps_i, 4),
                    choppiness_index=chop_i,
                    fractal_efficiency=fe_i,
                    tsmom_20d_aligned=tsmom_aligned_i,
                    vel_15s_per_min=round(vel_15s, 6),
                    vel_5m_per_min=round(vel_5m, 6),
                    velocity_accelerating=_velocity_accelerating(vel_15s, vel_5m, is_long=is_long),
                    vwap_dist_natr=round(vwap_dist_natr_i, 6),
                    upper_wick_frac=round(min(1.0, upper_wick_i), 6),
                )
                sym_signals.append(sig)
                active_probes.append(
                    {
                        "idx": i,
                        "sign": 1 if is_long else -1,
                        "entry": ci,
                        "stop": ci * (0.98 if is_long else 1.02),
                        "hit_1r": False,
                        "hit_2r": False,
                    }
                )

            if sym_signals:
                all_signals.extend(sym_signals)
                break

    return all_signals


def _assert_forward_window_sealed(
    *,
    sig_close_ns: int,
    label_end_ns: int,
    label_end_day: date,
    close_cutoff_ns: int,
    cutoff_date: date,
) -> None:
    """Fail closed if a forward simulator call could observe any bar beyond the sealed window."""
    if sig_close_ns > close_cutoff_ns:
        raise PreWallViolationError(
            f"Signal bar close {sig_close_ns} exceeds sealed close cutoff {close_cutoff_ns}"
        )
    if label_end_ns > close_cutoff_ns or label_end_ns > DISCOVERY_WALL_UTC_NS:
        raise PreWallViolationError(
            f"Forward label_end_ns {label_end_ns} exceeds sealed close cutoff {close_cutoff_ns}"
        )
    if label_end_ns <= sig_close_ns:
        raise PreWallViolationError(
            f"Forward label_end_ns {label_end_ns} must be strictly after signal {sig_close_ns}"
        )
    if label_end_day > cutoff_date:
        raise PreWallViolationError(
            f"Forward label_end_day {label_end_day} exceeds sealed cutoff date {cutoff_date}"
        )


def evaluate_symbol_mtf_volume_playback(
    bars_1m: pl.DataFrame,
    *,
    symbol: str,
    prewall_cutoff_date: str = "2026-10-15",
    min_early_vol_ratio: float = 3.5,
    premarket_min_vol_ratio: float = 3.0,
    climax_vol_ratio: float = 3.5,
    min_wick_rejection: float = 0.35,
    min_extension_natr: float = 2.0,
    k_prior: float = 15.0,
    min_events_for_full_credibility: int = 8,
    fail_closed_postwall: bool = True,
    observational_only: bool = False,
    mtf_sync_df: pl.DataFrame | None = None,
    trades_df: pl.DataFrame | None = None,
    emit_early_second_signals: bool = False,
    prior_20d_high: float | None = None,
    return_events: bool = False,
    fit_end_date: str = FIT_END_ISO,
    allow_holdout_events: bool = False,
    on_canonical_bars: Callable[[pl.DataFrame], None] | None = None,
) -> dict[str, Any]:
    """Evaluate causal Polars MTF (1m/5m/15m/1h/1D) ignition & climax-reconcile playback."""
    from tier0_sota.conviction import (
        PLAYBACK_PRIOR_HIT_1R,
        PLAYBACK_PRIOR_RECONCILE,
        PLAYBACK_PRIOR_STOP_SURVIVAL,
    )

    eff_close_cutoff_ns: int | None = None
    eff_event_cutoff_d: date | None = None
    if return_events:
        if observational_only or not fail_closed_postwall:
            raise PreWallViolationError(
                "return_events=True refuses observational_only=True or fail_closed_postwall=False"
            )
        cutoff_d_req = assert_pre_wall_date(prewall_cutoff_date)
        fit_d = assert_pre_wall_date(fit_end_date)
        if not allow_holdout_events:
            if fit_d > FIT_END_DATE:
                raise PreWallViolationError(
                    f"FIT event export refuses fit_end_date={fit_d} > {FIT_END_ISO}"
                )
            eff_event_cutoff_d = min(cutoff_d_req, fit_d)
            eff_close_cutoff_ns = min(
                et_session_end_close_ns(eff_event_cutoff_d),
                FIT_END_CLOSE_UTC_NS,
                DISCOVERY_WALL_UTC_NS,
            )
        else:
            eff_event_cutoff_d = cutoff_d_req
            eff_close_cutoff_ns = min(
                et_session_end_close_ns(eff_event_cutoff_d),
                DISCOVERY_WALL_UTC_NS,
            )

    norm, cutoff_d = _normalize_mtf_playback_bars(
        bars_1m,
        symbol=symbol,
        prewall_cutoff_date=prewall_cutoff_date,
        fail_closed_postwall=fail_closed_postwall,
        observational_only=observational_only,
        max_close_ns=eff_close_cutoff_ns,
    )
    if on_canonical_bars is not None:
        on_canonical_bars(norm)
    mtf_df, intervals_available_count, intervals_available_session_median = (
        _attach_causal_mtf_intervals(norm)
    )
    feat = _add_causal_playback_features(mtf_df)

    opens = feat["o"].to_numpy().astype(float)
    highs = feat["h"].to_numpy().astype(float)
    lows = feat["l"].to_numpy().astype(float)
    closes = feat["c"].to_numpy().astype(float)
    vwaps = feat["vwap"].to_numpy().astype(float)
    ema5_1m = feat["ema5_1m"].to_numpy().astype(float)
    ema5_5m = feat["ema5_5m"].fill_null(feat["ema5_1m"]).to_numpy().astype(float)
    natrs = feat["natr_frac"].to_numpy().astype(float)
    bvrs = feat["bar_vol_ratio"].to_numpy().astype(float)
    vzs = feat["vol_zscore"].to_numpy().astype(float)
    tod_rvols = feat["eff_tod_rvol"].to_numpy().astype(float)
    mfos = feat["move_from_open_pct"].to_numpy().astype(float)
    mtf_votes = feat["mtf_1m_1h"].to_numpy().astype(int)
    close_ms = feat["close_m"].to_numpy().astype(int)
    sess_list = feat["sess"].to_list()
    day_list = feat["ny_day"].to_list()

    n = feat.height
    day_end_idx: dict[Any, int] = {}
    for idx, d_val in enumerate(day_list):
        day_end_idx[d_val] = idx + 1

    sym_u = str(symbol).strip().upper()
    t_close_arr: np.ndarray | None = None
    close_day_list: list[date] = []
    close_day_end_idx: dict[date, int] = {}
    window_end_excl = n
    events: list[PlaybackEventRecord] = []
    if return_events:
        if eff_close_cutoff_ns is None or eff_event_cutoff_d is None:
            raise RuntimeError("Event export cutoff bounds must be initialized")
        t_close_arr = feat["t_close_ns"].to_numpy().astype(np.int64)
        close_day_list = feat["ny_close_day"].to_list()
        for idx, cd_val in enumerate(close_day_list):
            close_day_end_idx[cd_val] = idx + 1
        window_end_excl = int(np.searchsorted(t_close_arr, eff_close_cutoff_ns, side="right"))

    ign_mfes: list[float] = []
    ign_survivals: list[bool] = []
    ign_sides = np.zeros(n, dtype=np.int64)
    pm_ign_count = 0
    early_rth_ign_count = 0
    last_ign_idx = -100

    rec_mfes: list[float] = []
    rec_hits: list[bool] = []
    rec_sides = np.zeros(n, dtype=np.int64)
    last_rec_idx = -100

    for i in range(n):
        d_i = day_list[i]
        d_end = day_end_idx[d_i]
        if return_events:
            d_end = min(d_end, close_day_end_idx[close_day_list[i]], window_end_excl)
        if i + 1 >= d_end:
            continue

        sess_i = str(sess_list[i])
        cm_i = int(close_ms[i])
        mfo_abs = abs(float(mfos[i]))
        bvr_i = float(bvrs[i])
        tod_i = float(tod_rvols[i])
        mtf_i = int(mtf_votes[i])
        stop_pct_i = 0.0150 if sess_i == "PRE_MARKET" else 0.0200

        # 1. Early-stage extreme-volume ignition (PRE_MARKET or EARLY_RTH 09:30-10:30 ET)
        pm_ign = (
            sess_i == "PRE_MARKET"
            and (bvr_i >= float(premarket_min_vol_ratio) or tod_i >= 2.0)
            and mfo_abs >= 1.5
            and mtf_i >= 3
        )
        early_rth_ign = (
            sess_i == "RTH"
            and 570 < cm_i <= 630
            and ((tod_i >= 1.5 and bvr_i >= float(min_early_vol_ratio)) or tod_i >= 2.0)
            and mfo_abs >= 1.5
            and mtf_i >= 3
        )
        if (pm_ign or early_rth_ign) and (i - last_ign_idx >= 5):
            side_sign = 1 if mfos[i] >= 0.0 else -1
            if return_events:
                if t_close_arr is None or eff_close_cutoff_ns is None or eff_event_cutoff_d is None:
                    raise RuntimeError("Event export state uninitialized before ignition simulator")
                ign_sig_close_ns = int(t_close_arr[i])
                ign_lbl_end_ns = int(t_close_arr[d_end - 1])
                _assert_forward_window_sealed(
                    sig_close_ns=ign_sig_close_ns,
                    label_end_ns=ign_lbl_end_ns,
                    label_end_day=close_day_list[d_end - 1],
                    close_cutoff_ns=eff_close_cutoff_ns,
                    cutoff_date=eff_event_cutoff_d,
                )
            mfe_r, survived = _simulate_causal_forward_mfe(
                start_idx=i,
                end_idx_excl=d_end,
                entry_px=float(closes[i]),
                side_sign=side_sign,
                stop_pct=stop_pct_i,
                highs=highs,
                lows=lows,
            )
            ign_mfes.append(mfe_r)
            ign_survivals.append(survived)
            ign_sides[i] = side_sign
            if return_events and t_close_arr is not None:
                ign_dir: Literal["LONG", "SHORT"] = "LONG" if side_sign > 0 else "SHORT"
                ign_day = close_day_list[i]
                ign_sig_close_ns = int(t_close_arr[i])
                events.append(
                    {
                        "event_id": compute_playback_event_id(
                            sym_u, "IGNITION", ign_dir, ign_sig_close_ns
                        ),
                        "symbol": sym_u,
                        "event_kind": "IGNITION",
                        "direction": ign_dir,
                        "session": _coerce_playback_session(sess_i),
                        "trade_date": ign_day,
                        "signal_bar_close_ns": ign_sig_close_ns,
                        "label_end_ns": int(t_close_arr[d_end - 1]),
                        "entry_price": float(closes[i]),
                        "stop_frac": float(stop_pct_i),
                        "hit_1r": bool(mfe_r >= 1.0),
                        "hit_2r": bool(mfe_r >= 2.0),
                        "survived": bool(survived),
                        "mfe_r": float(mfe_r),
                        "reversal_hit": None,
                        "label_truncated_at_wall": bool(ign_day == MAX_PREWALL_DATE),
                    }
                )
            if pm_ign:
                pm_ign_count += 1
            else:
                early_rth_ign_count += 1
            last_ign_idx = i

        # 2. Extreme-volume climax reconcile-point detection (0-3 bars confirm)
        if (i - last_rec_idx >= 5) and bvr_i >= float(climax_vol_ratio):
            oi, hi, li, ci = float(opens[i]), float(highs[i]), float(lows[i]), float(closes[i])
            rng = hi - li
            vw_i = max(1e-6, float(vwaps[i]))
            natr_i = float(natrs[i])
            if rng > 0.0:
                ext_bull = (hi - vw_i) / vw_i
                ext_bear = (vw_i - li) / vw_i
                upper_wick = (hi - max(oi, ci)) / rng
                lower_wick = (min(oi, ci) - li) / rng
                ext_req_natr = float(min_extension_natr) * natr_i
                ext_req_2r = 2.0 * stop_pct_i

                bull_climax = (
                    ext_bull >= ext_req_natr or ext_bull >= ext_req_2r
                ) and upper_wick >= float(min_wick_rejection)
                bear_climax = (
                    ext_bear >= ext_req_natr or ext_bear >= ext_req_2r
                ) and lower_wick >= float(min_wick_rejection)
                rev_sign = -1 if bull_climax else (1 if bear_climax else 0)
                if rev_sign != 0:
                    max_off = min(3, (d_end - 1) - i)
                    brk_idx: int | None = None
                    for off in range(0, max_off + 1):
                        k = i + off
                        ck = float(closes[k])
                        ok = float(opens[k])
                        vw_k = float(vwaps[k])
                        e1_k = float(ema5_1m[k])
                        e5_k = float(ema5_5m[k])
                        if rev_sign == -1:
                            reconcile_brk = (ck < ok or ck < ci) and (
                                (off > 0 and ck < li) or ck < e1_k or ck < e5_k or ck < vw_k
                            )
                        else:
                            reconcile_brk = (ck > ok or ck > ci) and (
                                (off > 0 and ck > hi) or ck > e1_k or ck > e5_k or ck > vw_k
                            )
                        if reconcile_brk and (k + 1 < d_end):
                            brk_idx = k
                            break
                    if brk_idx is not None:
                        brk_sess = str(sess_list[brk_idx])
                        brk_stop_pct = 0.0150 if brk_sess == "PRE_MARKET" else 0.0200
                        if return_events:
                            if (
                                t_close_arr is None
                                or eff_close_cutoff_ns is None
                                or eff_event_cutoff_d is None
                            ):
                                raise RuntimeError(
                                    "Event export state uninitialized before reversal simulator"
                                )
                            rec_sig_close_ns = int(t_close_arr[brk_idx])
                            rec_lbl_end_ns = int(t_close_arr[d_end - 1])
                            _assert_forward_window_sealed(
                                sig_close_ns=rec_sig_close_ns,
                                label_end_ns=rec_lbl_end_ns,
                                label_end_day=close_day_list[d_end - 1],
                                close_cutoff_ns=eff_close_cutoff_ns,
                                cutoff_date=eff_event_cutoff_d,
                            )
                        rec_mfe, _ = _simulate_causal_forward_mfe(
                            start_idx=brk_idx,
                            end_idx_excl=d_end,
                            entry_px=float(closes[brk_idx]),
                            side_sign=rev_sign,
                            stop_pct=brk_stop_pct,
                            highs=highs,
                            lows=lows,
                        )
                        rec_hit = rec_mfe >= 1.0
                        rec_mfes.append(rec_mfe)
                        rec_hits.append(rec_hit)
                        rec_sides[brk_idx] = rev_sign
                        if return_events and t_close_arr is not None:
                            rec_dir: Literal["LONG", "SHORT"] = "LONG" if rev_sign > 0 else "SHORT"
                            rec_day = close_day_list[brk_idx]
                            rec_sig_close_ns = int(t_close_arr[brk_idx])
                            events.append(
                                {
                                    "event_id": compute_playback_event_id(
                                        sym_u, "REVERSAL", rec_dir, rec_sig_close_ns
                                    ),
                                    "symbol": sym_u,
                                    "event_kind": "REVERSAL",
                                    "direction": rec_dir,
                                    "session": _coerce_playback_session(brk_sess),
                                    "trade_date": rec_day,
                                    "signal_bar_close_ns": rec_sig_close_ns,
                                    "label_end_ns": int(t_close_arr[d_end - 1]),
                                    "entry_price": float(closes[brk_idx]),
                                    "stop_frac": float(brk_stop_pct),
                                    "hit_1r": None,
                                    "hit_2r": None,
                                    "survived": None,
                                    "mfe_r": None,
                                    "reversal_hit": bool(rec_hit),
                                    "label_truncated_at_wall": bool(rec_day == MAX_PREWALL_DATE),
                                }
                            )
                        last_rec_idx = brk_idx

    # An entry at any minute: as the ignition, but without its volume, 1.5% move and 5-minute gap;
    # for the reversal, back towards VWAP (a few reversals start after the price has crossed it).
    early = feat["sess"].is_in(["PRE_MARKET", "RTH"]).to_numpy() & (close_ms <= 630)
    ign_any = np.where(early & (mtf_votes >= 3), np.where(mfos >= 0.0, 1, -1), 0)
    rec_any = np.where(closes >= vwaps, -1, 1)

    n_ign = len(ign_mfes)
    n_rec = len(rec_mfes)
    raw_hit_1r = sum(1 for m in ign_mfes if m >= 1.0) / n_ign if n_ign else 0.0
    raw_surv = sum(1 for s in ign_survivals if s) / n_ign if n_ign else 0.0
    raw_rec_hit = sum(1 for h in rec_hits if h) / n_rec if n_rec else 0.0

    k_eff = max(1.0, float(k_prior))
    w_ign = n_ign / (n_ign + k_eff)
    w_rec = n_rec / (n_rec + k_eff)
    shrunk_hit_1r = w_ign * raw_hit_1r + (1.0 - w_ign) * float(PLAYBACK_PRIOR_HIT_1R)
    shrunk_surv = w_ign * raw_surv + (1.0 - w_ign) * float(PLAYBACK_PRIOR_STOP_SURVIVAL)
    shrunk_rec = w_rec * raw_rec_hit + (1.0 - w_rec) * float(PLAYBACK_PRIOR_RECONCILE)

    playback_events_n = n_ign + n_rec
    mtf_cov = min(1.0, max(0.0, intervals_available_count / 5.0))
    n_days = len(day_end_idx)
    if (
        playback_events_n < 3
        or intervals_available_count < 2
        or (n_days < 10 and playback_events_n < 4)
    ):
        scarcity_tier = "ULTRA_SCARCE"
    elif playback_events_n < min_events_for_full_credibility or intervals_available_count < 3:
        scarcity_tier = "SCARCE"
    elif n_days >= 650 or playback_events_n >= 30:
        scarcity_tier = "RICH"
    else:
        scarcity_tier = "MID"

    scarcity_flag = bool(n_ign < min_events_for_full_credibility or intervals_available_count < 3)
    scarcity_mult = (
        1.0 if not scarcity_flag else max(0.25, n_ign / float(min_events_for_full_credibility))
    )
    playback_conf = min(
        1.0,
        max(
            0.0,
            (0.45 * shrunk_hit_1r + 0.30 * shrunk_surv + 0.25 * shrunk_rec)
            * (0.5 + 0.5 * mtf_cov)
            * scarcity_mult,
        ),
    )

    res: dict[str, Any] = {
        "symbol": str(symbol).strip().upper(),
        "prewall_cutoff_date": cutoff_d.isoformat(),
        "observed_days": n_days,
        "intervals_available_count": intervals_available_count,
        "intervals_available_session_median": intervals_available_session_median,
        "mtf_coverage_ratio": round(mtf_cov, 4),
        "n_ignition_events": n_ign,
        "n_reconcile_events": n_rec,
        "playback_events_n": playback_events_n,
        "scarcity_tier": scarcity_tier,
        "ignition_1r_hit_rate": round(raw_hit_1r, 4),
        "ignition_1r_decided_hit_rate": _decided_hit_rate(feat, ign_sides),
        "ignition_1r_decided_base_rate": _decided_hit_rate(feat, ign_any),
        "ignition_2r_hit_rate": (
            round(sum(1 for m in ign_mfes if m >= 2.0) / n_ign, 4) if n_ign else 0.0
        ),
        "ignition_3r_hit_rate": (
            round(sum(1 for m in ign_mfes if m >= 3.0) / n_ign, 4) if n_ign else 0.0
        ),
        "ignition_stop_survival_rate": round(raw_surv, 4),
        "reconcile_reversal_hit_rate": round(raw_rec_hit, 4),
        "reconcile_reversal_decided_hit_rate": _decided_hit_rate(feat, rec_sides),
        "reconcile_reversal_decided_base_rate": _decided_hit_rate(feat, rec_any),
        "shrunk_hit_1r_rate": round(shrunk_hit_1r, 4),
        "shrunk_rule612_survival_rate": round(shrunk_surv, 4),
        "shrunk_reconcile_hit_rate": round(shrunk_rec, 4),
        "playback_confidence": round(playback_conf, 4),
        "median_ignition_mfe_r": round(float(np.median(ign_mfes)), 4) if n_ign else 0.0,
        "median_reconcile_mfe_r": round(float(np.median(rec_mfes)), 4) if n_rec else 0.0,
        "premarket_ignition_events": pm_ign_count,
        "early_rth_ignition_events": early_rth_ign_count,
        "max_bar_vol_ratio": round(float(np.max(bvrs)), 4) if n else 0.0,
        "max_vol_zscore": round(float(np.max(vzs)), 4) if n else 0.0,
        "max_tod_rvol": round(float(np.max(tod_rvols)), 4) if n else 0.0,
        "scarcity_flag": scarcity_flag,
    }
    if emit_early_second_signals or mtf_sync_df is not None or trades_df is not None:
        if mtf_sync_df is not None:
            es_src = mtf_sync_df
        elif trades_df is not None:
            from tier0_sota.live.scanner import build_mtf_sync_frame

            es_src = build_mtf_sync_frame(
                trades_df,
                symbol=symbol,
                intervals=("1s", "5s", "15s", "1m", "5m", "15m", "1h", "1D"),
                enforce_prewall=fail_closed_postwall,
                source_kind="trades",
            )
        else:
            from tier0_sota.live.scanner import build_mtf_sync_frame

            es_src = build_mtf_sync_frame(
                bars_1m,
                symbol=symbol,
                intervals=("1m", "5m", "15m", "1h", "1D"),
                enforce_prewall=fail_closed_postwall,
                source_kind="bars",
            )
        es_sigs = detect_early_second_breaking_points(
            es_src,
            symbol=symbol,
            prior_20d_high=prior_20d_high,
            enforce_prewall=fail_closed_postwall,
            prewall_cutoff_date=cutoff_d.isoformat(),
        )
        res["early_second_signals"] = es_sigs
        res["n_early_second_signals"] = len(es_sigs)
        res["breaking_point_stages"] = [s.breaking_point_stage for s in es_sigs]
        res["trigger_interval"] = es_sigs[0].trigger_interval if es_sigs else None
        res["rule612_boundary_crossed"] = any(s.rule612_boundary_crossed for s in es_sigs)
    if return_events:
        res["events"] = events
    return res


_MTF_INTERVALS_AVAILABLE_COL = "_mtf_intervals_available"


def build_causal_mtf_playback_features(
    bars_1m: pl.DataFrame,
    *,
    symbol: str,
    prewall_cutoff_date: str = "2026-10-15",
    fail_closed_postwall: bool = True,
    observational_only: bool = False,
) -> pl.DataFrame:
    """Normalise 1m bars and attach the causal MTF intervals and playback features once.

    The frame is what ``evaluate_causal_decisive_reversal_state`` and
    ``evaluate_causal_mtf_mega_trend`` each used to build for themselves; pass it to both as
    ``precomputed_feat`` to build it once per symbol. It carries the number of available
    intervals in a constant column so nothing has to be recomputed from the bars.
    """
    norm, _ = _normalize_mtf_playback_bars(
        bars_1m,
        symbol=symbol,
        prewall_cutoff_date=prewall_cutoff_date,
        fail_closed_postwall=fail_closed_postwall,
        observational_only=observational_only,
    )
    mtf_df, intervals_avail, _ = _attach_causal_mtf_intervals(norm)
    return _add_causal_playback_features(mtf_df).with_columns(
        pl.lit(int(intervals_avail), dtype=pl.Int32).alias(_MTF_INTERVALS_AVAILABLE_COL)
    )


def _resolve_causal_mtf_playback_features(
    bars_1m: pl.DataFrame,
    precomputed_feat: pl.DataFrame | None,
    *,
    symbol: str,
    prewall_cutoff_date: str,
    fail_closed_postwall: bool,
    observational_only: bool,
) -> tuple[pl.DataFrame, int, date]:
    """Return (features, available intervals, cutoff date), building the features if not given.

    A supplied frame is held to the same symbol and the same pre-wall boundary as the call:
    features built as observational never pass for a fail-closed pre-wall evaluation.
    """
    if precomputed_feat is None:
        feat = build_causal_mtf_playback_features(
            bars_1m,
            symbol=symbol,
            prewall_cutoff_date=prewall_cutoff_date,
            fail_closed_postwall=fail_closed_postwall,
            observational_only=observational_only,
        )
    else:
        if not fail_closed_postwall and not observational_only:
            raise PreWallViolationError(
                "fail_closed_postwall=False requires explicit observational_only=True"
            )
        feat = precomputed_feat
        sym = str(symbol).strip().upper()
        if not sym:
            raise ValueError("symbol must be non-empty")
        missing = [
            col
            for col in ("symbol", "t_close_ns", _MTF_INTERVALS_AVAILABLE_COL)
            if col not in feat.columns
        ]
        if missing or feat.height == 0:
            raise ValueError(
                "precomputed_feat must come from build_causal_mtf_playback_features "
                f"(missing={missing}, rows={feat.height})"
            )
        if feat["symbol"].n_unique() != 1 or str(feat["symbol"][0]) != sym:
            raise ValueError(f"precomputed_feat was not built for symbol={sym!r}")
    cutoff_d = (
        assert_pre_wall_date(prewall_cutoff_date)
        if fail_closed_postwall
        else parse_iso_date(prewall_cutoff_date)
    )
    if precomputed_feat is not None and fail_closed_postwall:
        cutoff_ns = (
            int(
                datetime(
                    cutoff_d.year, cutoff_d.month, cutoff_d.day, 23, 59, 59, tzinfo=UTC
                ).timestamp()
            )
            * 1_000_000_000
            + 999_999_999
        )
        hard_wall = min(cutoff_ns, DISCOVERY_WALL_UTC_NS)
        max_close = feat.select(pl.col("t_close_ns").max()).item()
        if isinstance(max_close, int) and max_close > hard_wall:
            raise PreWallViolationError(
                f"Refused post-wall bar close t_close_ns={max_close} > wall={hard_wall}"
            )
    return feat, int(feat[_MTF_INTERVALS_AVAILABLE_COL][0]), cutoff_d


# Dense pairwise distances are k x k float64: 2048 subsequences is 32 MiB. Live intraday series
# (180 to 390 one-minute bars) use 0.25 to 1.2 MiB. Longer series go through exact row and
# column blocks whose distance block never exceeds 256 x 4096 float64 (8 MiB).
MAX_DENSE_LEFT_MP_SUBSEQUENCES: int = 2048
_LEFT_MP_CHUNK_ROWS: int = 256
_LEFT_MP_CHUNK_COLS: int = 4096
# Mirrors of stumpy 1.14.1 `config.STUMPY_EXCL_ZONE_DENOM` and `config.STUMPY_DENOM_THRESHOLD`.
_LEFT_MP_EXCL_ZONE_DENOM: int = 4
_LEFT_MP_DENOM_THRESHOLD: float = 1e-14


def _znorm_left_matrix_profile(
    series: Sequence[float] | np.ndarray,
    window: int,
    *,
    max_dense_subsequences: int = MAX_DENSE_LEFT_MP_SUBSEQUENCES,
) -> np.ndarray:
    """Left z-normalised matrix profile of ``series`` via ``scipy.spatial.distance.cdist``.

    Entry ``i`` is the smallest z-normalised Euclidean distance between subsequence ``i`` and
    every earlier subsequence ``j < i - excl`` with ``excl = ceil(window / 4)``, and ``inf``
    where no such neighbour exists (``i <= excl``). It follows the conventions of what
    ``stumpy.stumpi(series[:warm], m=window, egress=False)`` followed by one ``update`` per
    later point reports in ``left_P_`` (stumpy 1.14.1, numba 0.68.1, scipy 1.18.1):

    * a window is constant only when its max equals its min exactly
      (``stumpy.core._rolling_isconstant``); two constant windows are at distance ``0`` and a
      constant window is at ``sqrt(window)`` from any other;
    * for two non-constant windows the correlation denominator ``window * sd_i * sd_j`` is
      floored at ``1e-14`` (``STUMPY_DENOM_THRESHOLD``), so near-constant windows that are not
      exactly constant sit at about ``sqrt(2 * window)`` from each other;
    * a window containing ``NaN`` or ``Inf`` is at infinite distance from every window.

    The value is the exact distance, and stumpy's own value carries float cancellation
    noise, so the two are not equal in general. On the 2,400-series battery this was measured
    against (eight series shapes, lengths 24 to 239) they differed by at most ``3.2e-5``
    outside near-constant windows and by up to ``0.93`` where the denominator floor applies.
    No equivalence is claimed beyond that battery; ``_left_profile_discord_flag`` hands the
    series where the difference could decide the flag back to stumpy itself. Distances below
    ``1e-12`` are reported as ``0`` so identical shapes tie exactly.

    This replaces ``stumpy.stumpi`` on the per-symbol ranking path because its first call in
    a process compiles for about 30 s under Numba, and the live scanner is a fresh process on
    every run. stumpy's own on-disk Numba cache is not an option: ``stumpy/cache.py:14-17``
    states that caching is "purely for experimental purposes and should never be used or
    depended upon as it is not supported".

    Up to ``max_dense_subsequences`` subsequences one dense ``cdist`` is used (at most 32 MiB
    at the default 2048). Above that, exact row blocks of 256 against column blocks of 4096
    give the same minima with a distance block of at most 8 MiB.
    """
    from scipy.spatial.distance import cdist

    arr = np.asarray(series, dtype=float).reshape(-1)
    win = int(window)
    if win < 1:
        raise ValueError("window must be >= 1")
    n_sub = int(arr.size) - win + 1
    if n_sub < 1:
        raise ValueError("series is shorter than the window")

    subs = np.lib.stride_tricks.sliding_window_view(arr, win)
    finite: np.ndarray = np.asarray(np.isfinite(subs).all(axis=1), dtype=bool)
    safe = np.where(finite[:, None], subs, 0.0)
    is_const: np.ndarray = finite & np.asarray(safe.max(axis=1) == safe.min(axis=1), dtype=bool)
    centered = safe - safe.mean(axis=1, keepdims=True)
    sd = safe.std(axis=1)
    varying = finite & ~is_const
    scale = np.where(varying & (sd > 0.0), sd, 1.0)
    z = np.where(varying[:, None], centered / scale[:, None], 0.0)

    excl = int(math.ceil(win / _LEFT_MP_EXCL_ZONE_DENOM))
    const_other = math.sqrt(win)
    # The denominator window * sd_i * sd_j is floored only when sd_i * sd_j is below this; the
    # Gram matrix of a block is needed only if some pair of varying windows can get there.
    floor_sd = _LEFT_MP_DENOM_THRESHOLD / win
    sd_var = sd[varying]
    may_floor = bool(sd_var.size) and float(sd_var.min()) ** 2 < floor_sd

    def _block(r0: int, r1: int, c0: int, c1: int) -> np.ndarray:
        dist = cdist(z[r0:r1], z[c0:c1])
        if may_floor:
            floored = (
                (sd[r0:r1, None] * sd[None, c0:c1] < floor_sd)
                & varying[r0:r1, None]
                & varying[None, c0:c1]
            )
            if floored.any():
                gram = centered[r0:r1] @ centered[c0:c1].T
                rho = np.minimum(gram[floored] / _LEFT_MP_DENOM_THRESHOLD, 1.0)
                dist[floored] = np.sqrt(np.abs(2.0 * win * (1.0 - rho)))
        const_r = is_const[r0:r1]
        const_c = is_const[c0:c1]
        if const_r.any() or const_c.any():
            dist[const_r[:, None] ^ const_c[None, :]] = const_other
            dist[const_r[:, None] & const_c[None, :]] = 0.0
        dist[dist < 1e-12] = 0.0
        dist[~finite[r0:r1], :] = np.inf
        dist[:, ~finite[c0:c1]] = np.inf
        dist[np.arange(c0, c1)[None, :] >= np.arange(r0, r1)[:, None] - excl] = np.inf
        return dist.min(axis=1)

    if n_sub <= int(max_dense_subsequences):
        return _block(0, n_sub, 0, n_sub)
    out = np.full(n_sub, np.inf, dtype=float)
    for r0 in range(0, n_sub, _LEFT_MP_CHUNK_ROWS):
        r1 = min(n_sub, r0 + _LEFT_MP_CHUNK_ROWS)
        # Row i only has left neighbours below i - excl, so columns stop before r1 - excl.
        col_end = max(0, r1 - 1 - excl)
        for c0 in range(0, col_end, _LEFT_MP_CHUNK_COLS):
            c1 = min(col_end, c0 + _LEFT_MP_CHUNK_COLS)
            out[r0:r1] = np.minimum(out[r0:r1], _block(r0, r1, c0, c1))
    return out


# A tail distance this close to the warm-up threshold, or any non-constant window this flat,
# marks a series on which the fast flag is not shown to equal stumpy's.
_LEFT_MP_NEAR_TIE_ATOL: float = 1e-3
_LEFT_MP_NEAR_CONSTANT_SD: float = 1e-7


def _left_mp_equivalence_unproved(
    rets: np.ndarray, win_m: int, tail_vals: Sequence[float], mp_thr: float
) -> bool:
    """Whether the fast discord flag is not shown to equal stumpy's on this series.

    Decided from fast-path quantities only. Two zones are handed back to stumpy:

    * a near tie, where one of the tail distances is within ``1e-3`` of the warm-up
      threshold: stumpy's float cancellation noise can then decide its strict ``>``;
    * a near-constant window, one that is not exactly constant yet has a standard deviation
      of at most ``1e-7``: stumpy's ``1e-14`` denominator floor can apply there, and its
      warm-up pass then ranks neighbours by that noise.

    One tie needs no hand-back. A tail window that is exactly constant and sits at distance
    ``0`` has an earlier constant window; stumpy sets that squared distance to ``0`` by rule
    rather than by arithmetic, and ``0`` is never above a threshold of distances.
    """
    subs = np.lib.stride_tricks.sliding_window_view(rets, win_m)
    peak = subs.max(axis=1)
    trough = subs.min(axis=1)
    tail_constant = (peak == trough)[-len(tail_vals) :] if tail_vals else np.zeros(0, dtype=bool)
    for value, constant in zip(tail_vals, tail_constant, strict=True):
        if constant and value == 0.0:
            continue
        if math.isfinite(value) and abs(value - mp_thr) <= _LEFT_MP_NEAR_TIE_ATOL:
            return True
    return bool(np.any((peak > trough) & (subs.std(axis=1) <= _LEFT_MP_NEAR_CONSTANT_SD)))


def _stumpy_streaming_discord_flag(rets: np.ndarray, warmup_n: int, win_m: int) -> bool:
    """The discord flag from ``stumpy.stumpi`` itself: warm up, then stream the later points.

    The first call in a process compiles stumpy under Numba (tens of seconds).
    """
    import stumpy

    n = int(rets.size)
    mp_s = stumpy.stumpi(rets[:warmup_n], m=win_m, egress=False)
    mp_vals = mp_s.left_P_[np.isfinite(mp_s.left_P_)]
    mp_thr = float(np.quantile(mp_vals, 0.75)) if mp_vals.size else float("inf")
    hit = False
    for idx in range(warmup_n, n):
        mp_s.update(float(rets[idx]))
        last_p = float(mp_s.left_P_[-1])
        if idx >= n - 3 and math.isfinite(last_p) and last_p > mp_thr:
            hit = True
    return hit


def _left_profile_discord_flag(rets: np.ndarray, warmup_n: int, win_m: int) -> bool:
    """Whether one of the last three points is a left-matrix-profile discord.

    The flag is ``last_p > threshold`` (strict) for the left-profile value after any of the
    last three points, with the threshold at the 75th percentile of the warm-up profile. It is
    read from ``_znorm_left_matrix_profile`` without importing stumpy, except on a series
    ``_left_mp_equivalence_unproved`` marks: there ``stumpy.stumpi`` classifies, as before.

    On the 2,400-series battery this was measured against, the result equals the
    ``stumpy.stumpi`` flag on every series. That is a statement about that battery, not a
    proof for every input.
    """
    # The left profile is causal, so the warm-up prefix of the whole-series profile is the
    # warm-up profile, and entry idx - win_m + 1 is the value after point idx.
    n = int(rets.size)
    left_p = _znorm_left_matrix_profile(rets, win_m)
    warm_p = left_p[: warmup_n - win_m + 1]
    mp_vals = warm_p[np.isfinite(warm_p)]
    mp_thr = float(np.quantile(mp_vals, 0.75)) if mp_vals.size else float("inf")
    tail_vals = [float(left_p[idx - win_m + 1]) for idx in range(max(warmup_n, n - 3), n)]
    if _left_mp_equivalence_unproved(rets, win_m, tail_vals, mp_thr):
        return _stumpy_streaming_discord_flag(rets, warmup_n, win_m)
    return any(math.isfinite(v) and v > mp_thr for v in tail_vals)


def _compute_upstream_reversal_indicators(
    feat: pl.DataFrame,
    *,
    natr_fallback: float,
) -> dict[str, Any]:
    """Compute causal ml4t-engineer RSI/ROC/NATR plus river ADWIN, matrix-profile & skchange breaks.

    ``stumpy_anomaly`` keeps its name; it is the left-matrix-profile discord flag of
    ``_left_profile_discord_flag``, which needs no Numba compilation unless the series falls
    in a zone where the fast flag is not shown to equal stumpy's.
    """
    from ml4t.engineer import compute_features
    from river.drift import ADWIN

    n = feat.height
    closes = feat["c"].to_numpy().astype(float)
    rets = np.diff(np.log(np.maximum(closes, 1e-6)), prepend=np.log(max(closes[0], 1e-6)))

    rsi_val = 50.0
    roc_val = 0.0
    natr_ml4t_frac = natr_fallback
    if n >= 2:
        c = pl.col
        ohlcv = feat.select(
            pl.from_epoch("t_close_ns", time_unit="ns").alias("timestamp"),
            c("o").alias("open"),
            c("h").alias("high"),
            c("l").alias("low"),
            c("c").alias("close"),
            c("v").alias("volume"),
        )
        try:
            f_df = compute_features(
                ohlcv,
                ["roc", "rsi", "natr"],
                timestamp_col="timestamp",
                assume_sorted=True,
                calendar=None,
            )
            if isinstance(f_df, pl.DataFrame) and f_df.height > 0:
                last_row = f_df.tail(1).to_dicts()[0]
                if (raw_rsi := last_row.get("rsi")) is not None and math.isfinite(float(raw_rsi)):
                    rsi_val = float(raw_rsi)
                if (raw_roc := last_row.get("roc")) is not None and math.isfinite(float(raw_roc)):
                    roc_val = float(raw_roc)
                if (
                    (raw_natr := last_row.get("natr")) is not None
                    and math.isfinite(float(raw_natr))
                    and float(raw_natr) > 0.0
                ):
                    natr_ml4t_frac = max(1e-4, float(raw_natr) / 100.0)
        except (ValueError, TypeError, RuntimeError):
            pass

    adwin_drift = False
    if n >= 10:
        adwin = ADWIN(delta=0.01)
        for idx, r_val in enumerate(np.abs(rets).tolist()):
            adwin.update(float(r_val))
            if idx >= n - 3 and adwin.drift_detected:
                adwin_drift = True

    stumpy_anomaly = False
    if n >= 24 and float(np.std(rets)) > 1e-12:
        warmup_n = min(max(12, n // 2), n - 4)
        win_m = max(4, min(8, warmup_n // 3))
        if warmup_n > win_m + 2:
            stumpy_anomaly = _left_profile_discord_flag(rets, warmup_n, win_m)

    skchange_break = False
    if n >= 15 and float(np.std(rets)) > 1e-12:
        sk_res = detect_skchange_regime_anomalies(rets, min_segment_length=5, recent_window=4)
        skchange_break = bool(sk_res.get("latest_regime_break"))

    return {
        "rsi": round(rsi_val, 3),
        "roc": round(roc_val, 6),
        "natr_frac": max(natr_fallback, natr_ml4t_frac),
        "adwin_drift": adwin_drift,
        "stumpy_anomaly": stumpy_anomaly,
        "skchange_break": skchange_break,
    }


def evaluate_causal_decisive_reversal_state(
    bars_1m: pl.DataFrame,
    *,
    symbol: str,
    prewall_cutoff_date: str = "2026-10-15",
    fail_closed_postwall: bool = True,
    observational_only: bool = False,
    climax_vol_ratio: float = 3.5,
    climax_vol_zscore_min: float = 2.0,
    min_wick_rejection: float = 0.35,
    approaching_extension_natr: float = 1.5,
    decisive_extension_natr: float = 2.0,
    precomputed_feat: pl.DataFrame | None = None,
) -> dict[str, Any]:
    """Classify causal reversal stage: NONE, APPROACHING_REVERSAL_POINT, or AT_DECISIVE_REVERSAL.

    ``precomputed_feat`` is the frame of ``build_causal_mtf_playback_features`` for the same
    bars, symbol and pre-wall arguments; when given, ``bars_1m`` is not read again.
    """
    feat, intervals_avail, cutoff_d = _resolve_causal_mtf_playback_features(
        bars_1m,
        precomputed_feat,
        symbol=symbol,
        prewall_cutoff_date=prewall_cutoff_date,
        fail_closed_postwall=fail_closed_postwall,
        observational_only=observational_only,
    )
    n = feat.height

    opens = feat["o"].to_numpy().astype(float)
    highs = feat["h"].to_numpy().astype(float)
    lows = feat["l"].to_numpy().astype(float)
    closes = feat["c"].to_numpy().astype(float)
    vwaps = feat["vwap"].to_numpy().astype(float)
    avwaps = feat["avwap"].to_numpy().astype(float)
    ema5_1m = feat["ema5_1m"].to_numpy().astype(float)
    ema5_5m = feat["ema5_5m"].fill_null(feat["ema5_1m"]).to_numpy().astype(float)
    natrs = feat["natr_frac"].to_numpy().astype(float)
    bvrs = feat["bar_vol_ratio"].to_numpy().astype(float)
    vzs = feat["vol_zscore"].to_numpy().astype(float)
    tod_rvols = feat["eff_tod_rvol"].to_numpy().astype(float)
    clvs = feat["clv"].to_numpy().astype(float)
    cvds = feat["cvd"].to_numpy().astype(float)
    sess_last = str(feat["sess"].to_list()[-1])

    up = _compute_upstream_reversal_indicators(feat, natr_fallback=float(natrs[-1]))
    natr_eff = max(1e-4, float(up["natr_frac"]))
    stop_cap = (
        0.0150
        if sess_last in {"PRE_MARKET", "AFTER_HOURS"}
        else (0.0100 if sess_last == "CLOSED" else 0.0200)
    )

    ci = float(closes[-1])
    vw_i = max(1e-6, float(vwaps[-1]))
    avw_i = max(1e-6, float(avwaps[-1]))
    e1_i = float(ema5_1m[-1])
    e5_i = float(ema5_5m[-1])

    vwap_dist_natr = (ci - vw_i) / max(vw_i * natr_eff, 1e-6)
    avwap_dist_natr = (ci - avw_i) / max(avw_i * natr_eff, 1e-6)
    vwap_dist_r = (ci - vw_i) / max(vw_i * stop_cap, 1e-6)

    recent_start = max(0, n - 4)
    recent_hi = float(np.max(highs[recent_start:n]))
    recent_lo = float(np.min(lows[recent_start:n]))
    ext_up_natr = (recent_hi - vw_i) / max(vw_i * natr_eff, 1e-6)
    ext_dn_natr = (vw_i - recent_lo) / max(vw_i * natr_eff, 1e-6)
    ext_up_r = (recent_hi - vw_i) / max(vw_i * stop_cap, 1e-6)
    ext_dn_r = (vw_i - recent_lo) / max(vw_i * stop_cap, 1e-6)

    if abs(vwap_dist_natr) < 0.25 and max(ext_up_natr, ext_dn_natr) < approaching_extension_natr:
        rev_dir = "NEUTRAL"
        ext_natr = max(abs(vwap_dist_natr), ext_up_natr, ext_dn_natr)
        ext_r = max(abs(vwap_dist_r), ext_up_r, ext_dn_r)
    elif vwap_dist_natr >= 0.0 or ext_up_natr >= ext_dn_natr:
        rev_dir = "SHORT"
        ext_natr = max(vwap_dist_natr, ext_up_natr)
        ext_r = max(vwap_dist_r, ext_up_r)
    else:
        rev_dir = "LONG"
        ext_natr = max(-vwap_dist_natr, ext_dn_natr)
        ext_r = max(-vwap_dist_r, ext_dn_r)

    max_bvr = float(np.max(bvrs[recent_start:n]))
    max_vz = float(np.max(vzs[recent_start:n]))
    max_tod = float(np.max(tod_rvols[recent_start:n]))

    wick_ratios: list[float] = []
    climax_bars: list[int] = []
    for k in range(recent_start, n):
        ok, hk, lk, ck = float(opens[k]), float(highs[k]), float(lows[k]), float(closes[k])
        rng_k = max(1e-9, hk - lk)
        if rev_dir == "SHORT":
            w_k = (hk - max(ok, ck)) / rng_k
        elif rev_dir == "LONG":
            w_k = (min(ok, ck) - lk) / rng_k
        else:
            w_k = max((hk - max(ok, ck)) / rng_k, (min(ok, ck) - lk) / rng_k)
        wick_ratios.append(w_k)
        if float(bvrs[k]) >= float(climax_vol_ratio) or float(vzs[k]) >= float(
            climax_vol_zscore_min
        ):
            climax_bars.append(k)

    wick_rej = max(wick_ratios) if wick_ratios else 0.0
    clv_last = float(clvs[-1])

    lookback_start = max(0, n - 12)
    cvd_div = False
    if n - lookback_start >= 6:
        mid = lookback_start + (n - lookback_start) // 2
        if rev_dir == "SHORT":
            px_new_hi = float(np.max(highs[mid:n])) >= float(np.max(highs[lookback_start:mid]))
            cvd_lower = float(np.max(cvds[mid:n])) < float(np.max(cvds[lookback_start:mid]))
            cvd_slope_dn = float(cvds[-1]) < float(cvds[max(0, n - 3)])
            cvd_div = bool((px_new_hi and cvd_lower) or (clv_last < -0.15 and cvd_slope_dn))
        elif rev_dir == "LONG":
            px_new_lo = float(np.min(lows[mid:n])) <= float(np.min(lows[lookback_start:mid]))
            cvd_higher = float(np.min(cvds[mid:n])) > float(np.min(cvds[lookback_start:mid]))
            cvd_slope_up = float(cvds[-1]) > float(cvds[max(0, n - 3)])
            cvd_div = bool((px_new_lo and cvd_higher) or (clv_last > 0.15 and cvd_slope_up))

    rsi_val = float(up["rsi"])
    rsi_extreme = (rev_dir == "SHORT" and rsi_val >= 68.0) or (
        rev_dir == "LONG" and rsi_val <= 32.0
    )

    if rev_dir == "SHORT":
        half_retrace = 0.5 * (vw_i + recent_hi)
        climax_ref = float(lows[climax_bars[-1]]) if climax_bars else e1_i
        reconcile_level_px = max(vw_i, min(max(climax_ref, e1_i), max(e5_i, half_retrace)))
        reconcile_triggered = bool(
            ci <= reconcile_level_px
            or ci < e1_i
            or ci < e5_i
            or (climax_bars and ci < float(lows[climax_bars[-1]]))
        )
        failed_continuation = bool(
            ci < float(opens[-1]) or (n >= 2 and ci < float(closes[-2])) or clv_last < 0.0
        )
    elif rev_dir == "LONG":
        half_retrace = 0.5 * (vw_i + recent_lo)
        climax_ref = float(highs[climax_bars[-1]]) if climax_bars else e1_i
        reconcile_level_px = min(vw_i, max(min(climax_ref, e1_i), min(e5_i, half_retrace)))
        reconcile_triggered = bool(
            ci >= reconcile_level_px
            or ci > e1_i
            or ci > e5_i
            or (climax_bars and ci > float(highs[climax_bars[-1]]))
        )
        failed_continuation = bool(
            ci > float(opens[-1]) or (n >= 2 and ci > float(closes[-2])) or clv_last > 0.0
        )
    else:
        reconcile_level_px = vw_i
        reconcile_triggered = False
        failed_continuation = False

    reconcile_distance_pct = abs(ci - reconcile_level_px) / max(ci, 1e-6) * 100.0
    structural_break_any = bool(up["adwin_drift"] or up["stumpy_anomaly"] or up["skchange_break"])

    stretch_pts = min(
        30.0,
        max(0.0, max(ext_natr / max(decisive_extension_natr, 1e-6), ext_r / 2.0) * 22.0),
    )
    vol_pts = min(
        25.0,
        (12.0 if max_bvr >= climax_vol_ratio else (7.0 if max_bvr >= 2.0 else 0.0))
        + (8.0 if max_vz >= climax_vol_zscore_min else (4.0 if max_vz >= 1.8 else 0.0))
        + (5.0 if max_tod >= 2.5 else (2.5 if max_tod >= 1.5 else 0.0)),
    )
    rej_pts = min(
        25.0,
        (13.0 if wick_rej >= min_wick_rejection else (6.0 if wick_rej >= 0.22 else 0.0))
        + (5.0 if cvd_div else 0.0)
        + (4.0 if rsi_extreme else 0.0)
        + (3.0 if failed_continuation else 0.0),
    )
    brk_pts = min(
        20.0,
        (10.0 if reconcile_triggered else (5.0 if reconcile_distance_pct <= 0.50 else 0.0))
        + (4.0 if up["adwin_drift"] else 0.0)
        + (3.0 if up["stumpy_anomaly"] else 0.0)
        + (3.0 if up["skchange_break"] else 0.0),
    )
    proximity_score = round(min(100.0, max(0.0, stretch_pts + vol_pts + rej_pts + brk_pts)), 2)

    stretch_decisive = ext_natr >= decisive_extension_natr or ext_r >= 2.0
    stretch_approaching = ext_natr >= approaching_extension_natr or ext_r >= 1.5
    vol_climax_ok = max_bvr >= climax_vol_ratio or max_vz >= climax_vol_zscore_min
    rej_ok = wick_rej >= min_wick_rejection or (cvd_div and failed_continuation)

    if (
        rev_dir != "NEUTRAL"
        and stretch_decisive
        and vol_climax_ok
        and rej_ok
        and (reconcile_triggered or (structural_break_any and reconcile_distance_pct <= 0.35))
    ):
        reversal_stage = "AT_DECISIVE_REVERSAL"
    elif (
        rev_dir != "NEUTRAL"
        and stretch_approaching
        and (
            proximity_score >= 45.0
            or max_bvr >= 2.0
            or max_vz >= 1.8
            or wick_rej >= 0.25
            or rsi_extreme
            or cvd_div
        )
    ):
        reversal_stage = "APPROACHING_REVERSAL_POINT"
    else:
        reversal_stage = "NONE"

    base_conf = proximity_score / 100.0
    if reversal_stage == "AT_DECISIVE_REVERSAL":
        base_conf = max(base_conf, 0.72)
    elif reversal_stage == "APPROACHING_REVERSAL_POINT":
        base_conf = max(base_conf, 0.45)
    reconcile_confidence = round(min(1.0, max(0.0, base_conf)), 4)

    return {
        "symbol": str(symbol).strip().upper(),
        "prewall_cutoff_date": cutoff_d.isoformat(),
        "session": sess_last,
        "intervals_available_count": intervals_avail,
        "reversal_stage": reversal_stage,
        "reversal_direction": rev_dir,
        "reversal_proximity_score": proximity_score,
        "vwap": round(vw_i, 4),
        "avwap": round(avw_i, 4),
        "vwap_dist_natr": round(vwap_dist_natr, 4),
        "avwap_dist_natr": round(avwap_dist_natr, 4),
        "vwap_dist_r": round(vwap_dist_r, 4),
        "bar_vol_ratio": round(float(bvrs[-1]), 4),
        "max_recent_bar_vol_ratio": round(max_bvr, 4),
        "vol_zscore": round(float(vzs[-1]), 4),
        "max_recent_vol_zscore": round(max_vz, 4),
        "tod_rvol": round(float(tod_rvols[-1]), 4),
        "wick_rejection_ratio": round(wick_rej, 4),
        "clv": round(clv_last, 4),
        "cvd_divergence": cvd_div,
        "rsi": up["rsi"],
        "roc": up["roc"],
        "natr_pct": round(natr_eff, 6),
        "adwin_drift": up["adwin_drift"],
        "stumpy_anomaly": up["stumpy_anomaly"],
        "skchange_break": up["skchange_break"],
        "structural_break_any": structural_break_any,
        "reconcile_level_px": round(reconcile_level_px, 4),
        "reconcile_distance_pct": round(reconcile_distance_pct, 4),
        "reconcile_triggered": reconcile_triggered,
        "failed_continuation": failed_continuation,
        "reconcile_confidence": reconcile_confidence,
        "auto_reverse_ready": bool(
            reversal_stage == "AT_DECISIVE_REVERSAL" and reconcile_confidence >= 0.55
        ),
    }


def classify_mtf_mega_trend(
    *,
    per_interval_votes: Mapping[str, int] | None = None,
    intervals_aligned_long: int | None = None,
    intervals_aligned_short: int | None = None,
    mtf_alignment_score: float | None = None,
    side: str | None = None,
    total_intervals: int = 5,
) -> dict[str, Any]:
    """Classify 5-interval (1m/5m/15m/1h/1D) unanimous/strong MTF mega-trend agreement."""
    tot = max(1, int(total_intervals))
    long_n = 0
    short_n = 0
    if isinstance(per_interval_votes, Mapping) and per_interval_votes:
        for raw_v in per_interval_votes.values():
            if isinstance(raw_v, (int, float)) and not isinstance(raw_v, bool):
                if int(raw_v) > 0:
                    long_n += 1
                elif int(raw_v) < 0:
                    short_n += 1
    else:
        if intervals_aligned_long is not None:
            long_n = max(0, int(intervals_aligned_long))
        if intervals_aligned_short is not None:
            short_n = max(0, int(intervals_aligned_short))
        if long_n == 0 and short_n == 0 and mtf_alignment_score is not None:
            sc = float(mtf_alignment_score)
            if sc >= 85.0:
                long_n = 5
            elif sc >= 72.0:
                long_n = 4
            elif sc <= 15.0:
                short_n = 5
            elif sc <= 28.0:
                short_n = 4

    long_n = min(tot, long_n)
    short_n = min(tot, short_n)
    raw_side = str(side or "").strip().upper()
    if long_n > short_n:
        direction = "LONG"
        aligned_count = long_n
    elif short_n > long_n:
        direction = "SHORT"
        aligned_count = short_n
    elif raw_side in {"BUY", "LONG"} and long_n > 0:
        direction = "LONG"
        aligned_count = long_n
    elif raw_side in {"SELL", "SHORT"} and short_n > 0:
        direction = "SHORT"
        aligned_count = short_n
    else:
        direction = "NEUTRAL"
        aligned_count = max(long_n, short_n)

    if aligned_count >= 5 and direction != "NEUTRAL":
        tier = "UNANIMOUS_5_OF_5_MEGA_TREND"
        aligned = True
    elif aligned_count == 4 and direction != "NEUTRAL":
        tier = "STRONG_4_OF_5_MEGA_TREND"
        aligned = True
    else:
        tier = "MIXED_MTF"
        aligned = False

    return {
        "aligned": aligned,
        "agreement_ratio": round(aligned_count / float(tot), 4),
        "aligned_intervals_count": aligned_count,
        "total_intervals": tot,
        "mega_trend_tier": tier,
        "direction": direction,
    }


def evaluate_causal_mtf_mega_trend(
    bars_1m: pl.DataFrame,
    *,
    symbol: str,
    prewall_cutoff_date: str = "2026-10-15",
    fail_closed_postwall: bool = True,
    observational_only: bool = False,
    precomputed_feat: pl.DataFrame | None = None,
) -> dict[str, Any]:
    """Evaluate causal 1m/5m/15m/1h/1D MTF mega-trend alignment on the latest closed bar.

    ``precomputed_feat`` is the frame of ``build_causal_mtf_playback_features`` for the same
    bars, symbol and pre-wall arguments; when given, ``bars_1m`` is not read again.
    """
    feat, _, _ = _resolve_causal_mtf_playback_features(
        bars_1m,
        precomputed_feat,
        symbol=symbol,
        prewall_cutoff_date=prewall_cutoff_date,
        fail_closed_postwall=fail_closed_postwall,
        observational_only=observational_only,
    )
    last = feat.tail(1).to_dicts()[0]
    ci = float(last["c"])
    vw = float(last["vwap"])

    def _dir_vote(val: float | None, e5: float | None, e13: float | None, op: float | None) -> int:
        if val is None:
            return 0
        ema_bull = e5 is not None and e13 is not None and e5 >= e13
        ema_bear = e5 is not None and e13 is not None and e5 <= e13
        bull = val > vw and (ema_bull or (op is not None and val > op))
        bear = val < vw and (ema_bear or (op is not None and val < op))
        return 1 if bull else (-1 if bear else 0)

    votes: dict[str, int] = {
        "1m": _dir_vote(ci, last.get("ema5_1m"), last.get("ema13_1m"), float(last["o"])),
        "5m": _dir_vote(
            last.get("c_5m"), last.get("ema5_5m"), last.get("ema13_5m"), last.get("o_5m")
        ),
        "15m": _dir_vote(
            last.get("c_15m"), last.get("ema5_15m"), last.get("ema13_15m"), last.get("o_15m")
        ),
        "1h": _dir_vote(
            last.get("c_1h"), last.get("ema5_1h"), last.get("ema13_1h"), last.get("o_1h")
        ),
    }
    c_1d = last.get("c_1D")
    if c_1d is not None:
        votes["1D"] = 1 if ci > float(c_1d) else (-1 if ci < float(c_1d) else 0)
    else:
        day_open = float(last["day_open"])
        votes["1D"] = 1 if ci > day_open else (-1 if ci < day_open else 0)

    return classify_mtf_mega_trend(per_interval_votes=votes, total_intervals=5)


__all__ = [
    "BAR_DURATION_NS",
    "CATEGORY_TO_ENGINE_ARCHETYPE",
    "CATEGORY_TO_SCANNER_LABEL",
    "DEFAULT_DATA_ROOT",
    "DEFAULT_EARLY_MOVER_SIMPLEX_WEIGHTS",
    "DEFAULT_EARLY_MOVER_WEIGHTS",
    "DEFAULT_MARKET_DATA_ROOT",
    "DISCOVERY_WALL_DATE",
    "DISCOVERY_WALL_ISO",
    "DISCOVERY_WALL_UTC_NS",
    "EARLY_DETECTION_CHECKPOINTS_ET",
    "EARLY_MOVER_CHECKPOINTS_ET",
    "EARLY_MOVER_FEATURE_COLS",
    "EARLY_MOVER_WEIGHT_KEYS",
    "EXTREME_MOVER_BASKET_SYMBOLS",
    "EXTREME_MOVER_CATEGORIES",
    "FEATURE_COLS",
    "FIT_END_CLOSE_UTC_NS",
    "FIT_END_DATE",
    "FIT_END_ISO",
    "H111_FEATURE_COLS",
    "INVERSE_HEDGE_SYMBOLS",
    "MAX_DENSE_LEFT_MP_SUBSEQUENCES",
    "MAX_PREWALL_DATE",
    "MarketRegimeActor",
    "MarketRegimeActorConfig",
    "POTENTIAL_CATEGORIES",
    "PlaybackEventRecord",
    "PreWallViolationError",
    "REGIME_BENCHMARK_SYMBOLS",
    "RTH_OPEN_AUCTION_CLOSE_M",
    "TOD_RVOL_EARLY_CLOSE_SCALE",
    "TOD_RVOL_PM_SHARE_OF_FULLDAY",
    "TOD_RVOL_RTH_CDF_B",
    "TOD_RVOL_RTH_CDF_ONE_MINUS_B",
    "TOD_RVOL_RTH_CDF_P",
    "TOD_RVOL_RTH_SHARE_OF_FULLDAY",
    "WARMUP_BARS",
    "assert_pre_wall_date",
    "assert_pre_wall_ns",
    "build_causal_mtf_playback_features",
    "build_h111_pit_event_panel",
    "build_prewall_early_mover_session_panel",
    "classify_extreme_mover_category",
    "classify_mtf_mega_trend",
    "classify_potential_category",
    "compute_causal_market_regime",
    "compute_causal_session_rvol_frame",
    "compute_causal_technical_alignment",
    "compute_playback_event_id",
    "compute_shapiq_interactions",
    "detect_early_second_breaking_points",
    "detect_skchange_regime_anomalies",
    "df_to_equity_and_bars",
    "et_session_end_close_ns",
    "evaluate_causal_decisive_reversal_state",
    "evaluate_causal_mtf_mega_trend",
    "evaluate_early_mover_detection",
    "evaluate_early_mover_weights",
    "evaluate_symbol_mtf_volume_playback",
    "extract_causal_intraday_mover_features",
    "fit_causal_gbdt_ranker_with_shap",
    "generate_upstream_reversal_signals",
    "get_xnys_calendar",
    "interval_to_bar_spec_and_ns",
    "join_causal_fred_asof",
    "list_prewall_bar_days",
    "load_causal_fred_vintages",
    "load_causal_macro_calendar_vintages",
    "load_causal_sec_catalysts",
    "load_causal_sec_events_pit",
    "load_minute_bars_day",
    "normalize_early_mover_scoring_weights",
    "normalize_early_mover_simplex_weights",
    "parse_iso_date",
    "previous_xnys_session",
    "project_calibrated_weights_to_scanner",
    "score_early_mover_candidate",
    "score_early_mover_features",
    "step_rth_5m_bar",
    "tod_expected_volume_fraction_expr",
    "validate_causal_bars",
    "validate_pit_duckdb_sql",
    "xnys_rth_close_minute_et",
]
