"""Unified Sub-Second Microstructure Ignition & Cross-Sectional Ranker (PR-T3 / ADR-0055).

Strictly point-in-time current-seconds (1s/5s/15s/60s) ignition over SIP trades and NBBO quotes
using pinned upstream Polars, DuckDB, and Pydantic v2:
  - Disjoint Track 1 (Technical Sector / Mid-Large Cap) vs Track 2 (Small-Cap Early Extreme).
  - Strict Lee-Ready aggressor classification with ``quote_ts_ns < trade_ts_ns`` causality,
    rejecting locked/crossed, non-positive, one-sided, or stale quotes.
  - Cont-Kukanov-Stoikov Order Flow Imbalance (OFI) across 1s/5s/15s/60s windows.
  - Consecutive one-sided order-submission tick sweep streaks, sudden volume velocity
    (``rvol_5s``, ``dollar_vol_5s``), volume-clock VPIN, and causal ``river`` ADWIN +
    ``skchange`` PELT/MovingWindow/CAPA microstructure changepoints.
  - Explicit ``POST_INCENTIVE_CHASE_REJECT`` anti-chase ceiling.
  - Strictly post-decision optional MTF agreement (``delays_ignition: Literal[False] = False``).
  - Dual-engine cross-sectional ranking verified ``< 1e-9`` between Polars and DuckDB SQL.

Governance: strictly read-only advisory (``paper_only=True``, ``live_execution_enabled=False``,
``semi_auto_confirmed=False``, ``order_eligible=False``). Rule-612 stop authority stays inside
immutable ``src/tier0_sota/risk.py``.
"""

from __future__ import annotations

import math
import numbers
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from typing import Any, Final, Literal
from zoneinfo import ZoneInfo

import duckdb
import polars as pl
from pydantic import BaseModel, ConfigDict, Field

from tier0_sota.provenance import PREWALL_HOLDOUT_START_UTC_NS, PREWALL_MAX_DATE

SCHEMA_VERSION: Final[Literal["tier0.tv-subsecond-ignition.v1"]] = "tier0.tv-subsecond-ignition.v1"

TRACK_1_TECHNICAL_SECTOR_MID_LARGE: Final[Literal["TRACK_1_TECHNICAL_SECTOR_MID_LARGE"]] = (
    "TRACK_1_TECHNICAL_SECTOR_MID_LARGE"
)
TRACK_2_SMALL_CAP_EARLY_EXTREME: Final[Literal["TRACK_2_SMALL_CAP_EARLY_EXTREME"]] = (
    "TRACK_2_SMALL_CAP_EARLY_EXTREME"
)
TrackName = Literal[
    "TRACK_1_TECHNICAL_SECTOR_MID_LARGE",
    "TRACK_2_SMALL_CAP_EARLY_EXTREME",
]
ChaseStatus = Literal["EARLY_IGNITION_PASS", "POST_INCENTIVE_CHASE_REJECT", "NO_IGNITION"]
MtfAgreement = Literal["MTF_ALIGNED", "MTF_DIVERGENT_NONBLOCK", "OPTIONAL_UNAVAILABLE"]
SignalSide = Literal["LONG", "SHORT", "NONE"]
SkchangeBackendStatus = Literal[
    "RAN_SKCHANGE",
    "SKIPPED_INSUFFICIENT_TRADES",
    "UNAVAILABLE_IMPORT_ERROR",
]

TRACK_1_MIN_PRICE_USD: Final[float] = 10.0
TRACK_1_MIN_DOLLAR_VOL_USD: Final[float] = 15_000_000.0
TRACK_1_MAX_SPREAD_BPS: Final[float] = 18.0
RTH_SESSION_MINUTES: Final[float] = 390.0
MIN_TOD_RTH_ELAPSED_MINUTES: Final[float] = 5.0
MIN_TOD_RTH_FRACTION: Final[float] = MIN_TOD_RTH_ELAPSED_MINUTES / RTH_SESSION_MINUTES

_NY_TZ: Final[ZoneInfo] = ZoneInfo("America/New_York")
_RTH_OPEN_SECS: Final[float] = float(9 * 3600 + 30 * 60)
_RTH_CLOSE_SECS: Final[float] = float(16 * 3600)
_NS_PER_SEC: Final[int] = 1_000_000_000
# The UTC calendar seals first. The New York calendar reopens last.
HOLDOUT_END_EXCLUSIVE_NS: Final = (
    int(
        datetime.combine(
            PREWALL_MAX_DATE + timedelta(days=1), datetime.min.time(), tzinfo=_NY_TZ
        ).timestamp()
    )
    * _NS_PER_SEC
)


def _allowed_time(frame: pl.DataFrame) -> pl.Expr:
    ts = frame.get_column("ts_ns")
    if not ts.dtype.is_integer() or ts.null_count() or (ts <= 0).any():
        raise ValueError("ts_ns must contain positive integer nanoseconds")
    return (pl.col("ts_ns") < PREWALL_HOLDOUT_START_UTC_NS) | (
        pl.col("ts_ns") >= HOLDOUT_END_EXCLUSIVE_NS
    )


def _positive_finite(frame: pl.DataFrame, *names: str) -> pl.Expr:
    schema = frame.schema
    for name in names:
        if name not in schema or (schema[name] != pl.Null and not schema[name].is_numeric()):
            raise ValueError(f"{name} must be numeric")
    values = pl.col(*names).cast(pl.Float64)
    return pl.all_horizontal(values.is_finite() & (values > 0)).fill_null(False)


def _valid_trade(frame: pl.DataFrame) -> pl.Expr:
    return _positive_finite(frame, "price", "size")


def _valid_quote(frame: pl.DataFrame, *, classified: bool = False) -> pl.Expr:
    # Lee-Ready verifies both sizes but only carries the prices forward.
    sizes = ("bid_size", "ask_size")
    if classified and not set(sizes).intersection(frame.columns):
        return _positive_finite(frame, "bid", "ask") & (pl.col("ask") > pl.col("bid"))
    return _positive_finite(frame, "bid", "ask", *sizes) & (pl.col("ask") > pl.col("bid"))


def _signed_trades(frame: pl.DataFrame) -> pl.DataFrame:
    return frame.filter(
        _allowed_time(frame),
        _valid_trade(frame),
        _valid_quote(frame, classified=True),
        pl.col("quote_valid"),
        pl.col("aggressor_sign").is_in([-1, 1]),
    )


def _ratio(numerator: float, denominator: float) -> float:
    if denominator <= 0 or not math.isfinite(denominator):
        return 0.0
    value = numerator / denominator
    return value if math.isfinite(value) else 0.0


def _check_clock(ts_ns: int) -> None:
    if type(ts_ns) is not int or ts_ns <= 0:
        raise ValueError("as_of_ns must be a positive non-bool integer")
    if PREWALL_HOLDOUT_START_UTC_NS <= ts_ns < HOLDOUT_END_EXCLUSIVE_NS:
        raise ValueError("timestamp inside sealed holdout")


_RANK_WEIGHTS: Final[tuple[float, float, float, float, float]] = (0.30, 0.25, 0.20, 0.15, 0.10)


class SubSecondIgnitionConfig(BaseModel):
    """Causal threshold configuration for Track 1 and Track 2 sub-second ignition."""

    model_config = ConfigDict(
        extra="forbid", frozen=True, strict=True, allow_inf_nan=False, revalidate_instances="always"
    )

    max_quote_age_ns: int = Field(default=5 * _NS_PER_SEC, gt=0)
    min_ofi_norm_5s_t1: float = Field(default=0.25, ge=0.0, le=1.0)
    min_ofi_norm_5s_t2: float = Field(default=0.35, ge=0.0, le=1.0)
    min_one_sided_pressure_t1: float = Field(default=0.30, ge=0.0, le=1.0)
    min_one_sided_pressure_t2: float = Field(default=0.45, ge=0.0, le=1.0)
    min_sweep_streak_t1: int = Field(default=3, ge=1)
    min_sweep_streak_t2: int = Field(default=4, ge=1)
    min_rvol_5s_t1: float = Field(default=2.0, gt=0.0)
    min_rvol_5s_t2: float = Field(default=3.0, gt=0.0)
    min_dollar_vol_5s_t1: float = Field(default=150_000.0, gt=0.0)
    min_dollar_vol_5s_t2: float = Field(default=35_000.0, gt=0.0)
    max_vwap_z_chase_t1: float = Field(default=2.0, gt=0.0)
    max_vwap_z_chase_t2: float = Field(default=2.5, gt=0.0)
    max_daily_chg_chase_pct_t1: float = Field(default=10.0, gt=0.0)
    max_daily_chg_chase_pct_t2: float = Field(default=25.0, gt=0.0)
    vpin_buckets: int = Field(default=5, ge=1, le=50)


class SubSecondIgnitionSnapshot(BaseModel):
    """Typed, strictly advisory sub-second ignition snapshot for one symbol at ``as_of_ns``."""

    model_config = ConfigDict(
        extra="forbid", frozen=True, allow_inf_nan=False, revalidate_instances="always"
    )

    schema_version: Literal["tier0.tv-subsecond-ignition.v1"] = SCHEMA_VERSION
    symbol: str
    as_of_ns: int
    as_of_utc: str
    track: TrackName
    session: str = "RTH"
    last_price: float
    spread_bps: float | None
    daily_change_pct: float = 0.0
    vwap_z: float | None = None
    ofi_1s: float
    ofi_5s: float
    ofi_15s: float
    ofi_60s: float
    ofi_norm_5s: float
    one_sided_pressure: float
    max_buy_sweep_streak: int
    max_sell_sweep_streak: int
    valid_lee_ready_trades_5s: int
    rejected_quote_trades_5s: int
    rvol_5s: float
    dollar_vol_5s: float
    volume_burst_ratio_5s_vs_60s: float
    vpin: float
    river_adwin_changepoint: bool = False
    skchange_regime_break: bool = False
    skchange_backend_status: SkchangeBackendStatus = "SKIPPED_INSUFFICIENT_TRADES"
    skchange_backend_detail: str | None = None
    rth_elapsed_fraction: float = 1.0
    signal_side: SignalSide
    ignition_fired: bool
    chase_status: ChaseStatus
    chase_reason: str | None = None
    mtf_agreement: MtfAgreement = "OPTIONAL_UNAVAILABLE"
    delays_ignition: Literal[False] = False
    borrow_restricted: bool = False
    ssr_active: bool = False
    paper_only: Literal[True] = True
    live_execution_enabled: Literal[False] = False
    semi_auto_confirmed: Literal[False] = False
    order_eligible: Literal[False] = False


class SubSecondChangepointResult(BaseModel):
    """Typed changepoint detection result with explicit skchange backend status telemetry."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    river_adwin_changepoint: bool
    skchange_regime_break: bool
    skchange_backend_status: SkchangeBackendStatus
    skchange_backend_detail: str | None = None


def _coerce_non_bool_finite_float(value: Any) -> float | None:
    """Return finite float for non-bool real/Decimal numbers, else None (fail closed)."""
    if value is None or isinstance(value, bool):
        return None
    if not isinstance(value, (numbers.Real, Decimal)):
        return None
    try:
        numeric = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return numeric if math.isfinite(numeric) else None


def compute_rth_elapsed_fraction(as_of_ns: int, *, session: str = "RTH") -> float:
    """Return elapsed US RTH session fraction in [MIN_TOD_RTH_FRACTION, 1.0], fail-closed 1.0.

    During regular trading hours (09:30..16:00 America/New_York on weekdays), returns
    ``clamp(elapsed_minutes / 390.0, 5.0 / 390.0, 1.0)`` so early-RTH cumulative dollar volume
    can be annualized to full-session pace without microsecond opening-print inflation.
    Outside RTH, on weekends, or for non-RTH sessions, returns ``1.0`` (no intraday inflation).
    """
    _check_clock(as_of_ns)
    if session.strip().upper() != "RTH":
        return 1.0
    dt_et = datetime.fromtimestamp(as_of_ns / _NS_PER_SEC, tz=UTC).astimezone(_NY_TZ)
    if dt_et.weekday() >= 5:
        return 1.0
    secs_since_midnight = (
        dt_et.hour * 3600.0 + dt_et.minute * 60.0 + dt_et.second + dt_et.microsecond / 1_000_000.0
    )
    if secs_since_midnight < _RTH_OPEN_SECS or secs_since_midnight >= _RTH_CLOSE_SECS:
        return 1.0
    elapsed_mins = (secs_since_midnight - _RTH_OPEN_SECS) / 60.0
    clamped_mins = max(elapsed_mins, MIN_TOD_RTH_ELAPSED_MINUTES)
    return min(clamped_mins / RTH_SESSION_MINUTES, 1.0)


def classify_symbol_track(
    *,
    last_price: float | None,
    dollar_vol: float | None,
    spread_bps: float | None,
    adverse_selection_watch: bool = False,
    adv_dollar_vol: float | None = None,
    as_of_ns: int | None = None,
    session: str = "RTH",
    rth_elapsed_fraction: float | None = None,
) -> TrackName:
    """Assign Track 1 (Mid/Large) vs Track 2 (Small-Cap Extreme), failing closed to Track 2.

    Supports early-RTH time-of-day normalization (via ``as_of_ns`` or ``rth_elapsed_fraction``)
    and explicit prior-day/ADV dollar volume (``adv_dollar_vol``) so liquid ``>= $10`` early-RTH
    movers are not misrouted into Track 2, while strictly keeping ``< $10`` stocks in Track 2.
    """
    if as_of_ns is not None:
        _check_clock(as_of_ns)
    if adverse_selection_watch:
        return TRACK_2_SMALL_CAP_EARLY_EXTREME

    price_val = _coerce_non_bool_finite_float(last_price)
    if price_val is None or price_val < TRACK_1_MIN_PRICE_USD:
        return TRACK_2_SMALL_CAP_EARLY_EXTREME

    spread_val = _coerce_non_bool_finite_float(spread_bps)
    if spread_val is None or spread_val < 0.0 or spread_val > TRACK_1_MAX_SPREAD_BPS:
        return TRACK_2_SMALL_CAP_EARLY_EXTREME

    dv_val: float | None = None
    if dollar_vol is not None:
        dv_val = _coerce_non_bool_finite_float(dollar_vol)
        if dv_val is None or dv_val < 0.0:
            return TRACK_2_SMALL_CAP_EARLY_EXTREME

    adv_val: float | None = None
    if adv_dollar_vol is not None:
        adv_val = _coerce_non_bool_finite_float(adv_dollar_vol)
        if adv_val is None or adv_val < 0.0:
            return TRACK_2_SMALL_CAP_EARLY_EXTREME

    if dv_val is None and adv_val is None:
        return TRACK_2_SMALL_CAP_EARLY_EXTREME

    tod_frac = 1.0
    if rth_elapsed_fraction is not None:
        frac_val = _coerce_non_bool_finite_float(rth_elapsed_fraction)
        if frac_val is None or not (0.0 < frac_val <= 1.0):
            return TRACK_2_SMALL_CAP_EARLY_EXTREME
        tod_frac = max(frac_val, MIN_TOD_RTH_FRACTION)
    elif as_of_ns is not None:
        tod_frac = compute_rth_elapsed_fraction(as_of_ns, session=session)

    if adv_val is not None:
        effective_dollar_vol = max(adv_val, dv_val if dv_val is not None else 0.0)
    else:
        effective_dollar_vol = _ratio(dv_val, tod_frac) if dv_val is not None else 0.0

    if not math.isfinite(effective_dollar_vol) or effective_dollar_vol < TRACK_1_MIN_DOLLAR_VOL_USD:
        return TRACK_2_SMALL_CAP_EARLY_EXTREME
    return TRACK_1_TECHNICAL_SECTOR_MID_LARGE


def _check_symbols(trades: pl.DataFrame, quotes: pl.DataFrame, expected: str | None = None) -> None:
    symbols = {expected} if expected else set()
    for frame in (trades, quotes):
        for name in ("symbol", "ticker"):
            if name in frame.columns:
                labels = frame.get_column(name).str.strip_chars().str.to_uppercase()
                if labels.null_count() or (labels == "").any():
                    raise ValueError("missing symbol in trades or quotes")
                symbols.update(labels.unique().to_list())
    if len(symbols) > 1:
        raise ValueError("cross-symbol trades or quotes")


def classify_lee_ready_strict_pit(
    trades: pl.DataFrame,
    quotes: pl.DataFrame,
    *,
    max_quote_age_ns: int = 5 * _NS_PER_SEC,
) -> pl.DataFrame:
    """Classify trade aggressor signs with strict ``quote_ts_ns < trade_ts_ns`` causality.

    Locked/crossed (``ask <= bid``), non-positive, one-sided, or stale quotes fail closed
    (``quote_valid=False``, ``aggressor_sign=0``) so invalid books never pollute OFI or VPIN.
    """
    required_trade_cols = {"ts_ns", "price", "size"}
    required_quote_cols = {"ts_ns", "bid", "ask", "bid_size", "ask_size"}
    if not required_trade_cols.issubset(trades.columns):
        missing = sorted(required_trade_cols - set(trades.columns))
        raise ValueError(f"trades missing required columns: {missing}")
    if not required_quote_cols.issubset(quotes.columns):
        missing = sorted(required_quote_cols - set(quotes.columns))
        raise ValueError(f"quotes missing required columns: {missing}")

    if type(max_quote_age_ns) is not int or max_quote_age_ns <= 0:
        raise ValueError("max_quote_age_ns must be a positive integer")
    trades = trades.filter(_allowed_time(trades))
    quotes = quotes.filter(_allowed_time(quotes))
    _check_symbols(trades, quotes)
    trades = trades.filter(_valid_trade(trades))
    # Keep just the timestamp of a bad quote so ASOF cannot revive an older book.
    quotes = quotes.select("ts_ns", pl.when(_valid_quote(quotes)).then(pl.col("bid", "ask")))
    with duckdb.connect(":memory:", config={"threads": 2, "memory_limit": "256MB"}) as conn:
        conn.register("_t", trades.with_row_index("_trade_seq"))
        conn.register("_q", quotes)
        joined_tuples = conn.execute(
            """
            WITH eligible_quotes AS (
                SELECT ts_ns AS quote_ts_ns, bid, ask FROM _q
                WHERE ts_ns < $start OR ts_ns >= $finish
            )
            SELECT
                t._trade_seq,
                t.ts_ns,
                t.price,
                t.size,
                q.quote_ts_ns,
                q.bid,
                q.ask
            FROM _t AS t
            ASOF LEFT JOIN eligible_quotes AS q
              ON q.quote_ts_ns < t.ts_ns
            WHERE t.ts_ns < $start OR t.ts_ns >= $finish
            ORDER BY t.ts_ns, t._trade_seq
            """,
            {"start": PREWALL_HOLDOUT_START_UTC_NS, "finish": HOLDOUT_END_EXCLUSIVE_NS},
        ).fetchall()

    out_rows: list[dict[str, Any]] = []
    prev_price: float | None = None
    prev_tick_sign = 0

    for _seq, raw_t_ns, raw_px, raw_sz, q_ns, bid, ask in joined_tuples:
        t_ns = int(raw_t_ns)
        px = float(raw_px)
        sz = float(raw_sz)

        quote_valid = (
            q_ns is not None
            and bid is not None
            and ask is not None
            and 0 < (t_ns - int(q_ns)) <= max_quote_age_ns
        )

        # Causal tick test sign updates strictly from prior trade prices
        if prev_price is not None:
            if px > prev_price:
                prev_tick_sign = 1
            elif px < prev_price:
                prev_tick_sign = -1
        prev_price = px

        if quote_valid:
            mid = 0.5 * float(bid) + 0.5 * float(ask)
            spread_bps = _ratio(float(ask) - float(bid), mid) * 10_000.0
            if px > mid:
                sign = 1
            elif px < mid:
                sign = -1
            else:
                sign = prev_tick_sign
        else:
            mid = None
            spread_bps = None
            sign = 0

        out_rows.append(
            {
                "ts_ns": t_ns,
                "price": px,
                "size": sz,
                "quote_ts_ns": int(q_ns) if q_ns is not None else None,
                "bid": float(bid) if bid is not None else None,
                "ask": float(ask) if ask is not None else None,
                "midpoint": mid,
                "spread_bps": spread_bps,
                "quote_valid": quote_valid,
                "aggressor_sign": sign,
            }
        )

    return pl.DataFrame(
        out_rows,
        schema={
            "ts_ns": pl.Int64,
            "price": pl.Float64,
            "size": pl.Float64,
            "quote_ts_ns": pl.Int64,
            "bid": pl.Float64,
            "ask": pl.Float64,
            "midpoint": pl.Float64,
            "spread_bps": pl.Float64,
            "quote_valid": pl.Boolean,
            "aggressor_sign": pl.Int8,
        },
    )


def compute_cks_ofi(quotes: pl.DataFrame) -> tuple[float, float]:
    """Compute Cont-Kukanov-Stoikov OFI and normalized OFI in [-1, 1] over sorted valid quotes."""
    valid = quotes.filter(_allowed_time(quotes), _valid_quote(quotes)).sort("ts_ns")
    if valid.height < 2:
        return 0.0, 0.0

    rows = valid.select(["bid", "ask", "bid_size", "ask_size"]).to_dicts()
    ofi_sum = 0.0
    depth_sum = 0.0
    prev = rows[0]
    for cur in rows[1:]:
        b_cur, a_cur = float(cur["bid"]), float(cur["ask"])
        bs_cur, as_cur = float(cur["bid_size"]), float(cur["ask_size"])
        b_prev, a_prev = float(prev["bid"]), float(prev["ask"])
        bs_prev, as_prev = float(prev["bid_size"]), float(prev["ask_size"])

        if b_cur > b_prev:
            bid_flow = bs_cur
        elif b_cur == b_prev:
            bid_flow = bs_cur - bs_prev
        else:
            bid_flow = -bs_prev

        if a_cur < a_prev:
            ask_flow = as_cur
        elif a_cur == a_prev:
            ask_flow = as_cur - as_prev
        else:
            ask_flow = -as_prev

        ofi_sum += bid_flow - ask_flow
        depth_sum += bs_cur + as_cur
        prev = cur

    if not math.isfinite(ofi_sum) or not math.isfinite(depth_sum):
        return 0.0, 0.0
    return ofi_sum, max(-1.0, min(1.0, _ratio(ofi_sum, depth_sum)))


def compute_volume_clock_vpin(classified_trades: pl.DataFrame, *, n_buckets: int = 5) -> float:
    """Compute volume-clock VPIN over valid classified trades in [0.0, 1.0]."""
    valid = _signed_trades(classified_trades)
    if valid.is_empty():
        return 0.0
    total_vol = float(valid["size"].cast(pl.Float64).sum())
    if not math.isfinite(total_vol) or total_vol <= 0.0:
        return 0.0
    if type(n_buckets) is not int or n_buckets <= 0:
        raise ValueError("n_buckets must be a positive integer")
    bucket_vol = total_vol / n_buckets
    if bucket_vol <= 0.0:
        return 0.0

    imbalances: list[float] = []
    cur_buy = 0.0
    cur_sell = 0.0
    cur_filled = 0.0

    for row in valid.select(["size", "aggressor_sign"]).to_dicts():
        rem = float(row["size"])
        sign = int(row["aggressor_sign"])
        while rem > 1e-12:
            take = min(rem, bucket_vol - cur_filled)
            if sign > 0:
                cur_buy += take
            else:
                cur_sell += take
            cur_filled += take
            rem -= take
            if cur_filled >= bucket_vol - 1e-9:
                imbalances.append(abs(cur_buy - cur_sell))
                cur_buy = 0.0
                cur_sell = 0.0
                cur_filled = 0.0

    if not imbalances:
        return max(0.0, min(1.0, _ratio(abs(cur_buy - cur_sell), total_vol)))
    vpin = _ratio(sum(imbalances), len(imbalances) * bucket_vol)
    return max(0.0, min(1.0, vpin))


def detect_subsecond_changepoints_with_status(
    classified_trades: pl.DataFrame,
    *,
    adwin_delta: float = 0.01,
    skchange_min_segment_length: int = 3,
) -> SubSecondChangepointResult:
    """Detect causal microstructure changepoints with explicit ``skchange`` backend telemetry.

    Evaluates strictly over valid classified trades already clamped to ``ts_ns <= as_of_ns``.
    Never silently swallows ``ImportError``: unavailable ``skchange`` is explicitly surfaced as
    ``skchange_backend_status="UNAVAILABLE_IMPORT_ERROR"`` with diagnostic detail.
    """
    delta_val = _coerce_non_bool_finite_float(adwin_delta)
    if delta_val is None or not (0.0 < delta_val < 1.0):
        raise ValueError(
            f"adwin_delta must be a finite non-bool float in (0, 1), got {adwin_delta!r}"
        )
    if (
        isinstance(skchange_min_segment_length, bool)
        or not isinstance(skchange_min_segment_length, int)
        or skchange_min_segment_length < 1
    ):
        raise ValueError(
            "skchange_min_segment_length must be a positive non-bool integer, "
            f"got {skchange_min_segment_length!r}"
        )
    min_seg = max(2, int(skchange_min_segment_length))
    min_skchange_trades = max(2 * min_seg, 10)

    valid = _signed_trades(classified_trades).sort("ts_ns")
    if valid.height < 6:
        return SubSecondChangepointResult(
            river_adwin_changepoint=False,
            skchange_regime_break=False,
            skchange_backend_status="SKIPPED_INSUFFICIENT_TRADES",
            skchange_backend_detail=f"valid_trades={valid.height}<min_required={min_skchange_trades}",
        )

    signed_flow = [
        float(int(s)) * math.log1p(float(sz))
        for s, sz in zip(
            valid["aggressor_sign"].to_list(),
            valid["size"].to_list(),
            strict=True,
        )
    ]

    from river.drift import ADWIN

    adwin = ADWIN(delta=delta_val, clock=1, min_window_length=5, grace_period=10)
    river_drift = False
    for val in signed_flow:
        adwin.update(val)
        if adwin.drift_detected:
            river_drift = True

    if len(signed_flow) < min_skchange_trades:
        return SubSecondChangepointResult(
            river_adwin_changepoint=river_drift,
            skchange_regime_break=False,
            skchange_backend_status="SKIPPED_INSUFFICIENT_TRADES",
            skchange_backend_detail=f"valid_trades={len(signed_flow)}<min_required={min_skchange_trades}",
        )

    try:
        from tier0_sota.discovery import detect_skchange_regime_anomalies

        sk_res = detect_skchange_regime_anomalies(
            signed_flow,
            min_segment_length=min_seg,
            recent_window=max(min_seg, min(10, len(signed_flow) // 3)),
        )
    except ImportError as exc:
        return SubSecondChangepointResult(
            river_adwin_changepoint=river_drift,
            skchange_regime_break=False,
            skchange_backend_status="UNAVAILABLE_IMPORT_ERROR",
            skchange_backend_detail=f"{type(exc).__name__}: {exc}",
        )

    sk_ver = str(sk_res.get("skchange_version") or "unknown")
    return SubSecondChangepointResult(
        river_adwin_changepoint=river_drift,
        skchange_regime_break=bool(sk_res.get("latest_regime_break", False)),
        skchange_backend_status="RAN_SKCHANGE",
        skchange_backend_detail=f"skchange={sk_ver};n={len(signed_flow)}",
    )


def _max_one_sided_streaks(signs: Sequence[int]) -> tuple[int, int]:
    max_buy = 0
    max_sell = 0
    cur_buy = 0
    cur_sell = 0
    for s in signs:
        if s > 0:
            cur_buy += 1
            cur_sell = 0
            if cur_buy > max_buy:
                max_buy = cur_buy
        elif s < 0:
            cur_sell += 1
            cur_buy = 0
            if cur_sell > max_sell:
                max_sell = cur_sell
        else:
            cur_buy = 0
            cur_sell = 0
    return max_buy, max_sell


def _resolve_mtf_agreement(
    signal_side: SignalSide,
    mtf_direction: int | None,
) -> MtfAgreement:
    """Compute strictly post-decision MTF agreement tag (NEVER delays or blocks ignition)."""
    if mtf_direction is None or mtf_direction == 0 or signal_side == "NONE":
        return "OPTIONAL_UNAVAILABLE"
    expected = 1 if signal_side == "LONG" else -1
    return "MTF_ALIGNED" if mtf_direction == expected else "MTF_DIVERGENT_NONBLOCK"


def evaluate_subsecond_ignition(
    *,
    symbol: str,
    trades: pl.DataFrame,
    quotes: pl.DataFrame,
    as_of_ns: int,
    baseline_5s_volume: float | None = None,
    session_dollar_vol: float | None = None,
    adv_dollar_vol: float | None = None,
    daily_change_pct: float = 0.0,
    vwap_z: float | None = None,
    session: str = "RTH",
    mtf_direction: int | None = None,
    adverse_selection_watch: bool = False,
    borrow_restricted: bool = False,
    ssr_active: bool = False,
    config: SubSecondIgnitionConfig | None = None,
) -> SubSecondIgnitionSnapshot:
    """Evaluate causal 1s/5s/15s/60s ignition for one symbol strictly at ``as_of_ns``."""
    _check_clock(as_of_ns)
    if mtf_direction is not None and type(mtf_direction) is not int:
        raise ValueError("mtf_direction must be an integer or None")
    cfg = SubSecondIgnitionConfig.model_validate(config if config is not None else {})
    sym = symbol.strip().upper()
    if not sym:
        raise ValueError("symbol must be non-empty")

    pit = pl.col("ts_ns") <= as_of_ns
    t_pit = trades.filter(_allowed_time(trades), pit)
    q_pit = quotes.filter(_allowed_time(quotes), pit)
    _check_symbols(t_pit, q_pit, sym)
    # Dropping a corrupt tick must not turn a broken window into an ignition.
    recent = pl.col("ts_ns") > as_of_ns - 60 * _NS_PER_SEC
    invalid_row = (
        not t_pit.filter(recent, ~_valid_trade(t_pit)).is_empty()
        or not q_pit.filter(recent, ~_valid_quote(q_pit)).is_empty()
    )
    classified = classify_lee_ready_strict_pit(t_pit, q_pit, max_quote_age_ns=cfg.max_quote_age_ns)

    t_5s = classified.filter(pl.col("ts_ns") > (as_of_ns - 5 * _NS_PER_SEC))
    t_60s = classified.filter(recent)
    valid_5s = t_5s.filter(pl.col("quote_valid"))
    rejected_5s = t_5s.height - valid_5s.height

    ofi_1s, _ = compute_cks_ofi(q_pit.filter(pl.col("ts_ns") > (as_of_ns - 1 * _NS_PER_SEC)))
    ofi_5s, ofi_norm_5s = compute_cks_ofi(
        q_pit.filter(pl.col("ts_ns") > (as_of_ns - 5 * _NS_PER_SEC))
    )
    ofi_15s, _ = compute_cks_ofi(q_pit.filter(pl.col("ts_ns") > (as_of_ns - 15 * _NS_PER_SEC)))
    ofi_60s, _ = compute_cks_ofi(q_pit.filter(recent))

    buy_vol_5s = float(valid_5s.filter(pl.col("aggressor_sign") > 0)["size"].sum())
    sell_vol_5s = float(valid_5s.filter(pl.col("aggressor_sign") < 0)["size"].sum())
    tot_vol_5s = float(valid_5s["size"].sum())
    one_sided_pressure = _ratio(buy_vol_5s - sell_vol_5s, tot_vol_5s)

    signs_5s = [int(x) for x in valid_5s["aggressor_sign"].to_list()]
    max_buy_streak, max_sell_streak = _max_one_sided_streaks(signs_5s)

    dollar_vol_5s = float((valid_5s["price"] * valid_5s["size"]).sum())
    if not math.isfinite(dollar_vol_5s):
        dollar_vol_5s = 0.0
    baseline = _coerce_non_bool_finite_float(baseline_5s_volume)
    rvol_5s = (
        _ratio(tot_vol_5s, max(baseline, 1.0)) if baseline is not None and baseline > 0 else 0.0
    )
    tot_vol_60s = float(t_60s.filter(pl.col("quote_valid"))["size"].sum())
    burst_ratio = _ratio(tot_vol_5s, tot_vol_60s / 12.0)
    vpin = compute_volume_clock_vpin(t_60s, n_buckets=cfg.vpin_buckets)
    cp_result = detect_subsecond_changepoints_with_status(t_60s)
    rth_frac = compute_rth_elapsed_fraction(as_of_ns, session=session)

    last_price = float(classified["price"][-1]) if classified.height else 0.0
    spread_bps = (
        float(valid_5s["spread_bps"][-1])
        if valid_5s.height > 0 and valid_5s["spread_bps"][-1] is not None
        else None
    )

    track = classify_symbol_track(
        last_price=last_price if last_price > 0.0 else None,
        dollar_vol=session_dollar_vol,
        spread_bps=spread_bps,
        adverse_selection_watch=adverse_selection_watch,
        adv_dollar_vol=adv_dollar_vol,
        as_of_ns=as_of_ns,
        session=session,
    )

    is_t1 = track == TRACK_1_TECHNICAL_SECTOR_MID_LARGE
    min_ofi = cfg.min_ofi_norm_5s_t1 if is_t1 else cfg.min_ofi_norm_5s_t2
    min_press = cfg.min_one_sided_pressure_t1 if is_t1 else cfg.min_one_sided_pressure_t2
    min_streak = cfg.min_sweep_streak_t1 if is_t1 else cfg.min_sweep_streak_t2
    min_rvol = cfg.min_rvol_5s_t1 if is_t1 else cfg.min_rvol_5s_t2
    min_dvol = cfg.min_dollar_vol_5s_t1 if is_t1 else cfg.min_dollar_vol_5s_t2
    max_vz = cfg.max_vwap_z_chase_t1 if is_t1 else cfg.max_vwap_z_chase_t2
    max_chg = cfg.max_daily_chg_chase_pct_t1 if is_t1 else cfg.max_daily_chg_chase_pct_t2

    vol_ready = rvol_5s >= min_rvol and dollar_vol_5s >= min_dvol and valid_5s.height > 0
    long_raw = (
        vol_ready
        and ofi_norm_5s >= min_ofi
        and one_sided_pressure >= min_press
        and max_buy_streak >= min_streak
    )
    short_raw = (
        vol_ready
        and ofi_norm_5s <= -min_ofi
        and one_sided_pressure <= -min_press
        and max_sell_streak >= min_streak
        and not borrow_restricted
    )

    daily = _coerce_non_bool_finite_float(daily_change_pct)
    z_score = _coerce_non_bool_finite_float(vwap_z)
    session_volume = _coerce_non_bool_finite_float(session_dollar_vol)
    adv_volume = _coerce_non_bool_finite_float(adv_dollar_vol)
    chase_reason: str | None = None
    if baseline is None or baseline <= 0:
        chase_reason = "invalid_baseline_5s_volume"
    elif daily is None:
        chase_reason = "invalid_daily_change_pct"
    elif vwap_z is not None and z_score is None:
        chase_reason = "invalid_vwap_z"
    elif session_dollar_vol is not None and (session_volume is None or session_volume < 0):
        chase_reason = "invalid_session_dollar_vol"
    elif adv_dollar_vol is not None and (adv_volume is None or adv_volume < 0):
        chase_reason = "invalid_adv_dollar_vol"
    elif invalid_row:
        chase_reason = "invalid_market_row"
    elif z_score is not None and abs(z_score) >= max_vz:
        chase_reason = f"vwap_z_extended:{z_score:.2f}"
    elif abs(daily) >= max_chg:
        chase_reason = f"daily_chg_extended:{daily:.2f}%"

    signal_side: SignalSide = "NONE"
    chase_status: ChaseStatus = "NO_IGNITION"
    if chase_reason is not None:
        if vol_ready:
            chase_status = "POST_INCENTIVE_CHASE_REJECT"
    elif long_raw != short_raw:
        signal_side = "LONG" if long_raw else "SHORT"
        chase_status = "EARLY_IGNITION_PASS"

    # Strictly post-decision MTF tag: never modifies signal_side or ignition_fired
    mtf_agreement = _resolve_mtf_agreement(signal_side, mtf_direction)
    seconds, nanos = divmod(as_of_ns, _NS_PER_SEC)
    as_of_utc = (
        datetime.fromtimestamp(seconds, tz=UTC).replace(microsecond=nanos // 1000).isoformat()
    )

    return SubSecondIgnitionSnapshot(
        symbol=sym,
        as_of_ns=as_of_ns,
        as_of_utc=as_of_utc,
        track=track,
        session=session.upper(),
        last_price=last_price,
        spread_bps=spread_bps,
        daily_change_pct=daily if daily is not None else 0.0,
        vwap_z=z_score,
        ofi_1s=ofi_1s,
        ofi_5s=ofi_5s,
        ofi_15s=ofi_15s,
        ofi_60s=ofi_60s,
        ofi_norm_5s=ofi_norm_5s,
        one_sided_pressure=one_sided_pressure,
        max_buy_sweep_streak=max_buy_streak,
        max_sell_sweep_streak=max_sell_streak,
        valid_lee_ready_trades_5s=valid_5s.height,
        rejected_quote_trades_5s=rejected_5s,
        rvol_5s=rvol_5s,
        dollar_vol_5s=dollar_vol_5s,
        volume_burst_ratio_5s_vs_60s=burst_ratio,
        vpin=vpin,
        river_adwin_changepoint=cp_result.river_adwin_changepoint,
        skchange_regime_break=cp_result.skchange_regime_break,
        skchange_backend_status=cp_result.skchange_backend_status,
        skchange_backend_detail=cp_result.skchange_backend_detail,
        rth_elapsed_fraction=round(rth_frac, 6),
        signal_side=signal_side,
        ignition_fired=signal_side != "NONE",
        chase_status=chase_status,
        chase_reason=chase_reason,
        mtf_agreement=mtf_agreement,
        delays_ignition=False,
        borrow_restricted=borrow_restricted,
        ssr_active=ssr_active,
    )


def _snapshots_to_frame(
    snapshots: Sequence[SubSecondIgnitionSnapshot],
) -> pl.DataFrame:
    schema: dict[str, Any] = {
        "symbol": pl.String,
        "track": pl.String,
        "signal_side": pl.String,
        "chase_status": pl.String,
        "mtf_agreement": pl.String,
        "delays_ignition": pl.Boolean,
        "ofi_norm_5s": pl.Float64,
        "one_sided_pressure": pl.Float64,
        "rvol_5s": pl.Float64,
        "vpin": pl.Float64,
        "max_buy_sweep_streak": pl.Int64,
        "max_sell_sweep_streak": pl.Int64,
        "order_eligible": pl.Boolean,
    }
    rows = []
    for snap in snapshots:
        _check_clock(snap.as_of_ns)
        # model_copy(update=...) bypasses Pydantic's constructor validation.
        rows.append(SubSecondIgnitionSnapshot.model_validate(snap).model_dump(include=set(schema)))
    return pl.DataFrame(rows, schema=schema)


def rank_subsecond_ignition_polars(
    snapshots: Sequence[SubSecondIgnitionSnapshot],
) -> pl.DataFrame:
    """Rank sub-second ignition candidates cross-sectionally in Polars."""
    df = _snapshots_to_frame(snapshots)
    if df.is_empty():
        return df.with_columns(
            pl.lit(0.0).alias("composite_score"),
            pl.lit(0).cast(pl.Int64).alias("rank"),
        )
    w_ofi, w_press, w_rvol, w_sweep, w_vpin = _RANK_WEIGHTS
    scored = df.with_columns(
        pl.when(pl.col("chase_status") == "POST_INCENTIVE_CHASE_REJECT")
        .then(pl.lit(-1.0))
        .otherwise(
            pl.lit(w_ofi) * pl.col("ofi_norm_5s").abs().clip(0.0, 1.0)
            + pl.lit(w_press) * pl.col("one_sided_pressure").abs().clip(0.0, 1.0)
            + pl.lit(w_rvol) * (pl.col("rvol_5s").clip(0.0, 20.0) / 20.0)
            + pl.lit(w_sweep)
            * (
                pl.max_horizontal(
                    pl.col("max_buy_sweep_streak"), pl.col("max_sell_sweep_streak")
                ).clip(0, 20)
                / 20.0
            )
            + pl.lit(w_vpin) * pl.col("vpin").clip(0.0, 1.0)
        )
        .cast(pl.Float64)
        .alias("composite_score")
    )
    return (
        scored.sort(["composite_score", "symbol"], descending=[True, False])
        .with_row_index("rank", offset=1)
        .with_columns(pl.col("rank").cast(pl.Int64))
    )


def rank_subsecond_ignition_duckdb(
    snapshots: Sequence[SubSecondIgnitionSnapshot],
) -> pl.DataFrame:
    """Rank sub-second ignition candidates cross-sectionally in DuckDB SQL (parity < 1e-9)."""
    df = _snapshots_to_frame(snapshots)
    if df.is_empty():
        return df.with_columns(
            pl.lit(0.0).alias("composite_score"),
            pl.lit(0).cast(pl.Int64).alias("rank"),
        )
    w_ofi, w_press, w_rvol, w_sweep, w_vpin = _RANK_WEIGHTS
    with duckdb.connect(":memory:", config={"threads": 2, "memory_limit": "256MB"}) as conn:
        conn.register("_snaps", df)
        ranked_rows = conn.execute(
            """
            WITH scored AS (
                SELECT
                    *,
                    CAST(
                        CASE
                            WHEN chase_status = 'POST_INCENTIVE_CHASE_REJECT' THEN -1.0
                            ELSE
                                ? * LEAST(GREATEST(ABS(ofi_norm_5s), 0.0), 1.0)
                                + ? * LEAST(GREATEST(ABS(one_sided_pressure), 0.0), 1.0)
                                + ? * (LEAST(GREATEST(rvol_5s, 0.0), 20.0) / 20.0)
                                + ? * (
                                    CAST(
                                        LEAST(
                                            GREATEST(
                                                GREATEST(
                                                    max_buy_sweep_streak,
                                                    max_sell_sweep_streak
                                                ),
                                                0
                                            ),
                                            20
                                        ) AS DOUBLE
                                    ) / 20.0
                                )
                                + ? * LEAST(GREATEST(vpin, 0.0), 1.0)
                        END
                    AS DOUBLE) AS composite_score
                FROM _snaps
            )
            SELECT
                CAST(ROW_NUMBER() OVER (ORDER BY composite_score DESC, symbol ASC) AS BIGINT)
                    AS rank,
                symbol,
                track,
                signal_side,
                chase_status,
                mtf_agreement,
                delays_ignition,
                ofi_norm_5s,
                one_sided_pressure,
                rvol_5s,
                vpin,
                max_buy_sweep_streak,
                max_sell_sweep_streak,
                order_eligible,
                composite_score
            FROM scored
            ORDER BY rank ASC
            """,
            [w_ofi, w_press, w_rvol, w_sweep, w_vpin],
        ).fetchall()
    return pl.DataFrame(
        ranked_rows,
        orient="row",
        schema={
            "rank": pl.Int64,
            "symbol": pl.String,
            "track": pl.String,
            "signal_side": pl.String,
            "chase_status": pl.String,
            "mtf_agreement": pl.String,
            "delays_ignition": pl.Boolean,
            "ofi_norm_5s": pl.Float64,
            "one_sided_pressure": pl.Float64,
            "rvol_5s": pl.Float64,
            "vpin": pl.Float64,
            "max_buy_sweep_streak": pl.Int64,
            "max_sell_sweep_streak": pl.Int64,
            "order_eligible": pl.Boolean,
            "composite_score": pl.Float64,
        },
    )


def compute_rank_parity_max_abs_diff(polars_df: pl.DataFrame, duckdb_df: pl.DataFrame) -> float:
    """Return max absolute composite_score diff between Polars & DuckDB (inf on order mismatch)."""
    if polars_df.height != duckdb_df.height:
        return float("inf")
    if polars_df["symbol"].to_list() != duckdb_df["symbol"].to_list():
        return float("inf")
    if polars_df["rank"].to_list() != duckdb_df["rank"].to_list():
        return float("inf")
    if polars_df.is_empty():
        return 0.0
    diffs = [
        abs(float(a) - float(b))
        for a, b in zip(
            polars_df["composite_score"].to_list(),
            duckdb_df["composite_score"].to_list(),
            strict=True,
        )
    ]
    return max(diffs)


def estimate_decimal_stop_preview(
    *,
    entry_price: Decimal,
    side: Literal["LONG", "SHORT"],
) -> Decimal:
    """Delegate Rule-612 stop calculation exclusively to immutable ``src/tier0_sota/risk.py``."""
    from tier0_sota import risk as _risk

    entry_q = _risk.quantize_rule_612(entry_price, side=side, is_stop=False)
    return _risk.compute_capped_stop_price(entry_q, side)
