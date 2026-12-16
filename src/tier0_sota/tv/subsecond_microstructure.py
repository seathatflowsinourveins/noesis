"""Pure-upstream sub-second (`1s`/`5s`/`15s`/`60s`) SIP microstructure kernel (Wave 35).

Strict zero-self-invention implementation built solely on pinned upstreams already in
``noesis`` (``alpaca-py``, ``polars``, ``duckdb``, ``numpy``, ``scipy``, ``pydantic``,
``ml4t-engineer``) plus existing ``tier0_sota`` safety/session primitives:

- **Point-in-time Lee-Ready (1991) aggressor classification:**
  - Aligns SIP trades to strictly preceding causal NBBO quotes (``quote_ts_ns < trade_ts_ns``
    by default via ``strict_preceding_quote=True``) using Polars ``join_asof(strategy="backward")``
    WITHOUT pre-dropping
    crossed/one-sided/non-firm quotes so superseded valid quotes can never leak forward.
  - Quote-test above/below midpoint on fresh ``TWO_SIDED_VALID`` NBBO; exact midpoint
    and invalid/stale/locked/missing books fall back to pinned upstream
    ``ml4t.engineer.features.microstructure.effective_tick_rule``.
- **Cont-Kukanov-Stoikov (2014) Order Flow Imbalance (OFI):**
  - Vectorized Polars implementation (verified in tests against an independent DuckDB SQL
    oracle to ``abs(diff) < 1e-9``) over valid consecutive NBBO updates with session/gap
    resets, plus resting order-book
    imbalance (``ml4t.engineer.features.microstructure.bid_ask_imbalance``) and Stoikov
    micro-price (``ml4t.engineer.features.microstructure.weighted_mid_price``).
- **One-sided order-submission tick sweep streaks & pressure imbalance:**
  - Strictly causal Polars ``rle_id`` directional sweep streak lengths, aggressive
    quote-lifting/hitting trade ratio, SIP ISO (``F``) sweep share, FINRA TRF (``D``)
    darkpool share, and directional quote-step pressure.
- **VPIN (Easley, Lopez de Prado & O'Hara 2012) & volume-velocity bursts:**
  - Exact piecewise-linear vectorized ``numpy`` volume-clock bucketing over Lee-Ready
    signed trade volume (plus optional ``scipy.stats.norm.cdf`` Bulk Volume Classification
    for quote-less bar streams), strictly causal completed-bucket VPIN + signed informed
    flow bias, and trailing ``1s``/``5s``/``15s``/``60s`` ``rvol_5s`` & ``dollar_vol_5s``.
- **Fail-closed safety & causality:**
  - Unconditionally rejects sealed holdout ``2026-10-02..2026-10-15`` (UTC and ET via
    ``is_sealed_holdout_timestamp``), rejects naive timestamps / non-finite prices /
    negative sizes, and uses zero ``assert`` statements (identical under ``python -O``).
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any, Final, Literal
from zoneinfo import ZoneInfo

import numpy as np
import polars as pl
from alpaca.data.enums import DataFeed
from alpaca.data.models import Quote, Trade
from alpaca.data.requests import StockQuotesRequest, StockTradesRequest
from ml4t.engineer.features.microstructure import (
    bid_ask_imbalance,
    effective_tick_rule,
    weighted_mid_price,
)
from pydantic import BaseModel, ConfigDict, Field, field_validator
from scipy import stats as scipy_stats

from tier0_sota import engine as _eng
from tier0_sota.live.alert_pregate import is_sealed_holdout_timestamp

MICROSTRUCTURE_SCHEMA_VERSION: Final[Literal["tier0.w35-subsec-microstructure.v1"]] = (
    "tier0.w35-subsec-microstructure.v1"
)
PRIMARY_HORIZON_SECONDS: Final[tuple[Literal[1], Literal[5], Literal[15], Literal[60]]] = (
    1,
    5,
    15,
    60,
)
DEFAULT_MAX_QUOTE_AGE_SEC: Final[float] = 5.0
HARD_MAX_QUOTE_AGE_SEC: Final[float] = 60.0
DEFAULT_VPIN_WINDOW_BUCKETS: Final[int] = 20
DEFAULT_MIN_VPIN_BUCKETS: Final[int] = 5
_NS_PER_SEC: Final[int] = 1_000_000_000
# Plausible UTC epoch nanosecond bounds [2000-01-01, 2100-01-01) — fail closed on s/ms/us units.
MIN_PLAUSIBLE_EPOCH_NS: Final[int] = 946_684_800_000_000_000
MAX_PLAUSIBLE_EPOCH_NS: Final[int] = 4_102_444_800_000_000_000
DEFAULT_MAX_OFI_QUOTE_GAP_NS: Final[int] = 300 * _NS_PER_SEC
_MIDPOINT_REL_TOL: Final[float] = 1e-12
_VPIN_BUCKET_REL_TOL: Final[float] = 1e-12
_NY_TZ: Final[ZoneInfo] = ZoneInfo("America/New_York")
_EPOCH_UTC: Final[datetime] = datetime(1970, 1, 1, tzinfo=UTC)

# ADR-0053 UTP §3.3 / CTA CQS non-firm & closed quote condition codes excluded from firm NBBO.
NON_FIRM_QUOTE_CONDITIONS: Final[frozenset[str]] = frozenset({"L", "N", "U"})
# CTA/UTP non-last-sale / out-of-sequence / average-price / derivative trade conditions.
NON_LAST_SALE_TRADE_CONDITIONS: Final[frozenset[str]] = frozenset({"Z", "U", "W", "4"})
ISO_TRADE_CONDITION: Final[str] = "F"
FINRA_TRF_EXCHANGE: Final[str] = "D"

QuoteBookState = Literal[
    "TWO_SIDED_VALID",
    "LOCKED",
    "CROSSED",
    "ONE_SIDED",
    "NON_FIRM",
    "STALE",
    "MISSING",
]
LeeReadyMethod = Literal["QUOTE_TEST", "TICK_TEST", "UNCLASSIFIED"]
Rvol5sSource = Literal["PRIOR_TOD_BASELINE", "CAUSAL_PRIOR_TRAILING", "NO_PRIOR_BASELINE"]

TRADE_FRAME_SCHEMA: Final[dict[str, pl.DataType]] = {
    "symbol": pl.Utf8(),
    "ts_ns": pl.Int64(),
    "price": pl.Float64(),
    "size": pl.Float64(),
    "exchange": pl.Utf8(),
    "conditions": pl.Utf8(),
}

QUOTE_FRAME_SCHEMA: Final[dict[str, pl.DataType]] = {
    "symbol": pl.Utf8(),
    "ts_ns": pl.Int64(),
    "bid_price": pl.Float64(),
    "bid_size": pl.Float64(),
    "ask_price": pl.Float64(),
    "ask_size": pl.Float64(),
    "conditions": pl.Utf8(),
}


class MicrostructureCausalError(ValueError):
    """Raised fail-closed on lookahead, sealed-holdout, or invalid timestamp/price inputs."""


class SealedHoldoutViolationError(MicrostructureCausalError):
    """Raised fail-closed when any SIP timestamp lands in sealed holdout 2026-10-02..2026-10-15."""


# ---------------------------------------------------------------------------
# Timestamp, Symbol & Numeric Helpers (Fail-Closed, Zero Assert)
# ---------------------------------------------------------------------------


def clean_symbol(raw: Any) -> str:
    """Normalize ticker symbol (stripping optional TV ``EXCHANGE:`` prefix) fail-closed."""
    if not isinstance(raw, str) or not raw.strip():
        raise MicrostructureCausalError(f"symbol must be non-empty string, got {raw!r}")
    cleaned = raw.strip().upper()
    if ":" in cleaned:
        _, cleaned = cleaned.rsplit(":", 1)
        cleaned = cleaned.strip()
    if not cleaned:
        raise MicrostructureCausalError(f"malformed exchange-prefixed symbol: {raw!r}")
    return cleaned


def utc_datetime_to_ns(dt: datetime, *, field_name: str = "ts_utc") -> int:
    """Convert timezone-aware datetime to UTC int64 nanoseconds with sealed-holdout check."""
    if not isinstance(dt, datetime) or dt.tzinfo is None or dt.utcoffset() is None:
        raise MicrostructureCausalError(f"{field_name} must be timezone-aware datetime, got {dt!r}")
    utc_dt = dt.astimezone(UTC)
    if is_sealed_holdout_timestamp(utc_dt):
        raise SealedHoldoutViolationError(
            f"{field_name} falls inside sealed holdout 2026-10-02..2026-10-15: {utc_dt.isoformat()}"
        )
    delta = utc_dt - _EPOCH_UTC
    ts_ns = (delta.days * 86_400 + delta.seconds) * _NS_PER_SEC + delta.microseconds * 1_000
    if ts_ns < MIN_PLAUSIBLE_EPOCH_NS or ts_ns >= MAX_PLAUSIBLE_EPOCH_NS:
        raise MicrostructureCausalError(
            f"{field_name} outside plausible UTC epoch [2000-01-01, 2100-01-01): "
            f"{utc_dt.isoformat()}"
        )
    return ts_ns


def ns_to_utc_datetime(ts_ns: int, *, field_name: str = "ts_ns") -> datetime:
    """Convert UTC int64 nanoseconds to timezone-aware UTC datetime with sealed-holdout check."""
    if (
        isinstance(ts_ns, bool)
        or not isinstance(ts_ns, int)
        or ts_ns < MIN_PLAUSIBLE_EPOCH_NS
        or ts_ns >= MAX_PLAUSIBLE_EPOCH_NS
    ):
        raise MicrostructureCausalError(
            f"{field_name} must be plausible UTC epoch ns in "
            f"[{MIN_PLAUSIBLE_EPOCH_NS}, {MAX_PLAUSIBLE_EPOCH_NS}) (check s/ms/us unit mismatch), "
            f"got {ts_ns!r}"
        )
    sec, rem_ns = divmod(ts_ns, _NS_PER_SEC)
    try:
        dt = _EPOCH_UTC + timedelta(seconds=sec, microseconds=rem_ns // 1_000)
    except OverflowError as exc:
        raise MicrostructureCausalError(f"{field_name} epoch out of range: {ts_ns!r}") from exc
    if is_sealed_holdout_timestamp(dt):
        raise SealedHoldoutViolationError(
            f"{field_name} falls inside sealed holdout 2026-10-02..2026-10-15: {dt.isoformat()}"
        )
    return dt


def parse_timestamp_to_ns(value: Any, *, field_name: str = "timestamp") -> int:
    """Parse timezone-aware datetime, ISO-8601 UTC string, or positive int64 epoch ns."""
    if isinstance(value, bool):
        raise MicrostructureCausalError(f"{field_name} cannot be bool")
    if isinstance(value, datetime):
        return utc_datetime_to_ns(value, field_name=field_name)
    if isinstance(value, int):
        if value <= 0:
            raise MicrostructureCausalError(f"{field_name} epoch ns must be > 0, got {value!r}")
        ns_to_utc_datetime(value, field_name=field_name)
        return value
    if isinstance(value, str) and value.strip():
        raw = value.strip()
        if raw.endswith(("Z", "z")):
            raw = f"{raw[:-1]}+00:00"
        frac_extra_ns = 0
        if "." in raw:
            head, tail = raw.split(".", 1)
            tz_pos = len(tail)
            for idx, ch in enumerate(tail):
                if ch in ("+", "-"):
                    tz_pos = idx
                    break
            frac = tail[:tz_pos]
            tz_part = tail[tz_pos:]
            if not frac.isdigit() or len(frac) > 9:
                raise MicrostructureCausalError(
                    f"{field_name} has invalid fractional seconds: {value!r}"
                )
            padded = frac.ljust(9, "0")
            frac_extra_ns = int(padded[6:9])
            raw = f"{head}.{padded[:6]}{tz_part}"
        try:
            dt = datetime.fromisoformat(raw)
        except ValueError as exc:
            raise MicrostructureCausalError(
                f"{field_name} is not valid ISO-8601: {value!r}"
            ) from exc
        return utc_datetime_to_ns(dt, field_name=field_name) + frac_extra_ns
    raise MicrostructureCausalError(
        f"{field_name} must be tz-aware datetime, ISO-8601 string, or int64 ns, got {value!r}"
    )


def _format_conditions(raw: Any) -> str:
    if raw is None:
        return ""
    if isinstance(raw, str):
        return ",".join(tok.strip().upper() for tok in raw.split(",") if tok.strip())
    if isinstance(raw, Sequence) and not isinstance(raw, (bytes, bytearray)):
        tokens = [str(item).strip().upper() for item in raw if str(item).strip()]
        return ",".join(tokens)
    return str(raw).strip().upper()


def _require_finite_float(
    value: Any,
    *,
    field_name: str,
    strictly_positive: bool = False,
    non_negative: bool = False,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, Decimal)):
        raise MicrostructureCausalError(f"{field_name} must be numeric, got {value!r}")
    out = float(value)
    if not math.isfinite(out):
        raise MicrostructureCausalError(f"{field_name} must be finite, got {value!r}")
    if strictly_positive and out <= 0.0:
        raise MicrostructureCausalError(f"{field_name} must be > 0, got {out!r}")
    if non_negative and out < 0.0:
        raise MicrostructureCausalError(f"{field_name} must be >= 0, got {out!r}")
    return out


def _assert_frame_no_sealed_holdout(df: pl.DataFrame, *, col: str, context: str) -> None:
    """Fail closed if any int64 nanosecond UTC timestamp falls in 2026-10-02..2026-10-15."""
    if df.is_empty():
        return
    if df.get_column(col).null_count() > 0:
        raise MicrostructureCausalError(f"{context}.{col} contains null timestamps")
    min_ns_raw = df.get_column(col).min()
    max_ns_raw = df.get_column(col).max()
    if (
        not isinstance(min_ns_raw, int)
        or not isinstance(max_ns_raw, int)
        or min_ns_raw < MIN_PLAUSIBLE_EPOCH_NS
        or max_ns_raw >= MAX_PLAUSIBLE_EPOCH_NS
    ):
        raise MicrostructureCausalError(
            f"{context}.{col} contains implausible epoch ns "
            f"(min={min_ns_raw!r}, max={max_ns_raw!r}); expected UTC nanoseconds >= 2000-01-01 "
            "(possible s/ms/us unit mismatch)"
        )
    ts_utc_expr = pl.from_epoch(pl.col(col), time_unit="ns").dt.replace_time_zone("UTC")
    utc_date = ts_utc_expr.dt.date()
    et_date = ts_utc_expr.dt.convert_time_zone("America/New_York").dt.date()
    start_d = pl.date(2026, 10, 2)
    end_d = pl.date(2026, 10, 15)
    holdout_mask = utc_date.is_between(start_d, end_d) | et_date.is_between(start_d, end_d)
    bad = df.filter(holdout_mask)
    if not bad.is_empty():
        first_ns = int(bad.get_column(col)[0])
        sec, rem_ns = divmod(first_ns, _NS_PER_SEC)
        first_dt = _EPOCH_UTC + timedelta(seconds=sec, microseconds=rem_ns // 1_000)
        raise SealedHoldoutViolationError(
            f"{context} contains {bad.height} row(s) inside sealed holdout "
            f"2026-10-02..2026-10-15 (first: {first_dt.isoformat()})"
        )


# ---------------------------------------------------------------------------
# Canonical SIP Trades & Quotes Frame Normalization & Alpaca/Parquet Readers
# ---------------------------------------------------------------------------


def select_alpaca_sip_feed_plan(ts_utc: datetime) -> tuple[str, tuple[DataFeed, ...]]:
    """Delegate 24/5 session & Alpaca SIP/BOATS feed plan strictly to ``tier0_sota.engine``."""
    ts_ns = utc_datetime_to_ns(ts_utc, field_name="ts_utc")
    session = _eng.classify_us_equity_session_et(ts_ns)
    if session == "CLOSED":
        raise MicrostructureCausalError(
            f"US equity session is CLOSED at {ts_utc.astimezone(UTC).isoformat()}"
        )
    if session != "OVERNIGHT":
        return session, (DataFeed.SIP,)
    dt_et = ts_utc.astimezone(_NY_TZ)
    post_cutover = dt_et.date() >= _eng.SIP_23X5_CUTOVER_DATE
    is_boats_only = _eng.is_sip_dark_boats_overnight_window_et(ts_ns)
    if not post_cutover or is_boats_only:
        return "OVERNIGHT", (DataFeed.BOATS,)
    return "OVERNIGHT", (DataFeed.SIP, DataFeed.BOATS)


def normalize_trades_frame(
    trades: pl.DataFrame | Sequence[Trade | Mapping[str, Any]],
) -> pl.DataFrame:
    """Normalize SIP trades into canonical sorted Polars DataFrame (zero lookahead / no holdout)."""
    if isinstance(trades, pl.DataFrame):
        if trades.is_empty():
            return pl.DataFrame(schema=TRADE_FRAME_SCHEMA)
        cols = set(trades.columns)
        ts_col = "ts_ns" if "ts_ns" in cols else ("timestamp" if "timestamp" in cols else None)
        if ts_col is None:
            raise MicrostructureCausalError("trades frame requires 'ts_ns' or 'timestamp' column")
        for req in ("symbol", "price", "size"):
            if req not in cols:
                raise MicrostructureCausalError(f"trades frame missing required column {req!r}")
        working = trades
        if ts_col == "timestamp":
            dtype = working.schema["timestamp"]
            if isinstance(dtype, pl.Datetime):
                if dtype.time_zone is None:
                    raise MicrostructureCausalError("trades.timestamp must be timezone-aware")
                ts_expr = (
                    pl.col("timestamp")
                    .dt.convert_time_zone("UTC")
                    .dt.epoch(time_unit="ns")
                    .cast(pl.Int64)
                )
            elif dtype in (pl.Int64, pl.UInt64):
                ts_expr = pl.col("timestamp").cast(pl.Int64)
            else:
                parsed_ns = [
                    parse_timestamp_to_ns(v, field_name="trades.timestamp")
                    for v in working.get_column("timestamp").to_list()
                ]
                working = working.with_columns(pl.Series("ts_ns", parsed_ns, dtype=pl.Int64))
                ts_expr = pl.col("ts_ns")
            working = working.with_columns(ts_expr.alias("ts_ns"))
        else:
            if working.schema["ts_ns"] not in (pl.Int64, pl.UInt64):
                raise MicrostructureCausalError(
                    f"trades.ts_ns must be Int64, got {working.schema['ts_ns']}"
                )
            working = working.with_columns(pl.col("ts_ns").cast(pl.Int64))

        exch_expr = (
            pl.col("exchange").cast(pl.Utf8).fill_null("").str.strip_chars().str.to_uppercase()
            if "exchange" in cols
            else pl.lit("")
        )
        if "conditions" in cols:
            if isinstance(working.schema["conditions"], pl.List):
                cond_expr = (
                    pl.col("conditions")
                    .list.eval(pl.element().cast(pl.Utf8).str.strip_chars().str.to_uppercase())
                    .list.filter(pl.element().is_not_null() & (pl.element() != ""))
                    .list.join(",")
                    .fill_null("")
                )
            else:
                cond_expr = (
                    pl.col("conditions")
                    .cast(pl.Utf8)
                    .fill_null("")
                    .str.split(",")
                    .list.eval(pl.element().str.strip_chars().str.to_uppercase())
                    .list.filter(pl.element() != "")
                    .list.join(",")
                )
        else:
            cond_expr = pl.lit("")

        df = working.select(
            pl.col("symbol")
            .cast(pl.Utf8)
            .str.strip_chars()
            .str.to_uppercase()
            .str.split(":")
            .list.last()
            .str.strip_chars()
            .alias("symbol"),
            pl.col("ts_ns").cast(pl.Int64),
            pl.col("price").cast(pl.Float64),
            pl.col("size").cast(pl.Float64),
            exch_expr.alias("exchange"),
            cond_expr.alias("conditions"),
        )
    else:
        rows: list[dict[str, Any]] = []
        for idx, item in enumerate(trades):
            if isinstance(item, Mapping):
                raw_sym = item.get("symbol") or item.get("S")
                raw_ts = (
                    item.get("ts_ns")
                    if item.get("ts_ns") is not None
                    else (item.get("timestamp") or item.get("t"))
                )
                raw_px = item.get("price") if item.get("price") is not None else item.get("p")
                raw_sz = item.get("size") if item.get("size") is not None else item.get("s")
                raw_ex = item.get("exchange") or item.get("x") or ""
                raw_cond = item.get("conditions") or item.get("c")
            else:
                raw_sym = getattr(item, "symbol", None)
                raw_ts = getattr(item, "timestamp", None)
                raw_px = getattr(item, "price", None)
                raw_sz = getattr(item, "size", None)
                raw_ex = getattr(item, "exchange", "") or ""
                raw_cond = getattr(item, "conditions", None)
            rows.append(
                {
                    "symbol": clean_symbol(raw_sym),
                    "ts_ns": parse_timestamp_to_ns(raw_ts, field_name=f"trades[{idx}].timestamp"),
                    "price": _require_finite_float(
                        raw_px, field_name=f"trades[{idx}].price", strictly_positive=True
                    ),
                    "size": _require_finite_float(
                        raw_sz, field_name=f"trades[{idx}].size", strictly_positive=True
                    ),
                    "exchange": str(raw_ex).strip().upper(),
                    "conditions": _format_conditions(raw_cond),
                }
            )
        if not rows:
            return pl.DataFrame(schema=TRADE_FRAME_SCHEMA)
        df = pl.DataFrame(rows, schema=TRADE_FRAME_SCHEMA)

    if df.filter(pl.col("symbol").is_null() | (pl.col("symbol") == "")).height > 0:
        raise MicrostructureCausalError("trades contains empty/null symbol")
    invalid_num = df.filter(
        pl.col("price").is_null()
        | pl.col("price").is_nan()
        | pl.col("price").is_infinite()
        | (pl.col("price") <= 0.0)
        | pl.col("size").is_null()
        | pl.col("size").is_nan()
        | pl.col("size").is_infinite()
        | (pl.col("size") <= 0.0)
    )
    if invalid_num.height > 0:
        raise MicrostructureCausalError(
            f"trades contains {invalid_num.height} row(s) with non-finite or non-positive "
            "price/size"
        )
    _assert_frame_no_sealed_holdout(df, col="ts_ns", context="trades")
    return df.with_row_index("_seq").sort(["ts_ns", "symbol", "_seq"]).drop("_seq")


def normalize_quotes_frame(
    quotes: pl.DataFrame | Sequence[Quote | Mapping[str, Any]],
) -> pl.DataFrame:
    """Normalize SIP quotes into canonical sorted Polars DataFrame.

    Retains crossed, locked, one-sided, and non-firm quotes intact so downstream
    point-in-time joins never fall back to stale superseded valid quotes.
    """
    if isinstance(quotes, pl.DataFrame):
        if quotes.is_empty():
            return pl.DataFrame(schema=QUOTE_FRAME_SCHEMA)
        cols = set(quotes.columns)
        ts_col = "ts_ns" if "ts_ns" in cols else ("timestamp" if "timestamp" in cols else None)
        if ts_col is None:
            raise MicrostructureCausalError("quotes frame requires 'ts_ns' or 'timestamp' column")
        for req in ("symbol", "bid_price", "bid_size", "ask_price", "ask_size"):
            if req not in cols:
                raise MicrostructureCausalError(f"quotes frame missing required column {req!r}")
        working = quotes
        if ts_col == "timestamp":
            dtype = working.schema["timestamp"]
            if isinstance(dtype, pl.Datetime):
                if dtype.time_zone is None:
                    raise MicrostructureCausalError("quotes.timestamp must be timezone-aware")
                ts_expr = (
                    pl.col("timestamp")
                    .dt.convert_time_zone("UTC")
                    .dt.epoch(time_unit="ns")
                    .cast(pl.Int64)
                )
            elif dtype in (pl.Int64, pl.UInt64):
                ts_expr = pl.col("timestamp").cast(pl.Int64)
            else:
                parsed_ns = [
                    parse_timestamp_to_ns(v, field_name="quotes.timestamp")
                    for v in working.get_column("timestamp").to_list()
                ]
                working = working.with_columns(pl.Series("ts_ns", parsed_ns, dtype=pl.Int64))
                ts_expr = pl.col("ts_ns")
            working = working.with_columns(ts_expr.alias("ts_ns"))
        else:
            if working.schema["ts_ns"] not in (pl.Int64, pl.UInt64):
                raise MicrostructureCausalError(
                    f"quotes.ts_ns must be Int64, got {working.schema['ts_ns']}"
                )
            working = working.with_columns(pl.col("ts_ns").cast(pl.Int64))

        if "conditions" in cols:
            if isinstance(working.schema["conditions"], pl.List):
                cond_expr = (
                    pl.col("conditions")
                    .list.eval(pl.element().cast(pl.Utf8).str.strip_chars().str.to_uppercase())
                    .list.filter(pl.element().is_not_null() & (pl.element() != ""))
                    .list.join(",")
                    .fill_null("")
                )
            else:
                cond_expr = (
                    pl.col("conditions")
                    .cast(pl.Utf8)
                    .fill_null("")
                    .str.split(",")
                    .list.eval(pl.element().str.strip_chars().str.to_uppercase())
                    .list.filter(pl.element() != "")
                    .list.join(",")
                )
        else:
            cond_expr = pl.lit("")

        df = working.select(
            pl.col("symbol")
            .cast(pl.Utf8)
            .str.strip_chars()
            .str.to_uppercase()
            .str.split(":")
            .list.last()
            .str.strip_chars()
            .alias("symbol"),
            pl.col("ts_ns").cast(pl.Int64),
            pl.col("bid_price").cast(pl.Float64).fill_null(0.0),
            pl.col("bid_size").cast(pl.Float64).fill_null(0.0),
            pl.col("ask_price").cast(pl.Float64).fill_null(0.0),
            pl.col("ask_size").cast(pl.Float64).fill_null(0.0),
            cond_expr.alias("conditions"),
        )
    else:
        rows: list[dict[str, Any]] = []
        for idx, item in enumerate(quotes):
            if isinstance(item, Mapping):
                raw_sym = item.get("symbol") or item.get("S")
                raw_ts = (
                    item.get("ts_ns")
                    if item.get("ts_ns") is not None
                    else (item.get("timestamp") or item.get("t"))
                )
                bp = item.get("bid_price") if item.get("bid_price") is not None else item.get("bp")
                bs = item.get("bid_size") if item.get("bid_size") is not None else item.get("bs")
                ap = item.get("ask_price") if item.get("ask_price") is not None else item.get("ap")
                asz = item.get("ask_size") if item.get("ask_size") is not None else item.get("as")
                raw_cond = item.get("conditions") or item.get("c")
            else:
                raw_sym = getattr(item, "symbol", None)
                raw_ts = getattr(item, "timestamp", None)
                bp = getattr(item, "bid_price", None)
                bs = getattr(item, "bid_size", None)
                ap = getattr(item, "ask_price", None)
                asz = getattr(item, "ask_size", None)
                raw_cond = getattr(item, "conditions", None)
            rows.append(
                {
                    "symbol": clean_symbol(raw_sym),
                    "ts_ns": parse_timestamp_to_ns(raw_ts, field_name=f"quotes[{idx}].timestamp"),
                    "bid_price": _require_finite_float(
                        0.0 if bp is None else bp,
                        field_name=f"quotes[{idx}].bid_price",
                        non_negative=True,
                    ),
                    "bid_size": _require_finite_float(
                        0.0 if bs is None else bs,
                        field_name=f"quotes[{idx}].bid_size",
                        non_negative=True,
                    ),
                    "ask_price": _require_finite_float(
                        0.0 if ap is None else ap,
                        field_name=f"quotes[{idx}].ask_price",
                        non_negative=True,
                    ),
                    "ask_size": _require_finite_float(
                        0.0 if asz is None else asz,
                        field_name=f"quotes[{idx}].ask_size",
                        non_negative=True,
                    ),
                    "conditions": _format_conditions(raw_cond),
                }
            )
        if not rows:
            return pl.DataFrame(schema=QUOTE_FRAME_SCHEMA)
        df = pl.DataFrame(rows, schema=QUOTE_FRAME_SCHEMA)

    if df.filter(pl.col("symbol").is_null() | (pl.col("symbol") == "")).height > 0:
        raise MicrostructureCausalError("quotes contains empty/null symbol")
    invalid_num = df.filter(
        pl.col("bid_price").is_nan()
        | pl.col("bid_price").is_infinite()
        | (pl.col("bid_price") < 0.0)
        | pl.col("bid_size").is_nan()
        | pl.col("bid_size").is_infinite()
        | (pl.col("bid_size") < 0.0)
        | pl.col("ask_price").is_nan()
        | pl.col("ask_price").is_infinite()
        | (pl.col("ask_price") < 0.0)
        | pl.col("ask_size").is_nan()
        | pl.col("ask_size").is_infinite()
        | (pl.col("ask_size") < 0.0)
    )
    if invalid_num.height > 0:
        raise MicrostructureCausalError(
            f"quotes contains {invalid_num.height} row(s) with non-finite or negative price/size"
        )
    _assert_frame_no_sealed_holdout(df, col="ts_ns", context="quotes")
    return df.with_row_index("_seq").sort(["ts_ns", "symbol", "_seq"]).drop("_seq")


def load_sip_parquet_pair(
    trades_parquet_path: Path,
    quotes_parquet_path: Path | None = None,
    *,
    symbols: Sequence[str] | None = None,
    start_utc: datetime | None = None,
    end_utc: datetime | None = None,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Load historical SIP Trades and optional Quotes Parquet strictly within causal bounds."""
    if not trades_parquet_path.is_file():
        raise FileNotFoundError(f"Trades parquet not found: {trades_parquet_path}")
    trades_df = normalize_trades_frame(pl.read_parquet(trades_parquet_path))
    if quotes_parquet_path is not None:
        if not quotes_parquet_path.is_file():
            raise FileNotFoundError(f"Quotes parquet not found: {quotes_parquet_path}")
        quotes_df = normalize_quotes_frame(pl.read_parquet(quotes_parquet_path))
    else:
        quotes_df = pl.DataFrame(schema=QUOTE_FRAME_SCHEMA)

    sym_set = {clean_symbol(s) for s in symbols} if symbols is not None else None
    start_ns = utc_datetime_to_ns(start_utc, field_name="start_utc") if start_utc else None
    end_ns = utc_datetime_to_ns(end_utc, field_name="end_utc") if end_utc else None
    if start_ns is not None and end_ns is not None and end_ns < start_ns:
        raise MicrostructureCausalError("end_utc must be >= start_utc")

    if sym_set is not None:
        trades_df = trades_df.filter(pl.col("symbol").is_in(sorted(sym_set)))
        quotes_df = quotes_df.filter(pl.col("symbol").is_in(sorted(sym_set)))
    if start_ns is not None:
        trades_df = trades_df.filter(pl.col("ts_ns") >= start_ns)
        quotes_df = quotes_df.filter(pl.col("ts_ns") >= start_ns)
    if end_ns is not None:
        trades_df = trades_df.filter(pl.col("ts_ns") <= end_ns)
        quotes_df = quotes_df.filter(pl.col("ts_ns") <= end_ns)
    return trades_df, quotes_df


def fetch_alpaca_sip_trades_and_quotes(
    client: Any,
    symbols: Sequence[str],
    *,
    start_utc: datetime,
    end_utc: datetime,
    feed: DataFeed | None = None,
    limit: int | None = None,
    fail_on_truncation: bool = True,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Fetch SIP Trades & Quotes via official ``alpaca-py`` requests (read-only, zero raw HTTP)."""
    cleaned = sorted({clean_symbol(s) for s in symbols})
    if not cleaned:
        raise MicrostructureCausalError("symbols must be non-empty")
    start_ns = utc_datetime_to_ns(start_utc, field_name="start_utc")
    end_ns = utc_datetime_to_ns(end_utc, field_name="end_utc")
    if end_ns < start_ns:
        raise MicrostructureCausalError("end_utc must be >= start_utc")

    resolved_feed = feed
    if resolved_feed is None:
        _, feeds = select_alpaca_sip_feed_plan(end_utc)
        resolved_feed = feeds[0]

    trade_req = StockTradesRequest(
        symbol_or_symbols=cleaned,
        start=start_utc.astimezone(UTC),
        end=end_utc.astimezone(UTC),
        feed=resolved_feed,
        limit=limit,
    )
    quote_req = StockQuotesRequest(
        symbol_or_symbols=cleaned,
        start=start_utc.astimezone(UTC),
        end=end_utc.astimezone(UTC),
        feed=resolved_feed,
        limit=limit,
    )

    trade_resp = client.get_stock_trades(trade_req)
    quote_resp = client.get_stock_quotes(quote_req)

    def _flatten(resp: Any) -> list[Any]:
        data_map = getattr(resp, "data", resp)
        items: list[Any] = []
        if isinstance(data_map, Mapping):
            for sym_key in sorted(data_map):
                vals = data_map[sym_key]
                if vals:
                    items.extend(vals)
        elif isinstance(data_map, Sequence):
            items.extend(data_map)
        return items

    raw_trades = _flatten(trade_resp)
    raw_quotes = _flatten(quote_resp)
    if fail_on_truncation and limit is not None:
        if len(raw_trades) >= limit:
            raise MicrostructureCausalError(
                f"Alpaca trades response hit limit={limit} (possible silent truncation)"
            )
        if len(raw_quotes) >= limit:
            raise MicrostructureCausalError(
                f"Alpaca quotes response hit limit={limit} (possible silent truncation)"
            )
    trades_df = normalize_trades_frame(raw_trades)
    quotes_df = normalize_quotes_frame(raw_quotes)
    trades_df = trades_df.filter((pl.col("ts_ns") >= start_ns) & (pl.col("ts_ns") <= end_ns))
    quotes_df = quotes_df.filter((pl.col("ts_ns") >= start_ns) & (pl.col("ts_ns") <= end_ns))
    return trades_df, quotes_df


# ---------------------------------------------------------------------------
# 1. Quote Integrity & Cont-Kukanov-Stoikov (2014) Order Flow Imbalance (OFI)
# ---------------------------------------------------------------------------


def _quote_book_state_expr(
    *,
    bid_p: str = "bid_price",
    bid_s: str = "bid_size",
    ask_p: str = "ask_price",
    ask_s: str = "ask_size",
    cond: str = "conditions",
) -> pl.Expr:
    bp = pl.col(bid_p)
    bs = pl.col(bid_s)
    ap = pl.col(ask_p)
    asz = pl.col(ask_s)
    non_firm = (
        pl.col(cond)
        .fill_null("")
        .str.split(",")
        .list.eval(pl.element().is_in(sorted(NON_FIRM_QUOTE_CONDITIONS)))
        .list.any()
    )
    bid_ok = (bp > 0.0) & (bs > 0.0)
    ask_ok = (ap > 0.0) & (asz > 0.0)
    return (
        pl.when(bp.is_null() | ap.is_null() | (~bid_ok & ~ask_ok))
        .then(pl.lit("MISSING"))
        .when(non_firm)
        .then(pl.lit("NON_FIRM"))
        .when(~bid_ok | ~ask_ok)
        .then(pl.lit("ONE_SIDED"))
        .when((ap - bp) < -(pl.max_horizontal(pl.lit(1.0), bp.abs(), ap.abs()) * _MIDPOINT_REL_TOL))
        .then(pl.lit("CROSSED"))
        .when(
            (ap - bp).abs()
            <= (pl.max_horizontal(pl.lit(1.0), bp.abs(), ap.abs()) * _MIDPOINT_REL_TOL)
        )
        .then(pl.lit("LOCKED"))
        .otherwise(pl.lit("TWO_SIDED_VALID"))
    )


def compute_cks_ofi_polars(
    quotes: pl.DataFrame | Sequence[Quote | Mapping[str, Any]],
    *,
    max_quote_gap_ns: int = DEFAULT_MAX_OFI_QUOTE_GAP_NS,
) -> pl.DataFrame:
    """Compute Cont-Kukanov-Stoikov (2014) quote-level OFI + upstream ML4T book features.

    Strictly causal (``shift(1).over("symbol")``). Invalid/crossed/non-firm quote rows
    produce ``ofi_event = 0.0`` and reset the baseline so no delta is ever computed
    across a broken book.

    Delegates resting book imbalance and Stoikov (2018) weighted micro-price to pinned
    upstream ``ml4t.engineer.features.microstructure``.
    """
    qdf = normalize_quotes_frame(quotes)
    if qdf.is_empty():
        return pl.DataFrame(
            schema={
                **QUOTE_FRAME_SCHEMA,
                "quote_book_state": pl.Utf8(),
                "mid_price": pl.Float64(),
                "spread_bps": pl.Float64(),
                "book_imbalance": pl.Float64(),
                "weighted_mid": pl.Float64(),
                "microprice_edge_bps": pl.Float64(),
                "ofi_bid_flow": pl.Float64(),
                "ofi_ask_flow": pl.Float64(),
                "ofi_event": pl.Float64(),
                "ofi_abs_flow": pl.Float64(),
                "bid_step_up": pl.Int8(),
                "ask_step_down": pl.Int8(),
            }
        )

    if (
        isinstance(max_quote_gap_ns, bool)
        or not isinstance(max_quote_gap_ns, int)
        or max_quote_gap_ns <= 0
    ):
        raise MicrostructureCausalError(
            f"max_quote_gap_ns must be positive int, got {max_quote_gap_ns!r}"
        )
    ordered = (
        qdf.with_row_index("_seq")
        .sort(["symbol", "ts_ns", "_seq"])
        .with_columns(
            _quote_book_state_expr().alias("quote_book_state"),
            pl.from_epoch(pl.col("ts_ns"), time_unit="ns")
            .dt.replace_time_zone("UTC")
            .dt.convert_time_zone("America/New_York")
            .dt.date()
            .alias("_et_date"),
        )
    )

    is_valid = pl.col("quote_book_state") == "TWO_SIDED_VALID"
    prev_valid = is_valid.shift(1).over("symbol").fill_null(False)
    prev_ts = pl.col("ts_ns").shift(1).over("symbol")
    prev_et_date = pl.col("_et_date").shift(1).over("symbol")
    gap_ok = (
        prev_ts.is_not_null()
        & ((pl.col("ts_ns") - prev_ts) >= 0)
        & ((pl.col("ts_ns") - prev_ts) <= pl.lit(max_quote_gap_ns, dtype=pl.Int64))
        & (pl.col("_et_date") == prev_et_date)
    )
    pair_valid = is_valid & prev_valid & gap_ok

    bp = pl.col("bid_price")
    bs = pl.col("bid_size")
    ap = pl.col("ask_price")
    asz = pl.col("ask_size")
    prev_bp = bp.shift(1).over("symbol")
    prev_bs = bs.shift(1).over("symbol")
    prev_ap = ap.shift(1).over("symbol")
    prev_asz = asz.shift(1).over("symbol")

    # Cont, Kukanov & Stoikov (2014) eq. (1):
    #   e^B_n = I{P^B_n >= P^B_{n-1}} q^B_n - I{P^B_n <= P^B_{n-1}} q^B_{n-1}
    #   e^A_n = I{P^A_n <= P^A_{n-1}} q^A_n - I{P^A_n >= P^A_{n-1}} q^A_{n-1}
    #   e_n   = e^B_n - e^A_n
    ofi_bid_flow = (
        pl.when(pair_valid)
        .then(
            pl.when(bp >= prev_bp).then(bs).otherwise(0.0)
            - pl.when(bp <= prev_bp).then(prev_bs).otherwise(0.0)
        )
        .otherwise(0.0)
    )
    ofi_ask_flow = (
        pl.when(pair_valid)
        .then(
            pl.when(ap <= prev_ap).then(asz).otherwise(0.0)
            - pl.when(ap >= prev_ap).then(prev_asz).otherwise(0.0)
        )
        .otherwise(0.0)
    )

    mid = pl.when(is_valid).then((bp + ap) * 0.5).otherwise(None)
    spread_bps = pl.when(is_valid).then(((ap - bp) / ((bp + ap) * 0.5)) * 10_000.0).otherwise(None)
    wmid = (
        pl.when(is_valid)
        .then(weighted_mid_price("bid_price", "ask_price", "bid_size", "ask_size"))
        .otherwise(None)
    )
    b_imb = (
        pl.when(is_valid).then(bid_ask_imbalance("bid_size", "ask_size", period=1)).otherwise(None)
    )

    return (
        ordered.with_columns(
            mid.alias("mid_price"),
            spread_bps.alias("spread_bps"),
            b_imb.alias("book_imbalance"),
            wmid.alias("weighted_mid"),
            ofi_bid_flow.alias("ofi_bid_flow"),
            ofi_ask_flow.alias("ofi_ask_flow"),
            (
                pl.when(pair_valid & (bp > prev_bp) & (ap >= prev_ap))
                .then(1)
                .otherwise(0)
                .cast(pl.Int8)
                .alias("bid_step_up")
            ),
            (
                pl.when(pair_valid & (ap < prev_ap) & (bp <= prev_bp))
                .then(1)
                .otherwise(0)
                .cast(pl.Int8)
                .alias("ask_step_down")
            ),
        )
        .with_columns(
            pl.when(is_valid)
            .then(((pl.col("weighted_mid") - pl.col("mid_price")) / pl.col("mid_price")) * 10_000.0)
            .otherwise(None)
            .alias("microprice_edge_bps"),
            (pl.col("ofi_bid_flow") - pl.col("ofi_ask_flow")).alias("ofi_event"),
            (pl.col("ofi_bid_flow").abs() + pl.col("ofi_ask_flow").abs()).alias("ofi_abs_flow"),
        )
        .drop(["_seq", "_et_date"])
    )


# ---------------------------------------------------------------------------
# 2. Point-in-Time Lee-Ready (1991) Aggressor Classification & Sweep Streaks
# ---------------------------------------------------------------------------


def classify_lee_ready_polars(
    trades: pl.DataFrame | Sequence[Trade | Mapping[str, Any]],
    quotes: pl.DataFrame | Sequence[Quote | Mapping[str, Any]],
    *,
    max_quote_age_sec: float = DEFAULT_MAX_QUOTE_AGE_SEC,
    quote_delay_ns: int = 0,
    strict_preceding_quote: bool = True,
    exclude_non_last_sale: bool = True,
) -> pl.DataFrame:
    """Classify SIP trades via strictly point-in-time Lee-Ready (1991) + tick-sweep streaks.

    Causality guarantees (zero lookahead):
    - ``quote_delay_ns`` MUST be ``>= 0`` and ``<= max_quote_age_sec * 1e9``.
    - ``join_asof(strategy="backward")`` joins each trade at ``trade_ts_ns - quote_delay_ns``
      against ALL quotes (including invalid/crossed/one-sided/non-firm quotes) so an
      invalidated NBBO never leaks a stale prior quote forward.
    - Fresh ``TWO_SIDED_VALID`` NBBO runs the textbook Lee-Ready quote test; exact midpoint
      and locked/stale/missing/invalid books delegate the tick test strictly to upstream
      ``ml4t.engineer.features.microstructure.effective_tick_rule``.
    """
    max_age = _require_finite_float(
        max_quote_age_sec, field_name="max_quote_age_sec", strictly_positive=True
    )
    if max_age > HARD_MAX_QUOTE_AGE_SEC:
        raise MicrostructureCausalError(
            f"max_quote_age_sec={max_age} exceeds hard bound {HARD_MAX_QUOTE_AGE_SEC}"
        )
    if (
        isinstance(quote_delay_ns, bool)
        or not isinstance(quote_delay_ns, int)
        or quote_delay_ns < 0
    ):
        raise MicrostructureCausalError(
            f"quote_delay_ns must be non-negative int (no future lookahead), got {quote_delay_ns!r}"
        )
    max_quote_age_ns = int(round(max_age * _NS_PER_SEC))
    if quote_delay_ns > max_quote_age_ns:
        raise MicrostructureCausalError(
            f"quote_delay_ns={quote_delay_ns} exceeds max_quote_age_ns={max_quote_age_ns}"
        )

    tdf = normalize_trades_frame(trades)
    if exclude_non_last_sale and not tdf.is_empty():
        is_non_last = (
            pl.col("conditions")
            .fill_null("")
            .str.split(",")
            .list.eval(pl.element().is_in(sorted(NON_LAST_SALE_TRADE_CONDITIONS)))
            .list.any()
        )
        tdf = tdf.filter(~is_non_last)
    qdf = normalize_quotes_frame(quotes)

    empty_schema: dict[str, pl.DataType] = {
        **TRADE_FRAME_SCHEMA,
        "quote_ts_ns": pl.Int64(),
        "quote_age_ns": pl.Int64(),
        "bid_price": pl.Float64(),
        "bid_size": pl.Float64(),
        "ask_price": pl.Float64(),
        "ask_size": pl.Float64(),
        "nbbo_mid": pl.Float64(),
        "nbbo_spread_bps": pl.Float64(),
        "quote_book_state": pl.Utf8(),
        "tick_rule_sign": pl.Int8(),
        "aggressor_side": pl.Int8(),
        "lee_ready_method": pl.Utf8(),
        "buy_volume": pl.Float64(),
        "sell_volume": pl.Float64(),
        "signed_volume": pl.Float64(),
        "dollar_volume": pl.Float64(),
        "is_aggressive_sweep": pl.Boolean(),
        "is_iso_sweep": pl.Boolean(),
        "is_trf_darkpool": pl.Boolean(),
        "signed_sweep_streak": pl.Int32(),
    }
    if tdf.is_empty():
        return pl.DataFrame(schema=empty_schema)

    trades_indexed = (
        tdf.with_row_index("_trade_seq")
        .with_columns(
            (pl.col("ts_ns") - pl.lit(quote_delay_ns, dtype=pl.Int64)).alias("_lookup_ns")
        )
        .sort(["_lookup_ns", "symbol", "_trade_seq"])
    )

    if qdf.is_empty():
        joined = trades_indexed.with_columns(
            pl.lit(None, dtype=pl.Int64).alias("quote_ts_ns"),
            pl.lit(None, dtype=pl.Float64).alias("bid_price"),
            pl.lit(None, dtype=pl.Float64).alias("bid_size"),
            pl.lit(None, dtype=pl.Float64).alias("ask_price"),
            pl.lit(None, dtype=pl.Float64).alias("ask_size"),
            pl.lit("MISSING", dtype=pl.Utf8).alias("_raw_quote_state"),
        )
    else:
        quotes_prepared = (
            qdf.with_row_index("_quote_seq")
            .with_columns(_quote_book_state_expr().alias("_raw_quote_state"))
            .sort(["ts_ns", "symbol", "_quote_seq"])
            .select(
                pl.col("symbol"),
                pl.col("ts_ns").alias("quote_ts_ns"),
                pl.col("bid_price"),
                pl.col("bid_size"),
                pl.col("ask_price"),
                pl.col("ask_size"),
                pl.col("_raw_quote_state"),
            )
        )
        joined = trades_indexed.join_asof(
            quotes_prepared,
            left_on="_lookup_ns",
            right_on="quote_ts_ns",
            by="symbol",
            strategy="backward",
            allow_exact_matches=not strict_preceding_quote,
            check_sortedness=False,
        )

    ordered = joined.sort(["symbol", "ts_ns", "_trade_seq"])

    quote_age_ns = (
        pl.when(pl.col("quote_ts_ns").is_not_null())
        .then(pl.col("ts_ns") - pl.col("quote_ts_ns"))
        .otherwise(None)
    )
    eff_state = (
        pl.when(pl.col("quote_ts_ns").is_null())
        .then(pl.lit("MISSING"))
        .when(quote_age_ns > pl.lit(max_quote_age_ns, dtype=pl.Int64))
        .then(pl.lit("STALE"))
        .otherwise(pl.col("_raw_quote_state"))
    )

    is_fresh_valid = eff_state == "TWO_SIDED_VALID"
    mid = (
        pl.when(is_fresh_valid)
        .then((pl.col("bid_price") + pl.col("ask_price")) * 0.5)
        .otherwise(None)
    )
    spread_bps = (
        pl.when(is_fresh_valid)
        .then(((pl.col("ask_price") - pl.col("bid_price")) / mid) * 10_000.0)
        .otherwise(None)
    )
    mid_tol = pl.max_horizontal(pl.lit(1.0), mid.abs()) * _MIDPOINT_REL_TOL

    # Delegate tick-test strictly to pinned upstream ml4t-engineer effective_tick_rule.
    tick_sign = effective_tick_rule("price").over("symbol").cast(pl.Int8)

    above_mid = is_fresh_valid & ((pl.col("price") - mid) > mid_tol)
    below_mid = is_fresh_valid & ((mid - pl.col("price")) > mid_tol)

    aggressor_side = (
        pl.when(above_mid)
        .then(pl.lit(1, dtype=pl.Int8))
        .when(below_mid)
        .then(pl.lit(-1, dtype=pl.Int8))
        .otherwise(tick_sign)
    )
    method = (
        pl.when(above_mid | below_mid)
        .then(pl.lit("QUOTE_TEST"))
        .when(tick_sign != 0)
        .then(pl.lit("TICK_TEST"))
        .otherwise(pl.lit("UNCLASSIFIED"))
    )

    is_iso = (
        pl.col("conditions")
        .fill_null("")
        .str.split(",")
        .list.eval(pl.element() == ISO_TRADE_CONDITION)
        .list.any()
    )
    is_trf = pl.col("exchange").fill_null("") == FINRA_TRF_EXCHANGE

    step1 = ordered.with_columns(
        quote_age_ns.alias("quote_age_ns"),
        mid.alias("nbbo_mid"),
        spread_bps.alias("nbbo_spread_bps"),
        eff_state.alias("quote_book_state"),
        tick_sign.alias("tick_rule_sign"),
        aggressor_side.alias("aggressor_side"),
        method.alias("lee_ready_method"),
        is_iso.alias("is_iso_sweep"),
        is_trf.alias("is_trf_darkpool"),
    )

    return (
        step1.with_columns(
            pl.col("aggressor_side").rle_id().over("symbol").alias("_run_id"),
            pl.when(pl.col("aggressor_side") > 0)
            .then(pl.col("size"))
            .when(pl.col("aggressor_side") < 0)
            .then(0.0)
            .otherwise(pl.col("size") * 0.5)
            .alias("buy_volume"),
            pl.when(pl.col("aggressor_side") < 0)
            .then(pl.col("size"))
            .when(pl.col("aggressor_side") > 0)
            .then(0.0)
            .otherwise(pl.col("size") * 0.5)
            .alias("sell_volume"),
            (pl.col("size") * pl.col("aggressor_side").cast(pl.Float64)).alias("signed_volume"),
            (pl.col("price") * pl.col("size")).alias("dollar_volume"),
            (
                (pl.col("quote_book_state") == "TWO_SIDED_VALID")
                & (
                    (
                        (pl.col("aggressor_side") == 1)
                        & (
                            pl.col("price")
                            >= pl.col("ask_price")
                            - pl.max_horizontal(pl.lit(1.0), pl.col("ask_price"))
                            * _MIDPOINT_REL_TOL
                        )
                    )
                    | (
                        (pl.col("aggressor_side") == -1)
                        & (
                            pl.col("price")
                            <= pl.col("bid_price")
                            + pl.max_horizontal(pl.lit(1.0), pl.col("bid_price"))
                            * _MIDPOINT_REL_TOL
                        )
                    )
                )
            ).alias("is_aggressive_sweep"),
        )
        .with_columns(
            pl.when(pl.col("aggressor_side") == 0)
            .then(pl.lit(0, dtype=pl.Int32))
            .otherwise(
                pl.col("aggressor_side").cast(pl.Int32)
                * pl.int_range(1, pl.len() + 1).cast(pl.Int32).over(["symbol", "_run_id"])
            )
            .alias("signed_sweep_streak")
        )
        .drop(["_trade_seq", "_lookup_ns", "_raw_quote_state", "_run_id"])
    )


# ---------------------------------------------------------------------------
# 3. VPIN (Easley, Lopez de Prado & O'Hara 2012) + Optional BVC Cross-Check
# ---------------------------------------------------------------------------


class VpinSnapshot(BaseModel):
    """Strictly causal volume-clock VPIN snapshot for one symbol."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    symbol: str = Field(min_length=1)
    bucket_volume: float = Field(gt=0.0)
    window_buckets: int = Field(ge=1)
    completed_buckets: int = Field(ge=0)
    open_bucket_fill_ratio: float = Field(ge=0.0, le=1.0)
    vpin_ready: bool
    vpin: float | None = Field(default=None, ge=0.0, le=1.0)
    signed_vpin_flow: float | None = Field(default=None, ge=-1.0, le=1.0)
    last_bucket_completion_ts_ns: int | None = None
    classification_mode: Literal["LEE_READY_VOLUME_CLOCK", "BVC_NORMAL_CDF"] = (
        "LEE_READY_VOLUME_CLOCK"
    )


def _validate_vpin_params(
    *,
    bucket_volume: float,
    window_buckets: int,
    min_buckets: int,
) -> float:
    v_bucket = _require_finite_float(
        bucket_volume, field_name="bucket_volume", strictly_positive=True
    )
    if (
        isinstance(window_buckets, bool)
        or not isinstance(window_buckets, int)
        or window_buckets < 1
    ):
        raise MicrostructureCausalError(f"window_buckets must be >= 1, got {window_buckets!r}")
    if isinstance(min_buckets, bool) or not isinstance(min_buckets, int) or min_buckets < 1:
        raise MicrostructureCausalError(f"min_buckets must be >= 1, got {min_buckets!r}")
    if min_buckets > window_buckets:
        raise MicrostructureCausalError(
            f"min_buckets={min_buckets} cannot exceed window_buckets={window_buckets}"
        )
    return v_bucket


def _compute_vpin_buckets_core(
    sizes: np.ndarray,
    buy_vols: np.ndarray,
    *,
    symbol: str,
    bucket_volume: float,
    window_buckets: int,
    min_buckets: int,
    ts_ns: np.ndarray | None,
    classification_mode: Literal["LEE_READY_VOLUME_CLOCK", "BVC_NORMAL_CDF"],
) -> VpinSnapshot:
    """Shared strictly causal piecewise-linear volume-clock VPIN bucket integrator."""
    if sizes.size == 0:
        return VpinSnapshot(
            symbol=symbol,
            bucket_volume=bucket_volume,
            window_buckets=window_buckets,
            completed_buckets=0,
            open_bucket_fill_ratio=0.0,
            vpin_ready=False,
            vpin=None,
            signed_vpin_flow=None,
            last_bucket_completion_ts_ns=None,
            classification_mode=classification_mode,
        )

    cum_vol = np.cumsum(sizes)
    cum_buy = np.cumsum(buy_vols)
    total_vol = float(cum_vol[-1])
    tol = _VPIN_BUCKET_REL_TOL * bucket_volume
    n_complete = int(math.floor((total_vol + tol) / bucket_volume))
    open_rem = max(0.0, total_vol - (n_complete * bucket_volume))
    if open_rem <= tol:
        open_rem = 0.0
    open_ratio = min(1.0, max(0.0, open_rem / bucket_volume))

    if n_complete == 0:
        return VpinSnapshot(
            symbol=symbol,
            bucket_volume=bucket_volume,
            window_buckets=window_buckets,
            completed_buckets=0,
            open_bucket_fill_ratio=open_ratio,
            vpin_ready=False,
            vpin=None,
            signed_vpin_flow=None,
            last_bucket_completion_ts_ns=None,
            classification_mode=classification_mode,
        )

    grid = np.minimum(np.arange(1, n_complete + 1, dtype=np.float64) * bucket_volume, total_vol)
    xp = np.concatenate(([0.0], cum_vol))
    fp = np.concatenate(([0.0], cum_buy))
    buy_at_grid = np.interp(grid, xp, fp)
    bucket_buy = np.clip(np.diff(np.concatenate(([0.0], buy_at_grid))), 0.0, bucket_volume)
    bucket_sell = bucket_volume - bucket_buy

    last_comp_ts: int | None = None
    if ts_ns is not None and ts_ns.size > 0:
        comp_idx = np.searchsorted(cum_vol, np.maximum(0.0, grid - tol), side="left")
        comp_idx = np.minimum(comp_idx, len(ts_ns) - 1)
        last_comp_ts = int(ts_ns[int(comp_idx[-1])])

    if n_complete < min_buckets:
        return VpinSnapshot(
            symbol=symbol,
            bucket_volume=bucket_volume,
            window_buckets=window_buckets,
            completed_buckets=n_complete,
            open_bucket_fill_ratio=open_ratio,
            vpin_ready=False,
            vpin=None,
            signed_vpin_flow=None,
            last_bucket_completion_ts_ns=last_comp_ts,
            classification_mode=classification_mode,
        )

    lookback = min(n_complete, window_buckets)
    tail_buy = bucket_buy[-lookback:]
    tail_sell = bucket_sell[-lookback:]
    denom = float(lookback) * bucket_volume
    vpin_val = float(np.sum(np.abs(tail_buy - tail_sell)) / denom)
    signed_val = float(np.sum(tail_buy - tail_sell) / denom)
    return VpinSnapshot(
        symbol=symbol,
        bucket_volume=bucket_volume,
        window_buckets=window_buckets,
        completed_buckets=n_complete,
        open_bucket_fill_ratio=open_ratio,
        vpin_ready=True,
        vpin=min(1.0, max(0.0, vpin_val)),
        signed_vpin_flow=min(1.0, max(-1.0, signed_val)),
        last_bucket_completion_ts_ns=last_comp_ts,
        classification_mode=classification_mode,
    )


def compute_vpin_from_classified_trades(
    classified_trades: pl.DataFrame,
    *,
    symbol: str,
    bucket_volume: float,
    window_buckets: int = DEFAULT_VPIN_WINDOW_BUCKETS,
    min_buckets: int = DEFAULT_MIN_VPIN_BUCKETS,
) -> VpinSnapshot:
    """Compute strictly causal VPIN over Lee-Ready classified trade volumes using NumPy.

    Unclassified trades (``aggressor_side == 0``) contribute neutral 50/50 ``buy_volume`` /
    ``sell_volume`` split so total volume-clock continuity is preserved without directional bias.
    Incomplete trailing buckets are never leaked into completed-bucket VPIN.
    """
    sym = clean_symbol(symbol)
    v_bucket = _validate_vpin_params(
        bucket_volume=bucket_volume,
        window_buckets=window_buckets,
        min_buckets=min_buckets,
    )
    sub = classified_trades.filter(pl.col("symbol") == sym)
    if sub.is_empty():
        return _compute_vpin_buckets_core(
            np.empty(0, dtype=np.float64),
            np.empty(0, dtype=np.float64),
            symbol=sym,
            bucket_volume=v_bucket,
            window_buckets=window_buckets,
            min_buckets=min_buckets,
            ts_ns=None,
            classification_mode="LEE_READY_VOLUME_CLOCK",
        )
    sizes = sub.get_column("size").to_numpy().astype(np.float64, copy=False)
    buy_vols = sub.get_column("buy_volume").to_numpy().astype(np.float64, copy=False)
    ts_ns = sub.get_column("ts_ns").to_numpy().astype(np.int64, copy=False)
    return _compute_vpin_buckets_core(
        sizes,
        buy_vols,
        symbol=sym,
        bucket_volume=v_bucket,
        window_buckets=window_buckets,
        min_buckets=min_buckets,
        ts_ns=ts_ns,
        classification_mode="LEE_READY_VOLUME_CLOCK",
    )


def compute_bvc_vpin_from_bars(
    close_prices: Sequence[float],
    volumes: Sequence[float],
    *,
    symbol: str,
    bucket_volume: float,
    window_buckets: int = DEFAULT_VPIN_WINDOW_BUCKETS,
    min_buckets: int = DEFAULT_MIN_VPIN_BUCKETS,
    sigma_lookback: int = 20,
) -> VpinSnapshot:
    """Strictly causal Bulk Volume Classification VPIN via ``scipy.stats.norm.cdf``."""
    sym = clean_symbol(symbol)
    v_bucket = _validate_vpin_params(
        bucket_volume=bucket_volume,
        window_buckets=window_buckets,
        min_buckets=min_buckets,
    )
    if (
        isinstance(sigma_lookback, bool)
        or not isinstance(sigma_lookback, int)
        or sigma_lookback < 2
    ):
        raise MicrostructureCausalError(f"sigma_lookback must be int >= 2, got {sigma_lookback!r}")
    if len(close_prices) != len(volumes):
        raise MicrostructureCausalError("close_prices and volumes must have identical lengths")
    if not close_prices:
        return _compute_vpin_buckets_core(
            np.empty(0, dtype=np.float64),
            np.empty(0, dtype=np.float64),
            symbol=sym,
            bucket_volume=v_bucket,
            window_buckets=window_buckets,
            min_buckets=min_buckets,
            ts_ns=None,
            classification_mode="BVC_NORMAL_CDF",
        )

    closes = np.asarray(close_prices, dtype=np.float64)
    vols = np.asarray(volumes, dtype=np.float64)
    if not (np.all(np.isfinite(closes)) and np.all(closes > 0.0)):
        raise MicrostructureCausalError("close_prices must be finite and strictly positive")
    if not (np.all(np.isfinite(vols)) and np.all(vols > 0.0)):
        raise MicrostructureCausalError("volumes must be finite and strictly positive")

    # Exclude the undefined first-bar diff from rolling sigma so artificial 0.0 never biases sigma.
    bar_df = pl.DataFrame({"close": closes, "vol": vols}).with_columns(
        pl.col("close").diff().alias("dp_raw")
    )
    sigma_series = (
        bar_df.select(
            pl.col("dp_raw").rolling_std(window_size=sigma_lookback, min_samples=2).fill_null(0.0)
        )
        .to_series()
        .to_numpy()
    )
    dp = bar_df.select(pl.col("dp_raw").fill_null(0.0)).to_series().to_numpy()
    pos_sigma = sigma_series > 1e-12
    z = np.where(pos_sigma, dp / np.where(pos_sigma, sigma_series, 1.0), 0.0)
    cdf_z = np.asarray(scipy_stats.norm.cdf(z), dtype=np.float64)
    # Exact limit lim_{sigma->0+} Phi(dp/sigma) = 1.0 (dp>0), 0.0 (dp<0), 0.5 (dp==0).
    degenerate_prob = np.where(dp > 1e-12, 1.0, np.where(dp < -1e-12, 0.0, 0.5))
    buy_prob = np.where(pos_sigma, cdf_z, degenerate_prob)
    buy_vols = vols * buy_prob
    return _compute_vpin_buckets_core(
        vols,
        buy_vols,
        symbol=sym,
        bucket_volume=v_bucket,
        window_buckets=window_buckets,
        min_buckets=min_buckets,
        ts_ns=None,
        classification_mode="BVC_NORMAL_CDF",
    )


# ---------------------------------------------------------------------------
# 4. Multi-Horizon Current-Seconds (`1s`/`5s`/`15s`/`60s`) Feature Snapshot
# ---------------------------------------------------------------------------


class HorizonMicrostructureMetrics(BaseModel):
    """Causal trailing window metrics for one current-seconds horizon (``1s/5s/15s/60s``)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    horizon_sec: Literal[1, 5, 15, 60]
    trade_count: int = Field(ge=0)
    volume: float = Field(ge=0.0)
    dollar_volume: float = Field(ge=0.0)
    buy_volume: float = Field(ge=0.0)
    sell_volume: float = Field(ge=0.0)
    trade_vol_imbalance: float = Field(ge=-1.0, le=1.0)
    trade_count_imbalance: float = Field(ge=-1.0, le=1.0)
    end_signed_sweep_streak: int
    max_pos_sweep_streak: int = Field(ge=0)
    max_neg_sweep_streak: int = Field(ge=0)
    aggressive_sweep_vol_ratio: float = Field(ge=0.0, le=1.0)
    iso_sweep_vol_ratio: float = Field(ge=0.0, le=1.0)
    trf_darkpool_vol_ratio: float = Field(ge=0.0, le=1.0)
    quote_updates: int = Field(ge=0)
    ofi_raw: float
    ofi_norm: float = Field(ge=-1.0, le=1.0)
    bid_up_events: int = Field(ge=0)
    ask_down_events: int = Field(ge=0)
    mean_book_imbalance: float | None = Field(default=None, ge=-1.0, le=1.0)
    return_bps: float | None = None
    upper_wick_frac: float | None = Field(default=None, ge=0.0, le=1.0)
    lower_wick_frac: float | None = Field(default=None, ge=0.0, le=1.0)


class SubSecondMicrostructureState(BaseModel):
    """Point-in-time (`<= as_of_utc`) pure-upstream microstructure state for one symbol."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal["tier0.w35-subsec-microstructure.v1"] = MICROSTRUCTURE_SCHEMA_VERSION
    symbol: str = Field(min_length=1)
    as_of_utc: datetime
    as_of_ns: int = Field(gt=0)
    session: str = Field(min_length=1)
    last_price: float = Field(gt=0.0)
    last_trade_ts_ns: int = Field(gt=0)
    last_quote_ts_ns: int | None = None
    quote_age_sec: float | None = None
    bid_price: float | None = None
    ask_price: float | None = None
    mid_price: float | None = None
    spread_bps: float | None = None
    quote_book_state: QuoteBookState
    book_imbalance: float | None = Field(default=None, ge=-1.0, le=1.0)
    weighted_mid: float | None = None
    microprice_edge_bps: float | None = None

    horizons: dict[Literal[1, 5, 15, 60], HorizonMicrostructureMetrics]

    rvol_5s: float | None = Field(default=None, ge=0.0)
    rvol_5s_source: Rvol5sSource
    dollar_vol_5s: float = Field(ge=0.0)
    vol_accel_5s_vs_60s: float | None = Field(default=None, ge=0.0)
    prior_55s_return_bps: float | None = None
    causal_vwap: float = Field(gt=0.0)
    vwap_dist_bps: float
    vwap_dist_sigma: float | None = None
    session_dollar_vol: float = Field(ge=0.0)
    vpin: VpinSnapshot

    @field_validator("as_of_utc")
    @classmethod
    def _validate_as_of_utc(cls, value: datetime) -> datetime:
        utc_datetime_to_ns(value, field_name="as_of_utc")
        return value.astimezone(UTC)


def _compute_horizon_metrics(
    sym_trades: pl.DataFrame,
    sym_quotes: pl.DataFrame,
    *,
    as_of_ns: int,
    quote_as_of_ns: int,
    horizon_sec: Literal[1, 5, 15, 60],
) -> HorizonMicrostructureMetrics:
    window_start_ns = as_of_ns - horizon_sec * _NS_PER_SEC
    quote_window_start_ns = quote_as_of_ns - horizon_sec * _NS_PER_SEC
    wt = sym_trades.filter((pl.col("ts_ns") > window_start_ns) & (pl.col("ts_ns") <= as_of_ns))
    wq = sym_quotes.filter(
        (pl.col("ts_ns") > quote_window_start_ns) & (pl.col("ts_ns") <= quote_as_of_ns)
    )

    if wt.is_empty():
        trade_count = 0
        vol = 0.0
        dvol = 0.0
        buy_vol = 0.0
        sell_vol = 0.0
        vol_imb = 0.0
        cnt_imb = 0.0
        end_streak = 0
        max_pos_streak = 0
        max_neg_streak = 0
        agg_ratio = 0.0
        iso_ratio = 0.0
        trf_ratio = 0.0
        ret_bps: float | None = None
        up_wick: float | None = None
        lo_wick: float | None = None
    else:
        agg = wt.select(
            pl.len().alias("n"),
            pl.col("size").sum().alias("vol"),
            pl.col("dollar_volume").sum().alias("dvol"),
            pl.col("buy_volume").sum().alias("buy_vol"),
            pl.col("sell_volume").sum().alias("sell_vol"),
            (pl.col("aggressor_side") > 0).sum().alias("buy_n"),
            (pl.col("aggressor_side") < 0).sum().alias("sell_n"),
            pl.col("signed_sweep_streak").last().alias("end_streak"),
            pl.col("signed_sweep_streak").max().alias("max_s"),
            pl.col("signed_sweep_streak").min().alias("min_s"),
            pl.when(pl.col("is_aggressive_sweep"))
            .then(pl.col("size"))
            .otherwise(0.0)
            .sum()
            .alias("agg_vol"),
            pl.when(pl.col("is_iso_sweep"))
            .then(pl.col("size"))
            .otherwise(0.0)
            .sum()
            .alias("iso_vol"),
            pl.when(pl.col("is_trf_darkpool"))
            .then(pl.col("size"))
            .otherwise(0.0)
            .sum()
            .alias("trf_vol"),
            pl.col("price").first().alias("w_open"),
            pl.col("price").max().alias("w_high"),
            pl.col("price").min().alias("w_low"),
            pl.col("price").last().alias("w_close"),
        ).row(0, named=True)
        trade_count = int(agg["n"])
        vol = float(agg["vol"])
        dvol = float(agg["dvol"])
        buy_vol = float(agg["buy_vol"])
        sell_vol = float(agg["sell_vol"])
        denom_v = buy_vol + sell_vol
        vol_imb = min(1.0, max(-1.0, (buy_vol - sell_vol) / denom_v)) if denom_v > 0.0 else 0.0
        buy_n = int(agg["buy_n"])
        sell_n = int(agg["sell_n"])
        denom_n = buy_n + sell_n
        cnt_imb = min(1.0, max(-1.0, (buy_n - sell_n) / float(denom_n))) if denom_n > 0 else 0.0
        end_streak = int(agg["end_streak"])
        max_pos_streak = max(0, int(agg["max_s"]))
        max_neg_streak = max(0, -int(agg["min_s"]))
        agg_ratio = min(1.0, max(0.0, float(agg["agg_vol"]) / vol)) if vol > 0.0 else 0.0
        iso_ratio = min(1.0, max(0.0, float(agg["iso_vol"]) / vol)) if vol > 0.0 else 0.0
        trf_ratio = min(1.0, max(0.0, float(agg["trf_vol"]) / vol)) if vol > 0.0 else 0.0

        prior_ref = sym_trades.filter(pl.col("ts_ns") <= window_start_ns)
        ref_px = (
            float(prior_ref.get_column("price")[-1])
            if not prior_ref.is_empty()
            else float(agg["w_open"])
        )
        w_open = float(agg["w_open"])
        w_high = float(agg["w_high"])
        w_low = float(agg["w_low"])
        w_close = float(agg["w_close"])
        ret_bps = ((w_close - ref_px) / ref_px) * 10_000.0 if ref_px > 0.0 else None
        hl = w_high - w_low
        if hl > 0.0:
            up_wick = min(1.0, max(0.0, (w_high - max(w_open, w_close)) / hl))
            lo_wick = min(1.0, max(0.0, (min(w_open, w_close) - w_low) / hl))
        else:
            up_wick = 0.0
            lo_wick = 0.0

    if wq.is_empty():
        q_updates = 0
        ofi_raw = 0.0
        ofi_norm = 0.0
        bid_up = 0
        ask_dn = 0
        mean_bimb: float | None = None
    else:
        qagg = wq.select(
            pl.len().alias("qn"),
            pl.col("ofi_event").sum().alias("ofi_sum"),
            pl.col("ofi_abs_flow").sum().alias("ofi_abs"),
            pl.col("bid_step_up").sum().alias("bid_up"),
            pl.col("ask_step_down").sum().alias("ask_dn"),
            pl.col("book_imbalance").drop_nulls().mean().alias("mean_bimb"),
        ).row(0, named=True)
        q_updates = int(qagg["qn"])
        ofi_raw = float(qagg["ofi_sum"])
        ofi_abs = float(qagg["ofi_abs"])
        ofi_norm = min(1.0, max(-1.0, ofi_raw / ofi_abs)) if ofi_abs > 0.0 else 0.0
        bid_up = int(qagg["bid_up"])
        ask_dn = int(qagg["ask_dn"])
        raw_mb = qagg["mean_bimb"]
        mean_bimb = (
            min(1.0, max(-1.0, float(raw_mb)))
            if raw_mb is not None and math.isfinite(float(raw_mb))
            else None
        )

    return HorizonMicrostructureMetrics(
        horizon_sec=horizon_sec,
        trade_count=trade_count,
        volume=vol,
        dollar_volume=dvol,
        buy_volume=buy_vol,
        sell_volume=sell_vol,
        trade_vol_imbalance=vol_imb,
        trade_count_imbalance=cnt_imb,
        end_signed_sweep_streak=end_streak,
        max_pos_sweep_streak=max_pos_streak,
        max_neg_sweep_streak=max_neg_streak,
        aggressive_sweep_vol_ratio=agg_ratio,
        iso_sweep_vol_ratio=iso_ratio,
        trf_darkpool_vol_ratio=trf_ratio,
        quote_updates=q_updates,
        ofi_raw=ofi_raw,
        ofi_norm=ofi_norm,
        bid_up_events=bid_up,
        ask_down_events=ask_dn,
        mean_book_imbalance=mean_bimb,
        return_bps=ret_bps,
        upper_wick_frac=up_wick,
        lower_wick_frac=lo_wick,
    )


def _session_vwap_anchor_ns(as_of_dt: datetime, session_label: str) -> int:
    """Resolve causal session anchor timestamp on ET trade date for session VWAP."""
    dt_et = as_of_dt.astimezone(_NY_TZ)
    d = dt_et.date()
    if session_label in ("RTH", "AFTER_HOURS"):
        anchor_et = datetime(d.year, d.month, d.day, 9, 30, 0, tzinfo=_NY_TZ)
    elif session_label == "PRE_MARKET":
        anchor_et = datetime(d.year, d.month, d.day, 4, 0, 0, tzinfo=_NY_TZ)
    elif session_label == "OVERNIGHT":
        if dt_et.hour >= 20:
            anchor_et = datetime(d.year, d.month, d.day, 20, 0, 0, tzinfo=_NY_TZ)
        else:
            prev_d = d - timedelta(days=1)
            anchor_et = datetime(prev_d.year, prev_d.month, prev_d.day, 20, 0, 0, tzinfo=_NY_TZ)
    else:
        anchor_et = datetime(d.year, d.month, d.day, 0, 0, 0, tzinfo=_NY_TZ)
    delta = anchor_et.astimezone(UTC) - _EPOCH_UTC
    return (delta.days * 86_400 + delta.seconds) * _NS_PER_SEC


def compute_subsecond_microstructure_snapshot(
    trades: pl.DataFrame | Sequence[Trade | Mapping[str, Any]],
    quotes: pl.DataFrame | Sequence[Quote | Mapping[str, Any]],
    *,
    as_of_utc: datetime,
    symbols: Sequence[str] | None = None,
    max_quote_age_sec: float = DEFAULT_MAX_QUOTE_AGE_SEC,
    quote_delay_ns: int = 0,
    strict_preceding_quote: bool = True,
    exclude_non_last_sale: bool = True,
    vpin_bucket_volume_by_symbol: Mapping[str, float] | None = None,
    default_vpin_bucket_volume: float = 1_000.0,
    vpin_window_buckets: int = DEFAULT_VPIN_WINDOW_BUCKETS,
    min_vpin_buckets: int = DEFAULT_MIN_VPIN_BUCKETS,
    expected_5s_volume_by_symbol: Mapping[str, float] | None = None,
) -> dict[str, SubSecondMicrostructureState]:
    """Compute strictly causal point-in-time (`<= as_of_utc`) microstructure states per symbol.

    **Zero-lookahead guarantee:** Every trade and quote strictly after ``as_of_utc`` is
    filtered out BEFORE any classification, OFI, VWAP, VPIN, or rolling aggregation runs.
    """
    as_of_ns = utc_datetime_to_ns(as_of_utc, field_name="as_of_utc")
    as_of_dt = as_of_utc.astimezone(UTC)
    max_age = _require_finite_float(
        max_quote_age_sec, field_name="max_quote_age_sec", strictly_positive=True
    )
    if max_age > HARD_MAX_QUOTE_AGE_SEC:
        raise MicrostructureCausalError(
            f"max_quote_age_sec={max_age} exceeds hard bound {HARD_MAX_QUOTE_AGE_SEC}"
        )
    if (
        isinstance(quote_delay_ns, bool)
        or not isinstance(quote_delay_ns, int)
        or quote_delay_ns < 0
    ):
        raise MicrostructureCausalError(
            f"quote_delay_ns must be non-negative int (no future lookahead), got {quote_delay_ns!r}"
        )
    max_quote_age_ns = int(round(max_age * _NS_PER_SEC))
    if quote_delay_ns > max_quote_age_ns:
        raise MicrostructureCausalError(
            f"quote_delay_ns={quote_delay_ns} exceeds max_quote_age_ns={max_quote_age_ns}"
        )
    visible_quote_cutoff_ns = as_of_ns - quote_delay_ns
    if visible_quote_cutoff_ns < MIN_PLAUSIBLE_EPOCH_NS:
        raise MicrostructureCausalError("as_of_ns - quote_delay_ns fell below plausible UTC epoch")
    default_vpin_vol = _require_finite_float(
        default_vpin_bucket_volume,
        field_name="default_vpin_bucket_volume",
        strictly_positive=True,
    )

    # Hard causal wall: truncate trades at <= as_of_ns and quotes at <= as_of_ns - quote_delay_ns
    # BEFORE Lee-Ready, OFI, NBBO snapshot, or horizon aggregations run.
    tdf = normalize_trades_frame(trades).filter(pl.col("ts_ns") <= as_of_ns)
    qdf = normalize_quotes_frame(quotes).filter(pl.col("ts_ns") <= visible_quote_cutoff_ns)

    if symbols is not None:
        sym_filter = sorted({clean_symbol(s) for s in symbols})
        tdf = tdf.filter(pl.col("symbol").is_in(sym_filter))
        qdf = qdf.filter(pl.col("symbol").is_in(sym_filter))

    if tdf.is_empty():
        return {}

    classified = classify_lee_ready_polars(
        tdf,
        qdf,
        max_quote_age_sec=max_age,
        quote_delay_ns=quote_delay_ns,
        strict_preceding_quote=strict_preceding_quote,
        exclude_non_last_sale=exclude_non_last_sale,
    )
    if classified.is_empty():
        return {}
    ofi_quotes = compute_cks_ofi_polars(qdf)
    session_label = _eng.classify_us_equity_session_et(as_of_ns)
    vwap_anchor_ns = _session_vwap_anchor_ns(as_of_dt, session_label)

    vpin_map = {
        clean_symbol(k): _require_finite_float(
            v, field_name=f"vpin_bucket_volume[{k}]", strictly_positive=True
        )
        for k, v in (vpin_bucket_volume_by_symbol or {}).items()
    }
    expected_5s_map = {
        clean_symbol(k): _require_finite_float(
            v, field_name=f"expected_5s_volume[{k}]", strictly_positive=True
        )
        for k, v in (expected_5s_volume_by_symbol or {}).items()
    }

    et_date = as_of_dt.astimezone(_NY_TZ).date()
    et_midnight_delta = (
        datetime(et_date.year, et_date.month, et_date.day, tzinfo=_NY_TZ).astimezone(UTC)
        - _EPOCH_UTC
    )
    et_day_start_ns = (et_midnight_delta.days * 86_400 + et_midnight_delta.seconds) * _NS_PER_SEC

    out: dict[str, SubSecondMicrostructureState] = {}
    unique_syms = sorted(classified.get_column("symbol").unique().to_list())
    for sym in unique_syms:
        sym_t = classified.filter(pl.col("symbol") == sym)
        sym_q = ofi_quotes.filter(pl.col("symbol") == sym)

        horizons: dict[Literal[1, 5, 15, 60], HorizonMicrostructureMetrics] = {
            h: _compute_horizon_metrics(
                sym_t,
                sym_q,
                as_of_ns=as_of_ns,
                quote_as_of_ns=visible_quote_cutoff_ns,
                horizon_sec=h,
            )
            for h in PRIMARY_HORIZON_SECONDS
        }

        last_price = float(sym_t.get_column("price")[-1])
        last_trade_ts_ns = int(sym_t.get_column("ts_ns")[-1])

        if sym_q.is_empty():
            q_state: QuoteBookState = "MISSING"
            q_ts_ns: int | None = None
            q_age_sec: float | None = None
            bid_px: float | None = None
            ask_px: float | None = None
            mid_px: float | None = None
            spr_bps: float | None = None
            b_imb: float | None = None
            w_mid: float | None = None
            micro_edge: float | None = None
        else:
            last_q = sym_q.row(-1, named=True)
            q_ts_ns = int(last_q["ts_ns"])
            age_ns = as_of_ns - q_ts_ns
            q_age_sec = age_ns / float(_NS_PER_SEC)
            raw_state: QuoteBookState = last_q["quote_book_state"]
            q_state = "STALE" if age_ns > max_quote_age_ns else raw_state
            if q_state == "TWO_SIDED_VALID":
                bid_px = float(last_q["bid_price"])
                ask_px = float(last_q["ask_price"])
                mid_px = float(last_q["mid_price"])
                spr_bps = float(last_q["spread_bps"])
                b_imb = float(last_q["book_imbalance"])
                w_mid = float(last_q["weighted_mid"])
                micro_edge = float(last_q["microprice_edge_bps"])
            else:
                bid_px = float(last_q["bid_price"]) if float(last_q["bid_price"]) > 0.0 else None
                ask_px = float(last_q["ask_price"]) if float(last_q["ask_price"]) > 0.0 else None
                mid_px = None
                spr_bps = None
                b_imb = None
                w_mid = None
                micro_edge = None

        # Causal session VWAP & volume-weighted price std via Polars (zero Python loops).
        sess_t = sym_t.filter(pl.col("ts_ns") >= vwap_anchor_ns)
        if sess_t.is_empty():
            sess_t = sym_t.filter(pl.col("ts_ns") >= et_day_start_ns)
        if sess_t.is_empty():
            sess_t = sym_t

        vwap_row = sess_t.select(
            pl.col("dollar_volume").sum().alias("pv"),
            pl.col("size").sum().alias("v"),
            pl.col("price").n_unique().alias("n_px"),
        ).row(0, named=True)
        sess_dvol = float(vwap_row["pv"])
        sess_vol = float(vwap_row["v"])
        causal_vwap = sess_dvol / sess_vol if sess_vol > 0.0 else last_price
        vwap_dist_bps = ((last_price - causal_vwap) / causal_vwap) * 10_000.0
        if int(vwap_row["n_px"]) >= 2 and sess_vol > 0.0:
            var_val = float(
                sess_t.select(
                    (pl.col("size") * (pl.col("price") - causal_vwap).pow(2)).sum() / sess_vol
                ).item()
            )
            vwap_std = math.sqrt(max(0.0, var_val))
            vwap_dist_sigma: float | None = (
                (last_price - causal_vwap) / vwap_std if vwap_std > 1e-12 else 0.0
            )
        else:
            vwap_dist_sigma = None

        # Causal rvol_5s & vol_accel_5s_vs_60s (strictly excluding current 5s window from baseline).
        vol_5s = horizons[5].volume
        dvol_5s = horizons[5].dollar_volume
        cutoff_5s_ns = as_of_ns - 5 * _NS_PER_SEC
        cutoff_60s_ns = as_of_ns - 60 * _NS_PER_SEC

        if sym in expected_5s_map:
            rvol_5s: float | None = vol_5s / expected_5s_map[sym]
            rvol_5s_src: Rvol5sSource = "PRIOR_TOD_BASELINE"
        else:
            prior_t = sess_t.filter(pl.col("ts_ns") <= cutoff_5s_ns)
            if prior_t.is_empty():
                rvol_5s = None
                rvol_5s_src = "NO_PRIOR_BASELINE"
            else:
                prior_vol = float(prior_t.get_column("size").sum())
                first_prior_ns = int(prior_t.get_column("ts_ns")[0])
                prior_span_sec = max(5.0, (cutoff_5s_ns - first_prior_ns) / float(_NS_PER_SEC))
                baseline_5s = prior_vol / (prior_span_sec / 5.0)
                rvol_5s = (vol_5s / baseline_5s) if baseline_5s > 0.0 else None
                rvol_5s_src = (
                    "CAUSAL_PRIOR_TRAILING" if rvol_5s is not None else "NO_PRIOR_BASELINE"
                )

        prior_55s_t = sym_t.filter(
            (pl.col("ts_ns") > cutoff_60s_ns) & (pl.col("ts_ns") <= cutoff_5s_ns)
        )
        if prior_55s_t.is_empty():
            vol_accel: float | None = None
            prior_55s_ret_bps: float | None = None
        else:
            prior_55s_vol = float(prior_55s_t.get_column("size").sum())
            prior_55s_rate = prior_55s_vol / 55.0
            vol_accel = ((vol_5s / 5.0) / prior_55s_rate) if prior_55s_rate > 0.0 else None
            p55_first = float(prior_55s_t.get_column("price")[0])
            p55_last = float(prior_55s_t.get_column("price")[-1])
            prior_55s_ret_bps = (
                ((p55_last - p55_first) / p55_first) * 10_000.0 if p55_first > 0.0 else None
            )

        vpin_snap = compute_vpin_from_classified_trades(
            sess_t,
            symbol=sym,
            bucket_volume=vpin_map.get(sym, default_vpin_vol),
            window_buckets=vpin_window_buckets,
            min_buckets=min_vpin_buckets,
        )

        out[sym] = SubSecondMicrostructureState(
            symbol=sym,
            as_of_utc=as_of_dt,
            as_of_ns=as_of_ns,
            session=session_label,
            last_price=last_price,
            last_trade_ts_ns=last_trade_ts_ns,
            last_quote_ts_ns=q_ts_ns,
            quote_age_sec=q_age_sec,
            bid_price=bid_px,
            ask_price=ask_px,
            mid_price=mid_px,
            spread_bps=spr_bps,
            quote_book_state=q_state,
            book_imbalance=b_imb,
            weighted_mid=w_mid,
            microprice_edge_bps=micro_edge,
            horizons=horizons,
            rvol_5s=rvol_5s,
            rvol_5s_source=rvol_5s_src,
            dollar_vol_5s=dvol_5s,
            vol_accel_5s_vs_60s=vol_accel,
            prior_55s_return_bps=prior_55s_ret_bps,
            causal_vwap=causal_vwap,
            vwap_dist_bps=vwap_dist_bps,
            vwap_dist_sigma=vwap_dist_sigma,
            session_dollar_vol=sess_dvol,
            vpin=vpin_snap,
        )

    return out
