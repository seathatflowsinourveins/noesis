"""Vectorized Polars & DuckDB Whole-Market Cross-Sectional Ranker (Item 717 / H128).

Strictly advisory, off-order-path cross-sectional telemetry & anti-chase regime tagging:
- Locked H128 Sign-Inversion Rule (strict FIT <= 2026-10-01 anti-chase orientation):
  `xs_pct_rank_1m` and `xs_rank_jump` / `xs_rank_jump_3m` are STRICTLY anti-chase / blowoff
  exhaustion mean-reversion signals — NEVER a 1m momentum-chase trigger or score booster.
- Deterministic Polars (`compute_xs_ranks_polars`) and DuckDB (`compute_xs_ranks_duckdb`)
  implementations verified to produce numerically identical (`abs(diff) < 1e-9`) outputs.
- `xs_pct_rank_sec` is STRICTLY prospective sub-minute PAPER telemetry: it NEVER gates
  ADMIT/DEFER and NEVER claims pre-wall historical backfill.
- Every emitted `XsRankedAlertRecord` enforces `order_eligible: Literal[False] = False`.
"""

from __future__ import annotations

import math
import re
from collections.abc import Sequence
from datetime import UTC, datetime
from typing import Final, Literal
from zoneinfo import ZoneInfo

import duckdb
import polars as pl
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

H128Orientation = Literal["ANTI_CHASE_MEAN_REVERSION"]
H128AdvisoryBand = Literal[
    "CLIMAX_CHASE_EXHAUSTION",
    "ANTICHASE_CAUTION",
    "CROWDED_DAY_DEFER",
    "DAEMON_5S_DEFER",
    "CALM_NON_CHASED_ADMIT",
]

H128_ORIENTATION: Final[H128Orientation] = "ANTI_CHASE_MEAN_REVERSION"
DEFAULT_MIN_COHORT_SIZE: Final[int] = 5
NY_TZ: Final[ZoneInfo] = ZoneInfo("America/New_York")

_SAFE_SQL_IDENT_RE: Final[re.Pattern[str]] = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_REQUIRED_BAR_COLUMNS: Final[frozenset[str]] = frozenset(
    {"symbol", "bar_ts_utc", "open", "high", "low", "close", "prev_close", "session_open"}
)


def _require_finite_float(value: float, *, field_name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field_name} must be a finite float, got {value!r}")
    out = float(value)
    if not math.isfinite(out):
        raise ValueError(f"{field_name} must be finite, got {value!r}")
    return out


def compute_daily_change_pct(close: float, prev_close: float) -> float:
    """Compute percentage change vs `prev_close`; fail closed on non-positive or non-finite."""
    c = _require_finite_float(close, field_name="close")
    pc = _require_finite_float(prev_close, field_name="prev_close")
    if pc <= 0.0:
        raise ValueError(f"prev_close must be strictly positive, got {prev_close!r}")
    return ((c - pc) / pc) * 100.0


def compute_ret_from_open_pct(close: float, session_open: float) -> float:
    """Compute percentage change vs `session_open`; fail closed on non-positive or non-finite."""
    c = _require_finite_float(close, field_name="close")
    so = _require_finite_float(session_open, field_name="session_open")
    if so <= 0.0:
        raise ValueError(f"session_open must be strictly positive, got {session_open!r}")
    return ((c - so) / so) * 100.0


def compute_upper_wick_frac(
    open_px: float,
    high_px: float,
    low_px: float,
    close_px: float,
) -> float:
    """Compute `(high - max(open, close)) / (high - low)`, 0.0 if `high <= low`, clamped [0, 1]."""
    o = _require_finite_float(open_px, field_name="open")
    h = _require_finite_float(high_px, field_name="high")
    lo = _require_finite_float(low_px, field_name="low")
    c = _require_finite_float(close_px, field_name="close")
    if h <= lo:
        return 0.0
    raw = (h - max(o, c)) / (h - lo)
    return min(1.0, max(0.0, raw))


def compute_day_event_crowding_counts(timestamps_utc: Sequence[datetime]) -> list[int]:
    """Compute strictly causal same-ET-day cumulative event count up to and including each ts.

    Events sharing the exact same `bar_ts_utc` on the same ET date see the inclusive
    cumulative count at `bar_ts_utc`, with zero future lookahead past `bar_ts_utc`.
    """
    if not timestamps_utc:
        return []
    normalized: list[datetime] = []
    for ts in timestamps_utc:
        if ts.tzinfo is None or ts.utcoffset() is None:
            raise ValueError(f"bar_ts_utc must be timezone-aware, got {ts!r}")
        normalized.append(ts.astimezone(UTC))

    # Group indices by (et_date, bar_ts_utc) in strictly ascending timestamp order.
    indexed = sorted(enumerate(normalized), key=lambda pair: pair[1])
    counts = [0] * len(normalized)
    day_running: dict[tuple[int, int, int], int] = {}

    i = 0
    n = len(indexed)
    while i < n:
        ts_curr = indexed[i][1]
        et_curr = ts_curr.astimezone(NY_TZ)
        day_key = (et_curr.year, et_curr.month, et_curr.day)
        j = i
        while j < n and indexed[j][1] == ts_curr:
            j += 1
        batch_size = j - i
        running = day_running.get(day_key, 0) + batch_size
        day_running[day_key] = running
        for k in range(i, j):
            counts[indexed[k][0]] = running
        i = j
    return counts


def classify_h128_advisory_band(
    *,
    trigger_family: str,
    session_bucket: str,
    xs_pct_rank_1m: float,
    xs_rank_jump_3m: float,
    vwap_dist_atr: float,
    rvol_at_time: float,
    day_event_crowding_count: int,
    xs_pct_rank_sec: float | None = None,
) -> H128AdvisoryBand:
    """Deterministic `H128` anti-chase regime classifier matching frozen `R5` (`0f8160b7`).

    Note: `xs_pct_rank_sec` is accepted only as optional prospective PAPER telemetry and is
    strictly ignored by the regime decision rules (never blocks, defers, or rescues).
    """
    rank_1m = _require_finite_float(xs_pct_rank_1m, field_name="xs_pct_rank_1m")
    if not (0.0 <= rank_1m <= 1.0):
        raise ValueError(f"xs_pct_rank_1m must lie in [0.0, 1.0], got {rank_1m!r}")

    jump_3m = _require_finite_float(xs_rank_jump_3m, field_name="xs_rank_jump_3m")
    if not (-1.0 <= jump_3m <= 1.0):
        raise ValueError(f"xs_rank_jump_3m must lie in [-1.0, 1.0], got {jump_3m!r}")

    vwap_atr = _require_finite_float(vwap_dist_atr, field_name="vwap_dist_atr")
    rvol = _require_finite_float(rvol_at_time, field_name="rvol_at_time")

    if isinstance(day_event_crowding_count, bool) or not isinstance(day_event_crowding_count, int):
        raise ValueError(
            f"day_event_crowding_count must be a non-negative int, got {day_event_crowding_count!r}"
        )
    if day_event_crowding_count < 0:
        raise ValueError(
            f"day_event_crowding_count must be non-negative, got {day_event_crowding_count!r}"
        )

    # Validate optional prospective telemetry format if supplied, without letting it gate anything.
    if xs_pct_rank_sec is not None:
        rank_sec = _require_finite_float(xs_pct_rank_sec, field_name="xs_pct_rank_sec")
        if not (0.0 <= rank_sec <= 1.0):
            raise ValueError(f"xs_pct_rank_sec must lie in [0.0, 1.0], got {rank_sec!r}")

    # Priority 1: Climax / chase exhaustion override fires BEFORE daemon 5s defer.
    if rank_1m >= 0.90 and (jump_3m >= 0.20 or vwap_atr > 1.80 or day_event_crowding_count >= 3):
        return "CLIMAX_CHASE_EXHAUSTION"

    # Priority 2: First-seconds 5s daemon defer during open 60s or low RVOL.
    if trigger_family == "FIRST_SECONDS_DAEMON_5S" and (
        session_bucket == "OPEN_FIRST_60S" or rvol < 2.50
    ):
        return "DAEMON_5S_DEFER"

    # Priority 3: Anti-chase caution band.
    if rank_1m >= 0.85 or jump_3m >= 0.15:
        return "ANTICHASE_CAUTION"

    # Priority 4: Crowded-day defer.
    if day_event_crowding_count >= 3:
        return "CROWDED_DAY_DEFER"

    # Priority 5: Calm, non-chased admit.
    return "CALM_NON_CHASED_ADMIT"


class XsRankedAlertRecord(BaseModel):
    """Typed cross-sectional alert telemetry record (strictly non-order-eligible)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    symbol: str = Field(min_length=1)
    bar_ts_utc: datetime
    session_bucket: str = Field(min_length=1)
    trigger_family: str = Field(min_length=1)
    daily_change_pct: float
    ret_from_open_pct: float
    upper_wick_frac: float
    xs_pct_rank_1m: float
    xs_rank_jump: float
    xs_rank_jump_3m: float
    xs_pct_rank_sec: float | None = None
    day_event_crowding_count: int = Field(ge=0)
    h128_orientation: H128Orientation = H128_ORIENTATION
    h128_advisory_band: H128AdvisoryBand
    order_eligible: Literal[False] = False

    @field_validator("bar_ts_utc")
    @classmethod
    def _validate_bar_ts_utc(cls, value: datetime) -> datetime:
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("bar_ts_utc must be timezone-aware UTC datetime")
        return value.astimezone(UTC)

    @field_validator("daily_change_pct", "ret_from_open_pct")
    @classmethod
    def _validate_finite_pct(cls, value: float) -> float:
        return _require_finite_float(value, field_name="pct")

    @field_validator("upper_wick_frac")
    @classmethod
    def _validate_upper_wick(cls, value: float) -> float:
        v = _require_finite_float(value, field_name="upper_wick_frac")
        if not (0.0 <= v <= 1.0):
            raise ValueError(f"upper_wick_frac must lie in [0.0, 1.0], got {v!r}")
        return v

    @field_validator("xs_pct_rank_1m")
    @classmethod
    def _validate_xs_rank(cls, value: float) -> float:
        v = _require_finite_float(value, field_name="xs_pct_rank_1m")
        if not (0.0 <= v <= 1.0):
            raise ValueError(f"xs_pct_rank_1m must lie in [0.0, 1.0], got {v!r}")
        return v

    @field_validator("xs_rank_jump", "xs_rank_jump_3m")
    @classmethod
    def _validate_xs_jump(cls, value: float) -> float:
        v = _require_finite_float(value, field_name="xs_rank_jump")
        if not (-1.0 <= v <= 1.0):
            raise ValueError(f"xs_rank_jump must lie in [-1.0, 1.0], got {v!r}")
        return v

    @field_validator("xs_pct_rank_sec")
    @classmethod
    def _validate_xs_rank_sec(cls, value: float | None) -> float | None:
        if value is None:
            return None
        v = _require_finite_float(value, field_name="xs_pct_rank_sec")
        if not (0.0 <= v <= 1.0):
            raise ValueError(f"xs_pct_rank_sec must lie in [0.0, 1.0], got {v!r}")
        return v

    @model_validator(mode="after")
    def _validate_jump_parity(self) -> XsRankedAlertRecord:
        if abs(self.xs_rank_jump - self.xs_rank_jump_3m) > 1e-12:
            raise ValueError(
                "xs_rank_jump and xs_rank_jump_3m must match exactly "
                f"(got {self.xs_rank_jump!r} vs {self.xs_rank_jump_3m!r})"
            )
        return self


def _validate_min_cohort_size(min_cohort_size: int) -> int:
    if isinstance(min_cohort_size, bool) or not isinstance(min_cohort_size, int):
        raise ValueError(f"min_cohort_size must be an int >= 2, got {min_cohort_size!r}")
    if min_cohort_size < 2:
        raise ValueError(f"min_cohort_size must be >= 2, got {min_cohort_size!r}")
    return min_cohort_size


def compute_xs_ranks_polars(
    df: pl.DataFrame,
    *,
    min_cohort_size: int = DEFAULT_MIN_COHORT_SIZE,
) -> pl.DataFrame:
    """Compute vectorized cross-sectional ranks and candle metrics using Polars.

    Input columns required:
        `symbol`, `bar_ts_utc`, `open`, `high`, `low`, `close`, `prev_close`, `session_open`.
    Optional input columns:
        `ret_1m_pct` (if omitted, computed causally as 1-bar close-to-close % return per symbol,
        falling back to `(close - open) / open * 100.0` on a symbol's first bar).
        `xs_pct_rank_sec` (preserved as prospective sub-minute telemetry if present; else null).

    Fail-closed guarantees:
    - Duplicate `(symbol, bar_ts_utc)` rows raise `ValueError`.
    - Non-positive or non-finite `prev_close` / `session_open` emit `null` for `daily_change_pct`
      / `ret_from_open_pct` (never `inf`/`NaN`).
    - Cross-sectional cohorts smaller than `min_cohort_size` emit `null` for `xs_pct_rank_1m`,
      `xs_rank_jump_3m`, and `xs_rank_jump`, with `cohort_valid = False`.
    """
    min_cohort = _validate_min_cohort_size(min_cohort_size)
    missing = _REQUIRED_BAR_COLUMNS.difference(df.columns)
    if missing:
        raise ValueError(f"Missing required bar columns: {sorted(missing)}")

    if df.height == 0:
        return pl.DataFrame(
            schema={
                "symbol": pl.String,
                "bar_ts_utc": df.schema["bar_ts_utc"],
                "open": pl.Float64,
                "high": pl.Float64,
                "low": pl.Float64,
                "close": pl.Float64,
                "prev_close": pl.Float64,
                "session_open": pl.Float64,
                "ret_1m_pct": pl.Float64,
                "daily_change_pct": pl.Float64,
                "ret_from_open_pct": pl.Float64,
                "upper_wick_frac": pl.Float64,
                "cohort_size": pl.Int64,
                "cohort_valid": pl.Boolean,
                "xs_pct_rank_1m": pl.Float64,
                "xs_rank_jump_3m": pl.Float64,
                "xs_rank_jump": pl.Float64,
                "xs_pct_rank_sec": pl.Float64,
            }
        )

    if df.select(["symbol", "bar_ts_utc"]).n_unique() != df.height:
        raise ValueError("Duplicate (symbol, bar_ts_utc) rows are prohibited")

    has_ret_1m = "ret_1m_pct" in df.columns
    has_rank_sec = "xs_pct_rank_sec" in df.columns

    work = df.sort(["symbol", "bar_ts_utc"]).with_columns(
        pl.col("open").cast(pl.Float64),
        pl.col("high").cast(pl.Float64),
        pl.col("low").cast(pl.Float64),
        pl.col("close").cast(pl.Float64),
        pl.col("prev_close").cast(pl.Float64),
        pl.col("session_open").cast(pl.Float64),
    )

    if has_ret_1m:
        ret_1m_expr = (
            pl.when(pl.col("ret_1m_pct").cast(pl.Float64).is_finite())
            .then(pl.col("ret_1m_pct").cast(pl.Float64))
            .otherwise(None)
            .alias("ret_1m_pct")
        )
    else:
        prev_bar_close = pl.col("close").shift(1).over("symbol")
        ret_1m_expr = (
            pl.when(
                pl.col("close").is_finite() & prev_bar_close.is_finite() & (prev_bar_close > 0.0)
            )
            .then(((pl.col("close") - prev_bar_close) / prev_bar_close) * 100.0)
            .when(pl.col("close").is_finite() & pl.col("open").is_finite() & (pl.col("open") > 0.0))
            .then(((pl.col("close") - pl.col("open")) / pl.col("open")) * 100.0)
            .otherwise(None)
            .alias("ret_1m_pct")
        )

    daily_change_expr = (
        pl.when(
            pl.col("close").is_finite()
            & pl.col("prev_close").is_finite()
            & (pl.col("prev_close") > 0.0)
        )
        .then(((pl.col("close") - pl.col("prev_close")) / pl.col("prev_close")) * 100.0)
        .otherwise(None)
        .alias("daily_change_pct")
    )

    ret_from_open_expr = (
        pl.when(
            pl.col("close").is_finite()
            & pl.col("session_open").is_finite()
            & (pl.col("session_open") > 0.0)
        )
        .then(((pl.col("close") - pl.col("session_open")) / pl.col("session_open")) * 100.0)
        .otherwise(None)
        .alias("ret_from_open_pct")
    )

    all_ohlc_finite = (
        pl.col("open").is_finite()
        & pl.col("high").is_finite()
        & pl.col("low").is_finite()
        & pl.col("close").is_finite()
    )
    upper_wick_expr = (
        pl.when(all_ohlc_finite & (pl.col("high") <= pl.col("low")))
        .then(pl.lit(0.0))
        .when(all_ohlc_finite & (pl.col("high") > pl.col("low")))
        .then(
            (
                (pl.col("high") - pl.max_horizontal(pl.col("open"), pl.col("close")))
                / (pl.col("high") - pl.col("low"))
            ).clip(0.0, 1.0)
        )
        .otherwise(None)
        .alias("upper_wick_frac")
    )

    rank_sec_expr = (
        pl.when(pl.col("xs_pct_rank_sec").cast(pl.Float64).is_finite())
        .then(pl.col("xs_pct_rank_sec").cast(pl.Float64))
        .otherwise(None)
        .alias("xs_pct_rank_sec")
        if has_rank_sec
        else pl.lit(None, dtype=pl.Float64).alias("xs_pct_rank_sec")
    )

    staged = work.with_columns(
        ret_1m_expr,
        daily_change_expr,
        ret_from_open_expr,
        upper_wick_expr,
        rank_sec_expr,
    )

    # Cross-sectional cohort size and average-rank tie handling at exact same `bar_ts_utc`.
    ranked = staged.with_columns(
        pl.col("ret_1m_pct").count().over("bar_ts_utc").cast(pl.Int64).alias("cohort_size"),
        pl.col("ret_1m_pct").rank(method="average").over("bar_ts_utc").alias("_avg_rank"),
    ).with_columns(
        (pl.col("cohort_size") >= min_cohort).alias("cohort_valid"),
        pl.when((pl.col("cohort_size") >= min_cohort) & pl.col("_avg_rank").is_not_null())
        .then((pl.col("_avg_rank") - 1.0) / (pl.col("cohort_size").cast(pl.Float64) - 1.0))
        .otherwise(None)
        .alias("xs_pct_rank_1m"),
    )

    # Strictly causal 3-bar rank jump per symbol ordered ascending by `bar_ts_utc`.
    final = (
        ranked.sort(["symbol", "bar_ts_utc"])
        .with_columns(
            (pl.col("xs_pct_rank_1m") - pl.col("xs_pct_rank_1m").shift(3).over("symbol")).alias(
                "xs_rank_jump_3m"
            )
        )
        .with_columns(pl.col("xs_rank_jump_3m").alias("xs_rank_jump"))
        .drop("_avg_rank")
        .sort(["bar_ts_utc", "symbol"])
    )
    return final


def compute_xs_ranks_duckdb(
    con: duckdb.DuckDBPyConnection,
    table_name: str,
    *,
    min_cohort_size: int = DEFAULT_MIN_COHORT_SIZE,
) -> pl.DataFrame:
    """Compute vectorized cross-sectional ranks and candle metrics using DuckDB SQL.

    Guaranteed to produce numerically identical (`abs(diff) < 1e-9`) values to
    `compute_xs_ranks_polars` for `xs_pct_rank_1m`, `xs_rank_jump_3m`, `xs_rank_jump`,
    `daily_change_pct`, `ret_from_open_pct`, and `upper_wick_frac`.
    """
    min_cohort = _validate_min_cohort_size(min_cohort_size)
    if not _SAFE_SQL_IDENT_RE.match(table_name):
        raise ValueError(f"Unsafe DuckDB table identifier: {table_name!r}")

    quoted_table = f'"{table_name}"'
    col_rows = con.execute(f"DESCRIBE {quoted_table}").fetchall()
    existing_cols = {str(row[0]) for row in col_rows}
    missing = _REQUIRED_BAR_COLUMNS.difference(existing_cols)
    if missing:
        raise ValueError(f"Missing required bar columns in {table_name!r}: {sorted(missing)}")

    dup_rows = con.execute(
        f"SELECT COUNT(*) - COUNT(DISTINCT (symbol, bar_ts_utc)) FROM {quoted_table}"  # noqa: S608
    ).fetchall()
    if dup_rows and int(dup_rows[0][0]) > 0:
        raise ValueError("Duplicate (symbol, bar_ts_utc) rows are prohibited")

    has_ret_1m = "ret_1m_pct" in existing_cols
    has_rank_sec = "xs_pct_rank_sec" in existing_cols

    ret_1m_sql = (
        "CASE WHEN ret_1m_pct IS NOT NULL AND isfinite(CAST(ret_1m_pct AS DOUBLE)) "
        "THEN CAST(ret_1m_pct AS DOUBLE) ELSE NULL END"
        if has_ret_1m
        else (
            "CASE "
            "WHEN close_f IS NOT NULL AND isfinite(close_f) "
            "  AND prev_bar_close IS NOT NULL AND isfinite(prev_bar_close) "
            "  AND prev_bar_close > 0.0 "
            "  THEN ((close_f - prev_bar_close) / prev_bar_close) * 100.0 "
            "WHEN close_f IS NOT NULL AND isfinite(close_f) "
            "  AND open_f IS NOT NULL AND isfinite(open_f) "
            "  AND open_f > 0.0 "
            "  THEN ((close_f - open_f) / open_f) * 100.0 "
            "ELSE NULL END"
        )
    )

    rank_sec_sql = (
        "CASE WHEN xs_pct_rank_sec IS NOT NULL AND isfinite(CAST(xs_pct_rank_sec AS DOUBLE)) "
        "THEN CAST(xs_pct_rank_sec AS DOUBLE) ELSE NULL END"
        if has_rank_sec
        else "CAST(NULL AS DOUBLE)"
    )

    query = f"""
    WITH base AS (
        SELECT
            symbol,
            bar_ts_utc,
            CAST(open AS DOUBLE) AS open_f,
            CAST(high AS DOUBLE) AS high_f,
            CAST(low AS DOUBLE) AS low_f,
            CAST(close AS DOUBLE) AS close_f,
            CAST(prev_close AS DOUBLE) AS prev_close_f,
            CAST(session_open AS DOUBLE) AS session_open_f,
            LAG(CAST(close AS DOUBLE), 1) OVER (
                PARTITION BY symbol ORDER BY bar_ts_utc ASC
            ) AS prev_bar_close,
            {rank_sec_sql} AS xs_pct_rank_sec
            {", CAST(ret_1m_pct AS DOUBLE) AS ret_1m_pct" if has_ret_1m else ""}
        FROM {quoted_table}
    ),
    features AS (
        SELECT
            symbol,
            bar_ts_utc,
            open_f AS open,
            high_f AS high,
            low_f AS low,
            close_f AS close,
            prev_close_f AS prev_close,
            session_open_f AS session_open,
            {ret_1m_sql} AS ret_1m_pct,
            CASE
                WHEN close_f IS NOT NULL AND isfinite(close_f)
                 AND prev_close_f IS NOT NULL AND isfinite(prev_close_f)
                 AND prev_close_f > 0.0
                THEN ((close_f - prev_close_f) / prev_close_f) * 100.0
                ELSE NULL
            END AS daily_change_pct,
            CASE
                WHEN close_f IS NOT NULL AND isfinite(close_f)
                 AND session_open_f IS NOT NULL AND isfinite(session_open_f)
                 AND session_open_f > 0.0
                THEN ((close_f - session_open_f) / session_open_f) * 100.0
                ELSE NULL
            END AS ret_from_open_pct,
            CASE
                WHEN open_f IS NOT NULL AND isfinite(open_f)
                 AND high_f IS NOT NULL AND isfinite(high_f)
                 AND low_f IS NOT NULL AND isfinite(low_f)
                 AND close_f IS NOT NULL AND isfinite(close_f)
                THEN CASE
                    WHEN high_f <= low_f THEN 0.0
                    ELSE LEAST(
                        1.0,
                        GREATEST(
                            0.0,
                            (high_f - GREATEST(open_f, close_f)) / (high_f - low_f)
                        )
                    )
                END
                ELSE NULL
            END AS upper_wick_frac,
            xs_pct_rank_sec
        FROM base
    ),
    valid_ranks AS (
        SELECT
            symbol,
            bar_ts_utc,
            CAST(COUNT(*) OVER (PARTITION BY bar_ts_utc) AS BIGINT) AS valid_cohort_size,
            CAST(
                RANK() OVER (PARTITION BY bar_ts_utc ORDER BY ret_1m_pct ASC)
                AS DOUBLE
            ) + (
                CAST(COUNT(*) OVER (PARTITION BY bar_ts_utc, ret_1m_pct) AS DOUBLE) - 1.0
            ) / 2.0 AS avg_rank
        FROM features
        WHERE ret_1m_pct IS NOT NULL
    ),
    cohort_counts AS (
        SELECT
            bar_ts_utc,
            CAST(COUNT(ret_1m_pct) AS BIGINT) AS cohort_size
        FROM features
        GROUP BY bar_ts_utc
    ),
    joined AS (
        SELECT
            f.symbol,
            f.bar_ts_utc,
            f.open,
            f.high,
            f.low,
            f.close,
            f.prev_close,
            f.session_open,
            f.ret_1m_pct,
            f.daily_change_pct,
            f.ret_from_open_pct,
            f.upper_wick_frac,
            cc.cohort_size,
            (cc.cohort_size >= ?) AS cohort_valid,
            CASE
                WHEN cc.cohort_size >= ? AND vr.avg_rank IS NOT NULL
                THEN (vr.avg_rank - 1.0) / (CAST(cc.cohort_size AS DOUBLE) - 1.0)
                ELSE NULL
            END AS xs_pct_rank_1m,
            f.xs_pct_rank_sec
        FROM features AS f
        INNER JOIN cohort_counts AS cc
            ON f.bar_ts_utc = cc.bar_ts_utc
        LEFT JOIN valid_ranks AS vr
            ON f.symbol = vr.symbol AND f.bar_ts_utc = vr.bar_ts_utc
    ),
    with_jumps AS (
        SELECT
            symbol,
            bar_ts_utc,
            open,
            high,
            low,
            close,
            prev_close,
            session_open,
            ret_1m_pct,
            daily_change_pct,
            ret_from_open_pct,
            upper_wick_frac,
            cohort_size,
            cohort_valid,
            xs_pct_rank_1m,
            xs_pct_rank_1m - LAG(xs_pct_rank_1m, 3) OVER (
                PARTITION BY symbol ORDER BY bar_ts_utc ASC
            ) AS xs_rank_jump_3m,
            xs_pct_rank_sec
        FROM joined
    )
    SELECT
        symbol,
        bar_ts_utc,
        open,
        high,
        low,
        close,
        prev_close,
        session_open,
        ret_1m_pct,
        daily_change_pct,
        ret_from_open_pct,
        upper_wick_frac,
        cohort_size,
        cohort_valid,
        xs_pct_rank_1m,
        xs_rank_jump_3m,
        xs_rank_jump_3m AS xs_rank_jump,
        xs_pct_rank_sec
    FROM with_jumps
    ORDER BY bar_ts_utc ASC, symbol ASC
    """  # noqa: S608

    arrow_table = con.sql(query, params=[min_cohort, min_cohort]).to_arrow_table()
    result = pl.from_arrow(arrow_table)
    if not isinstance(result, pl.DataFrame):
        raise RuntimeError(f"Expected Polars DataFrame from DuckDB query, got {type(result)!r}")
    return result


__all__ = [
    "DEFAULT_MIN_COHORT_SIZE",
    "H128AdvisoryBand",
    "H128Orientation",
    "H128_ORIENTATION",
    "XsRankedAlertRecord",
    "classify_h128_advisory_band",
    "compute_daily_change_pct",
    "compute_day_event_crowding_counts",
    "compute_ret_from_open_pct",
    "compute_upper_wick_frac",
    "compute_xs_ranks_duckdb",
    "compute_xs_ranks_polars",
]
