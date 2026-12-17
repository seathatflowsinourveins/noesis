"""Canonical Consolidated DuckDB ASOF JOIN Post-Alert Grader (PR-T3 / ADR-0055).

Consolidates post-alert forward decay grading into ONE single DuckDB SQL ``ASOF JOIN`` + exact
``Decimal`` grader over Parquet/Arrow/Polars forward price observations:
  - Horizons: ``T+5s``, ``T+30s``, ``T+1m``, ``T+5m``, ``T+15m``, ``T+30m``, ``T+60m``.
  - Computes exact ``Decimal`` MFE, MAE, net bps, Rule-612 stop survival (100% delegated to
    immutable ``src/tier0_sota/risk.py``), and R-multiple.
  - Attributes each mature alert to ``TRUE_EARLY_META_TREND``, ``POST_INCENTIVE_CHASE_TRAP``,
    ``FALSE_ALARM_NOISE``, or ``PENDING_OUTCOME``.
  - Enforces temporal isolation in BOTH Python and DuckDB SQL:
      * ``FIT_PREWALL`` strictly enforces ``<= 2026-10-01`` (America/New_York trade date) and
        unconditionally refuses the sealed holdout window ``2026-10-02..2026-10-15``.
      * ``LIVE_RECORD_SHADOW`` allows post-``2026-10-15`` live paper recordings while STILL
        unconditionally refusing the sealed holdout window ``2026-10-02..2026-10-15``.
  - Segments Track 1 (Mid/Large) vs Track 2 (Small-Cap Extreme) with fail-closed promotion gate
    (``>= 30`` mature alerts AND ``>= 20`` independent NYSE trading sessions).

Governance: ``paper_only=True``, ``live_execution_enabled=False``, ``semi_auto_confirmed=False``,
``order_eligible=False``.
"""

from __future__ import annotations

import math
import numbers
from collections.abc import Mapping, Sequence
from datetime import UTC, date, datetime
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation
from pathlib import Path
from typing import Any, Final, Literal
from zoneinfo import ZoneInfo

import duckdb
import pandas_market_calendars as mcal
import polars as pl
from pydantic import BaseModel, ConfigDict, Field

from tier0_sota import risk as _risk
from tier0_sota.tv.subsecond_ignition import (
    TRACK_1_TECHNICAL_SECTOR_MID_LARGE,
    TRACK_2_SMALL_CAP_EARLY_EXTREME,
    TrackName,
)

SCHEMA_VERSION: Final[Literal["tier0.post-alert-grader.v1"]] = "tier0.post-alert-grader.v1"

FIT_CUTOFF_DATE: Final[date] = date(2026, 10, 1)
SEALED_HOLDOUT_START: Final[date] = date(2026, 10, 2)
SEALED_HOLDOUT_END: Final[date] = date(2026, 10, 15)

MIN_MATURE_ALERTS_PER_TRACK: Final[int] = 30
MIN_NYSE_SESSIONS_PER_TRACK: Final[int] = 20
MIN_COVERAGE_RATIO_PER_TRACK: Final[float] = 0.60
MAX_CPCV_PBO_EXCLUSIVE: Final[float] = 0.50
CHASE_TRAP_FLOOR_PENALTY_BPS: Final[float] = 50.0

HORIZON_SECONDS: Final[dict[str, int]] = {
    "T+5s": 5,
    "T+30s": 30,
    "T+1m": 60,
    "T+5m": 300,
    "T+15m": 900,
    "T+30m": 1800,
    "T+60m": 3600,
}

GradingMode = Literal["FIT_PREWALL", "LIVE_RECORD_SHADOW"]
AlertDirection = Literal["LONG", "SHORT"]
AttributionClass = Literal[
    "TRUE_EARLY_META_TREND",
    "POST_INCENTIVE_CHASE_TRAP",
    "FALSE_ALARM_NOISE",
    "PENDING_OUTCOME",
]

_NY_TZ: Final[ZoneInfo] = ZoneInfo("America/New_York")
_NS_PER_SEC: Final[int] = 1_000_000_000
_BPS_SCALE: Final[Decimal] = Decimal("10000")
_BPS_QUANT: Final[Decimal] = Decimal("0.0001")
_ZERO: Final[Decimal] = Decimal("0")


class HoldoutLeakageError(ValueError):
    """Raised fail-closed when any alert or forward bar breaches FIT/holdout temporal walls."""


class AlertRecordInput(BaseModel):
    """Causal alert event submitted for DuckDB ASOF forward grading."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    alert_id: str = Field(min_length=1)
    symbol: str = Field(min_length=1)
    track: TrackName
    side: AlertDirection
    alert_ts_ns: int = Field(gt=0)
    entry_price: Decimal = Field(gt=_ZERO)
    chase_flagged: bool = False
    mtf_agreement: str = "OPTIONAL_UNAVAILABLE"


class PostAlertGradedOutcome(BaseModel):
    """Exact Decimal graded outcome for a single alert across T+5s..T+60m horizons."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    alert_id: str
    symbol: str
    track: TrackName
    side: AlertDirection
    alert_ts_utc: str
    entry_price: str
    rule612_stop_price: str
    rule612_survived: bool
    horizon_returns_bps: dict[str, str | None]
    mfe_bps: str | None
    mae_bps: str | None
    net_bps: str | None
    net_r_multiple: str | None
    time_to_mfe_secs: float | None
    classification: AttributionClass
    highest_lossless_tier_reached: str
    mtf_agreement: str
    chase_flagged: bool = False
    delays_ignition: Literal[False] = False
    paper_only: Literal[True] = True
    live_execution_enabled: Literal[False] = False
    semi_auto_confirmed: Literal[False] = False
    order_eligible: Literal[False] = False


class TrackGradeSummary(BaseModel):
    """Per-track post-alert summary compatible with the Marimo Operate-mode cockpit."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    track: TrackName
    total_alerts: int
    usable_denominator: int
    nyse_sessions_observed: int
    classification_counts: dict[str, int]
    mean_net_bps: str | None
    mean_mfe_bps: str | None
    mean_mae_bps: str | None
    mean_r_multiple: str | None
    promotion_gate_status: Literal["INSUFFICIENT_SAMPLE", "ELIGIBLE_FOR_AB_EVALUATION"]


class PostAlertGraderManifest(BaseModel):
    """Consolidated post-alert performance manifest (single DuckDB ASOF JOIN SSOT)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal["tier0.post-alert-grader.v1"] = SCHEMA_VERSION
    mode: GradingMode
    fit_cutoff_date: str = FIT_CUTOFF_DATE.isoformat()
    sealed_holdout_window: str = (
        f"{SEALED_HOLDOUT_START.isoformat()}..{SEALED_HOLDOUT_END.isoformat()}"
    )
    paper_only: Literal[True] = True
    live_execution_enabled: Literal[False] = False
    semi_auto_confirmed: Literal[False] = False
    order_eligible: Literal[False] = False
    by_track: dict[str, TrackGradeSummary]
    records: list[PostAlertGradedOutcome]


def _ts_ns_to_ny_date(ts_ns: int) -> date:
    return datetime.fromtimestamp(ts_ns / _NS_PER_SEC, tz=UTC).astimezone(_NY_TZ).date()


def assert_temporal_wall_allowed(
    ts_ns: int, *, mode: GradingMode, label: str = "timestamp"
) -> None:
    """Enforce FIT <= 2026-10-01 and unconditional sealed holdout 2026-10-02..2026-10-15 block."""
    ny_d = _ts_ns_to_ny_date(ts_ns)
    if SEALED_HOLDOUT_START <= ny_d <= SEALED_HOLDOUT_END:
        raise HoldoutLeakageError(
            f"Refused {label} on sealed holdout date {ny_d.isoformat()} "
            f"(blocked window {SEALED_HOLDOUT_START}..{SEALED_HOLDOUT_END})"
        )
    if mode == "FIT_PREWALL" and ny_d > FIT_CUTOFF_DATE:
        raise HoldoutLeakageError(
            f"Refused {label} on {ny_d.isoformat()} under FIT_PREWALL "
            f"(strict cutoff <= {FIT_CUTOFF_DATE.isoformat()})"
        )


def _signed_return_bps(entry: Decimal, target: Decimal, side: AlertDirection) -> Decimal:
    diff = (target - entry) if side == "LONG" else (entry - target)
    return ((diff / entry) * _BPS_SCALE).quantize(_BPS_QUANT, rounding=ROUND_HALF_UP)


def _mean_dec_str(values: Sequence[Decimal]) -> str | None:
    if not values:
        return None
    mean_v = (sum(values, _ZERO) / Decimal(len(values))).quantize(
        _BPS_QUANT, rounding=ROUND_HALF_UP
    )
    return str(mean_v)


def _lossless_tier_for_r(r_mult: Decimal) -> str:
    if r_mult >= Decimal("3.0"):
        return "T4_3R_LOCK_225R"
    if r_mult >= Decimal("2.0"):
        return "T3_2R_LOCK_135R"
    if r_mult >= Decimal("1.0"):
        return "T2_1R_LOCK_050R"
    if r_mult >= Decimal("0.5"):
        return "T1_05R_BREAKEVEN"
    return "NONE"


def _classify_outcome(
    *,
    chase_flagged: bool,
    rule612_survived: bool,
    mfe_bps: Decimal,
    mae_bps: Decimal,
    net_bps: Decimal,
    t30s_bps: Decimal | None,
    t5m_bps: Decimal | None,
    track: TrackName,
) -> AttributionClass:
    trend_mfe_floor = (
        Decimal("40") if track == TRACK_1_TECHNICAL_SECTOR_MID_LARGE else Decimal("80")
    )
    trap_mae_floor = (
        Decimal("-50") if track == TRACK_1_TECHNICAL_SECTOR_MID_LARGE else Decimal("-100")
    )

    if chase_flagged and (not rule612_survived or net_bps < _ZERO):
        return "POST_INCENTIVE_CHASE_TRAP"
    if not rule612_survived and mfe_bps < trend_mfe_floor:
        return "POST_INCENTIVE_CHASE_TRAP"
    if (
        mae_bps <= trap_mae_floor
        and (
            (t30s_bps is not None and t30s_bps < _ZERO)
            or (t5m_bps is not None and t5m_bps <= trap_mae_floor)
        )
        and net_bps < _ZERO
    ):
        return "POST_INCENTIVE_CHASE_TRAP"
    if rule612_survived and mfe_bps >= trend_mfe_floor and net_bps > _ZERO:
        return "TRUE_EARLY_META_TREND"
    return "FALSE_ALARM_NOISE"


def _count_nyse_sessions(records: Sequence[PostAlertGradedOutcome], track: TrackName) -> int:
    mature_dates: set[date] = set()
    for rec in records:
        if rec.track != track or rec.classification == "PENDING_OUTCOME":
            continue
        dt = datetime.fromisoformat(rec.alert_ts_utc)
        mature_dates.add(dt.astimezone(_NY_TZ).date())
    if not mature_dates:
        return 0
    lo = min(mature_dates)
    hi = max(mature_dates)
    cal = mcal.get_calendar("NYSE")
    valid = {ts.date() for ts in cal.valid_days(start_date=lo.isoformat(), end_date=hi.isoformat())}
    return len(mature_dates & valid)


def grade_post_alerts_duckdb(
    alerts: Sequence[AlertRecordInput],
    forward_bars: pl.DataFrame,
    *,
    mode: GradingMode = "FIT_PREWALL",
    min_mature_horizon: str = "T+5m",
) -> PostAlertGraderManifest:
    """Grade alerts with a single DuckDB SQL ``ASOF JOIN`` + exact ``Decimal`` excursion math."""
    required_cols = {"symbol", "ts_ns", "high", "low", "close"}
    if not required_cols.issubset(forward_bars.columns):
        missing = sorted(required_cols - set(forward_bars.columns))
        raise ValueError(f"forward_bars missing required columns: {missing}")
    if min_mature_horizon not in HORIZON_SECONDS:
        raise ValueError(f"Unknown min_mature_horizon: {min_mature_horizon!r}")

    # 1. Fail-closed temporal wall check in Python BEFORE SQL registration
    for a in alerts:
        assert_temporal_wall_allowed(a.alert_ts_ns, mode=mode, label=f"alert:{a.alert_id}")

    if not forward_bars.is_empty():
        for ts_val in forward_bars["ts_ns"].to_list():
            assert_temporal_wall_allowed(int(ts_val), mode=mode, label="forward_bar")

    fit_cutoff_exclusive_utc_ns = int(
        datetime(2026, 10, 2, 0, 0, 0, tzinfo=_NY_TZ).astimezone(UTC).timestamp() * _NS_PER_SEC
    )
    holdout_start_utc_ns = fit_cutoff_exclusive_utc_ns
    holdout_end_exclusive_utc_ns = int(
        datetime(2026, 10, 16, 0, 0, 0, tzinfo=_NY_TZ).astimezone(UTC).timestamp() * _NS_PER_SEC
    )

    if not alerts:
        empty_by_track: dict[str, TrackGradeSummary] = {
            str(t): TrackGradeSummary(
                track=t,
                total_alerts=0,
                usable_denominator=0,
                nyse_sessions_observed=0,
                classification_counts={
                    "TRUE_EARLY_META_TREND": 0,
                    "POST_INCENTIVE_CHASE_TRAP": 0,
                    "FALSE_ALARM_NOISE": 0,
                    "PENDING_OUTCOME": 0,
                },
                mean_net_bps=None,
                mean_mfe_bps=None,
                mean_mae_bps=None,
                mean_r_multiple=None,
                promotion_gate_status="INSUFFICIENT_SAMPLE",
            )
            for t in (TRACK_1_TECHNICAL_SECTOR_MID_LARGE, TRACK_2_SMALL_CAP_EARLY_EXTREME)
        }
        return PostAlertGraderManifest(mode=mode, by_track=empty_by_track, records=[])

    alerts_df = pl.DataFrame(
        [
            {
                "alert_id": a.alert_id,
                "symbol": a.symbol.strip().upper(),
                "alert_ts_ns": a.alert_ts_ns,
            }
            for a in alerts
        ],
        schema={"alert_id": pl.String, "symbol": pl.String, "alert_ts_ns": pl.Int64},
    )
    bars_df = forward_bars.select(
        pl.col("symbol").cast(pl.String).str.to_uppercase(),
        pl.col("ts_ns").cast(pl.Int64),
        pl.col("high").cast(pl.Float64),
        pl.col("low").cast(pl.Float64),
        pl.col("close").cast(pl.Float64),
    ).sort(["symbol", "ts_ns"])

    horizon_grid = pl.DataFrame(
        [
            {
                "alert_id": a.alert_id,
                "symbol": a.symbol.strip().upper(),
                "alert_ts_ns": a.alert_ts_ns,
                "horizon_name": h_name,
                "target_ts_ns": a.alert_ts_ns + h_sec * _NS_PER_SEC,
            }
            for a in alerts
            for h_name, h_sec in HORIZON_SECONDS.items()
        ],
        schema={
            "alert_id": pl.String,
            "symbol": pl.String,
            "alert_ts_ns": pl.Int64,
            "horizon_name": pl.String,
            "target_ts_ns": pl.Int64,
        },
    ).sort(["symbol", "target_ts_ns"])

    # 2. Enforce temporal wall ALSO inside DuckDB SQL WHERE clause + compute ASOF JOIN horizons
    enforce_prewall = mode == "FIT_PREWALL"
    max_window_ns = 3600 * _NS_PER_SEC
    with duckdb.connect(":memory:", config={"threads": 2, "memory_limit": "256MB"}) as conn:
        conn.register("_alerts", alerts_df)
        conn.register("_bars_raw", bars_df)
        conn.register("_hgrid", horizon_grid)

        conn.execute(
            """
            CREATE TEMP TABLE _bars_safe AS
            SELECT symbol, ts_ns, high, low, close
            FROM _bars_raw
            WHERE NOT (ts_ns >= ? AND ts_ns < ?)
              AND (NOT ? OR ts_ns < ?)
            ORDER BY symbol, ts_ns
            """,
            [
                holdout_start_utc_ns,
                holdout_end_exclusive_utc_ns,
                enforce_prewall,
                fit_cutoff_exclusive_utc_ns,
            ],
        )

        asof_rows = conn.execute(
            """
            WITH sym_bounds AS (
                SELECT symbol, MAX(ts_ns) AS max_obs_ts_ns
                FROM _bars_safe
                GROUP BY symbol
            )
            SELECT
                g.alert_id,
                g.horizon_name,
                CASE
                    WHEN sb.max_obs_ts_ns IS NOT NULL
                     AND sb.max_obs_ts_ns >= g.target_ts_ns
                     AND b.ts_ns > g.alert_ts_ns
                    THEN b.ts_ns
                    ELSE NULL
                END AS matched_ts_ns,
                CASE
                    WHEN sb.max_obs_ts_ns IS NOT NULL
                     AND sb.max_obs_ts_ns >= g.target_ts_ns
                     AND b.ts_ns > g.alert_ts_ns
                    THEN b.close
                    ELSE NULL
                END AS matched_close
            FROM _hgrid AS g
            LEFT JOIN sym_bounds AS sb
              ON g.symbol = sb.symbol
            ASOF LEFT JOIN _bars_safe AS b
              ON g.symbol = b.symbol
             AND g.target_ts_ns >= b.ts_ns
            """
        ).fetchall()

        excursion_rows = conn.execute(
            """
            SELECT
                a.alert_id,
                b.ts_ns,
                b.high,
                b.low,
                b.close
            FROM _alerts AS a
            INNER JOIN _bars_safe AS b
              ON a.symbol = b.symbol
             AND b.ts_ns > a.alert_ts_ns
             AND b.ts_ns <= (a.alert_ts_ns + ?)
            ORDER BY a.alert_id, b.ts_ns
            """,
            [max_window_ns],
        ).fetchall()

    asof_map: dict[tuple[str, str], tuple[int | None, float | None]] = {}
    for aid, h_name, m_ts, m_close in asof_rows:
        asof_map[(str(aid), str(h_name))] = (
            int(m_ts) if m_ts is not None else None,
            float(m_close) if m_close is not None else None,
        )

    bars_by_alert: dict[str, list[tuple[int, float, float, float]]] = {}
    for aid, ts_ns, hi, lo, cl in excursion_rows:
        bars_by_alert.setdefault(str(aid), []).append((int(ts_ns), float(hi), float(lo), float(cl)))

    graded_records: list[PostAlertGradedOutcome] = []
    for alert in alerts:
        entry_q = _risk.quantize_rule_612(alert.entry_price, side=alert.side, is_stop=False)
        stop_q = _risk.compute_capped_stop_price(entry_q, alert.side)
        stop_risk_bps = abs(_signed_return_bps(entry_q, stop_q, alert.side))
        if stop_risk_bps <= _ZERO:
            stop_risk_bps = Decimal("1")

        horizon_bps_dec: dict[str, Decimal | None] = {}
        horizon_bps_str: dict[str, str | None] = {}
        for h_name in HORIZON_SECONDS:
            m_ts, m_close = asof_map.get((alert.alert_id, h_name), (None, None))
            if m_ts is None or m_close is None or m_ts <= alert.alert_ts_ns:
                horizon_bps_dec[h_name] = None
                horizon_bps_str[h_name] = None
            else:
                ret = _signed_return_bps(entry_q, Decimal(str(m_close)), alert.side)
                horizon_bps_dec[h_name] = ret
                horizon_bps_str[h_name] = str(ret)

        fwd = bars_by_alert.get(alert.alert_id, [])
        alert_ts_utc = datetime.fromtimestamp(alert.alert_ts_ns / _NS_PER_SEC, tz=UTC).isoformat()

        if not fwd or horizon_bps_dec.get(min_mature_horizon) is None:
            graded_records.append(
                PostAlertGradedOutcome(
                    alert_id=alert.alert_id,
                    symbol=alert.symbol.strip().upper(),
                    track=alert.track,
                    side=alert.side,
                    alert_ts_utc=alert_ts_utc,
                    entry_price=str(entry_q),
                    rule612_stop_price=str(stop_q),
                    rule612_survived=True,
                    horizon_returns_bps=horizon_bps_str,
                    mfe_bps=None,
                    mae_bps=None,
                    net_bps=None,
                    net_r_multiple=None,
                    time_to_mfe_secs=None,
                    classification="PENDING_OUTCOME",
                    highest_lossless_tier_reached="NONE",
                    mtf_agreement=alert.mtf_agreement,
                    chase_flagged=alert.chase_flagged,
                )
            )
            continue

        best_mfe = Decimal("-999999")
        worst_mae = Decimal("999999")
        mfe_ts_ns = fwd[0][0]
        survived = True

        for b_ts, b_hi, b_lo, _b_cl in fwd:
            hi_d = Decimal(str(b_hi))
            lo_d = Decimal(str(b_lo))
            if alert.side == "LONG":
                fav_bps = _signed_return_bps(entry_q, hi_d, "LONG")
                adv_bps = _signed_return_bps(entry_q, lo_d, "LONG")
                if lo_d <= stop_q:
                    survived = False
            else:
                fav_bps = _signed_return_bps(entry_q, lo_d, "SHORT")
                adv_bps = _signed_return_bps(entry_q, hi_d, "SHORT")
                if hi_d >= stop_q:
                    survived = False

            if fav_bps > best_mfe:
                best_mfe = fav_bps
                mfe_ts_ns = b_ts
            if adv_bps < worst_mae:
                worst_mae = adv_bps

        # Latest available horizon return (prefers T+60m -> T+30m -> ... -> T+5m)
        net_dec = Decimal("0")
        for h_key in reversed(list(HORIZON_SECONDS.keys())):
            val = horizon_bps_dec.get(h_key)
            if val is not None:
                net_dec = val
                break
        if not survived and net_dec > -stop_risk_bps:
            net_dec = -stop_risk_bps

        r_mult = (net_dec / stop_risk_bps).quantize(_BPS_QUANT, rounding=ROUND_HALF_UP)
        mfe_r_mult = (best_mfe / stop_risk_bps).quantize(_BPS_QUANT, rounding=ROUND_HALF_UP)
        time_to_mfe_secs = round((mfe_ts_ns - alert.alert_ts_ns) / float(_NS_PER_SEC), 3)

        classification = _classify_outcome(
            chase_flagged=alert.chase_flagged,
            rule612_survived=survived,
            mfe_bps=best_mfe,
            mae_bps=worst_mae,
            net_bps=net_dec,
            t30s_bps=horizon_bps_dec.get("T+30s"),
            t5m_bps=horizon_bps_dec.get("T+5m"),
            track=alert.track,
        )

        graded_records.append(
            PostAlertGradedOutcome(
                alert_id=alert.alert_id,
                symbol=alert.symbol.strip().upper(),
                track=alert.track,
                side=alert.side,
                alert_ts_utc=alert_ts_utc,
                entry_price=str(entry_q),
                rule612_stop_price=str(stop_q),
                rule612_survived=survived,
                horizon_returns_bps=horizon_bps_str,
                mfe_bps=str(best_mfe),
                mae_bps=str(worst_mae),
                net_bps=str(net_dec),
                net_r_multiple=str(r_mult),
                time_to_mfe_secs=time_to_mfe_secs,
                classification=classification,
                highest_lossless_tier_reached=(
                    _lossless_tier_for_r(mfe_r_mult) if survived else "NONE"
                ),
                mtf_agreement=alert.mtf_agreement,
                chase_flagged=alert.chase_flagged,
            )
        )

    by_track: dict[str, TrackGradeSummary] = {}
    for track_name in (TRACK_1_TECHNICAL_SECTOR_MID_LARGE, TRACK_2_SMALL_CAP_EARLY_EXTREME):
        t_recs = [r for r in graded_records if r.track == track_name]
        counts = {
            "TRUE_EARLY_META_TREND": 0,
            "POST_INCENTIVE_CHASE_TRAP": 0,
            "FALSE_ALARM_NOISE": 0,
            "PENDING_OUTCOME": 0,
        }
        for r in t_recs:
            counts[r.classification] += 1
        mature = [r for r in t_recs if r.classification != "PENDING_OUTCOME"]
        sessions_n = _count_nyse_sessions(graded_records, track_name)
        gate_ok = (
            len(mature) >= MIN_MATURE_ALERTS_PER_TRACK and sessions_n >= MIN_NYSE_SESSIONS_PER_TRACK
        )
        by_track[track_name] = TrackGradeSummary(
            track=track_name,
            total_alerts=len(t_recs),
            usable_denominator=len(mature),
            nyse_sessions_observed=sessions_n,
            classification_counts=counts,
            mean_net_bps=_mean_dec_str([Decimal(r.net_bps) for r in mature if r.net_bps]),
            mean_mfe_bps=_mean_dec_str([Decimal(r.mfe_bps) for r in mature if r.mfe_bps]),
            mean_mae_bps=_mean_dec_str([Decimal(r.mae_bps) for r in mature if r.mae_bps]),
            mean_r_multiple=_mean_dec_str(
                [Decimal(r.net_r_multiple) for r in mature if r.net_r_multiple]
            ),
            promotion_gate_status=(
                "ELIGIBLE_FOR_AB_EVALUATION" if gate_ok else "INSUFFICIENT_SAMPLE"
            ),
        )

    return PostAlertGraderManifest(mode=mode, by_track=by_track, records=graded_records)


def write_post_alert_parquet(manifest: PostAlertGraderManifest, path: Path) -> Path:
    """Persist graded post-alert outcomes deterministically to Parquet via Polars."""
    rows = [
        {
            "alert_id": r.alert_id,
            "symbol": r.symbol,
            "track": r.track,
            "side": r.side,
            "alert_ts_utc": r.alert_ts_utc,
            "entry_price": r.entry_price,
            "rule612_stop_price": r.rule612_stop_price,
            "rule612_survived": r.rule612_survived,
            "t_5s_bps": r.horizon_returns_bps.get("T+5s"),
            "t_30s_bps": r.horizon_returns_bps.get("T+30s"),
            "t_1m_bps": r.horizon_returns_bps.get("T+1m"),
            "t_5m_bps": r.horizon_returns_bps.get("T+5m"),
            "t_15m_bps": r.horizon_returns_bps.get("T+15m"),
            "t_30m_bps": r.horizon_returns_bps.get("T+30m"),
            "t_60m_bps": r.horizon_returns_bps.get("T+60m"),
            "mfe_bps": r.mfe_bps,
            "mae_bps": r.mae_bps,
            "net_bps": r.net_bps,
            "net_r_multiple": r.net_r_multiple,
            "time_to_mfe_secs": r.time_to_mfe_secs,
            "classification": r.classification,
            "highest_lossless_tier_reached": r.highest_lossless_tier_reached,
            "mtf_agreement": r.mtf_agreement,
            "delays_ignition": r.delays_ignition,
            "order_eligible": r.order_eligible,
        }
        for r in manifest.records
    ]
    schema: dict[str, Any] = {
        "alert_id": pl.String,
        "symbol": pl.String,
        "track": pl.String,
        "side": pl.String,
        "alert_ts_utc": pl.String,
        "entry_price": pl.String,
        "rule612_stop_price": pl.String,
        "rule612_survived": pl.Boolean,
        "t_5s_bps": pl.String,
        "t_30s_bps": pl.String,
        "t_1m_bps": pl.String,
        "t_5m_bps": pl.String,
        "t_15m_bps": pl.String,
        "t_30m_bps": pl.String,
        "t_60m_bps": pl.String,
        "mfe_bps": pl.String,
        "mae_bps": pl.String,
        "net_bps": pl.String,
        "net_r_multiple": pl.String,
        "time_to_mfe_secs": pl.Float64,
        "classification": pl.String,
        "highest_lossless_tier_reached": pl.String,
        "mtf_agreement": pl.String,
        "delays_ignition": pl.Boolean,
        "order_eligible": pl.Boolean,
    }
    df = pl.DataFrame(rows, schema=schema) if rows else pl.DataFrame(schema=schema)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.write_parquet(path)
    return path


class TrackCompoundingTunerSlice(BaseModel):
    """Per-track Optuna / skfolio / MLflow compounding tuner input (fail-closed promotion lock)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    track: TrackName
    total_alerts: int = 0
    mature_n: int
    coverage_ratio: float = 0.0
    nyse_sessions_observed: int
    cpcv_pbo: float | None = None
    promotion_authorized: bool
    promotion_refusal_reasons: tuple[str, ...] = ()
    mean_net_bps: float | None = None
    optuna_objective_bps: float | None
    early_trend_rate: float | None
    chase_trap_rate: float | None
    false_alarm_rate: float | None
    skfolio_return_series: list[float]


class CompoundingTunerPayload(BaseModel):
    """Off-hot-path payload feeding Optuna / skfolio CPCV / MLflow from graded post-alert rows."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal["tier0.post-alert-grader.v1"] = SCHEMA_VERSION
    mode: GradingMode
    fit_cutoff_date: str = FIT_CUTOFF_DATE.isoformat()
    sealed_holdout_window: str = (
        f"{SEALED_HOLDOUT_START.isoformat()}..{SEALED_HOLDOUT_END.isoformat()}"
    )
    any_track_promotion_authorized: bool
    by_track: dict[str, TrackCompoundingTunerSlice]
    mlflow_metrics: dict[str, float]
    paper_only: Literal[True] = True
    live_execution_enabled: Literal[False] = False
    semi_auto_confirmed: Literal[False] = False
    order_eligible: Literal[False] = False


def append_post_alert_outcomes_duckdb(
    manifest: PostAlertGraderManifest,
    db_path: Path,
    *,
    parquet_export_path: Path | None = None,
) -> dict[str, int]:
    """Append graded outcomes idempotently to a single append-only DuckDB (+ Parquet) ledger.

    Re-checks temporal wall isolation fail-closed on every row before writing, never overwrites
    or deletes prior ``alert_id`` rows, and atomically refreshes an optional Parquet snapshot.
    """
    for rec in manifest.records:
        dt = datetime.fromisoformat(rec.alert_ts_utc)
        ts_ns = int(dt.astimezone(UTC).timestamp() * _NS_PER_SEC)
        assert_temporal_wall_allowed(ts_ns, mode=manifest.mode, label=f"append:{rec.alert_id}")

    db_path.parent.mkdir(parents=True, exist_ok=True)
    with duckdb.connect(str(db_path), config={"threads": 2, "memory_limit": "256MB"}) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS post_alert_outcomes (
                alert_id VARCHAR PRIMARY KEY,
                mode VARCHAR NOT NULL,
                symbol VARCHAR NOT NULL,
                track VARCHAR NOT NULL,
                side VARCHAR NOT NULL,
                alert_ts_utc VARCHAR NOT NULL,
                entry_price VARCHAR NOT NULL,
                rule612_stop_price VARCHAR NOT NULL,
                rule612_survived BOOLEAN NOT NULL,
                t_5s_bps VARCHAR,
                t_30s_bps VARCHAR,
                t_1m_bps VARCHAR,
                t_5m_bps VARCHAR,
                t_15m_bps VARCHAR,
                t_30m_bps VARCHAR,
                t_60m_bps VARCHAR,
                mfe_bps VARCHAR,
                mae_bps VARCHAR,
                net_bps VARCHAR,
                net_r_multiple VARCHAR,
                time_to_mfe_secs DOUBLE,
                classification VARCHAR NOT NULL,
                highest_lossless_tier_reached VARCHAR NOT NULL,
                mtf_agreement VARCHAR NOT NULL,
                delays_ignition BOOLEAN NOT NULL,
                order_eligible BOOLEAN NOT NULL
            )
            """
        )
        before_row = conn.execute("SELECT COUNT(*) FROM post_alert_outcomes").fetchone()
        before_count = int(before_row[0]) if before_row else 0

        for r in manifest.records:
            conn.execute(
                """
                INSERT INTO post_alert_outcomes VALUES (
                    ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?
                )
                ON CONFLICT (alert_id) DO NOTHING
                """,
                [
                    r.alert_id,
                    manifest.mode,
                    r.symbol,
                    r.track,
                    r.side,
                    r.alert_ts_utc,
                    r.entry_price,
                    r.rule612_stop_price,
                    r.rule612_survived,
                    r.horizon_returns_bps.get("T+5s"),
                    r.horizon_returns_bps.get("T+30s"),
                    r.horizon_returns_bps.get("T+1m"),
                    r.horizon_returns_bps.get("T+5m"),
                    r.horizon_returns_bps.get("T+15m"),
                    r.horizon_returns_bps.get("T+30m"),
                    r.horizon_returns_bps.get("T+60m"),
                    r.mfe_bps,
                    r.mae_bps,
                    r.net_bps,
                    r.net_r_multiple,
                    r.time_to_mfe_secs,
                    r.classification,
                    r.highest_lossless_tier_reached,
                    r.mtf_agreement,
                    r.delays_ignition,
                    r.order_eligible,
                ],
            )

        after_row = conn.execute("SELECT COUNT(*) FROM post_alert_outcomes").fetchone()
        total_rows = int(after_row[0]) if after_row else 0
        inserted = total_rows - before_count
        skipped = len(manifest.records) - inserted

        if parquet_export_path is not None:
            parquet_export_path.parent.mkdir(parents=True, exist_ok=True)
            tmp_pq = parquet_export_path.with_suffix(".parquet.tmp")
            export_rows = conn.execute(
                "SELECT * FROM post_alert_outcomes ORDER BY alert_ts_utc, alert_id"
            ).fetchall()
            export_schema: dict[str, Any] = {
                "alert_id": pl.String,
                "mode": pl.String,
                "symbol": pl.String,
                "track": pl.String,
                "side": pl.String,
                "alert_ts_utc": pl.String,
                "entry_price": pl.String,
                "rule612_stop_price": pl.String,
                "rule612_survived": pl.Boolean,
                "t_5s_bps": pl.String,
                "t_30s_bps": pl.String,
                "t_1m_bps": pl.String,
                "t_5m_bps": pl.String,
                "t_15m_bps": pl.String,
                "t_30m_bps": pl.String,
                "t_60m_bps": pl.String,
                "mfe_bps": pl.String,
                "mae_bps": pl.String,
                "net_bps": pl.String,
                "net_r_multiple": pl.String,
                "time_to_mfe_secs": pl.Float64,
                "classification": pl.String,
                "highest_lossless_tier_reached": pl.String,
                "mtf_agreement": pl.String,
                "delays_ignition": pl.Boolean,
                "order_eligible": pl.Boolean,
            }
            export_df = (
                pl.DataFrame(export_rows, orient="row", schema=export_schema)
                if export_rows
                else pl.DataFrame(schema=export_schema)
            )
            export_df.write_parquet(tmp_pq)
            tmp_pq.replace(parquet_export_path)

    return {"inserted": inserted, "skipped_existing": skipped, "total_rows": total_rows}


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


def compute_monotonic_optuna_objective_bps(
    mean_net_bps: float,
    chase_trap_rate: float,
    *,
    floor_penalty_bps: float = CHASE_TRAP_FLOOR_PENALTY_BPS,
) -> float:
    """Compute chase-trap-penalized objective strictly monotonic across negative/zero/positive edge.

    Uses ``mean_net_bps - 0.5 * max(|mean_net_bps|, floor_penalty_bps) * chase_trap_rate``:
      - Strictly increasing in ``mean_net_bps`` on all of ``(-inf, +inf)`` for every ``trap_rate``
        in ``[0, 1]``.
      - Strictly decreasing in ``chase_trap_rate`` on ``[0, 1]`` for every ``mean_net_bps``
        (negative, zero, or positive), eliminating sign inversion when ``mean_net_bps <= 0``.
      - Reduces to exact ``mean_net_bps`` when ``chase_trap_rate == 0``.
    """
    mean_val = _coerce_non_bool_finite_float(mean_net_bps)
    if mean_val is None:
        raise ValueError(f"mean_net_bps must be a finite non-bool number, got {mean_net_bps!r}")
    trap_val = _coerce_non_bool_finite_float(chase_trap_rate)
    if trap_val is None or not (0.0 <= trap_val <= 1.0):
        raise ValueError(
            f"chase_trap_rate must be finite non-bool in [0.0, 1.0], got {chase_trap_rate!r}"
        )
    floor_val = _coerce_non_bool_finite_float(floor_penalty_bps)
    if floor_val is None or floor_val <= 0.0:
        raise ValueError(
            f"floor_penalty_bps must be positive finite non-bool, got {floor_penalty_bps!r}"
        )
    penalty_scale = max(abs(mean_val), floor_val)
    return round(mean_val - 0.5 * penalty_scale * trap_val, 4)


def _validate_cpcv_pbo(raw_pbo: Any) -> float | None:
    """Validate out-of-sample CPCV PBO strictly in [0.0, 1.0], rejecting bool/NaN/Inf/None."""
    val = _coerce_non_bool_finite_float(raw_pbo)
    if val is None or not (0.0 <= val <= 1.0):
        return None
    return val


def _parse_optional_decimal_bps(raw: str | None) -> float | None:
    if raw is None or not raw.strip():
        return None
    try:
        dec_val = Decimal(raw)
    except InvalidOperation:
        return None
    return _coerce_non_bool_finite_float(dec_val)


def build_compounding_tuner_payload(
    manifest: PostAlertGraderManifest,
    *,
    cpcv_pbo_by_track: Mapping[str, float | None] | None = None,
    min_coverage_ratio: float = MIN_COVERAGE_RATIO_PER_TRACK,
    max_cpcv_pbo: float = MAX_CPCV_PBO_EXCLUSIVE,
) -> CompoundingTunerPayload:
    """Build fail-closed Optuna / skfolio CPCV / MLflow compounding tuner payload per track.

    Parameter promotion strictly fails closed unless ALL gates pass simultaneously:
      1. ``manifest.mode == "FIT_PREWALL"``
      2. ``mature_n >= MIN_MATURE_ALERTS_PER_TRACK`` (30)
      3. ``nyse_sessions_observed >= MIN_NYSE_SESSIONS_PER_TRACK`` (20)
      4. ``coverage_ratio = mature_n / total_alerts >= min_coverage_ratio`` (default 0.60)
      5. Strictly positive expectancy: ``mean_net_bps > 0.0`` AND ``optuna_objective_bps > 0.0``
      6. Verified OOS CPCV PBO supplied and strictly valid: ``0.0 <= cpcv_pbo < max_cpcv_pbo``
         (default ``< 0.50``; missing/None/bool/NaN/Inf/out-of-range fails closed).
    """
    min_cov = _coerce_non_bool_finite_float(min_coverage_ratio)
    if min_cov is None or not (MIN_COVERAGE_RATIO_PER_TRACK <= min_cov <= 1.0):
        raise ValueError(
            f"min_coverage_ratio must be finite non-bool in "
            f"[{MIN_COVERAGE_RATIO_PER_TRACK}, 1.0], got {min_coverage_ratio!r}"
        )
    max_pbo = _coerce_non_bool_finite_float(max_cpcv_pbo)
    if max_pbo is None or not (0.0 < max_pbo <= MAX_CPCV_PBO_EXCLUSIVE):
        raise ValueError(
            f"max_cpcv_pbo must be finite non-bool in "
            f"(0.0, {MAX_CPCV_PBO_EXCLUSIVE}], got {max_cpcv_pbo!r}"
        )

    slices: dict[str, TrackCompoundingTunerSlice] = {}
    mlflow_metrics: dict[str, float] = {}

    for prefix, track_name in (
        ("t1", TRACK_1_TECHNICAL_SECTOR_MID_LARGE),
        ("t2", TRACK_2_SMALL_CAP_EARLY_EXTREME),
    ):
        summary = manifest.by_track.get(track_name)
        if summary is None:
            raise ValueError(f"manifest.by_track missing required track: {track_name}")

        track_recs = [r for r in manifest.records if r.track == track_name]
        mature_recs = [r for r in track_recs if r.classification != "PENDING_OUTCOME"]
        ret_series = [
            float(Decimal(r.net_bps) / _BPS_SCALE) for r in mature_recs if r.net_bps is not None
        ]
        total_alerts = summary.total_alerts
        mature_n = summary.usable_denominator
        summary_sessions_n = summary.nyse_sessions_observed
        actual_sessions_n = _count_nyse_sessions(manifest.records, track_name)
        actual_counts = {
            "TRUE_EARLY_META_TREND": sum(
                1 for r in track_recs if r.classification == "TRUE_EARLY_META_TREND"
            ),
            "POST_INCENTIVE_CHASE_TRAP": sum(
                1 for r in track_recs if r.classification == "POST_INCENTIVE_CHASE_TRAP"
            ),
            "FALSE_ALARM_NOISE": sum(
                1 for r in track_recs if r.classification == "FALSE_ALARM_NOISE"
            ),
            "PENDING_OUTCOME": sum(1 for r in track_recs if r.classification == "PENDING_OUTCOME"),
        }
        actual_mean_dec_str = _mean_dec_str(
            [Decimal(r.net_bps) for r in mature_recs if r.net_bps is not None]
        )
        actual_mean_net = _parse_optional_decimal_bps(actual_mean_dec_str)
        summary_mean_net = _parse_optional_decimal_bps(summary.mean_net_bps)
        mean_net_matches = (
            (actual_mean_net is None and summary_mean_net is None)
            if len(mature_recs) == 0
            else (
                actual_mean_net is not None
                and summary_mean_net is not None
                and abs(actual_mean_net - summary_mean_net) <= 1e-4
            )
        )
        sessions_match = summary_sessions_n == actual_sessions_n
        counts_consistent = (
            total_alerts >= 0
            and mature_n >= 0
            and mature_n <= total_alerts
            and summary_sessions_n >= 0
            and total_alerts == len(track_recs)
            and mature_n == len(mature_recs)
            and len(ret_series) == mature_n
            and sessions_match
            and mean_net_matches
            and all(summary.classification_counts.get(k, 0) == v for k, v in actual_counts.items())
        )
        sessions_n = actual_sessions_n
        coverage_ratio = (
            (mature_n / float(total_alerts)) if (counts_consistent and total_alerts > 0) else 0.0
        )

        raw_pbo = cpcv_pbo_by_track.get(track_name) if cpcv_pbo_by_track is not None else None
        valid_pbo = _validate_cpcv_pbo(raw_pbo)

        early_rate: float | None = None
        trap_rate: float | None = None
        noise_rate: float | None = None
        mean_net: float | None = actual_mean_net
        obj_bps: float | None = None

        if counts_consistent and mature_n > 0:
            early_cnt = actual_counts["TRUE_EARLY_META_TREND"]
            trap_cnt = actual_counts["POST_INCENTIVE_CHASE_TRAP"]
            noise_cnt = actual_counts["FALSE_ALARM_NOISE"]
            pending_cnt = actual_counts["PENDING_OUTCOME"]
            if (
                early_cnt < 0
                or trap_cnt < 0
                or noise_cnt < 0
                or pending_cnt < 0
                or (early_cnt + trap_cnt + noise_cnt) != mature_n
                or (pending_cnt + mature_n) != total_alerts
            ):
                counts_consistent = False
            else:
                early_rate = early_cnt / float(mature_n)
                trap_rate = trap_cnt / float(mature_n)
                noise_rate = noise_cnt / float(mature_n)
                if actual_mean_net is not None:
                    obj_bps = compute_monotonic_optuna_objective_bps(actual_mean_net, trap_rate)

        refusal_reasons: list[str] = []
        if not counts_consistent:
            refusal_reasons.append("INVALID_SAMPLE_COUNTS")
        if not sessions_match or not mean_net_matches:
            refusal_reasons.append("SUMMARY_METRICS_MISMATCH")
        if not ret_series:
            refusal_reasons.append("EMPTY_RETURN_SERIES")
        if manifest.mode != "FIT_PREWALL":
            refusal_reasons.append("NON_FIT_MODE")
        if mature_n < MIN_MATURE_ALERTS_PER_TRACK or len(ret_series) < MIN_MATURE_ALERTS_PER_TRACK:
            refusal_reasons.append("INSUFFICIENT_MATURE_ALERTS")
        if sessions_n < MIN_NYSE_SESSIONS_PER_TRACK:
            refusal_reasons.append("INSUFFICIENT_NYSE_SESSIONS")
        if coverage_ratio < min_cov:
            refusal_reasons.append("LOW_MATURE_COVERAGE")
        if mean_net is None or mean_net <= 0.0:
            refusal_reasons.append("NON_POSITIVE_MEAN_NET_BPS")
        if obj_bps is None or obj_bps <= 0.0:
            refusal_reasons.append("NON_POSITIVE_OPTUNA_OBJECTIVE_BPS")
        if valid_pbo is None:
            refusal_reasons.append("MISSING_OR_INVALID_CPCV_PBO")
        elif valid_pbo >= max_pbo:
            refusal_reasons.append("CPCV_PBO_ABOVE_THRESHOLD")

        promo_ok = len(refusal_reasons) == 0

        slices[track_name] = TrackCompoundingTunerSlice(
            track=track_name,
            total_alerts=total_alerts,
            mature_n=mature_n,
            coverage_ratio=round(coverage_ratio, 6),
            nyse_sessions_observed=sessions_n,
            cpcv_pbo=round(valid_pbo, 6) if valid_pbo is not None else None,
            promotion_authorized=promo_ok,
            promotion_refusal_reasons=tuple(refusal_reasons),
            mean_net_bps=round(mean_net, 4) if mean_net is not None else None,
            optuna_objective_bps=obj_bps,
            early_trend_rate=round(early_rate, 6) if early_rate is not None else None,
            chase_trap_rate=round(trap_rate, 6) if trap_rate is not None else None,
            false_alarm_rate=round(noise_rate, 6) if noise_rate is not None else None,
            skfolio_return_series=ret_series,
        )

        mlflow_metrics[f"{prefix}_total_alerts"] = float(total_alerts)
        mlflow_metrics[f"{prefix}_mature_n"] = float(mature_n)
        mlflow_metrics[f"{prefix}_coverage_ratio"] = round(coverage_ratio, 6)
        mlflow_metrics[f"{prefix}_nyse_sessions"] = float(sessions_n)
        mlflow_metrics[f"{prefix}_promotion_authorized"] = 1.0 if promo_ok else 0.0
        if valid_pbo is not None:
            mlflow_metrics[f"{prefix}_cpcv_pbo"] = round(valid_pbo, 6)
        if mean_net is not None:
            mlflow_metrics[f"{prefix}_mean_net_bps"] = round(mean_net, 4)
        if obj_bps is not None:
            mlflow_metrics[f"{prefix}_optuna_objective_bps"] = obj_bps
        if early_rate is not None:
            mlflow_metrics[f"{prefix}_early_trend_rate"] = round(early_rate, 6)
        if trap_rate is not None:
            mlflow_metrics[f"{prefix}_chase_trap_rate"] = round(trap_rate, 6)

    return CompoundingTunerPayload(
        mode=manifest.mode,
        any_track_promotion_authorized=any(s.promotion_authorized for s in slices.values()),
        by_track=slices,
        mlflow_metrics=mlflow_metrics,
    )
