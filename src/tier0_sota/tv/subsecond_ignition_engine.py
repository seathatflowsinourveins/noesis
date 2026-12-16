"""Current-Seconds Early Meta-Trend & One-Sided Order-Submission Ignition Engine (Wave 35).

Pure-upstream engine operating primarily on current seconds (``1s``/``5s``/``15s``/``60s``)
SIP Trades/Quotes via ``subsecond_microstructure.py`` with zero self-invented indicator
shims and strict reuse of pinned upstreams + ``tier0_sota.risk`` / ``tier0_sota.engine``:

1. **Turning-Point / Early-Ignition Scoring vs Explicit ``POST_INCENTIVE_CHASE_REJECT``:**
   - Primary trigger runs strictly at current seconds (``1s``/``5s``/``15s`` with ``60s``
     turning-point freshness context) combining Lee-Ready one-sided trade imbalance,
     Cont-Kukanov-Stoikov OFI, consecutive directional tick-sweep streaks + streak
     dominance (``dominant >= 2 * opposing``), VPIN informed flow, and sudden
     volume-velocity burst (``rvol_5s``, ``dollar_vol_5s``).
   - Explicitly rejects late/extended/climax chases with ``POST_INCENTIVE_CHASE_REJECT``
     and machine-readable reason codes (H128 daily extension ceiling, directional VWAP
     sigma & percentage distance ceilings, already-extended prior 55s move, climax wick
     rejection, OFI/price distribution divergence, or H128 climax band) — strong OFI
     NEVER bypasses anti-chase extension caps.
   - MTF alignment is STRICTLY optional post-decision confirmation telemetry
     (``delays_ignition: Literal[False] = False``) — NEVER delays turning-point ignition,
     NEVER alters ``early_ignition_score`` or ``ignition_state``, and NEVER rescues a
     ``POST_INCENTIVE_CHASE_REJECT``.
2. **Live Cross-Universe Ranking Separated into Track 1 vs Track 2:**
   - ``TRACK_1_TECHNICAL_SECTOR_MID_LARGE`` (``TIER_1_MEGA_FLAGSHIP_LIQUID`` /
     ``TIER_2_MID_INSTITUTIONAL_LIQUID``)
   - ``TRACK_2_SMALL_CAP_EARLY_EXTREME`` (``TIER_3_SMALL_CAP_OR_WIDE_SPREAD``)
   - Vectorized Polars cross-sectional percentile ranks with independent DuckDB SQL
     parity cross-check (``abs(diff) < 1e-9``), zero truncation, and symbol-tiered
     lossless strategy profiles delegating all Rule-612 stop/tick/collar/trailing math
     to immutable ``src/tier0_sota/risk.py`` and ``src/tier0_sota/engine.py``.
3. **Historical SIP/Parquet Replay + Wave 30 / Wave 32 Compounding Hook:**
   - Identical causal decision path across historical SIP Parquet replay and live
     snapshots (``Sim == Paper == Live``), unconditional rejection of sealed holdout
     ``2026-10-02..2026-10-15`` (Python + DuckDB SQL ``CHECK`` constraints), atomic
     Parquet mirrors, Wave 30 ``staged_tv_presets`` JSON compatibility, Wave 32
     ``alert_events_canonical`` / ``alert_entry_sip_quotes`` DuckDB parity, and
     ``mature_n >= 30`` guarded compounding tuning feedback.
4. **Immutable Safety Locks (Zero ``assert``-Only Invariants):**
   - ``paper_only=True``, ``live_execution_enabled=False``, ``order_eligible=False``,
     ``semi_auto_confirmed=False``, ``mac_broker_ports=0``, ``qty=1``, plus fail-closed
     SHA-256 verification of immutable ``src/tier0_sota/risk.py``.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import math
import os
import tempfile
from collections import defaultdict
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime, timedelta
from decimal import Decimal, InvalidOperation, localcontext
from pathlib import Path
from typing import Any, Final, Literal
from zoneinfo import ZoneInfo

import duckdb
import polars as pl
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from tier0_sota import engine as _eng
from tier0_sota import risk as _risk
from tier0_sota.live.alert_pregate import (
    PREWALL_MAX_UTC,
    PROSPECTIVE_PAPER_START_UTC,
    is_sealed_holdout_timestamp,
)
from tier0_sota.live.all_market_sector_ranker import (
    DIRECT_ETF_MAP,
    GICS_SECTOR_CODES,
    UNMAPPED_SECTOR_CODE,
)
from tier0_sota.live.compounding_feedback import _doc_is_as_of_eligible
from tier0_sota.live.ranking_contract import MTF_TIMEFRAME_SLOTS
from tier0_sota.tv.subsecond_microstructure import (
    DEFAULT_MAX_QUOTE_AGE_SEC,
    DEFAULT_MIN_VPIN_BUCKETS,
    DEFAULT_VPIN_WINDOW_BUCKETS,
    MicrostructureCausalError,
    SealedHoldoutViolationError,
    SubSecondMicrostructureState,
    clean_symbol,
    compute_subsecond_microstructure_snapshot,
    load_sip_parquet_pair,
    normalize_quotes_frame,
    normalize_trades_frame,
    ns_to_utc_datetime,
    utc_datetime_to_ns,
)

SCHEMA_VERSION: Final[Literal["tier0.w35-subsec-ignition-engine.v1"]] = (
    "tier0.w35-subsec-ignition-engine.v1"
)
W30_STAGED_PRESETS_SCHEMA: Final[str] = "tier0.w35-subsec-staged-presets.v1"
COMPOUNDING_FEEDBACK_SCHEMA: Final[Literal["tier0.w35-subsec-compounding-feedback.v1"]] = (
    "tier0.w35-subsec-compounding-feedback.v1"
)
EXPECTED_RISK_KERNEL_SHA256: Final[str] = (
    "ad8071dcd4196c4c529c02107114ebfdda6692bc9d7c220031f1b19ea3e4d847"
)

PAPER_ONLY: Final[Literal[True]] = True
LIVE_EXECUTION_ENABLED: Final[Literal[False]] = False
ORDER_ELIGIBLE: Final[Literal[False]] = False
SEMI_AUTO_CONFIRMED: Final[Literal[False]] = False
MAC_BROKER_PORTS: Final[Literal[0]] = 0
DEFAULT_SEMI_AUTO_QTY: Final[Literal[1]] = 1
MIN_STATISTICAL_MATURE_N: Final[int] = 30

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
TrackId = Literal[1, 2]
AlertSide = Literal["LONG", "SHORT"]
SipSessionName = Literal["RTH", "PRE_MARKET", "AFTER_HOURS", "OVERNIGHT"]
SymbolQualityTier = Literal[
    "TIER_1_MEGA_FLAGSHIP_LIQUID",
    "TIER_2_MID_INSTITUTIONAL_LIQUID",
    "TIER_3_SMALL_CAP_OR_WIDE_SPREAD",
]
LosslessProfileId = Literal[
    "TRACK1_TIER1_TECH_FLAGSHIP_LOSSLESS",
    "TRACK1_TIER2_MID_LIQUID_LOSSLESS",
    "TRACK2_TIER3_SMALLCAP_EXTREME_LOSSLESS",
]
IgnitionDecisionState = Literal[
    "EARLY_TURNING_POINT_IGNITION",
    "POST_INCENTIVE_CHASE_REJECT",
    "QUOTE_INTEGRITY_REJECT",
    "SHORT_ELIGIBILITY_REJECT",
    "NO_IGNITION_QUIET",
]
MtfAgreementStatus = Literal[
    "UNAVAILABLE",
    "CONFIRMED",
    "PARTIAL",
    "COUNTER_TREND_TURN",
]
DataOriginLabel = Literal[
    "PREWALL_SIP_PIT",
    "LIVE_SIP_PROSPECTIVE",
    "REPLAY_DIAGNOSTIC_ONLY",
]
CompoundingAction = Literal[
    "HOLD_INSUFFICIENT_SAMPLE",
    "KEEP_CALIBRATED_BASELINE",
    "TIGHTEN_ANTI_CHASE_CEILING",
    "RAISE_ONE_SIDED_FLOW_FLOOR",
    "RELAX_CONSERVATIVELY_IF_OOS_PASSES",
]

ALL_TRACKS: Final[tuple[TrackName, TrackName]] = (
    TRACK_1_TECHNICAL_SECTOR_MID_LARGE,
    TRACK_2_SMALL_CAP_EARLY_EXTREME,
)
TRACK_NAME_TO_ID: Final[dict[TrackName, TrackId]] = {
    TRACK_1_TECHNICAL_SECTOR_MID_LARGE: 1,
    TRACK_2_SMALL_CAP_EARLY_EXTREME: 2,
}
_BPS_DIV: Final[Decimal] = Decimal("10000")
_QUANT_4: Final[Decimal] = Decimal("0.0001")
_QUANT_6: Final[Decimal] = Decimal("0.000001")
_ZERO: Final[Decimal] = Decimal("0")
_NY_TZ: Final[ZoneInfo] = ZoneInfo("America/New_York")

_DUCKDB_SESSION_LOCKDOWN: Final[tuple[str, ...]] = (
    "SET enable_external_access = false",
    "SET autoload_known_extensions = false",
    "SET autoinstall_known_extensions = false",
    "SET lock_configuration = true",
)


def _holdout_check_sql(col: str) -> str:
    return (
        f"NOT ("
        f"CAST({col} AT TIME ZONE 'UTC' AS DATE) "
        f"BETWEEN DATE '2026-10-02' AND DATE '2026-10-15' "
        f"OR CAST({col} AT TIME ZONE 'America/New_York' AS DATE) "
        f"BETWEEN DATE '2026-10-02' AND DATE '2026-10-15'"
        f")"
    )


_COMPOUNDING_DUCKDB_DDL: Final[tuple[str, ...]] = (
    f"""
    CREATE TABLE IF NOT EXISTS alert_events_canonical (
        event_id VARCHAR(64) PRIMARY KEY,
        source VARCHAR NOT NULL,
        symbol VARCHAR NOT NULL,
        side VARCHAR NOT NULL CHECK (side IN ('LONG', 'SHORT', 'UNKNOWN_SIDE')),
        track TINYINT NOT NULL CHECK (track IN (1, 2)),
        fired_at_utc TIMESTAMPTZ NOT NULL CHECK ({_holdout_check_sql("fired_at_utc")}),
        intake_ts_utc TIMESTAMPTZ CHECK (
            intake_ts_utc IS NULL OR ({_holdout_check_sql("intake_ts_utc")})
        ),
        confirm_delay_sec DOUBLE,
        session VARCHAR NOT NULL CHECK (
            session IN ('RTH', 'PRE_MARKET', 'AFTER_HOURS', 'OVERNIGHT')
        ),
        preset_id VARCHAR,
        parent_alert_id VARCHAR,
        condition_type VARCHAR,
        data_origin VARCHAR NOT NULL,
        quarantine_reason VARCHAR,
        ingested_at TIMESTAMPTZ DEFAULT now()
    )
    """,
    f"""
    CREATE TABLE IF NOT EXISTS alert_entry_sip_quotes (
        event_id VARCHAR(64) PRIMARY KEY REFERENCES alert_events_canonical(event_id),
        feed VARCHAR NOT NULL,
        bid DECIMAL(18, 6),
        ask DECIMAL(18, 6),
        mid DECIMAL(18, 6),
        last DECIMAL(18, 6),
        spread_bps DECIMAL(12, 4),
        quote_age_sec DECIMAL(12, 4),
        quote_book_state VARCHAR NOT NULL,
        quote_ts_utc TIMESTAMPTZ CHECK (
            quote_ts_utc IS NULL OR ({_holdout_check_sql("quote_ts_utc")})
        ),
        natr_pct DECIMAL(10, 6),
        ssr_active BOOLEAN,
        shortable BOOLEAN,
        easy_to_borrow BOOLEAN,
        htb_borrow_bps DECIMAL(12, 4)
    )
    """,
    f"""
    CREATE TABLE IF NOT EXISTS subsecond_ignition_telemetry (
        event_id VARCHAR(64) PRIMARY KEY,
        symbol VARCHAR NOT NULL,
        track VARCHAR NOT NULL,
        symbol_quality_tier VARCHAR NOT NULL,
        ignition_state VARCHAR NOT NULL,
        side VARCHAR,
        as_of_utc TIMESTAMPTZ NOT NULL CHECK ({_holdout_check_sql("as_of_utc")}),
        session VARCHAR NOT NULL,
        early_ignition_score DOUBLE NOT NULL,
        rvol_5s DOUBLE,
        dollar_vol_5s DOUBLE NOT NULL,
        ofi_norm_5s DOUBLE NOT NULL,
        trade_vol_imbalance_5s DOUBLE NOT NULL,
        one_sided_vol_ratio_5s DOUBLE NOT NULL,
        sweep_streak_5s INTEGER NOT NULL,
        dominant_sweep_streak_5s INTEGER NOT NULL,
        opposing_sweep_streak_5s INTEGER NOT NULL,
        vpin DOUBLE,
        signed_vpin_flow DOUBLE,
        vwap_dist_bps DOUBLE NOT NULL,
        vwap_dist_sigma DOUBLE,
        chase_reject_reasons VARCHAR NOT NULL,
        mtf_agreement_status VARCHAR NOT NULL,
        lossless_profile_id VARCHAR,
        data_origin VARCHAR NOT NULL,
        paper_only BOOLEAN NOT NULL CHECK (paper_only = TRUE),
        live_execution_enabled BOOLEAN NOT NULL CHECK (live_execution_enabled = FALSE),
        order_eligible BOOLEAN NOT NULL CHECK (order_eligible = FALSE),
        semi_auto_confirmed BOOLEAN NOT NULL CHECK (semi_auto_confirmed = FALSE)
    )
    """,
)


class RiskKernelImmutabilityError(RuntimeError):
    """Raised fail-closed when immutable ``src/tier0_sota/risk.py`` SHA-256 diverges."""


class IgnitionSafetyError(ValueError):
    """Raised fail-closed on malformed thresholds, non-paper posture, or closed sessions."""


def verify_risk_kernel_sha256(risk_path: Path | None = None) -> str:
    """Verify immutable ``src/tier0_sota/risk.py`` SHA-256 digest fail-closed."""
    target = risk_path if risk_path is not None else Path(_risk.__file__).resolve()
    if not target.is_file():
        raise RiskKernelImmutabilityError(f"Risk kernel file not found at {target}")
    digest = hashlib.sha256(target.read_bytes()).hexdigest()
    if not hmac.compare_digest(digest, EXPECTED_RISK_KERNEL_SHA256):
        raise RiskKernelImmutabilityError(
            f"Risk kernel SHA-256 mismatch: expected {EXPECTED_RISK_KERNEL_SHA256}, got {digest}"
        )
    return digest


def _canonical_json_bytes(payload: Mapping[str, Any]) -> bytes:
    return json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
        default=str,
    ).encode("utf-8")


def compute_manifest_sha256(payload: Mapping[str, Any]) -> str:
    """Compute canonical SHA-256 hex digest excluding ``manifest_sha256``."""
    stripped = {k: v for k, v in payload.items() if k != "manifest_sha256"}
    return hashlib.sha256(_canonical_json_bytes(stripped)).hexdigest()


def verify_manifest_sha256(payload: Mapping[str, Any]) -> bool:
    """Verify canonical SHA-256 seal on a manifest payload."""
    recorded = payload.get("manifest_sha256")
    if not isinstance(recorded, str) or len(recorded) != 64:
        return False
    expected = compute_manifest_sha256(payload)
    return hmac.compare_digest(recorded, expected)


def compute_subsecond_event_id(
    *,
    source: str,
    symbol: str,
    side: str,
    fired_at_utc: datetime,
    ignition_state: str,
) -> str:
    """Derive deterministic 64-char SHA-256 hex event_id (parity with Wave 32)."""
    utc_dt = fired_at_utc.astimezone(UTC)
    if is_sealed_holdout_timestamp(utc_dt):
        raise SealedHoldoutViolationError(
            f"fired_at_utc inside sealed holdout: {utc_dt.isoformat()}"
        )
    body = {
        "source": source.strip(),
        "symbol": clean_symbol(symbol),
        "side": side,
        "fired_at_utc": utc_dt.isoformat(),
        "ignition_state": ignition_state,
    }
    return hashlib.sha256(_canonical_json_bytes(body)).hexdigest()


def _to_decimal(value: float | Decimal | str, *, field_name: str) -> Decimal:
    if isinstance(value, bool):
        raise IgnitionSafetyError(f"{field_name} cannot be bool")
    try:
        dec = value if isinstance(value, Decimal) else Decimal(str(value))
    except (InvalidOperation, ValueError) as exc:
        raise IgnitionSafetyError(f"{field_name} invalid Decimal: {value!r}") from exc
    if not dec.is_finite():
        raise IgnitionSafetyError(f"{field_name} must be finite Decimal, got {value!r}")
    return dec


def _q4(value: Decimal) -> Decimal:
    with localcontext() as ctx:
        ctx.prec = max(ctx.prec, 50)
        return value.quantize(_QUANT_4)


def _q6(value: Decimal) -> Decimal:
    with localcontext() as ctx:
        ctx.prec = max(ctx.prec, 50)
        return value.quantize(_QUANT_6)


def _infer_data_origin(
    timestamps_utc: Sequence[datetime], *, is_live_stream: bool
) -> DataOriginLabel:
    if not timestamps_utc:
        return "REPLAY_DIAGNOSTIC_ONLY"
    for ts in timestamps_utc:
        if is_sealed_holdout_timestamp(ts):
            raise SealedHoldoutViolationError(
                f"sealed holdout timestamp rejected: {ts.isoformat()}"
            )
    all_prewall = all(ts.astimezone(UTC) <= PREWALL_MAX_UTC for ts in timestamps_utc)
    if all_prewall:
        return "PREWALL_SIP_PIT"
    all_prospective = all(
        ts.astimezone(UTC) >= PROSPECTIVE_PAPER_START_UTC for ts in timestamps_utc
    )
    if is_live_stream and all_prospective:
        return "LIVE_SIP_PROSPECTIVE"
    return "REPLAY_DIAGNOSTIC_ONLY"


def _is_opening_or_premarket_window(as_of_utc: datetime, session: str) -> bool:
    """Return True during PRE_MARKET or first 2 minutes of RTH (09:30-09:32 ET)."""
    if session == "PRE_MARKET":
        return True
    if session != "RTH":
        return False
    dt_et = as_of_utc.astimezone(_NY_TZ)
    return dt_et.hour == 9 and 30 <= dt_et.minute < 32


# ---------------------------------------------------------------------------
# Symbol Metadata, Track Config & Pydantic Data Contracts
# ---------------------------------------------------------------------------


class SymbolMetadata(BaseModel):
    """Point-in-time symbol context for Track 1 / Track 2 routing & anti-chase guards."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    symbol: str = Field(min_length=1)
    as_of_utc: datetime | None = None
    sector_code: str = UNMAPPED_SECTOR_CODE
    is_etf: bool = False
    liquidity_tier: str | None = None
    explicit_track: TrackName | None = None
    daily_dollar_vol: float | None = Field(default=None, ge=0.0)
    daily_change_pct: float | None = None
    intraday_from_open_pct: float | None = None
    natr_pct: float | None = Field(default=None, gt=0.0, le=1.0)
    h128_advisory_band: str | None = None
    # Strictly optional non-delaying telemetry; NEVER gates or delays current-seconds ignition.
    mtf_votes: dict[str, int] | None = None
    shortable: bool | None = None
    easy_to_borrow: bool | None = None
    ssr_active: bool | None = None
    htb_borrow_bps: float | None = Field(default=None, ge=0.0)
    adverse_selection_watch: bool = False

    @field_validator("symbol", mode="before")
    @classmethod
    def _norm_sym(cls, value: Any) -> str:
        return clean_symbol(value)

    @field_validator("as_of_utc")
    @classmethod
    def _validate_meta_as_of(cls, value: datetime | None) -> datetime | None:
        if value is None:
            return None
        utc_datetime_to_ns(value, field_name="SymbolMetadata.as_of_utc")
        return value.astimezone(UTC)

    @field_validator("sector_code", mode="before")
    @classmethod
    def _norm_sector(cls, value: Any) -> str:
        if value is None or not str(value).strip():
            return UNMAPPED_SECTOR_CODE
        code = str(value).strip().upper()
        if code in GICS_SECTOR_CODES or code == UNMAPPED_SECTOR_CODE:
            return code
        return UNMAPPED_SECTOR_CODE

    @field_validator("daily_change_pct", "intraday_from_open_pct")
    @classmethod
    def _finite_opt(cls, value: float | None) -> float | None:
        if value is None:
            return None
        if not math.isfinite(value):
            raise ValueError(f"must be finite, got {value!r}")
        return float(value)

    @field_validator("mtf_votes")
    @classmethod
    def _validate_mtf_votes(cls, value: dict[str, int] | None) -> dict[str, int] | None:
        if value is None:
            return None
        cleaned: dict[str, int] = {}
        for slot, vote in value.items():
            if slot not in MTF_TIMEFRAME_SLOTS:
                raise ValueError(
                    f"unknown MTF timeframe slot {slot!r}; expected {MTF_TIMEFRAME_SLOTS}"
                )
            if isinstance(vote, bool) or vote not in (-1, 0, 1):
                raise ValueError(f"MTF vote for {slot!r} must be in (-1, 0, 1), got {vote!r}")
            cleaned[slot] = int(vote)
        return cleaned


class TrackIgnitionThresholds(BaseModel):
    """Per-track current-seconds ignition and anti-chase thresholds.

    Provenance contract:
    - Repo/ADR-grounded anchors: ``max_spread_bps=18.0`` (Track 1, ``scanner.py`` TIER_2 ceiling),
      ``chase_max_abs_daily_chg_pct=12.0`` (ADR-0052 H128 symmetric ``abs(daily_chg) >= 12%``),
      and ``chase_max_vwap_sigma=1.5/2.0`` (Wave 34 blueprint).
    - All other default values are explicit uncalibrated structural baselines (zero hindsight
      fitting from live single-day episodes); tuning requires OOS prewall walk-forward + CPCV
      evidence with ``mature_n >= 30`` and sealed holdout ``2026-10-02..2026-10-15`` untouched.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    min_trades_5s: int = Field(ge=1)
    min_rvol_5s: float = Field(gt=0.0)
    min_dollar_vol_5s: float = Field(gt=0.0)
    max_spread_bps: float = Field(gt=0.0)
    # Disabled opt-in knobs (must supply explicit OOS-calibrated bounds when enabled).
    allow_open_premarket_spread_scaling: bool = False
    open_premarket_spread_mult: float = Field(default=1.0, ge=1.0, le=5.0)
    open_premarket_burst_min_trades_5s: int = Field(default=1, ge=1)
    open_premarket_burst_min_dollar_vol_5s: float | None = Field(default=None, gt=0.0)
    min_abs_trade_imb_5s: float = Field(gt=0.0, le=1.0)
    min_abs_ofi_norm_5s: float = Field(ge=0.0, le=1.0)
    min_sweep_streak_5s: int = Field(ge=1)
    # Neutral 1.0 = directional majority (dominant >= opposing); >1.0 is opt-in post-OOS.
    min_streak_dominance_ratio: float = Field(default=1.0, ge=1.0)
    enable_ofi_quote_lag_override: bool = False
    ofi_quote_lag_min_one_sided_ratio: float | None = Field(default=None, gt=0.5, le=1.0)
    ofi_quote_lag_min_streak: int | None = Field(default=None, ge=3)
    ofi_quote_lag_min_dir_ofi: float = Field(default=0.0, ge=-1.0, le=0.0)
    min_ignition_score: float = Field(ge=0.0, le=100.0)
    chase_max_abs_daily_chg_pct: float = Field(gt=0.0)
    chase_max_vwap_sigma: float = Field(gt=0.0)
    chase_min_vwap_dist_pct_for_sigma: float = Field(default=1.0, ge=0.0)
    # Optional absolute VWAP distance % cap (disabled by default pending OOS calibration).
    chase_max_vwap_dist_pct: float | None = Field(default=None, gt=0.0)
    chase_max_prior_55s_move_bps: float = Field(gt=0.0)
    climax_rvol_5s: float = Field(gt=0.0)
    climax_wick_frac: float = Field(gt=0.0, le=1.0)
    climax_divergence_min_ret_bps: float = Field(default=50.0, gt=0.0)
    # Textbook Easley-Lopez de Prado-O'Hara midpoint (0.50); gated only when opted in.
    min_vpin_when_ready: float = Field(default=0.50, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def _validate_opt_in_bounds(self) -> TrackIgnitionThresholds:
        if self.allow_open_premarket_spread_scaling and (
            self.open_premarket_burst_min_dollar_vol_5s is None
            or self.open_premarket_spread_mult <= 1.0
        ):
            raise ValueError(
                "allow_open_premarket_spread_scaling=True requires explicit "
                "open_premarket_spread_mult > 1.0 and open_premarket_burst_min_dollar_vol_5s"
            )
        if self.enable_ofi_quote_lag_override and (
            self.ofi_quote_lag_min_one_sided_ratio is None or self.ofi_quote_lag_min_streak is None
        ):
            raise ValueError(
                "enable_ofi_quote_lag_override=True requires explicit "
                "ofi_quote_lag_min_one_sided_ratio and ofi_quote_lag_min_streak"
            )
        return self


class SubSecondIgnitionConfig(BaseModel):
    """Configuration for Wave 35 current-seconds ignition engine (strictly paper-only)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    # Repo-anchored bounds: Track 1 max_spread_bps=18.0 (scanner.py TIER_2),
    # chase_max_abs_daily_chg_pct=12.0 (ADR-0052 H128 symmetric abs daily change),
    # chase_max_vwap_sigma=1.5/2.0 (Wave 34 blueprint). Remaining defaults are explicit
    # uncalibrated engineering baselines pending OOS prewall walk-forward (mature_n >= 30).
    track_1: TrackIgnitionThresholds = Field(
        default_factory=lambda: TrackIgnitionThresholds(
            min_trades_5s=4,
            min_rvol_5s=2.0,
            min_dollar_vol_5s=25_000.0,
            max_spread_bps=18.0,
            allow_open_premarket_spread_scaling=False,
            min_abs_trade_imb_5s=0.55,
            min_abs_ofi_norm_5s=0.35,
            min_sweep_streak_5s=3,
            min_streak_dominance_ratio=1.0,
            enable_ofi_quote_lag_override=False,
            min_ignition_score=65.0,
            chase_max_abs_daily_chg_pct=12.0,
            chase_max_vwap_sigma=1.5,
            chase_min_vwap_dist_pct_for_sigma=1.0,
            chase_max_vwap_dist_pct=None,
            chase_max_prior_55s_move_bps=120.0,
            climax_rvol_5s=3.0,
            climax_wick_frac=0.35,
            min_vpin_when_ready=0.50,
        )
    )
    track_2: TrackIgnitionThresholds = Field(
        default_factory=lambda: TrackIgnitionThresholds(
            min_trades_5s=4,
            min_rvol_5s=2.5,
            min_dollar_vol_5s=10_000.0,
            max_spread_bps=50.0,
            allow_open_premarket_spread_scaling=False,
            min_abs_trade_imb_5s=0.60,
            min_abs_ofi_norm_5s=0.40,
            min_sweep_streak_5s=3,
            min_streak_dominance_ratio=1.0,
            enable_ofi_quote_lag_override=False,
            min_ignition_score=65.0,
            chase_max_abs_daily_chg_pct=12.0,
            chase_max_vwap_sigma=2.0,
            chase_min_vwap_dist_pct_for_sigma=2.0,
            chase_max_vwap_dist_pct=None,
            chase_max_prior_55s_move_bps=250.0,
            climax_rvol_5s=3.5,
            climax_wick_frac=0.35,
            min_vpin_when_ready=0.50,
        )
    )
    # Disabled by default until OOS walk-forward (mature_n >= 30) validates VPIN threshold.
    require_vpin_alignment_when_ready: bool = False
    paper_only: Literal[True] = PAPER_ONLY
    live_execution_enabled: Literal[False] = LIVE_EXECUTION_ENABLED
    order_eligible: Literal[False] = ORDER_ELIGIBLE
    semi_auto_confirmed: Literal[False] = SEMI_AUTO_CONFIRMED
    mac_broker_ports: Literal[0] = MAC_BROKER_PORTS


class OptionalMtfAgreement(BaseModel):
    """Strictly optional post-decision MTF confirmation telemetry (NEVER delays ignition)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    mtf_available: bool
    mtf_aligned_count: int = Field(ge=0, le=5)
    mtf_total_slots: int = Field(ge=0, le=5)
    mtf_agreement_ratio: float | None = Field(default=None, ge=0.0, le=1.0)
    mtf_agreement_status: MtfAgreementStatus
    delays_ignition: Literal[False] = False


class LosslessStrategyProfile(BaseModel):
    """Symbol-tiered lossless strategy profile strictly delegated to ``risk.py`` & ``engine.py``."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    profile_id: LosslessProfileId
    track: TrackName
    track_id: TrackId
    symbol_quality_tier: SymbolQualityTier
    session: SipSessionName
    venue_profile: Literal["ALPACA_PAPER_1000", "IBKR_PAPER_4002"]
    order_mode: Literal["STOP_MARKET", "STOP_LIMIT"]
    trailing_schedule_key: str = Field(min_length=1)
    r_lock_preset_name: Literal["default_tight", "breathing_compound"]
    initial_stop_cap_pct: Decimal
    entry_ref_price: Decimal
    stop_price: Decimal
    stop_limit_collar_bps: Decimal
    collared_stop_limit_price: Decimal | None = None
    breakeven_trigger_pct: Decimal
    min_trail_pct: Decimal
    natr_trail_mult: Decimal
    max_qty_cap: Literal[1] = DEFAULT_SEMI_AUTO_QTY
    single_tranche_only: Literal[True] = True
    paper_only: Literal[True] = PAPER_ONLY
    live_execution_enabled: Literal[False] = LIVE_EXECUTION_ENABLED
    order_eligible: Literal[False] = ORDER_ELIGIBLE
    semi_auto_confirmed: Literal[False] = SEMI_AUTO_CONFIRMED
    mac_broker_ports: Literal[0] = MAC_BROKER_PORTS

    @model_validator(mode="after")
    def _verify_risk_cap(self) -> LosslessStrategyProfile:
        if (
            self.initial_stop_cap_pct <= _ZERO
            or self.initial_stop_cap_pct > _risk.MAX_STOP_LOSS_PCT
        ):
            raise ValueError(
                f"initial_stop_cap_pct={self.initial_stop_cap_pct} violates risk.py cap "
                f"{_risk.MAX_STOP_LOSS_PCT}"
            )
        if self.order_mode == "STOP_LIMIT" and (
            self.stop_limit_collar_bps <= _ZERO or self.collared_stop_limit_price is None
        ):
            raise ValueError("STOP_LIMIT profile requires positive collar and collared limit price")
        return self


class SubSecondIgnitionSignal(BaseModel):
    """Evaluated current-seconds ignition decision for one symbol at ``as_of_utc``."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    event_id: str = Field(min_length=64, max_length=64)
    symbol: str = Field(min_length=1)
    as_of_utc: datetime
    session: str = Field(min_length=1)
    track: TrackName
    track_id: TrackId
    symbol_quality_tier: SymbolQualityTier
    liquidity_tier: str
    sector_code: str
    ignition_state: IgnitionDecisionState
    is_early_ignition: bool
    side: AlertSide | None = None
    early_ignition_score: float = Field(ge=0.0, le=100.0)
    pillar_scores: dict[str, float]
    chase_reject_reasons: tuple[str, ...] = ()
    gate_reject_reasons: tuple[str, ...] = ()
    mtf_agreement: OptionalMtfAgreement
    lossless_profile: LosslessStrategyProfile | None = None

    # Key current-seconds microstructure telemetry
    last_price: float = Field(gt=0.0)
    spread_bps: float | None = None
    quote_book_state: str
    rvol_5s: float | None = None
    rvol_5s_source: str
    dollar_vol_5s: float = Field(ge=0.0)
    vol_accel_5s_vs_60s: float | None = None
    ofi_norm_1s: float = Field(ge=-1.0, le=1.0)
    ofi_norm_5s: float = Field(ge=-1.0, le=1.0)
    ofi_norm_15s: float = Field(ge=-1.0, le=1.0)
    ofi_norm_60s: float = Field(ge=-1.0, le=1.0)
    trade_vol_imbalance_1s: float = Field(ge=-1.0, le=1.0)
    trade_vol_imbalance_5s: float = Field(ge=-1.0, le=1.0)
    trade_vol_imbalance_15s: float = Field(ge=-1.0, le=1.0)
    trade_vol_imbalance_60s: float = Field(ge=-1.0, le=1.0)
    one_sided_vol_ratio_5s: float = Field(ge=0.0, le=1.0)
    sweep_streak_5s: int
    dominant_sweep_streak_5s: int = Field(ge=0)
    opposing_sweep_streak_5s: int = Field(ge=0)
    streak_dominance_ratio_5s: float | None = Field(default=None, ge=0.0)
    ofi_quote_lag_override_used: bool = False
    aggressive_sweep_vol_ratio_5s: float = Field(ge=0.0, le=1.0)
    iso_sweep_vol_ratio_5s: float = Field(ge=0.0, le=1.0)
    trf_darkpool_vol_ratio_5s: float = Field(ge=0.0, le=1.0)
    vpin_ready: bool
    vpin: float | None = Field(default=None, ge=0.0, le=1.0)
    signed_vpin_flow: float | None = Field(default=None, ge=-1.0, le=1.0)
    vwap_dist_bps: float
    vwap_dist_sigma: float | None = None
    return_1s_bps: float | None = None
    return_5s_bps: float | None = None
    return_15s_bps: float | None = None
    return_60s_bps: float | None = None
    daily_change_pct: float | None = None
    intraday_from_open_pct: float | None = None
    session_dollar_vol: float = Field(ge=0.0)
    natr_pct: float | None = Field(default=None, gt=0.0, le=1.0)

    # Cross-sectional ranks populated by rank_subsecond_universe
    track_rank: int | None = Field(default=None, ge=1)
    universe_rank: int | None = Field(default=None, ge=1)
    xs_pct_rank_5s_return: float | None = Field(default=None, ge=0.0, le=1.0)
    xs_pct_rank_rvol_5s: float | None = Field(default=None, ge=0.0, le=1.0)
    xs_pct_rank_abs_ofi_5s: float | None = Field(default=None, ge=0.0, le=1.0)
    xs_pct_rank_ignition_score: float | None = Field(default=None, ge=0.0, le=1.0)

    # Hard immutable safety locks
    paper_only: Literal[True] = PAPER_ONLY
    live_execution_enabled: Literal[False] = LIVE_EXECUTION_ENABLED
    order_eligible: Literal[False] = ORDER_ELIGIBLE
    semi_auto_confirmed: Literal[False] = SEMI_AUTO_CONFIRMED
    mac_broker_ports: Literal[0] = MAC_BROKER_PORTS


class SubSecondUniverseSnapshot(BaseModel):
    """Cross-universe current-seconds ranking separated cleanly into Track 1 vs Track 2."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal["tier0.w35-subsec-ignition-engine.v1"] = SCHEMA_VERSION
    as_of_utc: datetime
    universe_count: int = Field(ge=0)
    track_1_count: int = Field(ge=0)
    track_2_count: int = Field(ge=0)
    early_ignition_count: int = Field(ge=0)
    chase_rejected_count: int = Field(ge=0)
    quote_rejected_count: int = Field(ge=0)
    short_rejected_count: int = Field(ge=0)
    track_1_rankings: tuple[SubSecondIgnitionSignal, ...]
    track_2_rankings: tuple[SubSecondIgnitionSignal, ...]
    early_ignition_events: tuple[SubSecondIgnitionSignal, ...]
    chase_rejected_events: tuple[SubSecondIgnitionSignal, ...]
    quote_rejected_events: tuple[SubSecondIgnitionSignal, ...]
    risk_kernel_sha256: str = Field(min_length=64, max_length=64)
    manifest_sha256: str = Field(min_length=64, max_length=64)
    paper_only: Literal[True] = PAPER_ONLY
    live_execution_enabled: Literal[False] = LIVE_EXECUTION_ENABLED
    order_eligible: Literal[False] = ORDER_ELIGIBLE
    semi_auto_confirmed: Literal[False] = SEMI_AUTO_CONFIRMED
    mac_broker_ports: Literal[0] = MAC_BROKER_PORTS


# ---------------------------------------------------------------------------
# Track Classification & Symbol-Tiered Lossless Strategy Profile Router
# ---------------------------------------------------------------------------


def classify_symbol_track_and_tier(
    state: SubSecondMicrostructureState,
    meta: SymbolMetadata | None = None,
) -> tuple[TrackName, TrackId, SymbolQualityTier, str]:
    """Deterministically separate symbols into Track 1 (Tech/Mid-Large) vs Track 2 (Small-Cap)."""
    sym = state.symbol
    px = state.last_price
    eff_dvol = (
        meta.daily_dollar_vol
        if (meta is not None and meta.daily_dollar_vol is not None)
        else state.session_dollar_vol
    )
    spread = state.spread_bps
    liq_label = (meta.liquidity_tier or "").strip().upper() if meta is not None else ""
    is_direct_etf = sym in DIRECT_ETF_MAP or (meta.is_etf if meta is not None else False)

    # Hard safety & liquidity floor matching scanner.py L3921-3930:
    # explicit_track can NEVER bypass adverse_selection_watch, px < $10, dvol < $15M, or >18bp.
    if (
        (meta is not None and meta.adverse_selection_watch)
        or px < 10.0
        or (eff_dvol < 15_000_000.0 and not is_direct_etf)
        or (spread is not None and spread > 18.0)
    ):
        return (
            TRACK_2_SMALL_CAP_EARLY_EXTREME,
            2,
            "TIER_3_SMALL_CAP_OR_WIDE_SPREAD",
            liq_label or "SMALL_CAP",
        )

    if meta is not None and meta.explicit_track == TRACK_2_SMALL_CAP_EARLY_EXTREME:
        return (
            TRACK_2_SMALL_CAP_EARLY_EXTREME,
            2,
            "TIER_3_SMALL_CAP_OR_WIDE_SPREAD",
            liq_label or "SMALL_CAP",
        )

    if liq_label == "SMALL_CAP" and (
        meta is None or meta.explicit_track != TRACK_1_TECHNICAL_SECTOR_MID_LARGE
    ):
        return (
            TRACK_2_SMALL_CAP_EARLY_EXTREME,
            2,
            "TIER_3_SMALL_CAP_OR_WIDE_SPREAD",
            "SMALL_CAP",
        )

    if (
        (is_direct_etf or liq_label in {"FLAGSHIP_LIQUID", "LARGE_CAP_LIQUID", "SECTOR_ETF"})
        and px >= 20.0
        and (eff_dvol >= 100_000_000.0 or is_direct_etf)
        and (spread is None or spread <= 8.0)
    ):
        return (
            TRACK_1_TECHNICAL_SECTOR_MID_LARGE,
            1,
            "TIER_1_MEGA_FLAGSHIP_LIQUID",
            liq_label or ("SECTOR_ETF" if is_direct_etf else "FLAGSHIP_LIQUID"),
        )

    if px >= 20.0 and eff_dvol >= 100_000_000.0 and (spread is None or spread <= 8.0):
        return (
            TRACK_1_TECHNICAL_SECTOR_MID_LARGE,
            1,
            "TIER_1_MEGA_FLAGSHIP_LIQUID",
            liq_label or "LARGE_CAP_LIQUID",
        )

    if (
        px >= 10.0
        and (eff_dvol >= 15_000_000.0 or is_direct_etf)
        and (spread is None or spread <= 18.0)
    ):
        return (
            TRACK_1_TECHNICAL_SECTOR_MID_LARGE,
            1,
            "TIER_2_MID_INSTITUTIONAL_LIQUID",
            liq_label or "MID_CAP_LIQUID",
        )

    return (
        TRACK_2_SMALL_CAP_EARLY_EXTREME,
        2,
        "TIER_3_SMALL_CAP_OR_WIDE_SPREAD",
        liq_label or "SMALL_CAP",
    )


def route_symbol_tiered_lossless_profile(
    *,
    entry_price: float | Decimal,
    side: AlertSide,
    track: TrackName,
    symbol_quality_tier: SymbolQualityTier,
    session: str,
    natr_pct: float | Decimal | None = None,
) -> LosslessStrategyProfile:
    """Route a symbol to a lossless strategy profile via ``risk.py`` & ``engine.py``."""
    sess_upper = session.strip().upper()
    if sess_upper not in ("RTH", "PRE_MARKET", "AFTER_HOURS", "OVERNIGHT"):
        raise IgnitionSafetyError(
            f"Cannot route lossless profile for non-tradable session {session!r}"
        )
    typed_session: SipSessionName = sess_upper  # type: ignore[assignment]

    raw_entry = _to_decimal(entry_price, field_name="entry_price")
    entry_q = _risk.quantize_rule_612(raw_entry, side=side, is_stop=False)
    # Fail closed on missing NATR to engine's tightest pooled schedule (no invented defaults).
    if natr_pct is not None:
        natr_dec = _to_decimal(natr_pct, field_name="natr_pct")
        sched_key, sched_map = _eng.select_pooled_trailing_schedule(natr_dec)
    else:
        sched_key = "tight_near_lossless"
        sched_map = _eng.POOLED_TRAILING_SCHEDULES[sched_key]
    sess_prof = _eng.get_session_protection_profile(typed_session, sched_map)

    if track == TRACK_1_TECHNICAL_SECTOR_MID_LARGE:
        profile_id: LosslessProfileId = (
            "TRACK1_TIER1_TECH_FLAGSHIP_LOSSLESS"
            if symbol_quality_tier == "TIER_1_MEGA_FLAGSHIP_LIQUID"
            else "TRACK1_TIER2_MID_LIQUID_LOSSLESS"
        )
        r_lock_preset: Literal["default_tight", "breathing_compound"] = "default_tight"
    else:
        profile_id = "TRACK2_TIER3_SMALLCAP_EXTREME_LOSSLESS"
        r_lock_preset = "breathing_compound"

    eff_cap = min(_risk.MAX_STOP_LOSS_PCT, sess_prof.initial_max_loss_pct)
    stop_px = _risk.compute_capped_stop_price(entry_q, side, max_loss_pct=eff_cap)

    if sess_prof.order_mode == "STOP_LIMIT":
        eff_collar_bps = sess_prof.limit_collar_bps
        collared_limit_px: Decimal | None = _eng.compute_collared_limit_price(
            stop_px, side, eff_collar_bps / _BPS_DIV
        )
    else:
        eff_collar_bps = Decimal("0")
        collared_limit_px = None

    venue: Literal["ALPACA_PAPER_1000", "IBKR_PAPER_4002"] = (
        "IBKR_PAPER_4002" if typed_session == "OVERNIGHT" else "ALPACA_PAPER_1000"
    )

    return LosslessStrategyProfile(
        profile_id=profile_id,
        track=track,
        track_id=TRACK_NAME_TO_ID[track],
        symbol_quality_tier=symbol_quality_tier,
        session=typed_session,
        venue_profile=venue,
        order_mode=sess_prof.order_mode,
        trailing_schedule_key=sched_key,
        r_lock_preset_name=r_lock_preset,
        initial_stop_cap_pct=eff_cap,
        entry_ref_price=entry_q,
        stop_price=stop_px,
        stop_limit_collar_bps=eff_collar_bps,
        collared_stop_limit_price=collared_limit_px,
        breakeven_trigger_pct=sess_prof.breakeven_trigger_pct,
        min_trail_pct=sess_prof.min_trail_pct,
        natr_trail_mult=sess_prof.natr_trail_mult,
    )


# ---------------------------------------------------------------------------
# Turning-Point / Early-Ignition Scoring vs Explicit POST_INCENTIVE_CHASE_REJECT
# ---------------------------------------------------------------------------


def _evaluate_optional_mtf_agreement(
    mtf_votes: Mapping[str, int] | None,
    *,
    side: AlertSide | None,
) -> OptionalMtfAgreement:
    """Annotate optional MTF confirmation agreement AFTER ignition decision (never delays)."""
    if not mtf_votes or side is None:
        return OptionalMtfAgreement(
            mtf_available=False,
            mtf_aligned_count=0,
            mtf_total_slots=0,
            mtf_agreement_ratio=None,
            mtf_agreement_status="UNAVAILABLE",
        )
    sign = 1 if side == "LONG" else -1
    total = len(mtf_votes)
    aligned = sum(1 for v in mtf_votes.values() if v == sign)
    opposed = sum(1 for v in mtf_votes.values() if v == -sign)
    ratio = aligned / float(total)
    if aligned == total:
        status: MtfAgreementStatus = "CONFIRMED"
    elif aligned == 0 and opposed > 0:
        status = "COUNTER_TREND_TURN"
    else:
        status = "PARTIAL"
    return OptionalMtfAgreement(
        mtf_available=True,
        mtf_aligned_count=aligned,
        mtf_total_slots=total,
        mtf_agreement_ratio=ratio,
        mtf_agreement_status=status,
    )


def _infer_current_seconds_direction(state: SubSecondMicrostructureState) -> AlertSide | None:
    """Infer directional bias strictly from current-seconds (`1s`/`5s`) orderflow."""
    h1 = state.horizons[1]
    h5 = state.horizons[5]
    if h5.trade_count == 0:
        return None
    streak_dir = (
        1.0 if h5.end_signed_sweep_streak > 0 else (-1.0 if h5.end_signed_sweep_streak < 0 else 0.0)
    )
    b_imb = state.book_imbalance if state.book_imbalance is not None else 0.0
    composite = (
        0.40 * h5.trade_vol_imbalance
        + 0.30 * h5.ofi_norm
        + 0.15 * h1.trade_vol_imbalance
        + 0.10 * streak_dir
        + 0.05 * b_imb
    )
    if composite > 0.05:
        return "LONG"
    if composite < -0.05:
        return "SHORT"
    return None


def evaluate_subsecond_ignition(
    state: SubSecondMicrostructureState,
    *,
    meta: SymbolMetadata | None = None,
    config: SubSecondIgnitionConfig | None = None,
    source: str = "w35_subsec_ignition_engine",
) -> SubSecondIgnitionSignal:
    """Evaluate a symbol's current-seconds (`1s/5s/15s/60s`) ignition vs anti-chase reject.

    Strictly causal (`<= state.as_of_utc`). MTF votes in ``meta.mtf_votes`` are evaluated
    ONLY as optional post-decision telemetry and have ZERO effect on ``ignition_state``,
    ``side``, ``early_ignition_score``, or ``as_of_utc``.
    """
    if meta is not None and meta.as_of_utc is not None and meta.as_of_utc > state.as_of_utc:
        raise MicrostructureCausalError(
            f"SymbolMetadata.as_of_utc ({meta.as_of_utc.isoformat()}) exceeds "
            f"state.as_of_utc ({state.as_of_utc.isoformat()}) for {state.symbol}"
        )
    cfg = config if config is not None else SubSecondIgnitionConfig()
    track, track_id, qual_tier, liq_tier = classify_symbol_track_and_tier(state, meta)
    thr = cfg.track_1 if track == TRACK_1_TECHNICAL_SECTOR_MID_LARGE else cfg.track_2
    sector_code = (
        meta.sector_code
        if meta is not None
        else (
            DIRECT_ETF_MAP[state.symbol][0]
            if state.symbol in DIRECT_ETF_MAP
            else UNMAPPED_SECTOR_CODE
        )
    )

    h1 = state.horizons[1]
    h5 = state.horizons[5]
    h15 = state.horizons[15]
    h60 = state.horizons[60]

    side = _infer_current_seconds_direction(state)
    dir_sign = 1.0 if side == "LONG" else (-1.0 if side == "SHORT" else 0.0)

    denom_v5 = h5.buy_volume + h5.sell_volume
    if denom_v5 > 0.0 and side == "LONG":
        one_sided_ratio_5s = min(1.0, max(0.0, h5.buy_volume / denom_v5))
    elif denom_v5 > 0.0 and side == "SHORT":
        one_sided_ratio_5s = min(1.0, max(0.0, h5.sell_volume / denom_v5))
    elif denom_v5 > 0.0:
        one_sided_ratio_5s = min(1.0, max(0.0, max(h5.buy_volume, h5.sell_volume) / denom_v5))
    else:
        one_sided_ratio_5s = 0.0

    dir_trade_imb_5s = dir_sign * h5.trade_vol_imbalance
    dir_count_imb_5s = dir_sign * h5.trade_count_imbalance
    dir_trade_imb_1s = dir_sign * h1.trade_vol_imbalance
    dir_ofi_5s = dir_sign * h5.ofi_norm
    dir_ofi_1s = dir_sign * h1.ofi_norm
    dir_book_imb = (dir_sign * state.book_imbalance) if state.book_imbalance is not None else 0.0
    dir_micro_bps = (
        (dir_sign * state.microprice_edge_bps) if state.microprice_edge_bps is not None else 0.0
    )

    if side == "LONG":
        dom_streak = h5.max_pos_sweep_streak
        opp_streak = h5.max_neg_sweep_streak
    elif side == "SHORT":
        dom_streak = h5.max_neg_sweep_streak
        opp_streak = h5.max_pos_sweep_streak
    else:
        dom_streak = max(h5.max_pos_sweep_streak, h5.max_neg_sweep_streak)
        opp_streak = min(h5.max_pos_sweep_streak, h5.max_neg_sweep_streak)
    dir_end_streak_5s = int(dir_sign * h5.end_signed_sweep_streak)
    streak_dom_ratio: float | None = (
        (dom_streak / float(opp_streak))
        if opp_streak > 0
        else (float(dom_streak) if dom_streak > 0 else None)
    )
    streak_dominance_ok = dom_streak >= thr.min_sweep_streak_5s and (
        opp_streak == 0 or (dom_streak >= thr.min_streak_dominance_ratio * opp_streak)
    )

    # Quote-lag sweep override: violent one-sided sweeps (e.g. >=90% one-sided & >=15 streak)
    # where quote updates briefly lag the sweep (bounded strictly above real distribution).
    ofi_quote_lag_override = (
        thr.enable_ofi_quote_lag_override
        and thr.ofi_quote_lag_min_one_sided_ratio is not None
        and thr.ofi_quote_lag_min_streak is not None
        and side is not None
        and one_sided_ratio_5s >= thr.ofi_quote_lag_min_one_sided_ratio
        and dom_streak >= thr.ofi_quote_lag_min_streak
        and streak_dominance_ok
        and dir_ofi_5s > thr.ofi_quote_lag_min_dir_ofi
        and dir_ofi_5s < thr.min_abs_ofi_norm_5s
    )

    # 1. Pure-upstream 5-pillar score (0..100), completely independent of MTF
    p_lr = 25.0 * min(
        1.0,
        max(
            0.0,
            0.55 * max(0.0, dir_trade_imb_5s)
            + 0.25 * max(0.0, dir_count_imb_5s)
            + 0.20 * max(0.0, dir_trade_imb_1s),
        ),
    )
    eff_ofi_component = 0.65 if ofi_quote_lag_override else max(0.0, dir_ofi_5s)
    p_ofi = 25.0 * min(
        1.0,
        max(
            0.0,
            0.55 * eff_ofi_component
            + 0.20 * max(0.0, dir_ofi_1s)
            + 0.15 * max(0.0, dir_book_imb)
            + 0.10 * min(1.0, max(0.0, dir_micro_bps / 5.0)),
        ),
    )
    streak_norm = min(1.0, max(0.0, dom_streak / float(max(1, thr.min_sweep_streak_5s + 2))))
    dom_bonus = 1.0 if streak_dominance_ok else 0.25
    p_sweep = 20.0 * min(
        1.0,
        dom_bonus
        * (
            0.55 * streak_norm
            + 0.30 * h5.aggressive_sweep_vol_ratio
            + 0.15 * h5.iso_sweep_vol_ratio
        ),
    )
    rvol_val = state.rvol_5s if state.rvol_5s is not None else 0.0
    accel_val = state.vol_accel_5s_vs_60s if state.vol_accel_5s_vs_60s is not None else rvol_val
    rvol_norm = min(1.0, max(0.0, rvol_val / (thr.min_rvol_5s * 1.5)))
    accel_norm = min(1.0, max(0.0, accel_val / (thr.min_rvol_5s * 1.5)))
    dvol_norm = min(1.0, max(0.0, state.dollar_vol_5s / (thr.min_dollar_vol_5s * 2.0)))
    p_vel = 20.0 * (0.45 * rvol_norm + 0.30 * accel_norm + 0.25 * dvol_norm)

    if (
        state.vpin.vpin_ready
        and state.vpin.vpin is not None
        and state.vpin.signed_vpin_flow is not None
    ):
        vpin_aligned = max(0.0, dir_sign * state.vpin.signed_vpin_flow) * state.vpin.vpin
        vpin_pts = 6.0 * min(1.0, vpin_aligned / 0.5)
    else:
        vpin_pts = 0.0
    prior_55_dir = (
        (dir_sign * state.prior_55s_return_bps)
        if (state.prior_55s_return_bps is not None and dir_sign != 0.0)
        else 0.0
    )
    freshness_pts = 4.0 * max(
        0.0,
        min(1.0, 1.0 - max(0.0, prior_55_dir) / thr.chase_max_prior_55s_move_bps),
    )
    p_turn_vpin = min(10.0, vpin_pts + freshness_pts)
    early_score = round(min(100.0, max(0.0, p_lr + p_ofi + p_sweep + p_vel + p_turn_vpin)), 4)
    pillar_scores = {
        "lee_ready_imbalance": round(p_lr, 4),
        "cks_ofi_book_pressure": round(p_ofi, 4),
        "tick_sweep_streak": round(p_sweep, 4),
        "volume_velocity_5s": round(p_vel, 4),
        "vpin_turning_freshness": round(p_turn_vpin, 4),
    }

    # 2. Quote Integrity & Session-Aware Spread Gate (strictly blocks illiquid wide spreads)
    quote_gate_reasons: list[str] = []
    if state.session == "CLOSED":
        quote_gate_reasons.append("SESSION_CLOSED_FAIL_CLOSED")
    if state.quote_book_state != "TWO_SIDED_VALID":
        quote_gate_reasons.append(f"QUOTE_BOOK_{state.quote_book_state}")

    eff_max_spread_bps = thr.max_spread_bps
    if (
        thr.allow_open_premarket_spread_scaling
        and thr.open_premarket_burst_min_dollar_vol_5s is not None
        and _is_opening_or_premarket_window(state.as_of_utc, state.session)
        and h5.trade_count >= thr.open_premarket_burst_min_trades_5s
        and state.dollar_vol_5s >= thr.open_premarket_burst_min_dollar_vol_5s
    ):
        eff_max_spread_bps = thr.max_spread_bps * thr.open_premarket_spread_mult
    if state.spread_bps is None or state.spread_bps > eff_max_spread_bps:
        quote_gate_reasons.append("SPREAD_EXCEEDS_TRACK_CAP")

    # 3. Explicit POST_INCENTIVE_CHASE_REJECT Checks (NEVER bypassed by strong OFI!)
    chase_reasons: list[str] = []
    daily_chg = meta.daily_change_pct if meta is not None else None
    # ADR-0052 H128 ceiling applies symmetrically to abs(daily_change_pct) (both directions).
    if daily_chg is not None and abs(daily_chg) >= thr.chase_max_abs_daily_chg_pct:
        chase_reasons.append("H128_DAILY_EXTENSION_CEILING")
    dir_vwap_dist_pct = (dir_sign * (state.vwap_dist_bps / 100.0)) if dir_sign != 0.0 else 0.0
    if (
        state.vwap_dist_sigma is not None
        and dir_sign != 0.0
        and (dir_sign * state.vwap_dist_sigma) > thr.chase_max_vwap_sigma
        and dir_vwap_dist_pct >= thr.chase_min_vwap_dist_pct_for_sigma
    ):
        chase_reasons.append("VWAP_SIGMA_CHASE_EXTENSION")
    if (
        thr.chase_max_vwap_dist_pct is not None
        and dir_sign != 0.0
        and (dir_sign * (state.vwap_dist_bps / 100.0)) >= thr.chase_max_vwap_dist_pct
    ):
        chase_reasons.append("VWAP_PCT_CHASE_EXTENSION")
    if (
        state.prior_55s_return_bps is not None
        and dir_sign != 0.0
        and (dir_sign * state.prior_55s_return_bps) >= thr.chase_max_prior_55s_move_bps
    ):
        chase_reasons.append("PRIOR_60S_ALREADY_EXTENDED")
    adverse_wick_15s = (
        h15.upper_wick_frac
        if side == "LONG"
        else (h15.lower_wick_frac if side == "SHORT" else None)
    )
    if (
        adverse_wick_15s is not None
        and rvol_val >= thr.climax_rvol_5s
        and adverse_wick_15s >= thr.climax_wick_frac
    ):
        chase_reasons.append("CLIMAX_WICK_REJECTION")

    # Symmetric distribution / absorption divergence using track's own OFI & imbalance thresholds.
    ret_check_bps = h15.return_bps if h15.return_bps is not None else h5.return_bps
    div_ret_min = thr.climax_divergence_min_ret_bps
    cand_divergence = (
        ret_check_bps is not None
        and dir_sign != 0.0
        and (dir_sign * ret_check_bps) >= div_ret_min
        and (
            dir_ofi_5s <= -thr.min_abs_ofi_norm_5s or dir_trade_imb_1s <= -thr.min_abs_trade_imb_5s
        )
    )
    green_candle_distribution = (
        ret_check_bps is not None
        and ret_check_bps >= div_ret_min
        and h5.trade_vol_imbalance <= -thr.min_abs_trade_imb_5s
        and h5.ofi_norm <= -thr.min_abs_ofi_norm_5s
    )
    red_candle_absorption = (
        ret_check_bps is not None
        and ret_check_bps <= -div_ret_min
        and h5.trade_vol_imbalance >= thr.min_abs_trade_imb_5s
        and h5.ofi_norm >= thr.min_abs_ofi_norm_5s
    )
    if cand_divergence or green_candle_distribution or red_candle_absorption:
        chase_reasons.append("OFI_PRICE_CLIMAX_DIVERGENCE")
    if meta is not None and meta.h128_advisory_band == "CLIMAX_CHASE_EXHAUSTION":
        chase_reasons.append("H128_CLIMAX_EXHAUSTION_BAND")

    # 4. Short-eligibility STRICT fail-closed checks (ADR-0053 / Reg SHO Rule 201 SSR).
    # Missing metadata or unconfirmed shortable/ETB/SSR status MUST reject SHORT ignition.
    short_reasons: list[str] = []
    if side == "SHORT":
        if meta is None:
            short_reasons.append("SHORT_LOCATE_METADATA_MISSING")
        else:
            if meta.shortable is not True:
                short_reasons.append(
                    "SHORT_NOT_SHORTABLE"
                    if meta.shortable is False
                    else "SHORT_SHORTABLE_UNCONFIRMED"
                )
            if meta.easy_to_borrow is not True:
                short_reasons.append(
                    "SHORT_HTB_NOT_ETB" if meta.easy_to_borrow is False else "SHORT_ETB_UNCONFIRMED"
                )
            if meta.ssr_active is not False:
                short_reasons.append(
                    "SHORT_REG_SHO_RULE201_SSR_ACTIVE"
                    if meta.ssr_active is True
                    else "SHORT_SSR_STATUS_UNCONFIRMED"
                )

    # 5. Final Decision State (Quote -> Chase -> Short -> Early Ignition -> Quiet)
    ofi_ok = dir_ofi_5s >= thr.min_abs_ofi_norm_5s or ofi_quote_lag_override
    meets_flow_burst = (
        side is not None
        and h5.trade_count >= thr.min_trades_5s
        and state.dollar_vol_5s >= thr.min_dollar_vol_5s
        and rvol_val >= thr.min_rvol_5s
        and dir_trade_imb_5s >= thr.min_abs_trade_imb_5s
        and ofi_ok
        and streak_dominance_ok
        and max(dom_streak, dir_end_streak_5s) >= thr.min_sweep_streak_5s
        and early_score >= thr.min_ignition_score
    )
    vpin_reject_reasons: list[str] = []
    if (
        meets_flow_burst
        and cfg.require_vpin_alignment_when_ready
        and state.vpin.vpin_ready
        and state.vpin.vpin is not None
        and state.vpin.signed_vpin_flow is not None
        and (
            state.vpin.vpin < thr.min_vpin_when_ready
            or (dir_sign * state.vpin.signed_vpin_flow) <= 0.0
        )
    ):
        meets_flow_burst = False
        vpin_reject_reasons.append("VPIN_TOXICITY_UNALIGNED")

    has_active_pressure = h5.trade_count >= thr.min_trades_5s and state.dollar_vol_5s >= (
        thr.min_dollar_vol_5s * 0.5
    )

    gate_reasons: list[str] = list(quote_gate_reasons)
    if quote_gate_reasons:
        ignition_state: IgnitionDecisionState = "QUOTE_INTEGRITY_REJECT"
    elif chase_reasons and (meets_flow_burst or has_active_pressure):
        ignition_state = "POST_INCENTIVE_CHASE_REJECT"
    elif short_reasons and meets_flow_burst:
        ignition_state = "SHORT_ELIGIBILITY_REJECT"
        gate_reasons.extend(short_reasons)
    elif meets_flow_burst and not vpin_reject_reasons:
        ignition_state = "EARLY_TURNING_POINT_IGNITION"
    else:
        ignition_state = "NO_IGNITION_QUIET"
        gate_reasons.extend(vpin_reject_reasons)

    is_early = ignition_state == "EARLY_TURNING_POINT_IGNITION"

    lossless_profile: LosslessStrategyProfile | None = None
    if side is not None and state.session in ("RTH", "PRE_MARKET", "AFTER_HOURS", "OVERNIGHT"):
        ref_px = state.mid_price if state.mid_price is not None else state.last_price
        lossless_profile = route_symbol_tiered_lossless_profile(
            entry_price=ref_px,
            side=side,
            track=track,
            symbol_quality_tier=qual_tier,
            session=state.session,
            natr_pct=meta.natr_pct if meta is not None else None,
        )

    mtf_agreement = _evaluate_optional_mtf_agreement(
        meta.mtf_votes if meta is not None else None,
        side=side,
    )

    event_id = compute_subsecond_event_id(
        source=source,
        symbol=state.symbol,
        side=side or "UNKNOWN_SIDE",
        fired_at_utc=state.as_of_utc,
        ignition_state=ignition_state,
    )

    return SubSecondIgnitionSignal(
        event_id=event_id,
        symbol=state.symbol,
        as_of_utc=state.as_of_utc,
        session=state.session,
        track=track,
        track_id=track_id,
        symbol_quality_tier=qual_tier,
        liquidity_tier=liq_tier,
        sector_code=sector_code,
        ignition_state=ignition_state,
        is_early_ignition=is_early,
        side=side,
        early_ignition_score=early_score,
        pillar_scores=pillar_scores,
        chase_reject_reasons=tuple(chase_reasons),
        gate_reject_reasons=tuple(gate_reasons),
        mtf_agreement=mtf_agreement,
        lossless_profile=lossless_profile,
        last_price=state.last_price,
        spread_bps=state.spread_bps,
        quote_book_state=state.quote_book_state,
        rvol_5s=state.rvol_5s,
        rvol_5s_source=state.rvol_5s_source,
        dollar_vol_5s=state.dollar_vol_5s,
        vol_accel_5s_vs_60s=state.vol_accel_5s_vs_60s,
        ofi_norm_1s=h1.ofi_norm,
        ofi_norm_5s=h5.ofi_norm,
        ofi_norm_15s=h15.ofi_norm,
        ofi_norm_60s=h60.ofi_norm,
        trade_vol_imbalance_1s=h1.trade_vol_imbalance,
        trade_vol_imbalance_5s=h5.trade_vol_imbalance,
        trade_vol_imbalance_15s=h15.trade_vol_imbalance,
        trade_vol_imbalance_60s=h60.trade_vol_imbalance,
        one_sided_vol_ratio_5s=one_sided_ratio_5s,
        sweep_streak_5s=h5.end_signed_sweep_streak,
        dominant_sweep_streak_5s=dom_streak,
        opposing_sweep_streak_5s=opp_streak,
        streak_dominance_ratio_5s=streak_dom_ratio,
        ofi_quote_lag_override_used=ofi_quote_lag_override,
        aggressive_sweep_vol_ratio_5s=h5.aggressive_sweep_vol_ratio,
        iso_sweep_vol_ratio_5s=h5.iso_sweep_vol_ratio,
        trf_darkpool_vol_ratio_5s=h5.trf_darkpool_vol_ratio,
        vpin_ready=state.vpin.vpin_ready,
        vpin=state.vpin.vpin,
        signed_vpin_flow=state.vpin.signed_vpin_flow,
        vwap_dist_bps=state.vwap_dist_bps,
        vwap_dist_sigma=state.vwap_dist_sigma,
        return_1s_bps=h1.return_bps,
        return_5s_bps=h5.return_bps,
        return_15s_bps=h15.return_bps,
        return_60s_bps=h60.return_bps,
        daily_change_pct=daily_chg,
        intraday_from_open_pct=meta.intraday_from_open_pct if meta is not None else None,
        session_dollar_vol=state.session_dollar_vol,
        natr_pct=meta.natr_pct if meta is not None else None,
    )


# ---------------------------------------------------------------------------
# Cross-Universe Current-Seconds Ranking (Polars + DuckDB Parity Check)
# ---------------------------------------------------------------------------


def _pct_rank_expr(col_name: str, *, n_rows: int) -> pl.Expr:
    if n_rows <= 1:
        return pl.lit(1.0)
    return (pl.col(col_name).rank(method="average") - 1.0) / float(n_rows - 1)


def compute_universe_xs_ranks_polars(frame: pl.DataFrame) -> pl.DataFrame:
    """Compute cross-sectional percentile ranks over current-seconds features using Polars."""
    if frame.is_empty():
        return pl.DataFrame(
            schema={
                "symbol": pl.Utf8(),
                "xs_pct_rank_5s_return": pl.Float64(),
                "xs_pct_rank_rvol_5s": pl.Float64(),
                "xs_pct_rank_abs_ofi_5s": pl.Float64(),
                "xs_pct_rank_ignition_score": pl.Float64(),
            }
        )
    n_rows = frame.height
    return frame.select(
        pl.col("symbol"),
        _pct_rank_expr("abs_return_5s_bps", n_rows=n_rows).alias("xs_pct_rank_5s_return"),
        _pct_rank_expr("rvol_5s_filled", n_rows=n_rows).alias("xs_pct_rank_rvol_5s"),
        _pct_rank_expr("abs_ofi_norm_5s", n_rows=n_rows).alias("xs_pct_rank_abs_ofi_5s"),
        _pct_rank_expr("early_ignition_score", n_rows=n_rows).alias("xs_pct_rank_ignition_score"),
    ).sort("symbol")


def _signal_sort_key(sig: SubSecondIgnitionSignal) -> tuple[Any, ...]:
    state_priority = {
        "EARLY_TURNING_POINT_IGNITION": 0,
        "NO_IGNITION_QUIET": 1,
        "SHORT_ELIGIBILITY_REJECT": 2,
        "POST_INCENTIVE_CHASE_REJECT": 3,
        "QUOTE_INTEGRITY_REJECT": 4,
    }[sig.ignition_state]
    return (
        state_priority,
        -round(sig.early_ignition_score, 6),
        -round(abs(sig.ofi_norm_5s), 6),
        -round(sig.rvol_5s or 0.0, 6),
        -round(sig.dollar_vol_5s, 2),
        sig.symbol,
    )


def rank_subsecond_universe(
    states: Mapping[str, SubSecondMicrostructureState],
    *,
    as_of_utc: datetime,
    metadata_by_symbol: Mapping[str, SymbolMetadata] | None = None,
    config: SubSecondIgnitionConfig | None = None,
    source: str = "w35_subsec_ignition_engine",
    risk_path: Path | None = None,
) -> SubSecondUniverseSnapshot:
    """Rank entire universe at current seconds, separated cleanly into Track 1 vs Track 2."""
    risk_sha = verify_risk_kernel_sha256(risk_path)
    as_of_dt = as_of_utc.astimezone(UTC)
    utc_datetime_to_ns(as_of_dt, field_name="as_of_utc")

    meta_map = {clean_symbol(k): v for k, v in (metadata_by_symbol or {}).items()}
    raw_signals: list[SubSecondIgnitionSignal] = []
    for sym in sorted(states):
        st = states[sym]
        if st.as_of_utc > as_of_dt:
            raise MicrostructureCausalError(
                f"Symbol {sym} state timestamp {st.as_of_utc.isoformat()} exceeds "
                f"universe as_of_utc {as_of_dt.isoformat()}"
            )
        raw_signals.append(
            evaluate_subsecond_ignition(
                st,
                meta=meta_map.get(st.symbol),
                config=config,
                source=source,
            )
        )

    xs_by_sym: dict[str, dict[str, float]] = {}
    if raw_signals:
        xs_in = pl.DataFrame(
            [
                {
                    "symbol": s.symbol,
                    "abs_return_5s_bps": abs(s.return_5s_bps or 0.0),
                    "rvol_5s_filled": s.rvol_5s or 0.0,
                    "abs_ofi_norm_5s": abs(s.ofi_norm_5s),
                    "early_ignition_score": s.early_ignition_score,
                }
                for s in raw_signals
            ]
        )
        xs_df = compute_universe_xs_ranks_polars(xs_in)
        for row in xs_df.to_dicts():
            xs_by_sym[str(row["symbol"])] = {
                "xs_pct_rank_5s_return": float(row["xs_pct_rank_5s_return"]),
                "xs_pct_rank_rvol_5s": float(row["xs_pct_rank_rvol_5s"]),
                "xs_pct_rank_abs_ofi_5s": float(row["xs_pct_rank_abs_ofi_5s"]),
                "xs_pct_rank_ignition_score": float(row["xs_pct_rank_ignition_score"]),
            }

    all_sorted = sorted(raw_signals, key=_signal_sort_key)
    univ_rank_map = {sig.symbol: idx for idx, sig in enumerate(all_sorted, start=1)}

    t1_raw = [s for s in all_sorted if s.track == TRACK_1_TECHNICAL_SECTOR_MID_LARGE]
    t2_raw = [s for s in all_sorted if s.track == TRACK_2_SMALL_CAP_EARLY_EXTREME]

    def _enrich(
        items: Sequence[SubSecondIgnitionSignal],
    ) -> tuple[SubSecondIgnitionSignal, ...]:
        out: list[SubSecondIgnitionSignal] = []
        for t_rank, sig in enumerate(items, start=1):
            xs = xs_by_sym.get(sig.symbol, {})
            out.append(
                sig.model_copy(
                    update={
                        "track_rank": t_rank,
                        "universe_rank": univ_rank_map[sig.symbol],
                        **xs,
                    }
                )
            )
        return tuple(out)

    track_1_ranked = _enrich(t1_raw)
    track_2_ranked = _enrich(t2_raw)
    combined = sorted((*track_1_ranked, *track_2_ranked), key=_signal_sort_key)

    early_events = tuple(s for s in combined if s.ignition_state == "EARLY_TURNING_POINT_IGNITION")
    chase_events = tuple(s for s in combined if s.ignition_state == "POST_INCENTIVE_CHASE_REJECT")
    quote_events = tuple(s for s in combined if s.ignition_state == "QUOTE_INTEGRITY_REJECT")
    short_count = sum(1 for s in combined if s.ignition_state == "SHORT_ELIGIBILITY_REJECT")

    draft = SubSecondUniverseSnapshot(
        as_of_utc=as_of_dt,
        universe_count=len(combined),
        track_1_count=len(track_1_ranked),
        track_2_count=len(track_2_ranked),
        early_ignition_count=len(early_events),
        chase_rejected_count=len(chase_events),
        quote_rejected_count=len(quote_events),
        short_rejected_count=short_count,
        track_1_rankings=track_1_ranked,
        track_2_rankings=track_2_ranked,
        early_ignition_events=early_events,
        chase_rejected_events=chase_events,
        quote_rejected_events=quote_events,
        risk_kernel_sha256=risk_sha,
        manifest_sha256="0" * 64,
    )
    manifest_sha = compute_manifest_sha256(draft.model_dump(mode="json"))
    return draft.model_copy(update={"manifest_sha256": manifest_sha})


# ---------------------------------------------------------------------------
# Historical SIP/Parquet Replay & Wave 30 / Wave 32 Compounding Hook
# ---------------------------------------------------------------------------


class SubSecondReplayResult(BaseModel):
    """Causal historical SIP/Parquet replay output ready for Wave 30/32 ingestion."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal["tier0.w35-subsec-ignition-engine.v1"] = SCHEMA_VERSION
    data_origin: DataOriginLabel
    step_sec: int = Field(ge=1)
    cooldown_sec: int = Field(ge=0)
    steps_evaluated: int = Field(ge=0)
    fired_early_ignitions: tuple[SubSecondIgnitionSignal, ...]
    recorded_chase_rejects: tuple[SubSecondIgnitionSignal, ...]
    risk_kernel_sha256: str = Field(min_length=64, max_length=64)
    manifest_sha256: str = Field(min_length=64, max_length=64)
    paper_only: Literal[True] = PAPER_ONLY
    live_execution_enabled: Literal[False] = LIVE_EXECUTION_ENABLED
    order_eligible: Literal[False] = ORDER_ELIGIBLE
    semi_auto_confirmed: Literal[False] = SEMI_AUTO_CONFIRMED
    mac_broker_ports: Literal[0] = MAC_BROKER_PORTS


def replay_sip_parquet_to_ignition(
    *,
    trades: pl.DataFrame | Path,
    quotes: pl.DataFrame | Path | None = None,
    start_utc: datetime | None = None,
    end_utc: datetime | None = None,
    step_sec: int = 5,
    cooldown_sec: int = 15,
    symbols: Sequence[str] | None = None,
    metadata_history_by_symbol: Mapping[str, Sequence[SymbolMetadata]] | None = None,
    metadata_by_symbol: Mapping[str, SymbolMetadata] | None = None,
    config: SubSecondIgnitionConfig | None = None,
    max_quote_age_sec: float = DEFAULT_MAX_QUOTE_AGE_SEC,
    vpin_bucket_volume_by_symbol: Mapping[str, float] | None = None,
    default_vpin_bucket_volume: float = 1_000.0,
    vpin_window_buckets: int = DEFAULT_VPIN_WINDOW_BUCKETS,
    min_vpin_buckets: int = DEFAULT_MIN_VPIN_BUCKETS,
    expected_5s_volume_by_symbol: Mapping[str, float] | None = None,
    baseline_as_of_utc: datetime | None = None,
    is_live_stream: bool = False,
    risk_path: Path | None = None,
) -> SubSecondReplayResult:
    """Causally replay historical SIP Trades/Quotes Parquet across chronological second steps.

    Runs the EXACT same ``compute_subsecond_microstructure_snapshot`` ->
    ``rank_subsecond_universe`` pipeline used in live mode (``Sim == Paper == Live``),
    guaranteeing zero future leakage at every decision step ``t``.
    """
    risk_sha = verify_risk_kernel_sha256(risk_path)
    if isinstance(step_sec, bool) or not isinstance(step_sec, int) or step_sec < 1:
        raise IgnitionSafetyError(f"step_sec must be int >= 1, got {step_sec!r}")
    if isinstance(cooldown_sec, bool) or not isinstance(cooldown_sec, int) or cooldown_sec < 0:
        raise IgnitionSafetyError(f"cooldown_sec must be int >= 0, got {cooldown_sec!r}")

    if isinstance(trades, Path):
        quotes_path = quotes if isinstance(quotes, Path) else None
        tdf, qdf = load_sip_parquet_pair(
            trades,
            quotes_path,
            symbols=symbols,
            start_utc=start_utc,
            end_utc=end_utc,
        )
        if quotes is not None and not isinstance(quotes, Path):
            qdf = normalize_quotes_frame(quotes)
            if symbols is not None:
                sym_set = sorted({clean_symbol(s) for s in symbols})
                qdf = qdf.filter(pl.col("symbol").is_in(sym_set))
            if start_utc is not None:
                qdf = qdf.filter(
                    pl.col("ts_ns") >= utc_datetime_to_ns(start_utc, field_name="start_utc")
                )
            if end_utc is not None:
                qdf = qdf.filter(
                    pl.col("ts_ns") <= utc_datetime_to_ns(end_utc, field_name="end_utc")
                )
    else:
        tdf = normalize_trades_frame(trades)
        if isinstance(quotes, Path):
            if not quotes.is_file():
                raise FileNotFoundError(f"Quotes parquet not found: {quotes}")
            qdf = normalize_quotes_frame(pl.read_parquet(quotes))
        elif quotes is not None:
            qdf = normalize_quotes_frame(quotes)
        else:
            qdf = normalize_quotes_frame([])
        if symbols is not None:
            sym_set = sorted({clean_symbol(s) for s in symbols})
            tdf = tdf.filter(pl.col("symbol").is_in(sym_set))
            qdf = qdf.filter(pl.col("symbol").is_in(sym_set))
        if start_utc is not None:
            s_ns = utc_datetime_to_ns(start_utc, field_name="start_utc")
            tdf = tdf.filter(pl.col("ts_ns") >= s_ns)
            qdf = qdf.filter(pl.col("ts_ns") >= s_ns)
        if end_utc is not None:
            e_ns = utc_datetime_to_ns(end_utc, field_name="end_utc")
            tdf = tdf.filter(pl.col("ts_ns") <= e_ns)
            qdf = qdf.filter(pl.col("ts_ns") <= e_ns)

    if tdf.is_empty():
        empty_draft = SubSecondReplayResult(
            data_origin="REPLAY_DIAGNOSTIC_ONLY",
            step_sec=step_sec,
            cooldown_sec=cooldown_sec,
            steps_evaluated=0,
            fired_early_ignitions=(),
            recorded_chase_rejects=(),
            risk_kernel_sha256=risk_sha,
            manifest_sha256="0" * 64,
        )
        return empty_draft.model_copy(
            update={"manifest_sha256": compute_manifest_sha256(empty_draft.model_dump(mode="json"))}
        )

    min_raw = tdf.get_column("ts_ns").min()
    max_raw = tdf.get_column("ts_ns").max()
    if not isinstance(min_raw, int) or not isinstance(max_raw, int):
        raise MicrostructureCausalError("trades.ts_ns min/max must be integer nanoseconds")
    min_ns = min_raw
    max_ns = max_raw
    grid_start = start_utc.astimezone(UTC) if start_utc is not None else ns_to_utc_datetime(min_ns)
    grid_end = end_utc.astimezone(UTC) if end_utc is not None else ns_to_utc_datetime(max_ns)
    if grid_end < grid_start:
        raise MicrostructureCausalError("end_utc must be >= start_utc")

    step_delta = timedelta(seconds=step_sec)
    grid_times: list[datetime] = []
    cur = grid_start
    while cur <= grid_end:
        utc_datetime_to_ns(cur, field_name="replay_grid_ts")
        grid_times.append(cur)
        cur = cur + step_delta
    if not grid_times or grid_times[-1] < grid_end:
        utc_datetime_to_ns(grid_end, field_name="replay_grid_end")
        grid_times.append(grid_end)

    # Strict point-in-time metadata & baseline causality validation (zero EOD/future leakage).
    if metadata_history_by_symbol is not None and metadata_by_symbol is not None:
        raise MicrostructureCausalError(
            "Pass either metadata_history_by_symbol or metadata_by_symbol, not both"
        )
    if vpin_bucket_volume_by_symbol is not None or expected_5s_volume_by_symbol is not None:
        if baseline_as_of_utc is None:
            raise MicrostructureCausalError(
                "Replay external volume baselines require explicit baseline_as_of_utc <= grid_start"
            )
        utc_datetime_to_ns(baseline_as_of_utc, field_name="baseline_as_of_utc")
        if baseline_as_of_utc.astimezone(UTC) > grid_start:
            raise MicrostructureCausalError(
                f"baseline_as_of_utc ({baseline_as_of_utc.astimezone(UTC).isoformat()}) exceeds "
                f"replay grid_start ({grid_start.isoformat()})"
            )

    pit_history: dict[str, list[SymbolMetadata]] = {}
    if metadata_history_by_symbol is not None:
        for raw_sym, entries in metadata_history_by_symbol.items():
            sym_k = clean_symbol(raw_sym)
            validated: list[SymbolMetadata] = []
            for entry in entries:
                if entry.as_of_utc is None:
                    raise MicrostructureCausalError(
                        f"Replay metadata for {sym_k} requires explicit point-in-time as_of_utc"
                    )
                validated.append(entry)
            validated.sort(key=lambda m: m.as_of_utc or grid_start)
            pit_history[sym_k] = validated
    elif metadata_by_symbol is not None:
        for raw_sym, entry in metadata_by_symbol.items():
            sym_k = clean_symbol(raw_sym)
            if entry.as_of_utc is None:
                raise MicrostructureCausalError(
                    f"Replay metadata_by_symbol[{sym_k}] requires explicit as_of_utc <= grid_start "
                    "(static unstamped metadata is forbidden to prevent EOD leakage)"
                )
            if entry.as_of_utc > grid_start:
                raise MicrostructureCausalError(
                    f"Replay metadata_by_symbol[{sym_k}].as_of_utc ({entry.as_of_utc.isoformat()}) "
                    f"exceeds grid_start ({grid_start.isoformat()}); use metadata_history_by_symbol"
                )
            pit_history[sym_k] = [entry]

    def _resolve_pit_meta(step_ts: datetime) -> dict[str, SymbolMetadata]:
        resolved: dict[str, SymbolMetadata] = {}
        for sym_k, entries in pit_history.items():
            chosen: SymbolMetadata | None = None
            for item in entries:
                if item.as_of_utc is not None and item.as_of_utc <= step_ts:
                    chosen = item
                else:
                    break
            if chosen is not None:
                resolved[sym_k] = chosen
        return resolved

    origin = _infer_data_origin(grid_times, is_live_stream=is_live_stream)
    fired: list[SubSecondIgnitionSignal] = []
    chase_rejects: list[SubSecondIgnitionSignal] = []
    last_fired_by_sym: dict[str, datetime] = {}
    last_chase_by_sym: dict[str, datetime] = {}
    cooldown_td = timedelta(seconds=cooldown_sec)

    for ts in grid_times:
        states = compute_subsecond_microstructure_snapshot(
            tdf,
            qdf,
            as_of_utc=ts,
            max_quote_age_sec=max_quote_age_sec,
            vpin_bucket_volume_by_symbol=vpin_bucket_volume_by_symbol,
            default_vpin_bucket_volume=default_vpin_bucket_volume,
            vpin_window_buckets=vpin_window_buckets,
            min_vpin_buckets=min_vpin_buckets,
            expected_5s_volume_by_symbol=expected_5s_volume_by_symbol,
        )
        if not states:
            continue
        step_meta = _resolve_pit_meta(ts) if pit_history else None
        snap = rank_subsecond_universe(
            states,
            as_of_utc=ts,
            metadata_by_symbol=step_meta,
            config=config,
            risk_path=risk_path,
        )
        for ev in snap.early_ignition_events:
            prev_ts = last_fired_by_sym.get(ev.symbol)
            if prev_ts is None or (ts - prev_ts) >= cooldown_td:
                fired.append(ev)
                last_fired_by_sym[ev.symbol] = ts
        for rej in snap.chase_rejected_events:
            prev_ts = last_chase_by_sym.get(rej.symbol)
            if prev_ts is None or (ts - prev_ts) >= cooldown_td:
                chase_rejects.append(rej)
                last_chase_by_sym[rej.symbol] = ts

    replay_draft = SubSecondReplayResult(
        data_origin=origin,
        step_sec=step_sec,
        cooldown_sec=cooldown_sec,
        steps_evaluated=len(grid_times),
        fired_early_ignitions=tuple(fired),
        recorded_chase_rejects=tuple(chase_rejects),
        risk_kernel_sha256=risk_sha,
        manifest_sha256="0" * 64,
    )
    return replay_draft.model_copy(
        update={"manifest_sha256": compute_manifest_sha256(replay_draft.model_dump(mode="json"))}
    )


def to_w30_staged_preset_record(
    signal: SubSecondIgnitionSignal,
    *,
    confirm_delay_sec: int = 5,
) -> dict[str, Any]:
    """Emit a Wave 30 ``post_alert_performance_monitor`` staged-preset compatible dict."""
    if signal.side is None or signal.lossless_profile is None:
        raise IgnitionSafetyError(
            f"Signal {signal.event_id} ({signal.symbol}) lacks tradable side/lossless_profile "
            "for Wave 30 staged preset emission"
        )
    prof = signal.lossless_profile
    is_chase = signal.ignition_state == "POST_INCENTIVE_CHASE_REJECT"
    return {
        "alert_id": signal.event_id,
        "symbol": signal.symbol,
        "side": signal.side,
        "staged_at_utc": signal.as_of_utc.astimezone(UTC).isoformat(),
        "trigger_price": str(prof.entry_ref_price),
        "stop_price": str(prof.stop_price),
        "session": prof.session,
        "setup_archetype": (
            "SUBSEC_POST_INCENTIVE_CHASE_REJECT"
            if is_chase
            else "SUBSEC_EARLY_TURNING_POINT_IGNITION"
        ),
        "opportunity_track": signal.track,
        "explicit_track": signal.track,
        "stage": "PARABOLIC_CLIMAX_SURGE" if is_chase else "EARLY_STAGE_IGNITION",
        "early_ignition_detected": signal.is_early_ignition,
        "early_momentum_rocket": (
            signal.is_early_ignition and signal.track == TRACK_2_SMALL_CAP_EARLY_EXTREME
        ),
        "peak_confirmed": is_chase,
        "daily_change_pct": (
            str(_q4(_to_decimal(signal.daily_change_pct, field_name="daily_change_pct")))
            if signal.daily_change_pct is not None
            else None
        ),
        "intraday_from_open_pct": (
            str(
                _q4(_to_decimal(signal.intraday_from_open_pct, field_name="intraday_from_open_pct"))
            )
            if signal.intraday_from_open_pct is not None
            else None
        ),
        "liquidity_tier": signal.liquidity_tier,
        "price_tier": signal.symbol_quality_tier,
        "is_flagship_liquid": signal.symbol_quality_tier == "TIER_1_MEGA_FLAGSHIP_LIQUID",
        "dollar_vol": str(_q4(_to_decimal(signal.session_dollar_vol, field_name="dollar_vol"))),
        "rvol": (
            str(_q4(_to_decimal(signal.rvol_5s, field_name="rvol_5s")))
            if signal.rvol_5s is not None
            else None
        ),
        "natr_pct": (
            str(_q4(_to_decimal(signal.natr_pct, field_name="natr_pct")))
            if signal.natr_pct is not None
            else None
        ),
        "confirm_delay_sec": int(confirm_delay_sec),
        "lossless_profile_id": prof.profile_id,
        "order_mode": prof.order_mode,
        "stop_limit_collar_bps": str(prof.stop_limit_collar_bps),
        "collared_stop_limit_price": (
            str(prof.collared_stop_limit_price)
            if prof.collared_stop_limit_price is not None
            else None
        ),
        "venue_profile": prof.venue_profile,
        "qty": DEFAULT_SEMI_AUTO_QTY,
        "paper_only": PAPER_ONLY,
        "live_execution_enabled": LIVE_EXECUTION_ENABLED,
        "order_eligible": ORDER_ELIGIBLE,
        "semi_auto_confirmed": SEMI_AUTO_CONFIRMED,
        "mac_broker_ports": MAC_BROKER_PORTS,
    }


def build_w30_staged_presets_payload(
    signals: Sequence[SubSecondIgnitionSignal],
    *,
    updated_at_utc: datetime,
    confirm_delay_sec: int = 5,
    risk_path: Path | None = None,
) -> dict[str, Any]:
    """Build complete Wave 30 ``staged_tv_presets.json`` payload with canonical SHA-256 seal."""
    risk_sha = verify_risk_kernel_sha256(risk_path)
    upd_dt = updated_at_utc.astimezone(UTC)
    utc_datetime_to_ns(upd_dt, field_name="updated_at_utc")
    presets = [
        to_w30_staged_preset_record(sig, confirm_delay_sec=confirm_delay_sec)
        for sig in signals
        if sig.is_early_ignition and sig.side is not None and sig.lossless_profile is not None
    ]
    payload: dict[str, Any] = {
        "schema_version": W30_STAGED_PRESETS_SCHEMA,
        "updated_at_utc": upd_dt.isoformat(),
        "risk_kernel_sha256": risk_sha,
        "paper_only": PAPER_ONLY,
        "live_execution_enabled": LIVE_EXECUTION_ENABLED,
        "order_eligible": ORDER_ELIGIBLE,
        "semi_auto_confirmed": SEMI_AUTO_CONFIRMED,
        "mac_broker_ports": MAC_BROKER_PORTS,
        "presets": presets,
    }
    payload["manifest_sha256"] = compute_manifest_sha256(payload)
    return payload


def to_w32_canonical_event_row(
    signal: SubSecondIgnitionSignal,
    *,
    data_origin: DataOriginLabel,
    source: str = "w35_subsec_ignition_engine",
    confirm_delay_sec: float = 5.0,
) -> dict[str, Any]:
    """Emit a Wave 32 ``alert_events_canonical`` compatible row dictionary."""
    if signal.session not in ("RTH", "PRE_MARKET", "AFTER_HOURS", "OVERNIGHT"):
        raise IgnitionSafetyError(f"Unsupported session {signal.session!r} for Wave 32 export")
    utc_datetime_to_ns(signal.as_of_utc, field_name="signal.as_of_utc")
    return {
        "event_id": signal.event_id,
        "source": source,
        "symbol": signal.symbol,
        "side": signal.side if signal.side is not None else "UNKNOWN_SIDE",
        "track": signal.track_id,
        "fired_at_utc": signal.as_of_utc.astimezone(UTC),
        "intake_ts_utc": signal.as_of_utc.astimezone(UTC),
        "confirm_delay_sec": float(confirm_delay_sec),
        "session": signal.session,
        "preset_id": signal.lossless_profile.profile_id if signal.lossless_profile else None,
        "parent_alert_id": None,
        "condition_type": signal.ignition_state,
        "data_origin": data_origin,
        "quarantine_reason": (
            ",".join(signal.chase_reject_reasons) if signal.chase_reject_reasons else None
        ),
    }


def to_w32_entry_quote_row(
    signal: SubSecondIgnitionSignal,
    state: SubSecondMicrostructureState,
    *,
    meta: SymbolMetadata | None = None,
    feed: Literal["sip", "boats"] = "sip",
) -> dict[str, Any]:
    """Emit a Wave 32 ``alert_entry_sip_quotes`` compatible row dictionary."""
    q_ts = (
        ns_to_utc_datetime(state.last_quote_ts_ns) if state.last_quote_ts_ns is not None else None
    )
    w32_book_state = "MISSING" if state.quote_book_state == "NON_FIRM" else state.quote_book_state
    bid_dec = _q6(_to_decimal(state.bid_price, field_name="bid")) if state.bid_price else None
    ask_dec = _q6(_to_decimal(state.ask_price, field_name="ask")) if state.ask_price else None
    if (
        w32_book_state == "TWO_SIDED_VALID"
        and bid_dec is not None
        and ask_dec is not None
        and ask_dec > bid_dec > _ZERO
    ):
        with localcontext() as ctx:
            ctx.prec = max(ctx.prec, 50)
            exact_mid = (bid_dec + ask_dec) / Decimal("2")
            mid_dec: Decimal | None = _q6(exact_mid)
            spr_dec: Decimal | None = _q4(((ask_dec - bid_dec) / exact_mid) * _BPS_DIV)
    else:
        mid_dec = _q6(_to_decimal(state.mid_price, field_name="mid")) if state.mid_price else None
        spr_dec = (
            _q4(_to_decimal(state.spread_bps, field_name="spread_bps"))
            if state.spread_bps is not None
            else None
        )
    return {
        "event_id": signal.event_id,
        "feed": feed,
        "bid": bid_dec,
        "ask": ask_dec,
        "mid": mid_dec,
        "last": _q6(_to_decimal(state.last_price, field_name="last")),
        "spread_bps": spr_dec,
        "quote_age_sec": (
            _q4(_to_decimal(state.quote_age_sec, field_name="quote_age_sec"))
            if state.quote_age_sec is not None
            else None
        ),
        "quote_book_state": w32_book_state,
        "quote_ts_utc": q_ts,
        "natr_pct": (
            _q6(_to_decimal(meta.natr_pct, field_name="natr_pct"))
            if (meta is not None and meta.natr_pct is not None)
            else None
        ),
        "ssr_active": meta.ssr_active if meta is not None else None,
        "shortable": meta.shortable if meta is not None else None,
        "easy_to_borrow": meta.easy_to_borrow if meta is not None else None,
        "htb_borrow_bps": (
            _q4(_to_decimal(meta.htb_borrow_bps, field_name="htb_borrow_bps"))
            if (meta is not None and meta.htb_borrow_bps is not None)
            else None
        ),
    }


def _atomic_write_json(payload: Mapping[str, Any], target_path: Path) -> Path:
    target_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=target_path.parent, suffix=".tmp.json")
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2, sort_keys=True, allow_nan=False, default=str)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, target_path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise
    return target_path


def _atomic_write_parquet(df: pl.DataFrame, target_path: Path) -> Path:
    target_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=target_path.parent, suffix=".tmp.parquet")
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        df.write_parquet(tmp_path)
        os.replace(tmp_path, target_path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise
    return target_path


def write_w30_staged_presets_atomic(
    signals: Sequence[SubSecondIgnitionSignal],
    *,
    out_path: Path,
    updated_at_utc: datetime,
    confirm_delay_sec: int = 5,
    risk_path: Path | None = None,
) -> Path:
    """Atomically write Wave 30 compatible ``staged_tv_presets.json``."""
    payload = build_w30_staged_presets_payload(
        signals,
        updated_at_utc=updated_at_utc,
        confirm_delay_sec=confirm_delay_sec,
        risk_path=risk_path,
    )
    return _atomic_write_json(payload, out_path)


class SubSecondCompoundingHook:
    """Persistent DuckDB + atomic Parquet compounding sink compatible with Wave 30 & Wave 32."""

    def __init__(self, db_path: Path | str, *, risk_path: Path | None = None) -> None:
        verify_risk_kernel_sha256(risk_path)
        self._db_path = str(db_path)
        if self._db_path != ":memory:":
            Path(self._db_path).parent.mkdir(parents=True, exist_ok=True)
        self._con = duckdb.connect(self._db_path)
        try:
            for stmt in _DUCKDB_SESSION_LOCKDOWN:
                self._con.execute(stmt)
            for ddl in _COMPOUNDING_DUCKDB_DDL:
                self._con.execute(ddl)
        except Exception:
            self._con.close()
            raise

    def close(self) -> None:
        self._con.close()

    def __enter__(self) -> SubSecondCompoundingHook:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def record_signal(
        self,
        signal: SubSecondIgnitionSignal,
        state: SubSecondMicrostructureState,
        *,
        data_origin: DataOriginLabel,
        meta: SymbolMetadata | None = None,
        feed: Literal["sip", "boats"] = "sip",
        source: str = "w35_subsec_ignition_engine",
        confirm_delay_sec: float = 5.0,
    ) -> None:
        """Persist one causal signal + entry SIP quote into DuckDB (idempotent upsert)."""
        ev_row = to_w32_canonical_event_row(
            signal,
            data_origin=data_origin,
            source=source,
            confirm_delay_sec=confirm_delay_sec,
        )
        q_row = to_w32_entry_quote_row(signal, state, meta=meta, feed=feed)
        self._con.execute(
            """
            INSERT INTO alert_events_canonical (
                event_id, source, symbol, side, track, fired_at_utc, intake_ts_utc,
                confirm_delay_sec, session, preset_id, parent_alert_id, condition_type,
                data_origin, quarantine_reason
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT (event_id) DO NOTHING
            """,
            [
                ev_row["event_id"],
                ev_row["source"],
                ev_row["symbol"],
                ev_row["side"],
                ev_row["track"],
                ev_row["fired_at_utc"],
                ev_row["intake_ts_utc"],
                ev_row["confirm_delay_sec"],
                ev_row["session"],
                ev_row["preset_id"],
                ev_row["parent_alert_id"],
                ev_row["condition_type"],
                ev_row["data_origin"],
                ev_row["quarantine_reason"],
            ],
        )
        self._con.execute(
            """
            INSERT INTO alert_entry_sip_quotes (
                event_id, feed, bid, ask, mid, last, spread_bps, quote_age_sec,
                quote_book_state, quote_ts_utc, natr_pct, ssr_active, shortable,
                easy_to_borrow, htb_borrow_bps
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT (event_id) DO NOTHING
            """,
            [
                q_row["event_id"],
                q_row["feed"],
                q_row["bid"],
                q_row["ask"],
                q_row["mid"],
                q_row["last"],
                q_row["spread_bps"],
                q_row["quote_age_sec"],
                q_row["quote_book_state"],
                q_row["quote_ts_utc"],
                q_row["natr_pct"],
                q_row["ssr_active"],
                q_row["shortable"],
                q_row["easy_to_borrow"],
                q_row["htb_borrow_bps"],
            ],
        )
        self._con.execute(
            """
            INSERT INTO subsecond_ignition_telemetry (
                event_id, symbol, track, symbol_quality_tier, ignition_state, side,
                as_of_utc, session, early_ignition_score, rvol_5s, dollar_vol_5s,
                ofi_norm_5s, trade_vol_imbalance_5s, one_sided_vol_ratio_5s,
                sweep_streak_5s, dominant_sweep_streak_5s, opposing_sweep_streak_5s,
                vpin, signed_vpin_flow, vwap_dist_bps, vwap_dist_sigma,
                chase_reject_reasons, mtf_agreement_status, lossless_profile_id,
                data_origin, paper_only, live_execution_enabled, order_eligible,
                semi_auto_confirmed
            ) VALUES (
                ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?,
                ?, ?, ?, ?
            )
            ON CONFLICT (event_id) DO NOTHING
            """,
            [
                signal.event_id,
                signal.symbol,
                signal.track,
                signal.symbol_quality_tier,
                signal.ignition_state,
                signal.side,
                signal.as_of_utc.astimezone(UTC),
                signal.session,
                signal.early_ignition_score,
                signal.rvol_5s,
                signal.dollar_vol_5s,
                signal.ofi_norm_5s,
                signal.trade_vol_imbalance_5s,
                signal.one_sided_vol_ratio_5s,
                signal.sweep_streak_5s,
                signal.dominant_sweep_streak_5s,
                signal.opposing_sweep_streak_5s,
                signal.vpin,
                signal.signed_vpin_flow,
                signal.vwap_dist_bps,
                signal.vwap_dist_sigma,
                ",".join(signal.chase_reject_reasons),
                signal.mtf_agreement.mtf_agreement_status,
                signal.lossless_profile.profile_id if signal.lossless_profile else None,
                data_origin,
                PAPER_ONLY,
                LIVE_EXECUTION_ENABLED,
                ORDER_ELIGIBLE,
                SEMI_AUTO_CONFIRMED,
            ],
        )

    def mirror_to_parquet(self, parquet_dir: Path) -> dict[str, Path]:
        """Atomically mirror all 3 compounding tables to Polars Parquet files."""
        parquet_dir.mkdir(parents=True, exist_ok=True)
        written: dict[str, Path] = {}
        for tbl in (
            "alert_events_canonical",
            "alert_entry_sip_quotes",
            "subsecond_ignition_telemetry",
        ):
            df = self._con.sql(f"SELECT * FROM {tbl}").pl()  # noqa: S608
            written[tbl] = _atomic_write_parquet(df, parquet_dir / f"{tbl}.parquet")
        return written


class GradedPostAlertOutcome(BaseModel):
    """Matured post-alert grade from Wave 30/32 monitor for compounding optimization."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    event_id: str = Field(min_length=1)
    symbol: str = Field(min_length=1)
    track: TrackName
    fired_at_utc: datetime
    matured_at_utc: datetime | None = None
    data_origin: DataOriginLabel = "LIVE_SIP_PROSPECTIVE"
    classification: Literal[
        "TRUE_EARLY_META_TREND",
        "EXTENDED_ENTRY_WINNER",
        "POST_INCENTIVE_CHASE_TRAP",
        "FALSE_ALARM_NOISE",
        "PENDING_OUTCOME",
    ]
    net_return_bps: float | None = None
    ignition_state: IgnitionDecisionState = "EARLY_TURNING_POINT_IGNITION"

    @field_validator("fired_at_utc")
    @classmethod
    def _val_fired_at(cls, value: datetime) -> datetime:
        utc_datetime_to_ns(value, field_name="GradedPostAlertOutcome.fired_at_utc")
        return value.astimezone(UTC)

    @field_validator("matured_at_utc")
    @classmethod
    def _val_matured_at(cls, value: datetime | None) -> datetime | None:
        if value is None:
            return None
        utc_datetime_to_ns(value, field_name="GradedPostAlertOutcome.matured_at_utc")
        return value.astimezone(UTC)

    @model_validator(mode="after")
    def _val_maturity_order(self) -> GradedPostAlertOutcome:
        if self.classification != "PENDING_OUTCOME":
            if self.matured_at_utc is None:
                raise ValueError(
                    "Non-pending GradedPostAlertOutcome requires non-null matured_at_utc"
                )
            if self.matured_at_utc < self.fired_at_utc:
                raise ValueError(
                    f"matured_at_utc ({self.matured_at_utc.isoformat()}) cannot precede "
                    f"fired_at_utc ({self.fired_at_utc.isoformat()})"
                )
        elif self.matured_at_utc is not None and self.matured_at_utc < self.fired_at_utc:
            raise ValueError("matured_at_utc cannot precede fired_at_utc")
        return self


class TrackCompoundingFeedback(BaseModel):
    """Per-track compounding optimization telemetry honoring ``mature_n >= 30`` floor."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    track: TrackName
    mature_n: int = Field(ge=0)
    pending_n: int = Field(ge=0)
    immature_at_decision_n: int = Field(default=0, ge=0)
    duplicate_events_excluded_n: int = Field(default=0, ge=0)
    excluded_origin_n: int = Field(default=0, ge=0)
    statistically_ready: bool
    true_early_meta_trend_count: int = Field(ge=0)
    extended_winner_count: int = Field(ge=0)
    post_incentive_chase_trap_count: int = Field(ge=0)
    false_alarm_noise_count: int = Field(ge=0)
    chase_rejected_counterfactual_count: int = Field(ge=0)
    true_early_precision: float | None = Field(default=None, ge=0.0, le=1.0)
    chase_trap_rate: float | None = Field(default=None, ge=0.0, le=1.0)
    false_alarm_rate: float | None = Field(default=None, ge=0.0, le=1.0)
    mean_net_return_bps: float | None = None
    recommended_action: CompoundingAction
    tuning_note: str


class CompoundingFeedbackReport(BaseModel):
    """Sealed per-track compounding feedback for Wave 30/32 fine-tuning loops."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal["tier0.w35-subsec-compounding-feedback.v1"] = (
        COMPOUNDING_FEEDBACK_SCHEMA
    )
    generated_at_utc: datetime
    allowed_data_origins: tuple[DataOriginLabel, ...]
    min_mature_n_floor: int = Field(default=MIN_STATISTICAL_MATURE_N, ge=30)
    by_track: dict[TrackName, TrackCompoundingFeedback]
    risk_kernel_sha256: str = Field(min_length=64, max_length=64)
    manifest_sha256: str = Field(min_length=64, max_length=64)
    paper_only: Literal[True] = PAPER_ONLY
    live_execution_enabled: Literal[False] = LIVE_EXECUTION_ENABLED
    order_eligible: Literal[False] = ORDER_ELIGIBLE
    semi_auto_confirmed: Literal[False] = SEMI_AUTO_CONFIRMED
    mac_broker_ports: Literal[0] = MAC_BROKER_PORTS


def build_compounding_tuning_feedback(
    outcomes: Sequence[GradedPostAlertOutcome],
    *,
    generated_at_utc: datetime,
    min_mature_n: int = MIN_STATISTICAL_MATURE_N,
    allowed_data_origins: frozenset[DataOriginLabel] = frozenset({"LIVE_SIP_PROSPECTIVE"}),
    risk_path: Path | None = None,
) -> CompoundingFeedbackReport:
    """Compute fail-closed compounding tuning guidance optimizing true early meta-trends.

    Causality & statistical hygiene guarantees:
    - Reuses ``tier0_sota.live.compounding_feedback._doc_is_as_of_eligible`` so ONLY outcomes
      whose ``fired_at_utc <= generated_at_utc`` AND ``matured_at_utc <= generated_at_utc``
      count toward ``mature_n`` (future-maturing rows are treated as immature/pending).
    - Deduplicates strictly by ``event_id`` (conflicting duplicate payloads raise fail-closed).
    - Isolates ``data_origin`` (defaults to ``LIVE_SIP_PROSPECTIVE`` so replay-origin rows
      never inflate live ``mature_n``).
    - Enforces ``min_mature_n >= 30`` so immature cohorts ALWAYS emit ``HOLD_INSUFFICIENT_SAMPLE``.
    """
    risk_sha = verify_risk_kernel_sha256(risk_path)
    gen_dt = generated_at_utc.astimezone(UTC)
    utc_datetime_to_ns(gen_dt, field_name="generated_at_utc")
    if (
        isinstance(min_mature_n, bool)
        or not isinstance(min_mature_n, int)
        or min_mature_n < MIN_STATISTICAL_MATURE_N
    ):
        raise IgnitionSafetyError(
            f"min_mature_n must be >= {MIN_STATISTICAL_MATURE_N}, got {min_mature_n!r}"
        )
    if not allowed_data_origins:
        raise IgnitionSafetyError("allowed_data_origins must be non-empty")

    seen_by_event_id: dict[str, GradedPostAlertOutcome] = {}
    dup_by_track: dict[TrackName, int] = defaultdict(int)
    excl_origin_by_track: dict[TrackName, int] = defaultdict(int)
    grouped: dict[TrackName, list[GradedPostAlertOutcome]] = defaultdict(list)

    for row in outcomes:
        if row.data_origin not in allowed_data_origins:
            excl_origin_by_track[row.track] += 1
            continue
        if row.fired_at_utc > gen_dt:
            # Future alert not yet fired at generated_at_utc — strictly invisible.
            continue
        prev = seen_by_event_id.get(row.event_id)
        if prev is not None:
            if (
                prev.symbol != row.symbol
                or prev.track != row.track
                or prev.classification != row.classification
                or prev.ignition_state != row.ignition_state
            ):
                raise IgnitionSafetyError(
                    f"Conflicting duplicate outcome for event_id={row.event_id!r}"
                )
            dup_by_track[row.track] += 1
            continue
        seen_by_event_id[row.event_id] = row
        grouped[row.track].append(row)

    by_track: dict[TrackName, TrackCompoundingFeedback] = {}
    for track in ALL_TRACKS:
        rows = grouped.get(track, [])
        fired_rows = [r for r in rows if r.ignition_state == "EARLY_TURNING_POINT_IGNITION"]
        chase_cf = sum(1 for r in rows if r.ignition_state == "POST_INCENTIVE_CHASE_REJECT")

        mature_rows: list[GradedPostAlertOutcome] = []
        pending_n = 0
        immature_at_decision_n = 0
        for r in fired_rows:
            if r.classification == "PENDING_OUTCOME" or r.matured_at_utc is None:
                pending_n += 1
                continue
            ts_doc = {
                "as_of_utc": r.fired_at_utc.isoformat(),
                "observed_at_utc": r.matured_at_utc.isoformat(),
            }
            if not _doc_is_as_of_eligible(ts_doc, gen_dt, require_ts=True):
                pending_n += 1
                immature_at_decision_n += 1
                continue
            mature_rows.append(r)
        mature_n = len(mature_rows)

        true_early = sum(1 for r in mature_rows if r.classification == "TRUE_EARLY_META_TREND")
        ext_win = sum(1 for r in mature_rows if r.classification == "EXTENDED_ENTRY_WINNER")
        chase_trap = sum(1 for r in mature_rows if r.classification == "POST_INCENTIVE_CHASE_TRAP")
        false_alarm = sum(1 for r in mature_rows if r.classification == "FALSE_ALARM_NOISE")

        rets = [
            r.net_return_bps
            for r in mature_rows
            if r.net_return_bps is not None and math.isfinite(r.net_return_bps)
        ]
        mean_ret = (sum(rets) / float(len(rets))) if rets else None

        ready = mature_n >= min_mature_n
        if mature_n > 0:
            precision: float | None = true_early / float(mature_n)
            chase_rate: float | None = chase_trap / float(mature_n)
            fa_rate: float | None = false_alarm / float(mature_n)
        else:
            precision = None
            chase_rate = None
            fa_rate = None

        if not ready:
            action: CompoundingAction = "HOLD_INSUFFICIENT_SAMPLE"
            note = f"mature_n={mature_n} < {min_mature_n}; hold thresholds fail-closed."
        elif chase_rate is not None and chase_rate >= 0.25:
            action = "TIGHTEN_ANTI_CHASE_CEILING"
            note = (
                f"chase_trap_rate={chase_rate:.3f} >= 0.25 across mature_n={mature_n}; "
                "tighten chase_max_vwap_sigma, chase_max_vwap_dist_pct, and prior_55s cap."
            )
        elif fa_rate is not None and fa_rate >= 0.35:
            action = "RAISE_ONE_SIDED_FLOW_FLOOR"
            note = (
                f"false_alarm_rate={fa_rate:.3f} >= 0.35 across mature_n={mature_n}; "
                "raise min_abs_ofi_norm_5s, min_sweep_streak_5s, and min_rvol_5s."
            )
        elif (
            precision is not None and precision >= 0.60 and mean_ret is not None and mean_ret > 0.0
        ):
            action = "KEEP_CALIBRATED_BASELINE"
            note = (
                f"true_early_precision={precision:.3f}, mean_net_return_bps={mean_ret:.2f} "
                f"across mature_n={mature_n}; retain current-seconds calibration."
            )
        else:
            action = "RAISE_ONE_SIDED_FLOW_FLOOR"
            note = (
                f"true_early_precision={precision or 0.0:.3f} below target across "
                f"mature_n={mature_n}; strengthen early turning-point selectivity."
            )

        by_track[track] = TrackCompoundingFeedback(
            track=track,
            mature_n=mature_n,
            pending_n=pending_n,
            immature_at_decision_n=immature_at_decision_n,
            duplicate_events_excluded_n=dup_by_track.get(track, 0),
            excluded_origin_n=excl_origin_by_track.get(track, 0),
            statistically_ready=ready,
            true_early_meta_trend_count=true_early,
            extended_winner_count=ext_win,
            post_incentive_chase_trap_count=chase_trap,
            false_alarm_noise_count=false_alarm,
            chase_rejected_counterfactual_count=chase_cf,
            true_early_precision=precision,
            chase_trap_rate=chase_rate,
            false_alarm_rate=fa_rate,
            mean_net_return_bps=mean_ret,
            recommended_action=action,
            tuning_note=note,
        )

    fb_draft = CompoundingFeedbackReport(
        generated_at_utc=gen_dt,
        allowed_data_origins=tuple(sorted(allowed_data_origins)),
        min_mature_n_floor=min_mature_n,
        by_track=by_track,
        risk_kernel_sha256=risk_sha,
        manifest_sha256="0" * 64,
    )
    return fb_draft.model_copy(
        update={"manifest_sha256": compute_manifest_sha256(fb_draft.model_dump(mode="json"))}
    )
