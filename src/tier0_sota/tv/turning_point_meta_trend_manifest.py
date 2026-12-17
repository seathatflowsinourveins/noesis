"""Pure-Upstream Turning-Point, One-Sided Pressure & Meta-Trend Manifest (Wave 48B / ADR-0055).

Strictly composes verified canonical modules and pinned upstream libraries with ZERO custom
indicator re-inventions:

- **Microstructure Turning-Point & Pressure Engine:** Delegates strictly to
  ``tier0_sota.tv.subsecond_ignition`` (causal Lee-Ready ``quote_ts_ns < trade_ts_ns``,
  Cont-Kukanov-Stoikov OFI 1s/5s/15s/60s, sweep streaks, volume-clock VPIN, ``river`` ADWIN,
  ``skchange`` PELT/CUSUM with explicit ``SkchangeBackendStatus``, `#468` early-RTH TOD Track 1/2
  routing, ``POST_INCENTIVE_CHASE_REJECT``, post-decision-only MTF agreement with
  ``delays_ignition=False``, and Polars/DuckDB rank parity ``< 1e-9``).
- **TradingView Official Upstream Surface:** Delegates strictly to
  ``tier0_sota.tv.tv_indicator_layout_manifest`` (``TradingView/ta/14``, ``STD;VWAP``,
  right-aligned ``Session Volume Profile (SVP)``, native ``STD;Volume``, sole lower
  ``STD;Volume%1Delta``, and static audit of the 141-LOC pure-upstream Pine v6 companion).
- **Schema Validation:** Validates input SIP trade/quote frames and emitted manifest tables via
  lazily imported pinned ``pandera.polars.DataFrameSchema`` (``pandera==0.36.0``, preserving
  ADR-0026 cold-import hygiene).
- **Scenario-to-Lossless-Order-Preset Routing:** Maps the 5 canonical market scenarios to
  advisory order presets quantized strictly through immutable ``src/tier0_sota/risk.py``
  (Rule-612 tick quantization & ``<= 2.00%`` capped stop; runtime SHA-256 verified fail-closed).

Governance invariants: ``paper_only=True``, ``live_execution_enabled=False``,
``semi_auto_confirmed=False``, ``order_eligible=False``, ``mac_broker_ports=0``, and
unconditional UTC + ``America/New_York`` sealed holdout exclusion (``2026-10-02..2026-10-15``).
"""

from __future__ import annotations

import json
import math
import os
import tempfile
from collections.abc import Sequence
from datetime import UTC, date, datetime
from decimal import Decimal
from functools import lru_cache
from pathlib import Path
from typing import Any, Final, Literal
from zoneinfo import ZoneInfo

import polars as pl
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from tier0_sota import risk as _risk
from tier0_sota.tv.subsecond_ignition import (
    TRACK_1_TECHNICAL_SECTOR_MID_LARGE,
    TRACK_2_SMALL_CAP_EARLY_EXTREME,
    ChaseStatus,
    MtfAgreement,
    SignalSide,
    SkchangeBackendStatus,
    SubSecondIgnitionConfig,
    SubSecondIgnitionSnapshot,
    TrackName,
    compute_rank_parity_max_abs_diff,
    evaluate_subsecond_ignition,
    rank_subsecond_ignition_duckdb,
    rank_subsecond_ignition_polars,
)
from tier0_sota.tv.tv_indicator_layout_manifest import (
    EXPECTED_RISK_KERNEL_SHA256,
    LIVE_EXECUTION_ENABLED,
    MAC_BROKER_PORTS,
    ORDER_ELIGIBLE,
    PAPER_ONLY,
    SEMI_AUTO_CONFIRMED,
    VERIFIED_UPSTREAM_LIBRARY_EXPORTS,
    build_tv_indicator_layout_manifest,
    verify_risk_kernel_sha256,
)

SCHEMA_VERSION: Final[Literal["tier0.tv-turning-point-meta-trend-manifest.v1"]] = (
    "tier0.tv-turning-point-meta-trend-manifest.v1"
)

SEALED_HOLDOUT_START_DATE: Final[date] = date(2026, 10, 2)
SEALED_HOLDOUT_END_DATE: Final[date] = date(2026, 10, 15)

_NS_PER_SEC: Final[int] = 1_000_000_000
_NY_TZ: Final[ZoneInfo] = ZoneInfo("America/New_York")
_OPEN_DRIVE_START_SECS: Final[int] = 9 * 3600 + 30 * 60
_OPEN_DRIVE_END_SECS: Final[int] = 10 * 3600 + 30 * 60
_RANK_PARITY_TOLERANCE: Final[float] = 1e-9

TurningPointRegime = Literal[
    "IGNITION_INFLECTION",
    "META_TREND_PRESSURE_UP",
    "META_TREND_PRESSURE_DOWN",
    "EXHAUSTION_REVERSAL_WARN",
    "POST_INCENTIVE_CHASE_REJECT",
    "NEUTRAL",
]

MarketScenarioId = Literal[
    "SCEN_T1_TECH_OPEN_DRIVE",
    "SCEN_T1_TECH_INTRADAY_TREND",
    "SCEN_T2_SMALLCAP_EARLY_IGNITION",
    "SCEN_T2_SMALLCAP_TURNING_POINT",
    "SCEN_POST_INCENTIVE_CHASE_REJECT",
]

PresetAction = Literal[
    "STAGE_ADVISORY_PRESET",
    "WATCH_ONLY_NO_ENTRY",
    "BLOCK_NO_ORDER",
]

MtfSizingTag = Literal["1.0x_FULL_AGREE", "0.5x_BASE_EARLY"]

VERIFIED_TA14_TURNING_POINT_EXPORTS: Final[tuple[str, ...]] = (
    "er",
    "kama",
    "kvo",
    "relativeVolume",
    "requestUpAndDownVolume",
    "requestVolumeDelta",
    "vStop2",
    "vzo",
    "williamsFractal",
)

OFFICIAL_TV_TURNING_POINT_STUDIES: Final[tuple[str, ...]] = (
    "STD;VWAP",
    "Session Volume Profile (SVP)",
    "STD;Volume",
    "STD;Volume%1Delta",
)


class SealedHoldoutFirewallError(ValueError):
    """Raised fail-closed whenever a timestamp intersects sealed holdout 2026-10-02..2026-10-15."""


def _ns_to_utc_datetime(ts_ns: int) -> datetime:
    if isinstance(ts_ns, bool) or not isinstance(ts_ns, int) or ts_ns <= 0:
        raise ValueError(f"ts_ns must be a positive non-bool integer, got {ts_ns!r}")
    secs, rem_ns = divmod(ts_ns, _NS_PER_SEC)
    return datetime.fromtimestamp(secs, tz=UTC).replace(microsecond=rem_ns // 1_000)


def is_in_sealed_holdout(ts_utc: datetime) -> bool:
    """Return True if ``ts_utc`` falls inside 2026-10-02..2026-10-15 in UTC or America/New_York."""
    if ts_utc.tzinfo is None or ts_utc.utcoffset() is None:
        raise ValueError("ts_utc must be timezone-aware for sealed holdout verification")
    d_utc = ts_utc.astimezone(UTC).date()
    d_et = ts_utc.astimezone(_NY_TZ).date()
    return (SEALED_HOLDOUT_START_DATE <= d_utc <= SEALED_HOLDOUT_END_DATE) or (
        SEALED_HOLDOUT_START_DATE <= d_et <= SEALED_HOLDOUT_END_DATE
    )


def assert_not_in_sealed_holdout_ns(ts_ns: int, *, label: str = "ts_ns") -> datetime:
    """Validate ``ts_ns`` is outside sealed holdout in both UTC and ET, returning UTC datetime."""
    dt_utc = _ns_to_utc_datetime(ts_ns)
    if is_in_sealed_holdout(dt_utc):
        d_utc = dt_utc.astimezone(UTC).date().isoformat()
        d_et = dt_utc.astimezone(_NY_TZ).date().isoformat()
        raise SealedHoldoutFirewallError(
            f"Sealed holdout firewall violation on {label}: UTC={d_utc} ET={d_et} "
            f"intersects {SEALED_HOLDOUT_START_DATE.isoformat()}.."
            f"{SEALED_HOLDOUT_END_DATE.isoformat()}"
        )
    return dt_utc


def _assert_frame_timestamps_not_in_holdout(df: pl.DataFrame, *, label: str) -> None:
    if df.is_empty() or "ts_ns" not in df.columns:
        return
    ts_col = df["ts_ns"]
    for raw_ts in ts_col.to_list():
        assert_not_in_sealed_holdout_ns(int(raw_ts), label=label)


@lru_cache(maxsize=1)
def _sip_trades_pandera_schema() -> Any:
    """Lazily build Pandera Polars schema for SIP trades (ADR-0026 cold-import safe)."""
    import pandera.polars as pa

    return pa.DataFrameSchema(
        {
            "ts_ns": pa.Column(pl.Int64, checks=pa.Check.gt(0), nullable=False),
            "price": pa.Column(nullable=False),
            "size": pa.Column(nullable=False),
        },
        strict=False,
    )


@lru_cache(maxsize=1)
def _nbbo_quotes_pandera_schema() -> Any:
    """Lazily build Pandera Polars schema for NBBO quotes (ADR-0026 cold-import safe)."""
    import pandera.polars as pa

    return pa.DataFrameSchema(
        {
            "ts_ns": pa.Column(pl.Int64, checks=pa.Check.gt(0), nullable=False),
            "bid": pa.Column(nullable=False),
            "ask": pa.Column(nullable=False),
            "bid_size": pa.Column(nullable=False),
            "ask_size": pa.Column(nullable=False),
        },
        strict=False,
    )


@lru_cache(maxsize=1)
def _manifest_entries_pandera_schema() -> Any:
    """Lazily build Pandera Polars schema for emitted turning-point manifest rows."""
    import pandera.polars as pa

    return pa.DataFrameSchema(
        {
            "symbol": pa.Column(pl.String, nullable=False),
            "rank": pa.Column(pl.Int64, checks=pa.Check.ge(1), nullable=False),
            "track": pa.Column(
                pl.String,
                checks=pa.Check.isin(
                    [TRACK_1_TECHNICAL_SECTOR_MID_LARGE, TRACK_2_SMALL_CAP_EARLY_EXTREME]
                ),
                nullable=False,
            ),
            "turning_point_regime": pa.Column(
                pl.String,
                checks=pa.Check.isin(
                    [
                        "IGNITION_INFLECTION",
                        "META_TREND_PRESSURE_UP",
                        "META_TREND_PRESSURE_DOWN",
                        "EXHAUSTION_REVERSAL_WARN",
                        "POST_INCENTIVE_CHASE_REJECT",
                        "NEUTRAL",
                    ]
                ),
                nullable=False,
            ),
            "scenario_id": pa.Column(
                pl.String,
                checks=pa.Check.isin(
                    [
                        "SCEN_T1_TECH_OPEN_DRIVE",
                        "SCEN_T1_TECH_INTRADAY_TREND",
                        "SCEN_T2_SMALLCAP_EARLY_IGNITION",
                        "SCEN_T2_SMALLCAP_TURNING_POINT",
                        "SCEN_POST_INCENTIVE_CHASE_REJECT",
                    ]
                ),
                nullable=False,
            ),
            "one_sided_pressure": pa.Column(
                pl.Float64,
                checks=[pa.Check.ge(-1.0), pa.Check.le(1.0)],
                nullable=False,
            ),
            "pressure_dominance_ratio": pa.Column(
                pl.Float64,
                checks=[pa.Check.ge(0.0), pa.Check.le(1.0)],
                nullable=False,
            ),
            "ofi_norm_5s": pa.Column(
                pl.Float64,
                checks=[pa.Check.ge(-1.0), pa.Check.le(1.0)],
                nullable=False,
            ),
            "vpin": pa.Column(
                pl.Float64,
                checks=[pa.Check.ge(0.0), pa.Check.le(1.0)],
                nullable=False,
            ),
            "mtf_delays_ignition": pa.Column(pl.Boolean, checks=pa.Check.eq(False), nullable=False),
            "paper_only": pa.Column(pl.Boolean, checks=pa.Check.eq(True), nullable=False),
            "order_eligible": pa.Column(pl.Boolean, checks=pa.Check.eq(False), nullable=False),
            "semi_auto_confirmed": pa.Column(pl.Boolean, checks=pa.Check.eq(False), nullable=False),
        },
        strict=False,
    )


def validate_sip_inputs_pandera(
    trades: pl.DataFrame,
    quotes: pl.DataFrame,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Validate SIP trades and NBBO quotes via pinned Pandera Polars (fail closed)."""
    from pandera.errors import SchemaError, SchemaErrors

    try:
        v_trades = _sip_trades_pandera_schema().validate(trades)
    except (SchemaError, SchemaErrors) as exc:
        raise ValueError(f"Pandera SIP trades schema validation failed: {exc}") from exc
    try:
        v_quotes = _nbbo_quotes_pandera_schema().validate(quotes)
    except (SchemaError, SchemaErrors) as exc:
        raise ValueError(f"Pandera NBBO quotes schema validation failed: {exc}") from exc
    return v_trades, v_quotes


class TurningPointSymbolInput(BaseModel):
    """Per-symbol point-in-time SIP/NBBO input routed into the turning-point manifest builder."""

    model_config = ConfigDict(arbitrary_types_allowed=True, extra="forbid", frozen=True)

    symbol: str = Field(min_length=1, max_length=32)
    trades: pl.DataFrame
    quotes: pl.DataFrame
    as_of_ns: int = Field(gt=0)
    baseline_5s_volume: float = Field(gt=0.0)
    session_dollar_vol: float | None = Field(default=None, ge=0.0)
    adv_dollar_vol: float | None = Field(default=None, ge=0.0)
    daily_change_pct: float = 0.0
    vwap_z: float | None = None
    session: str = "RTH"
    mtf_direction: int | None = None
    adverse_selection_watch: bool = False
    borrow_restricted: bool = False
    ssr_active: bool = False

    @field_validator("symbol")
    @classmethod
    def _clean_symbol(cls, value: str) -> str:
        cleaned = value.strip().upper()
        if not cleaned:
            raise ValueError("symbol must be non-empty")
        return cleaned

    @field_validator("daily_change_pct", "baseline_5s_volume")
    @classmethod
    def _finite_required(cls, value: float) -> float:
        if not math.isfinite(value):
            raise ValueError(f"Numeric field must be finite, got {value!r}")
        return value

    @field_validator("vwap_z", "session_dollar_vol", "adv_dollar_vol")
    @classmethod
    def _finite_optional(cls, value: float | None) -> float | None:
        if value is not None and not math.isfinite(value):
            raise ValueError(f"Optional numeric field must be finite, got {value!r}")
        return value


class OneSidedPressureMetrics(BaseModel):
    """One-sided order-flow pressure telemetry derived from ``SubSecondIgnitionSnapshot``."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    dominant_side: Literal["BUY", "SELL", "BALANCED"]
    one_sided_pressure: float = Field(ge=-1.0, le=1.0)
    pressure_dominance_ratio: float = Field(ge=0.0, le=1.0)
    ofi_1s: float
    ofi_5s: float
    ofi_15s: float
    ofi_60s: float
    ofi_norm_5s: float = Field(ge=-1.0, le=1.0)
    ofi_acceleration_1s_vs_5s: float
    max_buy_sweep_streak: int = Field(ge=0)
    max_sell_sweep_streak: int = Field(ge=0)
    sweep_asymmetry: int
    rvol_5s: float = Field(ge=0.0)
    dollar_vol_5s: float = Field(ge=0.0)
    volume_burst_ratio_5s_vs_60s: float = Field(ge=0.0)
    vpin: float = Field(ge=0.0, le=1.0)
    river_adwin_changepoint: bool
    skchange_regime_break: bool
    changepoint_confirmed: bool
    skchange_backend_status: SkchangeBackendStatus
    skchange_backend_detail: str | None = None


class PostDecisionMtfTelemetry(BaseModel):
    """Strictly post-decision-only MTF agreement & sizing tag (NEVER gates or delays ignition)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    mtf_agreement: MtfAgreement
    mtf_delays_ignition: Literal[False] = False
    mtf_sizing_tag: MtfSizingTag


class ScenarioOrderPresetRule(BaseModel):
    """Static scenario-to-lossless-order-preset routing table entry bounded by immutable risk.py."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    scenario_id: MarketScenarioId
    track: TrackName | Literal["ANY_TRACK"]
    trigger_summary: str = Field(min_length=1)
    preset_id: str = Field(min_length=1)
    execution_style: str = Field(min_length=1)
    passive_midpoint_allowed: bool
    breakeven_mode: Literal["B0", "NONE"]
    initial_stop_cap_pct: Decimal
    time_stop_sec: int = Field(ge=0)
    maker_rebate_assumed: Literal[False] = False
    paper_only: Literal[True] = PAPER_ONLY
    live_execution_enabled: Literal[False] = LIVE_EXECUTION_ENABLED
    semi_auto_confirmed: Literal[False] = SEMI_AUTO_CONFIRMED
    order_eligible: Literal[False] = ORDER_ELIGIBLE

    @model_validator(mode="after")
    def _enforce_risk_cap_and_track1_lock(self) -> ScenarioOrderPresetRule:
        if self.initial_stop_cap_pct < Decimal("0") or (
            self.initial_stop_cap_pct > _risk.MAX_STOP_LOSS_PCT
        ):
            raise ValueError(
                f"initial_stop_cap_pct={self.initial_stop_cap_pct} violates immutable "
                f"risk.MAX_STOP_LOSS_PCT={_risk.MAX_STOP_LOSS_PCT}"
            )
        if self.track == TRACK_1_TECHNICAL_SECTOR_MID_LARGE and self.passive_midpoint_allowed:
            raise ValueError("Track 1 must remain aggressive-only (passive_midpoint_allowed=False)")
        return self


class ScenarioOrderPresetRoute(BaseModel):
    """Per-symbol resolved lossless order-preset route quantized strictly via immutable risk.py."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    scenario_id: MarketScenarioId
    action: PresetAction
    preset_id: str = Field(min_length=1)
    execution_style: str = Field(min_length=1)
    passive_midpoint_allowed: bool
    breakeven_mode: Literal["B0", "NONE"]
    initial_stop_cap_pct: Decimal
    time_stop_sec: int = Field(ge=0)
    entry_price_ref: Decimal | None = None
    rule612_stop_price: Decimal | None = None
    stop_distance_pct: Decimal | None = None
    maker_rebate_assumed: Literal[False] = False
    paper_only: Literal[True] = PAPER_ONLY
    live_execution_enabled: Literal[False] = LIVE_EXECUTION_ENABLED
    semi_auto_confirmed: Literal[False] = SEMI_AUTO_CONFIRMED
    order_eligible: Literal[False] = ORDER_ELIGIBLE
    mac_broker_ports: Literal[0] = MAC_BROKER_PORTS

    @model_validator(mode="after")
    def _enforce_route_safety(self) -> ScenarioOrderPresetRoute:
        if self.action != "STAGE_ADVISORY_PRESET" and (
            self.entry_price_ref is not None or self.rule612_stop_price is not None
        ):
            raise ValueError(f"Non-staged action {self.action!r} must have null entry/stop prices")
        if self.action == "STAGE_ADVISORY_PRESET":
            if (
                self.entry_price_ref is None
                or self.rule612_stop_price is None
                or self.stop_distance_pct is None
            ):
                raise ValueError("STAGE_ADVISORY_PRESET requires quantized entry/stop prices")
            if self.entry_price_ref <= Decimal("0") or self.rule612_stop_price <= Decimal("0"):
                raise ValueError("Quantized entry and stop prices must be strictly positive")
            exact_ratio = abs(self.entry_price_ref - self.rule612_stop_price) / self.entry_price_ref
            if exact_ratio > _risk.MAX_STOP_LOSS_PCT:
                raise ValueError(
                    f"Exact Rule-612 stop ratio {exact_ratio} exceeds "
                    f"risk.MAX_STOP_LOSS_PCT={_risk.MAX_STOP_LOSS_PCT}"
                )
        return self


class TvUpstreamTurningPointSurface(BaseModel):
    """Verified pure-upstream TradingView Pine v6 + official built-in turning-point surface."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    companion_script_path: str
    companion_sha256: str = Field(min_length=64, max_length=64)
    companion_loc: int = Field(gt=0, le=150)
    companion_plot_slots: int = Field(gt=0, le=16)
    companion_alertcondition_count: int = Field(ge=1)
    companion_passes_v2_contract: bool
    clean_status_line: bool
    mtf_delays_ignition: Literal[False] = False
    min_price_pane_height_pct: Literal[65] = 65
    max_lower_subpanes: Literal[1] = 1
    official_panes: tuple[str, ...] = OFFICIAL_TV_TURNING_POINT_STUDIES
    admitted_pine_libraries: tuple[str, ...]
    verified_ta14_turning_point_exports: tuple[str, ...] = VERIFIED_TA14_TURNING_POINT_EXPORTS
    pine_request_up_down_volume_audit: str


class TurningPointManifestEntry(BaseModel):
    """Single symbol turning-point, one-sided pressure, MTF telemetry & lossless preset entry."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    rank: int = Field(ge=1)
    composite_score: float
    symbol: str = Field(min_length=1, max_length=32)
    as_of_ns: int = Field(gt=0)
    as_of_utc: str = Field(min_length=1)
    session: str
    track: TrackName
    rth_elapsed_fraction: float = Field(gt=0.0, le=1.0)
    last_price: float = Field(ge=0.0)
    spread_bps: float | None = None
    daily_change_pct: float
    vwap_z: float | None = None
    signal_side: SignalSide
    ignition_fired: bool
    chase_status: ChaseStatus
    chase_reason: str | None = None
    turning_point_regime: TurningPointRegime
    regime_reason_codes: tuple[str, ...]
    pressure: OneSidedPressureMetrics
    mtf: PostDecisionMtfTelemetry
    preset_route: ScenarioOrderPresetRoute
    borrow_restricted: bool = False
    ssr_active: bool = False
    paper_only: Literal[True] = PAPER_ONLY
    live_execution_enabled: Literal[False] = LIVE_EXECUTION_ENABLED
    semi_auto_confirmed: Literal[False] = SEMI_AUTO_CONFIRMED
    order_eligible: Literal[False] = ORDER_ELIGIBLE
    mac_broker_ports: Literal[0] = MAC_BROKER_PORTS


class TurningPointMetaTrendManifest(BaseModel):
    """Top-level Wave 48B pure-upstream turning-point & meta-trend pressure manifest."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal["tier0.tv-turning-point-meta-trend-manifest.v1"] = SCHEMA_VERSION
    generated_at_utc: str = Field(min_length=1)
    risk_kernel_sha256: str = EXPECTED_RISK_KERNEL_SHA256
    pandera_schema_validated: Literal[True] = True
    holdout_rows_opened: Literal[0] = 0
    mtf_delays_ignition: Literal[False] = False
    polars_duckdb_rank_parity_max_abs_diff: float = Field(ge=0.0)
    tv_surface: TvUpstreamTurningPointSurface
    scenario_preset_routing_table: tuple[ScenarioOrderPresetRule, ...]
    entries: tuple[TurningPointManifestEntry, ...]
    regime_counts: dict[str, int]
    scenario_counts: dict[str, int]
    paper_only: Literal[True] = PAPER_ONLY
    live_execution_enabled: Literal[False] = LIVE_EXECUTION_ENABLED
    semi_auto_confirmed: Literal[False] = SEMI_AUTO_CONFIRMED
    order_eligible: Literal[False] = ORDER_ELIGIBLE
    mac_broker_ports: Literal[0] = MAC_BROKER_PORTS


def get_scenario_preset_routing_table() -> tuple[ScenarioOrderPresetRule, ...]:
    """Return the canonical 5-scenario lossless order-preset routing table."""
    return (
        ScenarioOrderPresetRule(
            scenario_id="SCEN_T1_TECH_OPEN_DRIVE",
            track=TRACK_1_TECHNICAL_SECTOR_MID_LARGE,
            trigger_summary="Track 1 (>=$10, >=$15M TOD-normalized $vol, <=18bp) 09:30-10:30 ET",
            preset_id="TV_PRESET_1_RTH_TRACK1_OPEN_DRIVE",
            execution_style="E0_MKT_COLLARED_STOP_MARKET",
            passive_midpoint_allowed=False,
            breakeven_mode="B0",
            initial_stop_cap_pct=Decimal("0.0150"),
            time_stop_sec=900,
        ),
        ScenarioOrderPresetRule(
            scenario_id="SCEN_T1_TECH_INTRADAY_TREND",
            track=TRACK_1_TECHNICAL_SECTOR_MID_LARGE,
            trigger_summary="Track 1 (>=$10, >=$15M TOD-normalized $vol, <=18bp) 10:30-16:00/Ext",
            preset_id="TV_PRESET_1_RTH_TRACK1_TREND",
            execution_style="E0_MKT_COLLARED_STOP_MARKET",
            passive_midpoint_allowed=False,
            breakeven_mode="B0",
            initial_stop_cap_pct=_risk.MAX_STOP_LOSS_PCT,
            time_stop_sec=1800,
        ),
        ScenarioOrderPresetRule(
            scenario_id="SCEN_T2_SMALLCAP_TURNING_POINT",
            track=TRACK_2_SMALL_CAP_EARLY_EXTREME,
            trigger_summary=(
                "Track 2 (<$10 or thin/wide) IGNITION_INFLECTION confirmed by river ADWIN / "
                "skchange PELT-CUSUM + one-sided OFI/sweep pressure"
            ),
            preset_id="TV_PRESET_2_TRACK2_TURNING_POINT_E2_SHADOW",
            execution_style="E2_MID_15S_SHADOW_OR_STOP_LIMIT_50BP",
            passive_midpoint_allowed=True,
            breakeven_mode="B0",
            initial_stop_cap_pct=_risk.MAX_STOP_LOSS_PCT,
            time_stop_sec=900,
        ),
        ScenarioOrderPresetRule(
            scenario_id="SCEN_T2_SMALLCAP_EARLY_IGNITION",
            track=TRACK_2_SMALL_CAP_EARLY_EXTREME,
            trigger_summary="Track 2 (<$10 or thin/wide) early ignition without chase rejection",
            preset_id="TV_PRESET_2_RTH_TRACK2_EARLY_IGNITION",
            execution_style="TV_NATIVE_STOP_LIMIT_50BP",
            passive_midpoint_allowed=True,
            breakeven_mode="B0",
            initial_stop_cap_pct=_risk.MAX_STOP_LOSS_PCT,
            time_stop_sec=900,
        ),
        ScenarioOrderPresetRule(
            scenario_id="SCEN_POST_INCENTIVE_CHASE_REJECT",
            track="ANY_TRACK",
            trigger_summary="Over-extended VWAP-z or daily-% chase rejection (counterfactual)",
            preset_id="BLOCKED_POST_INCENTIVE_CHASE",
            execution_style="NONE_BLOCKED",
            passive_midpoint_allowed=False,
            breakeven_mode="NONE",
            initial_stop_cap_pct=Decimal("0"),
            time_stop_sec=0,
        ),
    )


def build_one_sided_pressure_metrics(
    snapshot: SubSecondIgnitionSnapshot,
) -> OneSidedPressureMetrics:
    """Project canonical ``SubSecondIgnitionSnapshot`` fields into one-sided pressure metrics."""
    press = max(-1.0, min(1.0, float(snapshot.one_sided_pressure)))
    dominant_side: Literal["BUY", "SELL", "BALANCED"] = (
        "BUY" if press > 0.05 else ("SELL" if press < -0.05 else "BALANCED")
    )
    ofi_accel = round(float(snapshot.ofi_1s) - (float(snapshot.ofi_5s) / 5.0), 6)
    return OneSidedPressureMetrics(
        dominant_side=dominant_side,
        one_sided_pressure=round(press, 6),
        pressure_dominance_ratio=round(abs(press), 6),
        ofi_1s=round(float(snapshot.ofi_1s), 6),
        ofi_5s=round(float(snapshot.ofi_5s), 6),
        ofi_15s=round(float(snapshot.ofi_15s), 6),
        ofi_60s=round(float(snapshot.ofi_60s), 6),
        ofi_norm_5s=round(max(-1.0, min(1.0, float(snapshot.ofi_norm_5s))), 6),
        ofi_acceleration_1s_vs_5s=ofi_accel,
        max_buy_sweep_streak=snapshot.max_buy_sweep_streak,
        max_sell_sweep_streak=snapshot.max_sell_sweep_streak,
        sweep_asymmetry=snapshot.max_buy_sweep_streak - snapshot.max_sell_sweep_streak,
        rvol_5s=round(max(0.0, float(snapshot.rvol_5s)), 6),
        dollar_vol_5s=round(max(0.0, float(snapshot.dollar_vol_5s)), 6),
        volume_burst_ratio_5s_vs_60s=round(
            max(0.0, float(snapshot.volume_burst_ratio_5s_vs_60s)), 6
        ),
        vpin=round(max(0.0, min(1.0, float(snapshot.vpin))), 6),
        river_adwin_changepoint=snapshot.river_adwin_changepoint,
        skchange_regime_break=snapshot.skchange_regime_break,
        changepoint_confirmed=bool(
            snapshot.river_adwin_changepoint or snapshot.skchange_regime_break
        ),
        skchange_backend_status=snapshot.skchange_backend_status,
        skchange_backend_detail=snapshot.skchange_backend_detail,
    )


def classify_turning_point_regime(
    snapshot: SubSecondIgnitionSnapshot,
    *,
    exhaustion_vwap_z_warn: float = 1.75,
    exhaustion_vpin_warn: float = 0.75,
) -> tuple[TurningPointRegime, tuple[str, ...]]:
    """Classify ``SubSecondIgnitionSnapshot`` into a fail-closed ``TurningPointRegime``."""
    if not math.isfinite(exhaustion_vwap_z_warn) or exhaustion_vwap_z_warn <= 0.0:
        raise ValueError(f"exhaustion_vwap_z_warn must be finite > 0, got {exhaustion_vwap_z_warn}")
    if not math.isfinite(exhaustion_vpin_warn) or not (0.0 < exhaustion_vpin_warn <= 1.0):
        raise ValueError(
            f"exhaustion_vpin_warn must be finite in (0, 1], got {exhaustion_vpin_warn}"
        )

    reasons: list[str] = []
    cp_confirmed = bool(snapshot.river_adwin_changepoint or snapshot.skchange_regime_break)
    if snapshot.river_adwin_changepoint:
        reasons.append("RIVER_ADWIN_CHANGEPOINT")
    if snapshot.skchange_regime_break:
        reasons.append("SKCHANGE_REGIME_BREAK")
    reasons.append(f"SKCHANGE_STATUS_{snapshot.skchange_backend_status}")

    if snapshot.chase_status == "POST_INCENTIVE_CHASE_REJECT" or snapshot.chase_reason is not None:
        reasons.append("POST_INCENTIVE_CHASE_CEILING_BREACH")
        return "POST_INCENTIVE_CHASE_REJECT", tuple(reasons)

    vz = snapshot.vwap_z
    stretched_vwap = vz is not None and math.isfinite(vz) and abs(vz) >= exhaustion_vwap_z_warn
    opposing_pressure = (
        vz is not None
        and math.isfinite(vz)
        and (
            (vz > 0.0 and snapshot.one_sided_pressure < -0.25)
            or (vz < 0.0 and snapshot.one_sided_pressure > 0.25)
        )
    )
    if stretched_vwap and (
        snapshot.vpin >= exhaustion_vpin_warn or (cp_confirmed and opposing_pressure)
    ):
        reasons.append("STRETCHED_VWAP_Z_EXHAUSTION_REVERSAL")
        return "EXHAUSTION_REVERSAL_WARN", tuple(reasons)

    if snapshot.ignition_fired:
        if cp_confirmed:
            reasons.append(f"EARLY_IGNITION_{snapshot.signal_side}_CHANGEPOINT_CONFIRMED")
            return "IGNITION_INFLECTION", tuple(reasons)
        if snapshot.signal_side == "LONG":
            reasons.append("ONE_SIDED_BUY_PRESSURE_IGNITION")
            return "META_TREND_PRESSURE_UP", tuple(reasons)
        if snapshot.signal_side == "SHORT":
            reasons.append("ONE_SIDED_SELL_PRESSURE_IGNITION")
            return "META_TREND_PRESSURE_DOWN", tuple(reasons)

    reasons.append("NO_CONFIRMED_IGNITION_OR_EXHAUSTION")
    return "NEUTRAL", tuple(reasons)


def _is_rth_open_drive_et(as_of_ns: int, *, session: str) -> bool:
    if session.strip().upper() != "RTH":
        return False
    dt_et = _ns_to_utc_datetime(as_of_ns).astimezone(_NY_TZ)
    if dt_et.weekday() >= 5:
        return False
    secs = dt_et.hour * 3600 + dt_et.minute * 60 + dt_et.second
    return _OPEN_DRIVE_START_SECS <= secs < _OPEN_DRIVE_END_SECS


def resolve_scenario_order_preset_route(
    snapshot: SubSecondIgnitionSnapshot,
    regime: TurningPointRegime,
) -> ScenarioOrderPresetRoute:
    """Resolve scenario & immutable Rule-612 stop-quantized lossless order preset route."""
    rules_by_id = {rule.scenario_id: rule for rule in get_scenario_preset_routing_table()}

    if regime == "POST_INCENTIVE_CHASE_REJECT":
        rule = rules_by_id["SCEN_POST_INCENTIVE_CHASE_REJECT"]
        return ScenarioOrderPresetRoute(
            scenario_id=rule.scenario_id,
            action="BLOCK_NO_ORDER",
            preset_id=rule.preset_id,
            execution_style=rule.execution_style,
            passive_midpoint_allowed=False,
            breakeven_mode="NONE",
            initial_stop_cap_pct=Decimal("0"),
            time_stop_sec=0,
        )

    if snapshot.track == TRACK_1_TECHNICAL_SECTOR_MID_LARGE:
        scen_id: MarketScenarioId = (
            "SCEN_T1_TECH_OPEN_DRIVE"
            if _is_rth_open_drive_et(snapshot.as_of_ns, session=snapshot.session)
            else "SCEN_T1_TECH_INTRADAY_TREND"
        )
    elif regime == "IGNITION_INFLECTION":
        scen_id = "SCEN_T2_SMALLCAP_TURNING_POINT"
    else:
        scen_id = "SCEN_T2_SMALLCAP_EARLY_IGNITION"

    rule = rules_by_id[scen_id]
    exec_style = rule.execution_style
    if (
        snapshot.track == TRACK_1_TECHNICAL_SECTOR_MID_LARGE
        and snapshot.session.strip().upper() != "RTH"
    ):
        exec_style = "TV_NATIVE_STOP_LIMIT_35BP"

    actionable_regime = regime in (
        "IGNITION_INFLECTION",
        "META_TREND_PRESSURE_UP",
        "META_TREND_PRESSURE_DOWN",
    )
    if (
        not actionable_regime
        or snapshot.signal_side == "NONE"
        or not math.isfinite(snapshot.last_price)
        or snapshot.last_price <= 0.0
    ):
        return ScenarioOrderPresetRoute(
            scenario_id=rule.scenario_id,
            action="WATCH_ONLY_NO_ENTRY",
            preset_id=rule.preset_id,
            execution_style=exec_style,
            passive_midpoint_allowed=rule.passive_midpoint_allowed,
            breakeven_mode=rule.breakeven_mode,
            initial_stop_cap_pct=rule.initial_stop_cap_pct,
            time_stop_sec=rule.time_stop_sec,
        )

    side: Literal["LONG", "SHORT"] = "LONG" if snapshot.signal_side == "LONG" else "SHORT"
    raw_entry = Decimal(str(snapshot.last_price))
    entry_ref = _risk.quantize_rule_612(raw_entry, side=side, is_stop=False)
    if entry_ref <= Decimal("0"):
        raise ValueError(
            f"Rule-612 quantized entry_price_ref must be strictly positive, got {entry_ref!r}"
        )
    stop_px = _risk.compute_capped_stop_price(
        entry_ref,
        side,
        max_loss_pct=rule.initial_stop_cap_pct,
    )
    stop_dist_pct = (abs(entry_ref - stop_px) / entry_ref).quantize(Decimal("0.000001"))

    return ScenarioOrderPresetRoute(
        scenario_id=rule.scenario_id,
        action="STAGE_ADVISORY_PRESET",
        preset_id=rule.preset_id,
        execution_style=exec_style,
        passive_midpoint_allowed=rule.passive_midpoint_allowed,
        breakeven_mode=rule.breakeven_mode,
        initial_stop_cap_pct=rule.initial_stop_cap_pct,
        time_stop_sec=rule.time_stop_sec,
        entry_price_ref=entry_ref,
        rule612_stop_price=stop_px,
        stop_distance_pct=stop_dist_pct,
    )


def build_tv_upstream_turning_point_surface(
    repo_root: Path | None = None,
) -> TvUpstreamTurningPointSurface:
    """Audit and bind the live pure-upstream TradingView Pine v6 + ta/14 surface."""
    layout_manifest = build_tv_indicator_layout_manifest(repo_root=repo_root)
    ta14_exports = VERIFIED_UPSTREAM_LIBRARY_EXPORTS["TradingView/ta/14"]
    missing_exports = [e for e in VERIFIED_TA14_TURNING_POINT_EXPORTS if e not in ta14_exports]
    if missing_exports:
        raise ValueError(
            f"Turning-point exports missing from verified TradingView/ta/14 registry: "
            f"{missing_exports}"
        )
    v2 = layout_manifest.v2_companion_audit
    return TvUpstreamTurningPointSurface(
        companion_script_path=v2.script_path,
        companion_sha256=v2.script_sha256,
        companion_loc=v2.loc,
        companion_plot_slots=v2.plot_slots,
        companion_alertcondition_count=v2.alertcondition_count,
        companion_passes_v2_contract=v2.passes_v2_contract,
        clean_status_line=v2.clean_status_line,
        mtf_delays_ignition=False,
        admitted_pine_libraries=tuple(
            e.library_id for e in layout_manifest.actual_admitted_on_main
        ),
        pine_request_up_down_volume_audit=(
            "Empirical pinescript-mcp==0.7.7 audit (413 Pine v6 built-ins): "
            "requestUpAndDownVolume is NOT a core ta.* built-in; it is an official "
            "TradingView/ta/14 library export (wrapping request.security_lower_tf). "
            "Companion stays at 141 LOC (13/16 slots, 3 alertconditions) using "
            "tvta.requestVolumeDelta + native Pane 1 STD;Volume%1Delta to avoid doubling "
            "intrabar LTF request budget or adding visual clutter."
        ),
    )


def manifest_entries_to_polars(manifest: TurningPointMetaTrendManifest) -> pl.DataFrame:
    """Convert manifest entries to a Pandera-validated Polars DataFrame."""
    from pandera.errors import SchemaError, SchemaErrors

    schema: dict[str, Any] = {
        "symbol": pl.String,
        "rank": pl.Int64,
        "composite_score": pl.Float64,
        "track": pl.String,
        "turning_point_regime": pl.String,
        "scenario_id": pl.String,
        "action": pl.String,
        "preset_id": pl.String,
        "one_sided_pressure": pl.Float64,
        "pressure_dominance_ratio": pl.Float64,
        "ofi_norm_5s": pl.Float64,
        "vpin": pl.Float64,
        "changepoint_confirmed": pl.Boolean,
        "skchange_backend_status": pl.String,
        "mtf_agreement": pl.String,
        "mtf_delays_ignition": pl.Boolean,
        "paper_only": pl.Boolean,
        "order_eligible": pl.Boolean,
        "semi_auto_confirmed": pl.Boolean,
    }
    rows = [
        {
            "symbol": e.symbol,
            "rank": e.rank,
            "composite_score": e.composite_score,
            "track": e.track,
            "turning_point_regime": e.turning_point_regime,
            "scenario_id": e.preset_route.scenario_id,
            "action": e.preset_route.action,
            "preset_id": e.preset_route.preset_id,
            "one_sided_pressure": e.pressure.one_sided_pressure,
            "pressure_dominance_ratio": e.pressure.pressure_dominance_ratio,
            "ofi_norm_5s": e.pressure.ofi_norm_5s,
            "vpin": e.pressure.vpin,
            "changepoint_confirmed": e.pressure.changepoint_confirmed,
            "skchange_backend_status": e.pressure.skchange_backend_status,
            "mtf_agreement": e.mtf.mtf_agreement,
            "mtf_delays_ignition": e.mtf.mtf_delays_ignition,
            "paper_only": e.paper_only,
            "order_eligible": e.order_eligible,
            "semi_auto_confirmed": e.semi_auto_confirmed,
        }
        for e in manifest.entries
    ]
    df = pl.DataFrame(rows, schema=schema) if rows else pl.DataFrame(schema=schema)
    try:
        validated: pl.DataFrame = _manifest_entries_pandera_schema().validate(df)
    except (SchemaError, SchemaErrors) as exc:
        raise ValueError(f"Pandera turning-point manifest table validation failed: {exc}") from exc
    return validated


def _utc_datetime_to_ns(dt: datetime) -> int:
    dt_utc = dt.astimezone(UTC)
    epoch = datetime(1970, 1, 1, tzinfo=UTC)
    delta = dt_utc - epoch
    return (delta.days * 86_400 + delta.seconds) * 1_000_000_000 + delta.microseconds * 1_000


def _assert_frame_symbol_matches(df: pl.DataFrame, *, expected_symbol: str, label: str) -> None:
    """Fail closed if a SIP trade/quote DataFrame carries any foreign/blank symbol column rows."""
    for col_name in ("symbol", "ticker"):
        if col_name not in df.columns:
            continue
        for raw_val in df.get_column(col_name).to_list():
            if not isinstance(raw_val, str) or raw_val.strip().upper() != expected_symbol:
                raise ValueError(
                    f"Cross-symbol contamination on {label}.{col_name}: "
                    f"expected {expected_symbol!r}, observed {raw_val!r}"
                )


def _assert_frame_not_after_manifest_clock(df: pl.DataFrame, *, max_ts_ns: int, label: str) -> None:
    """Fail closed if any SIP observation is timestamped after manifest generated_at_utc."""
    if df.is_empty() or "ts_ns" not in df.columns:
        return
    max_obs = df.get_column("ts_ns").max()
    if isinstance(max_obs, int) and max_obs > max_ts_ns:
        raise ValueError(
            f"Causal clock violation on {label}: observation ts_ns={max_obs} "
            f"exceeds manifest generated_at_utc ns={max_ts_ns}"
        )


def build_turning_point_meta_trend_manifest(
    inputs: Sequence[TurningPointSymbolInput],
    *,
    config: SubSecondIgnitionConfig | None = None,
    repo_root: Path | None = None,
    generated_at_utc: datetime | None = None,
    exhaustion_vwap_z_warn: float = 1.75,
    exhaustion_vpin_warn: float = 0.75,
) -> TurningPointMetaTrendManifest:
    """Build and verify a pure-upstream turning-point & meta-trend pressure manifest."""
    risk_sha = verify_risk_kernel_sha256()
    tv_surface = build_tv_upstream_turning_point_surface(repo_root=repo_root)

    gen_dt = generated_at_utc if generated_at_utc is not None else datetime.now(UTC)
    if gen_dt.tzinfo is None or gen_dt.utcoffset() is None:
        raise ValueError("generated_at_utc must be timezone-aware")
    gen_ns = _utc_datetime_to_ns(gen_dt)

    seen_symbols: set[str] = set()
    snapshots_by_symbol: dict[str, SubSecondIgnitionSnapshot] = {}

    for item in inputs:
        if item.symbol in seen_symbols:
            raise ValueError(f"Duplicate symbol in turning-point manifest inputs: {item.symbol!r}")
        seen_symbols.add(item.symbol)

        if item.as_of_ns > gen_ns:
            raise ValueError(
                f"Causal clock violation for {item.symbol!r}: as_of_ns={item.as_of_ns} "
                f"exceeds manifest generated_at_utc ns={gen_ns}"
            )
        assert_not_in_sealed_holdout_ns(item.as_of_ns, label=f"{item.symbol}:as_of_ns")
        v_trades, v_quotes = validate_sip_inputs_pandera(item.trades, item.quotes)
        _assert_frame_symbol_matches(
            v_trades, expected_symbol=item.symbol, label=f"{item.symbol}:trades"
        )
        _assert_frame_symbol_matches(
            v_quotes, expected_symbol=item.symbol, label=f"{item.symbol}:quotes"
        )
        _assert_frame_not_after_manifest_clock(
            v_trades, max_ts_ns=gen_ns, label=f"{item.symbol}:trades.ts_ns"
        )
        _assert_frame_not_after_manifest_clock(
            v_quotes, max_ts_ns=gen_ns, label=f"{item.symbol}:quotes.ts_ns"
        )
        _assert_frame_timestamps_not_in_holdout(v_trades, label=f"{item.symbol}:trades.ts_ns")
        _assert_frame_timestamps_not_in_holdout(v_quotes, label=f"{item.symbol}:quotes.ts_ns")

        snap = evaluate_subsecond_ignition(
            symbol=item.symbol,
            trades=v_trades,
            quotes=v_quotes,
            as_of_ns=item.as_of_ns,
            baseline_5s_volume=item.baseline_5s_volume,
            session_dollar_vol=item.session_dollar_vol,
            adv_dollar_vol=item.adv_dollar_vol,
            daily_change_pct=item.daily_change_pct,
            vwap_z=item.vwap_z,
            session=item.session,
            mtf_direction=item.mtf_direction,
            adverse_selection_watch=item.adverse_selection_watch,
            borrow_restricted=item.borrow_restricted,
            ssr_active=item.ssr_active,
            config=config,
        )
        snapshots_by_symbol[item.symbol] = snap

    snaps = list(snapshots_by_symbol.values())
    ranked_pl = rank_subsecond_ignition_polars(snaps)
    ranked_ddb = rank_subsecond_ignition_duckdb(snaps)
    parity_diff = compute_rank_parity_max_abs_diff(ranked_pl, ranked_ddb)
    if not math.isfinite(parity_diff) or parity_diff >= _RANK_PARITY_TOLERANCE:
        raise RuntimeError(
            f"Polars vs DuckDB rank parity breach: {parity_diff} >= {_RANK_PARITY_TOLERANCE}"
        )

    entries: list[TurningPointManifestEntry] = []
    regime_counts: dict[str, int] = {}
    scenario_counts: dict[str, int] = {}

    for row in ranked_pl.iter_rows(named=True):
        sym = str(row["symbol"])
        snap = snapshots_by_symbol[sym]
        pressure = build_one_sided_pressure_metrics(snap)
        regime, reason_codes = classify_turning_point_regime(
            snap,
            exhaustion_vwap_z_warn=exhaustion_vwap_z_warn,
            exhaustion_vpin_warn=exhaustion_vpin_warn,
        )
        mtf_tag: MtfSizingTag = (
            "1.0x_FULL_AGREE" if snap.mtf_agreement == "MTF_ALIGNED" else "0.5x_BASE_EARLY"
        )
        mtf = PostDecisionMtfTelemetry(
            mtf_agreement=snap.mtf_agreement,
            mtf_delays_ignition=False,
            mtf_sizing_tag=mtf_tag,
        )
        route = resolve_scenario_order_preset_route(snap, regime)

        entries.append(
            TurningPointManifestEntry(
                rank=int(row["rank"]),
                composite_score=round(float(row["composite_score"]), 6),
                symbol=sym,
                as_of_ns=snap.as_of_ns,
                as_of_utc=snap.as_of_utc,
                session=snap.session,
                track=snap.track,
                rth_elapsed_fraction=snap.rth_elapsed_fraction,
                last_price=snap.last_price,
                spread_bps=snap.spread_bps,
                daily_change_pct=snap.daily_change_pct,
                vwap_z=snap.vwap_z,
                signal_side=snap.signal_side,
                ignition_fired=snap.ignition_fired,
                chase_status=snap.chase_status,
                chase_reason=snap.chase_reason,
                turning_point_regime=regime,
                regime_reason_codes=reason_codes,
                pressure=pressure,
                mtf=mtf,
                preset_route=route,
                borrow_restricted=snap.borrow_restricted,
                ssr_active=snap.ssr_active,
            )
        )
        regime_counts[regime] = regime_counts.get(regime, 0) + 1
        scenario_counts[route.scenario_id] = scenario_counts.get(route.scenario_id, 0) + 1

    manifest = TurningPointMetaTrendManifest(
        generated_at_utc=gen_dt.astimezone(UTC).isoformat(),
        risk_kernel_sha256=risk_sha,
        polars_duckdb_rank_parity_max_abs_diff=parity_diff,
        tv_surface=tv_surface,
        scenario_preset_routing_table=get_scenario_preset_routing_table(),
        entries=tuple(entries),
        regime_counts=dict(sorted(regime_counts.items())),
        scenario_counts=dict(sorted(scenario_counts.items())),
    )
    # Fail-closed Pandera validation over the emitted manifest table before returning
    manifest_entries_to_polars(manifest)
    return manifest


def write_turning_point_meta_trend_manifest(
    manifest: TurningPointMetaTrendManifest,
    output_path: Path | str,
) -> Path:
    """Atomically write the turning-point manifest JSON (refuses symlink targets)."""
    verify_risk_kernel_sha256()
    target = Path(output_path)
    if target.is_symlink():
        raise ValueError(f"Refusing to write turning-point manifest to symlink: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(manifest.model_dump(mode="json"), indent=2, sort_keys=True) + "\n"
    fd, tmp_name = tempfile.mkstemp(
        prefix=".tmp_turning_point_manifest_",
        suffix=".json",
        dir=str(target.parent),
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(payload)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, target)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise
    return target


__all__ = [
    "EXPECTED_RISK_KERNEL_SHA256",
    "OFFICIAL_TV_TURNING_POINT_STUDIES",
    "SCHEMA_VERSION",
    "SEALED_HOLDOUT_END_DATE",
    "SEALED_HOLDOUT_START_DATE",
    "VERIFIED_TA14_TURNING_POINT_EXPORTS",
    "MarketScenarioId",
    "MtfSizingTag",
    "OneSidedPressureMetrics",
    "PostDecisionMtfTelemetry",
    "PresetAction",
    "ScenarioOrderPresetRoute",
    "ScenarioOrderPresetRule",
    "SealedHoldoutFirewallError",
    "TurningPointManifestEntry",
    "TurningPointMetaTrendManifest",
    "TurningPointRegime",
    "TurningPointSymbolInput",
    "TvUpstreamTurningPointSurface",
    "assert_not_in_sealed_holdout_ns",
    "build_one_sided_pressure_metrics",
    "build_turning_point_meta_trend_manifest",
    "build_tv_upstream_turning_point_surface",
    "classify_turning_point_regime",
    "get_scenario_preset_routing_table",
    "is_in_sealed_holdout",
    "manifest_entries_to_polars",
    "resolve_scenario_order_preset_route",
    "validate_sip_inputs_pandera",
    "write_turning_point_meta_trend_manifest",
]
