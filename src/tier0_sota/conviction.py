"""ADR-0035: General Research -> Trading Active Conviction Ranking & Two-Stage Auto-Leverage Bridge.

Thin, zero-self-invention Pydantic v2 + exact Decimal bridge connecting:
1. Strict causal PIT research conviction (``sec_accepted_ns <= as_of_ns``, ``<= 2026-10-15``).
2. Active conviction ranking (blending research conviction with live scanner score into
   ``LONG_TERM_CONVICTION_LEADER`` / ``CONVICTION_LEVERAGED_ENTRY`` and TV watchlist payloads).
3. Two-Stage Lossless Auto-Leverage Resolver:
   - Stage 1: verified 2x/3x leveraged/inverse ETF proxy routing (``is_leveraged_or_inverse=True``
     with beta-scaled trailing strictly capped by ``risk.MAX_STOP_LOSS_PCT <= 2.00%``).
   - Stage 2: volatility-targeted margin multiplier with automatic crash/regime de-levering
     ``<= 1.0x`` and explicit financing + ETF volatility-decay cost modeling for 6-gate
     falsification.

All risk bounds (Rule-612 ``<= 2.00%`` stop, ``-1.50%`` daily drawdown fuse, ``>= 10%`` exit
rate reserve, ``unprotected_shares_count == 0``, ``live_execution_enabled == False`` default)
delegate directly to immutable ``src/tier0_sota/risk.py``.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from datetime import UTC, date, datetime
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from tier0_sota import risk as _risk

SCHEMA_VERSION: str = "tier0.conviction-universe-rank.v1"
PREWALL_CUTOFF_DATE: date = date(2026, 10, 15)
PREWALL_CUTOFF_ISO: str = PREWALL_CUTOFF_DATE.isoformat()
PREWALL_CUTOFF_UTC_NS: int = (
    int(
        datetime(
            PREWALL_CUTOFF_DATE.year,
            PREWALL_CUTOFF_DATE.month,
            PREWALL_CUTOFF_DATE.day,
            23,
            59,
            59,
            tzinfo=UTC,
        ).timestamp()
    )
    * 1_000_000_000
    + 999_999_999
)
RISK_KERNEL_SHA256: str = "ad8071dcd4196c4c529c02107114ebfdda6692bc9d7c220031f1b19ea3e4d847"

CONVICTION_POTENTIAL_CATEGORIES: tuple[str, ...] = (
    "LONG_TERM_CONVICTION_LEADER",
    "CONVICTION_LEVERAGED_ENTRY",
)

DEFAULT_ANNUAL_MARGIN_RATE: Decimal = Decimal("0.0650")
DEFAULT_ANNUAL_SHORT_BORROW_RATE: Decimal = Decimal("0.0150")
DEFAULT_MAX_MARGIN_LEVERAGE: Decimal = Decimal("2.00")
MIN_PROXY_CONVICTION_SCORE: Decimal = Decimal("70.00")
TRADING_DAYS_PER_YEAR: Decimal = Decimal("252")
BPS_PER_UNIT: Decimal = Decimal("10000")

_SYMBOL_RE = re.compile(r"^[A-Z][A-Z0-9.-]{0,6}$")
_ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_Q4 = Decimal("0.0001")
_Q6 = Decimal("0.000001")
_ZERO = Decimal("0")
_ONE = Decimal("1")


class LeveragedProxySpec(BaseModel):
    """Verified 2x/3x leveraged and inverse ETF proxy mapping for an underlying equity/ETF."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    underlying: str
    long_proxy: str | None = None
    long_leverage: Decimal = Field(default=Decimal("1.0"), ge=Decimal("1.0"), le=Decimal("3.0"))
    long_annual_expense_rate: Decimal = Field(
        default=Decimal("0.0000"), ge=_ZERO, le=Decimal("0.10")
    )
    short_proxy: str | None = None
    short_leverage: Decimal = Field(default=Decimal("1.0"), ge=Decimal("1.0"), le=Decimal("3.0"))
    short_annual_expense_rate: Decimal = Field(
        default=Decimal("0.0000"), ge=_ZERO, le=Decimal("0.10")
    )
    verified_exchange: Literal["NASDAQ", "NYSE", "AMEX", "BATS", "IEX"] = "NASDAQ"
    proxy_verified: bool = True


VERIFIED_LEVERAGED_PROXY_MAP: dict[str, LeveragedProxySpec] = {
    "SOXX": LeveragedProxySpec(
        underlying="SOXX",
        long_proxy="SOXL",
        long_leverage=Decimal("3.0"),
        long_annual_expense_rate=Decimal("0.0076"),
        short_proxy="SOXS",
        short_leverage=Decimal("3.0"),
        short_annual_expense_rate=Decimal("0.0099"),
        verified_exchange="AMEX",
    ),
    "QQQ": LeveragedProxySpec(
        underlying="QQQ",
        long_proxy="TQQQ",
        long_leverage=Decimal("3.0"),
        long_annual_expense_rate=Decimal("0.0086"),
        short_proxy="SQQQ",
        short_leverage=Decimal("3.0"),
        short_annual_expense_rate=Decimal("0.0095"),
        verified_exchange="NASDAQ",
    ),
    "SPY": LeveragedProxySpec(
        underlying="SPY",
        long_proxy="UPRO",
        long_leverage=Decimal("3.0"),
        long_annual_expense_rate=Decimal("0.0091"),
        short_proxy="SPXS",
        short_leverage=Decimal("3.0"),
        short_annual_expense_rate=Decimal("0.0101"),
        verified_exchange="AMEX",
    ),
    "XLK": LeveragedProxySpec(
        underlying="XLK",
        long_proxy="TECL",
        long_leverage=Decimal("3.0"),
        long_annual_expense_rate=Decimal("0.0094"),
        short_proxy="TECS",
        short_leverage=Decimal("3.0"),
        short_annual_expense_rate=Decimal("0.0094"),
        verified_exchange="AMEX",
    ),
    "IWM": LeveragedProxySpec(
        underlying="IWM",
        long_proxy="TNA",
        long_leverage=Decimal("3.0"),
        long_annual_expense_rate=Decimal("0.0108"),
        short_proxy="TZA",
        short_leverage=Decimal("3.0"),
        short_annual_expense_rate=Decimal("0.0108"),
        verified_exchange="AMEX",
    ),
    "NVDA": LeveragedProxySpec(
        underlying="NVDA",
        long_proxy="NVDL",
        long_leverage=Decimal("2.0"),
        long_annual_expense_rate=Decimal("0.0115"),
        short_proxy="NVDS",
        short_leverage=Decimal("1.5"),
        short_annual_expense_rate=Decimal("0.0115"),
        verified_exchange="NASDAQ",
    ),
    "TSLA": LeveragedProxySpec(
        underlying="TSLA",
        long_proxy="TSLL",
        long_leverage=Decimal("2.0"),
        long_annual_expense_rate=Decimal("0.0105"),
        short_proxy="TSLQ",
        short_leverage=Decimal("2.0"),
        short_annual_expense_rate=Decimal("0.0105"),
        verified_exchange="NASDAQ",
    ),
    "MSTR": LeveragedProxySpec(
        underlying="MSTR",
        long_proxy="MSTU",
        long_leverage=Decimal("2.0"),
        long_annual_expense_rate=Decimal("0.0105"),
        short_proxy="MSTZ",
        short_leverage=Decimal("2.0"),
        short_annual_expense_rate=Decimal("0.0105"),
        verified_exchange="AMEX",
    ),
}


def validate_pit_timestamps(
    *,
    as_of_ns: int,
    sec_accepted_ns: int | None = None,
    prewall_cutoff_date: str = PREWALL_CUTOFF_ISO,
    enforce_prewall: bool = True,
) -> None:
    """Fail closed on SEC acceptance lookahead or post-wall (> 2026-10-15) timestamps."""
    if not _ISO_DATE_RE.match(prewall_cutoff_date):
        raise ValueError(f"Invalid prewall_cutoff_date ISO format: {prewall_cutoff_date!r}")
    parsed_cutoff = date.fromisoformat(prewall_cutoff_date)
    if enforce_prewall:
        if parsed_cutoff > PREWALL_CUTOFF_DATE:
            raise ValueError(
                f"Post-wall prewall_cutoff_date refused: {parsed_cutoff} > {PREWALL_CUTOFF_ISO}"
            )
        cutoff_ns = (
            int(
                datetime(
                    parsed_cutoff.year,
                    parsed_cutoff.month,
                    parsed_cutoff.day,
                    23,
                    59,
                    59,
                    tzinfo=UTC,
                ).timestamp()
            )
            * 1_000_000_000
            + 999_999_999
        )
        if as_of_ns > cutoff_ns or as_of_ns > PREWALL_CUTOFF_UTC_NS:
            raise ValueError(
                f"Post-wall as_of_ns refused: {as_of_ns} > {min(cutoff_ns, PREWALL_CUTOFF_UTC_NS)}"
            )
    if sec_accepted_ns is not None:
        if sec_accepted_ns > as_of_ns:
            raise ValueError(
                f"PIT lookahead violation: sec_accepted_ns={sec_accepted_ns} > as_of_ns={as_of_ns}"
            )
        if enforce_prewall and sec_accepted_ns > PREWALL_CUTOFF_UTC_NS:
            raise ValueError(
                f"Post-wall sec_accepted_ns refused: {sec_accepted_ns} > {PREWALL_CUTOFF_UTC_NS}"
            )


class ConvictionSignalInput(BaseModel):
    """Strict PIT-validated general research conviction signal input."""

    model_config = ConfigDict(extra="forbid")

    symbol: str
    exchange: Literal["NASDAQ", "NYSE", "AMEX", "BATS", "IEX"] = "NASDAQ"
    as_of_ns: int = Field(gt=0)
    sec_accepted_ns: int | None = Field(default=None, gt=0)
    prewall_cutoff_date: str = PREWALL_CUTOFF_ISO
    enforce_prewall: bool = True
    research_conviction_score: Decimal = Field(ge=_ZERO, le=Decimal("100"))
    thesis_horizon: Literal["INTRADAY_EXTREME", "SWING_CONVICTION", "LONG_TERM_COMPOUNDER"] = (
        "LONG_TERM_COMPOUNDER"
    )
    side: Literal["LONG", "SHORT"] = "LONG"
    realized_vol_annual: Decimal = Field(
        default=Decimal("0.35"), ge=Decimal("0.01"), le=Decimal("5.00")
    )
    target_vol_annual: Decimal = Field(
        default=Decimal("0.30"), ge=Decimal("0.05"), le=Decimal("1.50")
    )
    macro_regime: Literal[-1, 0, 1] = 1
    crash_detected: bool = False
    stress_vix_level: Decimal | None = Field(default=None, ge=_ZERO)
    etb_available: bool = False
    session: Literal["PRE_MARKET", "RTH", "AFTER_HOURS", "OVERNIGHT", "CLOSED"] = "RTH"
    natr_pct: Decimal = Field(default=Decimal("0.015"), ge=_ZERO, le=Decimal("0.50"))
    entry_price: Decimal = Field(gt=_ZERO)
    desired_stop_price: Decimal | None = Field(default=None, gt=_ZERO)
    equity_usd: Decimal = Field(default=Decimal("100000"), gt=_ZERO)
    hold_days_estimate: int = Field(default=5, ge=1, le=365)
    daily_scanner_score: Decimal | None = Field(default=None, ge=_ZERO)
    archetype: str = "LONG_TERM_CONVICTION_LEADER"
    unprotected_shares_count: int = Field(default=0, ge=0)
    live_execution_enabled: bool = False
    paper_only: bool = True

    @field_validator("symbol", mode="before")
    @classmethod
    def _normalize_symbol(cls, value: Any) -> str:
        sym = str(value).strip().upper()
        if not _SYMBOL_RE.match(sym):
            raise ValueError(f"Invalid US equity symbol: {value!r}")
        return sym

    @model_validator(mode="after")
    def _enforce_pit_and_safety(self) -> ConvictionSignalInput:
        validate_pit_timestamps(
            as_of_ns=self.as_of_ns,
            sec_accepted_ns=self.sec_accepted_ns,
            prewall_cutoff_date=self.prewall_cutoff_date,
            enforce_prewall=self.enforce_prewall,
        )
        if self.unprotected_shares_count != 0:
            raise ValueError(
                "Lossless invariant violation: unprotected_shares_count must equal 0, "
                f"got {self.unprotected_shares_count}"
            )
        if self.live_execution_enabled:
            raise ValueError(
                "Fail-closed Tier-0 conviction bridge forbids live_execution_enabled=True"
            )
        if not self.paper_only:
            raise ValueError("Fail-closed Tier-0 conviction bridge requires paper_only=True")
        return self


class CarryAndDecayCostModel(BaseModel):
    """Explicit daily and holding-period financing and ETF volatility-decay cost model."""

    model_config = ConfigDict(extra="forbid")

    leverage_stage: Literal["STAGE1_ETF_PROXY", "STAGE2_VOL_MARGIN", "UNLEVERED_DELEVERED"]
    leverage_factor: Decimal = Field(ge=_ZERO)
    is_leveraged_or_inverse: bool
    annual_expense_rate: Decimal = Field(ge=_ZERO)
    annual_margin_rate: Decimal = Field(ge=_ZERO)
    annual_short_borrow_rate: Decimal = Field(ge=_ZERO)
    realized_vol_annual: Decimal = Field(gt=_ZERO)
    hold_days_estimate: int = Field(ge=1)
    daily_expense_bps: Decimal = Field(ge=_ZERO)
    daily_vol_decay_bps: Decimal = Field(ge=_ZERO)
    daily_financing_bps: Decimal = Field(ge=_ZERO)
    daily_short_borrow_bps: Decimal = Field(ge=_ZERO)
    total_daily_drag_bps: Decimal = Field(ge=_ZERO)
    total_holding_drag_bps: Decimal = Field(ge=_ZERO)
    total_holding_drag_fraction: Decimal = Field(ge=_ZERO)


class AutoLeverageResolution(BaseModel):
    """Output of the Two-Stage Lossless Auto-Leverage Resolver bounded by risk.py."""

    model_config = ConfigDict(extra="forbid")

    underlying_symbol: str
    resolved_symbol: str
    resolved_exchange: str
    requested_side: Literal["LONG", "SHORT"]
    effective_side: Literal["LONG", "SHORT"]
    leverage_stage: Literal["STAGE1_ETF_PROXY", "STAGE2_VOL_MARGIN", "UNLEVERED_DELEVERED"]
    is_leveraged_or_inverse: bool
    leverage_factor: Decimal = Field(ge=_ZERO)
    delevered_by_regime_or_crash: bool
    delever_reason: str | None = None
    base_trailing_pct: Decimal = Field(gt=_ZERO, le=_risk.MAX_STOP_LOSS_PCT)
    beta_scaled_trailing_pct: Decimal = Field(gt=_ZERO, le=_risk.MAX_STOP_LOSS_PCT)
    rule_612_stop_price: Decimal = Field(gt=_ZERO)
    rule_612_stop_distance_pct: Decimal = Field(gt=_ZERO, le=_risk.MAX_STOP_LOSS_PCT)
    daily_drawdown_fuse_pct: Decimal = Field(default=_risk.DAILY_DRAWDOWN_BREAKER_PCT)
    exit_rate_reserve_fraction: Decimal = Field(default=_risk.MIN_EXIT_RATE_RESERVE_FRACTION)
    entry_allowed: bool
    blocked_reason: str | None = None
    sized_shares: int = Field(ge=0)
    unprotected_shares_count: int = Field(default=0, ge=0, le=0)
    cost_model: CarryAndDecayCostModel


class ConvictionRankEntry(BaseModel):
    """Ranked conviction candidate fusing research conviction and live scanner score."""

    model_config = ConfigDict(extra="forbid")

    rank: int = Field(ge=1)
    symbol: str
    resolved_symbol: str
    tv_symbol: str
    potential_category: str
    archetype: str
    thesis_horizon: str
    research_conviction_score: Decimal
    scanner_score: Decimal
    blended_score: Decimal
    as_of_ns: int = Field(gt=0)
    sec_accepted_ns: int | None = None
    leverage_resolution: AutoLeverageResolution


class ConvictionUniverseRankV1(BaseModel):
    """Canonical Pydantic v2 contract ``tier0.conviction-universe-rank.v1``."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal["tier0.conviction-universe-rank.v1"] = SCHEMA_VERSION
    generated_at_ns: int = Field(gt=0)
    prewall_cutoff_date: str = PREWALL_CUTOFF_ISO
    enforce_prewall: bool = True
    paper_only: bool = True
    live_execution_enabled: bool = False
    risk_kernel_sha256: str = RISK_KERNEL_SHA256
    rule_612_max_stop_loss_pct: Decimal = _risk.MAX_STOP_LOSS_PCT
    daily_drawdown_fuse_pct: Decimal = _risk.DAILY_DRAWDOWN_BREAKER_PCT
    exit_rate_reserve_fraction: Decimal = _risk.MIN_EXIT_RATE_RESERVE_FRACTION
    unprotected_shares_count: int = Field(default=0, ge=0, le=0)
    ranked_count: int = Field(ge=0)
    entries: list[ConvictionRankEntry] = Field(default_factory=list)


ConvictionUniverseRank = ConvictionUniverseRankV1


def load_conviction_universe_file(path: Path) -> ConvictionUniverseRankV1:
    """Load and fail-closed validate a ``tier0.conviction-universe-rank.v1`` JSON file."""
    resolved_path = Path(path)
    if not resolved_path.is_file():
        raise FileNotFoundError(f"Conviction universe file not found: {resolved_path}")
    raw_text = resolved_path.read_text(encoding="utf-8")
    rank = ConvictionUniverseRankV1.model_validate_json(raw_text)
    if rank.risk_kernel_sha256 != RISK_KERNEL_SHA256:
        raise ValueError(
            "Conviction universe risk_kernel_sha256 mismatch: "
            f"expected {RISK_KERNEL_SHA256}, got {rank.risk_kernel_sha256}"
        )
    if not rank.paper_only:
        raise ValueError("Conviction universe must enforce paper_only=True")
    if rank.live_execution_enabled:
        raise ValueError("Conviction universe forbids live_execution_enabled=True")
    if rank.unprotected_shares_count != 0:
        raise ValueError(
            "Conviction universe must have unprotected_shares_count == 0, "
            f"got {rank.unprotected_shares_count}"
        )
    if not rank.enforce_prewall:
        raise ValueError("Conviction universe must enforce pre-wall PIT boundary (enforce_prewall)")
    validate_pit_timestamps(
        as_of_ns=rank.generated_at_ns,
        prewall_cutoff_date=rank.prewall_cutoff_date,
        enforce_prewall=True,
    )
    for entry in rank.entries:
        validate_pit_timestamps(
            as_of_ns=entry.as_of_ns,
            sec_accepted_ns=entry.sec_accepted_ns,
            prewall_cutoff_date=rank.prewall_cutoff_date,
            enforce_prewall=True,
        )
        if entry.leverage_resolution.unprotected_shares_count != 0:
            raise ValueError(f"Entry {entry.symbol} violates unprotected_shares_count == 0")
    if rank.ranked_count != len(rank.entries):
        raise ValueError(f"ranked_count={rank.ranked_count} != len(entries)={len(rank.entries)}")
    return rank


def blend_conviction_and_scanner_score(
    research_conviction: Decimal,
    scanner_score: Decimal,
    *,
    research_weight: Decimal = Decimal("0.40"),
    scanner_weight: Decimal = Decimal("0.60"),
) -> Decimal:
    """Blend PIT research conviction (0..100) with live scanner score using normalized weights."""
    if research_weight < _ZERO or scanner_weight < _ZERO:
        raise ValueError("Blending weights must be non-negative")
    total_w = research_weight + scanner_weight
    if total_w <= _ZERO:
        raise ValueError("Sum of blending weights must be > 0")
    blended = (research_weight * research_conviction + scanner_weight * scanner_score) / total_w
    return blended.quantize(_Q4, rounding=ROUND_HALF_UP)


def compute_carry_and_decay_costs(
    *,
    leverage_stage: Literal["STAGE1_ETF_PROXY", "STAGE2_VOL_MARGIN", "UNLEVERED_DELEVERED"],
    leverage_factor: Decimal,
    is_leveraged_or_inverse: bool,
    is_inverse_proxy: bool,
    realized_vol_annual: Decimal,
    hold_days_estimate: int,
    effective_side: Literal["LONG", "SHORT"],
    annual_expense_rate: Decimal = _ZERO,
    annual_margin_rate: Decimal = DEFAULT_ANNUAL_MARGIN_RATE,
    annual_short_borrow_rate: Decimal = DEFAULT_ANNUAL_SHORT_BORROW_RATE,
) -> CarryAndDecayCostModel:
    """Model explicit daily & holding-period financing and leveraged-ETF variance decay costs."""
    daily_expense_bps = _ZERO
    daily_vol_decay_bps = _ZERO
    daily_financing_bps = _ZERO
    daily_short_borrow_bps = _ZERO

    if leverage_stage == "STAGE1_ETF_PROXY" and is_leveraged_or_inverse:
        daily_expense_bps = (annual_expense_rate / TRADING_DAYS_PER_YEAR) * BPS_PER_UNIT
        # Continuous-time daily-resetting ETF variance drag:
        # 0.5 * L * (L - 1) * sigma_daily^2 for +L; 0.5 * |L| * (|L| + 1) * sigma_daily^2 for -|L|
        if is_inverse_proxy:
            decay_coeff = Decimal("0.5") * leverage_factor * (leverage_factor + _ONE)
        else:
            decay_coeff = Decimal("0.5") * leverage_factor * max(_ZERO, leverage_factor - _ONE)
        daily_var = (realized_vol_annual * realized_vol_annual) / TRADING_DAYS_PER_YEAR
        daily_vol_decay_bps = decay_coeff * daily_var * BPS_PER_UNIT
    else:
        borrowed_fraction = max(_ZERO, leverage_factor - _ONE)
        daily_financing_bps = (
            borrowed_fraction * annual_margin_rate / TRADING_DAYS_PER_YEAR
        ) * BPS_PER_UNIT
        if effective_side == "SHORT" and leverage_factor > _ZERO:
            daily_short_borrow_bps = (
                leverage_factor * annual_short_borrow_rate / TRADING_DAYS_PER_YEAR
            ) * BPS_PER_UNIT

    total_daily_bps = (
        daily_expense_bps + daily_vol_decay_bps + daily_financing_bps + daily_short_borrow_bps
    )
    hold_days_d = Decimal(hold_days_estimate)
    total_holding_bps = total_daily_bps * hold_days_d
    total_holding_frac = total_holding_bps / BPS_PER_UNIT

    return CarryAndDecayCostModel(
        leverage_stage=leverage_stage,
        leverage_factor=leverage_factor.quantize(_Q4, rounding=ROUND_HALF_UP),
        is_leveraged_or_inverse=is_leveraged_or_inverse,
        annual_expense_rate=annual_expense_rate.quantize(_Q6, rounding=ROUND_HALF_UP),
        annual_margin_rate=annual_margin_rate.quantize(_Q6, rounding=ROUND_HALF_UP),
        annual_short_borrow_rate=annual_short_borrow_rate.quantize(_Q6, rounding=ROUND_HALF_UP),
        realized_vol_annual=realized_vol_annual.quantize(_Q4, rounding=ROUND_HALF_UP),
        hold_days_estimate=hold_days_estimate,
        daily_expense_bps=daily_expense_bps.quantize(_Q4, rounding=ROUND_HALF_UP),
        daily_vol_decay_bps=daily_vol_decay_bps.quantize(_Q4, rounding=ROUND_HALF_UP),
        daily_financing_bps=daily_financing_bps.quantize(_Q4, rounding=ROUND_HALF_UP),
        daily_short_borrow_bps=daily_short_borrow_bps.quantize(_Q4, rounding=ROUND_HALF_UP),
        total_daily_drag_bps=total_daily_bps.quantize(_Q4, rounding=ROUND_HALF_UP),
        total_holding_drag_bps=total_holding_bps.quantize(_Q4, rounding=ROUND_HALF_UP),
        total_holding_drag_fraction=total_holding_frac.quantize(_Q6, rounding=ROUND_HALF_UP),
    )


def _compute_base_trailing_pct(natr_pct: Decimal) -> Decimal:
    raw = max(Decimal("0.0040"), natr_pct * Decimal("0.35"))
    return min(_risk.MAX_STOP_LOSS_PCT, raw).quantize(_Q6, rounding=ROUND_HALF_UP)


def resolve_two_stage_auto_leverage(
    signal: ConvictionSignalInput,
    *,
    drawdown_breaker: _risk.DailyDrawdownBreaker | None = None,
    rate_budget: _risk.ProtectiveExitRateBudget | None = None,
    now_s: float = 0.0,
    prefer_etf_proxy: bool = True,
    max_margin_leverage: Decimal = DEFAULT_MAX_MARGIN_LEVERAGE,
    annual_margin_rate: Decimal = DEFAULT_ANNUAL_MARGIN_RATE,
    annual_short_borrow_rate: Decimal = DEFAULT_ANNUAL_SHORT_BORROW_RATE,
    proxy_registry: Mapping[str, LeveragedProxySpec] | None = None,
    base_trail_pct: Decimal | None = None,
    risk_per_trade_pct: Decimal = Decimal("0.0050"),
    max_notional_pct: Decimal = Decimal("0.20"),
) -> AutoLeverageResolution:
    """Resolve Two-Stage Lossless Auto-Leverage strictly inside immutable risk.py bounds."""
    registry = VERIFIED_LEVERAGED_PROXY_MAP if proxy_registry is None else proxy_registry
    proxy_spec = registry.get(signal.symbol)
    base_trail = (
        min(_risk.MAX_STOP_LOSS_PCT, max(Decimal("0.0010"), base_trail_pct))
        if base_trail_pct is not None
        else _compute_base_trailing_pct(signal.natr_pct)
    )

    stress_high = signal.stress_vix_level is not None and signal.stress_vix_level >= Decimal("30")
    stress_elevated = signal.stress_vix_level is not None and signal.stress_vix_level >= Decimal(
        "25"
    )
    crash_or_bear = signal.crash_detected or signal.macro_regime == -1 or stress_high

    resolved_symbol = signal.symbol
    resolved_exchange = signal.exchange
    effective_side: Literal["LONG", "SHORT"] = signal.side
    leverage_stage: Literal["STAGE1_ETF_PROXY", "STAGE2_VOL_MARGIN", "UNLEVERED_DELEVERED"]
    is_leveraged_or_inverse = False
    is_inverse_proxy = False
    leverage_factor = _ONE
    annual_expense_rate = _ZERO
    delevered = False
    delever_reason: str | None = None

    # Stage 1: Verified 2x/3x Leveraged / Inverse ETF Proxy Routing
    stage1_selected = False
    if prefer_etf_proxy and proxy_spec is not None and proxy_spec.proxy_verified:
        if signal.side == "LONG":
            if crash_or_bear:
                delevered = True
                delever_reason = "CRASH_OR_BEAR_REGIME_LONG_DELEVER"
            elif (
                proxy_spec.long_proxy is not None
                and signal.macro_regime == 1
                and not stress_elevated
                and signal.research_conviction_score >= MIN_PROXY_CONVICTION_SCORE
            ):
                resolved_symbol = proxy_spec.long_proxy
                resolved_exchange = proxy_spec.verified_exchange
                effective_side = "LONG"
                leverage_stage = "STAGE1_ETF_PROXY"
                is_leveraged_or_inverse = True
                leverage_factor = proxy_spec.long_leverage
                annual_expense_rate = proxy_spec.long_annual_expense_rate
                stage1_selected = True
        else:
            short_needs_proxy = (
                not signal.etb_available
                or signal.session == "OVERNIGHT"
                or crash_or_bear
                or signal.research_conviction_score >= MIN_PROXY_CONVICTION_SCORE
            )
            if proxy_spec.short_proxy is not None and short_needs_proxy:
                resolved_symbol = proxy_spec.short_proxy
                resolved_exchange = proxy_spec.verified_exchange
                effective_side = "LONG"
                leverage_stage = "STAGE1_ETF_PROXY"
                is_leveraged_or_inverse = True
                is_inverse_proxy = True
                leverage_factor = proxy_spec.short_leverage
                annual_expense_rate = proxy_spec.short_annual_expense_rate
                stage1_selected = True

    # Stage 2: Vol-Targeted Margin Multiplier with Automatic Crash/Regime De-Levering <= 1.0x
    if not stage1_selected:
        raw_vol_mult = signal.target_vol_annual / signal.realized_vol_annual
        conviction_scalar = Decimal("0.50") + (
            signal.research_conviction_score / Decimal("100")
        ) * Decimal("0.50")
        scaled_mult = raw_vol_mult * conviction_scalar

        if crash_or_bear:
            delevered = True
            delever_reason = delever_reason or "CRASH_OR_BEAR_REGIME_DELEVER_LE_1X"
            leverage_factor = min(Decimal("0.50"), raw_vol_mult).quantize(
                _Q4, rounding=ROUND_HALF_UP
            )
            leverage_factor = max(Decimal("0.25"), min(_ONE, leverage_factor))
            leverage_stage = "UNLEVERED_DELEVERED"
        elif signal.macro_regime == 0 or stress_elevated:
            delevered = True
            delever_reason = "NEUTRAL_OR_ELEVATED_STRESS_CAP_1X"
            leverage_factor = min(_ONE, scaled_mult).quantize(_Q4, rounding=ROUND_HALF_UP)
            leverage_factor = max(Decimal("0.25"), leverage_factor)
            leverage_stage = "UNLEVERED_DELEVERED"
        else:
            capped_max = max(_ONE, min(max_margin_leverage, DEFAULT_MAX_MARGIN_LEVERAGE))
            leverage_factor = max(Decimal("0.25"), min(capped_max, scaled_mult)).quantize(
                _Q4, rounding=ROUND_HALF_UP
            )
            if leverage_factor <= _ONE:
                leverage_stage = "UNLEVERED_DELEVERED"
            else:
                leverage_stage = "STAGE2_VOL_MARGIN"

    # Beta-scaled trailing strictly clamped to immutable risk.MAX_STOP_LOSS_PCT (<= 2.00%)
    beta_scale = leverage_factor if is_leveraged_or_inverse else max(_ONE, leverage_factor)
    beta_scaled_trailing = min(_risk.MAX_STOP_LOSS_PCT, base_trail * beta_scale).quantize(
        _Q6, rounding=ROUND_HALF_UP
    )

    # Compute desired stop from beta-scaled trail and enforce Rule-612 via risk.py
    if signal.desired_stop_price is not None and not is_leveraged_or_inverse:
        cand_stop = signal.desired_stop_price
        if (effective_side == "LONG" and cand_stop < signal.entry_price) or (
            effective_side == "SHORT" and cand_stop > signal.entry_price
        ):
            desired_stop = cand_stop
        else:
            desired_stop = None
    else:
        desired_stop = (
            signal.entry_price * (_ONE - beta_scaled_trailing)
            if effective_side == "LONG"
            else signal.entry_price * (_ONE + beta_scaled_trailing)
        )

    stop_price = _risk.compute_capped_stop_price(
        entry_price=signal.entry_price,
        side=effective_side,
        desired_stop=desired_stop,
        max_loss_pct=_risk.MAX_STOP_LOSS_PCT,
    )
    stop_dist_pct = (abs(signal.entry_price - stop_price) / signal.entry_price).quantize(
        _Q6, rounding=ROUND_HALF_UP
    )

    # Gate against DailyDrawdownBreaker (-1.50%) & ProtectiveExitRateBudget (>= 10% exit reserve)
    entry_allowed = True
    blocked_reason: str | None = None
    if drawdown_breaker is not None and not drawdown_breaker.allow_entry():
        entry_allowed = False
        blocked_reason = "DAILY_DRAWDOWN_FUSE_TRIPPED"
    elif rate_budget is not None and not rate_budget.try_consume(now_s, is_exit=False):
        entry_allowed = False
        blocked_reason = "PROTECTIVE_EXIT_RATE_RESERVE_ONLY"

    if not entry_allowed:
        sized_shares = 0
    else:
        effective_notional_pct = (
            min(_ONE, max_notional_pct * leverage_factor)
            if leverage_stage == "STAGE2_VOL_MARGIN"
            else max_notional_pct
        )
        base_shares = _risk.size_position_by_risk(
            equity=signal.equity_usd,
            entry_price=signal.entry_price,
            stop_price=stop_price,
            risk_per_trade_pct=risk_per_trade_pct,
            max_notional_pct=effective_notional_pct,
        )
        if leverage_stage == "UNLEVERED_DELEVERED" and leverage_factor < _ONE:
            sized_shares = max(0, int(Decimal(base_shares) * leverage_factor))
        else:
            sized_shares = base_shares

    cost_model = compute_carry_and_decay_costs(
        leverage_stage=leverage_stage,
        leverage_factor=leverage_factor,
        is_leveraged_or_inverse=is_leveraged_or_inverse,
        is_inverse_proxy=is_inverse_proxy,
        realized_vol_annual=signal.realized_vol_annual,
        hold_days_estimate=signal.hold_days_estimate,
        effective_side=effective_side,
        annual_expense_rate=annual_expense_rate,
        annual_margin_rate=annual_margin_rate,
        annual_short_borrow_rate=annual_short_borrow_rate,
    )

    return AutoLeverageResolution(
        underlying_symbol=signal.symbol,
        resolved_symbol=resolved_symbol,
        resolved_exchange=resolved_exchange,
        requested_side=signal.side,
        effective_side=effective_side,
        leverage_stage=leverage_stage,
        is_leveraged_or_inverse=is_leveraged_or_inverse,
        leverage_factor=leverage_factor,
        delevered_by_regime_or_crash=delevered,
        delever_reason=delever_reason,
        base_trailing_pct=base_trail,
        beta_scaled_trailing_pct=beta_scaled_trailing,
        rule_612_stop_price=stop_price,
        rule_612_stop_distance_pct=stop_dist_pct,
        daily_drawdown_fuse_pct=_risk.DAILY_DRAWDOWN_BREAKER_PCT,
        exit_rate_reserve_fraction=_risk.MIN_EXIT_RATE_RESERVE_FRACTION,
        entry_allowed=entry_allowed,
        blocked_reason=blocked_reason,
        sized_shares=sized_shares,
        unprotected_shares_count=0,
        cost_model=cost_model,
    )


def rank_conviction_universe(
    signals: Sequence[ConvictionSignalInput],
    *,
    scanner_entries: Sequence[Mapping[str, Any]] = (),
    generated_at_ns: int | None = None,
    enforce_prewall: bool = True,
    drawdown_breaker: _risk.DailyDrawdownBreaker | None = None,
    rate_budget: _risk.ProtectiveExitRateBudget | None = None,
    research_weight: Decimal = Decimal("0.40"),
    scanner_weight: Decimal = Decimal("0.60"),
    top_k: int = 15,
    prefer_etf_proxy: bool = True,
    proxy_registry: Mapping[str, LeveragedProxySpec] | None = None,
) -> ConvictionUniverseRankV1:
    """Rank PIT-validated research conviction signals blended with live scanner scores."""
    scanner_by_sym: dict[str, Mapping[str, Any]] = {
        str(row["symbol"]).strip().upper(): row
        for row in scanner_entries
        if isinstance(row, Mapping) and row.get("symbol")
    }

    preliminary: list[tuple[Decimal, str, ConvictionSignalInput, Decimal]] = []
    max_as_of = 0
    for sig in signals:
        if sig.enforce_prewall != enforce_prewall and enforce_prewall:
            validate_pit_timestamps(
                as_of_ns=sig.as_of_ns,
                sec_accepted_ns=sig.sec_accepted_ns,
                prewall_cutoff_date=sig.prewall_cutoff_date,
                enforce_prewall=True,
            )
        max_as_of = max(max_as_of, sig.as_of_ns)
        scan_row = scanner_by_sym.get(sig.symbol)
        raw_scan_score = (
            sig.daily_scanner_score
            if sig.daily_scanner_score is not None
            else (
                Decimal(str(scan_row["score"]))
                if scan_row is not None and scan_row.get("score") is not None
                else Decimal("0")
            )
        )
        blended = blend_conviction_and_scanner_score(
            sig.research_conviction_score,
            raw_scan_score,
            research_weight=research_weight,
            scanner_weight=scanner_weight,
        )
        preliminary.append((blended, sig.symbol, sig, raw_scan_score))

    preliminary.sort(key=lambda item: (-item[0], item[1]))
    capped = preliminary[: max(1, int(top_k))] if preliminary else []

    entries: list[ConvictionRankEntry] = []
    for idx, (blended, sym, sig, scan_score) in enumerate(capped, start=1):
        res = resolve_two_stage_auto_leverage(
            sig,
            drawdown_breaker=drawdown_breaker,
            rate_budget=rate_budget,
            prefer_etf_proxy=prefer_etf_proxy,
            proxy_registry=proxy_registry,
        )
        category = (
            "CONVICTION_LEVERAGED_ENTRY"
            if res.is_leveraged_or_inverse or res.leverage_factor > _ONE
            else "LONG_TERM_CONVICTION_LEADER"
        )
        tv_sym = f"{res.resolved_exchange}:{res.resolved_symbol}"
        entries.append(
            ConvictionRankEntry(
                rank=idx,
                symbol=sym,
                resolved_symbol=res.resolved_symbol,
                tv_symbol=tv_sym,
                potential_category=category,
                archetype=category,
                thesis_horizon=sig.thesis_horizon,
                research_conviction_score=sig.research_conviction_score,
                scanner_score=scan_score.quantize(_Q4, rounding=ROUND_HALF_UP),
                blended_score=blended,
                as_of_ns=sig.as_of_ns,
                sec_accepted_ns=sig.sec_accepted_ns,
                leverage_resolution=res,
            )
        )

    eff_ts = (
        generated_at_ns if generated_at_ns is not None else (max_as_of or PREWALL_CUTOFF_UTC_NS)
    )
    if enforce_prewall:
        validate_pit_timestamps(as_of_ns=eff_ts, enforce_prewall=True)

    return ConvictionUniverseRankV1(
        generated_at_ns=eff_ts,
        prewall_cutoff_date=PREWALL_CUTOFF_ISO,
        enforce_prewall=enforce_prewall,
        paper_only=True,
        live_execution_enabled=False,
        risk_kernel_sha256=RISK_KERNEL_SHA256,
        rule_612_max_stop_loss_pct=_risk.MAX_STOP_LOSS_PCT,
        daily_drawdown_fuse_pct=_risk.DAILY_DRAWDOWN_BREAKER_PCT,
        exit_rate_reserve_fraction=_risk.MIN_EXIT_RATE_RESERVE_FRACTION,
        unprotected_shares_count=0,
        ranked_count=len(entries),
        entries=entries,
    )


def apply_leverage_costs_to_trade_returns(
    trade_returns: Sequence[float],
    resolution: AutoLeverageResolution,
    *,
    cost_multiplier: float = 1.0,
    returns_are_unlevered: bool = True,
) -> list[float]:
    """Adjust trade returns by leverage factor and explicit 1x/2x financing + ETF-decay drag."""
    if cost_multiplier < 0.0:
        raise ValueError(f"cost_multiplier must be >= 0, got {cost_multiplier}")
    lev = float(resolution.leverage_factor) if returns_are_unlevered else 1.0
    drag = float(resolution.cost_model.total_holding_drag_fraction) * float(cost_multiplier)
    return [float(r) * lev - drag for r in trade_returns]


def to_tv_watchlist_conviction_overlay(
    universe_rank: ConvictionUniverseRankV1,
) -> dict[str, Any]:
    """Project ``tier0.conviction-universe-rank.v1`` into a TV watchlist overlay mapping."""
    by_symbol: dict[str, dict[str, Any]] = {}
    tv_symbols: list[str] = []
    for entry in universe_rank.entries:
        res = entry.leverage_resolution
        tv_symbols.append(entry.tv_symbol)
        row_meta = {
            "rank": entry.rank,
            "symbol": entry.symbol,
            "resolved_symbol": entry.resolved_symbol,
            "tv_symbol": entry.tv_symbol,
            "potential_category": entry.potential_category,
            "archetype": entry.archetype,
            "thesis_horizon": entry.thesis_horizon,
            "research_conviction_score": float(entry.research_conviction_score),
            "scanner_score": float(entry.scanner_score),
            "blended_score": float(entry.blended_score),
            "leverage_stage": res.leverage_stage,
            "leverage_factor": float(res.leverage_factor),
            "is_leveraged_or_inverse": res.is_leveraged_or_inverse,
            "beta_scaled_trailing_pct": float(res.beta_scaled_trailing_pct),
            "rule_612_stop_distance_pct": float(res.rule_612_stop_distance_pct),
            "total_daily_drag_bps": float(res.cost_model.total_daily_drag_bps),
            "total_holding_drag_bps": float(res.cost_model.total_holding_drag_bps),
        }
        by_symbol[entry.symbol] = row_meta
        by_symbol[entry.resolved_symbol] = row_meta
    return {
        "schema_version": universe_rank.schema_version,
        "ranked_count": universe_rank.ranked_count,
        "paper_only": universe_rank.paper_only,
        "live_execution_enabled": universe_rank.live_execution_enabled,
        "unprotected_shares_count": universe_rank.unprotected_shares_count,
        "tv_symbols": list(dict.fromkeys(tv_symbols)),
        "by_symbol": by_symbol,
    }


__all__ = [
    "CONVICTION_POTENTIAL_CATEGORIES",
    "DEFAULT_ANNUAL_MARGIN_RATE",
    "DEFAULT_ANNUAL_SHORT_BORROW_RATE",
    "DEFAULT_MAX_MARGIN_LEVERAGE",
    "MIN_PROXY_CONVICTION_SCORE",
    "PREWALL_CUTOFF_DATE",
    "PREWALL_CUTOFF_ISO",
    "PREWALL_CUTOFF_UTC_NS",
    "RISK_KERNEL_SHA256",
    "SCHEMA_VERSION",
    "VERIFIED_LEVERAGED_PROXY_MAP",
    "AutoLeverageResolution",
    "CarryAndDecayCostModel",
    "ConvictionRankEntry",
    "ConvictionSignalInput",
    "ConvictionUniverseRank",
    "ConvictionUniverseRankV1",
    "LeveragedProxySpec",
    "apply_leverage_costs_to_trade_returns",
    "blend_conviction_and_scanner_score",
    "compute_carry_and_decay_costs",
    "load_conviction_universe_file",
    "rank_conviction_universe",
    "resolve_two_stage_auto_leverage",
    "to_tv_watchlist_conviction_overlay",
    "validate_pit_timestamps",
]
