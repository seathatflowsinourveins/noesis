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

import copy
import math
import re
from collections.abc import Mapping, Sequence
from datetime import UTC, date, datetime, timedelta
from decimal import ROUND_CEILING, ROUND_FLOOR, ROUND_HALF_UP, Decimal, InvalidOperation
from pathlib import Path
from typing import Annotated, Any, Literal, Self
from zoneinfo import ZoneInfo

import polars as pl
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from tier0_sota import risk as _risk
from tier0_sota.catalysts import PrePlannedCatalystFactorV1, assert_catalyst_pit_safe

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


_NY_TZ = ZoneInfo("America/New_York")


def _parse_iso_date_strict(value: str | date, field_name: str) -> date:
    if isinstance(value, date) and not isinstance(value, datetime):
        return value
    if not isinstance(value, str) or not _ISO_DATE_RE.match(value.strip()):
        raise ValueError(f"Invalid {field_name} ISO format: {value!r}")
    return date.fromisoformat(value.strip())


def _end_of_utc_day_ns(d: date) -> int:
    return (
        int(datetime(d.year, d.month, d.day, 23, 59, 59, tzinfo=UTC).timestamp()) * 1_000_000_000
        + 999_999_999
    )


def resolve_pit_as_of_ns(as_of_ns: int | None, as_of_date: str | date | None = None) -> int:
    """Resolve PIT timestamp in ns: explicit as_of_ns, else end-of-day as_of_date, else prewall."""
    if as_of_ns is not None:
        return as_of_ns
    if as_of_date is not None:
        return _end_of_utc_day_ns(_parse_iso_date_strict(as_of_date, "as_of_date"))
    return PREWALL_CUTOFF_UTC_NS


def validate_pit_timestamps(
    *,
    as_of_ns: int,
    sec_accepted_ns: int | None = None,
    prewall_cutoff_date: str = PREWALL_CUTOFF_ISO,
    enforce_prewall: bool = True,
    as_of_date: str | date | None = None,
    known_from_date: str | date | None = None,
) -> None:
    """Fail closed on SEC/known_from lookahead or post-wall (> 2026-10-15) timestamps."""
    parsed_cutoff = _parse_iso_date_strict(prewall_cutoff_date, "prewall_cutoff_date")
    parsed_as_of_date = (
        _parse_iso_date_strict(as_of_date, "as_of_date") if as_of_date is not None else None
    )
    parsed_known_from = (
        _parse_iso_date_strict(known_from_date, "known_from_date")
        if known_from_date is not None
        else None
    )
    if enforce_prewall:
        if parsed_cutoff > PREWALL_CUTOFF_DATE:
            raise ValueError(
                f"Post-wall prewall_cutoff_date refused: {parsed_cutoff} > {PREWALL_CUTOFF_ISO}"
            )
        cutoff_ns = _end_of_utc_day_ns(parsed_cutoff)
        if as_of_ns > cutoff_ns or as_of_ns > PREWALL_CUTOFF_UTC_NS:
            raise ValueError(
                f"Post-wall as_of_ns refused: {as_of_ns} > {min(cutoff_ns, PREWALL_CUTOFF_UTC_NS)}"
            )
        effective_date_cap = min(parsed_cutoff, PREWALL_CUTOFF_DATE)
        if parsed_as_of_date is not None and parsed_as_of_date > effective_date_cap:
            raise ValueError(
                f"Post-wall as_of_date refused: {parsed_as_of_date} > {effective_date_cap}"
            )
        if parsed_known_from is not None and parsed_known_from > effective_date_cap:
            raise ValueError(
                f"Post-wall known_from_date refused: {parsed_known_from} > {effective_date_cap}"
            )
    if sec_accepted_ns is not None:
        if sec_accepted_ns > as_of_ns:
            raise ValueError(
                f"PIT lookahead violation: sec_accepted_ns={sec_accepted_ns} > as_of_ns={as_of_ns}"
            )
        if parsed_as_of_date is not None and sec_accepted_ns > _end_of_utc_day_ns(
            parsed_as_of_date
        ):
            sec_utc_date = datetime.fromtimestamp(sec_accepted_ns // 1_000_000_000, tz=UTC).date()
            raise ValueError(
                "PIT lookahead violation: "
                f"sec_accepted_ns={sec_accepted_ns} ({sec_utc_date.isoformat()}) > "
                f"as_of_date={parsed_as_of_date.isoformat()}"
            )
        if enforce_prewall and sec_accepted_ns > PREWALL_CUTOFF_UTC_NS:
            raise ValueError(
                f"Post-wall sec_accepted_ns refused: {sec_accepted_ns} > {PREWALL_CUTOFF_UTC_NS}"
            )
    if parsed_known_from is not None:
        eff_as_of_date = (
            parsed_as_of_date
            if parsed_as_of_date is not None
            else datetime.fromtimestamp(as_of_ns // 1_000_000_000, tz=UTC).date()
        )
        if parsed_known_from > eff_as_of_date:
            raise ValueError(
                "PIT lookahead violation: "
                f"known_from_date={parsed_known_from.isoformat()} > "
                f"as_of_date={eff_as_of_date.isoformat()}"
            )
    if parsed_as_of_date is not None:
        as_of_utc_date = datetime.fromtimestamp(as_of_ns // 1_000_000_000, tz=UTC).date()
        as_of_et_date = datetime.fromtimestamp(as_of_ns // 1_000_000_000, tz=_NY_TZ).date()
        if parsed_as_of_date not in (as_of_utc_date, as_of_et_date):
            raise ValueError(
                "PIT lookahead violation: "
                f"as_of_ns date ({as_of_utc_date.isoformat()} UTC / "
                f"{as_of_et_date.isoformat()} ET) does not match "
                f"as_of_date={parsed_as_of_date.isoformat()}"
            )


class ConvictionSignalInput(BaseModel):
    """Strict PIT-validated general research conviction signal input."""

    model_config = ConfigDict(extra="forbid")

    symbol: str
    exchange: Literal["NASDAQ", "NYSE", "AMEX", "BATS", "IEX"] = "NASDAQ"
    as_of_ns: Annotated[int, Field(strict=True, gt=0)]
    sec_accepted_ns: Annotated[int, Field(strict=True, gt=0)] | None = None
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
    hold_days_estimate: Annotated[int, Field(strict=True, ge=1, le=365)] = 5
    daily_scanner_score: Decimal | None = Field(default=None, ge=_ZERO)
    archetype: str = "LONG_TERM_CONVICTION_LEADER"
    catalyst_factor: PrePlannedCatalystFactorV1 | None = None
    unprotected_shares_count: Annotated[int, Field(strict=True, ge=0)] = 0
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
        if self.catalyst_factor is not None:
            if self.catalyst_factor.symbol not in (self.symbol, "*"):
                raise ValueError(
                    f"Catalyst factor symbol {self.catalyst_factor.symbol!r} does not match "
                    f"signal symbol {self.symbol!r}"
                )
            if self.enforce_prewall and not self.catalyst_factor.prewall_enforced:
                raise ValueError(
                    "Fail-closed PIT bridge refuses catalyst_factor with prewall_enforced=False"
                )
            assert_catalyst_pit_safe(
                known_at_ns=self.catalyst_factor.known_at_ns,
                as_of_ns=self.as_of_ns,
                prewall_enforced=self.enforce_prewall,
                context=f"ConvictionSignalInput:{self.symbol}",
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

    def model_copy(
        self,
        *,
        update: Mapping[str, Any] | None = None,
        deep: bool = False,
    ) -> Self:
        if update is not None and not isinstance(update, Mapping):
            raise TypeError(f"update must be a Mapping, got {type(update).__name__}")
        if update is None and not deep:
            return super().model_copy(update=None, deep=False)
        payload = copy.deepcopy(self.model_dump()) if deep else self.model_dump()
        if update is not None:
            payload.update(update)
        return type(self).model_validate(payload)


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
    hold_days_estimate: Annotated[int, Field(strict=True, ge=1)]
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
    sized_shares: Annotated[int, Field(strict=True, ge=0)]
    unprotected_shares_count: Annotated[int, Field(strict=True, ge=0, le=0)] = 0
    cost_model: CarryAndDecayCostModel


class ConvictionRankEntry(BaseModel):
    """Ranked conviction candidate fusing research conviction and live scanner score."""

    model_config = ConfigDict(extra="forbid")

    rank: Annotated[int, Field(strict=True, ge=1)]
    symbol: str
    resolved_symbol: str
    tv_symbol: str
    potential_category: str
    archetype: str
    thesis_horizon: str
    research_conviction_score: Decimal
    scanner_score: Decimal
    blended_score: Decimal
    as_of_ns: Annotated[int, Field(strict=True, gt=0)]
    sec_accepted_ns: Annotated[int, Field(strict=True, gt=0)] | None = None
    leverage_resolution: AutoLeverageResolution


class ConvictionUniverseRankV1(BaseModel):
    """Canonical Pydantic v2 contract ``tier0.conviction-universe-rank.v1``."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal["tier0.conviction-universe-rank.v1"] = SCHEMA_VERSION
    generated_at_ns: Annotated[int, Field(strict=True, gt=0)]
    prewall_cutoff_date: str = PREWALL_CUTOFF_ISO
    enforce_prewall: bool = True
    paper_only: bool = True
    live_execution_enabled: bool = False
    risk_kernel_sha256: str = Field(min_length=64, max_length=64)
    rule_612_max_stop_loss_pct: Decimal = _risk.MAX_STOP_LOSS_PCT
    daily_drawdown_fuse_pct: Decimal = _risk.DAILY_DRAWDOWN_BREAKER_PCT
    exit_rate_reserve_fraction: Decimal = _risk.MIN_EXIT_RATE_RESERVE_FRACTION
    unprotected_shares_count: Annotated[int, Field(strict=True, ge=0, le=0)] = 0
    ranked_count: Annotated[int, Field(strict=True, ge=0)]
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
    if (
        not rank.rule_612_max_stop_loss_pct.is_finite()
        or rank.rule_612_max_stop_loss_pct <= _ZERO
        or rank.rule_612_max_stop_loss_pct > _risk.MAX_STOP_LOSS_PCT
    ):
        raise ValueError(
            "Conviction universe rule_612_max_stop_loss_pct out of bounds: "
            f"expected (0, {_risk.MAX_STOP_LOSS_PCT}], got {rank.rule_612_max_stop_loss_pct}"
        )
    if (
        not rank.daily_drawdown_fuse_pct.is_finite()
        or rank.daily_drawdown_fuse_pct != _risk.DAILY_DRAWDOWN_BREAKER_PCT
    ):
        raise ValueError(
            "Conviction universe daily_drawdown_fuse_pct mismatch: "
            f"expected {_risk.DAILY_DRAWDOWN_BREAKER_PCT}, got {rank.daily_drawdown_fuse_pct}"
        )
    if (
        not rank.exit_rate_reserve_fraction.is_finite()
        or rank.exit_rate_reserve_fraction < _risk.MIN_EXIT_RATE_RESERVE_FRACTION
        or rank.exit_rate_reserve_fraction > _ONE
    ):
        raise ValueError(
            "Conviction universe exit_rate_reserve_fraction out of bounds: "
            f"expected [{_risk.MIN_EXIT_RATE_RESERVE_FRACTION}, 1], "
            f"got {rank.exit_rate_reserve_fraction}"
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
    if rank.ranked_count != len(rank.entries):
        raise ValueError(f"ranked_count={rank.ranked_count} != len(entries)={len(rank.entries)}")
    for expected_rank, entry in enumerate(rank.entries, start=1):
        if entry.rank != expected_rank:
            raise ValueError(
                f"Conviction universe entry {entry.symbol} has non-sequential rank "
                f"{entry.rank}, expected {expected_rank}"
            )
        if entry.as_of_ns > rank.generated_at_ns:
            raise ValueError(
                f"Entry {entry.symbol} as_of_ns={entry.as_of_ns} exceeds "
                f"generated_at_ns={rank.generated_at_ns}"
            )
        validate_pit_timestamps(
            as_of_ns=entry.as_of_ns,
            sec_accepted_ns=entry.sec_accepted_ns,
            prewall_cutoff_date=rank.prewall_cutoff_date,
            enforce_prewall=True,
        )
        if entry.leverage_resolution.unprotected_shares_count != 0:
            raise ValueError(f"Entry {entry.symbol} violates unprotected_shares_count == 0")
        if (
            not entry.leverage_resolution.daily_drawdown_fuse_pct.is_finite()
            or entry.leverage_resolution.daily_drawdown_fuse_pct != _risk.DAILY_DRAWDOWN_BREAKER_PCT
        ):
            raise ValueError(
                f"Entry {entry.symbol} daily_drawdown_fuse_pct mismatch: "
                f"{entry.leverage_resolution.daily_drawdown_fuse_pct}"
            )
        if (
            not entry.leverage_resolution.exit_rate_reserve_fraction.is_finite()
            or entry.leverage_resolution.exit_rate_reserve_fraction
            < _risk.MIN_EXIT_RATE_RESERVE_FRACTION
            or entry.leverage_resolution.exit_rate_reserve_fraction > _ONE
        ):
            raise ValueError(
                f"Entry {entry.symbol} exit_rate_reserve_fraction out of bounds: "
                f"{entry.leverage_resolution.exit_rate_reserve_fraction}"
            )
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
    min_trail_floor_pct: Decimal | None = None,
    risk_per_trade_pct: Decimal = Decimal("0.0050"),
    max_notional_pct: Decimal = Decimal("0.20"),
) -> AutoLeverageResolution:
    """Resolve Two-Stage Lossless Auto-Leverage strictly inside immutable risk.py bounds."""
    registry = VERIFIED_LEVERAGED_PROXY_MAP if proxy_registry is None else proxy_registry
    proxy_spec = registry.get(signal.symbol)
    cf = signal.catalyst_factor
    base_trail = (
        min(_risk.MAX_STOP_LOSS_PCT, max(Decimal("0.0010"), base_trail_pct))
        if base_trail_pct is not None
        else _compute_base_trailing_pct(signal.natr_pct)
    )
    if cf is not None:
        base_trail = min(
            _risk.MAX_STOP_LOSS_PCT,
            max(
                Decimal("0.0010"),
                (base_trail / cf.trailing_tightness_mult).quantize(_Q6, rounding=ROUND_HALF_UP),
            ),
        )

    eff_conviction = signal.research_conviction_score
    cat_cap = DEFAULT_MAX_MARGIN_LEVERAGE
    cat_blackout = False
    cat_haircut_scale = _ONE
    if cf is not None:
        side_incentive = (
            cf.long_incentive_score if signal.side == "LONG" else cf.short_incentive_score
        )
        bias_aligned = (
            (cf.net_directional_bias >= _ZERO)
            if signal.side == "LONG"
            else (cf.net_directional_bias <= _ZERO)
        )
        if bias_aligned and side_incentive > _ZERO:
            eff_conviction = min(
                Decimal("100"),
                signal.research_conviction_score + side_incentive * Decimal("0.15"),
            )
        elif abs(cf.net_directional_bias) >= Decimal("0.50") and not bias_aligned:
            eff_conviction = max(_ZERO, signal.research_conviction_score - Decimal("25"))
        cat_cap = cf.auto_leverage_multiplier_cap
        cat_blackout = cf.event_blackout_active
        cat_haircut_scale = max(
            Decimal("0.25"),
            _ONE - cf.binary_event_haircut * Decimal("0.50"),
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
            elif cf is not None and (
                cat_blackout or cat_cap < _ONE or cf.binary_event_haircut >= Decimal("0.50")
            ):
                if cat_blackout or cat_cap < _ONE:
                    delevered = True
                    delever_reason = "CATALYST_EVENT_BLACKOUT_OR_HAIRCUT_LONG_DELEVER"
            elif (
                proxy_spec.long_proxy is not None
                and signal.macro_regime == 1
                and not stress_elevated
                and eff_conviction >= MIN_PROXY_CONVICTION_SCORE
                and (cf is None or proxy_spec.long_leverage <= cat_cap)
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
                or eff_conviction >= MIN_PROXY_CONVICTION_SCORE
            )
            direct_etb_viable = signal.etb_available and signal.session != "OVERNIGHT"
            catalyst_prefers_direct_short = (
                cf is not None
                and direct_etb_viable
                and (cat_blackout or cat_cap < proxy_spec.short_leverage)
            )
            if (
                proxy_spec.short_proxy is not None
                and short_needs_proxy
                and not catalyst_prefers_direct_short
            ):
                resolved_symbol = proxy_spec.short_proxy
                resolved_exchange = proxy_spec.verified_exchange
                effective_side = "LONG"
                leverage_stage = "STAGE1_ETF_PROXY"
                is_leveraged_or_inverse = True
                is_inverse_proxy = True
                leverage_factor = proxy_spec.short_leverage
                annual_expense_rate = proxy_spec.short_annual_expense_rate
                stage1_selected = True
                if cf is not None and cat_blackout:
                    delevered = True
                    delever_reason = "CATALYST_EVENT_BLACKOUT_PROXY_SCALED"

    # Stage 2: Vol-Targeted Margin Multiplier with Automatic Crash/Regime De-Levering <= 1.0x
    if not stage1_selected:
        raw_vol_mult = signal.target_vol_annual / signal.realized_vol_annual
        conviction_scalar = Decimal("0.50") + (eff_conviction / Decimal("100")) * Decimal("0.50")
        scaled_mult = raw_vol_mult * conviction_scalar * cat_haircut_scale

        if crash_or_bear:
            delevered = True
            delever_reason = delever_reason or "CRASH_OR_BEAR_REGIME_DELEVER_LE_1X"
            cap_bound = (
                min(Decimal("0.50"), raw_vol_mult, cat_cap)
                if cf is not None
                else min(Decimal("0.50"), raw_vol_mult)
            )
            leverage_factor = cap_bound.quantize(_Q4, rounding=ROUND_HALF_UP)
            leverage_factor = max(Decimal("0.25"), min(_ONE, leverage_factor))
            leverage_stage = "UNLEVERED_DELEVERED"
        elif cf is not None and cat_blackout:
            delevered = True
            delever_reason = delever_reason or "CATALYST_EVENT_BLACKOUT_DELEVER_LE_1X"
            blackout_cap = min(_ONE, cat_cap)
            leverage_factor = min(blackout_cap, scaled_mult).quantize(_Q4, rounding=ROUND_HALF_UP)
            leverage_factor = max(Decimal("0.25"), min(_ONE, leverage_factor))
            leverage_stage = "UNLEVERED_DELEVERED"
        elif signal.macro_regime == 0 or stress_elevated:
            delevered = True
            delever_reason = delever_reason or "NEUTRAL_OR_ELEVATED_STRESS_CAP_1X"
            regime_cap = min(_ONE, cat_cap) if cf is not None else _ONE
            leverage_factor = min(regime_cap, scaled_mult).quantize(_Q4, rounding=ROUND_HALF_UP)
            leverage_factor = max(Decimal("0.25"), min(_ONE, leverage_factor))
            leverage_stage = "UNLEVERED_DELEVERED"
        else:
            capped_max = max(_ONE, min(max_margin_leverage, DEFAULT_MAX_MARGIN_LEVERAGE))
            if cf is not None:
                capped_max = max(Decimal("0.25"), min(capped_max, cat_cap))
            leverage_factor = max(Decimal("0.25"), min(capped_max, scaled_mult)).quantize(
                _Q4, rounding=ROUND_HALF_UP
            )
            if leverage_factor <= _ONE:
                leverage_stage = "UNLEVERED_DELEVERED"
                if cf is not None and (
                    cat_cap < _ONE or cf.binary_event_haircut >= Decimal("0.50")
                ):
                    delevered = True
                    delever_reason = delever_reason or "CATALYST_CAP_OR_HAIRCUT_DELEVER"
            else:
                leverage_stage = "STAGE2_VOL_MARGIN"

    # Beta-scaled trailing strictly clamped to immutable risk.MAX_STOP_LOSS_PCT (<= 2.00%)
    beta_scale = leverage_factor if is_leveraged_or_inverse else max(_ONE, leverage_factor)
    beta_scaled_trailing = min(_risk.MAX_STOP_LOSS_PCT, base_trail * beta_scale).quantize(
        _Q6, rounding=ROUND_HALF_UP
    )
    if min_trail_floor_pct is not None:
        if isinstance(min_trail_floor_pct, bool):
            raise ValueError(f"min_trail_floor_pct must be numeric, got {min_trail_floor_pct!r}")
        floor_pct = Decimal(str(min_trail_floor_pct))
        if not floor_pct.is_finite() or floor_pct <= _ZERO:
            raise ValueError(
                f"min_trail_floor_pct must be finite and > 0, got {min_trail_floor_pct!r}"
            )
        beta_scaled_trailing = min(
            _risk.MAX_STOP_LOSS_PCT,
            max(floor_pct, beta_scaled_trailing),
        ).quantize(_Q6, rounding=ROUND_HALF_UP)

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
        if leverage_stage == "STAGE2_VOL_MARGIN":
            effective_notional_pct = min(_ONE, max_notional_pct * leverage_factor)
        elif (
            leverage_stage == "STAGE1_ETF_PROXY"
            and cf is not None
            and (cat_blackout or cat_cap < leverage_factor)
        ):
            notional_scale = min(_ONE, cat_cap / leverage_factor)
            if cat_blackout:
                notional_scale = min(notional_scale, Decimal("0.50"))
            effective_notional_pct = max_notional_pct * notional_scale
        else:
            effective_notional_pct = max_notional_pct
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
        eff_research = sig.research_conviction_score
        if sig.catalyst_factor is not None:
            cf = sig.catalyst_factor
            side_inc = cf.long_incentive_score if sig.side == "LONG" else cf.short_incentive_score
            aligned = (
                (cf.net_directional_bias >= _ZERO)
                if sig.side == "LONG"
                else (cf.net_directional_bias <= _ZERO)
            )
            if aligned and side_inc > _ZERO:
                eff_research = min(Decimal("100"), eff_research + side_inc * Decimal("0.10"))
            elif abs(cf.net_directional_bias) >= Decimal("0.50") and not aligned:
                eff_research = max(_ZERO, eff_research - Decimal("15"))
        blended = blend_conviction_and_scanner_score(
            eff_research,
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


# ---------------------------------------------------------------------------
# ADR-0036: Broker-Aware FINRA 4210 Margin Affordability, RTH House-Money
# Tranche Pyramiding & 15:50 ET Reg-T EOD Trim Kernel (exact Decimal)
# ---------------------------------------------------------------------------

FINRA_LONG_MMR_PER_LEVERAGE: Decimal = Decimal("0.25")
FINRA_SHORT_MMR_PER_LEVERAGE: Decimal = Decimal("0.30")
DEFAULT_STANDARD_LONG_MMR: Decimal = Decimal("0.30")
DEFAULT_STANDARD_SHORT_MMR: Decimal = Decimal("0.50")
DEFAULT_REGT_OVERNIGHT_MULT: Decimal = Decimal("2.00")
DEFAULT_RTH_INTRADAY_MAX_MULT: Decimal = Decimal("4.00")
EOD_REGT_TRIM_LEAD_MINUTES: int = 10
DEFAULT_EOD_REGT_TRIM_MINUTE_ET: int = 16 * 60 - EOD_REGT_TRIM_LEAD_MINUTES  # a 16:00 close
DEFAULT_PYRAMID_MAX_SPREAD_BPS: Decimal = Decimal("6.0")
DEFAULT_PYRAMID_SLIP_BUFFER_PCT: Decimal = Decimal("0.0010")
DEFAULT_PYRAMID_FEE_BUFFER_PCT: Decimal = Decimal("0.0010")


def eod_regt_trim_minute_et(day: date) -> int:
    """The New York minute at which the trim of ``day`` starts: ten before its regular close.

    The close is the one the session classifier uses, so a day that ends at 13:00 trims at 12:50.
    """
    from tier0_sota.engine import us_equity_session_bounds_et

    bounds = us_equity_session_bounds_et(day)
    if bounds is None:
        return DEFAULT_EOD_REGT_TRIM_MINUTE_ET
    close = bounds.regular_close
    return close.hour * 60 + close.minute - EOD_REGT_TRIM_LEAD_MINUTES


def _parse_decimal_opt(value: Any) -> Decimal | None:
    """Parse an arbitrary broker/mock value into a finite Decimal, or None."""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, Decimal):
        return value if value.is_finite() else None
    text = str(value).strip()
    if not text:
        return None
    try:
        dec = Decimal(text)
    except (InvalidOperation, ValueError):
        return None
    return dec if dec.is_finite() else None


def _normalize_symbol_str(value: Any) -> str:
    """Normalize and validate an uppercase US equity/ETF ticker symbol."""
    sym = str(value).strip().upper()
    if not _SYMBOL_RE.match(sym):
        raise ValueError(f"Invalid US equity symbol: {value!r}")
    return sym


def _lookup_proxy_leverage(
    sym: str,
    proxy_registry: Mapping[str, LeveragedProxySpec] | None = None,
) -> tuple[bool, bool, Decimal]:
    """Return (is_leveraged_or_inverse, is_inverse_proxy, etf_leverage_factor) for a symbol."""
    registry = VERIFIED_LEVERAGED_PROXY_MAP if proxy_registry is None else proxy_registry
    for spec in registry.values():
        if spec.long_proxy and spec.long_proxy.strip().upper() == sym:
            return True, False, spec.long_leverage
        if spec.short_proxy and spec.short_proxy.strip().upper() == sym:
            return True, True, spec.short_leverage
    return False, False, _ONE


class BrokerMarginSnapshot(BaseModel):
    """Exact-Decimal snapshot of broker account margin & buying-power headroom."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    equity_usd: Decimal = Field(gt=_ZERO, allow_inf_nan=False)
    last_equity_usd: Decimal | None = Field(default=None, ge=_ZERO, allow_inf_nan=False)
    buying_power_usd: Decimal = Field(allow_inf_nan=False)
    effective_buying_power_usd: Decimal = Field(allow_inf_nan=False)
    regt_buying_power_usd: Decimal = Field(allow_inf_nan=False)
    non_marginable_buying_power_usd: Decimal | None = Field(default=None, allow_inf_nan=False)
    multiplier: Decimal = Field(default=Decimal("1"), ge=_ZERO, allow_inf_nan=False)
    initial_margin_usd: Decimal = Field(default=Decimal("0"), ge=_ZERO, allow_inf_nan=False)
    maintenance_margin_usd: Decimal = Field(default=Decimal("0"), ge=_ZERO, allow_inf_nan=False)
    sma_usd: Decimal = Field(default=Decimal("0"), allow_inf_nan=False)
    intraday_margin_active: bool = False


class AssetMarginPolicy(BaseModel):
    """FINRA Rule 4210 / Reg Notice 09-53 & broker per-asset maintenance margin policy."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    symbol: str
    side: _risk.Side
    marginable: bool
    is_leveraged_or_inverse: bool
    etf_leverage_factor: Decimal = Field(ge=_ONE, allow_inf_nan=False)
    broker_mmr: Decimal = Field(ge=_ZERO, le=_ONE, allow_inf_nan=False)
    finra_floor_mmr: Decimal = Field(ge=_ZERO, le=_ONE, allow_inf_nan=False)
    effective_mmr: Decimal = Field(gt=_ZERO, le=_ONE, allow_inf_nan=False)
    max_asset_notional_mult: Decimal = Field(ge=_ONE, allow_inf_nan=False)
    cash_only: bool


class MarginAffordabilityDecision(BaseModel):
    """Result of fail-closed session + asset + account buying-power affordability check."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    symbol: str
    side: _risk.Side
    session: str
    entry_price: Decimal = Field(gt=_ZERO, allow_inf_nan=False)
    requested_qty: int = Field(ge=0)
    max_affordable_qty: int = Field(ge=0)
    capped_qty: int = Field(ge=0)
    allowed: bool
    reason: str
    effective_mmr: Decimal = Field(gt=_ZERO, le=_ONE, allow_inf_nan=False)
    max_asset_notional_mult: Decimal = Field(ge=_ONE, allow_inf_nan=False)
    effective_notional_mult_cap: Decimal = Field(ge=_ZERO, allow_inf_nan=False)
    session_buying_power_usd: Decimal = Field(allow_inf_nan=False)
    max_affordable_notional_usd: Decimal = Field(ge=_ZERO, allow_inf_nan=False)
    existing_symbol_notional_usd: Decimal = Field(ge=_ZERO, allow_inf_nan=False)
    is_leveraged_or_inverse: bool


class HouseMoneyPyramidInput(BaseModel):
    """Strict input contract for RTH house-money tranche pyramiding."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    symbol: str
    side: _risk.Side
    session: str
    equity_usd: Decimal = Field(gt=_ZERO, allow_inf_nan=False)
    start_equity_usd: Decimal = Field(gt=_ZERO, allow_inf_nan=False)
    existing_qty: int = Field(ge=1)
    avg_entry_price: Decimal = Field(gt=_ZERO, allow_inf_nan=False)
    current_price: Decimal = Field(gt=_ZERO, allow_inf_nan=False)
    current_stop_price: Decimal = Field(gt=_ZERO, allow_inf_nan=False)
    current_lock_tier: int = Field(ge=0)
    unprotected_shares_count: int = Field(default=0, ge=0)
    already_realized_pnl_usd: Decimal = Field(default=Decimal("0"), allow_inf_nan=False)
    macro_regime: Literal[-1, 0, 1]
    crash_detected: bool = False
    stress_vix_level: Decimal | None = Field(default=None, ge=_ZERO, allow_inf_nan=False)
    research_conviction_score: Decimal = Field(ge=_ZERO, le=Decimal("100"), allow_inf_nan=False)
    target_vol_annual: Decimal = Field(default=Decimal("0.20"), gt=_ZERO, allow_inf_nan=False)
    realized_vol_annual: Decimal = Field(default=Decimal("0.15"), gt=_ZERO, allow_inf_nan=False)
    natr_pct: Decimal = Field(
        default=Decimal("0.0120"), ge=_ZERO, le=Decimal("0.50"), allow_inf_nan=False
    )
    spread_bps: Decimal = Field(default=Decimal("3.0"), ge=_ZERO, allow_inf_nan=False)
    minute_of_day_et: int = Field(default=11 * 60, ge=0, le=24 * 60)
    trim_start_minute_et: int = Field(default=DEFAULT_EOD_REGT_TRIM_MINUTE_ET, ge=0, le=24 * 60)
    is_leveraged_or_inverse: bool = False
    tranche_risk_per_trade_pct: Decimal = Field(
        default=Decimal("0.0050"), gt=_ZERO, le=_ONE, allow_inf_nan=False
    )
    tranche_max_notional_pct: Decimal = Field(
        default=Decimal("1.00"), gt=_ZERO, le=Decimal("1.00"), allow_inf_nan=False
    )
    max_cumulative_notional_mult: Decimal = Field(
        default=DEFAULT_RTH_INTRADAY_MAX_MULT,
        gt=_ZERO,
        le=Decimal("4.00"),
        allow_inf_nan=False,
    )
    max_spread_bps: Decimal = Field(
        default=DEFAULT_PYRAMID_MAX_SPREAD_BPS, ge=_ZERO, allow_inf_nan=False
    )
    slip_buffer_pct: Decimal = Field(
        default=DEFAULT_PYRAMID_SLIP_BUFFER_PCT, ge=_ZERO, lt=_ONE, allow_inf_nan=False
    )
    fee_buffer_pct: Decimal = Field(
        default=DEFAULT_PYRAMID_FEE_BUFFER_PCT, ge=_ZERO, lt=_ONE, allow_inf_nan=False
    )
    catalyst_factor: PrePlannedCatalystFactorV1 | None = None
    paper_only: Literal[True] = True
    live_execution_enabled: Literal[False] = False

    @field_validator("symbol", mode="before")
    @classmethod
    def _normalize_symbol(cls, value: Any) -> str:
        return _normalize_symbol_str(value)


class HouseMoneyPyramidPlan(BaseModel):
    """Exact pooled-risk & margin-bounded output of RTH house-money tranche evaluation."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    symbol: str
    side: _risk.Side
    allowed: bool
    blocked_reason: str | None = None
    add_qty: int = Field(ge=0)
    total_qty_after: int = Field(ge=1)
    tranche_stop_price: Decimal | None = Field(default=None, gt=_ZERO, allow_inf_nan=False)
    pooled_stop_price: Decimal = Field(gt=_ZERO, allow_inf_nan=False)
    pooled_avg_entry_price: Decimal = Field(gt=_ZERO, allow_inf_nan=False)
    worst_case_pooled_loss_usd: Decimal = Field(ge=_ZERO, allow_inf_nan=False)
    worst_case_account_drawdown_pct: Decimal = Field(ge=_ZERO, allow_inf_nan=False)
    cumulative_notional_usd: Decimal = Field(ge=_ZERO, allow_inf_nan=False)
    cumulative_notional_mult: Decimal = Field(ge=_ZERO, allow_inf_nan=False)
    requires_eod_regt_trim: bool
    unprotected_shares_count: Literal[0] = 0


class RegTCloseTrimPlan(BaseModel):
    """15:50 ET Reg-T overnight cap trim plan preserving exact share-ceiling compliance."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    symbol: str
    side: _risk.Side
    current_qty: int = Field(ge=0)
    mark_price: Decimal = Field(gt=_ZERO, allow_inf_nan=False)
    current_notional_usd: Decimal = Field(ge=_ZERO, allow_inf_nan=False)
    regt_overnight_notional_cap_usd: Decimal = Field(ge=_ZERO, allow_inf_nan=False)
    trim_required: bool
    trim_qty: int = Field(ge=0)
    remaining_qty: int = Field(ge=0)
    remaining_notional_usd: Decimal = Field(ge=_ZERO, allow_inf_nan=False)
    reason: str
    unprotected_shares_count: Literal[0] = 0


class AccountRegTPositionInput(BaseModel):
    """Position input for account-wide 15:50 ET Reg-T overnight trim allocation."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    symbol: str
    side: _risk.Side
    current_qty: int = Field(ge=0)
    fractional_qty: Decimal = Field(default=_ZERO, ge=_ZERO, allow_inf_nan=False)
    mark_price: Decimal = Field(gt=_ZERO, allow_inf_nan=False)
    asset_policy: AssetMarginPolicy | None = None
    trimmable: bool = True
    projected_qty_override: int | None = Field(default=None, ge=0)

    @field_validator("symbol", mode="before")
    @classmethod
    def _normalize_symbol(cls, value: Any) -> str:
        return _normalize_symbol_str(value)


def extract_broker_margin_snapshot(account: Any) -> BrokerMarginSnapshot | None:
    """Extract an exact-Decimal BrokerMarginSnapshot from an Alpaca TradeAccount or stub.

    Resilient to ``daytrading_buying_power=None`` (Alpaca 2026-07-06 API migration).
    Returns ``None`` when finite positive equity is absent or none of the four buying-power
    fields are present and non-None (preserving backward compatibility with minimal stubs).
    """
    if account is None:
        return None
    equity_usd = _parse_decimal_opt(getattr(account, "equity", None))
    if equity_usd is None or equity_usd <= _ZERO:
        return None

    buying_power = _parse_decimal_opt(getattr(account, "buying_power", None))
    effective_buying_power = _parse_decimal_opt(getattr(account, "effective_buying_power", None))
    regt_buying_power = _parse_decimal_opt(getattr(account, "regt_buying_power", None))
    non_marginable_bp = _parse_decimal_opt(getattr(account, "non_marginable_buying_power", None))

    if (
        buying_power is None
        and effective_buying_power is None
        and regt_buying_power is None
        and non_marginable_bp is None
    ):
        return None

    bp = next(
        val
        for val in (buying_power, effective_buying_power, regt_buying_power, non_marginable_bp)
        if val is not None
    )
    eff_bp = effective_buying_power if effective_buying_power is not None else bp
    if regt_buying_power is not None:
        regt_bp = regt_buying_power
    elif non_marginable_bp is not None:
        regt_bp = non_marginable_bp
    else:
        regt_bp = min(bp, equity_usd * DEFAULT_REGT_OVERNIGHT_MULT)

    last_equity_raw = _parse_decimal_opt(getattr(account, "last_equity", None))
    last_equity_usd = (
        last_equity_raw if last_equity_raw is not None and last_equity_raw >= _ZERO else None
    )
    multiplier_raw = _parse_decimal_opt(getattr(account, "multiplier", None))
    multiplier = multiplier_raw if multiplier_raw is not None and multiplier_raw >= _ZERO else _ONE
    initial_margin_raw = _parse_decimal_opt(getattr(account, "initial_margin", None))
    initial_margin_usd = (
        initial_margin_raw
        if initial_margin_raw is not None and initial_margin_raw >= _ZERO
        else _ZERO
    )
    maint_margin_raw = _parse_decimal_opt(getattr(account, "maintenance_margin", None))
    maintenance_margin_usd = (
        maint_margin_raw if maint_margin_raw is not None and maint_margin_raw >= _ZERO else _ZERO
    )
    sma_raw = _parse_decimal_opt(getattr(account, "sma", None))
    sma_usd = sma_raw if sma_raw is not None else _ZERO

    intraday_margin_active = multiplier > Decimal("2") and equity_usd >= Decimal("2000")

    return BrokerMarginSnapshot(
        equity_usd=equity_usd,
        last_equity_usd=last_equity_usd,
        buying_power_usd=bp,
        effective_buying_power_usd=eff_bp,
        regt_buying_power_usd=regt_bp,
        non_marginable_buying_power_usd=non_marginable_bp,
        multiplier=multiplier,
        initial_margin_usd=initial_margin_usd,
        maintenance_margin_usd=maintenance_margin_usd,
        sma_usd=sma_usd,
        intraday_margin_active=intraday_margin_active,
    )


def _extract_deprecated_asset_mmr(asset: Any) -> Decimal | None:
    """Read legacy ``maintenance_margin_requirement`` without Pydantic DeprecationWarning."""
    fields_set = getattr(asset, "model_fields_set", None)
    if isinstance(fields_set, (set, frozenset)):
        if "maintenance_margin_requirement" not in fields_set:
            return None
        return _parse_decimal_opt(vars(asset).get("maintenance_margin_requirement"))
    return _parse_decimal_opt(getattr(asset, "maintenance_margin_requirement", None))


def extract_asset_margin_policy(
    asset: Any,
    *,
    side: _risk.Side = "LONG",
    symbol: str | None = None,
    proxy_registry: Mapping[str, LeveragedProxySpec] | None = None,
) -> AssetMarginPolicy:
    """Compute effective maintenance margin and notional multiplier cap under FINRA 4210."""
    if side not in ("LONG", "SHORT"):
        raise ValueError(f"Unsupported side: {side!r}")
    raw_sym = symbol if symbol is not None else getattr(asset, "symbol", "")
    sym = _normalize_symbol_str(raw_sym)

    is_leveraged_or_inverse, is_inverse_proxy, etf_leverage_factor = _lookup_proxy_leverage(
        sym, proxy_registry
    )

    raw_marginable = getattr(asset, "marginable", None) if asset is not None else None
    marginable = raw_marginable is not False

    if not marginable:
        broker_mmr = Decimal("1.00")
    else:
        primary_attr = "margin_requirement_long" if side == "LONG" else "margin_requirement_short"
        parsed_mmr = (
            _parse_decimal_opt(getattr(asset, primary_attr, None)) if asset is not None else None
        )
        if parsed_mmr is None and asset is not None:
            parsed_mmr = _extract_deprecated_asset_mmr(asset)
        if parsed_mmr is None:
            broker_mmr = DEFAULT_STANDARD_LONG_MMR if side == "LONG" else DEFAULT_STANDARD_SHORT_MMR
        else:
            normalized = parsed_mmr / Decimal("100") if parsed_mmr > _ONE else parsed_mmr
            broker_mmr = min(_ONE, max(_ZERO, normalized))

    if is_leveraged_or_inverse:
        per_lev_mmr = (
            FINRA_SHORT_MMR_PER_LEVERAGE
            if (side == "SHORT" or is_inverse_proxy)
            else FINRA_LONG_MMR_PER_LEVERAGE
        )
        finra_floor_mmr = min(_ONE, per_lev_mmr * etf_leverage_factor)
    else:
        finra_floor_mmr = (
            FINRA_LONG_MMR_PER_LEVERAGE if side == "LONG" else FINRA_SHORT_MMR_PER_LEVERAGE
        )

    effective_mmr = min(_ONE, max(broker_mmr, finra_floor_mmr))
    cash_only = (not marginable) or (effective_mmr >= _ONE)
    max_asset_notional_mult = (_ONE / effective_mmr).quantize(_Q4, rounding=ROUND_FLOOR)

    return AssetMarginPolicy(
        symbol=sym,
        side=side,
        marginable=marginable,
        is_leveraged_or_inverse=is_leveraged_or_inverse,
        etf_leverage_factor=etf_leverage_factor,
        broker_mmr=broker_mmr,
        finra_floor_mmr=finra_floor_mmr,
        effective_mmr=effective_mmr,
        max_asset_notional_mult=max_asset_notional_mult,
        cash_only=cash_only,
    )


def evaluate_broker_margin_affordability(
    *,
    snapshot: BrokerMarginSnapshot,
    asset_policy: AssetMarginPolicy,
    session: str,
    entry_price: Decimal,
    requested_qty: int,
    existing_symbol_notional_usd: Decimal = Decimal("0"),
    disallow_leveraged_etf_margin: bool = True,
) -> MarginAffordabilityDecision:
    """Evaluate fail-closed broker margin affordability across session & FINRA 4210 bounds."""
    entry = _risk._validate_positive_decimal(entry_price, "entry_price")
    if isinstance(requested_qty, bool) or requested_qty < 0:
        raise ValueError(f"requested_qty must be >= 0, got {requested_qty!r}")
    existing_notional = _risk._validate_finite_decimal(
        existing_symbol_notional_usd, "existing_symbol_notional_usd"
    )
    if existing_notional < _ZERO:
        raise ValueError(f"existing_symbol_notional_usd must be >= 0, got {existing_notional!r}")

    session_norm = str(session).strip().upper()
    if session_norm == "CLOSED":
        return MarginAffordabilityDecision(
            symbol=asset_policy.symbol,
            side=asset_policy.side,
            session=session_norm,
            entry_price=entry,
            requested_qty=requested_qty,
            max_affordable_qty=0,
            capped_qty=0,
            allowed=False,
            reason="SESSION_CLOSED",
            effective_mmr=asset_policy.effective_mmr,
            max_asset_notional_mult=asset_policy.max_asset_notional_mult,
            effective_notional_mult_cap=_ZERO,
            session_buying_power_usd=_ZERO,
            max_affordable_notional_usd=_ZERO,
            existing_symbol_notional_usd=existing_notional,
            is_leveraged_or_inverse=asset_policy.is_leveraged_or_inverse,
        )

    if asset_policy.cash_only:
        session_bp = (
            snapshot.non_marginable_buying_power_usd
            if snapshot.non_marginable_buying_power_usd is not None
            else min(snapshot.equity_usd, snapshot.effective_buying_power_usd)
        )
        eff_mult = Decimal("1.00")
        max_notional = max(_ZERO, min(session_bp, snapshot.equity_usd))
    else:
        eff_mult = asset_policy.max_asset_notional_mult
        if asset_policy.is_leveraged_or_inverse and disallow_leveraged_etf_margin:
            eff_mult = min(eff_mult, Decimal("1.00"))
        if session_norm != "RTH":
            session_bp = min(snapshot.regt_buying_power_usd, snapshot.effective_buying_power_usd)
            eff_mult = min(eff_mult, DEFAULT_REGT_OVERNIGHT_MULT)
        else:
            session_bp = snapshot.effective_buying_power_usd
            if snapshot.multiplier > _ZERO:
                eff_mult = min(eff_mult, snapshot.multiplier)
        max_notional = max(_ZERO, min(session_bp, snapshot.equity_usd * eff_mult))

    remaining_notional = max(_ZERO, max_notional - existing_notional)
    max_affordable_qty = int((remaining_notional / entry).to_integral_value(rounding=ROUND_FLOOR))
    capped_qty = min(requested_qty, max_affordable_qty)
    allowed = requested_qty > 0 and requested_qty <= max_affordable_qty

    if allowed:
        reason = "OK"
    else:
        total_requested_notional = existing_notional + Decimal(requested_qty) * entry
        equity_mult_cap = snapshot.equity_usd * eff_mult
        if asset_policy.cash_only and total_requested_notional > snapshot.equity_usd:
            reason = "NON_MARGINABLE_CASH_ONLY_CAP"
        elif (
            asset_policy.is_leveraged_or_inverse
            and total_requested_notional > equity_mult_cap
            and (disallow_leveraged_etf_margin or session_bp >= total_requested_notional)
        ):
            reason = "LEVERAGED_ETF_MARGIN_CAPPED"
        elif session_norm != "RTH" and (
            total_requested_notional > equity_mult_cap
            or snapshot.regt_buying_power_usd < total_requested_notional
        ):
            reason = "EXTENDED_HOURS_REGT_CAP"
        else:
            reason = "INSUFFICIENT_BUYING_POWER"

    return MarginAffordabilityDecision(
        symbol=asset_policy.symbol,
        side=asset_policy.side,
        session=session_norm,
        entry_price=entry,
        requested_qty=requested_qty,
        max_affordable_qty=max_affordable_qty,
        capped_qty=capped_qty,
        allowed=allowed,
        reason=reason,
        effective_mmr=asset_policy.effective_mmr,
        max_asset_notional_mult=asset_policy.max_asset_notional_mult,
        effective_notional_mult_cap=eff_mult.quantize(_Q4, rounding=ROUND_FLOOR),
        session_buying_power_usd=session_bp,
        max_affordable_notional_usd=max_notional,
        existing_symbol_notional_usd=existing_notional,
        is_leveraged_or_inverse=asset_policy.is_leveraged_or_inverse,
    )


def _compute_pooled_loss_and_dd(
    *,
    req: HouseMoneyPyramidInput,
    pooled_stop: Decimal,
    add_qty: int,
) -> tuple[Decimal, Decimal, Decimal]:
    """Compute (worst_exit, pooled_loss_usd, total_dd_pct) for an existing + add tranche."""
    worst_exit = (
        pooled_stop * (_ONE - req.slip_buffer_pct)
        if req.side == "LONG"
        else pooled_stop * (_ONE + req.slip_buffer_pct)
    )
    existing_pnl = Decimal(req.existing_qty) * (
        (worst_exit - req.avg_entry_price)
        if req.side == "LONG"
        else (req.avg_entry_price - worst_exit)
    )
    tranche_pnl = Decimal(add_qty) * (
        (worst_exit - req.current_price) if req.side == "LONG" else (req.current_price - worst_exit)
    )
    pooled_loss_usd = max(_ZERO, -(existing_pnl + tranche_pnl))
    prior_loss_usd = max(_ZERO, -req.already_realized_pnl_usd)
    total_dd_pct = (prior_loss_usd + pooled_loss_usd) / req.start_equity_usd
    return worst_exit, pooled_loss_usd, total_dd_pct


def _blocked_pyramid_plan(
    req: HouseMoneyPyramidInput,
    reason: str,
    *,
    tranche_stop_price: Decimal | None = None,
    pooled_stop_price: Decimal | None = None,
) -> HouseMoneyPyramidPlan:
    eff_pooled_stop = pooled_stop_price if pooled_stop_price is not None else req.current_stop_price
    _, pooled_loss_usd, total_dd_pct = _compute_pooled_loss_and_dd(
        req=req, pooled_stop=eff_pooled_stop, add_qty=0
    )
    cum_notional = (Decimal(req.existing_qty) * req.current_price).quantize(
        _Q4, rounding=ROUND_HALF_UP
    )
    cum_mult = (cum_notional / req.equity_usd).quantize(_Q4, rounding=ROUND_HALF_UP)
    return HouseMoneyPyramidPlan(
        symbol=req.symbol,
        side=req.side,
        allowed=False,
        blocked_reason=reason,
        add_qty=0,
        total_qty_after=req.existing_qty,
        tranche_stop_price=tranche_stop_price,
        pooled_stop_price=eff_pooled_stop,
        pooled_avg_entry_price=req.avg_entry_price.quantize(_Q4, rounding=ROUND_HALF_UP),
        worst_case_pooled_loss_usd=pooled_loss_usd.quantize(_Q4, rounding=ROUND_HALF_UP),
        worst_case_account_drawdown_pct=total_dd_pct.quantize(_Q6, rounding=ROUND_HALF_UP),
        cumulative_notional_usd=cum_notional,
        cumulative_notional_mult=cum_mult,
        requires_eod_regt_trim=cum_mult > DEFAULT_REGT_OVERNIGHT_MULT,
        unprotected_shares_count=0,
    )


def evaluate_house_money_pyramid_tranche(
    req: HouseMoneyPyramidInput,
    *,
    margin_snapshot: BrokerMarginSnapshot | None = None,
    asset_policy: AssetMarginPolicy | None = None,
    drawdown_breaker: _risk.DailyDrawdownBreaker | None = None,
    rate_budget: _risk.ProtectiveExitRateBudget | None = None,
    now_s: float = 0.0,
    proxy_registry: Mapping[str, LeveragedProxySpec] | None = None,
    paper_record_only: bool = False,
) -> HouseMoneyPyramidPlan:
    """Evaluate RTH house-money pyramiding with exact pooled-netting drawdown fuse proof."""
    # 1. Zero unprotected shares invariant
    if req.unprotected_shares_count != 0:
        return _blocked_pyramid_plan(req, "UNPROTECTED_SHARES_PRESENT")

    # 2. RTH-only pyramiding
    if req.session != "RTH":
        return _blocked_pyramid_plan(req, "RTH_ONLY_FOR_PYRAMID")

    # 3. EOD Reg-T trim window freeze (>= 15:50 ET on a regular day)
    if req.minute_of_day_et >= req.trim_start_minute_et:
        return _blocked_pyramid_plan(req, "EOD_REGT_TRIM_WINDOW_NO_NEW_PYRAMID")

    # 4. Never stack margin / pyramid on leveraged or inverse ETFs
    is_proxy_sym, _, _ = _lookup_proxy_leverage(req.symbol, proxy_registry)
    if (
        req.is_leveraged_or_inverse
        or is_proxy_sym
        or (asset_policy is not None and asset_policy.is_leveraged_or_inverse)
    ):
        return _blocked_pyramid_plan(req, "LEVERAGED_ETF_PYRAMID_FORBIDDEN")

    # 5. Profit lock tier must be earned (>= 1)
    if req.current_lock_tier < 1:
        return _blocked_pyramid_plan(req, "PROFIT_LOCK_TIER_NOT_EARNED")

    # 6. Existing stop MUST strictly protect BE + fee buffer
    if req.side == "LONG":
        if req.current_stop_price < req.avg_entry_price * (_ONE + req.fee_buffer_pct):
            return _blocked_pyramid_plan(req, "EXISTING_STOP_BELOW_BREAKEVEN_PLUS_FEE")
    elif req.current_stop_price > req.avg_entry_price * (_ONE - req.fee_buffer_pct):
        return _blocked_pyramid_plan(req, "EXISTING_STOP_BELOW_BREAKEVEN_PLUS_FEE")

    # 7. Timing gates
    if (
        req.crash_detected
        or (req.side == "LONG" and req.macro_regime != 1)
        or (req.side == "SHORT" and req.macro_regime != -1)
        or (req.stress_vix_level is not None and req.stress_vix_level >= Decimal("25"))
    ):
        return _blocked_pyramid_plan(req, "REGIME_OR_STRESS_VETO")
    if req.research_conviction_score < MIN_PROXY_CONVICTION_SCORE:
        return _blocked_pyramid_plan(req, "CONVICTION_BELOW_THRESHOLD")
    if req.target_vol_annual / req.realized_vol_annual <= _ONE:
        return _blocked_pyramid_plan(req, "REALIZED_VOL_EXCEEDS_TARGET")
    if req.spread_bps > req.max_spread_bps:
        return _blocked_pyramid_plan(req, "SPREAD_ABOVE_ULTRA_LIQUID_LIMIT")

    # 8. Risk gate (latched drawdown fuse: breaker OR already-realized loss >= 1.50%)
    prior_loss_usd = max(_ZERO, -req.already_realized_pnl_usd)
    if not paper_record_only and (
        (drawdown_breaker is not None and not drawdown_breaker.allow_entry())
        or prior_loss_usd / req.start_equity_usd >= _risk.DAILY_DRAWDOWN_BREAKER_PCT
    ):
        return _blocked_pyramid_plan(req, "DAILY_DRAWDOWN_FUSE_TRIPPED")

    # 8b. Catalyst blackout / binary-event veto
    if req.catalyst_factor is not None:
        if req.catalyst_factor.symbol not in (req.symbol, "*"):
            return _blocked_pyramid_plan(req, "CATALYST_SYMBOL_MISMATCH")
        if (
            req.catalyst_factor.event_blackout_active
            or req.catalyst_factor.binary_event_haircut >= Decimal("0.30")
        ):
            return _blocked_pyramid_plan(req, "CATALYST_EVENT_BLACKOUT_OR_BINARY_VETO")
        if req.catalyst_factor.auto_leverage_multiplier_cap < _ONE:
            return _blocked_pyramid_plan(req, "CATALYST_LEVERAGE_CAP_BELOW_1X")

    # 9. Sizing & Pooled Netting Fuse Proof (delegating stops & sizing to immutable risk.py)
    trail_pct = _compute_base_trailing_pct(req.natr_pct)
    if req.catalyst_factor is not None:
        trail_pct = min(
            _risk.MAX_STOP_LOSS_PCT,
            max(
                Decimal("0.0010"),
                (trail_pct / req.catalyst_factor.trailing_tightness_mult).quantize(
                    _Q6, rounding=ROUND_HALF_UP
                ),
            ),
        )
    desired_tranche_stop = (
        req.current_price * (_ONE - trail_pct)
        if req.side == "LONG"
        else req.current_price * (_ONE + trail_pct)
    )
    tranche_stop = _risk.compute_capped_stop_price(
        entry_price=req.current_price,
        side=req.side,
        desired_stop=desired_tranche_stop,
        max_loss_pct=_risk.MAX_STOP_LOSS_PCT,
    )
    pooled_stop = (
        max(req.current_stop_price, tranche_stop)
        if req.side == "LONG"
        else min(req.current_stop_price, tranche_stop)
    )

    base_add_qty = _risk.size_position_by_risk(
        equity=req.equity_usd,
        entry_price=req.current_price,
        stop_price=tranche_stop,
        risk_per_trade_pct=req.tranche_risk_per_trade_pct,
        max_notional_pct=req.tranche_max_notional_pct,
    )

    existing_notional = Decimal(req.existing_qty) * req.current_price
    max_cum_notional = req.equity_usd * req.max_cumulative_notional_mult
    remaining_cum_notional = max(_ZERO, max_cum_notional - existing_notional)
    max_qty_by_cum = int(
        (remaining_cum_notional / req.current_price).to_integral_value(rounding=ROUND_FLOOR)
    )
    candidate_qty = min(base_add_qty, max_qty_by_cum)

    if margin_snapshot is not None and asset_policy is not None:
        aff = evaluate_broker_margin_affordability(
            snapshot=margin_snapshot,
            asset_policy=asset_policy,
            session=req.session,
            entry_price=req.current_price,
            requested_qty=candidate_qty,
            existing_symbol_notional_usd=existing_notional,
            disallow_leveraged_etf_margin=True,
        )
        candidate_qty = min(candidate_qty, aff.max_affordable_qty)

    # Exact closed-form pooled worst-case fuse cap: total_dd_pct <= DAILY_DRAWDOWN_BREAKER_PCT
    worst_exit, _, _ = _compute_pooled_loss_and_dd(req=req, pooled_stop=pooled_stop, add_qty=0)
    existing_pnl = Decimal(req.existing_qty) * (
        (worst_exit - req.avg_entry_price)
        if req.side == "LONG"
        else (req.avg_entry_price - worst_exit)
    )
    per_share_tranche_pnl = (
        (worst_exit - req.current_price) if req.side == "LONG" else (req.current_price - worst_exit)
    )
    max_allowed_total_loss_usd = req.start_equity_usd * _risk.DAILY_DRAWDOWN_BREAKER_PCT
    # PAPER keeps the position's own risk bound and reports the full cumulative
    # drawdown below. Prior realized losses do not reduce a new tranche.
    max_allowed_pooled_loss_usd = max_allowed_total_loss_usd - (
        _ZERO if paper_record_only else prior_loss_usd
    )

    if max_allowed_pooled_loss_usd < _ZERO:
        max_qty_by_fuse = 0
    elif per_share_tranche_pnl >= _ZERO:
        max_qty_by_fuse = 0 if -existing_pnl > max_allowed_pooled_loss_usd else candidate_qty
    else:
        per_share_loss = -per_share_tranche_pnl
        headroom = max_allowed_pooled_loss_usd + existing_pnl
        if headroom < per_share_loss:
            max_qty_by_fuse = 0
        else:
            max_qty_by_fuse = int(
                (headroom / per_share_loss).to_integral_value(rounding=ROUND_FLOOR)
            )

    add_qty = max(0, min(candidate_qty, max_qty_by_fuse))
    while add_qty > 0:
        _, check_loss, check_dd = _compute_pooled_loss_and_dd(
            req=req, pooled_stop=pooled_stop, add_qty=add_qty
        )
        if paper_record_only:
            check_dd = check_loss / req.start_equity_usd
        if check_dd <= _risk.DAILY_DRAWDOWN_BREAKER_PCT:
            break
        add_qty -= 1

    if add_qty < 1:
        return _blocked_pyramid_plan(
            req,
            "POOLED_FUSE_OR_MARGIN_BUDGET_EXHAUSTED",
            tranche_stop_price=tranche_stop,
            pooled_stop_price=pooled_stop,
        )

    if rate_budget is not None and not rate_budget.try_consume(now_s, is_exit=False):
        return _blocked_pyramid_plan(
            req,
            "PROTECTIVE_EXIT_RATE_RESERVE_ONLY",
            tranche_stop_price=tranche_stop,
            pooled_stop_price=pooled_stop,
        )

    total_qty_after = req.existing_qty + add_qty
    pooled_avg_entry = (
        (Decimal(req.existing_qty) * req.avg_entry_price + Decimal(add_qty) * req.current_price)
        / Decimal(total_qty_after)
    ).quantize(_Q4, rounding=ROUND_HALF_UP)
    _, pooled_loss_usd, total_dd_pct = _compute_pooled_loss_and_dd(
        req=req, pooled_stop=pooled_stop, add_qty=add_qty
    )
    cum_notional = (Decimal(total_qty_after) * req.current_price).quantize(
        _Q4, rounding=ROUND_HALF_UP
    )
    cum_mult = (cum_notional / req.equity_usd).quantize(_Q4, rounding=ROUND_HALF_UP)

    return HouseMoneyPyramidPlan(
        symbol=req.symbol,
        side=req.side,
        allowed=True,
        blocked_reason=None,
        add_qty=add_qty,
        total_qty_after=total_qty_after,
        tranche_stop_price=tranche_stop,
        pooled_stop_price=pooled_stop,
        pooled_avg_entry_price=pooled_avg_entry,
        worst_case_pooled_loss_usd=pooled_loss_usd.quantize(_Q4, rounding=ROUND_HALF_UP),
        worst_case_account_drawdown_pct=total_dd_pct.quantize(_Q6, rounding=ROUND_HALF_UP),
        cumulative_notional_usd=cum_notional,
        cumulative_notional_mult=cum_mult,
        requires_eod_regt_trim=cum_mult > DEFAULT_REGT_OVERNIGHT_MULT,
        unprotected_shares_count=0,
    )


def _effective_account_regt_overnight_mult(
    snapshot: BrokerMarginSnapshot,
    regt_overnight_mult: Decimal,
) -> Decimal:
    """Resolve effective account-level overnight Reg-T multiplier (1x <$2k or cash, else <=2x)."""
    if snapshot.equity_usd < Decimal("2000") or snapshot.multiplier <= _ONE:
        return min(_ONE, regt_overnight_mult)
    return min(regt_overnight_mult, snapshot.multiplier)


def plan_eod_regt_trim(
    *,
    symbol: str,
    side: _risk.Side,
    current_qty: int,
    mark_price: Decimal,
    snapshot: BrokerMarginSnapshot,
    asset_policy: AssetMarginPolicy,
    minute_of_day_et: int,
    trim_start_minute_et: int = DEFAULT_EOD_REGT_TRIM_MINUTE_ET,
    regt_overnight_mult: Decimal = DEFAULT_REGT_OVERNIGHT_MULT,
    catalyst_factor: PrePlannedCatalystFactorV1 | None = None,
) -> RegTCloseTrimPlan:
    """Plan the 15:50 ET Reg-T overnight trim using ROUND_CEILING share precision."""
    sym = _normalize_symbol_str(symbol)
    if side not in ("LONG", "SHORT"):
        raise ValueError(f"Unsupported side: {side!r}")
    if isinstance(current_qty, bool) or current_qty < 0:
        raise ValueError(f"current_qty must be >= 0, got {current_qty!r}")
    mark = _risk._validate_positive_decimal(mark_price, "mark_price")
    if isinstance(minute_of_day_et, bool) or minute_of_day_et < 0:
        raise ValueError(f"minute_of_day_et must be >= 0, got {minute_of_day_et!r}")
    if isinstance(trim_start_minute_et, bool) or trim_start_minute_et < 0:
        raise ValueError(f"trim_start_minute_et must be >= 0, got {trim_start_minute_et!r}")
    if catalyst_factor is not None and catalyst_factor.symbol not in (sym, "*"):
        raise ValueError(
            f"Catalyst factor symbol {catalyst_factor.symbol!r} does not match position {sym!r}"
        )
    overnight_mult = _effective_account_regt_overnight_mult(
        snapshot, _risk._validate_positive_decimal(regt_overnight_mult, "regt_overnight_mult")
    )

    current_notional = (Decimal(current_qty) * mark).quantize(_Q4, rounding=ROUND_HALF_UP)
    if asset_policy.cash_only:
        eff_overnight_mult = min(_ONE, asset_policy.max_asset_notional_mult)
    else:
        eff_overnight_mult = min(overnight_mult, asset_policy.max_asset_notional_mult)
        if asset_policy.is_leveraged_or_inverse:
            eff_overnight_mult = min(eff_overnight_mult, _ONE)
    if catalyst_factor is not None:
        if catalyst_factor.event_blackout_active:
            eff_overnight_mult = min(
                eff_overnight_mult, _ONE, catalyst_factor.auto_leverage_multiplier_cap
            )
        elif catalyst_factor.auto_leverage_multiplier_cap < eff_overnight_mult:
            eff_overnight_mult = min(
                eff_overnight_mult, catalyst_factor.auto_leverage_multiplier_cap
            )
    cap = (snapshot.equity_usd * eff_overnight_mult).quantize(_Q4, rounding=ROUND_FLOOR)

    if minute_of_day_et < trim_start_minute_et:
        trim_required = False
        trim_qty = 0
        remaining_qty = current_qty
        reason = "BEFORE_EOD_REGT_TRIM_WINDOW"
    elif current_qty <= 0 or current_notional <= cap:
        trim_required = False
        trim_qty = 0
        remaining_qty = current_qty
        reason = "WITHIN_REGT_OVERNIGHT_CAP"
    else:
        excess = current_notional - cap
        trim_qty = min(
            current_qty,
            int((excess / mark).to_integral_value(rounding=ROUND_CEILING)),
        )
        remaining_qty = current_qty - trim_qty
        trim_required = trim_qty > 0
        reason = "EOD_REGT_OVERNIGHT_CAP_TRIM"

    remaining_notional = (Decimal(remaining_qty) * mark).quantize(_Q4, rounding=ROUND_HALF_UP)

    return RegTCloseTrimPlan(
        symbol=sym,
        side=side,
        current_qty=current_qty,
        mark_price=mark,
        current_notional_usd=current_notional,
        regt_overnight_notional_cap_usd=cap,
        trim_required=trim_required,
        trim_qty=trim_qty,
        remaining_qty=remaining_qty,
        remaining_notional_usd=remaining_notional,
        reason=reason,
        unprotected_shares_count=0,
    )


def plan_account_eod_regt_trims(
    *,
    positions: Sequence[AccountRegTPositionInput],
    snapshot: BrokerMarginSnapshot,
    minute_of_day_et: int,
    trim_start_minute_et: int = DEFAULT_EOD_REGT_TRIM_MINUTE_ET,
    regt_overnight_mult: Decimal = DEFAULT_REGT_OVERNIGHT_MULT,
    catalyst_factors: Mapping[str, PrePlannedCatalystFactorV1] | None = None,
) -> dict[str, RegTCloseTrimPlan]:
    """Plan account-level 15:50 ET Reg-T trims so aggregate overnight notional <= Reg-T cap."""
    if isinstance(minute_of_day_et, bool) or minute_of_day_et < 0:
        raise ValueError(f"minute_of_day_et must be >= 0, got {minute_of_day_et!r}")
    if isinstance(trim_start_minute_et, bool) or trim_start_minute_et < 0:
        raise ValueError(f"trim_start_minute_et must be >= 0, got {trim_start_minute_et!r}")
    overnight_mult = _effective_account_regt_overnight_mult(
        snapshot, _risk._validate_positive_decimal(regt_overnight_mult, "regt_overnight_mult")
    )
    account_cap = (snapshot.equity_usd * overnight_mult).quantize(_Q4, rounding=ROUND_FLOOR)

    seen: set[str] = set()
    sym_plans: dict[str, RegTCloseTrimPlan] = {}
    for item in positions:
        if item.symbol in seen:
            raise ValueError(f"Duplicate symbol in account positions: {item.symbol}")
        seen.add(item.symbol)
        if item.trimmable:
            if item.asset_policy is None:
                raise ValueError(f"asset_policy is required for trimmable position {item.symbol}")
            item_cf = catalyst_factors.get(item.symbol) if catalyst_factors is not None else None
            sym_plans[item.symbol] = plan_eod_regt_trim(
                symbol=item.symbol,
                side=item.side,
                current_qty=item.current_qty,
                mark_price=item.mark_price,
                snapshot=snapshot,
                asset_policy=item.asset_policy,
                minute_of_day_et=minute_of_day_et,
                trim_start_minute_et=trim_start_minute_et,
                regt_overnight_mult=overnight_mult,
                catalyst_factor=item_cf,
            )
        else:
            cur_notional = (Decimal(item.current_qty) * item.mark_price).quantize(
                _Q4, rounding=ROUND_HALF_UP
            )
            proj_qty = (
                min(item.current_qty, item.projected_qty_override)
                if item.projected_qty_override is not None
                else item.current_qty
            )
            proj_notional = (Decimal(proj_qty) * item.mark_price).quantize(
                _Q4, rounding=ROUND_HALF_UP
            )
            sym_plans[item.symbol] = RegTCloseTrimPlan(
                symbol=item.symbol,
                side=item.side,
                current_qty=item.current_qty,
                mark_price=item.mark_price,
                current_notional_usd=cur_notional,
                regt_overnight_notional_cap_usd=account_cap,
                trim_required=False,
                trim_qty=0,
                remaining_qty=proj_qty,
                remaining_notional_usd=proj_notional,
                reason="BEFORE_EOD_REGT_TRIM_WINDOW"
                if minute_of_day_et < trim_start_minute_et
                else "NON_TRIMMABLE_POSITION",
                unprotected_shares_count=0,
            )

    if minute_of_day_et < trim_start_minute_et or not positions:
        return sym_plans

    current_gross = sum(
        ((Decimal(p.current_qty) + p.fractional_qty) * p.mark_price for p in positions),
        _ZERO,
    )
    if current_gross <= account_cap and not any(
        sym_plans[p.symbol].trim_required for p in positions if p.trimmable
    ):
        return sym_plans

    working_qty: dict[str, int] = {}
    for item in positions:
        base_rem = sym_plans[item.symbol].remaining_qty
        if item.projected_qty_override is not None:
            working_qty[item.symbol] = min(base_rem, item.projected_qty_override)
        else:
            working_qty[item.symbol] = base_rem

    def _gross_for(items: Sequence[AccountRegTPositionInput]) -> Decimal:
        return sum(
            ((Decimal(working_qty[p.symbol]) + p.fractional_qty) * p.mark_price for p in items),
            _ZERO,
        )

    projected_gross = _gross_for(positions)
    if projected_gross > account_cap:
        fixed_notional = _gross_for([p for p in positions if not p.trimmable])
        trimmable_items = [p for p in positions if p.trimmable and working_qty[p.symbol] > 0]
        if trimmable_items:
            available_budget = max(_ZERO, account_cap - fixed_notional)
            trimmable_notional = _gross_for(trimmable_items)
            if available_budget <= _ZERO:
                for item in trimmable_items:
                    working_qty[item.symbol] = 0
            elif trimmable_notional > available_budget:
                for item in trimmable_items:
                    pos_notional = (
                        Decimal(working_qty[item.symbol]) + item.fractional_qty
                    ) * item.mark_price
                    target_notional = (pos_notional * available_budget) / trimmable_notional
                    max_total_shares = target_notional / item.mark_price
                    keep_whole = int(
                        (max_total_shares - item.fractional_qty).to_integral_value(
                            rounding=ROUND_FLOOR
                        )
                    )
                    working_qty[item.symbol] = max(0, min(working_qty[item.symbol], keep_whole))
                after_gross = fixed_notional + _gross_for(trimmable_items)
                while after_gross > account_cap:
                    active = [p for p in trimmable_items if working_qty[p.symbol] > 0]
                    if not active:
                        break
                    victim = max(
                        active,
                        key=lambda p: (
                            (Decimal(working_qty[p.symbol]) + p.fractional_qty) * p.mark_price,
                            p.symbol,
                        ),
                    )
                    working_qty[victim.symbol] -= 1
                    after_gross -= victim.mark_price

    final_plans: dict[str, RegTCloseTrimPlan] = {}
    for item in positions:
        base_plan = sym_plans[item.symbol]
        if not item.trimmable:
            final_plans[item.symbol] = base_plan
            continue
        final_rem = working_qty[item.symbol]
        final_trim = max(0, item.current_qty - final_rem)
        final_req = final_trim > 0
        if not final_req or (base_plan.trim_required and final_rem == base_plan.remaining_qty):
            reason = base_plan.reason
        else:
            reason = "EOD_REGT_ACCOUNT_AGGREGATE_TRIM"
        final_rem_notional = (Decimal(final_rem) * item.mark_price).quantize(
            _Q4, rounding=ROUND_HALF_UP
        )
        final_plans[item.symbol] = RegTCloseTrimPlan(
            symbol=item.symbol,
            side=item.side,
            current_qty=item.current_qty,
            mark_price=item.mark_price,
            current_notional_usd=base_plan.current_notional_usd,
            regt_overnight_notional_cap_usd=base_plan.regt_overnight_notional_cap_usd,
            trim_required=final_req,
            trim_qty=final_trim,
            remaining_qty=final_rem,
            remaining_notional_usd=final_rem_notional,
            reason=reason,
            unprotected_shares_count=0,
        )
    return final_plans


# ---------------------------------------------------------------------------
# ADR-0040 / ADR-0044: MTF Symbol Quality & Playback Confidence, Auto-Leverage Escalation,
# and Extreme-Volume Climax Reconcile-Point Reversal Kernel (exact Decimal)
# ---------------------------------------------------------------------------

DEFAULT_SCARCITY_PRIOR_STRENGTH: Decimal = Decimal("15")
DEFAULT_MAX_LEVERAGE_CONFIDENCE_MIN: Decimal = Decimal("0.80")
DEFAULT_MAX_LEVERAGE_QUALITY_MIN: Decimal = Decimal("82.00")
DEFAULT_MIN_EVENTS_FOR_MAX_LEVERAGE: int = 8
DEFAULT_CLIMAX_VOL_RATIO_MIN: Decimal = Decimal("3.50")
DEFAULT_CLIMAX_HIGH_CONVICTION_VOL_RATIO: Decimal = Decimal("5.00")
DEFAULT_CLIMAX_WICK_REJECTION_MIN: Decimal = Decimal("0.35")
DEFAULT_CLIMAX_EXTENSION_R_MIN: Decimal = Decimal("2.00")
DEFAULT_CLIMAX_EXTENSION_NATR_MIN: Decimal = Decimal("2.00")
DEFAULT_RECONCILE_CONFIDENCE_MIN: Decimal = Decimal("0.55")

PLAYBACK_PRIOR_HIT_1R: Decimal = Decimal("0.4095")
PLAYBACK_PRIOR_STOP_SURVIVAL: Decimal = Decimal("0.7358")
PLAYBACK_PRIOR_RECONCILE: Decimal = Decimal("0.50")
_MAX_STOP_BY_SESSION: dict[str, Decimal] = {
    "RTH": _risk.MAX_STOP_LOSS_PCT,
    "PRE_MARKET": Decimal("0.0150"),
    "AFTER_HOURS": Decimal("0.0150"),
    "OVERNIGHT": Decimal("0.0100"),
    "CLOSED": Decimal("0.0100"),
}


def _clamp_decimal(val: Decimal, low: Decimal, high: Decimal) -> Decimal:
    return min(high, max(low, val))


def _session_stop_cap(session: str) -> Decimal:
    return _MAX_STOP_BY_SESSION.get(str(session).strip().upper(), Decimal("0.0150"))


DILUTION_SEC_FORMS: frozenset[str] = frozenset(
    {"S-1", "S-3", "S-3ASR", "F-1", "F-3", "F-3ASR", "424B3", "424B5", "EFFECT"}
)
ACTIVE_OFFERING_DILUTION_FORMS: frozenset[str] = frozenset(
    {"S-1", "S-3", "F-1", "F-3", "424B3", "424B5", "EFFECT"}
)
DEFAULT_MIN_SESSIONS_FOR_MAX_LEVERAGE: int = 100


def _to_clean_decimal(value: Any, field_name: str = "value") -> Decimal:
    if isinstance(value, bool) or value is None:
        raise ValueError(f"{field_name} must be a finite numeric value, got {value!r}")
    if isinstance(value, Decimal):
        if not value.is_finite():
            raise ValueError(f"{field_name} must be finite, got {value!r}")
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"{field_name} must be finite, got {value!r}")
        return Decimal(str(value))
    if isinstance(value, int):
        return Decimal(value)
    text = str(value).strip()
    if not text:
        raise ValueError(f"{field_name} must not be empty")
    try:
        dec = Decimal(text)
    except (InvalidOperation, ValueError) as exc:
        raise ValueError(f"Invalid numeric {field_name}: {value!r}") from exc
    if not dec.is_finite():
        raise ValueError(f"{field_name} must be finite, got {value!r}")
    return dec


def _to_clean_decimal_opt(value: Any, field_name: str = "value") -> Decimal | None:
    if value is None or isinstance(value, bool) or value == "":
        return None
    return _to_clean_decimal(value, field_name)


def _normalize_sec_form(raw_form: str) -> str:
    txt = str(raw_form or "").strip().upper()
    if txt.endswith("/A"):
        txt = txt[:-2].strip()
    return txt


class FundamentalQualityProfile(BaseModel):
    """Exact-Decimal PIT fundamental quality & dilution hygiene profile."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    float_shares: Decimal | None = Field(default=None, ge=_ZERO, allow_inf_nan=False)
    public_float_usd: Decimal | None = Field(default=None, ge=_ZERO, allow_inf_nan=False)
    shares_outstanding: Decimal | None = Field(default=None, ge=_ZERO, allow_inf_nan=False)
    market_cap_usd: Decimal | None = Field(default=None, ge=_ZERO, allow_inf_nan=False)
    short_interest_ratio: Decimal | None = Field(default=None, ge=_ZERO, allow_inf_nan=False)
    short_exempt_ratio: Decimal | None = Field(default=None, ge=_ZERO, allow_inf_nan=False)
    filer_category: str | None = None
    entity_type: str | None = None
    sec_pit_filings_count: int = Field(default=0, ge=0)
    dilution_filings_count: int = Field(default=0, ge=0)
    sec_accepted_ns: int | None = Field(default=None, gt=0)
    known_from_date: str | None = None
    dilution_risk_flag: bool = False
    fundamental_quality_score: Decimal = Field(ge=_ZERO, le=Decimal("100"), allow_inf_nan=False)
    prewall_cutoff_date: str = PREWALL_CUTOFF_ISO
    as_of_ns: int | None = Field(default=None, gt=0)
    as_of_date: str | None = None
    enforce_prewall: bool = True

    @model_validator(mode="after")
    def _validate_pit(self) -> FundamentalQualityProfile:
        ts_check = resolve_pit_as_of_ns(self.as_of_ns, self.as_of_date)
        validate_pit_timestamps(
            as_of_ns=ts_check,
            sec_accepted_ns=self.sec_accepted_ns,
            prewall_cutoff_date=self.prewall_cutoff_date,
            enforce_prewall=self.enforce_prewall,
            as_of_date=self.as_of_date,
            known_from_date=self.known_from_date,
        )
        return self


class LiquidityQualityProfile(BaseModel):
    """Exact-Decimal liquidity, spread, and L1 depth quality profile."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    dollar_vol_20d_usd: Decimal = Field(ge=_ZERO, allow_inf_nan=False)
    spread_bps: Decimal = Field(ge=_ZERO, allow_inf_nan=False)
    l1_depth_usd: Decimal | None = Field(default=None, ge=_ZERO, allow_inf_nan=False)
    liquidity_quality_score: Decimal = Field(ge=_ZERO, le=Decimal("100"), allow_inf_nan=False)


def compute_fundamental_quality_profile(
    *,
    filer_category: str | None = None,
    entity_type: str | None = None,
    public_float_usd: Decimal | float | int | str | None = None,
    float_shares: Decimal | float | int | str | None = None,
    shares_outstanding: Decimal | float | int | str | None = None,
    market_cap_usd: Decimal | float | int | str | None = None,
    ref_price: Decimal | float | int | str | None = None,
    short_interest_ratio: Decimal | float | int | str | None = None,
    short_exempt_ratio: Decimal | float | int | str | None = None,
    sec_pit_filings_count: int = 0,
    recent_filing_forms: Sequence[str] | None = None,
    dilution_filings_count: int | None = None,
    dilution_risk_flag: bool | None = None,
    sec_accepted_ns: int | None = None,
    known_from_date: str | date | None = None,
    as_of_ns: int | None = None,
    as_of_date: str | date | None = None,
    prewall_cutoff_date: str = PREWALL_CUTOFF_ISO,
    enforce_prewall: bool = True,
) -> FundamentalQualityProfile:
    """Compute a PIT-validated FundamentalQualityProfile from SEC, float, and short metrics."""
    pub_float_d = _to_clean_decimal_opt(public_float_usd, "public_float_usd")
    if pub_float_d is not None and pub_float_d <= _ZERO:
        pub_float_d = None
    flt_shares_d = _to_clean_decimal_opt(float_shares, "float_shares")
    if flt_shares_d is not None and flt_shares_d <= _ZERO:
        flt_shares_d = None
    shares_d = _to_clean_decimal_opt(shares_outstanding, "shares_outstanding")
    if shares_d is not None and shares_d <= _ZERO:
        shares_d = None
    mcap_d = _to_clean_decimal_opt(market_cap_usd, "market_cap_usd")
    if mcap_d is not None and mcap_d <= _ZERO:
        mcap_d = None
    ref_px_d = _to_clean_decimal_opt(ref_price, "ref_price")
    if ref_px_d is not None and ref_px_d <= _ZERO:
        ref_px_d = None
    si_ratio_d = _to_clean_decimal_opt(short_interest_ratio, "short_interest_ratio")
    se_ratio_d = _to_clean_decimal_opt(short_exempt_ratio, "short_exempt_ratio")

    if mcap_d is None and shares_d is not None and ref_px_d is not None:
        mcap_d = (shares_d * ref_px_d).quantize(_Q4, rounding=ROUND_HALF_UP)
    if flt_shares_d is None and pub_float_d is not None and ref_px_d is not None:
        flt_shares_d = (pub_float_d / ref_px_d).quantize(_Q4, rounding=ROUND_HALF_UP)
    if pub_float_d is None and flt_shares_d is not None and ref_px_d is not None:
        pub_float_d = (flt_shares_d * ref_px_d).quantize(_Q4, rounding=ROUND_HALF_UP)

    norm_forms = [_normalize_sec_form(f) for f in (recent_filing_forms or ())]
    matched_dilution = [f for f in norm_forms if f in DILUTION_SEC_FORMS]
    active_offering = [f for f in norm_forms if f in ACTIVE_OFFERING_DILUTION_FORMS]
    shelf_only_forms = [f for f in norm_forms if f in {"S-3ASR", "F-3ASR"}]
    fpi_dilution = any(f in {"F-1", "F-3", "F-3ASR"} for f in norm_forms)
    eff_dilution_count = (
        max(0, int(dilution_filings_count))
        if dilution_filings_count is not None
        else len(matched_dilution)
    )
    eff_active_count = (
        len(active_offering) if recent_filing_forms is not None else eff_dilution_count
    )

    cat_norm = str(filer_category or "").strip().lower()
    ent_norm = str(entity_type or "").strip().lower()
    is_large_accel = "large accelerated" in cat_norm
    is_accel = (
        ("accelerated" in cat_norm) and ("non-accelerated" not in cat_norm) and not is_large_accel
    )
    is_non_accel_or_small = (
        "non-accelerated" in cat_norm
        or "smaller reporting" in cat_norm
        or "emerging growth" in cat_norm
    )

    if dilution_risk_flag is not None:
        eff_dilution_flag = bool(dilution_risk_flag)
    else:
        mega_cap = mcap_d is not None and mcap_d >= Decimal("25000000000")
        has_direct_resale_or_s1 = any(
            f in {"S-1", "F-1", "F-3", "424B3", "EFFECT"} for f in active_offering
        )
        eff_dilution_flag = bool(
            (fpi_dilution and eff_active_count >= 1)
            or (has_direct_resale_or_s1 and (not mega_cap or eff_active_count >= 2))
            or (eff_active_count >= 2 and not mega_cap)
            or (
                eff_active_count >= 1
                and (
                    is_non_accel_or_small or (mcap_d is not None and mcap_d < Decimal("1000000000"))
                )
            )
        )

    # 1. Filer tier & governance (0..25 pts)
    if is_large_accel:
        gov_pts = Decimal("25")
    elif is_accel:
        gov_pts = Decimal("18")
    elif is_non_accel_or_small:
        gov_pts = Decimal("6")
    elif cat_norm:
        gov_pts = Decimal("10")
    else:
        gov_pts = Decimal("10")
    if ent_norm == "other":
        gov_pts = max(_ZERO, gov_pts - Decimal("4"))

    # 2. Market cap & public float USD (0..35 pts)
    if mcap_d is None:
        cap_pts = Decimal("6")
    elif mcap_d >= Decimal("50000000000"):
        cap_pts = Decimal("20")
    elif mcap_d >= Decimal("10000000000"):
        cap_pts = Decimal("17")
    elif mcap_d >= Decimal("2000000000"):
        cap_pts = Decimal("13")
    elif mcap_d >= Decimal("500000000"):
        cap_pts = Decimal("8")
    elif mcap_d >= Decimal("200000000"):
        cap_pts = Decimal("4")
    else:
        cap_pts = Decimal("1")

    float_usd_eval = pub_float_d
    if float_usd_eval is None and flt_shares_d is not None:
        float_usd_eval = flt_shares_d * (ref_px_d if ref_px_d is not None else Decimal("20"))
    if float_usd_eval is None:
        float_pts = Decimal("1") if ent_norm == "other" or is_non_accel_or_small else Decimal("4")
    elif float_usd_eval >= Decimal("5000000000"):
        float_pts = Decimal("15")
    elif float_usd_eval >= Decimal("1000000000"):
        float_pts = Decimal("12")
    elif float_usd_eval >= Decimal("250000000"):
        float_pts = Decimal("8")
    elif float_usd_eval >= Decimal("50000000"):
        float_pts = Decimal("4")
    else:
        float_pts = Decimal("1")

    # 3. SEC PIT filing depth (0..15 pts)
    eff_filings_count = max(int(sec_pit_filings_count), len(norm_forms))
    if eff_filings_count >= 25:
        filing_pts = Decimal("15")
    elif eff_filings_count >= 10:
        filing_pts = Decimal("12")
    elif eff_filings_count >= 3:
        filing_pts = Decimal("8")
    elif eff_filings_count >= 1:
        filing_pts = Decimal("5")
    else:
        filing_pts = Decimal("2")

    # 4. Dilution & short-structure hygiene (0..25 pts)
    hygiene_pts = Decimal("25")
    if eff_dilution_flag:
        hygiene_pts -= Decimal("18") + min(Decimal("7"), Decimal(max(0, eff_active_count - 1)))
    elif shelf_only_forms:
        hygiene_pts -= Decimal("2")
    if se_ratio_d is not None:
        if se_ratio_d >= Decimal("0.015"):
            hygiene_pts -= Decimal("5")
        elif se_ratio_d >= Decimal("0.008"):
            hygiene_pts -= Decimal("2")
    if si_ratio_d is not None and si_ratio_d > Decimal("0.25"):
        hygiene_pts -= Decimal("3")
    hygiene_pts = max(_ZERO, hygiene_pts)

    score = _clamp_decimal(
        gov_pts + cap_pts + float_pts + filing_pts + hygiene_pts,
        _ZERO,
        Decimal("100"),
    ).quantize(_Q4, rounding=ROUND_HALF_UP)

    known_str = (
        known_from_date.isoformat()
        if isinstance(known_from_date, date) and not isinstance(known_from_date, datetime)
        else (str(known_from_date).strip() if known_from_date is not None else None)
    )
    as_of_date_str = (
        as_of_date.isoformat()
        if isinstance(as_of_date, date) and not isinstance(as_of_date, datetime)
        else (str(as_of_date).strip() if as_of_date is not None else None)
    )

    return FundamentalQualityProfile(
        float_shares=flt_shares_d,
        public_float_usd=pub_float_d,
        shares_outstanding=shares_d,
        market_cap_usd=mcap_d,
        short_interest_ratio=si_ratio_d,
        short_exempt_ratio=se_ratio_d,
        filer_category=filer_category,
        entity_type=entity_type,
        sec_pit_filings_count=eff_filings_count,
        dilution_filings_count=eff_dilution_count,
        sec_accepted_ns=sec_accepted_ns,
        known_from_date=known_str,
        dilution_risk_flag=eff_dilution_flag,
        fundamental_quality_score=score,
        prewall_cutoff_date=prewall_cutoff_date,
        as_of_ns=as_of_ns,
        as_of_date=as_of_date_str,
        enforce_prewall=enforce_prewall,
    )


def compute_liquidity_quality_profile(
    *,
    dollar_vol_20d_usd: Decimal | float | int | str,
    spread_bps: Decimal | float | int | str,
    l1_depth_usd: Decimal | float | int | str | None = None,
    session: Literal["PRE_MARKET", "RTH", "AFTER_HOURS", "OVERNIGHT", "CLOSED"] = "RTH",
) -> LiquidityQualityProfile:
    """Score 20d dollar volume (without $25M premature saturation), spread bps, and L1 depth."""
    dvol = max(_ZERO, _to_clean_decimal(dollar_vol_20d_usd, "dollar_vol_20d_usd"))
    spread = max(_ZERO, _to_clean_decimal(spread_bps, "spread_bps"))
    l1_d = _to_clean_decimal_opt(l1_depth_usd, "l1_depth_usd")
    if l1_d is not None:
        l1_d = max(_ZERO, l1_d)

    # 1. Progressive 20d dollar-volume curve up to $1B+ (0..45 pts)
    if dvol >= Decimal("1000000000"):
        dvol_pts = Decimal("45")
    elif dvol >= Decimal("250000000"):
        dvol_pts = Decimal("38") + Decimal("7") * (
            (dvol - Decimal("250000000")) / Decimal("750000000")
        )
    elif dvol >= Decimal("50000000"):
        dvol_pts = Decimal("28") + Decimal("10") * (
            (dvol - Decimal("50000000")) / Decimal("200000000")
        )
    elif dvol >= Decimal("15000000"):
        dvol_pts = Decimal("18") + Decimal("10") * (
            (dvol - Decimal("15000000")) / Decimal("35000000")
        )
    elif dvol >= Decimal("5000000"):
        dvol_pts = Decimal("10") + Decimal("8") * (
            (dvol - Decimal("5000000")) / Decimal("10000000")
        )
    else:
        dvol_pts = Decimal("10") * (dvol / Decimal("5000000"))

    # 2. Spread bps (0..35 pts)
    if spread <= Decimal("3"):
        spread_pts = Decimal("35")
    elif spread <= Decimal("8"):
        spread_pts = Decimal("28") + Decimal("7") * ((Decimal("8") - spread) / Decimal("5"))
    elif spread <= Decimal("18"):
        spread_pts = Decimal("15") + Decimal("13") * ((Decimal("18") - spread) / Decimal("10"))
    elif spread <= Decimal("35"):
        spread_pts = Decimal("15") * ((Decimal("35") - spread) / Decimal("17"))
    else:
        spread_pts = _ZERO
    if session != "PRE_MARKET" and spread > Decimal("15"):
        spread_pts = spread_pts * Decimal("0.50")

    # 3. L1 depth USD (0..20 pts)
    if l1_d is not None:
        if l1_d >= Decimal("500000"):
            l1_pts = Decimal("20")
        elif l1_d >= Decimal("100000"):
            l1_pts = Decimal("15") + Decimal("5") * ((l1_d - Decimal("100000")) / Decimal("400000"))
        elif l1_d >= Decimal("25000"):
            l1_pts = Decimal("7") + Decimal("8") * ((l1_d - Decimal("25000")) / Decimal("75000"))
        else:
            l1_pts = Decimal("7") * (l1_d / Decimal("25000"))
    else:
        l1_pts = min(Decimal("16"), (dvol_pts / Decimal("45")) * Decimal("14") + Decimal("2"))

    liq_score = _clamp_decimal(dvol_pts + spread_pts + l1_pts, _ZERO, Decimal("100")).quantize(
        _Q4, rounding=ROUND_HALF_UP
    )
    return LiquidityQualityProfile(
        dollar_vol_20d_usd=dvol.quantize(_Q4, rounding=ROUND_HALF_UP),
        spread_bps=spread.quantize(_Q4, rounding=ROUND_HALF_UP),
        l1_depth_usd=l1_d.quantize(_Q4, rounding=ROUND_HALF_UP) if l1_d is not None else None,
        liquidity_quality_score=liq_score,
    )


class EarlySecondBreakingPointSignal(BaseModel):
    """M2 -> M3 interface contract for early-second multi-timeframe breaking-point entries."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    symbol: str
    side: _risk.Side = "LONG"
    session: Literal["PRE_MARKET", "RTH", "AFTER_HOURS", "OVERNIGHT", "CLOSED"] = "RTH"
    trigger_interval: Literal["1s", "5s", "15s", "30s", "1m"] = "1s"
    breaking_point_stage: Literal[
        "EARLY_IGNITION", "CRITICAL_BREAKOUT", "POST_CRITICAL_CONTINUATION"
    ] = "EARLY_IGNITION"
    volume_impulse_ratio: Decimal = Field(ge=_ZERO, allow_inf_nan=False)
    mtf_alignment_count: int = Field(ge=0, le=5)
    intervals_available_count: int = Field(default=5, ge=0, le=5)
    n_ignition_events: int = Field(default=0, ge=0)
    n_reconcile_events: int = Field(default=0, ge=0)
    hit_1r_rate: Decimal = Field(ge=_ZERO, le=_ONE, allow_inf_nan=False)
    hit_2r_rate: Decimal = Field(default=_ZERO, ge=_ZERO, le=_ONE, allow_inf_nan=False)
    stop_survival_rate: Decimal = Field(ge=_ZERO, le=_ONE, allow_inf_nan=False)
    rule612_boundary_crossed: bool = False
    fundamental_quality: FundamentalQualityProfile | None = None
    liquidity_quality: LiquidityQualityProfile | None = None
    natr_pct: Decimal = Field(
        default=Decimal("0.015"), ge=_ZERO, le=Decimal("0.50"), allow_inf_nan=False
    )
    tod_rvol: Decimal = Field(default=Decimal("3.0"), ge=_ZERO, allow_inf_nan=False)
    bar_vol_ratio: Decimal = Field(default=Decimal("3.5"), ge=_ZERO, allow_inf_nan=False)
    vol_buildup_ratio: Decimal = Field(default=Decimal("2.0"), ge=_ZERO, allow_inf_nan=False)
    vol_zscore: Decimal = Field(default=Decimal("3.0"), allow_inf_nan=False)
    move_from_open_pct: Decimal = Field(default=Decimal("2.5"), allow_inf_nan=False)
    session_count: int | None = Field(default=None, ge=0)
    macro_regime: Literal[-1, 0, 1] = 1
    crash_detected: bool = False
    stress_vix_level: Decimal | None = Field(default=None, ge=_ZERO, allow_inf_nan=False)
    research_conviction_score: Decimal = Field(
        default=Decimal("75.00"), ge=_ZERO, le=Decimal("100"), allow_inf_nan=False
    )
    prewall_cutoff_date: str = PREWALL_CUTOFF_ISO
    as_of_ns: int | None = Field(default=None, gt=0)
    as_of_date: str | None = None
    enforce_prewall: bool = True
    # Item 785 Wave 2A (PAPER, PROSPECTIVE_PAPER_UNFITTED_PRIOR): optional observational
    # metadata with backward-compatible defaults; none of these alter existing gating.
    mode4_subpattern: Literal["CONSEC_BUYIN_WAVE", "CONCESSION_ABSORPTION_BUYIN"] | None = None
    buy_vol_source: Literal["LEE_READY_QUOTE", "TICK_RULE", "BAR_PROXY"] | None = None
    consec_buyin_bars: int = Field(default=0, ge=0)
    potential_priority_score: float | None = Field(
        default=None, ge=0.0, le=100.0, allow_inf_nan=False
    )
    choppiness_index: float | None = Field(default=None, allow_inf_nan=False)
    fractal_efficiency: float | None = Field(default=None, allow_inf_nan=False)
    tsmom_20d_aligned: bool | None = None
    parameter_provenance: str | None = None
    vel_15s_per_min: float | None = Field(default=None, allow_inf_nan=False)
    vel_5m_per_min: float | None = Field(default=None, allow_inf_nan=False)
    velocity_accelerating: bool | None = None
    vwap_dist_natr: float | None = Field(default=None, allow_inf_nan=False)
    upper_wick_frac: float | None = Field(default=None, ge=0.0, le=1.0, allow_inf_nan=False)

    @field_validator("symbol", mode="before")
    @classmethod
    def _normalize_symbol(cls, value: Any) -> str:
        return _normalize_symbol_str(value)

    @field_validator(
        "volume_impulse_ratio",
        "hit_1r_rate",
        "hit_2r_rate",
        "stop_survival_rate",
        "natr_pct",
        "tod_rvol",
        "bar_vol_ratio",
        "vol_buildup_ratio",
        "vol_zscore",
        "move_from_open_pct",
        "stress_vix_level",
        "research_conviction_score",
        mode="before",
    )
    @classmethod
    def _coerce_boundary_float(cls, value: Any) -> Any:
        if value is None:
            return None
        return _to_clean_decimal(value)

    @model_validator(mode="after")
    def _validate_pit(self) -> EarlySecondBreakingPointSignal:
        ts_check = resolve_pit_as_of_ns(self.as_of_ns, self.as_of_date)
        sec_ns = (
            self.fundamental_quality.sec_accepted_ns
            if self.fundamental_quality is not None
            else None
        )
        known_from = (
            self.fundamental_quality.known_from_date
            if self.fundamental_quality is not None
            else None
        )
        validate_pit_timestamps(
            as_of_ns=ts_check,
            sec_accepted_ns=sec_ns,
            prewall_cutoff_date=self.prewall_cutoff_date,
            enforce_prewall=self.enforce_prewall,
            as_of_date=self.as_of_date,
            known_from_date=known_from,
        )
        return self


def early_second_signal_to_playback_input(
    sig: EarlySecondBreakingPointSignal,
) -> SymbolPlaybackQualityInput:
    """Convert an EarlySecondBreakingPointSignal into exact-Decimal SymbolPlaybackQualityInput."""
    denom = Decimal(max(1, min(int(sig.intervals_available_count), 5)))
    mtf_score = _clamp_decimal(
        (Decimal(sig.mtf_alignment_count) / denom) * Decimal("100"),
        _ZERO,
        Decimal("100"),
    ).quantize(_Q4, rounding=ROUND_HALF_UP)
    dvol = (
        sig.liquidity_quality.dollar_vol_20d_usd
        if sig.liquidity_quality is not None
        else Decimal("10000000")
    )
    spread = (
        sig.liquidity_quality.spread_bps if sig.liquidity_quality is not None else Decimal("5.0")
    )
    return SymbolPlaybackQualityInput(
        symbol=sig.symbol,
        side=sig.side,
        session=sig.session,
        spread_bps=_to_clean_decimal(spread, "spread_bps"),
        dollar_vol_usd=_to_clean_decimal(dvol, "dollar_vol_usd"),
        natr_pct=_to_clean_decimal(sig.natr_pct, "natr_pct"),
        mtf_alignment_score=mtf_score,
        intervals_available_count=sig.intervals_available_count,
        tod_rvol=_to_clean_decimal(sig.tod_rvol, "tod_rvol"),
        bar_vol_ratio=_to_clean_decimal(sig.bar_vol_ratio, "bar_vol_ratio"),
        vol_buildup_ratio=_to_clean_decimal(sig.vol_buildup_ratio, "vol_buildup_ratio"),
        vol_zscore=_to_clean_decimal(sig.vol_zscore, "vol_zscore"),
        move_from_open_pct=_to_clean_decimal(sig.move_from_open_pct, "move_from_open_pct"),
        n_ignition_events=sig.n_ignition_events,
        n_reconcile_events=sig.n_reconcile_events,
        ignition_1r_hit_rate=_to_clean_decimal(sig.hit_1r_rate, "hit_1r_rate"),
        ignition_stop_survival_rate=_to_clean_decimal(sig.stop_survival_rate, "stop_survival_rate"),
        hit_2r_rate=_to_clean_decimal(sig.hit_2r_rate, "hit_2r_rate"),
        macro_regime=sig.macro_regime,
        crash_detected=sig.crash_detected,
        stress_vix_level=_to_clean_decimal_opt(sig.stress_vix_level, "stress_vix_level"),
        research_conviction_score=_to_clean_decimal(
            sig.research_conviction_score, "research_conviction_score"
        ),
        trigger_interval=sig.trigger_interval,
        breaking_point_stage=sig.breaking_point_stage,
        volume_impulse_ratio=_to_clean_decimal(sig.volume_impulse_ratio, "volume_impulse_ratio"),
        session_count=sig.session_count,
        rule612_boundary_crossed=sig.rule612_boundary_crossed,
        fundamental_quality=sig.fundamental_quality,
        liquidity_quality=sig.liquidity_quality,
        known_from_date=(
            sig.fundamental_quality.known_from_date if sig.fundamental_quality is not None else None
        ),
        sec_accepted_ns=(
            sig.fundamental_quality.sec_accepted_ns if sig.fundamental_quality is not None else None
        ),
        as_of_date=sig.as_of_date,
        prewall_cutoff_date=sig.prewall_cutoff_date,
        as_of_ns=sig.as_of_ns,
        enforce_prewall=sig.enforce_prewall,
    )


def _parse_accepted_utc_ns(raw_val: Any) -> int | None:
    if raw_val is None or isinstance(raw_val, bool):
        return None
    if isinstance(raw_val, int):
        return raw_val
    if isinstance(raw_val, datetime):
        dt = raw_val if raw_val.tzinfo is not None else raw_val.replace(tzinfo=UTC)
        return int(dt.timestamp() * 1_000_000_000)
    txt = str(raw_val).strip()
    if not txt:
        return None
    dt = datetime.fromisoformat(txt)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=UTC)
    return int(dt.timestamp() * 1_000_000_000)


def build_pit_fundamental_and_liquidity_profiles_from_frames(
    *,
    symbol: str,
    as_of_ns: int,
    as_of_date: str | date | None = None,
    enforce_prewall: bool = True,
    prewall_cutoff_date: str = PREWALL_CUTOFF_ISO,
    sec_symbols_df: pl.DataFrame | None = None,
    sec_float_df: pl.DataFrame | None = None,
    sec_shares_df: pl.DataFrame | None = None,
    sec_filings_df: pl.DataFrame | None = None,
    short_interest_df: pl.DataFrame | None = None,
    short_volume_df: pl.DataFrame | None = None,
    daily_baselines_df: pl.DataFrame | None = None,
    ref_price: Decimal | float | int | str | None = None,
    spread_bps: Decimal | float | int | str = Decimal("5.0"),
    l1_depth_usd: Decimal | float | int | str | None = None,
    session: Literal["PRE_MARKET", "RTH", "AFTER_HOURS", "OVERNIGHT", "CLOSED"] = "RTH",
    filings_lookback_days: int = 365,
    short_vol_lookback_days: int = 20,
) -> tuple[FundamentalQualityProfile, LiquidityQualityProfile | None]:
    """Build PIT-filtered FundamentalQualityProfile & LiquidityQualityProfile from Polars frames."""
    sym = _normalize_symbol_str(symbol)
    as_of_dt = datetime.fromtimestamp(as_of_ns / 1_000_000_000, tz=UTC)
    eff_as_of_date = (
        _parse_iso_date_strict(as_of_date, "as_of_date")
        if as_of_date is not None
        else as_of_dt.date()
    )
    eff_as_of_iso = eff_as_of_date.isoformat()
    validate_pit_timestamps(
        as_of_ns=as_of_ns,
        as_of_date=eff_as_of_iso,
        prewall_cutoff_date=prewall_cutoff_date,
        enforce_prewall=enforce_prewall,
    )
    eff_cutoff_iso = (
        min(
            _parse_iso_date_strict(prewall_cutoff_date, "prewall_cutoff_date"),
            PREWALL_CUTOFF_DATE,
        ).isoformat()
        if enforce_prewall
        else prewall_cutoff_date
    )

    cik: int | None = None
    filer_category: str | None = None
    entity_type: str | None = None
    if sec_symbols_df is not None and sec_symbols_df.height > 0:
        sym_rows = sec_symbols_df.filter(
            pl.col("symbol").cast(pl.Utf8).str.strip_chars().str.to_uppercase() == sym
        ).unique(subset=["symbol"], keep="first")
        if sym_rows.height > 0:
            row0 = sym_rows.row(0, named=True)
            if row0.get("cik") is not None:
                cik = int(row0["cik"])
            filer_category = str(row0["category"]) if row0.get("category") is not None else None
            entity_type = str(row0["entity_type"]) if row0.get("entity_type") is not None else None

    def _filter_entity(df: pl.DataFrame) -> pl.DataFrame:
        if "cik" in df.columns and cik is not None:
            return df.filter(pl.col("cik") == cik)
        if "symbol" in df.columns:
            return df.filter(
                pl.col("symbol").cast(pl.Utf8).str.strip_chars().str.to_uppercase() == sym
            )
        return df.head(0)

    public_float_usd: Decimal | None = None
    if sec_float_df is not None and sec_float_df.height > 0:
        flt = _filter_entity(sec_float_df).filter(
            (pl.col("value").cast(pl.Float64) > 0.0)
            & (pl.col("filed").cast(pl.Utf8) < eff_as_of_iso)
        )
        if enforce_prewall:
            flt = flt.filter(pl.col("filed").cast(pl.Utf8) <= eff_cutoff_iso)
        if flt.height > 0:
            flt_latest = flt.sort("filed", descending=True).row(0, named=True)
            public_float_usd = _to_clean_decimal_opt(flt_latest.get("value"), "public_float_usd")

    shares_outstanding: Decimal | None = None
    if sec_shares_df is not None and sec_shares_df.height > 0:
        sh = _filter_entity(sec_shares_df).filter(
            (pl.col("value").cast(pl.Float64) > 0.0)
            & (pl.col("filed").cast(pl.Utf8) < eff_as_of_iso)
        )
        if enforce_prewall:
            sh = sh.filter(pl.col("filed").cast(pl.Utf8) <= eff_cutoff_iso)
        if sh.height > 0:
            sh_latest = sh.sort("filed", descending=True).row(0, named=True)
            shares_outstanding = _to_clean_decimal_opt(sh_latest.get("value"), "shares_outstanding")

    recent_forms: list[str] = []
    max_accepted_ns: int | None = None
    if sec_filings_df is not None and sec_filings_df.height > 0:
        if (
            "accepted" not in sec_filings_df.columns
            and "sec_accepted_ns" not in sec_filings_df.columns
        ):
            raise ValueError(
                "sec_filings_df requires 'accepted' or 'sec_accepted_ns' column for PIT safety"
            )
        fil_sub = _filter_entity(sec_filings_df)
        lookback_ns = as_of_ns - max(1, filings_lookback_days) * 86_400 * 1_000_000_000
        max_ns_allowed = min(as_of_ns, PREWALL_CUTOFF_UTC_NS) if enforce_prewall else as_of_ns
        for frow in fil_sub.iter_rows(named=True):
            acc_ns = (
                _parse_accepted_utc_ns(frow.get("sec_accepted_ns"))
                if "sec_accepted_ns" in fil_sub.columns
                else _parse_accepted_utc_ns(frow.get("accepted"))
            )
            if acc_ns is None or acc_ns > max_ns_allowed:
                continue
            if acc_ns < lookback_ns:
                continue
            if max_accepted_ns is None or acc_ns > max_accepted_ns:
                max_accepted_ns = acc_ns
            if frow.get("form") is not None:
                recent_forms.append(str(frow["form"]))

    short_interest_ratio: Decimal | None = None
    known_from_latest: str | None = None
    if short_interest_df is not None and short_interest_df.height > 0:
        si = short_interest_df.filter(
            (pl.col("symbol").cast(pl.Utf8).str.strip_chars().str.to_uppercase() == sym)
            & (pl.col("known_from").cast(pl.Utf8) < eff_as_of_iso)
        )
        if "settlement" in si.columns:
            si = si.filter(pl.col("known_from").cast(pl.Utf8) > pl.col("settlement").cast(pl.Utf8))
        if enforce_prewall:
            si = si.filter(pl.col("known_from").cast(pl.Utf8) <= eff_cutoff_iso)
        if si.height > 0:
            si_latest = si.sort("known_from", descending=True).row(0, named=True)
            known_from_latest = str(si_latest["known_from"])
            short_shares_d = _to_clean_decimal_opt(si_latest.get("short_shares"), "short_shares")
            if (
                short_shares_d is not None
                and shares_outstanding is not None
                and shares_outstanding > _ZERO
            ):
                short_interest_ratio = (short_shares_d / shares_outstanding).quantize(
                    _Q6, rounding=ROUND_HALF_UP
                )

    short_exempt_ratio: Decimal | None = None
    if short_volume_df is not None and short_volume_df.height > 0:
        sv_lookback = max(1, short_vol_lookback_days) * 2
        sv_start = (eff_as_of_date - timedelta(days=sv_lookback)).isoformat()
        sv = short_volume_df.filter(
            (pl.col("symbol").cast(pl.Utf8).str.strip_chars().str.to_uppercase() == sym)
            & (pl.col("day").cast(pl.Utf8) < eff_as_of_iso)
            & (pl.col("day").cast(pl.Utf8) >= sv_start)
        )
        if enforce_prewall:
            sv = sv.filter(pl.col("day").cast(pl.Utf8) <= eff_cutoff_iso)
        if sv.height > 0:
            sv_daily = (
                sv.group_by(["day", "symbol"])
                .agg(
                    pl.col("short_exempt_volume").cast(pl.Float64).sum().alias("se_vol"),
                    pl.col("total_volume").cast(pl.Float64).sum().alias("tot_vol"),
                )
                .sort("day", descending=True)
                .head(max(1, short_vol_lookback_days))
            )
            se_sum = _to_clean_decimal(sv_daily["se_vol"].sum() or 0.0, "short_exempt_volume")
            tot_sum = _to_clean_decimal(sv_daily["tot_vol"].sum() or 0.0, "total_volume")
            if tot_sum > _ZERO:
                short_exempt_ratio = (se_sum / tot_sum).quantize(_Q6, rounding=ROUND_HALF_UP)

    eff_ref_price = _to_clean_decimal_opt(ref_price, "ref_price")
    dvol_20d_d: Decimal | None = None
    if daily_baselines_df is not None and daily_baselines_df.height > 0:
        db = daily_baselines_df.filter(
            (pl.col("symbol").cast(pl.Utf8).str.strip_chars().str.to_uppercase() == sym)
            & (pl.col("trade_date").cast(pl.Utf8) < eff_as_of_iso)
        )
        if enforce_prewall:
            db = db.filter(pl.col("trade_date").cast(pl.Utf8) <= eff_cutoff_iso)
        if db.height > 0:
            db_latest = db.sort("trade_date", descending=True).row(0, named=True)
            raw_dvol_val = db_latest.get("mean_20d_dvol")
            if raw_dvol_val is None:
                raw_dvol_val = db_latest.get("raw_dvol")
            dvol_20d_d = _to_clean_decimal_opt(raw_dvol_val, "dollar_vol_20d_usd")
            if eff_ref_price is None:
                raw_px_val = db_latest.get("raw_close")
                if raw_px_val is None:
                    raw_px_val = db_latest.get("split_close")
                eff_ref_price = _to_clean_decimal_opt(raw_px_val, "ref_price")

    fund_profile = compute_fundamental_quality_profile(
        filer_category=filer_category,
        entity_type=entity_type,
        public_float_usd=public_float_usd,
        shares_outstanding=shares_outstanding,
        ref_price=eff_ref_price,
        short_interest_ratio=short_interest_ratio,
        short_exempt_ratio=short_exempt_ratio,
        sec_pit_filings_count=len(recent_forms),
        recent_filing_forms=recent_forms,
        sec_accepted_ns=max_accepted_ns,
        known_from_date=known_from_latest,
        as_of_ns=as_of_ns,
        as_of_date=eff_as_of_iso,
        prewall_cutoff_date=prewall_cutoff_date,
        enforce_prewall=enforce_prewall,
    )
    liq_profile = (
        compute_liquidity_quality_profile(
            dollar_vol_20d_usd=dvol_20d_d,
            spread_bps=spread_bps,
            l1_depth_usd=l1_depth_usd,
            session=session,
        )
        if dvol_20d_d is not None
        else None
    )
    return fund_profile, liq_profile


class SymbolPlaybackQualityInput(BaseModel):
    """Exact-Decimal input for ADR-0040 / ADR-0044 opportunity quality & confidence."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    symbol: str
    side: _risk.Side = "LONG"
    session: Literal["PRE_MARKET", "RTH", "AFTER_HOURS", "OVERNIGHT", "CLOSED"] = "RTH"
    spread_bps: Decimal = Field(default=Decimal("5.0"), ge=_ZERO, allow_inf_nan=False)
    dollar_vol_usd: Decimal = Field(default=Decimal("10000000"), ge=_ZERO, allow_inf_nan=False)
    natr_pct: Decimal = Field(
        default=Decimal("0.015"), ge=_ZERO, le=Decimal("0.50"), allow_inf_nan=False
    )
    mtf_alignment_score: Decimal = Field(
        default=Decimal("50.0"), ge=_ZERO, le=Decimal("100"), allow_inf_nan=False
    )
    intervals_available_count: int = Field(default=5, ge=0, le=5)
    tod_rvol: Decimal = Field(default=Decimal("1.0"), ge=_ZERO, allow_inf_nan=False)
    bar_vol_ratio: Decimal = Field(default=Decimal("1.0"), ge=_ZERO, allow_inf_nan=False)
    vol_buildup_ratio: Decimal = Field(default=Decimal("1.0"), ge=_ZERO, allow_inf_nan=False)
    vol_zscore: Decimal = Field(default=Decimal("0.0"), allow_inf_nan=False)
    move_from_open_pct: Decimal = Field(default=Decimal("0.0"), allow_inf_nan=False)
    n_ignition_events: int = Field(default=0, ge=0)
    n_reconcile_events: int = Field(default=0, ge=0)
    ignition_1r_hit_rate: Decimal = Field(
        default=PLAYBACK_PRIOR_HIT_1R, ge=_ZERO, le=_ONE, allow_inf_nan=False
    )
    ignition_stop_survival_rate: Decimal = Field(
        default=PLAYBACK_PRIOR_STOP_SURVIVAL, ge=_ZERO, le=_ONE, allow_inf_nan=False
    )
    reconcile_reversal_hit_rate: Decimal = Field(
        default=PLAYBACK_PRIOR_RECONCILE, ge=_ZERO, le=_ONE, allow_inf_nan=False
    )
    macro_regime: Literal[-1, 0, 1] = 1
    crash_detected: bool = False
    stress_vix_level: Decimal | None = Field(default=None, ge=_ZERO, allow_inf_nan=False)
    research_conviction_score: Decimal = Field(
        default=Decimal("70.00"), ge=_ZERO, le=Decimal("100"), allow_inf_nan=False
    )
    trigger_interval: Literal["1s", "5s", "15s", "30s", "1m"] | None = None
    breaking_point_stage: (
        Literal["EARLY_IGNITION", "CRITICAL_BREAKOUT", "POST_CRITICAL_CONTINUATION"] | None
    ) = None
    volume_impulse_ratio: Decimal | None = Field(default=None, ge=_ZERO, allow_inf_nan=False)
    hit_2r_rate: Decimal | None = Field(default=None, ge=_ZERO, le=_ONE, allow_inf_nan=False)
    session_count: int | None = Field(default=None, ge=0)
    rule612_boundary_crossed: bool = False
    fundamental_quality: FundamentalQualityProfile | None = None
    liquidity_quality: LiquidityQualityProfile | None = None
    known_from_date: str | None = None
    sec_accepted_ns: int | None = Field(default=None, gt=0)
    as_of_date: str | None = None
    prewall_cutoff_date: str = PREWALL_CUTOFF_ISO
    as_of_ns: int | None = Field(default=None, gt=0)
    enforce_prewall: bool = True
    paper_only: Literal[True] = True
    live_execution_enabled: Literal[False] = False

    @field_validator("symbol", mode="before")
    @classmethod
    def _normalize_symbol(cls, value: Any) -> str:
        return _normalize_symbol_str(value)

    @model_validator(mode="after")
    def _validate_pit(self) -> SymbolPlaybackQualityInput:
        ts_check = resolve_pit_as_of_ns(self.as_of_ns, self.as_of_date)
        sec_ns = self.sec_accepted_ns
        if sec_ns is None and self.fundamental_quality is not None:
            sec_ns = self.fundamental_quality.sec_accepted_ns
        known_from = self.known_from_date
        if known_from is None and self.fundamental_quality is not None:
            known_from = self.fundamental_quality.known_from_date
        validate_pit_timestamps(
            as_of_ns=ts_check,
            sec_accepted_ns=sec_ns,
            prewall_cutoff_date=self.prewall_cutoff_date,
            enforce_prewall=self.enforce_prewall,
            as_of_date=self.as_of_date,
            known_from_date=known_from,
        )
        return self


class SymbolOpportunityConfidence(BaseModel):
    """Exact-Decimal empirical-Bayes confidence and leverage tier classification."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    symbol: str
    side: _risk.Side
    session: str
    symbol_quality_score: Decimal = Field(ge=_ZERO, le=Decimal("100"), allow_inf_nan=False)
    fundamental_score: Decimal = Field(
        default=Decimal("70.00"), ge=_ZERO, le=Decimal("100"), allow_inf_nan=False
    )
    liquidity_score: Decimal = Field(
        default=Decimal("70.00"), ge=_ZERO, le=Decimal("100"), allow_inf_nan=False
    )
    technical_score: Decimal = Field(
        default=Decimal("70.00"), ge=_ZERO, le=Decimal("100"), allow_inf_nan=False
    )
    dilution_risk_flag: bool = False
    disarmed: bool = False
    playback_edge_confidence: Decimal = Field(ge=_ZERO, le=_ONE, allow_inf_nan=False)
    early_extreme_volume_confirmed: bool
    opportunity_quality_score: Decimal = Field(ge=_ZERO, le=Decimal("100"), allow_inf_nan=False)
    confidence_score: Decimal = Field(ge=_ZERO, le=_ONE, allow_inf_nan=False)
    scarcity_weight: Decimal = Field(ge=_ZERO, le=_ONE, allow_inf_nan=False)
    interval_coverage: Decimal = Field(ge=_ZERO, le=_ONE, allow_inf_nan=False)
    scarcity_penalized: bool
    n_ignition_events: int = Field(ge=0)
    n_reconcile_events: int = Field(ge=0)
    leverage_tier: Literal[
        "SCARCE_OR_LOW_CONFIDENCE",
        "STANDARD_CONVICTION",
        "MAX_AUTO_LEVERAGE_EXTREME_VOLUME",
    ]
    reasons: tuple[str, ...]
    # Desk Refinement A (PAPER opt-in): when True, SEC filing/dilution attributes are kept
    # strictly as observational metadata and are not order-eligible gating inputs.
    sec_advisory_only: bool = False
    sec_flags_order_eligible: bool = True


class MaxAutoLeverageDecision(BaseModel):
    """Session-aware auto-leverage sizing and pyramid/protection decision bounded by risk.py."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    symbol: str
    resolved_symbol: str
    resolved_exchange: str
    side: _risk.Side
    effective_side: _risk.Side
    session: str
    tier: Literal[
        "MAX_AUTO_LEVERAGE_EXTREME_VOLUME",
        "STANDARD_CONVICTION",
        "SCARCE_OR_LOW_CONFIDENCE",
        "DISARMED",
    ]
    leverage_tier: Literal[
        "SCARCE_OR_LOW_CONFIDENCE",
        "STANDARD_CONVICTION",
        "MAX_AUTO_LEVERAGE_EXTREME_VOLUME",
    ]
    leverage_stage: Literal["STAGE1_ETF_PROXY", "STAGE2_VOL_MARGIN", "UNLEVERED_DELEVERED"]
    is_leveraged_or_inverse: bool
    leverage_factor: Decimal = Field(ge=_ZERO, allow_inf_nan=False)
    initial_tranche_leverage: Decimal = Field(ge=_ZERO, le=Decimal("1.00"), allow_inf_nan=False)
    max_permitted_leverage: Decimal = Field(
        ge=_ZERO, le=DEFAULT_RTH_INTRADAY_MAX_MULT, allow_inf_nan=False
    )
    confidence_score: Decimal = Field(ge=_ZERO, le=_ONE, allow_inf_nan=False)
    symbol_quality_score: Decimal = Field(ge=_ZERO, le=Decimal("100"), allow_inf_nan=False)
    fundamental_score: Decimal = Field(ge=_ZERO, le=Decimal("100"), allow_inf_nan=False)
    liquidity_score: Decimal = Field(ge=_ZERO, le=Decimal("100"), allow_inf_nan=False)
    technical_score: Decimal = Field(ge=_ZERO, le=Decimal("100"), allow_inf_nan=False)
    risk_per_trade_pct: Decimal = Field(ge=_ZERO, le=Decimal("0.0150"), allow_inf_nan=False)
    single_tranche_notional_pct: Decimal = Field(ge=_ZERO, le=Decimal("1.00"), allow_inf_nan=False)
    target_cumulative_notional_mult: Decimal = Field(
        ge=_ZERO, le=DEFAULT_RTH_INTRADAY_MAX_MULT, allow_inf_nan=False
    )
    rth_pyramid_target_mult: Decimal = Field(
        ge=_ZERO, le=DEFAULT_RTH_INTRADAY_MAX_MULT, allow_inf_nan=False
    )
    arm_house_money_pyramid: bool
    arm_rth_pyramid_on_open: bool
    protection_order_type: Literal["STOP", "STOP_LIMIT"]
    stop_limit_collar_bps: Decimal = Field(ge=_ZERO, allow_inf_nan=False)
    rule_612_stop_price: Decimal = Field(gt=_ZERO, allow_inf_nan=False)
    rule_612_stop_distance_pct: Decimal = Field(
        gt=_ZERO, le=_risk.MAX_STOP_LOSS_PCT, allow_inf_nan=False
    )
    session_stop_cap_pct: Decimal = Field(gt=_ZERO, le=_risk.MAX_STOP_LOSS_PCT, allow_inf_nan=False)
    worst_case_tranche_loss_pct: Decimal = Field(
        ge=_ZERO, le=_risk.DAILY_DRAWDOWN_BREAKER_PCT, allow_inf_nan=False
    )
    daily_drawdown_fuse_pct: Decimal = Field(default=_risk.DAILY_DRAWDOWN_BREAKER_PCT)
    exit_rate_reserve_fraction: Decimal = Field(default=_risk.MIN_EXIT_RATE_RESERVE_FRACTION)
    entry_allowed: bool
    blocked_reason: str | None = None
    sized_shares: int = Field(ge=0)
    unprotected_shares_count: Literal[0] = 0
    paper_only: Literal[True] = True
    live_execution_enabled: Literal[False] = False
    cost_model: CarryAndDecayCostModel
    base_resolution: AutoLeverageResolution
    reasons: tuple[str, ...]


AutoLeverageDecision = MaxAutoLeverageDecision


class ExtremeVolumeReconcileInput(BaseModel):
    """Fail-closed exact-Decimal input for climax-volume reconcile-point reversal."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    symbol: str
    position_side: _risk.Side
    session: Literal["PRE_MARKET", "RTH", "AFTER_HOURS", "OVERNIGHT", "CLOSED"] = "RTH"
    current_price: Decimal = Field(gt=_ZERO, allow_inf_nan=False)
    vwap_price: Decimal = Field(gt=_ZERO, allow_inf_nan=False)
    reconcile_level_px: Decimal = Field(gt=_ZERO, allow_inf_nan=False)
    natr_pct: Decimal = Field(
        default=Decimal("0.015"), gt=_ZERO, le=Decimal("0.50"), allow_inf_nan=False
    )
    favorable_r_multiple: Decimal = Field(default=_ZERO, allow_inf_nan=False)
    vwap_extension_natr: Decimal = Field(default=_ZERO, allow_inf_nan=False)
    climax_bar_vol_ratio: Decimal = Field(default=_ZERO, ge=_ZERO, allow_inf_nan=False)
    tod_rvol: Decimal = Field(default=_ZERO, ge=_ZERO, allow_inf_nan=False)
    climax_vol_zscore: Decimal = Field(default=_ZERO, allow_inf_nan=False)
    rejection_wick_ratio: Decimal = Field(default=_ZERO, ge=_ZERO, le=_ONE, allow_inf_nan=False)
    failed_continuation: bool = False
    at_session_extreme: bool = False
    n_reconcile_events: int = Field(default=0, ge=0)
    reconcile_reversal_hit_rate: Decimal = Field(
        default=PLAYBACK_PRIOR_RECONCILE, ge=_ZERO, le=_ONE, allow_inf_nan=False
    )
    etb_available: bool = False
    equity_usd: Decimal = Field(default=Decimal("100000"), gt=_ZERO, allow_inf_nan=False)
    risk_per_trade_pct: Decimal = Field(
        default=Decimal("0.0050"), gt=_ZERO, le=Decimal("0.0150"), allow_inf_nan=False
    )
    max_notional_pct: Decimal = Field(
        default=Decimal("0.50"), gt=_ZERO, le=Decimal("1.00"), allow_inf_nan=False
    )
    unprotected_shares_count: int = Field(default=0, ge=0)
    prewall_cutoff_date: str = PREWALL_CUTOFF_ISO
    as_of_ns: int | None = Field(default=None, gt=0)
    enforce_prewall: bool = True
    paper_only: Literal[True] = True
    live_execution_enabled: Literal[False] = False

    @field_validator("symbol", mode="before")
    @classmethod
    def _normalize_symbol(cls, value: Any) -> str:
        return _normalize_symbol_str(value)

    @model_validator(mode="after")
    def _validate_pit(self) -> ExtremeVolumeReconcileInput:
        ts_check = self.as_of_ns if self.as_of_ns is not None else PREWALL_CUTOFF_UTC_NS
        validate_pit_timestamps(
            as_of_ns=ts_check,
            prewall_cutoff_date=self.prewall_cutoff_date,
            enforce_prewall=self.enforce_prewall,
        )
        return self


class ExtremeVolumeReconcileDecision(BaseModel):
    """Output of climax-volume reconcile-point reversal evaluator."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    symbol: str
    position_side: _risk.Side
    target_side: _risk.Side
    execution_side: _risk.Side
    resolved_symbol: str
    route_type: Literal["DIRECT_SHORT_ETB", "INVERSE_HEDGE_ETF", "DIRECT_LONG", "BLOCKED"]
    is_inverse_hedge: bool
    session: str
    should_reverse: bool
    flatten_first: Literal[True] = True
    high_conviction_climax: bool
    reconcile_confidence: Decimal = Field(ge=_ZERO, le=_ONE, allow_inf_nan=False)
    shrunk_reconcile_hit_rate: Decimal = Field(ge=_ZERO, le=_ONE, allow_inf_nan=False)
    rule_612_stop_price: Decimal = Field(gt=_ZERO, allow_inf_nan=False)
    rule_612_stop_distance_pct: Decimal = Field(
        gt=_ZERO, le=_risk.MAX_STOP_LOSS_PCT, allow_inf_nan=False
    )
    session_stop_cap_pct: Decimal = Field(gt=_ZERO, le=_risk.MAX_STOP_LOSS_PCT, allow_inf_nan=False)
    sized_shares: int = Field(ge=0)
    reverse_trailing_policy: Literal["4_TIER_LOSSLESS_PROGRESSIVE"] = "4_TIER_LOSSLESS_PROGRESSIVE"
    unprotected_shares_count: Literal[0] = 0
    paper_only: Literal[True] = True
    live_execution_enabled: Literal[False] = False
    blocked_reason: str | None = None
    reasons: tuple[str, ...]


def evaluate_symbol_opportunity_confidence(
    inp: SymbolPlaybackQualityInput,
    *,
    hit_1r_is_posterior: bool = False,
    survival_is_posterior: bool = False,
    sec_advisory_only: bool = False,
) -> SymbolOpportunityConfidence:
    """Evaluate Empirical-Bayes playback confidence and early-extreme-volume tier.

    `sec_advisory_only=True` (PAPER opt-in, Desk Refinement A) decouples SEC filing/dilution
    attributes from automated entry gating: they never derate, disqualify or zero-out the
    opportunity and are returned only as observational metadata. The default `False` keeps
    the existing (LIVE) behavior byte-for-byte unchanged.
    """
    reasons: list[str] = []
    n_ign = Decimal(inp.n_ignition_events)
    scarcity_weight = (n_ign / (n_ign + DEFAULT_SCARCITY_PRIOR_STRENGTH)).quantize(
        _Q6, rounding=ROUND_HALF_UP
    )
    interval_coverage = min(_ONE, Decimal(inp.intervals_available_count) / Decimal("5")).quantize(
        _Q6, rounding=ROUND_HALF_UP
    )

    calibrated_m3_mode = any(
        (
            inp.fundamental_quality is not None,
            inp.liquidity_quality is not None,
            inp.session_count is not None,
            inp.breaking_point_stage is not None,
            inp.trigger_interval is not None,
            inp.volume_impulse_ratio is not None,
            inp.hit_2r_rate is not None,
            inp.rule612_boundary_crossed,
            inp.known_from_date is not None,
            inp.as_of_date is not None,
        )
    )

    # Grand-ranking 1R and survival rates already include the pre-wall prior.
    # Keep the original sample weight for scarcity and the raw 2R observation.
    hit_weight = _ONE if hit_1r_is_posterior else scarcity_weight
    survival_weight = _ONE if survival_is_posterior else scarcity_weight
    shrunk_hit = hit_weight * inp.ignition_1r_hit_rate + (_ONE - hit_weight) * PLAYBACK_PRIOR_HIT_1R
    shrunk_surv = (
        survival_weight * inp.ignition_stop_survival_rate
        + (_ONE - survival_weight) * PLAYBACK_PRIOR_STOP_SURVIVAL
    )
    if calibrated_m3_mode and inp.hit_2r_rate is not None:
        shrunk_hit_2r = scarcity_weight * inp.hit_2r_rate + (_ONE - scarcity_weight) * Decimal(
            "0.18"
        )
        hit_1r_comp = _clamp_decimal((shrunk_hit - Decimal("0.22")) / Decimal("0.28"), _ZERO, _ONE)
        hit_2r_comp = _clamp_decimal(
            (shrunk_hit_2r - Decimal("0.10")) / Decimal("0.18"), _ZERO, _ONE
        )
        surv_comp = _clamp_decimal((shrunk_surv - Decimal("0.12")) / Decimal("0.45"), _ZERO, _ONE)
        edge_base = (
            Decimal("0.40") * hit_1r_comp
            + Decimal("0.35") * hit_2r_comp
            + Decimal("0.25") * surv_comp
        )
    else:
        hit_score = _clamp_decimal((shrunk_hit - Decimal("0.25")) / Decimal("0.40"), _ZERO, _ONE)
        surv_score = _clamp_decimal((shrunk_surv - Decimal("0.40")) / Decimal("0.50"), _ZERO, _ONE)
        edge_base = Decimal("0.55") * hit_score + Decimal("0.45") * surv_score

    session_depth_weight = (
        _clamp_decimal(Decimal(inp.session_count) / Decimal("250"), Decimal("0.20"), _ONE)
        if inp.session_count is not None
        else _ONE
    )
    apply_depth_penalty = (
        inp.session_count is not None and inp.session_count < DEFAULT_MIN_SESSIONS_FOR_MAX_LEVERAGE
    )
    playback_edge_confidence = _clamp_decimal(
        edge_base * interval_coverage * (session_depth_weight if apply_depth_penalty else _ONE),
        _ZERO,
        _ONE,
    ).quantize(_Q6, rounding=ROUND_HALF_UP)

    abs_move = abs(inp.move_from_open_pct)
    if inp.session == "PRE_MARKET":
        early_extreme_volume_confirmed = bool(
            inp.tod_rvol >= Decimal("2.0")
            and inp.bar_vol_ratio >= Decimal("3.0")
            and inp.vol_zscore >= Decimal("2.5")
            and Decimal("1.5") <= abs_move <= Decimal("12.0")
            and inp.mtf_alignment_score >= Decimal("65.0")
        )
    elif inp.session in ("RTH", "AFTER_HOURS"):
        early_extreme_volume_confirmed = bool(
            inp.tod_rvol >= Decimal("1.5")
            and (
                inp.vol_buildup_ratio >= Decimal("1.5")
                or inp.vol_zscore >= Decimal("2.0")
                or inp.bar_vol_ratio >= Decimal("2.5")
            )
            and Decimal("1.0") <= abs_move <= Decimal("12.0")
            and inp.mtf_alignment_score >= Decimal("65.0")
        )
    else:
        early_extreme_volume_confirmed = False

    if calibrated_m3_mode:
        if inp.volume_impulse_ratio is not None and inp.volume_impulse_ratio < Decimal("2.5"):
            early_extreme_volume_confirmed = False
        elif (
            inp.session in ("PRE_MARKET", "RTH", "AFTER_HOURS")
            and inp.breaking_point_stage in ("EARLY_IGNITION", "CRITICAL_BREAKOUT")
            and inp.volume_impulse_ratio is not None
            and inp.volume_impulse_ratio >= Decimal("2.5")
            and inp.mtf_alignment_score >= Decimal("65.0")
            and Decimal("0.5") <= abs_move <= Decimal("15.0")
        ):
            early_extreme_volume_confirmed = True

    if early_extreme_volume_confirmed:
        reasons.append("EARLY_EXTREME_VOLUME_CONFIRMED")

    eff_dvol = (
        inp.liquidity_quality.dollar_vol_20d_usd
        if inp.liquidity_quality is not None
        else inp.dollar_vol_usd
    )
    eff_spread = (
        inp.liquidity_quality.spread_bps if inp.liquidity_quality is not None else inp.spread_bps
    )
    max_spread = Decimal("35.0") if inp.session == "PRE_MARKET" else Decimal("15.0")
    spread_ok = eff_spread <= max_spread
    liquidity_ok = eff_dvol >= Decimal("5000000")
    stress_ok = (not inp.crash_detected) and (
        inp.stress_vix_level is None or inp.stress_vix_level < Decimal("25")
    )
    macro_aligned = (inp.side == "LONG" and inp.macro_regime == 1) or (
        inp.side == "SHORT" and inp.macro_regime == -1
    )
    scarce_sessions = (
        inp.session_count is not None and inp.session_count < DEFAULT_MIN_SESSIONS_FOR_MAX_LEVERAGE
    )
    scarcity_penalized = (
        inp.n_ignition_events < DEFAULT_MIN_EVENTS_FOR_MAX_LEVERAGE
        or inp.intervals_available_count < 3
        or scarce_sessions
    )

    dilution_risk_flag = (
        inp.fundamental_quality.dilution_risk_flag if inp.fundamental_quality is not None else False
    )
    # SEC dilution only gates when not decoupled into advisory-only metadata.
    dilution_gate = dilution_risk_flag and not sec_advisory_only
    l1_depth_thin = (
        inp.liquidity_quality is not None
        and inp.liquidity_quality.l1_depth_usd is not None
        and inp.liquidity_quality.l1_depth_usd < Decimal("25000")
    )
    low_playback_edge = (
        calibrated_m3_mode
        and inp.n_ignition_events >= DEFAULT_MIN_EVENTS_FOR_MAX_LEVERAGE
        and playback_edge_confidence < Decimal("0.15")
    )

    if inp.n_ignition_events < DEFAULT_MIN_EVENTS_FOR_MAX_LEVERAGE:
        reasons.append("SCARCE_IGNITION_EVENTS")
    if inp.intervals_available_count < 3:
        reasons.append("LOW_INTERVAL_COVERAGE")
    if scarce_sessions:
        reasons.append("SCARCE_SESSION_COVERAGE")
    if not spread_ok:
        reasons.append("SPREAD_EXCEEDS_LIMIT")
    if not liquidity_ok:
        reasons.append("LIQUIDITY_BELOW_FLOOR")
    if inp.crash_detected:
        reasons.append("CRASH_DETECTED")
    if inp.stress_vix_level is not None and inp.stress_vix_level >= Decimal("25"):
        reasons.append("STRESS_VIX_ELEVATED")
    if not macro_aligned:
        reasons.append("MACRO_REGIME_MISALIGNED")
    if inp.session == "CLOSED":
        reasons.append("SESSION_CLOSED")
    if dilution_risk_flag:
        reasons.append(
            "DILUTION_RISK_ADVISORY_ONLY" if sec_advisory_only else "DILUTION_RISK_FLAGGED"
        )
    if inp.rule612_boundary_crossed:
        reasons.append("RULE612_BOUNDARY_CROSSED")
    if l1_depth_thin:
        reasons.append("THIN_L1_DEPTH")
    if low_playback_edge:
        reasons.append("LOW_PLAYBACK_EDGE_CONFIDENCE")

    vol_tod_norm = _clamp_decimal(inp.tod_rvol / Decimal("2.5"), _ZERO, _ONE)
    vol_bvr_norm = _clamp_decimal(inp.bar_vol_ratio / Decimal("3.5"), _ZERO, _ONE)
    vol_z_norm = _clamp_decimal(inp.vol_zscore / Decimal("3.0"), _ZERO, _ONE)
    vol_pts = Decimal("20.0") * (
        Decimal("0.45") * vol_tod_norm
        + Decimal("0.30") * vol_bvr_norm
        + Decimal("0.25") * vol_z_norm
    )

    if not calibrated_m3_mode:
        dvol_score = _clamp_decimal(eff_dvol / Decimal("25000000"), _ZERO, _ONE)
        spread_score = (
            _clamp_decimal(_ONE - (eff_spread / max_spread), _ZERO, _ONE) if spread_ok else _ZERO
        )
        liq_pts = Decimal("20.0") * (Decimal("0.60") * dvol_score + Decimal("0.40") * spread_score)
        natr_pts = (
            Decimal("10.0")
            if Decimal("0.004") <= inp.natr_pct <= Decimal("0.060")
            else Decimal("5.0")
        )
        symbol_quality_score = _clamp_decimal(
            Decimal("0.35") * inp.research_conviction_score
            + Decimal("35.0") * playback_edge_confidence
            + liq_pts
            + natr_pts,
            _ZERO,
            Decimal("100"),
        ).quantize(_Q4, rounding=ROUND_HALF_UP)

        if Decimal("1.5") <= abs_move <= Decimal("8.0"):
            move_pts = Decimal("10.0")
        elif Decimal("1.0") <= abs_move <= Decimal("12.0"):
            move_pts = Decimal("7.0")
        else:
            move_pts = Decimal("2.0")

        opportunity_quality_score = _clamp_decimal(
            Decimal("0.45") * symbol_quality_score
            + Decimal("0.25") * inp.mtf_alignment_score
            + vol_pts
            + move_pts,
            _ZERO,
            Decimal("100"),
        ).quantize(_Q4, rounding=ROUND_HALF_UP)

        raw_conf = (
            Decimal("0.40") * playback_edge_confidence
            + Decimal("0.20") * interval_coverage
            + Decimal("0.20") * (inp.mtf_alignment_score / Decimal("100"))
            + Decimal("0.10") * (inp.research_conviction_score / Decimal("100"))
            + Decimal("0.10")
            * (Decimal("1.0") if early_extreme_volume_confirmed else Decimal("0.20"))
        )
        if (not liquidity_ok) or (not spread_ok) or (not stress_ok) or inp.session == "CLOSED":
            raw_conf = min(raw_conf * Decimal("0.60"), Decimal("0.45"))
        confidence_score = _clamp_decimal(raw_conf, _ZERO, _ONE).quantize(
            _Q6, rounding=ROUND_HALF_UP
        )

        liquidity_score = _clamp_decimal(
            (liq_pts / Decimal("20.0")) * Decimal("100"), _ZERO, Decimal("100")
        ).quantize(_Q4, rounding=ROUND_HALF_UP)
        fundamental_score = inp.research_conviction_score.quantize(_Q4, rounding=ROUND_HALF_UP)
        technical_score = _clamp_decimal(
            Decimal("0.45") * inp.mtf_alignment_score
            + Decimal("30.0") * playback_edge_confidence
            + vol_pts * Decimal("1.25"),
            _ZERO,
            Decimal("100"),
        ).quantize(_Q4, rounding=ROUND_HALF_UP)
    else:
        liq_prof = (
            inp.liquidity_quality
            if inp.liquidity_quality is not None
            else compute_liquidity_quality_profile(
                dollar_vol_20d_usd=eff_dvol,
                spread_bps=eff_spread,
                l1_depth_usd=None,
                session=inp.session,
            )
        )
        liquidity_score = liq_prof.liquidity_quality_score
        # PAPER sec_advisory_only: SEC filing/dilution hygiene penalties baked into
        # fundamental_quality never leak into fundamental_score (LIVE stays unchanged).
        fundamental_score = (
            inp.fundamental_quality.fundamental_quality_score
            if inp.fundamental_quality is not None and not sec_advisory_only
            else inp.research_conviction_score.quantize(_Q4, rounding=ROUND_HALF_UP)
        )
        eff_impulse = (
            inp.volume_impulse_ratio if inp.volume_impulse_ratio is not None else inp.bar_vol_ratio
        )
        impulse_norm = _clamp_decimal(eff_impulse / Decimal("4.0"), _ZERO, _ONE)
        vol_pts_30 = Decimal("30.0") * (
            Decimal("0.30") * vol_tod_norm
            + Decimal("0.25") * vol_bvr_norm
            + Decimal("0.20") * vol_z_norm
            + Decimal("0.25") * impulse_norm
        )
        if inp.breaking_point_stage in ("EARLY_IGNITION", "CRITICAL_BREAKOUT"):
            stage_pts = Decimal("10.0")
        else:
            stage_pts = Decimal("6.0")
        if inp.trigger_interval in ("1s", "5s"):
            iv_pts = Decimal("5.0")
        elif inp.trigger_interval == "15s":
            iv_pts = Decimal("4.0")
        else:
            iv_pts = Decimal("3.0")
        natr_bonus = (
            Decimal("5.0")
            if Decimal("0.0010") <= inp.natr_pct <= Decimal("0.060")
            else Decimal("1.0")
        )
        technical_score = _clamp_decimal(
            Decimal("0.35") * inp.mtf_alignment_score
            + vol_pts_30
            + stage_pts
            + iv_pts
            + Decimal("20.0") * playback_edge_confidence
            + natr_bonus,
            _ZERO,
            Decimal("100"),
        ).quantize(_Q4, rounding=ROUND_HALF_UP)

        dilution_mult = Decimal("0.65") if dilution_gate else _ONE
        r612_mult = Decimal("0.75") if inp.rule612_boundary_crossed else _ONE
        raw_symbol_quality = (
            Decimal("0.35") * fundamental_score
            + Decimal("0.35") * liquidity_score
            + Decimal("0.30") * technical_score
        )
        symbol_quality_score = _clamp_decimal(
            raw_symbol_quality * dilution_mult * r612_mult,
            _ZERO,
            Decimal("100"),
        ).quantize(_Q4, rounding=ROUND_HALF_UP)
        opportunity_quality_score = _clamp_decimal(
            Decimal("0.45") * symbol_quality_score
            + Decimal("0.25") * technical_score
            + Decimal("0.15") * liquidity_score
            + Decimal("0.15") * fundamental_score,
            _ZERO,
            Decimal("100"),
        ).quantize(_Q4, rounding=ROUND_HALF_UP)
        raw_conf = (
            Decimal("0.30") * (fundamental_score / Decimal("100"))
            + Decimal("0.30") * (liquidity_score / Decimal("100"))
            + Decimal("0.12") * (technical_score / Decimal("100"))
            + Decimal("0.08") * playback_edge_confidence
            + Decimal("0.10") * interval_coverage
            + Decimal("0.10")
            * (Decimal("1.0") if early_extreme_volume_confirmed else Decimal("0.20"))
        )
        if scarce_sessions:
            raw_conf = min(raw_conf * session_depth_weight, Decimal("0.48"))
        if (
            (not liquidity_ok)
            or (not spread_ok)
            or (not stress_ok)
            or inp.session == "CLOSED"
            or dilution_gate
            or inp.rule612_boundary_crossed
            or l1_depth_thin
            or (fundamental_score < Decimal("35") and not sec_advisory_only)
            or liquidity_score < Decimal("35")
            or low_playback_edge
        ):
            raw_conf = min(raw_conf * Decimal("0.55"), Decimal("0.42"))
        confidence_score = _clamp_decimal(raw_conf, _ZERO, _ONE).quantize(
            _Q6, rounding=ROUND_HALF_UP
        )

    low_quality_gate = calibrated_m3_mode and (
        dilution_gate
        or inp.rule612_boundary_crossed
        or l1_depth_thin
        or (fundamental_score < Decimal("35") and not sec_advisory_only)
        or liquidity_score < Decimal("35")
        or low_playback_edge
    )
    high_quality_gate = (not calibrated_m3_mode) or (
        fundamental_score >= Decimal("70")
        and liquidity_score >= Decimal("75")
        and technical_score >= Decimal("75")
        and playback_edge_confidence >= Decimal("0.35")
        and not dilution_gate
        and not inp.rule612_boundary_crossed
        and not l1_depth_thin
    )

    if (
        scarcity_penalized
        or (not liquidity_ok)
        or (not spread_ok)
        or (not stress_ok)
        or inp.session == "CLOSED"
        or low_quality_gate
        or confidence_score < Decimal("0.50")
    ):
        leverage_tier: Literal[
            "SCARCE_OR_LOW_CONFIDENCE",
            "STANDARD_CONVICTION",
            "MAX_AUTO_LEVERAGE_EXTREME_VOLUME",
        ] = "SCARCE_OR_LOW_CONFIDENCE"
        if confidence_score < Decimal("0.50"):
            reasons.append("CONFIDENCE_BELOW_THRESHOLD")
    elif (
        early_extreme_volume_confirmed
        and (not scarcity_penalized)
        and confidence_score >= DEFAULT_MAX_LEVERAGE_CONFIDENCE_MIN
        and opportunity_quality_score >= DEFAULT_MAX_LEVERAGE_QUALITY_MIN
        and high_quality_gate
        and macro_aligned
        and stress_ok
        and spread_ok
        and inp.session in ("PRE_MARKET", "RTH", "AFTER_HOURS")
    ):
        leverage_tier = "MAX_AUTO_LEVERAGE_EXTREME_VOLUME"
        reasons.append("MAX_AUTO_LEVERAGE_QUALIFIED")
    else:
        leverage_tier = "STANDARD_CONVICTION"
        reasons.append("STANDARD_CONVICTION_TIER")

    disarmed = (inp.session == "CLOSED") or inp.crash_detected

    return SymbolOpportunityConfidence(
        symbol=inp.symbol,
        side=inp.side,
        session=inp.session,
        symbol_quality_score=symbol_quality_score,
        fundamental_score=fundamental_score,
        liquidity_score=liquidity_score,
        technical_score=technical_score,
        dilution_risk_flag=dilution_risk_flag,
        disarmed=disarmed,
        playback_edge_confidence=playback_edge_confidence,
        early_extreme_volume_confirmed=early_extreme_volume_confirmed,
        opportunity_quality_score=opportunity_quality_score,
        confidence_score=confidence_score,
        scarcity_weight=scarcity_weight,
        interval_coverage=interval_coverage,
        scarcity_penalized=scarcity_penalized,
        n_ignition_events=inp.n_ignition_events,
        n_reconcile_events=inp.n_reconcile_events,
        leverage_tier=leverage_tier,
        reasons=tuple(reasons),
        sec_advisory_only=bool(sec_advisory_only),
        sec_flags_order_eligible=not sec_advisory_only,
    )


def resolve_quality_confidence_auto_leverage(
    signal: ConvictionSignalInput,
    opportunity: SymbolOpportunityConfidence,
    *,
    margin_snapshot: BrokerMarginSnapshot | None = None,
    asset_policy: AssetMarginPolicy | None = None,
    drawdown_breaker: _risk.DailyDrawdownBreaker | None = None,
    rate_budget: _risk.ProtectiveExitRateBudget | None = None,
    now_s: float = 0.0,
    prefer_etf_proxy: bool = True,
    base_risk_per_trade_pct: Decimal = Decimal("0.0050"),
    max_risk_per_trade_pct: Decimal = Decimal("0.0090"),
    base_max_notional_pct: Decimal = Decimal("0.20"),
    max_single_tranche_notional_pct: Decimal = Decimal("1.00"),
    sec_advisory_only: bool = False,
) -> MaxAutoLeverageDecision:
    """Resolve quality & confidence auto-leverage strictly within risk.py & FINRA 4210 bounds.

    `sec_advisory_only=True` (PAPER opt-in) or an opportunity evaluated with it keeps SEC
    dilution flags out of the scarce-tier notional derate; the default leaves LIVE unchanged.
    """
    sec_gate_dilution = opportunity.dilution_risk_flag and not (
        sec_advisory_only or opportunity.sec_advisory_only
    )
    # A CLOSED signal always resolves DISARMED regardless of the opportunity's session.
    if signal.side != opportunity.side or (
        signal.session != "CLOSED" and signal.session != opportunity.session
    ):
        raise ValueError(
            "ConvictionSignalInput (side/session) does not match SymbolOpportunityConfidence"
        )
    if base_risk_per_trade_pct <= _ZERO or max_risk_per_trade_pct < base_risk_per_trade_pct:
        raise ValueError("Invalid risk_per_trade_pct bounds")
    if max_risk_per_trade_pct > _risk.DAILY_DRAWDOWN_BREAKER_PCT:
        raise ValueError("max_risk_per_trade_pct cannot exceed DAILY_DRAWDOWN_BREAKER_PCT (0.0150)")
    if (
        base_max_notional_pct <= _ZERO
        or base_max_notional_pct > Decimal("1.00")
        or max_single_tranche_notional_pct < base_max_notional_pct
        or max_single_tranche_notional_pct > Decimal("1.00")
    ):
        raise ValueError("Invalid single-tranche notional bounds (must be <= 1.00)")

    reasons: list[str] = list(opportunity.reasons)
    session_norm = str(signal.session).strip().upper()
    stop_cap = _session_stop_cap(session_norm)

    tier = opportunity.leverage_tier
    # Empirical-Bayes scarcity gate: scarce/low-confidence symbols never unlock Stage-1 2x/3x
    # leveraged ETF proxies or Stage-2 >1.0x margin escalation.
    eff_prefer_etf_proxy = False if tier == "SCARCE_OR_LOW_CONFIDENCE" else prefer_etf_proxy
    eff_max_margin = _ONE if tier == "SCARCE_OR_LOW_CONFIDENCE" else DEFAULT_MAX_MARGIN_LEVERAGE

    base_res = resolve_two_stage_auto_leverage(
        signal,
        drawdown_breaker=drawdown_breaker,
        rate_budget=None,
        now_s=now_s,
        prefer_etf_proxy=eff_prefer_etf_proxy,
        max_margin_leverage=eff_max_margin,
        risk_per_trade_pct=base_risk_per_trade_pct,
        max_notional_pct=base_max_notional_pct,
    )

    eff_policy = (
        asset_policy
        if asset_policy is not None
        else extract_asset_margin_policy(
            None, side=base_res.effective_side, symbol=base_res.resolved_symbol
        )
    )
    is_lev = bool(base_res.is_leveraged_or_inverse or eff_policy.is_leveraged_or_inverse)
    cash_only = bool(eff_policy.cash_only)
    broker_mult = (
        margin_snapshot.multiplier
        if margin_snapshot is not None
        else (
            DEFAULT_RTH_INTRADAY_MAX_MULT if session_norm == "RTH" else DEFAULT_REGT_OVERNIGHT_MULT
        )
    )
    mmr_cap = (_ONE / eff_policy.effective_mmr).quantize(_Q4, rounding=ROUND_FLOOR)

    if tier == "SCARCE_OR_LOW_CONFIDENCE":
        eff_risk_pct = (base_risk_per_trade_pct * Decimal("0.50")).quantize(
            _Q6, rounding=ROUND_HALF_UP
        )
        scarce_cap = _clamp_decimal(
            Decimal("0.10")
            + Decimal("0.40")
            * (
                Decimal("0.60") * opportunity.confidence_score
                + Decimal("0.40") * (opportunity.symbol_quality_score / Decimal("100"))
            ),
            Decimal("0.10"),
            Decimal("0.50"),
        ).quantize(_Q4, rounding=ROUND_HALF_UP)
        if sec_gate_dilution or (
            opportunity.fundamental_score < Decimal("35")
            and not (sec_advisory_only or opportunity.sec_advisory_only)
        ):
            eff_notional_pct = min(
                Decimal("1.00"),
                (base_max_notional_pct * Decimal("0.50")),
                (scarce_cap * Decimal("0.35")).quantize(_Q4, rounding=ROUND_HALF_UP),
            ).quantize(_Q4, rounding=ROUND_HALF_UP)
        else:
            eff_notional_pct = min(
                Decimal("1.00"), (base_max_notional_pct * Decimal("0.50"))
            ).quantize(_Q4, rounding=ROUND_HALF_UP)
        arm_house_money_pyramid = False
        arm_rth_pyramid_on_open = False
        rth_pyramid_target_mult = scarce_cap
        target_cumulative_notional_mult = scarce_cap
        reasons.append("SCARCE_OR_LOW_CONFIDENCE_DERATE_0_5X")
    elif tier == "STANDARD_CONVICTION":
        eff_risk_pct = base_risk_per_trade_pct
        eff_notional_pct = (
            min(Decimal("1.00"), base_max_notional_pct * base_res.leverage_factor)
            if base_res.leverage_stage == "STAGE2_VOL_MARGIN"
            else min(Decimal("1.00"), base_max_notional_pct)
        ).quantize(_Q4, rounding=ROUND_HALF_UP)
        arm_house_money_pyramid = False
        arm_rth_pyramid_on_open = False
        rth_pyramid_target_mult = (
            Decimal("1.00")
            if (is_lev or cash_only)
            else min(DEFAULT_REGT_OVERNIGHT_MULT, mmr_cap, max(_ONE, broker_mult))
        )
        target_cumulative_notional_mult = (
            Decimal("1.00")
            if (is_lev or cash_only)
            else min(
                eff_policy.max_asset_notional_mult,
                DEFAULT_REGT_OVERNIGHT_MULT,
                max(_ONE, broker_mult),
            )
        )
    else:
        conf_span = max(
            Decimal("0.50"),
            min(
                _ONE,
                Decimal("0.50")
                + (
                    (opportunity.confidence_score - DEFAULT_MAX_LEVERAGE_CONFIDENCE_MIN)
                    / Decimal("0.15")
                )
                * Decimal("0.50"),
            ),
        )
        eff_risk_pct = (
            base_risk_per_trade_pct + (max_risk_per_trade_pct - base_risk_per_trade_pct) * conf_span
        ).quantize(_Q6, rounding=ROUND_HALF_UP)
        tranche_cap = min(max_single_tranche_notional_pct, Decimal("1.00"))
        if cash_only:
            tranche_cap = min(tranche_cap, Decimal("1.00"))
        eff_notional_pct = min(
            tranche_cap,
            base_max_notional_pct + (tranche_cap - base_max_notional_pct) * conf_span,
        ).quantize(_Q4, rounding=ROUND_HALF_UP)

        if is_lev or cash_only:
            rth_pyramid_target_mult = Decimal("1.00")
            target_cumulative_notional_mult = Decimal("1.00")
            arm_house_money_pyramid = False
            arm_rth_pyramid_on_open = False
            reasons.append("LEVERAGED_ETF_OR_CASH_NO_MARGIN_STACK")
        else:
            rth_pyramid_target_mult = max(
                _ONE, min(DEFAULT_RTH_INTRADAY_MAX_MULT, mmr_cap, max(_ONE, broker_mult))
            ).quantize(_Q4, rounding=ROUND_FLOOR)
            if session_norm == "RTH":
                target_cumulative_notional_mult = rth_pyramid_target_mult
                arm_house_money_pyramid = True
                arm_rth_pyramid_on_open = False
                reasons.append("RTH_HOUSE_MONEY_PYRAMID_ARMED")
            elif session_norm == "PRE_MARKET":
                target_cumulative_notional_mult = max(
                    _ONE, min(DEFAULT_REGT_OVERNIGHT_MULT, mmr_cap, max(_ONE, broker_mult))
                ).quantize(_Q4, rounding=ROUND_FLOOR)
                arm_house_money_pyramid = False
                arm_rth_pyramid_on_open = True
                reasons.append("PREMARKET_COLLARED_STOP_LIMIT_ARM_RTH_PYRAMID")
            else:
                target_cumulative_notional_mult = max(
                    _ONE, min(DEFAULT_REGT_OVERNIGHT_MULT, mmr_cap, max(_ONE, broker_mult))
                ).quantize(_Q4, rounding=ROUND_FLOOR)
                arm_house_money_pyramid = False
                arm_rth_pyramid_on_open = False

    # Clamp stop strictly to session Rule-612 cap (2.00% RTH, 1.50% PM/AH, 1.00% OVERNIGHT)
    stop_price = _risk.compute_capped_stop_price(
        entry_price=signal.entry_price,
        side=base_res.effective_side,
        desired_stop=base_res.rule_612_stop_price
        if (abs(signal.entry_price - base_res.rule_612_stop_price) / signal.entry_price <= stop_cap)
        else None,
        max_loss_pct=stop_cap,
    )
    stop_dist_pct = (abs(signal.entry_price - stop_price) / signal.entry_price).quantize(
        _Q6, rounding=ROUND_HALF_UP
    )

    protection_order_type: Literal["STOP", "STOP_LIMIT"] = (
        "STOP_LIMIT" if session_norm in ("PRE_MARKET", "AFTER_HOURS", "OVERNIGHT") else "STOP"
    )
    stop_limit_collar_bps = (
        Decimal("25.0") if protection_order_type == "STOP_LIMIT" else Decimal("0.0")
    )

    entry_allowed = base_res.entry_allowed
    blocked_reason = base_res.blocked_reason
    if session_norm == "CLOSED":
        entry_allowed = False
        blocked_reason = "SESSION_CLOSED"
    if signal.symbol != opportunity.symbol:
        entry_allowed = False
        blocked_reason = "HOLD_IDENTITY_MISMATCH"

    if not entry_allowed:
        sized_shares = 0
    else:
        if tier == "STANDARD_CONVICTION" and stop_dist_pct == base_res.rule_612_stop_distance_pct:
            candidate_shares = base_res.sized_shares
        else:
            candidate_shares = _risk.size_position_by_risk(
                equity=signal.equity_usd,
                entry_price=signal.entry_price,
                stop_price=stop_price,
                risk_per_trade_pct=eff_risk_pct,
                max_notional_pct=eff_notional_pct,
            )
            if base_res.leverage_stage == "UNLEVERED_DELEVERED" and base_res.leverage_factor < _ONE:
                candidate_shares = max(0, int(Decimal(candidate_shares) * base_res.leverage_factor))

        # Enforce -1.50% worst-case single-tranche fuse: qty * (stop_dist + slip) <= 1.50% * equity
        worst_per_share = (
            abs(signal.entry_price - stop_price)
            + signal.entry_price * DEFAULT_PYRAMID_SLIP_BUFFER_PCT
        )
        if worst_per_share > _ZERO:
            max_by_fuse = int(
                (
                    (signal.equity_usd * _risk.DAILY_DRAWDOWN_BREAKER_PCT) / worst_per_share
                ).to_integral_value(rounding=ROUND_FLOOR)
            )
            candidate_shares = min(candidate_shares, max(0, max_by_fuse))

        if margin_snapshot is not None:
            aff = evaluate_broker_margin_affordability(
                snapshot=margin_snapshot,
                asset_policy=eff_policy,
                session=session_norm,
                entry_price=signal.entry_price,
                requested_qty=candidate_shares,
                disallow_leveraged_etf_margin=True,
            )
            candidate_shares = aff.capped_qty
            if candidate_shares <= 0:
                entry_allowed = False
                blocked_reason = aff.reason

        sized_shares = max(0, candidate_shares)
        if (
            entry_allowed
            and sized_shares > 0
            and rate_budget is not None
            and not rate_budget.try_consume(now_s, is_exit=False)
        ):
            entry_allowed = False
            blocked_reason = "PROTECTIVE_EXIT_RATE_RESERVE_ONLY"
            sized_shares = 0

    if not entry_allowed:
        decision_tier: Literal[
            "MAX_AUTO_LEVERAGE_EXTREME_VOLUME",
            "STANDARD_CONVICTION",
            "SCARCE_OR_LOW_CONFIDENCE",
            "DISARMED",
        ] = "DISARMED"
        initial_tranche_leverage = Decimal("0.0000")
        max_permitted_leverage = Decimal("0.0000")
        arm_house_money_pyramid = False
        arm_rth_pyramid_on_open = False
    else:
        decision_tier = tier
        actual_notional_pct = (
            (Decimal(sized_shares) * signal.entry_price / signal.equity_usd).quantize(
                _Q4, rounding=ROUND_HALF_UP
            )
            if sized_shares > 0
            else Decimal("0.0000")
        )
        initial_tranche_leverage = min(Decimal("1.00"), max(_ZERO, actual_notional_pct))
        max_permitted_leverage = target_cumulative_notional_mult

    worst_case_loss_usd = Decimal(sized_shares) * (
        abs(signal.entry_price - stop_price) + signal.entry_price * DEFAULT_PYRAMID_SLIP_BUFFER_PCT
    )
    worst_case_tranche_loss_pct = min(
        _risk.DAILY_DRAWDOWN_BREAKER_PCT,
        (worst_case_loss_usd / signal.equity_usd).quantize(_Q6, rounding=ROUND_HALF_UP),
    )

    return MaxAutoLeverageDecision(
        symbol=signal.symbol,
        resolved_symbol=base_res.resolved_symbol,
        resolved_exchange=base_res.resolved_exchange,
        side=signal.side,
        effective_side=base_res.effective_side,
        session=session_norm,
        tier=decision_tier,
        leverage_tier=tier,
        leverage_stage=base_res.leverage_stage,
        is_leveraged_or_inverse=is_lev,
        leverage_factor=base_res.leverage_factor,
        initial_tranche_leverage=initial_tranche_leverage,
        max_permitted_leverage=max_permitted_leverage,
        confidence_score=opportunity.confidence_score,
        symbol_quality_score=opportunity.symbol_quality_score,
        fundamental_score=opportunity.fundamental_score,
        liquidity_score=opportunity.liquidity_score,
        technical_score=opportunity.technical_score,
        risk_per_trade_pct=eff_risk_pct,
        single_tranche_notional_pct=eff_notional_pct,
        target_cumulative_notional_mult=target_cumulative_notional_mult,
        rth_pyramid_target_mult=rth_pyramid_target_mult,
        arm_house_money_pyramid=arm_house_money_pyramid,
        arm_rth_pyramid_on_open=arm_rth_pyramid_on_open,
        protection_order_type=protection_order_type,
        stop_limit_collar_bps=stop_limit_collar_bps,
        rule_612_stop_price=stop_price,
        rule_612_stop_distance_pct=stop_dist_pct,
        session_stop_cap_pct=stop_cap,
        worst_case_tranche_loss_pct=worst_case_tranche_loss_pct,
        daily_drawdown_fuse_pct=_risk.DAILY_DRAWDOWN_BREAKER_PCT,
        exit_rate_reserve_fraction=_risk.MIN_EXIT_RATE_RESERVE_FRACTION,
        entry_allowed=entry_allowed,
        blocked_reason=blocked_reason,
        sized_shares=sized_shares,
        unprotected_shares_count=0,
        paper_only=True,
        live_execution_enabled=False,
        cost_model=base_res.cost_model,
        base_resolution=base_res,
        reasons=tuple(dict.fromkeys(reasons)),
    )


def _blocked_reconcile_decision(
    req: ExtremeVolumeReconcileInput,
    *,
    reason: str,
    reasons: Sequence[str],
    reconcile_confidence: Decimal,
    shrunk_hit_rate: Decimal,
    stop_cap: Decimal,
    stop_price: Decimal,
    stop_dist_pct: Decimal,
) -> ExtremeVolumeReconcileDecision:
    target_side: _risk.Side = "SHORT" if req.position_side == "LONG" else "LONG"
    return ExtremeVolumeReconcileDecision(
        symbol=req.symbol,
        position_side=req.position_side,
        target_side=target_side,
        execution_side=target_side,
        resolved_symbol=req.symbol,
        route_type="BLOCKED",
        is_inverse_hedge=False,
        session=req.session,
        should_reverse=False,
        flatten_first=True,
        high_conviction_climax=req.climax_bar_vol_ratio >= DEFAULT_CLIMAX_HIGH_CONVICTION_VOL_RATIO,
        reconcile_confidence=reconcile_confidence,
        shrunk_reconcile_hit_rate=shrunk_hit_rate,
        rule_612_stop_price=stop_price,
        rule_612_stop_distance_pct=stop_dist_pct,
        session_stop_cap_pct=stop_cap,
        sized_shares=0,
        reverse_trailing_policy="4_TIER_LOSSLESS_PROGRESSIVE",
        unprotected_shares_count=0,
        paper_only=True,
        live_execution_enabled=False,
        blocked_reason=reason,
        reasons=tuple(reasons),
    )


def evaluate_extreme_volume_reconcile_reverse(
    req: ExtremeVolumeReconcileInput,
    *,
    drawdown_breaker: _risk.DailyDrawdownBreaker | None = None,
    rate_budget: _risk.ProtectiveExitRateBudget | None = None,
    now_s: float = 0.0,
    proxy_registry: Mapping[str, LeveragedProxySpec] | None = None,
) -> ExtremeVolumeReconcileDecision:
    """Fail-closed exact-Decimal detector for true climax volume reconcile-point reversal."""
    stop_cap = _session_stop_cap(req.session)
    target_side: _risk.Side = "SHORT" if req.position_side == "LONG" else "LONG"

    n_rec = Decimal(req.n_reconcile_events)
    w_rec = n_rec / (n_rec + DEFAULT_SCARCITY_PRIOR_STRENGTH)
    shrunk_hit = (
        w_rec * req.reconcile_reversal_hit_rate + (_ONE - w_rec) * PLAYBACK_PRIOR_RECONCILE
    ).quantize(_Q6, rounding=ROUND_HALF_UP)

    ext_ok = (req.favorable_r_multiple >= DEFAULT_CLIMAX_EXTENSION_R_MIN) or (
        req.vwap_extension_natr >= DEFAULT_CLIMAX_EXTENSION_NATR_MIN
    )
    climax_ok = (req.climax_bar_vol_ratio >= DEFAULT_CLIMAX_VOL_RATIO_MIN) and (
        req.tod_rvol >= DEFAULT_CLIMAX_VOL_RATIO_MIN or req.climax_vol_zscore >= Decimal("3.00")
    )
    wick_ok = (
        req.rejection_wick_ratio >= DEFAULT_CLIMAX_WICK_REJECTION_MIN
    ) and req.failed_continuation
    break_ok = (
        req.current_price <= req.reconcile_level_px
        if req.position_side == "LONG"
        else req.current_price >= req.reconcile_level_px
    )
    high_conv_climax = req.climax_bar_vol_ratio >= DEFAULT_CLIMAX_HIGH_CONVICTION_VOL_RATIO

    conf_raw = shrunk_hit
    if ext_ok and climax_ok and wick_ok and break_ok:
        conf_raw += Decimal("0.06")
    if high_conv_climax:
        conf_raw += Decimal("0.08")
    if req.session == "PRE_MARKET" or req.at_session_extreme:
        conf_raw += Decimal("0.05")
    if req.rejection_wick_ratio >= Decimal("0.50"):
        conf_raw += Decimal("0.06")
    reconcile_confidence = _clamp_decimal(conf_raw, _ZERO, _ONE).quantize(
        _Q6, rounding=ROUND_HALF_UP
    )

    desired_pct = min(stop_cap, max(Decimal("0.0040"), req.natr_pct * Decimal("0.50")))
    default_des = (
        req.current_price * (_ONE - desired_pct)
        if target_side == "LONG"
        else req.current_price * (_ONE + desired_pct)
    )
    default_stop = _risk.compute_capped_stop_price(
        entry_price=req.current_price,
        side=target_side,
        desired_stop=default_des,
        max_loss_pct=stop_cap,
    )
    default_dist_pct = (abs(req.current_price - default_stop) / req.current_price).quantize(
        _Q6, rounding=ROUND_HALF_UP
    )

    reasons: list[str] = []
    if req.unprotected_shares_count != 0:
        reasons.append("UNPROTECTED_SHARES_PRESENT")
        return _blocked_reconcile_decision(
            req,
            reason="UNPROTECTED_SHARES_PRESENT",
            reasons=reasons,
            reconcile_confidence=reconcile_confidence,
            shrunk_hit_rate=shrunk_hit,
            stop_cap=stop_cap,
            stop_price=default_stop,
            stop_dist_pct=default_dist_pct,
        )
    if req.session == "CLOSED":
        reasons.append("SESSION_CLOSED")
        return _blocked_reconcile_decision(
            req,
            reason="SESSION_CLOSED",
            reasons=reasons,
            reconcile_confidence=reconcile_confidence,
            shrunk_hit_rate=shrunk_hit,
            stop_cap=stop_cap,
            stop_price=default_stop,
            stop_dist_pct=default_dist_pct,
        )
    if drawdown_breaker is not None and not drawdown_breaker.allow_entry():
        reasons.append("DAILY_DRAWDOWN_FUSE_TRIPPED")
        return _blocked_reconcile_decision(
            req,
            reason="DAILY_DRAWDOWN_FUSE_TRIPPED",
            reasons=reasons,
            reconcile_confidence=reconcile_confidence,
            shrunk_hit_rate=shrunk_hit,
            stop_cap=stop_cap,
            stop_price=default_stop,
            stop_dist_pct=default_dist_pct,
        )
    if not ext_ok:
        reasons.append("EXTENSION_BELOW_CLIMAX_THRESHOLD")
        return _blocked_reconcile_decision(
            req,
            reason="EXTENSION_BELOW_CLIMAX_THRESHOLD",
            reasons=reasons,
            reconcile_confidence=reconcile_confidence,
            shrunk_hit_rate=shrunk_hit,
            stop_cap=stop_cap,
            stop_price=default_stop,
            stop_dist_pct=default_dist_pct,
        )
    if not climax_ok:
        reasons.append("CLIMAX_VOLUME_SHOCK_NOT_MET")
        return _blocked_reconcile_decision(
            req,
            reason="CLIMAX_VOLUME_SHOCK_NOT_MET",
            reasons=reasons,
            reconcile_confidence=reconcile_confidence,
            shrunk_hit_rate=shrunk_hit,
            stop_cap=stop_cap,
            stop_price=default_stop,
            stop_dist_pct=default_dist_pct,
        )
    if not wick_ok:
        reasons.append("REJECTION_WICK_OR_FAILED_CONTINUATION_NOT_MET")
        return _blocked_reconcile_decision(
            req,
            reason="REJECTION_WICK_OR_FAILED_CONTINUATION_NOT_MET",
            reasons=reasons,
            reconcile_confidence=reconcile_confidence,
            shrunk_hit_rate=shrunk_hit,
            stop_cap=stop_cap,
            stop_price=default_stop,
            stop_dist_pct=default_dist_pct,
        )
    if not break_ok:
        reasons.append("RECONCILE_LEVEL_NOT_BROKEN")
        return _blocked_reconcile_decision(
            req,
            reason="RECONCILE_LEVEL_NOT_BROKEN",
            reasons=reasons,
            reconcile_confidence=reconcile_confidence,
            shrunk_hit_rate=shrunk_hit,
            stop_cap=stop_cap,
            stop_price=default_stop,
            stop_dist_pct=default_dist_pct,
        )
    if reconcile_confidence < DEFAULT_RECONCILE_CONFIDENCE_MIN:
        reasons.append("RECONCILE_CONFIDENCE_BELOW_THRESHOLD")
        return _blocked_reconcile_decision(
            req,
            reason="RECONCILE_CONFIDENCE_BELOW_THRESHOLD",
            reasons=reasons,
            reconcile_confidence=reconcile_confidence,
            shrunk_hit_rate=shrunk_hit,
            stop_cap=stop_cap,
            stop_price=default_stop,
            stop_dist_pct=default_dist_pct,
        )

    registry = VERIFIED_LEVERAGED_PROXY_MAP if proxy_registry is None else proxy_registry
    proxy_spec = registry.get(req.symbol)

    route_type: Literal["DIRECT_SHORT_ETB", "INVERSE_HEDGE_ETF", "DIRECT_LONG", "BLOCKED"]
    resolved_symbol = req.symbol
    execution_side: _risk.Side = target_side
    is_inverse_hedge = False
    hedge_leverage = _ONE

    if target_side == "SHORT":
        if req.etb_available and req.session != "OVERNIGHT":
            route_type = "DIRECT_SHORT_ETB"
        elif proxy_spec is not None and proxy_spec.proxy_verified and proxy_spec.short_proxy:
            route_type = "INVERSE_HEDGE_ETF"
            resolved_symbol = proxy_spec.short_proxy
            execution_side = "LONG"
            is_inverse_hedge = True
            hedge_leverage = proxy_spec.short_leverage
        elif req.session == "OVERNIGHT":
            reasons.append("OVERNIGHT_SHORT_REQUIRES_VERIFIED_INVERSE_HEDGE")
            return _blocked_reconcile_decision(
                req,
                reason="OVERNIGHT_SHORT_REQUIRES_VERIFIED_INVERSE_HEDGE",
                reasons=reasons,
                reconcile_confidence=reconcile_confidence,
                shrunk_hit_rate=shrunk_hit,
                stop_cap=stop_cap,
                stop_price=default_stop,
                stop_dist_pct=default_dist_pct,
            )
        else:
            reasons.append("SHORT_NOT_ETB_AND_NO_VERIFIED_INVERSE_HEDGE")
            return _blocked_reconcile_decision(
                req,
                reason="SHORT_NOT_ETB_AND_NO_VERIFIED_INVERSE_HEDGE",
                reasons=reasons,
                reconcile_confidence=reconcile_confidence,
                shrunk_hit_rate=shrunk_hit,
                stop_cap=stop_cap,
                stop_price=default_stop,
                stop_dist_pct=default_dist_pct,
            )
    else:
        route_type = "DIRECT_LONG"

    if rate_budget is not None and not rate_budget.try_consume(now_s, is_exit=False):
        reasons.append("PROTECTIVE_EXIT_RATE_RESERVE_ONLY")
        return _blocked_reconcile_decision(
            req,
            reason="PROTECTIVE_EXIT_RATE_RESERVE_ONLY",
            reasons=reasons,
            reconcile_confidence=reconcile_confidence,
            shrunk_hit_rate=shrunk_hit,
            stop_cap=stop_cap,
            stop_price=default_stop,
            stop_dist_pct=default_dist_pct,
        )

    scaled_desired_pct = min(
        stop_cap,
        max(Decimal("0.0040"), req.natr_pct * Decimal("0.50") * hedge_leverage),
    )
    exec_desired = (
        req.current_price * (_ONE - scaled_desired_pct)
        if execution_side == "LONG"
        else req.current_price * (_ONE + scaled_desired_pct)
    )
    stop_price = _risk.compute_capped_stop_price(
        entry_price=req.current_price,
        side=execution_side,
        desired_stop=exec_desired,
        max_loss_pct=stop_cap,
    )
    stop_dist_pct = (abs(req.current_price - stop_price) / req.current_price).quantize(
        _Q6, rounding=ROUND_HALF_UP
    )
    sized_shares = _risk.size_position_by_risk(
        equity=req.equity_usd,
        entry_price=req.current_price,
        stop_price=stop_price,
        risk_per_trade_pct=req.risk_per_trade_pct,
        max_notional_pct=req.max_notional_pct,
    )
    if sized_shares < 1:
        reasons.append("SIZED_SHARES_ZERO")
        return _blocked_reconcile_decision(
            req,
            reason="SIZED_SHARES_ZERO",
            reasons=reasons,
            reconcile_confidence=reconcile_confidence,
            shrunk_hit_rate=shrunk_hit,
            stop_cap=stop_cap,
            stop_price=stop_price,
            stop_dist_pct=stop_dist_pct,
        )

    reasons.append("CLIMAX_RECONCILE_BREAK_CONFIRMED")
    if high_conv_climax:
        reasons.append("HIGH_CONVICTION_CLIMAX_BVR_GE_5")
    reasons.append(f"ROUTE_{route_type}")

    return ExtremeVolumeReconcileDecision(
        symbol=req.symbol,
        position_side=req.position_side,
        target_side=target_side,
        execution_side=execution_side,
        resolved_symbol=resolved_symbol,
        route_type=route_type,
        is_inverse_hedge=is_inverse_hedge,
        session=req.session,
        should_reverse=True,
        flatten_first=True,
        high_conviction_climax=high_conv_climax,
        reconcile_confidence=reconcile_confidence,
        shrunk_reconcile_hit_rate=shrunk_hit,
        rule_612_stop_price=stop_price,
        rule_612_stop_distance_pct=stop_dist_pct,
        session_stop_cap_pct=stop_cap,
        sized_shares=sized_shares,
        reverse_trailing_policy="4_TIER_LOSSLESS_PROGRESSIVE",
        unprotected_shares_count=0,
        paper_only=True,
        live_execution_enabled=False,
        blocked_reason=None,
        reasons=tuple(reasons),
    )


__all__ = [
    "ACTIVE_OFFERING_DILUTION_FORMS",
    "CONVICTION_POTENTIAL_CATEGORIES",
    "DEFAULT_ANNUAL_MARGIN_RATE",
    "DEFAULT_ANNUAL_SHORT_BORROW_RATE",
    "DEFAULT_CLIMAX_EXTENSION_NATR_MIN",
    "DEFAULT_CLIMAX_EXTENSION_R_MIN",
    "DEFAULT_CLIMAX_HIGH_CONVICTION_VOL_RATIO",
    "DEFAULT_CLIMAX_VOL_RATIO_MIN",
    "DEFAULT_CLIMAX_WICK_REJECTION_MIN",
    "DEFAULT_EOD_REGT_TRIM_MINUTE_ET",
    "DEFAULT_MAX_LEVERAGE_CONFIDENCE_MIN",
    "DEFAULT_MAX_LEVERAGE_QUALITY_MIN",
    "DEFAULT_MAX_MARGIN_LEVERAGE",
    "DEFAULT_MIN_EVENTS_FOR_MAX_LEVERAGE",
    "DEFAULT_MIN_SESSIONS_FOR_MAX_LEVERAGE",
    "DEFAULT_PYRAMID_FEE_BUFFER_PCT",
    "DEFAULT_PYRAMID_MAX_SPREAD_BPS",
    "DEFAULT_PYRAMID_SLIP_BUFFER_PCT",
    "DEFAULT_RECONCILE_CONFIDENCE_MIN",
    "DEFAULT_REGT_OVERNIGHT_MULT",
    "DEFAULT_RTH_INTRADAY_MAX_MULT",
    "DEFAULT_SCARCITY_PRIOR_STRENGTH",
    "DEFAULT_STANDARD_LONG_MMR",
    "DEFAULT_STANDARD_SHORT_MMR",
    "DILUTION_SEC_FORMS",
    "EOD_REGT_TRIM_LEAD_MINUTES",
    "FINRA_LONG_MMR_PER_LEVERAGE",
    "FINRA_SHORT_MMR_PER_LEVERAGE",
    "MIN_PROXY_CONVICTION_SCORE",
    "PREWALL_CUTOFF_DATE",
    "PREWALL_CUTOFF_ISO",
    "PREWALL_CUTOFF_UTC_NS",
    "RISK_KERNEL_SHA256",
    "SCHEMA_VERSION",
    "VERIFIED_LEVERAGED_PROXY_MAP",
    "AccountRegTPositionInput",
    "AssetMarginPolicy",
    "AutoLeverageDecision",
    "AutoLeverageResolution",
    "BrokerMarginSnapshot",
    "CarryAndDecayCostModel",
    "ConvictionRankEntry",
    "ConvictionSignalInput",
    "ConvictionUniverseRank",
    "ConvictionUniverseRankV1",
    "EarlySecondBreakingPointSignal",
    "ExtremeVolumeReconcileDecision",
    "ExtremeVolumeReconcileInput",
    "FundamentalQualityProfile",
    "HouseMoneyPyramidInput",
    "HouseMoneyPyramidPlan",
    "LeveragedProxySpec",
    "LiquidityQualityProfile",
    "MarginAffordabilityDecision",
    "MaxAutoLeverageDecision",
    "RegTCloseTrimPlan",
    "SymbolOpportunityConfidence",
    "SymbolPlaybackQualityInput",
    "apply_leverage_costs_to_trade_returns",
    "blend_conviction_and_scanner_score",
    "build_pit_fundamental_and_liquidity_profiles_from_frames",
    "compute_carry_and_decay_costs",
    "compute_fundamental_quality_profile",
    "compute_liquidity_quality_profile",
    "early_second_signal_to_playback_input",
    "eod_regt_trim_minute_et",
    "evaluate_broker_margin_affordability",
    "evaluate_extreme_volume_reconcile_reverse",
    "evaluate_house_money_pyramid_tranche",
    "evaluate_symbol_opportunity_confidence",
    "extract_asset_margin_policy",
    "extract_broker_margin_snapshot",
    "load_conviction_universe_file",
    "plan_account_eod_regt_trims",
    "plan_eod_regt_trim",
    "rank_conviction_universe",
    "resolve_pit_as_of_ns",
    "resolve_quality_confidence_auto_leverage",
    "resolve_two_stage_auto_leverage",
    "to_tv_watchlist_conviction_overlay",
    "validate_pit_timestamps",
]
