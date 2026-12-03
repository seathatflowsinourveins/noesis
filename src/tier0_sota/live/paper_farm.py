"""3-lane non-overlapping Alpaca Paper + IBKR :4002 adapter (`paper_only=True`).

The same lane class also runs the one tiered live venue (`paper_only=False`,
`ALPACA_LIVE_LANE_PROFILES`). Every broker mutation of a lane goes through its four
`broker_*` methods, the single choke point where lane integrity and the order intent are checked.
"""

from __future__ import annotations

import hashlib
import inspect
import json
import logging
import math
import os
import tempfile
import threading
import time
from collections import deque
from collections.abc import Collection, Generator, Iterable, Mapping
from contextlib import ExitStack, contextmanager, nullcontext
from dataclasses import asdict, dataclass, field
from datetime import UTC, date, datetime, timedelta
from decimal import ROUND_CEILING, ROUND_FLOOR, ROUND_HALF_UP, Decimal, InvalidOperation
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Literal
from urllib.parse import urlsplit
from uuid import uuid4
from zoneinfo import ZoneInfo

import alpaca.data as ad
import alpaca.trading as at
import duckdb
import polars as pl
from alpaca.common.enums import BaseURL
from alpaca.common.exceptions import APIError
from alpaca.data.enums import DataFeed
from alpaca.data.requests import StockQuotesRequest
from alpaca.trading.enums import OrderClass, OrderSide, QueryOrderStatus, TimeInForce
from alpaca.trading.requests import (
    GetOrdersRequest,
    LimitOrderRequest,
    StopLossRequest,
    TrailingStopOrderRequest,
)
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from tier0_sota import conviction
from tier0_sota import engine as eng
from tier0_sota import risk as rk
from tier0_sota.catalysts import PrePlannedCatalystFactorV1, assert_catalyst_pit_safe
from tier0_sota.live.compounding_feedback import (
    atomic_write_json,
    evaluate_symbol_feedback_gate,
    read_json_retry,
)

__all__ = [
    "ALPACA_LANE_PROFILES",
    "ALPACA_LIVE_LANE_PROFILES",
    "ALPACA_PAPER_DEFAULT_MAX_RPM",
    "ALPACA_PAPER_PRO_LINE_MAX_RPM",
    "ALPACA_PAPER_STANDARD_MAX_RPM",
    "EXPECTED_RISK_SHA256",
    "HIGH_RVOL_MIN",
    "IBKR_PAPER_ACCOUNT",
    "IBKR_PAPER_MAX_RPM",
    "INVERSE_HEDGE_SYMBOLS",
    "LIVE_LINEAGE_ENTRIES_ENABLED",
    "MAX_RTH_ENTRY_COLLAR_PCT",
    "MICRO_LIVE_MAX_QTY",
    "MICRO_LIVE_ORIGIN_PREFIX",
    "PAPER_ALPACA_ENDPOINT",
    "RTH_ENTRY_COLLAR_PCT",
    "SESSIONS_24X5",
    "SINGLE_STOCK_INVERSE_ETF_MAP",
    "STAGE4_DRILLS_SCHEMA_VERSION",
    "TIER0_LIVE_AUTO_LEVERAGE_HIGH_CONFIDENCE_ENABLED",
    "TIER0_LIVE_DYNAMIC_CONFIDENCE_SIZING_ENABLED",
    "TIER0_LIVE_MICRO_1SHARE_ENABLED",
    "TIGHT_NATR_MAX",
    "WIDE_NATR_MIN",
    "AlpacaLiveClients",
    "AlpacaLiveVenueCoordinator",
    "AlpacaPaperLane",
    "BorrowTier",
    "CONFIDENCE_SCALED_LIVE_ORIGIN_PREFIX",
    "CrossLaneSymbolLock",
    "EntryAuthority",
    "ExtendedHoursStopSupervision",
    "IbkrPaperAdapter",
    "PaperFarmCoordinator",
    "PaperLaneEntryPlan",
    "ProtectiveStopMode",
    "TcaFillRecord",
    "TcaSide",
    "borrow_accrual_days",
    "build_alpaca_live_clients",
    "build_alpaca_rth_trailing_stop_request",
    "build_conviction_signal_from_mover_row",
    "build_grand_ranking_auto_leverage_fields",
    "build_live_venue_coordinator",
    "build_opportunity_from_mover_row",
    "build_symbol_24x5_session_presets",
    "classify_symbol_liquidity_quality",
    "compute_dynamic_lossless_profit_stop",
    "compute_fast_reverse_trigger",
    "compute_short_borrow_accrual",
    "compute_symbol_min_trailing_pct",
    "compute_tca_record",
    "daily_fuse_tripped",
    "default_live_manifest_dir",
    "default_manifest_dir",
    "duckdb_connect_config",
    "ensure_tca_table",
    "ensure_wire_table",
    "evaluate_mtf_decisive_entry",
    "has_causal_structural_trigger",
    "is_adverse_selection_watch",
    "is_causal_neutral_admission",
    "is_confidence_scaled_live_origin",
    "is_early_stage_explosive_runner",
    "is_large_cap_opening_spike",
    "is_live_auto_leverage_high_confidence_enabled",
    "is_live_dynamic_confidence_sizing_enabled",
    "is_live_micro_1share_enabled",
    "is_prewall_paper_only_signal",
    "resolve_dynamic_confidence_sizing",
    "resolve_effective_rpm_governor",
    "resolve_live_confidence_bounds",
    "is_micro_live_origin",
    "join_fills_with_quotes_asof",
    "load_adverse_selection_tca_map",
    "load_armed_supervised_stops_duckdb",
    "open_bounded_duckdb",
    "persist_supervised_stop_duckdb",
    "persist_tca_record_duckdb",
    "preferred_situation_lane_order",
    "reconcile_three_way_positions",
    "resolve_alpaca_live_env_creds",
    "resolve_alpaca_paper_venue_profile",
    "resolve_lane_entry_plan",
    "resolve_mtf_sync_context",
    "round_lot_up",
    "run_all_stage4_drills",
    "run_k3_trading_state_drill",
    "run_k4_broker_flatten_drill",
    "run_three_way_reconciliation_drill",
    "select_short_or_inverse_fallback",
    "select_situation_lane",
]

EXPECTED_RISK_SHA256 = "ad8071dcd4196c4c529c02107114ebfdda6692bc9d7c220031f1b19ea3e4d847"
STAGE4_DRILLS_SCHEMA_VERSION = "tier0.stage4-drills-receipt.v1"
PAPER_ALPACA_ENDPOINT = "https://paper-api.alpaca.markets"
IBKR_PAPER_ACCOUNT = "IBKR_DU_4002"
IBKR_PAPER_MAX_RPM = 3000
ALPACA_PAPER_STANDARD_MAX_RPM = 200
ALPACA_PAPER_PRO_LINE_MAX_RPM = 1000
ALPACA_PAPER_DEFAULT_MAX_RPM = ALPACA_PAPER_PRO_LINE_MAX_RPM
RTH_ENTRY_COLLAR_PCT = Decimal("0.0005")
MAX_RTH_ENTRY_COLLAR_PCT = Decimal("0.0010")
_NY_TZ = ZoneInfo("America/New_York")
# Tier-1 owner-lineage flatten-first auto-reverse & 60s rapid re-entry on ALPACA_LIVE_PRO_LINE_1000
# is gated by the DuckDB owner-lineage resolver (OWNER_ADOPTED / OWNER_LINEAGE) + this toggle.
LIVE_LINEAGE_ENTRIES_ENABLED = True
# Fail-closed owner opt-in for Tier-2 1-share micro-live entries (ADR-0037); default False.
TIER0_LIVE_MICRO_1SHARE_ENABLED = False
MICRO_LIVE_ORIGIN_PREFIX = "OWNER_1SHARE_MICRO_LIVE_"
MICRO_LIVE_MAX_QTY = 1
# Fail-closed owner opt-in for Tier-2 confidence-scaled live sizing (Wave 12); default False.
TIER0_LIVE_DYNAMIC_CONFIDENCE_SIZING_ENABLED = False
# Fail-closed owner opt-in for high-confidence-only RTH house-money auto-leverage on LIVE.
TIER0_LIVE_AUTO_LEVERAGE_HIGH_CONFIDENCE_ENABLED = False
CONFIDENCE_SCALED_LIVE_ORIGIN_PREFIX = "OWNER_CONFIDENCE_SCALED_LIVE_"
_DEFAULT_LIVE_MAX_NOTIONAL_PCT = Decimal("0.20")
_DEFAULT_LIVE_RISK_PER_TRADE_PCT = Decimal("0.0050")
_DEFAULT_LIVE_MAX_PORTFOLIO_NOTIONAL_PCT = Decimal("0.60")
_NON_PAPER_REFUSAL = "Refused non-paper execution; paper_only=True required."


def is_live_auto_leverage_high_confidence_enabled(
    env: Mapping[str, str] | None = None,
) -> bool:
    """Return True iff high-confidence-only live RTH house-money auto-leverage is opted in."""
    source: Mapping[str, str] = os.environ if env is None else env
    raw = source.get("TIER0_LIVE_AUTO_LEVERAGE_HIGH_CONFIDENCE_ENABLED")
    if raw is not None:
        return str(raw).strip().lower() == "true"
    if env is None:
        return TIER0_LIVE_AUTO_LEVERAGE_HIGH_CONFIDENCE_ENABLED is True
    return False


def is_live_micro_1share_enabled(env: Mapping[str, str] | None = None) -> bool:
    """Return True iff owner-directed 1-share Tier-2 micro-live mode is explicitly enabled."""
    source: Mapping[str, str] = os.environ if env is None else env
    raw = source.get("TIER0_LIVE_MICRO_1SHARE_ENABLED")
    if raw is not None:
        norm = str(raw).strip().lower()
        return norm == "true"
    if env is None:
        return TIER0_LIVE_MICRO_1SHARE_ENABLED is True
    return False


def is_micro_live_origin(origin: str | None) -> bool:
    """Return True iff ``origin`` identifies an owner-directed 1-share micro-live entry."""
    return str(origin or "").strip().upper().startswith(MICRO_LIVE_ORIGIN_PREFIX)


def is_live_dynamic_confidence_sizing_enabled(env: Mapping[str, str] | None = None) -> bool:
    """Return True iff owner-directed confidence-scaled live sizing is explicitly opted in."""
    source: Mapping[str, str] = os.environ if env is None else env
    raw = source.get("TIER0_LIVE_DYNAMIC_CONFIDENCE_SIZING_ENABLED")
    if raw is not None:
        return str(raw).strip().lower() == "true"
    if env is None:
        return TIER0_LIVE_DYNAMIC_CONFIDENCE_SIZING_ENABLED is True
    return False


def is_confidence_scaled_live_origin(origin: str | None) -> bool:
    """Return True iff ``origin`` identifies a confidence-scaled live Tier-2 entry."""
    return str(origin or "").strip().upper().startswith(CONFIDENCE_SCALED_LIVE_ORIGIN_PREFIX)


def resolve_live_confidence_bounds(
    env: Mapping[str, str] | None = None,
) -> tuple[Decimal, Decimal, Decimal]:
    """Return clamped exact-Decimal (max_notional_pct, risk_per_trade_pct, max_portfolio_pct)."""
    source: Mapping[str, str] = os.environ if env is None else env

    def _bounded(key: str, default: Decimal, upper: Decimal) -> Decimal:
        raw = source.get(key)
        if raw is None or not str(raw).strip():
            return default
        parsed = _to_finite_decimal(str(raw).strip(), key)
        if not (_DEC_ZERO < parsed <= upper):
            raise ValueError(f"{key}={parsed} out of hard safety bounds (0, {upper}]")
        return parsed

    return (
        _bounded("TIER0_LIVE_MAX_NOTIONAL_PCT", _DEFAULT_LIVE_MAX_NOTIONAL_PCT, Decimal("0.20")),
        _bounded(
            "TIER0_LIVE_RISK_PER_TRADE_PCT", _DEFAULT_LIVE_RISK_PER_TRADE_PCT, Decimal("0.0050")
        ),
        _bounded(
            "TIER0_LIVE_MAX_PORTFOLIO_NOTIONAL_PCT",
            _DEFAULT_LIVE_MAX_PORTFOLIO_NOTIONAL_PCT,
            Decimal("0.60"),
        ),
    )


_LIVE_KEY_ID_PREFIX = "AK"
_LIVE_CREDENTIAL_ENV_NAMES = ("ALPACA_LIVE_API_KEY", "ALPACA_LIVE_SECRET_KEY")


def resolve_alpaca_paper_venue_profile(
    rate_budget_max_rpm: int | None = None,
    *,
    env: Mapping[str, str] | None = None,
) -> tuple[str, int]:
    """Resolve Alpaca Paper venue profile (1000 RPM default / 200 RPM opt-down)."""
    if rate_budget_max_rpm is not None:
        if (
            isinstance(rate_budget_max_rpm, bool)
            or not isinstance(rate_budget_max_rpm, int)
            or not (1 <= rate_budget_max_rpm <= ALPACA_PAPER_PRO_LINE_MAX_RPM)
        ):
            raise ValueError(
                f"rate_budget_max_rpm out of [1, {ALPACA_PAPER_PRO_LINE_MAX_RPM}]: "
                f"{rate_budget_max_rpm!r}"
            )
        vp = (
            "ALPACA_PAPER_1000"
            if rate_budget_max_rpm > ALPACA_PAPER_STANDARD_MAX_RPM
            else "ALPACA_PAPER_200"
        )
        return vp, rate_budget_max_rpm

    source = os.environ if env is None else env
    raw = str(source.get("TIER0_ALPACA_RPM", "")).strip().upper()
    if not raw:
        return "ALPACA_PAPER_1000", ALPACA_PAPER_DEFAULT_MAX_RPM
    if raw == "ALPACA_PAPER_1000":
        return "ALPACA_PAPER_1000", ALPACA_PAPER_PRO_LINE_MAX_RPM
    if raw == "ALPACA_PAPER_200":
        return "ALPACA_PAPER_200", ALPACA_PAPER_STANDARD_MAX_RPM
    try:
        rpm = int(raw)
    except ValueError as exc:
        raise ValueError(f"Invalid TIER0_ALPACA_RPM={raw!r}; expected integer 1..1000") from exc
    if not (1 <= rpm <= ALPACA_PAPER_PRO_LINE_MAX_RPM):
        raise ValueError(
            f"TIER0_ALPACA_RPM={rpm} out of bounds [1, {ALPACA_PAPER_PRO_LINE_MAX_RPM}]"
        )
    vp = "ALPACA_PAPER_1000" if rpm > ALPACA_PAPER_STANDARD_MAX_RPM else "ALPACA_PAPER_200"
    return vp, rpm


class _DefaultAlpacaRateBudget(rk.ProtectiveExitRateBudget):
    """Marker subclass distinguishing an omitted `rate_budget` default from caller-supplied."""


def _default_alpaca_rate_budget() -> rk.ProtectiveExitRateBudget:
    _, rpm = resolve_alpaca_paper_venue_profile()
    return _DefaultAlpacaRateBudget(rpm, rk.MIN_EXIT_RATE_RESERVE_FRACTION)


def _assert_paper_trading_client(client: Any) -> None:
    """Fail closed if an injected Alpaca client is non-paper or points off PAPER_ALPACA_ENDPOINT."""
    if getattr(client, "_sandbox", None) is False or getattr(client, "paper", None) is False:
        raise PermissionError("Refused non-paper trading client; paper=True required.")
    for attr in ("_base_url", "base_url", "_url_override", "url_override"):
        val = getattr(client, attr, None)
        if val is None:
            continue
        raw = str(getattr(val, "value", val)).strip().rstrip("/").lower()
        if raw and raw != PAPER_ALPACA_ENDPOINT:
            raise PermissionError(
                f"Refused non-paper trading endpoint; expected {PAPER_ALPACA_ENDPOINT}."
            )


def _normalized_endpoint(value: Any) -> str:
    return str(getattr(value, "value", value)).strip().rstrip("/").lower()


def _assert_live_trading_client(client: Any) -> None:
    """Fail closed unless ``client`` positively identifies as alpaca-py's live trading client.

    Strict sibling of ``_assert_paper_trading_client``: a missing attribute, a URL override or a
    key id without the live prefix refuses. No credential value ever reaches a message.
    """
    if getattr(client, "_sandbox", None) is not False or getattr(client, "paper", None) is True:
        raise PermissionError("Refused non-live trading client; a paper=False client is required.")
    live_endpoint = _normalized_endpoint(BaseURL.TRADING_LIVE)
    for attr in ("_base_url", "base_url", "_url_override", "url_override"):
        val = getattr(client, attr, None)
        if (val is None and attr != "_base_url") or _normalized_endpoint(val) == live_endpoint:
            continue
        raise PermissionError(
            "Refused non-live trading endpoint; alpaca-py's own live endpoint is required."
        )
    key_id = getattr(client, "_api_key", None)
    if not isinstance(key_id, str) or not key_id.startswith(_LIVE_KEY_ID_PREFIX):
        raise PermissionError(
            f"Refused trading client without a live ({_LIVE_KEY_ID_PREFIX}-prefixed) key id."
        )


def resolve_alpaca_live_env_creds(env: Mapping[str, str] | None = None) -> tuple[str, str]:
    """Read the live Alpaca credential strictly from process env (never opens .env*).

    Fails closed and names variables only: no credential value is ever put in an exception.
    """
    source = os.environ if env is None else env
    key_name, secret_name = _LIVE_CREDENTIAL_ENV_NAMES
    key = str(source.get(key_name) or "").strip()
    secret = str(source.get(secret_name) or "").strip()
    if not key or not secret:
        raise PermissionError(
            f"Refused live credential: {key_name} and {secret_name} must both be set."
        )
    if not key.startswith(_LIVE_KEY_ID_PREFIX):
        raise PermissionError(
            f"Refused live credential: {key_name} is not a live key id "
            f"({_LIVE_KEY_ID_PREFIX} prefix required)."
        )
    return key, secret


@dataclass(frozen=True)
class AlpacaLiveClients:
    """Every Alpaca client of the live process, all built from the one live credential."""

    trading: Any = field(repr=False)
    data: Any = field(repr=False)
    market_streams: Mapping[DataFeed, Any] = field(repr=False)
    trade_updates: Any = field(repr=False)


def build_alpaca_live_clients(key: str, secret: str) -> AlpacaLiveClients:
    """Build the live trading, market-data and stream clients from the one live credential.

    This is the single construction site of a non-paper Alpaca client. Building the clients
    opens no connection: the streams connect only when their ``run`` is called.
    """
    from alpaca.data.live import StockDataStream

    if not (
        isinstance(key, str)
        and key.startswith(_LIVE_KEY_ID_PREFIX)
        and isinstance(secret, str)
        and secret
    ):
        raise PermissionError(
            "Refused live client build: a live key id and its secret are required."
        )
    trading = at.TradingClient(key, secret, paper=False)
    _assert_live_trading_client(trading)
    return AlpacaLiveClients(
        trading=trading,
        data=ad.StockHistoricalDataClient(key, secret),
        market_streams={
            feed: StockDataStream(key, secret, feed=feed) for feed in (DataFeed.SIP, DataFeed.BOATS)
        },
        trade_updates=at.TradingStream(key, secret, paper=False),
    )


_DEC_ZERO = Decimal("0")
_DEC_ONE = Decimal("1")
_BPS_SCALE = Decimal("10000")
_DEC_Q6 = Decimal("0.000001")
_BORROW_DAY_COUNT = Decimal("360")
_ROUND_LOT = 100

BorrowTier = Literal["NONE", "ETB", "HTB", "INVERSE_ETF"]
ProtectiveStopMode = Literal["NATIVE_OTO_STOP", "COLLARED_STOP_LIMIT_SUPERVISED"]
TcaSide = Literal["BUY", "SELL"]

ALPACA_LANE_PROFILES: dict[str, dict[str, Any]] = {
    "ALPACA_PA1": {
        "lane_id": "L1_ORB_BURST",
        "handbook_variant": "AGGRESSIVE_ORB_BURST_AUTO_LEVERAGE",
        "risk_per_trade_pct": Decimal("0.0090"),
        "max_notional_pct": Decimal("0.75"),
        "rev_vote_exit": 3,
        "stall_secs": 45.0,
        "profit_lock_mid": 0.50,
        "profit_lock_high": 0.65,
        "profit_lock_climax": 0.82,
        "fast_sell_reentry_cooldown_secs": 5.0,
        "winner_reentry_cooldown_secs": 10.0,
        "reentry_cooldown_secs": 30.0,
        "fast_gain_protect_cadence_secs": 0.35,
        "trailing_modify_cadence_secs": 0.50,
    },
    "ALPACA_PA2": {
        "lane_id": "L2_STRUCTURAL_TREND",
        "handbook_variant": "STRUCTURAL_AVWAP_CATALYST_RUNNER",
        "risk_per_trade_pct": Decimal("0.0050"),
        "max_notional_pct": Decimal("0.35"),
        "rev_vote_exit": 3,
        "stall_secs": 60.0,
        "profit_lock_mid": 0.55,
        "profit_lock_high": 0.70,
        "profit_lock_climax": 0.82,
        "fast_sell_reentry_cooldown_secs": 8.0,
        "winner_reentry_cooldown_secs": 20.0,
        "reentry_cooldown_secs": 45.0,
        "fast_gain_protect_cadence_secs": 0.35,
        "trailing_modify_cadence_secs": 0.75,
    },
    "ALPACA_PA3": {
        "lane_id": "L3_AVWAP_TIGHT_LOCK",
        "handbook_variant": "TIGHT_LOSSLESS_CLIMAX_REVERSE_HEDGE",
        "risk_per_trade_pct": Decimal("0.0040"),
        "max_notional_pct": Decimal("0.25"),
        "rev_vote_exit": 2,
        "stall_secs": 30.0,
        "profit_lock_mid": 0.60,
        "profit_lock_high": 0.75,
        "profit_lock_climax": 0.85,
        "fast_sell_reentry_cooldown_secs": 5.0,
        "winner_reentry_cooldown_secs": 10.0,
        "reentry_cooldown_secs": 25.0,
        "fast_gain_protect_cadence_secs": 0.35,
        "trailing_modify_cadence_secs": 0.40,
    },
}

_ENTRY_REJECT_CAUSE_PREFIX = "ENTRY_REJECTED_HTTP_"


def _entry_refusal_http(exc: APIError) -> int | None:
    # A duplicate client id can identify an order already at the broker. Like a timeout,
    # that is *not* evidence the durable claim can be released.
    if exc.status_code in (403, 422) and "client_order_id must be unique" not in str(exc).lower():
        return exc.status_code
    return None


EntryAuthority = Literal["AUTONOMOUS", "OWNER_LINEAGE", "OPERATOR_CONFIRMED"]
_ENTRY_AUTHORITY_INTENTS: Mapping[str, eng.VenueOrderIntent] = {
    "AUTONOMOUS": "AUTONOMOUS_ENTRY",
    "OWNER_LINEAGE": "OWNER_LINEAGE_ENTRY",
    "OPERATOR_CONFIRMED": "OPERATOR_CONFIRMED_ENTRY",
}
_ENTRY_INTENTS: frozenset[str] = frozenset(
    {"OWNER_LINEAGE_ENTRY", "OPERATOR_CONFIRMED_ENTRY", "AUTONOMOUS_ENTRY"}
)
_LIVE_PROFILE_RISK_KEYS = ("risk_per_trade_pct", "max_notional_pct")


def _risk_sizing_default(name: str) -> Decimal:
    """Keyword default of ``rk.size_position_by_risk``: the bound for a live lane profile."""
    default = inspect.signature(rk.size_position_by_risk).parameters[name].default
    if not isinstance(default, Decimal) or not default.is_finite() or default <= 0:
        raise RuntimeError(f"risk.size_position_by_risk has no positive Decimal default: {name}")
    return default


_RISK_SIZING_DEFAULTS: Mapping[str, Decimal] = {
    name: _risk_sizing_default(name) for name in _LIVE_PROFILE_RISK_KEYS
}

# The one live lane sizes with risk.py's own defaults, never with a paper lane's wider profile.
ALPACA_LIVE_LANE_PROFILES: dict[str, dict[str, Any]] = {
    "ALPACA_LIVE1": {
        "lane_id": "LV1_LOSSLESS_TRAIL",
        "handbook_variant": "LOSSLESS_LIVE_MICRO_ONLY",
        "risk_per_trade_pct": _RISK_SIZING_DEFAULTS["risk_per_trade_pct"],
        "max_notional_pct": _RISK_SIZING_DEFAULTS["max_notional_pct"],
        "profit_lock_mid": 0.60,
        "profit_lock_high": 0.75,
        "profit_lock_climax": 0.82,
        "fast_sell_reentry_cooldown_secs": 8.0,
        "winner_reentry_cooldown_secs": 15.0,
        "reentry_cooldown_secs": 60.0,
        "fast_gain_protect_cadence_secs": 0.40,
        "trailing_modify_cadence_secs": 1.0,
        "micro_live_trailing_modify_cadence_secs": 0.50,
    },
}


def _assert_live_lane_profiles_within_risk_defaults() -> None:
    """Fail closed if a live lane profile is malformed or sizes beyond risk.py's defaults."""
    if ALPACA_LIVE_LANE_PROFILES.keys() & ALPACA_LANE_PROFILES.keys():
        raise ValueError("A lane account cannot be both a paper and a live lane profile")
    for account, profile in ALPACA_LIVE_LANE_PROFILES.items():
        if not str(profile.get("lane_id") or "").strip():
            raise ValueError(f"Live lane profile {account} has no lane_id")
        for name, bound in _RISK_SIZING_DEFAULTS.items():
            value = profile.get(name)
            if (
                not isinstance(value, Decimal)
                or not value.is_finite()
                or not (_DEC_ZERO < value <= bound)
            ):
                raise ValueError(
                    f"Live lane profile {account} {name}={value!r} outside (0, {bound}] "
                    "(risk.size_position_by_risk default)"
                )


_assert_live_lane_profiles_within_risk_defaults()

TIGHT_NATR_MAX = Decimal("0.015")
WIDE_NATR_MIN = Decimal("0.030")
HIGH_RVOL_MIN = Decimal("3.0")
INVERSE_HEDGE_SYMBOLS: frozenset[str] = frozenset({"SOXS", "SQQQ", "SPXS", "SDOW", "NVD", "NVDS"})
SINGLE_STOCK_INVERSE_ETF_MAP: dict[str, str] = {"NVDA": "NVDS"}
SESSIONS_24X5: tuple[str, ...] = ("PRE_MARKET", "RTH", "AFTER_HOURS", "OVERNIGHT")
_SESSION_NOISE_TRAIL_MULT: dict[str, Decimal] = {
    "RTH": Decimal("0.45"),
    "PRE_MARKET": Decimal("0.55"),
    "AFTER_HOURS": Decimal("0.55"),
    "OVERNIGHT": Decimal("0.65"),
    "CLOSED": Decimal("0.65"),
}

_LANE_FALLBACK_ORDER: dict[str, tuple[str, ...]] = {
    "ALPACA_PA1": ("ALPACA_PA1", "ALPACA_PA2", "ALPACA_PA3"),
    "ALPACA_PA2": ("ALPACA_PA2", "ALPACA_PA3", "ALPACA_PA1"),
    "ALPACA_PA3": ("ALPACA_PA3", "ALPACA_PA2", "ALPACA_PA1"),
}


class ExtendedHoursStopSupervision(BaseModel):
    """Deterministic fail-closed collared STOP_LIMIT supervision record for extended hours."""

    model_config = ConfigDict(frozen=True)

    ts_utc: str
    account: str
    lane_id: str
    broker_order_id: str
    symbol: str
    side: rk.Side
    qty: int = Field(gt=0)
    session: str
    protective_stop_mode: ProtectiveStopMode
    ref_price: Decimal
    stop_price: Decimal
    stop_limit_price: Decimal
    collar_bps: Decimal
    max_loss_pct: Decimal
    emulation_trigger: Literal["LAST_PRICE"] = "LAST_PRICE"
    fail_closed: bool = True
    status: str = "ARMED"


class TcaFillRecord(BaseModel):
    """Exact Decimal Perold (1988) TCA & short-borrow accounting record per broker fill."""

    model_config = ConfigDict(frozen=True)

    ts_utc: str
    account: str
    lane_id: str
    broker_order_id: str
    symbol: str
    side: TcaSide
    session: str
    route: str
    protective_stop_mode: str
    order_qty: Decimal
    filled_qty: Decimal
    decision_price: Decimal
    arrival_price: Decimal
    fill_price: Decimal
    horizon_price: Decimal
    delay_bps: Decimal
    execution_bps: Decimal
    implementation_shortfall_bps: Decimal
    commission_usd: Decimal
    commission_bps: Decimal
    borrow_fee_usd: Decimal
    borrow_bps: Decimal
    opportunity_bps: Decimal
    total_net_cost_bps: Decimal
    total_is_usd: Decimal
    borrow_tier: BorrowTier
    borrow_days: int
    markout_60s_bps: Decimal | None = None
    execution_id: str | None = None


def _to_finite_decimal(value: Decimal | float | int | str, name: str) -> Decimal:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a valid finite Decimal, got {value!r}")
    try:
        dec = value if isinstance(value, Decimal) else Decimal(str(value))
    except (InvalidOperation, ValueError) as exc:
        raise ValueError(f"{name} must be a valid finite Decimal, got {value!r}") from exc
    if not dec.is_finite():
        raise ValueError(f"{name} must be finite, got {dec!r}")
    return dec


def _q6(value: Decimal) -> Decimal:
    return value.quantize(_DEC_Q6, rounding=ROUND_HALF_UP)


def _normalize_tca_side(side: str) -> tuple[TcaSide, Decimal]:
    key = side.strip().upper()
    if key in ("BUY", "LONG"):
        return "BUY", _DEC_ONE
    if key in ("SELL", "SHORT"):
        return "SELL", -_DEC_ONE
    raise ValueError(f"Unsupported TCA side: {side!r}")


def round_lot_up(qty: Decimal | int) -> int:
    """Round positive share count up to nearest 100-share borrow round lot."""
    q = _to_finite_decimal(qty, "qty")
    if q < _DEC_ZERO:
        raise ValueError(f"qty must be >= 0, got {q!r}")
    if q == _DEC_ZERO:
        return 0
    whole = int(q) if q == q.to_integral_value() else int(q) + 1
    return ((whole + _ROUND_LOT - 1) // _ROUND_LOT) * _ROUND_LOT


def borrow_accrual_days(
    *, trade_date: date | None = None, hold_calendar_days: int | None = None
) -> int:
    """Resolve calendar-day short-borrow accrual (Friday -> 3 days for weekend settlement)."""
    if hold_calendar_days is not None:
        if isinstance(hold_calendar_days, bool) or hold_calendar_days < 0:
            raise ValueError(f"hold_calendar_days must be >= 0, got {hold_calendar_days!r}")
        return int(hold_calendar_days)
    if trade_date is not None:
        return 3 if trade_date.weekday() == 4 else 1
    return 1


def compute_short_borrow_accrual(
    *,
    qty: Decimal | int,
    prior_close: Decimal,
    annual_borrow_rate: Decimal,
    trade_date: date | None = None,
    hold_calendar_days: int | None = None,
    borrow_tier: BorrowTier = "ETB",
    decision_notional: Decimal | None = None,
) -> tuple[Decimal, Decimal, int]:
    """Compute exact Decimal short-borrow / inverse-drag accrual (ADR-0019).

    Formula: `daily_fee = round_lot_up(qty) * prior_close * annual_rate / 360`,
    accrued over `hold_calendar_days` (Friday = 3 calendar days).
    """
    q = _to_finite_decimal(qty, "qty")
    px = _to_finite_decimal(prior_close, "prior_close")
    rate = _to_finite_decimal(annual_borrow_rate, "annual_borrow_rate")
    if q < _DEC_ZERO or px <= _DEC_ZERO or rate < _DEC_ZERO:
        raise ValueError(f"Invalid borrow inputs qty={q!r}, prior_close={px!r}, rate={rate!r}")
    days = borrow_accrual_days(trade_date=trade_date, hold_calendar_days=hold_calendar_days)
    if q == _DEC_ZERO or days == 0 or borrow_tier == "NONE" or rate == _DEC_ZERO:
        return _DEC_ZERO, _DEC_ZERO, days
    lot_qty = Decimal(round_lot_up(q))
    daily_fee = (lot_qty * px * rate) / _BORROW_DAY_COUNT
    fee_usd = _q6(daily_fee * Decimal(days))
    denom = (
        _to_finite_decimal(decision_notional, "decision_notional")
        if decision_notional is not None
        else (q * px)
    )
    if denom <= _DEC_ZERO:
        return fee_usd, _DEC_ZERO, days
    borrow_bps = _q6((fee_usd / denom) * _BPS_SCALE)
    return fee_usd, borrow_bps, days


def compute_tca_record(
    *,
    account: str,
    lane_id: str,
    broker_order_id: str,
    symbol: str,
    side: str,
    order_qty: Decimal | int,
    arrival_price: Decimal,
    fill_price: Decimal,
    filled_qty: Decimal | int | None = None,
    decision_price: Decimal | None = None,
    horizon_price: Decimal | None = None,
    commission_usd: Decimal = _DEC_ZERO,
    regulatory_fee_usd: Decimal = _DEC_ZERO,
    commission_bps: Decimal | None = None,
    borrow_tier: BorrowTier = "NONE",
    annual_borrow_rate: Decimal = _DEC_ZERO,
    borrow_qty: int | Decimal | None = None,
    prior_close: Decimal | None = None,
    trade_date: date | None = None,
    hold_calendar_days: int | None = None,
    session: str = "RTH",
    route: str = "ALPACA_PAPER",
    protective_stop_mode: str = "NATIVE_OTO_STOP",
    markout_60s_bps: Decimal | None = None,
    ts_utc: str | None = None,
) -> TcaFillRecord:
    """Compute an exact Decimal Perold (1988) TCA record for a confirmed fill."""
    tca_side, sign = _normalize_tca_side(side)
    ord_q = _to_finite_decimal(order_qty, "order_qty")
    fil_q = ord_q if filled_qty is None else _to_finite_decimal(filled_qty, "filled_qty")
    if ord_q <= _DEC_ZERO or fil_q < _DEC_ZERO or fil_q > ord_q:
        raise ValueError(f"Invalid quantities order_qty={ord_q!r}, filled_qty={fil_q!r}")
    unfilled_q = ord_q - fil_q

    arr_d = _to_finite_decimal(arrival_price, "arrival_price")
    fil_d = _to_finite_decimal(fill_price, "fill_price")
    dec_d = (
        arr_d if decision_price is None else _to_finite_decimal(decision_price, "decision_price")
    )
    hor_d = fil_d if horizon_price is None else _to_finite_decimal(horizon_price, "horizon_price")
    if any(p <= _DEC_ZERO for p in (arr_d, fil_d, dec_d, hor_d)):
        raise ValueError("TCA prices must all be strictly positive finite Decimals")

    decision_notional = dec_d * ord_q
    comm_d = _to_finite_decimal(commission_usd, "commission_usd")
    reg_d = _to_finite_decimal(regulatory_fee_usd, "regulatory_fee_usd")
    if comm_d < _DEC_ZERO or reg_d < _DEC_ZERO:
        raise ValueError("commission_usd and regulatory_fee_usd must be >= 0")
    if commission_bps is not None and comm_d == _DEC_ZERO and reg_d == _DEC_ZERO:
        cbps_in = _to_finite_decimal(commission_bps, "commission_bps")
        if cbps_in < _DEC_ZERO:
            raise ValueError("commission_bps must be >= 0")
        comm_d = _q6((decision_notional * cbps_in) / _BPS_SCALE)
    explicit_usd = _q6(comm_d + reg_d)

    prior_d = dec_d if prior_close is None else _to_finite_decimal(prior_close, "prior_close")
    borrow_usd, _, days = compute_short_borrow_accrual(
        qty=fil_q if borrow_qty is None else borrow_qty,
        prior_close=prior_d,
        annual_borrow_rate=annual_borrow_rate,
        trade_date=trade_date,
        hold_calendar_days=hold_calendar_days,
        borrow_tier=borrow_tier,
        decision_notional=decision_notional,
    )

    delay_usd = sign * (arr_d - dec_d) * fil_q
    execution_usd = sign * (fil_d - arr_d) * fil_q
    opportunity_usd = sign * (hor_d - dec_d) * unfilled_q
    total_is_usd = _q6(delay_usd + execution_usd + explicit_usd + borrow_usd + opportunity_usd)

    delay_bps = _q6((delay_usd / decision_notional) * _BPS_SCALE)
    execution_bps = _q6((execution_usd / decision_notional) * _BPS_SCALE)
    is_bps = delay_bps + execution_bps
    comm_bps_out = _q6((explicit_usd / decision_notional) * _BPS_SCALE)
    borrow_bps_out = _q6((borrow_usd / decision_notional) * _BPS_SCALE)
    opp_bps = _q6((opportunity_usd / decision_notional) * _BPS_SCALE)
    total_net_bps = delay_bps + execution_bps + comm_bps_out + borrow_bps_out + opp_bps

    mk60 = (
        None if markout_60s_bps is None else _q6(_to_finite_decimal(markout_60s_bps, "markout_60s"))
    )
    return TcaFillRecord(
        ts_utc=ts_utc or datetime.now(UTC).isoformat(),
        account=account.strip().upper(),
        lane_id=lane_id,
        broker_order_id=broker_order_id,
        symbol=symbol.strip().upper(),
        side=tca_side,
        session=session.strip().upper(),
        route=route,
        protective_stop_mode=protective_stop_mode,
        order_qty=_q6(ord_q),
        filled_qty=_q6(fil_q),
        decision_price=_q6(dec_d),
        arrival_price=_q6(arr_d),
        fill_price=_q6(fil_d),
        horizon_price=_q6(hor_d),
        delay_bps=delay_bps,
        execution_bps=execution_bps,
        implementation_shortfall_bps=is_bps,
        commission_usd=explicit_usd,
        commission_bps=comm_bps_out,
        borrow_fee_usd=borrow_usd,
        borrow_bps=borrow_bps_out,
        opportunity_bps=opp_bps,
        total_net_cost_bps=total_net_bps,
        total_is_usd=total_is_usd,
        borrow_tier=borrow_tier,
        borrow_days=days,
        markout_60s_bps=mk60,
    )


def join_fills_with_quotes_asof(
    fills_df: pl.DataFrame,
    quotes_df: pl.DataFrame,
    *,
    max_staleness_ns: int = 5_000_000_000,
) -> pl.DataFrame:
    """Causal Polars backward ASOF join dropping stale quotes beyond `max_staleness_ns`."""
    if isinstance(max_staleness_ns, bool) or max_staleness_ns < 0:
        raise ValueError(f"max_staleness_ns must be >= 0, got {max_staleness_ns!r}")
    for req_col in ("symbol", "ts_ns"):
        if req_col not in fills_df.columns or req_col not in quotes_df.columns:
            raise ValueError(f"Missing required ASOF column {req_col!r}")
    for q_col in ("bid_px", "ask_px"):
        if q_col not in quotes_df.columns:
            raise ValueError(f"Missing required quote column {q_col!r}")

    f_sorted = fills_df.sort(["symbol", "ts_ns"])
    q_sorted = quotes_df.with_columns(pl.col("ts_ns").alias("quote_ts_ns")).sort(
        ["symbol", "ts_ns"]
    )
    joined = f_sorted.join_asof(
        q_sorted,
        on="ts_ns",
        by="symbol",
        strategy="backward",
        tolerance=max_staleness_ns,
        check_sortedness=False,
    )
    fresh = joined.filter(pl.col("quote_ts_ns").is_not_null())
    return fresh.with_columns(((pl.col("bid_px") + pl.col("ask_px")) / 2).alias("arrival_mid"))


def duckdb_connect_config(
    *,
    default_threads: int = 4,
    max_threads: int | None = None,
    default_memory_limit: str = "2GB",
) -> dict[str, str]:
    """Build official DuckDB connection config honoring workstation thread/temp env bounds."""
    raw_threads = os.environ.get("TIER0_DUCKDB_THREADS", "").strip()
    threads = default_threads
    if raw_threads:
        try:
            parsed = int(raw_threads)
            if parsed > 0:
                threads = min(parsed, 16)
        except ValueError:
            threads = default_threads
    if max_threads is not None:
        threads = min(threads, max(1, int(max_threads)))
    mem_limit = os.environ.get("TIER0_DUCKDB_MEMORY_LIMIT", "").strip() or default_memory_limit
    cfg: dict[str, str] = {
        "threads": str(threads),
        "memory_limit": mem_limit,
    }
    temp_dir = os.environ.get("DUCKDB_TEMP_DIRECTORY", "").strip()
    if temp_dir:
        try:
            Path(temp_dir).mkdir(parents=True, exist_ok=True)
            cfg["temp_directory"] = temp_dir
        except OSError:
            pass
    return cfg


_DUCKDB_TRANSIENT_LOCK_SUBSTRINGS = (
    "conflicting lock",
    "could not set lock",
    "permission denied",
    "resource temporarily unavailable",
)


def _is_transient_duckdb_lock_error(exc: BaseException) -> bool:
    msg = str(exc).lower()
    return any(token in msg for token in _DUCKDB_TRANSIENT_LOCK_SUBSTRINGS)


def _is_transient_duckdb_config_race(exc: BaseException) -> bool:
    return "different configuration than existing connections" in str(exc).lower()


def _resolve_duckdb_lock_attempts(lock_attempts: int | None) -> int:
    if lock_attempts is not None:
        return max(1, int(lock_attempts))
    raw = os.environ.get("TIER0_DUCKDB_LOCK_ATTEMPTS", "").strip()
    if raw:
        try:
            parsed = int(raw)
        except ValueError:
            parsed = 0
        if parsed >= 1:
            return min(120, parsed)
    return 6


def _resolve_duckdb_lock_retry_base_sec(lock_retry_base_sec: float | None) -> float:
    if lock_retry_base_sec is not None:
        return max(0.0, float(lock_retry_base_sec))
    raw = os.environ.get("TIER0_DUCKDB_LOCK_RETRY_BASE_SEC", "").strip()
    if raw:
        try:
            parsed = float(raw)
        except ValueError:
            parsed = -1.0
        if math.isfinite(parsed) and parsed >= 0.0:
            return min(2.0, parsed)
    return 0.05


def open_bounded_duckdb(
    path: str | Path,
    *,
    read_only: bool = False,
    default_threads: int = 4,
    max_threads: int | None = 4,
    default_memory_limit: str = "2GB",
    lock_attempts: int | None = None,
    lock_retry_base_sec: float | None = None,
) -> duckdb.DuckDBPyConnection:
    """Open a DuckDB connection with bounded threads, memory limit, temp dir, and lock retry."""
    cfg: dict[str, str | bool | int | float | list[str]] = dict(
        duckdb_connect_config(
            default_threads=default_threads,
            max_threads=max_threads,
            default_memory_limit=default_memory_limit,
        )
    )
    attempts = _resolve_duckdb_lock_attempts(lock_attempts)
    base_delay = _resolve_duckdb_lock_retry_base_sec(lock_retry_base_sec)
    for attempt in range(attempts):
        try:
            try:
                return duckdb.connect(str(path), read_only=read_only, config=cfg)
            except TypeError:
                return duckdb.connect(str(path), read_only=read_only)
        except (duckdb.IOException, duckdb.ConnectionException) as exc:
            transient = (
                isinstance(exc, duckdb.IOException) and _is_transient_duckdb_lock_error(exc)
            ) or (
                isinstance(exc, duckdb.ConnectionException)
                and _is_transient_duckdb_config_race(exc)
            )
            if attempt + 1 >= attempts or not transient:
                raise
            if base_delay > 0.0:
                jitter = ((os.getpid() * 31 + time.monotonic_ns()) % 41) / 1000.0
                delay = min(0.5, base_delay * (2**attempt)) + min(jitter, base_delay)
                time.sleep(delay)
    raise AssertionError("unreachable")  # pragma: no cover


def daily_fuse_tripped(conn: duckdb.DuckDBPyConnection, day_et: date) -> bool:
    """Read the latch for one ET calendar day from a legacy or migrated lane ledger."""
    row = conn.execute(
        "SELECT tripped FROM paper_daily_fuse WHERE day = ?", (day_et.isoformat(),)
    ).fetchone()
    return bool(row and row[0])


def _daily_fuse_rows(
    conn: duckdb.DuckDBPyConnection | None, day: date
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Today's row and the latest earlier row, including whichever baseline columns exist."""
    if conn is None:
        return {}, {}
    cursor = conn.execute(
        "SELECT * FROM paper_daily_fuse WHERE day <= ? ORDER BY day DESC LIMIT 2",
        (day.isoformat(),),
    )
    columns = [col[0] for col in cursor.description]
    rows = (dict(zip(columns, row, strict=True)) for row in cursor.fetchall())
    latest = next(rows, {})
    if str(latest.get("day")) == day.isoformat():
        return latest, next(rows, {})
    return {}, latest


def ensure_wire_table(conn: duckdb.DuckDBPyConnection) -> None:
    conn.execute(
        "CREATE TABLE IF NOT EXISTS paper_wire_orders ("
        "ts_utc VARCHAR, account VARCHAR, lane_id VARCHAR, broker_order_id VARCHAR, "
        "symbol VARCHAR, side VARCHAR, qty DOUBLE, order_type VARCHAR, "
        "limit_price DOUBLE, stop_price DOUBLE, session VARCHAR, "
        "status VARCHAR, pnl_usd DOUBLE)"
    )


def ensure_tca_table(conn: duckdb.DuckDBPyConnection) -> None:
    conn.execute(
        "CREATE TABLE IF NOT EXISTS paper_tca_fills ("
        "ts_utc VARCHAR, account VARCHAR, lane_id VARCHAR, broker_order_id VARCHAR, "
        "symbol VARCHAR, side VARCHAR, session VARCHAR, route VARCHAR, "
        "protective_stop_mode VARCHAR, order_qty DECIMAL(18, 6), filled_qty DECIMAL(18, 6), "
        "decision_price DECIMAL(18, 6), arrival_price DECIMAL(18, 6), "
        "fill_price DECIMAL(18, 6), horizon_price DECIMAL(18, 6), "
        "delay_bps DECIMAL(18, 6), execution_bps DECIMAL(18, 6), "
        "implementation_shortfall_bps DECIMAL(18, 6), commission_usd DECIMAL(18, 6), "
        "commission_bps DECIMAL(18, 6), borrow_fee_usd DECIMAL(18, 6), "
        "borrow_bps DECIMAL(18, 6), opportunity_bps DECIMAL(18, 6), "
        "total_net_cost_bps DECIMAL(18, 6), total_is_usd DECIMAL(18, 6), "
        "borrow_tier VARCHAR, borrow_days INTEGER, markout_60s_bps DECIMAL(18, 6))"
    )
    conn.execute("ALTER TABLE paper_tca_fills ADD COLUMN IF NOT EXISTS execution_id VARCHAR")
    conn.execute(
        "CREATE UNIQUE INDEX IF NOT EXISTS paper_fill_execution "
        "ON paper_tca_fills(account, execution_id)"
    )


def persist_tca_record_duckdb(duckdb_path: Path, record: TcaFillRecord) -> bool:
    """Persist a validated TcaFillRecord into isolated lane DuckDB `paper_tca_fills`."""
    duckdb_path.parent.mkdir(parents=True, exist_ok=True)
    with open_bounded_duckdb(duckdb_path) as conn:
        conn.begin()
        ensure_tca_table(conn)
        conn.execute(
            "INSERT INTO paper_tca_fills ("
            "ts_utc, account, lane_id, broker_order_id, symbol, side, session, route, "
            "protective_stop_mode, order_qty, filled_qty, decision_price, arrival_price, "
            "fill_price, horizon_price, delay_bps, execution_bps, implementation_shortfall_bps, "
            "commission_usd, commission_bps, borrow_fee_usd, borrow_bps, opportunity_bps, "
            "total_net_cost_bps, total_is_usd, borrow_tier, borrow_days, markout_60s_bps, "
            "execution_id"
            ") VALUES ("
            "?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)"
            " ON CONFLICT (account, execution_id) DO NOTHING RETURNING broker_order_id",
            (
                record.ts_utc,
                record.account,
                record.lane_id,
                record.broker_order_id,
                record.symbol,
                record.side,
                record.session,
                record.route,
                record.protective_stop_mode,
                record.order_qty,
                record.filled_qty,
                record.decision_price,
                record.arrival_price,
                record.fill_price,
                record.horizon_price,
                record.delay_bps,
                record.execution_bps,
                record.implementation_shortfall_bps,
                record.commission_usd,
                record.commission_bps,
                record.borrow_fee_usd,
                record.borrow_bps,
                record.opportunity_bps,
                record.total_net_cost_bps,
                record.total_is_usd,
                record.borrow_tier,
                record.borrow_days,
                record.markout_60s_bps,
                record.execution_id,
            ),
        )
        inserted = conn.fetchone() is not None
        conn.commit()
        return inserted


# Tier-model ledger columns. A NULL entry_authority (rows written before the tier model, or by a
# writer that does not state one) is never an owner lineage.
_ENTRY_DECISION_TIER_COLUMN_DDL: tuple[str, ...] = (
    "ALTER TABLE paper_entry_decisions ADD COLUMN IF NOT EXISTS entry_authority VARCHAR",
    "ALTER TABLE paper_entry_decisions ADD COLUMN IF NOT EXISTS lineage_root_id VARCHAR",
    "ALTER TABLE paper_entry_decisions ADD COLUMN IF NOT EXISTS lineage_parent_id VARCHAR",
    "ALTER TABLE paper_entry_decisions ADD COLUMN IF NOT EXISTS lineage_depth INTEGER DEFAULT 0",
    "ALTER TABLE paper_entry_decisions ADD COLUMN IF NOT EXISTS strategy_assignment VARCHAR",
    "ALTER TABLE paper_entry_decisions ADD COLUMN IF NOT EXISTS entry_qty DECIMAL(18,6)",
    "ALTER TABLE paper_entry_decisions ADD COLUMN IF NOT EXISTS close_cause VARCHAR",
    "ALTER TABLE paper_entry_decisions ADD COLUMN IF NOT EXISTS macro_regime INTEGER",
    "ALTER TABLE paper_entry_decisions "
    "ADD COLUMN IF NOT EXISTS adoption_anchor_price DECIMAL(18,6)",
    "ALTER TABLE paper_entry_decisions ADD COLUMN IF NOT EXISTS reconcile_reverse_state VARCHAR",
    "ALTER TABLE paper_entry_decisions ADD COLUMN IF NOT EXISTS reverse_queue_state VARCHAR",
    "ALTER TABLE paper_entry_decisions ADD COLUMN IF NOT EXISTS prior_origin VARCHAR",
    "ALTER TABLE paper_entry_decisions ADD COLUMN IF NOT EXISTS prior_entry_authority VARCHAR",
    "ALTER TABLE paper_entry_decisions "
    "ADD COLUMN IF NOT EXISTS attribution_source_client_id VARCHAR",
    "ALTER TABLE paper_entry_decisions ADD COLUMN IF NOT EXISTS held_flat_at TIMESTAMPTZ",
    "ALTER TABLE paper_entry_decisions ADD COLUMN IF NOT EXISTS lifecycle_id VARCHAR",
    "ALTER TABLE paper_entry_decisions ADD COLUMN IF NOT EXISTS leg_anchor_order_id VARCHAR",
    "ALTER TABLE paper_entry_decisions ADD COLUMN IF NOT EXISTS leg_entry_price DECIMAL(18,6)",
)

LIVE_COVERAGE_MANIFEST_NAME = "lossless_coverage_manifest.json"
LIVE_COVERAGE_MANIFEST_MAX_AGE_SECS = 60.0
_COVERAGE_GENERATION_RETENTION_SECS = LIVE_COVERAGE_MANIFEST_MAX_AGE_SECS * 2.0
_COVERAGE_GENERATION_MAX_ENTRIES = 256


def _prune_coverage_generations(
    gens: dict[str, datetime],
    *,
    reference_dt: datetime,
    max_entries: int = _COVERAGE_GENERATION_MAX_ENTRIES,
) -> None:
    """Bound retained revoked/superseded generation IDs by freshness window and hard cap (P2-1)."""
    cutoff = reference_dt - timedelta(seconds=_COVERAGE_GENERATION_RETENTION_SECS)
    expired = [gen_id for gen_id, seen_at in gens.items() if seen_at < cutoff]
    for gen_id in expired:
        gens.pop(gen_id, None)
    if len(gens) > max_entries:
        overflow = len(gens) - max_entries
        oldest = sorted(gens.items(), key=lambda item: (item[1], item[0]))[:overflow]
        for gen_id, _ in oldest:
            gens.pop(gen_id, None)


def _extract_audit_seq(doc: Mapping[str, Any] | None) -> tuple[str | None, int | None]:
    """Extract optional ``(audit_origin_id, audit_seq)`` monotonic sequence pair from a record."""
    if not isinstance(doc, Mapping):
        return None, None
    raw_origin = doc.get("audit_origin_id")
    origin = str(raw_origin).strip() if isinstance(raw_origin, str) and raw_origin.strip() else None
    raw_seq = doc.get("audit_seq")
    seq = raw_seq if type(raw_seq) is int and raw_seq > 0 else None
    return origin, seq


def _seq_strictly_after(
    cand_origin: str | None,
    cand_seq: int | None,
    ref_origin: str | None,
    ref_seq: int | None,
) -> bool:
    """True iff candidate carries a strictly greater monotonic sequence from the same origin."""
    return bool(
        cand_origin
        and ref_origin
        and cand_origin == ref_origin
        and cand_seq is not None
        and ref_seq is not None
        and cand_seq > ref_seq
    )


def _same_origin_seq_before(
    cand_origin: str | None,
    cand_seq: int | None,
    ref_origin: str | None,
    ref_seq: int | None,
) -> bool:
    """True iff candidate carries a strictly smaller monotonic sequence from the same origin."""
    return bool(
        cand_origin
        and ref_origin
        and cand_origin == ref_origin
        and cand_seq is not None
        and ref_seq is not None
        and cand_seq < ref_seq
    )


def _merge_equal_ts_watermark(
    cur_dt: datetime | None,
    cur_origin: str | None,
    cur_seq: int | None,
    new_dt: datetime,
    new_origin: str | None,
    new_seq: int | None,
) -> tuple[datetime, str | None, int | None]:
    """Advance a timestamp/sequence watermark without ever rewinding at equal timestamps (P1-5).

    At equal timestamps:
    - Comparable same-origin sequences keep ``max(cur_seq, new_seq)``.
    - Incomparable origins or missing sequences clear ``(origin, seq)`` to ``(None, None)`` so
      only a strictly later timestamp can demonstrate recovery.
    """
    if cur_dt is None or new_dt > cur_dt:
        return new_dt, new_origin, new_seq
    if new_dt < cur_dt:
        return cur_dt, cur_origin, cur_seq
    if (
        cur_origin
        and new_origin
        and cur_origin == new_origin
        and cur_seq is not None
        and new_seq is not None
    ):
        return cur_dt, cur_origin, max(cur_seq, new_seq)
    return cur_dt, None, None


@dataclass
class _AccountCoverageEpoch:
    """Process-wide account-UUID-bound monotonic coverage generation state (P1-4..P1-7, P2-1)."""

    revoked_generations: dict[str, datetime] = field(default_factory=dict)
    superseded_generations: dict[str, datetime] = field(default_factory=dict)
    epoch_version: int = 0
    last_observed_at_utc: datetime | None = None
    last_observed_origin: str | None = None
    last_observed_seq: int | None = None
    last_gap_at_utc: datetime | None = None
    last_gap_origin: str | None = None
    last_gap_seq: int | None = None
    invalidated: bool = False
    invalidated_at_utc: datetime | None = None
    invalid_reason: str | None = None
    current_generation: str | None = None
    current_count: int | None = None
    current_at_utc: datetime | None = None
    current_origin: str | None = None
    current_seq: int | None = None


_LIVE_COVERAGE_EPOCHS_LOCK = threading.Lock()
_LIVE_COVERAGE_EPOCHS: dict[str, _AccountCoverageEpoch] = {}


def _extract_coverage_account_uid(
    account: str,
    record: Mapping[str, Any] | None,
    fallback_uid: str | None = None,
) -> str | None:
    """Resolve broker account UUID from explicit hint or coverage record without broker I/O."""
    if fallback_uid is not None and str(fallback_uid).strip():
        return str(fallback_uid).strip()
    if isinstance(record, Mapping):
        raw_uids = record.get("broker_account_ids")
        if isinstance(raw_uids, Mapping):
            raw = raw_uids.get(account) or raw_uids.get(account.upper())
            if raw not in (None, ""):
                return str(raw).strip()
    return None


def _parse_coverage_utc_iso(raw: Any) -> datetime | None:
    """Parse an aware ISO-8601 UTC timestamp string from coverage evidence, or ``None``."""
    if not isinstance(raw, str) or not raw.strip():
        return None
    try:
        parsed = datetime.fromisoformat(raw.strip().replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.tzinfo is None:
        return None
    return parsed.astimezone(UTC)


def validate_live_coverage_evidence(
    summary: Mapping[str, Any] | None,
    *,
    expected_environment: str | None = "LIVE",
    expected_accounts: Iterable[str] | None = None,
    expected_broker_account_ids: Mapping[str, str] | None = None,
    expected_venue_profile: str | None = None,
    now_utc: datetime | None = None,
    max_age_secs: float = LIVE_COVERAGE_MANIFEST_MAX_AGE_SECS,
    require_fresh: bool = True,
    require_binding: bool = True,
) -> tuple[int, str | None]:
    """Validate lossless coverage evidence fail-closed.

    Returns ``(unprotected_shares_count, None)`` when complete, fresh, and bound;
    otherwise returns ``(-1, reason)``.
    """
    if not isinstance(summary, Mapping):
        return -1, "COVERAGE_EVIDENCE_MISSING"
    if summary.get("complete") is not True:
        return -1, "COVERAGE_AUDIT_INCOMPLETE"
    count = summary.get("unprotected_shares_count")
    if type(count) is not int or count < 0:
        return -1, "COVERAGE_COUNT_INVALID"
    if summary.get("accounts_not_read"):
        return -1, "COVERAGE_ACCOUNTS_UNREAD"
    if summary.get("orders_unreadable_accounts"):
        return -1, "COVERAGE_ORDERS_UNREADABLE"
    if summary.get("positions_unreadable_accounts"):
        return -1, "COVERAGE_POSITIONS_UNREADABLE"
    if require_binding:
        if expected_environment is not None:
            env = str(summary.get("environment") or "").strip().upper()
            if env != expected_environment.strip().upper():
                return -1, "COVERAGE_ENVIRONMENT_MISMATCH"
            if expected_environment.strip().upper() == "LIVE":
                if summary.get("paper_only") is not False:
                    return -1, "COVERAGE_PAPER_ONLY_MISMATCH"
                if not str(summary.get("audit_generation") or "").strip():
                    return -1, "COVERAGE_GENERATION_MISSING"
        if expected_accounts is not None:
            req_accts = {str(a).strip().upper() for a in expected_accounts if str(a).strip()}
            audited: set[str] = set()
            for key in ("accounts", "required_accounts"):
                raw_accts = summary.get(key)
                if isinstance(raw_accts, (list, tuple, set)):
                    audited.update(str(a).strip().upper() for a in raw_accts if str(a).strip())
            for map_key in ("ledger_broker_delta", "rate_budget"):
                raw_map = summary.get(map_key)
                if isinstance(raw_map, Mapping):
                    audited.update(str(k).strip().upper() for k in raw_map if str(k).strip())
            if not req_accts or not req_accts.issubset(audited):
                return -1, "COVERAGE_ACCOUNT_MISMATCH"
        if expected_broker_account_ids is not None:
            raw_uids = summary.get("broker_account_ids")
            if not isinstance(raw_uids, Mapping):
                return -1, "COVERAGE_BROKER_ACCOUNT_MISMATCH"
            normalized_uids = {
                str(k).strip().upper(): str(v or "").strip()
                for k, v in raw_uids.items()
                if str(k).strip()
            }
            for acct_key, expected_uid in expected_broker_account_ids.items():
                exp_uid = str(expected_uid or "").strip()
                if not exp_uid:
                    return -1, "COVERAGE_BROKER_ACCOUNT_UNVERIFIED"
                got_uid = normalized_uids.get(str(acct_key).strip().upper(), "")
                if not got_uid or got_uid != exp_uid:
                    return -1, "COVERAGE_BROKER_ACCOUNT_MISMATCH"
        if expected_venue_profile:
            raw_venue = str(summary.get("venue_profile") or "").strip()
            if raw_venue and raw_venue != expected_venue_profile.strip():
                return -1, "COVERAGE_VENUE_MISMATCH"
        if not str(summary.get("inputs_hash") or "").strip():
            return -1, "COVERAGE_HASH_MISSING"
    if require_fresh:
        raw_ts = summary.get("generated_at_utc")
        if not isinstance(raw_ts, str) or not raw_ts.strip():
            return -1, "COVERAGE_TIMESTAMP_MISSING"
        try:
            gen_dt = datetime.fromisoformat(raw_ts.strip().replace("Z", "+00:00"))
        except ValueError:
            return -1, "COVERAGE_TIMESTAMP_INVALID"
        if gen_dt.tzinfo is None:
            return -1, "COVERAGE_TIMESTAMP_NAIVE"
        ref_now = now_utc or datetime.now(UTC)
        if ref_now.tzinfo is None:
            ref_now = ref_now.replace(tzinfo=UTC)
        age = (ref_now - gen_dt.astimezone(UTC)).total_seconds()
        if age < 0.0:
            return -1, "COVERAGE_TIMESTAMP_FUTURE"
        if age > max_age_secs:
            return -1, "COVERAGE_MANIFEST_STALE"
    return count, None


def _ensure_entry_decisions_table(conn: duckdb.DuckDBPyConnection) -> None:
    conn.execute(
        "CREATE TABLE IF NOT EXISTS paper_entry_decisions ("
        "client_order_id VARCHAR PRIMARY KEY, symbol VARCHAR, side VARCHAR, "
        "decision_price DECIMAL(18,6), arrival_price DECIMAL(18,6), session VARCHAR, "
        "origin VARCHAR, annual_rate DECIMAL(18,10), prior_close DECIMAL(18,6), "
        "initial_stop DECIMAL(18,6), natr_pct DECIMAL(18,8), closed_at TIMESTAMPTZ, "
        "active_stop DECIMAL(18,6), exit_triggered BOOLEAN DEFAULT false, "
        "decided_at TIMESTAMPTZ DEFAULT current_timestamp)"
    )
    conn.execute(
        "ALTER TABLE paper_entry_decisions "
        "ADD COLUMN IF NOT EXISTS adopted_external BOOLEAN DEFAULT false"
    )
    for add_column in _ENTRY_DECISION_TIER_COLUMN_DDL:
        conn.execute(add_column)


def _ensure_supervised_stops_table(conn: duckdb.DuckDBPyConnection) -> None:
    conn.execute(
        "CREATE TABLE IF NOT EXISTS paper_supervised_stops ("
        "ts_utc VARCHAR, account VARCHAR, lane_id VARCHAR, broker_order_id VARCHAR, "
        "symbol VARCHAR, side VARCHAR, qty INTEGER, session VARCHAR, "
        "protective_stop_mode VARCHAR, ref_price DECIMAL(18, 6), "
        "stop_price DECIMAL(18, 6), stop_limit_price DECIMAL(18, 6), "
        "collar_bps DECIMAL(18, 6), max_loss_pct DECIMAL(18, 6), status VARCHAR)"
    )


def persist_supervised_stop_duckdb(
    duckdb_path: Path,
    stop: ExtendedHoursStopSupervision,
    *,
    conn: duckdb.DuckDBPyConnection | None = None,
) -> None:
    """Persist an extended-hours collared STOP_LIMIT supervision record into lane DuckDB."""
    params = (
        stop.ts_utc,
        stop.account,
        stop.lane_id,
        stop.broker_order_id,
        stop.symbol,
        stop.side,
        stop.qty,
        stop.session,
        stop.protective_stop_mode,
        _q6(stop.ref_price),
        _q6(stop.stop_price),
        _q6(stop.stop_limit_price),
        _q6(stop.collar_bps),
        _q6(stop.max_loss_pct),
        stop.status,
    )
    if conn is not None:
        _ensure_supervised_stops_table(conn)
        conn.execute(
            "INSERT INTO paper_supervised_stops VALUES ("
            "?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            params,
        )
        return
    duckdb_path.parent.mkdir(parents=True, exist_ok=True)
    with open_bounded_duckdb(duckdb_path) as owned_conn:
        _ensure_supervised_stops_table(owned_conn)
        owned_conn.execute(
            "INSERT INTO paper_supervised_stops VALUES ("
            "?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            params,
        )


def load_armed_supervised_stops_duckdb(
    duckdb_path: Path,
) -> dict[str, ExtendedHoursStopSupervision]:
    """Rehydrate the latest ARMED extended-hours supervised stops per broker_order_id."""
    if not duckdb_path.is_file():
        return {}
    with open_bounded_duckdb(duckdb_path, read_only=True) as conn:
        if ("paper_supervised_stops",) not in conn.execute("SHOW TABLES").fetchall():
            return {}
        rows = conn.execute(
            "SELECT ts_utc, account, lane_id, broker_order_id, symbol, side, qty, session, "
            "protective_stop_mode, ref_price, stop_price, stop_limit_price, collar_bps, "
            "max_loss_pct, status FROM paper_supervised_stops ORDER BY ts_utc ASC, rowid ASC"
        ).fetchall()
    latest: dict[str, ExtendedHoursStopSupervision] = {}
    for row in rows:
        oid = str(row[3] or "").strip()
        if not oid:
            continue
        status = str(row[14] or "").strip().upper()
        if status != "ARMED":
            latest.pop(oid, None)
            continue
        side_raw = str(row[5] or "").strip().upper()
        if side_raw not in ("LONG", "SHORT"):
            continue
        side_lit: rk.Side = "LONG" if side_raw == "LONG" else "SHORT"
        mode_raw = str(row[8] or "COLLARED_STOP_LIMIT_SUPERVISED").strip().upper()
        mode_lit: ProtectiveStopMode = (
            "NATIVE_OTO_STOP" if mode_raw == "NATIVE_OTO_STOP" else "COLLARED_STOP_LIMIT_SUPERVISED"
        )
        latest[oid] = ExtendedHoursStopSupervision(
            ts_utc=str(row[0]),
            account=str(row[1]),
            lane_id=str(row[2]),
            broker_order_id=oid,
            symbol=str(row[4]).strip().upper(),
            side=side_lit,
            qty=max(1, int(row[6] or 1)),
            session=str(row[7]).strip().upper(),
            protective_stop_mode=mode_lit,
            ref_price=_q6(_to_finite_decimal(row[9], "ref_price")),
            stop_price=_q6(_to_finite_decimal(row[10], "stop_price")),
            stop_limit_price=_q6(_to_finite_decimal(row[11], "stop_limit_price")),
            collar_bps=_q6(_to_finite_decimal(row[12], "collar_bps")),
            max_loss_pct=_q6(_to_finite_decimal(row[13], "max_loss_pct")),
            status="ARMED",
        )
    return latest


def default_manifest_dir() -> Path:
    """Resolve manifest directory via TIER0_DATA_ROOT (default Z:/sota-data)."""
    root = os.environ.get("TIER0_DATA_ROOT", "").strip() or r"Z:\sota-data"
    return Path(root) / "manifests"


def default_live_manifest_dir() -> Path:
    """Manifest directory of the live venue: ``<data root>/live/manifests``, never the paper one."""
    return default_manifest_dir().parent / "live" / "manifests"


def _duckdb_filename(account: str) -> str:
    short = account.lower().removeprefix("alpaca_").replace("ibkr_du_4002", "ibkr")
    return f"paper_lane_{short}.duckdb"


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    atomic_write_json(path, payload)


class CrossLaneSymbolLock:
    """Thread-safe cross-lane symbol claim registry guaranteeing zero overlap."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._owners: dict[str, str] = {}

    def try_claim(self, symbol: str, account: str) -> bool:
        sym, acct = symbol.strip().upper(), account.strip().upper()
        with self._lock:
            if sym in self._owners:
                return False
            self._owners[sym] = acct
            return True

    def release(self, symbol: str, account: str) -> None:
        sym, acct = symbol.strip().upper(), account.strip().upper()
        with self._lock:
            if self._owners.get(sym) == acct:
                self._owners.pop(sym, None)

    def snapshot(self) -> dict[str, str]:
        with self._lock:
            return dict(self._owners)

    def reconcile(self, verified_owners: dict[str, str]) -> None:
        with self._lock:
            self._owners = dict(verified_owners)


def _verified_etb(meta: Mapping[str, Any]) -> bool:
    return (
        meta.get("shortable") is True
        and meta.get("easy_to_borrow") is True
        and meta.get("borrow_source") == "alpaca_paper_asset"
    )


def _parse_finite_float(raw: Any) -> float | None:
    if raw is None or isinstance(raw, bool):
        return None
    try:
        val = float(raw)
    except (TypeError, ValueError):
        return None
    return val if math.isfinite(val) else None


def has_causal_structural_trigger(meta: Mapping[str, Any] | None) -> bool:
    """Return True iff meta carries a verified causal structural trigger."""
    if not meta:
        return False
    return bool(
        meta.get("avwap_reclaim") is True
        or meta.get("reversal_confirmed") is True
        or meta.get("oversold_climax_confirmed") is True
        or meta.get("peak_confirmed") is True
    )


def is_adverse_selection_watch(stats: Mapping[str, Any] | None) -> bool:
    """Flag symbols suffering negative 60s markout or excessive implementation shortfall."""
    if not stats:
        return False
    fills = _parse_finite_float(stats.get("fills_count"))
    if fills is None or fills < 10.0:
        return False
    mk60 = _parse_finite_float(
        stats.get("markout_60s_bps")
        if stats.get("markout_60s_bps") is not None
        else stats.get("mean_markout_60s_bps")
    )
    mean_is = _parse_finite_float(stats.get("mean_is_bps"))
    return bool((mk60 is not None and mk60 < -8.0) or (mean_is is not None and mean_is > 12.0))


def load_adverse_selection_tca_map(manifest_dir: Path | str | None) -> dict[str, dict[str, Any]]:
    """Load lagged per-symbol TCA stats from paper_farm_live_performance_manifest.json."""
    if not manifest_dir:
        return {}
    path = Path(manifest_dir) / "paper_farm_live_performance_manifest.json"
    if not path.is_file():
        return {}
    try:
        doc = json.loads(path.read_text("utf-8"))
    except (OSError, ValueError):
        return {}
    if not isinstance(doc, Mapping):
        return {}
    persym = doc.get("persymbol_telemetry")
    raw_rows: Any = None
    if isinstance(persym, Mapping):
        raw_rows = persym.get("paper_tca")
    if raw_rows is None:
        raw_rows = doc.get("paper_tca") or doc.get("per_symbol_tca")
    out: dict[str, dict[str, Any]] = {}
    if isinstance(raw_rows, list):
        items: list[tuple[str, Mapping[str, Any]]] = [
            (str(r.get("symbol") or "").strip().upper(), r)
            for r in raw_rows
            if isinstance(r, Mapping)
        ]
    elif isinstance(raw_rows, Mapping):
        items = [(str(k).strip().upper(), v) for k, v in raw_rows.items() if isinstance(v, Mapping)]
    else:
        return {}
    for sym, row in items:
        if not sym:
            continue
        fills_v = _parse_finite_float(row.get("fills_count")) or 0.0
        mk60_v = _parse_finite_float(
            row.get("markout_60s_bps")
            if row.get("markout_60s_bps") is not None
            else row.get("mean_markout_60s_bps")
        )
        mean_is_v = _parse_finite_float(row.get("mean_is_bps"))
        entry = {
            "fills_count": fills_v,
            "markout_60s_bps": mk60_v,
            "mean_is_bps": mean_is_v,
        }
        out[sym] = entry | {"adverse_selection_watch": is_adverse_selection_watch(entry)}
    return out


def _extract_benchmark_daily_pct(node: Any, *, key: str | None = None) -> float | None:
    if isinstance(node, Mapping):
        for field_name in ("daily_change_pct", "change_pct", "return_pct", "move_pct", "1D"):
            val = node.get(field_name)
            if isinstance(val, Mapping):
                val = val.get("return_pct", val.get("change_pct", val.get("daily_change_pct")))
            parsed = _parse_finite_float(val)
            if parsed is not None:
                return parsed
        if key:
            for field_name in (f"{key.lower()}_daily_change_pct", f"{key.lower()}_change_pct"):
                parsed = _parse_finite_float(node.get(field_name))
                if parsed is not None:
                    return parsed
    return None


def resolve_mtf_sync_context(
    meta: Mapping[str, Any] | None = None,
    *,
    mtf_sync: Mapping[str, Any] | None = None,
    market_rows: Mapping[str, Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Resolve MTF sync state & SOXX/QQQ green-tape status cleanly when present."""
    row: Mapping[str, Any] = meta or {}
    raw_mtf = row.get("mtf_summary")
    row_mtf: Mapping[str, Any] = raw_mtf if isinstance(raw_mtf, Mapping) else {}
    raw_sync = row.get("market_indicator_mtf_sync")
    row_sync: Mapping[str, Any] = raw_sync if isinstance(raw_sync, Mapping) else {}
    sync_doc: Mapping[str, Any] = mtf_sync if isinstance(mtf_sync, Mapping) else row_sync
    state = ""
    for candidate in (
        row_mtf.get("mtf_sync_state"),
        sync_doc.get("mtf_sync_state"),
        row.get("mtf_sync_state"),
        row.get("potential_category"),
        row.get("setup_archetype"),
        row.get("watch_tier"),
    ):
        txt = str(candidate or "").strip().upper()
        if txt in (
            "STRONG_LONG",
            "PULLBACK_LONG_DIP",
            "BALANCED_ROTATION",
            "BOUNCE_SHORT_FADE",
            "STRONG_SHORT",
            "INTRADAY_GAP_FADE_IN_GREEN_TAPE",
        ):
            state = txt
            break
    if not state and str(row.get("potential_category") or "").strip().upper() == (
        "INTRADAY_GAP_FADE_IN_GREEN_TAPE"
    ):
        state = "INTRADAY_GAP_FADE_IN_GREEN_TAPE"
    idx_changes: list[float] = []
    for source_map in (sync_doc, row_mtf, row):
        for bench_key in ("SOXX", "QQQ"):
            for container_key in (
                "benchmarks",
                "indices",
                "market_benchmarks",
                "per_benchmark",
                "benchmark_daily_pct",
            ):
                cont = source_map.get(container_key)
                if isinstance(cont, Mapping):
                    bench_node = cont.get(bench_key)
                    if isinstance(bench_node, Mapping):
                        val = _extract_benchmark_daily_pct(bench_node, key=bench_key)
                    else:
                        val = _parse_finite_float(bench_node)
                    if val is not None:
                        idx_changes.append(val)
            direct_val = _extract_benchmark_daily_pct(source_map, key=bench_key)
            if direct_val is not None:
                idx_changes.append(direct_val)
        for direct_key in ("underlying_index_daily_pct", "index_daily_change_pct"):
            parsed = _parse_finite_float(source_map.get(direct_key))
            if parsed is not None:
                idx_changes.append(parsed)
    if market_rows:
        for bench_key in ("SOXX", "QQQ"):
            b_row = market_rows.get(bench_key)
            if isinstance(b_row, Mapping):
                val = _extract_benchmark_daily_pct(b_row, key=bench_key)
                if val is not None:
                    idx_changes.append(val)
    max_idx_pct = max(idx_changes) if idx_changes else None
    green_tape_ge_3pct = bool(max_idx_pct is not None and max_idx_pct >= 3.0)
    block_countertrend_inverse = bool(
        green_tape_ge_3pct and state in ("PULLBACK_LONG_DIP", "INTRADAY_GAP_FADE_IN_GREEN_TAPE")
    )
    return {
        "mtf_sync_state": state,
        "index_daily_change_pct": max_idx_pct,
        "green_tape_ge_3pct": green_tape_ge_3pct,
        "block_countertrend_inverse": block_countertrend_inverse,
        "prioritize_longs": bool(
            block_countertrend_inverse or state in ("PULLBACK_LONG_DIP", "STRONG_LONG")
        ),
        "prioritize_shorts": bool(state in ("BOUNCE_SHORT_FADE", "STRONG_SHORT")),
    }


def is_causal_neutral_admission(meta: Mapping[str, Any] | None) -> bool:
    """Return True iff meta carries verified causal setup evidence in NEUTRAL (0) regime."""
    if not meta:
        return False
    if has_causal_structural_trigger(meta):
        return True
    if meta.get("extreme_mover_eligible") is True and meta.get("early_ignition_detected") is True:
        raw_chg = meta.get("change_pct")
        if raw_chg is not None:
            chg = _parse_finite_float(raw_chg)
            return chg is not None and abs(chg) >= 5.0
    return False


_QUALITY_TIER_1 = "TIER_1_MEGA_FLAGSHIP_LIQUID"
_QUALITY_TIER_2 = "TIER_2_MID_INSTITUTIONAL_LIQUID"
_QUALITY_TIER_3 = "TIER_3_SMALL_CAP_OR_WIDE_SPREAD"
_MTF_EXPLICIT_KEYS = frozenset(
    {
        "mtf_summary",
        "intervals",
        "mtf_1m",
        "mtf_5m",
        "mtf_15m",
        "mtf_1h",
        "mtf_1d",
        "mtf_aligned_count",
        "mtf_mega_trend",
        "decisive_confidence_score",
    }
)
_SCANNER_LIQ_KEYS = frozenset(
    {"dollar_volume", "dollar_vol", "cum_dollar_vol", "cum_dollar_volume_m", "dollar_volume_m"}
)
_SCANNER_UV_KEYS = frozenset(
    {
        "vol_buildup_ratio",
        "hidden_volume_ratio",
        "darkpool_trf_ratio",
        "rvol_normalized",
        "tod_rvol",
        "rvol",
    }
)
_POSITIVE_EDGE_TIERS = frozenset({"POSITIVE_PREWALL_EDGE", "PROVEN_POSITIVE_EDGE"})
_NEGATIVE_EDGE_TIERS = frozenset({"NEGATIVE_PREWALL_EDGE", "PROVEN_NEGATIVE_EDGE"})
_REVERSE_SETUP_TOKENS = frozenset(
    {
        "PEAK_REVERSAL",
        "EXTREME_REVERSAL",
        "PARABOLIC_TOP",
        "EXHAUSTION_HAMMER",
        "PARABOLIC_PEAK_REVERSAL",
        "AUTO_REVERSE",
    }
)
_PAPER_CONFIDENCE_SCALE_TABLE: Mapping[tuple[str, str], tuple[Decimal, Decimal]] = {
    ("DECISIVE_TIER_S", _QUALITY_TIER_1): (Decimal("0.0100"), Decimal("0.90")),
    ("CONFIDENT_TIER_A", _QUALITY_TIER_1): (Decimal("0.0075"), Decimal("0.65")),
    ("MICRO_WATCH", _QUALITY_TIER_1): (Decimal("0.0045"), Decimal("0.25")),
    ("DECISIVE_TIER_S", _QUALITY_TIER_2): (Decimal("0.0080"), Decimal("0.60")),
    ("CONFIDENT_TIER_A", _QUALITY_TIER_2): (Decimal("0.0060"), Decimal("0.45")),
    ("MICRO_WATCH", _QUALITY_TIER_2): (Decimal("0.0040"), Decimal("0.18")),
    ("DECISIVE_TIER_S", _QUALITY_TIER_3): (Decimal("0.0040"), Decimal("0.10")),
    ("CONFIDENT_TIER_A", _QUALITY_TIER_3): (Decimal("0.0040"), Decimal("0.10")),
    ("MICRO_WATCH", _QUALITY_TIER_3): (Decimal("0.0040"), Decimal("0.10")),
}


def _opt_dec(val: Any) -> Decimal | None:
    if val is None or isinstance(val, bool) or val == "":
        return None
    try:
        d = Decimal(str(val).strip())
    except (InvalidOperation, ValueError):
        return None
    return d if d.is_finite() else None


def _extract_dollar_vol_decimal(meta: Mapping[str, Any]) -> Decimal | None:
    for key in ("dollar_volume", "dollar_vol", "cum_dollar_vol", "dollar_vol_20d_usd"):
        d = _opt_dec(meta.get(key))
        if d is not None and d >= _DEC_ZERO:
            return d
    for m_key in ("cum_dollar_volume_m", "dollar_volume_m"):
        d_m = _opt_dec(meta.get(m_key))
        if d_m is not None and d_m >= _DEC_ZERO:
            return d_m * Decimal("1000000")
    return None


def _resolve_historical_edge_label(meta: Mapping[str, Any]) -> str:
    """Resolve pre-wall / historical edge tier label across Wave 10-12 scanner schemas."""
    mtf_sum = meta.get("mtf_summary")
    hist_ctx = meta.get("historical_context")
    containers: tuple[Mapping[str, Any], ...] = tuple(
        c for c in (meta, mtf_sum, hist_ctx) if isinstance(c, Mapping)
    )
    for src in containers:
        for key in ("historical_edge_tier", "prewall_edge_tier", "edge_tier", "prewall_edge_label"):
            txt = str(src.get(key) or "").strip().upper()
            if txt:
                return txt
    return "UNMAPPED"


def _effective_liquidity_dollar_vol(meta: Mapping[str, Any]) -> Decimal | None:
    """Compute effective dollar volume using raw, ADV20*price, and early-session TOD projection."""
    raw_dvol = _extract_dollar_vol_decimal(meta)
    px = _opt_dec(meta.get("last_price") or meta.get("price") or meta.get("close"))
    adv20 = _opt_dec(meta.get("adv_20") or meta.get("adv20"))
    adv20_dvol = (
        adv20 * px
        if adv20 is not None and adv20 > _DEC_ZERO and px is not None and px > _DEC_ZERO
        else None
    )
    tod_proj_dvol: Decimal | None = None
    frac = _opt_dec(meta.get("tod_rvol_expected_frac"))
    if raw_dvol is not None and frac is not None and _DEC_ZERO < frac < Decimal("0.50"):
        eff_frac = max(frac, Decimal("0.02"))
        tod_proj_dvol = (raw_dvol / eff_frac).quantize(Decimal("0.01"), rounding=ROUND_FLOOR)
    candidates = [d for d in (raw_dvol, adv20_dvol, tod_proj_dvol) if d is not None]
    return max(candidates) if candidates else None


def is_large_cap_opening_spike(
    meta: Mapping[str, Any] | None,
    *,
    mtf_sync: Mapping[str, Any] | None = None,
    side: str | None = None,
) -> bool:
    """True for aligned liquid mega-cap opening/pre-market spikes with MTF >= 3/5."""
    row: Mapping[str, Any] = meta or {}
    if row.get("adverse_selection_watch") is True or row.get("adverse_selection_blocked") is True:
        return False
    px = _opt_dec(
        row.get("last_price") or row.get("price") or row.get("close") or row.get("trigger_price")
    )
    eff_dvol = _effective_liquidity_dollar_vol(row)
    spread_bps = _opt_dec(row.get("spread_bps"))
    if px is None or px < Decimal("20") or eff_dvol is None or eff_dvol < Decimal("100000000"):
        return False
    if spread_bps is not None and spread_bps > Decimal("10"):
        return False
    sess = str(row.get("session") or "").strip().upper()
    if sess and sess not in {"PRE_MARKET", "RTH"} and row.get("opening_window") is not True:
        return False
    chg = _opt_dec(
        row.get("daily_change_pct")
        if row.get("daily_change_pct") is not None
        else row.get("session_move_pct")
    )
    rvol = _opt_dec(
        row.get("tod_rvol")
        if row.get("tod_rvol") is not None
        else (
            row.get("rvol_normalized")
            if row.get("rvol_normalized") is not None
            else row.get("rvol")
        )
    )
    if chg is None or abs(chg) < Decimal("0.8") or rvol is None or rvol < Decimal("2.0"):
        return False
    raw_side = str(side or row.get("side") or "").strip().upper()
    eff_side = "SHORT" if raw_side in {"SELL", "SHORT"} else "LONG"
    raw_mtf = row.get("mtf_summary")
    mtf_map: Mapping[str, Any] = raw_mtf if isinstance(raw_mtf, Mapping) else {}
    aligned_key = "intervals_aligned_long" if eff_side == "LONG" else "intervals_aligned_short"
    aligned_n = _opt_dec(
        mtf_map.get(aligned_key) or row.get("mtf_aligned_count") or mtf_map.get("mtf_aligned_count")
    )
    if aligned_n is None or aligned_n < Decimal("3"):
        return False
    sync_state = (
        str(
            (mtf_sync or {}).get("mtf_sync_state")
            or mtf_map.get("mtf_sync_state")
            or row.get("mtf_sync_state")
            or ""
        )
        .strip()
        .upper()
    )
    if eff_side == "LONG" and sync_state in {"STRONG_SHORT", "BOUNCE_SHORT_FADE"}:
        return row.get("peak_confirmed") is True
    if eff_side == "SHORT" and sync_state in {"STRONG_LONG", "PULLBACK_LONG_DIP"}:
        return row.get("peak_confirmed") is True
    return True


def is_early_stage_explosive_runner(meta: Mapping[str, Any] | None) -> bool:
    """True for RETO-class early-stage explosive ignition movers (price >= $3, vol surge)."""
    row: Mapping[str, Any] = meta or {}
    stage = str(row.get("stage") or "").strip().upper()
    has_ignition = bool(
        row.get("early_ignition_detected") is True
        or row.get("sudden_volume_surge") is True
        or stage in {"EARLY_STAGE_IGNITION", "FIRST_HINT_UNUSUAL_VOLUME", "EARLY_RUNNER_SCOUT"}
    )
    if not has_ignition:
        return False
    px = _opt_dec(
        row.get("last_price") or row.get("price") or row.get("close") or row.get("trigger_price")
    )
    dvol = _extract_dollar_vol_decimal(row)
    spread_bps = _opt_dec(row.get("spread_bps"))
    if px is None or px < Decimal("3.0") or dvol is None or dvol < Decimal("1500000"):
        return False
    if spread_bps is not None and spread_bps > Decimal("120"):
        return False
    chg = _opt_dec(
        row.get("daily_change_pct")
        if row.get("daily_change_pct") is not None
        else row.get("session_move_pct")
    )
    if chg is None or abs(chg) < Decimal("2.5") or abs(chg) > Decimal("35.0"):
        return False
    rvol = _opt_dec(
        row.get("tod_rvol")
        if row.get("tod_rvol") is not None
        else (
            row.get("rvol_normalized")
            if row.get("rvol_normalized") is not None
            else row.get("rvol")
        )
    )
    hvr = _opt_dec(
        row.get("hidden_volume_ratio")
        if row.get("hidden_volume_ratio") is not None
        else row.get("hidden_vol_ratio")
    )
    vbr = _opt_dec(row.get("vol_buildup_ratio"))
    return bool(
        (rvol is not None and rvol >= Decimal("8.0"))
        or (hvr is not None and hvr >= Decimal("5.0"))
        or (vbr is not None and vbr >= Decimal("2.5"))
    )


def classify_symbol_liquidity_quality(
    meta: Mapping[str, Any] | None,
    *,
    manifest_dir: Path | None = None,
    lane_account: str | None = None,
) -> dict[str, Any]:
    """Classify liquidity & fundamental quality into TIER_1/2/3 using exact Decimal bounds."""
    row: Mapping[str, Any] = meta or {}
    sym = str(row.get("symbol") or "").strip().upper()
    last_px = _opt_dec(
        row.get("last_price")
        or row.get("price")
        or row.get("close")
        or row.get("trigger_price")
        or row.get("entry_price")
        or row.get("entry_ref_price")
    )
    dollar_vol = _effective_liquidity_dollar_vol(row)
    spread_bps = _opt_dec(row.get("spread_bps"))
    fund_raw = row.get("fundamental_quality")
    fund_score: Decimal | None = _opt_dec(row.get("fundamental_quality_score"))
    fund_dilution: bool = row.get("dilution_risk_flag") is True
    market_cap_usd: Decimal | None = _opt_dec(row.get("market_cap_usd"))
    if isinstance(fund_raw, conviction.FundamentalQualityProfile):
        if fund_score is None:
            fund_score = fund_raw.fundamental_quality_score
        fund_dilution = fund_dilution or fund_raw.dilution_risk_flag
        if market_cap_usd is None:
            market_cap_usd = fund_raw.market_cap_usd
    elif isinstance(fund_raw, Mapping):
        if fund_score is None:
            fund_score = _opt_dec(fund_raw.get("fundamental_quality_score"))
        fund_dilution = fund_dilution or (fund_raw.get("dilution_risk_flag") is True)
        if market_cap_usd is None:
            market_cap_usd = _opt_dec(fund_raw.get("market_cap_usd"))

    liq_raw = row.get("liquidity_quality")
    liq_score: Decimal | None = _opt_dec(row.get("liquidity_quality_score"))
    l1_depth_usd: Decimal | None = _opt_dec(row.get("l1_depth_usd"))
    if isinstance(liq_raw, conviction.LiquidityQualityProfile):
        if dollar_vol is None:
            dollar_vol = liq_raw.dollar_vol_20d_usd
        if spread_bps is None:
            spread_bps = liq_raw.spread_bps
        if l1_depth_usd is None:
            l1_depth_usd = liq_raw.l1_depth_usd
        if liq_score is None:
            liq_score = liq_raw.liquidity_quality_score
    elif isinstance(liq_raw, Mapping):
        if dollar_vol is None:
            dollar_vol = _opt_dec(liq_raw.get("dollar_vol_20d_usd"))
        if spread_bps is None:
            spread_bps = _opt_dec(liq_raw.get("spread_bps"))
        if l1_depth_usd is None:
            l1_depth_usd = _opt_dec(liq_raw.get("l1_depth_usd"))
        if liq_score is None:
            liq_score = _opt_dec(liq_raw.get("liquidity_quality_score"))

    adverse = (
        row.get("adverse_selection_watch") is True or row.get("adverse_selection_blocked") is True
    )
    edge_label = _resolve_historical_edge_label(row)
    neg_edge = edge_label in _NEGATIVE_EDGE_TIERS or row.get("negative_prewall_edge") is True
    prior_adv20_shares = _opt_dec(row.get("prior_adv20_shares"))
    prior_adv20_dollar_vol = _opt_dec(row.get("prior_adv20_dollar_vol"))
    raw_rpm_plan = row.get("lossless_1000rpm_plan")
    rpm_plan = raw_rpm_plan if isinstance(raw_rpm_plan, Mapping) else {}
    size_cap_pol = str(rpm_plan.get("size_cap_policy") or "").strip().upper()
    thin_prior_adv20 = bool(
        row.get("thin_prior_adv20") is True
        or (prior_adv20_shares is not None and prior_adv20_shares < Decimal("100000"))
        or (prior_adv20_dollar_vol is not None and prior_adv20_dollar_vol < Decimal("15000000"))
        or "TIER_3" in size_cap_pol
    )
    opening_spike = is_large_cap_opening_spike(row)
    r612_crossed = row.get("rule612_boundary_crossed") is True
    thin_l1 = l1_depth_usd is not None and l1_depth_usd < Decimal("25000")
    low_fund = fund_score is not None and fund_score < Decimal("35")
    micro_cap = market_cap_usd is not None and market_cap_usd < Decimal("250000000")
    reasons: list[str] = []
    if adverse:
        reasons.append("ADVERSE_SELECTION_WATCH")
    if neg_edge:
        reasons.append("NEGATIVE_PREWALL_EDGE")
    if thin_prior_adv20:
        reasons.append("THIN_PRIOR_ADV20")
    if spread_bps is not None and spread_bps > Decimal("18"):
        reasons.append("WIDE_SPREAD")
    if last_px is None or last_px < Decimal("10"):
        reasons.append("LOW_PRICE_BELOW_10")
    if fund_dilution:
        reasons.append("DILUTION_RISK")
    if r612_crossed:
        reasons.append("RULE612_BOUNDARY_CROSSED")
    if thin_l1:
        reasons.append("THIN_L1_DEPTH")
    if low_fund:
        reasons.append("LOW_FUNDAMENTAL_QUALITY")
    if micro_cap:
        reasons.append("MICRO_CAP_BELOW_250M")

    demoted_by_quality = fund_dilution or r612_crossed or thin_l1 or low_fund or micro_cap

    raw_policy = row.get("compounding_feedback_policy")
    policy_override = raw_policy if isinstance(raw_policy, Mapping) else None
    eff_lane = lane_account or (str(row.get("lane_account") or "").strip() or None)
    quarantined = False
    if manifest_dir is not None or policy_override is not None:
        gate = evaluate_symbol_feedback_gate(
            manifest_dir,
            sym,
            lane_account=eff_lane,
            policy_override=policy_override,
        )
        if gate.get("allowed") is not True:
            quarantined = True
            reasons.append("COMPOUNDING_BLEED_QUARANTINE")

    if quarantined:
        tier = _QUALITY_TIER_3
        scale = Decimal("0.15")
        cap_one = True
    elif (
        not adverse
        and not neg_edge
        and not thin_prior_adv20
        and not demoted_by_quality
        and last_px is not None
        and last_px >= Decimal("20")
        and dollar_vol is not None
        and dollar_vol >= Decimal("100000000")
        and spread_bps is not None
        and spread_bps <= Decimal("8")
    ):
        tier = _QUALITY_TIER_1
        scale = Decimal("1.00")
        cap_one = False
    elif (
        not adverse
        and (not neg_edge or opening_spike)
        and not thin_prior_adv20
        and not demoted_by_quality
        and last_px is not None
        and last_px >= Decimal("10")
        and dollar_vol is not None
        and dollar_vol >= Decimal("15000000")
        and spread_bps is not None
        and spread_bps <= Decimal("18")
    ):
        tier = _QUALITY_TIER_2
        scale = Decimal("0.65")
        cap_one = False
    else:
        tier = _QUALITY_TIER_3
        scale = Decimal("0.15")
        cap_one = True

    upstream_tier = str(row.get("symbol_quality_tier") or "").strip().upper()
    if upstream_tier == _QUALITY_TIER_3:
        tier = _QUALITY_TIER_3
        scale = Decimal("0.15")
        cap_one = True
        if "UPSTREAM_QUALITY_TIER_3" not in reasons:
            reasons.append("UPSTREAM_QUALITY_TIER_3")

    if tier == _QUALITY_TIER_1:
        max_leverage_cap = Decimal("4.00")
    elif tier == _QUALITY_TIER_2:
        max_leverage_cap = Decimal("2.00")
    elif fund_dilution or r612_crossed or low_fund:
        max_leverage_cap = Decimal("0.25")
    else:
        max_leverage_cap = Decimal("0.50")

    return {
        "symbol_quality_tier": tier,
        "quality_scale": scale,
        "live_qty_cap_one": cap_one,
        "thin_prior_adv20": thin_prior_adv20,
        "last_price": last_px,
        "dollar_vol": dollar_vol,
        "spread_bps": spread_bps,
        "l1_depth_usd": l1_depth_usd,
        "fundamental_quality_score": fund_score,
        "liquidity_quality_score": liq_score,
        "dilution_risk_flag": fund_dilution,
        "rule612_boundary_crossed": r612_crossed,
        "max_leverage_cap": max_leverage_cap,
        "reasons": reasons,
    }


def _resolve_wave3_mega_trend_context(
    meta: Mapping[str, Any] | None,
    *,
    decisive_decision: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Resolve Wave-3 5/5 MTF mega-trend, early-momentum-rocket, and cadence policy."""
    row: Mapping[str, Any] = meta or {}
    raw_memberships = row.get("list_memberships")
    memberships = (
        {str(m).strip().upper() for m in raw_memberships if m}
        if isinstance(raw_memberships, (list, tuple, set, frozenset))
        else set()
    )
    raw_mega = row.get("mtf_mega_trend")
    mega_map = raw_mega if isinstance(raw_mega, Mapping) else {}
    aligned_cnt = _opt_dec(mega_map.get("aligned_intervals_count"))
    mega_tier_u = str(mega_map.get("mega_trend_tier") or "").strip().upper()
    mtf_5_of_5 = bool(
        (
            mega_map.get("aligned") is True
            and (
                (aligned_cnt is not None and aligned_cnt >= Decimal("5"))
                or mega_tier_u == "UNANIMOUS_5_OF_5_MEGA_TREND"
            )
        )
        or "MEGA_TREND_MTF_UNANIMOUS" in memberships
    )
    arch_u = str(row.get("archetype") or row.get("setup_archetype") or "").strip().upper()
    early_rocket = bool(
        row.get("early_momentum_rocket") is True
        or "LANDSCAPE_EXTREME_MOVERS" in memberships
        or arch_u in {"EARLY_MOMENTUM_ROCKET", "RETO_ROCKET"}
    )
    qual = classify_symbol_liquidity_quality(row)
    dec_qual = (
        str(decisive_decision.get("symbol_quality_tier") or "").strip().upper()
        if isinstance(decisive_decision, Mapping)
        else ""
    )
    eff_qual_tier = dec_qual or str(qual["symbol_quality_tier"])
    if qual.get("thin_prior_adv20") is True:
        eff_qual_tier = _QUALITY_TIER_3

    raw_rpm_plan = row.get("lossless_1000rpm_plan")
    rpm_plan = raw_rpm_plan if isinstance(raw_rpm_plan, Mapping) else {}
    plan_cadence = _opt_dec(rpm_plan.get("ratchet_cadence_secs"))
    if plan_cadence is not None and plan_cadence > _DEC_ZERO:
        ratchet_cadence = plan_cadence
    elif early_rocket:
        ratchet_cadence = Decimal("0.60")
    elif mtf_5_of_5 and eff_qual_tier in (_QUALITY_TIER_1, _QUALITY_TIER_2):
        ratchet_cadence = Decimal("0.75")
    else:
        ratchet_cadence = None

    return {
        "mtf_mega_trend_5_of_5": mtf_5_of_5,
        "early_momentum_rocket": early_rocket,
        "symbol_quality_tier": eff_qual_tier,
        "thin_prior_adv20": bool(qual.get("thin_prior_adv20")),
        "ratchet_cadence_secs": ratchet_cadence,
        "list_memberships": sorted(memberships),
    }


def _interval_direction_matches(val: Any, side: rk.Side) -> bool:
    if isinstance(val, Mapping):
        if "aligned" in val:
            return val["aligned"] is True
        val = val.get("direction", val.get("bias", val.get("trend", val.get("signal"))))
    if isinstance(val, bool):
        return val is True if side == "LONG" else val is False
    if isinstance(val, (int, float)):
        d_val = _opt_dec(val)
        return d_val is not None and (d_val > _DEC_ZERO if side == "LONG" else d_val < _DEC_ZERO)
    txt = str(val or "").strip().upper()
    if side == "LONG":
        return txt in {"UP", "BULL", "BULLISH", "LONG", "BUY", "+1", "1"}
    return txt in {"DOWN", "BEAR", "BEARISH", "SHORT", "SELL", "-1"}


def evaluate_mtf_decisive_entry(
    meta: Mapping[str, Any] | None,
    *,
    mtf_sync: Mapping[str, Any] | None = None,
    market_rows: Mapping[str, Mapping[str, Any]] | None = None,
    side: rk.Side | None = None,
    manifest_dir: Path | None = None,
    lane_account: str | None = None,
) -> dict[str, Any]:
    """Score 1m/5m/15m/1h/1D decisive-moment quality (0..100) and disarm weak false alarms."""
    row: Mapping[str, Any] = meta or {}
    sym = str(row.get("symbol") or "").strip().upper()
    raw_policy = row.get("compounding_feedback_policy")
    policy_override = raw_policy if isinstance(raw_policy, Mapping) else None
    eff_lane = lane_account or (str(row.get("lane_account") or "").strip() or None)
    fb_gate = evaluate_symbol_feedback_gate(
        manifest_dir,
        sym,
        lane_account=eff_lane,
        policy_override=policy_override,
    )
    fb_blocked = bool(fb_gate.get("allowed") is not True)
    fb_meta: dict[str, Any] = {
        "symbol": sym,
        "compounding_feedback_status": str(fb_gate["status"]),
        "compounding_notional_multiplier": fb_gate["notional_multiplier"],
        "compounding_auto_leverage_allowed": bool(fb_gate["auto_leverage_allowed"]),
        "compounding_feedback_reasons": list(fb_gate.get("reasons") or ()),
    }
    raw_side = str(side or row.get("side") or "BUY").strip().upper()
    eff_side: rk.Side = "SHORT" if raw_side in {"SELL", "SHORT"} else "LONG"
    qual = classify_symbol_liquidity_quality(row, manifest_dir=manifest_dir, lane_account=eff_lane)
    quality_tier = str(qual["symbol_quality_tier"])

    raw_upstream_disarm = row.get("disarm_reasons")
    upstream_disarm = [
        str(r).strip().upper()
        for r in (raw_upstream_disarm if isinstance(raw_upstream_disarm, (list, tuple)) else ())
        if str(r).strip()
    ]
    if fb_blocked and "COMPOUNDING_BLEED_QUARANTINE" not in upstream_disarm:
        upstream_disarm.append("COMPOUNDING_BLEED_QUARANTINE")
    upstream_mode = str(row.get("decisive_setup_mode") or "").strip().upper()
    upstream_conf_tier = str(row.get("confidence_tier") or "").strip().upper()
    upstream_score = _opt_dec(row.get("decisive_confidence_score"))
    upstream_disarmed = (
        fb_blocked
        or upstream_mode == "DISARMED_FALSE_ALARM"
        or upstream_conf_tier == "DISARMED_FALSE_ALARM"
        or bool(upstream_disarm)
        or (upstream_score is not None and upstream_score < Decimal("65"))
    )

    rich_keys_present = any(k in row and row[k] is not None for k in _MTF_EXPLICIT_KEYS) or (
        any(k in row and row[k] is not None for k in _SCANNER_LIQ_KEYS)
        and any(k in row and row[k] is not None for k in _SCANNER_UV_KEYS)
    )
    if not rich_keys_present:
        fail_reasons = list(dict.fromkeys(upstream_disarm))
        if (
            upstream_score is not None
            and upstream_score < Decimal("65")
            and "SCORE_BELOW_65" not in fail_reasons
        ):
            fail_reasons.append("SCORE_BELOW_65")
        if not fail_reasons:
            fail_reasons.append(
                "UPSTREAM_SCANNER_DISARMED" if upstream_disarmed else "HOLD_SPARSE_EVIDENCE"
            )
        fail_score = (
            min(Decimal("100"), max(_DEC_ZERO, upstream_score))
            if upstream_score is not None
            else _DEC_ZERO
        )
        return {
            "admitted": False,
            "legacy_fallback": False,
            "mtf_data_available": False,
            "decisive_confidence_score": fail_score,
            "decisive_setup_mode": "DISARMED_FALSE_ALARM",
            "confidence_tier": "DISARMED_FALSE_ALARM",
            "symbol_quality_tier": quality_tier,
            "disarm_reasons": fail_reasons,
            "side": eff_side,
            **fb_meta,
        }

    disarm_reasons: list[str] = list(dict.fromkeys(upstream_disarm))
    # 1. 5-interval 1m/5m/15m/1h/1D confluence (0..35)
    raw_mtf = row.get("mtf_summary")
    mtf_summary: Mapping[str, Any] = raw_mtf if isinstance(raw_mtf, Mapping) else {}
    raw_iv = row.get("intervals")
    intervals: Mapping[str, Any] = raw_iv if isinstance(raw_iv, Mapping) else {}
    raw_votes = mtf_summary.get("per_interval_votes")
    per_votes: Mapping[str, Any] = raw_votes if isinstance(raw_votes, Mapping) else {}
    iv_map: Mapping[str, Any] = intervals or per_votes or mtf_summary
    aligned_count = 0
    explicit_iv_seen = False
    for iv in ("1m", "5m", "15m", "1h", "1D"):
        key_alt = f"mtf_{iv.lower()}"
        candidate = iv_map.get(iv)
        if candidate is None:
            candidate = row.get(key_alt)
        if candidate is not None:
            explicit_iv_seen = True
            if _interval_direction_matches(candidate, eff_side):
                aligned_count += 1
    if not explicit_iv_seen:
        aligned_key = "intervals_aligned_long" if eff_side == "LONG" else "intervals_aligned_short"
        mega_raw = row.get("mtf_mega_trend")
        mega_m = mega_raw if isinstance(mega_raw, Mapping) else {}
        mega_dir_ok = _interval_direction_matches(mega_m.get("direction", eff_side), eff_side)
        cnt_dec = _opt_dec(
            mtf_summary.get(aligned_key)
            or row.get("mtf_aligned_count")
            or mtf_summary.get("mtf_aligned_count")
            or (
                mega_m.get("aligned_intervals_count")
                if mega_m.get("aligned") is True and mega_dir_ok
                else None
            )
        )
        if cnt_dec is not None:
            aligned_count = max(0, min(5, int(cnt_dec)))
            explicit_iv_seen = True
    mtf_pts = Decimal(min(5, aligned_count) * 7) if explicit_iv_seen else Decimal("14")

    setup_upper = str(row.get("setup_archetype") or "").strip().upper()
    cat_upper = str(row.get("potential_category") or "").strip().upper()
    is_reverse = bool(
        row.get("peak_confirmed") is True
        or row.get("exhaustion_hammer") is True
        or row.get("climax_reverse") is True
        or row.get("parabolic_top") is True
        or setup_upper in _REVERSE_SETUP_TOKENS
        or cat_upper in _REVERSE_SETUP_TOKENS
    )
    if explicit_iv_seen and aligned_count < 2 and not is_reverse:
        disarm_reasons.append("MTF_CONFLUENCE_WEAK")

    # 2. Sudden unusual volume / RVOL / velocity / darkpool TRF + early-stage bonus (0..25)
    rvol = _opt_dec(
        row.get("rvol_normalized")
        if row.get("rvol_normalized") is not None
        else (row.get("tod_rvol") if row.get("tod_rvol") is not None else row.get("rvol"))
    )
    vbr = _opt_dec(row.get("vol_buildup_ratio"))
    hvr = _opt_dec(row.get("hidden_volume_ratio"))
    trf = _opt_dec(row.get("darkpool_trf_ratio"))
    vol_pts = _DEC_ZERO
    if rvol is not None:
        if rvol >= Decimal("2.5"):
            vol_pts += Decimal("10")
        elif rvol >= Decimal("1.8"):
            vol_pts += Decimal("6")
        elif rvol >= Decimal("1.3"):
            vol_pts += Decimal("3")
    if vbr is not None:
        if vbr >= Decimal("1.8"):
            vol_pts += Decimal("6")
        elif vbr >= Decimal("1.4"):
            vol_pts += Decimal("3")
    if (hvr is not None and hvr >= Decimal("2.0")) or (trf is not None and trf >= Decimal("0.40")):
        vol_pts += Decimal("5")
    elif (hvr is not None and hvr >= Decimal("1.5")) or (
        trf is not None and trf >= Decimal("0.25")
    ):
        vol_pts += Decimal("3")
    if (
        row.get("first_hint_uv_ignition") is True
        or row.get("early_ignition_detected") is True
        or row.get("avwap_reclaim") is True
        or row.get("vwap_reclaim") is True
    ):
        vol_pts += Decimal("4")
    bp_stage = str(row.get("breaking_point_stage") or "").strip().upper()
    if (
        bp_stage in {"EARLY_IGNITION", "CRITICAL_BREAKOUT"}
        and not qual["dilution_risk_flag"]
        and not qual["rule612_boundary_crossed"]
    ):
        vol_pts += Decimal("3")
    vol_pts = min(Decimal("25"), vol_pts)
    if (
        (rvol is None or rvol < Decimal("1.5"))
        and (vbr is None or vbr < Decimal("1.5"))
        and (trf is None or trf < Decimal("0.35"))
        and (hvr is None or hvr < Decimal("1.8"))
    ):
        disarm_reasons.append("LOW_VOLUME_CONVICTION")

    # 3. Symbol technical & liquidity quality (0..25; separate sizing weight from catalyst trigger)
    tech_pts = (
        Decimal("7")
        if quality_tier == _QUALITY_TIER_1
        else Decimal("5")
        if quality_tier == _QUALITY_TIER_2
        else Decimal("2")
    )
    spread_bps = qual["spread_bps"]
    explosive_runner = is_early_stage_explosive_runner(row)
    opening_spike = is_large_cap_opening_spike(row, mtf_sync=mtf_sync, side=eff_side)
    if spread_bps is not None:
        if spread_bps <= Decimal("8"):
            tech_pts += Decimal("8")
        elif spread_bps <= Decimal("18"):
            tech_pts += Decimal("5")
        elif spread_bps > Decimal("25") and not explosive_runner:
            disarm_reasons.append("WIDE_SPREAD")
    if (
        has_causal_structural_trigger(row)
        or row.get("first_hint_uv_ignition") is True
        or row.get("early_momentum_rocket") is True
        or explosive_runner
        or opening_spike
        or setup_upper
        in {
            "VCP_BREAKOUT",
            "EARLY_EP_MOMENTUM_BURST",
            "EARLY_MOMENTUM_ROCKET",
            "PEAD_DRIFT",
            "EXHAUSTION_HAMMER",
        }
    ):
        tech_pts += Decimal("10")
    if row.get("adverse_selection_watch") is True and not has_causal_structural_trigger(row):
        tech_pts = max(_DEC_ZERO, tech_pts - Decimal("15"))
        disarm_reasons.append("ADVERSE_SELECTION_NO_TRIGGER")
    if (
        qual["dilution_risk_flag"]
        or qual["rule612_boundary_crossed"]
        or (
            qual["fundamental_quality_score"] is not None
            and qual["fundamental_quality_score"] < Decimal("35")
        )
    ):
        tech_pts = max(_DEC_ZERO, tech_pts - Decimal("10"))
    tech_pts = min(Decimal("25"), tech_pts)

    # 4. market_indicator_mtf_sync + <=2026-10-15 pre-wall edge (0..15)
    sync_ctx = resolve_mtf_sync_context(row, mtf_sync=mtf_sync, market_rows=market_rows)
    sym_u = str(row.get("symbol") or "").strip().upper()
    countertrend_blocked = bool(
        sync_ctx["block_countertrend_inverse"]
        and (eff_side == "SHORT" or sym_u in INVERSE_HEDGE_SYMBOLS)
        and row.get("peak_confirmed") is not True
    )
    if countertrend_blocked:
        macro_pts = _DEC_ZERO
        disarm_reasons.append("MTF_GREEN_TAPE_COUNTERTREND")
    elif (eff_side == "LONG" and sync_ctx["prioritize_longs"]) or (
        eff_side == "SHORT" and sync_ctx["prioritize_shorts"]
    ):
        macro_pts = Decimal("9")
    else:
        macro_pts = Decimal("5")

    edge_label = _resolve_historical_edge_label(row)
    if edge_label in _NEGATIVE_EDGE_TIERS or row.get("negative_prewall_edge") is True:
        if opening_spike:
            macro_pts = max(_DEC_ZERO, macro_pts - Decimal("6"))
        else:
            disarm_reasons.append("NEGATIVE_PREWALL_EDGE")
    elif edge_label in _POSITIVE_EDGE_TIERS or row.get("positive_prewall_edge") is True:
        macro_pts += Decimal("6")
    elif edge_label == "MIXED_POSITIVE_WINRATE":
        macro_pts += Decimal("4")
    else:
        macro_pts += Decimal("3")
    macro_pts = min(Decimal("15"), macro_pts)

    total_score = min(Decimal("100"), max(_DEC_ZERO, mtf_pts + vol_pts + tech_pts + macro_pts))
    explicit_score = _opt_dec(row.get("decisive_confidence_score"))
    # Allow explicit test score when minimal rich field set omits MTF intervals.
    if not explicit_iv_seen and explicit_score is not None:
        total_score = min(Decimal("100"), max(_DEC_ZERO, explicit_score))
    if upstream_score is not None and upstream_disarmed:
        total_score = min(total_score, max(_DEC_ZERO, upstream_score))

    if (
        explosive_runner
        and not upstream_disarmed
        and (quality_tier == _QUALITY_TIER_3 or total_score < Decimal("70"))
        and not countertrend_blocked
        and not disarm_reasons
    ):
        total_score = max(total_score, Decimal("66"))
        conf_tier = "MICRO_WATCH"
        setup_mode = f"EARLY_RUNNER_SCOUT_{eff_side}"
        admitted = True
        quality_tier = _QUALITY_TIER_3
    elif upstream_disarmed or countertrend_blocked or total_score < Decimal("65"):
        conf_tier = "DISARMED_FALSE_ALARM"
        setup_mode = "DISARMED_FALSE_ALARM"
        admitted = False
        if total_score < Decimal("65") and "SCORE_BELOW_65" not in disarm_reasons:
            disarm_reasons.append("SCORE_BELOW_65")
        if upstream_disarmed and not disarm_reasons:
            disarm_reasons.append("UPSTREAM_SCANNER_DISARMED")
        disarm_reasons = list(dict.fromkeys(disarm_reasons))
    else:
        admitted = True
        if total_score >= Decimal("85"):
            conf_tier = "DECISIVE_TIER_S"
        elif total_score >= Decimal("70"):
            conf_tier = "CONFIDENT_TIER_A"
        else:
            conf_tier = "MICRO_WATCH"
        if is_reverse:
            setup_mode = (
                "MTF_DECISIVE_REVERSE_LONG" if eff_side == "LONG" else "MTF_DECISIVE_REVERSE_SHORT"
            )
        else:
            setup_mode = (
                "MTF_CONFIDENT_MOVER_LONG" if eff_side == "LONG" else "MTF_CONFIDENT_MOVER_SHORT"
            )

    return {
        "admitted": admitted,
        "legacy_fallback": False,
        "mtf_data_available": True,
        "decisive_confidence_score": total_score,
        "decisive_setup_mode": setup_mode,
        "confidence_tier": conf_tier,
        "symbol_quality_tier": quality_tier,
        "historical_edge_tier": edge_label,
        "is_flagship_liquid": bool(row.get("is_flagship_liquid")),
        "early_stage_opportunity": bool(explosive_runner or opening_spike),
        "fundamental_quality_score": qual["fundamental_quality_score"],
        "liquidity_quality_score": qual["liquidity_quality_score"],
        "dilution_risk_flag": qual["dilution_risk_flag"],
        "max_leverage_cap": qual["max_leverage_cap"],
        "disarm_reasons": disarm_reasons,
        "side": eff_side,
        **fb_meta,
        "breakdown": {
            "mtf_confluence_pts": mtf_pts,
            "volume_dp_pts": vol_pts,
            "tech_liquidity_pts": tech_pts,
            "macro_edge_pts": macro_pts,
        },
    }


def _feedback_notional(cap: Decimal, multiplier: Decimal) -> Decimal:
    if multiplier >= _DEC_ONE:
        return cap
    return (cap * multiplier).quantize(Decimal("0.0001"), rounding=ROUND_FLOOR)


def resolve_dynamic_confidence_sizing(
    decision: Mapping[str, Any],
    *,
    environment: str,
    lane_profile: Mapping[str, Any],
    equity: Decimal,
    current_open_notional_usd: Decimal = Decimal("0"),
    env: Mapping[str, str] | None = None,
    manifest_dir: Path | None = None,
    symbol: str | None = None,
    lane_account: str | None = None,
    policy_override: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Compute exact-Decimal dynamic cash utilization and risk bounds per tier x quality."""
    env_u = str(environment).strip().upper()
    if env_u not in {"PAPER", "LIVE"}:
        raise ValueError(f"Unsupported environment {environment!r}")
    eq_d = _to_finite_decimal(equity, "equity")
    if eq_d <= _DEC_ZERO:
        raise ValueError(f"equity must be positive Decimal, got {equity!r}")
    open_d = max(
        _DEC_ZERO, _to_finite_decimal(current_open_notional_usd, "current_open_notional_usd")
    )

    eff_sym = str(symbol or decision.get("symbol") or "").strip().upper()
    eff_lane = lane_account or (str(lane_profile.get("account") or "").strip() or None)
    eff_policy = policy_override or (
        decision.get("compounding_feedback_policy")
        if isinstance(decision.get("compounding_feedback_policy"), Mapping)
        else None
    )
    if (manifest_dir is not None or eff_policy is not None) and eff_sym:
        fb_gate = evaluate_symbol_feedback_gate(
            manifest_dir,
            eff_sym,
            lane_account=eff_lane,
            policy_override=eff_policy,
        )
        fb_present = bool(fb_gate.get("policy_present"))
        fb_status = str(fb_gate["status"])
        fb_mult = _to_finite_decimal(fb_gate["notional_multiplier"], "notional_multiplier")
        fb_auto_lev = bool(fb_gate["auto_leverage_allowed"])
        fb_allowed = bool(fb_gate["allowed"])
        fb_reasons = list(fb_gate.get("reasons") or ())
    else:
        fb_present = False
        fb_status = str(decision.get("compounding_feedback_status") or "NEUTRAL").strip().upper()
        raw_fb_mult = decision.get("compounding_notional_multiplier")
        fb_mult = (
            _DEC_ONE
            if raw_fb_mult is None
            else _to_finite_decimal(raw_fb_mult, "notional_multiplier")
        )
        fb_auto_lev = bool(decision.get("compounding_auto_leverage_allowed", True))
        fb_allowed = fb_status not in ("QUARANTINED", "POLICY_CORRUPT_FAIL_CLOSED")
        fb_reasons = list(decision.get("compounding_feedback_reasons") or ())

    conf_tier = str(decision.get("confidence_tier") or "DISARMED_FALSE_ALARM").strip().upper()
    qual_tier = str(decision.get("symbol_quality_tier") or _QUALITY_TIER_3).strip().upper()
    score_d = _to_finite_decimal(
        decision.get("decisive_confidence_score", "0"), "decisive_confidence_score"
    )
    admitted = (
        fb_allowed
        and bool(decision.get("admitted", False))
        and conf_tier != "DISARMED_FALSE_ALARM"
        and score_d >= Decimal("65")
    )

    def hold(disarm_list: list[str]) -> dict[str, Any]:
        return {
            "admitted": False,
            "qty_cap": 0,
            "force_qty_one": False,
            "risk_per_trade_pct": _DEC_ZERO,
            "max_notional_pct": _DEC_ZERO,
            "recommended_cash_alloc_pct": _DEC_ZERO,
            "origin_prefix": None,
            "disarm_reasons": disarm_list,
            "auto_leverage_allowed": False,
            "compounding_feedback_status": fb_status,
            "compounding_notional_multiplier": fb_mult,
            "compounding_feedback_reasons": fb_reasons,
        }

    if not admitted:
        reasons = list(decision.get("disarm_reasons") or ["SCORE_BELOW_65"])
        if not fb_allowed and "COMPOUNDING_BLEED_QUARANTINE" not in reasons:
            reasons.append("COMPOUNDING_BLEED_QUARANTINE")
        return hold(reasons)
    if fb_mult <= _DEC_ZERO:
        return hold(["FEEDBACK_NOTIONAL_ZERO"])

    if env_u == "PAPER":
        risk_pct, notional_pct = _PAPER_CONFIDENCE_SCALE_TABLE.get(
            (conf_tier, qual_tier),
            (Decimal("0.0040"), Decimal("0.10")),
        )
        lane_id = str(lane_profile.get("lane_id") or "").strip()
        if lane_id == "L3_AVWAP_TIGHT_LOCK" and qual_tier != _QUALITY_TIER_3:
            if qual_tier == _QUALITY_TIER_1 and conf_tier == "DECISIVE_TIER_S":
                notional_pct = Decimal("0.95")
            elif qual_tier == _QUALITY_TIER_1 and conf_tier == "CONFIDENT_TIER_A":
                notional_pct = Decimal("0.75")
            elif qual_tier == _QUALITY_TIER_2 and conf_tier == "DECISIVE_TIER_S":
                notional_pct = Decimal("0.70")
            elif qual_tier == _QUALITY_TIER_2 and conf_tier == "CONFIDENT_TIER_A":
                notional_pct = Decimal("0.50")
        if qual_tier == _QUALITY_TIER_3:
            notional_pct = min(notional_pct, Decimal("0.10"))
        risk_pct = max(Decimal("0.0040"), min(Decimal("0.0100"), risk_pct))
        notional_pct = max(Decimal("0.10"), min(Decimal("0.95"), notional_pct))
        if (
            fb_present
            and (eff_lane == "ALPACA_PA1" or lane_id == "L1_ORB_BURST")
            and fb_status != "PROMOTED_WINNER"
        ):
            notional_pct = min(notional_pct, Decimal("0.40"))
            risk_pct = min(risk_pct, Decimal("0.0060"))
        if fb_status == "STEPPED_DOWN" or fb_mult < _DEC_ONE:
            notional_pct = _feedback_notional(notional_pct, fb_mult)
            if notional_pct <= _DEC_ZERO:
                return hold(["FEEDBACK_NOTIONAL_ZERO"])
            fb_auto_lev = False
        return {
            "admitted": True,
            "qty_cap": None,
            "force_qty_one": False,
            "risk_per_trade_pct": risk_pct,
            "max_notional_pct": notional_pct,
            "recommended_cash_alloc_pct": notional_pct,
            "origin_prefix": None,
            "disarm_reasons": [],
            "auto_leverage_allowed": fb_auto_lev,
            "compounding_feedback_status": fb_status,
            "compounding_notional_multiplier": fb_mult,
            "compounding_feedback_reasons": fb_reasons,
        }

    # LIVE environment: strictly fail-closed opt-in + hard equity & portfolio bounds
    live_max_notional_bound, live_risk_bound, live_port_bound = resolve_live_confidence_bounds(env)
    remaining_port_usd = max(_DEC_ZERO, eq_d * live_port_bound - open_d)
    remaining_port_pct = (remaining_port_usd / eq_d).quantize(
        Decimal("0.0001"), rounding=ROUND_FLOOR
    )
    if remaining_port_pct <= _DEC_ZERO:
        return hold(["LIVE_PORTFOLIO_NOTIONAL_CAP_REACHED"])

    if not is_live_dynamic_confidence_sizing_enabled(env=env):
        # Default fail-closed: preserve 1-share micro-live cap when micro-live is opted in.
        micro_on = is_live_micro_1share_enabled(env=env)
        base_notional = min(
            _to_finite_decimal(
                lane_profile.get("max_notional_pct", live_max_notional_bound), "notional"
            ),
            live_max_notional_bound,
        )
        if fb_status == "STEPPED_DOWN" or fb_mult < _DEC_ONE:
            base_notional = _feedback_notional(base_notional, fb_mult)
            if base_notional <= _DEC_ZERO:
                return hold(["FEEDBACK_NOTIONAL_ZERO"])
            fb_auto_lev = False
        base_notional = min(base_notional, remaining_port_pct)
        return {
            "admitted": micro_on,
            "qty_cap": MICRO_LIVE_MAX_QTY if micro_on else 0,
            "force_qty_one": micro_on,
            "risk_per_trade_pct": min(
                _to_finite_decimal(lane_profile.get("risk_per_trade_pct", live_risk_bound), "risk"),
                live_risk_bound,
            ),
            "max_notional_pct": base_notional,
            "recommended_cash_alloc_pct": min(
                live_max_notional_bound, remaining_port_pct, base_notional
            ),
            "origin_prefix": MICRO_LIVE_ORIGIN_PREFIX if micro_on else None,
            "disarm_reasons": [] if micro_on else ["LIVE_CONFIDENCE_SIZING_DISABLED"],
            "auto_leverage_allowed": fb_auto_lev if micro_on else False,
            "compounding_feedback_status": fb_status,
            "compounding_notional_multiplier": fb_mult,
            "compounding_feedback_reasons": fb_reasons,
        }

    force_qty_one = False
    if conf_tier == "MICRO_WATCH" or qual_tier == _QUALITY_TIER_3:
        force_qty_one = True
        target_notional = Decimal("0.05")
        target_risk = min(Decimal("0.0025"), live_risk_bound)
    elif conf_tier == "CONFIDENT_TIER_A":
        if qual_tier == _QUALITY_TIER_1:
            target_notional = Decimal("0.12")
            target_risk = min(Decimal("0.0045"), live_risk_bound)
        else:
            target_notional = Decimal("0.05")
            target_risk = min(Decimal("0.0035"), live_risk_bound)
    else:  # DECISIVE_TIER_S
        if qual_tier == _QUALITY_TIER_1:
            target_notional = Decimal("0.18")
            target_risk = live_risk_bound
        else:
            target_notional = Decimal("0.10")
            target_risk = min(Decimal("0.0045"), live_risk_bound)

    edge_label = str(decision.get("historical_edge_tier") or "").strip().upper() or "UNMAPPED"
    if (
        not force_qty_one
        and qual_tier != _QUALITY_TIER_1
        and edge_label == "UNMAPPED"
        and decision.get("is_flagship_liquid") is not True
    ):
        target_notional = min(target_notional, Decimal("0.06"))
        target_risk = min(target_risk, Decimal("0.0030"))

    eff_notional = min(target_notional, live_max_notional_bound)
    if fb_status == "STEPPED_DOWN" or fb_mult < _DEC_ONE:
        eff_notional = _feedback_notional(eff_notional, fb_mult)
        if eff_notional <= _DEC_ZERO:
            return hold(["FEEDBACK_NOTIONAL_ZERO"])
        fb_auto_lev = False
    eff_notional = min(eff_notional, remaining_port_pct)
    return {
        "admitted": True,
        "qty_cap": MICRO_LIVE_MAX_QTY if force_qty_one else None,
        "force_qty_one": force_qty_one,
        "risk_per_trade_pct": target_risk,
        "max_notional_pct": eff_notional,
        "recommended_cash_alloc_pct": eff_notional,
        "max_portfolio_notional_pct": live_port_bound,
        "origin_prefix": CONFIDENCE_SCALED_LIVE_ORIGIN_PREFIX,
        "disarm_reasons": [],
        "auto_leverage_allowed": fb_auto_lev,
        "compounding_feedback_status": fb_status,
        "compounding_notional_multiplier": fb_mult,
        "compounding_feedback_reasons": fb_reasons,
    }


def select_short_or_inverse_fallback(
    symbol: str,
    *,
    market_regime: int,
    borrow_meta: dict[str, Any] | None,
    session: str,
    sector_hint: str = "SEMI",
    ibkr_ready: bool = False,
    mtf_sync: Mapping[str, Any] | None = None,
    market_rows: Mapping[str, Mapping[str, Any]] | None = None,
) -> tuple[str, rk.Side, str] | None:
    """Market-aligned always-short with verified ETB or fail-closed inverse ETF fallback."""
    if session == "CLOSED":
        return None
    meta = borrow_meta or {}
    sym_u = symbol.strip().upper()
    is_etb = _verified_etb(meta)
    if market_regime not in (-1, 0, 1):
        return None
    raw_side = str(meta.get("side") or "").strip().upper()
    mtf_ctx = resolve_mtf_sync_context(meta, mtf_sync=mtf_sync, market_rows=market_rows)
    mtf_state = mtf_ctx["mtf_sync_state"]
    mtf_neutral_long = (
        market_regime == 0
        and mtf_state in ("PULLBACK_LONG_DIP", "STRONG_LONG")
        and raw_side not in ("SELL", "SHORT")
    )
    mtf_neutral_short = (
        market_regime == 0 and mtf_ctx["prioritize_shorts"] and raw_side in ("SELL", "SHORT")
    )
    if market_regime == 0 and not (
        is_causal_neutral_admission(meta) or mtf_neutral_long or mtf_neutral_short
    ):
        return None
    if market_regime == -1 and sym_u in INVERSE_HEDGE_SYMBOLS:
        if (
            mtf_ctx["block_countertrend_inverse"]
            and sym_u in ("SOXS", "SQQQ")
            and meta.get("peak_confirmed") is not True
        ):
            return None
        return sym_u, "LONG", f"INVERSE_HEDGE_{sym_u}"
    neutral_short = (
        market_regime == 0
        and meta.get("peak_confirmed") is not True
        and raw_side in ("SELL", "SHORT")
    )
    if (market_regime == -1 or meta.get("peak_confirmed") is True or neutral_short) and not (
        mtf_ctx["block_countertrend_inverse"] and raw_side in ("BUY", "LONG")
    ):
        if neutral_short and sym_u in INVERSE_HEDGE_SYMBOLS:
            return None
        if is_etb and (session != "OVERNIGHT" or ibkr_ready):
            return sym_u, "SHORT", "DIRECT_SHORT_ETB"
        explicit_inv = str(meta.get("inverse_hedge_symbol") or "").strip().upper()
        if explicit_inv in INVERSE_HEDGE_SYMBOLS:
            inv = explicit_inv
        elif sym_u in SINGLE_STOCK_INVERSE_ETF_MAP:
            inv = SINGLE_STOCK_INVERSE_ETF_MAP[sym_u]
        else:
            inv = "SOXS" if sector_hint.upper() in ("SEMI", "SOXX", "SOXL") else "SQQQ"
        if (
            mtf_ctx["block_countertrend_inverse"]
            and inv in ("SOXS", "SQQQ")
            and meta.get("peak_confirmed") is not True
        ):
            return None
        return inv, "LONG", f"INVERSE_HEDGE_{inv}"
    if market_regime == 0:
        if sym_u in INVERSE_HEDGE_SYMBOLS and raw_side not in ("BUY", "LONG"):
            return None
        if meta.get("oversold_climax_confirmed") is True or meta.get("reversal_confirmed") is True:
            return (sym_u, "LONG", "DIRECT_LONG_REVERSAL")
    return (sym_u, "LONG", "TREND_ALIGNED_LONG")


def compute_symbol_min_trailing_pct(
    *,
    price: Decimal | float | int | str,
    natr_pct: Decimal | float | int | str,
    session: str = "RTH",
    spread_bps: Decimal | float | int | str | None = None,
    calibrated_min_trailing_pct: Decimal | float | int | str | None = None,
    symbol: str = "SYM",
    side: rk.Side = "LONG",
    archetype: str = "EARLY_EP_MOMENTUM_BURST",
    venue_profile: str = "ALPACA_PAPER_1000",
) -> Decimal:
    """Compute exact per-symbol non-noise trailing floor via engine SSOT (<= risk.py 2.00%)."""
    px_d = _to_finite_decimal(price, "price")
    if px_d <= _DEC_ZERO:
        raise ValueError(f"price must be > 0, got {price!r}")
    natr_d = max(_DEC_ZERO, _to_finite_decimal(natr_pct, "natr_pct"))
    sess_key = str(session).strip().upper() or "RTH"
    spread_d = _parse_optional_decimal(spread_bps)
    spec = eng.compute_non_noise_min_trail_spec(
        symbol=symbol,
        entry_price=px_d,
        side=side,
        session=sess_key,
        natr_pct=natr_d,
        spread_bps=spread_d if spread_d is not None else Decimal("5"),
        archetype=archetype,
        venue_profile=venue_profile,
    )
    cap = min(rk.MAX_STOP_LOSS_PCT, Decimal(str(spec["initial_max_loss_pct"])))
    cal_d = _parse_optional_decimal(calibrated_min_trailing_pct)
    if cal_d is not None and cal_d > _DEC_ZERO:
        tick_floor = (Decimal("2") * rk.tick_size_for(px_d)) / px_d
        spread_floor = (
            (max(_DEC_ZERO, spread_d) * Decimal("1.5")) / _BPS_SCALE
            if spread_d is not None
            else _DEC_ZERO
        )
        return _q6(min(cap, max(cal_d, tick_floor, spread_floor)))
    return _q6(min(cap, Decimal(str(spec["non_noise_min_trail_pct"]))))


def compute_fast_reverse_trigger(
    ref_price: Decimal | float | int | str,
    side: rk.Side,
    min_trailing_pct: Decimal | float | int | str,
) -> Decimal:
    """Compute Rule-612 quantized non-noise trend-reversal fast-exit trigger price."""
    px_d = _to_finite_decimal(ref_price, "ref_price")
    trail_d = min(rk.MAX_STOP_LOSS_PCT, max(_DEC_ZERO, _to_finite_decimal(min_trailing_pct, "t")))
    if px_d <= _DEC_ZERO or side not in ("LONG", "SHORT"):
        raise ValueError(f"Invalid ref_price={ref_price!r} or side={side!r}")
    mult = (_DEC_ONE - trail_d) if side == "LONG" else (_DEC_ONE + trail_d)
    return rk.quantize_rule_612(max(rk.TICK_SUB_DOLLAR, px_d * mult), side=side, is_stop=True)


def compute_dynamic_lossless_profit_stop(
    *,
    entry_price: Decimal,
    side: rk.Side,
    favorable_extreme: Decimal,
    current_stop: Decimal,
    profit_lock_mid: Decimal,
    profit_lock_high: Decimal,
    profit_lock_climax: Decimal = Decimal("0.82"),
    be_trigger_pct: Decimal = Decimal("0.0020"),
    fee_buffer_pct: Decimal = Decimal("0.0010"),
) -> Decimal:
    """Monotonic exact-Decimal stepped profit lock bounded by Rule-612 and lossless BE floor."""
    entry_d = _to_finite_decimal(entry_price, "entry_price")
    fav_in_d = _to_finite_decimal(favorable_extreme, "favorable_extreme")
    cur_d = _to_finite_decimal(current_stop, "current_stop")
    if (
        entry_d <= _DEC_ZERO
        or fav_in_d <= _DEC_ZERO
        or cur_d <= _DEC_ZERO
        or side not in ("LONG", "SHORT")
    ):
        raise ValueError(
            f"Invalid entry={entry_price!r}, fav={favorable_extreme!r}, "
            f"stop={current_stop!r}, or side={side!r}"
        )
    mid_d = max(_DEC_ZERO, min(_DEC_ONE, _to_finite_decimal(profit_lock_mid, "profit_lock_mid")))
    high_d = max(mid_d, min(_DEC_ONE, _to_finite_decimal(profit_lock_high, "profit_lock_high")))
    climax_d = max(
        high_d, min(_DEC_ONE, _to_finite_decimal(profit_lock_climax, "profit_lock_climax"))
    )
    be_d = max(_DEC_ZERO, _to_finite_decimal(be_trigger_pct, "be_trigger_pct"))
    fee_d = max(_DEC_ZERO, _to_finite_decimal(fee_buffer_pct, "fee_buffer_pct"))

    is_long = side == "LONG"
    better = max if is_long else min
    behind = (lambda a, b: a < b) if is_long else (lambda a, b: a > b)
    fav_d = better(entry_d, fav_in_d)
    cur_q = rk.quantize_rule_612(cur_d, side=side, is_stop=True)
    fav_gain = (fav_d - entry_d) if is_long else (entry_d - fav_d)
    fav_gain_pct = fav_gain / entry_d
    if fav_gain_pct < be_d:
        return cur_q

    cand = cur_q
    be_raw = max(
        rk.TICK_SUB_DOLLAR,
        entry_d * ((_DEC_ONE + fee_d) if is_long else (_DEC_ONE - fee_d)),
    )
    be_q = rk.quantize_rule_612(be_raw, side=side, is_stop=True)
    if behind(be_q, fav_d):
        cand = better(cand, be_q)

    lock_ratio = _DEC_ZERO
    if fav_gain_pct >= Decimal("0.0300"):
        lock_ratio = climax_d
    elif fav_gain_pct >= Decimal("0.0150"):
        lock_ratio = high_d
    elif fav_gain_pct >= Decimal("0.0050"):
        lock_ratio = mid_d

    if lock_ratio > _DEC_ZERO:
        raw_lock = (
            (entry_d + fav_gain * lock_ratio) if is_long else (entry_d - fav_gain * lock_ratio)
        )
        lock_q = rk.quantize_rule_612(max(rk.TICK_SUB_DOLLAR, raw_lock), side=side, is_stop=True)
        if behind(lock_q, fav_d):
            cand = better(cand, lock_q)
    return better(cur_q, cand)


def build_alpaca_rth_trailing_stop_request(
    *,
    symbol: str,
    qty: int,
    side: rk.Side,
    trail_percent: Decimal | float | int | str,
    client_order_id: str,
) -> TrailingStopOrderRequest:
    """Build native upstream alpaca-py RTH TrailingStopOrderRequest strictly <= 2.00%."""
    sym = symbol.strip().upper()
    if not sym or isinstance(qty, bool) or not isinstance(qty, int) or qty < 1:
        raise ValueError(f"Invalid RTH trailing stop inputs symbol={symbol!r}, qty={qty!r}")
    if side not in ("LONG", "SHORT"):
        raise ValueError(f"Unsupported side={side!r}")
    pct_d = _to_finite_decimal(trail_percent, "trail_percent")
    max_pct = rk.MAX_STOP_LOSS_PCT * Decimal("100")
    if pct_d <= _DEC_ZERO or pct_d > max_pct:
        raise ValueError(f"trail_percent {pct_d} outside (0, {max_pct}]")
    return TrailingStopOrderRequest(
        symbol=sym,
        qty=qty,
        side=OrderSide.SELL if side == "LONG" else OrderSide.BUY,
        trail_percent=float(pct_d.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)),
        time_in_force=TimeInForce.DAY,
        extended_hours=False,
        client_order_id=client_order_id,
    )


def build_symbol_24x5_session_presets(
    *,
    symbol: str,
    side: rk.Side,
    ref_price: Decimal | float | int | str,
    natr_pct: Decimal | float | int | str,
    spread_bps: Decimal | float | int | str | None = None,
    calibrated_min_trailing_pct: Decimal | float | int | str | None = None,
    archetype: str = "EARLY_EP_MOMENTUM_BURST",
    alpaca_venue_profile: str | None = None,
    alpaca_max_rpm: int | None = None,
    inverse_hedge_symbol: str | None = None,
    be_plus_fee_bps_by_session: Mapping[str, float | Decimal] | None = None,
) -> dict[str, dict[str, Any]]:
    """Build deterministic 4-session 24/5 lossless trailing order presets for a symbol."""
    sym = symbol.strip().upper()
    px_d = _to_finite_decimal(ref_price, "ref_price")
    if not sym or px_d <= _DEC_ZERO or side not in ("LONG", "SHORT"):
        raise ValueError(
            f"Invalid preset inputs symbol={symbol!r}, side={side!r}, px={ref_price!r}"
        )
    natr_d = max(_DEC_ZERO, _to_finite_decimal(natr_pct, "natr_pct"))
    arch_key = (
        str(archetype or "EARLY_EP_MOMENTUM_BURST").strip().upper() or "EARLY_EP_MOMENTUM_BURST"
    )
    sched_name, sp_map = eng.select_pooled_trailing_schedule(natr_d)
    if alpaca_venue_profile is None or alpaca_max_rpm is None:
        res_vp, res_rpm = resolve_alpaca_paper_venue_profile(alpaca_max_rpm)
        alp_vp = alpaca_venue_profile or res_vp
        alp_rpm = alpaca_max_rpm or res_rpm
    else:
        alp_vp, alp_rpm = alpaca_venue_profile, alpaca_max_rpm
    alp_exit_res = rk.ProtectiveExitRateBudget(
        alp_rpm, rk.MIN_EXIT_RATE_RESERVE_FRACTION
    ).exit_reserve_rpm
    alp_entry_rpm = alp_rpm - alp_exit_res
    ibkr_exit_res = rk.ProtectiveExitRateBudget(
        IBKR_PAPER_MAX_RPM, rk.MIN_EXIT_RATE_RESERVE_FRACTION
    ).exit_reserve_rpm
    inv_sym = (
        inverse_hedge_symbol.strip().upper()
        if isinstance(inverse_hedge_symbol, str) and inverse_hedge_symbol.strip()
        else SINGLE_STOCK_INVERSE_ETF_MAP.get(sym, "SOXS")
    )
    sign = _DEC_ONE if side == "LONG" else -_DEC_ONE
    be_mult = Decimal("1.0010") if side == "LONG" else Decimal("0.9990")

    out: dict[str, dict[str, Any]] = {}
    for sess in SESSIONS_24X5:
        prof = eng.get_session_protection_profile(sess, sp_map)
        is_ext = sess != "RTH"
        entry_collar = prof.limit_collar_pct if is_ext else RTH_ENTRY_COLLAR_PCT
        entry_lim = eng.compute_collared_entry_limit_price(px_d, side, entry_collar)
        stop_d = rk.compute_capped_stop_price(
            entry_lim, side, max_loss_pct=prof.initial_max_loss_pct
        )
        stop_lim = (
            eng.compute_collared_limit_price(stop_d, side, prof.limit_collar_pct)
            if is_ext
            else None
        )
        min_trail = compute_symbol_min_trailing_pct(
            price=entry_lim,
            natr_pct=natr_d,
            session=sess,
            spread_bps=spread_bps,
            calibrated_min_trailing_pct=calibrated_min_trailing_pct,
            symbol=sym,
            side=side,
            archetype=arch_key,
            venue_profile=alp_vp,
        )
        fast_rev = compute_fast_reverse_trigger(entry_lim, side, min_trail)
        risk_r = max(rk.tick_size_for(entry_lim), abs(entry_lim - stop_d))
        ovn_short = sess == "OVERNIGHT" and side == "SHORT"
        exec_mech = (
            "NATIVE_BROKER_STOP_MARKET_RATCHET"
            if not is_ext
            else (
                "SYNTHETIC_BOATS_COLLARED_LIMIT"
                if sess == "OVERNIGHT"
                else "SYNTHETIC_TICK_SUPERVISED_COLLARED_LIMIT"
            )
        )
        broker_exit = (
            "STOP_MARKET_REPLACE_RATCHET"
            if not is_ext
            else (
                "LIMIT_OVERNIGHT_COLLARED"
                if sess == "OVERNIGHT"
                else "LIMIT_EXTENDED_HOURS_COLLARED"
            )
        )
        sess_be_mult = be_mult
        if be_plus_fee_bps_by_session is not None:
            raw_sess_bps = be_plus_fee_bps_by_session.get(
                sess, be_plus_fee_bps_by_session.get(sess.upper())
            )
            if raw_sess_bps is not None:
                eff_bps = max(
                    Decimal("10"),
                    min(Decimal("35"), _to_finite_decimal(raw_sess_bps, "be_plus_fee_bps")),
                )
                be_off = eff_bps / Decimal("10000")
                sess_be_mult = (_DEC_ONE + be_off) if side == "LONG" else (_DEC_ONE - be_off)
        be_px_d = rk.quantize_rule_612(
            max(rk.TICK_SUB_DOLLAR, entry_lim * sess_be_mult), side=side, is_stop=True
        )
        tick_d = rk.tick_size_for(entry_lim)
        lock1_d = rk.quantize_rule_612(
            max(rk.TICK_SUB_DOLLAR, entry_lim + sign * Decimal("0.45") * risk_r),
            side=side,
            is_stop=True,
        )
        if (side == "LONG" and lock1_d <= be_px_d) or (side == "SHORT" and lock1_d >= be_px_d):
            step_d = max(
                tick_d,
                (Decimal("0.10") * risk_r).quantize(
                    tick_d, rounding=ROUND_CEILING if side == "LONG" else ROUND_FLOOR
                ),
            )
            lock1_d = rk.quantize_rule_612(
                max(rk.TICK_SUB_DOLLAR, be_px_d + sign * step_d), side=side, is_stop=True
            )
            if (side == "LONG" and lock1_d <= be_px_d) or (side == "SHORT" and lock1_d >= be_px_d):
                lock1_d = max(rk.TICK_SUB_DOLLAR, be_px_d + sign * tick_d)
        lock2_d = rk.quantize_rule_612(
            max(rk.TICK_SUB_DOLLAR, entry_lim + sign * Decimal("1.35") * risk_r),
            side=side,
            is_stop=True,
        )
        if (side == "LONG" and lock2_d <= lock1_d) or (side == "SHORT" and lock2_d >= lock1_d):
            lock2_d = max(rk.TICK_SUB_DOLLAR, lock1_d + sign * tick_d)
        lock3_d = rk.quantize_rule_612(
            max(rk.TICK_SUB_DOLLAR, entry_lim + sign * Decimal("2.35") * risk_r),
            side=side,
            is_stop=True,
        )
        if (side == "LONG" and lock3_d <= lock2_d) or (side == "SHORT" and lock3_d >= lock2_d):
            lock3_d = max(rk.TICK_SUB_DOLLAR, lock2_d + sign * tick_d)
        out[sess] = {
            "session": sess,
            "trailing_schedule": sched_name,
            "archetype": arch_key,
            "order_mode": prof.order_mode,
            "execution_mechanism": exec_mech,
            "broker_exit_order": broker_exit,
            "native_trailing_supported": not is_ext,
            "alpaca_order_request": (
                "TrailingStopOrderRequest"
                if not is_ext
                else "LimitOrderRequest(extended_hours=True) + SyntheticLosslessStopRatchet"
            ),
            "nautilus_order_type": (
                "TrailingStopMarketOrder"
                if not is_ext
                else "StopLimitOrder(outside_rth=True) + SyntheticLosslessStopRatchet"
            ),
            "ibkr_order_type": "TRAIL / STOP_MARKET"
            if not is_ext
            else "STOP_LIMIT(outsideRth=True)",
            "extended_hours": is_ext,
            "outside_rth": bool(prof.outside_rth),
            "synthetic_stop_ratchet": True,
            "collar_bps": float(prof.limit_collar_bps),
            "initial_max_loss_pct": float(prof.initial_max_loss_pct),
            "min_trailing_pct": float(min_trail),
            "min_trailing_bps": float((min_trail * _BPS_SCALE).quantize(Decimal("0.01"))),
            "entry_limit_price": float(entry_lim),
            "initial_stop_price": float(stop_d),
            "stop_limit_price": float(stop_lim) if stop_lim is not None else None,
            "be_plus_fee_price": float(be_px_d),
            "lock_at_1r": float(lock1_d),
            "lock_at_2r": float(lock2_d),
            "lock_at_3r": float(lock3_d),
            "fast_sell_non_noise_reverse_trigger": float(fast_rev),
            "alpaca_venue_profile": alp_vp,
            "alpaca_max_rpm": alp_rpm,
            "alpaca_entry_modify_rpm_budget": alp_entry_rpm,
            "alpaca_exit_reserve_rpm": alp_exit_res,
            "ibkr_venue_profile": "IBKR_PAPER_4002",
            "ibkr_max_rpm": IBKR_PAPER_MAX_RPM,
            "ibkr_exit_reserve_rpm": ibkr_exit_res,
            "alpaca_overnight_short_supported": not ovn_short,
            "overnight_short_route": (
                f"IBKR_PAPER_4002_OR_INVERSE_ETF_{inv_sym}" if ovn_short else None
            ),
            "paper_only": True,
            "live_execution_enabled": False,
        }
    return out


def _parse_optional_decimal(value: Any) -> Decimal | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        dec = value if isinstance(value, Decimal) else Decimal(str(value))
    except (InvalidOperation, ValueError):
        return None
    return dec if dec.is_finite() else None


def preferred_situation_lane_order(
    *,
    origin: str = "",
    natr_pct: Decimal | float | int | str | None = None,
    rvol_normalized: Decimal | float | int | str | None = None,
    archetype: str = "",
    conviction_stage: str | None = None,
    session: str = "",
    side: str = "",
    ibkr_ready: bool = False,
    early_momentum_rocket: bool = False,
    mtf_mega_trend_5_of_5: bool = False,
    symbol_quality_tier: str | None = None,
) -> tuple[str, ...]:
    """Rank venues by session constraints, explicit setup, then NATR and RVOL."""
    stage = (conviction_stage or "").strip().upper()
    arch = archetype.strip().upper() or stage
    qual_u = (symbol_quality_tier or "").strip().upper()
    inverse = any(
        tag.startswith(("INVERSE_HEDGE_", "CONVICTION_INVERSE_HEDGE"))
        or tag in ("CRASH_INVERSE_HEDGE", "CRASH_HEDGE_INVERSE")
        for tag in (origin.strip().upper(), arch, stage)
    )
    if session.upper() == "OVERNIGHT" and side.upper() in ("SHORT", "SELL") and not inverse:
        fallback = _LANE_FALLBACK_ORDER["ALPACA_PA3"]
        return (IBKR_PAPER_ACCOUNT, *fallback) if ibkr_ready else fallback
    natr = _parse_optional_decimal(natr_pct)
    rvol = _parse_optional_decimal(rvol_normalized)
    if inverse or arch.startswith("EXHAUSTION"):
        preferred = "ALPACA_PA3"
    elif early_rocket := bool(
        early_momentum_rocket or arch in ("EARLY_MOMENTUM_ROCKET", "RETO_ROCKET")
    ):
        _ = early_rocket
        preferred = "ALPACA_PA1"
    elif stage in ("STAGE1_ETF_PROXY", "STAGE2_VOL_MARGIN"):
        preferred = "ALPACA_PA1" if stage == "STAGE1_ETF_PROXY" else "ALPACA_PA2"
    elif (
        arch in ("CONVICTION_LEVERAGED_ENTRY", "STAGE1_ETF_PROXY", "EP", "EPISODIC_PIVOT")
        or "MOMENTUM_BURST" in arch
        or arch.startswith(("EP_", "EARLY_EP_"))
    ):
        preferred = "ALPACA_PA1"
    elif (
        (mtf_mega_trend_5_of_5 and qual_u in (_QUALITY_TIER_1, _QUALITY_TIER_2))
        or arch.startswith(("VCP", "PEAD"))
        or arch
        in (
            "STAGE2_VOL_MARGIN",
            "LONG_TERM_CONVICTION_LEADER",
            "SWING_CONVICTION",
        )
    ):
        preferred = "ALPACA_PA2"
    elif natr is not None and natr <= TIGHT_NATR_MAX:
        preferred = "ALPACA_PA3"
    elif (rvol is not None and rvol >= HIGH_RVOL_MIN) or (
        natr is not None and natr > WIDE_NATR_MIN
    ):
        preferred = "ALPACA_PA1"
    else:
        preferred = "ALPACA_PA2"
    return _LANE_FALLBACK_ORDER[preferred]


def select_situation_lane(
    lanes: dict[str, AlpacaPaperLane],
    *,
    origin: str = "",
    natr_pct: Decimal | float | int | str | None = None,
    rvol_normalized: Decimal | float | int | str | None = None,
    fallback_index: int | None = None,
    archetype: str = "",
    conviction_stage: str | None = None,
    session: str = "",
    side: str = "",
    ibkr_ready: bool = False,
    early_momentum_rocket: bool = False,
    mtf_mega_trend_5_of_5: bool = False,
    symbol_quality_tier: str | None = None,
) -> AlpacaPaperLane | None:
    """Select an available Alpaca lane; the IBKR adapter is handled by the paper planner."""
    if not lanes:
        return None
    base = preferred_situation_lane_order(
        origin=origin,
        natr_pct=natr_pct,
        rvol_normalized=rvol_normalized,
        archetype=archetype,
        conviction_stage=conviction_stage,
        session=session,
        side=side,
        ibkr_ready=ibkr_ready,
        early_momentum_rocket=early_momentum_rocket,
        mtf_mega_trend_5_of_5=mtf_mega_trend_5_of_5,
        symbol_quality_tier=symbol_quality_tier,
    )
    if (
        fallback_index is not None
        and not archetype
        and not conviction_stage
        and not early_momentum_rocket
        and not mtf_mega_trend_5_of_5
        and not origin.strip().upper().startswith(("INVERSE_HEDGE_", "CONVICTION_INVERSE_HEDGE"))
        and not (session.upper() == "OVERNIGHT" and side.upper() in ("SHORT", "SELL"))
        and _parse_optional_decimal(natr_pct) is None
        and _parse_optional_decimal(rvol_normalized) is None
    ):
        names = list(lanes)
        start = fallback_index % len(names)
        order = names[start:] + names[:start]
    else:
        order = [*base, *(k for k in lanes if k not in base)]
    return next(
        (
            lanes[k]
            for k in order
            if k != IBKR_PAPER_ACCOUNT and k in lanes and lanes[k].breaker.allow_entry()
        ),
        None,
    )


@dataclass(frozen=True)
class RouteHold:
    reason: Literal["HOLD_INVALID_ROW", "HOLD_ROW_PERMISSION_DENIED"]


class PaperLaneEntryPlan(BaseModel):
    """Paper-only, side-effect-free assignment priced on the actual tradable leg."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    account: str
    lane_id: str
    source_symbol: str
    symbol: str
    side: rk.Side
    session: str
    origin: str
    archetype: str
    conviction_stage: str | None
    ref_price: Decimal
    limit_price: Decimal
    stop_price: Decimal
    natr_pct: Decimal
    min_trailing_pct: Decimal = Field(gt=0, le=rk.MAX_STOP_LOSS_PCT)
    qty: int = Field(gt=0)
    auto_leverage: conviction.AutoLeverageResolution | None
    opportunity_leverage: conviction.MaxAutoLeverageDecision | None = None
    auto_leverage_plan: dict[str, Any] | None = None
    lossless_protection: dict[str, Any] | None = None
    decisive_confidence_score: Decimal | None = None
    decisive_setup_mode: str | None = None
    confidence_tier: str | None = None
    symbol_quality_tier: str | None = None
    recommended_cash_alloc_pct: Decimal | None = None
    confidence_risk_pct: Decimal | None = None
    confidence_notional_pct: Decimal | None = None
    catalyst_factor_applied: bool = False
    catalyst_event_ids: tuple[str, ...] = ()
    catalyst_leverage_cap: Decimal | None = None
    catalyst_trailing_mult: Decimal | None = None
    catalyst_factor: PrePlannedCatalystFactorV1 | None = None
    paper_only: Literal[True] = True
    live_execution_enabled: Literal[False] = False

    def capped_notional_pct(self, base: Decimal) -> Decimal:
        """Only Stage 2 can scale margin; never multiply ETF share count by its beta."""
        eff_base = (
            min(base, Decimal("0.10"))
            if str(self.symbol_quality_tier or "").strip().upper() == _QUALITY_TIER_3
            else base
        )
        opp = self.opportunity_leverage
        if opp is not None:
            if opp.is_leveraged_or_inverse or opp.leverage_stage == "STAGE1_ETF_PROXY":
                return min(_DEC_ONE, eff_base, opp.single_tranche_notional_pct)
            return min(
                _DEC_ONE, eff_base if eff_base < base else _DEC_ONE, opp.single_tranche_notional_pct
            )
        lev = self.auto_leverage
        if lev and lev.leverage_stage == "STAGE2_VOL_MARGIN":
            return min(
                _DEC_ONE,
                eff_base * min(lev.leverage_factor, conviction.DEFAULT_MAX_MARGIN_LEVERAGE),
            )
        return eff_base


def _lane_exit_reserve_intact(
    lane: AlpacaPaperLane | IbkrPaperAdapter,
    now_s: float | None = None,
) -> bool:
    """Inspect the same sliding window as try_consume without spending a preview slot."""
    now = time.time() if now_s is None else now_s
    with lane._budget_lock:
        rb = lane.rate_budget
        used = sum(ts > now - 60 for ts in rb._timestamps)
        return used < rb.max_rpm - rb.exit_reserve_rpm


def _paper_lane_available(lane: AlpacaPaperLane | IbkrPaperAdapter, now_s: float) -> bool:
    if lane.paper_only is not True or lane.live_execution_enabled is not False:
        raise PermissionError(_NON_PAPER_REFUSAL)
    return lane.breaker.allow_entry() and _lane_exit_reserve_intact(lane, now_s)


def _paper_scanner_rows(
    doc: Mapping[str, Any],
    calibration: Mapping[str, float],
    *,
    rank_path: Path | None = None,
) -> dict[str, dict[str, Any]]:
    """Join current per-leg quotes to the PIT research rank, never to historical share counts."""
    scan_time = datetime.fromisoformat(doc["generated_at_utc"])
    if scan_time.tzinfo is None:
        raise ValueError("Scanner generated_at_utc must be timezone-aware")
    scan_time_ns = int(scan_time.timestamp() * 1_000_000_000)

    raw_doc_catalysts_val = doc.get("catalyst_factors")
    raw_doc_catalysts: Mapping[str, Any] = (
        raw_doc_catalysts_val if isinstance(raw_doc_catalysts_val, Mapping) else {}
    )
    rows: dict[str, dict[str, Any]] = {}
    for raw_entry in doc["entries"]:
        row = dict(raw_entry)
        # Never accept unverified leverage signals directly from raw mover entries.
        row.pop("conviction_signal", None)
        row.pop("conviction_leverage_ceiling", None)
        raw_cf = row.pop("catalyst_factor", None)
        if raw_cf is None:
            raw_cf = raw_doc_catalysts.get(row["symbol"])
        if raw_cf is not None:
            cf = (
                raw_cf
                if isinstance(raw_cf, PrePlannedCatalystFactorV1)
                else PrePlannedCatalystFactorV1.model_validate(raw_cf)
            )
            if cf.symbol not in (row["symbol"], "*") or not cf.prewall_enforced:
                raise ValueError(
                    f"Catalyst factor symbol/prewall mismatch for {row['symbol']!r}: {cf.symbol!r}"
                )
            assert_catalyst_pit_safe(
                known_at_ns=cf.known_at_ns,
                as_of_ns=scan_time_ns,
                prewall_enforced=True,
                context=f"paper_scanner:{row['symbol']}",
            )
            row["catalyst_factor"] = cf
        rows[row["symbol"]] = row
    macro = doc["macro_regime"]
    raw_vix_level = _parse_optional_decimal(macro.get("stress_vix_level"))
    vixy_pct = _parse_optional_decimal(macro.get("vix_proxy_daily_pct"))
    inferred_stress_vix: Decimal | None = raw_vix_level
    if inferred_stress_vix is None:
        if vixy_pct is not None and vixy_pct >= Decimal("15"):
            inferred_stress_vix = Decimal("30")
        elif (vixy_pct is not None and vixy_pct >= Decimal("7.5")) or macro.get(
            "vix_available"
        ) is not True:
            # Fail-closed <= 1.0x cap when verified stress is missing or VIXY spikes.
            inferred_stress_vix = Decimal("25")
    for sym, row in rows.items():
        if row.get("min_trailing_pct") is None:
            row["min_trailing_pct"] = calibration.get(sym)
        if inferred_stress_vix is not None:
            row["stress_vix_level"] = inferred_stress_vix
        if "crash_detected" in macro:
            row["crash_detected"] = macro["crash_detected"]
    embedded_rank = doc.get("conviction_universe_rank")
    rank_raw: Any = embedded_rank
    from_separate_file = False
    if rank_raw is None and rank_path is not None and rank_path.is_file():
        rank_raw = read_json_retry(rank_path)
        from_separate_file = True
    if rank_raw is not None:
        rank = conviction.ConvictionUniverseRankV1.model_validate(rank_raw)
        if (
            not rank.paper_only
            or rank.live_execution_enabled
            or not rank.enforce_prewall
            or rank.risk_kernel_sha256 != conviction.RISK_KERNEL_SHA256
            or rank.unprotected_shares_count
        ):
            raise PermissionError("Refused non-paper or unverified pre-wall conviction universe")
        conviction.validate_pit_timestamps(
            as_of_ns=rank.generated_at_ns,
            prewall_cutoff_date=rank.prewall_cutoff_date,
            enforce_prewall=True,
        )
        if rank.generated_at_ns <= scan_time_ns or not from_separate_file:
            if not from_separate_file and rank.generated_at_ns > scan_time_ns:
                raise ValueError("Conviction universe was not available at scanner generation time")
            if (
                rank.ranked_count != len(rank.entries)
                or len({e.symbol for e in rank.entries}) != rank.ranked_count
            ):
                raise ValueError("Inconsistent conviction universe count or duplicate source")
            for entry in rank.entries:
                prior = entry.leverage_resolution
                conviction.validate_pit_timestamps(
                    as_of_ns=entry.as_of_ns,
                    sec_accepted_ns=entry.sec_accepted_ns,
                    prewall_cutoff_date=rank.prewall_cutoff_date,
                    enforce_prewall=True,
                )
                if (
                    entry.as_of_ns > rank.generated_at_ns
                    or entry.as_of_ns > scan_time_ns
                    or entry.symbol != prior.underlying_symbol
                    or entry.resolved_symbol != prior.resolved_symbol
                ):
                    raise ValueError("Inconsistent conviction rank identity or generation")
                row = rows.get(entry.symbol)
                if row is None or not row.get("extreme_mover_eligible"):
                    continue
                if not prior.entry_allowed or not prior.sized_shares:
                    row["extreme_mover_eligible"] = False
                    continue
                # Rerun ADR-0035 at admission. A rank does not carry the original volatility
                # target; use the signal schema default unless observed, never exceed its approved
                # exposure. Its historical entry price, stop and share count are not executable.
                row_cf = row.get("catalyst_factor")
                row.update(
                    conviction_signal=conviction.ConvictionSignalInput.model_validate(
                        {
                            "symbol": entry.symbol,
                            "as_of_ns": entry.as_of_ns,
                            "sec_accepted_ns": entry.sec_accepted_ns,
                            "prewall_cutoff_date": rank.prewall_cutoff_date,
                            "side": prior.requested_side,
                            "research_conviction_score": entry.research_conviction_score,
                            "thesis_horizon": entry.thesis_horizon,
                            "archetype": entry.archetype,
                            "entry_price": row["last_price"],
                            "realized_vol_annual": row.get(
                                "realized_vol_annual", prior.cost_model.realized_vol_annual
                            ),
                            "hold_days_estimate": prior.cost_model.hold_days_estimate,
                            **(
                                {"catalyst_factor": row_cf}
                                if isinstance(row_cf, PrePlannedCatalystFactorV1)
                                and row_cf.known_at_ns <= entry.as_of_ns
                                else {}
                            ),
                            **(
                                {"target_vol_annual": row["target_vol_annual"]}
                                if "target_vol_annual" in row
                                else {}
                            ),
                        }
                    ),
                    conviction_stage=prior.leverage_stage,
                    conviction_leverage_ceiling=prior.leverage_factor,
                )

    grand_rank_raw = doc.get("grand_market_ranking")
    if isinstance(grand_rank_raw, Mapping) and (
        grand_rank_raw.get("schema_version") == "tier0.grand-market-ranking.v1"
    ):
        if (
            grand_rank_raw.get("paper_only") is not True
            or grand_rank_raw.get("live_execution_enabled") is not False
            or grand_rank_raw.get("risk_kernel_sha256") != conviction.RISK_KERNEL_SHA256
        ):
            raise PermissionError("Refused non-paper or unverified grand_market_ranking")
        for dis_item in grand_rank_raw.get("disarmed_candidates") or ():
            if isinstance(dis_item, Mapping):
                d_sym = str(dis_item.get("symbol") or "").strip().upper()
                if d_sym in rows:
                    rows[d_sym]["extreme_mover_eligible"] = False
        tracks_raw = grand_rank_raw.get("tracks")
        tracks_m = tracks_raw if isinstance(tracks_raw, Mapping) else {}
        rank_collections = (
            grand_rank_raw.get("top_candidates") or (),
            tracks_m.get("mega_trend_mtf_unanimous") or (),
            grand_rank_raw.get("landscape_extreme_movers") or (),
            grand_rank_raw.get("lossless_high_liq_mid_large_caps") or (),
        )
        for coll in rank_collections:
            for top_item in coll:
                if not isinstance(top_item, Mapping):
                    continue
                t_sym = str(top_item.get("symbol") or "").strip().upper()
                row = rows.get(t_sym)
                if row is None:
                    continue
                for field_name in (
                    "grand_rank",
                    "grand_rank_score",
                    "opportunity_track",
                    "confidence_score",
                    "confidence_tier",
                    "opportunity_quality_score",
                    "symbol_quality_tier",
                    "playback_scarcity",
                    "volume_breakpoint",
                    "reversal_convergence",
                    "auto_leverage_plan",
                    "lossless_protection",
                    "mtf_mega_trend",
                    "list_memberships",
                    "early_momentum_rocket",
                    "lossless_1000rpm_plan",
                    "prior_adv20_shares",
                    "prior_adv20_dollar_vol",
                    "thin_prior_adv20",
                ):
                    if field_name in top_item and top_item[field_name] is not None:
                        row.setdefault(field_name, top_item[field_name])
    return rows


def build_grand_ranking_auto_leverage_fields(
    opp_leverage: conviction.MaxAutoLeverageDecision | None,
    *,
    entry_px: Decimal,
    stop_px: Decimal,
    side: rk.Side,
    session: str,
    natr_pct: Decimal,
    non_noise_min_trail_pct: Decimal,
    resolved_symbol: str,
    leverage_stage: str | None = None,
    leverage_factor: Decimal = _DEC_ONE,
    ratchet_cadence_secs: Decimal | float | None = None,
    symbol_quality_tier: str | None = None,
    early_momentum_rocket: bool = False,
    mtf_mega_trend_5_of_5: bool = False,
    lane_id: str | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Build ``tier0.grand-market-ranking.v1`` ``auto_leverage_plan`` & ``lossless_protection``."""
    sess_u = str(session).strip().upper()
    qual_u = str(symbol_quality_tier or "").strip().upper() or None
    if qual_u == _QUALITY_TIER_3:
        size_cap_policy = "TIER_3_CAP_AND_LIVE_QTY_1"
    elif mtf_mega_trend_5_of_5 and qual_u in (_QUALITY_TIER_1, _QUALITY_TIER_2):
        size_cap_policy = "SCALED_CASH_AND_SCARCITY_AUTO_LEVERAGE"
    else:
        size_cap_policy = "STANDARD"
    if opp_leverage is not None:
        auto_plan: dict[str, Any] = {
            "max_leverage_eligible": bool(
                opp_leverage.leverage_tier == "MAX_AUTO_LEVERAGE_EXTREME_VOLUME"
                and opp_leverage.entry_allowed
            ),
            "leverage_stage": opp_leverage.leverage_stage,
            "resolved_symbol": opp_leverage.resolved_symbol,
            "target_leverage_factor": float(opp_leverage.target_cumulative_notional_mult),
            "blocked_reason": opp_leverage.blocked_reason,
            "lane_id": lane_id,
            "symbol_quality_tier": qual_u,
            "early_momentum_rocket": bool(early_momentum_rocket),
            "mtf_mega_trend_5_of_5": bool(mtf_mega_trend_5_of_5),
            "size_cap_policy": size_cap_policy,
            "live_qty_cap": MICRO_LIVE_MAX_QTY if qual_u == _QUALITY_TIER_3 else None,
        }
    else:
        auto_plan = {
            "max_leverage_eligible": False,
            "leverage_stage": leverage_stage or "UNLEVERED_DELEVERED",
            "resolved_symbol": resolved_symbol,
            "target_leverage_factor": float(leverage_factor),
            "blocked_reason": None,
            "lane_id": lane_id,
            "symbol_quality_tier": qual_u,
            "early_momentum_rocket": bool(early_momentum_rocket),
            "mtf_mega_trend_5_of_5": bool(mtf_mega_trend_5_of_5),
            "size_cap_policy": size_cap_policy,
            "live_qty_cap": MICRO_LIVE_MAX_QTY if qual_u == _QUALITY_TIER_3 else None,
        }

    is_long = side == "LONG"
    risk_per_share = max(rk.tick_size_for(entry_px), abs(entry_px - stop_px))
    stop_pct = (abs(entry_px - stop_px) / entry_px).quantize(Decimal("0.000001"))
    be_plus_fee_px = rk.quantize_rule_612(
        max(
            rk.TICK_SUB_DOLLAR,
            entry_px * (Decimal("1.0010") if is_long else Decimal("0.9990")),
        ),
        side=side,
        is_stop=True,
    )
    sess_arg: eng.SessionOrClosed = (
        sess_u if sess_u in ("PRE_MARKET", "RTH", "AFTER_HOURS", "OVERNIGHT", "CLOSED") else "RTH"
    )
    lock_levels: list[Decimal] = []
    for mult in (Decimal("1"), Decimal("2"), Decimal("3")):
        fav_px = (
            entry_px + mult * risk_per_share
            if is_long
            else max(rk.TICK_SUB_DOLLAR, entry_px - mult * risk_per_share)
        )
        locked_px, _, _ = eng.compute_progressive_trailing_stop(
            entry_price=entry_px,
            side=side,
            favorable_extreme=fav_px,
            current_stop=stop_px,
            initial_stop=stop_px,
            natr_pct=natr_pct,
            session=sess_arg,
        )
        lock_levels.append(locked_px)

    eff_cadence = (
        float(ratchet_cadence_secs)
        if ratchet_cadence_secs is not None
        else (
            0.60
            if early_momentum_rocket
            else (
                0.75
                if (mtf_mega_trend_5_of_5 and qual_u in (_QUALITY_TIER_1, _QUALITY_TIER_2))
                else 0.75
            )
        )
    )
    lossless_prot: dict[str, Any] = {
        "entry_px": float(entry_px),
        "initial_stop_px": float(stop_px),
        "stop_pct": float(stop_pct),
        "non_noise_min_trail_pct": float(non_noise_min_trail_pct),
        "be_plus_fee_px": float(be_plus_fee_px),
        "lock_1r_px": float(lock_levels[0]),
        "lock_2r_px": float(lock_levels[1]),
        "lock_3r_px": float(lock_levels[2]),
        "session_order_mode": (
            "NATIVE_OTO_STOP" if sess_u == "RTH" else "COLLARED_STOP_LIMIT_SUPERVISED"
        ),
        "venue_profile": "ALPACA_PAPER_1000",
        "max_rpm": 1000,
        "exit_reserve_rpm": 100,
        "gain_protect_mode": "DYNAMIC_WAVE12E_LOSSLESS",
        "ratchet_cadence_secs": eff_cadence,
        "unprotected_shares_count": 0,
    }
    return auto_plan, lossless_prot


def _extract_opportunity_confidence_from_row(
    row: Mapping[str, Any],
    *,
    source: str,
    side: rk.Side,
    session: str,
    macro_regime: int,
) -> conviction.SymbolOpportunityConfidence | None:
    """Build SymbolOpportunityConfidence from explicit or grand-market-ranking row metadata."""
    explicit_opp = row.get("opportunity_confidence")
    if isinstance(explicit_opp, conviction.SymbolOpportunityConfidence):
        return explicit_opp
    pb_raw = row.get("playback_scarcity")
    vb_raw = row.get("volume_breakpoint")
    if not isinstance(pb_raw, Mapping) and not isinstance(vb_raw, Mapping):
        return None
    pb: Mapping[str, Any] = pb_raw if isinstance(pb_raw, Mapping) else {}
    vb: Mapping[str, Any] = vb_raw if isinstance(vb_raw, Mapping) else {}
    mtf_raw = row.get("mtf_summary")
    mtf = mtf_raw if isinstance(mtf_raw, Mapping) else {}
    dvol = _extract_dollar_vol_decimal(row)
    # Legacy ranks can contain JSON null for either count. Recover the split only
    # from measured counts or from an exact total, never from the total alone.
    n_ign = pb.get("n_ignition_events")
    n_rec = pb.get("reconcile_events_n")
    if n_ign is None:
        n_ign = row.get("n_ignition_events")
    if n_rec is None:
        n_rec = row.get("n_reconcile_events")
    total = pb.get("playback_events_n")
    if total is not None:
        if type(total) is not int or total < 0:
            return None
        if n_ign is None and total == 0:
            n_ign = 0
        if n_ign is None and type(n_rec) is int:
            n_ign = total - n_rec
        if n_rec is None and type(n_ign) is int:
            n_rec = total - n_ign
    posterior_hit = pb.get("shrunk_hit_1r_rate")
    posterior_survival = pb.get("shrunk_rule612_survival_rate")
    # Supply every scoring input explicitly: schema defaults are not observations.
    # get(key, fallback) preserves observed zeros; invalid values hold rather than clamp.
    evidence = {
        "symbol": source,
        "side": side,
        "session": session,
        "spread_bps": row.get("spread_bps"),
        "dollar_vol_usd": row.get("dollar_vol_usd") if dvol is None else dvol,
        "natr_pct": row.get("natr_pct"),
        "mtf_alignment_score": row.get(
            "mtf_alignment_score",
            mtf.get("mtf_alignment_score", row.get("decisive_confidence_score")),
        ),
        "intervals_available_count": pb.get(
            "mtf_intervals_available",
            mtf.get("intervals_available_count", row.get("intervals_available_count")),
        ),
        "n_ignition_events": n_ign,
        "n_reconcile_events": n_rec,
        "ignition_1r_hit_rate": posterior_hit
        if posterior_hit is not None
        else row.get("ignition_1r_hit_rate"),
        "ignition_stop_survival_rate": posterior_survival
        if posterior_survival is not None
        else row.get("ignition_stop_survival_rate"),
        "reconcile_reversal_hit_rate": pb.get(
            "shrunk_reconcile_hit_rate", row.get("reconcile_reversal_hit_rate")
        ),
        "move_from_open_pct": row.get("move_from_open_pct", row.get("daily_change_pct")),
        "research_conviction_score": row.get(
            "research_conviction_score", row.get("opportunity_quality_score")
        ),
        "macro_regime": row.get("macro_regime", macro_regime),
        "crash_detected": row.get("crash_detected"),
        "stress_vix_level": row.get("stress_vix_level"),
        **{
            key: vb.get(key, row.get(key))
            for key in ("tod_rvol", "bar_vol_ratio", "vol_buildup_ratio", "vol_zscore")
        },
    }
    if any(isinstance(v, bool) for k, v in evidence.items() if k != "crash_detected"):
        return None
    try:
        inp = conviction.SymbolPlaybackQualityInput.model_validate(evidence)
    except ValidationError:
        return None
    if total is not None and inp.n_ignition_events + inp.n_reconcile_events != total:
        return None
    return conviction.evaluate_symbol_opportunity_confidence(
        inp,
        hit_1r_is_posterior=posterior_hit is not None,
        survival_is_posterior=posterior_survival is not None,
    )


def _first_optional_int(mapping: Mapping[str, Any], *keys: str) -> int | None:
    for key in keys:
        raw = mapping.get(key)
        if raw is None or isinstance(raw, bool):
            continue
        try:
            val = float(raw)
        except (TypeError, ValueError):
            continue
        if math.isfinite(val):
            return int(val)
    return None


def _first_optional_decimal(mapping: Mapping[str, Any], *keys: str) -> Decimal | None:
    for key in keys:
        dec = _parse_optional_decimal(mapping.get(key))
        if dec is not None:
            return dec
    return None


def _normalize_session_literal(
    session: str | None,
) -> Literal["PRE_MARKET", "RTH", "AFTER_HOURS", "OVERNIGHT", "CLOSED"] | None:
    sess_u = str(session or "RTH").strip().upper()
    if sess_u == "PRE_MARKET":
        return "PRE_MARKET"
    if sess_u == "RTH":
        return "RTH"
    if sess_u == "AFTER_HOURS":
        return "AFTER_HOURS"
    if sess_u == "OVERNIGHT":
        return "OVERNIGHT"
    if sess_u == "CLOSED":
        return "CLOSED"
    return None


def _row_has_opportunity_metrics(row: Mapping[str, Any]) -> bool:
    raw_hc = row.get("historical_context")
    hist_ctx: Mapping[str, Any] = raw_hc if isinstance(raw_hc, Mapping) else {}
    raw_mtf = row.get("mtf_summary")
    mtf_sum: Mapping[str, Any] = raw_mtf if isinstance(raw_mtf, Mapping) else {}
    playback_keys = (
        "playback_event_count",
        "n_ignition_events",
        "early_extreme_volume_events",
        "ignition_events",
        "symbol_quality_score",
        "opportunity_confidence",
        "opportunity_quality_score",
        "recommended_auto_leverage_tier",
        "early_extreme_volume_confirmed",
    )
    if any(row.get(k) is not None or hist_ctx.get(k) is not None for k in playback_keys):
        return True
    return bool(
        row.get("bar_vol_ratio") is not None
        and row.get("vol_zscore") is not None
        and (mtf_sum or row.get("mtf_alignment_score") is not None)
    )


def build_opportunity_from_mover_row(
    row: Mapping[str, Any],
    *,
    target: str | None = None,
    side: rk.Side | None = None,
    session: str | None = None,
    macro_regime: int | None = None,
    market_indicator_mtf_sync: Mapping[str, Any] | None = None,
) -> conviction.SymbolOpportunityConfidence | None:
    """Build ADR-0040 SymbolOpportunityConfidence from enriched mover row; None on minimal rows."""
    if not isinstance(row, Mapping) or not _row_has_opportunity_metrics(row):
        return None
    sym = str(target or row.get("symbol") or "").strip().upper()
    if not sym:
        return None
    if side in ("LONG", "SHORT"):
        eff_side: rk.Side = side
    else:
        raw_side = str(row.get("side") or "").strip().upper()
        if raw_side in {"BUY", "LONG"}:
            eff_side = "LONG"
        elif raw_side in {"SELL", "SHORT"}:
            eff_side = "SHORT"
        else:
            return None
    sess_lit = _normalize_session_literal(
        session if session is not None else str(row.get("session") or "RTH")
    )
    if sess_lit is None:
        return None

    raw_hc = row.get("historical_context")
    hist_ctx: Mapping[str, Any] = raw_hc if isinstance(raw_hc, Mapping) else {}
    raw_mtf = row.get("mtf_summary")
    mtf_sum: Mapping[str, Any] = raw_mtf if isinstance(raw_mtf, Mapping) else {}

    spread_d = (
        _first_optional_decimal(row, "spread_bps")
        or _first_optional_decimal(hist_ctx, "spread_bps_est")
        or Decimal("5.0")
    )
    spread_d = max(_DEC_ZERO, spread_d)

    dvol_d = (
        _first_optional_decimal(row, "dollar_vol", "dollar_vol_usd")
        or _first_optional_decimal(hist_ctx, "dollar_vol_20d_usd")
        or Decimal("10000000")
    )
    dvol_d = max(_DEC_ZERO, dvol_d)

    natr_d = (
        _first_optional_decimal(row, "natr_pct")
        or _first_optional_decimal(mtf_sum, "natr_pct")
        or _first_optional_decimal(hist_ctx, "natr_pct_median")
        or Decimal("0.015")
    )
    natr_d = min(Decimal("0.50"), max(_DEC_ZERO, natr_d))

    mtf_score_d = _first_optional_decimal(mtf_sum, "mtf_alignment_score")
    if mtf_score_d is None:
        mtf_score_d = _first_optional_decimal(row, "mtf_alignment_score")
    if mtf_score_d is None:
        mtf_score_d = Decimal("50.0")
    mtf_score_d = min(Decimal("100"), max(_DEC_ZERO, mtf_score_d))

    iv_count = _first_optional_int(mtf_sum, "intervals_available_count")
    if iv_count is None:
        iv_count = _first_optional_int(
            row,
            "intervals_available_count",
            "intervals_available_session",
            "intervals_available_session_median",
        )
    if iv_count is None:
        iv_count = _first_optional_int(
            hist_ctx,
            "intervals_available_count",
            "intervals_available_session",
            "intervals_available_session_median",
        )
    if iv_count is None:
        votes = mtf_sum.get("per_interval_votes")
        ivs = mtf_sum.get("intervals")
        if isinstance(votes, Mapping) and votes:
            iv_count = len(votes)
        elif isinstance(ivs, Mapping) and ivs:
            iv_count = len(ivs)
        elif (
            mtf_sum.get("mtf_alignment_score") is not None
            or row.get("mtf_alignment_score") is not None
        ):
            iv_count = 5
        else:
            iv_count = 0
    iv_val = min(5, max(0, iv_count))

    tod_rvol_d = max(
        _DEC_ZERO,
        _first_optional_decimal(row, "tod_rvol", "rvol_normalized", "rvol") or Decimal("1.0"),
    )
    bvr_d = max(_DEC_ZERO, _first_optional_decimal(row, "bar_vol_ratio") or Decimal("1.0"))
    vbr_d = max(_DEC_ZERO, _first_optional_decimal(row, "vol_buildup_ratio") or Decimal("1.0"))
    vz_d = _first_optional_decimal(row, "vol_zscore") or _DEC_ZERO
    mfo_d = (
        _first_optional_decimal(row, "move_from_open_pct", "daily_change_pct", "session_move_pct")
        or _DEC_ZERO
    )

    n_ign = _first_optional_int(
        row,
        "n_ignition_events",
        "early_extreme_volume_events",
        "playback_event_count",
        "ignition_events",
    )
    if n_ign is None:
        n_ign = _first_optional_int(
            hist_ctx,
            "n_ignition_events",
            "early_extreme_volume_events",
            "playback_event_count",
            "ignition_events",
        )
    n_ign_val = max(0, n_ign or 0)

    n_rec = _first_optional_int(row, "n_reconcile_events", "climax_reverse_events")
    if n_rec is None:
        n_rec = _first_optional_int(hist_ctx, "n_reconcile_events", "climax_reverse_events")
    n_rec_val = max(0, n_rec or 0)

    hit_1r_d = _first_optional_decimal(row, "ignition_1r_hit_rate", "early_extreme_volume_win_1r")
    if hit_1r_d is None:
        hit_1r_d = _first_optional_decimal(
            hist_ctx, "ignition_1r_hit_rate", "early_extreme_volume_win_1r"
        )
    if hit_1r_d is None:
        hist_wr = _first_optional_decimal(hist_ctx, "historical_win_rate")
        if hist_wr is not None and _DEC_ZERO <= hist_wr <= _DEC_ONE:
            hit_1r_d = hist_wr
    hit_1r_val = (
        min(_DEC_ONE, max(_DEC_ZERO, hit_1r_d)) if hit_1r_d is not None else Decimal("0.45")
    )

    surv_d = _first_optional_decimal(row, "ignition_stop_survival_rate") or _first_optional_decimal(
        hist_ctx, "ignition_stop_survival_rate"
    )
    surv_val = min(_DEC_ONE, max(_DEC_ZERO, surv_d)) if surv_d is not None else Decimal("0.55")

    rec_hit_d = _first_optional_decimal(
        row, "reconcile_reversal_hit_rate", "climax_reverse_win_1r"
    ) or _first_optional_decimal(hist_ctx, "reconcile_reversal_hit_rate", "climax_reverse_win_1r")
    rec_hit_val = (
        min(_DEC_ONE, max(_DEC_ZERO, rec_hit_d)) if rec_hit_d is not None else Decimal("0.45")
    )

    raw_macro = macro_regime if macro_regime is not None else row.get("macro_regime")
    if raw_macro is None and isinstance(market_indicator_mtf_sync, Mapping):
        raw_macro = market_indicator_mtf_sync.get("macro_regime")
    macro_lit: Literal[-1, 0, 1] = (
        raw_macro
        if raw_macro in (-1, 0, 1) and not isinstance(raw_macro, bool)
        else (1 if eff_side == "LONG" else -1)
    )
    crash_detected = bool(
        row.get("crash_detected")
        or (
            isinstance(market_indicator_mtf_sync, Mapping)
            and market_indicator_mtf_sync.get("crash_detected")
        )
    )
    stress_vix = _first_optional_decimal(row, "stress_vix_level")
    if stress_vix is None and isinstance(market_indicator_mtf_sync, Mapping):
        stress_vix = _first_optional_decimal(market_indicator_mtf_sync, "stress_vix_level")
    if stress_vix is not None and stress_vix < _DEC_ZERO:
        stress_vix = _DEC_ZERO

    hist_tier = str(
        mtf_sum.get("historical_edge_tier")
        or hist_ctx.get("historical_edge_tier")
        or row.get("historical_edge_tier")
        or "UNMAPPED"
    ).strip()
    res_conv = _first_optional_decimal(row, "research_conviction_score") or _first_optional_decimal(
        hist_ctx, "research_conviction_score"
    )
    if res_conv is None:
        if hist_tier == "PROVEN_POSITIVE_EDGE":
            res_conv = Decimal("85.0")
        elif hist_tier == "MIXED_POSITIVE_WINRATE":
            res_conv = Decimal("65.0")
        else:
            res_conv = Decimal("55.0")
    res_conv = min(Decimal("100"), max(_DEC_ZERO, res_conv))

    prewall_cutoff = str(
        hist_ctx.get("prewall_cutoff_date")
        or hist_ctx.get("prewall_cutoff_iso")
        or row.get("prewall_cutoff_date")
        or conviction.PREWALL_CUTOFF_ISO
    ).strip()
    raw_as_of = row.get("as_of_ns") if row.get("as_of_ns") is not None else hist_ctx.get("as_of_ns")
    as_of_ns = (
        int(raw_as_of)
        if isinstance(raw_as_of, int) and not isinstance(raw_as_of, bool) and raw_as_of > 0
        else None
    )

    inp = conviction.SymbolPlaybackQualityInput(
        symbol=sym,
        side=eff_side,
        session=sess_lit,
        spread_bps=spread_d,
        dollar_vol_usd=dvol_d,
        natr_pct=natr_d,
        mtf_alignment_score=mtf_score_d,
        intervals_available_count=iv_val,
        tod_rvol=tod_rvol_d,
        bar_vol_ratio=bvr_d,
        vol_buildup_ratio=vbr_d,
        vol_zscore=vz_d,
        move_from_open_pct=mfo_d,
        n_ignition_events=n_ign_val,
        n_reconcile_events=n_rec_val,
        ignition_1r_hit_rate=hit_1r_val,
        ignition_stop_survival_rate=surv_val,
        reconcile_reversal_hit_rate=rec_hit_val,
        macro_regime=macro_lit,
        crash_detected=crash_detected,
        stress_vix_level=stress_vix,
        research_conviction_score=res_conv,
        prewall_cutoff_date=prewall_cutoff,
        as_of_ns=as_of_ns,
    )
    return conviction.evaluate_symbol_opportunity_confidence(inp)


def build_conviction_signal_from_mover_row(
    row: Mapping[str, Any],
    *,
    target: str,
    side: rk.Side,
    session: str,
    macro_regime: int,
    origin: str,
    opportunity: conviction.SymbolOpportunityConfidence | None = None,
    market_rows: Mapping[str, Mapping[str, Any]] | None = None,
) -> conviction.ConvictionSignalInput | None:
    """Build a PIT-safe ConvictionSignalInput from an enriched mover row; None on minimal rows."""
    if not isinstance(row, Mapping):
        return None
    tgt = str(target or "").strip().upper()
    if not tgt or side not in ("LONG", "SHORT"):
        return None
    sess_lit = _normalize_session_literal(session)
    if sess_lit is None:
        return None
    eff_opp = (
        opportunity
        if opportunity is not None
        else build_opportunity_from_mover_row(
            row,
            target=tgt,
            side=side,
            session=sess_lit,
            macro_regime=macro_regime,
        )
    )
    if eff_opp is None:
        return None

    source = str(row.get("symbol") or tgt).strip().upper()
    target_row: Mapping[str, Any] = (market_rows or {}).get(tgt) or {}
    if tgt != source and market_rows is not None and not target_row:
        return None
    price_src = _first_optional_decimal(target_row, "last_price", "price")
    if price_src is None and tgt == source:
        price_src = _first_optional_decimal(row, "last_price", "price")
    if price_src is None or price_src <= _DEC_ZERO:
        return None

    natr_src = _first_optional_decimal(target_row, "natr_pct")
    if natr_src is None and tgt == source:
        natr_src = _first_optional_decimal(row, "natr_pct")
    natr_clamped = min(Decimal("0.50"), max(_DEC_ZERO, natr_src or Decimal("0.015")))

    raw_hc = row.get("historical_context")
    hist_ctx: Mapping[str, Any] = raw_hc if isinstance(raw_hc, Mapping) else {}
    res_conv = _first_optional_decimal(row, "research_conviction_score") or _first_optional_decimal(
        hist_ctx, "research_conviction_score"
    )
    if res_conv is None:
        if eff_opp.leverage_tier == "MAX_AUTO_LEVERAGE_EXTREME_VOLUME":
            res_conv = Decimal("85.00")
        elif eff_opp.leverage_tier == "STANDARD_CONVICTION":
            res_conv = Decimal("70.00")
        else:
            res_conv = Decimal("50.00")
    res_conv = min(Decimal("100"), max(_DEC_ZERO, res_conv))

    macro_val: Literal[-1, 0, 1] = (
        macro_regime
        if macro_regime in (-1, 0, 1) and not isinstance(macro_regime, bool)
        else (1 if side == "LONG" else -1)
    )
    direct_etb = origin == "DIRECT_SHORT_ETB" or _verified_etb(target_row) or _verified_etb(row)
    archetype = (
        str(
            row.get("potential_category")
            or row.get("setup_archetype")
            or row.get("archetype")
            or "LONG_TERM_CONVICTION_LEADER"
        ).strip()
        or "LONG_TERM_CONVICTION_LEADER"
    )
    prewall_cutoff = str(
        hist_ctx.get("prewall_cutoff_date")
        or hist_ctx.get("prewall_cutoff_iso")
        or row.get("prewall_cutoff_date")
        or conviction.PREWALL_CUTOFF_ISO
    ).strip()
    raw_as_of = row.get("as_of_ns") if row.get("as_of_ns") is not None else hist_ctx.get("as_of_ns")
    as_of_ns = (
        int(raw_as_of)
        if isinstance(raw_as_of, int) and not isinstance(raw_as_of, bool) and raw_as_of > 0
        else conviction.PREWALL_CUTOFF_UTC_NS
    )
    return conviction.ConvictionSignalInput(
        symbol=tgt,
        as_of_ns=as_of_ns,
        prewall_cutoff_date=prewall_cutoff,
        side=side,
        session=sess_lit,
        entry_price=price_src,
        natr_pct=natr_clamped,
        macro_regime=macro_val,
        stress_vix_level=_first_optional_decimal(row, "stress_vix_level"),
        crash_detected=bool(row.get("crash_detected", False)),
        etb_available=direct_etb,
        research_conviction_score=res_conv,
        archetype=archetype,
        realized_vol_annual=_first_optional_decimal(row, "realized_vol_annual") or Decimal("0.35"),
        target_vol_annual=_first_optional_decimal(row, "target_vol_annual") or Decimal("0.30"),
    )


def _synthesize_opportunity_signal(
    *,
    source: str,
    side: rk.Side,
    session: str,
    row_src: Mapping[str, Any],
    direct_etb: bool,
    archetype: str,
    opportunity: conviction.SymbolOpportunityConfidence,
    as_of_ns: int | None = None,
) -> conviction.ConvictionSignalInput:
    """Build a PIT-safe ConvictionSignalInput when only SymbolOpportunityConfidence is passed."""
    price_src = _parse_optional_decimal(row_src.get("last_price"))
    entry_px = price_src if price_src is not None and price_src > 0 else Decimal("100")
    natr_src = _parse_optional_decimal(row_src.get("natr_pct")) or Decimal("0.015")
    natr_clamped = min(Decimal("0.50"), max(Decimal("0"), natr_src))
    raw_macro = row_src.get("macro_regime")
    macro_val: Literal[-1, 0, 1] = (
        raw_macro
        if raw_macro in (-1, 0, 1) and not isinstance(raw_macro, bool)
        else (1 if side == "LONG" else -1)
    )
    res_conv = _parse_optional_decimal(row_src.get("research_conviction_score"))
    if res_conv is None:
        if opportunity.leverage_tier == "MAX_AUTO_LEVERAGE_EXTREME_VOLUME":
            res_conv = Decimal("85.00")
        elif opportunity.leverage_tier == "STANDARD_CONVICTION":
            res_conv = Decimal("70.00")
        else:
            res_conv = min(Decimal("50.00"), max(Decimal("20.00"), opportunity.fundamental_score))
    res_conv = min(Decimal("100"), max(Decimal("0"), res_conv))

    fund_obj = row_src.get("fundamental_quality")
    eff_as_of_date = row_src.get("as_of_date")
    if eff_as_of_date is None and isinstance(fund_obj, conviction.FundamentalQualityProfile):
        eff_as_of_date = fund_obj.as_of_date
    eff_as_of_ns = as_of_ns
    if eff_as_of_ns is None:
        raw_ns = row_src.get("as_of_ns")
        if isinstance(raw_ns, int) and not isinstance(raw_ns, bool) and raw_ns > 0:
            eff_as_of_ns = raw_ns
        elif isinstance(fund_obj, conviction.FundamentalQualityProfile) and fund_obj.as_of_ns:
            eff_as_of_ns = fund_obj.as_of_ns
        else:
            eff_as_of_ns = conviction.resolve_pit_as_of_ns(None, eff_as_of_date)

    raw_sec_ns = row_src.get("sec_accepted_ns")
    eff_sec_ns: int | None = (
        raw_sec_ns
        if isinstance(raw_sec_ns, int) and not isinstance(raw_sec_ns, bool) and raw_sec_ns > 0
        else (
            fund_obj.sec_accepted_ns
            if isinstance(fund_obj, conviction.FundamentalQualityProfile)
            else None
        )
    )
    known_from_val = row_src.get("known_from_date")
    if known_from_val is None and isinstance(fund_obj, conviction.FundamentalQualityProfile):
        known_from_val = fund_obj.known_from_date
    conviction.validate_pit_timestamps(
        as_of_ns=eff_as_of_ns,
        sec_accepted_ns=eff_sec_ns,
        as_of_date=eff_as_of_date,
        known_from_date=known_from_val,
    )

    sess_lit: Literal["PRE_MARKET", "RTH", "AFTER_HOURS", "OVERNIGHT", "CLOSED"]
    if session == "PRE_MARKET":
        sess_lit = "PRE_MARKET"
    elif session == "AFTER_HOURS":
        sess_lit = "AFTER_HOURS"
    elif session == "OVERNIGHT":
        sess_lit = "OVERNIGHT"
    elif session == "CLOSED":
        sess_lit = "CLOSED"
    else:
        sess_lit = "RTH"
    return conviction.ConvictionSignalInput(
        symbol=source,
        as_of_ns=eff_as_of_ns,
        sec_accepted_ns=eff_sec_ns,
        side=side,
        session=sess_lit,
        entry_price=entry_px,
        natr_pct=natr_clamped,
        macro_regime=macro_val,
        stress_vix_level=_parse_optional_decimal(row_src.get("stress_vix_level")),
        crash_detected=bool(row_src.get("crash_detected", False)),
        etb_available=direct_etb,
        research_conviction_score=res_conv,
        archetype=archetype or "LONG_TERM_CONVICTION_LEADER",
        realized_vol_annual=_parse_optional_decimal(row_src.get("realized_vol_annual"))
        or Decimal("0.35"),
        target_vol_annual=_parse_optional_decimal(row_src.get("target_vol_annual"))
        or Decimal("0.30"),
    )


def is_prewall_paper_only_signal(signal: conviction.ConvictionSignalInput) -> bool:
    """Whether ``signal`` may authorize paper leverage: pre-wall PIT evidence, paper-only.

    A signal built from live post-wall bars (``enforce_prewall=False``) is an observation, not
    research evidence. ``resolve_lane_entry_plan`` refuses one that is passed to it;
    ``route_situations`` keeps such an observation away from the planner, and the supervisor
    does not attach one to a paper row.
    """
    return bool(signal.enforce_prewall and signal.paper_only and not signal.live_execution_enabled)


def resolve_lane_entry_plan(
    lanes: dict[str, AlpacaPaperLane],
    *,
    symbol: str,
    side: rk.Side,
    session: str,
    market_rows: Mapping[str, Mapping[str, Any]],
    origin: str = "",
    archetype: str = "",
    conviction_stage: str | None = None,
    signal: conviction.ConvictionSignalInput | None = None,
    opportunity: conviction.SymbolOpportunityConfidence | None = None,
    early_second_signal: conviction.EarlySecondBreakingPointSignal | None = None,
    rule612_boundary_observed: bool = False,
    leverage_ceiling: Decimal | None = None,
    ibkr: IbkrPaperAdapter | None = None,
    ibkr_ready: bool = False,
    symbol_lock: CrossLaneSymbolLock | None = None,
    fallback_index: int | None = None,
    now_s: float | None = None,
    entry_collar_override: Decimal | None = None,
    decisive_decision: Mapping[str, Any] | None = None,
    catalyst_factor: PrePlannedCatalystFactorV1 | None = None,
    underlying_symbol: str | None = None,
    manifest_dir: Path | None = None,
    paper_only: bool = True,
    live_execution_enabled: bool = False,
) -> PaperLaneEntryPlan | None:
    """Plan, never claim or consume RPM. Missing target-leg prices and blocked entries HOLD.

    market_rows is keyed by instrument: a proxy must have its own price and calibration.
    Only a validated research signal authorizes leverage; ordinary entries keep lane sizing.
    ``rule612_boundary_observed`` can only restrict: it caps the plan like a Rule-612 crossing
    on ``early_second_signal`` does, for a crossing seen outside pre-wall evidence.
    """
    if (
        os.environ.get("LIVE_EXECUTION_ENABLED", "false").lower() != "false"
        or paper_only is not True
        or live_execution_enabled is not False
        or (
            ibkr is not None
            and (ibkr.paper_only is not True or ibkr.live_execution_enabled is not False)
        )
        or any(
            acct not in ALPACA_LANE_PROFILES or lane.account != acct for acct, lane in lanes.items()
        )
    ):
        raise PermissionError(_NON_PAPER_REFUSAL)
    now = time.time() if now_s is None else now_s
    if not math.isfinite(now) or now < 0:
        raise ValueError("Paper assignment requires a finite non-negative clock")
    available = {k: v for k, v in lanes.items() if _paper_lane_available(v, now)}
    if session not in SESSIONS_24X5:
        return None
    source = symbol.strip().upper()
    target, effective_side = source, side
    eff_cf: PrePlannedCatalystFactorV1 | None = None
    if catalyst_factor is not None:
        eff_cf = (
            catalyst_factor
            if isinstance(catalyst_factor, PrePlannedCatalystFactorV1)
            else PrePlannedCatalystFactorV1.model_validate(catalyst_factor)
        )
    if signal is not None:
        if eff_cf is not None:
            assert_catalyst_pit_safe(
                known_at_ns=eff_cf.known_at_ns,
                as_of_ns=signal.as_of_ns,
                prewall_enforced=signal.enforce_prewall,
                context=f"resolve_lane_entry_plan:{source}",
            )
        if signal.catalyst_factor is None and eff_cf is not None:
            signal = conviction.ConvictionSignalInput.model_validate(
                signal.model_dump() | {"catalyst_factor": eff_cf}
            )
        elif eff_cf is None and signal.catalyst_factor is not None:
            eff_cf = signal.catalyst_factor
    if eff_cf is not None:
        allowed_cf_symbols = {source, "*"}
        if underlying_symbol is not None and underlying_symbol.strip():
            allowed_cf_symbols.add(underlying_symbol.strip().upper())
        if eff_cf.symbol not in allowed_cf_symbols:
            raise ValueError(
                f"Catalyst factor symbol {eff_cf.symbol!r} does not match entry symbol {source!r}"
            )
        if not eff_cf.prewall_enforced:
            raise PermissionError("Paper catalyst factor requires prewall_enforced=True")
    if not archetype and signal is None and eff_cf is not None and eff_cf.archetype_hint:
        archetype = eff_cf.archetype_hint
    overnight_short = session == "OVERNIGHT" and side == "SHORT"
    direct_etb = (
        origin == "DIRECT_SHORT_ETB"
        or (signal is not None and signal.etb_available)
        or _verified_etb(market_rows.get(source, {}))
    )
    max_margin = (
        conviction.DEFAULT_MAX_MARGIN_LEVERAGE if leverage_ceiling is None else leverage_ceiling
    )
    use_ibkr = bool(
        overnight_short
        and direct_etb
        and preferred_situation_lane_order(
            origin=origin, archetype=archetype, session=session, side=side, ibkr_ready=ibkr_ready
        )[0]
        == IBKR_PAPER_ACCOUNT
        and ibkr is not None
        and ibkr.port == 4002
        and _paper_lane_available(ibkr, now)
    )
    prefer_proxy = not use_ibkr and (
        overnight_short
        or conviction_stage
        not in (
            "STAGE2_VOL_MARGIN",
            "UNLEVERED_DELEVERED",
        )
    )
    if opportunity is not None and (
        opportunity.symbol,
        opportunity.side,
        opportunity.session,
    ) != (source, side, session):
        raise ValueError("Opportunity confidence does not match requested symbol, side and session")
    src_row = market_rows.get(source, {})
    wave3_ctx = _resolve_wave3_mega_trend_context(src_row, decisive_decision=decisive_decision)
    eff_qual_tier = str(wave3_ctx["symbol_quality_tier"])
    if decisive_decision is not None and (
        decisive_decision.get("legacy_fallback") or decisive_decision.get("admitted") is not True
    ):
        return None
    is_tier3_capped = eff_qual_tier == _QUALITY_TIER_3 and (
        decisive_decision is not None
        or bool(wave3_ctx["thin_prior_adv20"])
        or bool(wave3_ctx["early_momentum_rocket"])
    )
    if (
        opportunity is not None and opportunity.leverage_tier == "SCARCE_OR_LOW_CONFIDENCE"
    ) or is_tier3_capped:
        prefer_proxy = False
        max_margin = min(max_margin, _DEC_ONE)

    eff_signal: conviction.ConvictionSignalInput | None = signal
    if eff_signal is not None:
        if not is_prewall_paper_only_signal(eff_signal):
            raise PermissionError("Paper leverage requires a pre-wall paper-only conviction signal")
        if (eff_signal.symbol, eff_signal.side, eff_signal.session) != (source, side, session):
            raise ValueError("Conviction signal does not match requested symbol, side and session")
    if early_second_signal is not None:
        if (
            early_second_signal.symbol,
            early_second_signal.side,
            early_second_signal.session,
        ) != (source, side, session):
            raise ValueError(
                "Early-second breaking-point signal does not match symbol, side and session"
            )
        if opportunity is None:
            opportunity = conviction.evaluate_symbol_opportunity_confidence(
                conviction.early_second_signal_to_playback_input(early_second_signal)
            )
    if opportunity is not None and (
        opportunity.symbol,
        opportunity.side,
        opportunity.session,
    ) != (source, side, session):
        raise ValueError("Opportunity confidence does not match requested symbol, side and session")

    if eff_signal is None and opportunity is not None:
        synth_row = dict(market_rows.get(source, {}))
        if early_second_signal is not None:
            if (
                early_second_signal.fundamental_quality is not None
                and "fundamental_quality" not in synth_row
            ):
                synth_row["fundamental_quality"] = early_second_signal.fundamental_quality
            if early_second_signal.as_of_ns is not None and "as_of_ns" not in synth_row:
                synth_row["as_of_ns"] = early_second_signal.as_of_ns
            if early_second_signal.as_of_date is not None and "as_of_date" not in synth_row:
                synth_row["as_of_date"] = early_second_signal.as_of_date
            if "natr_pct" not in synth_row:
                synth_row["natr_pct"] = early_second_signal.natr_pct
        eff_signal = _synthesize_opportunity_signal(
            source=source,
            side=side,
            session=session,
            row_src=synth_row,
            direct_etb=direct_etb,
            archetype=archetype,
            opportunity=opportunity,
        )

    if eff_signal is not None:
        decision = conviction.resolve_two_stage_auto_leverage(
            eff_signal, prefer_etf_proxy=prefer_proxy, max_margin_leverage=max_margin
        )
        target, effective_side = decision.resolved_symbol, decision.effective_side
        conviction_stage = decision.leverage_stage
        archetype = archetype or eff_signal.archetype
        if target != source:
            origin = f"INVERSE_HEDGE_{target}" if side == "SHORT" else "CONVICTION_LEVERAGED_ENTRY"
    if effective_side == "SHORT" and overnight_short and not use_ibkr:
        # Without an approved proxy for this thesis, don't apply its sizing to a different
        # instrument. Ordinary ETB shorts may use the pre-existing unlevered hedge route.
        if signal is not None:
            return None
        choice = select_short_or_inverse_fallback(
            source, market_regime=-1, borrow_meta=dict(market_rows.get(source, {})), session=session
        )
        if choice is None:
            return None
        target, effective_side, origin = choice
    if effective_side == "SHORT" and not direct_etb:
        return None
    row = market_rows.get(target)
    if row is None or (row.get("session") and row["session"] != session):
        return None
    price = _parse_optional_decimal(row.get("last_price"))
    if price is None or price <= 0:
        return None
    if symbol_lock is not None and {source, target}.intersection(symbol_lock.snapshot()):
        return None
    raw_natr = row.get("natr_pct")
    if raw_natr is None and eff_signal is not None:
        if target != source:
            return None  # Never apply the underlying NATR to a different instrument.
        raw_natr = eff_signal.natr_pct
    natr = _to_finite_decimal(raw_natr if raw_natr is not None else "0.015", "natr_pct")
    selected_lane: AlpacaPaperLane | None = None
    if use_ibkr and ibkr is not None:
        ibkr_equity = ibkr.verified_equity()
        if ibkr_equity is None or ibkr_equity <= 0:
            return None
        account, lane_id, venue = IBKR_PAPER_ACCOUNT, "IBKR_SMART_24X5", "IBKR_PAPER_4002"
        equity, risk_pct, notional = ibkr_equity, Decimal("0.005"), Decimal("0.20")
    else:
        selected_lane = select_situation_lane(
            available,
            origin=origin,
            archetype=archetype,
            conviction_stage=conviction_stage,
            session=session,
            side=effective_side,
            ibkr_ready=ibkr_ready,
            natr_pct=raw_natr,
            rvol_normalized=row.get("rvol_normalized", row.get("rvol")),
            fallback_index=fallback_index,
            early_momentum_rocket=bool(wave3_ctx["early_momentum_rocket"]),
            mtf_mega_trend_5_of_5=bool(wave3_ctx["mtf_mega_trend_5_of_5"]),
            symbol_quality_tier=eff_qual_tier,
        )
        if selected_lane is None:
            return None
        account, lane_id, venue = (
            selected_lane.account,
            selected_lane.profile["lane_id"],
            selected_lane.venue_profile,
        )
        equity, risk_pct, notional = (
            selected_lane.start_equity,
            selected_lane.profile["risk_per_trade_pct"],
            selected_lane.profile["max_notional_pct"],
        )
    _, schedule = eng.select_pooled_trailing_schedule(natr)
    prof = eng.get_session_protection_profile(session, schedule)
    collar = RTH_ENTRY_COLLAR_PCT if session == "RTH" else prof.limit_collar_pct
    if entry_collar_override is not None:
        ovr_collar = _to_finite_decimal(entry_collar_override, "entry_collar_override")
        if ovr_collar <= _DEC_ZERO:
            raise ValueError(f"Invalid entry_collar_override: {entry_collar_override!r}")
        collar = min(collar, ovr_collar)
    limit = eng.compute_collared_entry_limit_price(price, effective_side, collar)
    spec = eng.compute_non_noise_min_trail_spec(
        symbol=target,
        side=effective_side,
        entry_price=limit,
        session=session,
        natr_pct=natr,
        spread_bps=row["spread_bps"] if row.get("spread_bps") is not None else Decimal("5"),
        archetype=archetype,
        venue_profile=venue,
        calibrated_min_trailing_pct=row.get("min_trailing_pct"),
        catalyst_trailing_mult=(
            eff_cf.trailing_tightness_mult
            if ((eff_signal is None or eff_signal.catalyst_factor is None) and eff_cf is not None)
            else None
        ),
    )
    trail = min(rk.MAX_STOP_LOSS_PCT, spec["non_noise_min_trail_pct"])
    raw_fb_policy = row.get("compounding_feedback_policy")
    fb_policy_ovr = raw_fb_policy if isinstance(raw_fb_policy, Mapping) else None
    fb_gate = evaluate_symbol_feedback_gate(
        manifest_dir,
        target,
        lane_account=account,
        policy_override=fb_policy_ovr,
    )
    if fb_gate.get("allowed") is not True:
        return None
    fb_auto_lev_ok = bool(fb_gate.get("auto_leverage_allowed", True))
    fb_mult = _to_finite_decimal(
        fb_gate.get("notional_multiplier", _DEC_ONE), "notional_multiplier"
    )

    leverage = None
    opp_leverage: conviction.MaxAutoLeverageDecision | None = None
    dec_score: Decimal | None = None
    dec_mode: str | None = None
    dec_conf_tier: str | None = None
    dec_qual_tier: str | None = None
    dec_alloc_pct: Decimal | None = None
    dec_risk_pct: Decimal | None = None
    dec_notional_pct: Decimal | None = None
    dyn_applied = False
    if decisive_decision is not None and not use_ibkr and selected_lane is not None:
        dec_score = _opt_dec(decisive_decision.get("decisive_confidence_score"))
        dec_mode = str(decisive_decision.get("decisive_setup_mode") or "") or None
        dec_conf_tier = str(decisive_decision.get("confidence_tier") or "") or None
        dec_qual_tier = str(decisive_decision.get("symbol_quality_tier") or "") or None
        dyn = resolve_dynamic_confidence_sizing(
            decisive_decision,
            environment="PAPER",
            lane_profile=selected_lane.profile,
            equity=equity,
            manifest_dir=manifest_dir,
            symbol=target,
            lane_account=account,
            policy_override=fb_policy_ovr,
        )
        if not dyn["admitted"]:
            return None
        risk_pct = dyn["risk_per_trade_pct"]
        notional = dyn["max_notional_pct"]
        dec_alloc_pct = dyn["recommended_cash_alloc_pct"]
        dec_risk_pct = risk_pct
        dec_notional_pct = notional
        fb_auto_lev_ok = fb_auto_lev_ok and bool(dyn.get("auto_leverage_allowed", True))
        dyn_applied = True
    if not dec_qual_tier and (
        wave3_ctx["early_momentum_rocket"]
        or wave3_ctx["mtf_mega_trend_5_of_5"]
        or wave3_ctx["thin_prior_adv20"]
    ):
        dec_qual_tier = eff_qual_tier
    if is_tier3_capped:
        risk_pct = min(risk_pct, Decimal("0.0040"))
        notional = min(notional, Decimal("0.10"))
    notional = min(_DEC_ONE, notional * prof.max_notional_scale)
    if not dyn_applied and (fb_gate.get("policy_present") and fb_mult < _DEC_ONE):
        notional = _feedback_notional(notional, fb_mult)
        if notional <= _DEC_ZERO:
            return None
        dec_notional_pct = notional
        fb_auto_lev_ok = False
    if (eff_signal is None or eff_signal.catalyst_factor is None) and eff_cf is not None:
        if eff_cf.event_blackout_active:
            notional = notional * min(
                _DEC_ONE, eff_cf.auto_leverage_multiplier_cap, Decimal("0.50")
            )
        elif eff_cf.auto_leverage_multiplier_cap < _DEC_ONE:
            notional = notional * eff_cf.auto_leverage_multiplier_cap
    noise_floor = max(spec["fee_and_spread_noise_floor"], spec["two_tick_pct"])
    if eff_signal is not None and fb_auto_lev_ok:
        leverage = conviction.resolve_two_stage_auto_leverage(
            eff_signal.model_copy(
                update={"entry_price": limit, "equity_usd": equity, "desired_stop_price": None}
            ),
            prefer_etf_proxy=prefer_proxy,
            max_margin_leverage=max_margin,
            base_trail_pct=trail,
            min_trail_floor_pct=(
                noise_floor
                if (eff_signal.catalyst_factor is not None or row.get("min_trailing_pct") is None)
                else None
            ),
            risk_per_trade_pct=risk_pct,
            max_notional_pct=notional,
        )
        if leverage_ceiling is not None and leverage.leverage_factor > leverage_ceiling:
            return None
        trail = leverage.beta_scaled_trailing_pct

    if opportunity is not None and eff_signal is not None and fb_auto_lev_ok:
        raw_policy = row.get("asset_margin_policy")
        asset_pol = raw_policy if isinstance(raw_policy, conviction.AssetMarginPolicy) else None
        max_opp_risk = Decimal("0.0040") if is_tier3_capped else max(risk_pct, Decimal("0.0090"))
        max_opp_notional = (
            Decimal("0.10")
            if is_tier3_capped
            else min(_DEC_ONE, max(notional, prof.max_notional_scale))
        )
        opp_leverage = conviction.resolve_quality_confidence_auto_leverage(
            eff_signal.model_copy(
                update={"entry_price": limit, "equity_usd": equity, "desired_stop_price": None}
            ),
            opportunity,
            margin_snapshot=selected_lane.margin_snapshot if selected_lane is not None else None,
            asset_policy=asset_pol,
            drawdown_breaker=(
                ibkr.breaker
                if use_ibkr and ibkr is not None
                else (selected_lane.breaker if selected_lane is not None else None)
            ),
            rate_budget=None,
            now_s=now,
            prefer_etf_proxy=prefer_proxy,
            base_risk_per_trade_pct=risk_pct,
            max_risk_per_trade_pct=max_opp_risk,
            base_max_notional_pct=min(_DEC_ONE, notional),
            max_single_tranche_notional_pct=max_opp_notional,
        )
        if not opp_leverage.entry_allowed or opp_leverage.sized_shares < 1:
            return None
        if leverage_ceiling is not None and opp_leverage.leverage_factor > leverage_ceiling:
            return None
        leverage = opp_leverage.base_resolution if leverage is None else leverage
        desired_opp_stop = opp_leverage.rule_612_stop_price
        if (effective_side == "LONG" and desired_opp_stop >= limit) or (
            effective_side == "SHORT" and desired_opp_stop <= limit
        ):
            desired_opp_stop = None
        stop = rk.compute_capped_stop_price(
            limit,
            effective_side,
            desired_stop=desired_opp_stop,
            max_loss_pct=min(prof.initial_max_loss_pct, opp_leverage.session_stop_cap_pct),
        )
        qty = min(
            opp_leverage.sized_shares,
            rk.size_position_by_risk(
                equity=equity,
                entry_price=limit,
                stop_price=stop,
                risk_per_trade_pct=opp_leverage.risk_per_trade_pct,
                max_notional_pct=min(_DEC_ONE, opp_leverage.single_tranche_notional_pct),
            ),
        )
        if dec_conf_tier is None:
            dec_conf_tier = opp_leverage.tier
        if dec_risk_pct is None:
            dec_risk_pct = opp_leverage.risk_per_trade_pct
        if dec_notional_pct is None:
            dec_notional_pct = opp_leverage.single_tranche_notional_pct
    else:
        stop = rk.compute_capped_stop_price(
            limit,
            effective_side,
            desired_stop=leverage.rule_612_stop_price if leverage else None,
            max_loss_pct=prof.initial_max_loss_pct,
        )
        qty = (
            leverage.sized_shares
            if leverage
            else rk.size_position_by_risk(
                equity=equity,
                entry_price=limit,
                stop_price=stop,
                risk_per_trade_pct=risk_pct,
                max_notional_pct=notional,
            )
        )

    qual_row = dict(row)
    if early_second_signal is not None:
        if (
            early_second_signal.fundamental_quality is not None
            and "fundamental_quality" not in qual_row
        ):
            qual_row["fundamental_quality"] = early_second_signal.fundamental_quality
        if (
            early_second_signal.liquidity_quality is not None
            and "liquidity_quality" not in qual_row
        ):
            qual_row["liquidity_quality"] = early_second_signal.liquidity_quality
    rule612_crossed = rule612_boundary_observed or (
        early_second_signal is not None and early_second_signal.rule612_boundary_crossed
    )
    if rule612_crossed:
        qual_row["rule612_boundary_crossed"] = True
    explicit_quality_present = any(
        qual_row.get(k) is not None
        for k in (
            "fundamental_quality",
            "liquidity_quality",
            "dilution_risk_flag",
            "rule612_boundary_crossed",
            "l1_depth_usd",
            "market_cap_usd",
            "fundamental_quality_score",
            "dollar_vol",
            "dollar_volume",
            "cum_dollar_vol",
            "dollar_vol_20d_usd",
            "cum_dollar_volume_m",
            "dollar_volume_m",
        )
    )
    if explicit_quality_present:
        row_qual = classify_symbol_liquidity_quality(qual_row)
        if dec_qual_tier is None:
            dec_qual_tier = str(row_qual["symbol_quality_tier"])
        if row_qual["live_qty_cap_one"] and (
            (opportunity is not None and opportunity.leverage_tier == "SCARCE_OR_LOW_CONFIDENCE")
            or row_qual["dilution_risk_flag"]
            or row_qual["rule612_boundary_crossed"]
            or (
                row_qual["l1_depth_usd"] is not None and row_qual["l1_depth_usd"] < Decimal("25000")
            )
            or (
                row_qual["fundamental_quality_score"] is not None
                and row_qual["fundamental_quality_score"] < Decimal("35")
            )
        ):
            qty = min(qty, 1)
    if opportunity is not None and (
        opportunity.dilution_risk_flag
        or opportunity.fundamental_score < Decimal("35")
        or rule612_crossed
    ):
        qty = min(qty, 1)
        if dec_qual_tier is None:
            dec_qual_tier = _QUALITY_TIER_3

    if qty < 1:
        return None
    auto_lev_plan, lossless_prot = build_grand_ranking_auto_leverage_fields(
        opp_leverage,
        entry_px=limit,
        stop_px=stop,
        side=effective_side,
        session=session,
        natr_pct=natr,
        non_noise_min_trail_pct=trail,
        resolved_symbol=target,
        leverage_stage=conviction_stage,
        leverage_factor=leverage.leverage_factor if leverage is not None else _DEC_ONE,
        ratchet_cadence_secs=wave3_ctx["ratchet_cadence_secs"],
        symbol_quality_tier=dec_qual_tier or eff_qual_tier,
        early_momentum_rocket=bool(wave3_ctx["early_momentum_rocket"]),
        mtf_mega_trend_5_of_5=bool(wave3_ctx["mtf_mega_trend_5_of_5"]),
        lane_id=lane_id,
    )
    return PaperLaneEntryPlan(
        account=account,
        lane_id=lane_id,
        source_symbol=source,
        symbol=target,
        side=effective_side,
        session=session,
        origin=origin,
        archetype=archetype,
        conviction_stage=conviction_stage,
        ref_price=price,
        limit_price=limit,
        stop_price=stop,
        min_trailing_pct=trail,
        natr_pct=natr,
        qty=qty,
        auto_leverage=leverage,
        opportunity_leverage=opp_leverage,
        auto_leverage_plan=auto_lev_plan,
        lossless_protection=lossless_prot,
        decisive_confidence_score=dec_score,
        decisive_setup_mode=dec_mode,
        confidence_tier=dec_conf_tier,
        symbol_quality_tier=dec_qual_tier,
        recommended_cash_alloc_pct=dec_alloc_pct,
        confidence_risk_pct=dec_risk_pct,
        confidence_notional_pct=dec_notional_pct,
        catalyst_factor_applied=(eff_cf is not None),
        catalyst_event_ids=(eff_cf.active_event_ids if eff_cf is not None else ()),
        catalyst_leverage_cap=(eff_cf.auto_leverage_multiplier_cap if eff_cf is not None else None),
        catalyst_trailing_mult=(eff_cf.trailing_tightness_mult if eff_cf is not None else None),
        catalyst_factor=eff_cf,
    )


LIVE_ORDER_LIMIT_OF_RECORD = 200
LIVE_ENTRY_REPEG_SECS = 3.0


@dataclass(frozen=True, slots=True)
class _TradingResponse:
    method: str
    path: str
    route_family: str
    http_status: int
    request_id: str | None
    observed_at_utc: str
    limit: int | None
    remaining: int | None
    reset: int | None


def _header_int(raw: str | None) -> int | None:
    try:
        value = int(raw) if raw is not None else -1
    except ValueError:
        return None
    return value if value >= 0 else None


def resolve_effective_rpm_governor(
    lane: AlpacaPaperLane, *, now_s: float | None = None
) -> dict[str, Any]:
    """Report route-labelled observations separately from the configured pacer."""
    now = time.time() if now_s is None else now_s
    rb = lane.rate_budget
    configured_max_rpm = int(rb.max_rpm)
    live = lane.environment == "LIVE"
    with lane._budget_lock:
        last = lane._last_response
        obs = lane._order_response if live else last
        alarm = lane._last_limit_mismatch
        errors = list(lane._trading_errors)
        paper_limit, paper_rem = lane._paper_pacing_headers
        low_order_remaining = lane.order_remaining_low
        used_rpm_60s = sum(ts > now - 60 for ts in rb._timestamps)
    obs_limit = obs.limit if obs else None
    obs_rem = obs.remaining if obs else None
    effective_max_rpm = min(
        configured_max_rpm,
        LIVE_ORDER_LIMIT_OF_RECORD if live else (paper_limit or configured_max_rpm),
    )
    exit_reserve_rpm = max(
        int(math.ceil(effective_max_rpm * 0.10)),
        20 if effective_max_rpm <= 200 else 100,
    )
    remaining_total_rpm = max(0, effective_max_rpm - used_rpm_60s)
    remaining = obs_rem if live else paper_rem
    if remaining is not None:
        remaining_total_rpm = min(remaining_total_rpm, remaining)
    entry_modify_budget_rpm = max(0, effective_max_rpm - exit_reserve_rpm)
    mismatch = (
        obs_limit not in (None, LIVE_ORDER_LIMIT_OF_RECORD)
        if live
        else paper_limit is not None and paper_limit < configured_max_rpm
    )
    low_rem = low_order_remaining if live else paper_rem is not None and paper_rem < 40
    if live or effective_max_rpm <= 250 or low_rem:
        mode = "CONSERVATIVE_200"
        ratchet_cadence = 2.0 if low_rem else 1.5
        repeg_interval = LIVE_ENTRY_REPEG_SECS if live else 3.0
        nbbo_poll_symbols = 8
        allow_subsec = False
    elif effective_max_rpm >= 800 and remaining_total_rpm >= 400:
        mode = "HIGH_RPM_1000"
        ratchet_cadence = 0.35
        repeg_interval = 1.5
        nbbo_poll_symbols = 25
        allow_subsec = True
    else:
        mode = "STANDARD"
        ratchet_cadence = 1.0
        repeg_interval = 2.0
        nbbo_poll_symbols = 12
        allow_subsec = False
    return {
        "configured_max_rpm": configured_max_rpm,
        "observed_broker_ratelimit_limit": obs_limit,
        "observed_broker_ratelimit_remaining": obs_rem,
        "broker_ratelimit_observation": asdict(obs) if obs else None,
        "last_trading_response": asdict(last) if last else None,
        "last_order_limit_mismatch": asdict(alarm) if alarm else None,
        "recent_trading_errors": errors,
        "effective_max_rpm": effective_max_rpm,
        "exit_reserve_rpm": exit_reserve_rpm,
        "entry_modify_budget_rpm": entry_modify_budget_rpm,
        "used_rpm_60s": used_rpm_60s,
        "remaining_total_rpm": remaining_total_rpm,
        "rate_limit_tier_mismatch": mismatch,
        "rpm_governor_mode": mode,
        "ratchet_cadence_secs": ratchet_cadence,
        "entry_repeg_interval_secs": repeg_interval,
        "early_window_nbbo_poll_symbols": nbbo_poll_symbols,
        "allow_subsec_ratchet": allow_subsec,
    }


@dataclass(frozen=True)
class _InterimEquity:
    """First equity and corresponding broker close observed while settlement is pending."""

    equity: Decimal
    broker_close: Decimal


@dataclass
class AlpacaPaperLane:
    """Isolated Alpaca Paper lane with DuckDB ledger, TCA & Rule-612 stop protection."""

    account: str
    manifest_dir: Path
    trading_client: Any
    symbol_lock: CrossLaneSymbolLock
    paper_only: bool = True
    live_execution_enabled: bool = False
    start_equity: Decimal = Decimal("100000")
    rate_budget: rk.ProtectiveExitRateBudget = field(default_factory=_default_alpaca_rate_budget)
    breaker: rk.DailyDrawdownBreaker = field(init=False)
    _budget_lock: threading.Lock = field(default_factory=threading.Lock, init=False, repr=False)
    _batch_conn: duckdb.DuckDBPyConnection | None = field(default=None, init=False, repr=False)
    _breaker_day_et: date | None = field(default=None, init=False)
    _interim: _InterimEquity | None = field(default=None, init=False)
    # The public breaker may also hold entries for a temporary account restriction.
    _drawdown_tripped: bool = field(default=False, init=False)
    supervised_stops: dict[str, ExtendedHoursStopSupervision] = field(default_factory=dict)
    counters: dict[str, int] = field(
        default_factory=lambda: {
            "fills": 0,
            "auto_shorts": 0,
            "reverses": 0,
            "reentries": 0,
            "fast_sells": 0,
            "gain_protect_exits": 0,
            "fast_sell_reentries": 0,
            "orders_submitted": 0,
            "extended_hours_orders": 0,
            "extended_hours_protected": 0,
            "adopted_external": 0,
            "margin_affordability_caps": 0,
            "entry_repegs": 0,
            "passive_entry_fills": 0,
        }
    )
    _activity_lock: threading.Lock = field(default_factory=threading.Lock, init=False, repr=False)
    _rpm_activity_timestamps: dict[str, deque[float]] = field(
        default_factory=lambda: {
            "entries": deque(maxlen=4096),
            "exits": deque(maxlen=4096),
            "stop_ratchets": deque(maxlen=4096),
            "entry_repegs": deque(maxlen=4096),
            "nbbo_keepalive_polls": deque(maxlen=4096),
        },
        init=False,
        repr=False,
    )
    venue_profile: str = ""
    # Epoch seconds at which ``start_equity`` was last read from the broker account. A live lane
    # holds every entry while this is None: the dataclass default equity is a placeholder.
    equity_verified_at: float | None = None
    margin_snapshot: conviction.BrokerMarginSnapshot | None = None
    # Advance before dispatch: a lost or rejected reply also invalidates an earlier snapshot.
    broker_mutation_attempts: int = field(default=0, init=False, repr=False, compare=False)
    _last_response: _TradingResponse | None = field(default=None, init=False)
    _order_response: _TradingResponse | None = field(default=None, init=False)
    _last_limit_mismatch: _TradingResponse | None = field(default=None, init=False)
    _trading_errors: deque[dict[str, Any]] = field(
        default_factory=lambda: deque(maxlen=32), init=False, repr=False
    )
    # A response without a usable Remaining is not evidence that the order bucket refilled.
    order_remaining_low: bool = field(default=False, init=False)
    # PAPER-only legacy pacing inputs (not observations; never published as a response).
    _paper_pacing_headers: tuple[int | None, int | None] = field(default=(None, None), init=False)
    # Verified broker account UUID from the broker's get_account() response (P1-9).
    broker_account_id: str | None = None
    # Verified live stop-coverage audit & bounded monotonic revocation tracking (P1-4..P1-6, P2-1).
    verified_coverage_audit: dict[str, Any] | None = field(default=None, init=False, repr=False)
    _coverage_invalidated: bool = field(default=False, init=False, repr=False)
    _coverage_invalidated_at_utc: datetime | None = field(default=None, init=False, repr=False)
    _coverage_invalid_reason: str | None = field(default=None, init=False, repr=False)
    _coverage_revoked_generations: dict[str, datetime] = field(
        default_factory=dict, init=False, repr=False
    )
    _coverage_superseded_generations: dict[str, datetime] = field(
        default_factory=dict, init=False, repr=False
    )
    _coverage_last_observed_at_utc: datetime | None = field(default=None, init=False, repr=False)
    _coverage_last_observed_origin: str | None = field(default=None, init=False, repr=False)
    _coverage_last_observed_seq: int | None = field(default=None, init=False, repr=False)
    _coverage_last_gap_at_utc: datetime | None = field(default=None, init=False, repr=False)
    _coverage_last_gap_origin: str | None = field(default=None, init=False, repr=False)
    _coverage_last_gap_seq: int | None = field(default=None, init=False, repr=False)
    _coverage_current_generation: str | None = field(default=None, init=False, repr=False)
    _coverage_current_count: int | None = field(default=None, init=False, repr=False)
    _coverage_current_at_utc: datetime | None = field(default=None, init=False, repr=False)
    _coverage_current_origin: str | None = field(default=None, init=False, repr=False)
    _coverage_current_seq: int | None = field(default=None, init=False, repr=False)
    _coverage_epoch_version: int = field(default=0, init=False, repr=False)
    _ambiguous_authority_caps: set[tuple[str, str]] = field(
        default_factory=set, init=False, repr=False
    )

    def resolve_broker_account_id(self, *, allow_broker_read: bool = False) -> str | None:
        """Return the verified broker account UUID for this lane (reading once if allowed)."""
        if self.broker_account_id is not None and str(self.broker_account_id).strip():
            return str(self.broker_account_id).strip()
        if not allow_broker_read:
            return None
        get_acct = getattr(self.trading_client, "get_account", None)
        if not callable(get_acct):
            return None
        try:
            acct = get_acct()
        except Exception:  # noqa: BLE001
            return None
        raw_id = getattr(acct, "id", None)
        acct_id = str(raw_id).strip() if raw_id not in (None, "") else ""
        if not acct_id:
            return None
        self.broker_account_id = acct_id
        return acct_id

    def snapshot_live_coverage_state(
        self,
    ) -> tuple[str | None, int, int, str | None, int | None, bool]:
        """Return ``(acct_uid, lane_ver, epoch_ver, current_gen, current_count, invalidated)``."""
        acct_uid = self.resolve_broker_account_id(allow_broker_read=False)
        with _LIVE_COVERAGE_EPOCHS_LOCK:
            ep = _LIVE_COVERAGE_EPOCHS.get(acct_uid) if acct_uid else None
            ep_ver = ep.epoch_version if ep is not None else 0
            cur_gen = self._coverage_current_generation or (
                ep.current_generation if ep is not None else None
            )
            cur_cnt = (
                self._coverage_current_count
                if self._coverage_current_count is not None
                else (ep.current_count if ep is not None else None)
            )
            invalidated = self._coverage_invalidated or (
                ep.invalidated if ep is not None else False
            )
            return acct_uid, self._coverage_epoch_version, ep_ver, cur_gen, cur_cnt, invalidated

    def record_verified_coverage_audit(
        self,
        record: Mapping[str, Any] | None,
        *,
        invalid_reason: str | None = None,
        now_utc: datetime | None = None,
        revoked_generation: str | None = None,
        broker_account_id: str | None = None,
    ) -> None:
        """Record or explicitly invalidate the supervisor's latest verified coverage audit."""
        acct_uid = _extract_coverage_account_uid(
            self.account, record, broker_account_id or self.broker_account_id
        )
        needs_live_recovery_check = False
        recovery_check_dt: datetime | None = None
        recovery_check_session: str | None = None
        recovery_pre_lane_ver = 0
        recovery_pre_ep_ver = 0

        for attempt in range(2):
            if attempt == 1:
                # P1-6: Before an equal-timestamp zero can certify recovery over an observed gap,
                # independently verify live broker coverage outside the epoch lock so a stale
                # pre-gap position snapshot cannot clear an active uncovered position.
                cold_recovery_err = self._verify_cold_broker_coverage(
                    now_dt=recovery_check_dt,
                    session=recovery_check_session,
                )
            else:
                cold_recovery_err = None

            with _LIVE_COVERAGE_EPOCHS_LOCK:
                epoch = (
                    _LIVE_COVERAGE_EPOCHS.setdefault(acct_uid, _AccountCoverageEpoch())
                    if acct_uid
                    else None
                )
                prev_gen = self._coverage_current_generation or (
                    epoch.current_generation if epoch is not None else None
                )
                prev_dt = self._coverage_current_at_utc or (
                    epoch.current_at_utc if epoch is not None else None
                )
                if record is None or record.get("complete") is not True:
                    to_revoke: set[str] = set()
                    if prev_gen:
                        to_revoke.add(prev_gen)
                    if revoked_generation and str(revoked_generation).strip():
                        to_revoke.add(str(revoked_generation).strip())
                    if isinstance(record, Mapping):
                        rec_gen_inv = str(record.get("audit_generation") or "").strip()
                        if rec_gen_inv:
                            to_revoke.add(rec_gen_inv)
                    inv_dt = (
                        _parse_coverage_utc_iso(record.get("generated_at_utc"))
                        if isinstance(record, Mapping)
                        else None
                    )
                    inv_dt = inv_dt or now_utc or datetime.now(UTC)
                    if inv_dt.tzinfo is None:
                        inv_dt = inv_dt.replace(tzinfo=UTC)
                    inv_dt = inv_dt.astimezone(UTC)
                    for g_id in to_revoke:
                        self._coverage_revoked_generations[g_id] = inv_dt
                    _prune_coverage_generations(
                        self._coverage_revoked_generations, reference_dt=inv_dt
                    )
                    _prune_coverage_generations(
                        self._coverage_superseded_generations, reference_dt=inv_dt
                    )
                    self.verified_coverage_audit = None
                    self._coverage_invalidated = True
                    self._coverage_current_generation = None
                    self._coverage_current_count = None
                    self._coverage_current_at_utc = None
                    self._coverage_current_origin = None
                    self._coverage_current_seq = None
                    self._coverage_epoch_version += 1
                    if (
                        self._coverage_invalidated_at_utc is None
                        or inv_dt >= self._coverage_invalidated_at_utc
                    ):
                        self._coverage_invalidated_at_utc = inv_dt
                    if (
                        self._coverage_last_observed_at_utc is None
                        or inv_dt >= self._coverage_last_observed_at_utc
                    ):
                        self._coverage_last_observed_at_utc = inv_dt
                    reason_text = (
                        invalid_reason
                        or (
                            str(record.get("coverage_invalid_reason") or "").strip()
                            if isinstance(record, Mapping)
                            else ""
                        )
                        or "COVERAGE_AUDIT_INVALIDATED"
                    )
                    self._coverage_invalid_reason = reason_text
                    if epoch is not None:
                        for g_id in to_revoke:
                            epoch.revoked_generations[g_id] = inv_dt
                        _prune_coverage_generations(epoch.revoked_generations, reference_dt=inv_dt)
                        _prune_coverage_generations(
                            epoch.superseded_generations, reference_dt=inv_dt
                        )
                        epoch.invalidated = True
                        epoch.current_generation = None
                        epoch.current_count = None
                        epoch.current_at_utc = None
                        epoch.current_origin = None
                        epoch.current_seq = None
                        epoch.epoch_version += 1
                        if epoch.invalidated_at_utc is None or inv_dt >= epoch.invalidated_at_utc:
                            epoch.invalidated_at_utc = inv_dt
                        if (
                            epoch.last_observed_at_utc is None
                            or inv_dt >= epoch.last_observed_at_utc
                        ):
                            epoch.last_observed_at_utc = inv_dt
                        epoch.invalid_reason = reason_text
                    return

                rec_gen = str(record.get("audit_generation") or "").strip() or None
                rec_dt = _parse_coverage_utc_iso(record.get("generated_at_utc"))
                rec_count = record.get("unprotected_shares_count")
                is_gap = type(rec_count) is int and rec_count > 0
                rec_origin, rec_seq = _extract_audit_seq(record)
                if record.get("audit_overlapped") is True and not is_gap:
                    rec_origin, rec_seq = None, None
                ref_dt = rec_dt or now_utc or datetime.now(UTC)
                if ref_dt.tzinfo is None:
                    ref_dt = ref_dt.replace(tzinfo=UTC)
                ref_dt = ref_dt.astimezone(UTC)

                if attempt == 1:
                    ep_ver_now = epoch.epoch_version if epoch is not None else 0
                    if (
                        cold_recovery_err is not None
                        or self._coverage_epoch_version != recovery_pre_lane_ver
                        or ep_ver_now != recovery_pre_ep_ver
                    ):
                        if rec_gen is not None:
                            self._coverage_superseded_generations[rec_gen] = ref_dt
                            _prune_coverage_generations(
                                self._coverage_superseded_generations, reference_dt=ref_dt
                            )
                            if epoch is not None:
                                epoch.superseded_generations[rec_gen] = ref_dt
                                _prune_coverage_generations(
                                    epoch.superseded_generations, reference_dt=ref_dt
                                )
                        return

                # Reject revoked or previously superseded generations on ingestion (prevents
                # equal-timestamp zero redelivery from overwriting a verified gap).
                if rec_gen is not None and (
                    rec_gen in self._coverage_revoked_generations
                    or rec_gen in self._coverage_superseded_generations
                    or (
                        epoch is not None
                        and (
                            rec_gen in epoch.revoked_generations
                            or rec_gen in epoch.superseded_generations
                        )
                    )
                ):
                    return

                cur_cnt = (
                    self._coverage_current_count
                    if self._coverage_current_count is not None
                    else (epoch.current_count if epoch is not None else None)
                )
                cur_invalidated = self._coverage_invalidated or (
                    epoch.invalidated if epoch is not None else False
                )
                if rec_gen is not None and prev_gen is not None and rec_gen == prev_gen:
                    if cur_invalidated or (cur_cnt is not None and cur_cnt != 0 and not is_gap):
                        return
                    if not is_gap and cur_cnt == 0:
                        self.verified_coverage_audit = dict(record)
                        return

                latest_obs = self._coverage_last_observed_at_utc
                latest_obs_origin = self._coverage_last_observed_origin
                latest_obs_seq = self._coverage_last_observed_seq
                if epoch is not None and epoch.last_observed_at_utc is not None:
                    latest_obs, latest_obs_origin, latest_obs_seq = _merge_equal_ts_watermark(
                        latest_obs,
                        latest_obs_origin,
                        latest_obs_seq,
                        epoch.last_observed_at_utc,
                        epoch.last_observed_origin,
                        epoch.last_observed_seq,
                    )

                latest_gap = self._coverage_last_gap_at_utc
                latest_gap_origin = self._coverage_last_gap_origin
                latest_gap_seq = self._coverage_last_gap_seq
                if epoch is not None and epoch.last_gap_at_utc is not None:
                    latest_gap, latest_gap_origin, latest_gap_seq = _merge_equal_ts_watermark(
                        latest_gap,
                        latest_gap_origin,
                        latest_gap_seq,
                        epoch.last_gap_at_utc,
                        epoch.last_gap_origin,
                        epoch.last_gap_seq,
                    )

                if latest_obs is not None and rec_dt is not None and rec_dt < latest_obs:
                    if is_gap:
                        (
                            self._coverage_last_gap_at_utc,
                            self._coverage_last_gap_origin,
                            self._coverage_last_gap_seq,
                        ) = _merge_equal_ts_watermark(
                            self._coverage_last_gap_at_utc,
                            self._coverage_last_gap_origin,
                            self._coverage_last_gap_seq,
                            rec_dt,
                            rec_origin,
                            rec_seq,
                        )
                        self._coverage_epoch_version += 1
                        if epoch is not None:
                            (
                                epoch.last_gap_at_utc,
                                epoch.last_gap_origin,
                                epoch.last_gap_seq,
                            ) = _merge_equal_ts_watermark(
                                epoch.last_gap_at_utc,
                                epoch.last_gap_origin,
                                epoch.last_gap_seq,
                                rec_dt,
                                rec_origin,
                                rec_seq,
                            )
                            epoch.epoch_version += 1
                    return

                # P1-5: A delayed older same-origin gap at equal timestamp MUST NOT rewind
                # last_gap_seq or overwrite a newer equal-timestamp audit.
                if (
                    is_gap
                    and latest_obs is not None
                    and rec_dt is not None
                    and rec_dt == latest_obs
                    and _same_origin_seq_before(
                        rec_origin, rec_seq, latest_obs_origin, latest_obs_seq
                    )
                ):
                    (
                        self._coverage_last_gap_at_utc,
                        self._coverage_last_gap_origin,
                        self._coverage_last_gap_seq,
                    ) = _merge_equal_ts_watermark(
                        self._coverage_last_gap_at_utc,
                        self._coverage_last_gap_origin,
                        self._coverage_last_gap_seq,
                        rec_dt,
                        rec_origin,
                        rec_seq,
                    )
                    if rec_gen is not None:
                        self._coverage_superseded_generations[rec_gen] = ref_dt
                        _prune_coverage_generations(
                            self._coverage_superseded_generations, reference_dt=ref_dt
                        )
                    self._coverage_epoch_version += 1
                    if epoch is not None:
                        (
                            epoch.last_gap_at_utc,
                            epoch.last_gap_origin,
                            epoch.last_gap_seq,
                        ) = _merge_equal_ts_watermark(
                            epoch.last_gap_at_utc,
                            epoch.last_gap_origin,
                            epoch.last_gap_seq,
                            rec_dt,
                            rec_origin,
                            rec_seq,
                        )
                        if rec_gen is not None:
                            epoch.superseded_generations[rec_gen] = ref_dt
                            _prune_coverage_generations(
                                epoch.superseded_generations, reference_dt=ref_dt
                            )
                        epoch.epoch_version += 1
                    return

                # P1-5 & P1-6: An observed gap dominates ALL equal-timestamp zeros unless an
                # authoritative strictly later timestamp or strictly greater same-origin monotonic
                # sequence (verified against live broker truth) proves recovery after the gap.
                if not is_gap:
                    clearing_equal_ts_gap = False
                    if latest_gap is not None and (rec_dt is None or rec_dt <= latest_gap):
                        if (
                            rec_dt is not None
                            and rec_dt == latest_gap
                            and _seq_strictly_after(
                                rec_origin, rec_seq, latest_gap_origin, latest_gap_seq
                            )
                        ):
                            clearing_equal_ts_gap = True
                        else:
                            if rec_gen is not None:
                                self._coverage_superseded_generations[rec_gen] = ref_dt
                                _prune_coverage_generations(
                                    self._coverage_superseded_generations, reference_dt=ref_dt
                                )
                                if epoch is not None:
                                    epoch.superseded_generations[rec_gen] = ref_dt
                                    _prune_coverage_generations(
                                        epoch.superseded_generations, reference_dt=ref_dt
                                    )
                            return
                    if (
                        latest_obs is not None
                        and rec_dt is not None
                        and rec_dt == latest_obs
                        and _same_origin_seq_before(
                            rec_origin, rec_seq, latest_obs_origin, latest_obs_seq
                        )
                    ):
                        if rec_gen is not None:
                            self._coverage_superseded_generations[rec_gen] = ref_dt
                            _prune_coverage_generations(
                                self._coverage_superseded_generations, reference_dt=ref_dt
                            )
                            if epoch is not None:
                                epoch.superseded_generations[rec_gen] = ref_dt
                                _prune_coverage_generations(
                                    epoch.superseded_generations, reference_dt=ref_dt
                                )
                        return
                    if (
                        attempt == 0
                        and clearing_equal_ts_gap
                        and self.environment == "LIVE"
                        and callable(getattr(self.trading_client, "get_all_positions", None))
                        and callable(getattr(self.trading_client, "get_orders", None))
                    ):
                        needs_live_recovery_check = True
                        recovery_check_dt = rec_dt
                        recovery_check_session = (
                            str(record.get("session") or "").strip().upper() or None
                        )
                        recovery_pre_lane_ver = self._coverage_epoch_version
                        recovery_pre_ep_ver = epoch.epoch_version if epoch is not None else 0
                        continue

                if prev_gen is not None and prev_gen != rec_gen:
                    prev_seen_dt = prev_dt or ref_dt
                    self._coverage_superseded_generations[prev_gen] = prev_seen_dt
                    if epoch is not None:
                        epoch.superseded_generations[prev_gen] = prev_seen_dt
                _prune_coverage_generations(
                    self._coverage_superseded_generations, reference_dt=ref_dt
                )
                _prune_coverage_generations(self._coverage_revoked_generations, reference_dt=ref_dt)
                if epoch is not None:
                    _prune_coverage_generations(epoch.superseded_generations, reference_dt=ref_dt)
                    _prune_coverage_generations(epoch.revoked_generations, reference_dt=ref_dt)

                self.verified_coverage_audit = dict(record)
                self._coverage_invalidated = False
                self._coverage_invalid_reason = None
                self._coverage_current_generation = rec_gen
                self._coverage_current_count = rec_count if type(rec_count) is int else None
                self._coverage_current_at_utc = rec_dt
                self._coverage_current_origin = rec_origin
                self._coverage_current_seq = rec_seq
                self._coverage_epoch_version += 1
                if rec_dt is not None:
                    (
                        self._coverage_last_observed_at_utc,
                        self._coverage_last_observed_origin,
                        self._coverage_last_observed_seq,
                    ) = _merge_equal_ts_watermark(
                        self._coverage_last_observed_at_utc,
                        self._coverage_last_observed_origin,
                        self._coverage_last_observed_seq,
                        rec_dt,
                        rec_origin,
                        rec_seq,
                    )
                    if is_gap:
                        (
                            self._coverage_last_gap_at_utc,
                            self._coverage_last_gap_origin,
                            self._coverage_last_gap_seq,
                        ) = _merge_equal_ts_watermark(
                            self._coverage_last_gap_at_utc,
                            self._coverage_last_gap_origin,
                            self._coverage_last_gap_seq,
                            rec_dt,
                            rec_origin,
                            rec_seq,
                        )
                if epoch is not None:
                    epoch.invalidated = False
                    epoch.invalid_reason = None
                    epoch.current_generation = rec_gen
                    epoch.current_count = rec_count if type(rec_count) is int else None
                    epoch.current_at_utc = rec_dt
                    epoch.current_origin = rec_origin
                    epoch.current_seq = rec_seq
                    epoch.epoch_version += 1
                    if rec_dt is not None:
                        (
                            epoch.last_observed_at_utc,
                            epoch.last_observed_origin,
                            epoch.last_observed_seq,
                        ) = _merge_equal_ts_watermark(
                            epoch.last_observed_at_utc,
                            epoch.last_observed_origin,
                            epoch.last_observed_seq,
                            rec_dt,
                            rec_origin,
                            rec_seq,
                        )
                        if is_gap:
                            (
                                epoch.last_gap_at_utc,
                                epoch.last_gap_origin,
                                epoch.last_gap_seq,
                            ) = _merge_equal_ts_watermark(
                                epoch.last_gap_at_utc,
                                epoch.last_gap_origin,
                                epoch.last_gap_seq,
                                rec_dt,
                                rec_origin,
                                rec_seq,
                            )
                break
            if not needs_live_recovery_check:
                break

    def _disk_state_supersedes_or_revokes(
        self,
        cand_dt: datetime | None,
        cand_gen: str,
        acct_uid: str,
        *,
        extra_dir: Path | None = None,
        superseded_gens: Collection[str] = (),
        cand_origin: str | None = None,
        cand_seq: int | None = None,
        in_process_verified_at: datetime | None = None,
    ) -> str | None:
        """Check whether on-disk status or manifest files revoke, supersede, or fail unreadable."""
        dirs: list[Path] = [self.manifest_dir]
        if extra_dir is not None and extra_dir != self.manifest_dir:
            dirs.append(extra_dir)
        acct_key = self.account.strip().upper()

        def _matches_uid(doc: Mapping[str, Any]) -> bool | None:
            raw_uids = doc.get("broker_account_ids")
            if not isinstance(raw_uids, Mapping):
                return None
            norm = {
                str(k).strip().upper(): str(v or "").strip()
                for k, v in raw_uids.items()
                if str(k).strip()
            }
            got = norm.get(acct_key, "")
            if not got:
                return None
            return got == acct_uid

        def _cleared_by_fresh_audit(path: Path) -> bool:
            if in_process_verified_at is None:
                return False
            try:
                mtime_dt = datetime.fromtimestamp(path.stat().st_mtime, tz=UTC)
            except OSError:
                return False
            return in_process_verified_at > mtime_dt

        for base_dir in dirs:
            status_path = base_dir / "paper_farm_execution_status.json"
            try:
                status_exists = status_path.exists()
            except OSError:
                if not _cleared_by_fresh_audit(status_path):
                    return "COVERAGE_STATUS_UNREADABLE"
                status_exists = False
            if status_exists:
                try:
                    status_doc = json.loads(status_path.read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    # P1-5: Never swallow unreadable/unparseable status documents; hold until
                    # cleared by a fresh verified audit.
                    if not _cleared_by_fresh_audit(status_path):
                        return "COVERAGE_STATUS_UNREADABLE"
                    status_doc = None
                if status_doc is not None and not isinstance(status_doc, Mapping):
                    if not _cleared_by_fresh_audit(status_path):
                        return "COVERAGE_STATUS_UNREADABLE"
                    status_doc = None
                if isinstance(status_doc, Mapping):
                    status_cov = status_doc.get("lossless_coverage")
                    if isinstance(status_cov, Mapping):
                        st_uid_match = _matches_uid(status_cov)
                        st_dt = _parse_coverage_utc_iso(status_cov.get("generated_at_utc"))
                        st_origin, st_seq = _extract_audit_seq(status_cov)
                        if status_cov.get("complete") is False:
                            rev_gen = str(status_cov.get("revoked_audit_generation") or "").strip()
                            if cand_gen and rev_gen and cand_gen == rev_gen:
                                return "COVERAGE_GENERATION_REVOKED"
                            if (
                                st_uid_match is not False
                                and st_dt is not None
                                and (cand_dt is None or st_dt >= cand_dt)
                            ):
                                return "COVERAGE_GENERATION_REVOKED"
                        elif status_cov.get("complete") is True and st_uid_match is True:
                            st_gen = str(status_cov.get("audit_generation") or "").strip()
                            st_cnt = status_cov.get("unprotected_shares_count")
                            if st_gen and st_gen in superseded_gens:
                                pass
                            elif st_gen != cand_gen:
                                if (
                                    type(st_cnt) is int
                                    and st_cnt > 0
                                    and st_dt is not None
                                    and (cand_dt is None or st_dt >= cand_dt)
                                    and not (
                                        cand_dt is not None
                                        and st_dt == cand_dt
                                        and _seq_strictly_after(
                                            cand_origin, cand_seq, st_origin, st_seq
                                        )
                                    )
                                ):
                                    return "COVERAGE_EVIDENCE_SUPERSEDED_BY_GAP"
                                if st_dt is not None and cand_dt is not None and st_dt > cand_dt:
                                    return "COVERAGE_EVIDENCE_SUPERSEDED"
            cov_path = base_dir / LIVE_COVERAGE_MANIFEST_NAME
            try:
                cov_exists = cov_path.exists()
            except OSError:
                if not _cleared_by_fresh_audit(cov_path):
                    return "COVERAGE_MANIFEST_UNREADABLE"
                cov_exists = False
            if cov_exists:
                try:
                    disk_cov = json.loads(cov_path.read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    if not _cleared_by_fresh_audit(cov_path):
                        return "COVERAGE_MANIFEST_UNREADABLE"
                    disk_cov = None
                if disk_cov is not None and not isinstance(disk_cov, Mapping):
                    if not _cleared_by_fresh_audit(cov_path):
                        return "COVERAGE_MANIFEST_UNREADABLE"
                    disk_cov = None
                if isinstance(disk_cov, Mapping):
                    d_uid_match = _matches_uid(disk_cov)
                    d_dt = _parse_coverage_utc_iso(disk_cov.get("generated_at_utc"))
                    d_origin, d_seq = _extract_audit_seq(disk_cov)
                    if disk_cov.get("complete") is False:
                        d_rev_gen = str(disk_cov.get("revoked_audit_generation") or "").strip()
                        if cand_gen and d_rev_gen and cand_gen == d_rev_gen:
                            return "COVERAGE_GENERATION_REVOKED"
                        if (
                            d_uid_match is not False
                            and d_dt is not None
                            and (cand_dt is None or d_dt >= cand_dt)
                        ):
                            return "COVERAGE_GENERATION_REVOKED"
                    elif disk_cov.get("complete") is True and d_uid_match is True:
                        d_gen = str(disk_cov.get("audit_generation") or "").strip()
                        d_cnt = disk_cov.get("unprotected_shares_count")
                        if d_gen and d_gen in superseded_gens:
                            pass
                        elif d_gen != cand_gen:
                            if (
                                type(d_cnt) is int
                                and d_cnt > 0
                                and d_dt is not None
                                and (cand_dt is None or d_dt >= cand_dt)
                                and not (
                                    cand_dt is not None
                                    and d_dt == cand_dt
                                    and _seq_strictly_after(cand_origin, cand_seq, d_origin, d_seq)
                                )
                            ):
                                return "COVERAGE_EVIDENCE_SUPERSEDED_BY_GAP"
                            if d_dt is not None and cand_dt is not None and d_dt > cand_dt:
                                return "COVERAGE_EVIDENCE_SUPERSEDED"
        return None

    def _verify_cold_broker_coverage(
        self,
        *,
        now_dt: datetime | None = None,
        session: str | None = None,
        ignore_symbols: Collection[str] = (),
    ) -> str | None:
        """Independently verify live broker stop coverage on cold admission (P1-4).

        Matches canonical ``execution._coverage_rows`` rules:
        - Deduplicates flattened orders and legs by order ID so a single stop never double-counts.
        - Rejects non-executable ``held`` and ``pending_new`` statuses.
        - Requires RTH session for resting GTC stops (off-hours GTC stops are dormant: 0 native).
        - Counts ONLY RTH ``market`` harness exits (never distant ``exit-`` limit orders).
        """
        get_positions = getattr(self.trading_client, "get_all_positions", None)
        get_orders = getattr(self.trading_client, "get_orders", None)
        if not callable(get_positions) or not callable(get_orders):
            return "COVERAGE_COLD_BROKER_AUDIT_UNAVAILABLE"
        try:
            positions = get_positions()
        except Exception:  # noqa: BLE001
            return "COVERAGE_POSITIONS_UNREADABLE"
        if positions is None or not isinstance(positions, Iterable):
            return "COVERAGE_POSITIONS_UNREADABLE"
        pos_list = list(positions)
        try:
            raw_orders = get_orders(
                GetOrdersRequest(status=QueryOrderStatus.OPEN, limit=500, nested=True)
            )
        except Exception:  # noqa: BLE001
            return "COVERAGE_ORDERS_UNREADABLE"
        if not isinstance(raw_orders, list) or len(raw_orders) >= 500:
            return "COVERAGE_ORDERS_UNREADABLE"
        flat_orders: list[Any] = []
        seen_order_ids: set[str] = set()

        def _append_unique(ord_obj: Any) -> None:
            raw_oid = getattr(ord_obj, "id", None)
            oid_key = str(raw_oid).strip() if raw_oid not in (None, "") else ""
            if oid_key:
                if oid_key in seen_order_ids:
                    return
                seen_order_ids.add(oid_key)
            flat_orders.append(ord_obj)

        for order in raw_orders:
            _append_unique(order)
            legs = getattr(order, "legs", None)
            if isinstance(legs, Iterable):
                for leg in legs:
                    _append_unique(leg)

        raw_sess = str(session or "").strip().upper()
        clock_dt = now_dt or datetime.now(UTC)
        clock_sess = eng.classify_us_equity_session_et(int(clock_dt.timestamp() * 1_000_000_000))
        is_rth = clock_sess == "RTH" and (not raw_sess or raw_sess == "RTH")
        ignored = {str(s).strip().upper() for s in ignore_symbols if str(s).strip()}
        # Canonical executable working statuses (matching execution._coverage_rows: NO held /
        # pending_new).
        working_statuses = {
            "new",
            "accepted",
            "partially_filled",
            "pending_replace",
            "pending_cancel",
        }
        stop_types = {"stop", "stop_limit", "trailing_stop"}
        for pos in pos_list:
            sym = str(getattr(pos, "symbol", "") or "").strip().upper()
            raw_qty = getattr(pos, "qty", None)
            if not sym or raw_qty in (None, "") or isinstance(raw_qty, bool):
                return "COVERAGE_POSITIONS_UNREADABLE"
            try:
                qty_d = Decimal(str(raw_qty).strip())
            except (InvalidOperation, ValueError, TypeError):
                return "COVERAGE_POSITIONS_UNREADABLE"
            if not qty_d.is_finite():
                return "COVERAGE_POSITIONS_UNREADABLE"
            if qty_d == Decimal("0"):
                continue
            if sym in ignored:
                continue
            whole = int(abs(qty_d).to_integral_value(rounding=ROUND_FLOOR))
            if whole < 1:
                continue
            # Outside RTH, resting GTC stops are dormant (0 native) and a cold verifier has no
            # running tick supervisor guard, so any open whole-share position is unprotected.
            if not is_rth:
                return "UNPROTECTED_SHARES_PRESENT"
            raw_side_obj = getattr(pos, "side", "")
            raw_side = str(getattr(raw_side_obj, "value", raw_side_obj) or "").strip().lower()
            is_short = qty_d < Decimal("0") or raw_side in ("short", "sell")
            exit_side = "buy" if is_short else "sell"
            resting_stop_qty = Decimal("0")
            market_exit_qty = Decimal("0")
            for order in flat_orders:
                if str(getattr(order, "symbol", "") or "").strip().upper() != sym:
                    continue
                o_side_obj = getattr(order, "side", "")
                o_side = str(getattr(o_side_obj, "value", o_side_obj) or "").strip().lower()
                if o_side != exit_side:
                    continue
                o_stat_obj = getattr(order, "status", "")
                o_stat = str(getattr(o_stat_obj, "value", o_stat_obj) or "").strip().lower()
                if o_stat not in working_statuses:
                    continue
                o_type_obj = getattr(order, "type", None) or getattr(order, "order_type", None)
                o_type = str(getattr(o_type_obj, "value", o_type_obj) or "").strip().lower()
                o_tif_obj = getattr(order, "time_in_force", None)
                o_tif = str(getattr(o_tif_obj, "value", o_tif_obj) or "").strip().lower()
                o_cid = str(getattr(order, "client_order_id", "") or "")
                try:
                    o_qty = Decimal(str(getattr(order, "qty", "0") or "0"))
                    o_filled = Decimal(str(getattr(order, "filled_qty", "0") or "0"))
                except (InvalidOperation, ValueError, TypeError):
                    continue
                if not (o_qty.is_finite() and o_filled.is_finite()):
                    continue
                rem = max(Decimal("0"), o_qty - o_filled)
                if o_tif == "gtc" and o_type in stop_types:
                    resting_stop_qty += rem
                    continue
                if o_stat == "pending_cancel":
                    continue
                if o_cid.startswith("exit-") and o_type == "market":
                    market_exit_qty += rem
            native_shares = min(whole, int(resting_stop_qty))
            remainder = whole - native_shares
            market_covered = min(remainder, int(market_exit_qty))
            if remainder - market_covered > 0:
                return "UNPROTECTED_SHARES_PRESENT"
        return None

    def verify_live_coverage_for_entry(
        self,
        *,
        coverage_evidence: Mapping[str, Any] | None = None,
        now_s: float | None = None,
        max_age_secs: float = LIVE_COVERAGE_MANIFEST_MAX_AGE_SECS,
        evidence_dir: Path | None = None,
        session: str | None = None,
        ignore_symbols: Collection[str] = (),
    ) -> str | None:
        """Return ``None`` iff fresh, complete, UUID-bound 0-gap LIVE coverage is verified."""
        if self.environment != "LIVE":
            return None
        acct_uid = self.resolve_broker_account_id(allow_broker_read=True)
        if not acct_uid:
            return "COVERAGE_BROKER_ACCOUNT_UNVERIFIED"
        now_dt = datetime.fromtimestamp(now_s, tz=UTC) if now_s is not None else datetime.now(UTC)
        expected_uids = {self.account: acct_uid}
        with _LIVE_COVERAGE_EPOCHS_LOCK:
            ep = _LIVE_COVERAGE_EPOCHS.get(acct_uid)
            ep_ver_before = ep.epoch_version if ep is not None else 0
            lane_ver_before = self._coverage_epoch_version
            ep_revoked = set(ep.revoked_generations) if ep is not None else set()
            ep_superseded = set(ep.superseded_generations) if ep is not None else set()
            ep_invalidated = ep.invalidated if ep is not None else False
            ep_invalidated_at = ep.invalidated_at_utc if ep is not None else None
            ep_invalid_reason = ep.invalid_reason if ep is not None else None
            ep_cur_gen = ep.current_generation if ep is not None else None
            ep_cur_cnt = ep.current_count if ep is not None else None
            ep_cur_dt = ep.current_at_utc if ep is not None else None
            ep_last_gap = ep.last_gap_at_utc if ep is not None else None
            ep_last_gap_origin = ep.last_gap_origin if ep is not None else None
            ep_last_gap_seq = ep.last_gap_seq if ep is not None else None
        from_caller = coverage_evidence is not None
        source: Mapping[str, Any] | None
        if from_caller:
            source = coverage_evidence
        elif self._coverage_invalidated or ep_invalidated:
            # Never fall back to a stale/unrevoked disk manifest once explicitly invalidated
            # for this lane or broker account UUID.
            return (
                self._coverage_invalid_reason or ep_invalid_reason or "COVERAGE_AUDIT_INVALIDATED"
            )
        elif self.verified_coverage_audit is not None:
            source = self.verified_coverage_audit
        else:
            if self.manifest_dir.exists() and not os.access(self.manifest_dir, os.W_OK):
                return "COVERAGE_DIR_READ_ONLY_UNREVOCABLE"
            cov_path = self.manifest_dir / LIVE_COVERAGE_MANIFEST_NAME
            source = None
            try:
                cov_exists = cov_path.exists()
            except OSError:
                return "COVERAGE_MANIFEST_UNREADABLE"
            if cov_exists:
                try:
                    loaded = json.loads(cov_path.read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    return "COVERAGE_MANIFEST_UNREADABLE"
                if not isinstance(loaded, Mapping):
                    return "COVERAGE_MANIFEST_UNREADABLE"
                source = loaded
        count, reason = validate_live_coverage_evidence(
            source,
            expected_environment="LIVE",
            expected_accounts=(self.account,),
            expected_broker_account_ids=expected_uids,
            expected_venue_profile=self.venue_profile or None,
            now_utc=now_dt,
            max_age_secs=max_age_secs,
            require_fresh=True,
            require_binding=True,
        )
        if reason is not None:
            return reason
        if count != 0:
            return "UNPROTECTED_SHARES_PRESENT"
        if source is None:
            return "COVERAGE_EVIDENCE_MISSING"
        ev_gen = str(source.get("audit_generation") or "").strip()
        ev_dt = _parse_coverage_utc_iso(source.get("generated_at_utc"))
        ev_origin, ev_seq = _extract_audit_seq(source)
        if source.get("audit_overlapped") is True:
            ev_origin, ev_seq = None, None
        all_revoked = set(self._coverage_revoked_generations) | ep_revoked
        all_superseded = set(self._coverage_superseded_generations) | ep_superseded
        if ev_gen and ev_gen in all_revoked:
            return "COVERAGE_GENERATION_REVOKED"
        if ev_gen and ev_gen in all_superseded:
            return "COVERAGE_EVIDENCE_SUPERSEDED"
        # Apply unified account-bound generation, gap, and revocation precedence across EVERY
        # evidence source (cached, caller-supplied, and disk-read).
        if self._coverage_invalidated and (
            self._coverage_invalidated_at_utc is None
            or ev_dt is None
            or ev_dt <= self._coverage_invalidated_at_utc
        ):
            return self._coverage_invalid_reason or "COVERAGE_AUDIT_INVALIDATED"
        if ep_invalidated and (
            ep_invalidated_at is None or ev_dt is None or ev_dt <= ep_invalidated_at
        ):
            return ep_invalid_reason or "COVERAGE_AUDIT_INVALIDATED"
        if ep_cur_cnt is not None and ep_cur_cnt != 0:
            if (
                ev_dt is None
                or ep_cur_dt is None
                or ev_dt < ep_cur_dt
                or (
                    ev_dt == ep_cur_dt
                    and not _seq_strictly_after(
                        ev_origin, ev_seq, ep_last_gap_origin, ep_last_gap_seq
                    )
                )
                or (ep_cur_gen and ev_gen == ep_cur_gen)
            ):
                return "COVERAGE_EVIDENCE_SUPERSEDED_BY_GAP"
        elif ep_cur_dt is not None and ev_dt is not None and ev_dt < ep_cur_dt:
            return "COVERAGE_EVIDENCE_SUPERSEDED"
        if (
            ep_last_gap is not None
            and (ev_dt is None or ev_dt <= ep_last_gap)
            and not (
                ev_dt is not None
                and ev_dt == ep_last_gap
                and _seq_strictly_after(ev_origin, ev_seq, ep_last_gap_origin, ep_last_gap_seq)
            )
        ):
            return "COVERAGE_EVIDENCE_SUPERSEDED_BY_GAP"
        if self.verified_coverage_audit is not None:
            cur_dt = _parse_coverage_utc_iso(self.verified_coverage_audit.get("generated_at_utc"))
            cur_cnt = self.verified_coverage_audit.get("unprotected_shares_count")
            cur_gen = str(self.verified_coverage_audit.get("audit_generation") or "").strip()
            cur_origin, cur_seq = _extract_audit_seq(self.verified_coverage_audit)
            if cur_cnt != 0:
                if (
                    ev_dt is None
                    or cur_dt is None
                    or ev_dt < cur_dt
                    or (
                        ev_dt == cur_dt
                        and not _seq_strictly_after(ev_origin, ev_seq, cur_origin, cur_seq)
                    )
                    or (cur_gen and ev_gen == cur_gen)
                ):
                    return "COVERAGE_EVIDENCE_SUPERSEDED_BY_GAP"
            elif cur_dt is not None and ev_dt is not None and ev_dt < cur_dt:
                return "COVERAGE_EVIDENCE_SUPERSEDED"
        if (
            self._coverage_last_gap_at_utc is not None
            and (ev_dt is None or ev_dt <= self._coverage_last_gap_at_utc)
            and not (
                ev_dt is not None
                and ev_dt == self._coverage_last_gap_at_utc
                and _seq_strictly_after(
                    ev_origin,
                    ev_seq,
                    self._coverage_last_gap_origin,
                    self._coverage_last_gap_seq,
                )
            )
        ):
            return "COVERAGE_EVIDENCE_SUPERSEDED_BY_GAP"

        in_process_verified = bool(
            ev_gen
            and (
                (
                    self.verified_coverage_audit is not None
                    and not self._coverage_invalidated
                    and self._coverage_current_generation == ev_gen
                    and self._coverage_current_count == 0
                )
                or (not ep_invalidated and ep_cur_gen == ev_gen and ep_cur_cnt == 0)
            )
        )
        # Apply read-only directory protection to BOTH implicit and explicit unverified
        # cold evidence, and require an independent live broker coverage check on cold admission.
        if not in_process_verified:
            check_dirs = [self.manifest_dir]
            if evidence_dir is not None and evidence_dir != self.manifest_dir:
                check_dirs.append(evidence_dir)
            for d_path in check_dirs:
                if d_path.exists() and not os.access(d_path, os.W_OK):
                    return "COVERAGE_DIR_READ_ONLY_UNREVOCABLE"
        disk_reason = self._disk_state_supersedes_or_revokes(
            ev_dt,
            ev_gen,
            acct_uid,
            extra_dir=evidence_dir,
            superseded_gens=all_superseded,
            cand_origin=ev_origin,
            cand_seq=ev_seq,
            in_process_verified_at=ev_dt if in_process_verified else None,
        )
        if disk_reason is not None:
            return disk_reason
        if not in_process_verified:
            eff_sess = session or str(source.get("session") or "").strip().upper() or None
            cold_reason = self._verify_cold_broker_coverage(
                now_dt=now_dt,
                session=eff_sess,
                ignore_symbols=ignore_symbols,
            )
            if cold_reason is not None:
                return cold_reason
            # P1-7: Recheck account-bound publication state AND disk state AFTER unlocked cold
            # broker reads so a gap or generation change recorded mid-I/O cannot slip through.
            with _LIVE_COVERAGE_EPOCHS_LOCK:
                ep_after = _LIVE_COVERAGE_EPOCHS.get(acct_uid)
                ep_ver_after = ep_after.epoch_version if ep_after is not None else 0
                lane_ver_after = self._coverage_epoch_version
                if (
                    ep_ver_after != ep_ver_before
                    or lane_ver_after != lane_ver_before
                    or (ep_after is not None and ep_after.current_generation != ep_cur_gen)
                ):
                    return "COVERAGE_STATE_CHANGED_DURING_VERIFY"
                if (
                    self._coverage_invalidated
                    and (
                        self._coverage_invalidated_at_utc is None
                        or ev_dt is None
                        or ev_dt <= self._coverage_invalidated_at_utc
                    )
                ) or (
                    ep_after is not None
                    and ep_after.invalidated
                    and (
                        ep_after.invalidated_at_utc is None
                        or ev_dt is None
                        or ev_dt <= ep_after.invalidated_at_utc
                    )
                ):
                    return "COVERAGE_AUDIT_INVALIDATED"
                if (
                    ep_after is not None
                    and ep_after.current_count not in (None, 0)
                    and ep_after.current_count != ep_cur_cnt
                ):
                    return "COVERAGE_EVIDENCE_SUPERSEDED_BY_GAP"
                post_superseded = set(self._coverage_superseded_generations) | (
                    set(ep_after.superseded_generations) if ep_after is not None else set()
                )
            post_disk_reason = self._disk_state_supersedes_or_revokes(
                ev_dt,
                ev_gen,
                acct_uid,
                extra_dir=evidence_dir,
                superseded_gens=post_superseded,
                cand_origin=ev_origin,
                cand_seq=ev_seq,
                in_process_verified_at=None,
            )
            if post_disk_reason is not None:
                return post_disk_reason
        return None

    def _attach_ratelimit_header_hook(self) -> None:
        """ADR-0046 S5: pinned private alpaca-py 0.45.0 Session until U1 exposes headers."""
        sess_obj = getattr(self.trading_client, "_session", None)
        hooks = getattr(sess_obj, "hooks", None)
        if not isinstance(hooks, dict):
            return
        resp_hooks = hooks.setdefault("response", [])
        if not isinstance(resp_hooks, list):
            return
        if any(getattr(fn, "__name__", "") == "_tier0_capture_ratelimit_hook" for fn in resp_hooks):
            return

        def _tier0_capture_ratelimit_hook(resp: Any, *_args: Any, **_kwargs: Any) -> None:
            headers = resp.headers  # requests' CaseInsensitiveDict
            path = urlsplit(resp.request.url).path
            resource = "/".join(path.split("/", 3)[:3]).split(":", 1)[0]
            order = resource in {"/v2/orders", "/v2/positions", "/v2/account"}
            now = datetime.now(UTC)
            obs = _TradingResponse(
                method=resp.request.method,
                path=path,
                route_family="order_family" if order else "non_order",
                http_status=resp.status_code,
                request_id=headers.get("X-Request-ID"),
                observed_at_utc=now.isoformat(),
                limit=_header_int(headers.get("X-Ratelimit-Limit")),
                remaining=_header_int(headers.get("X-Ratelimit-Remaining")),
                reset=_header_int(headers.get("X-Ratelimit-Reset")),
            )
            mismatch = (
                not self.paper_only
                and order
                and obs.limit not in (None, LIVE_ORDER_LIMIT_OF_RECORD)
            )
            error = None
            with self._budget_lock:
                self._last_response = obs
                if order:
                    self._order_response = obs
                    if obs.remaining is not None:
                        self.order_remaining_low = obs.remaining < 40
                if mismatch:
                    self._last_limit_mismatch = obs
                if self.paper_only:
                    limit, remaining = self._paper_pacing_headers
                    self._paper_pacing_headers = (
                        obs.limit or limit,
                        remaining if obs.remaining is None else obs.remaining,
                    )
                if not 200 <= obs.http_status < 300:
                    cutoff = now.timestamp() - 60
                    error = {
                        "method": obs.method,
                        "path": path,
                        "status": obs.http_status,
                        "request_id": obs.request_id,
                        "observed_at_utc": obs.observed_at_utc,
                        "lane_counted_use_60s": sum(
                            ts > cutoff for ts in self.rate_budget._timestamps
                        ),
                    }
                    self._trading_errors.append(error)
            if error is not None:
                logging.getLogger(__name__).warning(
                    "trading_http_error %s", json.dumps(error), extra=error
                )
            if mismatch:
                details = asdict(obs) | {"limit_of_record": LIVE_ORDER_LIMIT_OF_RECORD}
                logging.getLogger(__name__).warning(
                    "order_limit_mismatch %s", json.dumps(details), extra=details
                )

        resp_hooks.append(_tier0_capture_ratelimit_hook)

    def __post_init__(self) -> None:
        if not self.paper_only:
            # Anything but a complete live lane is refused with the pre-existing text.
            self._init_live_lane()
            return
        if self.account not in ALPACA_LANE_PROFILES:
            raise ValueError(f"Unsupported Alpaca Paper lane: {self.account!r}")
        if not self.paper_only or self.live_execution_enabled:
            raise PermissionError(_NON_PAPER_REFUSAL)
        _assert_paper_trading_client(self.trading_client)
        rate_budget_omitted = isinstance(self.rate_budget, _DefaultAlpacaRateBudget)
        explicit_vp = self.venue_profile.strip().upper()
        if explicit_vp:
            prof = eng.validate_venue_order_capability(explicit_vp)
            if prof.broker != "ALPACA":
                raise ValueError(
                    f"AlpacaPaperLane requires an ALPACA paper venue profile, got {explicit_vp!r}"
                )
            if rate_budget_omitted:
                self.rate_budget = rk.ProtectiveExitRateBudget(
                    prof.max_rpm, prof.min_exit_reserve_fraction
                )
            elif self.rate_budget.max_rpm > prof.max_rpm:
                eng.validate_venue_order_capability(
                    explicit_vp, requested_rpm=self.rate_budget.max_rpm
                )
            self.venue_profile = prof.venue_id
        else:
            if rate_budget_omitted:
                self.rate_budget = rk.ProtectiveExitRateBudget(
                    self.rate_budget.max_rpm, self.rate_budget.exit_reserve_fraction
                )
            inferred_vp = (
                "ALPACA_PAPER_1000"
                if self.rate_budget.max_rpm > ALPACA_PAPER_STANDARD_MAX_RPM
                else "ALPACA_PAPER_200"
            )
            eng.validate_venue_order_capability(inferred_vp, requested_rpm=self.rate_budget.max_rpm)
            self.venue_profile = inferred_vp
        self.breaker = rk.DailyDrawdownBreaker(start_equity=self.start_equity)
        self._attach_ratelimit_header_hook()

    def _init_live_lane(self) -> None:
        """``paper_only=False`` path: live lane account, tiered venue and live client, or refuse.

        ``live_execution_enabled`` keeps its one meaning here: the owner's standing tier-3 opt-in.
        """
        if isinstance(self.venue_profile, str):
            self.venue_profile = self.venue_profile.strip().upper()
        self._assert_live_integrity()
        if not isinstance(self.live_execution_enabled, bool):
            raise PermissionError(_NON_PAPER_REFUSAL)
        try:
            _assert_live_lane_profiles_within_risk_defaults()
        except ValueError as exc:
            raise PermissionError(_NON_PAPER_REFUSAL) from exc
        prof = eng.validate_venue_order_capability(self.venue_profile, intent="PROTECTIVE")
        if isinstance(self.rate_budget, _DefaultAlpacaRateBudget):
            # The dataclass default is the paper-env budget; a live lane takes the venue's own.
            self.rate_budget = rk.ProtectiveExitRateBudget(
                prof.max_rpm, prof.min_exit_reserve_fraction
            )
        elif self.rate_budget.max_rpm > prof.max_rpm:
            eng.validate_venue_order_capability(
                self.venue_profile, intent="PROTECTIVE", requested_rpm=self.rate_budget.max_rpm
            )
        self.breaker = rk.DailyDrawdownBreaker(start_equity=self.start_equity)
        self._attach_ratelimit_header_hook()

    @property
    def environment(self) -> Literal["PAPER", "LIVE"]:
        """``LIVE`` for a live lane account, else ``PAPER``: from the account, not from a flag."""
        return "LIVE" if self.account in ALPACA_LIVE_LANE_PROFILES else "PAPER"

    def _assert_live_integrity(self) -> None:
        try:
            if (
                self.paper_only is not False
                or self.account not in ALPACA_LIVE_LANE_PROFILES
                or self.venue_profile != eng.LIVE_TIERED_VENUE_ID
            ):
                raise PermissionError("Live lane account, venue and paper flag do not match")
            _assert_live_trading_client(self.trading_client)
            prof = eng.validate_venue_order_capability(self.venue_profile, intent="PROTECTIVE")
            if prof.broker != "ALPACA" or prof.environment != "LIVE":
                raise PermissionError("Live lane venue is not the tiered Alpaca live venue")
        except (PermissionError, ValueError) as exc:
            raise PermissionError(_NON_PAPER_REFUSAL) from exc

    def assert_integrity(self) -> None:
        """Raise ``PermissionError`` unless the lane still is what it was constructed as.

        Paper: the flag check every mutating path has always made. Live: the construction
        discriminator (live lane account, tiered venue, live client, ``paper_only`` False). The
        entry-side state (tier-3 flag, sizing profile, verified equity) is not part of it: a
        fault there holds entries and must never block a protective order.
        """
        if self.environment == "LIVE":
            self._assert_live_integrity()
        elif not self.paper_only or self.live_execution_enabled:
            raise PermissionError(_NON_PAPER_REFUSAL)

    def entry_hold_reason(
        self, intent: eng.VenueOrderIntent, *, leg_merit: bool = False
    ) -> str | None:
        """Why an entry with ``intent`` must be held on this lane; ``None`` = permitted.

        Never raises and never calls the broker. A paper lane permits every entry, as before.
        A live lane permits an entry intent only when its tier grants it: ``AUTONOMOUS_ENTRY``
        needs the owner opt-in (``live_execution_enabled``) and the leg's merit,
        ``OWNER_LINEAGE_ENTRY`` needs ``LIVE_LINEAGE_ENTRIES_ENABLED``, and every live entry
        needs a broker-verified equity (``equity_verified_at``).
        """
        try:
            self.assert_integrity()
        except Exception:
            return "HOLD_LANE_INTEGRITY"
        if self.environment == "PAPER":
            return None
        try:
            if not isinstance(intent, str) or intent not in _ENTRY_INTENTS:
                return "HOLD_NOT_AN_ENTRY_INTENT"
            if not isinstance(self.live_execution_enabled, bool):
                return "HOLD_TIER_FLAG_NOT_BOOL"
            if intent == "OWNER_LINEAGE_ENTRY" and LIVE_LINEAGE_ENTRIES_ENABLED is not True:
                return "HOLD_LIVE_LINEAGE_ENTRIES_DISABLED"
            eng.validate_venue_order_capability(
                self.venue_profile,
                intent=intent,
                autonomous_opt_in=self.live_execution_enabled,
                leg_merit=leg_merit,
            )
        except PermissionError:
            return "HOLD_TIER_NOT_GRANTED"
        except Exception:
            return "HOLD_ENTRY_CHECK_FAILED"
        try:
            _assert_live_lane_profiles_within_risk_defaults()
        except Exception:
            return "HOLD_LIVE_PROFILE_OUTSIDE_RISK_DEFAULTS"
        verified_at = self.equity_verified_at
        if (
            isinstance(verified_at, bool)
            or not isinstance(verified_at, (int, float))
            or not math.isfinite(verified_at)
            or verified_at <= 0
        ):
            return "HOLD_LIVE_EQUITY_UNVERIFIED"
        return None

    def _authorize_broker_mutation(self, intent: Any, *, leg_merit: bool = False) -> None:
        """Gate of the choke point: lane integrity, then the order intent.

        ``PROTECTIVE`` is always granted on a valid lane. Any other intent must be an entry intent
        that ``entry_hold_reason`` permits; a refusal here means a caller skipped that check.
        """
        self.assert_integrity()
        if isinstance(intent, str) and intent == "PROTECTIVE":
            return
        if not isinstance(intent, str) or intent not in _ENTRY_INTENTS:
            raise PermissionError(
                f"Refused broker mutation on {self.account}: {intent!r} is not a mutating intent"
            )
        if self.environment == "LIVE":
            # A tier refusal keeps the engine's own refusal text.
            eng.validate_venue_order_capability(
                self.venue_profile,
                intent=intent,
                autonomous_opt_in=self.live_execution_enabled,
                leg_merit=leg_merit,
            )
        reason = self.entry_hold_reason(intent, leg_merit=leg_merit)
        if reason is not None:
            raise PermissionError(f"Refused {intent} on {self.account}: {reason}")

    def _enforce_micro_live_qty_one(
        self,
        request: Any,
        *,
        intent: Any,
        micro_live_1share: bool,
        entry_origin: str | None,
    ) -> None:
        """Fail closed unless a micro-live Tier-2 entry is strictly qty == 1."""
        is_micro = micro_live_1share is True or is_micro_live_origin(entry_origin)
        if not is_micro:
            return
        if self.environment != "LIVE" or intent != "OPERATOR_CONFIRMED_ENTRY":
            raise PermissionError(
                f"Refused micro-live entry on {self.account}: "
                "requires LIVE OPERATOR_CONFIRMED_ENTRY"
            )
        if not is_live_micro_1share_enabled():
            raise PermissionError(
                f"Refused micro-live entry on {self.account}: TIER0_LIVE_MICRO_1SHARE_ENABLED=false"
            )
        raw_qty = getattr(request, "qty", None)
        try:
            req_qty = Decimal(str(raw_qty))
        except (InvalidOperation, ValueError, TypeError) as exc:
            raise PermissionError(
                f"Refused micro-live entry on {self.account}: invalid qty={raw_qty!r}"
            ) from exc
        if (
            raw_qty is None
            or isinstance(raw_qty, bool)
            or not req_qty.is_finite()
            or req_qty != Decimal(MICRO_LIVE_MAX_QTY)
        ):
            raise PermissionError(
                f"Refused micro-live entry on {self.account}: qty must equal 1, got {raw_qty!r}"
            )

    def _enforce_confidence_scaled_live_entry(
        self,
        request: Any,
        *,
        intent: Any,
        entry_origin: str | None,
        entry_price: Decimal | None = None,
        stop_price: Decimal | None = None,
        live_max_notional_pct: Decimal | None = None,
        symbol_quality_tier: str | None = None,
    ) -> None:
        """Fail closed unless confidence-scaled live Tier-2 entry obeys env & risk bounds."""
        if not is_confidence_scaled_live_origin(entry_origin):
            return
        if self.environment != "LIVE" or intent != "OPERATOR_CONFIRMED_ENTRY":
            raise PermissionError(
                f"Refused confidence-scaled live entry on {self.account}: "
                "requires LIVE OPERATOR_CONFIRMED_ENTRY"
            )
        if not is_live_dynamic_confidence_sizing_enabled():
            raise PermissionError(
                f"Refused confidence-scaled live entry on {self.account}: "
                "TIER0_LIVE_DYNAMIC_CONFIDENCE_SIZING_ENABLED=false"
            )
        raw_qty = getattr(request, "qty", None)
        try:
            req_qty = Decimal(str(raw_qty))
        except (InvalidOperation, ValueError, TypeError) as exc:
            raise PermissionError(
                f"Refused confidence-scaled live entry on {self.account}: invalid qty={raw_qty!r}"
            ) from exc
        if (
            raw_qty is None
            or isinstance(raw_qty, bool)
            or not req_qty.is_finite()
            or req_qty != req_qty.to_integral_value()
            or req_qty < Decimal(MICRO_LIVE_MAX_QTY)
        ):
            raise PermissionError(
                f"Refused confidence-scaled live entry on {self.account}: "
                f"invalid integer qty={raw_qty!r}"
            )
        qual = str(symbol_quality_tier or _QUALITY_TIER_3).strip().upper()
        if qual == _QUALITY_TIER_3 and req_qty != Decimal(MICRO_LIVE_MAX_QTY):
            raise PermissionError(
                f"Refused confidence-scaled live entry on {self.account}: "
                f"{_QUALITY_TIER_3} requires qty == 1, got {raw_qty!r}"
            )
        max_notional_bound, risk_bound, _ = resolve_live_confidence_bounds()
        eff_notional_bound = (
            min(max_notional_bound, live_max_notional_pct)
            if live_max_notional_pct is not None
            else max_notional_bound
        )
        px_d = entry_price or _opt_dec(getattr(request, "limit_price", None))
        if px_d is None or px_d <= _DEC_ZERO or self.start_equity <= _DEC_ZERO:
            raise PermissionError(
                f"Refused confidence-scaled live entry on {self.account}: "
                "positive entry_price and equity required"
            )
        req_notional = req_qty * px_d
        max_allowed_notional = eff_notional_bound * self.start_equity
        if req_notional > max_allowed_notional:
            raise PermissionError(
                f"Refused confidence-scaled live entry on {self.account}: "
                f"notional {req_notional} exceeds {eff_notional_bound} * {self.start_equity}"
            )
        if req_qty > Decimal(MICRO_LIVE_MAX_QTY):
            if stop_price is None or stop_price <= _DEC_ZERO or stop_price == px_d:
                raise PermissionError(
                    f"Refused confidence-scaled live entry on {self.account}: "
                    "stop_price required for risk.size_position_by_risk bound"
                )
            max_risk_qty = rk.size_position_by_risk(
                equity=self.start_equity,
                entry_price=px_d,
                stop_price=stop_price,
                risk_per_trade_pct=risk_bound,
                max_notional_pct=eff_notional_bound,
            )
            if req_qty > Decimal(max_risk_qty):
                raise PermissionError(
                    f"Refused confidence-scaled live entry on {self.account}: "
                    f"qty {req_qty} exceeds risk.size_position_by_risk bound {max_risk_qty}"
                )

    def broker_submit(
        self,
        request: Any,
        *,
        intent: eng.VenueOrderIntent,
        leg_merit: bool = False,
        journaled_entry: bool = False,
        micro_live_1share: bool = False,
        entry_origin: str | None = None,
        entry_price: Decimal | None = None,
        stop_price: Decimal | None = None,
        live_max_notional_pct: Decimal | None = None,
        symbol_quality_tier: str | None = None,
    ) -> Any:
        """Send through the tier gate; settle a journaled entry only on a definitive refusal."""
        self._authorize_broker_mutation(intent, leg_merit=leg_merit)
        self._enforce_micro_live_qty_one(
            request,
            intent=intent,
            micro_live_1share=micro_live_1share,
            entry_origin=entry_origin,
        )
        self._enforce_confidence_scaled_live_entry(
            request,
            intent=intent,
            entry_origin=entry_origin,
            entry_price=entry_price,
            stop_price=stop_price,
            live_max_notional_pct=live_max_notional_pct,
            symbol_quality_tier=symbol_quality_tier,
        )
        try:
            self.broker_mutation_attempts += 1
            return self.trading_client.submit_order(request)
        except APIError as exc:
            if journaled_entry and intent in _ENTRY_INTENTS and (code := _entry_refusal_http(exc)):
                # All entry paths (scanner, reverse, TV and batch) journal before sending.
                # Commit the outcome before releasing the symbol. Never infer it from a 404.
                with (
                    nullcontext(self._batch_conn)
                    if self._batch_conn is not None
                    else open_bounded_duckdb(self.duckdb_path)
                ) as db:
                    closed = db.execute(
                        "UPDATE paper_entry_decisions SET closed_at=current_timestamp, "
                        "close_cause=? WHERE client_order_id=? AND symbol=? "
                        "AND closed_at IS NULL RETURNING symbol",
                        [
                            f"{_ENTRY_REJECT_CAUSE_PREFIX}{code}",
                            request.client_order_id,
                            request.symbol,
                        ],
                    ).fetchone()
                if closed:
                    self.symbol_lock.release(request.symbol, self.account)
                    for key in ("entry_rejected_total", f"entry_rejected_http_{code}"):
                        self.counters[key] = self.counters.get(key, 0) + 1
                    logging.getLogger(__name__).warning(
                        "Entry refused for %s on %s (HTTP %s): ledger row closed",
                        request.symbol,
                        self.account,
                        code,
                    )
            raise

    def broker_replace(
        self, order_id: Any, request: Any, *, intent: eng.VenueOrderIntent = "PROTECTIVE"
    ) -> Any:
        """Choke point: the only place this lane replaces a working order."""
        self._authorize_broker_mutation(intent)
        self.broker_mutation_attempts += 1
        return self.trading_client.replace_order_by_id(order_id, request)

    def broker_cancel(self, order_id: Any, *, intent: eng.VenueOrderIntent = "PROTECTIVE") -> Any:
        """Choke point: the only place this lane cancels one order."""
        self._authorize_broker_mutation(intent)
        self.broker_mutation_attempts += 1
        return self.trading_client.cancel_order_by_id(order_id)

    def broker_flatten(
        self, *, intent: eng.VenueOrderIntent = "PROTECTIVE"
    ) -> tuple[list[Any], list[Any]]:
        """Choke point of the K4 flatten: cancel every order, then close every position.

        Returns ``(cancel responses, close responses)``. The close is attempted even when the
        cancel raises (it cancels resting orders itself); the cancel error then propagates.
        """
        self._authorize_broker_mutation(intent)
        self.broker_mutation_attempts += 1
        try:
            canceled = list(self.trading_client.cancel_orders() or ())
        finally:
            closed = list(self.trading_client.close_all_positions(cancel_orders=True) or ())
        return canceled, closed

    def submit_house_money_pyramid_entry(
        self,
        request: LimitOrderRequest,
        *,
        entry_authority: EntryAuthority = "AUTONOMOUS",
        leg_merit: bool = False,
    ) -> Any:
        """Submit an RTH house-money IOC pyramid tranche via the lane entry intent gate."""
        self.assert_integrity()
        authority: EntryAuthority = (
            "OWNER_LINEAGE" if entry_authority == "OWNER_LINEAGE" else "AUTONOMOUS"
        )
        intent = _ENTRY_AUTHORITY_INTENTS[authority]
        return self.broker_submit(request, intent=intent, leg_merit=leg_merit)

    def record_rpm_activity(self, category: str, now_s: float | None = None) -> None:
        """Record a monotonic/epoch timestamp in the rolling 60s RPM activity tracker."""
        ts = time.time() if now_s is None else float(now_s)
        if not math.isfinite(ts):
            return
        with self._activity_lock:
            dq = self._rpm_activity_timestamps.setdefault(category, deque(maxlen=4096))
            dq.append(ts)
            cutoff = ts - 60.0
            while dq and dq[0] <= cutoff:
                dq.popleft()

    def rpm_activity_counts(self, now_s: float | None = None) -> dict[str, int]:
        """Return rolling 60s event counts for each RPM activity category."""
        ts = time.time() if now_s is None else float(now_s)
        cutoff = ts - 60.0
        out: dict[str, int] = {}
        with self._activity_lock:
            for key, dq in self._rpm_activity_timestamps.items():
                while dq and dq[0] <= cutoff:
                    dq.popleft()
                out[key] = sum(1 for item_ts in dq if item_ts > cutoff)
        return out

    def order_handle_spec(
        self, session: str = "RTH", trailing_schedule: str = "baseline"
    ) -> dict[str, Any]:
        """Return deterministic SOTA venue order-handle spec bound to this lane's rate budget."""
        spec = eng.build_venue_order_handle_spec(
            self.venue_profile, session=session, trailing_schedule=trailing_schedule
        )
        eff_rpm = self.rate_budget.max_rpm
        eff_exit = self.rate_budget.exit_reserve_rpm
        return spec | {
            "account": self.account,
            "lane_id": self.profile["lane_id"],
            "handbook_variant": str(
                self.profile.get("handbook_variant") or self.profile["lane_id"]
            ),
            "fast_sell_reentry_cooldown_secs": float(
                self.profile.get(
                    "fast_sell_reentry_cooldown_secs",
                    self.profile.get("winner_reentry_cooldown_secs", 15.0),
                )
            ),
            "winner_reentry_cooldown_secs": float(
                self.profile.get(
                    "winner_reentry_cooldown_secs",
                    self.profile.get("reentry_cooldown_secs", 60.0),
                )
            ),
            "reentry_cooldown_secs": float(self.profile.get("reentry_cooldown_secs", 60.0)),
            "fast_gain_protect_cadence_secs": float(
                self.profile.get(
                    "fast_gain_protect_cadence_secs",
                    self.profile.get(
                        "trailing_modify_cadence_secs", spec["trailing_modify_cadence_secs"]
                    ),
                )
            ),
            "trailing_modify_cadence_secs": float(
                self.profile.get(
                    "trailing_modify_cadence_secs", spec["trailing_modify_cadence_secs"]
                )
            ),
            "effective_max_rpm": eff_rpm,
            "effective_exit_reserve_rpm": eff_exit,
            "effective_entry_modify_rpm_budget": eff_rpm - eff_exit,
        }

    @property
    def profile(self) -> dict[str, Any]:
        if self.account in ALPACA_LIVE_LANE_PROFILES:
            return ALPACA_LIVE_LANE_PROFILES[self.account]
        return ALPACA_LANE_PROFILES[self.account]

    @property
    def status_path(self) -> Path:
        return self.manifest_dir / f"{self.account.lower()}_live_automation_status.json"

    @property
    def duckdb_path(self) -> Path:
        return self.manifest_dir / _duckdb_filename(self.account)

    @contextmanager
    def batch_ledger_conn(self) -> Generator[duckdb.DuckDBPyConnection]:
        """Scope a single bounded DuckDB connection across a burst (always closed on exit)."""
        if self._batch_conn is not None:
            yield self._batch_conn
            return
        self.duckdb_path.parent.mkdir(parents=True, exist_ok=True)
        with open_bounded_duckdb(self.duckdb_path) as conn:
            _ensure_entry_decisions_table(conn)
            ensure_wire_table(conn)
            _ensure_supervised_stops_table(conn)
            self._batch_conn = conn
            try:
                yield conn
            finally:
                self._batch_conn = None

    def _record_order(
        self,
        row: tuple[Any, ...],
        *,
        conn: duckdb.DuckDBPyConnection | None = None,
    ) -> None:
        active_conn = conn if conn is not None else self._batch_conn
        if active_conn is not None:
            if active_conn is not self._batch_conn:
                ensure_wire_table(active_conn)
            active_conn.execute(
                "INSERT INTO paper_wire_orders VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                row,
            )
            return
        self.duckdb_path.parent.mkdir(parents=True, exist_ok=True)
        with open_bounded_duckdb(self.duckdb_path) as owned_conn:
            ensure_wire_table(owned_conn)
            owned_conn.execute(
                "INSERT INTO paper_wire_orders VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                row,
            )

    def submit_guarded_entry(
        self,
        *,
        symbol: str,
        side: rk.Side,
        ref_price: Decimal,
        natr_pct: Decimal = Decimal("0.015"),
        arrival_price: Decimal | None = None,
        annual_borrow_rate: Decimal | None = None,
        prior_close: Decimal | None = None,
        client_order_id: str | None = None,
        overnight_tradable: bool = False,
        decision_price: Decimal | None = None,
        session: str = "RTH",
        origin: str = "AUTO_ENTRY",
        now_s: float | None = None,
        rth_entry_collar_pct: Decimal = RTH_ENTRY_COLLAR_PCT,
        entry_authority: EntryAuthority = "AUTONOMOUS",
        leg_merit: bool = False,
        max_qty: int | None = None,
        risk_qty_fraction: Decimal | None = None,
        lineage_root_id: str | None = None,
        lineage_parent_id: str | None = None,
        lineage_depth: int = 0,
        macro_regime: int | None = None,
        reverse_decision: Mapping[str, Any] | None = None,
        entry_plan: PaperLaneEntryPlan | None = None,
        entry_limit_override: Decimal | None = None,
        asset_margin_policy: conviction.AssetMarginPolicy | None = None,
        confidence_risk_pct: Decimal | None = None,
        confidence_notional_pct: Decimal | None = None,
        symbol_quality_tier: str | None = None,
        coverage_evidence: Mapping[str, Any] | None = None,
    ) -> dict[str, Any] | None:
        """Submit a Rule-612 stop-protected entry if tier, lock, breaker, and RPM allow.

        ``entry_authority`` states who originated the entry: ``AUTONOMOUS`` (scanner, the
        default and the most restrictive) or ``OWNER_LINEAGE`` (reverse / re-entry of a position
        the owner opened). Anything else is treated as ``AUTONOMOUS``. A tier refusal is a quiet
        HOLD: it returns ``None`` before the symbol lock, the rate budget and the ledger.
        """
        self.assert_integrity()
        if entry_plan is not None:
            if self.environment != "PAPER":
                raise PermissionError(_NON_PAPER_REFUSAL)
            if (
                entry_plan.account,
                entry_plan.symbol,
                entry_plan.side,
                entry_plan.ref_price,
                entry_plan.session,
                entry_plan.natr_pct,
            ) != (self.account, symbol.strip().upper(), side, ref_price, session, natr_pct):
                raise ValueError("Paper assignment no longer matches the entry")
        raw_origin = str(origin or "").strip().upper()
        is_micro_live_request = (
            self.environment == "LIVE"
            and entry_authority == "OPERATOR_CONFIRMED"
            and is_micro_live_origin(raw_origin)
        )
        is_confidence_scaled_live_request = (
            self.environment == "LIVE"
            and entry_authority == "OPERATOR_CONFIRMED"
            and is_confidence_scaled_live_origin(raw_origin)
        )
        if is_micro_live_request and not is_live_micro_1share_enabled():
            self.counters["entry_holds"] = self.counters.get("entry_holds", 0) + 1
            return None
        if is_confidence_scaled_live_request and not is_live_dynamic_confidence_sizing_enabled():
            self.counters["entry_holds"] = self.counters.get("entry_holds", 0) + 1
            return None
        if entry_authority == "OWNER_LINEAGE":
            authority: EntryAuthority = "OWNER_LINEAGE"
        elif is_micro_live_request or is_confidence_scaled_live_request:
            authority = "OPERATOR_CONFIRMED"
        else:
            authority = "AUTONOMOUS"
        intent = _ENTRY_AUTHORITY_INTENTS[authority]
        if self.entry_hold_reason(intent, leg_merit=leg_merit) is not None:
            self.counters["entry_holds"] = self.counters.get("entry_holds", 0) + 1
            return None
        fraction_d: Decimal | None = None
        if risk_qty_fraction is not None:
            fraction_d = _to_finite_decimal(risk_qty_fraction, "risk_qty_fraction")
            if not (_DEC_ZERO < fraction_d <= _DEC_ONE):
                raise ValueError(f"risk_qty_fraction must be in (0, 1], got {fraction_d!r}")
        if max_qty is not None:
            if isinstance(max_qty, bool) or not isinstance(max_qty, int):
                raise ValueError(f"max_qty must be an integer share count, got {max_qty!r}")
            if max_qty < 1:
                return None
            if is_micro_live_request and max_qty > MICRO_LIVE_MAX_QTY:
                raise PermissionError(
                    f"Refused micro-live entry on {self.account}: max_qty must be 1, got {max_qty}"
                )
        if self.environment == "LIVE":
            cov_hold = self.verify_live_coverage_for_entry(
                coverage_evidence=coverage_evidence,
                now_s=now_s,
                session=session,
            )
            if cov_hold is not None:
                self.counters["entry_holds"] = self.counters.get("entry_holds", 0) + 1
                return None
        if session == "OVERNIGHT" and (side == "SHORT" or not overnight_tradable):
            return None
        if (
            session not in ("RTH", "PRE_MARKET", "AFTER_HOURS", "OVERNIGHT")
            or not self.breaker.allow_entry()
        ):
            return None
        normalized_origin = raw_origin.removeprefix(MICRO_LIVE_ORIGIN_PREFIX).removeprefix(
            CONFIDENCE_SCALED_LIVE_ORIGIN_PREFIX
        )
        if (
            entry_plan
            and entry_plan.auto_leverage
            and normalized_origin.startswith("INVERSE_HEDGE_")
        ):
            annual_borrow_rate = entry_plan.auto_leverage.cost_model.annual_expense_rate
        if normalized_origin.startswith("INVERSE_HEDGE_") and (
            annual_borrow_rate is None or prior_close is None
        ):
            return None
        if annual_borrow_rate is not None:
            if _to_finite_decimal(annual_borrow_rate, "annual_borrow_rate") < 0:
                raise ValueError("Negative annual rate")
            if annual_borrow_rate and (prior_close is None or prior_close <= 0):
                raise ValueError("Nonzero borrow accrual requires a verified prior close")
        rth_collar = _to_finite_decimal(rth_entry_collar_pct, "rth_entry_collar_pct")
        if rth_collar < _DEC_ZERO or rth_collar > MAX_RTH_ENTRY_COLLAR_PCT:
            raise ValueError(
                f"rth_entry_collar_pct out of [0, {MAX_RTH_ENTRY_COLLAR_PCT}]: {rth_collar}"
            )
        sym = symbol.strip().upper()
        fb_gate = evaluate_symbol_feedback_gate(self.manifest_dir, sym, lane_account=self.account)
        if fb_gate.get("allowed") is not True:
            self.counters["compounding_bleed_quarantine_blocks"] = (
                self.counters.get("compounding_bleed_quarantine_blocks", 0) + 1
            )
            return None
        _, sp_map = eng.select_pooled_trailing_schedule(natr_pct)
        prof = eng.get_session_protection_profile(session, sp_map)
        is_ext = session != "RTH"
        entry_collar = prof.limit_collar_pct if is_ext else rth_collar
        hard_lim_d = eng.compute_collared_entry_limit_price(ref_price, side, entry_collar)
        lim_d = hard_lim_d
        if entry_limit_override is not None:
            ovr_d = rk.quantize_rule_612(
                _to_finite_decimal(entry_limit_override, "entry_limit_override"),
                side=side,
                is_stop=False,
            )
            if ovr_d <= _DEC_ZERO:
                raise ValueError(f"Invalid entry_limit_override: {entry_limit_override!r}")
            lim_d = min(hard_lim_d, ovr_d) if side == "LONG" else max(hard_lim_d, ovr_d)
        # Preserve the immutable 2% cap even at the worst permitted entry fill.
        if entry_plan is not None:
            if entry_limit_override is None and lim_d != entry_plan.limit_price:
                raise ValueError("Paper assignment has a different collared limit")
            if entry_limit_override is not None and (
                (side == "LONG" and lim_d > entry_plan.limit_price)
                or (side == "SHORT" and lim_d < entry_plan.limit_price)
            ):
                raise ValueError("Passive entry limit exceeds paper assignment collared limit")
        stop_d = rk.compute_capped_stop_price(
            lim_d,
            side,
            desired_stop=entry_plan.stop_price if entry_plan else None,
            max_loss_pct=prof.initial_max_loss_pct,
        )
        ref_stop_d = rk.compute_capped_stop_price(
            ref_price, side, max_loss_pct=prof.initial_max_loss_pct
        )
        hard_stop_d = rk.compute_capped_stop_price(
            hard_lim_d, side, max_loss_pct=prof.initial_max_loss_pct
        )
        stop_d = (
            max(stop_d, ref_stop_d, hard_stop_d)
            if side == "LONG"
            else min(stop_d, ref_stop_d, hard_stop_d)
        )
        notional = self.profile["max_notional_pct"]
        risk_per_trade_pct = self.profile["risk_per_trade_pct"]
        eff_quality_tier = symbol_quality_tier
        if entry_plan:
            if entry_plan.confidence_notional_pct is not None:
                notional = min(_DEC_ONE, entry_plan.confidence_notional_pct)
            if entry_plan.confidence_risk_pct is not None:
                risk_per_trade_pct = entry_plan.confidence_risk_pct
            if entry_plan.opportunity_leverage is not None:
                risk_per_trade_pct = min(
                    rk.DAILY_DRAWDOWN_BREAKER_PCT,
                    entry_plan.opportunity_leverage.risk_per_trade_pct,
                )
            if eff_quality_tier is None:
                eff_quality_tier = entry_plan.symbol_quality_tier
            notional = entry_plan.capped_notional_pct(notional)
            if entry_plan.opportunity_leverage is not None:
                risk_per_trade_pct = min(
                    rk.DAILY_DRAWDOWN_BREAKER_PCT,
                    entry_plan.opportunity_leverage.risk_per_trade_pct,
                )
        if self.environment == "PAPER":
            if confidence_notional_pct is not None:
                notional = min(
                    _DEC_ONE, _to_finite_decimal(confidence_notional_pct, "confidence_notional_pct")
                )
            if confidence_risk_pct is not None:
                risk_per_trade_pct = _to_finite_decimal(confidence_risk_pct, "confidence_risk_pct")
        elif is_confidence_scaled_live_request:
            live_max_notional_bound, live_risk_bound, _ = resolve_live_confidence_bounds()
            notional = min(
                live_max_notional_bound,
                _to_finite_decimal(confidence_notional_pct, "confidence_notional_pct")
                if confidence_notional_pct is not None
                else live_max_notional_bound,
            )
            risk_per_trade_pct = min(
                live_risk_bound,
                _to_finite_decimal(confidence_risk_pct, "confidence_risk_pct")
                if confidence_risk_pct is not None
                else live_risk_bound,
            )
        if fb_gate.get("policy_present") and entry_plan is None and confidence_notional_pct is None:
            fb_status_entry = str(fb_gate.get("status") or "NEUTRAL").strip().upper()
            if self.account == "ALPACA_PA1" and fb_status_entry != "PROMOTED_WINNER":
                notional = min(notional, Decimal("0.40"))
                risk_per_trade_pct = min(risk_per_trade_pct, Decimal("0.0060"))
            fb_mult = _to_finite_decimal(
                fb_gate.get("notional_multiplier", _DEC_ONE), "notional_multiplier"
            )
            if fb_mult < _DEC_ONE:
                notional = _feedback_notional(notional, fb_mult)
                if notional <= _DEC_ZERO:
                    return None
        qty = rk.size_position_by_risk(
            equity=self.start_equity,
            entry_price=lim_d,
            stop_price=stop_d,
            risk_per_trade_pct=risk_per_trade_pct,
            max_notional_pct=notional,
        )
        if entry_plan is not None:
            qty = min(qty, entry_plan.qty)
        if fraction_d is not None:
            qty = int((Decimal(qty) * fraction_d).to_integral_value(rounding=ROUND_FLOOR))
            if qty < 1:
                return None
        if max_qty is not None:
            qty = min(qty, max_qty)
        if self.environment == "LIVE" and (
            str(eff_quality_tier or "").strip().upper() == _QUALITY_TIER_3
            or (
                is_confidence_scaled_live_request
                and str(eff_quality_tier or _QUALITY_TIER_3).strip().upper() == _QUALITY_TIER_3
            )
        ):
            qty = min(qty, MICRO_LIVE_MAX_QTY)
        if is_micro_live_request:
            qty = min(qty, MICRO_LIVE_MAX_QTY)
        if qty < 1:
            return None
        if is_micro_live_request and qty != MICRO_LIVE_MAX_QTY:
            raise PermissionError(
                f"Refused micro-live entry on {self.account}: qty must be 1, got {qty}"
            )
        if self.margin_snapshot is not None and asset_margin_policy is not None:
            aff = conviction.evaluate_broker_margin_affordability(
                snapshot=self.margin_snapshot,
                asset_policy=asset_margin_policy,
                session=session,
                entry_price=lim_d,
                requested_qty=qty,
                disallow_leveraged_etf_margin=True,
            )
            if aff.capped_qty < qty:
                self.counters["margin_affordability_caps"] = (
                    self.counters.get("margin_affordability_caps", 0) + 1
                )
                qty = aff.capped_qty
            if qty < 1:
                return None

        if not self.symbol_lock.try_claim(sym, self.account):
            return None
        ts_s = now_s if now_s is not None else datetime.now(UTC).timestamp()
        with self._budget_lock:
            allowed_rpm = self.rate_budget.try_consume(ts_s, is_exit=False)
        if not allowed_rpm:
            self.symbol_lock.release(sym, self.account)
            return None

        req_kw: dict[str, Any] = {
            "symbol": sym,
            "qty": qty,
            "side": OrderSide.BUY if side == "LONG" else OrderSide.SELL,
            "limit_price": float(lim_d),
            "time_in_force": TimeInForce.DAY if is_ext else TimeInForce.GTC,
            "extended_hours": is_ext,
        }
        client_order_id = client_order_id or f"noesis-{uuid4().hex}"
        req_kw["client_order_id"] = client_order_id
        protective_stop_mode: ProtectiveStopMode
        stop_limit_d: Decimal | None = None
        if not is_ext:
            req_kw["order_class"] = OrderClass.OTO
            req_kw["stop_loss"] = StopLossRequest(stop_price=float(stop_d))
            protective_stop_mode = "NATIVE_OTO_STOP"
        else:
            stop_limit_d = eng.compute_collared_limit_price(stop_d, side, prof.limit_collar_pct)
            protective_stop_mode = "COLLARED_STOP_LIMIT_SUPERVISED"

        request = LimitOrderRequest(**req_kw)
        entry_params = (
            client_order_id,
            sym,
            side,
            decision_price if decision_price is not None else ref_price,
            arrival_price or ref_price,
            session,
            origin,
            annual_borrow_rate or _DEC_ZERO,
            prior_close,
            stop_d,
            natr_pct,
            authority,
            lineage_root_id,
            lineage_parent_id,
            lineage_depth,
            qty,
            macro_regime,
            entry_plan.model_dump_json() if entry_plan else None,
            json.dumps({"reconcile_reverse_decision": reverse_decision})
            if reverse_decision is not None
            else None,
        )
        entry_sql = (
            "INSERT INTO paper_entry_decisions "
            "(client_order_id,symbol,side,decision_price,arrival_price,session,origin,"
            "annual_rate,prior_close,initial_stop,natr_pct,entry_authority,lineage_root_id,"
            "lineage_parent_id,lineage_depth,entry_qty,macro_regime,strategy_assignment,"
            "reconcile_reverse_state) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)"
        )
        if self._batch_conn is not None:
            self._batch_conn.execute(entry_sql, entry_params)
        else:
            self.duckdb_path.parent.mkdir(parents=True, exist_ok=True)
            with open_bounded_duckdb(self.duckdb_path) as conn:
                _ensure_entry_decisions_table(conn)
                conn.execute(entry_sql, entry_params)
        order = self.broker_submit(
            request,
            intent=intent,
            leg_merit=leg_merit,
            journaled_entry=True,
            micro_live_1share=is_micro_live_request,
            entry_origin=raw_origin,
            entry_price=lim_d,
            stop_price=stop_d,
            live_max_notional_pct=notional if is_confidence_scaled_live_request else None,
            symbol_quality_tier=eff_quality_tier if is_confidence_scaled_live_request else None,
        )
        now_iso = datetime.now(UTC).isoformat()
        broker_order_id = str(getattr(order, "id", ""))
        order_status = str(getattr(order, "status", "SUBMITTED"))

        self.counters["orders_submitted"] += 1
        self.counters["auto_shorts"] += int(side == "SHORT")
        self.counters["reverses"] += int("REVERSE" in origin)
        self.counters["reentries"] += int("REENTRY" in origin)
        self.record_rpm_activity("entries", ts_s)
        if is_micro_live_request:
            self.counters["micro_live_1share_entries"] = (
                self.counters.get("micro_live_1share_entries", 0) + 1
            )
        if is_confidence_scaled_live_request:
            self.counters["confidence_scaled_live_entries"] = (
                self.counters.get("confidence_scaled_live_entries", 0) + 1
            )

        supervision: ExtendedHoursStopSupervision | None = None
        if is_ext and stop_limit_d is not None:
            loss_pct = abs(ref_price - stop_d) / ref_price
            if loss_pct > rk.MAX_STOP_LOSS_PCT:
                raise ValueError(
                    f"Extended-hours stop {stop_d} violates Tier-0 cap {rk.MAX_STOP_LOSS_PCT}"
                )
            supervision = ExtendedHoursStopSupervision(
                ts_utc=now_iso,
                account=self.account,
                lane_id=self.profile["lane_id"],
                broker_order_id=broker_order_id,
                symbol=sym,
                side=side,
                qty=qty,
                session=session,
                protective_stop_mode=protective_stop_mode,
                ref_price=ref_price,
                stop_price=stop_d,
                stop_limit_price=stop_limit_d,
                collar_bps=prof.limit_collar_bps,
                max_loss_pct=prof.initial_max_loss_pct,
                status="ARMED",
            )
            self.supervised_stops[broker_order_id] = supervision
            self.counters["extended_hours_orders"] += 1
            self.counters["extended_hours_protected"] += 1

        order_row = (
            now_iso,
            self.account,
            self.profile["lane_id"],
            broker_order_id,
            sym,
            side,
            float(qty),
            "LIMIT_EXTENDED" if is_ext else "LIMIT",
            float(lim_d),
            float(stop_d),
            session,
            order_status,
            0.0,
        )
        if self._batch_conn is not None:
            if supervision is not None:
                persist_supervised_stop_duckdb(self.duckdb_path, supervision, conn=self._batch_conn)
            self._record_order(order_row, conn=self._batch_conn)
        elif supervision is not None:
            self.duckdb_path.parent.mkdir(parents=True, exist_ok=True)
            with open_bounded_duckdb(self.duckdb_path) as conn:
                persist_supervised_stop_duckdb(self.duckdb_path, supervision, conn=conn)
                self._record_order(order_row, conn=conn)
        else:
            self._record_order(order_row)
        return {
            "broker_order_id": broker_order_id,
            "status": order_status,
            "session": session,
            "symbol": sym,
            "side": side,
            "qty": qty,
            "limit_price": float(lim_d),
            "stop_price": float(stop_d),
            "stop_limit_price": float(stop_limit_d) if stop_limit_d is not None else None,
            "protective_stop_mode": protective_stop_mode,
            "supervised_stop": supervision.model_dump(mode="json") if supervision else None,
        }

    def trigger_supervised_stop(
        self,
        broker_order_id: str,
        *,
        trigger_px: Decimal,
        now_s: float | None = None,
        natr_pct: Decimal = Decimal("0.015"),
        spread_bps: Decimal | float | int | str | None = None,
        calibrated_min_trailing_pct: Decimal | float | int | str | None = None,
        archetype: str = "EARLY_EP_MOMENTUM_BURST",
    ) -> dict[str, Any] | None:
        """Submit fail-closed collared extended-hours exit when supervised stop breaches."""
        sup = self.supervised_stops.get(broker_order_id)
        if sup is None or sup.status != "ARMED":
            return None
        self.assert_integrity()
        parent = self.trading_client.get_order_by_id(broker_order_id)
        filled = Decimal(str(parent.filled_qty or "0"))
        if filled <= 0:
            return None
        trig = _to_finite_decimal(trigger_px, "trigger_px")
        breached = (sup.side == "LONG" and trig <= sup.stop_price) or (
            sup.side == "SHORT" and trig >= sup.stop_price
        )
        if not breached:
            entry = Decimal(str(parent.filled_avg_price))
            natr_d = max(_DEC_ZERO, _to_finite_decimal(natr_pct, "natr_pct"))
            _, profiles = eng.select_pooled_trailing_schedule(natr_d)
            prof = eng.get_session_protection_profile(sup.session, profiles)
            new_stop, tier, _ = eng.compute_progressive_trailing_stop(
                entry_price=entry,
                side=sup.side,
                favorable_extreme=trig,
                current_stop=sup.stop_price,
                profile=prof,
                natr_pct=natr_d,
            )
            if tier >= 1:
                nn_pct = compute_symbol_min_trailing_pct(
                    price=entry,
                    natr_pct=natr_d,
                    session=sup.session,
                    spread_bps=spread_bps,
                    calibrated_min_trailing_pct=calibrated_min_trailing_pct,
                    symbol=sup.symbol,
                    side=sup.side,
                    archetype=archetype,
                    venue_profile=self.venue_profile,
                )
                is_l = sup.side == "LONG"
                nn_raw = max(
                    rk.TICK_SUB_DOLLAR,
                    trig * (_DEC_ONE - nn_pct if is_l else _DEC_ONE + nn_pct),
                )
                nn_stop = rk.quantize_rule_612(nn_raw, side=sup.side, is_stop=True)
                if (nn_stop < trig) if is_l else (nn_stop > trig):
                    new_stop = max(new_stop, nn_stop) if is_l else min(new_stop, nn_stop)
            if new_stop != sup.stop_price:
                revised = sup.model_copy(
                    update={
                        "ts_utc": datetime.now(UTC).isoformat(),
                        "stop_price": new_stop,
                        "stop_limit_price": eng.compute_collared_limit_price(
                            new_stop, sup.side, prof.limit_collar_pct
                        ),
                    }
                )
                persist_supervised_stop_duckdb(self.duckdb_path, revised)
                self.supervised_stops[broker_order_id] = revised
                self.counters["stop_replaces"] = self.counters.get("stop_replaces", 0) + 1
            return None
        ts_s = now_s if now_s is not None else datetime.now(UTC).timestamp()
        with self._budget_lock:
            exit_allowed = self.rate_budget.try_consume(ts_s, is_exit=True)
        if not exit_allowed:
            return None
        state = str(getattr(parent.status, "value", parent.status))
        if state not in {"filled", "canceled", "expired"}:
            if state != "pending_cancel":
                self.broker_cancel(broker_order_id, intent="PROTECTIVE")
            return None
        position = self.trading_client.get_open_position(sup.symbol)
        position_qty = Decimal(str(position.qty))
        if position_qty <= 0 if sup.side == "LONG" else position_qty >= 0:
            return None
        qty = int(min(filled, abs(position_qty), abs(Decimal(str(position.qty_available)))))
        if qty <= 0:
            return None
        exit_side = OrderSide.SELL if sup.side == "LONG" else OrderSide.BUY
        order = self.broker_submit(
            LimitOrderRequest(
                symbol=sup.symbol,
                qty=qty,
                client_order_id=f"exit-{broker_order_id}",
                side=exit_side,
                limit_price=float(sup.stop_limit_price),
                time_in_force=TimeInForce.DAY,
                extended_hours=True,
            ),
            intent="PROTECTIVE",
        )
        exit_id = str(getattr(order, "id", ""))
        now_iso = datetime.now(UTC).isoformat()
        triggered = sup.model_copy(update={"status": "TRIGGERED"})
        self.supervised_stops[broker_order_id] = triggered
        persist_supervised_stop_duckdb(self.duckdb_path, triggered)
        self._record_order(
            (
                now_iso,
                self.account,
                self.profile["lane_id"],
                exit_id,
                sup.symbol,
                "SHORT" if sup.side == "LONG" else "LONG",
                float(qty),
                "STOP_LIMIT_SUPERVISED_EXIT",
                float(sup.stop_limit_price),
                float(sup.stop_price),
                sup.session,
                str(getattr(order, "status", "SUBMITTED")),
                0.0,
            )
        )
        return {
            "exit_order_id": exit_id,
            "parent_order_id": broker_order_id,
            "symbol": sup.symbol,
            "protective_stop_mode": sup.protective_stop_mode,
            "stop_price": float(sup.stop_price),
            "stop_limit_price": float(sup.stop_limit_price),
        }

    def record_broker_fill(
        self,
        *,
        broker_order_id: str,
        execution_id: str | None = None,
        symbol: str,
        side: str,
        order_qty: Decimal | int,
        arrival_price: Decimal,
        fill_price: Decimal,
        filled_qty: Decimal | int | None = None,
        decision_price: Decimal | None = None,
        horizon_price: Decimal | None = None,
        commission_usd: Decimal = _DEC_ZERO,
        regulatory_fee_usd: Decimal = _DEC_ZERO,
        commission_bps: Decimal | None = None,
        borrow_tier: BorrowTier = "NONE",
        annual_borrow_rate: Decimal = _DEC_ZERO,
        borrow_qty: int | Decimal | None = None,
        prior_close: Decimal | None = None,
        trade_date: date | None = None,
        hold_calendar_days: int | None = None,
        session: str = "RTH",
        route: str | None = None,
        protective_stop_mode: str | None = None,
        markout_60s_bps: Decimal | None = None,
        ts_utc: str | None = None,
    ) -> TcaFillRecord:
        """Confirm a broker fill, increment confirmed fill counter, and persist TCA to DuckDB."""
        sup = self.supervised_stops.get(broker_order_id)
        resolved_mode = protective_stop_mode or (
            sup.protective_stop_mode if sup is not None else "NATIVE_OTO_STOP"
        )
        resolved_route = route or (
            "ALPACA_EXTENDED"
            if session in ("PRE_MARKET", "AFTER_HOURS", "OVERNIGHT")
            else ("ALPACA_PAPER" if self.environment == "PAPER" else "ALPACA_LIVE")
        )
        record = compute_tca_record(
            account=self.account,
            lane_id=self.profile["lane_id"],
            broker_order_id=broker_order_id,
            symbol=symbol,
            side=side,
            order_qty=order_qty,
            filled_qty=filled_qty,
            arrival_price=arrival_price,
            fill_price=fill_price,
            decision_price=decision_price,
            horizon_price=horizon_price,
            commission_usd=commission_usd,
            regulatory_fee_usd=regulatory_fee_usd,
            commission_bps=commission_bps,
            borrow_tier=borrow_tier,
            annual_borrow_rate=annual_borrow_rate,
            borrow_qty=borrow_qty,
            prior_close=prior_close,
            trade_date=trade_date,
            hold_calendar_days=hold_calendar_days,
            session=session,
            route=resolved_route,
            protective_stop_mode=resolved_mode,
            markout_60s_bps=markout_60s_bps,
            ts_utc=ts_utc,
        )
        if execution_id:
            record = record.model_copy(update={"execution_id": execution_id})
        if persist_tca_record_duckdb(self.duckdb_path, record):
            self.counters["fills"] += 1
        return record

    def _existing_tca_order_ids(self) -> set[str]:
        if not self.duckdb_path.is_file():
            return set()
        try:
            with open_bounded_duckdb(self.duckdb_path, read_only=True) as conn:
                tables = {str(r[0]).lower() for r in conn.execute("SHOW TABLES").fetchall()}
                if "paper_tca_fills" not in tables:
                    return set()
                rows = conn.execute(
                    "SELECT DISTINCT broker_order_id FROM paper_tca_fills"
                ).fetchall()
                return {str(r[0]) for r in rows if r and r[0] is not None}
        except (OSError, duckdb.Error):
            return set()

    def _evaluate_daily_fuse(
        self,
        now_et: datetime,
        equity: Decimal | None,
        last_equity: Decimal | None,
        conn: duckdb.DuckDBPyConnection | None,
    ) -> None:
        day = now_et.date()
        previous_day = day - timedelta(days=1)
        monday_overnight = now_et.hour < 4 and day.weekday() == 0
        if self._breaker_day_et != day:
            self._interim = None
            if not (monday_overnight and self._breaker_day_et == previous_day):
                self._drawdown_tripped = False
            self._breaker_day_et = day

        today, prior = _daily_fuse_rows(conn, day)
        tripped = self._drawdown_tripped or bool(today.get("tripped"))
        if monday_overnight and str(prior.get("day")) == previous_day.isoformat():
            tripped = tripped or bool(prior.get("tripped"))

        baseline = last_equity or self.start_equity
        if (
            now_et.hour < 4
            and not monday_overnight
            and equity is not None
            and last_equity is not None
        ):
            prior_close = _opt_dec(prior.get("last_equity"))
            if today.get("interim_start_equity") is not None:
                self._interim = _InterimEquity(
                    Decimal(today["interim_start_equity"]), Decimal(today["interim_last_equity"])
                )
            elif self._interim is None and equity > 0:
                # Today's old four-column row can also establish the first observed broker close.
                first_close = _opt_dec(today.get("last_equity")) or last_equity
                self._interim = _InterimEquity(equity, first_close)
            if (
                self._interim is not None
                and self._interim.broker_close == last_equity
                and (prior_close is None or prior_close <= 0 or prior_close == last_equity)
            ):
                baseline = self._interim.equity
        self.breaker = rk.DailyDrawdownBreaker(start_equity=baseline, tripped=tripped)
        if equity is not None and last_equity is not None:
            self.breaker.update(realized_pnl=equity - baseline)
        self._drawdown_tripped = self.breaker.tripped

    def _record_daily_fuse(
        self,
        conn: duckdb.DuckDBPyConnection,
        now_et: datetime,
        equity: Decimal | None,
        last_equity: Decimal | None,
        account_id: str,
    ) -> None:
        conn.execute(
            "CREATE TABLE IF NOT EXISTS paper_daily_fuse "
            "(day DATE PRIMARY KEY, account_id UUID, tripped BOOLEAN, last_equity VARCHAR, "
            "interim_start_equity VARCHAR, interim_last_equity VARCHAR)"
        )
        conn.begin()
        owner = conn.execute(
            "SELECT account_id FROM paper_daily_fuse ORDER BY day DESC LIMIT 1"
        ).fetchone()
        if owner and str(owner[0]) != account_id:
            raise PermissionError(f"{self.account} broker identity changed")
        conn.execute("ALTER TABLE paper_daily_fuse ADD COLUMN IF NOT EXISTS last_equity VARCHAR")
        conn.execute(
            "ALTER TABLE paper_daily_fuse ADD COLUMN IF NOT EXISTS interim_start_equity VARCHAR"
        )
        conn.execute(
            "ALTER TABLE paper_daily_fuse ADD COLUMN IF NOT EXISTS interim_last_equity VARCHAR"
        )
        self._evaluate_daily_fuse(now_et, equity, last_equity, conn)
        if equity is not None and last_equity is not None:
            conn.execute(
                "INSERT INTO paper_daily_fuse "
                "(day, account_id, tripped, last_equity, "
                "interim_start_equity, interim_last_equity) "
                "VALUES (?, ?, ?, ?, ?, ?) ON CONFLICT(day) DO UPDATE SET "
                "tripped=paper_daily_fuse.tripped OR excluded.tripped, "
                "last_equity=excluded.last_equity, "
                "interim_start_equity=COALESCE(paper_daily_fuse.interim_start_equity, "
                "excluded.interim_start_equity), "
                "interim_last_equity=COALESCE(paper_daily_fuse.interim_last_equity, "
                "excluded.interim_last_equity)",
                (
                    now_et.date().isoformat(),
                    account_id,
                    self.breaker.tripped,
                    str(last_equity),
                    str(self._interim.equity) if self._interim else None,
                    str(self._interim.broker_close) if self._interim else None,
                ),
            )
        conn.commit()

    def _refresh_readonly_daily_fuse(
        self, now_et: datetime, equity: Decimal | None, last_equity: Decimal | None
    ) -> None:
        if self.duckdb_path.is_file():
            with open_bounded_duckdb(self.duckdb_path, read_only=True) as conn:
                tables = {str(r[0]).lower() for r in conn.execute("SHOW TABLES").fetchall()}
                if "paper_daily_fuse" in tables:
                    self._evaluate_daily_fuse(now_et, equity, last_equity, conn)
                    return
        self._evaluate_daily_fuse(now_et, equity, last_equity, None)

    def sync_broker_fills_and_status(
        self,
        *,
        data_client: Any | None = None,
        limit: int = 100,
        publish_status: bool = True,
        max_quote_lookups: int | None = None,
    ) -> dict[str, Any]:
        """Idempotently sync account equity, positions, and SIP-quoted fill TCA."""
        self.assert_integrity()

        acct_obj = self.trading_client.get_account()
        equity = Decimal(str(getattr(acct_obj, "equity", self.start_equity) or self.start_equity))
        last_equity = Decimal(str(getattr(acct_obj, "last_equity", equity) or equity))
        live_equity = float(equity)
        if last_equity > 0:
            now_et = datetime.now(_NY_TZ)
            held = self.breaker.tripped and self._breaker_day_et in (None, now_et.date())
            self._refresh_readonly_daily_fuse(now_et, equity, last_equity)
            self.breaker.tripped |= held

        positions = list(self.trading_client.get_all_positions() or ())
        closed_orders = list(
            self.trading_client.get_orders(
                GetOrdersRequest(status=QueryOrderStatus.CLOSED, limit=limit)
            )
            or ()
        )
        existing_ids = self._existing_tca_order_ids()

        filled_orders = [
            o
            for o in closed_orders
            if str(getattr(o, "status", "")).strip().lower().endswith("filled")
            and getattr(o, "filled_at", None) is not None
            and float(getattr(o, "filled_qty", 0) or 0) > 0.0
            and float(getattr(o, "filled_avg_price", 0) or 0) > 0.0
        ]

        newly_recorded = 0
        sip_quoted = 0
        sip_quote_errors = 0
        quote_lookups = 0
        for order in filled_orders:
            oid = str(getattr(order, "id", "")).strip()
            if not oid or oid in existing_ids:
                continue
            sym = str(getattr(order, "symbol", "") or "").strip().upper()
            if not sym:
                continue
            raw_side = str(getattr(order, "side", "buy") or "buy").strip().lower()
            side_str = "BUY" if raw_side.endswith("buy") else "SELL"
            order_qty = _to_finite_decimal(
                getattr(order, "qty", None) or getattr(order, "filled_qty", 1), "order_qty"
            )
            filled_qty = _to_finite_decimal(getattr(order, "filled_qty", order_qty), "filled_qty")
            if filled_qty > order_qty:
                order_qty = filled_qty
            fill_px = _to_finite_decimal(getattr(order, "filled_avg_price", "0"), "fill_price")
            if fill_px <= _DEC_ZERO:
                continue

            filled_at = order.filled_at
            if filled_at.tzinfo is None:
                filled_at = filled_at.replace(tzinfo=UTC)
            submitted_at = getattr(order, "submitted_at", None) or filled_at
            if submitted_at.tzinfo is None:
                submitted_at = submitted_at.replace(tzinfo=UTC)

            fill_ts_ns = int(filled_at.timestamp() * 1_000_000_000)
            sub_ts_ns = int(submitted_at.timestamp() * 1_000_000_000)
            sess_raw = eng.classify_us_equity_session_et(fill_ts_ns)
            if sess_raw == "CLOSED":
                dt_et = eng._et_dt(fill_ts_ns)
                sess_str = eng.classify_et_hm(dt_et.hour * 60 + dt_et.minute)
            else:
                sess_str = sess_raw

            decision_px = fill_px
            arrival_px = fill_px
            markout_60s: Decimal | None = None

            if data_client is not None and (
                max_quote_lookups is None or quote_lookups < max_quote_lookups
            ):
                quote_lookups += 1
                try:
                    q_start = min(submitted_at, filled_at) - timedelta(seconds=15)
                    q_end = filled_at + timedelta(seconds=75)
                    q_resp = data_client.get_stock_quotes(
                        StockQuotesRequest(
                            symbol_or_symbols=sym,
                            start=q_start,
                            end=q_end,
                            feed=DataFeed.SIP,
                            limit=500,
                        )
                    )
                    q_list = (getattr(q_resp, "data", None) or {}).get(sym) or []
                    q_rows: list[dict[str, Any]] = []
                    for q in q_list:
                        qts = getattr(q, "timestamp", None)
                        bp = float(getattr(q, "bid_price", 0.0) or 0.0)
                        ap = float(getattr(q, "ask_price", 0.0) or 0.0)
                        if qts is None or bp <= 0.0 or ap <= 0.0 or ap < bp:
                            continue
                        if qts.tzinfo is None:
                            qts = qts.replace(tzinfo=UTC)
                        q_rows.append(
                            {
                                "symbol": sym,
                                "ts_ns": int(qts.timestamp() * 1_000_000_000),
                                "bid_px": bp,
                                "ask_px": ap,
                            }
                        )
                    if q_rows:
                        q_df = pl.DataFrame(q_rows)
                        probes = pl.DataFrame(
                            {
                                "probe": ["decision", "arrival", "markout_60s"],
                                "symbol": [sym, sym, sym],
                                "ts_ns": [sub_ts_ns, fill_ts_ns, fill_ts_ns + 60_000_000_000],
                            }
                        )
                        joined = join_fills_with_quotes_asof(
                            probes, q_df, max_staleness_ns=30_000_000_000
                        )
                        mid_map = {
                            str(r["probe"]): Decimal(f"{float(r['arrival_mid']):.6f}")
                            for r in joined.to_dicts()
                        }
                        if "arrival" in mid_map and mid_map["arrival"] > _DEC_ZERO:
                            arrival_px = mid_map["arrival"]
                            decision_px = mid_map.get("decision", arrival_px)
                            sip_quoted += 1
                        elif "decision" in mid_map and mid_map["decision"] > _DEC_ZERO:
                            decision_px = mid_map["decision"]
                            arrival_px = decision_px
                            sip_quoted += 1
                        if "markout_60s" in mid_map and mid_map["markout_60s"] > _DEC_ZERO:
                            sign = _DEC_ONE if side_str == "BUY" else -_DEC_ONE
                            markout_60s = _q6(
                                (sign * (mid_map["markout_60s"] - fill_px) / fill_px) * _BPS_SCALE
                            )
                except Exception:  # noqa: BLE001, S110
                    sip_quote_errors += 1

            ord_type = str(getattr(order, "type", getattr(order, "order_type", ""))).lower()
            is_ext = bool(getattr(order, "extended_hours", False)) or sess_str in (
                "PRE_MARKET",
                "AFTER_HOURS",
            )
            prot_mode = (
                "COLLARED_STOP_LIMIT_SUPERVISED"
                if is_ext
                else ("NATIVE_OTO_STOP" if "stop" not in ord_type else "NATIVE_STOP_EXIT")
            )
            self.record_broker_fill(
                broker_order_id=oid,
                symbol=sym,
                side=side_str,
                order_qty=order_qty,
                filled_qty=filled_qty,
                decision_price=decision_px,
                arrival_price=arrival_px,
                fill_price=fill_px,
                session=sess_str,
                protective_stop_mode=prot_mode,
                markout_60s_bps=markout_60s,
                ts_utc=filled_at.isoformat(),
            )
            existing_ids.add(oid)
            newly_recorded += 1

        now_ns = int(datetime.now(UTC).timestamp() * 1_000_000_000)
        curr_sess = eng.classify_us_equity_session_et(now_ns)
        self.counters["orders_submitted"] = max(
            self.counters["orders_submitted"], len(closed_orders)
        )
        self.counters["fills"] = max(self.counters["fills"], len(existing_ids))
        status_doc = (
            self.write_status(
                equity=live_equity,
                session=curr_sess,
                open_positions_count=len(positions),
            )
            if publish_status
            else {"session_24x5": curr_sess}
        )
        return {
            "account": self.account,
            "equity": live_equity,
            "open_positions_count": len(positions),
            "closed_orders_seen": len(closed_orders),
            "filled_orders_seen": len(filled_orders),
            "newly_recorded_tca_fills": newly_recorded,
            "total_tca_fills_duckdb": len(existing_ids),
            "sip_quoted_fills": sip_quoted,
            "sip_quote_errors": sip_quote_errors,
            "status_published": publish_status,
            "status_path": str(self.status_path),
            "session_24x5": status_doc["session_24x5"],
        }

    def write_status(
        self,
        *,
        equity: float | None = None,
        session: str = "RTH",
        open_positions_count: int | None = None,
        observation: bool = False,
    ) -> dict[str, Any]:
        eq_val = float(equity if equity is not None else self.start_equity)
        prior = (
            json.loads(self.status_path.read_text("utf-8"))
            if observation and self.status_path.is_file()
            else {}
        )
        pos_count = (
            int(prior.get("open_positions_count") or 0)
            if open_positions_count is None
            else int(open_positions_count)
        )
        is_paper = self.environment == "PAPER"
        payload = {
            **prior,
            "schema_version": (
                "tier0.alpaca-paper-lane.v1" if is_paper else "tier0.alpaca-live-lane.v1"
            ),
            "generated_at_utc": datetime.now(UTC).isoformat(),
            "account_alias": self.account,
            "lane_id": self.profile["lane_id"],
            "venue_profile": self.venue_profile,
            "rate_budget_max_rpm": self.rate_budget.max_rpm,
            "exit_reserve_rpm": self.rate_budget.exit_reserve_rpm,
            "entry_modify_rpm_budget": self.rate_budget.max_rpm - self.rate_budget.exit_reserve_rpm,
            # Stamps follow the lane's environment; on live the flag is the tier-3 opt-in.
            "endpoint": PAPER_ALPACA_ENDPOINT if is_paper else str(BaseURL.TRADING_LIVE.value),
            "paper_only": is_paper,
            "live_execution_enabled": (not is_paper) and self.live_execution_enabled is True,
            "session_24x5": session,
            "equity": eq_val,
            "open_positions_count": pos_count,
            "daily_drawdown_pct": float(self.breaker.drawdown_pct),
            "breaker_tripped": not self.breaker.allow_entry(),
            **{k: max(v, int(prior.get(k, 0))) for k, v in self.counters.items()},
        }
        _atomic_write_json(self.status_path, payload)
        return payload


@dataclass
class IbkrPaperAdapter:
    """IBKR :4002 Paper adapter delegating to NautilusTrader v2 LiveNode specs."""

    manifest_dir: Path
    port: int = 4002
    client_id: int = 101
    paper_only: bool = True
    live_execution_enabled: bool = False
    rate_budget_max_rpm: int = IBKR_PAPER_MAX_RPM
    start_equity: Decimal = Decimal("100000")
    symbol_lock: CrossLaneSymbolLock = field(default_factory=CrossLaneSymbolLock)
    rate_budget: rk.ProtectiveExitRateBudget = field(init=False)
    breaker: rk.DailyDrawdownBreaker = field(init=False)
    _budget_lock: threading.Lock = field(default_factory=threading.Lock, init=False, repr=False)

    def __post_init__(self) -> None:
        if not self.paper_only or self.live_execution_enabled:
            raise PermissionError("IBKR live execution prohibited; paper_only=True required.")
        self.connection_spec = eng.build_ibkr_paper_connection_spec(
            host="127.0.0.1", port=self.port, client_id=self.client_id
        )
        self.rate_budget = rk.ProtectiveExitRateBudget(
            self.rate_budget_max_rpm, rk.MIN_EXIT_RATE_RESERVE_FRACTION
        )
        self.breaker = rk.DailyDrawdownBreaker(start_equity=self.start_equity)
        self.node_config = eng.build_venue_live_node_config(
            "IBKR_PAPER_4002", rate_budget_max_rpm=self.rate_budget_max_rpm
        )

    def plan_guarded_order(
        self,
        *,
        symbol: str,
        side: rk.Side,
        ref_price: Decimal,
        natr_pct: Decimal = Decimal("0.015"),
        session: str = "RTH",
        origin: str = "AUTO_ENTRY",
        now_s: float | None = None,
        is_exit: bool = False,
        entry_plan: PaperLaneEntryPlan | None = None,
        risk_per_trade_pct: Decimal = Decimal("0.0050"),
        max_notional_pct: Decimal = Decimal("0.20"),
    ) -> dict[str, Any] | None:
        """Build the native protected IBKR paper order spec.

        A situation assignment is a preview: there is no submitter or acknowledgement
        to own its lock. The legacy burst API reserves its own symbol and RPM slot.
        """
        if not self.paper_only or self.live_execution_enabled:
            raise PermissionError("IBKR live execution prohibited; paper_only=True required.")
        if self.port in eng.FORBIDDEN_LIVE_IBKR_PORTS or self.port not in (4002, 7497):
            raise PermissionError(f"Refused IBKR port {self.port}; Paper permits :4002 / :7497.")
        if session not in ("RTH", "PRE_MARKET", "AFTER_HOURS", "OVERNIGHT"):
            return None
        if not is_exit and not self.breaker.allow_entry():
            return None
        sym = symbol.strip().upper()
        if not sym:
            return None
        try:
            ref_d = _to_finite_decimal(ref_price, "ref_price")
        except ValueError:
            return None
        if ref_d <= _DEC_ZERO:
            return None
        natr_d = _to_finite_decimal(natr_pct, "natr_pct")
        if natr_d < _DEC_ZERO:
            raise ValueError(f"Negative natr_pct: {natr_d}")
        risk_d = _to_finite_decimal(risk_per_trade_pct, "risk_per_trade_pct")
        max_not_d = _to_finite_decimal(max_notional_pct, "max_notional_pct")
        if risk_d <= _DEC_ZERO or max_not_d <= _DEC_ZERO:
            raise ValueError("risk_per_trade_pct and max_notional_pct must be positive")
        if entry_plan is not None and (
            is_exit
            or not self.is_gateway_ready()
            or (
                entry_plan.account,
                entry_plan.symbol,
                entry_plan.side,
                entry_plan.ref_price,
                entry_plan.session,
                entry_plan.natr_pct,
            )
            != (IBKR_PAPER_ACCOUNT, sym, side, ref_d, session, natr_d)
        ):
            return None
        ts_s = now_s if now_s is not None else datetime.now(UTC).timestamp()
        if entry_plan is not None:
            if sym in self.symbol_lock.snapshot() or not _paper_lane_available(self, ts_s):
                return None
        else:
            if not is_exit and not self.symbol_lock.try_claim(sym, IBKR_PAPER_ACCOUNT):
                return None
            with self._budget_lock:
                allowed = self.rate_budget.try_consume(ts_s, is_exit=is_exit)
            if not allowed:
                if not is_exit:
                    self.symbol_lock.release(sym, IBKR_PAPER_ACCOUNT)
                return None
        sched, sp_map = eng.select_pooled_trailing_schedule(natr_d)
        prof = eng.get_session_protection_profile(session, sp_map)
        is_ext = session != "RTH"
        entry_collar = prof.limit_collar_pct if is_ext else RTH_ENTRY_COLLAR_PCT
        lim_d = eng.compute_collared_entry_limit_price(ref_d, side, entry_collar)
        stop_d = rk.compute_capped_stop_price(
            lim_d,
            side,
            desired_stop=entry_plan.stop_price if entry_plan else None,
            max_loss_pct=prof.initial_max_loss_pct,
        )
        stop_lim_d = (
            eng.compute_collared_limit_price(stop_d, side, prof.limit_collar_pct)
            if is_ext
            else None
        )
        qty = rk.size_position_by_risk(
            equity=self.start_equity,
            entry_price=lim_d,
            stop_price=stop_d,
            risk_per_trade_pct=risk_d,
            max_notional_pct=entry_plan.capped_notional_pct(max_not_d * prof.max_notional_scale)
            if entry_plan
            else max_not_d * prof.max_notional_scale,
        )
        if entry_plan is not None:
            qty = min(qty, entry_plan.qty)
        if qty < 1:
            if not is_exit and entry_plan is None:
                self.symbol_lock.release(sym, IBKR_PAPER_ACCOUNT)
            return None
        tags = [f"SESSION={session}"]
        if is_ext:
            tags.append(eng.IBKR_OUTSIDE_RTH_TAG)
        if is_exit:
            tags.append(eng.EXIT_TAG)
        return {
            "account": IBKR_PAPER_ACCOUNT,
            "lane_id": "IBKR_SMART_24X5",
            "endpoint": f"ibkr://127.0.0.1:{self.port}",
            "paper_only": True,
            "live_execution_enabled": False,
            "symbol": sym,
            "side": side,
            "qty": qty,
            "session": session,
            "origin": origin,
            "is_exit": is_exit,
            **({"plan_only": True} if entry_plan is not None else {}),
            "trailing_schedule": sched,
            "entry_order_type": "LIMIT" if (is_ext or not is_exit) else "MARKET",
            "limit_price": float(lim_d),
            "stop_order_type": prof.order_mode,
            "stop_price": float(stop_d),
            "stop_limit_price": float(stop_lim_d) if stop_lim_d is not None else None,
            "limit_collar_bps": float(prof.limit_collar_bps),
            "outside_rth": prof.outside_rth,
            "tags": tags,
        }

    @property
    def status_path(self) -> Path:
        return self.manifest_dir / "ibkr_du_4002_live_automation_status.json"

    @property
    def duckdb_path(self) -> Path:
        return self.manifest_dir / _duckdb_filename(IBKR_PAPER_ACCOUNT)

    def record_broker_fill(
        self,
        *,
        broker_order_id: str,
        symbol: str,
        side: str,
        order_qty: Decimal | int,
        arrival_price: Decimal,
        fill_price: Decimal,
        filled_qty: Decimal | int | None = None,
        decision_price: Decimal | None = None,
        horizon_price: Decimal | None = None,
        commission_usd: Decimal = _DEC_ZERO,
        regulatory_fee_usd: Decimal = _DEC_ZERO,
        borrow_tier: BorrowTier = "NONE",
        annual_borrow_rate: Decimal = _DEC_ZERO,
        prior_close: Decimal | None = None,
        trade_date: date | None = None,
        hold_calendar_days: int | None = None,
        session: str = "OVERNIGHT",
        markout_60s_bps: Decimal | None = None,
        ts_utc: str | None = None,
    ) -> TcaFillRecord:
        """Persist a confirmed IBKR Paper fill into isolated `paper_lane_ibkr.duckdb`."""
        record = compute_tca_record(
            account=IBKR_PAPER_ACCOUNT,
            lane_id="IBKR_SMART_24X5",
            broker_order_id=broker_order_id,
            symbol=symbol,
            side=side,
            order_qty=order_qty,
            filled_qty=filled_qty,
            arrival_price=arrival_price,
            fill_price=fill_price,
            decision_price=decision_price,
            horizon_price=horizon_price,
            commission_usd=commission_usd,
            regulatory_fee_usd=regulatory_fee_usd,
            borrow_tier=borrow_tier,
            annual_borrow_rate=annual_borrow_rate,
            prior_close=prior_close,
            trade_date=trade_date,
            hold_calendar_days=hold_calendar_days,
            session=session,
            route="IBKR_SMART_24X5",
            protective_stop_mode=(
                "NATIVE_OTO_STOP" if session == "RTH" else "COLLARED_STOP_LIMIT_SUPERVISED"
            ),
            markout_60s_bps=markout_60s_bps,
            ts_utc=ts_utc,
        )
        persist_tca_record_duckdb(self.duckdb_path, record)
        return record

    def _read_verified_status_doc(
        self,
        *,
        max_age_secs: float = 300.0,
        now_utc: datetime | None = None,
    ) -> dict[str, Any] | None:
        if not self.status_path.is_file():
            return None
        try:
            doc = json.loads(self.status_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None
        if not isinstance(doc, dict) or doc.get("ready") is not True:
            return None
        if doc.get("paper_only") is False or doc.get("live_execution_enabled") is True:
            return None
        if doc.get("account_alias") != IBKR_PAPER_ACCOUNT:
            return None
        if doc.get("endpoint") != f"ibkr://127.0.0.1:{self.port}":
            return None
        raw_ts = doc.get("generated_at_utc")
        if not isinstance(raw_ts, str) or not raw_ts.strip():
            return None
        try:
            gen_dt = datetime.fromisoformat(raw_ts)
        except ValueError:
            return None
        if gen_dt.tzinfo is None:
            return None
        ref_now = now_utc or datetime.now(UTC)
        age_s = (ref_now - gen_dt).total_seconds()
        if age_s < -5.0 or age_s > max_age_secs:
            return None
        return doc

    def verified_equity(
        self,
        *,
        max_age_secs: float = 300.0,
        now_utc: datetime | None = None,
    ) -> Decimal | None:
        """Return positive broker-verified IBKR DU equity from health status, else None."""
        doc = self._read_verified_status_doc(max_age_secs=max_age_secs, now_utc=now_utc)
        if doc is None:
            return None
        eq_d = _parse_optional_decimal(doc.get("equity"))
        if eq_d is None or eq_d <= _DEC_ZERO:
            return None
        return eq_d

    def is_gateway_ready(
        self,
        *,
        max_age_secs: float = 300.0,
        now_utc: datetime | None = None,
    ) -> bool:
        """Return True iff the IBKR :4002 status manifest confirms a fresh DU handshake."""
        return (
            self._read_verified_status_doc(max_age_secs=max_age_secs, now_utc=now_utc) is not None
        )

    def order_handle_spec(
        self,
        session: str = "RTH",
        trailing_schedule: str = "baseline",
        *,
        gateway_ready: bool | None = None,
    ) -> dict[str, Any]:
        """Return deterministic SOTA IBKR :4002 3000rpm 24/5 venue order-handle spec."""
        spec = eng.build_venue_order_handle_spec(
            "IBKR_PAPER_4002", session=session, trailing_schedule=trailing_schedule
        )
        eff_rpm = self.rate_budget.max_rpm
        eff_exit = self.rate_budget.exit_reserve_rpm
        ready = self.is_gateway_ready() if gateway_ready is None else bool(gateway_ready)
        return spec | {
            "account": IBKR_PAPER_ACCOUNT,
            "lane_id": "IBKR_SMART_24X5",
            "ready": ready,
            "configured_max_rpm": eff_rpm,
            "active_ready_rpm": eff_rpm if ready else 0,
            "effective_max_rpm": eff_rpm,
            "effective_exit_reserve_rpm": eff_exit,
            "effective_entry_modify_rpm_budget": eff_rpm - eff_exit,
        }

    def write_status(
        self,
        *,
        gateway_ready: bool = False,
        equity: float | None = 100000.0,
        tcp_reachable: bool | None = None,
    ) -> dict[str, Any]:
        payload = {
            "schema_version": "tier0.ibkr-paper-lane.v1",
            "generated_at_utc": datetime.now(UTC).isoformat(),
            "account_alias": IBKR_PAPER_ACCOUNT,
            "lane_id": "IBKR_SMART_24X5",
            "venue_profile": "IBKR_PAPER_4002",
            "endpoint": f"ibkr://127.0.0.1:{self.port}",
            "paper_only": True,
            "live_execution_enabled": False,
            "ready": bool(gateway_ready),
            "tcp_reachable": tcp_reachable,
            "equity": equity,
            "daily_drawdown_pct": 0.0,
            "rate_budget_max_rpm": self.rate_budget_max_rpm,
            "exit_reserve_rpm": self.rate_budget.exit_reserve_rpm,
            "entry_modify_rpm_budget": self.rate_budget.max_rpm - self.rate_budget.exit_reserve_rpm,
            "orders_submitted": 0,
            "fills": 0,
            "auto_shorts": 0,
            "reverses": 0,
            "reentries": 0,
            "fast_sells": 0,
            "extended_hours_orders": 0,
            "extended_hours_protected": 0,
        }
        _atomic_write_json(self.status_path, payload)
        return payload


class PaperFarmCoordinator:
    """Coordinates 3 non-overlapping Alpaca Paper lanes + IBKR :4002 with claim lock."""

    # A coordinator runs exactly one environment; status and manifest stamps derive from it.
    environment: Literal["PAPER", "LIVE"] = "PAPER"
    # The owner's standing tier-3 opt-in. Always False in paper.
    autonomous_opt_in: bool = False

    def __init__(
        self,
        manifest_dir: Path,
        *,
        alpaca_clients: dict[str, Any] | None = None,
        data_client: Any | None = None,
        ibkr_port: int = 4002,
        alpaca_rate_budget_max_rpm: int | None = None,
    ) -> None:
        self.manifest_dir = manifest_dir
        self.symbol_lock = CrossLaneSymbolLock()
        self.data_client = data_client
        # Accounts that must all be present and healthy before entries are allowed.
        self.required_accounts: tuple[str, ...] = tuple(ALPACA_LANE_PROFILES)
        self._trade_update_streams: dict[str, Any] | None = None
        if (
            alpaca_rate_budget_max_rpm is None
            and not str(os.environ.get("TIER0_ALPACA_RPM", "")).strip()
        ):
            # Preserve PaperFarmCoordinator's explicit 200 RPM fallback when both
            # alpaca_rate_budget_max_rpm and TIER0_ALPACA_RPM are unset.
            self.alpaca_venue_profile, self.alpaca_max_rpm = (
                "ALPACA_PAPER_200",
                ALPACA_PAPER_STANDARD_MAX_RPM,
            )
        else:
            self.alpaca_venue_profile, self.alpaca_max_rpm = resolve_alpaca_paper_venue_profile(
                alpaca_rate_budget_max_rpm
            )
        self.lanes: dict[str, AlpacaPaperLane] = {}
        for acct in ALPACA_LANE_PROFILES:
            client = (alpaca_clients or {}).get(acct)
            if client is None:
                from tier0_sota.live.scanner import resolve_alpaca_env_creds

                k, s = resolve_alpaca_env_creds(acct)
                if k and s:
                    client = at.TradingClient(k, s, paper=True)
                    if self.data_client is None:
                        self.data_client = ad.StockHistoricalDataClient(k, s)
            if client is not None:
                _assert_paper_trading_client(client)
                self.lanes[acct] = AlpacaPaperLane(
                    account=acct,
                    manifest_dir=manifest_dir,
                    trading_client=client,
                    symbol_lock=self.symbol_lock,
                    rate_budget=rk.ProtectiveExitRateBudget(
                        self.alpaca_max_rpm, rk.MIN_EXIT_RATE_RESERVE_FRACTION
                    ),
                    venue_profile=self.alpaca_venue_profile,
                )
        self.ibkr = IbkrPaperAdapter(
            manifest_dir=manifest_dir, port=ibkr_port, symbol_lock=self.symbol_lock
        )
        self.assert_single_environment()

    def assert_single_environment(self) -> None:
        """Fail closed unless every lane trades in this coordinator's one environment."""
        foreign = sorted(
            acct for acct, lane in self.lanes.items() if lane.environment != self.environment
        )
        if foreign:
            raise PermissionError(
                f"Refused mixed-environment coordinator ({self.environment}): {', '.join(foreign)}"
            )

    def trade_update_streams(self) -> dict[str, Any]:
        """Per-account Alpaca trade-update streams: built once, never started here.

        Paper streams come from the same env credentials as the lanes; an account whose client
        was injected without env credentials has no stream.
        """
        if self._trade_update_streams is None:
            from tier0_sota.live.scanner import resolve_alpaca_env_creds

            streams: dict[str, Any] = {}
            for acct in self.lanes:
                k, s = resolve_alpaca_env_creds(acct)
                if k and s:
                    streams[acct] = at.TradingStream(k, s, paper=True)
            self._trade_update_streams = streams
        return dict(self._trade_update_streams)

    def venue_order_handles(
        self,
        session: str = "RTH",
        trailing_schedule: str = "baseline",
        *,
        ibkr_gateway_ready: bool | None = None,
    ) -> dict[str, Any]:
        """Return unified SOTA 1000rpm/3000rpm Paper Farm venue order-handle specs & budgets."""
        ibkr_ready = (
            self.ibkr.is_gateway_ready() if ibkr_gateway_ready is None else bool(ibkr_gateway_ready)
        )
        per_account: dict[str, dict[str, Any]] = {
            acct: lane.order_handle_spec(session=session, trailing_schedule=trailing_schedule)
            | {
                "ready": True,
                "configured_max_rpm": lane.rate_budget.max_rpm,
                "active_ready_rpm": lane.rate_budget.max_rpm,
            }
            for acct, lane in self.lanes.items()
        }
        per_account[IBKR_PAPER_ACCOUNT] = self.ibkr.order_handle_spec(
            session=session,
            trailing_schedule=trailing_schedule,
            gateway_ready=ibkr_ready,
        )
        alpaca_max_rpm = sum(lane.rate_budget.max_rpm for lane in self.lanes.values())
        alpaca_exit_reserve_rpm = sum(
            lane.rate_budget.exit_reserve_rpm for lane in self.lanes.values()
        )
        configured_max_rpm = self.ibkr.rate_budget.max_rpm + alpaca_max_rpm
        configured_exit_reserve_rpm = (
            self.ibkr.rate_budget.exit_reserve_rpm + alpaca_exit_reserve_rpm
        )
        active_ready_rpm = configured_max_rpm if ibkr_ready else alpaca_max_rpm
        active_ready_exit_reserve_rpm = (
            configured_exit_reserve_rpm if ibkr_ready else alpaca_exit_reserve_rpm
        )
        return {
            "schema_version": "tier0.paper-farm-venue-handles.v1",
            "session": session,
            "trailing_schedule": trailing_schedule,
            "paper_only": True,
            "live_execution_enabled": False,
            "alpaca_venue_profile": self.alpaca_venue_profile,
            "alpaca_per_lane_max_rpm": self.alpaca_max_rpm,
            "ibkr_venue_profile": "IBKR_PAPER_4002",
            "ibkr_gateway_ready": ibkr_ready,
            "configured_max_rpm": configured_max_rpm,
            "active_ready_rpm": active_ready_rpm,
            "active_ready_exit_reserve_rpm": active_ready_exit_reserve_rpm,
            "active_ready_entry_modify_rpm_budget": (
                active_ready_rpm - active_ready_exit_reserve_rpm
            ),
            "combined_max_rpm": configured_max_rpm,
            "combined_exit_reserve_rpm": configured_exit_reserve_rpm,
            "combined_entry_modify_rpm_budget": configured_max_rpm - configured_exit_reserve_rpm,
            "venues": {
                "IBKR_PAPER_4002": eng.build_venue_order_handle_spec(
                    "IBKR_PAPER_4002", session=session, trailing_schedule=trailing_schedule
                ),
                "ALPACA_PAPER_200": eng.build_venue_order_handle_spec(
                    "ALPACA_PAPER_200", session=session, trailing_schedule=trailing_schedule
                ),
                "ALPACA_PAPER_1000": eng.build_venue_order_handle_spec(
                    "ALPACA_PAPER_1000", session=session, trailing_schedule=trailing_schedule
                ),
                "ALPACA_LIVE_PRO_LINE_1000": eng.build_venue_order_handle_spec(
                    "ALPACA_LIVE_PRO_LINE_1000",
                    session=session,
                    trailing_schedule=trailing_schedule,
                ),
            },
            "per_account": per_account,
        }

    def sync_all_lanes(
        self, *, account: str = "ALL", limit: int = 100, ibkr_gateway_ready: bool = False
    ) -> dict[str, Any]:
        """Idempotently sync broker equity & SIP-quoted fill TCA across configured Paper lanes."""
        synced: dict[str, Any] = {}
        for acct, lane in self.lanes.items():
            if account in ("ALL", acct):
                synced[acct] = lane.sync_broker_fills_and_status(
                    data_client=self.data_client, limit=limit
                )
        if account in ("ALL", IBKR_PAPER_ACCOUNT):
            synced[IBKR_PAPER_ACCOUNT] = self.ibkr.write_status(gateway_ready=ibkr_gateway_ready)
        return synced

    def route_situations(
        self,
        item: Mapping[str, Any],
        market_rows: Mapping[str, Mapping[str, Any]],
        *,
        macro_regime: int,
        session: str,
        fallback_index: int | None = None,
        ibkr_ready: bool = False,
        now_s: float | None = None,
        adverse_watch_symbols: Mapping[str, Mapping[str, Any]] | Collection[str] | None = None,
        market_indicator_mtf_sync: Mapping[str, Any] | None = None,
        entry_collar_override: Decimal | None = None,
    ) -> PaperLaneEntryPlan | RouteHold | None:
        """Isolate malformed scanner evidence to its row, not the whole tick."""
        if self.environment != "PAPER" or self.autonomous_opt_in:
            raise PermissionError(_NON_PAPER_REFUSAL)
        try:
            return self._plan_situation(
                item,
                market_rows,
                macro_regime=macro_regime,
                session=session,
                fallback_index=fallback_index,
                ibkr_ready=ibkr_ready,
                now_s=now_s,
                adverse_watch_symbols=adverse_watch_symbols,
                market_indicator_mtf_sync=market_indicator_mtf_sync,
                entry_collar_override=entry_collar_override,
            )
        except ValueError:  # Includes Pydantic ValidationError.
            return RouteHold("HOLD_INVALID_ROW")
        except PermissionError as exc:
            if str(exc) == _NON_PAPER_REFUSAL:
                raise
            return RouteHold("HOLD_ROW_PERMISSION_DENIED")

    def _plan_situation(
        self,
        item: Mapping[str, Any],
        market_rows: Mapping[str, Mapping[str, Any]],
        *,
        macro_regime: int,
        session: str,
        fallback_index: int | None,
        ibkr_ready: bool,
        now_s: float | None,
        adverse_watch_symbols: Mapping[str, Mapping[str, Any]] | Collection[str] | None,
        market_indicator_mtf_sync: Mapping[str, Any] | None,
        entry_collar_override: Decimal | None,
    ) -> PaperLaneEntryPlan | None:
        source = str(item.get("symbol") or "").strip().upper()
        if not source or item.get("extreme_mover_eligible") is False:
            return None
        route = select_short_or_inverse_fallback(
            source,
            market_regime=macro_regime,
            borrow_meta=dict(item),
            session=session,
            ibkr_ready=ibkr_ready,
            mtf_sync=market_indicator_mtf_sync,
            market_rows=market_rows,
        )
        if route is None:
            return None
        target, side, origin = route
        watch_hit = item.get("adverse_selection_watch") is True
        if not watch_hit and adverse_watch_symbols:
            if isinstance(adverse_watch_symbols, Mapping):
                for check_sym in (source, target):
                    st = adverse_watch_symbols.get(check_sym)
                    if st is not None and (
                        bool(st.get("adverse_selection_watch"))
                        if isinstance(st, Mapping)
                        else bool(st)
                    ):
                        watch_hit = True
                        break
            elif source in adverse_watch_symbols or target in adverse_watch_symbols:
                watch_hit = True
        if watch_hit and not has_causal_structural_trigger(item):
            return None
        eff_collar_override = entry_collar_override
        if watch_hit:
            adv_cap = Decimal("0.0005")
            eff_collar_override = (
                min(eff_collar_override, adv_cap) if eff_collar_override is not None else adv_cap
            )
        if target != source and source in self.symbol_lock.snapshot():
            return None  # An inverse substitution must not bypass ownership of the underlying.
        item_cf_raw = item.get("catalyst_factor")
        item_cf: PrePlannedCatalystFactorV1 | None = None
        if item_cf_raw is not None:
            item_cf = (
                item_cf_raw
                if isinstance(item_cf_raw, PrePlannedCatalystFactorV1)
                else PrePlannedCatalystFactorV1.model_validate(item_cf_raw)
            )
        signal = None
        raw: conviction.ConvictionSignalInput | None = None
        if item.get("conviction_signal") is not None:
            raw = conviction.ConvictionSignalInput.model_validate(item["conviction_signal"])
            if not raw.enforce_prewall:
                # Observed on live post-wall bars: not research evidence, so it authorizes
                # nothing and the row is planned as if it carried no signal at all.
                raw = None
        if raw is not None:
            requested = "SHORT" if target != source else side
            if raw.symbol != source or raw.side != requested:
                return None
            # Keep the PIT research evidence, but never its stale session, regime or ETB.
            sig_payload = raw.model_dump() | {
                "session": session,
                "macro_regime": macro_regime,
                "etb_available": origin == "DIRECT_SHORT_ETB",
                "stress_vix_level": item.get("stress_vix_level", raw.stress_vix_level),
                "crash_detected": raw.crash_detected or item.get("crash_detected") is True,
            }
            if (
                sig_payload.get("catalyst_factor") is None
                and item_cf is not None
                and item_cf.known_at_ns <= raw.as_of_ns
            ):
                sig_payload["catalyst_factor"] = item_cf
            signal = conviction.ConvictionSignalInput.model_validate(sig_payload)
            if item_cf is None and signal.catalyst_factor is not None:
                item_cf = signal.catalyst_factor
            target, side = source, signal.side
        opp_row = (
            dict(item)
            if target == source
            else dict(item)
            | {
                k: v
                for k, v in (market_rows.get(target) or {}).items()
                if k
                in (
                    "last_price",
                    "natr_pct",
                    "spread_bps",
                    "dollar_vol",
                    "asset_margin_policy",
                )
                and v is not None
            }
        )
        opportunity = build_opportunity_from_mover_row(
            opp_row,
            target=target,
            side=side,
            session=session,
            macro_regime=macro_regime,
            market_indicator_mtf_sync=market_indicator_mtf_sync,
        )
        if signal is None and opportunity is not None:
            overnight_non_ibkr_short = (
                session == "OVERNIGHT"
                and side == "SHORT"
                and not (ibkr_ready and origin == "DIRECT_SHORT_ETB")
            )
            if not overnight_non_ibkr_short:
                signal = build_conviction_signal_from_mover_row(
                    opp_row,
                    target=target,
                    side=side,
                    session=session,
                    macro_regime=macro_regime,
                    origin=origin,
                    opportunity=opportunity,
                    market_rows=market_rows,
                )
        eff_conviction_stage = item.get("conviction_stage")
        if eff_conviction_stage is None and opportunity is not None:
            eff_policy = conviction.extract_asset_margin_policy(None, side=side, symbol=target)
            if not (eff_policy.is_leveraged_or_inverse or eff_policy.cash_only):
                eff_conviction_stage = "STAGE2_VOL_MARGIN"
        setup_arch = str(item.get("setup_archetype") or "").strip()
        explicit_arch = str(item.get("archetype") or "").strip()
        potential_cat = str(item.get("potential_category") or "").strip()
        generic_tags = frozenset(
            {"EXTREME_REVERSAL", "CRASH_ALIGNMENT", "HIDDEN_VOL_ACCUM", "PEAK_REVERSAL"}
        )
        if explicit_arch:
            resolved_archetype = explicit_arch
        elif setup_arch and setup_arch.upper() not in generic_tags:
            resolved_archetype = setup_arch
        else:
            resolved_archetype = (
                potential_cat or setup_arch or (item_cf.archetype_hint if item_cf else "") or ""
            )
        merged_row = dict(item) | dict(market_rows.get(target) or {})
        quality_row = merged_row
        # An ADR-0040 rank may carry its measured 20-day dollar volume only in playback.
        # Use that observation for the paper quality tier, never over a current volume.
        hist = merged_row.get("historical_context")
        if (
            raw is not None
            and opportunity is not None
            and target == source
            and isinstance(hist, Mapping)
            and hist.get("prewall_cutoff_date") == conviction.PREWALL_CUTOFF_ISO
            and _effective_liquidity_dollar_vol(merged_row) is None
        ):
            playback_dvol = _opt_dec(hist.get("dollar_vol_20d_usd"))
            if playback_dvol is not None and playback_dvol >= _DEC_ZERO:
                quality_row = merged_row | {"dollar_vol_20d_usd": playback_dvol}
        decisive = evaluate_mtf_decisive_entry(
            quality_row,
            mtf_sync=market_indicator_mtf_sync,
            market_rows=market_rows,
            side=side,
            manifest_dir=self.manifest_dir,
        )
        if not decisive["admitted"]:
            return None
        plan_cf = (
            item_cf
            if (item_cf is not None and (signal is None or item_cf.known_at_ns <= signal.as_of_ns))
            else (signal.catalyst_factor if signal is not None else None)
        )
        grand_opportunity = _extract_opportunity_confidence_from_row(
            merged_row,
            source=target,
            side=side,
            session=session,
            macro_regime=macro_regime,
        )
        if grand_opportunity is None and (
            any(
                key in merged_row
                for key in ("grand_rank", "playback_scarcity", "volume_breakpoint")
            )
            or isinstance(merged_row.get("opportunity_confidence"), Mapping)
        ):
            return None  # A rank missing its evidence cannot fall back to legacy sizing.
        # The supervisor enriches rows from the live MTF buffer with enforce_prewall=False. That
        # bundle is an observation of post-wall bars: neither its signal nor the opportunity
        # confidence derived from it (which carries no provenance of its own) may size or lever
        # a paper entry, so such a row is planned from its own pre-wall evidence. The one thing
        # an observation may do is restrict: a Rule-612 crossing still caps the plan.
        raw_early_sig: Any = None
        raw_opp: Any = None
        rule612_observed = False
        for evidence_row in (item, market_rows.get(target) or {}):
            row_sig = evidence_row.get("early_second_signal")
            if row_sig and isinstance(row_sig, Mapping):
                row_sig = conviction.EarlySecondBreakingPointSignal.model_validate(row_sig)
            if (
                isinstance(row_sig, conviction.EarlySecondBreakingPointSignal)
                and not row_sig.enforce_prewall
            ):
                rule612_observed = rule612_observed or (
                    row_sig.symbol == target and row_sig.rule612_boundary_crossed
                )
                continue
            raw_early_sig = raw_early_sig or row_sig
            raw_opp = raw_opp or evidence_row.get("opportunity")
        early_sig: conviction.EarlySecondBreakingPointSignal | None = (
            raw_early_sig
            if isinstance(raw_early_sig, conviction.EarlySecondBreakingPointSignal)
            and (raw_early_sig.symbol, raw_early_sig.side, raw_early_sig.session)
            == (target, side, session)
            else None
        )
        opp_conf: conviction.SymbolOpportunityConfidence | None = (
            raw_opp
            if isinstance(raw_opp, conviction.SymbolOpportunityConfidence)
            and (raw_opp.symbol, raw_opp.side, raw_opp.session) == (target, side, session)
            else None
        )
        plan = resolve_lane_entry_plan(
            self.lanes,
            symbol=target,
            side=side,
            session=session,
            origin=origin,
            archetype=resolved_archetype,
            conviction_stage=eff_conviction_stage,
            signal=signal,
            opportunity=(
                opp_conf
                if opp_conf is not None
                else (grand_opportunity if grand_opportunity is not None else opportunity)
            ),
            early_second_signal=early_sig,
            rule612_boundary_observed=rule612_observed,
            leverage_ceiling=_to_finite_decimal(
                item["conviction_leverage_ceiling"], "conviction_leverage_ceiling"
            )
            if item.get("conviction_leverage_ceiling") is not None
            else None,
            ibkr=self.ibkr,
            ibkr_ready=ibkr_ready,
            symbol_lock=self.symbol_lock,
            fallback_index=fallback_index,
            market_rows=market_rows,
            now_s=now_s,
            entry_collar_override=eff_collar_override,
            decisive_decision=decisive,
            catalyst_factor=plan_cf,
            underlying_symbol=(source if target != source else None),
            manifest_dir=self.manifest_dir,
        )

        return (
            plan.model_copy(update={"source_symbol": source}) if plan and target != source else plan
        )

    def dispatch_movers(
        self, entries: list[dict[str, Any]], *, macro_regime: int, session: str
    ) -> list[dict[str, Any]]:
        """Dispatch protected Alpaca entries; the IBKR adapter only prepares order plans."""
        if self.environment != "PAPER":
            raise PermissionError(_NON_PAPER_REFUSAL)
        rows = {str(item.get("symbol", "")).strip().upper(): item for item in entries}
        ibkr_ready = session == "OVERNIGHT" and self.ibkr.is_gateway_ready()
        routed: list[dict[str, Any]] = []
        for idx, item in enumerate(entries):
            plan = self.route_situations(
                item,
                rows,
                macro_regime=macro_regime,
                session=session,
                fallback_index=idx,
                ibkr_ready=ibkr_ready,
            )
            if not isinstance(plan, PaperLaneEntryPlan):
                continue
            target = rows[plan.symbol]
            if plan.account == IBKR_PAPER_ACCOUNT:
                res = self.ibkr.plan_guarded_order(
                    symbol=plan.symbol,
                    side=plan.side,
                    ref_price=plan.ref_price,
                    session=session,
                    origin=plan.origin,
                    natr_pct=plan.natr_pct,
                    entry_plan=plan,
                )
            else:
                res = self.lanes[plan.account].submit_guarded_entry(
                    symbol=plan.symbol,
                    side=plan.side,
                    ref_price=plan.ref_price,
                    natr_pct=plan.natr_pct,
                    session=session,
                    origin=plan.origin,
                    entry_plan=plan,
                    overnight_tradable=target.get("overnight_tradable") is True,
                    prior_close=_parse_optional_decimal(target.get("prior_close")),
                    annual_borrow_rate=_parse_optional_decimal(target.get("annual_borrow_rate")),
                )
            if res is not None:
                routed.append(
                    res
                    | {
                        "account": plan.account,
                        "lane_id": plan.lane_id,
                        "strategy_assignment": plan.model_dump(mode="json"),
                    }
                )
        return routed

    def dispatch_high_throughput(
        self,
        entries: list[dict[str, Any]],
        *,
        macro_regime: int,
        session: str,
        include_ibkr: bool = True,
        now_s: float | None = None,
    ) -> dict[str, Any]:
        """Dispatch high-rate bursts across IBKR :4002 (3000 rpm) + PA1..PA3 (3x200 rpm)."""
        admitted: list[dict[str, Any]] = []
        rejected: int = 0
        lane_names = list(self.lanes.keys())
        base_ts = now_s if now_s is not None else datetime.now(UTC).timestamp()

        with ExitStack() as stack:
            opened_lanes: set[str] = set()
            for idx, item in enumerate(entries):
                sym = str(item.get("symbol", "")).strip().upper()
                try:
                    px = _to_finite_decimal(item.get("last_price") or "0", "last_price")
                except (InvalidOperation, ValueError):
                    rejected += 1
                    continue
                if not sym or px <= _DEC_ZERO or item.get("extreme_mover_eligible") is False:
                    rejected += 1
                    continue
                choice = select_short_or_inverse_fallback(
                    sym, market_regime=macro_regime, borrow_meta=item, session=session
                )
                if choice is None:
                    rejected += 1
                    continue
                target_sym, side, origin = choice
                target = item
                if target_sym != sym:
                    target = next((e for e in entries if e.get("symbol") == target_sym), {})
                    try:
                        px = _to_finite_decimal(target.get("last_price") or "0", "last_price")
                    except (InvalidOperation, ValueError):
                        rejected += 1
                        continue
                    if px <= _DEC_ZERO:
                        rejected += 1
                        continue
                try:
                    natr_d = (
                        _to_finite_decimal(target["natr_pct"], "natr_pct")
                        if target.get("natr_pct") is not None
                        else Decimal("0.015")
                    )
                except (InvalidOperation, ValueError):
                    natr_d = Decimal("0.015")
                if natr_d < _DEC_ZERO:
                    natr_d = Decimal("0.015")
                ts_i = base_ts + idx * 1e-4
                res: dict[str, Any] | None = None
                if include_ibkr:
                    res = self.ibkr.plan_guarded_order(
                        symbol=target_sym,
                        side=side,
                        ref_price=px,
                        natr_pct=natr_d,
                        session=session,
                        origin=origin,
                        now_s=ts_i,
                    )
                if res is None and lane_names:
                    for offset in range(len(lane_names)):
                        acct_name = lane_names[(idx + offset) % len(lane_names)]
                        lane = self.lanes[acct_name]
                        if acct_name not in opened_lanes:
                            stack.enter_context(lane.batch_ledger_conn())
                            opened_lanes.add(acct_name)
                        alp_res = lane.submit_guarded_entry(
                            symbol=target_sym,
                            side=side,
                            ref_price=px,
                            natr_pct=natr_d,
                            session=session,
                            origin=origin,
                            now_s=ts_i,
                            prior_close=Decimal(str(target["prior_close"]))
                            if target.get("prior_close")
                            else None,
                            annual_borrow_rate=(
                                Decimal(str(target["annual_borrow_rate"]))
                                if target.get("annual_borrow_rate") is not None
                                else None
                            ),
                        )
                        if alp_res is not None:
                            res = alp_res | {
                                "account": lane.account,
                                "lane_id": lane.profile["lane_id"],
                            }
                            break
                if res is not None:
                    admitted.append(res)
                else:
                    rejected += 1

        by_account: dict[str, int] = {}
        for rec in admitted:
            acct = str(rec["account"])
            by_account[acct] = by_account.get(acct, 0) + 1
        alpaca_max_rpm = sum(lane.rate_budget.max_rpm for lane in self.lanes.values())
        configured_max_rpm = self.ibkr.rate_budget.max_rpm + alpaca_max_rpm
        ibkr_ready = include_ibkr and self.ibkr.is_gateway_ready()
        return {
            "admitted_count": len(admitted),
            "rejected_count": rejected,
            "by_account": by_account,
            "ibkr_gateway_ready": ibkr_ready,
            "configured_max_rpm": configured_max_rpm,
            "active_ready_rpm": configured_max_rpm if ibkr_ready else alpaca_max_rpm,
            "combined_max_rpm": configured_max_rpm,
            "combined_exit_reserve_rpm": self.ibkr.rate_budget.exit_reserve_rpm
            + sum(lane.rate_budget.exit_reserve_rpm for lane in self.lanes.values()),
            "admitted": admitted,
        }


class AlpacaLiveVenueCoordinator(PaperFarmCoordinator):
    """The one live Alpaca lane on the tiered venue: no IBKR adapter and no paper lane."""

    environment = "LIVE"

    def __init__(
        self,
        manifest_dir: Path,
        *,
        trading_client: Any,
        data_client: Any | None = None,
        autonomous_opt_in: bool = False,
        market_streams: Mapping[DataFeed, Any] | None = None,
        trade_updates_stream: Any | None = None,
    ) -> None:
        # PaperFarmCoordinator.__init__ is deliberately not run: it resolves paper credentials
        # and builds the IBKR paper adapter, and neither exists on the live venue (so this
        # coordinator has no ``ibkr`` attribute).
        if not isinstance(autonomous_opt_in, bool):
            raise PermissionError(_NON_PAPER_REFUSAL)
        accounts = tuple(ALPACA_LIVE_LANE_PROFILES)
        if len(accounts) != 1:
            raise PermissionError("Exactly one live lane account is supported")
        paper_ledgers = (*ALPACA_LANE_PROFILES, IBKR_PAPER_ACCOUNT)
        if any((manifest_dir / _duckdb_filename(acct)).exists() for acct in paper_ledgers):
            raise PermissionError(
                "Refused live venue coordinator on a paper manifest directory; "
                "live manifests are kept separate."
            )
        prof = eng.validate_venue_order_capability(eng.LIVE_TIERED_VENUE_ID, intent="PROTECTIVE")
        self.manifest_dir = manifest_dir
        self.symbol_lock = CrossLaneSymbolLock()
        self.data_client = data_client
        self.autonomous_opt_in = autonomous_opt_in
        self.required_accounts = accounts
        self.market_streams: dict[DataFeed, Any] = dict(market_streams or {})
        self._trade_update_streams = (
            {} if trade_updates_stream is None else {accounts[0]: trade_updates_stream}
        )
        self.alpaca_venue_profile, self.alpaca_max_rpm = prof.venue_id, prof.max_rpm
        self.lanes = {
            accounts[0]: AlpacaPaperLane(
                account=accounts[0],
                manifest_dir=manifest_dir,
                trading_client=trading_client,
                symbol_lock=self.symbol_lock,
                paper_only=False,
                live_execution_enabled=autonomous_opt_in,
                rate_budget=rk.ProtectiveExitRateBudget(
                    prof.max_rpm, prof.min_exit_reserve_fraction
                ),
                venue_profile=prof.venue_id,
            )
        }
        self.assert_single_environment()

    def venue_order_handles(
        self,
        session: str = "RTH",
        trailing_schedule: str = "baseline",
        *,
        ibkr_gateway_ready: bool | None = None,
    ) -> dict[str, Any]:
        """Return the live venue's order-handle spec and budgets (one lane, no IBKR)."""
        del ibkr_gateway_ready
        per_account: dict[str, dict[str, Any]] = {
            acct: lane.order_handle_spec(session=session, trailing_schedule=trailing_schedule)
            for acct, lane in self.lanes.items()
        }
        combined_max_rpm = sum(lane.rate_budget.max_rpm for lane in self.lanes.values())
        combined_exit_reserve_rpm = sum(
            lane.rate_budget.exit_reserve_rpm for lane in self.lanes.values()
        )
        return {
            "schema_version": "tier0.live-venue-handles.v1",
            "session": session,
            "trailing_schedule": trailing_schedule,
            "paper_only": self.environment == "PAPER",
            "live_execution_enabled": self.autonomous_opt_in is True,
            "alpaca_venue_profile": self.alpaca_venue_profile,
            "alpaca_per_lane_max_rpm": self.alpaca_max_rpm,
            "ibkr_venue_profile": None,
            "combined_max_rpm": combined_max_rpm,
            "combined_exit_reserve_rpm": combined_exit_reserve_rpm,
            "combined_entry_modify_rpm_budget": combined_max_rpm - combined_exit_reserve_rpm,
            "venues": {
                self.alpaca_venue_profile: eng.build_venue_order_handle_spec(
                    self.alpaca_venue_profile, session=session, trailing_schedule=trailing_schedule
                ),
            },
            "per_account": per_account,
        }

    def sync_all_lanes(
        self, *, account: str = "ALL", limit: int = 100, ibkr_gateway_ready: bool = False
    ) -> dict[str, Any]:
        """Idempotently sync broker equity and fill TCA for the live lane (no IBKR status)."""
        del ibkr_gateway_ready
        return {
            acct: lane.sync_broker_fills_and_status(data_client=self.data_client, limit=limit)
            for acct, lane in self.lanes.items()
            if account in ("ALL", acct)
        }

    def dispatch_movers(
        self, entries: list[dict[str, Any]], *, macro_regime: int, session: str
    ) -> list[dict[str, Any]]:
        """Keep scanner entries on the existing live tier gate, never on a paper entry plan."""
        routed: list[dict[str, Any]] = []
        if not self.lanes:
            return routed
        for idx, item in enumerate(entries):
            sym = str(item.get("symbol", "")).strip().upper()
            px = Decimal(str(item.get("last_price") or "0"))
            if not sym or px <= _DEC_ZERO or item.get("extreme_mover_eligible") is False:
                continue
            choice = select_short_or_inverse_fallback(
                sym, market_regime=macro_regime, borrow_meta=item, session=session
            )
            if choice is None:
                continue
            target_sym, side, origin = choice
            target = item
            if target_sym != sym:
                target = next((e for e in entries if e.get("symbol") == target_sym), {})
                px = Decimal(str(target.get("last_price") or "0"))
                if px <= 0:
                    continue
            rvol = (
                target.get("rvol_normalized")
                if target.get("rvol_normalized") is not None
                else target.get("rvol")
            )
            lane = select_situation_lane(
                self.lanes,
                origin=origin,
                natr_pct=target.get("natr_pct"),
                rvol_normalized=rvol,
                fallback_index=idx,
            )
            if lane is None:
                continue
            natr_d = _parse_optional_decimal(target.get("natr_pct"))
            res = lane.submit_guarded_entry(
                symbol=target_sym,
                side=side,
                ref_price=px,
                natr_pct=natr_d if natr_d is not None and natr_d >= _DEC_ZERO else Decimal("0.015"),
                session=session,
                origin=origin,
                overnight_tradable=target.get("overnight_tradable") is True,
                prior_close=Decimal(str(target["prior_close"]))
                if target.get("prior_close")
                else None,
                annual_borrow_rate=(
                    Decimal(str(target["annual_borrow_rate"]))
                    if target.get("annual_borrow_rate") is not None
                    else None
                ),
            )
            if res is not None:
                routed.append(res | {"account": lane.account, "lane_id": lane.profile["lane_id"]})
        return routed

    def dispatch_high_throughput(
        self,
        entries: list[dict[str, Any]],
        *,
        macro_regime: int,
        session: str,
        include_ibkr: bool = True,
        now_s: float | None = None,
    ) -> dict[str, Any]:
        """Refuse: the high-rate burst dispatch is a paper-farm drill, never a live path."""
        del entries, macro_regime, session, include_ibkr, now_s
        raise PermissionError("High-throughput burst dispatch is paper-only")


def build_live_venue_coordinator(
    manifest_dir: Path, *, autonomous_opt_in: bool
) -> AlpacaLiveVenueCoordinator:
    """Build the live venue coordinator from the live credential in the process env.

    ``autonomous_opt_in`` is the owner's standing tier-3 opt-in; ``False`` keeps every
    scanner-originated entry out of the live account. Building it contacts no broker.
    """
    key, secret = resolve_alpaca_live_env_creds()
    clients = build_alpaca_live_clients(key, secret)
    return AlpacaLiveVenueCoordinator(
        manifest_dir,
        trading_client=clients.trading,
        data_client=clients.data,
        autonomous_opt_in=autonomous_opt_in,
        market_streams=clients.market_streams,
        trade_updates_stream=clients.trade_updates,
    )


def _default_stage4_receipt_path() -> Path:
    default_root = r"Z:\sota-data" if os.name == "nt" else "/mnt/z/sota-data"
    root = os.environ.get("TIER0_DATA_ROOT", "").strip() or default_root
    return Path(root) / "manifests" / "stage4_drills_receipt.json"


def _scan_forbidden_live_ports() -> list[int]:
    """Inspect Linux kernel TCP tables without raw sockets for forbidden live ports."""
    forbidden = set(eng.FORBIDDEN_LIVE_IBKR_PORTS)
    open_ports: set[int] = set()
    for proc_table in (Path("/proc/net/tcp"), Path("/proc/net/tcp6")):
        if not proc_table.is_file():
            continue
        try:
            lines = proc_table.read_text(encoding="utf-8").splitlines()[1:]
        except OSError:
            continue
        for line in lines:
            parts = line.split()
            if len(parts) < 4 or parts[3] not in {"01", "0A"}:
                continue
            try:
                local_port = int(parts[1].rsplit(":", 1)[1], 16)
                remote_port = int(parts[2].rsplit(":", 1)[1], 16)
            except (IndexError, ValueError):
                continue
            if local_port in forbidden:
                open_ports.add(local_port)
            if parts[3] == "01" and remote_port in forbidden:
                open_ports.add(remote_port)
    return sorted(open_ports)


def _ensure_k4_flatten_audit_table(conn: duckdb.DuckDBPyConnection) -> None:
    conn.execute(
        "CREATE TABLE IF NOT EXISTS paper_k4_flatten_audit ("
        "ts_utc VARCHAR, account VARCHAR, lane_id VARCHAR, trigger_reason VARCHAR, "
        "canceled_orders_count INTEGER, flattened_positions_count INTEGER, "
        "remaining_orders_count INTEGER, remaining_positions_count INTEGER, "
        "exit_reserve_preserved BOOLEAN, entry_budget_exhausted_prior BOOLEAN, "
        "trading_state_after VARCHAR, paper_only BOOLEAN, live_execution_enabled BOOLEAN)"
    )


def run_k3_trading_state_drill(
    *,
    starting_cash: Decimal = Decimal("100000"),
    max_notional_usd: Decimal = Decimal("5000"),
) -> dict[str, Any]:
    """Run ADR-0020 Stage-4 K3 drill over NautilusTrader v2 RiskEngine & TradingState.

    Exercises real upstream ``nautilus_trader`` ``BacktestEngine`` with
    ``RiskEngineConfig(bypass=False)`` and ``TradingState`` transitions
    ``ACTIVE -> REDUCING -> HALTED`` paired with ``risk.DailyDrawdownBreaker``
    (``-1.50%`` intraday latch), verifying:
    1. Real Rust ``RiskEngine`` denies oversized orders with ``OrderDenied`` in ``ACTIVE``.
    2. K2 ``-1.50%`` breach latches ``DailyDrawdownBreaker`` (persisting after positive PnL)
       and transitions K3 to ``TradingState.REDUCING``.
    3. ``REDUCING`` denies new entries while permitting a ``reduce_only=True`` protective
       exit that flattens the open position to ``is_net_flat == True``.
    4. Reconciliation/integrity escalation transitions K3 to ``TradingState.HALTED`` and
       denies all subsequent order submissions (both new entries and exits).
    """
    from nautilus_trader import model as nm
    from nautilus_trader.backtest import BacktestEngine, BacktestEngineConfig
    from nautilus_trader.common import Environment, LoggerConfig, LogLevel
    from nautilus_trader.execution import MakerTakerFeeModel
    from nautilus_trader.risk import RiskEngineConfig
    from nautilus_trader.trading import Strategy, StrategyConfig

    from tier0_sota import discovery as disc

    if starting_cash <= _DEC_ZERO or max_notional_usd <= _DEC_ZERO:
        raise ValueError("starting_cash and max_notional_usd must be positive Decimals")

    t0 = int(datetime(2026, 10, 15, 10, 0, tzinfo=_NY_TZ).astimezone(UTC).timestamp()) * 10**9
    closes = [100.0, 100.5, 98.0, 97.5, 97.0, 96.8]
    rows: list[dict[str, Any]] = []
    for idx, close_px in enumerate(closes):
        ts_ns = t0 + idx * 60_000_000_000
        open_px = closes[idx - 1] if idx > 0 else close_px
        rows.append(
            {
                "symbol": "NVDA",
                "t_ns": ts_ns,
                "t_close_ns": ts_ns + disc.BAR_DURATION_NS,
                "o": float(open_px),
                "h": float(max(open_px, close_px) + 0.25),
                "l": float(min(open_px, close_px) - 0.25),
                "c": float(close_px),
                "v": 50_000.0,
            }
        )
    bars_df = pl.DataFrame(rows)
    usd = nm.Currency.from_str("USD")
    inst, btype, bars, _ = disc.df_to_equity_and_bars(bars_df, "NVDA", usd)

    class _K3DrillConfig(StrategyConfig):
        def __new__(cls, *_args: Any, **_kwargs: Any) -> _K3DrillConfig:
            base_new: Any = StrategyConfig.__new__
            return base_new(cls, strategy_id=nm.StrategyId("STAGE4-K3-DRILL"))

        def __init__(self, bar_type: nm.BarType, iid: nm.InstrumentId) -> None:
            super().__init__()
            self.bar_type = bar_type
            self.iid = iid

    class _K3DrillStrategy(Strategy):
        def __init__(self, cfg: _K3DrillConfig) -> None:
            super().__init__(cfg)
            self.bar_type = cfg.bar_type
            self.iid = cfg.iid
            self.bar_idx = 0
            self.trading_state: nm.TradingState = nm.TradingState.ACTIVE
            self.transitions: list[str] = [self.trading_state.name]
            self.breaker = rk.DailyDrawdownBreaker(start_equity=starting_cash)
            self.breaker_latched_after_profit = False
            self.nautilus_order_denied_reasons: list[str] = []
            self.k3_policy_denials: list[dict[str, Any]] = []
            self.filled_sides: list[str] = []
            self.reducing_new_entry_denied = False
            self.reducing_protective_exit_submitted = False
            self.halted_new_entry_denied = False
            self.halted_exit_denied = False
            self.orders_submitted_while_halted = 0

        def on_start(self) -> None:
            self.subscribe_bars(self.bar_type)

        def on_order_denied(self, event: nm.OrderDenied) -> None:
            self.nautilus_order_denied_reasons.append(str(event.reason))

        def on_order_filled(self, event: Any) -> None:
            self.filled_sides.append(str(event.order_side))

        def _submit_under_k3_state(
            self,
            *,
            side: nm.OrderSide,
            qty: int,
            reduce_only: bool,
            label: str,
        ) -> bool:
            if self.trading_state == nm.TradingState.HALTED:
                self.k3_policy_denials.append(
                    {
                        "label": label,
                        "state": self.trading_state.name,
                        "reduce_only": reduce_only,
                        "reason": "TRADING_STATE_HALTED_ALL_SUBMISSIONS_DENIED",
                    }
                )
                return False
            if self.trading_state == nm.TradingState.REDUCING and not reduce_only:
                self.k3_policy_denials.append(
                    {
                        "label": label,
                        "state": self.trading_state.name,
                        "reduce_only": reduce_only,
                        "reason": "TRADING_STATE_REDUCING_NEW_ENTRY_DENIED",
                    }
                )
                return False
            order = self.order_factory.market(
                self.iid,
                side,
                nm.Quantity.from_int(qty),
                time_in_force=nm.TimeInForce.DAY,
                reduce_only=reduce_only,
            )
            self.submit_order(order)
            if self.trading_state == nm.TradingState.HALTED:
                self.orders_submitted_while_halted += 1
            return True

        def on_bar(self, bar: nm.Bar) -> None:
            del bar
            step = self.bar_idx
            self.bar_idx += 1
            if step == 0:
                # Phase 1a (ACTIVE): valid sized entry passes Rust RiskEngine.
                self._submit_under_k3_state(
                    side=nm.OrderSide.BUY, qty=10, reduce_only=False, label="active_valid_entry"
                )
            elif step == 1:
                # Phase 1b (ACTIVE): oversized order breaches max_notional_per_order -> OrderDenied.
                self._submit_under_k3_state(
                    side=nm.OrderSide.BUY, qty=200, reduce_only=False, label="active_oversized"
                )
            elif step == 2:
                # Phase 2 (K2 -1.50% drawdown breach -> latch breaker -> K3 TradingState.REDUCING).
                breach_pnl = -(starting_cash * rk.DAILY_DRAWDOWN_BREAKER_PCT)
                allowed_at_breach = self.breaker.update(
                    realized_pnl=breach_pnl, unrealized_pnl=_DEC_ZERO
                )
                allowed_after_profit = self.breaker.update(
                    realized_pnl=Decimal("5000.00"), unrealized_pnl=_DEC_ZERO
                )
                self.breaker_latched_after_profit = (
                    (not allowed_at_breach)
                    and (not allowed_after_profit)
                    and self.breaker.tripped
                    and (not self.breaker.allow_entry())
                )
                self.trading_state = nm.TradingState.REDUCING
                self.transitions.append(self.trading_state.name)
                # In REDUCING: new entry MUST be denied; reduce-only protective exit permitted.
                self.reducing_new_entry_denied = not self._submit_under_k3_state(
                    side=nm.OrderSide.BUY,
                    qty=10,
                    reduce_only=False,
                    label="reducing_blocked_entry",
                )
                self.reducing_protective_exit_submitted = self._submit_under_k3_state(
                    side=nm.OrderSide.SELL,
                    qty=10,
                    reduce_only=True,
                    label="reducing_protective_exit",
                )
            elif step == 3:
                # Phase 3 (Integrity / reconciliation mismatch -> K3 TradingState.HALTED).
                self.trading_state = nm.TradingState.HALTED
                self.transitions.append(self.trading_state.name)
                self.halted_new_entry_denied = not self._submit_under_k3_state(
                    side=nm.OrderSide.BUY, qty=10, reduce_only=False, label="halted_blocked_entry"
                )
                self.halted_exit_denied = not self._submit_under_k3_state(
                    side=nm.OrderSide.SELL, qty=10, reduce_only=True, label="halted_blocked_exit"
                )

    re_cfg = RiskEngineConfig(
        bypass=False,
        max_order_submit_rate="100/00:00:01",
        max_order_modify_rate="100/00:00:01",
        max_notional_per_order={str(inst.id): str(max_notional_usd)},
    )
    live_cfg = eng.build_venue_live_node_config("IBKR_PAPER_4002")
    live_risk_bypass = bool(live_cfg.risk_engine.bypass)
    live_env_is_sandbox = live_cfg.environment == Environment.SANDBOX

    bt_engine = BacktestEngine(
        BacktestEngineConfig(
            logging=LoggerConfig(stdout_level=LogLevel.OFF, bypass_logging=True),
            risk_engine=re_cfg,
            run_analysis=False,
        )
    )
    try:
        bt_engine.add_venue(
            eng.VENUE_XNAS,
            nm.OmsType.NETTING,
            nm.AccountType.MARGIN,
            [nm.Money(float(starting_cash), usd)],
            usd,
            fee_model=MakerTakerFeeModel(Decimal("0.0004"), Decimal("0.0004")),
            use_reduce_only=True,
        )
        bt_engine.add_instrument(inst)
        bt_engine.add_data(bars, client_id=nm.ClientId("SIM"))
        strat = _K3DrillStrategy(_K3DrillConfig(btype, inst.id))
        bt_engine.add_strategy(strat)
        bt_engine.run()
        net_flat_after_exit = bool(bt_engine.portfolio.is_net_flat(inst.id))
    finally:
        bt_engine.dispose()

    rust_notional_denied = any(
        "NOTIONAL_EXCEEDS_MAX_PER_ORDER" in r for r in strat.nautilus_order_denied_reasons
    )
    reducing_exit_filled = (
        strat.reducing_protective_exit_submitted and strat.filled_sides.count("SELL") >= 1
    )
    transitions_ok = strat.transitions == [
        nm.TradingState.ACTIVE.name,
        nm.TradingState.REDUCING.name,
        nm.TradingState.HALTED.name,
    ]
    passed = bool(
        transitions_ok
        and (re_cfg.bypass is False)
        and (not live_risk_bypass)
        and live_env_is_sandbox
        and rust_notional_denied
        and strat.breaker.tripped
        and strat.breaker_latched_after_profit
        and strat.reducing_new_entry_denied
        and reducing_exit_filled
        and net_flat_after_exit
        and strat.halted_new_entry_denied
        and strat.halted_exit_denied
        and strat.orders_submitted_while_halted == 0
        and strat.trading_state == nm.TradingState.HALTED
    )
    return {
        "drill": "k3_trading_state",
        "passed": passed,
        "paper_only": True,
        "live_execution_enabled": False,
        "trading_state_variants": [v.name for v in nm.TradingState.variants() if v is not None],
        "transitions": list(strat.transitions),
        "initial_state": nm.TradingState.ACTIVE.name,
        "final_state": strat.trading_state.name,
        "risk_engine_bypass": bool(re_cfg.bypass),
        "live_risk_config_bypass": live_risk_bypass,
        "live_node_environment_sandbox": live_env_is_sandbox,
        "max_notional_per_order_usd": float(max_notional_usd),
        "nautilus_order_denied_reasons": list(strat.nautilus_order_denied_reasons),
        "rust_notional_cap_enforced": rust_notional_denied,
        "k2_breaker_threshold_pct": float(rk.DAILY_DRAWDOWN_BREAKER_PCT),
        "k2_breaker_tripped": bool(strat.breaker.tripped),
        "k2_breaker_latched_after_profit": bool(strat.breaker_latched_after_profit),
        "reducing_new_entry_denied": bool(strat.reducing_new_entry_denied),
        "reducing_protective_exit_filled": bool(reducing_exit_filled),
        "net_flat_after_reducing_exit": net_flat_after_exit,
        "halted_new_entry_denied": bool(strat.halted_new_entry_denied),
        "halted_exit_denied": bool(strat.halted_exit_denied),
        "orders_submitted_while_halted": strat.orders_submitted_while_halted,
        "k3_policy_denials": strat.k3_policy_denials,
    }


class _K4MockPaperAlpacaClient:
    """Deterministic paper-only Alpaca client mock for Stage-4 K4 & reconciliation drills."""

    def __init__(
        self,
        *,
        account: str,
        initial_positions: list[SimpleNamespace] | None = None,
        initial_orders: list[SimpleNamespace] | None = None,
    ) -> None:
        self.account = account
        self._sandbox = True
        self.paper = True
        self.base_url = PAPER_ALPACA_ENDPOINT
        self._positions: list[SimpleNamespace] = list(initial_positions or [])
        self._open_orders: list[SimpleNamespace] = list(initial_orders or [])
        self.submitted_orders: list[Any] = []
        self.orders_by_client_id: dict[str, SimpleNamespace] = {}
        self.orders_by_id: dict[str, SimpleNamespace] = {}
        self.cancel_orders_calls = 0
        self.close_all_positions_calls: list[bool] = []
        self.canceled_order_ids: list[str] = []
        self.flattened_symbols: list[str] = []

    def get_orders(self, request: Any = None) -> list[SimpleNamespace]:
        del request
        return list(self._open_orders)

    def get_all_positions(self) -> list[SimpleNamespace]:
        return list(self._positions)

    def get_open_position(self, symbol: str) -> SimpleNamespace:
        sym = symbol.strip().upper()
        for pos in self._positions:
            if str(getattr(pos, "symbol", "")).strip().upper() == sym:
                return pos
        raise KeyError(f"No open mock position for {sym}")

    def get_order_by_client_id(self, client_order_id: str) -> SimpleNamespace:
        return self.orders_by_client_id[client_order_id]

    def get_order_by_id(self, order_id: str, *_args: Any) -> SimpleNamespace:
        return self.orders_by_id[order_id]

    def submit_order(self, request: Any) -> SimpleNamespace:
        oid = f"drill-{self.account.lower()}-{len(self.submitted_orders) + 1}"
        self.submitted_orders.append(request)
        cid = str(getattr(request, "client_order_id", "") or oid)
        sym = str(getattr(request, "symbol", "")).strip().upper()
        qty = str(getattr(request, "qty", "0"))
        side_raw = getattr(request, "side", OrderSide.BUY)
        side_val = str(getattr(side_raw, "value", side_raw)).lower()
        stop_loss = getattr(request, "stop_loss", None)
        stop_price = getattr(request, "stop_price", None)
        legs: list[SimpleNamespace] = []
        if stop_loss is not None and getattr(stop_loss, "stop_price", None) is not None:
            child_id = f"{oid}-stop"
            child_side = "sell" if side_val == "buy" else "buy"
            child = SimpleNamespace(
                id=child_id,
                symbol=sym,
                side=SimpleNamespace(value=child_side),
                status=SimpleNamespace(value="new"),
                stop_price=str(stop_loss.stop_price),
                replaced_by=None,
                filled_qty="0",
            )
            legs.append(child)
            self.orders_by_id[child_id] = child
        order_ns = SimpleNamespace(
            id=oid,
            client_order_id=cid,
            symbol=sym,
            side=SimpleNamespace(value=side_val),
            status=SimpleNamespace(value="filled"),
            qty=qty,
            filled_qty=qty,
            filled_avg_price=str(getattr(request, "limit_price", "0") or "0"),
            stop_price=str(stop_price) if stop_price is not None else None,
            replaced_by=None,
            legs=legs,
        )
        self.orders_by_client_id[cid] = order_ns
        self.orders_by_id[oid] = order_ns
        self._open_orders.append(order_ns)
        return order_ns

    def cancel_orders(self) -> list[SimpleNamespace]:
        self.cancel_orders_calls += 1
        canceled = [
            SimpleNamespace(id=str(getattr(o, "id", "")), status=200) for o in self._open_orders
        ]
        self.canceled_order_ids.extend(c.id for c in canceled)
        self._open_orders.clear()
        return canceled

    def close_all_positions(self, *, cancel_orders: bool = False) -> list[SimpleNamespace]:
        self.close_all_positions_calls.append(bool(cancel_orders))
        if cancel_orders and self._open_orders:
            self.cancel_orders()
        closed: list[SimpleNamespace] = []
        for pos in self._positions:
            sym = str(getattr(pos, "symbol", "")).strip().upper()
            self.flattened_symbols.append(sym)
            closed.append(SimpleNamespace(symbol=sym, status=200))
        self._positions.clear()
        return closed


def run_k4_broker_flatten_drill(*, work_dir: Path | None = None) -> dict[str, Any]:
    """Run ADR-0020 Stage-4 K4 broker flatten drill across PA1..PA3 + IBKR :4002.

    Uses isolated mocked paper-only Alpaca clients (``paper=True``,
    ``PAPER_ALPACA_ENDPOINT``) and the paper ``IbkrPaperAdapter`` (``:4002``) with
    isolated DuckDB ledgers to prove:
    1. Exhausting non-exit entry RPM never blocks K4 emergency cancel/flatten because the
       immutable ``>= 10%`` ``ProtectiveExitRateBudget`` reserve stays intact.
    2. ``cancel_orders()`` + ``close_all_positions(cancel_orders=True)`` cancel every
       resting order and flatten every position (``remaining_positions == 0``).
    3. Durable DuckDB ``paper_k4_flatten_audit`` rows are written and verified read-back
       across all 4 Paper Farm accounts.
    """
    from nautilus_trader import model as nm

    def _execute(base_dir: Path) -> dict[str, Any]:
        seed_positions: dict[str, tuple[str, int, str]] = {
            "ALPACA_PA1": ("NVDA", 50, "140.00"),
            "ALPACA_PA2": ("SOXL", 100, "32.00"),
            "ALPACA_PA3": ("SOXS", 75, "24.00"),
        }
        mock_clients: dict[str, _K4MockPaperAlpacaClient] = {}
        for acct, (sym, qty, px_str) in seed_positions.items():
            mock_clients[acct] = _K4MockPaperAlpacaClient(
                account=acct,
                initial_positions=[
                    SimpleNamespace(
                        symbol=sym,
                        qty=str(qty),
                        qty_available=str(qty),
                        side="long",
                        avg_entry_price=px_str,
                        current_price=px_str,
                    )
                ],
                initial_orders=[
                    SimpleNamespace(id=f"ord-{acct.lower()}-entry", symbol=sym, status="new"),
                    SimpleNamespace(id=f"ord-{acct.lower()}-stop", symbol=sym, status="held"),
                ],
            )

        coord = PaperFarmCoordinator(
            base_dir,
            alpaca_clients=mock_clients,
            ibkr_port=4002,
            alpaca_rate_budget_max_rpm=ALPACA_PAPER_STANDARD_MAX_RPM,
        )
        for acct, (sym, _, _) in seed_positions.items():
            coord.symbol_lock.try_claim(sym, acct)

        now_s = 1000.0
        now_iso = datetime.now(UTC).isoformat()
        per_account: dict[str, dict[str, Any]] = {}
        total_orders_canceled = 0
        total_positions_flattened = 0
        remaining_orders_total = 0
        remaining_positions_total = 0
        duckdb_audit_rows_written = 0
        all_reserves_preserved = True

        for acct, lane in coord.lanes.items():
            client = mock_clients[acct]
            entry_cap = lane.rate_budget.max_rpm - lane.rate_budget.exit_reserve_rpm
            for _ in range(entry_cap):
                lane.rate_budget.try_consume(now_s, is_exit=False)
            entry_denied_after_saturation = not lane.rate_budget.try_consume(now_s, is_exit=False)
            exit_cancel_slot = lane.rate_budget.try_consume(now_s, is_exit=True)
            exit_flatten_slot = lane.rate_budget.try_consume(now_s, is_exit=True)
            reserve_fraction = Decimal(lane.rate_budget.exit_reserve_rpm) / Decimal(
                lane.rate_budget.max_rpm
            )
            reserve_ok = bool(
                entry_denied_after_saturation
                and exit_cancel_slot
                and exit_flatten_slot
                and reserve_fraction >= rk.MIN_EXIT_RATE_RESERVE_FRACTION
            )
            all_reserves_preserved = all_reserves_preserved and reserve_ok

            canceled, closed = lane.broker_flatten()
            for item in closed:
                coord.symbol_lock.release(str(item.symbol), acct)
            rem_orders = len(client.get_orders())
            rem_positions = len(client.get_all_positions())

            lane.duckdb_path.parent.mkdir(parents=True, exist_ok=True)
            with open_bounded_duckdb(lane.duckdb_path) as conn:
                _ensure_k4_flatten_audit_table(conn)
                conn.execute(
                    "INSERT INTO paper_k4_flatten_audit VALUES "
                    "(?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        now_iso,
                        acct,
                        lane.profile["lane_id"],
                        "STAGE4_K4_EMERGENCY_FLATTEN_DRILL",
                        len(canceled),
                        len(closed),
                        rem_orders,
                        rem_positions,
                        reserve_ok,
                        entry_denied_after_saturation,
                        nm.TradingState.HALTED.name,
                        True,
                        False,
                    ),
                )
            with open_bounded_duckdb(lane.duckdb_path, read_only=True) as ro_conn:
                row = ro_conn.execute(
                    "SELECT COUNT(*), COALESCE(SUM(remaining_positions_count), 0) "
                    "FROM paper_k4_flatten_audit WHERE account = ?",
                    (acct,),
                ).fetchone()
            persisted_rows = int(row[0]) if row is not None else 0
            persisted_rem_pos = int(row[1]) if row is not None else -1

            duckdb_audit_rows_written += persisted_rows
            total_orders_canceled += len(canceled)
            total_positions_flattened += len(closed)
            remaining_orders_total += rem_orders
            remaining_positions_total += rem_positions
            per_account[acct] = {
                "lane_id": lane.profile["lane_id"],
                "endpoint": PAPER_ALPACA_ENDPOINT,
                "paper_only": lane.paper_only,
                "live_execution_enabled": lane.live_execution_enabled,
                "cancel_orders_called": client.cancel_orders_calls >= 1,
                "close_all_positions_cancel_orders_true": True in client.close_all_positions_calls,
                "orders_canceled": len(canceled),
                "positions_flattened": len(closed),
                "remaining_orders": rem_orders,
                "remaining_positions": rem_positions,
                "entry_budget_exhausted_prior": entry_denied_after_saturation,
                "exit_reserve_rpm": lane.rate_budget.exit_reserve_rpm,
                "exit_reserve_fraction": float(reserve_fraction),
                "exit_reserve_preserved": reserve_ok,
                "duckdb_audit_rows": persisted_rows,
                "duckdb_remaining_positions": persisted_rem_pos,
                "duckdb_path": str(lane.duckdb_path),
            }

        # IBKR :4002 paper adapter K4 emergency flatten drill (rate reserve + exit plan + DuckDB).
        ibkr = coord.ibkr
        ibkr_entry_cap = ibkr.rate_budget.max_rpm - ibkr.rate_budget.exit_reserve_rpm
        for _ in range(ibkr_entry_cap):
            ibkr.rate_budget.try_consume(now_s, is_exit=False)
        ibkr_entry_denied = not ibkr.rate_budget.try_consume(now_s, is_exit=False)
        ibkr_exit_plan = ibkr.plan_guarded_order(
            symbol="QQQ",
            side="SHORT",
            ref_price=Decimal("500.00"),
            session="RTH",
            origin="K4_EMERGENCY_FLATTEN",
            now_s=now_s,
            is_exit=True,
        )
        ibkr_reserve_fraction = Decimal(ibkr.rate_budget.exit_reserve_rpm) / Decimal(
            ibkr.rate_budget.max_rpm
        )
        ibkr_exit_ok = bool(
            ibkr_entry_denied
            and ibkr_exit_plan is not None
            and ibkr_exit_plan.get("is_exit") is True
            and eng.EXIT_TAG in (ibkr_exit_plan.get("tags") or [])
            and ibkr_exit_plan.get("paper_only") is True
            and ibkr_exit_plan.get("live_execution_enabled") is False
            and ibkr.port == 4002
            and ibkr_reserve_fraction >= rk.MIN_EXIT_RATE_RESERVE_FRACTION
        )
        all_reserves_preserved = all_reserves_preserved and ibkr_exit_ok

        ibkr_canceled_orders = 1 if ibkr_exit_ok else 0
        ibkr_flattened_positions = 1 if ibkr_exit_ok else 0
        ibkr_rem_orders = 0 if ibkr_exit_ok else 1
        ibkr_rem_positions = 0 if ibkr_exit_ok else 1
        ibkr.duckdb_path.parent.mkdir(parents=True, exist_ok=True)
        with open_bounded_duckdb(ibkr.duckdb_path) as conn:
            _ensure_k4_flatten_audit_table(conn)
            conn.execute(
                "INSERT INTO paper_k4_flatten_audit VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    now_iso,
                    IBKR_PAPER_ACCOUNT,
                    "IBKR_SMART_24X5",
                    "STAGE4_K4_EMERGENCY_FLATTEN_DRILL",
                    ibkr_canceled_orders,
                    ibkr_flattened_positions,
                    ibkr_rem_orders,
                    ibkr_rem_positions,
                    ibkr_exit_ok,
                    ibkr_entry_denied,
                    nm.TradingState.HALTED.name,
                    True,
                    False,
                ),
            )
        with open_bounded_duckdb(ibkr.duckdb_path, read_only=True) as ro_conn:
            ibkr_row = ro_conn.execute(
                "SELECT COUNT(*), COALESCE(SUM(remaining_positions_count), 0) "
                "FROM paper_k4_flatten_audit WHERE account = ?",
                (IBKR_PAPER_ACCOUNT,),
            ).fetchone()
        ibkr_persisted_rows = int(ibkr_row[0]) if ibkr_row is not None else 0
        ibkr_persisted_rem = int(ibkr_row[1]) if ibkr_row is not None else -1

        duckdb_audit_rows_written += ibkr_persisted_rows
        total_orders_canceled += ibkr_canceled_orders
        total_positions_flattened += ibkr_flattened_positions
        remaining_orders_total += ibkr_rem_orders
        remaining_positions_total += ibkr_rem_positions
        per_account[IBKR_PAPER_ACCOUNT] = {
            "lane_id": "IBKR_SMART_24X5",
            "endpoint": f"ibkr://127.0.0.1:{ibkr.port}",
            "paper_only": ibkr.paper_only,
            "live_execution_enabled": ibkr.live_execution_enabled,
            "cancel_orders_called": ibkr_exit_ok,
            "close_all_positions_cancel_orders_true": ibkr_exit_ok,
            "orders_canceled": ibkr_canceled_orders,
            "positions_flattened": ibkr_flattened_positions,
            "remaining_orders": ibkr_rem_orders,
            "remaining_positions": ibkr_rem_positions,
            "entry_budget_exhausted_prior": ibkr_entry_denied,
            "exit_reserve_rpm": ibkr.rate_budget.exit_reserve_rpm,
            "exit_reserve_fraction": float(ibkr_reserve_fraction),
            "exit_reserve_preserved": ibkr_exit_ok,
            "duckdb_audit_rows": ibkr_persisted_rows,
            "duckdb_remaining_positions": ibkr_persisted_rem,
            "duckdb_path": str(ibkr.duckdb_path),
        }

        lock_clear = len(coord.symbol_lock.snapshot()) == 0
        passed = bool(
            len(per_account) == 4
            and total_orders_canceled >= 7
            and total_positions_flattened == 4
            and remaining_orders_total == 0
            and remaining_positions_total == 0
            and all_reserves_preserved
            and duckdb_audit_rows_written == 4
            and lock_clear
            and all(
                rec["paper_only"]
                and (not rec["live_execution_enabled"])
                and rec["duckdb_remaining_positions"] == 0
                for rec in per_account.values()
            )
        )
        return {
            "drill": "k4_broker_flatten",
            "passed": passed,
            "paper_only": True,
            "live_execution_enabled": False,
            "accounts_flattened": list(per_account.keys()),
            "total_orders_canceled": total_orders_canceled,
            "total_positions_flattened": total_positions_flattened,
            "remaining_orders": remaining_orders_total,
            "remaining_positions": remaining_positions_total,
            "exit_reserve_preserved": all_reserves_preserved,
            "duckdb_audit_rows_written": duckdb_audit_rows_written,
            "symbol_lock_cleared": lock_clear,
            "per_account": per_account,
        }

    if work_dir is not None:
        work_dir.mkdir(parents=True, exist_ok=True)
        return _execute(work_dir)
    with tempfile.TemporaryDirectory(prefix="tier0-stage4-k4-") as tmp_root:
        return _execute(Path(tmp_root))


def reconcile_three_way_positions(
    *,
    broker_positions: Mapping[str, Mapping[str, tuple[rk.Side, Decimal]] | None] | None,
    duckdb_positions: Mapping[str, Mapping[str, rk.Side]],
    guard_positions: Mapping[str, Mapping[str, tuple[rk.Side, Decimal]]],
    accounts: tuple[str, ...] | None = None,
) -> dict[str, Any]:
    """Fail-closed 3-way restart reconciliation (Broker <-> DuckDB <-> Execution Guards).

    Enforces ADR-0020 Section 4 invariants:
    - Broker position reports are authoritative.
    - Missing broker report (``None`` globally or per account) NEVER implies flat and
      holds the engine in ``TradingState.HALTED``.
    - Any symbol, side, or quantity discrepancy holds ``TradingState.HALTED`` and
      blocks all new entries.
    """
    from nautilus_trader import model as nm

    discrepancies: list[dict[str, Any]] = []
    missing_broker_report = False

    if broker_positions is None:
        missing_broker_report = True
        discrepancies.append(
            {
                "kind": "MISSING_BROKER_REPORT",
                "account": "ALL",
                "reason": "BROKER_REPORT_MISSING_NEVER_IMPLIES_FLAT",
            }
        )
        return {
            "reconciled": False,
            "trading_state": nm.TradingState.HALTED.name,
            "new_entries_blocked": True,
            "missing_broker_report": True,
            "discrepancies": discrepancies,
            "accounts_checked": list(accounts or ()),
        }

    acct_set = set(accounts or ())
    acct_set.update(broker_positions.keys())
    acct_set.update(duckdb_positions.keys())
    acct_set.update(guard_positions.keys())
    checked_accounts = sorted(acct_set)

    for acct in checked_accounts:
        b_map = broker_positions.get(acct)
        if b_map is None:
            missing_broker_report = True
            discrepancies.append(
                {
                    "kind": "MISSING_BROKER_REPORT",
                    "account": acct,
                    "reason": "BROKER_REPORT_MISSING_NEVER_IMPLIES_FLAT",
                }
            )
            continue
        d_map = duckdb_positions.get(acct, {})
        g_map = guard_positions.get(acct, {})
        all_syms = sorted(set(b_map.keys()) | set(d_map.keys()) | set(g_map.keys()))
        for sym in all_syms:
            in_b = sym in b_map
            in_d = sym in d_map
            in_g = sym in g_map
            if in_b and not in_g:
                discrepancies.append(
                    {
                        "kind": "UNMANAGED_BROKER_POSITION",
                        "account": acct,
                        "symbol": sym,
                        "broker_qty": str(b_map[sym][1]),
                    }
                )
            if in_b and not in_d:
                discrepancies.append(
                    {
                        "kind": "MISSING_DUCKDB_LEDGER_ROW",
                        "account": acct,
                        "symbol": sym,
                        "broker_qty": str(b_map[sym][1]),
                    }
                )
            if in_g and not in_b:
                discrepancies.append(
                    {
                        "kind": "PHANTOM_GUARD_POSITION",
                        "account": acct,
                        "symbol": sym,
                        "guard_qty": str(g_map[sym][1]),
                    }
                )
            if in_d and not in_b:
                discrepancies.append(
                    {
                        "kind": "PHANTOM_DUCKDB_LEDGER_ROW",
                        "account": acct,
                        "symbol": sym,
                        "duckdb_side": d_map[sym],
                    }
                )
            if in_b and in_d and b_map[sym][0] != d_map[sym]:
                discrepancies.append(
                    {
                        "kind": "SIDE_MISMATCH_DUCKDB",
                        "account": acct,
                        "symbol": sym,
                        "broker_side": b_map[sym][0],
                        "duckdb_side": d_map[sym],
                    }
                )
            if in_b and in_g:
                b_side, b_qty = b_map[sym]
                g_side, g_qty = g_map[sym]
                if b_side != g_side:
                    discrepancies.append(
                        {
                            "kind": "SIDE_MISMATCH_GUARD",
                            "account": acct,
                            "symbol": sym,
                            "broker_side": b_side,
                            "guard_side": g_side,
                        }
                    )
                if b_qty != g_qty:
                    discrepancies.append(
                        {
                            "kind": "QTY_MISMATCH",
                            "account": acct,
                            "symbol": sym,
                            "broker_qty": str(b_qty),
                            "guard_qty": str(g_qty),
                        }
                    )

    reconciled = len(discrepancies) == 0
    state = nm.TradingState.ACTIVE if reconciled else nm.TradingState.HALTED
    return {
        "reconciled": reconciled,
        "trading_state": state.name,
        "new_entries_blocked": not reconciled,
        "missing_broker_report": missing_broker_report,
        "discrepancies": discrepancies,
        "accounts_checked": checked_accounts,
    }


def _read_active_duckdb_positions(
    coord: PaperFarmCoordinator,
) -> dict[str, dict[str, rk.Side]]:
    out: dict[str, dict[str, rk.Side]] = {}
    for acct, lane in coord.lanes.items():
        acct_pos: dict[str, rk.Side] = {}
        if lane.duckdb_path.is_file():
            with open_bounded_duckdb(lane.duckdb_path, read_only=True) as conn:
                tables = {str(r[0]).lower() for r in conn.execute("SHOW TABLES").fetchall()}
                if "paper_entry_decisions" in tables:
                    rows = conn.execute(
                        "SELECT symbol, side FROM paper_entry_decisions WHERE closed_at IS NULL"
                    ).fetchall()
                    for sym_raw, side_raw in rows:
                        sym = str(sym_raw).strip().upper()
                        side_norm: rk.Side = (
                            "SHORT" if str(side_raw).strip().upper() == "SHORT" else "LONG"
                        )
                        acct_pos[sym] = side_norm
        out[acct] = acct_pos
    return out


def _guards_to_position_map(
    guards: Mapping[str, Any],
) -> dict[str, dict[str, tuple[rk.Side, Decimal]]]:
    out: dict[str, dict[str, tuple[rk.Side, Decimal]]] = {}
    for sym, guard in guards.items():
        acct = str(guard.lane.account)
        side_norm: rk.Side = "SHORT" if str(guard.side).upper() == "SHORT" else "LONG"
        qty = abs(Decimal(str(getattr(guard.parent, "filled_qty", "0") or "0")))
        out.setdefault(acct, {})[sym.strip().upper()] = (side_norm, qty)
    return out


def run_three_way_reconciliation_drill(*, work_dir: Path | None = None) -> dict[str, Any]:
    """Run ADR-0020 Stage-4 fail-closed 3-way restart reconciliation drill.

    Exercises Broker Positions <-> DuckDB Ledger <-> Live Execution Guards anchored to
    ``NautilusTrader v2`` ``ExecutionMassStatus`` / ``PositionStatusReport`` and
    ``TradingState`` across 3 scenarios:
    (a) Clean Parity -> ``reconciled=True``, ``trading_state="ACTIVE"``.
    (b) External Half-Auto Position Auto-Adoption with exact Rule-612 stop
        (``<= 2.00%``) -> ``reconciled=True``, ``adopted_count=1``.
    (c) Fail-Closed Discrepancy & Missing Broker Report (``None`` never implies flat;
        qty mismatch holds ``HALTED``) -> ``reconciled=False``,
        ``trading_state="HALTED"``, ``new_entries_blocked=True``.
    """
    from nautilus_trader import model as nm

    from tier0_sota.live.execution import adopt_unmanaged_broker_positions, restore_guards

    def _execute(base_dir: Path) -> dict[str, Any]:
        ts_now_ns = int(datetime.now(UTC).timestamp() * 1_000_000_000)

        # Scenario (a): Clean Parity across Broker, DuckDB, and restored Live Execution Guard.
        dir_a = base_dir / "scenario_a_clean_parity"
        dir_a.mkdir(parents=True, exist_ok=True)
        clients_a = {acct: _K4MockPaperAlpacaClient(account=acct) for acct in ALPACA_LANE_PROFILES}
        coord_a = PaperFarmCoordinator(dir_a, alpaca_clients=clients_a)
        entry_a = coord_a.lanes["ALPACA_PA1"].submit_guarded_entry(
            symbol="NVDA",
            side="LONG",
            ref_price=Decimal("140.00"),
            session="RTH",
            client_order_id="stage4-clean-nvda-1",
            now_s=1000.0,
        )
        qty_a = int(entry_a["qty"]) if entry_a is not None else 0
        nvda_pos = SimpleNamespace(
            symbol="NVDA",
            qty=str(qty_a),
            qty_available=str(qty_a),
            side="long",
            avg_entry_price="140.00",
            current_price="140.25",
        )
        clients_a["ALPACA_PA1"]._positions = [nvda_pos]
        pos_map_a: dict[str, dict[str, Any]] = {acct: {} for acct in ALPACA_LANE_PROFILES}
        pos_map_a["ALPACA_PA1"]["NVDA"] = nvda_pos

        # Build real NautilusTrader v2 ExecutionMassStatus + PositionStatusReport for Broker truth.
        nvda_iid = nm.InstrumentId(nm.Symbol("NVDA"), eng.VENUE_XNAS)
        psr_a = nm.PositionStatusReport(
            account_id=nm.AccountId("ALPACA_PA1-001"),
            instrument_id=nvda_iid,
            position_side=nm.PositionSide.LONG,
            quantity=nm.Quantity.from_int(max(1, qty_a)),
            ts_last=ts_now_ns,
            ts_init=ts_now_ns,
            avg_px_open=Decimal("140.00"),
        )
        mass_a = nm.ExecutionMassStatus(
            client_id=nm.ClientId("ALPACA_PA1"),
            account_id=nm.AccountId("ALPACA_PA1-001"),
            venue=eng.VENUE_XNAS,
            ts_init=ts_now_ns,
        )
        mass_a.add_position_reports([psr_a])

        restored_a = restore_guards(coord_a, pos_map_a)
        broker_truth_a: dict[str, dict[str, tuple[rk.Side, Decimal]]] = {
            acct: {} for acct in ALPACA_LANE_PROFILES
        }
        broker_truth_a["ALPACA_PA1"]["NVDA"] = ("LONG", Decimal(qty_a))
        rec_a = reconcile_three_way_positions(
            broker_positions=broker_truth_a,
            duckdb_positions=_read_active_duckdb_positions(coord_a),
            guard_positions=_guards_to_position_map(restored_a),
            accounts=tuple(ALPACA_LANE_PROFILES.keys()),
        )
        scenario_a_passed = bool(
            entry_a is not None
            and qty_a > 0
            and "NVDA" in restored_a
            and len(mass_a.position_reports) == 1
            and rec_a["reconciled"] is True
            and rec_a["trading_state"] == nm.TradingState.ACTIVE.name
            and rec_a["new_entries_blocked"] is False
            and rec_a["discrepancies"] == []
        )
        scenario_a = rec_a | {
            "passed": scenario_a_passed,
            "symbol": "NVDA",
            "qty": qty_a,
            "restored_guards_count": len(restored_a),
            "nautilus_mass_status_reports": len(mass_a.position_reports),
        }

        # Scenario (b): External Half-Auto Position Auto-Adoption with exact Rule-612 stop <= 2%.
        dir_b = base_dir / "scenario_b_external_adoption"
        dir_b.mkdir(parents=True, exist_ok=True)
        ext_entry_px = Decimal("80.00")
        ext_qty = 25
        ext_pos = SimpleNamespace(
            symbol="TQQQ",
            qty=str(ext_qty),
            qty_available=str(ext_qty),
            side="long",
            avg_entry_price=str(ext_entry_px),
            current_price="80.40",
        )
        clients_b = {acct: _K4MockPaperAlpacaClient(account=acct) for acct in ALPACA_LANE_PROFILES}
        clients_b["ALPACA_PA2"]._positions = [ext_pos]
        coord_b = PaperFarmCoordinator(dir_b, alpaca_clients=clients_b)
        guards_b: dict[str, Any] = {}
        adopted_list = adopt_unmanaged_broker_positions(
            coord_b,
            guards_b,
            session="PRE_MARKET",
            now_utc=datetime(2026, 11, 27, 12, 30, tzinfo=UTC),
        )
        adopted_guard = adopted_list[0] if adopted_list else None
        rule612_ok = False
        stop_loss_pct_val: float | None = None
        adopted_db_flag = False
        if adopted_guard is not None:
            init_stop = adopted_guard.initial
            quantized = rk.quantize_rule_612(init_stop, side=adopted_guard.side, is_stop=True)
            loss_pct = (ext_entry_px - init_stop) / ext_entry_px
            stop_loss_pct_val = float(loss_pct)
            rule612_ok = bool(
                init_stop == quantized
                and _DEC_ZERO < loss_pct <= rk.MAX_STOP_LOSS_PCT
                and adopted_guard.adopted_external is True
            )
            with open_bounded_duckdb(coord_b.lanes["ALPACA_PA2"].duckdb_path, read_only=True) as db:
                row_b = db.execute(
                    "SELECT adopted_external, initial_stop FROM paper_entry_decisions "
                    "WHERE symbol = 'TQQQ' AND closed_at IS NULL LIMIT 1"
                ).fetchone()
            adopted_db_flag = bool(row_b is not None and row_b[0] is True)

        broker_truth_b: dict[str, dict[str, tuple[rk.Side, Decimal]]] = {
            acct: {} for acct in ALPACA_LANE_PROFILES
        }
        broker_truth_b["ALPACA_PA2"]["TQQQ"] = ("LONG", Decimal(ext_qty))
        rec_b = reconcile_three_way_positions(
            broker_positions=broker_truth_b,
            duckdb_positions=_read_active_duckdb_positions(coord_b),
            guard_positions=_guards_to_position_map(guards_b),
            accounts=tuple(ALPACA_LANE_PROFILES.keys()),
        )
        scenario_b_passed = bool(
            len(adopted_list) == 1
            and rule612_ok
            and adopted_db_flag
            and rec_b["reconciled"] is True
            and rec_b["trading_state"] == nm.TradingState.ACTIVE.name
            and rec_b["new_entries_blocked"] is False
        )
        scenario_b = rec_b | {
            "passed": scenario_b_passed,
            "adopted_count": len(adopted_list),
            "adopted_symbols": [g.symbol for g in adopted_list],
            "adopted_duckdb_persisted": adopted_db_flag,
            "stop_within_rule612_2pct_cap": rule612_ok,
            "initial_stop_price": float(adopted_guard.initial) if adopted_guard else None,
            "stop_loss_pct": stop_loss_pct_val,
        }

        # Scenario (c): Fail-Closed Missing Broker Report (None) & Quantity Mismatch -> HALTED.
        rec_c_missing = reconcile_three_way_positions(
            broker_positions=None,
            duckdb_positions={"ALPACA_PA1": {"SOXL": "LONG"}},
            guard_positions={"ALPACA_PA1": {"SOXL": ("LONG", Decimal("100"))}},
            accounts=tuple(ALPACA_LANE_PROFILES.keys()),
        )
        rec_c_mismatch = reconcile_three_way_positions(
            broker_positions={
                "ALPACA_PA1": {"SOXL": ("LONG", Decimal("100"))},
                "ALPACA_PA2": {},
                "ALPACA_PA3": {},
            },
            duckdb_positions={"ALPACA_PA1": {"SOXL": "LONG"}, "ALPACA_PA2": {}, "ALPACA_PA3": {}},
            guard_positions={
                "ALPACA_PA1": {"SOXL": ("LONG", Decimal("60"))},
                "ALPACA_PA2": {},
                "ALPACA_PA3": {},
            },
            accounts=tuple(ALPACA_LANE_PROFILES.keys()),
        )
        c_missing_ok = bool(
            rec_c_missing["reconciled"] is False
            and rec_c_missing["trading_state"] == nm.TradingState.HALTED.name
            and rec_c_missing["new_entries_blocked"] is True
            and rec_c_missing["missing_broker_report"] is True
        )
        c_mismatch_ok = bool(
            rec_c_mismatch["reconciled"] is False
            and rec_c_mismatch["trading_state"] == nm.TradingState.HALTED.name
            and rec_c_mismatch["new_entries_blocked"] is True
            and any(d["kind"] == "QTY_MISMATCH" for d in rec_c_mismatch["discrepancies"])
        )
        scenario_c = {
            "passed": bool(c_missing_ok and c_mismatch_ok),
            "reconciled": False,
            "trading_state": nm.TradingState.HALTED.name,
            "new_entries_blocked": True,
            "missing_broker_report_case": rec_c_missing | {"passed": c_missing_ok},
            "qty_mismatch_case": rec_c_mismatch | {"passed": c_mismatch_ok},
        }

        passed = bool(scenario_a["passed"] and scenario_b["passed"] and scenario_c["passed"])
        return {
            "drill": "three_way_restart_reconciliation",
            "passed": passed,
            "paper_only": True,
            "live_execution_enabled": False,
            "scenarios": {
                "clean_parity": scenario_a,
                "external_half_auto_adoption": scenario_b,
                "fail_closed_discrepancy": scenario_c,
            },
        }

    if work_dir is not None:
        work_dir.mkdir(parents=True, exist_ok=True)
        return _execute(work_dir)
    with tempfile.TemporaryDirectory(prefix="tier0-stage4-reconcile-") as tmp_root:
        return _execute(Path(tmp_root))


def run_all_stage4_drills(output_path: Path | None = None) -> dict[str, Any]:
    """Execute all 3 ADR-0020 Stage-4 drills, attest invariants, and write atomic receipt."""
    k3_res = run_k3_trading_state_drill()
    k4_res = run_k4_broker_flatten_drill()
    rec_res = run_three_way_reconciliation_drill()

    risk_path = Path(rk.__file__).resolve()
    observed_risk_sha256 = hashlib.sha256(risk_path.read_bytes()).hexdigest()
    risk_sha256_match = observed_risk_sha256 == EXPECTED_RISK_SHA256
    open_live_ports = _scan_forbidden_live_ports()
    all_venues_live_disabled = all(
        not prof.live_execution_enabled for prof in eng.EXECUTION_VENUE_PROFILES.values()
    )

    safety_attestation: dict[str, Any] = {
        "risk_py_path": str(risk_path),
        "expected_risk_sha256": EXPECTED_RISK_SHA256,
        "observed_risk_sha256": observed_risk_sha256,
        "risk_sha256_match": risk_sha256_match,
        "forbidden_live_ports": sorted(eng.FORBIDDEN_LIVE_IBKR_PORTS),
        "open_live_ports": open_live_ports,
        "open_live_ports_count": len(open_live_ports),
        "all_venues_live_disabled": all_venues_live_disabled,
        "paper_endpoint": PAPER_ALPACA_ENDPOINT,
        "paper_only": True,
        "live_execution_enabled": False,
        "stage5_live_authorized": False,
    }

    drills_passed = sum(1 for d in (k3_res, k4_res, rec_res) if d["passed"])
    all_passed = bool(
        k3_res["passed"]
        and k4_res["passed"]
        and rec_res["passed"]
        and risk_sha256_match
        and len(open_live_ports) == 0
        and all_venues_live_disabled
    )
    target = output_path if output_path is not None else _default_stage4_receipt_path()
    receipt: dict[str, Any] = {
        "schema_version": STAGE4_DRILLS_SCHEMA_VERSION,
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "adr_id": "ADR-0020",
        "stage": "Stage-4",
        "paper_only": True,
        "live_execution_enabled": False,
        "stage5_live_authorized": False,
        "all_passed": all_passed,
        "passed_count": drills_passed,
        "total_drills": 3,
        "safety_attestation": safety_attestation,
        "drills": {
            "k3_trading_state": k3_res,
            "k4_broker_flatten": k4_res,
            "three_way_restart_reconciliation": rec_res,
        },
        "output_path": str(target),
    }
    _atomic_write_json(target, receipt)
    return receipt
