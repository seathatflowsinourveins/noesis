"""Thin native NautilusTrader v2 24/5 session protection, 4-tier trailing & venue adapter."""

from __future__ import annotations

import hashlib
import math
import os
import shutil
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import UTC, date, datetime, timedelta
from decimal import ROUND_CEILING, ROUND_FLOOR, ROUND_HALF_UP, Context, Decimal
from functools import lru_cache
from pathlib import Path
from types import MappingProxyType, SimpleNamespace
from typing import Any, Literal, NamedTuple, Self, get_args, overload
from zoneinfo import ZoneInfo

import polars as pl
from nautilus_trader import config as _nc
from nautilus_trader import indicators as _ni
from nautilus_trader import model as nm
from nautilus_trader.adapters import interactive_brokers as _ib
from nautilus_trader.adapters import sandbox as _sbx
from nautilus_trader.backtest import (
    BacktestDataConfig,
    BacktestEngine,
    BacktestEngineConfig,
    BacktestNode,
    BacktestRunConfig,
    BacktestVenueConfig,
)
from nautilus_trader.common import Environment, LoggerConfig, LogLevel
from nautilus_trader.core import UUID4
from nautilus_trader.execution import MakerTakerFeeModel, StaticLatencyModel
from nautilus_trader.live import LiveExecutionEngineConfig, LiveNode
from nautilus_trader.persistence import DataCatalogConfig, ParquetDataCatalog
from nautilus_trader.trading import Strategy, StrategyConfig

from tier0_sota import risk as _rk
from tier0_sota import sim_modules as _sm
from tier0_sota.discovery import (
    BAR_DURATION_NS,
    MarketRegimeActor,
    MarketRegimeActorConfig,
    assert_pre_wall_ns,
    df_to_equity_and_bars,
    get_xnys_calendar,
    step_rth_5m_bar,
)
from tier0_sota.risk import Side

__all__ = [
    "BREATHING_R_LOCK_TIERS",
    "DEFAULT_R_LOCK_TIERS",
    "EXECUTION_VENUE_PROFILES",
    "EXIT_TAG",
    "FORBIDDEN_LIVE_IBKR_PORTS",
    "IBKR_OUTSIDE_RTH_TAG",
    "LIVE_TIERED_VENUE_ID",
    "LIVE_VENUE_INTENT_GRANTS",
    "POOLED_TRAILING_SCHEDULES",
    "REENTRY_MAX_ATTEMPTS_PER_SESSION",
    "REGIME_FLIP_MIN_GENERATIONS",
    "REGIME_FLIP_MIN_SECONDS",
    "R_LOCK_TIER_PRESETS",
    "SESSION_PROTECTION_24X5",
    "SIP_23X5_CUTOVER_DATE",
    "SUPPORTED_TRAILING_OFFSET_TYPES",
    "TCA_CALIBRATED_COST_BPS_1X",
    "TCA_CALIBRATED_COST_BPS_2X",
    "VENUE_LATENCY_PROFILES_NS",
    "VENUE_XNAS",
    "ExecutionVenueProfile",
    "SessionProtectionProfile",
    "SignalBacktestResult",
    "SignalExecutionConfig",
    "SignalExecutionStrategy",
    "UsEquitySessionBoundsET",
    "VenueOrderIntent",
    "build_ibkr_paper_connection_spec",
    "build_sandbox_live_node",
    "build_sota_fill_and_latency_models",
    "build_sota_venue_config",
    "build_venue_live_node_config",
    "build_venue_order_handle_spec",
    "build_venue_risk_engine_config",
    "classify_et_hm",
    "classify_us_equity_session_et",
    "compute_collared_entry_limit_price",
    "compute_collared_limit_price",
    "compute_dynamic_trailing_stop",
    "compute_non_noise_min_trail_spec",
    "compute_progressive_trailing_stop",
    "get_session_protection_profile",
    "inspect_venue_capability",
    "is_sip_dark_boats_overnight_window_et",
    "run_nautilus_catalog_backtest_node",
    "run_nautilus_signal_backtest",
    "select_pooled_trailing_schedule",
    "session_calendar_consistency",
    "step_rth_5m_bar",
    "us_equity_session_bounds_et",
    "validate_trailing_offset_type",
    "validate_venue_order_capability",
]

VENUE_XNAS, _NY_TZ = nm.Venue("XNAS"), ZoneInfo("America/New_York")
FORBIDDEN_LIVE_IBKR_PORTS = frozenset({4001, 7496, 8798, 8796})
_ZERO, _ONE, _BPS_DIV = Decimal("0"), Decimal("1"), Decimal("10000")
_QL = LoggerConfig(stdout_level=LogLevel.OFF, bypass_logging=True)
IBKR_OUTSIDE_RTH_TAG, EXIT_TAG = 'IBOrderTags:{"outsideRth":true}', "ROLE=EXIT"
_TOT, _OT, _S = nm.TrailingOffsetType, nm.OrderType, nm.OrderStatus
_NV = (_S.PENDING_CANCEL, _S.INITIALIZED, _S.RELEASED)
_WAIT = (_S.SUBMITTED, _S.PENDING_UPDATE)
_EXIT_PATIENCE_NS = LiveExecutionEngineConfig().inflight_check_threshold_ms * 1_000_000
SUPPORTED_TRAILING_OFFSET_TYPES = frozenset({_TOT.PRICE, _TOT.BASIS_POINTS})


def _is_released_exit(o: Any) -> bool:
    """Return True if an exit order is triggered, partially filled, or a market/limit close."""
    pf = o.status == _S.PARTIALLY_FILLED or float(o.filled_qty.as_double()) > 0
    return o.order_type in (_OT.MARKET, _OT.LIMIT) or pf or bool(getattr(o, "is_triggered", False))


TCA_CALIBRATED_COST_BPS_1X = Decimal("6.87")
TCA_CALIBRATED_COST_BPS_2X = Decimal("13.74")
VENUE_LATENCY_PROFILES_NS: Mapping[str, Mapping[str, int]] = MappingProxyType(
    {
        "ALPACA": MappingProxyType(
            {
                "base_latency_nanos": 12_000_000,
                "insert_latency_nanos": 28_000_000,
                "update_latency_nanos": 25_000_000,
                "cancel_latency_nanos": 18_000_000,
            }
        ),
        "IBKR": MappingProxyType(
            {
                "base_latency_nanos": 8_000_000,
                "insert_latency_nanos": 17_000_000,
                "update_latency_nanos": 15_000_000,
                "cancel_latency_nanos": 12_000_000,
            }
        ),
    }
)

MarketSession24x5 = Literal["PRE_MARKET", "RTH", "AFTER_HOURS", "OVERNIGHT"]
SessionOrClosed = MarketSession24x5 | Literal["CLOSED"]
VenueProfileId = Literal[
    "IBKR_PAPER_4002",
    "ALPACA_PAPER_200",
    "ALPACA_PAPER_1000",
    "IBKR_LIVE_3000",
    "ALPACA_LIVE_PRO_LINE_1000",
    "ALPACA_LIVE_ELITE_SMART_ROUTER",
]
VenueOrderIntent = Literal[
    "READ_ONLY",
    "PROTECTIVE",
    "OWNER_LINEAGE_ENTRY",
    "OPERATOR_CONFIRMED_ENTRY",
    "AUTONOMOUS_ENTRY",
]
_VENUE_ORDER_INTENTS: tuple[VenueOrderIntent, ...] = get_args(VenueOrderIntent)
LIVE_TIERED_VENUE_ID = "ALPACA_LIVE_PRO_LINE_1000"
LIVE_KEY_RPM_SHARES = MappingProxyType({"lane": 160, "telemetry": 5, "tv_probes": 5})


def live_reporting_budget(
    *observations: tuple[Any, Mapping[str, Any]],
) -> tuple[int, int, int, Mapping[str, Any]]:
    """Newest compatible lane configuration; observations never enlarge the live venue."""
    profile = EXECUTION_VENUE_PROFILES[LIVE_TIERED_VENUE_ID]
    candidates = []
    for raw_stamp, observation in observations:
        try:
            stamp = datetime.fromisoformat(str(raw_stamp))
            maximum = int(observation["max_rpm"])
            reserve = int(observation["exit_reserve_rpm"])
        except (KeyError, TypeError, ValueError):
            continue
        if (
            stamp.tzinfo is not None
            and 0 < maximum <= profile.max_rpm
            and (math.ceil(maximum * profile.min_exit_reserve_fraction) <= reserve <= maximum)
        ):
            candidates.append((stamp, maximum, reserve, observation))
    if candidates:
        _, maximum, reserve, selected = max(candidates, key=lambda row: row[0])
    else:
        maximum = profile.max_rpm
        reserve = math.ceil(maximum * profile.min_exit_reserve_fraction)
        selected = {}
    return maximum, reserve, maximum - reserve, selected


def live_reporting_usage(
    selected: Mapping[str, Any], max_rpm: int
) -> tuple[int | None, float | None]:
    """A measured count takes precedence; an optional percentage is never required."""

    def nonnegative(key: str) -> float | None:
        raw = selected.get(key)
        if raw is None or isinstance(raw, bool):
            return None
        try:
            value = float(raw)
        except (ValueError, TypeError, OverflowError):
            return None
        return value if math.isfinite(value) and value >= 0 else None

    used = nonnegative("used_rpm_60s")
    if used is not None and used.is_integer() and max_rpm > 0:
        pct = used / max_rpm * 100
        if math.isfinite(pct):
            return int(used), round(pct, 2)
    return None, nonnegative("utilization_pct")


# Tiers 1-2 on the single tiered LIVE venue. AUTONOMOUS_ENTRY (tier 3) is never a standing
# grant: it needs the owner opt-in and a per-leg paper-merit record on every call.
LIVE_VENUE_INTENT_GRANTS: Mapping[str, frozenset[str]] = MappingProxyType(
    {
        LIVE_TIERED_VENUE_ID: frozenset(
            {"READ_ONLY", "PROTECTIVE", "OWNER_LINEAGE_ENTRY", "OPERATOR_CONFIRMED_ENTRY"}
        )
    }
)
REENTRY_MAX_ATTEMPTS_PER_SESSION = 3
REGIME_FLIP_MIN_GENERATIONS = 3
REGIME_FLIP_MIN_SECONDS = 180


@dataclass(frozen=True)
class ExecutionVenueProfile:
    venue_id: VenueProfileId
    broker: Literal["IBKR", "ALPACA"]
    environment: Literal["PAPER", "LIVE"]
    routing_tier: str
    max_rpm: int = 3000
    max_rps: int = 50
    max_concurrent_trailed_positions: int = 20
    supports_extended_overnight_24x5: bool = True
    supports_dma: bool = True
    supports_twap: bool = True
    supports_vwap: bool = True
    order_flow_classification: Literal["held", "not_held"] = "held"
    reg_nms_covered: bool = True
    min_exit_reserve_fraction: Decimal = _rk.MIN_EXIT_RATE_RESERVE_FRACTION
    live_execution_enabled: bool = False
    supports_native_trailing: bool = True


_IB = ExecutionVenueProfile("IBKR_PAPER_4002", "IBKR", "PAPER", "IBKR_SMART_24X5")
_AB = ExecutionVenueProfile(
    "ALPACA_PAPER_200",
    "ALPACA",
    "PAPER",
    "ALPACA_PAPER_STANDARD",
    200,
    10,
    3,
    False,
    False,
    False,
    False,
)
_AP1000 = replace(
    _AB,
    venue_id="ALPACA_PAPER_1000",
    environment="PAPER",
    routing_tier="ALPACA_PAPER_PRO_LINE_1000",
    max_rpm=1000,
    max_rps=25,
    max_concurrent_trailed_positions=10,
)
_AP = replace(
    _AB,
    venue_id="ALPACA_LIVE_PRO_LINE_1000",
    environment="LIVE",
    routing_tier="ALPACA_PRO_LINE_HELD",
    max_rpm=LIVE_KEY_RPM_SHARES["lane"],
    min_exit_reserve_fraction=Decimal("0.41875"),
    max_rps=25,
    max_concurrent_trailed_positions=10,
)
_AE = replace(
    _AP,
    venue_id="ALPACA_LIVE_ELITE_SMART_ROUTER",
    routing_tier="ALPACA_ELITE_SMART_ROUTER_NOT_HELD",
    supports_dma=True,
    supports_twap=True,
    supports_vwap=True,
    order_flow_classification="not_held",
    reg_nms_covered=False,
)
_IL = replace(_IB, venue_id="IBKR_LIVE_3000", environment="LIVE")
EXECUTION_VENUE_PROFILES: dict[str, ExecutionVenueProfile] = {
    p.venue_id: p for p in (_IB, _AB, _AP1000, _IL, _AP, _AE)
}


def _resolve_venue(venue_id: str) -> ExecutionVenueProfile:
    key = str(venue_id).strip().upper()
    if (prof := EXECUTION_VENUE_PROFILES.get(key)) is None:
        raise ValueError(f"Unknown execution venue profile: {venue_id!r}")
    return prof


def _default_authorized_intents(p: ExecutionVenueProfile) -> frozenset[str]:
    """Intents a venue accepts with both tier-3 flags False (LIVE: never AUTONOMOUS_ENTRY)."""
    if p.environment == "LIVE":
        return LIVE_VENUE_INTENT_GRANTS.get(p.venue_id, frozenset()) - {"AUTONOMOUS_ENTRY"}
    return frozenset() if p.live_execution_enabled else frozenset(_VENUE_ORDER_INTENTS)


def _venue_intent_posture(p: ExecutionVenueProfile) -> dict[str, Any]:
    ok, live = _default_authorized_intents(p), p.environment == "LIVE"
    return {
        "authorized_intents": sorted(ok),
        "live_tiers": {
            "tier1_protective": live and "PROTECTIVE" in ok,
            "tier2_operator_confirmed": live and "OPERATOR_CONFIRMED_ENTRY" in ok,
            "tier3_autonomous_default": False,
        },
    }


def _intent_granted(
    p: ExecutionVenueProfile,
    *,
    intent: VenueOrderIntent = "AUTONOMOUS_ENTRY",
    autonomous_opt_in: bool = False,
    leg_merit: bool = False,
) -> bool:
    if p.environment != "LIVE":
        return not p.live_execution_enabled
    if intent == "AUTONOMOUS_ENTRY":
        return (
            p.venue_id == LIVE_TIERED_VENUE_ID and autonomous_opt_in is True and leg_merit is True
        )
    return isinstance(intent, str) and intent in _default_authorized_intents(p)


def _chk_n(v: Any, name: str, lo: int = 1, *, hi: int | None = None) -> int:
    if isinstance(v, bool) or not isinstance(v, int) or v < lo or (hi is not None and v > hi):
        raise ValueError(f"{name} out of bounds [{lo}, {hi}]: {v!r}")
    return v


def _venue_risk_cfg(cfg_cls: type[Any], vp: str, rpm: int | None) -> Any:
    prof = _resolve_venue(vp)
    r_v = None if rpm is None else _chk_n(rpm, "rate_budget_max_rpm", hi=prof.max_rpm)
    rps = max(1, (r_v + 59) // 60) if r_v is not None and r_v != prof.max_rpm else prof.max_rps
    rate = f"{rps}/00:00:01"
    return cfg_cls(bypass=False, max_order_submit_rate=rate, max_order_modify_rate=rate)


def build_venue_risk_engine_config(
    venue_profile: str = "IBKR_PAPER_4002", *, rate_budget_max_rpm: int | None = None
) -> _nc.RiskEngineConfig:
    """Build native NautilusTrader v2 RiskEngineConfig wired to venue rate limits."""
    return _venue_risk_cfg(_nc.RiskEngineConfig, venue_profile, rate_budget_max_rpm)


def build_venue_live_node_config(
    venue_profile: str = "IBKR_PAPER_4002", *, rate_budget_max_rpm: int | None = None
) -> _nc.LiveNodeConfig:
    """Build native NautilusTrader v2 LiveNodeConfig + LiveRiskEngineConfig (SANDBOX)."""
    re = _venue_risk_cfg(_nc.LiveRiskEngineConfig, venue_profile, rate_budget_max_rpm)
    return _nc.LiveNodeConfig(environment=Environment.SANDBOX, risk_engine=re)


def inspect_venue_capability(
    venue_id: str,
    *,
    intent: VenueOrderIntent = "AUTONOMOUS_ENTRY",
    autonomous_opt_in: bool = False,
    leg_merit: bool = False,
    **o: Any,
) -> dict[str, Any]:
    """Evaluate venue routing, algo, RPM headroom & ADR-0029 three-tier live posture."""
    p = _resolve_venue(venue_id)
    algo, rr = o.get("algo", "STOP_LIMIT"), o.get("requested_rpm")
    req24 = bool(o.get("require_24x5_overnight", False))
    res_rpm = _rk.ProtectiveExitRateBudget(p.max_rpm, p.min_exit_reserve_fraction).exit_reserve_rpm
    caps = {"DMA": p.supports_dma, "TWAP": p.supports_twap, "VWAP": p.supports_vwap}
    rsn: list[str] = []
    if rr is not None and not (0 < rr <= p.max_rpm):
        rsn.append(f"requested_rpm={rr} outside (0, {p.max_rpm}]")
    if algo in caps and not caps[algo]:
        rsn.append(f"algo={algo} unsupported on {p.routing_tier}")
    if algo == "ADAPTIVE" and p.broker != "IBKR":
        rsn.append(f"algo={algo} restricted to IBKR routing")
    if req24 and not p.supports_extended_overnight_24x5:
        rsn.append(f"24/5 overnight session unsupported on {p.routing_tier}")
    cap_ok = not rsn
    exec_now = _intent_granted(
        p,
        intent=intent,
        autonomous_opt_in=autonomous_opt_in,
        leg_merit=leg_merit,
    )
    if not exec_now:
        if p.environment == "LIVE" and p.venue_id == LIVE_TIERED_VENUE_ID:
            if intent == "AUTONOMOUS_ENTRY":
                rsn.append(
                    "LIVE Tier 3 autonomous entry refused "
                    "(live_execution_enabled=False; Tiers 1-2 granted via ADR-0029)"
                )
            else:
                rsn.append(
                    f"LIVE intent {intent!r} refused on {p.venue_id} (live_execution_enabled=False)"
                )
        else:
            rsn.append("LIVE execution hard-refused (live_execution_enabled=False)")
    return {
        "venue_id": p.venue_id,
        "broker": p.broker,
        "environment": p.environment,
        "routing_tier": p.routing_tier,
        "max_rpm": p.max_rpm,
        "max_rps": p.max_rps,
        "live_execution_enabled": p.live_execution_enabled,
        "supports_extended_overnight_24x5": p.supports_extended_overnight_24x5,
        "allowed": cap_ok and exec_now,
        "capability_ok": cap_ok,
        "executable_now": exec_now,
        "reasons": rsn,
        "exit_reserve_rpm": res_rpm,
        "active_entry_rpm": p.max_rpm - res_rpm,
        **_venue_intent_posture(p),
    }


def validate_venue_order_capability(
    venue_id: str,
    *,
    intent: VenueOrderIntent = "AUTONOMOUS_ENTRY",
    autonomous_opt_in: bool = False,
    leg_merit: bool = False,
    **o: Any,
) -> ExecutionVenueProfile:
    """Enforce venue capabilities; LIVE returns only for a tier-granted intent (default refuses).

    PAPER ignores ``intent``. LIVE returns for an intent in ``LIVE_VENUE_INTENT_GRANTS``, or for
    ``AUTONOMOUS_ENTRY`` on the tiered venue when both flags are literally ``True``.
    """
    st = inspect_venue_capability(
        venue_id,
        intent=intent,
        autonomous_opt_in=autonomous_opt_in,
        leg_merit=leg_merit,
        **o,
    )
    if not st["capability_ok"]:
        raise ValueError("; ".join(st["reasons"]))
    prof = _resolve_venue(venue_id)
    if not st["executable_now"]:
        raise PermissionError(f"Refused live profile {venue_id!r}: live_execution_enabled=False")
    return prof


def validate_trailing_offset_type(offset_type: nm.TrailingOffsetType) -> nm.TrailingOffsetType:
    """Validate IBKR-compatible TrailingOffsetType (PRICE or BASIS_POINTS only)."""
    if not isinstance(offset_type, _TOT) or offset_type not in SUPPORTED_TRAILING_OFFSET_TYPES:
        raise ValueError(f"Unsupported TrailingOffsetType {offset_type!r}; use PRICE/BASIS_POINTS")
    return offset_type


def build_ibkr_paper_connection_spec(
    *, host: str = "127.0.0.1", port: int = 4002, client_id: int = 101
) -> dict[str, Any]:
    """Paper-only IBKR Gateway :4002/:7497 connection spec backed by native IBKR configs."""
    if port in FORBIDDEN_LIVE_IBKR_PORTS or port not in (4002, 7497):
        raise ValueError(f"Refused IBKR port {port}; Paper permits :4002 / :7497 only")
    dkw: dict[str, Any] = {"host": host, "port": port, "client_id": client_id}
    dc = _ib.InteractiveBrokersDataClientConfig(**dkw, use_regular_trading_hours=False)
    ec = _ib.InteractiveBrokersExecutionClientConfig(**dkw)
    return dkw | {
        "adapter": "nautilus_trader.interactive_brokers",
        "paper_only": True,
        "live_execution_enabled": False,
        "data_client_config": type(dc).__name__,
        "exec_client_config": type(ec).__name__,
    }


def build_sandbox_live_node(
    *,
    venue_profile: str = "IBKR_PAPER_4002",
    starting_cash: Decimal = Decimal("100000"),
    rate_budget_max_rpm: int | None = None,
) -> LiveNode:
    """Instantiate real NautilusTrader v2 LiveNode in Environment.SANDBOX."""
    validate_venue_order_capability(venue_profile)
    usd = nm.Currency.from_str("USD")
    sbx = _sbx.SandboxExecutionClientConfig(
        nm.Venue("XNAS"),
        [nm.Money(float(starting_cash), usd)],
        oms_type=nm.OmsType.NETTING,
        account_type=nm.AccountType.MARGIN,
        fee_model=MakerTakerFeeModel(Decimal("0.0004"), Decimal("0.0004")),
        support_contingent_orders=True,
        use_reduce_only=False,
    )
    lcfg = build_venue_live_node_config(venue_profile, rate_budget_max_rpm=rate_budget_max_rpm)
    b = LiveNode.builder("tier0-sandbox", nm.TraderId("TIER0-SANDBOX-001"), Environment.SANDBOX)
    b = b.with_risk_engine_config(lcfg.risk_engine).with_logging(_QL)
    return b.add_simulated_exec_client("XNAS", _sbx.SandboxExecutionClientFactory(), sbx).build()


@dataclass(frozen=True)
class SessionProtectionProfile:
    session: SessionOrClosed
    order_mode: Literal["STOP_MARKET", "STOP_LIMIT"]
    initial_max_loss_pct: Decimal
    breakeven_trigger_pct: Decimal
    min_trail_pct: Decimal
    natr_trail_mult: Decimal
    limit_collar_pct: Decimal
    max_notional_scale: Decimal
    outside_rth: bool

    @property
    def limit_collar_bps(self) -> Decimal:
        """Session collar width expressed in basis points (35 Pre/After, 50 Overnight)."""
        return self.limit_collar_pct * _BPS_DIV


def _sp(
    s: SessionOrClosed, m: Literal["STOP_MARKET", "STOP_LIMIT"], v: str, o: bool
) -> SessionProtectionProfile:
    return SessionProtectionProfile(s, m, *(Decimal(x) for x in v.split()), o)


SESSION_PROTECTION_24X5: dict[MarketSession24x5, SessionProtectionProfile] = {
    "RTH": _sp("RTH", "STOP_MARKET", "0.0200 0.0040 0.0035 1.25 0.0000 1.00", False),
    "PRE_MARKET": _sp("PRE_MARKET", "STOP_LIMIT", "0.0150 0.0045 0.0050 1.50 0.0035 0.60", True),
    "AFTER_HOURS": _sp("AFTER_HOURS", "STOP_LIMIT", "0.0150 0.0045 0.0050 1.50 0.0035 0.60", True),
    "OVERNIGHT": _sp("OVERNIGHT", "STOP_LIMIT", "0.0100 0.0030 0.0060 1.75 0.0050 0.35", True),
}
_CLOSED_PROFILE = _sp("CLOSED", "STOP_LIMIT", "0.0100 0.0030 0.0060 1.75 0.0050 0.00", True)
_SESSION_ALIASES = {"POST_MARKET": "AFTER_HOURS", "OVERNIGHT_BOATS": "OVERNIGHT"}
_K4 = ("initial_max_loss_pct", "breakeven_trigger_pct", "min_trail_pct", "natr_trail_mult")


def _mk_sched(spec: str) -> dict[MarketSession24x5, SessionProtectionProfile]:
    p, b = spec.split("|"), SESSION_PROTECTION_24X5
    vals = (p[0], p[1], p[1], p[2])
    return {
        s: replace(b[s], **dict(zip(_K4, map(Decimal, v.split()), strict=True)))
        for s, v in zip(b, vals, strict=True)
    }


POOLED_TRAILING_SCHEDULES: dict[str, dict[MarketSession24x5, SessionProtectionProfile]] = {
    "baseline": SESSION_PROTECTION_24X5,
    "tight_near_lossless": _mk_sched(
        "0.0150 0.0025 0.0025 1.00|0.0125 0.0030 0.0035 1.25|0.0100 0.0025 0.0050 1.50"
    ),
    "wide_natr_adaptive": _mk_sched(
        "0.0200 0.0060 0.0050 1.50|0.0150 0.0055 0.0050 1.50|0.0100 0.0040 0.0060 1.75"
    ),
}


def select_pooled_trailing_schedule(
    natr_pct: Decimal,
) -> tuple[str, dict[MarketSession24x5, SessionProtectionProfile]]:
    """Select causal NATR-bucketed trailing schedule strictly <= 2.00% initial stop."""
    v = max(_ZERO, Decimal(str(natr_pct)))
    key = (
        "tight_near_lossless"
        if v <= Decimal("0.015")
        else ("baseline" if v <= Decimal("0.030") else "wide_natr_adaptive")
    )
    return key, POOLED_TRAILING_SCHEDULES[key]


def get_session_protection_profile(
    session: SessionOrClosed | str,
    profiles: dict[MarketSession24x5, SessionProtectionProfile] | None = None,
) -> SessionProtectionProfile:
    """Resolve 4-key 24/5 profile or fail-closed _CLOSED_PROFILE."""
    amap = profiles if profiles is not None else SESSION_PROTECTION_24X5
    key = _SESSION_ALIASES.get(str(session).strip().upper(), str(session).strip().upper())
    if key in ("CLOSED", "WEEKEND_CLOSED", "DAILY_PAUSE_CLOSED"):
        return _CLOSED_PROFILE
    if key in amap:
        return amap[key]  # type: ignore[index]
    raise ValueError(f"Unknown 24/5 market session: {session!r}")


def build_venue_order_handle_spec(
    venue_id: str = "IBKR_PAPER_4002",
    session: SessionOrClosed | str = "RTH",
    trailing_schedule: str = "baseline",
) -> dict[str, Any]:
    """Build deterministic SOTA venue order-handle budget & 24/5 session execution spec."""
    prof = _resolve_venue(venue_id)
    sched_key = str(trailing_schedule).strip().lower()
    if sched_key not in POOLED_TRAILING_SCHEDULES:
        raise ValueError(f"Unknown trailing_schedule: {trailing_schedule!r}")
    sess_prof = get_session_protection_profile(session, POOLED_TRAILING_SCHEDULES[sched_key])
    re_cfg = build_venue_risk_engine_config(prof.venue_id)
    exit_reserve_rpm = _rk.ProtectiveExitRateBudget(
        prof.max_rpm, prof.min_exit_reserve_fraction
    ).exit_reserve_rpm
    entry_modify_rpm_budget = prof.max_rpm - exit_reserve_rpm
    cadence_secs = round(
        max(
            1.0,
            (60.0 * prof.max_concurrent_trailed_positions)
            / max(1.0, entry_modify_rpm_budget * 0.5),
        ),
        2,
    )
    return {
        "schema_version": "tier0.venue-order-handle.v1",
        "venue_profile": prof.venue_id,
        "broker": prof.broker,
        "environment": prof.environment,
        "routing_tier": prof.routing_tier,
        "max_rpm": prof.max_rpm,
        "max_rps": prof.max_rps,
        "entry_modify_rpm_budget": entry_modify_rpm_budget,
        "exit_reserve_rpm": exit_reserve_rpm,
        "min_exit_reserve_fraction": float(prof.min_exit_reserve_fraction),
        "max_concurrent_trailed_positions": prof.max_concurrent_trailed_positions,
        "trailing_modify_cadence_secs": cadence_secs,
        "session": sess_prof.session,
        "trailing_schedule": sched_key,
        "session_order_mode": sess_prof.order_mode,
        "limit_collar_bps": float(sess_prof.limit_collar_bps),
        "initial_max_loss_pct": float(sess_prof.initial_max_loss_pct),
        "max_notional_scale": float(sess_prof.max_notional_scale),
        "outside_rth": sess_prof.outside_rth,
        "supports_native_trailing": prof.supports_native_trailing,
        "supports_extended_overnight_24x5": prof.supports_extended_overnight_24x5,
        "supports_dma": prof.supports_dma,
        "supports_twap": prof.supports_twap,
        "supports_vwap": prof.supports_vwap,
        "order_flow_classification": prof.order_flow_classification,
        "reg_nms_covered": prof.reg_nms_covered,
        "nautilus_submit_rate": str(re_cfg.max_order_submit_rate),
        "nautilus_modify_rate": str(re_cfg.max_order_modify_rate),
        "paper_only": prof.environment == "PAPER",
        "live_execution_enabled": prof.live_execution_enabled,
        "executable_now": prof.environment == "PAPER" and not prof.live_execution_enabled,
        **_venue_intent_posture(prof),
    }


def _et_dt(ts_utc_ns: int) -> datetime:
    if isinstance(ts_utc_ns, bool) or not isinstance(ts_utc_ns, int) or ts_utc_ns < 0:
        raise ValueError(f"ts_utc_ns must be non-negative int, got {ts_utc_ns!r}")
    sec, rem = divmod(ts_utc_ns, 1_000_000_000)
    return datetime.fromtimestamp(sec, tz=UTC).replace(microsecond=rem // 1000).astimezone(_NY_TZ)


# US equity session clock. Every intraday boundary of a trading day comes from an upstream calendar:
#   exchange_calendars XNYS (discovery.get_xnys_calendar, the calendar the PIT and backtest lanes
#     already use) is the authority for "is this day a session" and for the regular open and close;
#   pandas_market_calendars NYSE supplies the pre-market open ("pre") and the post-market close
#     ("post"), which exchange_calendars does not model. On a 13:00 early close its special_post
#     rule ends the extended session at 17:00 ET instead of 20:00.
# Neither library models the overnight session, so "20:00 ET on a night before an XNYS session"
# stays derived from the XNYS session list. The minute constants below are that overnight open and
# the pre-upstream bounds, which apply only to a day whose upstream bounds cannot be used: outside
# the XNYS range, pandas_market_calendars unavailable, its row for the day unreadable, or the two
# calendars disagreeing. session_calendar_consistency(day) reports which, so the supervisor can log
# it; "fallback" on a day inside the XNYS range is the state to alert on.
# A failed pandas_market_calendars load is not remembered. The classifier asks again when a day is
# first looked up (one attempt per ET day, so a failing upstream is never hit once per call) and
# session_calendar_consistency asks again on every call; a day already answered keeps its fallback
# until one of the two succeeds. A loaded table is never rebuilt, and loading it drops the per-day
# records made while it was missing, so every day gets its upstream bounds back. An unreadable row
# stays unreadable for the life of the process.
type _HmBounds = tuple[int, int, int, int]  # pre open, regular open, regular close, post close

_OVERNIGHT_OPEN_HM = 1200
_FALLBACK_BOUNDS_HM: _HmBounds = (240, 570, 960, 1200)
_NYSE_LOAD_FAILED = "pandas_market_calendars_unavailable"
_NYSE_ROW_INVALID = "pandas_market_calendars_row_invalid"


@lru_cache(maxsize=2048)
def _xnys_info(ny_day: date) -> tuple[bool, int] | None:
    from exchange_calendars.errors import DateOutOfBounds

    xnys = get_xnys_calendar()
    try:
        if not (xnys.first_session.date() <= ny_day <= xnys.last_session.date()):
            return None
        if not xnys.is_session(iso := ny_day.isoformat()):
            return (False, 960)
        c = xnys.session_close(iso).to_pydatetime().astimezone(_NY_TZ)
        return (True, c.hour * 60 + c.minute)
    except DateOutOfBounds:
        return None


@lru_cache(maxsize=1)
def _nyse_extended_hours_rows() -> Mapping[date, _HmBounds | str]:
    """pandas_market_calendars NYSE (pre, open, close, post) ET minutes per session day.

    One schedule() call over the XNYS range, because days outside it use the fallback anyway. A row
    that cannot be read is kept as its error text, so it costs that day only. Raises when the
    calendar cannot be loaded at all: lru_cache keeps only a returned value, so a failed load is
    tried again by the next caller and a loaded table is never rebuilt.
    """
    import pandas_market_calendars as mcal

    xnys = get_xnys_calendar()
    sched: Any = mcal.get_calendar("NYSE").schedule(
        start_date=xnys.first_session.date().isoformat(),
        end_date=xnys.last_session.date().isoformat(),
        start="pre",
        end="post",
        tz=_NY_TZ.key,
    )
    table: dict[date, _HmBounds | str] = {}
    columns = (sched[name] for name in ("pre", "market_open", "market_close", "post"))
    for session, *marks in zip(sched.index, *columns, strict=True):
        day = session.date()
        try:
            # Wall-clock minutes from the session's ET midnight: a mark on another date falls
            # outside 0..1200 and fails the ordering check in _session_day.
            pre, opn, cls, post = (
                int((m.date() - day).days * 1440 + m.hour * 60 + m.minute) for m in marks
            )
        except Exception as exc:  # an unreadable row (NaT, wrong type) costs that day only
            table[day] = f"{type(exc).__name__}: {exc}"
        else:
            table[day] = (pre, opn, cls, post)
    _session_day.cache_clear()  # per-day records made while the load was failing are stale now
    return MappingProxyType(table)


def _nyse_extended_hours_table() -> tuple[Mapping[date, _HmBounds | str], str | None]:
    """The pandas_market_calendars table and its load error. Never raises.

    An upstream failure gives an empty table and its text for session_calendar_consistency. The
    failure is not kept here: _session_day keeps the day's fallback record, which bounds the
    attempts, and the next day or the next consistency check tries the load again.
    """
    try:
        return _nyse_extended_hours_rows(), None
    except Exception as exc:  # any upstream import or schedule failure means fallback, not a raise
        return MappingProxyType({}), f"{type(exc).__name__}: {exc}"


class _SessionDay(NamedTuple):
    """One ET day as the session clock sees it, with what each upstream calendar reported."""

    bounds_hm: _HmBounds | None  # (pre, open, close, post) in use; None = closed
    reason: str  # "ok" = both calendars cover the day and agree; otherwise why the fallback applies
    xnys_in_range: bool
    xnys_hm: tuple[int, int] | None  # XNYS regular (open, close); None = not an XNYS session
    nyse_hm: _HmBounds | None  # pandas_market_calendars row; None = not a session, or unreadable
    nyse_error: str | None  # the load error, or the error of this day's unreadable row


@lru_cache(maxsize=2048)
def _session_day(ny_day: date) -> _SessionDay:
    inf = _xnys_info(ny_day)
    if inf is None:  # outside the XNYS range: weekday rule with the pre-upstream bounds
        bounds = _FALLBACK_BOUNDS_HM if ny_day.weekday() < 5 else None
        return _SessionDay(bounds, "exchange_calendars_out_of_range", False, None, None, None)
    xnys_hm: tuple[int, int] | None = None
    fallback: _HmBounds | None = None
    if inf[0]:
        xnys_open = get_xnys_calendar().session_open(ny_day.isoformat())
        opn = xnys_open.to_pydatetime().astimezone(_NY_TZ)
        xnys_hm = (opn.hour * 60 + opn.minute, inf[1])
        fallback = (_FALLBACK_BOUNDS_HM[0], _FALLBACK_BOUNDS_HM[1], inf[1], _FALLBACK_BOUNDS_HM[3])
    table, error = _nyse_extended_hours_table()
    row = table.get(ny_day)
    nyse_hm = None if isinstance(row, str) else row
    if error is not None:
        reason = _NYSE_LOAD_FAILED
    elif isinstance(row, str):
        reason, error = _NYSE_ROW_INVALID, row
    elif (xnys_hm is None) != (nyse_hm is None):
        reason = "session_mismatch"
    elif xnys_hm is None or nyse_hm is None:  # both agree: not a session
        return _SessionDay(None, "ok", True, None, None, None)
    elif xnys_hm[1] != nyse_hm[2]:
        reason = "regular_close_mismatch"
    elif xnys_hm[0] != nyse_hm[1]:
        reason = "regular_open_mismatch"
    elif not (0 <= nyse_hm[0] < nyse_hm[1] < nyse_hm[2] <= nyse_hm[3] <= _OVERNIGHT_OPEN_HM):
        reason = "extended_bounds_out_of_order"
    else:
        bounds = (nyse_hm[0], xnys_hm[0], xnys_hm[1], nyse_hm[3])
        return _SessionDay(bounds, "ok", True, xnys_hm, nyse_hm, None)
    return _SessionDay(fallback, reason, True, xnys_hm, nyse_hm, error)


@overload
def classify_et_hm(hm: int, rth_close_hm: int = ...) -> MarketSession24x5: ...


@overload
def classify_et_hm(
    hm: int,
    rth_close_hm: int = ...,
    *,
    pre_open_hm: int = ...,
    rth_open_hm: int = ...,
    post_close_hm: int = ...,
) -> SessionOrClosed: ...


def classify_et_hm(
    hm: int,
    rth_close_hm: int = 960,
    *,
    pre_open_hm: int = _FALLBACK_BOUNDS_HM[0],
    rth_open_hm: int = _FALLBACK_BOUNDS_HM[1],
    post_close_hm: int = _FALLBACK_BOUNDS_HM[3],
) -> SessionOrClosed:
    """Classify ET minute-of-day into a US equity 24/5 session label.

    The keyword bounds default to a regular day, for which the result is never CLOSED. A
    post_close_hm before 20:00 (early-close day) makes the gap up to the overnight open CLOSED.
    """
    if pre_open_hm <= hm < rth_open_hm:
        return "PRE_MARKET"
    if rth_open_hm <= hm < rth_close_hm:
        return "RTH"
    if rth_close_hm <= hm < post_close_hm:
        return "AFTER_HOURS"
    if post_close_hm <= hm < _OVERNIGHT_OPEN_HM:
        return "CLOSED"
    return "OVERNIGHT"


def classify_us_equity_session_et(ts_utc_ns: int) -> SessionOrClosed:
    """Classify UTC ns timestamp into US 24/5 ET session or CLOSED via the upstream calendars."""
    dt_et = _et_dt(ts_utc_ns)
    ny_day, hm = dt_et.date(), dt_et.hour * 60 + dt_et.minute
    if hm >= _OVERNIGHT_OPEN_HM:
        next_is_session = _session_day(ny_day + timedelta(days=1)).bounds_hm is not None
        return "OVERNIGHT" if next_is_session else "CLOSED"
    bounds = _session_day(ny_day).bounds_hm
    if bounds is None:
        return "CLOSED"
    pre, opn, cls, post = bounds
    return classify_et_hm(hm, cls, pre_open_hm=pre, rth_open_hm=opn, post_close_hm=post)


@dataclass(frozen=True, slots=True)
class UsEquitySessionBoundsET:
    """Session boundaries of one trading day as America/New_York datetimes."""

    pre_open: datetime
    regular_open: datetime
    regular_close: datetime
    post_close: datetime
    source: Literal["upstream", "fallback"]


def _ny_date(day: date) -> date:
    if isinstance(day, datetime):
        return (day.astimezone(_NY_TZ) if day.tzinfo else day).date()
    return day


def us_equity_session_bounds_et(day: date) -> UsEquitySessionBoundsET | None:
    """Return the session boundaries the classifier uses for `day`, or None for a non-session day.

    Pure (no broker call, no I/O), so the supervisor can compare it with the broker's calendar.
    `source` is "fallback" when the upstream bounds could not be used for the day;
    session_calendar_consistency(day) gives the reason.
    """
    ny_day = _ny_date(day)
    rec = _session_day(ny_day)
    if rec.bounds_hm is None:
        return None
    pre, opn, cls, post = (
        datetime(ny_day.year, ny_day.month, ny_day.day, hm // 60, hm % 60, tzinfo=_NY_TZ)
        for hm in rec.bounds_hm
    )
    return UsEquitySessionBoundsET(
        pre, opn, cls, post, "upstream" if rec.reason == "ok" else "fallback"
    )


def session_calendar_consistency(day: date) -> dict[str, Any]:
    """Report how the two upstream calendars compare for `day`; for the supervisor to log.

    `consistent` is True when both calendars cover the day and agree on session, regular open and
    regular close. Otherwise the classifier uses the pre-upstream bounds and `reason` says why;
    `source == "fallback"` with `exchange_calendars_xnys.in_range` True is the state to alert on.
    No broker call, no I/O, no logging. When the last pandas_market_calendars load failed, this
    check tries the load again (one attempt per call), and a load that now works gives every day
    its upstream bounds back.
    """
    ny_day = _ny_date(day)
    rec = _session_day(ny_day)
    if rec.reason == _NYSE_LOAD_FAILED:
        rec = _session_day.__wrapped__(ny_day)  # bypass the day's remembered failure
    xnys, nyse = rec.xnys_hm, rec.nyse_hm
    nyse_known = rec.xnys_in_range and rec.nyse_error is None
    return {
        "schema_version": "tier0.session-calendar-consistency.v1",
        "day": ny_day.isoformat(),
        "consistent": rec.reason == "ok",
        "reason": rec.reason,
        "source": "upstream" if rec.reason == "ok" else "fallback",
        "is_session": rec.bounds_hm is not None,
        "bounds_hm": list(rec.bounds_hm) if rec.bounds_hm is not None else None,
        "exchange_calendars_xnys": {
            "in_range": rec.xnys_in_range,
            "is_session": (xnys is not None) if rec.xnys_in_range else None,
            "regular_open_hm": xnys[0] if xnys else None,
            "regular_close_hm": xnys[1] if xnys else None,
        },
        "pandas_market_calendars_nyse": {
            "is_session": (nyse is not None) if nyse_known else None,
            "pre_open_hm": nyse[0] if nyse else None,
            "regular_open_hm": nyse[1] if nyse else None,
            "regular_close_hm": nyse[2] if nyse else None,
            "post_close_hm": nyse[3] if nyse else None,
            "error": rec.nyse_error,
        },
    }


SIP_23X5_CUTOVER_DATE: date = date(2026, 12, 6)


def is_sip_dark_boats_overnight_window_et(ts_utc_ns: int) -> bool:
    """True iff post-SIP-23x5 cutover, 20:00-21:00 ET, and an OVERNIGHT-classified trading night."""
    dt_et = _et_dt(ts_utc_ns)
    hm = dt_et.hour * 60 + dt_et.minute
    return (
        dt_et.date() >= SIP_23X5_CUTOVER_DATE
        and 1200 <= hm < 1260
        and classify_us_equity_session_et(ts_utc_ns) == "OVERNIGHT"
    )


def compute_collared_limit_price(
    trigger_price: Decimal, side: Side, collar_pct: Decimal
) -> Decimal:
    """Compute a Rule-612 collared limit price for extended/overnight STOP_LIMIT exits."""
    trig, collar = Decimal(str(trigger_price)), Decimal(str(collar_pct))
    if (
        not trig.is_finite()
        or trig <= _ZERO
        or not collar.is_finite()
        or not (_ZERO <= collar < Decimal("0.20"))
    ):
        raise ValueError(f"Invalid trigger_price={trig!r} or collar_pct={collar!r}")
    if side not in ("LONG", "SHORT"):
        raise ValueError(f"Unsupported side: {side!r}")
    px = max(_rk.TICK_SUB_DOLLAR, trig * (_ONE - collar if side == "LONG" else _ONE + collar))
    return _rk.quantize_rule_612(px, side=side, is_stop=False)


def compute_collared_entry_limit_price(
    ref_price: Decimal, side: Side, collar_pct: Decimal
) -> Decimal:
    """Compute a Rule-612 collared LIMIT price for outside-RTH entries.

    LONG entries buy up to `ref_price * (1 + collar_pct)` rounded conservatively down;
    SHORT entries sell down to `ref_price * (1 - collar_pct)` rounded conservatively up.
    """
    ref, collar = Decimal(str(ref_price)), Decimal(str(collar_pct))
    if (
        not ref.is_finite()
        or ref <= _ZERO
        or not collar.is_finite()
        or not (_ZERO <= collar < Decimal("0.20"))
    ):
        raise ValueError(f"Invalid ref_price={ref!r} or collar_pct={collar!r}")
    if side not in ("LONG", "SHORT"):
        raise ValueError(f"Unsupported side: {side!r}")
    px = max(_rk.TICK_SUB_DOLLAR, ref * (_ONE + collar if side == "LONG" else _ONE - collar))
    return _rk.quantize_rule_612(px, side=side, is_stop=False)


def _hard_stop(
    entry: Decimal, side: Side, prof: SessionProtectionProfile
) -> tuple[Decimal, Decimal]:
    cap = min(prof.initial_max_loss_pct, _rk.MAX_STOP_LOSS_PCT)
    return cap, _rk.compute_capped_stop_price(entry, side, max_loss_pct=cap)


DEFAULT_R_LOCK_TIERS: tuple[tuple[Decimal, Decimal, Decimal, Decimal], ...] = (
    (Decimal("3"), Decimal("2.35"), Decimal("0.25"), Decimal("0.0010")),
    (Decimal("2"), Decimal("1.35"), Decimal("0.40"), Decimal("0.0012")),
    (Decimal("1"), Decimal("0.45"), Decimal("0.65"), Decimal("0.0015")),
)
BREATHING_R_LOCK_TIERS: tuple[tuple[Decimal, Decimal, Decimal, Decimal], ...] = (
    (Decimal("5"), Decimal("3.50"), Decimal("0.35"), Decimal("0.0025")),
    (Decimal("3"), Decimal("1.85"), Decimal("0.50"), Decimal("0.0030")),
    (Decimal("1.5"), Decimal("0.60"), Decimal("0.75"), Decimal("0.0035")),
)
R_LOCK_TIER_PRESETS: Mapping[str, tuple[tuple[Decimal, Decimal, Decimal, Decimal], ...]] = (
    MappingProxyType(
        {
            "default_tight": DEFAULT_R_LOCK_TIERS,
            "breathing_compound": BREATHING_R_LOCK_TIERS,
        }
    )
)


def compute_progressive_trailing_stop(
    *,
    entry_price: Decimal,
    side: Side,
    favorable_extreme: Decimal,
    current_stop: Decimal,
    profile: SessionProtectionProfile | None = None,
    session: SessionOrClosed | None = None,
    cost_bps_per_side: Decimal = Decimal("4.0"),
    natr_pct: Decimal = _ZERO,
    initial_stop: Decimal | None = None,
    breakeven_trigger_override: Decimal | None = None,
    r_lock_tiers: Sequence[tuple[Decimal, Decimal, Decimal, Decimal]] | None = None,
    enable_half_r_micro_lock: bool = True,
    min_trail_floor_mult: Decimal = _ONE,
    non_noise_min_trail_pct: Decimal | None = None,
    catalyst_trailing_mult: Decimal | int | float | str | None = None,
) -> tuple[Decimal, int, Decimal]:
    """4-tier progressive lossless trailing bounded strictly by immutable risk.py cap."""
    prof = profile or (get_session_protection_profile(session) if session is not None else None)
    if prof is None or side not in ("LONG", "SHORT"):
        raise ValueError(f"Invalid profile={prof!r} or side={side!r}")
    entry, fav, cur = (Decimal(str(v)) for v in (entry_price, favorable_extreme, current_stop))
    cost_bps = max(_ZERO, Decimal(str(cost_bps_per_side)))
    natr = max(_ZERO, Decimal(str(natr_pct)))
    floor_mult = max(_ONE, Decimal(str(min_trail_floor_mult)))
    if not all(v.is_finite() and v > _ZERO for v in (entry, fav, cur)):
        raise ValueError("entry_price, favorable_extreme, current_stop must be > 0")
    cat_mult = (
        _dec_nonneg(catalyst_trailing_mult, "catalyst_trailing_mult", strict_pos=True)
        if catalyst_trailing_mult is not None
        else None
    )
    if cat_mult is not None and (cat_mult < Decimal("0.50") or cat_mult > Decimal("1.50")):
        raise ValueError(f"catalyst_trailing_mult must be within [0.50, 1.50], got {cat_mult!r}")
    cap, hard = _hard_stop(entry, side, prof)
    nn_trail = (
        min(cap, _dec_nonneg(non_noise_min_trail_pct, "non_noise_min_trail_pct", strict_pos=True))
        if non_noise_min_trail_pct is not None
        else None
    )
    is_l, better = side == "LONG", (max if side == "LONG" else min)
    behind = (lambda a, b: a < b) if is_l else (lambda a, b: a > b)
    q_stop = lambda p: _rk.quantize_rule_612(p, side=side, is_stop=True)  # noqa: E731
    fav_, cand = better(entry, fav), better(hard, q_stop(cur))
    base_trail = min(cap, max(prof.min_trail_pct * floor_mult, natr * prof.natr_trail_mult))
    if cat_mult is not None:
        base_trail = min(
            cap,
            max(
                prof.min_trail_pct * floor_mult,
                (base_trail / cat_mult).quantize(_PCT_Q6, rounding=ROUND_HALF_UP),
            ),
        )
    if nn_trail is not None and not enable_half_r_micro_lock:
        base_trail = min(cap, max(base_trail, nn_trail))
    eff_trail, tier = base_trail, 0
    fav_gain = (fav_ - entry) if is_l else (entry - fav_)
    eff_be_trigger = (
        min(prof.breakeven_trigger_pct, max(_ZERO, Decimal(str(breakeven_trigger_override))))
        if breakeven_trigger_override is not None
        else prof.breakeven_trigger_pct
    )
    if not enable_half_r_micro_lock:
        # Breathing mode waits for at least a non-noise leg (>= base_trail) before snapping to BE.
        eff_be_trigger = min(
            cap,
            max(prof.breakeven_trigger_pct * floor_mult, base_trail, Decimal("0.010")),
        )
    active_tiers = tuple(r_lock_tiers) if r_lock_tiers is not None else DEFAULT_R_LOCK_TIERS
    if fav_gain / entry >= eff_be_trigger:
        tier = 1
        fee_buf = (cost_bps * Decimal("2") + Decimal("2")) / _BPS_DIV
        raw_be = max(_rk.TICK_SUB_DOLLAR, entry * (_ONE + fee_buf if is_l else _ONE - fee_buf))
        if behind(raw_be, fav_) and behind(be_s := q_stop(raw_be), fav_):
            cand = better(cand, be_s)
        init_s = Decimal(str(initial_stop)) if initial_stop else hard
        leg_risk = max(_rk.tick_size_for(entry), abs(entry - init_s))
        r_mult = fav_gain / leg_risk
        if (
            enable_half_r_micro_lock
            and breakeven_trigger_override is not None
            and r_mult >= Decimal("0.5")
        ):
            lk05 = (
                entry + Decimal("0.20") * leg_risk if is_l else entry - Decimal("0.20") * leg_risk
            )
            if behind(lk05_s := q_stop(max(_rk.TICK_SUB_DOLLAR, lk05)), fav_):
                cand = better(cand, lk05_s)
        n_tiers = len(active_tiers)
        for idx, (r_thr, lock_k, mult, flr) in enumerate(active_tiers):
            if r_mult >= r_thr:
                tier = (n_tiers - idx) + 1
                eff_trail = min(base_trail, max(flr, base_trail * mult))
                lk = entry + lock_k * leg_risk if is_l else entry - lock_k * leg_risk
                if behind(lk_s := q_stop(max(_rk.TICK_SUB_DOLLAR, lk)), fav_):
                    cand = better(cand, lk_s)
                break
        tr_raw = max(_rk.TICK_SUB_DOLLAR, fav_ * (_ONE - eff_trail if is_l else _ONE + eff_trail))
        if behind(tr_s := q_stop(tr_raw), fav_):
            cand = better(cand, tr_s)
        if nn_trail is not None and enable_half_r_micro_lock:
            nn_raw = max(_rk.TICK_SUB_DOLLAR, fav_ * (_ONE - nn_trail if is_l else _ONE + nn_trail))
            if behind(nn_s := q_stop(nn_raw), fav_):
                cand = better(cand, nn_s)
            eff_trail = min(eff_trail, nn_trail)
    return better(cur if not behind(cur, hard) else hard, cand), tier, eff_trail


def compute_dynamic_trailing_stop(**kw: Any) -> Decimal:
    """Monotonic Rule-612 trailing stop returning the new stop price."""
    return compute_progressive_trailing_stop(**kw)[0]


_PCT_Q6 = Decimal("0.000001")
_ARCHETYPE_TRAIL_MULTS: dict[str, Decimal] = {
    "PARABOLIC_TOP": Decimal("0.20"),
    "PARABOLIC_PEAK_REVERSAL": Decimal("0.20"),
    "PEAK_REVERSAL": Decimal("0.20"),
    "LOSSLESS_TIGHT_SCALP": Decimal("0.20"),
    "CRASH_ALIGNMENT": Decimal("0.22"),
    "CRASH_INVERSE_HEDGE": Decimal("0.22"),
    "CRASH_HEDGE_INVERSE": Decimal("0.22"),
    "EXTREME_REVERSAL": Decimal("0.22"),
    "EXHAUSTION_HAMMER": Decimal("0.25"),
    "VCP_COIL": Decimal("0.25"),
    "PREMARKET_EARLY_IGNITION": Decimal("0.28"),
    "TECHNICAL_BREAKOUT_LEADER": Decimal("0.28"),
    "EARLY_EP_MOMENTUM_BURST": Decimal("0.30"),
    "EP_MOMENTUM_BURST": Decimal("0.30"),
    "SUDDEN_VOLUME_SURGE": Decimal("0.30"),
    "EXTREME_MOVER_WATCH": Decimal("0.30"),
    "HIDDEN_VOL_ACCUM": Decimal("0.32"),
    "DARKPOOL_ACCUMULATION": Decimal("0.32"),
    "VCP_BREAKOUT": Decimal("0.35"),
    "VCP_STAGE2_BREAKOUT": Decimal("0.35"),
    "PEAD_DRIFT": Decimal("0.35"),
    "LONG_TERM_CONVICTION_LEADER": Decimal("0.35"),
    "CONVICTION_LEVERAGED_ENTRY": Decimal("0.25"),
    "FDA_EP": Decimal("0.25"),
    "CATALYST_BINARY_EVENT": Decimal("0.22"),
    "IPO_DEBUT_MOMENTUM": Decimal("0.28"),
}
_SESSION_NOISE_BPS: dict[SessionOrClosed, Decimal] = {
    "RTH": Decimal("0"),
    "PRE_MARKET": Decimal("5"),
    "AFTER_HOURS": Decimal("5"),
    "OVERNIGHT": Decimal("10"),
    "CLOSED": Decimal("10"),
}
_SESSION_EXECUTION_MECHANISM: dict[SessionOrClosed, tuple[str, str]] = {
    "RTH": ("NATIVE_BROKER_STOP_MARKET_RATCHET", "STOP_MARKET_REPLACE_RATCHET"),
    "PRE_MARKET": ("SYNTHETIC_TICK_SUPERVISED_COLLARED_LIMIT", "LIMIT_EXTENDED_HOURS_COLLARED"),
    "AFTER_HOURS": ("SYNTHETIC_TICK_SUPERVISED_COLLARED_LIMIT", "LIMIT_EXTENDED_HOURS_COLLARED"),
    "OVERNIGHT": ("SYNTHETIC_BOATS_COLLARED_LIMIT", "LIMIT_OVERNIGHT_COLLARED"),
    "CLOSED": ("SESSION_CLOSED_HOLD_GTC_STOP", "HOLD_RESTING_GTC_STOP"),
}


def _dec_nonneg(
    value: Decimal | int | float | str, name: str, *, strict_pos: bool = False
) -> Decimal:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be numeric, got bool {value!r}")
    dec = value if isinstance(value, Decimal) else Decimal(str(value))
    if not dec.is_finite() or (dec <= _ZERO if strict_pos else dec < _ZERO):
        op = "> 0" if strict_pos else ">= 0"
        raise ValueError(f"{name} must be finite and {op}, got {value!r}")
    return dec


def compute_non_noise_min_trail_spec(
    *,
    symbol: str,
    entry_price: Decimal | int | float | str,
    side: Side,
    session: SessionOrClosed | str,
    natr_pct: Decimal | int | float | str,
    spread_bps: Decimal | int | float | str = Decimal("5"),
    archetype: str = "EARLY_EP_MOMENTUM_BURST",
    venue_profile: str = "ALPACA_PAPER_1000",
    cost_bps_per_side: Decimal | int | float | str = Decimal("4.0"),
    profile_override: SessionProtectionProfile | None = None,
    calibrated_min_trailing_pct: Decimal | int | float | str | None = None,
    catalyst_trailing_mult: Decimal | int | float | str | None = None,
) -> dict[str, Any]:
    """Compute exact Decimal per-symbol, per-situation 24/5 non-noise lossless trailing spec."""
    sym = str(symbol).strip().upper()
    if not sym:
        raise ValueError("symbol must be non-empty")
    if side not in ("LONG", "SHORT"):
        raise ValueError(f"Unsupported side: {side!r}")
    entry_d = _dec_nonneg(entry_price, "entry_price", strict_pos=True)
    natr_d = _dec_nonneg(natr_pct, "natr_pct")
    spread_d = _dec_nonneg(spread_bps, "spread_bps")
    cost_d = _dec_nonneg(cost_bps_per_side, "cost_bps_per_side")
    cal_d = (
        _dec_nonneg(calibrated_min_trailing_pct, "calibrated_min_trailing_pct", strict_pos=True)
        if calibrated_min_trailing_pct is not None
        else None
    )
    cat_mult_d = (
        _dec_nonneg(catalyst_trailing_mult, "catalyst_trailing_mult", strict_pos=True)
        if catalyst_trailing_mult is not None
        else None
    )
    if cat_mult_d is not None and (cat_mult_d < Decimal("0.50") or cat_mult_d > Decimal("1.50")):
        raise ValueError(f"catalyst_trailing_mult must be within [0.50, 1.50], got {cat_mult_d!r}")

    sched_key, sp_map = select_pooled_trailing_schedule(natr_d)
    prof = (
        profile_override
        if profile_override is not None
        else get_session_protection_profile(session, sp_map)
    )
    venue_prof = _resolve_venue(venue_profile)
    venue_handle = build_venue_order_handle_spec(
        venue_prof.venue_id, session=prof.session, trailing_schedule=sched_key
    )
    cap, initial_stop = _hard_stop(entry_d, side, prof)
    raw_risk_pct = abs(entry_d - initial_stop) / entry_d
    initial_risk_pct = raw_risk_pct.quantize(_PCT_Q6, rounding=ROUND_CEILING)

    rule612_tick = _rk.tick_size_for(entry_d)
    raw_tick_pct = rule612_tick / entry_d
    rule612_tick_pct = raw_tick_pct.quantize(_PCT_Q6, rounding=ROUND_CEILING)
    two_tick_pct = Decimal("2") * raw_tick_pct

    session_noise_bps = _SESSION_NOISE_BPS[prof.session]
    fee_and_spread_noise_floor = (
        (cost_d * Decimal("2") + Decimal("2") + spread_d * Decimal("1.5") + session_noise_bps)
        / _BPS_DIV
    ).quantize(_PCT_Q6, rounding=ROUND_CEILING)
    arch_key = str(archetype).strip().upper() or "EARLY_EP_MOMENTUM_BURST"
    situation_mult = _ARCHETYPE_TRAIL_MULTS.get(arch_key, Decimal("0.30"))
    eff_situation_mult = (
        (situation_mult / cat_mult_d).quantize(_PCT_Q6, rounding=ROUND_HALF_UP)
        if cat_mult_d is not None
        else situation_mult
    )
    raw_trail = max(fee_and_spread_noise_floor, eff_situation_mult * natr_d, two_tick_pct)
    if cal_d is not None:
        spread_floor = (spread_d * Decimal("1.5")) / _BPS_DIV
        eff_cal_d = (
            (cal_d / cat_mult_d).quantize(_PCT_Q6, rounding=ROUND_HALF_UP)
            if cat_mult_d is not None
            else cal_d
        )
        cal_clamped = min(cap, max(eff_cal_d, two_tick_pct, spread_floor))
        non_noise_min_trail_pct = min(cap, cal_clamped.quantize(_PCT_Q6, rounding=ROUND_CEILING))
    else:
        non_noise_min_trail_pct = min(cap, raw_trail.quantize(_PCT_Q6, rounding=ROUND_CEILING))
    fast_sell_non_noise_reversal_pct = non_noise_min_trail_pct
    ultra_liquid_tier = (
        entry_d >= Decimal("10") and spread_d <= Decimal("6") and natr_d <= Decimal("0.015")
    )
    be_fee_buf = (cost_d * Decimal("2") + Decimal("2")) / _BPS_DIV
    adaptive_be_raw = max(
        be_fee_buf + two_tick_pct, non_noise_min_trail_pct, Decimal("2.5") * natr_d
    )
    adaptive_breakeven_trigger_pct = min(
        prof.breakeven_trigger_pct,
        adaptive_be_raw.quantize(_PCT_Q6, rounding=ROUND_CEILING),
    )

    peak_climax_r_mult = Decimal("2.5")
    peak_climax_reverse_trigger_pct = (peak_climax_r_mult * raw_risk_pct).quantize(
        _PCT_Q6, rounding=ROUND_CEILING
    )
    reverse_side: Side = "SHORT" if side == "LONG" else "LONG"
    if side == "LONG":
        reverse_leg_routing = (
            "INVERSE_HEDGE_SOXS_SQQQ"
            if prof.session == "OVERNIGHT" and venue_prof.broker == "ALPACA"
            else "DIRECT_SHORT_ETB_OR_INVERSE_HEDGE_SOXS_SQQQ"
        )
    else:
        reverse_leg_routing = "DIRECT_LONG_REVERSAL"

    execution_mechanism, broker_exit_order = _SESSION_EXECUTION_MECHANISM[prof.session]
    overnight_routing_venue = "IBKR_PAPER_4002" if side == "SHORT" else "ALPACA_PAPER_1000"
    rapid_reentry_policy: dict[str, Any] = {
        "reentry_cooldown_secs": 60,
        "rpm_budget_available": int(venue_handle["entry_modify_rpm_budget"]),
        "max_rpm": int(venue_handle["max_rpm"]),
        "exit_reserve_rpm": int(venue_handle["exit_reserve_rpm"]),
        "trailing_modify_cadence_secs": float(venue_handle["trailing_modify_cadence_secs"]),
        "reentry_max_attempts_per_session": REENTRY_MAX_ATTEMPTS_PER_SESSION,
        "exit_reserve_protected": True,
    }
    return {
        "schema_version": "tier0.non-noise-min-trail.v1",
        "symbol": sym,
        "side": side,
        "entry_price": entry_d,
        "session": prof.session,
        "archetype": arch_key,
        "venue_profile": venue_prof.venue_id,
        "trailing_schedule": sched_key,
        "natr_pct": natr_d,
        "spread_bps": spread_d,
        "initial_max_loss_pct": cap,
        "initial_stop_price": initial_stop,
        "initial_risk_pct": initial_risk_pct,
        "fee_and_spread_noise_floor": fee_and_spread_noise_floor,
        "rule612_tick_pct": rule612_tick_pct,
        "two_tick_pct": two_tick_pct.quantize(_PCT_Q6, rounding=ROUND_CEILING),
        "situation_mult": situation_mult,
        "catalyst_trailing_mult": cat_mult_d,
        "non_noise_min_trail_pct": non_noise_min_trail_pct,
        "calibrated_min_trailing_pct_applied": cal_d is not None,
        "fast_sell_non_noise_reversal_pct": fast_sell_non_noise_reversal_pct,
        "ultra_liquid_tier": ultra_liquid_tier,
        "adaptive_breakeven_trigger_pct": adaptive_breakeven_trigger_pct,
        "gain_protect_step_pct": non_noise_min_trail_pct,
        "peak_climax_r_multiple": peak_climax_r_mult,
        "peak_climax_reverse_trigger_pct": peak_climax_reverse_trigger_pct,
        "peak_climax_pullback_trigger_pct": non_noise_min_trail_pct,
        "auto_reverse_policy": "FLATTEN_FIRST_PEAK_CLIMAX_REVERSE",
        "reverse_side": reverse_side,
        "reverse_leg_routing": reverse_leg_routing,
        "execution_mechanism": execution_mechanism,
        "order_type": prof.order_mode,
        "broker_exit_order": broker_exit_order,
        "collar_bps": prof.limit_collar_bps,
        "limit_collar_pct": prof.limit_collar_pct,
        "extended_hours": bool(prof.outside_rth),
        "overnight_routing_venue": overnight_routing_venue,
        "rapid_reentry_policy": rapid_reentry_policy,
        "paper_only": venue_prof.environment == "PAPER",
        "live_execution_enabled": venue_prof.live_execution_enabled,
        "executable_now": bool(venue_handle["executable_now"]),
    }


def _to_increment(px: Decimal, inc: Decimal, *, up: bool) -> Decimal:
    eff_inc = max(inc, Decimal("0.01")) if px >= Decimal("1") else inc
    ctx = Context(prec=99)
    steps = ctx.divide(px, eff_inc).to_integral_value(ROUND_CEILING if up else ROUND_FLOOR, ctx)
    return ctx.multiply(steps, eff_inc).quantize(inc, context=ctx)


@dataclass(frozen=True)
class SignalBacktestResult:
    bars_loaded: int
    bars_processed: int
    orders_total: int
    fills_total: int
    stops_attached: int
    total_return_pct: float
    trade_returns: tuple[float, ...]
    trailing_ratchets: int = 0
    session_transitions: int = 0
    halt_triggered: bool = False
    bars_5m_processed: int = 0
    auto_reverses: int = 0
    auto_reentries: int = 0
    max_lock_tier: int = 0
    outside_rth_limit_entries: int = 0
    outside_rth_market_entries: int = 0
    rth_market_entries: int = 0
    rth_limit_oto_entries: int = 0
    oto_emulated_stops: int = 0
    reentry_loser_blocks: int = 0
    fast_sell_exits: int = 0
    unprotected_shares_count: int = 0
    observational_only: bool = False
    stuck_exit_count: int = 0


class SignalExecutionConfig(StrategyConfig):
    def __new__(cls, *_: Any, strategy_id: nm.StrategyId | None = None, **kw: Any) -> Self:
        d: dict[str, Any] = {"strategy_id": strategy_id or nm.StrategyId("TIER0-SIGNAL-EXEC")}
        if (t := kw.get("order_id_tag")) is not None:
            d["order_id_tag"] = t
        return super().__new__(cls, **d)

    def __init__(
        self,
        bar_type: nm.BarType,
        signals_by_ts: dict[int, int] | None = None,
        start_equity: Decimal = Decimal("100000"),
        price_precision: int = 2,
        cost_bps_per_side: Decimal = Decimal("4.0"),
        enable_24x5_trailing: bool = True,
        strategy_id: nm.StrategyId | None = None,
        session_protection_24x5: dict[MarketSession24x5, SessionProtectionProfile] | None = None,
        market_bar_types: tuple[nm.BarType, ...] = (),
        rate_budget_max_rpm: int | None = None,
        venue_profile: str = "IBKR_PAPER_4002",
        enable_native_5m_bars: bool = True,
        order_id_tag: str | None = None,
        signal_name: str | None = None,
        semi_auto_confirmed: bool = True,
        shortable: bool = True,
        auto_reverse: bool = True,
        auto_reentry: bool = True,
        reentry_cooldown_secs: int = 60,
        max_reentries: int | None = None,
        fixed_qty: int | None = None,
        enable_adaptive_lossless_be: bool = True,
        spread_bps: Decimal = Decimal("5.0"),
        rth_entry_mode: Literal["MARKET", "COLLARED_LIMIT_OTO"] = "MARKET",
        emulate_oto_stop: bool = False,
        r_lock_tiers: tuple[tuple[Decimal, Decimal, Decimal, Decimal], ...] | None = None,
        r_lock_preset: str | None = None,
        enable_half_r_micro_lock: bool = True,
        min_trail_floor_mult: Decimal = _ONE,
        min_reentry_lock_tier: int = 0,
        archetype: str = "EARLY_EP_MOMENTUM_BURST",
        min_trailing_pct_override: Decimal | None = None,
        calibrated_min_trailing_pct: Decimal | None = None,
        enable_non_noise_fast_sell: bool = False,
        eod_flatten_shorts: bool = False,
        eod_flatten_minute_et: int = 955,
    ) -> None:
        del strategy_id, order_id_tag
        super().__init__()
        if rth_entry_mode not in ("MARKET", "COLLARED_LIMIT_OTO"):
            raise ValueError(f"Unsupported rth_entry_mode: {rth_entry_mode!r}")
        if r_lock_preset is not None and r_lock_preset not in R_LOCK_TIER_PRESETS:
            raise ValueError(f"Unknown r_lock_preset: {r_lock_preset!r}")
        self.bar_type, self.signals_by_ts, self.signal_name = bar_type, signals_by_ts, signal_name
        self.start_equity = start_equity
        self.price_precision = _chk_n(price_precision, "price_precision", 0)
        self.cost_bps_per_side = cost_bps_per_side
        self.enable_24x5_trailing = bool(enable_24x5_trailing)
        self.session_protection_24x5 = session_protection_24x5
        self.market_bar_types = market_bar_types
        self.rate_budget_max_rpm, self.venue_profile = rate_budget_max_rpm, venue_profile
        self.enable_native_5m_bars = bool(enable_native_5m_bars)
        self.semi_auto_confirmed, self.shortable = bool(semi_auto_confirmed), bool(shortable)
        self.auto_reverse, self.auto_reentry = bool(auto_reverse), bool(auto_reentry)
        self.reentry_cooldown_secs = _chk_n(reentry_cooldown_secs, "reentry_cooldown_secs", 0)
        self.max_reentries = (
            None if max_reentries is None else _chk_n(max_reentries, "max_reentries", 0)
        )
        self.fixed_qty = None if fixed_qty is None else _chk_n(fixed_qty, "fixed_qty", 1)
        self.enable_adaptive_lossless_be = bool(enable_adaptive_lossless_be)
        self.spread_bps = _dec_nonneg(spread_bps, "spread_bps")
        self.rth_entry_mode = rth_entry_mode
        self.emulate_oto_stop = bool(emulate_oto_stop)
        self.r_lock_preset = r_lock_preset
        if r_lock_tiers is not None:
            self.r_lock_tiers: tuple[tuple[Decimal, Decimal, Decimal, Decimal], ...] | None = (
                r_lock_tiers
            )
        elif r_lock_preset is not None:
            self.r_lock_tiers = R_LOCK_TIER_PRESETS[r_lock_preset]
        else:
            self.r_lock_tiers = None
        self.enable_half_r_micro_lock = (
            bool(enable_half_r_micro_lock) if r_lock_preset != "breathing_compound" else False
        )
        self.min_trail_floor_mult = max(
            _ONE, _dec_nonneg(min_trail_floor_mult, "min_trail_floor_mult", strict_pos=True)
        )
        self.min_reentry_lock_tier = _chk_n(min_reentry_lock_tier, "min_reentry_lock_tier", 0)
        self.archetype = str(archetype).strip().upper() or "EARLY_EP_MOMENTUM_BURST"
        raw_mt_ovr = (
            calibrated_min_trailing_pct
            if calibrated_min_trailing_pct is not None
            else min_trailing_pct_override
        )
        if raw_mt_ovr is not None:
            mt_ovr = _dec_nonneg(raw_mt_ovr, "min_trailing_pct_override", strict_pos=True)
            if mt_ovr > _rk.MAX_STOP_LOSS_PCT:
                raise ValueError(
                    f"min_trailing_pct_override={mt_ovr} exceeds "
                    f"MAX_STOP_LOSS_PCT={_rk.MAX_STOP_LOSS_PCT}"
                )
            self.min_trailing_pct_override: Decimal | None = mt_ovr
        else:
            self.min_trailing_pct_override = None
        self.calibrated_min_trailing_pct = self.min_trailing_pct_override
        self.enable_non_noise_fast_sell = bool(enable_non_noise_fast_sell)
        self.eod_flatten_shorts = bool(eod_flatten_shorts)
        self.eod_flatten_minute_et = max(900, min(959, int(eod_flatten_minute_et)))


class SignalExecutionStrategy(Strategy):
    """Native NautilusTrader v2 Strategy with 24/5 protection & 4-tier progressive trailing."""

    def __init__(self, config: SignalExecutionConfig) -> None:
        super().__init__(config)
        c = self.cfg = config
        self.bar_type, self.signals_by_ts = c.bar_type, c.signals_by_ts
        self.price_precision = c.price_precision
        self.price_increment = Decimal(1).scaleb(-self.price_precision)
        self.session_protection = dict(c.session_protection_24x5 or SESSION_PROTECTION_24X5)
        vsp = self.venue_spec = validate_venue_order_capability(c.venue_profile)
        rpm = (
            vsp.max_rpm
            if c.rate_budget_max_rpm is None
            else _chk_n(c.rate_budget_max_rpm, "rpm", hi=vsp.max_rpm)
        )
        self.rate_budget = _rk.ProtectiveExitRateBudget(rpm, vsp.min_exit_reserve_fraction)
        self.breaker = _rk.DailyDrawdownBreaker(start_equity=c.start_equity)
        self._usd, self._mkt_regime, self._rth5 = nm.Currency.from_str("USD"), 0, {}
        self._atr = _ni.AverageTrueRange(14, _ni.MovingAverageType.Wilder, use_previous=True)
        self._vwap = _ni.VolumeWeightedAveragePrice()
        self.bars_processed = self.bars_5m_processed = self.signals_received = 0
        self.stops_attached = self.trailing_ratchets = self.session_transitions = 0
        self.auto_reverses = self.auto_reentries = self.max_lock_tier = 0
        self.outside_rth_limit_entries = self.rth_market_entries = 0
        self.rth_limit_oto_entries = self.oto_emulated_stops = 0
        self.reentry_loser_blocks = self.fast_sell_exits = 0
        self.eod_short_flattens = 0
        self._cur_trade_lock_tier = 0
        self._last_closed_profit_lock_eligible = True
        self._reentry_count, self._reversing, self._last_closed_ts_ns = 0, False, -1
        self._halt_triggered = self._closing = self._replacing_stop = self._deferred_guard = False
        self._need_sync = self._sync_trail = False
        self._stuck_exit_ids: set[nm.ClientOrderId] = set()
        self._pend_ent: tuple[Side, Decimal] | None = None
        self._rep_plan: tuple[bool, Decimal | None] | None = None
        self._stop_session: SessionOrClosed | None = None
        self._pending_side: Side | None = None
        self._last_closed_side: Side | None = None
        self._last_close_px: Decimal | None = None
        self._fav_ext: Decimal | None = None
        self._entry_basis: Decimal | None = None
        self._basis_changed_ns: int | None = None
        self._init_stop_px: Decimal | None = None
        self._session_date: date | None = None
        self._last_ts_ns, self._day_start_rpnl, self._trade_returns = 0, _ZERO, []

    def _fmt(self, px: Decimal) -> nm.Price:
        return nm.Price.from_str(f"{px:.{self.price_precision}f}")

    def _sess_prof(self, ts_ns: int) -> tuple[SessionOrClosed, SessionProtectionProfile]:
        s = classify_us_equity_session_et(ts_ns) if self.cfg.enable_24x5_trailing else "RTH"
        return s, get_session_protection_profile(s, self.session_protection)

    def _open_pos(self, iid: nm.InstrumentId) -> Any:
        return next(iter(self.cache.positions_open(instrument_id=iid)), None)

    def _active_orders(self, iid: nm.InstrumentId, *, exits: bool | None = None) -> list[Any]:
        xs = [o for o in self.cache.orders(None, iid, self.strategy_id) if not o.is_closed]
        return xs if exits is None else [o for o in xs if (EXIT_TAG in (o.tags or ())) is exits]

    def _active_stops(self, iid: nm.InstrumentId, *, skip: Any = None, nv: Any = _NV) -> list[Any]:
        return [
            o
            for o in self._active_orders(iid, exits=True)
            if o.status not in nv
            and o.client_order_id != skip
            and o.client_order_id not in self._stuck_exit_ids
        ]

    @property
    def stuck_exit_count(self) -> int:
        return len(self._stuck_exit_ids)

    def _check_exit_patience(self, iid: nm.InstrumentId, ts: int, pos: Any) -> None:
        for o in self._active_orders(iid, exits=True):
            if o.status != _S.INITIALIZED:
                continue
            since = int(o.ts_init)
            if o.parent_order_id is not None:
                # An OTO child is legitimately parked until the parent opens exposure.
                if pos is None:
                    parent = self.cache.order(o.parent_order_id)
                    if parent is not None and not parent.is_closed and not self._closing:
                        continue
                else:
                    since = max(since, int(pos.ts_opened))
            if ts - since > _EXIT_PATIENCE_NS:
                self._stuck_exit_ids.add(o.client_order_id)
                self._halt_triggered = True

    def _dec(self, m: Any) -> Decimal:
        return Decimal(str(m.as_double())) if m is not None else _ZERO

    def _equity(self) -> Decimal:
        a = self.cache.account_for_venue(self.bar_type.instrument_id.venue)
        b = a.balance_total(self._usd) if a is not None else None
        return self._dec(b) if b is not None else self.cfg.start_equity

    def _cancel_all_quiet(self, iid: nm.InstrumentId, keep: Any = ()) -> None:
        self._replacing_stop, sk = True, {o.client_order_id for o in keep}
        try:
            if not keep and not self._stuck_exit_ids:
                self.cancel_all_orders(iid)
                return
            for o in self._active_orders(iid):
                if o.status != _S.PENDING_CANCEL and o.client_order_id not in sk:
                    self.cancel_order(o.client_order_id)
        finally:
            self._replacing_stop = False

    def _flatten(self, iid: nm.InstrumentId, sess: SessionOrClosed, ack: Any = None) -> None:
        ex = self._active_orders(iid, exits=True)
        es = [*ex, ack] if ack and EXIT_TAG in (ack.tags or ()) else ex
        mx = [
            o
            for o in es
            if o.order_type == _OT.MARKET and o.client_order_id not in self._stuck_exit_ids
        ]
        if ack is None:
            self._rep_plan, self._pend_ent = None, None
            self._need_sync = self._sync_trail = False
            if not mx:
                self._closing, self._pending_side, self._reversing = True, None, False
            self._cancel_all_quiet(iid, keep=mx)
        # A lost stop must not veto the rescue close. A lost MARKET close, on the
        # other hand, owns the one close slot until terminal: no reduce-only safety net.
        act = any(
            o.client_order_id not in self._stuck_exit_ids
            or o.status != _S.INITIALIZED
            or o.order_type == _OT.MARKET
            for o in self._active_orders(iid)
        )
        self._deferred_guard = act or any(o is ack for o in mx)
        self._closing = act or not self.portfolio.is_net_flat(iid)
        if not (self._deferred_guard or self.portfolio.is_net_flat(iid)):
            out = get_session_protection_profile(sess, self.session_protection).outside_rth
            self.rate_budget.try_consume(float(self._last_ts_ns) / 1e9, is_exit=True)
            tags = [f"SESSION={sess}", *([IBKR_OUTSIDE_RTH_TAG] if out else []), EXIT_TAG]
            self.close_all_positions(iid, tags=tags, reduce_only=False)

    def _sync_session(self, ts_ns: int, iid: nm.InstrumentId, *, delta: Decimal = _ZERO) -> None:
        dt = _et_dt(ts_ns)
        sday = dt.date() + timedelta(days=1) if dt.hour >= 20 else dt.date()
        if self._session_date == sday:
            return
        self._vwap.reset()
        self._rth5.clear()
        if self._session_date is not None:
            rp, eq = self._dec(self.portfolio.realized_pnl(iid)) - delta, self._equity() - delta
            self._day_start_rpnl = rp
            self.breaker = _rk.DailyDrawdownBreaker(max(Decimal("0.01"), eq))
            self._halt_triggered = eq <= _ZERO or bool(self._stuck_exit_ids)
            self._last_closed_side, self._reentry_count = None, 0
            self._last_closed_profit_lock_eligible = True
        self._session_date = sday

    def _submit_entry(
        self, iid: nm.InstrumentId, side: Side, ref: Decimal, ts_ns: int, *, re: bool = False
    ) -> bool:
        if re and (self._halt_triggered or not self.breaker.allow_entry()):
            return False
        if re and self._last_closed_side == side:
            if self.cfg.min_reentry_lock_tier > 0 and not self._last_closed_profit_lock_eligible:
                self.reentry_loser_blocks += 1
                return False
            cd_ns = self.cfg.reentry_cooldown_secs * 1_000_000_000
            no_cd = self._last_closed_ts_ns >= 0 and ts_ns - self._last_closed_ts_ns < cd_ns
            mx = self.cfg.max_reentries
            at_max = mx is not None and self._reentry_count >= mx
            if not self.cfg.auto_reentry or no_cd or at_max:
                return False
        if not self.cfg.semi_auto_confirmed:
            return False
        sess, prof = self._sess_prof(ts_ns)
        short_ban = not self.cfg.shortable or (
            self.venue_spec.broker == "ALPACA" and sess == "OVERNIGHT"
        )
        if self.cfg.eod_flatten_shorts and side == "SHORT":
            dt_now = _et_dt(ts_ns)
            if (
                sess in ("AFTER_HOURS", "OVERNIGHT")
                or dt_now.hour * 60 + dt_now.minute >= self.cfg.eod_flatten_minute_et - 10
            ):
                short_ban = True
        if sess == "CLOSED" or (side == "SHORT" and short_ban):
            return False
        if self.cfg.fixed_qty is None:
            _, spx = _hard_stop(ref, side, prof)
            qty = _rk.size_position_by_risk(
                equity=max(Decimal("0.01"), self._equity()),
                entry_price=ref,
                stop_price=spx,
                max_notional_pct=Decimal("0.20") * prof.max_notional_scale,
            )
        else:
            qty = self.cfg.fixed_qty
        if qty <= 0 or not self.rate_budget.try_consume(float(ts_ns) / 1e9, is_exit=False):
            return False
        self._pending_side = None
        os = nm.OrderSide.BUY if side == "LONG" else nm.OrderSide.SELL
        tif = nm.TimeInForce.GTC if prof.outside_rth else nm.TimeInForce.DAY
        tags = [f"SESSION={sess}", *([IBKR_OUTSIDE_RTH_TAG] if prof.outside_rth else [])]
        if prof.outside_rth:
            lim_raw = compute_collared_entry_limit_price(ref, side, prof.limit_collar_pct)
            lim_px = _to_increment(lim_raw, self.price_increment, up=(side == "SHORT"))
            ord_ = self.order_factory.limit(
                iid,
                os,
                nm.Quantity.from_int(qty),
                self._fmt(lim_px),
                time_in_force=tif,
                tags=tags,
            )
            self.outside_rth_limit_entries += 1
            self.submit_order(ord_)
        elif self.cfg.rth_entry_mode == "COLLARED_LIMIT_OTO":
            collar = max(prof.limit_collar_pct, Decimal("0.0035"))
            lim_raw = compute_collared_entry_limit_price(ref, side, collar)
            lim_px = _to_increment(lim_raw, self.price_increment, up=(side == "SHORT"))
            _, hard_sl = _hard_stop(lim_px, side, prof)
            sl_px = _to_increment(hard_sl, self.price_increment, up=(side == "LONG"))
            olid = self.order_factory.generate_order_list_id()
            e_cid = self.order_factory.generate_client_order_id()
            s_cid = self.order_factory.generate_client_order_id()
            tid = self.trader_id or nm.TraderId("BACKTESTER-001")
            entry_ord = nm.LimitOrder(
                trader_id=tid,
                strategy_id=self.strategy_id,
                instrument_id=iid,
                client_order_id=e_cid,
                order_side=os,
                quantity=nm.Quantity.from_int(qty),
                price=self._fmt(lim_px),
                time_in_force=tif,
                post_only=False,
                reduce_only=False,
                quote_quantity=False,
                init_id=UUID4(),
                ts_init=ts_ns,
                order_list_id=olid,
                contingency_type=nm.ContingencyType.OTO,
                linked_order_ids=[s_cid],
                tags=[*tags, "ENTRY_OTO"],
            )
            exit_side = nm.OrderSide.SELL if side == "LONG" else nm.OrderSide.BUY
            emu_trig = (
                nm.TriggerType.DEFAULT if self.cfg.emulate_oto_stop else nm.TriggerType.NO_TRIGGER
            )
            stop_ord = nm.StopMarketOrder(
                trader_id=tid,
                strategy_id=self.strategy_id,
                instrument_id=iid,
                client_order_id=s_cid,
                order_side=exit_side,
                quantity=nm.Quantity.from_int(qty),
                trigger_price=self._fmt(sl_px),
                trigger_type=nm.TriggerType.LAST_PRICE,
                time_in_force=nm.TimeInForce.GTC,
                reduce_only=False,
                quote_quantity=False,
                init_id=UUID4(),
                ts_init=ts_ns,
                order_list_id=olid,
                parent_order_id=e_cid,
                emulation_trigger=emu_trig,
                tags=[*tags, EXIT_TAG],
            )
            self.rth_limit_oto_entries += 1
            self.stops_attached += 1
            self._stop_session = sess
            self.submit_order_list([entry_ord, stop_ord])
        else:
            ord_ = self.order_factory.market(
                iid, os, nm.Quantity.from_int(qty), time_in_force=tif, tags=tags
            )
            self.rth_market_entries += 1
            self.submit_order(ord_)
        if re:
            if self._last_closed_side == side:
                self.auto_reentries += 1
                self._reentry_count += 1
            self._last_closed_side = None
        return True

    def _adaptive_trail_spec(
        self,
        iid: nm.InstrumentId,
        entry: Decimal,
        side: Side,
        sess: SessionOrClosed,
        natr: Decimal,
        prof: SessionProtectionProfile,
    ) -> dict[str, Any]:
        return compute_non_noise_min_trail_spec(
            symbol=str(iid.symbol),
            entry_price=entry,
            side=side,
            session=sess,
            natr_pct=natr,
            spread_bps=self.cfg.spread_bps,
            archetype=self.cfg.archetype,
            venue_profile=self.cfg.venue_profile,
            cost_bps_per_side=self.cfg.cost_bps_per_side,
            profile_override=prof,
            calibrated_min_trailing_pct=self.cfg.min_trailing_pct_override,
        )

    def _stop_plan(
        self, pos: Any, sess: SessionOrClosed, trailing: bool, prev: Decimal | None
    ) -> tuple[Decimal, SessionProtectionProfile, bool, nm.OrderType, Decimal | None] | None:
        iid, is_l, entry = pos.instrument_id, pos.is_long, Decimal(str(pos.avg_px_open))
        side: Side = "LONG" if is_l else "SHORT"
        prof = get_session_protection_profile(sess, self.session_protection)
        _, hard = _hard_stop(entry, side, prof)
        spx = (max(hard, prev) if is_l else min(hard, prev)) if prev is not None else hard
        ref_px = self._last_close_px or entry
        atr_dec = Decimal(str(self._atr.value)) if self._atr.initialized else _ZERO
        natr = max(_ZERO, atr_dec / ref_px)
        if trailing and self._fav_ext is not None:
            use_adapt = self.cfg.enable_adaptive_lossless_be and self.cfg.enable_half_r_micro_lock
            need_spec = (
                use_adapt
                or self.cfg.enable_non_noise_fast_sell
                or self.cfg.min_trailing_pct_override is not None
            )
            tspec = (
                self._adaptive_trail_spec(iid, entry, side, sess, natr, prof) if need_spec else None
            )
            eff_be_ovr: Decimal | None = (
                tspec["adaptive_breakeven_trigger_pct"]
                if (use_adapt and tspec is not None)
                else None
            )
            eff_nn_trail: Decimal | None = (
                tspec["non_noise_min_trail_pct"]
                if (
                    tspec is not None
                    and (
                        self.cfg.min_trailing_pct_override is not None
                        or self.cfg.enable_non_noise_fast_sell
                    )
                )
                else None
            )
            spx, tier, _ = compute_progressive_trailing_stop(
                entry_price=entry,
                side=side,
                favorable_extreme=self._fav_ext,
                current_stop=spx,
                profile=prof,
                cost_bps_per_side=self.cfg.cost_bps_per_side,
                natr_pct=natr,
                initial_stop=self._init_stop_px,
                breakeven_trigger_override=eff_be_ovr,
                r_lock_tiers=self.cfg.r_lock_tiers,
                enable_half_r_micro_lock=self.cfg.enable_half_r_micro_lock,
                min_trail_floor_mult=self.cfg.min_trail_floor_mult,
                non_noise_min_trail_pct=eff_nn_trail,
            )
            self._cur_trade_lock_tier = max(self._cur_trade_lock_tier, tier)
            self.max_lock_tier = max(self.max_lock_tier, tier)
        spx = _to_increment(spx, self.price_increment, up=is_l)
        if (ref := self._last_close_px) is not None and ((spx >= ref) if is_l else (spx <= ref)):
            if trailing and self.cfg.enable_non_noise_fast_sell and self._cur_trade_lock_tier >= 1:
                self.fast_sell_exits += 1
            self._flatten(iid, sess)
            return None
        is_lim = prof.order_mode == "STOP_LIMIT"
        lim = (
            _to_increment(
                compute_collared_limit_price(spx, side, prof.limit_collar_pct),
                self.price_increment,
                up=not is_l,
            )
            if is_lim
            else None
        )
        ot = _OT.STOP_LIMIT if is_lim else _OT.STOP_MARKET
        return spx, prof, is_lim, ot, lim

    def _attach_stop(
        self,
        pos: Any,
        sess: SessionOrClosed,
        ts_ns: int,
        *,
        trailing: bool,
        min_stop: Decimal | None = None,
    ) -> None:
        if (plan := self._stop_plan(pos, sess, trailing, min_stop)) is None:
            return
        spx, prof, is_lim, _, lim = plan
        iid, is_l = pos.instrument_id, pos.is_long
        if not self.rate_budget.try_consume(float(ts_ns) / 1e9, is_exit=True):
            self._halt_triggered = True
            self._flatten(iid, sess)
            return
        out_tag = [IBKR_OUTSIDE_RTH_TAG] if prof.outside_rth else []
        tags = [f"SESSION={sess}", *out_tag, EXIT_TAG]
        kw: dict[str, Any] = {
            "instrument_id": iid,
            "order_side": nm.OrderSide.SELL if is_l else nm.OrderSide.BUY,
            "quantity": pos.quantity,
            "trigger_price": self._fmt(spx),
            "trigger_type": nm.TriggerType.LAST_PRICE,
            "time_in_force": nm.TimeInForce.GTC,
            "tags": tags,
        }
        if is_lim and lim is not None:
            kw["price"] = self._fmt(lim)
        if trailing and min_stop is not None and ((spx > min_stop) if is_l else (spx < min_stop)):
            self.trailing_ratchets += 1
        self.stops_attached += 1
        self._stop_session = sess
        fn = self.order_factory.stop_limit if is_lim else self.order_factory.stop_market
        self.submit_order(fn(**kw))

    def _replace_stop(self, pos: Any, sess: SessionOrClosed, ts_ns: int, *, trailing: bool) -> None:
        iid = pos.instrument_id
        if self._closing or self._halt_triggered:
            return
        old = self._active_stops(iid, nv=())
        if any(_is_released_exit(o) for o in old):
            return
        ok = [o for o in old if (o.side == nm.OrderSide.SELL) == pos.is_long]
        triggers = [Decimal(str(p)) for o in ok if (p := o.trigger_price) is not None]
        if self._rep_plan is not None:
            tr, floor = self._rep_plan
            trailing = trailing or tr
            if floor is not None:
                triggers.append(floor)
        prev = (max if pos.is_long else min)(triggers, default=None)
        if not old:
            self._rep_plan = None
            self._attach_stop(pos, sess, ts_ns, trailing=trailing, min_stop=prev)
            if not self._closing:
                self._deferred_guard = not self._active_stops(iid, nv=())
            return
        if any(o.status == _S.INITIALIZED for o in old):
            self._need_sync = True
            self._sync_trail |= trailing
            return
        if (plan := self._stop_plan(pos, sess, trailing, prev)) is None:
            return
        spx, _, is_lim, ot, lim = plan
        if (
            self._rep_plan is None
            and len(old) == len(ok) == 1
            and self._stop_session in (None, sess)
        ):
            o = old[0]
            if o.order_type == ot and o.status in _WAIT:
                self._need_sync = True
                self._sync_trail = self._sync_trail or trailing
                return
            if o.order_type == ot and o.status not in _NV:
                tp = self._fmt(spx)
                lp = self._fmt(lim) if is_lim and lim is not None else None
                if (
                    o.quantity != pos.quantity
                    or tp != o.trigger_price
                    or (is_lim and lp != o.price)
                ):
                    if not self.rate_budget.try_consume(float(ts_ns) / 1e9, is_exit=True):
                        self._halt_triggered = True
                        self._flatten(iid, sess)
                        return
                    self.trailing_ratchets += 1
                    self.modify_order(
                        o.client_order_id, quantity=pos.quantity, price=lp, trigger_price=tp
                    )
                self._stop_session = sess
                return
        # A canceled sibling can disappear from the working set before the tightest
        # price is re-used. Carry that bound until *all* siblings are terminal.
        self._rep_plan = (trailing, prev)
        self._replacing_stop = True
        try:
            for o in old:
                if o.status != _S.PENDING_CANCEL:
                    self.cancel_order(o.client_order_id)
        finally:
            self._replacing_stop = False

    def _entry_stale(self, o: Any, side: Side, cl: Decimal, prof: SessionProtectionProfile) -> bool:
        tif = nm.TimeInForce.GTC if prof.outside_rth else nm.TimeInForce.DAY
        if o.time_in_force != tif:
            return True
        if prof.outside_rth or self.cfg.rth_entry_mode == "COLLARED_LIMIT_OTO":
            collar = (
                prof.limit_collar_pct
                if prof.outside_rth
                else max(prof.limit_collar_pct, Decimal("0.0035"))
            )
            lim_raw = compute_collared_entry_limit_price(cl, side, collar)
            exp_px = self._fmt(_to_increment(lim_raw, self.price_increment, up=(side == "SHORT")))
            return o.order_type != _OT.LIMIT or getattr(o, "price", None) != exp_px
        return o.order_type != _OT.MARKET

    def _apply_signal(
        self,
        iid: nm.InstrumentId,
        sig: int | None,
        cl: Decimal,
        ts: int,
        sess: SessionOrClosed,
        pos: Any,
    ) -> bool:
        if sig is None:
            return False
        des: Side | None = "LONG" if sig > 0 else ("SHORT" if sig < 0 else None)
        cur: Side | None = ("LONG" if pos.is_long else "SHORT") if pos else None
        if cur is not None and des != cur:
            self._flatten(iid, sess)
            if des is not None and self.cfg.auto_reverse and self.cfg.semi_auto_confirmed:
                self._pending_side, self._reversing = des, True
            return True
        if cur is not None or self._closing:
            return False
        prof = get_session_protection_profile(sess, self.session_protection)
        nex = [o for o in self._active_orders(iid, exits=False) if o.status != _S.INITIALIZED]
        if des and not nex:
            self._pend_ent = None
            return self._submit_entry(iid, des, cl, ts, re=True)
        self._pend_ent = (des, cl) if des and not self._halt_triggered else None
        cing = any(o.status == _S.PENDING_CANCEL for o in nex)
        for o in (x for x in nex if x.status not in _NV):
            osd: Side = "LONG" if o.side == nm.OrderSide.BUY else "SHORT"
            if self._halt_triggered or des != osd or self._entry_stale(o, osd, cl, prof):
                cing = True
                self.rate_budget.try_consume(float(ts) / 1e9, is_exit=False)
                self.cancel_order(o.client_order_id)
        self._pend_ent = self._pend_ent if cing else None
        return False

    def on_start(self) -> None:
        if (inst := self.cache.instrument(self.bar_type.instrument_id)) is not None:
            self.price_precision = int(inst.price_precision)
            self.price_increment = Decimal(str(inst.price_increment))
        self.register_indicator_for_bars(self.bar_type, self._atr)
        self.register_indicator_for_bars(self.bar_type, self._vwap)
        self.subscribe_bars(self.bar_type)
        if self.cfg.signal_name:
            self.subscribe_signal(self.cfg.signal_name)
        if self.cfg.market_bar_types:
            self.subscribe_signal("market_regime")
        if self.cfg.enable_native_5m_bars:
            spec = self.bar_type.spec
            agg = spec.aggregation
            step = int(spec.step)
            can_agg_5m = (agg == nm.BarAggregation.MINUTE and step == 1) or (
                agg == nm.BarAggregation.SECOND and step > 0 and 300 % step == 0
            )
            if can_agg_5m:
                b5 = (
                    f"{self.bar_type.instrument_id}-5-MINUTE-{spec.price_type.name}-INTERNAL"
                    f"@{step}-{agg.name}-{self.bar_type.aggregation_source.name}"
                )
                self.subscribe_bars(nm.BarType.from_str(b5))

    def on_signal(self, signal: Any) -> None:
        if getattr(signal, "name", "") == "market_regime":
            self._mkt_regime = int(signal.value)
            return
        self.signals_received += 1
        smap = self.signals_by_ts if self.signals_by_ts is not None else {}
        smap[int(signal.ts_event)] = int(signal.value)
        self.signals_by_ts = smap

    def on_bar(self, bar: nm.Bar) -> None:
        bt = bar.bar_type
        is_5m = (
            int(bt.spec.step) == 5
            and bt.spec.aggregation == nm.BarAggregation.MINUTE
            and bt != self.bar_type
        )
        if is_5m and bt.instrument_id == self.bar_type.instrument_id:
            self.bars_5m_processed += 1
            dt = _et_dt(int(bar.ts_event))
            vw = float(self._vwap.value) if self._vwap.initialized else float(bar.close)
            cs = (float(x) for x in (bar.open, bar.high, bar.low, bar.close))
            inf = _xnys_info(dt.date())
            rth_close = (inf[1] if inf[0] else 0) if inf is not None else 960
            step_rth_5m_bar(
                self._rth5, dt.date(), dt.hour * 60 + dt.minute, *cs, vw, rth_close_hm=rth_close
            )
            return
        if bt != self.bar_type:
            return
        self.bars_processed += 1
        iid, ts, cl = bt.instrument_id, int(bar.ts_event), Decimal(str(bar.close))
        self._last_ts_ns, self._last_close_px = ts, cl
        self._sync_session(ts, iid)
        sess, prof = self._sess_prof(ts)
        pos = self._open_pos(iid)
        self._check_exit_patience(iid, ts, pos)
        rpnl = self._dec(self.portfolio.realized_pnl(iid)) - self._day_start_rpnl
        raw_u = self.portfolio.unrealized_pnl(iid) or (
            pos.unrealized_pnl(bar.close) if pos else None
        )
        ok_b = self.breaker.update(realized_pnl=rpnl, unrealized_pnl=self._dec(raw_u))
        if not ok_b or self._halt_triggered:
            self._halt_triggered = True
            if pos or self._active_orders(iid):
                self._flatten(iid, sess)
            return
        dg, self._deferred_guard = self._deferred_guard, False
        if self._closing or (pos and dg and not self._active_stops(iid, nv=_NV[:1])):
            self._flatten(iid, sess)
            return
        if self.cfg.eod_flatten_shorts and pos is not None and not pos.is_long:
            dt_now = _et_dt(ts)
            if (
                sess in ("AFTER_HOURS", "OVERNIGHT")
                or dt_now.hour * 60 + dt_now.minute >= self.cfg.eod_flatten_minute_et
            ):
                self.eod_short_flattens += 1
                self._flatten(iid, sess)
                return
        sig = self.signals_by_ts.get(ts) if self.signals_by_ts is not None else None
        did = self._apply_signal(iid, sig, cl, ts, sess, pos)
        if did or pos is None:
            return
        stops = self._active_stops(iid)
        if stops:
            bar_lo, bar_hi = Decimal(str(bar.low)), Decimal(str(bar.high))
            for st_o in stops:
                if (
                    (getattr(st_o, "is_emulated", False) or st_o.status == _S.EMULATED)
                    and st_o.trigger_price is not None
                    and (
                        (bar_lo <= Decimal(str(st_o.trigger_price)))
                        if pos.is_long
                        else (bar_hi >= Decimal(str(st_o.trigger_price)))
                    )
                ):
                    self._flatten(iid, sess)
                    return
        if not self.cfg.enable_24x5_trailing:
            if self._rep_plan:
                self._replace_stop(pos, sess, ts, trailing=False)
            return
        is_l, entry = pos.is_long, Decimal(str(pos.avg_px_open))
        # The high/low of the bar containing a basis change is not ordered relative
        # to that fill. Only its closing print can be attributed to the new basis.
        ex_px = (
            cl
            if self._basis_changed_ns is not None
            and ts - bt.spec.get_interval_ns() < self._basis_changed_ns
            else Decimal(str(bar.high if is_l else bar.low))
        )
        fav = self._fav_ext = (max if is_l else min)(self._fav_ext or entry, ex_px)
        eff_be_trig = prof.breakeven_trigger_pct
        if (
            self.cfg.enable_adaptive_lossless_be
            and self.cfg.enable_half_r_micro_lock
            and sess != "CLOSED"
        ):
            atr_dec = Decimal(str(self._atr.value)) if self._atr.initialized else _ZERO
            natr_bar = max(_ZERO, atr_dec / cl)
            eff_be_trig = self._adaptive_trail_spec(
                iid, entry, "LONG" if is_l else "SHORT", sess, natr_bar, prof
            )["adaptive_breakeven_trigger_pct"]
        be_hit = ((fav - entry) if is_l else (entry - fav)) / entry >= eff_be_trig
        if sess == "CLOSED":
            return
        if self._rep_plan or self._stop_session not in (None, sess) or (be_hit and stops):
            if self._stop_session not in (None, sess):
                self.session_transitions += 1
            self._replace_stop(pos, sess, ts, trailing=be_hit)
        if (
            self.cfg.enable_non_noise_fast_sell
            and self._cur_trade_lock_tier >= 1
            and not self._closing
            and fav > _ZERO
        ):
            cap, _ = _hard_stop(entry, "LONG" if is_l else "SHORT", prof)
            atr_dec = Decimal(str(self._atr.value)) if self._atr.initialized else _ZERO
            natr_bar = max(_ZERO, atr_dec / cl)
            nn_thr = min(
                cap,
                self._adaptive_trail_spec(
                    iid, entry, "LONG" if is_l else "SHORT", sess, natr_bar, prof
                )["non_noise_min_trail_pct"],
            )
            pullback_pct = ((fav - cl) / fav) if is_l else ((cl - fav) / fav)
            if pullback_pct >= nn_thr:
                self.fast_sell_exits += 1
                self._flatten(iid, sess)

    def on_order_emulated(self, event: nm.OrderEmulated) -> None:
        self.oto_emulated_stops += 1
        self._reconcile_stop(event)

    def on_position_opened(self, event: nm.PositionOpened) -> None:
        self._pend_ent = None
        ts, o = int(event.ts_event), self.cache.order(event.opening_order_id)
        if self._halt_triggered or self._closing or EXIT_TAG in (getattr(o, "tags", None) or ()):
            self._flatten(event.instrument_id, self._sess_prof(ts)[0])
            return
        self._sync_session(ts, event.instrument_id)
        self._cur_trade_lock_tier = 0
        self._entry_basis = self._fav_ext = Decimal(str(event.avg_px_open))
        self._basis_changed_ns = None
        if pos := self._open_pos(event.instrument_id):
            sess = self._sess_prof(ts)[0]
            prof = get_session_protection_profile(sess, self.session_protection)
            sd: Side = "LONG" if pos.is_long else "SHORT"
            _, self._init_stop_px = _hard_stop(self._fav_ext, sd, prof)
            existing_stops = self._active_stops(event.instrument_id, nv=_NV[:1])
            if (
                len(existing_stops) == 1
                and existing_stops[0].trigger_price is not None
                and self._stop_session == sess
            ):
                cur_sl = Decimal(str(existing_stops[0].trigger_price))
                safe = (
                    (cur_sl >= self._init_stop_px)
                    if pos.is_long
                    else (cur_sl <= self._init_stop_px)
                )
                if safe and existing_stops[0].quantity == pos.quantity:
                    return
            self._replace_stop(pos, sess, ts, trailing=False)

    def on_position_changed(self, event: nm.PositionChanged) -> None:
        ts = int(event.ts_event)
        if self._halt_triggered or self._closing:
            self._flatten(event.instrument_id, self._sess_prof(ts)[0])
            return
        self._sync_session(ts, event.instrument_id)
        if pos := self._open_pos(event.instrument_id):
            sess = self._sess_prof(ts)[0]
            prof = get_session_protection_profile(sess, self.session_protection)
            entry = Decimal(str(pos.avg_px_open))
            sd: Side = "LONG" if pos.is_long else "SHORT"
            if entry != self._entry_basis:
                # Earn future tiers on the new basis. Keep the already earned tier
                # and absolute stop (including a pending replacement's bound).
                self._entry_basis = self._fav_ext = entry
                self._basis_changed_ns = ts
            _, self._init_stop_px = _hard_stop(entry, sd, prof)
            self._replace_stop(pos, sess, ts, trailing=False)

    def _reconcile_stop(self, event: Any) -> None:
        cid = event.client_order_id
        if cid in self._stuck_exit_ids:
            # A lost primary resurfaced. Cancel it even if we are flat or in a new session.
            self._flatten(event.instrument_id, self._sess_prof(int(event.ts_event))[0])
            return
        if self._closing or self._rep_plan is not None or not self._need_sync:
            return
        o = self.cache.order(cid)
        if o is None or EXIT_TAG not in (o.tags or ()) or o.status in _WAIT:
            return
        self._need_sync, tr, self._sync_trail = False, self._sync_trail, False
        if pos := self._open_pos(iid := event.instrument_id):
            stops, ts = self._active_stops(iid, nv=_NV[:1]), int(event.ts_event)
            if not any(_is_released_exit(s) for s in stops):
                self._replace_stop(
                    pos, self._sess_prof(ts)[0], ts, trailing=tr or self._cur_trade_lock_tier >= 1
                )

    on_order_submitted = on_order_accepted = on_order_updated = _reconcile_stop

    def on_position_closed(self, event: nm.PositionClosed) -> None:
        iid, ts = event.instrument_id, int(event.ts_event)
        closed_tier = self._cur_trade_lock_tier
        closed_pnl = (
            float(event.realized_pnl.as_double()) if event.realized_pnl is not None else 0.0
        )
        self._cur_trade_lock_tier = 0
        notl = float(event.avg_px_open) * float(event.peak_qty.as_double())
        if notl > 0.0 and event.realized_pnl is not None:
            self._trade_returns.append(closed_pnl / notl)
        self._fav_ext = self._stop_session = self._init_stop_px = self._rep_plan = None
        self._entry_basis = self._basis_changed_ns = None
        self._closing = self._deferred_guard = self._need_sync = self._sync_trail = False
        self._cancel_all_quiet(iid)
        self._sync_session(ts, iid, delta=self._dec(event.realized_pnl))
        sd, px, self._pending_side = self._pending_side, self._last_close_px, None
        was_rev, self._reversing = self._reversing, False
        rpnl = self._dec(self.portfolio.realized_pnl(iid)) - self._day_start_rpnl
        ok_b = self.breaker.update(realized_pnl=rpnl, unrealized_pnl=_ZERO)
        shut = self._halt_triggered or bool(self._active_orders(iid))
        ok = ok_b and not shut
        if was_rev and ok and sd and px and self._submit_entry(iid, sd, px, ts):
            self.auto_reverses += 1
            self._last_closed_side, self._reentry_count = None, 0
            self._last_closed_profit_lock_eligible = True
            return
        self._last_closed_side = "LONG" if event.entry == nm.OrderSide.BUY else "SHORT"
        self._last_closed_ts_ns = ts
        self._last_closed_profit_lock_eligible = (
            True
            if self.cfg.min_reentry_lock_tier <= 0
            else (closed_tier >= self.cfg.min_reentry_lock_tier and closed_pnl > 0.0)
        )

    def _guard_unprotected(self, event: Any) -> None:
        iid, cid = self.bar_type.instrument_id, getattr(event, "client_order_id", None)
        if self._replacing_stop or (self._closing and cid is None):
            return
        try:
            o = self.cache.order(cid) if self._closing and cid is not None else None
            need_close = bool(o) or (
                bool(self._open_pos(iid)) and not self._active_stops(iid, skip=cid, nv=_NV[:1])
            )
            if need_close:
                self._flatten(iid, self._sess_prof(self._last_ts_ns)[0], o)
        except RuntimeError:
            self._deferred_guard = True

    def on_order_canceled(self, event: nm.OrderCanceled) -> None:
        iid, ts = self.bar_type.instrument_id, int(event.ts_event)
        if not (self._closing or self._halt_triggered) and (self._pend_ent or self._rep_plan):
            pos = self._open_pos(iid)
            if self._pend_ent and not pos and not self._active_orders(iid, exits=False):
                pe, self._pend_ent = self._pend_ent, None
                pos = self._submit_entry(iid, *pe, ts, re=True) and self._open_pos(iid)
            if self._rep_plan and pos:
                if not self._active_stops(iid, nv=()):
                    (tr, prev), self._rep_plan = self._rep_plan, None
                    self._attach_stop(pos, self._sess_prof(ts)[0], ts, trailing=tr, min_stop=prev)
                return
        self._rep_plan = None
        self._guard_unprotected(event)

    on_order_denied = on_order_rejected = on_order_expired = _guard_unprotected
    on_order_modify_denied = on_order_modify_rejected = _guard_unprotected

    def on_order_cancel_rejected(self, event: Any) -> None:
        # A refused cancel is not a terminal order event. Retry the remaining
        # orders from the bar path rather than releasing the replacement here.
        if self._rep_plan is None:
            self._guard_unprotected(event)

    on_order_cancel_denied = on_order_cancel_rejected

    def on_stop(self) -> None:
        self._pend_ent, self._rep_plan, iid = None, None, self.bar_type.instrument_id
        self._check_exit_patience(iid, self.clock.timestamp_ns(), self._open_pos(iid))
        if self._stuck_exit_ids:
            self._flatten(iid, self._sess_prof(self.clock.timestamp_ns())[0])
            return
        for o in self._active_orders(iid, exits=False if self._open_pos(iid) is not None else None):
            self.cancel_order(o.client_order_id)


def build_sota_fill_and_latency_models(
    *,
    venue_profile: str = "ALPACA_PAPER_1000",
    cost_bps_per_side: Decimal = TCA_CALIBRATED_COST_BPS_1X,
    prob_fill_on_limit: float = 0.85,
    prob_slippage: float | None = None,
    slippage_bps: Decimal = _ZERO,
    random_seed: int = 42,
    latency_scale: float = 1.0,
    modules: Sequence[Any] = (),
    fill_model: Any | None = None,
    latency_model: Any | None = None,
    fee_model: Any | None = None,
) -> tuple[Any, Any, Any, dict[str, Any]]:
    """Build TCA-calibrated FillModel, measured LatencyModel & MakerTakerFeeModel.

    Slippage probability defaults to a deterministic calibration against live Paper Farm
    liquid implementation shortfall (`6.87 bps` 1x -> `0.3435`, `13.74 bps` 2x -> `0.6870`),
    and order/cancel latencies mirror measured Alpaca/IBKR routing profiles.
    """
    prof = validate_venue_order_capability(venue_profile)
    cbps = Decimal(str(cost_bps_per_side))
    if cbps < _ZERO:
        raise ValueError(f"cost_bps_per_side must be >= 0, got {cbps!r}")
    if latency_scale < 0.0 or not math.isfinite(float(latency_scale)):
        raise ValueError(f"latency_scale must be finite and >= 0, got {latency_scale!r}")

    fee_r = cbps / _BPS_DIV
    eff_fee = fee_model if fee_model is not None else MakerTakerFeeModel(fee_r, fee_r)

    cal_prob_slip = (
        float(prob_slippage)
        if prob_slippage is not None
        else round(min(1.0, max(0.0, float(cbps) / 20.0)), 4)
    )
    lat_spec = VENUE_LATENCY_PROFILES_NS.get(prof.broker, VENUE_LATENCY_PROFILES_NS["ALPACA"])
    base_ns = int(round(lat_spec["base_latency_nanos"] * float(latency_scale)))
    ins_ns = int(round(lat_spec["insert_latency_nanos"] * float(latency_scale)))
    upd_ns = int(round(lat_spec["update_latency_nanos"] * float(latency_scale)))
    can_ns = int(round(lat_spec["cancel_latency_nanos"] * float(latency_scale)))
    eff_lat = (
        latency_model
        if latency_model is not None
        else StaticLatencyModel(
            base_latency_nanos=base_ns,
            insert_latency_nanos=ins_ns,
            update_latency_nanos=upd_ns,
            cancel_latency_nanos=can_ns,
        )
    )

    ssr_mod = next((m for m in modules if isinstance(m, _sm.RegShoRule201SsrModule)), None)
    luld_mod = next((m for m in modules if isinstance(m, _sm.LuldHaltReopenModule)), None)
    borrow_mod = next((m for m in modules if isinstance(m, _sm.ShortBorrowCtbRecallModule)), None)
    corp_mod = next((m for m in modules if isinstance(m, _sm.PitCorporateActionsModule)), None)

    if fill_model is not None:
        eff_fill = fill_model
    else:
        eff_fill = _sm.UsEquitiesMicrostructureFillModel(
            prob_fill_on_limit=float(prob_fill_on_limit),
            prob_slippage=cal_prob_slip,
            slippage_bps=Decimal(str(slippage_bps)),
            random_seed=int(random_seed),
            ssr_module=ssr_mod,
            luld_module=luld_mod,
            borrow_module=borrow_mod,
            corp_actions_module=corp_mod,
        )

    meta: dict[str, Any] = {
        "venue_profile": prof.venue_id,
        "broker": prof.broker,
        "cost_bps_per_side": float(cbps),
        "fill_model_class": type(eff_fill).__name__,
        "prob_fill_on_limit": float(prob_fill_on_limit),
        "prob_slippage": cal_prob_slip,
        "slippage_bps": float(Decimal(str(slippage_bps))),
        "random_seed": int(random_seed),
        "latency_model_class": type(eff_lat).__name__,
        "latency_scale": float(latency_scale),
        "base_latency_nanos": base_ns,
        "insert_latency_nanos": ins_ns,
        "update_latency_nanos": upd_ns,
        "cancel_latency_nanos": can_ns,
        "modules": [type(m).__name__ for m in modules],
    }
    return eff_fill, eff_lat, eff_fee, meta


def build_sota_venue_config(
    *,
    venue: nm.Venue = VENUE_XNAS,
    starting_cash: Decimal = Decimal("100000"),
    cost_bps_per_side: Decimal = TCA_CALIBRATED_COST_BPS_1X,
    venue_profile: str = "ALPACA_PAPER_1000",
    bar_adaptive_high_low_ordering: bool = True,
    liquidity_consumption: bool = True,
    queue_position: bool = False,
    prob_fill_on_limit: float = 0.85,
    prob_slippage: float | None = None,
    slippage_bps: Decimal = _ZERO,
    random_seed: int = 42,
    latency_scale: float = 1.0,
    fill_model: Any | None = None,
    latency_model: Any | None = None,
    fee_model: Any | None = None,
    modules: Sequence[Any] | None = None,
    enable_default_sim_modules: bool = False,
    oto_trigger_mode: nm.OtoTriggerMode = nm.OtoTriggerMode.PARTIAL,
) -> BacktestVenueConfig:
    """Build a full-fidelity NautilusTrader v2 `BacktestVenueConfig` for US equities."""
    usd = nm.Currency.from_str("USD")
    c0 = float(Decimal(str(starting_cash)))
    eff_modules: tuple[Any, ...] = (
        tuple(modules)
        if modules is not None
        else (_sm.build_us_equities_sim_modules() if enable_default_sim_modules else ())
    )
    eff_fill, eff_lat, eff_fee, _ = build_sota_fill_and_latency_models(
        venue_profile=venue_profile,
        cost_bps_per_side=cost_bps_per_side,
        prob_fill_on_limit=prob_fill_on_limit,
        prob_slippage=prob_slippage,
        slippage_bps=slippage_bps,
        random_seed=random_seed,
        latency_scale=latency_scale,
        modules=eff_modules,
        fill_model=fill_model,
        latency_model=latency_model,
        fee_model=fee_model,
    )
    return BacktestVenueConfig(
        name=str(venue),
        oms_type=nm.OmsType.NETTING,
        account_type=nm.AccountType.MARGIN,
        starting_balances=[f"{c0:.2f} USD"],
        base_currency=usd,
        fill_model=eff_fill,
        fee_model=eff_fee,
        latency_model=eff_lat,
        modules=list(eff_modules) if eff_modules else None,
        bar_adaptive_high_low_ordering=bool(bar_adaptive_high_low_ordering),
        liquidity_consumption=bool(liquidity_consumption),
        queue_position=bool(queue_position),
        use_reduce_only=False,
        support_contingent_orders=True,
        oto_trigger_mode=oto_trigger_mode,
    )


def run_nautilus_signal_backtest(
    bars_df: pl.DataFrame,
    signals_by_ts: dict[int, int] | None = None,
    *,
    allow_observational_postwall_replay: bool = False,
    **o: Any,
) -> SignalBacktestResult:
    """Execute full-resolution NautilusTrader v2 BacktestEngine + RiskEngine.

    Enforces `<= 2026-10-15` pre-wall cutoff by default
    (`allow_observational_postwall_replay=False`). Only observational-only shadow-replay
    callers (e.g. live/paper TCA parity reconciliation, zero parameter tuning) may opt in
    with `allow_observational_postwall_replay=True`.
    """
    if bars_df.height == 0 or "t_ns" not in bars_df.columns:
        raise ValueError("Cannot run BacktestEngine on empty or t_ns-less bars_df")
    sdf = bars_df.sort(["t_ns", "symbol"])
    if sdf["symbol"].n_unique() != 1:
        raise ValueError("Backtest requires exactly 1 distinct symbol")
    observational_only = bool(allow_observational_postwall_replay)
    enforce_prewall = not observational_only
    cash = Decimal(str(o.get("starting_cash", "100000")))
    cbps = Decimal(str(o.get("cost_bps_per_side", "4.0")))
    vp, rp = str(o.get("venue_profile", "IBKR_PAPER_4002")), o.get("rate_budget_max_rpm")
    sym, usd = str(sdf["symbol"][0]).upper(), nm.Currency.from_str("USD")
    bar_dur_ns = int(o.get("bar_duration_ns", BAR_DURATION_NS))
    bar_spec_str = str(o.get("bar_spec", "1-MINUTE-LAST-EXTERNAL"))
    inst, btype, bars, prec = df_to_equity_and_bars(
        sdf,
        sym,
        usd,
        enforce_prewall=enforce_prewall,
        bar_duration_ns=bar_dur_ns,
        bar_spec=bar_spec_str,
    )
    mdf, ex_i, ex_bt, ex_b = o.get("market_bars_df"), [], [], []
    if mdf is not None and mdf.height > 0:
        msdf = mdf.sort(["t_ns", "symbol"])
        if enforce_prewall and isinstance(mx := msdf.select(pl.col("t_ns").max()).item(), int):
            assert_pre_wall_ns(mx)
        for msym in {str(m).upper() for m in msdf["symbol"].unique().to_list()} - {sym}:
            sub = msdf.filter(pl.col("symbol").str.to_uppercase() == msym)
            mi, mbt, mb, _ = df_to_equity_and_bars(
                sub,
                msym,
                usd,
                enforce_prewall=enforce_prewall,
                bar_duration_ns=bar_dur_ns,
                bar_spec=bar_spec_str,
            )
            ex_i.append(mi)
            ex_bt.append(mbt)
            ex_b.extend(mb)
    re = build_venue_risk_engine_config(vp, rate_budget_max_rpm=rp)
    engine = BacktestEngine(BacktestEngineConfig(logging=_QL, risk_engine=re, run_analysis=False))
    try:
        fee_r, cid, c0 = cbps / _BPS_DIV, nm.ClientId("SIM"), float(cash)
        raw_mods = o.get("modules")
        eff_mods: tuple[Any, ...] = (
            tuple(raw_mods)
            if raw_mods is not None
            else (
                _sm.build_us_equities_sim_modules()
                if bool(o.get("enable_default_sim_modules", False))
                else ()
            )
        )
        sota_fid = bool(o.get("sota_fidelity", False))
        lat_scale = float(o.get("latency_scale", 1.0 if sota_fid else 0.0))
        eff_fill, eff_lat, eff_fee, _ = build_sota_fill_and_latency_models(
            venue_profile=vp,
            cost_bps_per_side=cbps,
            prob_fill_on_limit=float(o.get("prob_fill_on_limit", 0.85 if sota_fid else 1.0)),
            prob_slippage=o.get("prob_slippage"),
            slippage_bps=Decimal(str(o.get("slippage_bps", "0"))),
            random_seed=int(o.get("random_seed", 42)),
            latency_scale=lat_scale,
            modules=eff_mods,
            fill_model=o.get("fill_model"),
            latency_model=o.get("latency_model"),
            fee_model=o.get("fee_model"),
        )
        engine.add_venue(
            VENUE_XNAS,
            nm.OmsType.NETTING,
            nm.AccountType.MARGIN,
            [nm.Money(c0, usd)],
            usd,
            fill_model=eff_fill,
            fee_model=eff_fee,
            latency_model=eff_lat,
            modules=list(eff_mods) if eff_mods else None,
            bar_adaptive_high_low_ordering=bool(o.get("bar_adaptive_high_low_ordering", True)),
            liquidity_consumption=bool(o.get("liquidity_consumption", True)),
            queue_position=bool(o.get("queue_position", False)),
            use_reduce_only=False,
            support_contingent_orders=True,
        )
        for ins in (inst, *ex_i):
            engine.add_instrument(ins)
        engine.add_data(bars, client_id=cid)
        if ex_b:
            engine.add_data(sorted(ex_b, key=lambda b: b.ts_event), client_id=cid)
            engine.add_actor(MarketRegimeActor(MarketRegimeActorConfig(bar_types=ex_bt)))
        opt_keys = (
            "enable_24x5_trailing",
            "session_protection_24x5",
            "reentry_cooldown_secs",
            "max_reentries",
            "auto_reverse",
            "auto_reentry",
            "fixed_qty",
            "semi_auto_confirmed",
            "shortable",
            "enable_native_5m_bars",
            "enable_adaptive_lossless_be",
            "spread_bps",
            "rth_entry_mode",
            "emulate_oto_stop",
            "r_lock_tiers",
            "r_lock_preset",
            "enable_half_r_micro_lock",
            "min_trail_floor_mult",
            "min_reentry_lock_tier",
            "archetype",
            "min_trailing_pct_override",
            "calibrated_min_trailing_pct",
            "enable_non_noise_fast_sell",
        )
        skw = {k: o[k] for k in opt_keys if k in o}
        cfg = SignalExecutionConfig(
            btype,
            signals_by_ts,
            cash,
            prec,
            cbps,
            venue_profile=vp,
            market_bar_types=tuple(ex_bt),
            rate_budget_max_rpm=rp,
            **skw,
        )
        st = SignalExecutionStrategy(cfg)
        engine.add_strategy(st)
        engine.run()
        orders, acct = engine.cache.orders(), engine.cache.account_for_venue(VENUE_XNAS)
        fills = sum(1 for ord_ in orders if int(ord_.filled_qty.as_double()) > 0)
        unprotected_shares = 0
        for pos in engine.cache.positions_open():
            if not st._active_stops(pos.instrument_id):
                unprotected_shares += int(abs(pos.quantity.as_double()))
        outside_rth_limit_entries = 0
        outside_rth_market_entries = 0
        rth_market_entries = 0
        rth_limit_oto_entries = 0
        for ord_ in orders:
            ord_tags = tuple(ord_.tags or ())
            if EXIT_TAG in ord_tags:
                continue
            is_outside = IBKR_OUTSIDE_RTH_TAG in ord_tags
            if is_outside and ord_.order_type == _OT.LIMIT:
                outside_rth_limit_entries += 1
            elif is_outside and ord_.order_type == _OT.MARKET:
                outside_rth_market_entries += 1
            elif not is_outside and ord_.order_type == _OT.MARKET:
                rth_market_entries += 1
            elif not is_outside and ord_.order_type == _OT.LIMIT and "ENTRY_OTO" in ord_tags:
                rth_limit_oto_entries += 1
        bal = acct.balance_total(usd) if acct is not None else None
        end_eq, rets = (float(bal.as_double()) if bal is not None else c0), list(st._trade_returns)
        if bool(o.get("mark_open_positions_at_eof", True)):
            for pos in engine.cache.positions_open():
                lp = bars[-1].close
                xc = float(lp) * float(pos.quantity.as_double()) * float(fee_r)
                if (notl := float(pos.avg_px_open) * float(pos.peak_qty.as_double())) > 0.0:
                    rets.append((float(pos.total_pnl(lp).as_double()) - xc) / notl)
                end_eq += float(pos.unrealized_pnl(lp).as_double()) - xc
        return SignalBacktestResult(
            len(bars),
            st.bars_processed,
            len(orders),
            fills,
            st.stops_attached,
            ((end_eq - c0) / c0) * 100.0,
            tuple(rets),
            st.trailing_ratchets,
            st.session_transitions,
            bool(st._halt_triggered),
            st.bars_5m_processed,
            st.auto_reverses,
            st.auto_reentries,
            st.max_lock_tier,
            outside_rth_limit_entries,
            outside_rth_market_entries,
            rth_market_entries,
            rth_limit_oto_entries,
            st.oto_emulated_stops,
            st.reentry_loser_blocks,
            st.fast_sell_exits,
            unprotected_shares,
            observational_only=observational_only,
            stuck_exit_count=st.stuck_exit_count,
        )
    finally:
        engine.dispose()


def _assert_catalog_prewall(
    catalog_dir: Path,
    bar_types: Sequence[str],
    *,
    enforce_prewall: bool = True,
) -> tuple[int, int]:
    """Fail-closed PIT verification: assert every bar in catalog_dir is <= 2026-10-15."""
    bars_root = catalog_dir / "data" / "bars"
    if not bars_root.is_dir():
        raise FileNotFoundError(f"ParquetDataCatalog missing data/bars directory: {bars_root}")
    allowed_dirs = set(bar_types)
    min_ns: int | None = None
    max_ns: int | None = None
    for sub in sorted(bars_root.iterdir()):
        if not sub.is_dir():
            continue
        if allowed_dirs and sub.name not in allowed_dirs:
            continue
        for pq in sorted(sub.glob("*.parquet")):
            stats = (
                pl.scan_parquet(pq)
                .select(
                    [
                        pl.col("ts_event").cast(pl.Int64).min().alias("mn"),
                        pl.col("ts_event").cast(pl.Int64).max().alias("mx"),
                    ]
                )
                .collect()
            )
            mn, mx = stats["mn"][0], stats["mx"][0]
            if isinstance(mx, int):
                if enforce_prewall:
                    assert_pre_wall_ns(mx)
                max_ns = mx if max_ns is None else max(max_ns, mx)
            if isinstance(mn, int):
                min_ns = mn if min_ns is None else min(min_ns, mn)
    if min_ns is None or max_ns is None:
        raise ValueError(f"No matching bar Parquet rows found in catalog: {catalog_dir}")
    return min_ns, max_ns


def run_nautilus_catalog_backtest_node(
    catalog_dir: Path,
    *,
    symbols: Sequence[str] | None = None,
    benchmark_symbols: Sequence[str] = (),
    signals_by_symbol: Mapping[str, dict[int, int]] | None = None,
    venue_profile: str = "ALPACA_PAPER_1000",
    starting_cash: Decimal = Decimal("100000"),
    cost_bps_per_side: Decimal = TCA_CALIBRATED_COST_BPS_1X,
    chunk_size: int | None = 50_000,
    rth_entry_mode: Literal["MARKET", "COLLARED_LIMIT_OTO"] = "COLLARED_LIMIT_OTO",
    emulate_oto_stop: bool = False,
    r_lock_preset: str | None = None,
    strategy_kwargs: Mapping[str, Any] | None = None,
    per_symbol_min_trailing_pct: Mapping[str, Decimal | float | str] | None = None,
    per_symbol_archetype: Mapping[str, str] | None = None,
    start_time: int | None = None,
    end_time: int | None = None,
    tearsheet_output_path: Path | None = None,
    tearsheet_title: str | None = None,
    bars_with_fills_dir: Path | None = None,
    bars_with_fills_date_range: str | None = None,
    benchmark_returns: Any = None,
    benchmark_name: str = "SPY (Pre-Wall)",
    bar_adaptive_high_low_ordering: bool = True,
    liquidity_consumption: bool = True,
    queue_position: bool = False,
    prob_fill_on_limit: float = 0.85,
    prob_slippage: float | None = None,
    slippage_bps: Decimal = _ZERO,
    random_seed: int = 42,
    latency_scale: float = 1.0,
    fill_model: Any | None = None,
    latency_model: Any | None = None,
    fee_model: Any | None = None,
    modules: Sequence[Any] | None = None,
    enable_default_sim_modules: bool = False,
    allow_observational_postwall_replay: bool = False,
    bar_spec_suffix: str = "1-MINUTE-LAST-EXTERNAL",
) -> dict[str, Any]:
    """Stream a ParquetDataCatalog through official NautilusTrader v2 BacktestNode.

    Enforces `<= 2026-10-15` pre-wall cutoff by default
    (`allow_observational_postwall_replay=False`). Only observational-only shadow-replay
    callers (zero parameter tuning) may opt in with `allow_observational_postwall_replay=True`.
    """
    cat_path = Path(catalog_dir)
    if not cat_path.is_dir():
        raise FileNotFoundError(f"ParquetDataCatalog directory does not exist: {cat_path}")
    validate_venue_order_capability(venue_profile)
    observational_only = bool(allow_observational_postwall_replay)
    enforce_prewall = not observational_only
    if end_time is not None and enforce_prewall:
        assert_pre_wall_ns(int(end_time))

    catalog = ParquetDataCatalog(str(cat_path))
    instruments = list(catalog.instruments())
    if not instruments:
        raise ValueError(f"ParquetDataCatalog at {cat_path} contains zero instruments")

    bm_syms = tuple(str(s).strip().upper() for s in benchmark_symbols if str(s).strip())
    req_syms = ({str(s).strip().upper() for s in symbols} | set(bm_syms)) if symbols else None
    inst_by_sym: dict[str, Any] = {}
    for inst in instruments:
        sym = str(inst.id.symbol).upper()
        if req_syms is None or sym in req_syms:
            inst_by_sym[sym] = inst
    if not inst_by_sym:
        raise ValueError(f"No catalog instruments matched symbols={symbols!r} in {cat_path}")

    bars_root = cat_path / "data" / "bars"
    bar_type_by_sym: dict[str, str] = {}
    for sym, inst in sorted(inst_by_sym.items()):
        cand_bt = f"{inst.id}-{bar_spec_suffix}"
        if (bars_root / cand_bt).is_dir():
            bar_type_by_sym[sym] = cand_bt
    if not bar_type_by_sym:
        raise ValueError(f"No {bar_spec_suffix} bar types matched in {bars_root}")

    min_ts_ns, max_ts_ns = _assert_catalog_prewall(
        cat_path, list(bar_type_by_sym.values()), enforce_prewall=enforce_prewall
    )

    usd = nm.Currency.from_str("USD")
    c0 = float(starting_cash)
    run_id = (
        "tier0-observational-backtest-node" if observational_only else "tier0-prewall-backtest-node"
    )
    cat_cfg = DataCatalogConfig(path=str(cat_path), read_only=True)
    eff_mods: tuple[Any, ...] = (
        tuple(modules)
        if modules is not None
        else (_sm.build_us_equities_sim_modules() if enable_default_sim_modules else ())
    )
    eff_fill, eff_lat, eff_fee, fidelity_meta = build_sota_fill_and_latency_models(
        venue_profile=venue_profile,
        cost_bps_per_side=Decimal(str(cost_bps_per_side)),
        prob_fill_on_limit=prob_fill_on_limit,
        prob_slippage=prob_slippage,
        slippage_bps=slippage_bps,
        random_seed=random_seed,
        latency_scale=latency_scale,
        modules=eff_mods,
        fill_model=fill_model,
        latency_model=latency_model,
        fee_model=fee_model,
    )
    fidelity_meta["bar_adaptive_high_low_ordering"] = bool(bar_adaptive_high_low_ordering)
    fidelity_meta["liquidity_consumption"] = bool(liquidity_consumption)
    fidelity_meta["queue_position"] = bool(queue_position)
    v_cfg = build_sota_venue_config(
        venue=VENUE_XNAS,
        starting_cash=starting_cash,
        cost_bps_per_side=Decimal(str(cost_bps_per_side)),
        venue_profile=venue_profile,
        bar_adaptive_high_low_ordering=bar_adaptive_high_low_ordering,
        liquidity_consumption=liquidity_consumption,
        queue_position=queue_position,
        prob_fill_on_limit=prob_fill_on_limit,
        prob_slippage=prob_slippage,
        slippage_bps=slippage_bps,
        random_seed=random_seed,
        latency_scale=latency_scale,
        fill_model=eff_fill,
        latency_model=eff_lat,
        fee_model=eff_fee,
        modules=eff_mods,
        oto_trigger_mode=nm.OtoTriggerMode.PARTIAL,
    )
    d_cfg = BacktestDataConfig(
        data_type=nm.NautilusDataType.Bar,
        catalog=cat_cfg,
        bar_types=list(bar_type_by_sym.values()),
        start_time=start_time,
        end_time=end_time,
    )
    re_cfg = build_venue_risk_engine_config(venue_profile)
    e_cfg = BacktestEngineConfig(logging=_QL, risk_engine=re_cfg, run_analysis=True)
    r_cfg = BacktestRunConfig(
        id=run_id,
        venues=[v_cfg],
        data=[d_cfg],
        engine=e_cfg,
        chunk_size=chunk_size,
        raise_exception=True,
        dispose_on_completion=False,
    )
    node = BacktestNode([r_cfg])
    try:
        node.build()
        bm_bar_types = tuple(
            nm.BarType.from_str(bar_type_by_sym[s]) for s in bm_syms if s in bar_type_by_sym
        )
        if bm_bar_types:
            node.add_actor(
                run_id, MarketRegimeActor(MarketRegimeActorConfig(bar_types=bm_bar_types))
            )

        strategies: dict[str, SignalExecutionStrategy] = {}
        extra_kw = dict(strategy_kwargs or {})
        sym_mt_map = {
            str(k).strip().upper(): v for k, v in (per_symbol_min_trailing_pct or {}).items()
        }
        sym_arch_map = {
            str(k).strip().upper(): str(v) for k, v in (per_symbol_archetype or {}).items()
        }
        sig_map_all = signals_by_symbol or {}
        for idx, (sym, bt_str) in enumerate(sorted(bar_type_by_sym.items()), start=1):
            sym_sigs = sig_map_all.get(sym)
            if sig_map_all and not sym_sigs:
                continue
            inst = inst_by_sym[sym]
            sym_kw = dict(extra_kw)
            if sym in sym_mt_map and "min_trailing_pct_override" not in sym_kw:
                sym_kw["min_trailing_pct_override"] = Decimal(str(sym_mt_map[sym]))
            if sym in sym_arch_map and "archetype" not in sym_kw:
                sym_kw["archetype"] = sym_arch_map[sym]
            scfg = SignalExecutionConfig(
                nm.BarType.from_str(bt_str),
                dict(sym_sigs) if sym_sigs else {},
                starting_cash,
                int(inst.price_precision),
                Decimal(str(cost_bps_per_side)),
                strategy_id=nm.StrategyId(f"TIER0-NODE-{sym}"),
                order_id_tag=f"{idx:03d}",
                market_bar_types=bm_bar_types,
                venue_profile=venue_profile,
                rth_entry_mode=rth_entry_mode,
                emulate_oto_stop=emulate_oto_stop,
                r_lock_preset=r_lock_preset,
                **sym_kw,
            )
            strat = SignalExecutionStrategy(scfg)
            node.add_strategy(run_id, strat)
            strategies[sym] = strat

        results = node.run()
        bt_result = results[0] if results else None
        cache = node.get_engine_cache(run_id)
        acct = cache.account_for_venue(VENUE_XNAS)
        bal = acct.balance_total(usd) if acct is not None else None
        end_eq = float(bal.as_double()) if bal is not None else c0
        orders = list(cache.orders())
        fills = sum(1 for o in orders if int(o.filled_qty.as_double()) > 0)
        closed_positions = list(cache.positions_closed())
        open_positions = list(cache.positions_open())
        unprotected_shares = sum(
            int(abs(pos.quantity.as_double()))
            for pos in open_positions
            if not strategies[str(pos.instrument_id.symbol).upper()]._active_stops(
                pos.instrument_id
            )
        )

        stats_returns = dict(bt_result.stats_returns) if bt_result is not None else {}
        stats_general = dict(bt_result.stats_general) if bt_result is not None else {}
        stats_pnls_raw = dict(bt_result.stats_pnls) if bt_result is not None else {}
        usd_pnls = (
            dict(stats_pnls_raw.get("USD") or {})
            if isinstance(stats_pnls_raw.get("USD"), Mapping)
            else {}
        )

        max_dd_pct: float | None = None
        acct_report = node.generate_account_report(run_id, venue=VENUE_XNAS)
        if acct_report is not None and len(acct_report) > 0 and "total" in acct_report.columns:
            totals = [float(x) for x in acct_report["total"].tolist() if math.isfinite(float(x))]
            if totals:
                peak = totals[0]
                worst = 0.0
                for eq in totals:
                    peak = max(peak, eq)
                    if peak > 0.0:
                        worst = min(worst, (eq - peak) / peak)
                max_dd_pct = round(worst * 100.0, 4)

        tearsheet_written: str | None = None
        bars_with_fills_by_symbol: dict[str, dict[str, Any]] = {}
        bars_with_fills_receipts: list[dict[str, Any]] = []
        if tearsheet_output_path is not None and bt_result is not None:
            from nautilus_trader.analysis.tearsheet import (
                TearsheetConfig,
                create_bars_with_fills,
                create_tearsheet,
            )

            ts_out = Path(tearsheet_output_path)
            ts_out.parent.mkdir(parents=True, exist_ok=True)
            title = tearsheet_title or (
                f"Tier-0 SOTA Pre-Wall BacktestNode ({rth_entry_mode}, "
                f"{r_lock_preset or 'default_tight'}, {len(strategies)} Symbols)"
            )
            ts_cfg = TearsheetConfig(
                theme="nautilus_dark",
                title=title,
                include_benchmark=benchmark_returns is not None,
                benchmark_name=benchmark_name,
                height=1600,
                show_logo=True,
            )
            create_tearsheet(
                bt_result,
                output_path=str(ts_out),
                title=title,
                currency=usd,
                config=ts_cfg,
                benchmark_returns=benchmark_returns,
                benchmark_name=benchmark_name,
                node=node,
                run_config_id=run_id,
            )
            tearsheet_written = str(ts_out)

            if bars_with_fills_dir is not None:
                bwf_root = Path(bars_with_fills_dir)
                bwf_root.mkdir(parents=True, exist_ok=True)
                date_lbl = bars_with_fills_date_range or "Pre-Wall"
                node_proxy: Any = SimpleNamespace(
                    cache=cache,
                    generate_fills_report=lambda: node.generate_fills_report(run_id),
                    generate_order_fills_report=lambda: node.generate_order_fills_report(run_id),
                    generate_orders_report=lambda: node.generate_orders_report(run_id),
                    generate_positions_report=lambda: node.generate_positions_report(run_id),
                )
                for sym, bt_str in sorted(bar_type_by_sym.items()):
                    sym_bwf_path = bwf_root / f"nautilus_prewall_bars_with_fills_{sym}.html"
                    sym_bwf_fig = create_bars_with_fills(
                        node_proxy,
                        bar_type=nm.BarType.from_str(bt_str),
                        title=(
                            f"NautilusTrader v2 Native Bars & Execution Fills — {sym} ({date_lbl})"
                        ),
                        theme="nautilus_dark",
                        output_path=str(sym_bwf_path),
                    )
                    sym_plotly_path = sym_bwf_path.with_suffix(".plotly.json")
                    sym_plotly_tmp = sym_plotly_path.with_name(
                        f".{sym_plotly_path.name}.{os.getpid()}.tmp"
                    )
                    sym_plotly_tmp.write_text(str(sym_bwf_fig.to_json()), encoding="utf-8")
                    os.replace(sym_plotly_tmp, sym_plotly_path)
                    sym_receipt = {
                        "path": str(sym_bwf_path),
                        "plotly_json_path": str(sym_plotly_path),
                        "plotly_json_size_bytes": sym_plotly_path.stat().st_size,
                        "symbol": sym,
                        "size_bytes": sym_bwf_path.stat().st_size,
                        "sha256": hashlib.sha256(sym_bwf_path.read_bytes()).hexdigest(),
                        "generator": "nautilus_trader.analysis.tearsheet.create_bars_with_fills",
                        "theme": "nautilus_dark",
                    }
                    bars_with_fills_receipts.append(sym_receipt)
                    bars_with_fills_by_symbol[sym] = sym_receipt
                if strategies:
                    top_sym = max(
                        strategies,
                        key=lambda s: (
                            len(strategies[s]._trade_returns),
                            strategies[s].signals_received,
                        ),
                    )
                    if top_sym in bars_with_fills_by_symbol:
                        bwf_path = bwf_root / "nautilus_prewall_bars_with_fills.html"
                        top_sym_path = Path(str(bars_with_fills_by_symbol[top_sym]["path"]))
                        tmp_h = bwf_path.with_name(f".{bwf_path.name}.{os.getpid()}.tmp")
                        shutil.copyfile(top_sym_path, tmp_h)
                        os.replace(tmp_h, bwf_path)
                        bwf_plotly_path = bwf_path.with_suffix(".plotly.json")
                        top_sym_plotly = Path(
                            str(bars_with_fills_by_symbol[top_sym]["plotly_json_path"])
                        )
                        tmp_j = bwf_plotly_path.with_name(
                            f".{bwf_plotly_path.name}.{os.getpid()}.tmp"
                        )
                        shutil.copyfile(top_sym_plotly, tmp_j)
                        os.replace(tmp_j, bwf_plotly_path)
                        bars_with_fills_receipts.append(
                            {
                                "path": str(bwf_path),
                                "plotly_json_path": str(bwf_plotly_path),
                                "plotly_json_size_bytes": bwf_plotly_path.stat().st_size,
                                "symbol": top_sym,
                                "size_bytes": bwf_path.stat().st_size,
                                "sha256": hashlib.sha256(bwf_path.read_bytes()).hexdigest(),
                                "generator": (
                                    "nautilus_trader.analysis.tearsheet.create_bars_with_fills"
                                ),
                                "theme": "nautilus_dark",
                            }
                        )

        all_trade_rets = [r for st in strategies.values() for r in st._trade_returns]
        wins = [r for r in all_trade_rets if r > 0.0]
        losses = [r for r in all_trade_rets if r <= 0.0]
        sum_wins = sum(wins)
        sum_losses = abs(sum(losses))
        pf = (sum_wins / sum_losses) if sum_losses > 1e-12 else (float("inf") if wins else 0.0)

        def _fopt(val: Any) -> float | None:
            if val is None or isinstance(val, bool):
                return None
            try:
                fv = float(val)
            except (TypeError, ValueError):
                return None
            return round(fv, 6) if math.isfinite(fv) else None

        closed_pnls_by_symbol: dict[str, list[float]] = {}
        seen_closed_keys: set[tuple[str, int, int]] = set()
        for pos in (*closed_positions, *cache.position_snapshots()):
            if not pos.is_closed or pos.realized_pnl is None:
                continue
            pos_key = (str(pos.id), int(pos.ts_opened), int(pos.ts_closed))
            if pos_key in seen_closed_keys:
                continue
            seen_closed_keys.add(pos_key)
            pos_sym = str(pos.instrument_id.symbol).upper()
            pnl_val = float(pos.realized_pnl.as_double())
            if math.isfinite(pnl_val):
                closed_pnls_by_symbol.setdefault(pos_sym, []).append(pnl_val)

        per_strategy: dict[str, dict[str, Any]] = {}
        for sym, st in sorted(strategies.items()):
            sym_pnls = closed_pnls_by_symbol.get(sym.upper(), [])
            sym_wins = [v for v in sym_pnls if v > 0.0]
            sym_losses = [v for v in sym_pnls if v <= 0.0]
            sym_avg_w = round(sum(sym_wins) / len(sym_wins), 4) if sym_wins else None
            sym_avg_l = round(sum(sym_losses) / len(sym_losses), 4) if sym_losses else None
            sym_sum_w = sum(sym_wins)
            sym_sum_l = abs(sum(sym_losses))
            sym_payoff = (
                round(sym_avg_w / abs(sym_avg_l), 4)
                if sym_avg_w is not None and sym_avg_l is not None and abs(sym_avg_l) > 1e-9
                else None
            )
            sym_pf = (
                round(sym_sum_w / sym_sum_l, 4) if sym_sum_w > 0.0 and sym_sum_l > 1e-9 else None
            )
            per_strategy[sym] = {
                "bars_processed": st.bars_processed,
                "bars_5m_processed": st.bars_5m_processed,
                "signals_received": st.signals_received,
                "stops_attached": st.stops_attached,
                "trailing_ratchets": st.trailing_ratchets,
                "session_transitions": st.session_transitions,
                "auto_reverses": st.auto_reverses,
                "auto_reentries": st.auto_reentries,
                "reentry_loser_blocks": st.reentry_loser_blocks,
                "fast_sell_exits": st.fast_sell_exits,
                "eod_short_flattens": st.eod_short_flattens,
                "outside_rth_limit_entries": st.outside_rth_limit_entries,
                "rth_limit_oto_entries": st.rth_limit_oto_entries,
                "rth_market_entries": st.rth_market_entries,
                "oto_emulated_stops": st.oto_emulated_stops,
                "max_lock_tier": st.max_lock_tier,
                "trade_returns_count": len(st._trade_returns),
                "closed_positions_count": len(sym_pnls),
                "winning_positions": len(sym_wins),
                "losing_positions": len(sym_losses),
                "win_rate": round(len(sym_wins) / len(sym_pnls), 6) if sym_pnls else None,
                "pnl_total_usd": round(sum(sym_pnls), 4) if sym_pnls else None,
                "avg_winner_usd": sym_avg_w,
                "avg_loser_usd": sym_avg_l,
                "payoff_ratio": sym_payoff,
                "profit_factor": sym_pf,
                "expectancy_usd": round(sum(sym_pnls) / len(sym_pnls), 4) if sym_pnls else None,
                "halt_triggered": bool(st._halt_triggered),
            }

        avg_win_usd = _fopt(usd_pnls.get("Avg Winner"))
        avg_loss_usd = _fopt(usd_pnls.get("Avg Loser"))
        payoff_ratio = (
            round(avg_win_usd / abs(avg_loss_usd), 4)
            if avg_win_usd is not None and avg_loss_usd is not None and abs(avg_loss_usd) > 1e-9
            else None
        )
        return {
            "engine": "NautilusTrader v2 BacktestNode (ParquetDataCatalog streaming)",
            "catalog_dir": str(cat_path),
            "venue_profile": venue_profile,
            "venue_fidelity": fidelity_meta,
            "rth_entry_mode": rth_entry_mode,
            "emulate_oto_stop": bool(emulate_oto_stop),
            "r_lock_preset": r_lock_preset or "default_tight",
            "chunk_size": chunk_size,
            "prewall_min_ts_ns": min_ts_ns,
            "prewall_max_ts_ns": max_ts_ns,
            "observational_only": observational_only,
            "risk_engine_bypass": bool(re_cfg.bypass),
            "paper_only": True,
            "live_execution_enabled": False,
            "iterations": int(bt_result.iterations) if bt_result is not None else 0,
            "starting_equity_usd": c0,
            "ending_equity_usd": round(end_eq, 2),
            "total_return_pct": round(((end_eq - c0) / c0) * 100.0, 4),
            "orders_total": len(orders),
            "fills_total": fills,
            "closed_positions_count": len(closed_positions),
            "open_positions_at_eof": len(open_positions),
            "unprotected_shares_count": int(unprotected_shares),
            "round_trip_trades_count": len(all_trade_rets),
            "winning_round_trips": len(wins),
            "losing_round_trips": len(losses),
            "win_rate": round(len(wins) / len(all_trade_rets), 6) if all_trade_rets else 0.0,
            "avg_win_pct": round((sum_wins / len(wins)) * 100.0, 4) if wins else 0.0,
            "avg_loss_pct": round((sum(losses) / len(losses)) * 100.0, 4) if losses else 0.0,
            "avg_winner_usd": avg_win_usd,
            "avg_loser_usd": avg_loss_usd,
            "payoff_ratio": payoff_ratio,
            "profit_factor": _fopt(stats_returns.get("Profit Factor"))
            or (round(pf, 4) if pf != float("inf") else None),
            "sharpe_ratio_252": _fopt(stats_returns.get("Sharpe Ratio (252 days)")),
            "sortino_ratio_252": _fopt(stats_returns.get("Sortino Ratio (252 days)")),
            "expectancy_usd": _fopt(usd_pnls.get("Expectancy")),
            "pnl_total_usd": _fopt(usd_pnls.get("PnL (total)")),
            "max_drawdown_pct": max_dd_pct,
            "stops_attached_total": sum(st.stops_attached for st in strategies.values()),
            "trailing_ratchets_total": sum(st.trailing_ratchets for st in strategies.values()),
            "session_transitions_total": sum(st.session_transitions for st in strategies.values()),
            "auto_reverses_total": sum(st.auto_reverses for st in strategies.values()),
            "auto_reentries_total": sum(st.auto_reentries for st in strategies.values()),
            "reentry_loser_blocks_total": sum(
                st.reentry_loser_blocks for st in strategies.values()
            ),
            "fast_sell_exits_total": sum(st.fast_sell_exits for st in strategies.values()),
            "eod_short_flattens_total": sum(st.eod_short_flattens for st in strategies.values()),
            "outside_rth_limit_entries": sum(
                st.outside_rth_limit_entries for st in strategies.values()
            ),
            "rth_limit_oto_entries": sum(st.rth_limit_oto_entries for st in strategies.values()),
            "rth_market_entries": sum(st.rth_market_entries for st in strategies.values()),
            "oto_emulated_stops": sum(st.oto_emulated_stops for st in strategies.values()),
            "max_lock_tier": max((st.max_lock_tier for st in strategies.values()), default=0),
            "tearsheet_path": tearsheet_written,
            "bars_with_fills_by_symbol": bars_with_fills_by_symbol,
            "bars_with_fills_receipts": bars_with_fills_receipts,
            "stats_returns": stats_returns,
            "stats_general": stats_general,
            "stats_pnls_usd": usd_pnls,
            "trade_returns": tuple(all_trade_rets),
            "per_strategy": per_strategy,
        }
    finally:
        node.dispose()
