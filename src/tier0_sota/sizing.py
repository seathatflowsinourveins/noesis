"""ADR-0046 decision arithmetic. No order, clock read, or broker dependency.

For LONG fills in (stop, hard] and SHORT fills in [hard, stop), loss at the
fixed modelled exit X and entry notional fit their budgets. X is not a market
exit ceiling: through fills, gaps, unfilled exits and later ticks are unbounded.
A decision is a replayable *observation*, never authority to resend on restart.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, fields, is_dataclass, replace
from decimal import ROUND_FLOOR, Context, Decimal, localcontext
from functools import cache
from types import MappingProxyType, UnionType
from typing import Literal, Union, get_args, get_origin, get_type_hints

from tier0_sota import risk

D = Decimal
ZERO, ONE = D(0), D(1)
MAX_QUOTE_AGE_NS = 5_000_000_000
MAX_EQUITY_AGE_NS = 60_000_000_000
MAX_COVERAGE_AGE_NS = 10_000_000_000
CATALYST_MAX_AGE_NS = 90_000_000_000
MAX_SUPERVISED_COLLAR = D(".0050")
TIER_MAP_VERSION = "tier0.sizing-tier-caps.v2"
SIZER_VERSION = "tier0.sizing.v1"
SLEEVE_POLICY_VERSION = "tier0.sizing-sleeve-weights.v1"
SLEEVE_WEIGHT_POLICY = MappingProxyType({"*": ONE})
T1 = "TIER_1_MEGA_FLAGSHIP_LIQUID"
T2 = "TIER_2_MID_INSTITUTIONAL_LIQUID"
T3 = "TIER_3_SMALL_CAP_OR_WIDE_SPREAD"
S, A, MICRO = "DECISIVE_TIER_S", "CONFIDENT_TIER_A", "MICRO_WATCH"
TIER_CAP_MAP_V2 = MappingProxyType(
    {
        (S, True): (ONE, D(".18")),
        (S, False): (D(".0045"), D(".10")),
        (A, True): (D(".0045"), D(".12")),
        (A, False): (D(".0035"), D(".05")),
        (MICRO, False): (D(".0025"), D(".05")),
    }
)


def tier_caps(
    tier: str,
    quality: str | None,
    edge: str | None,
    flagship: bool | None,
    risk_bound: Decimal,
    notional_bound: Decimal,
) -> tuple[Decimal, Decimal, int | None] | None:
    """Enabled confidence cells only; None means an invalid cell, never the S fallback."""
    if (
        tier not in (S, A, MICRO)
        or quality not in (T1, T2, T3, None)
        or not _pct(risk_bound, positive=True)
        or not _pct(notional_bound, positive=True)
    ):
        return None
    forced = tier == MICRO or quality in (T3, None)
    r, n = TIER_CAP_MAP_V2[(MICRO, False) if forced else (tier, quality == T1)]
    if not forced and quality != T1 and edge in ("UNMAPPED", None, "") and flagship is not True:
        r, n = min(r, D(".0030")), min(n, D(".06"))
    return min(risk_bound, r), min(notional_bound, n), 1 if forced else None


type SizerHoldCode = Literal[
    "HOLD_IDENTITY_MISMATCH",
    "HOLD_INPUT_INVALID",
    "HOLD_EQUITY_UNVERIFIED",
    "HOLD_STALE_OR_MISSING_QUOTE",
    "HOLD_SESSION_UNKNOWN_OR_CLOSED",
    "HOLD_PROTECTION_UNVERIFIED",
    "HOLD_POLICY",
    "HOLD_CATALYST",
    "HOLD_DIGEST_MISMATCH",
    "HOLD_CALIBRATION_UNACCEPTED",
    "HOLD_SIZER_READINESS_UNAVAILABLE",
    "HOLD_STOP_UNREPRESENTABLE",
    "HOLD_DERATED_TO_ZERO",
    "HOLD_EXPOSURE_UNVERIFIED",
    "HOLD_PORTFOLIO_CAP",
    "HOLD_ZERO_SHARES",
    "HOLD_RATE_BUDGET",
]
type SubmitHoldCode = Literal["HOLD_QUOTE_THROUGH_STOP", "SUBMIT_RECHECK_HOLD"]
HOLD_REASONS = frozenset(
    (
        "SOURCE_CLOCK_AHEAD",
        "QUOTE_TS_ABSENT",
        "PRICES_ABSENT",
        "MARGIN_SNAPSHOT_ABSENT",
        "ASSET_POLICY_ABSENT",
        "MARGIN_STATUS_INCONSISTENT",
        "POLICY_DIGEST_MISMATCH",
    )
)


@dataclass(frozen=True)
class Identity:
    symbol: str
    side: risk.Side
    session: str


@dataclass(frozen=True)
class EntryPrices:
    side: risk.Side
    session: str
    ref: Decimal
    bid: Decimal
    ask: Decimal
    first_limit: Decimal
    hard_limit: Decimal
    rth_collar_pct: Decimal
    session_collar_pct: Decimal
    passive_max_collar_pct: Decimal | None
    price_increment: Decimal | None
    stop_cap_pct: Decimal
    desired_stop: Decimal | None
    stop: Decimal | None
    exit_bound: Decimal | None
    collapsed: bool


@dataclass(frozen=True)
class CalibratedStop:
    key: Identity
    key_kind: Literal["symbol", "class"]
    distance_pct: Decimal


@dataclass(frozen=True)
class ProtectionEvidence:
    complete: bool | None
    all_shares_protected: bool | None
    unprotected_shares_count: int | None
    generated_at_ns: int | None
    entry_mode: Literal["BROKER_OTO", "IOC_HARNESS_STOP", "SUPERVISED_FLOOR", "SIM_STOP_ON_FILL"]


SIM_PROTECTION = ProtectionEvidence(None, None, None, None, "SIM_STOP_ON_FILL")


@dataclass(frozen=True)
class MarginFields:
    """Fields from one MarginAffordabilityDecision; maximum is BEFORE existing notional."""

    session: str
    max_affordable_notional_usd: Decimal
    existing_symbol_notional_usd: Decimal
    reason: str


@dataclass(frozen=True)
class SourceClocks:
    """UTC Unix epoch nanoseconds of the source events, not receipt or replay time."""

    quote_as_of_ns: int | None
    equity_verified_at_ns: int | None
    margin_snapshot_at_ns: int | None
    exposure_read_at_ns: int | None
    protection_generated_at_ns: int | None
    calibration_fit_end_ns: int | None
    catalyst_received_ns: int | None
    scan_as_of_ns: int | None
    policy_read_at_ns: int | None
    slots_read_at_ns: int | None


@dataclass(frozen=True, kw_only=True)
class SizingInputs:
    decision_id: str
    kind: Literal["ENTRY", "REVERSE", "REENTRY", "TICKET", "PYRAMID"]
    as_of_ns: int
    account: str
    lane: Literal["LIVE", "PAPER", "SIM"]
    stage: Literal["E2E", "AUTOMATIC_SIZING", "NA"]
    cell_readiness: Literal["READY", "NOT_READY"] | None
    rth_entry_protection: Literal["BROKER_OTO", "IOC_HARNESS_STOP"] = "BROKER_OTO"
    time_in_force: Literal["GTC", "IOC", "DAY"]
    contingent_leg: bool
    repeg_enabled: bool
    policy_generation: str
    signal: Identity
    quote: Identity
    opportunity: Identity | None
    proxy_of: Identity | None
    liquidity_class: str | None
    prices: EntryPrices | None
    calibrated_prices: EntryPrices | None
    quote_as_of_ns: int | None
    equity: Decimal | None
    equity_verified_at_ns: int | None
    equity_source: str
    open_gross_notional: Decimal
    exposure_verified: bool
    margin_status: Literal["OK", "SNAPSHOT_ABSENT", "POLICY_ABSENT", "SIM_NOT_CALLED"]
    margin: MarginFields | None
    clock_source: Literal["SUPERVISOR_CORRECTED", "SIM_BAR", "TEST_INJECTED"]
    clock_offset_ns: int | None
    prewall_ns: int
    wall_status: Literal["PRE_WALL", "POST_WALL"]
    source_clocks: SourceClocks
    sizing_policy_digest: str
    readiness_policy_digest: str | None
    plan_qty_cap: int | None
    ladder_fraction: Decimal | None
    offhours_qty_cap: int | None
    calibration_status: Literal[
        "ACCEPTED_ROW", "ACCEPTED_NO_ROW", "REJECTED_ROW", "REJECTED", "ABSENT"
    ]
    calibration_sha256: str | None
    expected_calibration_sha256: str | None
    calibrated_stop: CalibratedStop | None
    entry_stop_mode: Literal["SESSION_CAP", "CALIBRATED"]
    negative_evidence: bool
    protection: ProtectionEvidence
    risk_per_trade_pct: Decimal
    max_notional_pct: Decimal
    max_portfolio_notional_pct: Decimal
    sleeve_weight: Decimal
    confidence_weight: Decimal
    cell_notional_cap_pct: Decimal
    qty_cap: int | None
    tier_map_version: str
    session_scale: Decimal
    derate: Decimal
    policy_status: Literal["OK", "ABSENT", "CORRUPT"]
    policy_required: bool
    catalyst_status: Literal["NONE", "OK", "STALE", "INVALID", "POST_WALL"]
    entry_slots_left: int
    slots_required: int
    scan_code_digest: str | None
    release_code_digest: str | None
    digest_mode: Literal["REQUIRED", "RECORDED"]
    confidence_scaled: bool
    symbol_quality_tier: str | None
    confidence_tier: str | None
    historical_edge_tier: str | None
    is_flagship_liquid: bool | None
    opportunity_risk_pct: Decimal | None = None
    paper_confidence_risk_pct: Decimal | None = None
    lot: int = 1


@dataclass(frozen=True, kw_only=True)
class SizingDecision:
    status: Literal["HOLD", "SIZE", "FLOOR"] = "HOLD"
    hold_code: SizerHoldCode | None = None
    hold_reason: str | None = None
    qty: int = 0
    shadow_qty: int | None = None
    shadow_qty_calibrated: int | None = None
    shadow_calibrated_reason: str | None = None
    prices: EntryPrices | None = None
    initial_stop: Decimal | None = None
    loss_price: Decimal | None = None
    notional_price: Decimal | None = None
    exit_bound: Decimal | None = None
    binding_leg: str = "none"
    risk_pct_used: Decimal = ZERO
    notional_pct_used: Decimal = ZERO
    account: str = ""
    symbol: str = ""
    side: str = ""
    session: str = ""
    lot: int = 0
    as_of_ns: int = 0
    expires_at_ns: int = 0
    equity_used: Decimal | None = None
    sizer_version: str = SIZER_VERSION
    tier_map_version: str = TIER_MAP_VERSION
    inputs_sha256: str | None = None
    inputs: SizingInputs | None = None


def _decimal(v: object) -> bool:
    # Bound scale as well as magnitude (including noncanonical zeros). With at most
    # 32 digits per operand the five-factor risk product and equity fit 192 digits.
    if type(v) is not Decimal or not v.is_finite():
        return False
    coefficient = v.as_tuple()
    exp = coefficient.exponent
    return isinstance(exp, int) and -32 <= exp <= 32 and len(coefficient.digits) <= 32


def _pct(v: Decimal, *, positive: bool = False) -> bool:
    return _decimal(v) and (D("1e-6") <= v <= ONE or (not positive and v == ZERO))


def _price(v: Decimal | None) -> bool:
    return v is not None and _decimal(v) and D(".0001") <= v < D("1e6")


def _ns(v: int | None) -> bool:
    return type(v) is int and 0 < v < 2**63


def _fresh(now: int, then: int | None, age: int) -> bool:
    return then is not None and 0 <= now - then <= age


def quote_through_stop_gate(
    *,
    side: risk.Side,
    initial_stop: Decimal,
    bid: Decimal | None,
    ask: Decimal | None,
    quote_as_of_ns: int | None,
    as_of_ns: int,
) -> SubmitHoldCode | None:
    """Pass a NEW quote at send and every re-peg (last included), never the decision quote.

    A hold forbids sending/replacing the remainder. A cancel is not proof of flat.
    """
    if (
        side not in ("LONG", "SHORT")
        or not all(_price(v) for v in (bid, ask, initial_stop))
        or bid is None
        or ask is None
        or bid > ask
        or not _ns(as_of_ns)
        or not _ns(quote_as_of_ns)
        or not _fresh(as_of_ns, quote_as_of_ns, MAX_QUOTE_AGE_NS)
        or (bid <= initial_stop if side == "LONG" else ask >= initial_stop)
    ):
        return "HOLD_QUOTE_THROUGH_STOP"
    return None


@cache
def _schema(cls: type) -> dict:
    return get_type_hints(cls)


def _valid(value: object, schema: object) -> bool:
    """Validate the entire frozen tree before comparisons, arithmetic or serialization."""
    if get_origin(schema) in (UnionType, Union):
        return any(_valid(value, member) for member in get_args(schema))
    if get_origin(schema) is Literal:
        return type(value) is str and value in get_args(schema)
    if type(value) is not schema:
        return False
    if is_dataclass(value) and not isinstance(value, type):
        return all(_valid(getattr(value, k), t) for k, t in _schema(type(value)).items())
    if type(value) is Decimal:
        return _decimal(value)
    if type(value) is int:
        return -(2**63) < value < 2**63
    return type(value) is not str or len(value) <= 1024


def _hash(data: object) -> str:
    return hashlib.sha256(
        json.dumps(data, sort_keys=True, separators=(",", ":"), default=str).encode()
    ).hexdigest()


def sizing_policy_digest(i: SizingInputs) -> str:
    """Bind executable request identity to readiness independently of transient quote data."""
    keys = (
        "account",
        "lane",
        "stage",
        "rth_entry_protection",
        "time_in_force",
        "contingent_leg",
        "repeg_enabled",
        "policy_generation",
        "entry_stop_mode",
        "risk_per_trade_pct",
        "paper_confidence_risk_pct",
        "max_notional_pct",
        "max_portfolio_notional_pct",
        "tier_map_version",
        "offhours_qty_cap",
    )
    return _hash(
        {
            "schema": SIZER_VERSION,
            "executable_mode": i.protection.entry_mode,
            "session": i.signal.session,
            "sleeves": [SLEEVE_POLICY_VERSION, dict(SLEEVE_WEIGHT_POLICY)],
            **{k: getattr(i, k) for k in keys},
        }
    )


def _prices_ok(p: EntryPrices) -> bool:
    return (
        all(_price(v) for v in (p.bid, p.ask, p.ref, p.first_limit, p.hard_limit))
        and all(
            v is None or _price(v)
            for v in (p.desired_stop, p.stop, p.exit_bound, p.price_increment)
        )
        and p.bid <= p.ask
        and p.ref == (p.ask if p.side == "LONG" else p.bid)
        and (p.first_limit <= p.hard_limit if p.side == "LONG" else p.first_limit >= p.hard_limit)
        and all(_pct(v) and v < D(".20") for v in (p.rth_collar_pct, p.session_collar_pct))
        and (p.passive_max_collar_pct is None or _pct(p.passive_max_collar_pct))
        and _pct(p.stop_cap_pct, positive=True)
        and p.stop_cap_pct <= risk.MAX_STOP_LOSS_PCT
        and p.stop_cap_pct % D(".0001") == ZERO
    )


def _structure(i: SizingInputs, p: EntryPrices) -> tuple[SizerHoldCode, str | None] | None:
    s, c, clocks = i.signal, i.calibrated_stop, i.source_clocks
    if (
        not s.symbol.strip()
        or not s.session.strip()
        or s != i.quote
        or (p.side, p.session) != (s.side, s.session)
        or (i.opportunity is not None and i.opportunity != (i.proxy_of or s))
        or (
            i.proxy_of is not None
            and (
                not i.proxy_of.symbol.strip()
                or i.opportunity is None
                or i.proxy_of.session != s.session
                or i.proxy_of.side == s.side
            )
        )
        or (
            c
            and (
                not c.key.symbol.strip()
                or (c.key_kind == "class" and not (i.liquidity_class or "").strip())
                or c.key.symbol != (s.symbol if c.key_kind == "symbol" else i.liquidity_class)
                or c.key.side != s.side
                or c.key.session != s.session
            )
        )
    ):
        return "HOLD_IDENTITY_MISMATCH", None
    if (i.margin is None) == (i.margin_status == "OK") or (
        i.margin_status == "SIM_NOT_CALLED" and i.lane != "SIM"
    ):
        return "HOLD_INPUT_INVALID", "MARGIN_STATUS_INCONSISTENT"
    if any(
        t is not None and t > i.as_of_ns for t in (getattr(clocks, f.name) for f in fields(clocks))
    ):
        return "HOLD_INPUT_INVALID", "SOURCE_CLOCK_AHEAD"
    caps = (i.plan_qty_cap, i.qty_cap, i.offhours_qty_cap)
    if (
        not i.account.strip()
        or not i.decision_id.strip()
        or not i.policy_generation.strip()
        or not _prices_ok(p)
        or not 1 <= i.lot <= 10**7
        or any(v is not None and (not 1 <= v <= 10**7 or v % i.lot) for v in caps)
        or not 0 <= i.entry_slots_left <= 10**7
        or not 1 <= i.slots_required <= 10**7
        or (i.offhours_qty_cap is not None and p.session == "RTH")
        or ((i.negative_evidence or i.calibration_status == "ACCEPTED_NO_ROW") and i.lot != 1)
        or i.tier_map_version != TIER_MAP_VERSION
        or i.symbol_quality_tier not in (T1, T2, T3, None)
        or i.confidence_tier not in (S, A, MICRO, None)
        or (i.confidence_scaled and i.confidence_tier is None)
        or not _ns(i.as_of_ns)
        or not _ns(i.prewall_ns)
        or not all(t is None or _ns(t) for t in (getattr(clocks, f.name) for f in fields(clocks)))
        or i.wall_status != ("PRE_WALL" if i.as_of_ns <= i.prewall_ns else "POST_WALL")
        or i.clock_source
        not in ("TEST_INJECTED", "SIM_BAR" if i.lane == "SIM" else "SUPERVISOR_CORRECTED")
        or (i.clock_source == "SIM_BAR" and i.clock_offset_ns is not None)
        or (i.clock_source == "SUPERVISOR_CORRECTED" and i.clock_offset_ns is None)
        or (clocks.quote_as_of_ns is not None and i.quote_as_of_ns != clocks.quote_as_of_ns)
        or (
            clocks.equity_verified_at_ns is not None
            and i.equity_verified_at_ns != clocks.equity_verified_at_ns
        )
        or (
            clocks.protection_generated_at_ns is not None
            and i.protection.generated_at_ns != clocks.protection_generated_at_ns
        )
        or (
            i.protection.unprotected_shares_count is not None
            and not 0 <= i.protection.unprotected_shares_count <= 10**7
        )
        or not all(
            _pct(v) for v in (i.sleeve_weight, i.confidence_weight, i.derate, i.session_scale)
        )
        or not all(
            _pct(v, positive=True)
            for v in (
                i.max_notional_pct,
                i.cell_notional_cap_pct,
                i.risk_per_trade_pct,
                i.max_portfolio_notional_pct,
            )
        )
        or i.risk_per_trade_pct > risk.DAILY_DRAWDOWN_BREAKER_PCT
        or (i.ladder_fraction is not None and not _pct(i.ladder_fraction, positive=True))
        or (i.opportunity_risk_pct is not None and not _pct(i.opportunity_risk_pct, positive=True))
        or (
            i.paper_confidence_risk_pct is not None
            and (
                i.lane != "PAPER"
                or not _pct(i.paper_confidence_risk_pct, positive=True)
                or i.paper_confidence_risk_pct > risk.DAILY_DRAWDOWN_BREAKER_PCT
            )
        )
        or (
            c
            and (not _pct(c.distance_pct, positive=True) or c.distance_pct > risk.MAX_STOP_LOSS_PCT)
        )
        or not ZERO <= i.open_gross_notional <= D("1e13")
        or (
            i.margin
            and (
                i.margin.session != p.session
                or not all(
                    ZERO <= v <= D("1e13")
                    for v in (
                        i.margin.existing_symbol_notional_usd,
                        i.margin.max_affordable_notional_usd,
                    )
                )
            )
        )
        or (i.equity is not None and i.equity > ZERO and not ONE <= i.equity < D("1e12"))
    ):
        return "HOLD_INPUT_INVALID", None
    cp = i.calibrated_prices
    if cp and (
        not _prices_ok(cp)
        or replace(
            cp,
            desired_stop=p.desired_stop,
            stop=p.stop,
            exit_bound=p.exit_bound,
            collapsed=p.collapsed,
        )
        != p
    ):
        return "HOLD_INPUT_INVALID", None
    if p.session == "RTH":
        ioc = i.rth_entry_protection == "IOC_HARNESS_STOP"
        if (
            i.time_in_force != ("IOC" if ioc else "GTC")
            or i.contingent_leg == ioc
            or (
                ioc
                and (
                    p.first_limit != p.hard_limit
                    or i.repeg_enabled
                    or p.passive_max_collar_pct is not None
                )
            )
        ):
            return "HOLD_INPUT_INVALID", None
    elif i.time_in_force != "DAY" or i.contingent_leg:
        return "HOLD_INPUT_INVALID", None
    return None


def _numbers(
    i: SizingInputs, p: EntryPrices, eq: Decimal, floor: bool, base: SizingDecision
) -> SizingDecision:
    stop, x, hard = p.stop, p.exit_bound, p.hard_limit

    def hold(code: SizerHoldCode) -> SizingDecision:
        return replace(base, hold_code=code)

    if p.collapsed or stop is None or x is None:
        return hold("HOLD_STOP_UNREPRESENTABLE")
    long = p.side == "LONG"
    anchor = min(p.first_limit, p.bid) if long else max(p.first_limit, p.ask)
    tick = p.price_increment or risk.tick_size_for(anchor)
    distance = anchor - stop if long else stop - anchor
    if (
        distance < max(2 * tick, anchor * D(".0005"))
        or abs(hard - stop) > hard * p.stop_cap_pct
        or (
            p.desired_stop is not None
            and (p.desired_stop >= anchor if long else p.desired_stop <= anchor)
        )
    ):
        return hold("HOLD_STOP_UNREPRESENTABLE")
    if p.desired_stop is not None:
        desired_q = risk.quantize_rule_612(p.desired_stop, side=p.side)
        desired_distance = anchor - desired_q if long else desired_q - anchor
        if desired_distance < max(2 * tick, anchor * D(".0005"), abs(p.desired_stop - anchor) / 2):
            return hold("HOLD_STOP_UNREPRESENTABLE")
    closing_side: risk.Side = "SHORT" if long else "LONG"
    modeled = risk.quantize_rule_612(
        max(risk.TICK_SUB_DOLLAR, stop * (ONE + (-1 if long else 1) * 3 * MAX_SUPERVISED_COLLAR)),
        side=closing_side,
        is_stop=False,
    )
    if modeled != x:
        return hold("HOLD_INPUT_INVALID")
    nprice = hard if long else stop
    r = (
        i.risk_per_trade_pct
        if i.opportunity_risk_pct is None
        else min(i.opportunity_risk_pct, risk.DAILY_DRAWDOWN_BREAKER_PCT)
    )
    if i.paper_confidence_risk_pct is not None:
        r = i.paper_confidence_risk_pct  # PAPER's last assignment, after opportunity risk.
    n = min(i.cell_notional_cap_pct, i.max_notional_pct)
    cap = i.qty_cap
    if i.confidence_scaled and i.confidence_tier is not None:
        cell = tier_caps(
            i.confidence_tier,
            i.symbol_quality_tier,
            i.historical_edge_tier,
            i.is_flagship_liquid,
            i.risk_per_trade_pct,
            n,
        )
        if cell is None:
            return hold("HOLD_INPUT_INVALID")
        r, n = min(r, cell[0]), cell[1]
        if cell[2] is not None:
            cap = 1
    if i.lane == "LIVE" and i.symbol_quality_tier == T3:
        cap = 1
    scale = i.session_scale * i.derate
    rp = r * scale * (ONE if floor else i.confidence_weight * i.sleeve_weight)
    np = n * scale
    if not rp or not np:
        return hold("HOLD_DERATED_TO_ZERO")
    if not i.exposure_verified:
        return hold("HOLD_EXPOSURE_UNVERIFIED")
    # Subtract dollars exactly BEFORE dividing. Never subtract a rounded gross/equity.
    room = eq * i.max_portfolio_notional_pct - i.open_gross_notional
    if room <= ZERO:
        return hold("HOLD_PORTFOLIO_CAP")
    try:
        q = risk.size_position_by_risk(
            equity=eq, entry_price=hard, stop_price=x, risk_per_trade_pct=rp, max_notional_pct=np
        )
        leg = "risk" if rp * hard <= np * abs(hard - x) else "notional"
        if not long:
            q2 = risk.size_position_by_risk(
                equity=eq,
                entry_price=stop,
                stop_price=hard,
                risk_per_trade_pct=ONE,
                max_notional_pct=np,
            )
            if q2 < q:
                q, leg = q2, "notional_at_stop"
    except (ValueError, ArithmeticError):
        return hold("HOLD_INPUT_INVALID")
    if room < eq * np:
        np = room / eq
        portfolio_qty = int(room // nprice)
        if portfolio_qty < q:
            q, leg = portfolio_qty, "portfolio"
    if i.plan_qty_cap is not None and i.plan_qty_cap < q:
        q, leg = i.plan_qty_cap, "plan_qty"
    if i.ladder_fraction is not None:
        q, leg = int(q * i.ladder_fraction), "ladder_fraction"
    if cap is not None and cap < q:
        q, leg = cap, "qty_cap"
    if i.offhours_qty_cap is not None and i.offhours_qty_cap < q:
        q, leg = i.offhours_qty_cap, "offhours_qty_cap"
    if i.margin is not None:
        remaining = max(
            ZERO, i.margin.max_affordable_notional_usd - i.margin.existing_symbol_notional_usd
        )
        affordable = int(remaining // nprice)
        if affordable < q:
            q, leg = affordable, "buying_power"
    q = q // i.lot * i.lot
    if floor:
        q, leg = min(1, q), "floor"
    if q > 10**7:
        return hold("HOLD_INPUT_INVALID")
    return replace(
        base,
        status=("FLOOR" if floor else "SIZE") if q else "HOLD",
        hold_code=None if q else "HOLD_ZERO_SHARES",
        qty=q,
        shadow_qty=q or None,
        initial_stop=stop,
        loss_price=hard,
        notional_price=nprice,
        exit_bound=x,
        binding_leg=leg,
        risk_pct_used=rp,
        notional_pct_used=np,
    )


def _admission(i: SizingInputs, p: EntryPrices) -> tuple[SizerHoldCode, str | None] | None:
    c, now = i.source_clocks, i.as_of_ns
    if c.quote_as_of_ns is None or i.quote_as_of_ns is None:
        return "HOLD_STALE_OR_MISSING_QUOTE", "QUOTE_TS_ABSENT"
    if not _fresh(now, c.quote_as_of_ns, MAX_QUOTE_AGE_NS):
        return "HOLD_STALE_OR_MISSING_QUOTE", None
    sim = i.lane == "SIM"
    if not _fresh(now, c.equity_verified_at_ns, MAX_EQUITY_AGE_NS) or i.equity_source != (
        "SIM_ACCOUNT" if sim else "BROKER_ACCOUNT"
    ):
        return "HOLD_EQUITY_UNVERIFIED", None
    if p.session not in ("RTH", "PRE_MARKET", "AFTER_HOURS", "OVERNIGHT"):
        return "HOLD_SESSION_UNKNOWN_OR_CLOSED", None
    protection = i.protection
    if (sim and protection != SIM_PROTECTION) or (
        not sim
        and (
            protection.complete is not True
            or protection.all_shares_protected is not True
            or protection.unprotected_shares_count != 0
            or protection.entry_mode
            != (i.rth_entry_protection if p.session == "RTH" else "SUPERVISED_FLOOR")
            or not _fresh(now, c.protection_generated_at_ns, MAX_COVERAGE_AGE_NS)
        )
    ):
        return "HOLD_PROTECTION_UNVERIFIED", None
    if i.policy_status == "CORRUPT" or (
        (i.policy_required or i.lane == "LIVE")
        and (i.policy_status != "OK" or (not sim and c.policy_read_at_ns is None))
    ):
        return "HOLD_POLICY", None
    if i.catalyst_status not in ("OK", "NONE") or (
        i.catalyst_status == "OK"
        and (
            i.wall_status == "POST_WALL"
            or not _fresh(now, c.catalyst_received_ns, CATALYST_MAX_AGE_NS)
        )
    ):
        return "HOLD_CATALYST", None
    if not sim:
        if i.margin_status != "OK":
            return "HOLD_EXPOSURE_UNVERIFIED", (
                "MARGIN_SNAPSHOT_ABSENT"
                if i.margin_status == "SNAPSHOT_ABSENT"
                else "ASSET_POLICY_ABSENT"
            )
        if not all(
            _fresh(now, t, MAX_EQUITY_AGE_NS)
            for t in (c.exposure_read_at_ns, c.margin_snapshot_at_ns)
        ):
            return "HOLD_EXPOSURE_UNVERIFIED", None
    if i.digest_mode == "REQUIRED" and (
        not _digest(i.scan_code_digest) or i.scan_code_digest != i.release_code_digest
    ):
        return "HOLD_DIGEST_MISMATCH", None
    row = i.calibration_status == "ACCEPTED_ROW"
    if (
        i.calibration_status not in ("ACCEPTED_ROW", "ACCEPTED_NO_ROW")
        or row != (i.calibrated_stop is not None)
        or row != (i.calibrated_prices is not None)
        or not _digest(i.calibration_sha256)
        or i.calibration_sha256 != i.expected_calibration_sha256
        or (
            row
            and i.entry_stop_mode == "CALIBRATED"
            and (c.calibration_fit_end_ns is None or c.calibration_fit_end_ns > i.prewall_ns)
        )
    ):
        return "HOLD_CALIBRATION_UNACCEPTED", None
    if i.sizing_policy_digest != sizing_policy_digest(i) or (
        (i.cell_readiness == "READY" or i.stage == "AUTOMATIC_SIZING")
        and i.readiness_policy_digest != i.sizing_policy_digest
    ):
        return "HOLD_SIZER_READINESS_UNAVAILABLE", "POLICY_DIGEST_MISMATCH"
    if i.stage == "AUTOMATIC_SIZING" and i.cell_readiness != "READY":
        return "HOLD_SIZER_READINESS_UNAVAILABLE", None
    return None


def _digest(v: str | None) -> bool:
    return v is not None and len(v) == 64 and all(ch in "0123456789abcdef" for ch in v)


def size_entry(inputs: SizingInputs) -> SizingDecision:
    """Compute once from frozen inputs. Replays revalidate executable mode and readiness.

    Exact monetary bounds: at most 32 coefficient digits / 32 fractional places;
    256 digits covers every finite product. ROUND_FLOOR on positive quotients
    cannot round a sub-integer budget UP across an integer boundary. The portfolio
    clamp uses exact dollar room, not a rounded percentage round trip.
    """
    i = inputs
    if type(i) is SizingInputs and (i.signal is None or i.quote is None):
        return SizingDecision(hold_code="HOLD_IDENTITY_MISMATCH")
    if not _valid(i, SizingInputs):
        return SizingDecision(hold_code="HOLD_INPUT_INVALID")
    p = i.prices
    if p is None:
        return SizingDecision(hold_code="HOLD_STALE_OR_MISSING_QUOTE", hold_reason="PRICES_ABSENT")
    with localcontext(Context(prec=256, rounding=ROUND_FLOOR)):
        issue = _structure(i, p)
        if issue:
            return SizingDecision(hold_code=issue[0], hold_reason=issue[1])
        base = SizingDecision(
            inputs=i,
            inputs_sha256=_hash(asdict(i)),
            prices=p,
            account=i.account,
            symbol=i.signal.symbol,
            side=p.side,
            session=p.session,
            lot=i.lot,
            as_of_ns=i.as_of_ns,
            expires_at_ns=(
                i.quote_as_of_ns + MAX_QUOTE_AGE_NS if i.quote_as_of_ns is not None else 0
            ),
            equity_used=i.equity,
        )
        if i.equity is None or i.equity <= ZERO:
            return replace(base, hold_code="HOLD_EQUITY_UNVERIFIED")
        floor = i.negative_evidence or i.calibration_status == "ACCEPTED_NO_ROW"
        cp = i.calibrated_prices
        chosen = cp if i.entry_stop_mode == "CALIBRATED" and not floor and cp is not None else p
        result = _numbers(i, chosen, i.equity, floor, replace(base, prices=chosen))
        fit = i.source_clocks.calibration_fit_end_ns
        reason = (
            "NO_ACCEPTED_ROW"
            if i.calibration_status != "ACCEPTED_ROW" or cp is None
            else "CALIBRATION_FIT_END_ABSENT"
            if fit is None
            else "CALIBRATION_FIT_AFTER_WALL"
            if fit > i.prewall_ns
            else None
        )
        shadow = None
        if reason is None and cp is not None:
            shadow = (
                result if cp == chosen and not floor else _numbers(i, cp, i.equity, False, base)
            ).shadow_qty
        result = replace(result, shadow_qty_calibrated=shadow, shadow_calibrated_reason=reason)
        admission = _admission(i, p)
        if admission:
            return replace(
                result, status="HOLD", qty=0, hold_code=admission[0], hold_reason=admission[1]
            )
        if result.status != "HOLD" and (
            i.entry_slots_left < i.slots_required
            or (i.lane != "SIM" and i.source_clocks.slots_read_at_ns is None)
        ):
            return replace(result, status="HOLD", qty=0, hold_code="HOLD_RATE_BUDGET")
        return result


@dataclass(frozen=True)
class EntryRequestIdentity:
    """Serializable journal header, not an order or authority to retry after restart."""

    schema: str
    decision_id: str
    inputs_sha256: str
    policy_sha256: str
    policy_generation: str
    lane: str
    session: str
    protection_mode: str
    time_in_force: str
    contingent_leg: bool
    repeg_enabled: bool
    first_limit: str
    hard_limit: str
    initial_stop: str
    qty: int


def request_identity(decision: SizingDecision) -> EntryRequestIdentity | None:
    i, p = decision.inputs, decision.prices
    if (
        decision.status == "HOLD"
        or i is None
        or p is None
        or decision.initial_stop is None
        or decision.inputs_sha256 is None
    ):
        return None
    return EntryRequestIdentity(
        "tier0.entry-request.v1",
        i.decision_id,
        decision.inputs_sha256,
        i.sizing_policy_digest,
        i.policy_generation,
        i.lane,
        p.session,
        i.protection.entry_mode,
        i.time_in_force,
        i.contingent_leg,
        i.repeg_enabled,
        str(p.first_limit),
        str(p.hard_limit),
        str(decision.initial_stop),
        decision.qty,
    )


def replay_matches(
    record: EntryRequestIdentity, inputs: SizingInputs, *, current_policy_digest: str
) -> bool:
    """Offline identity check only; reject stale policy, invalid IOC or any changed input."""
    return (
        type(record) is EntryRequestIdentity
        and current_policy_digest == record.policy_sha256
        and request_identity(size_entry(inputs)) == record
    )
