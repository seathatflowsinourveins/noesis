"""Decision-only witnesses. No orders, fills, coverage reconciliation or replacement IO."""

import ast
import inspect
import json
from dataclasses import asdict, replace
from decimal import Decimal as D
from decimal import localcontext
from fractions import Fraction as F
from itertools import product
from typing import Any, get_args

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from tier0_sota import engine, risk
from tier0_sota import sizing as z
from tier0_sota.conviction import MarginAffordabilityDecision
from tier0_sota.live.paper_farm import resolve_dynamic_confidence_sizing

NOW = 1_800_000_000_000_000_000
HASH = "c" * 64
SESSIONS = ("RTH", "PRE_MARKET", "AFTER_HOURS", "OVERNIGHT")


def prices(side: risk.Side = "LONG", session="RTH", desired=None, passive=False, ref=D(100)):
    long = side == "LONG"
    bid, ask = ref - D(".02"), ref + D(".02")
    collar = {"RTH": D(".0005"), "OVERNIGHT": D(".005")}.get(session, D(".0035"))
    cap = {"RTH": D(".02"), "OVERNIGHT": D(".01")}.get(session, D(".015"))
    ref = ask if long else bid
    hard = engine.compute_collared_entry_limit_price(ref, side, collar)
    first = (bid if long else ask) if passive else hard
    stop = (max if long else min)(
        risk.compute_capped_stop_price(
            px, side, max_loss_pct=cap, desired_stop=desired if px == first else None
        )
        for px in (first, ref, hard)
    )
    return z.EntryPrices(
        side,
        session,
        ref,
        bid,
        ask,
        first,
        hard,
        D(".0005"),
        collar,
        D(".0001") if passive else None,
        None,
        cap,
        desired,
        stop,
        engine.compute_collared_limit_price(stop, side, D(".015")),
        False,
    )


def seal(i):
    digest = z.sizing_policy_digest(i)
    return replace(i, sizing_policy_digest=digest, readiness_policy_digest=digest)


def case(side: risk.Side = "LONG", session="RTH", *, lane="LIVE", p=None, cp=None, **kwargs):
    p = p or prices(side, session)
    cp = cp or p
    sig = z.Identity("AAA", side, session)
    sim = lane == "SIM"
    clocks = z.SourceClocks(
        NOW,
        NOW,
        None if sim else NOW,
        None if sim else NOW,
        None if sim else NOW,
        NOW - 100,
        None,
        None,
        None if sim else NOW,
        None if sim else NOW,
    )
    i = z.SizingInputs(
        decision_id="one",
        kind="ENTRY",
        as_of_ns=NOW,
        account="test",
        lane=lane,
        stage="AUTOMATIC_SIZING",
        cell_readiness="READY",
        time_in_force="GTC" if session == "RTH" else "DAY",
        contingent_leg=session == "RTH",
        repeg_enabled=p.first_limit != p.hard_limit,
        policy_generation="generation-1",
        signal=sig,
        quote=sig,
        opportunity=sig,
        proxy_of=None,
        liquidity_class=None,
        prices=p,
        calibrated_prices=cp,
        quote_as_of_ns=NOW,
        equity=D(100000),
        equity_verified_at_ns=NOW,
        equity_source="SIM_ACCOUNT" if sim else "BROKER_ACCOUNT",
        open_gross_notional=D(0),
        exposure_verified=True,
        margin_status="SIM_NOT_CALLED" if sim else "OK",
        margin=None if sim else z.MarginFields(session, D("1000000"), D(0), "OK"),
        clock_source="SIM_BAR" if sim else "SUPERVISOR_CORRECTED",
        clock_offset_ns=None if sim else 0,
        prewall_ns=NOW - 1,
        wall_status="POST_WALL",
        source_clocks=clocks,
        sizing_policy_digest="",
        readiness_policy_digest=None,
        plan_qty_cap=None,
        ladder_fraction=None,
        offhours_qty_cap=None,
        calibration_status="ACCEPTED_ROW",
        calibration_sha256=HASH,
        expected_calibration_sha256=HASH,
        calibrated_stop=z.CalibratedStop(sig, "symbol", D(".01")),
        entry_stop_mode="SESSION_CAP",
        negative_evidence=False,
        protection=z.SIM_PROTECTION
        if sim
        else z.ProtectionEvidence(
            True, True, 0, NOW, "BROKER_OTO" if session == "RTH" else "SUPERVISED_FLOOR"
        ),
        risk_per_trade_pct=D(".005"),
        max_notional_pct=D(".2"),
        max_portfolio_notional_pct=D(".60"),
        sleeve_weight=D(1),
        confidence_weight=D(1),
        cell_notional_cap_pct=D(".2"),
        qty_cap=None,
        tier_map_version=z.TIER_MAP_VERSION,
        session_scale=D({"RTH": "1", "OVERNIGHT": ".35"}.get(session, ".6")),
        derate=D(1),
        policy_status="OK",
        policy_required=not sim,
        catalyst_status="NONE",
        entry_slots_left=20,
        slots_required=1,
        scan_code_digest=HASH,
        release_code_digest=HASH,
        digest_mode="REQUIRED",
        confidence_scaled=False,
        symbol_quality_tier=None,
        confidence_tier=None,
        historical_edge_tier=None,
        is_flagship_liquid=None,
    )
    return seal(replace(i, **kwargs))


def short_case(**kw):
    # Choose a hard limit at which the stated 101.95 stop fits the exact 2% cap.
    # The scratch probe's 99.95 -> 101.95 exceeds that cap (2 > 1.999).
    p = replace(
        prices("SHORT"),
        bid=D("100.04"),
        ask=D("100.06"),
        ref=D("100.04"),
        first_limit=D("100.10"),
        hard_limit=D("99.99"),
        stop=D("101.95"),
        exit_bound=D("103.47"),
    )
    return case("SHORT", p=p, **kw)


def test_short_fill_above_quote_bounded_by_stop_notional():
    d = z.size_entry(short_case(risk_per_trade_pct=D(".015")))
    assert (d.qty, d.binding_leg, d.notional_price) == (196, "notional_at_stop", D("101.95"))
    assert d.qty * D("101.94") == D("19980.24") < 20000 < 199 * D(101)
    assert 141 * (D("304.50") - 300) == D("634.50") > 500  # through fill: NOT an I1 witness


@pytest.mark.parametrize(("session", "count"), tuple(zip(SESSIONS, (57, 40, 40, 28), strict=True)))
def test_fixed_trigger_probe(session, count):
    assert z.size_entry(case(session=session, risk_per_trade_pct=D(".002"))).qty == count


def test_short_notional_ceiling_falls_but_integer_qty_may_not():
    p = replace(
        prices("SHORT"),
        bid=D(100),
        ref=D(100),
        first_limit=D(100),
        hard_limit=D(100),
        stop=D("100.10"),
        exit_bound=D("101.60"),
    )
    i = case("SHORT", p=p, equity=D(1000), risk_per_trade_pct=D(".01"), max_notional_pct=D(".1998"))
    assert z.size_entry(i).qty == int(D("199.8") / 100) == 1


def test_session_scale_lowers_both_budgets():
    a, b = (z.size_entry(case(session_scale=s)) for s in (D(1), D(".35")))
    assert (b.risk_pct_used, b.notional_pct_used) == (
        D(".35") * a.risk_pct_used,
        D(".35") * a.notional_pct_used,
    )
    assert 0 < b.qty < a.qty


def test_tier_map_equals_resolve_dynamic_confidence_sizing():
    n = 0
    for tier, quality, edge, flag, risk_bound, notional in product(
        (z.S, z.A, z.MICRO),
        (z.T1, z.T2, z.T3, None),
        ("UNMAPPED", "MAPPED"),
        (True, False, None),
        (".0050", ".0040", ".0025"),
        (".20", ".10"),
    ):
        env = {
            "TIER0_LIVE_DYNAMIC_CONFIDENCE_SIZING_ENABLED": "true",
            "TIER0_LIVE_RISK_PER_TRADE_PCT": risk_bound,
            "TIER0_LIVE_MAX_NOTIONAL_PCT": notional,
        }
        actual = resolve_dynamic_confidence_sizing(
            {
                "admitted": True,
                "decisive_confidence_score": 85,
                "confidence_tier": tier,
                "symbol_quality_tier": quality,
                "historical_edge_tier": edge,
                "is_flagship_liquid": flag,
            },
            environment="LIVE",
            lane_profile={},
            equity=D(100000),
            env=env,
        )
        assert z.tier_caps(tier, quality, edge, flag, D(risk_bound), D(notional)) == (
            actual["risk_per_trade_pct"],
            actual["max_notional_pct"],
            actual["qty_cap"],
        )
        n += 1
    assert n == 432
    assert z.tier_caps(z.S, z.T2, None, False, D(".005"), D(".2")) == (D(".003"), D(".06"), None)
    assert (
        z.size_entry(case(confidence_scaled=True, confidence_tier="UNKNOWN")).hold_code
        == "HOLD_INPUT_INVALID"
    )


def test_qty_cap_live_t3_explicit_vs_absent_tier():
    for scaled, tier in product((False, True), (None, z.T3)):
        want_one = scaled or tier == z.T3
        d = z.size_entry(
            case(
                confidence_scaled=scaled,
                confidence_tier=z.S if scaled else None,
                symbol_quality_tier=tier,
            )
        )
        assert d.qty > 0 and (d.qty == 1) == want_one
    assert (
        z.size_entry(case(lane="PAPER", risk_per_trade_pct=D(".016"))).hold_code
        == "HOLD_INPUT_INVALID"
    )
    assert (
        z.size_entry(case(opportunity_risk_pct=D(".2"))).risk_pct_used
        == risk.DAILY_DRAWDOWN_BREAKER_PCT
    )
    assert z.size_entry(
        case(lane="PAPER", opportunity_risk_pct=D(".04"), paper_confidence_risk_pct=D(".001"))
    ).risk_pct_used == D(".001")
    assert (
        z.size_entry(
            case(lane="PAPER", opportunity_risk_pct=D(".04"), paper_confidence_risk_pct=D(".016"))
        ).hold_code
        == "HOLD_INPUT_INVALID"
    )


def test_exact_monetary_boundaries_independent_of_context():
    p = replace(prices(), hard_limit=D(100), first_limit=D(100))
    for eq, expected in [("999.9999999999999999999999999999", 0), ("1000", 1)]:
        i = case(p=p, equity=D(eq), max_notional_pct=D(".1"), risk_per_trade_pct=D(".015"))
        with localcontext() as ctx:
            ctx.prec = 4
            d = z.size_entry(i)
        assert d.qty == F(eq) * F(".1") // 100 == expected
    i = case(
        p=p,
        equity=D(1000),
        max_portfolio_notional_pct=D(".1"),
        open_gross_notional=D("1e-32"),
        risk_per_trade_pct=D(".015"),
    )
    assert z.size_entry(i).hold_code == "HOLD_ZERO_SHARES"
    assert z.size_entry(case(open_gross_notional=D("1e-1000025"))).hold_code == "HOLD_INPUT_INVALID"


@st.composite
def decisions(draw):
    side = draw(st.sampled_from(("LONG", "SHORT")))
    session = draw(st.sampled_from(SESSIONS))
    p = prices(side, session, passive=True, ref=D(draw(st.integers(50, 800))))
    lot = draw(st.sampled_from((1, 2, 5)))
    return case(
        side,
        session,
        p=p,
        lot=lot,
        equity=D(draw(st.integers(10000, 999999))),
        plan_qty_cap=draw(st.sampled_from((None, lot * 30))),
        qty_cap=draw(st.sampled_from((None, lot * 10))),
        ladder_fraction=draw(st.sampled_from((None, D(".75"), D(".5")))),
        derate=draw(st.sampled_from((D(".5"), D(1)))),
        confidence_weight=draw(st.sampled_from((D(".75"), D(1)))),
        cell_notional_cap_pct=draw(st.sampled_from((D(".05"), D(".2")))),
        offhours_qty_cap=None if session == "RTH" else draw(st.sampled_from((None, lot * 3))),
        margin=z.MarginFields(session, D(draw(st.integers(8000, 100000))), D(100), "OK"),
    )


def oracle(i):
    """I0 in exact rationals, independent of Decimal context, kernel and decision fields."""
    p = i.prices
    long = p.side == "LONG"
    hard, stop, eq = map(F, (p.hard_limit, p.stop, i.equity))
    raw = stop * (1 + (-1 if long else 1) * F(".015"))
    tick = F(".01") if raw >= 1 else F(".0001")
    x = (-(-raw // tick) if long else raw // tick) * tick
    nprice = hard if long else stop
    floor = i.negative_evidence or i.calibration_status == "ACCEPTED_NO_ROW"
    scale = F(i.session_scale) * F(i.derate)
    rp = (
        F(i.risk_per_trade_pct)
        * scale
        * (1 if floor else F(i.sleeve_weight) * F(i.confidence_weight))
    )
    np = min(
        F(min(i.max_notional_pct, i.cell_notional_cap_pct)) * scale,
        F(i.max_portfolio_notional_pct) - F(i.open_gross_notional) / eq,
    )
    qty = min(eq * rp // abs(hard - x), eq * np // nprice)
    if i.plan_qty_cap is not None:
        qty = min(qty, i.plan_qty_cap)
    qty = int(qty * F(i.ladder_fraction or 1))
    margin = i.margin
    for cap in (
        i.qty_cap,
        i.offhours_qty_cap,
        None
        if margin is None
        else max(0, F(margin.max_affordable_notional_usd) - F(margin.existing_symbol_notional_usd))
        // nprice,
    ):
        if cap is not None:
            qty = min(qty, cap)
    qty = qty // i.lot * i.lot
    return rp, np, x, nprice, min(1, qty) if floor else qty


def assert_oracle(i, observed):
    assert observed == oracle(i)


@given(decisions())
@settings(max_examples=150, deadline=None, derandomize=True)
def test_exact_oracle_i0_i1_i2_i4_i5_i6_i7(i):
    d = z.size_entry(i)
    assert_oracle(i, (d.risk_pct_used, d.notional_pct_used, d.exit_bound, d.notional_price, d.qty))
    p = i.prices
    hard, stop, first = map(F, (p.hard_limit, p.stop, p.first_limit))
    long = p.side == "LONG"
    anchor = min(first, F(p.bid)) if long else max(first, F(p.ask))
    assert d.qty % i.lot == 0
    assert stop < anchor <= first <= hard if long else stop > anchor >= first >= hard
    assert abs(anchor - stop) >= max(F(".02"), anchor * F(".0005"))
    assert abs(hard - stop) <= hard * F(p.stop_cap_pct)
    # At each of four modelled working prices, include the non-through endpoints.
    for step in range(4):
        limit = first + (hard - first) * step / 3
        for fill in (limit, stop + (F(".01") if long else -F(".01"))):
            for collar in (
                D(0),
                D(".0035"),
                D(".0070"),
                D(".0105"),
                D(".005"),
                D(".010"),
                D(".015"),
            ):
                exit_px = engine.compute_collared_limit_price(p.stop, p.side, collar)
                assert d.qty * abs(fill - F(exit_px)) <= F(i.equity) * F(d.risk_pct_used)
            assert d.qty * fill <= F(i.equity) * F(d.notional_pct_used)


MUTANTS = (
    "risk_double",
    "no_session",
    "no_derate",
    "no_opportunity",
    "no_cell",
    "trigger",
    "lot_first",
    "short_at_quote",
    "exit_1x",
    "fraction_on_risk",
    "bp_first",
    "entry_session_x",
    "fraction_before_plan",
    "bp_before_cap",
)


def mutated(i, m):
    """Run planted variants of the two-kernel composition, NOT the rational oracle."""
    p = i.prices
    fraction = i.ladder_fraction or D(1)
    scale = (D(1) if m == "no_session" else i.session_scale) * (
        D(1) if m == "no_derate" else i.derate
    )
    rp = (
        i.risk_per_trade_pct
        * scale
        * (D(1) if m == "no_opportunity" else i.sleeve_weight * i.confidence_weight)
    )
    rp *= 2 if m == "risk_double" else fraction if m == "fraction_on_risk" else 1
    np = (
        i.max_notional_pct if m == "no_cell" else min(i.max_notional_pct, i.cell_notional_cap_pct)
    ) * scale
    n = (
        p.hard_limit
        if p.side == "LONG"
        else max(p.ask, p.first_limit)
        if m == "short_at_quote"
        else p.stop
    )
    collar = (
        D(".005")
        if m == "exit_1x"
        else p.session_collar_pct * 3
        if m == "entry_session_x"
        else D(".015")
    )
    x = p.stop if m == "trigger" else engine.compute_collared_limit_price(p.stop, p.side, collar)
    qty = risk.size_position_by_risk(
        equity=i.equity,
        entry_price=p.hard_limit,
        stop_price=x,
        risk_per_trade_pct=rp,
        max_notional_pct=np,
    )
    qty = min(qty, int(i.equity * np / n))
    if m == "fraction_before_plan":
        qty = int(qty * fraction)
    if i.plan_qty_cap is not None:
        qty = min(qty, i.plan_qty_cap)
    if m not in ("fraction_before_plan", "fraction_on_risk"):
        qty = int(qty * fraction)
    if m == "lot_first":
        qty = qty // i.lot * i.lot
    bp = int(
        (i.margin.max_affordable_notional_usd - i.margin.existing_symbol_notional_usd)
        / (p.first_limit if m == "bp_first" else n)
    )
    if m == "bp_before_cap":
        qty = min(qty, bp)
    if i.qty_cap is not None:
        qty = min(qty, i.qty_cap)
    if i.offhours_qty_cap is not None:
        qty = min(qty, i.offhours_qty_cap)
    if m != "bp_before_cap":
        qty = min(qty, bp)
    if m != "lot_first":
        qty = qty // i.lot * i.lot
    return rp, np, x, n, qty


@st.composite
def margin_binding_decisions(draw):
    k = draw(st.integers(2, 60))
    existing = D(draw(st.integers(0, 1000)))
    i = short_case(risk_per_trade_pct=D(".015"))
    return replace(
        i, margin=z.MarginFields("RTH", existing + i.prices.first_limit * k, existing, "OK")
    )


@given(margin_binding_decisions())
@settings(max_examples=30, deadline=None, derandomize=True)
def test_oracle_catches_each_mutant(bp_case):
    grid = (
        case(
            session="PRE_MARKET",
            derate=D(".7"),
            confidence_weight=D(".8"),
            cell_notional_cap_pct=D(".08"),
        ),
        case(plan_qty_cap=40, ladder_fraction=D(".5")),
        short_case(risk_per_trade_pct=D(".015")),
        replace(bp_case, lot=5, qty_cap=100, margin=z.MarginFields("RTH", D(1150), D(0), "OK")),
        bp_case,
    )
    caught = set()
    for i in grid:
        d = z.size_entry(i)
        assert_oracle(
            i, (d.risk_pct_used, d.notional_pct_used, d.exit_bound, d.notional_price, d.qty)
        )
        for mutant in MUTANTS:
            if mutant == "bp_first" and i is not bp_case:
                continue
            if mutated(i, mutant) != oracle(i):
                caught.add(mutant)
            if mutant == "bp_before_cap":
                assert_oracle(i, mutated(i, mutant))  # min(cap, bp) commutes, unlike floors
    assert len(caught) == 13 and set(MUTANTS) - caught == {"bp_before_cap"}


@pytest.mark.parametrize(
    "name",
    (
        "equity",
        "open_gross_notional",
        "risk_per_trade_pct",
        "derate",
        "session_scale",
        "sleeve_weight",
        "ladder_fraction",
        "price_increment",
        "stop",
        "bid",
        "ask",
        "exit_bound",
        "max_affordable_notional_usd",
        "existing_symbol_notional_usd",
    ),
)
@given(
    st.sampled_from(
        (
            "NaN",
            "sNaN",
            "Infinity",
            "-Infinity",
            "1e999999",
            "1e-1000000",
            "-1",
            "0E-999999",
            "1e-1000025",
        )
    )
)
@settings(deadline=None, derandomize=True)
def test_never_raises_on_adversarial_decimals(name, bad):
    i = case()
    value = D(bad)
    if hasattr(i.prices, name):
        i = replace(i, prices=replace(i.prices, **{name: value}))
    elif hasattr(i.margin, name):
        i = replace(i, margin=replace(i.margin, **{name: value}))
    else:
        i = replace(i, **{name: value})
    result = z.size_entry(i)
    assert result.status == "HOLD" and result.qty == 0
    assert result.hold_code in ("HOLD_INPUT_INVALID", "HOLD_EQUITY_UNVERIFIED")


def test_size_floor_hold_each_reached():
    i = case()
    fixtures = {
        "HOLD_IDENTITY_MISMATCH": replace(i, quote=replace(i.quote, symbol="DIFFERENT")),
        "HOLD_INPUT_INVALID": replace(i, qty_cap=True),
        "HOLD_EQUITY_UNVERIFIED": replace(i, equity=D(0)),
        "HOLD_STALE_OR_MISSING_QUOTE": replace(
            i, quote_as_of_ns=None, source_clocks=replace(i.source_clocks, quote_as_of_ns=None)
        ),
        "HOLD_SESSION_UNKNOWN_OR_CLOSED": case(session="CLOSED"),
        "HOLD_PROTECTION_UNVERIFIED": replace(
            i,
            protection=z.SIM_PROTECTION,
            source_clocks=replace(i.source_clocks, protection_generated_at_ns=None),
        ),
        "HOLD_POLICY": replace(i, policy_status="ABSENT"),
        "HOLD_CATALYST": replace(i, catalyst_status="POST_WALL"),
        "HOLD_DIGEST_MISMATCH": replace(i, scan_code_digest=None, release_code_digest=None),
        "HOLD_CALIBRATION_UNACCEPTED": replace(i, calibration_status="REJECTED_ROW"),
        "HOLD_SIZER_READINESS_UNAVAILABLE": replace(i, cell_readiness=None),
        "HOLD_STOP_UNREPRESENTABLE": replace(i, prices=replace(i.prices, collapsed=True)),
        "HOLD_DERATED_TO_ZERO": replace(i, derate=D(0)),
        "HOLD_EXPOSURE_UNVERIFIED": replace(i, exposure_verified=False),
        "HOLD_PORTFOLIO_CAP": replace(i, open_gross_notional=i.equity),
        "HOLD_ZERO_SHARES": replace(i, plan_qty_cap=1, ladder_fraction=D(".5")),
        "HOLD_RATE_BUDGET": replace(i, entry_slots_left=0),
    }
    assert set(fixtures) == set(get_args(z.SizerHoldCode.__value__))
    for code, inputs in fixtures.items():
        d = z.size_entry(inputs)
        assert d.qty == 0 and d.status == "HOLD" and d.hold_code == code
    assert z.size_entry(i).status == "SIZE"
    floor = z.size_entry(
        replace(
            i, calibration_status="ACCEPTED_NO_ROW", calibrated_stop=None, calibrated_prices=None
        )
    )
    assert floor.status == "FLOOR" and floor.qty == 1
    assert z.size_entry(replace(i, negative_evidence=True, lot=2)).hold_code == "HOLD_INPUT_INVALID"


@pytest.mark.parametrize("lane", ["LIVE", "PAPER"])
def test_missing_source_clock_holds_with_input_code(lane):
    i = case(lane=lane, prewall_ns=NOW, wall_status="PRE_WALL", catalyst_status="OK")
    i = replace(i, source_clocks=replace(i.source_clocks, catalyst_received_ns=NOW))
    assert z.size_entry(i).qty > 1
    for field, code in (
        ("quote_as_of_ns", "STALE_OR_MISSING_QUOTE"),
        ("equity_verified_at_ns", "EQUITY_UNVERIFIED"),
        ("exposure_read_at_ns", "EXPOSURE_UNVERIFIED"),
        ("margin_snapshot_at_ns", "EXPOSURE_UNVERIFIED"),
        ("policy_read_at_ns", "POLICY"),
        ("slots_read_at_ns", "RATE_BUDGET"),
        ("protection_generated_at_ns", "PROTECTION_UNVERIFIED"),
        ("catalyst_received_ns", "CATALYST"),
    ):
        d = z.size_entry(replace(i, source_clocks=replace(i.source_clocks, **{field: None})))
        assert (d.qty, d.hold_code, d.shadow_qty) == (0, "HOLD_" + code, z.size_entry(i).qty)
    for field, age, code in (
        ("exposure_read_at_ns", z.MAX_EQUITY_AGE_NS, "HOLD_EXPOSURE_UNVERIFIED"),
        ("catalyst_received_ns", z.CATALYST_MAX_AGE_NS, "HOLD_CATALYST"),
        ("protection_generated_at_ns", z.MAX_COVERAGE_AGE_NS, "HOLD_PROTECTION_UNVERIFIED"),
    ):
        old = NOW - age - 1
        stale = replace(i, source_clocks=replace(i.source_clocks, **{field: old}))
        if field == "protection_generated_at_ns":
            stale = replace(stale, protection=replace(i.protection, generated_at_ns=old))
        assert z.size_entry(stale).hold_code == code


def test_hold_reason_carried_for_each_named_reason():
    i = case()
    causes = {
        "SOURCE_CLOCK_AHEAD": replace(
            i, source_clocks=replace(i.source_clocks, slots_read_at_ns=NOW + 1)
        ),
        "PRICES_ABSENT": replace(i, prices=None),
        "QUOTE_TS_ABSENT": replace(i, source_clocks=replace(i.source_clocks, quote_as_of_ns=None)),
        "MARGIN_SNAPSHOT_ABSENT": replace(i, margin=None, margin_status="SNAPSHOT_ABSENT"),
        "ASSET_POLICY_ABSENT": replace(i, margin=None, margin_status="POLICY_ABSENT"),
        "MARGIN_STATUS_INCONSISTENT": replace(i, margin=None),
        "POLICY_DIGEST_MISMATCH": replace(i, readiness_policy_digest=None),
    }
    assert set(causes) == z.HOLD_REASONS
    for reason, inputs in causes.items():
        d = z.size_entry(inputs)
        assert d.hold_reason == reason and d.status == "HOLD"
        if inputs.margin_status in ("SNAPSHOT_ABSENT", "POLICY_ABSENT"):
            assert d.shadow_qty == z.size_entry(i).qty and d.hold_code == "HOLD_EXPOSURE_UNVERIFIED"
    assert (
        z.size_entry(
            replace(
                i,
                catalyst_status="OK",
                source_clocks=replace(i.source_clocks, catalyst_received_ns=NOW),
            )
        ).hold_code
        == "HOLD_CATALYST"
    )
    assert z.size_entry(replace(i, prewall_ns=NOW)).hold_code == "HOLD_INPUT_INVALID"


@pytest.mark.parametrize("session", SESSIONS[1:])
def test_offhours_qty_cap_binds_and_is_reported(session):
    for lane in ("PAPER", "LIVE", "SIM"):
        d = z.size_entry(case(session=session, lane=lane, offhours_qty_cap=1))
        assert (d.qty, d.binding_leg) == (1, "offhours_qty_cap")


def test_margin_fields_existing_notional_subtracted():
    i = short_case()
    assert set(asdict(i.margin)) <= MarginAffordabilityDecision.model_fields.keys()
    d = z.size_entry(replace(i, margin=z.MarginFields("RTH", D("2000"), D("1000"), "CAPPED")))
    assert (d.qty, d.binding_leg) == (9, "buying_power")
    assert (
        z.size_entry(
            replace(
                i,
                margin=replace(
                    i.margin, existing_symbol_notional_usd=i.margin.max_affordable_notional_usd
                ),
            )
        ).qty
        == 0
    )


@pytest.mark.parametrize("mode", ("BROKER_OTO", "IOC_HARNESS_STOP"))
def test_replay_request_and_readiness_bind_executable_policy(mode):
    i = case()
    assert i.rth_entry_protection == "BROKER_OTO"
    ioc = mode == "IOC_HARNESS_STOP"
    i = seal(
        replace(
            i,
            rth_entry_protection=mode,
            time_in_force="IOC" if ioc else "GTC",
            contingent_leg=not ioc,
            protection=replace(i.protection, entry_mode=mode),
        )
    )
    d = z.size_entry(i)
    rec = z.request_identity(d)
    assert rec is not None and rec.protection_mode == mode and rec.time_in_force == i.time_in_force
    record = z.EntryRequestIdentity(**json.loads(json.dumps(asdict(rec))))
    assert z.replay_matches(record, i, current_policy_digest=i.sizing_policy_digest)
    for field, value in (
        ("time_in_force", "DAY"),
        ("contingent_leg", ioc),
        ("policy_generation", "new"),
        ("lane", "PAPER"),
    ):
        changed = replace(i, **{field: value})
        assert z.sizing_policy_digest(changed) != i.sizing_policy_digest
        assert z.size_entry(changed).status == "HOLD"
        assert not z.replay_matches(
            record, changed, current_policy_digest=z.sizing_policy_digest(changed)
        )
    assert not z.replay_matches(record, i, current_policy_digest="expired")
    if ioc:
        passive = prices(passive=True)
        for bad in (
            replace(i, prices=passive, calibrated_prices=passive),
            replace(i, repeg_enabled=True),
        ):
            assert z.size_entry(seal(bad)).hold_code == "HOLD_INPUT_INVALID"
            assert not z.replay_matches(record, bad, current_policy_digest=i.sizing_policy_digest)


@pytest.mark.parametrize("side", ("LONG", "SHORT"))
def test_submit_and_each_repeg_require_fresh_non_through_quote(side):
    def gate(bid, ask, timestamp=NOW):
        return z.quote_through_stop_gate(
            side=side, initial_stop=D(100), as_of_ns=NOW, quote_as_of_ns=timestamp, bid=bid, ask=ask
        )

    good = (D(101), D(102)) if side == "LONG" else (D(98), D(99))
    assert gate(*good) is None
    for b, a in ((D(100), D(100)), (None, good[1]), (D(101), D(99)), (D("sNaN"), D(100))):
        assert gate(b, a) == "HOLD_QUOTE_THROUGH_STOP"
    for ts in (None, NOW + 1, NOW - z.MAX_QUOTE_AGE_NS - 1):
        assert gate(*good, ts) == "HOLD_QUOTE_THROUGH_STOP"


def test_shadow_calibrated_and_session_cap_are_distinct():
    cp = prices(desired=D("98.99"))
    i = case(cp=cp, risk_per_trade_pct=D(".002"))
    d = z.size_entry(i)
    cal = z.size_entry(seal(replace(i, entry_stop_mode="CALIBRATED")))
    assert d.shadow_qty_calibrated == cal.qty > d.qty and cal.initial_stop != d.initial_stop
    for fit, why in ((None, "CALIBRATION_FIT_END_ABSENT"), (NOW, "CALIBRATION_FIT_AFTER_WALL")):
        i = replace(i, source_clocks=replace(i.source_clocks, calibration_fit_end_ns=fit))
        d = z.size_entry(i)
        assert d.qty > 0 and d.shadow_qty_calibrated is None and d.shadow_calibrated_reason == why
        assert (
            z.size_entry(seal(replace(i, entry_stop_mode="CALIBRATED"))).hold_code
            == "HOLD_CALIBRATION_UNACCEPTED"
        )


def test_nested_wrong_types_and_integer_limits_hold():
    i = case()
    bad: Any = {"side": "LONG"}
    for x in (
        replace(i, prices=bad),
        replace(i, source_clocks=bad),
        replace(i, lot=True),
        replace(i, qty_cap=10**8),
        replace(i, margin=replace(i.margin, max_affordable_notional_usd=1.2)),
        replace(i, qty_cap=3, lot=2),
    ):
        assert z.size_entry(x).hold_code == "HOLD_INPUT_INVALID"
    for bad_id in (None, z.Identity("", "LONG", "RTH")):
        assert (
            z.size_entry(replace(i, signal=bad_id, quote=bad_id)).hold_code
            == "HOLD_IDENTITY_MISMATCH"
        )


def test_sizing_imports_only_risk_and_implementation_errors_propagate(monkeypatch):
    tree = ast.parse(inspect.getsource(z))
    assert [
        n.module
        for n in ast.walk(tree)
        if isinstance(n, ast.ImportFrom) and (n.module or "").startswith("tier0_sota")
    ] == ["tier0_sota"]

    def broken(**kwargs):
        raise RuntimeError("implementation bug")

    monkeypatch.setattr(risk, "size_position_by_risk", broken)
    with pytest.raises(RuntimeError, match="implementation bug"):
        z.size_entry(case())


def test_max_supervised_collar_read_from_profiles():
    assert (
        max(
            engine.get_session_protection_profile(s).limit_collar_pct
            for s in (*SESSIONS[1:], "CLOSED")
        )
        == z.MAX_SUPERVISED_COLLAR
    )
    assert z.SLEEVE_WEIGHT_POLICY["*"] == 1


@pytest.mark.parametrize(
    ("side", "entry"),
    [
        ("LONG", "1.50"),
        ("SHORT", "1.50"),
        ("LONG", "1.01"),
        ("SHORT", "0.9999"),
        ("SHORT", "0.9990"),
        ("LONG", "11.40"),
    ],
)
def test_collapse_and_lost_distance_both_sides(side, entry):
    anchor = D(entry)
    desired = anchor * (D(".9999") if side == "LONG" else D("1.0001"))
    stop = risk.compute_capped_stop_price(anchor, side)
    p = replace(
        prices(side),
        bid=anchor,
        ask=anchor,
        ref=anchor,
        first_limit=anchor,
        hard_limit=anchor,
        desired_stop=desired,
        stop=stop,
        exit_bound=engine.compute_collared_limit_price(stop, side, D(".015")),
    )
    assert z.size_entry(case(side, lane="SIM", p=p)).hold_code == "HOLD_STOP_UNREPRESENTABLE"


@pytest.mark.parametrize("risk_pct", [D(".002"), D(".015")])
def test_ladder_fraction_matches_today(risk_pct):
    base = case(risk_per_trade_pct=risk_pct)
    q = z.size_entry(base).qty
    for fraction in (D(".25"), D(".5"), D(".75")):
        result = z.size_entry(replace(base, ladder_fraction=fraction))
        assert result.qty == int(F(q) * F(fraction)) > 0


def test_quote_and_equity_expire_at_the_source_clock_boundary():
    i = case()
    for field, age, code in (
        ("quote_as_of_ns", z.MAX_QUOTE_AGE_NS, "HOLD_STALE_OR_MISSING_QUOTE"),
        ("equity_verified_at_ns", z.MAX_EQUITY_AGE_NS, "HOLD_EQUITY_UNVERIFIED"),
    ):
        for excess in (0, 1):
            ts = {field: NOW - age - excess}
            result = z.size_entry(replace(i, source_clocks=replace(i.source_clocks, **ts), **ts))
            assert result.hold_code == (code if excess else None) and result.shadow_qty


@pytest.mark.parametrize("now", [0, NOW])
def test_submit_gate_rejects_epoch_zero_quote(now):
    hold = z.quote_through_stop_gate(
        side="LONG", initial_stop=D(100), bid=D(101), ask=D(102), quote_as_of_ns=0, as_of_ns=now
    )
    assert hold == "HOLD_QUOTE_THROUGH_STOP"


@pytest.mark.parametrize(
    "field",
    ["as_of_ns", "prewall_ns", "policy_read_at_ns", "slots_read_at_ns", "calibration_fit_end_ns"],
)
def test_size_entry_rejects_epoch_zero_clock(field):
    i = case()
    if field == "as_of_ns":
        # Keep the quote, equity and coverage contemporaneous: staleness must not mask zero.
        clocks = {k: 0 if v is not None else None for k, v in asdict(i.source_clocks).items()}
        i = replace(
            i,
            as_of_ns=0,
            wall_status="PRE_WALL",
            quote_as_of_ns=0,
            equity_verified_at_ns=0,
            source_clocks=z.SourceClocks(**clocks),
            protection=replace(i.protection, generated_at_ns=0),
        )
    elif field == "prewall_ns":
        i = replace(i, prewall_ns=0)
    else:
        i = replace(i, source_clocks=replace(i.source_clocks, **{field: 0}))
    d = z.size_entry(i)
    assert (d.status, d.qty, d.hold_code) == ("HOLD", 0, "HOLD_INPUT_INVALID")


@pytest.mark.parametrize(
    ("key", "liquidity_class"), [("", None), ("", ""), ("", "   "), ("   ", "   ")]
)
def test_blank_class_calibration_key_is_not_an_identity(key, liquidity_class):
    i = case()
    stop = z.CalibratedStop(replace(i.signal, symbol=key), "class", D(".01"))
    d = z.size_entry(replace(i, calibrated_stop=stop, liquidity_class=liquidity_class))
    assert (d.status, d.qty, d.hold_code) == ("HOLD", 0, "HOLD_IDENTITY_MISMATCH")


def test_named_class_calibration_key_still_matches():
    i = case()
    stop = z.CalibratedStop(replace(i.signal, symbol="LIQUID"), "class", D(".01"))
    d = z.size_entry(replace(i, calibrated_stop=stop, liquidity_class="LIQUID"))
    assert d.status == "SIZE" and d.qty > 0


def test_r4_p1_1_dx1_off_tick_never_inverts_and_legal_grid_preserves_inward_rounding():
    """P1-1: a closing limit is never on the wrong side of its trigger, on or off the tick grid.

    The oracle enumerates legal Rule-612 prices directly (multiples of $0.0001 below $1, of
    $0.01 from $1 up) in exact rationals; it does not round the way the helper does.
    """
    from math import ceil, floor

    sub, cent = F(1, 10_000), F(1, 100)

    def legal_at_or_above(x):
        x = max(x, sub)
        return ceil(x / sub) * sub if x < 1 else ceil(x / cent) * cent

    def legal_at_or_below(x):
        if x < sub:
            return None
        return floor(x / cent) * cent if x >= 1 else floor(x / sub) * sub

    def oracle(trig, collar, side):
        """(limit, 'inward' | 'trigger_tick') or (None, 'unrepresentable')."""
        t = F(trig)
        if side == "LONG":  # closing sell: the lowest legal price at or above the collar floor
            inward = legal_at_or_above(t * (1 - F(collar)))
            if inward <= t:
                return inward, "inward"
            fallback = legal_at_or_below(t)
        else:  # closing buy: the highest legal price at or below the collar ceiling
            inward = legal_at_or_below(t * (1 + F(collar)))
            if inward is not None and inward >= t:
                return inward, "inward"
            fallback = legal_at_or_above(t) if t >= sub else None
        return (fallback, "trigger_tick") if fallback is not None else (None, "unrepresentable")

    def check(trig, collar, side, kind):
        want, want_kind = oracle(trig, collar, side)
        assert want_kind == kind, (trig, collar, side, want_kind)
        lim = engine.compute_collared_limit_price(trig, side, collar)
        assert F(lim) == want, (trig, collar, side, lim)
        assert lim >= D("0.0001")
        assert lim == risk.quantize_rule_612(lim, side=side, is_stop=True)  # a legal tick
        assert lim <= trig if side == "LONG" else lim >= trig  # never inverted
        return lim

    # Legal grid: 4 triggers x 34 collars x 2 sides = 272 cases. Every one rounds inward and
    # stays between the collar bound and the trigger.
    triggers = (D("0.0001"), D("0.9999"), D("1.00"), D("1.01"))
    collars = tuple(D(n) / D("1000000") for n in range(0, 198_000, 6_000)) + (D("0.1999999999"),)
    assert len(collars) == 34 and collars[0] == 0 and collars[-1] < D("0.20")
    checked = 0
    for trig in triggers:
        for collar in collars:
            for side in ("LONG", "SHORT"):
                lim = check(trig, collar, side, "inward")
                bound = trig * (1 - collar if side == "LONG" else 1 + collar)
                assert bound <= lim if side == "LONG" else lim <= bound
                checked += 1
    assert checked == 272

    # Off-tick print with a legal tick inside the collar interval: same inward rounding.
    for trig, side, collar, expected in (
        (D("1.005"), "LONG", D("0.01"), D("0.9950")),
        (D("1.005"), "SHORT", D("0.01"), D("1.01")),
        (D("10.005"), "LONG", D("0.0005"), D("10.00")),
        (D("20.005"), "SHORT", D("0.0005"), D("20.01")),
    ):
        assert check(trig, collar, side, "inward") == expected

    # Off-tick print with NO legal tick in the interval (the R3 counterexamples: $1.005 at
    # 35 bps and 5 bps gave a $1.01 LONG sell above the print and a $1.00 SHORT buy below it).
    # The limit is the nearest legal tick on the print's own side, less than a tick away.
    for trig, collar, side, expected in (
        (D("1.005"), D("0.0035"), "LONG", D("1.00")),
        (D("1.005"), D("0.0035"), "SHORT", D("1.01")),
        (D("1.005"), D("0.0005"), "LONG", D("1.00")),
        (D("1.005"), D("0.0005"), "SHORT", D("1.01")),
        (D("1.005"), D("0"), "LONG", D("1.00")),
        (D("1.005"), D("0"), "SHORT", D("1.01")),
        (D("10.008"), D("0.0005"), "LONG", D("10.00")),
        (D("10.002"), D("0.0005"), "SHORT", D("10.01")),
        (D("2.0095"), D("0.0035"), "LONG", D("2.00")),
        (D("0.99995"), D("0"), "LONG", D("0.9999")),
        (D("0.99995"), D("0"), "SHORT", D("1.00")),
    ):
        lim = check(trig, collar, side, "trigger_tick")
        assert lim == expected
        assert abs(trig - lim) < risk.tick_size_for(trig)

    # The calls the exit ladder makes: a raw print, the session collar, each widening rung.
    # Every rung gets a legal, non-inverted limit, inside its collar or within a tick of the print.
    for print_px in ("1.005", "2.0095", "4.3299", "10.0075", "19.9999", "0.52345", "137.4321"):
        for base in (D("0.0005"), D("0.0035"), D("0.0050")):
            for mult in (1, 2, 3, 4):
                for side in ("LONG", "SHORT"):
                    trig, collar = D(print_px), base * mult
                    lim = check(trig, collar, side, oracle(trig, collar, side)[1])
                    assert abs(trig - lim) <= max(trig * collar, risk.tick_size_for(trig))

    # A trigger below the minimum tick has no legal price on its own side: the explicit outcome.
    for trig, collar, side in (
        (D("0.00001"), D("0"), "LONG"),
        (D("0.00001"), D("0"), "SHORT"),
        (D("0.00009"), D("0.19"), "LONG"),
    ):
        assert oracle(trig, collar, side) == (None, "unrepresentable")
        with pytest.raises(
            engine.UnrepresentableCollaredLimitError,
            match="below the minimum Rule-612 tick",
        ) as exc:
            engine.compute_collared_limit_price(trig, side, collar)
        assert isinstance(exc.value, ValueError)
    assert check(D("0.00009"), D("0.19"), "SHORT", "inward") == D("0.0001")

    # Invalid collars stay refused as plain input errors.
    for bad_collar in (D("0.20"), D("0.25"), D("-0.0001")):
        with pytest.raises(ValueError, match="Invalid trigger_price") as bad:
            engine.compute_collared_limit_price(D("1.00"), "LONG", bad_collar)
        assert not isinstance(bad.value, engine.UnrepresentableCollaredLimitError)

    # The sizer models its exit bound with the same formula at a fixed 1.5% (sizing._numbers).
    # It sizes a stop only when the stop is two ticks from the anchor and within the 2% cap,
    # which makes every such stop at least 98 ticks and the 1.5% interval at least 1.47 ticks
    # wide. So across that domain the formula always rounds inward, on or off the grid.
    modeled_collar = 3 * z.MAX_SUPERVISED_COLLAR
    lattice = [D(n) / D("100000") for n in range(980, 1300)]  # $0.0098 .. $0.0130, 5 decimals
    lattice += [D(n) / D("100000") for n in range(98_000, 103_000, 7)]  # across $1.00
    for stop in lattice:
        for side in ("LONG", "SHORT"):
            check(stop, modeled_collar, side, "inward")
