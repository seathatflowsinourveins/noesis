"""Item 835, PR 343 review regressions against rounds one through three.

The original cases target 3d234f2. Round two adds timing, ownership, reservation and
accounting cases against 3db8cac4. Round three extends retries against abe600cb.
All orders and holdings are synthetic.
"""

from __future__ import annotations

import contextlib
import json
import time
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from uuid import UUID

import pytest
from alpaca.trading.enums import OrderSide, TimeInForce
from alpaca.trading.models import Order
from alpaca.trading.requests import LimitOrderRequest, ReplaceOrderRequest
from tests import test_item835_exit_ladder_reads as ladder
from tests import test_live_tiers as tiers
from tests.alpaca_sim import FaultInjectingAlpacaSim

from tier0_sota import risk
from tier0_sota.live import execution
from tier0_sota.live import paper_farm as pf

_SOXL, _SOXS = "SOXL", "SOXS"


def _fresh_budget(lane: pf.AlpacaPaperLane) -> None:
    """Give the lane a new, empty budget of the same size (no risk object is written)."""
    old = lane.rate_budget
    lane.rate_budget = risk.ProtectiveExitRateBudget(old.max_rpm, old.exit_reserve_fraction)


def _bearish_scan(path: Path, *, now_utc: datetime | None = None) -> None:
    """A fresh scanner manifest with a bearish macro regime and no candidate to enter."""
    now_iso = (now_utc or datetime.now(UTC)).isoformat()
    doc = {"generated_at_utc": now_iso, "macro_regime": {"regime": -1}, "entries": []}
    path.write_text(json.dumps(doc), encoding="utf-8")


def _bullish_scan() -> dict[str, Any]:
    now_iso = datetime.now(UTC).isoformat()
    return {"generated_at_utc": now_iso, "macro_regime": {"regime": 1}, "entries": []}


def _sells(sim: FaultInjectingAlpacaSim, symbol: str) -> list[str]:
    """Types of every sell order sent for ``symbol`` that is not a stop."""
    return [
        str(call.payload["type"])
        for call in sim.calls("submit_order")
        if call.payload.get("symbol") == symbol
        and str(call.payload.get("side")) in ("sell", "OrderSide.SELL")
        and "stop" not in str(call.payload.get("type"))
    ]


# ============================================================================================
# P0: a deferred live scan must not sell one leg of the owner's hedge
# ============================================================================================


def test_a_deferred_live_scan_does_not_flatten_one_leg_of_a_pair_the_owner_just_completed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """SOXL is guarded on the funded lane; two bearish generations have stood.

    The owner buys SOXS just before the qualifying third generation, whose rebuild the lane
    has no read room for. On 3d234f2 the flip was applied to the old guards on that tick: the
    pair veto saw SOXL alone and armed REGIME_FLIP_FLATTEN; the rebuild later adopted SOXS
    but the flatten stood, and the guard cancelled the SOXL stop and sold SOXL. Now the live
    decision waits for the rebuild, which reads both legs, and the veto holds the pair. The
    live profile runs with LIVE_EXECUTION_ENABLED false.
    """
    monkeypatch.setenv("LIVE_EXECUTION_ENABLED", "false")
    # The persistence time is measured between scan timestamps; the generations of this test
    # come seconds apart, so the time part of the rule is lifted and the count decides.
    monkeypatch.setattr(execution.engine, "REGIME_FLIP_MIN_SECONDS", 0)
    sim = tiers._live_sim(session="RTH")
    sim.set_price(_SOXL, "20.00")
    sim.set_price(_SOXS, "30.00")
    sim.open_position(_SOXL, 82, "20.00")
    scan_path = tmp_path / "manifests" / tiers._SCAN_MANIFEST
    seen: dict[str, Any] = {}

    def lane_of(ctx: SimpleNamespace) -> pf.AlpacaPaperLane:
        return ctx.farm.lanes[tiers._LIVE_ACCOUNT]

    def bearish(ctx: SimpleNamespace) -> None:
        _bearish_scan(scan_path)

    def two_stood(ctx: SimpleNamespace) -> None:
        guard = ctx.guards[_SOXL]
        seen["pending"] = (guard.regime_flip_generations, guard.reverse_flatten)

    def owner_buys_and_the_scan_waits(ctx: SimpleNamespace) -> None:
        sim.open_position(_SOXS, 24, "30.00")
        ladder._starve_to(lane_of(ctx), execution.REBUILD_READS_ACCOUNT_REFRESH - 1)
        _bearish_scan(scan_path)
        seen["deferred_before"] = lane_of(ctx).counters.get("rebuild_deferred_total", 0)

    def after_the_deferred_tick(ctx: SimpleNamespace) -> None:
        guard = ctx.guards[_SOXL]
        seen["deferred"] = lane_of(ctx).counters.get("rebuild_deferred_total", 0)
        seen["armed_while_deferred"] = guard.reverse_flatten
        seen["soxs_known_while_deferred"] = _SOXS in ctx.guards
        seen["cover_while_deferred"] = tiers._stop_cover_qty(sim, _SOXL)

    def room_is_back(ctx: SimpleNamespace) -> None:
        _fresh_budget(lane_of(ctx))

    run = tiers._run_p3_supervisor(
        tmp_path,
        sim,
        session="RTH",
        ticks=14,
        script={
            2: bearish,
            4: bearish,
            5: two_stood,
            6: owner_buys_and_the_scan_waits,
            7: after_the_deferred_tick,
            8: after_the_deferred_tick,
            9: room_is_back,
        },
        cadence=3600.0,
        scan_doc=_bullish_scan(),
        constants={
            "GUARD_REST_POLL_SECS": 0.0,
            "GUARD_PRICE_REST_FALLBACK_SECS": 3600.0,
            "_minute_of_day_et": lambda _now: 11 * 60,
        },
    )
    assert seen["pending"] == (2, False)
    assert seen["deferred"] > seen["deferred_before"]
    # Not armed while the rebuild waited, and the stop stayed where it was.
    assert seen["armed_while_deferred"] is False
    assert seen["soxs_known_while_deferred"] is False
    assert seen["cover_while_deferred"] == 82
    # After the rebuild both legs are guarded, and the veto holds the pair.
    soxl, soxs = run.ctx.guards[_SOXL], run.ctx.guards[_SOXS]
    assert (soxl.reverse_flatten, soxl.regime_flip_flatten) == (False, False)
    assert soxs.reverse_flatten is False
    assert tiers._position_qty(sim, _SOXL) == 82 and tiers._position_qty(sim, _SOXS) == 24
    assert tiers._stop_cover_qty(sim, _SOXL) == 82
    assert _sells(sim, _SOXL) == [] and _sells(sim, _SOXS) == []


@pytest.mark.parametrize("cancelled_first", [False, True], ids=["before", "after"])
def test_a_live_flatten_armed_on_one_leg_is_withdrawn_when_the_owner_opens_the_other(
    tmp_path: Path, cancelled_first: bool
) -> None:
    """The book changes after a funded regime flatten was armed on a leg held alone.

    SOXL alone on the funded lane, three bearish generations over 200 s: the flatten is armed
    (correctly, on that book). The owner then buys SOXS, and the adoption of SOXS withdraws the
    SOXL flatten before its first cancellation ("before"), or after it and before any exit
    order ("after", where the stop check puts the stop back). On 3d234f2 an armed flatten
    skipped the pair check, and SOXL was sold.
    """
    sim = tiers._live_sim(session="RTH")
    sim.open_position(_SOXL, 82, "20.00")
    farm, lane = tiers._live_farm(tmp_path / "live", sim)
    guards: dict[str, execution.Guard] = {}
    (soxl,) = execution.adopt_unmanaged_broker_positions(farm, guards, session="RTH")
    assert tiers._stop_cover_qty(sim, _SOXL) == 82
    start = datetime.now(UTC)
    for seconds in (0, 100, 200):
        tags = execution.apply_regime_flip_policy(
            guards,
            market_regime=-1,
            rows={},
            session="RTH",
            generation_utc=start + timedelta(seconds=seconds),
        )
    assert tags == [f"{_SOXL}:REGIME_FLIP_FLATTEN"] and soxl.reverse_flatten is True
    if cancelled_first:
        tiers._tick(soxl, "20.00", "RTH")  # the flatten's first step: the stop is cancelled
        assert tiers._stop_cover_qty(sim, _SOXL) == 0 and soxl.triggered is True
    sim.open_position(_SOXS, 24, "30.00")
    adopted = execution.adopt_unmanaged_broker_positions(farm, guards, session="RTH")
    assert [guard.symbol for guard in adopted] == [_SOXS]
    assert (soxl.reverse_flatten, soxl.regime_flip_flatten, soxl.triggered) == (
        False,
        False,
        False,
    )
    assert lane.counters["regime_flip_withdrawn_opposing_pair_total"] == 1
    if cancelled_first:
        assert f"{tiers._LIVE_ACCOUNT}:{_SOXL}:STOP_ATTACHED" in tiers._cover(farm, guards, "RTH")
    for _ in range(2):
        tiers._tick(soxl, "20.00", "RTH")
    assert tiers._position_qty(sim, _SOXL) == 82 and tiers._stop_cover_qty(sim, _SOXL) == 82
    assert _sells(sim, _SOXL) == []
    # A later generation sees the pair and holds it; the flatten is not armed again.
    tags = execution.apply_regime_flip_policy(
        guards,
        market_regime=-1,
        rows={},
        session="RTH",
        generation_utc=start + timedelta(seconds=300),
    )
    assert f"{_SOXL}:REGIME_FLIP_HELD_OPPOSING_PAIR" in tags and soxl.reverse_flatten is False


def test_a_deferred_paper_scan_holds_the_unadopted_pair(tmp_path: Path) -> None:
    """The owner completes a paper hedge on the deferred generation."""
    sims = ladder._resting_sims("RTH")
    sims[ladder._ACCOUNT].set_price(_SOXL, "20.00")
    sims[ladder._ACCOUNT].set_price(_SOXS, "30.00")
    sims[ladder._ACCOUNT].open_position(_SOXL, 82, "20.00")
    short = ladder._LANES[2]
    scan_path = tmp_path / "manifests" / tiers._SCAN_MANIFEST
    seen: dict[str, Any] = {}

    def owner_buys_and_the_scan_waits(ctx: SimpleNamespace) -> None:
        sims[ladder._ACCOUNT].open_position(_SOXS, 24, "30.00")
        ladder._starve_to(ctx.farm.lanes[short], execution.REBUILD_READS_ACCOUNT_REFRESH - 1)
        _bearish_scan(scan_path)

    def after_the_deferred_tick(ctx: SimpleNamespace) -> None:
        seen["armed_while_deferred"] = ctx.guards[_SOXL].reverse_flatten
        seen["soxs_known_while_deferred"] = _SOXS in ctx.guards

    def room_is_back(ctx: SimpleNamespace) -> None:
        _fresh_budget(ctx.farm.lanes[short])

    run = tiers._run_p3_supervisor(
        tmp_path,
        sims,
        session="RTH",
        ticks=8,
        script={3: owner_buys_and_the_scan_waits, 4: after_the_deferred_tick, 5: room_is_back},
        cadence=3600.0,
        scan_doc=_bullish_scan(),
        constants={
            "GUARD_REST_POLL_SECS": 0.0,
            "GUARD_PRICE_REST_FALLBACK_SECS": 3600.0,
            "_minute_of_day_et": lambda _now: 11 * 60,
        },
    )
    assert seen == {"armed_while_deferred": False, "soxs_known_while_deferred": False}
    soxs = run.ctx.guards.get(_SOXS)
    assert soxs is not None and soxs.reverse_flatten is False


# ============================================================================================
# P0: a successful but empty release read is followed by a new position read
# ============================================================================================

_OWNER_EVENTS = (
    "the reserved two fill and the free eight are sold",
    "the order is cancelled and all ten are sold",
)


def _owner_limit(sim: FaultInjectingAlpacaSim, session: str) -> Any:
    """An ordinary limit sell of the owner's that holds two of the ten shares."""
    return sim.submit_order(
        LimitOrderRequest(
            symbol="NVDA",
            qty=2,
            side=OrderSide.SELL,
            limit_price=150.0,
            time_in_force=TimeInForce.DAY,
            extended_hours=session != "RTH",
        )
    )


def _owner_event(sim: FaultInjectingAlpacaSim, limit: Any, event: str, held: int) -> None:
    if event == _OWNER_EVENTS[0]:
        sim.fill(limit.id)
        sim.open_position("NVDA", -(held - 2), "99.00")
    else:
        sim.external_cancel(limit.id)
        sim.open_position("NVDA", -held, "99.00")
    assert sim.inspect_position("NVDA") is None


def _run_with_the_event_before_the_release_list(
    monkeypatch: pytest.MonkeyPatch,
    sim: FaultInjectingAlpacaSim,
    guard: execution.Guard,
    session: str,
    price: Decimal,
    then: Any,
) -> None:
    """One print; ``then`` runs once, right before the run's open-order list is answered."""
    real_get_orders = sim.get_orders
    state = {"done": False}

    def get_orders(*args: Any, **kwargs: Any) -> Any:
        if not state["done"]:
            state["done"] = True
            then()
        return real_get_orders(*args, **kwargs)

    with monkeypatch.context() as patched:
        patched.setattr(sim, "get_orders", get_orders)
        tiers._tick(guard, price, session)
    assert state["done"], "the run read no open-order list"


def _owed_with_an_owner_limit(
    root: Path, owned: bool
) -> tuple[FaultInjectingAlpacaSim, execution.Guard, str, Decimal, Any, int]:
    """A guard that flattens everything, its exit owed, an owner's limit holding two shares.

    The adopted guard holds ten (eight free), the owned one the entry's quantity.
    """
    sim, guard, session, price = ladder._exit_owed_while_flattening(root, owned)
    limit = _owner_limit(sim, session)
    position = sim.get_open_position("NVDA")
    held = int(Decimal(str(position.qty)))
    assert Decimal(str(position.qty_available)) == held - 2 and (owned or held == 10)
    return sim, guard, session, price, limit, held


@pytest.mark.parametrize("event", _OWNER_EVENTS)
@pytest.mark.parametrize("owned", [False, True], ids=["adopted", "owned"])
def test_an_empty_release_list_is_followed_by_a_new_position_read_and_sends_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, owned: bool, event: str
) -> None:
    """Between the run's position read and its release list the owner empties the account.

    The list is read successfully and holds no order to cancel. On 3d234f2 the run then sent
    an exit for the eight free shares of the older position read into a flat account (a short
    on a shortable symbol). Now a successful release query is always followed by a new
    position read, and the flat, side and quantity checks are repeated on it.
    """
    sim, guard, session, price, limit, held = _owed_with_an_owner_limit(tmp_path, owned)
    since = len(sim.call_log)
    _run_with_the_event_before_the_release_list(
        monkeypatch, sim, guard, session, price, lambda: _owner_event(sim, limit, event, held)
    )
    names = ladder._reads(sim, since)
    assert names[-2:] == ["get_orders", "get_open_position"], names
    assert ladder._exit_orders(sim) == []
    assert sim.inspect_position("NVDA") is None  # still flat, never short
    assert not [call for call in sim.call_log[since:] if call.name == "cancel_order_by_id"]


@pytest.mark.parametrize("owned", [False, True], ids=["adopted", "owned"])
def test_a_new_position_read_after_an_empty_release_list_refused_at_the_cap_sends_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, owned: bool
) -> None:
    """The same, with the new position read refused at the cap.

    The lane is left with only the four slots kept for order calls and the cap of reads without
    a slot is used up. The new read is not sent, the run ends as a counted skip, and nothing is
    submitted. (On 3d234f2 no new read was asked for, and the exit for eight went out on one of
    the kept slots.)
    """
    sim, guard, session, price, limit, held = _owed_with_an_owner_limit(tmp_path, owned)
    lane = guard.lane

    def empty_and_starve() -> None:
        _owner_event(sim, limit, _OWNER_EVENTS[1], held)
        ladder._at_the_order_call_slots(lane)
        while execution._unslotted_exit_read_allowed(lane, time.time()):
            pass

    skips = guard.exit_skips
    refused = lane.counters.get("exit_read_unslotted_cap_refused_total", 0)
    since = len(sim.call_log)
    _run_with_the_event_before_the_release_list(
        monkeypatch, sim, guard, session, price, empty_and_starve
    )
    assert ladder._exit_orders(sim) == []
    assert [call for call in sim.call_log[since:] if call.kind == "mutating"] == []
    assert ladder._reads(sim, since)[-1] == "get_orders"
    assert guard.exit_skips == skips + 1
    assert lane.counters["exit_read_unslotted_cap_refused_total"] == refused + 1
    assert sim.inspect_position("NVDA") is None


# --------------------------------------------------------------------------------------------
# The addendum's matrix: every outcome of the release read, both sides, both read budgets
#
# Ten shares (or ten short), the guard flattening in the regular session, its stop cancelled by
# the run before; an owner's order holds two of them. Right before the run's open-order list is
# answered, the list or the account changes as named. The run either sends nothing (an
# unreadable or unverified page, a flat account) or an exit sized on a position read after the
# list. A later healthy run then sends the exit that is right for what is left (or nothing on a
# flat account): the deferral is a retry, not a blanket suppression. No run takes one of the
# four slots kept for order calls without making an order call.
# --------------------------------------------------------------------------------------------


def _flattening(
    root: Path, long: bool, held_by_owner: int = 2
) -> tuple[FaultInjectingAlpacaSim, execution.Guard, Any]:
    """An adopted guard asked to flatten, its stop cancelled, an owner's order holding shares."""
    farm, sim = ladder._paper_farm(root, "RTH")
    sim.set_price("NVDA", "100.00")
    sim.open_position("NVDA", 10 if long else -10, "100.00")
    guards: dict[str, execution.Guard] = {}
    (guard,) = execution.adopt_unmanaged_broker_positions(farm, guards, session="RTH")
    assert tiers._stop_cover_qty(sim, "NVDA") == 10
    guard._set_reverse_flatten()
    tiers._tick(guard, "100.00", "RTH")  # the first run cancels the stop and sends nothing
    assert tiers._stop_cover_qty(sim, "NVDA") == 0 and ladder._exit_orders(sim) == []
    limit = sim.submit_order(
        LimitOrderRequest(
            symbol="NVDA",
            qty=held_by_owner,
            side=OrderSide.SELL if long else OrderSide.BUY,
            limit_price=150.0 if long else 50.0,
            time_in_force=TimeInForce.DAY,
        )
    )
    position = sim.get_open_position("NVDA")
    free = abs(Decimal(str(position.qty_available)))
    assert (abs(Decimal(str(position.qty))), free) == (10, 10 - held_by_owner)
    return sim, guard, limit


def _owner_reduces(sim: FaultInjectingAlpacaSim, long: bool, shares: int) -> None:
    sim.open_position("NVDA", -shares if long else shares, "100.00")


def _unrelated_orders(sim: FaultInjectingAlpacaSim, count: int) -> None:
    for symbol in ("AMD", "AAPL", "MSFT", "INTC")[:count]:
        sim.set_price(symbol, "100.00")
        sim.submit_order(
            LimitOrderRequest(
                symbol=symbol,
                qty=1,
                side=OrderSide.BUY,
                limit_price=10.0,
                time_in_force=TimeInForce.DAY,
            )
        )


def _exit_qtys(sim: FaultInjectingAlpacaSim) -> list[Decimal]:
    return [Decimal(str(order.qty)) for order in ladder._exit_orders(sim)]


# (case, side, budget): what the page and the account do, what the run sends, and what a
# later healthy run sends. ``None``: nothing.
_MATRIX = {
    "timeout with a slot": ("timeout", "sells the free shares", None, 2),
    "timeout without a slot": ("timeout", "sells the free shares", None, 2),
    "empty list, flat": ("as read", "fill and sale of the rest", None, None),
    "null page": ("null", "sells the free shares", None, 2),
    "one unrelated order, flat": ("one unrelated", "cancel and sale of all", None, None),
    "full page of unrelated orders": ("full page", "cancel and sale of the free", None, 2),
    "reduced to 3": ("as read", "cancel and reduction to three", 3, None),
    "unchanged, 8 free (control)": ("pending cancel", "none", 8, None),
    "no free quantity (control)": ("pending cancel of all", "none", None, 10),
    "matching order, then flat (control)": ("as read", "sale of all after the cancel", None, None),
}

_ROWS = [
    pytest.param(case, long, id=f"{case}-{'long' if long else 'short'}")
    for case in _MATRIX
    for long in (True, False)
]


@pytest.mark.parametrize(("case", "long"), _ROWS)
def test_the_release_read_outcomes_never_send_a_stale_size_and_a_healthy_run_acts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case: str, long: bool
) -> None:
    page, event, sends, healthy_sends = _MATRIX[case]
    sim, guard, limit = _flattening(tmp_path, long, held_by_owner=10 if "of all" in page else 2)
    lane = guard.lane
    if page == "one unrelated":
        _unrelated_orders(sim, 1)
    if page == "full page":
        _unrelated_orders(sim, 3)
    if page.startswith("pending cancel"):
        sim.defer_cancels(limit.id, show_pending_cancel=True)
        sim.cancel_order_by_id(limit.id)  # the owner's own cancel, accepted and not applied
    if case == "timeout without a slot":
        ladder._at_the_order_call_slots(lane)
    real_get_orders = sim.get_orders
    real_cancel = sim.cancel_order_by_id
    state = {"lists": 0}

    def get_orders(*args: Any, **kwargs: Any) -> Any:
        state["lists"] += 1
        if state["lists"] == 1:
            # The first list of the run is the fetch's (it looks for the adopted guard's stop);
            # the second is the release's own, after the run's position read.
            answer = real_get_orders(*args, **kwargs)
            if page == "full page":
                patched.setattr(execution.runner, "OPEN_ORDER_READ_LIMIT", 3)
            return answer
        if state["lists"] == 2:
            if event == "sells the free shares":
                _owner_reduces(sim, long, 8)
            elif event == "fill and sale of the rest":
                sim.fill(limit.id)
                _owner_reduces(sim, long, 8)
            elif event == "cancel and sale of all":
                sim.external_cancel(limit.id)
                _owner_reduces(sim, long, 10)
            elif event == "cancel and sale of the free":
                sim.external_cancel(limit.id)
                _owner_reduces(sim, long, 8)
            elif event == "cancel and reduction to three":
                sim.external_cancel(limit.id)
                _owner_reduces(sim, long, 7)
            if page == "timeout":
                sim.fail_next("get_orders", "timeout")
            elif page == "null":
                real_get_orders(*args, **kwargs)
                return None
        return real_get_orders(*args, **kwargs)

    def cancel_order_by_id(order_id: Any) -> Any:
        answer = real_cancel(order_id)
        if event == "sale of all after the cancel":
            _owner_reduces(sim, long, 10)
        return answer

    since = len(sim.call_log)
    with monkeypatch.context() as patched:
        patched.setattr(sim, "get_orders", get_orders)
        patched.setattr(sim, "cancel_order_by_id", cancel_order_by_id)
        tiers._tick(guard, "100.00", "RTH")
    position = sim.inspect_position("NVDA")
    held = Decimal("0") if position is None else Decimal(str(position.qty))
    # Never the other side, and never an exit order for more than is held.
    assert held == 0 or (held > 0) is long, held
    if sends is None:
        submits = [call for call in sim.call_log[since:] if call.name == "submit_order"]
        assert submits == [], case
    assert _exit_qtys(sim) == ([] if sends is None else [Decimal(sends)]), (case, _exit_qtys(sim))
    assert state["lists"] == 2, "the run read the fetch's list and the release's"
    # The four slots kept for order calls are still free (what this run used, it used for reads
    # or for its one order call).
    order_calls = len([call for call in sim.call_log[since:] if call.kind == "mutating"])
    assert ladder._used(lane) <= lane.rate_budget.max_rpm - max(0, 4 - order_calls)
    if page in ("timeout", "null", "full page"):
        assert guard.protection_fault_code in (
            "EXIT_RELEASE_ORDERS_UNVERIFIED",
            "EXIT_BROKER_ERROR_IO",
        ) or (case == "timeout without a slot"), guard.protection_fault_code

    # A later healthy run.
    if case == "timeout without a slot":
        _fresh_budget(lane)
    if page == "pending cancel of all":
        sim.complete_cancel(limit.id)
    before = len(ladder._exit_orders(sim))
    tiers._tick(guard, "100.00", "RTH")
    later = _exit_qtys(sim)[before:]
    assert later == ([] if healthy_sends is None else [Decimal(healthy_sends)]), (case, later)
    position = sim.inspect_position("NVDA")
    held = Decimal("0") if position is None else Decimal(str(position.qty))
    assert held == 0 or (held > 0) is long, held
    assert sum(_exit_qtys(sim), Decimal("0")) <= 10


# --------------------------------------------------------------------------------------------
# Addendum 2: the position's free quantity, stated, unknown or invalid
#
# Ruling: with no free quantity stated, the exit is sized on the holding of a position read in
# the same run after any release read. An absent or null field, an empty string, a boolean,
# non-numeric text and NaN are unknown (counted, never parsed). An explicit zero and a signed
# figure keep their meaning: for a long a negative figure is nothing free; for a short the
# magnitude of the signed figure is free. (A fresh read narrows the race with an owner's order;
# it is not atomic with the submit that follows.)
# --------------------------------------------------------------------------------------------

_MISSING = object()
_FIELDS: dict[str, Any] = {
    "absent": _MISSING,
    "null": None,
    "NaN": "NaN",
    "NA": "NA",
    "empty": "",
    "boolean": False,
    "zero": "0",
    "full": "full",
    "signed -1": "-1",
}
_UNKNOWN = {"absent": "missing", "null": "missing"} | {
    name: "invalid" for name in ("NaN", "NA", "empty", "boolean")
}


def _with_field(answer: Any, value: Any, long: bool) -> Any:
    fields = {
        "symbol": answer.symbol,
        "qty": answer.qty,
        "side": answer.side,
        "avg_entry_price": answer.avg_entry_price,
        "current_price": answer.current_price,
    }
    if value is not _MISSING:
        fields["qty_available"] = answer.qty if value == "full" else value
    return SimpleNamespace(**fields)


def _plain_flattening(
    root: Path, long: bool, held: int
) -> tuple[FaultInjectingAlpacaSim, execution.Guard]:
    """An adopted guard asked to flatten, its stop cancelled; no other order on the symbol."""
    farm, sim = ladder._paper_farm(root, "RTH")
    sim.set_price("NVDA", "100.00")
    sim.open_position("NVDA", held if long else -held, "100.00")
    guards: dict[str, execution.Guard] = {}
    (guard,) = execution.adopt_unmanaged_broker_positions(farm, guards, session="RTH")
    guard._set_reverse_flatten()
    tiers._tick(guard, "100.00", "RTH")
    assert tiers._stop_cover_qty(sim, "NVDA") == 0 and ladder._exit_orders(sim) == []
    return sim, guard


# Initial read: what the run sends. 10 held, except the signed case (3 held, -1).
_INITIAL = {
    "absent": 10,
    "null": 10,
    "NaN": 10,
    "NA": 10,
    "empty": 10,
    "boolean": 10,
    "zero": None,
    "full": 10,
}


@pytest.mark.parametrize("long", [True, False], ids=["long", "short"])
@pytest.mark.parametrize("field", [*_FIELDS, "known free 8 of 10"])
def test_the_free_quantity_of_the_initial_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, field: str, long: bool
) -> None:
    held = 3 if field == "signed -1" else 10
    sim, guard = _plain_flattening(tmp_path, long, held)
    value = "8" if field == "known free 8 of 10" else _FIELDS[field]
    if field == "known free 8 of 10" and not long:
        value = "-8"
    real = sim.get_open_position
    monkeypatch.setattr(sim, "get_open_position", lambda sym: _with_field(real(sym), value, long))
    counters = guard.lane.counters
    before = {kind: counters.get(f"position_qty_available_{kind}_total", 0) for kind in _KINDS}
    tiers._tick(guard, "100.00", "RTH")
    if field == "signed -1":
        expected = None if long else 1
    elif field == "known free 8 of 10":
        expected = 8
    else:
        expected = _INITIAL[field]
    assert _exit_qtys(sim) == ([] if expected is None else [Decimal(expected)]), field
    if expected is None:
        assert guard.protection_fault_code == "EXIT_BLOCKED_NO_QTY_AVAILABLE"
    after = {kind: counters.get(f"position_qty_available_{kind}_total", 0) for kind in _KINDS}
    for kind in _KINDS:
        assert (after[kind] > before[kind]) is (_UNKNOWN.get(field) == kind), (field, kind)


_KINDS = ("missing", "invalid")

# Refreshed read, after a release that cancelled the owner's order holding two: the owner has
# sold seven meanwhile, three are left, and the new read states the field as named.
_REFRESHED = {
    "absent": 3,
    "null": 3,
    "NaN": 3,
    "NA": 3,
    "empty": 3,
    "boolean": 3,
    "zero": None,  # a cancel was sent this run: settling, retried on the next run
    "full": 3,
    "signed -1": None,  # the same, on both sides
}


@pytest.mark.parametrize("long", [True, False], ids=["long", "short"])
@pytest.mark.parametrize("field", list(_FIELDS))
def test_the_free_quantity_of_the_read_after_a_matched_release(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, field: str, long: bool
) -> None:
    sim, guard = _plain_flattening(tmp_path, long, 10)
    limit = sim.submit_order(
        LimitOrderRequest(
            symbol="NVDA",
            qty=2,
            side=OrderSide.SELL if long else OrderSide.BUY,
            limit_price=150.0 if long else 50.0,
            time_in_force=TimeInForce.DAY,
        )
    )
    real_position = sim.get_open_position
    real_cancel = sim.cancel_order_by_id
    state = {"cancelled": False}

    def get_open_position(symbol: str) -> Any:
        answer = real_position(symbol)
        return _with_field(answer, _FIELDS[field], long) if state["cancelled"] else answer

    def cancel_order_by_id(order_id: Any) -> Any:
        answer = real_cancel(order_id)
        assert str(order_id) == str(limit.id)
        state["cancelled"] = True
        _owner_reduces(sim, long, 7)
        return answer

    monkeypatch.setattr(sim, "get_open_position", get_open_position)
    monkeypatch.setattr(sim, "cancel_order_by_id", cancel_order_by_id)
    counters = guard.lane.counters
    before = {kind: counters.get(f"position_qty_available_{kind}_total", 0) for kind in _KINDS}
    tiers._tick(guard, "100.00", "RTH")
    assert state["cancelled"], "the run released the owner's order"
    expected = _REFRESHED[field]
    assert _exit_qtys(sim) == ([] if expected is None else [Decimal(expected)]), field
    assert abs(tiers._position_qty(sim, "NVDA")) == 3
    # The refreshed read's unknown field is counted as such (the first read stated it).
    after = {kind: counters.get(f"position_qty_available_{kind}_total", 0) for kind in _KINDS}
    for kind in _KINDS:
        assert (after[kind] > before[kind]) is (_UNKNOWN.get(field) == kind), (field, kind)


@pytest.mark.parametrize("long", [True, False], ids=["long", "short"])
def test_an_exit_sized_on_the_holding_that_meets_a_hidden_reservation_is_not_sent_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, long: bool
) -> None:
    """No free quantity is stated, and an owner's order whose cancel is pending holds two.

    The first exit is sized on the holding (ten) and the broker refuses it for quantity. The
    next run does not send ten again: it reads the position and the open orders and sends the
    eight no order holds. Once the reservation clears, a later run sends the last two. (On
    3d234f2 every run sent ten and was refused.)
    """
    sim, guard = _plain_flattening(tmp_path, long, 10)
    limit = sim.submit_order(
        LimitOrderRequest(
            symbol="NVDA",
            qty=2,
            side=OrderSide.SELL if long else OrderSide.BUY,
            limit_price=150.0 if long else 50.0,
            time_in_force=TimeInForce.DAY,
        )
    )
    sim.defer_cancels(limit.id, show_pending_cancel=True)
    sim.cancel_order_by_id(limit.id)  # the owner's own cancel, accepted and not applied
    real = sim.get_open_position
    monkeypatch.setattr(
        sim, "get_open_position", lambda sym: _with_field(real(sym), _MISSING, long)
    )
    since = len(sim.call_log)
    tiers._tick(guard, "100.00", "RTH")
    refused = ladder._refused_for_quantity(sim, since)
    assert refused == ["submit_order"] and _exit_qtys(sim) == []
    tiers._tick(guard, "100.00", "RTH")
    assert ladder._refused_for_quantity(sim, since) == ["submit_order"]
    assert _exit_qtys(sim) == [Decimal(8)]
    assert guard.exit_fallback_size_refused
    # The exit for eight fills; the owner's order is cancelled at last.
    sim.fill(ladder._exit_orders(sim)[0].id)
    sim.complete_cancel(limit.id)
    for _ in range(2):
        tiers._tick(guard, "100.00", "RTH")
    assert not guard.exit_fallback_size_refused
    assert _exit_qtys(sim) == [Decimal(8), Decimal(2)]
    assert ladder._refused_for_quantity(sim, since) == ["submit_order"]


# What the page says the owner's pending-cancel order still holds, by case (the order is read
# through Order.model_validate, as alpaca-py 0.45.0 accepts it). The broker (the simulator)
# still holds what the order really holds; only what the page says changes. ``None``: the page
# is as sent (the controls).
_UNKNOWN_REMAINDERS: dict[str, dict[str, Any]] = {
    "null quantity": {"qty": None, "notional": "200"},  # a notional order
    "malformed quantity": {"qty": "NaN"},
    # Finite but contradictory: ordered at or below zero, a negative fill, overfilled.
    "negative quantity": {"qty": "-2", "filled_qty": "0"},
    "zero quantity": {"qty": "0", "filled_qty": "0"},
    "overfilled": {"qty": "2", "filled_qty": "3"},
    "negative filled": {"qty": "2", "filled_qty": "-1"},
    # Open states outside the working and cancellation sets (the page lists the order for two
    # in that state; the release does not cancel it): whether it holds is not known.
    "stopped": {"status": "stopped"},
    "accepted for bidding": {"status": "accepted_for_bidding"},
    # The remaining reservation of a paused GTC order is unknown until verified.
    # (A day order done for the day is
    # ended: see test_the_reservation_boundaries_controls.)
    "GTC done for the day": {"status": "done_for_day", "time_in_force": "gtc"},
}
_CONTROL_REMAINDERS = (
    "known quantity (control)",
    "partially filled (control)",
    "verified empty book (control)",
)
_REMAINDER_ROWS = [
    *(
        pytest.param(case, beside, recovery, id=f"{case}-{beside_id}-{recovery}")
        for case in _UNKNOWN_REMAINDERS
        for beside, beside_id in ((False, "alone"), (True, "beside a known reservation"))
        for recovery in (
            "free quantity stated",
            "order ends",
            *(
                ("same GTC order works again the next day",)
                if case == "GTC done for the day"
                else ()
            ),
        )
    ),
    *(pytest.param(case, False, "", id=case) for case in _CONTROL_REMAINDERS),
]


def _owner_pending_cancel(sim: FaultInjectingAlpacaSim, long: bool, qty: int, price: float) -> Any:
    """An owner's order on the exit side whose cancel is accepted and not applied."""
    order = sim.submit_order(
        LimitOrderRequest(
            symbol="NVDA",
            qty=qty,
            side=OrderSide.SELL if long else OrderSide.BUY,
            limit_price=price if long else 200.0 - price,
            time_in_force=TimeInForce.DAY,
        )
    )
    sim.defer_cancels(order.id, show_pending_cancel=True)
    sim.cancel_order_by_id(order.id)  # the owner's own cancel
    return order


@pytest.mark.parametrize("long", [True, False], ids=["long", "short"])
@pytest.mark.parametrize(("case", "beside", "recovery"), _REMAINDER_ROWS)
def test_an_open_order_with_an_unknown_remainder_never_frees_the_refused_size(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    case: str,
    beside: bool,
    recovery: str,
    long: bool,
) -> None:
    """After a refused exit sized on the holding, an order of unknown remainder is not zero.

    Ten held, no free quantity stated, and the owner's order for two has a cancel pending
    (beside it, in some rows, another owner's order for one, also pending cancel, whose
    remainder the page states). The first exit (ten) is refused for quantity. On 1dc981c5 the
    next run sized from the open orders and counted an order with no share count as holding
    nothing; on ea88bda2 it still read a finite but contradictory quantity (ordered at or below
    zero, a negative fill, overfilled) as a known remainder. Either way it sent the refused
    size again. Now the reservation is unknown and visible (EXIT_RESERVATION_UNKNOWN, counted):
    nothing is sized from the book, the refused size is not sent again, the guard still owes
    its exit, and it sends the right size once the position states its free quantity or the
    ambiguous order ends and the page holds only what it can verify.
    """
    sim, guard = _plain_flattening(tmp_path, long, 10)
    limit = _owner_pending_cancel(sim, long, 2, 150.0)
    known = _owner_pending_cancel(sim, long, 1, 151.0) if beside else None
    reserved_known = 1 if beside else 0
    stated = {"free": False}
    real_position = sim.get_open_position
    real_orders = sim.get_orders
    update = _UNKNOWN_REMAINDERS.get(case)
    page = {"as read": update}
    served: list[Any] = []  # the rows of the ambiguous order the page served

    def get_open_position(symbol: str) -> Any:
        answer = real_position(symbol)
        return answer if stated["free"] else _with_field(answer, _MISSING, long)

    def get_orders(*args: Any, **kwargs: Any) -> Any:
        answer = real_orders(*args, **kwargs)
        if page["as read"] is None or not isinstance(answer, list):
            return answer
        rows = [
            type(order).model_validate({**order.model_dump(), **page["as read"]})
            if str(order.id) == str(limit.id)
            else order
            for order in answer
        ]
        served.extend(row for row in rows if str(row.id) == str(limit.id))
        return rows

    monkeypatch.setattr(sim, "get_open_position", get_open_position)
    monkeypatch.setattr(sim, "get_orders", get_orders)
    # What the guard's reservation sum was given and found, call by call.
    consumed: list[tuple[list[Any], Decimal | None]] = []
    real_reserving = execution._reserving_exit_side_qty

    def reserving(orders: Any, symbol: str, exit_side: str) -> Decimal | None:
        orders = list(orders)
        found = real_reserving(orders, symbol, exit_side)
        consumed.append((orders, found))
        return found

    monkeypatch.setattr(execution, "_reserving_exit_side_qty", reserving)
    counters = guard.lane.counters
    since = len(sim.call_log)
    tiers._tick(guard, "100.00", "RTH")
    assert ladder._refused_for_quantity(sim, since) == ["submit_order"] and _exit_qtys(sim) == []
    assert guard.exit_fallback_size_refused is True
    if case == "partially filled (control)":
        sim.fill_partial(limit.id, 1)  # one of the two fills: nine held, one still reserved
    if case == "verified empty book (control)":
        sim.complete_cancel(limit.id)  # the page now holds nothing on the symbol
    unknown_before = counters.get("exit_reservation_unknown_total", 0)
    for _ in range(2 if update is not None else 1):
        tiers._tick(guard, "100.00", "RTH")
    # Never the refused size again, whatever the page says.
    assert ladder._refused_for_quantity(sim, since) == ["submit_order"], case
    if update is not None:
        # Visible, nothing sized from the ambiguous book, and the exit still owed.
        assert _exit_qtys(sim) == [], case
        assert guard.protection_fault_code == "EXIT_RESERVATION_UNKNOWN"
        assert counters.get("exit_reservation_unknown_total", 0) == unknown_before + 2
        assert guard.exit_fallback_size_refused is True
        assert guard.reverse_flatten is True and not guard.lifecycle_closed
        if recovery == "free quantity stated":
            stated["free"] = True  # the broker states the free shares again
            expected = 10 - 2 - reserved_known
        elif recovery == "same GTC order works again the next day":
            # Inject a later GTC partial on the page only. The simulator order underneath
            # remains DAY pending cancel until complete_cancel. This checks cancel routing.
            paused_at = sim.inspect_order(limit.id).updated_at
            page["as read"] = {
                "status": "partially_filled",
                "time_in_force": "gtc",
                "qty": "3",
                "filled_qty": "1",
                "updated_at": paused_at + timedelta(days=1),
            }
            expected = 10 - reserved_known
            served.clear()
            calls_before = len(sim.call_log)
            # A working order holds shares the flatten needs: the guard releases it (its cancel
            # goes to that very order) rather than sizing around it, and sends nothing this run.
            tiers._tick(guard, "100.00", "RTH")
            assert _exit_qtys(sim) == [], (case, recovery)
            again = served[-1]
            assert str(again.id) == str(limit.id)
            assert execution._enum_text(again.time_in_force) == "gtc"
            assert execution._enum_text(again.status) == "partially_filled"
            assert again.updated_at > paused_at
            cancels = [
                call for call in sim.call_log[calls_before:] if call.name == "cancel_order_by_id"
            ]
            assert [call.path for call in cancels] == [f"/orders/{limit.id}"], cancels
            sim.complete_cancel(limit.id)  # the cancel takes effect; the page is verifiable
        else:
            sim.complete_cancel(limit.id)  # the ambiguous order ends; the page is verifiable
            expected = 10 - reserved_known
        if recovery != "same GTC order works again the next day":
            assert guard.exit_act_owed("RTH")
            assert guard._ladder_read_class("RTH") == (1, True)
            ladder._spend_read_room(guard.lane)
        tiers._tick(guard, "100.00", "RTH")
        assert _exit_qtys(sim) == [Decimal(expected)], (case, recovery)
        assert guard.protection_fault_code != "EXIT_RESERVATION_UNKNOWN"
        if recovery == "same GTC order works again the next day":
            # Sized on the verified page that is left: the known order's remainder alone.
            assert consumed[-1][1] == Decimal(reserved_known)
    else:
        expected = {
            "known quantity (control)": 8,
            "partially filled (control)": 8,  # nine held less the one still reserved
            "verified empty book (control)": 10,
        }[case]
        assert _exit_qtys(sim) == [Decimal(expected)], case
        assert counters.get("exit_reservation_unknown_total", 0) == unknown_before
    assert ladder._refused_for_quantity(sim, since) == ["submit_order"]
    assert known is None or sim.inspect_order(known.id).status.value == "pending_cancel"
    position = sim.inspect_position("NVDA")
    held = Decimal("0") if position is None else Decimal(str(position.qty))
    assert held == 0 or (held > 0) is long, held


def _book_order(side: str, **changes: Any) -> Any:
    """A pending-cancel order as alpaca-py 0.45.0 validates it, read through the page reader."""
    at = datetime(2026, 1, 6, 17, tzinfo=UTC)
    raw: dict[str, Any] = {
        "id": UUID(int=1),
        "client_order_id": "synthetic-only",
        "created_at": at,
        "updated_at": at,
        "submitted_at": at,
        "order_class": "simple",
        "time_in_force": "day",
        "status": "pending_cancel",
        "extended_hours": False,
        "symbol": "SYNX",
        "side": side,
        "qty": "2",
        "filled_qty": "0",
        "type": "limit",
        "asset_class": "us_equity",
    }
    raw.update(changes)
    order = Order.model_validate(raw)
    book, complete = execution._read_open_order_book(SimpleNamespace(get_orders=lambda _r: [order]))
    assert complete is True and book == [order]
    return order


@pytest.mark.parametrize("side", ["buy", "sell"])
@pytest.mark.parametrize(
    "changes",
    [{"qty": "-2"}, {"qty": "0"}, {"filled_qty": "3"}, {"filled_qty": "-1"}],
    ids=["negative quantity", "zero quantity", "overfilled", "negative filled"],
)
def test_a_contradictory_order_quantity_is_an_unknown_reservation(
    side: str, changes: dict[str, Any]
) -> None:
    """The four finite pairs the SDK and the page reader accept: unknown, not a remainder."""
    order = _book_order(side, **changes)
    assert execution._reserving_exit_side_qty([order], "SYNX", side) is None
    known = _book_order(side, id=UUID(int=2), qty="1")
    assert execution._reserving_exit_side_qty([known, order], "SYNX", side) is None


@pytest.mark.parametrize("side", ["buy", "sell"])
@pytest.mark.parametrize(
    ("changes", "expected"),
    [
        ({}, Decimal("2")),
        ({"filled_qty": "1"}, Decimal("1")),
        ({"filled_qty": "0.25"}, Decimal("1.75")),
        ({"filled_qty": "2"}, Decimal("0")),  # filled equal to ordered is not overfilled
        ({"qty": None, "notional": "200"}, None),
        ({"qty": "NaN"}, None),
        ({"filled_qty": "NaN"}, None),
    ],
    ids=["ordinary", "partial", "fractional", "filled whole", "notional", "bad qty", "bad filled"],
)
def test_the_reservation_of_well_formed_and_unknown_orders_controls(
    side: str, changes: dict[str, Any], expected: Decimal | None
) -> None:
    order = _book_order(side, **changes)
    assert execution._reserving_exit_side_qty([order], "SYNX", side) == expected


def _status_order(side: str, status: str, **changes: Any) -> Any:
    """``_book_order`` in another state (the companion probe of the open-states case)."""
    order = _book_order(side, status=status, **changes)
    assert execution._enum_text(order.status) == status
    return order


@pytest.mark.parametrize("side", ["sell", "buy"])
@pytest.mark.parametrize(
    "status", ["stopped", "accepted_for_bidding", "new", "pending_cancel", "held"]
)
def test_the_sdk_and_read_path_of_open_states_are_as_they_were(side: str, status: str) -> None:
    """Characterization, unchanged: neither the remainder nor the working set is widened."""
    order = _status_order(side, status)
    assert execution._order_remaining_qty(order) == Decimal("2")
    working = execution._exit_side_orders([order], "SYNX", side)
    assert working == ([order] if status == "new" else [])


@pytest.mark.parametrize("side", ["sell", "buy"])
@pytest.mark.parametrize("status", ["stopped", "accepted_for_bidding"])
@pytest.mark.parametrize("adjacent", [False, True], ids=["alone", "beside a known one"])
def test_stopped_and_accepted_for_bidding_have_unknown_reservations(
    side: str, status: str, adjacent: bool
) -> None:
    orders = [_status_order(side, status)]
    if adjacent:
        orders.append(_status_order(side, "pending_cancel", id=UUID(int=2), qty="1"))
    assert execution._reserving_exit_side_qty(orders, "SYNX", side) is None


@pytest.mark.parametrize("side", ["sell", "buy"])
def test_the_reservation_boundaries_controls(side: str) -> None:
    other = "buy" if side == "sell" else "sell"
    active = _status_order(side, "new")
    cancel = _status_order(side, "pending_cancel", filled_qty="1")
    held = _status_order(side, "held")
    other_order = _status_order(other, "stopped")
    reserve = execution._reserving_exit_side_qty
    assert reserve([], "SYNX", side) == 0
    assert reserve([active], "SYNX", side) == Decimal("2")
    assert reserve([cancel], "SYNX", side) == Decimal("1")
    assert reserve([held], "SYNX", side) == 0
    assert reserve([other_order], "SYNX", side) == 0
    assert reserve([active], "ALT", side) == 0
    # Ended (these orders are day orders, so done for the day is ended too) ...
    for ended in ("filled", "canceled", "expired", "rejected", "replaced", "done_for_day"):
        assert reserve([_status_order(side, ended)], "SYNX", side) == 0, ended
    # ... but a good-till-cancelled order done for the day is only paused: unknown, not zero.
    paused = _status_order(side, "done_for_day", time_in_force="gtc")
    assert reserve([paused], "SYNX", side) is None


@pytest.mark.parametrize("side", ["sell", "buy"])
@pytest.mark.parametrize("tif", ["gtc", "day"])
def test_an_order_done_for_the_day_keeps_its_time_in_force_and_remainder(
    side: str, tif: str
) -> None:
    """Characterization: the page keeps the state and the validity; nothing shared changes."""
    order = _status_order(side, "done_for_day", time_in_force=tif, qty="10", filled_qty="2")
    assert execution._enum_text(order.time_in_force) == tif
    assert execution._order_remaining_qty(order) == Decimal("8")
    assert execution._exit_side_orders([order], "SYNX", side) == []
    assert execution._enum_text(order.status) not in execution.TERMINAL


@pytest.mark.parametrize("side", ["sell", "buy"])
@pytest.mark.parametrize("neighbor", [False, True], ids=["alone", "beside a known one"])
def test_a_good_till_cancelled_order_done_for_the_day_is_an_unknown_reservation(
    side: str, neighbor: bool
) -> None:
    """Paused with eight of ten left: unknown, not zero; the known order alone is its own."""
    paused = _status_order(side, "done_for_day", time_in_force="gtc", qty="10", filled_qty="2")
    others = [_status_order(side, "pending_cancel", id=UUID(int=2), qty="1")] if neighbor else []
    reserve = execution._reserving_exit_side_qty
    assert reserve([paused, *others], "SYNX", side) is None
    assert reserve(others, "SYNX", side) == Decimal(int(neighbor))


@pytest.mark.parametrize("side", ["sell", "buy"])
def test_a_good_till_cancelled_order_that_works_again_is_its_remainder(side: str) -> None:
    """The next day the same order is listed partially filled: its eight are known again."""
    paused = _status_order(side, "done_for_day", time_in_force="gtc", qty="10", filled_qty="2")
    again = _status_order(
        side,
        "partially_filled",
        time_in_force="gtc",
        qty="10",
        filled_qty="2",
        updated_at=paused.updated_at + timedelta(days=1),
    )
    assert again.id == paused.id and again.updated_at > paused.updated_at
    assert execution._exit_side_orders([again], "SYNX", side) == [again]
    assert execution._reserving_exit_side_qty([again], "SYNX", side) == Decimal("8")


@pytest.mark.parametrize("side", ["sell", "buy"])
def test_a_day_order_done_for_the_day_is_ended(side: str) -> None:
    done = _status_order(side, "done_for_day", time_in_force="day", qty="10", filled_qty="2")
    assert execution._reserving_exit_side_qty([done], "SYNX", side) == 0


def test_the_shared_remainder_and_stop_coverage_keep_their_meaning() -> None:
    """The stricter check is the reservation's alone: the shared helper is unchanged.

    An overfilled stop does not cover the position, and a stop of unknown quantity is still
    taken as covering it (the stop check's own rule), as on main.
    """
    overfilled = _book_order("sell", filled_qty="3")
    unknown = _book_order("sell", qty=None, notional="200")
    assert execution._order_remaining_qty(overfilled) == Decimal("0")
    assert execution._order_remaining_qty(_book_order("sell", filled_qty="-1")) == Decimal("3")
    assert not execution._stop_covers_position(overfilled, Decimal("10"))
    assert execution._stop_covers_position(unknown, Decimal("10"))


# ============================================================================================
# P2: a 422 is charged to the order whose cancel raised it
# ============================================================================================


@pytest.mark.parametrize("other_only", [False, True])
def test_a_422_on_one_entrys_rest_is_not_charged_to_another_lanes_entry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, other_only: bool
) -> None:
    """Two entries rest unfilled past sixty seconds, A on the first lane and B on the second.

    The rebuild starts for both orders or for B alone. A aborts two restores with 422.
    While A is held the next restore must reach B, without a third attempt on A.
    """
    monkeypatch.setattr(execution, "LEDGER_REBUILD_MIN_INTERVAL_SECS", 3600.0)
    sims = ladder._resting_sims()
    first, second = ladder._LANES[0], ladder._LANES[1]
    for sim in sims.values():
        sim.set_price("NVDA", "100.00")
        sim.set_price("AMD", "50.00")
    seen: dict[str, Any] = {}

    def entries(ctx: SimpleNamespace) -> None:
        for acct, symbol, price in ((first, "NVDA", "100.00"), (second, "AMD", "50.00")):
            placed = ctx.farm.lanes[acct].submit_guarded_entry(
                symbol=symbol,
                side="LONG",
                ref_price=Decimal(price),
                session="PRE_MARKET",
                client_order_id=f"noesis-entry-rest-422-{symbol.lower()}",
            )
            assert placed is not None
            seen[symbol] = placed["broker_order_id"]

    def sixty_seconds_later(ctx: SimpleNamespace) -> None:
        for acct, symbol in ((first, "NVDA"), (second, "AMD")):
            order_id = seen[symbol]
            ladder._backdate(sims[acct]._orders[UUID(str(order_id))], 61.0)
            ladder._backdate(ctx.guards[symbol].parent, 61.0)
        sims[first].fail_next("cancel_order_by_id", 422, times=50)

    if other_only:
        real_requests = execution._entry_rest_rebuild_requests

        def only_b(*args: Any, **kwargs: Any) -> dict[str, tuple[str, bool]]:
            return {
                k: v
                for k, v in real_requests(*args, **kwargs).items()
                if k.startswith(second + ":")
            }

        monkeypatch.setattr(execution, "_entry_rest_rebuild_requests", only_b)
    run = ladder._supervise(tmp_path, sims, {3: entries, 6: sixty_seconds_later}, ticks=14)
    on_a = ladder._published_counters(run.status, first)
    on_b = ladder._published_counters(run.status, second)
    assert on_a["exit_cancel_422_entry"] >= 2 and on_a["exit_cancel_422_total"] >= 2
    assert on_b.get("exit_cancel_422_entry", 0) == 0
    assert on_b.get("exit_cancel_422_total", 0) == 0
    assert len(sims[first].calls("cancel_order_by_id")) == on_a["exit_cancel_422_entry"] == 2
    assert [c.path for c in sims[second].calls("cancel_order_by_id")] == [f"/orders/{seen['AMD']}"]
    assert sims[second].inspect_order(seen["AMD"]).status.value == "canceled"


# ============================================================================================
# P1: every request of a rebuild's restore and adoption is charged to its lane
#
# The rebuild charges its account refresh (three reads a lane) and the pair of its stop check
# (two) up front. What restore and adoption ask for besides (the open-order list of a lane
# with an adopted guard, the entry order of an owned guard by client id and by id, each hop
# along a replacement chain, the asset of a position adopted now, the cancel of an entry's
# unfilled rest) is now charged as it is sent: a read slot above the floor, else one of the
# lane's reads without a slot under the shared cap; an order call an exit slot. Each case
# compares the simulator's own log with what the lane was charged.
# ============================================================================================


def _positions(farm: pf.PaperFarmCoordinator) -> dict[str, dict[str, Any]]:
    return {
        acct: {str(pos.symbol): pos for pos in lane.trading_client.get_all_positions()}
        for acct, lane in farm.lanes.items()
    }


_CHARGE_COUNTERS = (
    "rebuild_reads_slotted_total",
    "rebuild_reads_unslotted_total",
    "rebuild_reads_over_cap_total",
    "rebuild_order_calls_slotted_total",
    "rebuild_order_calls_unslotted_total",
)


def _charged_restore_and_adoption(
    farm: pf.PaperFarmCoordinator, guards: dict[str, execution.Guard], session: str
) -> tuple[dict[str, execution.Guard], dict[str, Any]]:
    """Restore and adopt as the supervisor's rebuilds do; what the first lane sent and paid."""
    lane = farm.lanes[ladder._ACCOUNT]
    sim = lane.trading_client
    positions = _positions(farm)
    since = len(sim.call_log)
    used = ladder._used(lane)
    stamps = len(lane.__dict__.get("_exit_unslotted_stamps", ()))
    before = {name: lane.counters.get(name, 0) for name in _CHARGE_COUNTERS}
    # On 3d234f2 there is no such context: nothing was charged.
    charging = getattr(execution, "_charging_rebuild_requests", None)
    with charging(farm) if charging is not None else contextlib.nullcontext():
        rebuilt = execution.restore_guards(farm, positions, existing_guards=guards)
        execution.adopt_unmanaged_broker_positions(
            farm, rebuilt, positions=positions, session=session, attach_stops=False
        )
    assert lane.trading_client is sim  # the lane's own client is back
    wrapper = getattr(execution, "_ChargedRebuildClient", ())  # () on 3d234f2: none exists
    for guard in rebuilt.values():  # and no guard kept the charging one
        assert not any(isinstance(value, wrapper) for value in vars(guard).values()), guard.symbol
    calls = sim.call_log[since:]
    return rebuilt, {
        "reads": [call.name for call in calls if call.kind == "read"],
        "order_calls": [call.name for call in calls if call.kind == "mutating"],
        "slots": ladder._used(lane) - used,
        "unslotted": len(lane.__dict__.get("_exit_unslotted_stamps", ())) - stamps,
        **{name: lane.counters.get(name, 0) - before[name] for name in _CHARGE_COUNTERS},
    }


def test_an_unchanged_adopted_guard_has_its_open_order_list_charged(tmp_path: Path) -> None:
    farm, _sim, guards = ladder._adopted(tmp_path)
    _rebuilt, paid = _charged_restore_and_adoption(farm, guards, ladder._SESSION)
    assert paid["reads"] == ["get_orders"] and paid["order_calls"] == []
    assert paid["slots"] == 1 == paid["rebuild_reads_slotted_total"]


def test_an_owned_guard_has_its_entry_reads_charged(tmp_path: Path) -> None:
    farm, _sim, guard = ladder._owned_on_a_farm(tmp_path)
    _rebuilt, paid = _charged_restore_and_adoption(farm, {"NVDA": guard}, "RTH")
    assert paid["reads"] == ["get_order_by_client_id", "get_order_by_id"]
    assert paid["slots"] == 2 == paid["rebuild_reads_slotted_total"]


def test_each_hop_along_a_replacement_chain_is_charged(tmp_path: Path) -> None:
    farm, sim, guard = ladder._owned_on_a_farm(tmp_path)
    # The owner (or a ratchet) replaced the stop leg twice: a chain of three.
    stop_id = guard.child.id
    for price in ("97.0", "97.5"):
        stop_id = sim.replace_order_by_id(stop_id, ReplaceOrderRequest(stop_price=float(price))).id
        sim.complete_replace(stop_id)  # the leg works again before the next replace
    rebuilt, paid = _charged_restore_and_adoption(farm, {"NVDA": guard}, "RTH")
    # The entry by client id, then by id with its legs, then one read per hop (two replaces).
    assert paid["reads"] == ["get_order_by_client_id", *["get_order_by_id"] * 3], paid["reads"]
    assert paid["slots"] == len(paid["reads"]) == paid["rebuild_reads_slotted_total"]
    assert rebuilt["NVDA"].child is not None and str(rebuilt["NVDA"].child.id) == str(stop_id)


def test_a_position_adopted_by_the_rebuild_has_its_requests_charged(tmp_path: Path) -> None:
    farm, sim, guards = ladder._adopted(tmp_path)
    sim.open_position("AMD", 5, "50.00")
    rebuilt, paid = _charged_restore_and_adoption(farm, guards, ladder._SESSION)
    assert "AMD" in rebuilt
    # The restore's list of the changed lane, then the asset of the whole-share symbol adopted.
    assert paid["reads"] == ["get_orders", "get_asset"] and paid["order_calls"] == []
    assert paid["slots"] == len(paid["reads"]) == paid["rebuild_reads_slotted_total"]


def test_the_cancel_of_an_entrys_rest_by_the_restore_takes_an_exit_slot(tmp_path: Path) -> None:
    farm, sim = ladder._paper_farm(tmp_path)
    sim.set_price("NVDA", "100.00")
    lane = farm.lanes[ladder._ACCOUNT]
    placed = lane.submit_guarded_entry(
        symbol="NVDA",
        side="LONG",
        ref_price=Decimal("100.00"),
        session=ladder._SESSION,
        client_order_id="noesis-entry-rest-charged",
    )
    assert placed is not None
    ladder._backdate(sim._orders[UUID(str(placed["broker_order_id"]))], 61.0)
    _rebuilt, paid = _charged_restore_and_adoption(farm, {}, ladder._SESSION)
    assert paid["order_calls"] == ["cancel_order_by_id"]
    assert paid["rebuild_order_calls_slotted_total"] == 1
    assert paid["slots"] == len(paid["reads"]) + 1


@pytest.mark.parametrize("cap_left", [20, 0], ids=["under the cap", "at the cap"])
def test_a_rebuild_at_the_floor_charges_the_cap_and_never_the_reserve(
    tmp_path: Path, cap_left: int
) -> None:
    """The lane stands at the re-peg floor: no read slot is left for the rebuild's class.

    The restore's reads take reads without a slot under the shared cap and no slot at all, so
    the exit reserve and the slots above it are as they were. At the cap they are still sent
    (a restore is never cut off half-way) and counted as over the cap.
    """
    farm, _sim, guard = ladder._owned_on_a_farm(tmp_path)
    lane = guard.lane
    ladder._starve_to(lane, 0)
    for _ in range(execution.EXIT_UNSLOTTED_READS_MAX_PER_MINUTE - cap_left):
        assert execution._unslotted_exit_read_allowed(lane, time.time())
    headroom = execution.unused_entry_modify_rpm_headroom(lane)
    _rebuilt, paid = _charged_restore_and_adoption(farm, {"NVDA": guard}, "RTH")
    assert paid["slots"] == 0 and execution.unused_entry_modify_rpm_headroom(lane) == headroom
    if cap_left:
        assert paid["unslotted"] == len(paid["reads"]) == paid["rebuild_reads_unslotted_total"]
    else:
        assert paid["unslotted"] == 0
        assert paid["rebuild_reads_over_cap_total"] == len(paid["reads"]) == 2


@pytest.mark.parametrize("scenario", ["normal", "five", "missing"])
def test_the_rebuild_of_a_new_scan_charges_every_read_it_sends(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, scenario: str
) -> None:
    """The supervisor's own rebuild, with one unchanged adopted guard on the first lane.

    The account refresh, the restore's open-order list and the stop check's pair: six reads on
    that lane and six slots taken; five and five on the flat lanes. (On 3d234f2 the restore's
    list was sent without a slot: six reads for five slots.)
    """
    sims = ladder._resting_sims()
    sims[ladder._ACCOUNT].open_position("AMD", 10, "50.00")
    marks: dict[str, dict[str, int]] = {}
    used: dict[str, dict[str, int]] = {}
    short = ladder._LANES[2]
    scan_path = tmp_path / "manifests" / tiers._SCAN_MANIFEST

    def budget(ctx: SimpleNamespace, name: str) -> None:
        used[name] = {acct: ladder._used(lane) for acct, lane in ctx.farm.lanes.items()}

    def starve(ctx: SimpleNamespace) -> None:
        ladder._starve_to(ctx.farm.lanes[short], execution.REBUILD_READS_ACCOUNT_REFRESH - 1)
        scan_path.write_text(
            json.dumps(tiers._scan_with_one_mover("PRE_MARKET", "LONG")[0]), encoding="utf-8"
        )

    def freed(ctx: SimpleNamespace) -> None:
        for lane in ctx.farm.lanes.values():
            _fresh_budget(lane)
        lane = ctx.farm.lanes[ladder._ACCOUNT]
        if scenario == "five":
            ladder._starve_to(lane, 5)
        if scenario == "missing":
            real = execution._read_broker_snapshots

            def disappear(*args: Any, **kwargs: Any) -> Any:
                monkeypatch.setattr(execution, "_read_broker_snapshots", real)
                sim = sims[ladder._ACCOUNT]
                sim.external_cancel(tiers._resting_stops(sim, "AMD")[0].id)
                return real(*args, **kwargs)

            monkeypatch.setattr(execution, "_read_broker_snapshots", disappear)
        ladder._marker(sims, marks, "freed")(ctx)
        budget(ctx, "freed")

    def rebuilt(ctx: SimpleNamespace) -> None:
        ladder._marker(sims, marks, "rebuilt")(ctx)
        budget(ctx, "rebuilt")
        lane = ctx.farm.lanes[ladder._ACCOUNT]
        if scenario == "five":
            used["floor"] = {
                "room": execution.unused_entry_modify_rpm_headroom(lane)
                - execution.effective_passive_entry_repeg_min_headroom_rpm(lane),
                "extra": lane.counters.get("rebuild_reads_unslotted_total", 0),
            }

    ladder._supervise(tmp_path, sims, {2: starve, 4: freed, 5: rebuilt}, ticks=6, cadence=3600.0)
    for acct, sim in sims.items():
        names = ladder._read_names(sim, marks["freed"][acct], marks["rebuilt"][acct])
        restore = ["get_orders"] if acct == ladder._ACCOUNT else []
        missing = scenario == "missing" and acct == ladder._ACCOUNT
        verify = ["get_open_position", "get_order_by_id", "get_orders"] if missing else []
        assert names == [*ladder._ACCOUNT_REFRESH, *restore, *ladder._STOP_CHECK_PAIR, *verify], (
            acct
        )
        if missing:
            assert tiers._stop_cover_qty(sim, "AMD") == 10
            assert (
                sum(
                    c.name == "submit_order"
                    for c in sim.call_log[marks["freed"][acct] : marks["rebuilt"][acct]]
                )
                == 1
            )
        extra = int(scenario == "five" and acct == ladder._ACCOUNT)
        assert used["rebuilt"][acct] - used["freed"][acct] == len(names) + int(missing) - extra, (
            acct
        )
    if scenario == "five":
        assert used["floor"] == {"room": 0, "extra": 1}


@pytest.mark.parametrize("missing_after_fill", [False, True], ids=["at-cancel", "after-fill"])
@pytest.mark.parametrize("long", [True, False])
def test_pending_gtc_cancel_then_missing_free_quantity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, long: bool, missing_after_fill: bool
) -> None:
    sim, guard = _plain_flattening(tmp_path, long, 10)
    limit = sim.submit_order(
        LimitOrderRequest(
            symbol="NVDA",
            qty=2,
            side=OrderSide.SELL if long else OrderSide.BUY,
            limit_price=150.0 if long else 50.0,
            time_in_force=TimeInForce.GTC,
        )
    )
    sim.defer_cancels(limit.id, show_pending_cancel=True)
    position = sim.get_open_position

    def changing(symbol: str) -> Any:
        answer = position(symbol)
        if sim.inspect_order(limit.id).status.value == "pending_cancel" and (
            not missing_after_fill or abs(Decimal(str(answer.qty))) == 2
        ):
            return _with_field(answer, _MISSING, long)
        return answer

    monkeypatch.setattr(sim, "get_open_position", changing)
    mark = len(sim.call_log)
    for _ in range(2):
        tiers._tick(guard, "100.00", "RTH")
        assert not ladder._refused_for_quantity(sim, mark)
        assert ladder._reads(sim, mark)[-1] == "get_open_position"
    assert sim.inspect_order(limit.id).status.value == "pending_cancel"
    assert _exit_qtys(sim) == [Decimal(8)]

    sim.fill(ladder._exit_orders(sim)[0].id)
    tick_three = len(sim.call_log)
    tiers._tick(guard, "100.00", "RTH")
    assert not [call for call in sim.call_log[tick_three:] if call.name == "submit_order"]
    assert guard.exit_release_unverified and guard.exit_act_owed("RTH")
    assert sim.inspect_order(limit.id).status.value == "pending_cancel"
    sim.complete_cancel(limit.id)
    tiers._tick(guard, "100.00", "RTH")
    assert ladder._reads(sim, tick_three)[-1] == "get_open_position"
    assert _exit_qtys(sim) == [Decimal(8), Decimal(2)]
    assert not guard.exit_release_unverified
    assert not ladder._refused_for_quantity(sim, mark)


@pytest.mark.parametrize("long", [True, False], ids=["long", "short"])
@pytest.mark.parametrize(
    ("reserved", "cancel", "fill"),
    [
        pytest.param(2, "working", False, id="1A"),
        pytest.param(5, "working", False, id="1B"),
        pytest.param(2, "pending", False, id="2B-working"),
        pytest.param(2, "pending", True, id="2B-filled"),
        pytest.param(2, "deferred", True, id="1A-deferred"),
        pytest.param(2, "retained", True, id="no-release-permission"),
    ],
)
def test_residual_gtc_retry_without_free_quantity(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    long: bool,
    reserved: int,
    cancel: str,
    fill: bool,
) -> None:
    """Ten held, five under an executable stop. Release only the working owner limit."""
    sim, guard, stop, price = ladder._residual(tmp_path, long=long)
    limit = sim.submit_order(
        LimitOrderRequest(
            symbol="NVDA",
            qty=reserved,
            side=OrderSide.SELL if long else OrderSide.BUY,
            limit_price=150.0 if long else 50.0,
            time_in_force=TimeInForce.GTC,
        )
    )
    # The crossed-price path permits release only with a confirmed late stop fill.
    # The review's working-limit probes require that permission. Keep a control without it.
    guard.deferred_late_own_fill_confirmed = cancel in {"working", "deferred"}
    if cancel in {"pending", "deferred"}:
        sim.defer_cancels(limit.id, show_pending_cancel=True)
    if cancel == "pending":
        sim.cancel_order_by_id(limit.id)
    position = sim.get_open_position
    monkeypatch.setattr(
        sim, "get_open_position", lambda symbol: _with_field(position(symbol), _MISSING, long)
    )
    mark = len(sim.call_log)
    tiers._tick(guard, price, "RTH")
    assert ladder._refused_for_quantity(sim, mark) == ["submit_order"]
    assert guard.exit_fallback_size_refused
    assert guard.deferred_residual_allow_nonstop_release == (cancel in {"working", "deferred"})
    retry = len(sim.call_log)
    tiers._tick(guard, price, "RTH")
    assert ladder._reads(sim, retry)[-1] == "get_open_position"
    if cancel != "working":
        assert _exit_qtys(sim) == [Decimal(3)]
        if fill:
            sim.fill(ladder._exit_orders(sim)[0].id)
        tick_three = len(sim.call_log)
        tiers._tick(guard, price, "RTH")
        assert not [call for call in sim.call_log[tick_three:] if call.name == "submit_order"]
        assert guard.exit_fallback_size_refused and guard.exit_act_owed("RTH")
        status = "new" if cancel == "retained" else "pending_cancel"
        assert sim.inspect_order(limit.id).status.value == status
        cancels = [call for call in sim.call_log[retry:] if call.name == "cancel_order_by_id"]
        assert len(cancels) == int(cancel == "deferred")
        assert guard.exit_release_unverified == (cancel == "deferred")
        if cancel == "retained":
            sim.external_cancel(limit.id)
        else:
            sim.complete_cancel(limit.id)
        tiers._tick(guard, price, "RTH")
        assert _exit_qtys(sim) == [Decimal(3), Decimal(2)]
    else:
        assert sim.inspect_order(limit.id).status.value == "canceled"
        names = [call.name for call in sim.call_log[retry:]]
        assert names[names.index("cancel_order_by_id") :] == [
            "cancel_order_by_id",
            "get_orders",
            "get_open_position",
            "submit_order",
        ]
        assert _exit_qtys(sim) == [Decimal(5)]
    assert not guard.exit_fallback_size_refused and not guard.exit_release_unverified
    assert ladder._refused_for_quantity(sim, mark) == ["submit_order"]
    assert sim.inspect_order(stop.id).status.value == "new"
    assert tiers._stop_cover_qty(sim, "NVDA") == 5


@pytest.mark.parametrize("case", ["residual", "unknown residual", "opposite buy"])
def test_retry_sizing_after_uncertain_403(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case: str
) -> None:
    residual = case != "opposite buy"
    if residual:
        sim, guard, _stop, price = ladder._residual(tmp_path)
    else:
        sim, guard = _plain_flattening(tmp_path, True, 10)
        price = Decimal("100")
        buy = sim.submit_order(
            LimitOrderRequest(
                symbol="NVDA",
                qty=1,
                side=OrderSide.BUY,
                limit_price=50.0,
                time_in_force=TimeInForce.DAY,
            )
        )
    limit = sim.submit_order(
        LimitOrderRequest(
            symbol="NVDA",
            qty=2,
            side=OrderSide.SELL,
            limit_price=150.0,
            time_in_force=TimeInForce.GTC,
        )
    )
    sim.defer_cancels(limit.id, show_pending_cancel=True)
    sim.cancel_order_by_id(limit.id)
    position = sim.get_open_position
    orders = sim.get_orders

    def missing(symbol: str) -> Any:
        return _with_field(position(symbol), _MISSING, True)

    def page(*args: Any, **kwargs: Any) -> Any:
        return [
            o.model_copy(update={"qty": None}) if o.id == limit.id and case != "residual" else o
            for o in orders(*args, **kwargs)
        ]

    monkeypatch.setattr(sim, "get_open_position", missing)
    monkeypatch.setattr(sim, "get_orders", page)
    mark = len(sim.call_log)
    tiers._tick(guard, price, "RTH")
    assert ladder._refused_for_quantity(sim, mark) == ["submit_order"]
    assert guard.exit_fallback_size_refused
    if not residual:
        assert sim.inspect_order(buy.id).status.value == "canceled"
    tiers._tick(guard, price, "RTH")
    assert ladder._refused_for_quantity(sim, mark) == ["submit_order"]
    if residual:
        assert tiers._stop_cover_qty(sim, "NVDA") == 5
    if case == "residual":
        assert _exit_qtys(sim) == [Decimal(3)]
    else:
        assert _exit_qtys(sim) == [] and guard.exit_act_owed("RTH")
        assert guard.protection_fault_code == "EXIT_RESERVATION_UNKNOWN"
        sim.complete_cancel(limit.id)
        tiers._tick(guard, price, "RTH")
        assert _exit_qtys(sim) == [Decimal(5 if residual else 10)]


@pytest.mark.parametrize("live", [True, False], ids=["funded", "paper"])
@pytest.mark.parametrize("cancelled_first", [False, True], ids=["before_cancel", "before_submit"])
def test_armed_flip_rechecks_unadopted_pair_on_each_act(
    tmp_path: Path, live: bool, cancelled_first: bool
) -> None:
    if live:
        sim = tiers._live_sim(session="RTH")
        farm, lane = tiers._live_farm(tmp_path / "live", sim)
    else:
        farm, sim = ladder._paper_farm(tmp_path, "RTH", auto_fill=True)
        lane = farm.lanes[ladder._ACCOUNT]
    sim.open_position(_SOXL, 82, "20.00")
    guards: dict[str, execution.Guard] = {}
    (guard,) = execution.adopt_unmanaged_broker_positions(farm, guards, session="RTH")
    start = datetime.now(UTC)
    for seconds in (0, 100, 200):
        execution.apply_regime_flip_policy(
            guards,
            market_regime=-1,
            rows={},
            session="RTH",
            generation_utc=start + timedelta(seconds=seconds),
        )
    assert guard.regime_flip_flatten and guard.reverse_flatten
    if cancelled_first:
        tiers._tick(guard, "20.00", "RTH")
        assert tiers._stop_cover_qty(sim, _SOXL) == 0
    sim.open_position(_SOXS, 24, "30.00")
    ladder._starve_to(lane, 4)
    assert not execution._take_last_class_rebuild_slots(
        farm, 3, "scan", lambda *a: None, room_for=2, consume=False
    )
    # Before submit there is no intervening scan to discover the partner.
    if not cancelled_first:
        execution.apply_regime_flip_policy(
            guards,
            market_regime=-1,
            rows={},
            session="RTH",
            generation_utc=start + timedelta(seconds=300),
            defer_live_arming=True,
        )
    mark = len(sim.call_log)
    for _ in range(2):
        tiers._tick(guard, "20.00", "RTH")
    assert not [call for call in sim.call_log[mark:] if call.name == "cancel_order_by_id"]
    assert _sells(sim, _SOXL) == [] and tiers._position_qty(sim, _SOXL) == 82
    assert not guard.reverse_flatten and not guard.triggered
    assert guard.reverse_candidate is None


@pytest.mark.parametrize("live", [True, False], ids=["funded", "paper"])
@pytest.mark.parametrize("event", ["after adoption", "deferred", "owner close", "native fill"])
def test_supervisor_regime_hedge_and_withdrawal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, live: bool, event: str
) -> None:
    monkeypatch.setenv("LIVE_EXECUTION_ENABLED", "false")
    monkeypatch.setattr(execution.engine, "REGIME_FLIP_MIN_SECONDS", 0)
    sims = ladder._resting_sims("RTH")
    sim = tiers._live_sim(session="RTH") if live else sims[ladder._ACCOUNT]
    sim.set_price(_SOXL, "20.00")
    sim.set_price(_SOXS, "30.00")
    sim.open_position(_SOXL, 82, "20.00")
    scan_path = tmp_path / "manifests" / tiers._SCAN_MANIFEST
    seen: dict[str, Any] = {}

    def bearish(ctx: SimpleNamespace) -> None:
        _bearish_scan(scan_path)

    def qualifying(ctx: SimpleNamespace) -> None:
        if event == "after adoption":
            original = execution._read_broker_snapshots

            def buy(*args: Any, **kwargs: Any) -> Any:
                monkeypatch.setattr(execution, "_read_broker_snapshots", original)
                sim.open_position(_SOXS, 24, "30.00")
                return original(*args, **kwargs)

            monkeypatch.setattr(execution, "_read_broker_snapshots", buy)
        bearish(ctx)

    def after_scan(ctx: SimpleNamespace) -> None:
        guard = ctx.guards[_SOXL]
        seen["armed"] = guard.regime_flip_flatten and guard.reverse_candidate is not None
        if event == "after adoption":
            seen["unadopted"] = _SOXS not in ctx.guards
            for _ in range(2):
                tiers._tick(guard, "20.20", "RTH")
        elif event == "deferred":
            sim.open_position(_SOXS, 24, "30.00")
            ladder._starve_to(guard.lane, 4)
            bearish(ctx)

    def print_price(ctx: SimpleNamespace) -> None:
        if event == "deferred":
            guard = ctx.guards[_SOXL]
            if seen.get("printed"):
                time.sleep(1.05)
            guard.on_price(Decimal("20.20"), "RTH")
            seen["printed"] = guard.lane.counters.get("rebuild_deferred_total", 0)

    script: dict[int, Callable[[SimpleNamespace], Any]] = {
        2: bearish,
        3: bearish,
        4: qualifying,
        5: after_scan,
        6: print_price,
        7: print_price,
    }
    if not live:
        del script[2], script[3]
    # Pin both wall-clock timers above test duration so slow ticks skip coverage and REST fallback.
    run = tiers._run_p3_supervisor(
        tmp_path,
        sim if live else sims,
        session="RTH",
        ticks=7,
        script=script,
        cadence=3600.0,
        scan_doc=_bullish_scan(),
        constants={
            "GUARD_REST_POLL_SECS": 0.0,
            "GUARD_PRICE_REST_FALLBACK_SECS": 3600.0,
            "_minute_of_day_et": lambda _now: 11 * 60,
        },
    )
    if event in ("after adoption", "deferred"):
        assert not sim.calls("cancel_order_by_id")
        # A price ratchet may leave both the stop and its successor visible until settlement.
        sim.set_price(_SOXL, "20.20")
        sim.advance(1)
        assert tiers._position_qty(sim, _SOXL) == 82
        assert _sells(sim, _SOXL) == [] and tiers._stop_cover_qty(sim, _SOXL) == 82
        assert tiers._position_qty(sim, _SOXS) == 24
        if event == "after adoption":
            assert seen["unadopted"] and not seen["armed"]
        else:
            assert seen["armed"] and seen["printed"] >= 2
        return
    assert seen["armed"]
    guards = run.ctx.guards
    guard = guards[_SOXL]
    farm = run.ctx.farm
    if event == "owner close":
        tiers._tick(guard, "20.00", "RTH")
        assert tiers._stop_cover_qty(sim, _SOXL) == 0
    sim.open_position(_SOXS, 24, "30.00")
    execution.adopt_unmanaged_broker_positions(farm, guards, session="RTH")
    assert not guard.regime_flip_flatten
    if event == "owner close":
        sim.open_position(_SOXL, -82, "20.00")
    else:
        sim.fill(guard.child.id)
    guard.child = sim.get_order_by_id(guard.child.id)
    assert any(tag.endswith(":SOXL:FLAT") for tag in tiers._cover(farm, guards, "RTH"))
    pending: dict[str, execution.PendingReverseCandidate] = {}
    _, closed = ladder._close_step(farm, guards, pending, {})
    assert _SOXL in closed["recorded_cooldowns"]
    assert closed["enqueued_reverses"] == [] and pending == {}
    assert guard.reverse_candidate is None


@pytest.mark.parametrize("independent", ["climax", "stop", "unverified"])
def test_regime_veto_preserves_independent_protection(tmp_path: Path, independent: str) -> None:
    farm, sim = ladder._paper_farm(tmp_path, "RTH")
    sim.open_position(_SOXL, 82, "20.00")
    guards: dict[str, execution.Guard] = {}
    (guard,) = execution.adopt_unmanaged_broker_positions(farm, guards, session="RTH")
    ladder._flip_to(guards, -1)
    if independent == "unverified":
        sim.fail_next("get_all_positions", 503)
        tiers._tick(guard, "20.00", "RTH")
        assert not sim.calls("cancel_order_by_id") and not _sells(sim, _SOXL)
        assert guard.exit_act_owed("RTH")
    elif independent == "climax":
        candidate = guard._arm_climax_reverse(Decimal("20.00"), "RTH", now_utc=datetime.now(UTC))
        guard.save()
    else:
        tiers._tick(guard, "20.00", "RTH")
        assert guard.trigger_cause == "REVERSE_FLATTEN"
    sim.open_position(_SOXS, 24, "30.00")
    if independent == "stop":
        tiers._tick(guard, guard.stop - Decimal("0.10"), "RTH")
        assert guard.trigger_cause == "STOP_BREACH" and _sells(sim, _SOXL) == ["market"]
    else:
        execution.adopt_unmanaged_broker_positions(farm, guards, session="RTH")
        if independent == "climax":
            assert guard.reverse_flatten and guard.reverse_candidate == candidate
        else:
            assert not guard.triggered and not guard.reverse_flatten
            assert tiers._stop_cover_qty(sim, _SOXL) == 82


@pytest.mark.parametrize("state", ["flat", "flipped", "unverified"])
def test_owned_regime_exit_after_stop_cancel(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, state: str
) -> None:
    """A complete same-lane read can prove a close or flip. A malformed one cannot."""
    _, sim, guard = ladder._owned_on_a_farm(tmp_path, symbol=_SOXL)
    ladder._flip_to({_SOXL: guard}, -1)
    tiers._tick(guard, "100.00", "RTH")
    assert sim.inspect_order(guard.child.id).status.value == "canceled"
    if state == "unverified":
        monkeypatch.setattr(sim, "get_all_positions", lambda: [SimpleNamespace(symbol=_SOXL)])
    else:
        held = tiers._position_qty(sim, _SOXL)
        sim.open_position(_SOXL, -held - int(state == "flipped"), "100.00")
        # Model a settled entry so the normal flat lifecycle can close.
        monkeypatch.setattr(execution, "_FRESH_FILL_SETTLE_SECS", 0.0)
    mark = len(sim.call_log)
    with caplog.at_level("INFO", logger=execution.LOG.name):
        for _ in range(3):
            tiers._tick(guard, "100.00", "RTH")
    assert all(call.kind == "read" for call in sim.call_log[mark:])
    assert not ladder._exit_orders(sim, _SOXL)
    if state == "unverified":
        assert guard.protection_fault_code == "REGIME_HOLDINGS_UNVERIFIED"
        assert guard.exit_act_owed("RTH")
        assert not guard.lifecycle_closed and not guard.side_flip_detected
    else:
        assert guard.protection_fault_count == 0
        if state == "flat":
            assert guard.lifecycle_closed and "REGIME_SOURCE_FLAT" in caplog.text
        else:
            assert guard.side_flip_detected and "REGIME_SOURCE_SIDE_FLIPPED" in caplog.text
