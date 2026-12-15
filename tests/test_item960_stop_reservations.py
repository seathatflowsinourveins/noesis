"""Item 960. Synthetic adapter fixtures only, using real alpaca-py request models offline."""

from __future__ import annotations

from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any
from unittest.mock import patch
from uuid import uuid4

import pytest
from alpaca.data.enums import DataFeed
from alpaca.trading.enums import (
    OrderClass,
    OrderGroupRole,
    OrderSide,
    OrderStatus,
    OrderType,
    TimeInForce,
)
from alpaca.trading.requests import (
    GetOrdersRequest,
    LimitOrderRequest,
    StopLossRequest,
    TakeProfitRequest,
    TrailingStopOrderRequest,
)
from tests.alpaca_sim import FaultInjectingAlpacaSim
from tests.test_execution_pyramid_protection import _add, _covered
from tests.test_live_tiers import (
    _crossed_native_stop_error,
    _partially_filled_oto_entry,
    _resting_stops,
    _stop_cover_qty,
)

from tier0_sota import conviction
from tier0_sota.live import execution as ex
from tier0_sota.live import paper_farm as pf
from tier0_sota.live.performance import compute_inventory_parity

pytestmark = pytest.mark.usefixtures("no_live_broker_access")
_NOW = datetime(2026, 10, 12, 15, tzinfo=UTC)
_SYM = "NVDA"


class _ExitSim(FaultInjectingAlpacaSim):
    """Script the OCO response missing from the generic simulator, one reservation per pair."""

    def _handle_submit_order(self, params: dict[str, Any]) -> dict[str, Any]:
        if params.get("order_class") != "oco":
            return super()._handle_submit_order(params)
        qty = Decimal(str(params["qty"]))
        held = self._position_qty(_SYM)
        side = "sell" if held > 0 else "buy"
        assert params["side"] == side
        assert qty == abs(held) and self._reserved(_SYM, side) == 0
        target = self._new_order(
            symbol=_SYM,
            side=side,
            order_type="limit",
            time_in_force="gtc",
            qty=qty,
            client_order_id=params["client_order_id"],
            status="new",
            order_class="oco",
            group_role="take_profit",
            limit_price=Decimal(str(params["take_profit"]["limit_price"])),
        )
        target.group_id = uuid4()
        self._new_order(
            symbol=_SYM,
            side=side,
            order_type="stop",
            time_in_force="gtc",
            qty=qty,
            client_order_id=str(uuid4()),
            status="new",
            order_class="oco",
            parent=target,
            group_role="stop_loss",
            stop_price=Decimal(str(params["stop_loss"]["stop_price"])),
        )
        return self._order_json(target, nested=True)

    def _reserved(self, symbol: str, side: str, *, exclude: Any = None) -> Decimal:
        total = super()._reserved(symbol, side, exclude=exclude)
        return total - sum(
            o.remaining
            for o in self._orders.values()
            if o.symbol == symbol
            and o.side == side
            and o.status in {"new", "partially_filled"}
            and o.group_role == "take_profit"
            and o.id != exclude
        )

    def _fill(self, order: Any, qty: Decimal, price: Decimal) -> None:
        super()._fill(order, qty, price)
        if order.group_role == "take_profit":
            for oid in order.leg_ids:
                sibling = self._orders[oid]
                if order.remaining:
                    sibling.qty = order.remaining
                else:
                    self._close(sibling, "canceled")

    def _close(self, order: Any, status: Any) -> None:
        super()._close(order, status)
        if status == "canceled" and order.order_class == "oco":
            for oid in order.leg_ids:
                if self._orders[oid].status == "new":
                    super()._close(self._orders[oid], "canceled")


def _position(
    root: Path, *, live: bool = False, short: bool = False
) -> tuple[pf.PaperFarmCoordinator, ex.Guard, FaultInjectingAlpacaSim]:
    sim = _ExitSim(
        paper=not live, start=_NOW, session="RTH", auto_fill=False, replace_pending="never"
    )
    sim.set_price(_SYM, "100")
    sim.open_position(_SYM, -10 if short else 10, "100")
    farm: pf.PaperFarmCoordinator
    if live:
        farm = pf.AlpacaLiveVenueCoordinator(root, trading_client=sim)
    else:
        farm = pf.PaperFarmCoordinator(
            root,
            alpaca_clients={
                name: sim if name == "ALPACA_PA1" else FaultInjectingAlpacaSim(start=_NOW)
                for name in pf.ALPACA_LANE_PROFILES
            },
        )
    (guard,) = ex.adopt_unmanaged_broker_positions(
        farm, {}, session="RTH", now_utc=sim.now, attach_stops=False
    )
    return farm, guard, sim


def _limit(
    qty: int, *, short: bool = False, tif: TimeInForce = TimeInForce.GTC
) -> LimitOrderRequest:
    return LimitOrderRequest(
        symbol=_SYM,
        qty=qty,
        side=OrderSide.BUY if short else OrderSide.SELL,
        limit_price=90 if short else 110,
        time_in_force=tif,
        client_order_id="scale-out",
    )


def _seed_oco(guard: ex.Guard, sim: FaultInjectingAlpacaSim) -> None:
    """Seed venue evidence independently of the executor's migration and repair logic."""
    sim.submit_order(
        LimitOrderRequest(
            symbol=_SYM,
            qty=10,
            side=OrderSide.SELL,
            time_in_force=TimeInForce.GTC,
            order_class=OrderClass.OCO,
            client_order_id="synthetic-oco",
            take_profit=TakeProfitRequest(limit_price=110),
            stop_loss=StopLossRequest(stop_price=float(guard.stop)),
        )
    )


def _repair(
    farm: pf.PaperFarmCoordinator,
    guard: ex.Guard,
    *,
    snapshot: tuple[list[Any], list[Any]] | None = None,
) -> list[str]:
    return ex.ensure_native_protective_stops(
        farm,
        {_SYM: guard},
        session="RTH",
        now_utc=_NOW,
        snapshots=None if snapshot is None else {guard.lane.account: snapshot},
    )


@pytest.mark.parametrize("ending", ["canceled", "rejected", "late_fill"])
def test_partial_reservation_refresh_never_withdraws_the_limit(tmp_path: Path, ending: str) -> None:
    farm, guard, sim = _position(tmp_path)
    stale = sim.get_all_positions(), sim.get_orders()
    limit = sim.submit_order(_limit(4))
    sim.reset_call_log()
    # A new reservation between the supervisor pair and the POST. The simulator
    # produces the actual Alpaca 403 with held_for_orders, not a scripted timeout.
    actions = _repair(farm, guard, snapshot=stale)
    assert sim.calls("submit_order")[0].outcome == "error:403"
    assert any("FAULT_HTTP_403" in tag for tag in actions)
    assert _stop_cover_qty(sim, _SYM) == 6
    assert guard.lane.counters["broker_reason_submit_403_held_for_orders_40310000"] == 1
    assert sim.inspect_order(limit.id).status is OrderStatus.NEW
    assert not sim.calls("cancel_order_by_id")
    if ending == "late_fill":
        sim.defer_cancels(limit.id, show_pending_cancel=True)
        sim.cancel_order_by_id(limit.id)
        _repair(farm, guard)
        assert not sim.calls("replace_order_by_id")
        sim.fill_partial(limit.id, 2)
        sim.complete_cancel()
    elif ending == "canceled":
        sim.external_cancel(limit.id)
    else:
        sim.reject_order(limit.id)
    _repair(farm, guard)
    _repair(farm, guard)
    expected = 8 if ending == "late_fill" else 10
    assert _stop_cover_qty(sim, _SYM) == Decimal(str(sim.get_open_position(_SYM).qty)) == expected
    assert len(sim.calls("replace_order_by_id")) == 1


@pytest.mark.parametrize("tif", [TimeInForce.DAY, TimeInForce.GTC])
@pytest.mark.parametrize("short", [False, True])
def test_restart_carried_limit_and_expired_exit(
    tmp_path: Path, tif: TimeInForce, short: bool
) -> None:
    farm, guard, sim = _position(tmp_path, short=short)
    limit = sim.submit_order(_limit(10, short=short, tif=tif))
    sim.set_session("OVERNIGHT")
    sim.set_session("RTH")
    restored = ex.restore_guards(farm, {guard.lane.account: {_SYM: sim.get_open_position(_SYM)}})[
        _SYM
    ]
    sim.reset_call_log()
    position = sim.get_open_position(_SYM)
    if tif == TimeInForce.DAY:
        assert sim.inspect_order(limit.id).status is OrderStatus.EXPIRED
    _repair(
        farm,
        restored,
        snapshot=([position.model_copy(update={"qty_available": None})], sim.get_orders()),
    )
    assert bool(sim.calls("cancel_order_by_id")) == (tif == TimeInForce.GTC)
    assert _stop_cover_qty(sim, _SYM) == 10
    # An off-hours stop is dormant even when a fresh print allows supervision.
    after_hours = sim.now.replace(hour=21, minute=0)
    restored.last_trade_ts = after_hours
    restored.last_price_mono = restored.last_heartbeat_mono = ex.time.monotonic()
    rows, _ = ex._coverage_rows(
        farm,
        {_SYM: restored},
        {guard.lane.account: {_SYM: position}},
        {guard.lane.account: sim.get_orders()},
        session="AFTER_HOURS",
        now_utc=after_hours,
    )
    assert rows[0]["executable_stop_cover_shares"] == 0
    assert rows[0]["stop_supervision"] == "PROCESS_ONLY"
    assert rows[0]["reserved_exit_shares"] == "10"


@pytest.mark.parametrize("short", [False, True])
def test_full_limit_refused_cancel_keeps_watch_gap_visible(tmp_path: Path, short: bool) -> None:
    farm, guard, sim = _position(tmp_path, short=short)
    stale = sim.get_all_positions(), sim.get_orders()
    limit = sim.submit_order(_limit(10, short=short))
    sim.reset_call_log()
    sim.fail_next("cancel_order_by_id", 422)
    _repair(farm, guard, snapshot=stale)
    assert [c.outcome for c in sim.calls("submit_order")] == ["error:403"]
    assert [c.outcome for c in sim.calls("cancel_order_by_id")] == ["fault:422"]
    assert guard.protection_fault_code is None
    assert sim.inspect_order(limit.id).status is OrderStatus.NEW
    assert _stop_cover_qty(sim, _SYM) == 0
    # A watch is an observation. With no breach or flatten request there is no
    # ladder to advance, and an owner limit is not a confirmed corrective exit.
    sim.advance(46)
    guard.last_trade_ts = sim.now
    guard.last_price_mono = guard.last_heartbeat_mono = ex.time.monotonic()
    assert not guard.triggered
    assert not ex.advance_guard_exit(
        guard, "RTH", price=Decimal("100"), unprotected_shares_count=10
    )
    account = guard.lane.account
    rows, gaps = ex._coverage_rows(
        farm,
        {_SYM: guard},
        {account: {_SYM: sim.get_open_position(_SYM)}},
        {account: sim.get_orders()},
        session="RTH",
        now_utc=sim.now,
    )
    assert gaps == [f"{account}:{_SYM}"]
    assert rows[0]["executable_stop_cover_shares"] == 0 and not rows[0]["exit_in_flight"]
    assert rows[0]["unprotected_shares_count"] == 10
    assert rows[0]["paper_oco_fault"] == "PAPER_OCO_CANCEL_REFUSED"
    assert rows[0]["reserved_exit_shares"] == "10"
    sim.external_cancel(limit.id)
    _repair(farm, guard)
    assert _stop_cover_qty(sim, _SYM) == 10
    assert sim.calls("submit_order")[-1].payload["type"] == "stop"


def test_already_protected_shares_do_not_enter_migration(tmp_path: Path) -> None:
    farm, guard, sim = _position(tmp_path)
    _repair(farm, guard)
    sim.open_position(_SYM, 5, "100")
    legacy = sim.submit_order(_limit(5))
    sim.reset_call_log()
    _repair(farm, guard)
    assert not sim.mutating_call_count
    assert _stop_cover_qty(sim, _SYM) == 10
    assert sim.inspect_order(legacy.id).status == OrderStatus.NEW


def test_crossed_price_before_cancel_keeps_legacy_exit(tmp_path: Path) -> None:
    farm, guard, sim = _position(tmp_path)
    sim.submit_order(_limit(10))
    sim.set_price(_SYM, str(guard.stop))
    sim.reset_call_log()
    assert _repair(farm, guard) == [f"{guard.lane.account}:{_SYM}:PAPER_OCO_PRICE_UNCONFIRMED"]
    assert not sim.mutating_call_count


@pytest.mark.parametrize("crossed", [True, False])
def test_rth_422_only_a_price_refusal_waits_for_a_new_print(tmp_path: Path, crossed: bool) -> None:
    farm, guard, sim = _position(tmp_path)
    sim.fail_next("submit_order", _crossed_native_stop_error() if crossed else 422)
    result = _repair(farm, guard)
    assert guard.native_stop_waiting_for_price is crossed
    assert _stop_cover_qty(sim, _SYM) == 0 and not guard.triggered
    expected = "STOP_AT_OR_THROUGH_BROKER_PRICE" if crossed else "FAULT_HTTP_422"
    assert result == [f"{guard.lane.account}:{_SYM}:{expected}"]
    fault = "crossed_price" if crossed else "other"
    assert guard.lane.counters[f"broker_reason_submit_422_{fault}_42210000"] == 1
    if crossed:
        assert guard.crossed_stop_cover_shortfall
        ex.drive_guard_price(guard, Decimal("100"), "RTH", trade_ts=sim.now, now_utc=sim.now)
        _repair(farm, guard)
        assert not guard.native_stop_waiting_for_price and _stop_cover_qty(sim, _SYM) == 10


def test_grouped_exit_survives_residual_release(tmp_path: Path) -> None:
    _, guard, sim = _position(tmp_path)
    tp = sim.submit_order(_limit(5)).model_copy(
        update={
            "order_class": OrderClass.OCO,
            "group_id": uuid4(),
            "group_role": OrderGroupRole.TAKE_PROFIT,
        }
    )
    assert not guard._cancel_open_orders_on_side(sim, "sell", preserve_stops=True, open_orders=[tp])
    assert not sim.calls("cancel_order_by_id")


@pytest.mark.parametrize("short", [False, True])
@pytest.mark.parametrize(
    "case",
    ["blocked", "nested", "pending", "executable", "unknown", "harness", "unlinked", "successor"],
)
def test_residual_exit_releases_only_proven_blocked_foreign_oco(
    tmp_path: Path, short: bool, case: str
) -> None:
    farm, guard, sim = _position(tmp_path, short=short)
    sign = -1 if short else 1
    sim.open_position(_SYM, -5 * sign, "100")
    _repair(farm, guard)
    (tracked,) = _resting_stops(sim, _SYM)
    sim.open_position(_SYM, 5 * sign, "100")
    side = "buy" if short else "sell"
    # Synthetic foreign OCO. The simulator normally creates market stops only.
    target = sim._new_order(
        symbol=_SYM,
        side=side,
        order_type="limit",
        time_in_force="gtc",
        qty=Decimal(5),
        client_order_id="oco-owned" if case == "harness" else "foreign-tp",
        status="new",
        order_class="oco",
        group_role="take_profit",
        limit_price=Decimal(100 + 10 * sign),
    )
    target.group_id = uuid4()
    child = sim._new_order(
        symbol=_SYM,
        side=side,
        order_type="stop_limit",
        time_in_force="gtc",
        qty=Decimal(5),
        client_order_id="foreign-sl",
        status="new",
        order_class="oco",
        group_role="stop_loss",
        parent=target,
        stop_price=Decimal(100 - 2 * sign),
        limit_price=Decimal(100) - Decimal("2.5") * sign,
    )
    if case == "unlinked":
        child.group_id = uuid4()
    elif case == "pending":
        sim.defer_cancels(target.id, show_pending_cancel=True)
    elif case == "successor":
        child.replaced_by = uuid4()
    guard.elected_stop_order_ids.add(str(child.id))
    guard.triggered = guard.deferred_residual_exit = True
    price = Decimal(100 - 3 * sign) if case != "executable" else Decimal(100 - 2 * sign)
    sim.set_price(_SYM, "100" if case == "unknown" else price)
    sim.reset_call_log()
    if case == "nested":
        target.group_id = child.group_id = None
        get_orders = sim.get_orders
        with patch.object(
            sim,
            "get_orders",
            side_effect=lambda q: get_orders(q.model_copy(update={"nested": True})),
        ):
            guard.on_price(price, "RTH")
    else:
        guard.on_price(price, "RTH")
    assert sim.inspect_order(tracked.id).status == OrderStatus.NEW
    if case not in {"blocked", "nested", "pending"}:
        assert not sim.mutating_call_count
        return
    (cancel,) = sim.calls("cancel_order_by_id")
    assert str(target.id) in cancel.path
    if case == "pending":
        assert not sim.calls("submit_order")
        assert sim.inspect_order(child.id).status == OrderStatus.NEW
        return
    assert sim.inspect_order(child.id).status == OrderStatus.CANCELED
    (exit_order,) = sim.calls("submit_order")
    assert exit_order.payload["side"] == side and Decimal(exit_order.payload["qty"]) == 5
    assert [c.name for c in sim.calls() if cancel.seq < c.seq < exit_order.seq] == [
        "get_orders",
        "get_open_position",
    ]
    assert guard.protection_fault_code == "DEFERRED_STOP_FILLED_UNCOVERED"
    sim.fill(sim.get_order_by_client_id(exit_order.payload["client_order_id"]).id)
    guard.last_exit_check = 0
    guard.on_price(price, "RTH")
    assert len(sim.calls("cancel_order_by_id")) == len(sim.calls("submit_order")) == 1
    assert sim.inspect_order(tracked.id).status == OrderStatus.NEW
    assert Decimal(sim.get_open_position(_SYM).qty) == 5 * sign
    assert not guard.deferred_residual_exit and not guard.protection_fault_code


def test_growth_patch_cannot_claim_pending_cancel_or_unrelated_limit(tmp_path: Path) -> None:
    farm, guard, sim = _position(tmp_path)
    _repair(farm, guard)
    sim.open_position(_SYM, 8, "100")
    stale = sim.get_all_positions()
    limit = sim.submit_order(_limit(5))
    sim.defer_cancels(limit.id, show_pending_cancel=True)
    sim.cancel_order_by_id(limit.id)
    _repair(farm, guard, snapshot=(stale, sim.get_orders()))
    assert _stop_cover_qty(sim, _SYM) == 13
    assert [c.outcome for c in sim.calls("replace_order_by_id")] == ["ok"]
    sim.fill(limit.id)
    _repair(farm, guard)
    assert _stop_cover_qty(sim, _SYM) == Decimal(str(sim.get_open_position(_SYM).qty)) == 13


def test_refusal_during_resize_preserves_prior_and_rechecks_free_shares(tmp_path: Path) -> None:
    farm, guard, sim = _position(tmp_path)
    _repair(farm, guard)
    (prior,) = _resting_stops(sim, _SYM)
    sim.open_position(_SYM, 8, "100")
    stale = sim.get_all_positions(), sim.get_orders()
    limit = sim.submit_order(_limit(5))
    _repair(farm, guard, snapshot=stale)
    assert sim.inspect_order(limit.id).status is OrderStatus.NEW
    assert not sim.calls("cancel_order_by_id")
    assert [c.outcome for c in sim.calls("replace_order_by_id")] == ["error:403", "ok"]
    (current,) = _resting_stops(sim, _SYM)
    assert current.replaces == prior.id and Decimal(str(current.qty)) == 13


def test_partially_filled_entry_and_exit_size_only_free_leaves(tmp_path: Path) -> None:
    sim, farm, guards, _ = _partially_filled_oto_entry(tmp_path, "assumed")
    guard = guards[_SYM]
    stale = sim.get_all_positions()
    with patch.object(sim, "wash_trade_protection", False):
        limit = sim.submit_order(_limit(2))
        _repair(farm, guard, snapshot=(stale, sim.get_orders()))
        assert _stop_cover_qty(sim, _SYM) == 2
        sim.fill_partial(limit.id, 1)
        sim.fill_partial(guard.parent.id, 3)
        _repair(farm, guard)
        sim.complete_replace()
        assert _stop_cover_qty(sim, _SYM) == 5
        sim.fill(limit.id)
        _repair(farm, guard)
        assert _stop_cover_qty(sim, _SYM) == Decimal(str(sim.get_open_position(_SYM).qty)) == 5
        assert all(call.outcome == "ok" for call in sim.calls("submit_order"))


@pytest.mark.parametrize("old_fills", [False, True])
def test_accepted_patch_is_not_a_confirmed_ratchet(tmp_path: Path, old_fills: bool) -> None:
    farm, guard, sim = _position(tmp_path)
    _repair(farm, guard)
    (old,) = _resting_stops(sim, _SYM)
    before = guard.stop
    sim.set_price(_SYM, "105")
    sim.replace_pending = "until_completed"
    replace = sim.replace_order_by_id

    def accepted(*args: Any, **kwargs: Any) -> Any:
        ack = replace(*args, **kwargs)
        return ack.model_copy(update={"status": OrderStatus.ACCEPTED})

    with patch.object(sim, "replace_order_by_id", accepted):
        guard.on_price(Decimal("105"), "RTH")
    assert len(sim.calls("replace_order_by_id")) == 1
    assert guard.stop == before
    successor = next(o for o in sim.get_orders() if o.id != old.id)
    if old_fills:
        sim.fill(old.id)
        assert sim.inspect_order(successor.id).status is OrderStatus.REJECTED
        assert sim.inspect_position(_SYM) is None
    else:
        sim.complete_replace()
        guard.fetch()
        assert guard.stop > before and str(guard.child.id) == str(successor.id)
    _repair(farm, guard)
    assert _stop_cover_qty(sim, _SYM) == (0 if old_fills else 10)
    assert len(sim.calls("submit_order")) == 1


@pytest.mark.parametrize("filled", [0, 3, 10])
@pytest.mark.parametrize("short", [False, True])
def test_collision_migrates_only_confirmed_leaves(
    tmp_path: Path, filled: int, short: bool, caplog: pytest.LogCaptureFixture
) -> None:
    farm, guard, sim = _position(tmp_path, short=short)
    stale = sim.get_all_positions(), sim.get_orders()
    legacy = sim.submit_order(_limit(10, short=short))
    sim.reset_call_log()
    sim.defer_cancels(legacy.id, show_pending_cancel=True)
    caplog.set_level("INFO", logger=ex.__name__)
    _repair(farm, guard, snapshot=stale)
    assert [c.outcome for c in sim.calls("submit_order")] == ["error:403"]
    assert sim.inspect_order(legacy.id).status == OrderStatus.PENDING_CANCEL
    _repair(farm, guard)
    assert len(sim.calls("cancel_order_by_id")) == len(sim.calls("submit_order")) == 1
    if filled:
        sim.fill_partial(legacy.id, filled)
    if filled == 10:
        _repair(farm, guard)
        assert sim.inspect_position(_SYM) is None and len(sim.calls("submit_order")) == 1
        return
    sim.complete_cancel()
    restored = ex.restore_guards(farm, {guard.lane.account: {_SYM: sim.get_open_position(_SYM)}})[
        _SYM
    ]
    _repair(farm, restored)
    _repair(farm, restored)
    assert len(sim.calls("submit_order")) == 2
    wire = sim.calls("submit_order")[-1].payload
    assert wire["order_class"] == "oco" and wire["type"] == "limit"
    assert wire["time_in_force"] == "gtc" and not wire.get("extended_hours")
    side = "buy" if short else "sell"
    assert wire["side"] == side
    assert wire["take_profit"] == {"limit_price": 90 if short else 110}
    assert wire["stop_loss"] == {"stop_price": float(guard.stop)}
    assert Decimal(str(wire["qty"])) == _stop_cover_qty(sim, _SYM) == 10 - filled
    assert "cancel_to_accept_ms=" in caplog.text
    assert guard.lane.counters["paper_oco_gap_events"] == 1
    assert (
        ex._working_stop_cover_qty(
            sim.get_orders(), _SYM, side, session="RTH", market_price=Decimal("100")
        )
        == 10 - filled
    )


@pytest.mark.parametrize("fault", [403, 422])
@pytest.mark.parametrize("short", [False, True])
def test_oco_refusal_immediately_rests_plain_stop(
    tmp_path: Path, fault: int, short: bool, caplog: pytest.LogCaptureFixture
) -> None:
    farm, guard, sim = _position(tmp_path, short=short)
    sim.submit_order(_limit(10, short=short))
    sim.reset_call_log()
    sim.fail_next("submit_order", fault)
    caplog.set_level("INFO", logger=ex.__name__)
    _repair(farm, guard)
    assert [c.outcome for c in sim.calls("submit_order")] == [f"fault:{fault}", "ok"]
    assert sim.calls("submit_order")[0].payload["order_class"] == "oco"
    assert sim.calls("submit_order")[1].payload["type"] == "stop"
    assert sim.calls("submit_order")[1].payload["side"] == ("buy" if short else "sell")
    assert _stop_cover_qty(sim, _SYM) == 10
    assert guard.lane.counters["paper_oco_refused"] == 1
    assert "cancel_to_accept_ms=" in caplog.text


def test_ambiguous_oco_ack_never_sends_competing_stop(tmp_path: Path) -> None:
    farm, guard, sim = _position(tmp_path)
    sim.submit_order(_limit(10))
    sim.reset_call_log()
    sim.fail_next("submit_order", "timeout", applied=True)
    _repair(farm, guard)
    restored = ex.restore_guards(farm, {guard.lane.account: {_SYM: sim.get_open_position(_SYM)}})[
        _SYM
    ]
    _repair(farm, restored)
    assert restored.paper_oco_legacy_id is None
    assert guard.lane.counters["paper_oco_gap_events"] == 1
    assert _stop_cover_qty(sim, _SYM) == 10
    assert len(sim.calls("submit_order")) == 1


def test_partial_oco_fill_proves_cover_and_leaves_the_next_tranche_free(tmp_path: Path) -> None:
    farm, guard, sim = _position(tmp_path)
    sim.submit_order(_limit(10))
    _repair(farm, guard)
    (tp,) = (o for o in sim.get_orders() if o.group_role == OrderGroupRole.TAKE_PROFIT)
    sim.fill_partial(tp.id, 4)
    _repair(farm, guard)
    book = ex._pyramid_book(guard, sim)
    assert book and book.verified and book.qty == 6 and book.free == 0
    sim.open_position(_SYM, 2, "100")
    book = ex._pyramid_book(guard, sim)
    assert book and book.free == 2 and not book.verified
    _repair(farm, guard)
    assert _stop_cover_qty(sim, _SYM) == 8
    assert not sim.calls("replace_order_by_id")
    sim.fill(tp.id)
    _repair(farm, guard)
    assert _stop_cover_qty(sim, _SYM) == Decimal(str(sim.get_open_position(_SYM).qty)) == 2


def test_duplicate_partial_stop_event_does_not_reopen_sold_quantity(tmp_path: Path) -> None:
    farm, guard, sim = _position(tmp_path)
    _repair(farm, guard)
    (old,) = _resting_stops(sim, _SYM)
    sim.fill_partial(old.id, 4)
    sim.reset_call_log()
    for _ in range(2):
        guard.record_stop_venue_event(
            event="partial_fill",
            order_id=str(old.id),
            symbol=_SYM,
            side="sell",
            order_type="stop",
            time_in_force="gtc",
            order_qty=Decimal("10"),
            order_filled_qty=Decimal("4"),
            stop_price=guard.stop,
            execution_id="stop-partial",
        )
        _repair(farm, guard)
    assert list(guard.seen_stop_fill_execution_ids) == ["stop-partial"]
    assert _stop_cover_qty(sim, _SYM) == Decimal(str(sim.get_open_position(_SYM).qty)) == 6
    assert not sim.mutating_call_count


def test_funded_legacy_order_unchanged(tmp_path: Path) -> None:
    farm, guard, sim = _position(tmp_path, live=True)
    legacy = sim.submit_order(_limit(10))
    sim.reset_call_log()
    _repair(farm, guard)
    assert not sim.mutating_call_count
    assert sim.inspect_order(legacy.id).status == OrderStatus.NEW


@pytest.mark.parametrize("action", ["attach", "exit"])
def test_403_never_cancels_another_positions_orders(tmp_path: Path, action: str) -> None:
    farm, guard, sim = _position(tmp_path)
    sim.set_price("AMD", "100")
    sim.open_position("AMD", 7, "100")
    # Both sides of the unrelated book are present. A 403 on an exit can
    # release opposite-side orders, but only on the exiting guard's symbol.
    other = [
        sim.submit_order(
            LimitOrderRequest(
                symbol="AMD", qty=qty, side=side, limit_price=price, time_in_force=TimeInForce.GTC
            )
        )
        for qty, side, price in [(7, OrderSide.SELL, 120), (1, OrderSide.BUY, 80)]
    ]
    stale = sim.get_all_positions(), sim.get_orders()
    sim.reset_call_log()
    if action == "attach":
        legacy = sim.submit_order(_limit(10))
        sim.reset_call_log()
        _repair(farm, guard, snapshot=stale)
        assert sim.calls("submit_order")[0].outcome == "error:403"
        assert all(str(legacy.id) in c.path for c in sim.calls("cancel_order_by_id"))
    else:
        sim.fail_next("submit_order", 403)
        guard.reverse_flatten = True
        assert ex.advance_guard_exit(guard, "RTH", price=Decimal("100"))
        assert sim.calls("submit_order")[0].outcome == "fault:403"
        assert not sim.calls("cancel_order_by_id")
    assert all(sim.inspect_order(order.id) == order for order in other)
    assert Decimal(str(sim.get_open_position("AMD").qty)) == 7


def test_new_entry_with_explicit_take_profit_is_one_bracket(tmp_path: Path) -> None:
    _, guard, sim = _position(tmp_path)
    sim.set_price("AMD", "100")
    with patch.object(sim, "submit_order") as send:
        send.return_value.id = uuid4()
        send.return_value.status = OrderStatus.NEW
        send.return_value.group_id = uuid4()
        guard.lane.submit_guarded_entry(
            symbol="AMD",
            side="LONG",
            ref_price=Decimal("100"),
            session="RTH",
            take_profit=TakeProfitRequest(limit_price=110),
        )
    send.assert_called_once()
    wire = send.call_args.args[0].to_request_fields()
    assert wire["order_class"] == OrderClass.BRACKET
    assert wire["take_profit"] == {"limit_price": 110}
    assert wire["stop_loss"]["stop_price"] < wire["limit_price"]


def test_legacy_limit_inside_one_cent_gap_gets_only_a_stop(tmp_path: Path) -> None:
    farm, guard, sim = _position(tmp_path)
    limit = _limit(10)
    limit.limit_price = float(guard.stop)
    sim.submit_order(limit)
    sim.reset_call_log()
    _repair(farm, guard)
    assert [c.payload["type"] for c in sim.calls("submit_order")] == ["stop"]
    assert _stop_cover_qty(sim, _SYM) == 10


@pytest.mark.parametrize("kind", [OrderClass.OCO, OrderClass.BRACKET])
def test_grouped_reservation_after_partial_take_profit_and_duplicate_page(
    tmp_path: Path, kind: OrderClass
) -> None:
    farm, guard, sim = _position(tmp_path)
    tp = sim.submit_order(_limit(7))
    sim.fill_partial(tp.id, 3)
    group = uuid4()
    profit = sim.inspect_order(tp.id).model_copy(
        update={
            "order_class": kind,
            "group_id": group,
            "group_role": OrderGroupRole.TAKE_PROFIT,
        }
    )
    stop = profit.model_copy(
        update={
            "id": uuid4(),
            "type": OrderType.STOP,
            "stop_price": str(guard.stop),
            "limit_price": None,
            "client_order_id": "native-leg",
            "qty": "4",
            "filled_qty": "0",
            "group_role": OrderGroupRole.STOP_LOSS,
            "status": OrderStatus.NEW,
        }
    )
    orders = ex._flatten_open_orders([profit.model_copy(update={"legs": [stop]}), stop, profit])
    assert (
        ex._working_stop_cover_qty(orders, _SYM, "sell", session="RTH", market_price=Decimal("100"))
        == 4
    )
    _repair(farm, guard, snapshot=(sim.get_all_positions(), orders))
    # Only the three free shares can take a standalone top-up. No group mutation.
    assert _stop_cover_qty(sim, _SYM) == 3
    assert not sim.calls("replace_order_by_id") and not sim.calls("cancel_order_by_id")
    rows, _ = ex._coverage_rows(
        farm,
        {_SYM: guard},
        {guard.lane.account: {_SYM: sim.get_open_position(_SYM)}},
        {guard.lane.account: orders},
        session="RTH",
        now_utc=sim.now,
    )
    assert rows[0]["reserved_exit_shares"] == "4"


@pytest.mark.parametrize("path", ["repeg", "ratchet", "resize", "regt", "trailing", "pyramid"])
@pytest.mark.parametrize("race", ["accepted", "422"])
def test_patch_requires_current_routed_order_and_reads_back_a_refusal(
    tmp_path: Path, path: str, race: str
) -> None:
    if path == "pyramid":
        farm, guard, sim = _covered(tmp_path, live=False)
    else:
        farm, guard, sim = _position(tmp_path)
    if path == "repeg":
        old = sim.submit_order(_limit(1, short=True))
    elif path == "trailing":
        old = sim.submit_order(
            TrailingStopOrderRequest(
                symbol=_SYM,
                qty=10,
                side=OrderSide.SELL,
                trail_percent=2,
                time_in_force=TimeInForce.GTC,
            )
        )
    else:
        _repair(farm, guard)
        (old,) = _resting_stops(sim, _SYM)
        if path == "resize":
            sim.open_position(_SYM, 3, "100")
        if path == "ratchet":
            sim.set_price(_SYM, "105")
    read = sim.get_order_by_id
    sim.reset_call_log()

    def by_id(order_id: Any, *args: Any, **kwargs: Any) -> Any:
        order = read(order_id, *args, **kwargs)
        if race == "accepted" and str(order_id) == str(old.id):
            return order.model_copy(update={"status": OrderStatus.ACCEPTED})
        return order

    if race == "422":
        sim.fail_next("replace_order_by_id", 422)
    with patch.object(sim, "get_order_by_id", by_id):
        if path == "repeg":
            repeg = ex.PendingEntryRepeg(
                lane=guard.lane,
                symbol=_SYM,
                side="LONG",
                session="RTH",
                client_order_id=old.client_order_id,
                broker_order_id=str(old.id),
                initial_limit_price=Decimal("90"),
                current_limit_price=Decimal("90"),
                hard_limit_price=Decimal("91"),
                max_repegs=1,
            )
            ex.reconcile_pending_entry_repeg(repeg, data=None, feed=DataFeed.SIP)
            assert repeg.repeg_count == 0
        elif path == "resize":
            _repair(farm, guard)
        elif path == "ratchet":
            guard.on_price(Decimal("105"), "RTH")
        elif path == "pyramid":
            _add(guard)
        else:
            ex._reconcile_regt_split_cover(
                guard.lane,
                guard,
                sym=_SYM,
                side="LONG",
                whole=10,
                exit_side="sell",
                cover=[old],
                cover_qty=Decimal("10"),
                now_utc=_NOW,
                trim_plan=conviction.RegTCloseTrimPlan.model_construct(remaining_qty=7),
            )
    assert not sim.calls("cancel_order_by_id")
    assert sim.inspect_order(old.id).status == OrderStatus.NEW
    reads = [c.seq for c in sim.calls("get_order_by_id") if str(old.id) in c.path]
    assert reads
    patches = sim.calls("replace_order_by_id")
    if race == "accepted":
        assert not patches
    else:
        assert [c.outcome for c in patches] == ["fault:422"]
        assert min(reads) < patches[0].seq < max(reads)
        assert guard.lane.counters["broker_reason_replace_422_order_state_42210000"] == 1
    if path == "resize":
        guard.next_stop_attach_mono = guard.last_stop_replace_mono = 0
        _repair(farm, guard)
        assert _stop_cover_qty(sim, _SYM) == 13


@pytest.mark.parametrize("short", [False, True])
@pytest.mark.parametrize("base", ["target", "market"])
@pytest.mark.parametrize("distance", ["0.0099", "0.0100", "0.0101"])
def test_subdollar_oco_distance_is_independent_of_tick_precision(
    tmp_path: Path, short: bool, base: str, distance: str
) -> None:
    farm, guard, sim = _position(tmp_path, short=short)
    stop = ex.risk.quantize_rule_612(Decimal("0.8712"), side=guard.side, is_stop=True)
    guard.stop = stop
    sign = -1 if short else 1
    mark = stop + sign * Decimal(distance if base == "market" else "0.05")
    target = stop + sign * Decimal(distance if base == "target" else "0.05")
    sim.set_price(_SYM, str(mark))
    limit = _limit(10, short=short)
    limit.limit_price = float(target)
    sim.submit_order(limit)
    sim.reset_call_log()
    _repair(farm, guard)
    (call,) = sim.calls("submit_order")
    wire = call.payload
    if Decimal(distance) < Decimal("0.01"):
        assert wire["type"] == "stop" and Decimal(str(wire["stop_price"])) == stop
    else:
        assert wire["type"] == "limit" and wire["order_class"] == "oco"
        assert wire["stop_loss"] == {"stop_price": float(stop)}
        assert wire["take_profit"] == {"limit_price": float(target)}
    assert _stop_cover_qty(sim, _SYM) == 10


@pytest.mark.parametrize(
    "case",
    [
        "flat",
        "nested",
        "both",
        "flat_parent_then_nested",
        "accepted_parent",
        "absent",
        "held",
        "accepted",
        "conflict",
        "stale",
    ],
)
def test_oco_leg_evidence_per_reconciliation(tmp_path: Path, case: str) -> None:
    farm, guard, sim = _position(tmp_path)
    _seed_oco(guard, sim)
    (parent,) = sim.get_orders(GetOrdersRequest(nested=True))
    sim.fill_partial(parent.id, 3)
    (parent,) = sim.get_orders(GetOrdersRequest(nested=True))
    (child,) = parent.legs or []
    assert parent.type == OrderType.LIMIT and child.type == OrderType.STOP
    assert child.trail_percent is None and child.trail_price is None
    flat = sim.get_orders()
    orders = [parent]
    if case == "flat":
        orders = flat
    elif case == "both":
        orders = [*flat, parent, child]
    elif case == "flat_parent_then_nested":
        orders = [parent.model_copy(update={"legs": None}), parent]
    elif case in {"absent", "accepted_parent"}:
        parent.legs = []
        if case == "accepted_parent":
            parent.status = OrderStatus.ACCEPTED
    elif case in {"held", "accepted"}:
        child.status = OrderStatus(case)
    elif case == "conflict":
        # Two routed successors claim the same predecessor inside one exit group.
        parent.legs = [
            child.model_copy(update={"id": uuid4(), "replaces": child.id}) for _ in range(2)
        ]
    elif case == "stale":
        guard.record_stop_venue_event(
            event="replaced", order_id=str(child.id), replaced_by=str(uuid4())
        )
    acct = guard.lane.account
    for session in ("RTH", "AFTER_HOURS"):
        rows, _ = ex._coverage_rows(
            farm,
            {_SYM: guard},
            {acct: {_SYM: sim.get_open_position(_SYM)}},
            {acct: ex._flatten_open_orders(orders)},
            session=session,
            now_utc=sim.now,
        )
        valid = case in {"flat", "nested", "both", "flat_parent_then_nested"}
        expected = 7 if session == "RTH" and valid else 0
        assert rows[0]["executable_stop_cover_shares"] == expected
        if expected:
            assert rows[0]["native_stop_order_ids"] == [str(child.id)]


@pytest.mark.parametrize(
    "later,answer",
    [(50, "scoped"), (500, "scoped"), (500, "repeat"), (500, "timeout"), (500, "duplicate")],
)
def test_oco_beyond_tied_page_never_prompts_a_second_write(
    tmp_path: Path, later: int, answer: str
) -> None:
    farm, guard, sim = _position(tmp_path)
    _seed_oco(guard, sim)
    (child,) = _resting_stops(sim, _SYM)
    # Same timestamp on both sides of the cut. A timestamp cursor would skip the exit.
    assert isinstance(sim, _ExitSim)
    sim.set_price("AMD", "100")
    for i in range(later):
        order = sim._new_order(
            symbol="AMD",
            side="buy",
            order_type="limit",
            time_in_force="gtc",
            qty=Decimal("1"),
            client_order_id=f"other-{i}",
            status="new",
            limit_price=Decimal("10"),
        )
        assert order.submitted_at == child.submitted_at
    assert all(o.symbol != _SYM for o in sim.get_orders())
    read = sim._handle_get_orders
    queries: list[dict[str, Any]] = []

    def page(params: dict[str, Any]) -> list[dict[str, Any]]:
        queries.append(params.copy())
        if len(queries) == 2 and answer == "timeout":
            raise TimeoutError
        if answer in {"repeat", "duplicate"}:
            rows = read({"limit": 500})
            return [rows[0]] * 500 if answer == "duplicate" else rows
        return read(params)

    stale = sim.get_open_position(_SYM).model_copy(update={"qty_available": None})
    sim.reset_call_log()
    with (
        patch.object(sim, "_handle_get_orders", page),
        patch.object(sim, "get_all_positions", return_value=[stale]),
    ):
        actions = _repair(farm, guard)
    assert not sim.mutating_call_count
    assert queries[0] == {"limit": 500}
    if later >= 500:
        assert queries[1:] == [{"limit": 500, "symbols": _SYM}]
    if answer != "scoped":
        assert any("BOOK_UNCONFIRMED" in a for a in actions)
        assert guard.lane.counters["protection_faults"] >= 1
    else:
        assert not actions
    assert sim.inspect_order(child.id).status == OrderStatus.NEW


def test_incomplete_book_still_repairs_independently_verified_position(tmp_path: Path) -> None:
    farm, guard, sim = _position(tmp_path)
    sim.set_price("AMD", "100")
    sim.open_position("AMD", 7, "100")
    guards = {_SYM: guard}
    ex.adopt_unmanaged_broker_positions(
        farm, guards, session="RTH", now_utc=sim.now, attach_stops=False
    )
    legacy = sim.submit_order(_limit(10))
    read = sim._handle_get_orders

    def page(params: dict[str, Any]) -> list[dict[str, Any]]:
        if not params.get("symbols"):
            return read(params) * 500
        if params["symbols"] == _SYM:
            raise TimeoutError
        return read(params)

    sim.reset_call_log()
    with patch.object(sim, "_handle_get_orders", page):
        snapshots, faults = ex._read_broker_snapshots(farm, sim.now.timestamp())
        assert f"{guard.lane.account}:*:READ_INCOMPLETE" in faults
        actions = ex.ensure_native_protective_stops(
            farm, guards, session="RTH", now_utc=sim.now, snapshots=snapshots
        )
    assert f"{guard.lane.account}:{_SYM}:STOP_BOOK_UNCONFIRMED" in actions
    assert _stop_cover_qty(sim, "AMD") == 7
    assert sim.inspect_order(legacy.id).status == OrderStatus.NEW
    assert not sim.calls("cancel_order_by_id")
    assert len(sim.calls("submit_order")) == 1


def test_unreadable_book_on_adoption_cannot_release_a_reservation(tmp_path: Path) -> None:
    farm, _, sim = _position(tmp_path)
    legacy = sim.submit_order(_limit(10))
    sim.reset_call_log()
    with patch.object(sim, "get_orders", side_effect=TimeoutError):
        (guard,) = ex.adopt_unmanaged_broker_positions(farm, {}, session="RTH", now_utc=sim.now)
    assert guard.lane.counters["protection_faults"] >= 1
    assert not sim.mutating_call_count
    assert sim.inspect_order(legacy.id).status == OrderStatus.NEW


@pytest.mark.parametrize("newer", ["unknown", "dormant", "partial"])
def test_stale_success_cannot_prove_current_stop_coverage(tmp_path: Path, newer: str) -> None:
    farm, guard, sim = _position(tmp_path)
    lane = guard.lane
    _seed_oco(guard, sim)
    inventory = {_SYM: Decimal("10")}
    parity = compute_inventory_parity(inventory, inventory, checked_at_utc=sim.now)
    prior = lane.write_status(observation=True, reconcile_clean=True, inventory_parity=parity)
    assert prior["reconcile_status"] == "OK" and prior["inventory_parity_ok"]

    def audit(stamp: datetime, session: str) -> dict[str, Any]:
        pairs, faults = ex._read_broker_snapshots(farm, stamp.timestamp())
        doc = ex.build_lossless_coverage_record(
            farm,
            {_SYM: guard},
            {acct: {p.symbol: p for p in positions} for acct, (positions, _) in pairs.items()},
            session=session,
            now_utc=stamp,
            last_feed_trade={},
            open_orders={acct: book for acct, (_, book) in pairs.items()},
        )
        doc["accounts_not_read"] = sorted(set(farm.required_accounts) - set(pairs))
        doc["complete"] = not faults and not doc["accounts_not_read"]
        return doc

    clean = audit(sim.now, "RTH")
    assert clean["share_protection_table"][0]["executable_stop_cover_shares"] == 10
    assert (
        ex._coverage_increase_hold(clean, environment="PAPER", now_utc=sim.now, from_file=True)
        is None
    )
    sim.reset_call_log()
    if newer == "unknown":
        updated = lane.write_status(observation=True, reconcile_clean=None)
        assert updated["reconcile_status"] == "UNVERIFIED"
        assert (
            not updated["inventory_parity_ok"]
            and updated["inventory_parity_reason"] == "not_checked"
        )
        assert not lane.stamp_inventory_parity(
            parity, expected_observer_utc=prior["last_observer_utc"]
        )
        stamp = sim.now.replace(minute=1)
        with patch.object(sim, "get_all_positions", side_effect=TimeoutError):
            current = audit(stamp, "RTH")
        assert current["accounts_not_read"] == [lane.account]
        assert not current["all_shares_protected"] and not current["share_protection_table"]
        assert (
            ex._coverage_increase_hold(current, environment="PAPER", now_utc=stamp, from_file=True)
            == "COVERAGE_UNKNOWN"
        )
    else:
        dormant = newer == "dormant"
        stamp = sim.now.replace(hour=21 if dormant else 15, minute=1)
        if not dormant:
            sim.open_position(_SYM, 4, "100")
        guard.last_trade_ts = stamp
        guard.last_price_mono = guard.last_heartbeat_mono = ex.time.monotonic()
        current = audit(stamp, "AFTER_HOURS" if dormant else "RTH")
        (row,) = current["share_protection_table"]
        assert row["resting_stop_shares"] == 10
        assert row["stop_supervision"] == "PROCESS_ONLY"
        if dormant:
            assert row["executable_stop_cover_shares"] == 0
            assert row["synthetically_supervised_shares"] == 10
            (child,) = row["stop_protection_classifications"]
            assert not child["counts_as_executable_cover"]
            assert child["reason"] == "SESSION_AFTER_HOURS_STOPS_DORMANT"
        else:
            assert row["mode"] == "NATIVE_PARTIAL"
            assert row["executable_stop_cover_shares"] == 10
            assert row["synthetically_supervised_shares"] == 4
            assert (
                row["owner_criterion_held_transition"]
                == "WORKING_STOP_COVER_SHORTFALL_UNTIL_RESTORATION"
            )
    assert not sim.mutating_call_count


@pytest.mark.parametrize("state", ["partially_filled", "accepted", "held", "replaced"])
def test_repeg_partial_entry_only_when_still_routed(tmp_path: Path, state: str) -> None:
    _, guard, sim = _position(tmp_path)
    order = sim.submit_order(_limit(10, short=True))
    sim.fill_partial(order.id, 3)
    pending = ex.PendingEntryRepeg(
        lane=guard.lane,
        symbol=_SYM,
        side="LONG",
        session="RTH",
        client_order_id=order.client_order_id,
        broker_order_id=str(order.id),
        initial_limit_price=Decimal("90"),
        current_limit_price=Decimal("90"),
        hard_limit_price=Decimal("91"),
        max_repegs=1,
    )
    current = sim.get_order_by_id(order.id)
    if state == "replaced":
        current.replaced_by = uuid4()
    else:
        current.status = OrderStatus(state)
    sim.reset_call_log()
    with patch.object(sim, "get_order_by_id", return_value=current):
        result = ex.reconcile_pending_entry_repeg(pending, data=None, feed=DataFeed.SIP)
    if state == "partially_filled":
        assert result == "REPEGGED" and len(sim.calls("replace_order_by_id")) == 1
        updated = sim.get_order_by_id(pending.broker_order_id)
        assert Decimal(str(updated.qty)) - Decimal(str(updated.filled_qty)) == 7
    else:
        assert result == ("ORDER_UNCONFIRMED" if state == "replaced" else "ORDER_NOT_ROUTED")
        assert not sim.mutating_call_count


@pytest.mark.parametrize("short", [False, True])
@pytest.mark.parametrize("change", [5, -2])
def test_canceled_limit_resize_protects_fresh_quantity(
    tmp_path: Path, short: bool, change: int
) -> None:
    farm, guard, sim = _position(tmp_path, short=short)
    legacy = sim.submit_order(_limit(10, short=short))
    sim.defer_cancels(legacy.id, show_pending_cancel=True)
    sim.reset_call_log()
    _repair(farm, guard)
    assert sim.inspect_order(legacy.id).status == OrderStatus.PENDING_CANCEL
    assert not sim.calls("submit_order")
    sim.complete_cancel()
    sim.open_position(_SYM, -change if short else change, "100")
    _repair(farm, guard)
    assert _stop_cover_qty(sim, _SYM) == 10 + change
    assert guard.paper_oco_legacy_id is None
    assert sim.calls("submit_order")[0].payload["type"] == "stop"
    assert sim.calls("get_orders")[-1].seq > sim.calls("submit_order")[-1].seq
    for _ in range(3):
        _repair(farm, guard)
    assert len(sim.calls("cancel_order_by_id")) == len(sim.calls("submit_order")) == 1


def test_ack_without_routed_child_keeps_migration_unverified(tmp_path: Path) -> None:
    farm, guard, sim = _position(tmp_path)
    legacy = sim.submit_order(_limit(10))
    sim.reset_call_log()
    read = sim.get_orders

    def without_child(*args: Any, **kwargs: Any) -> list[Any]:
        return [row for row in read(*args, **kwargs) if row.type != OrderType.STOP]

    with patch.object(sim, "get_orders", without_child):
        _repair(farm, guard)
        assert guard.paper_oco_legacy_id == str(legacy.id)
        assert guard.paper_oco_fault and not guard.lane.counters.get("paper_oco_gap_events")
        _repair(farm, guard)
        assert guard.paper_oco_fault
    _repair(farm, guard)
    assert guard.paper_oco_legacy_id is None
    assert guard.lane.counters["paper_oco_gap_events"] == 1
    assert len(sim.calls("submit_order")) == 1 and _stop_cover_qty(sim, _SYM) == 10


def test_ratchet_mismatch_refreshes_once_without_a_modify_slot(tmp_path: Path) -> None:
    farm, guard, sim = _position(tmp_path)
    _repair(farm, guard)
    (old,) = _resting_stops(sim, _SYM)
    initial = guard.stop
    sim.reset_call_log()
    pending = old.model_copy(update={"status": OrderStatus.ACCEPTED})
    with patch.object(sim, "get_order_by_id", return_value=pending) as read:
        for price in range(105, 109):
            sim.set_price(_SYM, str(price))
            guard.on_price(Decimal(price), "RTH")
        assert read.call_count == 1
    assert guard.lane.counters["stop_ratchet_unconfirmed_total"] == 1
    assert ex._order_status_text(guard.child) == "accepted" and guard.stop == initial
    assert not sim.mutating_call_count
    guard.fetch()
    guard.last_stop_replace_mono = 0
    guard.on_price(Decimal("109"), "RTH")
    assert len(sim.calls("replace_order_by_id")) == 1


def test_guard_fetch_does_not_tighten_to_accepted_child(tmp_path: Path) -> None:
    farm, guard, sim = _position(tmp_path)
    _repair(farm, guard)
    (old,) = _resting_stops(sim, _SYM)
    initial = guard.stop
    tighter = initial + Decimal("0.10")
    current = old.model_copy(update={"stop_price": str(tighter), "status": OrderStatus.ACCEPTED})
    with patch.object(sim, "get_order_by_id", return_value=current):
        guard.fetch()
        assert ex._order_status_text(guard.child) == "accepted"
        assert guard.stop == initial
        current.status = OrderStatus.NEW
        guard.fetch()
        assert guard.stop == tighter


@pytest.mark.parametrize("source", ["duplicates", "unexpected_container"])
def test_deduplicated_saturated_snapshot_requires_scoped_read(tmp_path: Path, source: str) -> None:
    farm, guard, sim = _position(tmp_path)
    _seed_oco(guard, sim)
    (parent,) = sim.get_orders(GetOrdersRequest(nested=True))
    unrelated = parent.model_copy(update={"symbol": "AMD", "legs": None})
    if source == "duplicates":
        page = ex._flatten_open_orders([unrelated] * 500)
    else:
        with patch.object(sim, "get_orders", return_value=(unrelated,)):
            page, complete = ex._read_open_order_book(sim)
            assert page is not None and not complete
    assert len(page) == 1
    stale = sim.get_open_position(_SYM).model_copy(update={"qty_available": None})
    sim.reset_call_log()
    with patch.object(sim, "get_orders", wraps=sim.get_orders) as read:
        _repair(farm, guard, snapshot=([stale], page))
        assert read.call_count == 1
        assert read.call_args.args[0].symbols == [_SYM]
    assert not sim.mutating_call_count


@pytest.mark.parametrize("path", ["migration", "patch", "scoped"])
def test_no_unslotted_protective_read_at_lane_ceiling(tmp_path: Path, path: str) -> None:
    farm, guard, sim = _position(tmp_path)
    if path == "migration":
        sim.submit_order(_limit(10))
    else:
        _repair(farm, guard)
    orders = sim.get_orders()
    if path == "scoped":
        orders = ex._flatten_open_orders(orders * 500)
    snapshot = sim.get_all_positions(), orders
    budget = guard.lane.rate_budget
    now = ex.time.time()
    while budget.try_consume(now, is_exit=True):
        pass
    sim.reset_call_log()
    if path == "patch":
        assert not ex._stop_patch_current(guard, orders[0])
    else:
        assert _repair(farm, guard, snapshot=snapshot)
    assert not sim.calls("get_order_by_id") and not sim.calls("get_orders")
    assert not sim.calls("get_open_position") and not sim.mutating_call_count
    assert guard.lane.counters["reads_deferred_total"] >= 1


def test_replaced_stop_does_not_invent_fills(tmp_path: Path) -> None:
    farm, guard, sim = _position(tmp_path)
    _repair(farm, guard)
    (old,) = _resting_stops(sim, _SYM)
    guard._observe_order_provenance(old)
    guard.record_stop_venue_event(event="replaced", order_id=str(old.id), replaced_by=str(uuid4()))
    record = guard.corroborated_working_stops[str(old.id)]
    assert record.terminal and record.remaining_qty == record.filled_qty == 0


def test_bracket_refuses_off_tick_target_before_submit(tmp_path: Path) -> None:
    _, guard, sim = _position(tmp_path)
    sim.set_price("AMD", "100")
    with patch.object(sim, "submit_order") as send, pytest.raises(ValueError, match="Bracket"):
        guard.lane.submit_guarded_entry(
            symbol="AMD",
            side="LONG",
            ref_price=Decimal("100"),
            session="RTH",
            take_profit=TakeProfitRequest(limit_price=110.001),
        )
    send.assert_not_called()


@pytest.mark.parametrize("path", ["migration", "patch"])
@pytest.mark.parametrize("inverted", [True, False])
def test_exit_reservation_matches_front_eviction(tmp_path: Path, path: str, inverted: bool) -> None:
    farm, guard, sim = _position(tmp_path)
    lane = guard.lane
    sim.open_position("AMD", 1, "100")
    sim.set_price("AMD", "100")
    (other,) = ex.adopt_unmanaged_broker_positions(
        farm, {_SYM: guard}, session="RTH", now_utc=sim.now, attach_stops=False
    )
    assert other.lane is lane
    budget = ex.risk.ProtectiveExitRateBudget(200)
    lane.rate_budget = budget
    # A rebuild stamps wall time before a read on the previously captured pass clock.
    wall, captured = (40.125, 40.0) if inverted else (40.0, 40.125)
    with patch.object(ex.time, "time", return_value=wall):
        assert ex._take_last_class_rebuild_slots(farm, 1, "test", lambda *_: pytest.fail())
    assert ex._consume_read_slot(lane, captured)
    count = 10 if path == "migration" else 2
    for _ in range(189 if path == "migration" else 197):
        assert budget.try_consume(100, is_exit=True)
    now = datetime.fromtimestamp(100, UTC)
    if path == "migration":
        reads = ex._LadderReads(guard, protective=True, now_s=100)
        assert reads.reserve_exit_slots(count) is not inverted
        assert reads._prepaid == (0 if inverted else count)
    else:
        assert ex._stop_mutation_gate(lane, guard, now, patch=True) == (
            "DEFERRED_RATE_BUDGET" if inverted else None
        )
    if inverted:
        assert ex._lane_remaining_total_rpm(lane, 100) == count - 1
        assert ex._lane_remaining_total_rpm(lane, 100.125) == count + 1
        # Another symbol's actual one-slot protective order must still go out at t=100.
        ex._ensure_guard_stop_coverage(
            lane,
            other,
            position_qty=Decimal(1),
            qty_available=Decimal(1),
            current_price=Decimal(100),
            open_orders=[],
            session="RTH",
            now_utc=now,
        )
        assert _stop_cover_qty(sim, "AMD") == 1
        for _ in range(count - 2):
            assert budget.try_consume(100, is_exit=True)
    assert not budget.try_consume(100, is_exit=True)
    # At the inclusive boundary the newer front and any trapped stamp both expire.
    for _ in range(2 if inverted else 1):
        assert budget.try_consume(100.125, is_exit=True)
    assert not budget.try_consume(100.125, is_exit=True)


@pytest.mark.parametrize(
    ("room", "inverted"), [(12, False), (13, False), (12, True)], ids=["12", "13", "12-inverted"]
)
@pytest.mark.parametrize("wall_skew", [0, 120])
def test_migration_budgets_the_full_refusal_path_before_cancel(
    tmp_path: Path, room: int, wall_skew: int, inverted: bool
) -> None:
    farm, guard, sim = _position(tmp_path)
    legacy = sim.submit_order(_limit(10))
    snapshot = sim.get_all_positions(), sim.get_orders()
    budget = ex.risk.ProtectiveExitRateBudget(200)
    guard.lane.rate_budget = budget
    now = _NOW.timestamp()
    if inverted:
        assert budget.try_consume(now - 59.875, is_exit=True)
        assert budget.try_consume(now - 60, is_exit=True)
    for _ in range(200 - room - (2 if inverted else 0)):
        assert budget.try_consume(now, is_exit=True)
    sim.reset_call_log()
    sim.fail_next("submit_order", 422)
    with patch.object(ex.time, "time", return_value=now + wall_skew):
        actions = _repair(farm, guard, snapshot=snapshot)
    if room == 12:
        assert actions == [f"{guard.lane.account}:{_SYM}:PAPER_OCO_RATE_DEFERRED"]
        assert sim.inspect_order(legacy.id).status == OrderStatus.NEW
        assert not sim.mutating_call_count
        assert len(sim.calls()) == 3
        for _ in range(9):
            assert budget.try_consume(now, is_exit=True)
        assert not budget.try_consume(now, is_exit=True)
    else:
        assert len(sim.calls()) == room
        assert not budget.try_consume(now, is_exit=True)
        assert _stop_cover_qty(sim, _SYM) == 10
        assert guard.paper_oco_legacy_id is None


@pytest.mark.parametrize(
    ("room", "inverted"), [(0, False), (1, False), (1, True)], ids=["0", "1", "1-inverted"]
)
def test_ratchet_preserves_modify_slots_and_cadence_on_rate_deferral(
    tmp_path: Path, room: int, inverted: bool
) -> None:
    farm, guard, sim = _position(tmp_path)
    _repair(farm, guard)
    budget = ex.risk.ProtectiveExitRateBudget(200)
    guard.lane.rate_budget = budget
    now = ex.time.time()
    if inverted:
        assert budget.try_consume(now - 59.875, is_exit=False)
        assert budget.try_consume(now - 60, is_exit=False)
    for _ in range(budget.max_rpm - budget.exit_reserve_rpm - room - (2 if inverted else 0)):
        assert budget.try_consume(now, is_exit=False)
    prior = guard.last_stop_replace_mono
    sim.set_price(_SYM, "105")
    sim.reset_call_log()
    with patch.object(ex.time, "time", return_value=now):
        guard.on_price(Decimal("105"), "RTH")
    assert not sim.calls()
    assert guard.last_stop_replace_mono == prior
    assert guard.lane.counters["stop_ratchet_deferred_total"] == 1
    assert not guard.lane.counters.get("stop_ratchet_unconfirmed_total")
    assert not guard.lane.counters.get("reads_deferred_total")
    for _ in range(room):
        assert budget.try_consume(now, is_exit=False)
    assert not budget.try_consume(now, is_exit=False)
    for _ in range(budget.exit_reserve_rpm):
        assert budget.try_consume(now, is_exit=True)


@pytest.mark.parametrize("path", ["resize", "duplicate", "pyramid"])
@pytest.mark.parametrize("room", [1, 2])
def test_patch_reserves_both_exit_slots_before_consuming(
    tmp_path: Path, path: str, room: int
) -> None:
    farm, guard, sim = _position(tmp_path)
    _repair(farm, guard)
    sim.open_position(_SYM, 5, "100")
    if path == "duplicate":
        sim.submit_order(
            ex.StopOrderRequest(
                symbol=_SYM,
                qty=2,
                side=OrderSide.SELL,
                time_in_force=TimeInForce.GTC,
                stop_price=float(guard.stop),
                client_order_id="stop-duplicate",
            )
        )
    snapshot = sim.get_all_positions(), sim.get_orders()
    budget = ex.risk.ProtectiveExitRateBudget(200)
    guard.lane.rate_budget = budget
    now = _NOW.timestamp()
    # The tranche reconciler takes its own inventory pair ahead of the PATCH.
    for _ in range(budget.max_rpm - room - (2 if path == "pyramid" else 0)):
        assert budget.try_consume(now, is_exit=True)
    sim.reset_call_log()
    with patch.object(ex.time, "time", return_value=now):
        if path == "pyramid":
            _, fault = ex._pyramid_reconcile(guard, _NOW)
            if room == 1:
                assert fault == "PYRAMID_STOP_DEFERRED_RATE_BUDGET"
        else:
            actions = _repair(farm, guard, snapshot=snapshot)
            if room == 1:
                assert actions == [f"{guard.lane.account}:{_SYM}:DEFERRED_RATE_BUDGET"]
    if room == 1:
        assert not sim.calls("get_order_by_id") and not sim.mutating_call_count
        assert guard.pyramid_protective_cid is None
        assert budget.try_consume(now, is_exit=True)
    else:
        assert len(sim.calls("get_order_by_id")) == len(sim.calls("replace_order_by_id")) == 1
        assert _stop_cover_qty(sim, _SYM) == 15
    assert not budget.try_consume(now, is_exit=True)


@pytest.mark.parametrize("path", ["collision", "pyramid_422"])
def test_reconciliation_clock_applies_to_refresh_and_patch_readback(
    tmp_path: Path, path: str
) -> None:
    farm, guard, sim = _position(tmp_path)
    snapshot = sim.get_all_positions(), sim.get_orders()
    if path == "collision":
        sim.submit_order(_limit(4))
        room = 4  # refused attach, refreshed pair, corrected attach
    else:
        _repair(farm, guard)
        sim.open_position(_SYM, 5, "100")
        sim.fail_next("replace_order_by_id", 422)
        room = 5  # current pair, by-ID verification, PATCH and refusal readback
    now = _NOW.timestamp()
    budget = ex.risk.ProtectiveExitRateBudget(200)
    guard.lane.rate_budget = budget
    for _ in range(budget.max_rpm - room):
        assert budget.try_consume(now, is_exit=True)
    sim.reset_call_log()
    with patch.object(ex.time, "time", return_value=now + 120):
        if path == "collision":
            _repair(farm, guard, snapshot=snapshot)
            assert _stop_cover_qty(sim, _SYM) == 6
        else:
            ex._pyramid_reconcile(guard, _NOW)
            assert len(sim.calls("get_order_by_id")) == 2
    assert len(sim.calls()) == room
    assert not budget.try_consume(now, is_exit=True)


def test_reconciliation_clock_cannot_skip_verification_of_an_unlisted_child(tmp_path: Path) -> None:
    farm, guard, sim = _position(tmp_path)
    _repair(farm, guard)
    (old,) = _resting_stops(sim, _SYM)
    sim.external_cancel(old.id)
    snapshot = sim.get_all_positions(), sim.get_orders()
    now = _NOW.timestamp()
    budget = ex.risk.ProtectiveExitRateBudget(200)
    guard.lane.rate_budget = budget
    for _ in range(budget.max_rpm - 1):
        assert budget.try_consume(now, is_exit=True)
    sim.reset_call_log()
    with patch.object(ex.time, "time", return_value=now + 120):
        assert _repair(farm, guard, snapshot=snapshot) == [
            f"{guard.lane.account}:{_SYM}:VERIFY_FAULT"
        ]
    assert [call.name for call in sim.calls()] == ["get_open_position"]
    assert not budget.try_consume(now, is_exit=True)
    # Only a new reconciliation window has room to confirm the child and replace cover.
    sim.advance(61)
    ex.ensure_native_protective_stops(farm, {_SYM: guard}, session="RTH", now_utc=sim.now)
    (read,) = sim.calls("get_order_by_id")
    (attach,) = sim.calls("submit_order")
    assert str(old.id) in read.path and read.seq < attach.seq
    assert _stop_cover_qty(sim, _SYM) == 10


def test_reconciliation_clock_limits_blank_patch_ack_readback(tmp_path: Path) -> None:
    farm, guard, sim = _position(tmp_path)
    _repair(farm, guard)
    sim.open_position(_SYM, 5, "100")
    snapshot = sim.get_all_positions(), sim.get_orders()
    budget = ex.risk.ProtectiveExitRateBudget(200)
    guard.lane.rate_budget = budget
    now = _NOW.timestamp()
    for _ in range(budget.max_rpm - 2):
        assert budget.try_consume(now, is_exit=True)
    replace_order = sim.replace_order_by_id

    def blank_price(*args: Any, **kwargs: Any) -> Any:
        return replace_order(*args, **kwargs).model_copy(update={"stop_price": None})

    sim.reset_call_log()
    with (
        patch.object(ex.time, "time", return_value=now + 120),
        patch.object(sim, "replace_order_by_id", blank_price),
    ):
        _repair(farm, guard, snapshot=snapshot)
    assert [call.name for call in sim.calls()] == ["get_order_by_id", "replace_order_by_id"]
    assert guard.child.stop_price is None
    assert not budget.try_consume(now, is_exit=True)


def test_oco_refusal_resizes_plain_stop_after_concurrent_add(tmp_path: Path) -> None:
    farm, guard, sim = _position(tmp_path)
    sim.submit_order(_limit(10))
    sim.reset_call_log()
    sim.fail_next("submit_order", 422)
    send = sim.submit_order

    def race(*args: Any, **kwargs: Any) -> Any:
        try:
            return send(*args, **kwargs)
        except ex.APIError:
            sim.open_position(_SYM, 5, "100")
            raise

    with patch.object(sim, "submit_order", race):
        _repair(farm, guard)
    assert [c.outcome for c in sim.calls("submit_order")] == ["fault:422", "ok"]
    assert _stop_cover_qty(sim, _SYM) == 15
    assert guard.paper_oco_legacy_id is None


def test_post_cancel_independent_stop_survives_and_only_free_shares_are_stopped(
    tmp_path: Path,
) -> None:
    farm, guard, sim = _position(tmp_path)
    legacy = sim.submit_order(_limit(10))
    sim.defer_cancels(legacy.id, show_pending_cancel=True)
    _repair(farm, guard)
    sim.complete_cancel()
    stop = sim.submit_order(
        ex.StopOrderRequest(
            symbol=_SYM,
            qty=6,
            side=OrderSide.SELL,
            time_in_force=TimeInForce.GTC,
            stop_price=float(guard.stop),
            client_order_id="independent",
        )
    )
    sim.reset_call_log()
    _repair(farm, guard)
    assert sim.inspect_order(stop.id).status == OrderStatus.NEW
    assert not sim.calls("cancel_order_by_id") and not sim.calls("replace_order_by_id")
    (sent,) = sim.calls("submit_order")
    assert int(sent.payload["qty"]) == 4 and _stop_cover_qty(sim, _SYM) == 10
    assert guard.paper_oco_legacy_id is None
