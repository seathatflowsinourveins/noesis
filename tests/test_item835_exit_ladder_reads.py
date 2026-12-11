"""Item 835: the exit ladder reads the broker only for what can still change.

Part 1 (ended orders). An order is *ended* for the ladder when a read of that order showed one of
the four statuses the broker documents as final (``execution.BROKER_FINAL_ORDER_STATUSES``). An
ended exit rung, and an ended entry order and stop, are not read again until the guard tracks
another order id; the position is read once in a run. Nothing that ran before is skipped: the
current working rung and the not-found check of the next rung are read on every run.

The guards here are adopted or owned on the fault-injecting broker simulator, whose call log
counts every round trip.
"""

from __future__ import annotations

from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Literal

import pytest
from alpaca.trading.enums import OrderStatus
from alpaca.trading.requests import GetOrderByIdRequest
from tests import test_live_tiers as tiers
from tests.alpaca_sim import FaultInjectingAlpacaSim

from tier0_sota.live import execution
from tier0_sota.live import paper_farm as pf

_SESSION = "PRE_MARKET"
_ACCOUNT = "ALPACA_PA1"


def _paper_farm(
    root: Path,
    session: Literal["PRE_MARKET", "RTH", "AFTER_HOURS", "OVERNIGHT"] = "PRE_MARKET",
    *,
    auto_fill: bool = False,
) -> tuple[pf.PaperFarmCoordinator, FaultInjectingAlpacaSim]:
    """A paper farm whose first lane trades on a simulator that fills nothing by itself."""
    sims = {
        acct: FaultInjectingAlpacaSim(session=session, auto_fill=auto_fill)
        for acct in pf.ALPACA_LANE_PROFILES
    }
    return pf.PaperFarmCoordinator(root, alpaca_clients=sims), sims[_ACCOUNT]


def _adopted(
    root: Path, symbols: tuple[str, ...] = ("NVDA",), qty: int = 10
) -> tuple[pf.PaperFarmCoordinator, FaultInjectingAlpacaSim, dict[str, execution.Guard]]:
    """PAPER guards adopted for ``qty`` of each symbol at 100, each with its stop resting."""
    farm, sim = _paper_farm(root)
    for symbol in symbols:
        sim.open_position(symbol, qty, "100.00")
    guards: dict[str, execution.Guard] = {}
    execution.adopt_unmanaged_broker_positions(farm, guards, session=_SESSION)
    tiers._cover(farm, guards, _SESSION)
    assert set(guards) == set(symbols)
    for symbol in symbols:
        assert tiers._stop_cover_qty(sim, symbol) == qty
    return farm, sim, guards


def _run(guard: execution.Guard, session: str = _SESSION) -> None:
    """One run of the exit ladder on the supervisor's tick, its one-second pause lifted."""
    guard.last_exit_check = 0.0
    assert execution.advance_guard_exit(guard, session) is True


def _trigger(guard: execution.Guard, sim: FaultInjectingAlpacaSim) -> Decimal:
    """Breach the guard's stop. The ladder's first run cancels the stop and sends nothing."""
    (resting,) = tiers._resting_stops(sim, guard.symbol)
    breach = Decimal(str(resting.stop_price)) - Decimal("0.50")
    sim.set_price(guard.symbol, str(breach))
    now = datetime.now(UTC)
    assert execution.drive_guard_price(
        guard, breach, _SESSION, trade_ts=now, source="REST_QUOTE", now_utc=now
    )
    assert guard.triggered is True
    return breach


def _exit_orders(sim: FaultInjectingAlpacaSim, symbol: str = "NVDA") -> list[Any]:
    """The exit orders the harness has sent for ``symbol``, oldest first."""
    return [
        order
        for order in sim.inspect_orders("all", symbol)
        if str(order.client_order_id or "").startswith(execution._HARNESS_EXIT_PREFIX)
    ]


def _reads(sim: FaultInjectingAlpacaSim, since: int = 0) -> list[str]:
    """Names of the broker reads made after the first ``since`` calls of the log."""
    return [call.name for call in sim.call_log[since:] if call.kind == "read"]


def _client_id_reads(sim: FaultInjectingAlpacaSim, since: int = 0) -> list[str]:
    """Client order ids asked for by ``get_order_by_client_id`` after ``since`` calls."""
    return [
        str((call.payload or {}).get("client_order_id"))
        for call in sim.call_log[since:]
        if call.name == "get_order_by_client_id"
    ]


def _in_exit(
    root: Path,
) -> tuple[pf.PaperFarmCoordinator, FaultInjectingAlpacaSim, execution.Guard, Any]:
    """An adopted guard whose first exit rung rests unfilled at the broker."""
    farm, sim, guards = _adopted(root)
    guard = guards["NVDA"]
    _trigger(guard, sim)
    assert tiers._stop_cover_qty(sim, "NVDA") == 0 and _exit_orders(sim) == []
    _run(guard)
    (rung,) = _exit_orders(sim)
    assert rung.status is OrderStatus.NEW or rung.status is OrderStatus.ACCEPTED
    return farm, sim, guard, rung


# --------------------------------------------------------------------------------------------
# What "ended" means
# --------------------------------------------------------------------------------------------


def test_the_ended_set_is_the_four_statuses_the_broker_documents_as_final() -> None:
    assert (
        frozenset({"filled", "canceled", "expired", "rejected"})
        == execution.BROKER_FINAL_ORDER_STATUSES
    )
    # The code's older set of spent statuses names the same four.
    assert frozenset(execution.TERMINAL) == execution.BROKER_FINAL_ORDER_STATUSES
    # Every one is a status of the pinned broker library.
    assert {status.value for status in OrderStatus} >= execution.BROKER_FINAL_ORDER_STATUSES


@pytest.mark.parametrize("status", sorted(status.value for status in OrderStatus))
def test_only_a_read_that_shows_a_final_status_ends_an_order(tmp_path: Path, status: str) -> None:
    _farm, _sim, guards = _adopted(tmp_path)
    guard = guards["NVDA"]
    order = SimpleNamespace(id="order-1", status=status, filled_qty="3")
    final = status in {"filled", "canceled", "expired", "rejected"}
    assert guard.note_order_read(order) is final
    assert guard.ended_by_read(order) is final
    assert guard.ended_by_read("order-1") is final
    if final:
        # The filled quantity of that read is the one that is kept.
        assert guard.ended_order_reads == {"order-1": (status, "3")}
    else:
        # replaced, done_for_day, a partial fill and every pending status are not ended.
        assert guard.ended_order_reads == {}


def test_an_order_without_an_id_or_a_status_is_never_ended(tmp_path: Path) -> None:
    _farm, _sim, guards = _adopted(tmp_path)
    guard = guards["NVDA"]
    assert guard.note_order_read(SimpleNamespace(id="", status=OrderStatus.FILLED)) is False
    assert guard.note_order_read(SimpleNamespace(id="x", status=None)) is False
    assert guard.note_order_read(None) is False
    assert guard.ended_by_read(None) is False and guard.ended_by_read("") is False
    # A final status on an object no read was noted for is not "ended": only a read ends.
    assert guard.ended_by_read(SimpleNamespace(id="never-read", status="canceled")) is False
    assert guard.ended_order_reads == {}


def test_the_memory_of_ended_orders_is_bounded(tmp_path: Path) -> None:
    _farm, _sim, guards = _adopted(tmp_path)
    guard = guards["NVDA"]
    for index in range(execution.ENDED_ORDER_MEMORY_MAX + 5):
        guard.note_order_read(SimpleNamespace(id=f"o-{index}", status="canceled", filled_qty=0))
    assert len(guard.ended_order_reads) == execution.ENDED_ORDER_MEMORY_MAX
    # The oldest are dropped: a dropped order is read again, which is the safe direction.
    assert not guard.ended_by_read("o-0") and guard.ended_by_read("o-5")
    assert execution.ENDED_ORDER_MEMORY_MAX >= (
        execution.MAX_SUPERVISED_EXIT_ATTEMPTS + execution.CLOSE_RUNG_MAX_ATTEMPTS + 2
    )


# --------------------------------------------------------------------------------------------
# Exit rungs
# --------------------------------------------------------------------------------------------


def test_a_working_rung_is_read_on_every_run_and_the_position_once(tmp_path: Path) -> None:
    _farm, sim, guard, rung = _in_exit(tmp_path)
    for _ in range(3):
        before = len(sim.call_log)
        _run(guard)
        # The adopted guard's position, and the one rung that can still change.
        assert _reads(sim, before) == ["get_open_position", "get_order_by_client_id"]
        assert _client_id_reads(sim, before) == [rung.client_order_id]
    assert guard.ended_order_reads.get(rung.client_order_id) is None
    assert len(_exit_orders(sim)) == 1


def test_an_ended_rung_is_not_read_again(tmp_path: Path) -> None:
    _farm, sim, guard, rung = _in_exit(tmp_path)
    sim.external_cancel(rung.id)

    before = len(sim.call_log)
    _run(guard)
    # This run reads the rung (and learns that it ended), finds the next one free, and sends it
    # on the position it read once.
    second_id = f"{rung.client_order_id}-1"
    assert _client_id_reads(sim, before) == [rung.client_order_id, second_id]
    assert _reads(sim, before).count("get_open_position") == 1
    assert [order.client_order_id for order in _exit_orders(sim)] == [
        rung.client_order_id,
        second_id,
    ]
    assert guard.ended_order_reads[rung.client_order_id] == ("canceled", "0")

    for _ in range(3):
        before = len(sim.call_log)
        _run(guard)
        # From now on only the working second rung is read: the first is history.
        assert _client_id_reads(sim, before) == [second_id]
        assert _reads(sim, before) == ["get_open_position", "get_order_by_client_id"]
    assert len(_exit_orders(sim)) == 2


def test_a_rejected_rung_still_counts_as_a_refusal_without_a_new_read(tmp_path: Path) -> None:
    _farm, sim, guard, rung = _in_exit(tmp_path)
    sim.reject_order(rung.id)
    _run(guard)
    assert guard.ended_order_reads[rung.client_order_id][0] == "rejected"
    orders = _exit_orders(sim)
    assert len(orders) == 2
    # The rejected rung widens the collar of the next one, read or remembered alike.
    widened = Decimal(str(orders[1].limit_price))
    second = orders[1]
    sim.external_cancel(second.id)
    before = len(sim.call_log)
    _run(guard)
    third = _exit_orders(sim)[2]
    assert _client_id_reads(sim, before) == [second.client_order_id, third.client_order_id]
    # The third rung is priced with the rejection still counted, though the rejected rung was
    # not read in this run.
    price = Decimal(str(sim.price("NVDA")))
    base = execution.engine.get_session_protection_profile(
        _SESSION, execution.engine.select_pooled_trailing_schedule(guard.natr)[1]
    ).limit_collar_pct
    expected = execution.engine.compute_collared_limit_price(
        price, "LONG", base * execution._exit_collar_mult(2, 1)
    )
    assert Decimal(str(third.limit_price)) == expected
    assert widened == execution.engine.compute_collared_limit_price(
        price, "LONG", base * execution._exit_collar_mult(1, 1)
    )


def test_a_partly_filled_rung_that_was_cancelled_keeps_the_filled_quantity_of_its_last_read(
    tmp_path: Path,
) -> None:
    _farm, sim, guard, rung = _in_exit(tmp_path)
    sim.fill_partial(rung.id, 4)
    before = len(sim.call_log)
    _run(guard)
    # A partial fill is not ended: the rung is still working and is read again.
    assert guard.ended_order_reads.get(rung.client_order_id) is None
    assert _client_id_reads(sim, before) == [rung.client_order_id]
    sim.external_cancel(rung.id)
    _run(guard)
    status, filled = guard.ended_order_reads[rung.client_order_id]
    assert status == "canceled" and Decimal(filled) == 4
    # What is still held comes from the position, never from that quantity.
    second = _exit_orders(sim)[1]
    assert Decimal(str(second.qty)) == 6


def test_a_cancel_request_alone_never_ends_a_rung(tmp_path: Path) -> None:
    _farm, sim, guard, rung = _in_exit(tmp_path)
    # The broker accepts cancels and does not apply them: the rung keeps working.
    sim.defer_cancels()
    cancels = len(sim.calls("cancel_order_by_id"))
    # The session has changed since the rung was sent, so the ladder cancels it to re-peg.
    _run(guard, "AFTER_HOURS")
    assert len(sim.calls("cancel_order_by_id")) == cancels + 1
    assert guard.exit_repeg_count == 1
    assert guard.ended_order_reads.get(rung.client_order_id) is None
    for _ in range(2):
        before = len(sim.call_log)
        _run(guard, "AFTER_HOURS")
        # Asked to be cancelled, not read as cancelled: it is read again on every run, and no
        # second rung is sent while it still works.
        assert _client_id_reads(sim, before) == [rung.client_order_id]
        assert guard.ended_order_reads.get(rung.client_order_id) is None
    assert len(_exit_orders(sim)) == 1
    sim.complete_cancel(rung.id)
    _run(guard, "AFTER_HOURS")
    assert guard.ended_order_reads[rung.client_order_id][0] == "canceled"
    assert len(_exit_orders(sim)) == 2


def test_a_cancel_request_alone_never_ends_the_stop(tmp_path: Path) -> None:
    _farm, sim, guards = _adopted(tmp_path)
    guard = guards["NVDA"]
    (stop,) = tiers._resting_stops(sim, "NVDA")
    sim.defer_cancels(stop.id)
    _trigger(guard, sim)
    # The ladder asked for the cancel; the stop still rests and nothing was read as ended.
    assert tiers._stop_cover_qty(sim, "NVDA") == 10
    assert not guard.ended_by_read(str(stop.id))
    for _ in range(2):
        before = len(sim.call_log)
        _run(guard)
        assert "get_order_by_id" in _reads(sim, before)  # the stop is read again
        assert not guard.ended_by_read(str(stop.id)) and _exit_orders(sim) == []
    sim.complete_cancel(stop.id)
    _run(guard)
    assert guard.ended_by_read(str(stop.id))


def test_an_exhausted_ladder_reads_no_rung_again(tmp_path: Path) -> None:
    _farm, sim, guard, rung = _in_exit(tmp_path)
    max_orders = execution.MAX_SUPERVISED_EXIT_ATTEMPTS + execution.CLOSE_RUNG_MAX_ATTEMPTS
    for _ in range(max_orders):
        working = [order for order in sim.inspect_orders("open", "NVDA")]
        for order in working:
            sim.external_cancel(order.id)
        guard.next_exit_attempt_mono = 0.0
        _run(guard)
    assert len(_exit_orders(sim)) == max_orders
    for order in sim.inspect_orders("open", "NVDA"):
        sim.external_cancel(order.id)
    _run(guard)  # reads the last rung as ended
    assert guard.protection_fault_code == "EXIT_LADDER_EXHAUSTED"
    for _ in range(3):
        before = len(sim.call_log)
        _run(guard)
        # Fifteen ended rungs: none is read again. The fault stands as before.
        assert _client_id_reads(sim, before) == []
        assert guard.protection_fault_code == "EXIT_LADDER_EXHAUSTED"
    assert len(_exit_orders(sim)) == max_orders
    assert rung.client_order_id in guard.ended_order_reads


# --------------------------------------------------------------------------------------------
# The entry order and its stop
# --------------------------------------------------------------------------------------------


def _owned(root: Path) -> tuple[FaultInjectingAlpacaSim, execution.Guard]:
    """A PAPER guard of an entry the harness sent in regular hours: filled, its stop leg resting."""
    farm, sim = _paper_farm(root, "RTH")
    sim.set_price("NVDA", "100.00")
    lane = farm.lanes[_ACCOUNT]
    entry = lane.submit_guarded_entry(
        symbol="NVDA",
        side="LONG",
        ref_price=Decimal("100.00"),
        session="RTH",
        client_order_id="noesis-item835-owned",
    )
    assert entry is not None and entry["protective_stop_mode"] == "NATIVE_OTO_STOP"
    sim.fill(entry["broker_order_id"])
    parent = sim.get_order_by_id(entry["broker_order_id"], GetOrderByIdRequest(nested=True))
    stop = Decimal(str(entry["stop_price"]))
    guard = execution.Guard(
        lane,
        "noesis-item835-owned",
        "NVDA",
        "LONG",
        stop,
        stop,
        Decimal("0.015"),
        "RTH",
        False,
        parent,
    )
    guard.fetch()
    assert guard.parent.status.value == "filled" and guard.child.status.value == "new"
    return sim, guard


def test_an_ended_entry_order_and_stop_are_not_read_again(tmp_path: Path) -> None:
    sim, guard = _owned(tmp_path)
    stop_id = str(guard.child.id)
    # The entry order was read as filled; its stop still works.
    assert guard.ended_by_read(guard.parent) and not guard.ended_by_read(guard.child)
    guard.reverse_flatten = True
    tiers._tick(guard, "100.00", "RTH")  # cancels the stop
    assert sim.inspect_order(stop_id).status is OrderStatus.CANCELED
    assert not guard.ended_by_read(stop_id)  # asked for, not yet read

    before = len(sim.call_log)
    tiers._tick(guard, "100.00", "RTH")
    # This run reads the entry order once more (the stop leg is nested in the answer), learns
    # that the stop ended, and sends the exit.
    assert _reads(sim, before).count("get_order_by_id") == 1
    assert guard.ended_by_read(stop_id)
    (rung,) = _exit_orders(sim)

    for _ in range(3):
        before = len(sim.call_log)
        tiers._tick(guard, "100.00", "RTH")
        # Both are ended: neither is read again. Only the working rung is.
        assert _reads(sim, before) == ["get_order_by_client_id"]
        assert _client_id_reads(sim, before) == [rung.client_order_id]


def test_an_ended_stop_is_read_again_when_the_guard_tracks_another_order(tmp_path: Path) -> None:
    sim, guard = _owned(tmp_path)
    guard.reverse_flatten = True
    tiers._tick(guard, "100.00", "RTH")
    tiers._tick(guard, "100.00", "RTH")
    assert guard._entry_and_stop_ended_by_read() is True
    # The guard is handed a stop it has not read yet (as a rebuild or a stop attach does).
    other = SimpleNamespace(id="another-stop", status=OrderStatus.NEW)
    guard.child = other
    assert guard._entry_and_stop_ended_by_read() is False
    guard.child = None
    assert guard._entry_and_stop_ended_by_read() is True


# --------------------------------------------------------------------------------------------
# Where the memory lives
# --------------------------------------------------------------------------------------------


def test_the_memory_survives_a_rebuild_between_two_runs_and_not_a_new_lifecycle(
    tmp_path: Path,
) -> None:
    farm, sim, guard, rung = _in_exit(tmp_path)
    sim.external_cancel(rung.id)
    _run(guard)
    second_id = f"{rung.client_order_id}-1"
    assert rung.client_order_id in guard.ended_order_reads

    # The supervisor rebuilds its guards (it does so on every tick while an exit is in progress).
    positions = {
        acct: {str(pos.symbol): pos for pos in lane.trading_client.get_all_positions()}
        for acct, lane in farm.lanes.items()
    }
    rebuilt = execution.restore_guards(farm, positions, existing_guards={"NVDA": guard})
    execution.adopt_unmanaged_broker_positions(farm, rebuilt, positions=positions, session=_SESSION)
    new_guard = rebuilt["NVDA"]
    assert new_guard is not guard and new_guard.client_id == guard.client_id
    assert new_guard.ended_order_reads[rung.client_order_id] == ("canceled", "0")

    before = len(sim.call_log)
    _run(new_guard)
    # The rebuilt guard does not read the ended rung again.
    assert _client_id_reads(sim, before) == [second_id]

    # The position is closed and another is opened in the same symbol: a new lifecycle.
    for order in sim.inspect_orders("open", "NVDA"):
        sim.external_cancel(order.id)
    sim.open_position("NVDA", -10, str(sim.price("NVDA")))
    assert tiers._position_qty(sim, "NVDA") == 0
    _run(new_guard)  # the ladder finds the position gone and closes the lifecycle
    assert new_guard.lifecycle_closed is True
    sim.open_position("NVDA", 10, "100.00")
    positions = {
        acct: {str(pos.symbol): pos for pos in lane.trading_client.get_all_positions()}
        for acct, lane in farm.lanes.items()
    }
    again = execution.restore_guards(farm, positions, existing_guards=rebuilt)
    execution.adopt_unmanaged_broker_positions(farm, again, positions=positions, session=_SESSION)
    fresh = again["NVDA"]
    assert fresh.client_id != guard.client_id
    assert fresh.ended_order_reads == {}
    # The carry itself refuses another lifecycle, and takes the same one.
    assert execution._merge_guard_runtime_state(fresh, new_guard) is fresh
    assert fresh.ended_order_reads == {}
    assert new_guard.ended_order_reads
    twin = again["NVDA"]
    twin.client_id = new_guard.client_id
    assert execution._merge_guard_runtime_state(twin, new_guard).ended_order_reads == (
        new_guard.ended_order_reads
    )


def test_a_ladder_fetch_spares_the_read_of_an_adopted_guards_ended_stop(tmp_path: Path) -> None:
    _farm, sim, guards = _adopted(tmp_path)
    guard = guards["NVDA"]
    (stop,) = tiers._resting_stops(sim, "NVDA")
    sim.external_cancel(stop.id)
    guard.fetch()  # reads the stop as cancelled; with a complete order book the guard drops it
    assert guard.ended_by_read(str(stop.id)) and guard.child is None
    # The guard still holds the ended snapshot (as it does while the open-order page cannot be
    # read whole). Any other fetch reads it by id; the ladder's does not.
    guard.child = sim.inspect_order(stop.id)
    before = len(sim.call_log)
    guard.fetch()
    assert _reads(sim, before).count("get_order_by_id") == 1
    guard.child = sim.inspect_order(stop.id)
    before = len(sim.call_log)
    guard._in_ladder_fetch = True
    try:
        guard.fetch()
    finally:
        guard._in_ladder_fetch = False
    assert _reads(sim, before).count("get_order_by_id") == 0
    assert _reads(sim, before).count("get_open_position") == 1
