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

import asyncio
import json
import os
import time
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


def _rebuild(
    farm: pf.PaperFarmCoordinator, guards: dict[str, execution.Guard]
) -> dict[str, execution.Guard]:
    """The supervisor's guard rebuild: restore from the ledger, then adopt."""
    positions = {
        acct: {str(pos.symbol): pos for pos in lane.trading_client.get_all_positions()}
        for acct, lane in farm.lanes.items()
    }
    rebuilt = execution.restore_guards(farm, positions, existing_guards=guards)
    execution.adopt_unmanaged_broker_positions(farm, rebuilt, positions=positions, session=_SESSION)
    return rebuilt


def test_three_ended_rungs_are_each_read_once_across_runs_and_rebuilds(tmp_path: Path) -> None:
    farm, sim, guard, rung = _in_exit(tmp_path)
    start = len(sim.call_log)
    guards = {"NVDA": guard}
    for _ in range(3):
        for order in sim.inspect_orders("open", "NVDA"):
            sim.external_cancel(order.id)
        _run(guards["NVDA"])
        guards = _rebuild(farm, guards)  # a rebuild between two runs
    ids = [order.client_order_id for order in _exit_orders(sim)]
    assert len(ids) == 4  # rungs 0 to 2 ended, rung 3 working
    for _ in range(3):
        _run(guards["NVDA"])
        guards = _rebuild(farm, guards)
    asked = _client_id_reads(sim, start)
    # Each ended rung was read once in all: by the run that learned it had ended. (Its
    # not-found check before the submit is the other read of that id.)
    for ended_id in ids[:3]:
        assert asked.count(ended_id) == (1 if ended_id == ids[0] else 2), (ended_id, asked)
    # The working rung is read on every run.
    assert asked.count(ids[3]) == 1 + 3
    assert set(guards["NVDA"].ended_order_reads) >= set(ids[:3])


def test_the_memory_is_forgotten_once_when_the_session_changes(tmp_path: Path) -> None:
    _farm, sim, guard, rung = _in_exit(tmp_path)
    sim.external_cancel(rung.id)
    _run(guard)
    second_id = f"{rung.client_order_id}-1"
    assert guard.ended_reads_session == _SESSION
    before = len(sim.call_log)
    _run(guard)
    assert _client_id_reads(sim, before) == [second_id]
    # Another session: every order is read once more before the memory is relied on again.
    sim.defer_cancels()  # the cross-session re-peg asks for a cancel; the rung keeps working
    before = len(sim.call_log)
    _run(guard, "AFTER_HOURS")
    assert _client_id_reads(sim, before) == [rung.client_order_id, second_id]
    assert guard.ended_reads_session == "AFTER_HOURS"
    before = len(sim.call_log)
    _run(guard, "AFTER_HOURS")
    assert _client_id_reads(sim, before) == [second_id]


def test_a_submit_acknowledgement_never_ends_a_rung(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _farm, sim, guards = _adopted(tmp_path)
    guard = guards["NVDA"]
    _trigger(guard, sim)
    real_submit = guard.lane.broker_submit

    def acknowledged_as_filled(request: Any, **kwargs: Any) -> Any:
        order = real_submit(request, **kwargs)
        # The acknowledgement claims a final status; the order itself still works.
        return SimpleNamespace(id=order.id, status=OrderStatus.FILLED, filled_qty="10")

    monkeypatch.setattr(guard.lane, "broker_submit", acknowledged_as_filled)
    _run(guard)
    (rung,) = _exit_orders(sim)
    assert guard.ended_order_reads.get(rung.client_order_id) is None
    before = len(sim.call_log)
    _run(guard)
    # Not a read of the order: the rung is read, and found working.
    assert _client_id_reads(sim, before) == [rung.client_order_id]
    assert len(_exit_orders(sim)) == 1


def test_a_refused_read_of_a_rung_is_a_fault_as_before_and_memorises_nothing(
    tmp_path: Path,
) -> None:
    _farm, sim, guard, rung = _in_exit(tmp_path)
    sim.external_cancel(rung.id)
    sim.fail_next("get_order_by_client_id", 429)
    memory = dict(guard.ended_order_reads)
    _run(guard)
    # The broker's own refusal (one that survived the library's retries) is what it was before
    # this change: a protection fault of this guard, retried on the next run.
    assert guard.protection_fault_code == "EXIT_BROKER_ERROR_429"
    assert guard.ended_order_reads == memory and len(_exit_orders(sim)) == 1
    before = len(sim.call_log)
    _run(guard)
    assert _client_id_reads(sim, before)[0] == rung.client_order_id
    assert guard.ended_order_reads[rung.client_order_id][0] == "canceled"
    assert len(_exit_orders(sim)) == 2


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


# ============================================================================================
# Part 2: the guard rebuild
#
# An exit in progress no longer rebuilds the guards from a full account refresh on every tick.
# Its close is seen by the coverage pass, whose own rebuild records the re-entry cooldown and
# the queued reverse (shown end to end by
# test_run_execution_e2e_on_close_auto_reverse_and_60s_reentry in
# tests/test_execution_auto_reverse_reentry.py, which has no rebuild on a tick to lean on any
# more). Every read of a rebuild takes a slot, on
# every lane or on none, above the floor the entry re-peg yields to; a rebuild that gets no
# slots reads nothing and applies nothing. The lists an account refresh read also serve the
# coverage pass of the same tick.
# ============================================================================================

_LANES = tuple(pf.ALPACA_LANE_PROFILES)


def _resting_sims() -> dict[str, FaultInjectingAlpacaSim]:
    """Three paper simulators in the pre-market that fill nothing by themselves."""
    return {acct: FaultInjectingAlpacaSim(session="PRE_MARKET", auto_fill=False) for acct in _LANES}


def _supervise(
    root: Path,
    sims: dict[str, FaultInjectingAlpacaSim],
    script: dict[int, Any],
    *,
    ticks: int,
    cadence: float = 0.0,
    scan: bool = True,
    trade_updates: bool = False,
) -> SimpleNamespace:
    """``run_execution`` over the simulators; ``cadence`` 0 runs a coverage pass on every tick."""
    scan_doc = tiers._scan_with_one_mover("PRE_MARKET", "LONG")[0] if scan else None
    return tiers._run_p3_supervisor(
        root,
        sims,
        session="PRE_MARKET",
        ticks=ticks,
        script=script,
        cadence=cadence,
        scan_doc=scan_doc,
        trade_updates=trade_updates,
        constants={"GUARD_REST_POLL_SECS": 0.0},
    )


def _read_names(sim: FaultInjectingAlpacaSim, since: int, until: int | None = None) -> list[str]:
    return [call.name for call in sim.call_log[since:until] if call.kind == "read"]


def _marker(
    sims: dict[str, FaultInjectingAlpacaSim], marks: dict[str, dict[str, int]], name: str
) -> Any:
    """A script step that records how long every simulator's call log is at that tick."""

    def step(_ctx: SimpleNamespace) -> None:
        marks[name] = {acct: len(sim.call_log) for acct, sim in sims.items()}

    return step


def _starve_to(lane: pf.AlpacaPaperLane, above_floor: int) -> None:
    """Use up the lane's read room until ``above_floor`` slots remain above the rebuild floor."""
    floor = execution.effective_passive_entry_repeg_min_headroom_rpm(lane)
    while execution.unused_entry_modify_rpm_headroom(lane) > floor + above_floor:
        assert lane.rate_budget.try_consume(time.time(), is_exit=False)
    assert execution.unused_entry_modify_rpm_headroom(lane) == floor + above_floor


def test_an_exit_in_progress_does_not_refresh_the_accounts_on_every_tick(tmp_path: Path) -> None:
    sims = _resting_sims()
    sims[_ACCOUNT].open_position("AMD", 10, "50.00")
    marks: dict[str, dict[str, int]] = {}
    seen: dict[str, Any] = {}

    def breach(ctx: SimpleNamespace) -> None:
        (resting,) = tiers._resting_stops(sims[_ACCOUNT], "AMD")
        price = Decimal(str(resting.stop_price)) - Decimal("0.50")
        sims[_ACCOUNT].set_price("AMD", str(price))
        ctx.sip.deliver("AMD", str(price), datetime.now(UTC))

    def in_exit(ctx: SimpleNamespace) -> None:
        seen["triggered"] = ctx.guards["AMD"].triggered
        _marker(sims, marks, "from")(ctx)

    run = _supervise(
        tmp_path, sims, {3: breach, 5: in_exit, 9: _marker(sims, marks, "to")}, ticks=10
    )
    assert seen["triggered"] is True and run.ctx.guards["AMD"].triggered is True
    for acct, sim in sims.items():
        names = _read_names(sim, marks["from"][acct], marks["to"][acct])
        # Four ticks with the exit in progress: no lane's account was read, and a flat lane
        # was read by the coverage pass alone (one pair a tick).
        assert "get_account" not in names, (acct, names)
        if acct != _ACCOUNT:
            assert names == ["get_all_positions", "get_orders"] * 4, (acct, names)
            # No read of a flat lane was deferred for the other lane's exit.
            assert "reads_deferred_total" not in run.farm.lanes[acct].counters


def test_a_new_scanner_generation_is_rebuilt_on_every_lane_or_on_none(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    sims = _resting_sims()
    marks: dict[str, dict[str, int]] = {}
    used: dict[str, dict[str, int]] = {}
    short = _LANES[2]

    def budget(ctx: SimpleNamespace, name: str) -> None:
        used[name] = {
            acct: len(lane.rate_budget._timestamps) for acct, lane in ctx.farm.lanes.items()
        }

    def starve(ctx: SimpleNamespace) -> None:
        # Two slots above the floor on one lane: the refresh needs three.
        _starve_to(ctx.farm.lanes[short], execution.REBUILD_READS_ACCOUNT_REFRESH - 1)
        _marker(sims, marks, "starved")(ctx)
        budget(ctx, "starved")

    def still_starved(ctx: SimpleNamespace) -> None:
        _marker(sims, marks, "waited")(ctx)
        budget(ctx, "waited")
        seen_deferred["count"] = ctx.farm.lanes[short].counters.get("rebuild_deferred_total", 0)
        for lane in ctx.farm.lanes.values():
            lane.rate_budget._timestamps.clear()
        budget(ctx, "freed")

    def rebuilt(ctx: SimpleNamespace) -> None:
        _marker(sims, marks, "rebuilt")(ctx)
        budget(ctx, "rebuilt")

    seen_deferred: dict[str, int] = {}
    with caplog.at_level("WARNING", logger="tier0_sota.live.execution"):
        run = _supervise(
            tmp_path, sims, {1: starve, 3: still_starved, 4: rebuilt}, ticks=5, cadence=3600.0
        )
    for acct, sim in sims.items():
        # Two ticks with one lane short of room: no lane was read at all, and no lane's budget
        # was touched (all of the rebuild's reads, or none).
        assert _read_names(sim, marks["starved"][acct], marks["waited"][acct]) == [], acct
        assert used["waited"][acct] == used["starved"][acct], acct
        # Room is back: the same generation is rebuilt on the next tick, three counted reads a
        # lane.
        assert _read_names(sim, marks["waited"][acct], marks["rebuilt"][acct]) == [
            "get_account",
            "get_all_positions",
            "get_orders",
        ], acct
        assert (
            used["rebuilt"][acct] - used["freed"][acct] == execution.REBUILD_READS_ACCOUNT_REFRESH
        )
    # Deferred on each of the two ticks, counted on the lane that was short, and logged.
    assert seen_deferred["count"] == 2
    assert run.farm.lanes[short].counters["rebuild_deferred_total"] == 2
    assert "rebuild_deferred_total" not in run.farm.lanes[_LANES[0]].counters
    lines = [r.getMessage() for r in caplog.records if "rebuild_deferred_total" in r.getMessage()]
    assert len(lines) == 1 and short in lines[0] and "nothing applied" in lines[0]


def test_the_coverage_pass_of_the_same_tick_reads_no_lane_a_second_time(tmp_path: Path) -> None:
    sims = _resting_sims()
    marks: dict[str, dict[str, int]] = {}
    _supervise(
        tmp_path,
        sims,
        {
            1: _marker(sims, marks, "generation"),
            2: _marker(sims, marks, "plain"),
            3: _marker(sims, marks, "end"),
        },
        ticks=4,
    )
    for acct, sim in sims.items():
        # The tick that rebuilds for the new generation: the refresh's three reads serve the
        # coverage pass too.
        assert _read_names(sim, marks["generation"][acct], marks["plain"][acct]) == [
            "get_account",
            "get_all_positions",
            "get_orders",
        ], acct
        # A tick without a rebuild: the pass reads its own pair.
        assert _read_names(sim, marks["plain"][acct], marks["end"][acct]) == [
            "get_all_positions",
            "get_orders",
        ], acct


def test_a_close_is_rebuilt_by_the_coverage_pass_with_counted_reads_or_not_at_all(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    sims = _resting_sims()
    sim = sims[_ACCOUNT]
    sim.open_position("AMD", 10, "50.00")
    flat_lane = _LANES[1]
    marks: dict[str, dict[str, int]] = {}
    seen: dict[str, Any] = {}

    def breach(ctx: SimpleNamespace) -> None:
        (resting,) = tiers._resting_stops(sim, "AMD")
        price = Decimal(str(resting.stop_price)) - Decimal("0.50")
        sim.set_price("AMD", str(price))
        ctx.sip.deliver("AMD", str(price), datetime.now(UTC))

    def pause_over(ctx: SimpleNamespace) -> None:
        # The ladder's one-second pause has passed: this tick's run sends the exit order.
        assert ctx.guards["AMD"].triggered is True
        ctx.guards["AMD"].last_exit_check = 0.0

    def exit_fills(ctx: SimpleNamespace) -> None:
        (rung,) = _exit_orders(sim, "AMD")
        # A flat lane is left with room for the coverage pass's pair and no more.
        _starve_to(ctx.farm.lanes[flat_lane], 2)
        sim.fill(rung.id)
        assert tiers._position_qty(sim, "AMD") == 0
        _marker(sims, marks, "flat")(ctx)

    def deferred(ctx: SimpleNamespace) -> None:
        _marker(sims, marks, "deferred")(ctx)
        seen["guard_stands"] = "AMD" in ctx.guards
        seen["deferred"] = ctx.farm.lanes[flat_lane].counters.get("rebuild_deferred_total", 0)
        seen["cooldowns"] = dict(ctx.drive.docs[tiers._EXECUTION_STATUS][-1]["reentry_cooldowns"])
        for lane in ctx.farm.lanes.values():
            lane.rate_budget._timestamps.clear()
        seen["used"] = {
            acct: len(lane.rate_budget._timestamps) for acct, lane in ctx.farm.lanes.items()
        }

    def after(ctx: SimpleNamespace) -> None:
        _marker(sims, marks, "after")(ctx)
        seen["used_after"] = {
            acct: len(lane.rate_budget._timestamps) for acct, lane in ctx.farm.lanes.items()
        }

    with caplog.at_level("WARNING", logger="tier0_sota.live.execution"):
        run = _supervise(
            tmp_path,
            sims,
            {3: breach, 4: pause_over, 5: exit_fills, 6: deferred, 7: after},
            ticks=8,
            scan=False,
        )
    # The pass saw the close and asked for a rebuild, but one lane had no room above the floor:
    # nothing was read a second time on any lane and the guard stood.
    for acct in _LANES:
        names = _read_names(sims[acct], marks["flat"][acct], marks["deferred"][acct])
        assert names.count("get_all_positions") == 1, (acct, names)
    assert seen["guard_stands"] is True and seen["deferred"] == 1
    assert "AMD" not in seen["cooldowns"]
    # Room is back: the next pass rebuilds on a second, counted position list of every lane,
    # removes the guard and records the close.
    for acct in _LANES:
        names = _read_names(sims[acct], marks["deferred"][acct], marks["after"][acct])
        assert names.count("get_all_positions") == 2, (acct, names)
        assert "get_account" not in names
        # The pass's pair and the second position list, all counted.
        assert seen["used_after"][acct] - seen["used"][acct] >= 3, acct
    assert "AMD" not in run.ctx.guards
    assert run.status["reentry_cooldowns"]["AMD"]["closed_side"] == "LONG"
    lines = [r.getMessage() for r in caplog.records if "rebuild_deferred_total" in r.getMessage()]
    assert len(lines) == 1 and flat_lane in lines[0]


def test_a_coverage_pass_that_cannot_read_a_lane_is_counted_and_logged(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    sims = _resting_sims()
    unread = _LANES[1]

    def no_room(ctx: SimpleNamespace) -> None:
        lane = ctx.farm.lanes[unread]
        while lane.rate_budget.try_consume(time.time(), is_exit=False):
            pass

    with caplog.at_level("WARNING", logger="tier0_sota.live.execution"):
        run = _supervise(tmp_path, sims, {2: no_room}, ticks=6, scan=False)
    # The passes of ticks 2 to 6 could not read that lane and decided nothing. Each is counted;
    # one line says so (and the next comes no sooner than READ_DEFERRAL_LOG_SECS later).
    assert run.farm.lanes[unread].counters["coverage_pass_unread_total"] == 5
    assert "coverage_pass_unread_total" not in run.farm.lanes[_LANES[0]].counters
    lines = [
        r.getMessage() for r in caplog.records if "coverage_pass_unread_total" in r.getMessage()
    ]
    assert len(lines) == 1 and unread in lines[0] and "READ_DEFERRED" in lines[0]
    assert execution.READ_DEFERRAL_LOG_SECS == 30.0


def test_a_coverage_pass_that_a_fill_event_asked_for_reads_for_itself(tmp_path: Path) -> None:
    sims = _resting_sims()
    marks: dict[str, dict[str, int]] = {}

    def fill_event(ctx: SimpleNamespace) -> None:
        _marker(sims, marks, "generation")(ctx)
        order = SimpleNamespace(id="some-order", symbol="XYZ", side="buy", status="filled")
        update = SimpleNamespace(event="fill", order=order, timestamp=datetime.now(UTC))
        asyncio.run(ctx.drive.trade_updates.handler(update))

    _supervise(
        tmp_path,
        sims,
        {1: fill_event, 2: _marker(sims, marks, "end")},
        ticks=3,
        cadence=3600.0,
        trade_updates=True,
    )
    for acct, sim in sims.items():
        # The fill may be newer than the lists the refresh of this tick read: the pass it asked
        # for takes its own pair.
        assert _read_names(sim, marks["generation"][acct], marks["end"][acct]) == [
            "get_account",
            "get_all_positions",
            "get_orders",
            "get_all_positions",
            "get_orders",
        ], acct


def test_a_guard_in_exit_is_not_put_on_hold_when_a_rebuild_leaves_it_standing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sims = _resting_sims()
    sim = sims[_ACCOUNT]
    sim.open_position("AMD", 10, "50.00")
    real_restore = execution.restore_guards
    settling = {"on": False, "rebuilds": 0}

    def restore_guards(*args: Any, **kwargs: Any) -> dict[str, execution.Guard]:
        if settling["on"]:
            # A rebuild that cannot resolve the close yet (as while a fresh fill settles): the
            # guard is left standing.
            settling["rebuilds"] += 1
            return dict(kwargs["existing_guards"])
        return real_restore(*args, **kwargs)

    monkeypatch.setattr(execution, "restore_guards", restore_guards)
    assert execution.REBUILD_RETRY_HOLD_SECS == 60.0

    def breach(ctx: SimpleNamespace) -> None:
        (resting,) = tiers._resting_stops(sim, "AMD")
        price = Decimal(str(resting.stop_price)) - Decimal("0.50")
        sim.set_price("AMD", str(price))
        ctx.sip.deliver("AMD", str(price), datetime.now(UTC))

    def pause_over(ctx: SimpleNamespace) -> None:
        ctx.guards["AMD"].last_exit_check = 0.0

    def exit_fills(_ctx: SimpleNamespace) -> None:
        (rung,) = _exit_orders(sim, "AMD")
        settling["on"] = True
        sim.fill(rung.id)

    def settled(ctx: SimpleNamespace) -> None:
        assert "AMD" in ctx.guards and settling["rebuilds"] == 2  # ticks 5 and 6
        settling["on"] = False

    run = _supervise(
        tmp_path, sims, {3: breach, 4: pause_over, 5: exit_fills, 7: settled}, ticks=9, scan=False
    )
    # The pass after the fill settled rebuilt again at once, with no sixty-second pause, and
    # recorded the close.
    assert "AMD" not in run.ctx.guards
    assert run.status["reentry_cooldowns"]["AMD"]["closed_side"] == "LONG"


def test_a_rebuild_after_a_ledger_change_is_never_held_back(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    sims = _resting_sims()
    marks: dict[str, dict[str, int]] = {}
    short = _LANES[2]

    def fill_recorded(ctx: SimpleNamespace) -> None:
        _starve_to(ctx.farm.lanes[short], execution.REBUILD_READS_ACCOUNT_REFRESH - 1)
        ledger = ctx.farm.lanes[_ACCOUNT].duckdb_path
        stat = ledger.stat()
        os.utime(ledger, ns=(stat.st_atime_ns, stat.st_mtime_ns + 5_000_000_000))
        _marker(sims, marks, "changed")(ctx)

    with caplog.at_level("WARNING", logger="tier0_sota.live.execution"):
        run = _supervise(
            tmp_path,
            sims,
            {3: fill_recorded, 4: _marker(sims, marks, "after")},
            ticks=5,
            cadence=3600.0,
        )
    for acct, sim in sims.items():
        # One lane has no room above the floor, and the rebuild runs on every lane all the same.
        assert _read_names(sim, marks["changed"][acct], marks["after"][acct]) == [
            "get_account",
            "get_all_positions",
            "get_orders",
        ], acct
    counters = run.farm.lanes[short].counters
    assert counters["rebuild_over_budget_total"] == 1 and "rebuild_deferred_total" not in counters
    assert "rebuild_over_budget_total" not in run.farm.lanes[_ACCOUNT].counters
    lines = [
        r.getMessage() for r in caplog.records if "rebuild_over_budget_total" in r.getMessage()
    ]
    assert len(lines) == 1 and short in lines[0] and "ledger change" in lines[0]


def test_a_position_without_a_guard_is_adopted_within_one_pass_while_another_is_in_exit(
    tmp_path: Path,
) -> None:
    sims = _resting_sims()
    sim = sims[_ACCOUNT]
    sim.open_position("AMD", 10, "50.00")
    seen: dict[str, Any] = {}

    def breach(ctx: SimpleNamespace) -> None:
        (resting,) = tiers._resting_stops(sim, "AMD")
        price = Decimal(str(resting.stop_price)) - Decimal("0.50")
        sim.set_price("AMD", str(price))
        ctx.sip.deliver("AMD", str(price), datetime.now(UTC))

    def appears(ctx: SimpleNamespace) -> None:
        assert ctx.guards["AMD"].triggered is True and "NVDA" not in ctx.guards
        sim.open_position("NVDA", 5, "100.00")

    def next_tick(ctx: SimpleNamespace) -> None:
        seen["adopted"] = "NVDA" in ctx.guards
        seen["stop"] = tiers._stop_cover_qty(sim, "NVDA")

    run = _supervise(tmp_path, sims, {3: breach, 5: appears, 6: next_tick}, ticks=7, scan=False)
    # The coverage pass of the tick it appeared in adopted it and attached its stop; the guard
    # in exit is still in exit.
    assert seen == {"adopted": True, "stop": 5}
    assert run.ctx.guards["AMD"].triggered is True and not run.ctx.guards["NVDA"].triggered


def test_the_accounts_are_refreshed_no_less_often_during_an_exit_than_outside_one(
    tmp_path: Path,
) -> None:
    """Equity, the daily fuse and the entries gate come from the account refresh.

    It runs once for every scanner generation (and after a ledger change, and before an
    admission), with or without an exit in progress. An exit adds refreshes (the trigger is
    written to the ledger) and takes none away.
    """

    def supervise(root: Path, in_exit: bool) -> tuple[dict[int, int], dict[int, float | None]]:
        sims = _resting_sims()
        sim = sims[_ACCOUNT]
        sim.open_position("AMD", 10, "50.00")
        account_reads: dict[int, int] = {}
        verified: dict[int, float | None] = {}

        def breach(ctx: SimpleNamespace) -> None:
            if in_exit:
                (resting,) = tiers._resting_stops(sim, "AMD")
                price = Decimal(str(resting.stop_price)) - Decimal("0.50")
                sim.set_price("AMD", str(price))
                ctx.sip.deliver("AMD", str(price), datetime.now(UTC))

        def note(tick: int) -> Any:
            def step(ctx: SimpleNamespace) -> None:
                account_reads[tick] = len(sims[_LANES[1]].calls("get_account"))
                verified[tick] = ctx.farm.lanes[_LANES[1]].equity_verified_at
                if tick == 6:
                    doc = tiers._scan_with_one_mover("PRE_MARKET", "LONG")[0]
                    path = root / "manifests" / tiers._SCAN_MANIFEST
                    path.write_text(json.dumps(doc), encoding="utf-8")

            return step

        run = _supervise(
            root, sims, {3: breach} | {tick: note(tick) for tick in (5, 6, 7, 8)}, ticks=9
        )
        assert run.ctx.guards["AMD"].triggered is in_exit
        return account_reads, verified

    plain, plain_verified = supervise(tmp_path / "plain", False)
    exiting, exit_verified = supervise(tmp_path / "exit", True)
    # Outside an exit: start-up and the first generation read the account, tick 5 does not,
    # the generation written at tick 6 does, once.
    assert plain[5] == plain[6] == 2 and plain[7] == plain[8] == 3
    for tick in (5, 6, 7, 8):
        assert exiting[tick] >= plain[tick], tick
    # The new generation is refreshed during the exit as outside it, and equity is verified
    # again by it.
    assert exiting[7] - exiting[6] >= 1
    for verified in (plain_verified, exit_verified):
        assert verified[6] is not None and verified[7] is not None
        assert verified[7] > verified[6]
