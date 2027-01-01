"""Item 835: the exit ladder reads the broker only for what can still change.

Part 1 (ended orders). An order is *ended* for the ladder when a read of that order showed one of
the four statuses the broker documents as final (``execution.BROKER_FINAL_ORDER_STATUSES``). An
ended exit rung, and an ended entry order and stop, are not read again until the guard tracks
another order id. Nothing that ran before is skipped: the current working rung and the
not-found check of the next rung are read on every run, and the position is the last read of
every run that sends an exit order.

The guards here are adopted or owned on the fault-injecting broker simulator, whose call log
counts every round trip.
"""

from __future__ import annotations

import asyncio
import collections
import dataclasses
import json
import os
import re
import time
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Literal
from uuid import UUID

import pytest
from alpaca.common.exceptions import APIError
from alpaca.data.enums import DataFeed
from alpaca.trading.enums import OrderSide, OrderStatus, TimeInForce
from alpaca.trading.requests import (
    GetOrderByIdRequest,
    LimitOrderRequest,
    ReplaceOrderRequest,
    StopOrderRequest,
)
from tests import test_execution_auto_reverse_reentry as rev
from tests import test_live_tiers as tiers
from tests.alpaca_sim import FaultInjectingAlpacaSim

from tier0_sota import risk
from tier0_sota.live import execution, runner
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
    # This run reads the rung (and learns that it ended) and finds the next one free. The
    # position it read before the rungs may be older than what ended the rung, so it reads the
    # position again and sends the next rung on that.
    second_id = f"{rung.client_order_id}-1"
    assert _client_id_reads(sim, before) == [rung.client_order_id, second_id]
    assert _reads(sim, before) == [
        "get_open_position",
        "get_order_by_client_id",
        "get_order_by_client_id",
        "get_open_position",
    ]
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
    _farm, sim, guard = _owned_on_a_farm(root)
    return sim, guard


def _owned_on_a_farm(
    root: Path,
    *,
    symbol: str = "NVDA",
) -> tuple[pf.PaperFarmCoordinator, FaultInjectingAlpacaSim, execution.Guard]:
    """The same, with its farm."""
    farm, sim = _paper_farm(root, "RTH")
    sim.set_price(symbol, "100.00")
    lane = farm.lanes[_ACCOUNT]
    entry = lane.submit_guarded_entry(
        symbol=symbol,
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
        symbol,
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
    return farm, sim, guard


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
_ACCOUNT_REFRESH = ["get_account", "get_all_positions", "get_orders"]
# The lists a rebuild's stop check acts on: read after the adoption, never before it.
_STOP_CHECK_PAIR = ["get_all_positions", "get_orders"]


def _resting_sims(session: str = "PRE_MARKET") -> dict[str, FaultInjectingAlpacaSim]:
    """Three paper simulators (in the pre-market) that fill nothing by themselves."""
    assert session in ("PRE_MARKET", "RTH")
    return {acct: FaultInjectingAlpacaSim(session=session, auto_fill=False) for acct in _LANES}


def _supervise(
    root: Path,
    sims: dict[str, FaultInjectingAlpacaSim],
    script: dict[int, Any],
    *,
    ticks: int,
    cadence: float = 0.0,
    scan: bool = True,
    trade_updates: bool = False,
    session: str = "PRE_MARKET",
    minute_et: int = 11 * 60,
    constants: dict[str, Any] | None = None,
    data_client: Any = None,
) -> SimpleNamespace:
    """``run_execution`` over the simulators; ``cadence`` 0 runs a coverage pass on every tick."""
    scan_doc = tiers._scan_with_one_mover(session, "LONG")[0] if scan else None
    merged_constants: dict[str, Any] = {
        "GUARD_REST_POLL_SECS": 0.0,
        # Pin REST price fallback well past slow-runner tick jitter unless a test explicitly
        # opts in via ``constants``, so default _FreshQuotes(100.0) cannot ratchet non-100 guards.
        "GUARD_PRICE_REST_FALLBACK_SECS": 3600.0,
        "_minute_of_day_et": lambda _now: minute_et,
    }
    if constants:
        merged_constants.update(constants)
    return tiers._run_p3_supervisor(
        root,
        sims,
        session=session,
        ticks=ticks,
        script=script,
        cadence=cadence,
        scan_doc=scan_doc,
        trade_updates=trade_updates,
        data_client=data_client,
        # The time of day is fixed: from 15:50 New York time the margin trim reads its own
        # pair in the regular session, and a run must not depend on the hour it is run at.
        constants=merged_constants,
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


def _starve_above_share(lane: pf.AlpacaPaperLane, above: int) -> None:
    """Leave ``above`` read slots over the line the ladder's repeat reads stop at.

    That line is the re-peg floor plus the share held back for the last rank.
    """
    _starve_to(lane, execution.EXIT_LADDER_LAST_RANK_SHARE_SLOTS + above)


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
            _fresh_budget(lane)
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
        # Room is back: the same generation is rebuilt on the next tick: three counted reads a
        # lane, and the pair of lists the stop check acts on, read after the adoption.
        assert _read_names(sim, marks["waited"][acct], marks["rebuilt"][acct]) == [
            *_ACCOUNT_REFRESH,
            *_STOP_CHECK_PAIR,
        ], acct
        assert used["rebuilt"][acct] - used["freed"][acct] == (
            execution.REBUILD_READS_ACCOUNT_REFRESH + execution.REBUILD_READS_STOP_CHECK_PAIR
        )
    # Deferred on each of the two ticks, counted on the lane that was short, and logged.
    assert seen_deferred["count"] == 2
    assert run.farm.lanes[short].counters["rebuild_deferred_total"] == 2
    assert "rebuild_deferred_total" not in run.farm.lanes[_LANES[0]].counters
    lines = [r.getMessage() for r in caplog.records if "rebuild_deferred_total" in r.getMessage()]
    assert len(lines) == 1 and short in lines[0] and "nothing applied" in lines[0]


def test_the_coverage_pass_of_the_same_tick_reads_no_lane_a_second_time(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sims = _resting_sims()
    marks: dict[str, dict[str, int]] = {}
    # The pairs each stop check and coverage pass acts on, by tick (review round 1: counting the
    # names alone passes on main too, where the pass reuses the lists read before the adoption).
    acted_on: dict[str, list[Any]] = {}
    tick = {"name": "start"}
    real_ensure = execution.ensure_native_protective_stops

    def ensure(*args: Any, **kwargs: Any) -> Any:
        acted_on.setdefault(tick["name"], []).append(kwargs.get("snapshots"))
        return real_ensure(*args, **kwargs)

    monkeypatch.setattr(execution, "ensure_native_protective_stops", ensure)

    def at(name: str) -> Any:
        mark = _marker(sims, marks, name)

        def step(ctx: SimpleNamespace) -> None:
            mark(ctx)
            tick["name"] = name

        return step

    _supervise(tmp_path, sims, {1: at("generation"), 2: at("plain"), 3: at("end")}, ticks=4)
    # The tick of the generation: the stop check after the rebuild, then the coverage pass, and
    # the pass acts on the very lists the stop check read after the adoption.
    check, coverage = acted_on["generation"]
    assert check is not None and coverage is not None and set(check) == set(sims)
    for acct in sims:
        assert coverage[acct][0] is check[acct][0] and coverage[acct][1] is check[acct][1], acct
    for acct, sim in sims.items():
        # The tick that rebuilds for the new generation: the refresh's three reads, then the
        # pair the stop check acts on, read after the adoption. That pair serves the coverage
        # pass of the tick too.
        assert _read_names(sim, marks["generation"][acct], marks["plain"][acct]) == [
            *_ACCOUNT_REFRESH,
            *_STOP_CHECK_PAIR,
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
        # Another lane has nothing left at all: no read slot, and its exit reserve is down to
        # the four slots kept for order calls. That is the one case in which the rebuild the
        # pass asks for is deferred: with a read slot it reads on that, and with none it reads
        # on the reserve in its floored form.
        _spend_to(ctx.farm.lanes[flat_lane], 4)
        sim.fill(rung.id)
        assert tiers._position_qty(sim, "AMD") == 0
        _marker(sims, marks, "flat")(ctx)

    def deferred(ctx: SimpleNamespace) -> None:
        _marker(sims, marks, "deferred")(ctx)
        seen["guard_stands"] = "AMD" in ctx.guards
        seen["deferred"] = {
            acct: lane.counters.get("rebuild_deferred_total", 0)
            for acct, lane in ctx.farm.lanes.items()
        }
        seen["cooldowns"] = dict(ctx.drive.docs[tiers._EXECUTION_STATUS][-1]["reentry_cooldowns"])
        for lane in ctx.farm.lanes.values():
            _fresh_budget(lane)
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
    # The pass saw the close and asked for a rebuild, but one lane had no slot of any kind
    # for its read: nothing was read a second time on any lane and the guard stood. (The lane
    # without a slot was not read by the pass either.)
    for acct in _LANES:
        names = _read_names(sims[acct], marks["flat"][acct], marks["deferred"][acct])
        assert names.count("get_all_positions") == int(acct != flat_lane), (acct, names)
    assert seen["guard_stands"] is True
    # Counted on the lane short of room and on the lane that holds the waiting position.
    assert seen["deferred"] == {_LANES[0]: 1, flat_lane: 1, _LANES[2]: 0}
    assert "AMD" not in seen["cooldowns"]
    # Room is back: the next pass rebuilds on a second, counted position list of every lane,
    # removes the guard and records the close; its stop check then acts on a pair read after
    # that rebuild.
    for acct in _LANES:
        names = _read_names(sims[acct], marks["deferred"][acct], marks["after"][acct])
        assert names == [*_STOP_CHECK_PAIR, "get_all_positions", *_STOP_CHECK_PAIR], acct
        # The pass's pair, the second position list and the pair after the rebuild, all counted.
        assert seen["used_after"][acct] - seen["used"][acct] >= 5, acct
    assert "AMD" not in run.ctx.guards
    assert run.status["reentry_cooldowns"]["AMD"]["closed_side"] == "LONG"
    lines = [r.getMessage() for r in caplog.records if "rebuild_deferred_total" in r.getMessage()]
    # One line a lane, and each names the lane short of room and the position that waits.
    assert len(lines) == 2
    assert all(flat_lane in line and f"{_LANES[0]}:AMD" in line for line in lines)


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
            *_ACCOUNT_REFRESH,
            *_STOP_CHECK_PAIR,  # the rebuild's stop check, after the adoption
            *_STOP_CHECK_PAIR,  # the pass the fill asked for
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


def _record_a_fill(ctx: SimpleNamespace, acct: str = _ACCOUNT) -> None:
    """Change the ledger of ``acct`` as a recorded fill does."""
    ledger = ctx.farm.lanes[acct].duckdb_path
    stat = ledger.stat()
    os.utime(ledger, ns=(stat.st_atime_ns, stat.st_mtime_ns + 5_000_000_000))


def _published_counters(status: Any, acct: str) -> dict[str, int]:
    """The counters of ``acct`` as the status document shows them outside the process."""
    if isinstance(status, dict):
        per_account = status.get("per_account")
        if isinstance(per_account, dict) and "counters" in per_account.get(acct, {}):
            return per_account[acct]["counters"]
        for value in status.values():
            found = _published_counters(value, acct)
            if found:
                return found
    return {}


def _after_a_position_list(
    sim: FaultInjectingAlpacaSim, symbol: str, nth: int, then: Any
) -> dict[str, int]:
    """Run ``then(qty)`` right after the ``nth`` position list that shows ``symbol``."""
    real = sim.get_all_positions
    state = {"shown": 0, "after_call": 0}

    def get_all_positions(*args: Any, **kwargs: Any) -> Any:
        listed = real(*args, **kwargs)
        held = [pos for pos in listed if str(pos.symbol) == symbol]
        if held:
            state["shown"] += 1
            if state["shown"] == nth:
                then(int(Decimal(str(held[0].qty))))
                state["after_call"] = len(sim.call_log)
        return listed

    sim.get_all_positions = get_all_positions  # type: ignore[method-assign]
    return state


def _sell_after_a_position_list(
    sim: FaultInjectingAlpacaSim, symbol: str, nth: int
) -> dict[str, int]:
    """The owner sells ``symbol`` right after the ``nth`` position list that shows it."""
    return _after_a_position_list(
        sim, symbol, nth, lambda qty: sim.open_position(symbol, -qty, str(sim.price(symbol)))
    )


def _stop_submits(sim: FaultInjectingAlpacaSim, symbol: str) -> list[str]:
    return [
        call.outcome
        for call in sim.calls("submit_order")
        if call.payload["symbol"] == symbol and call.payload["type"] in ("stop", "stop_limit")
    ]


# The list a rebuild adopts from, counted among the position lists that show the position
# from the tick it appears: a rebuild from an account refresh adopts from the first, the
# coverage pass's own rebuild from the second (the first is the pass's own).
_ADOPTED_FROM = {"ledger change": 1, "new scan": 1, "coverage pass": 2}


@pytest.mark.parametrize("path", sorted(_ADOPTED_FROM))
@pytest.mark.parametrize("sold", [True, False], ids=["sold", "held"])
@pytest.mark.parametrize("session", ["PRE_MARKET", "RTH"])
def test_a_position_sold_while_the_guards_are_rebuilt_gets_no_stop(
    tmp_path: Path, path: str, sold: bool, session: str
) -> None:
    """The stop check of a rebuild acts on lists read after the adoption, on every path.

    A position without a stop appears, and the rebuild adopts it from a position list. The
    owner sells it right after that list was read, before the stop check reads. The check
    reads its own pair after the adoption, sees no position and sends no stop. (The simulator
    would accept a sell stop for a position that is gone as an opening order.) Where the
    position is still held, the same rebuild sends its stop, straight after the check's pair:
    the check is not skipped and the stop does not wait for a later pass.

    In the regular session too: the adoption of a rebuild attaches no stop from the list it
    was handed, which was read before it; the stop check attaches it.
    """
    sims = _resting_sims(session)
    sim = sims[_ACCOUNT]
    seen: dict[str, Any] = {}
    scan_path = tmp_path / "manifests" / tiers._SCAN_MANIFEST

    def appears(ctx: SimpleNamespace) -> None:
        sim.open_position("AMD", 10, "50.00")
        if sold:
            seen["sale"] = _sell_after_a_position_list(sim, "AMD", _ADOPTED_FROM[path])
        seen["from"] = len(sim.call_log)
        if path == "ledger change":
            _record_a_fill(ctx)
        elif path == "new scan":
            doc = tiers._scan_with_one_mover(session, "LONG")[0]
            scan_path.write_text(json.dumps(doc), encoding="utf-8")

    def after(ctx: SimpleNamespace) -> None:
        seen["to"] = len(sim.call_log)
        seen["adopted"] = "AMD" in ctx.guards

    run = _supervise(
        tmp_path,
        sims,
        {3: appears, 4: after},
        ticks=5,
        # Only the path under test rebuilds: the coverage pass runs on every tick or on none.
        cadence=0.0 if path == "coverage pass" else 3600.0,
        session=session,
    )
    # ("get_asset" is the adoption's own read of the symbol: it marks where the adoption ran.)
    names = _read_names(sim, seen["from"], seen["to"])
    assert "get_asset" in names
    adoption_at = names.index("get_asset")
    names.remove("get_asset")
    refresh = [] if path == "coverage pass" else _ACCOUNT_REFRESH
    own_pair = _STOP_CHECK_PAIR if path == "coverage pass" else []
    second_list = ["get_all_positions"] if path == "coverage pass" else []
    # The rebuild's reads, then the pair of the stop check: read after the adoption.
    assert names[: len(refresh) + len(own_pair) + len(second_list) + 2] == [
        *refresh,
        *own_pair,
        *second_list,
        *_STOP_CHECK_PAIR,
    ], names
    # The adoption ran after the rebuild's reads and before the check's pair.
    assert adoption_at == len(refresh) + len(own_pair) + len(second_list)
    assert seen["adopted"] is True  # the rebuild did adopt it from the earlier list
    if sold:
        # The sale fell after the list the rebuild adopted from and before the check's pair.
        adopted_from = (
            len(refresh) + len(own_pair) + len(second_list) - (0 if path == "coverage pass" else 1)
        )
        assert seen["sale"]["after_call"] - seen["from"] == adopted_from, seen
        assert _stop_submits(sim, "AMD") == []
        assert sim.inspect_orders("open", "AMD") == []
        assert tiers._position_qty(sim, "AMD") == 0  # and no short was opened
    else:
        assert _stop_submits(sim, "AMD") == ["ok"]
        assert tiers._stop_cover_qty(sim, "AMD") == 10
        # Within the same rebuild: the stop is the next call after the check's pair.
        every_call = [call.name for call in sim.call_log[seen["from"] : seen["to"]]]
        assert every_call[adoption_at : adoption_at + 4] == [
            "get_asset",
            *_STOP_CHECK_PAIR,
            "submit_order",
        ], every_call
    assert run.status["supervision_faults"]["process"] == 0


@pytest.mark.parametrize("path", sorted(_ADOPTED_FROM))
@pytest.mark.parametrize("session", ["PRE_MARKET", "RTH"])
def test_a_stop_check_that_cannot_read_a_lane_does_not_act_on_the_lists_before_the_adoption(
    tmp_path: Path, path: str, session: str
) -> None:
    """The pair after the adoption cannot be read: a counted skip, and a later check acts.

    The lists read before the adoption show a position without a stop. The check does not
    fall back on them, and in the regular session the adoption does not attach from them
    either: no stop goes out until a check has read the lane again. The wait is counted on
    the lane. The lane is owed a stop check from then on, but the pair that was sent and
    failed is not sent a second time on the same tick (once a tick per lane): the next
    check, here the pass a fill event asks for, reads it.
    """
    sims = _resting_sims(session)
    sim = sims[_ACCOUNT]
    seen: dict[str, Any] = {}

    def appears(ctx: SimpleNamespace) -> None:
        sim.open_position("AMD", 10, "50.00")
        _after_a_position_list(
            sim, "AMD", _ADOPTED_FROM[path], lambda _qty: sim.fail_next("get_all_positions", 500)
        )
        seen["from"] = len(sim.call_log)
        if path == "ledger change":
            _record_a_fill(ctx)
        elif path == "new scan":
            doc = tiers._scan_with_one_mover(session, "LONG")[0]
            (tmp_path / "manifests" / tiers._SCAN_MANIFEST).write_text(
                json.dumps(doc), encoding="utf-8"
            )

    def after(ctx: SimpleNamespace) -> None:
        seen["unread"] = ctx.farm.lanes[_ACCOUNT].counters.get("coverage_pass_unread_total", 0)
        seen["adopted"] = "AMD" in ctx.guards
        if path != "coverage pass":
            # No pass has run since (none is due): the position stands without a stop, and no
            # stop was sent on the lists the refresh read. A fill event asks for the next pass.
            seen["stops_before_the_pass"] = _stop_submits(sim, "AMD")
            order = SimpleNamespace(id="some-order", symbol="XYZ", side="buy", status="filled")
            update = SimpleNamespace(event="fill", order=order, timestamp=datetime.now(UTC))
            asyncio.run(ctx.drive.trade_updates.handler(update))

    run = _supervise(
        tmp_path,
        sims,
        {3: appears, 4: after},
        ticks=6,
        cadence=0.0 if path == "coverage pass" else 3600.0,
        trade_updates=True,
        session=session,
    )
    assert seen["adopted"] is True and seen["unread"] == 1
    assert seen.get("stops_before_the_pass", []) == []
    calls = [
        (call.name, call.outcome)
        for call in sim.call_log[seen["from"] :]
        if call.name in ("get_all_positions", "get_orders", "submit_order")
    ]
    failed = calls.index(("get_all_positions", "fault:500"))
    sent = calls.index(("submit_order", "ok"))
    # The stop went out on a pair read whole after the read that failed: the pair of the next
    # coverage pass, or of a later rebuild's own stop check (the adoption changed the ledger).
    assert sent - 2 > failed
    assert calls[sent - 2 : sent] == [("get_all_positions", "ok"), ("get_orders", "ok")]
    assert _stop_submits(sim, "AMD") == ["ok"] and tiers._stop_cover_qty(sim, "AMD") == 10
    assert _published_counters(run.status, _ACCOUNT)["coverage_pass_unread_total"] == 1


def test_an_adopted_position_gets_its_stop_with_its_own_lane_out_of_read_slots(
    tmp_path: Path,
) -> None:
    """The lane of the new position has three read slots when the pass starts.

    The pass's pair takes two and its rebuild's position list the third. The pair of the stop
    check that ends the rebuild is read on the exit reserve in its floored form: the position
    has its stop within the pass, and the slots kept for order calls are not touched.
    """
    sims = _resting_sims()
    sim = sims[_ACCOUNT]
    seen: dict[str, Any] = {}

    def appears(ctx: SimpleNamespace) -> None:
        lane = ctx.farm.lanes[_ACCOUNT]
        _spend_read_room(lane, leave=3)
        seen["read_slots"] = (
            lane.rate_budget.max_rpm - lane.rate_budget.exit_reserve_rpm - (_used(lane))
        )
        sim.open_position("NVDA", 5, "100.00")

    def next_tick(ctx: SimpleNamespace) -> None:
        lane = ctx.farm.lanes[_ACCOUNT]
        seen["adopted"] = "NVDA" in ctx.guards
        seen["stop"] = tiers._stop_cover_qty(sim, "NVDA")
        seen["deferred"] = lane.counters.get("rebuild_deferred_total", 0)
        seen["unread"] = lane.counters.get("coverage_pass_unread_total", 0)
        seen["reserve_reads"] = lane.counters.get("rebuild_reserve_reads_total", 0)
        seen["reserve_kept"] = _used(lane) <= lane.rate_budget.max_rpm - 4

    _supervise(tmp_path, sims, {3: appears, 4: next_tick}, ticks=5, scan=False)
    assert seen == {
        "read_slots": 3,
        "adopted": True,
        "stop": 5,
        "deferred": 0,
        "unread": 0,
        "reserve_reads": 2,
        "reserve_kept": True,
    }


def test_a_rebuild_after_a_ledger_change_waits_for_room_above_the_floor_on_every_lane(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """The rebuild after a ledger change is of the last class, like the one for a new scan.

    One lane is short of the floor when a fill is recorded on another. No lane is read: the
    rebuild takes only what the ladder and the coverage pass leave, on every lane or on none,
    and never reads on the exit reserve. The deferral is counted and logged. The ledger
    signature stays as it was, so the change is not lost: on the first tick with room the
    rebuild runs on every lane.
    """
    sims = _resting_sims()
    marks: dict[str, dict[str, int]] = {}
    short = _LANES[2]

    def fill_recorded(ctx: SimpleNamespace) -> None:
        _starve_to(ctx.farm.lanes[short], execution.REBUILD_READS_ACCOUNT_REFRESH - 1)
        _record_a_fill(ctx)
        _marker(sims, marks, "changed")(ctx)

    def room_again(ctx: SimpleNamespace) -> None:
        _marker(sims, marks, "room")(ctx)
        _fresh_budget(ctx.farm.lanes[short])

    with caplog.at_level("WARNING", logger="tier0_sota.live.execution"):
        run = _supervise(
            tmp_path,
            sims,
            {3: fill_recorded, 6: room_again, 7: _marker(sims, marks, "after")},
            ticks=9,
            cadence=3600.0,
        )
    for acct, sim in sims.items():
        # Ticks 3, 4 and 5: deferred, nothing read. Tick 6 has room: the rebuild runs.
        assert _read_names(sim, marks["changed"][acct], marks["room"][acct]) == [], acct
        assert _read_names(sim, marks["room"][acct], marks["after"][acct]) == [
            *_ACCOUNT_REFRESH,
            *_STOP_CHECK_PAIR,
        ]
    assert _published_counters(run.status, short)["rebuild_deferred_total"] == 3
    for lane in run.farm.lanes.values():
        assert "rebuild_reserve_reads_total" not in lane.counters  # never on the reserve
        assert "rebuild_over_budget_total" not in lane.counters  # the counter is gone
    lines = [r.getMessage() for r in caplog.records if "rebuild_deferred_total" in r.getMessage()]
    assert len(lines) == 1 and "ledger change" in lines[0] and short in lines[0]


def test_a_rebuild_after_a_ledger_change_runs_no_more_often_than_its_interval(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A change seen inside the interval is served at its end, and not before."""
    assert execution.LEDGER_REBUILD_MIN_INTERVAL_SECS == 30.0

    def refreshes(root: Path, interval: float, ends: bool = False) -> dict[str, int]:
        sims = _resting_sims()
        marks: dict[str, dict[str, int]] = {}
        sim = sims[_ACCOUNT]

        def second_change(ctx: SimpleNamespace) -> None:
            _marker(sims, marks, "second")(ctx)
            _record_a_fill(ctx, _LANES[1])

        with monkeypatch.context() as patched:
            patched.setattr(execution, "LEDGER_REBUILD_MIN_INTERVAL_SECS", interval)

            def interval_ends(ctx: SimpleNamespace) -> None:
                _marker(sims, marks, "end")(ctx)
                if ends:
                    # As if the interval had run out: the supervisor reads the value on
                    # every tick, so no test has to wait for the clock.
                    patched.setattr(execution, "LEDGER_REBUILD_MIN_INTERVAL_SECS", 0.0)

            _supervise(
                root,
                sims,
                {
                    3: lambda ctx: (_marker(sims, marks, "first")(ctx), _record_a_fill(ctx)),
                    5: second_change,
                    8: interval_ends,
                },
                ticks=11,
                cadence=3600.0,
            )

        def count(since: str, until: str | None = None) -> int:
            end = marks[until][_ACCOUNT] if until else None
            return _read_names(sim, marks[since][_ACCOUNT], end).count("get_account")

        return {
            "first": count("first", "second"),
            "second, inside": count("second", "end"),
            "after the end": count("end"),
        }

    # The first change is served at once. The second lands inside the interval and waits.
    assert refreshes(tmp_path / "long", 3600.0) == {
        "first": 1,
        "second, inside": 0,
        "after the end": 0,
    }
    # At the end of the interval it is served, once.
    assert refreshes(tmp_path / "ends", 3600.0, ends=True) == {
        "first": 1,
        "second, inside": 0,
        "after the end": 1,
    }
    # With no interval every change has its rebuild.
    assert refreshes(tmp_path / "none", 0.0) == {
        "first": 1,
        "second, inside": 1,
        "after the end": 0,
    }


def test_a_row_that_lands_while_a_rebuild_reads_starts_another_rebuild(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The ledgers' state is noted before the rebuild reads them, not after it.

    A row written by another process while the rebuild reads would otherwise be taken as read
    without having been read. And a rebuild that finds nothing new does not start another.
    """

    def refreshes(root: Path, lands_during_the_read: bool) -> int:
        sims = _resting_sims()
        marks: dict[str, dict[str, int]] = {}
        sim = sims[_ACCOUNT]
        state: dict[str, Any] = {"armed": False, "ctx": None}
        positions_at_broker = sim.get_all_positions

        def get_all_positions() -> Any:
            if state["armed"] and lands_during_the_read:
                state["armed"] = False
                _record_a_fill(state["ctx"], _LANES[1])  # another process writes a row
            return positions_at_broker()

        def fill_recorded(ctx: SimpleNamespace) -> None:
            state.update(armed=True, ctx=ctx)
            _marker(sims, marks, "changed")(ctx)
            _record_a_fill(ctx)

        with monkeypatch.context() as patched:
            patched.setattr(sim, "get_all_positions", get_all_positions)
            patched.setattr(execution, "LEDGER_REBUILD_MIN_INTERVAL_SECS", 0.0)
            _supervise(root, sims, {3: fill_recorded}, ticks=8, cadence=3600.0)
        return _read_names(sim, marks["changed"][_ACCOUNT]).count("get_account")

    assert refreshes(tmp_path / "quiet", lands_during_the_read=False) == 1
    assert refreshes(tmp_path / "lands", lands_during_the_read=True) == 2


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


def test_a_position_without_a_guard_is_adopted_with_its_lane_at_the_floor(tmp_path: Path) -> None:
    """The rebuild the coverage pass asks for has the pass's rank, not the last one.

    A long exit holds its lane at the floor, where a reader of the last rank finds no room. The
    position found without a guard is adopted all the same, on a read slot below the floor, and
    gets its stop.
    """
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
        lane = ctx.farm.lanes[_ACCOUNT]
        _starve_to(lane, 0)
        seen["left"] = execution.unused_entry_modify_rpm_headroom(lane)
        sim.open_position("NVDA", 5, "100.00")

    def next_tick(ctx: SimpleNamespace) -> None:
        lane = ctx.farm.lanes[_ACCOUNT]
        seen["adopted"] = "NVDA" in ctx.guards
        seen["stop"] = tiers._stop_cover_qty(sim, "NVDA")
        seen["deferred"] = lane.counters.get("rebuild_deferred_total", 0)
        seen["below_floor"] = execution.unused_entry_modify_rpm_headroom(lane) < seen.pop("left")

    _supervise(tmp_path, sims, {3: breach, 5: appears, 6: next_tick}, ticks=7, scan=False)
    assert seen == {"adopted": True, "stop": 5, "deferred": 0, "below_floor": True}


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

        # Give both runs the same ledger change before measuring scanner refreshes.
        # Otherwise the first detectable DuckDB write can occur during tick 6's
        # refresh, adding a legitimate ledger rebuild only to the plain run at 7.
        run = _supervise(
            root,
            sims,
            {2: _record_a_fill, 3: breach} | {tick: note(tick) for tick in (5, 6, 7, 8)},
            ticks=9,
        )
        assert run.ctx.guards["AMD"].triggered is in_exit
        return account_reads, verified

    plain, plain_verified = supervise(tmp_path / "plain", False)
    exiting, exit_verified = supervise(tmp_path / "exit", True)
    # Outside an exit: start-up and the first generation read the account, and where that
    # generation did not already cover the ledger change, one rebuild more reads it.
    # Tick 5 reads nothing. The generation written at tick 6 does, once.
    assert plain[5] == plain[6] and plain[6] in (2, 3)
    assert plain[7] == plain[8] == plain[6] + 1
    for tick in (5, 6, 7, 8):
        assert exiting[tick] >= plain[tick], tick
    # The new generation is refreshed during the exit as outside it, and equity is verified
    # again by it.
    assert exiting[7] - exiting[6] >= 1
    for verified in (plain_verified, exit_verified):
        assert verified[6] is not None and verified[7] is not None
        assert verified[7] > verified[6]


# ============================================================================================
# Part 3: the ladder's reads and order calls take slots
#
# The run no longer takes one exit-class slot at its gate for everything it sends. Every read
# takes a slot first, and each order call an exit slot of its own. A guard reads in the second
# rank while a fresh read of this session showed its exit order working: a read slot only, above
# the floor that keeps the coverage pass its room. Every other guard in exit reads in the first
# rank: a read slot, else the exit reserve in its floored form. With no slot the run ends before
# that read, cancels, replaces and submits nothing on a state it did not read, and is counted.
# ============================================================================================


class _Clock:
    """The ``time`` module as the execution module sees it, moved by hand.

    Both clocks stand still at the moment the clock was made, plus ``offset``; every reading
    is a millionth of a second later than the one before, so that readings keep their order.
    The second-by-second runs below therefore do not depend on how fast the machine is.
    """

    def __init__(self) -> None:
        self.offset = 0.0
        self._time = time.time()
        self._monotonic = time.monotonic()
        self._readings = 0

    def _tick(self) -> float:
        self._readings += 1
        return self.offset + self._readings * 1e-6

    def time(self) -> float:
        return self._time + self._tick()

    def monotonic(self) -> float:
        return self._monotonic + self._tick()

    def __getattr__(self, name: str) -> Any:
        return getattr(time, name)


def _used(lane: pf.AlpacaPaperLane, now_s: float | None = None) -> int:
    """Slots of the lane's budget in use in the last sixty seconds."""
    now = time.time() if now_s is None else now_s
    return sum(1 for stamp in lane.rate_budget._timestamps if stamp > now - 60.0)


def _fresh_budget(lane: pf.AlpacaPaperLane) -> None:
    """Give the lane a new, empty budget of the same size.

    The tests never write the state of a ``risk.py`` object (the keeper's ruling, review round 1
    of PR 343): where a reset is meant, the lane gets a new budget, and slots are only ever
    taken through ``try_consume``.
    """
    old = lane.rate_budget
    lane.rate_budget = risk.ProtectiveExitRateBudget(old.max_rpm, old.exit_reserve_fraction)


def _set_used(lane: pf.AlpacaPaperLane, used: int, now_s: float | None = None) -> None:
    """Put the lane at exactly ``used`` slots in use, all taken at ``now_s`` (default: now).

    A new budget, filled through ``try_consume``: the read room first, then the reserve.
    """
    _fresh_budget(lane)
    budget = lane.rate_budget
    room = budget.max_rpm - budget.exit_reserve_rpm
    at = time.time() if now_s is None else now_s
    for taken in range(used):
        assert budget.try_consume(at, is_exit=taken >= room)
    assert _used(lane, at) == used


def _spend_read_room(lane: pf.AlpacaPaperLane, leave: int = 0) -> None:
    """Use up the lane's read room, down to ``leave`` slots; the exit reserve is not touched."""
    room = lane.rate_budget.max_rpm - lane.rate_budget.exit_reserve_rpm
    while _used(lane) < room - leave:
        assert lane.rate_budget.try_consume(time.time(), is_exit=False)


def _spend_to(lane: pf.AlpacaPaperLane, free: int) -> None:
    """Use the whole budget, reserve included, until ``free`` slots are left."""
    _spend_read_room(lane)
    while _used(lane) < lane.rate_budget.max_rpm - free:
        assert lane.rate_budget.try_consume(time.time(), is_exit=True)


def _working(root: Path) -> tuple[FaultInjectingAlpacaSim, execution.Guard, Any]:
    """An adopted guard in the second rank: its exit rung rests and a run has read it working."""
    _farm, sim, guard, rung = _in_exit(root)
    assert guard.exit_reads_rank(_SESSION) == 1  # sent, not yet read back
    _run(guard)
    assert guard.exit_reads_rank(_SESSION) == 3
    return sim, guard, rung


def test_the_rank_of_a_guards_reads() -> None:
    assert execution.EXIT_WORKING_READ_MAX_AGE_SECS == execution.GUARD_DATA_STALE_SECS == 30.0
    guard = execution.Guard.__new__(execution.Guard)
    guard.exit_working_read_mono = 0.0
    guard.exit_working_read_session = ""
    guard.exit_last_order_call_mono = 0.0
    now = 1000.0
    # No exit order was ever read as working: first rank.
    assert guard.exit_reads_rank("PRE_MARKET", now) == 1
    guard.exit_working_read_mono = now
    guard.exit_working_read_session = "PRE_MARKET"
    assert guard.exit_reads_rank("PRE_MARKET", now) == 3
    # The reading ages out after thirty seconds, and does not carry into another session.
    assert guard.exit_reads_rank("PRE_MARKET", now + 30.0) == 3
    assert guard.exit_reads_rank("PRE_MARKET", now + 30.1) == 2
    assert guard.exit_reads_rank("AFTER_HOURS", now) == 1
    # An order call sent since (the stop or a rung cancelled, a rung sent) makes it first rank
    # until an exit order is read as working again.
    guard.exit_last_order_call_mono = now + 1.0
    assert guard.exit_reads_rank("PRE_MARKET", now + 2.0) == 1
    guard.exit_working_read_mono = now + 3.0
    assert guard.exit_reads_rank("PRE_MARKET", now + 4.0) == 3


def test_a_guard_with_a_working_exit_order_and_no_read_slot_sends_nothing(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    sim, guard, rung = _working(tmp_path)
    lane = guard.lane
    line = (
        execution.effective_passive_entry_repeg_min_headroom_rpm(lane)
        + execution.EXIT_LADDER_LAST_RANK_SHARE_SLOTS
    )
    # At the line the repeat reads stop at (the floor plus the share): one more read slot
    # would be needed for the two reads of a run (the position and the rung), so the run does
    # not start and no half-run spends a slot.
    _starve_above_share(lane, 0)
    used = _used(lane)
    calls = len(sim.call_log)
    with caplog.at_level("WARNING", logger="tier0_sota.live.execution"):
        for _ in range(3):
            _run(guard)
    assert len(sim.call_log) == calls and _used(lane) == used
    assert guard.exit_skips == 3 and guard.exit_skip_streak == 3
    assert lane.counters["exit_ladder_skips_total"] == 3
    assert lane.counters["reads_deferred_total"] >= 3
    # Not a fault, and the working exit order is as it was.
    assert guard.protection_fault_code is None
    assert sim.inspect_order(rung.id).status in (OrderStatus.NEW, OrderStatus.ACCEPTED)
    assert len(_exit_orders(sim)) == 1
    # One line for the run of skips: the count and the seconds since the last completed run.
    lines = [r.getMessage() for r in caplog.records if "exit_ladder_skips" in r.getMessage()]
    assert len(lines) == 1
    assert "skips in a row=1" in lines[0] and "seconds since the last completed run=" in lines[0]
    assert "NVDA" in lines[0] and "class=3" in lines[0]
    assert execution.EXIT_SKIP_LOG_SECS == 10.0
    # One slot above the line: both reads fit, the run completes and the run of skips ends.
    _fresh_budget(lane)
    _starve_above_share(lane, 1)
    before = len(sim.call_log)
    _run(guard)
    assert _reads(sim, before) == ["get_open_position", "get_order_by_client_id"]
    assert guard.exit_skip_streak == 0 and guard.exit_skips == 3
    assert execution.unused_entry_modify_rpm_headroom(lane) == line - 1


def test_a_guard_with_a_working_exit_order_never_reads_from_the_reserve(tmp_path: Path) -> None:
    sim, guard, _rung = _working(tmp_path)
    lane = guard.lane
    _spend_read_room(lane)
    calls = len(sim.call_log)
    _run(guard)
    # The whole exit reserve is free, and the second rank does not touch it.
    assert len(sim.call_log) == calls and guard.exit_skips == 1
    assert _used(lane) == lane.rate_budget.max_rpm - lane.rate_budget.exit_reserve_rpm


def test_a_guard_with_no_working_exit_order_reads_from_the_reserve_and_its_orders_go_out(
    tmp_path: Path,
) -> None:
    _farm, sim, guards = _adopted(tmp_path)
    guard = guards["NVDA"]
    lane = guard.lane
    _spend_read_room(lane)  # the read room is used up before the stop is even breached
    reserve = lane.rate_budget.exit_reserve_rpm
    start_calls, start_used = len(sim.call_log), _used(lane)
    _trigger(guard, sim)
    # First rank (no exit order): the reads come from the reserve and the stop's cancel goes out.
    assert tiers._stop_cover_qty(sim, "NVDA") == 0
    assert guard.exit_reads_rank(_SESSION) == 1
    _run(guard)
    # Right after the cancel the guard is still first rank: its reads and the submit go out.
    (rung,) = _exit_orders(sim)
    assert guard.exit_skips == 0
    # Every call of the two runs, read or order, took one slot of the reserve.
    sent = len(sim.call_log) - start_calls
    assert _used(lane) - start_used == sent and sent < reserve
    assert len(sim.calls("cancel_order_by_id")) == 1 and rung.client_order_id
    # The next run reads the rung as working, from the reserve; from then on the guard is
    # second rank and waits for read room.
    _run(guard)
    assert guard.exit_reads_rank(_SESSION) == 3 and guard.exit_skips == 0
    calls = len(sim.call_log)
    _run(guard)
    assert len(sim.call_log) == calls and guard.exit_skips == 1


def test_a_waiting_run_reads_like_the_last_class_and_never_on_the_reserve(
    tmp_path: Path,
) -> None:
    """A guard that only waits on the broker: here, for the cancel of its stop to be applied.

    Its runs are served in class 3: above the floor and the share, and on any read slot once
    the guard has gone unread for thirty seconds. They never read on the exit reserve, which
    is the acting runs'. When the wait ends, the run that reads it acts at once.
    """
    assert execution.EXIT_WAITING_RUN_CLASS == 3
    assert execution.EXIT_WAITING_UNREAD_MAX_SECS == 30.0
    _farm, sim, guards = _adopted(tmp_path)
    guard = guards["NVDA"]
    lane = guard.lane
    (stop,) = tiers._resting_stops(sim, "NVDA")
    sim.defer_cancels(stop.id, show_pending_cancel=True)
    _trigger(guard, sim)  # the cancel is accepted and not applied
    _run(guard)  # an acting run: it reads the stop as pending cancel and has nothing to do
    assert guard.exit_reads_rank(_SESSION) == 1 and guard.exit_act_owed(_SESSION) is False
    assert guard._ladder_read_class(_SESSION) == (3, False)
    # With read room above the line it is served on every run.
    skips = guard.exit_skips
    _run(guard)
    assert guard.exit_skips == skips
    # At the line (the floor plus the share) it is not, though the reserve is free.
    _starve_above_share(lane, 0)
    before, used = len(sim.call_log), _used(lane)
    _run(guard)
    assert guard.exit_skips == skips + 1 and len(sim.call_log) == before and _used(lane) == used
    # Unread for more than thirty seconds, it reads on any read slot, below the line too.
    guard.exit_first_run_mono = time.monotonic() - 60.0
    guard.exit_last_complete_mono = time.monotonic() - 31.0
    assert guard._ladder_read_class(_SESSION) == (2, False)
    _run(guard)
    assert guard.exit_skips == skips + 1 and len(sim.call_log) > before
    # With the read room used up it does not go on to the reserve.
    _spend_read_room(lane)
    guard.exit_last_complete_mono = time.monotonic() - 31.0
    before, used = len(sim.call_log), _used(lane)
    _run(guard)
    assert guard.exit_skips == skips + 2 and len(sim.call_log) == before and _used(lane) == used
    assert "exit_read_unslotted_total" not in lane.counters
    # The wait ends. The first run that is served reads the stop as ended, and from that read
    # on the run is an acting run: the exit order goes out in the same run, on the reserve.
    sim.complete_cancel(stop.id)
    _set_used(lane, _used(lane) - guard._ladder_min_reads())
    _run(guard)
    assert len(_exit_orders(sim)) == 1 and guard.exit_act_owed(_SESSION) is True


def test_a_run_that_keeps_working_stops_does_not_start_without_room_for_its_four_reads(
    tmp_path: Path,
) -> None:
    """The reads a repeat run cannot do without, in the mode that keeps working stops.

    There the run reads the position, its rung, the open orders and the position after them:
    four, where the same guard outside that mode reads two. With room for three above the
    line the repeat reads stop at, the run does not start: nothing is read and no slot is
    taken, so that it does not spend three reads and end before the one it acts on.
    """
    sim, guard, _rung = _working(tmp_path)
    lane = guard.lane
    assert guard._ladder_min_reads() == 2
    guard.deferred_residual_exit = True
    assert guard._ladder_min_reads() == 4
    assert guard._ladder_read_class(_SESSION) == (3, False)
    _starve_above_share(lane, 2)
    before, used, skips = len(sim.call_log), _used(lane), guard.exit_skips
    _run(guard)
    assert guard.exit_skips == skips + 1 and len(sim.call_log) == before and _used(lane) == used
    # Outside that mode the same room is enough for the run's two reads.
    guard.deferred_residual_exit = False
    _run(guard)
    assert guard.exit_skips == skips + 1 and len(sim.call_log) == before + 2


def test_an_acting_run_is_never_refused_a_read_and_leaves_the_order_calls_their_slots(
    tmp_path: Path,
) -> None:
    """The run after a trigger, with the budget used up to the four slots kept for order calls.

    Its reads take no slot of those four. They are sent all the same, each counted as a read
    without a slot, because the order calls the four are kept for cannot be decided without
    them; the submit then goes out on one of the four.
    """
    _farm, sim, guards = _adopted(tmp_path)
    guard = guards["NVDA"]
    lane = guard.lane
    _trigger(guard, sim)  # an order call (the cancel of the stop): the next run is an acting run
    assert guard.exit_act_due is True and guard.exit_reads_rank(_SESSION) == 1
    _spend_to(lane, 4)
    before = len(sim.call_log)
    _run(guard)
    reads = _reads(sim, before)
    assert reads and lane.counters["exit_read_unslotted_total"] == len(reads)
    assert len(_exit_orders(sim)) == 1 and guard.exit_skips == 0
    assert _used(lane) == lane.rate_budget.max_rpm - 3
    # The run after the submit is an acting run as well: it reads the new rung. That run
    # completes with nothing new, and the runs after it are waiting runs.
    _run(guard)
    assert guard.exit_reads_rank(_SESSION) == 3 and guard.exit_act_due is False


def test_an_order_call_that_gets_no_exit_slot_is_not_sent_and_is_a_counted_skip(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _farm, sim, guards = _adopted(tmp_path)
    guard = guards["NVDA"]
    lane = guard.lane
    _trigger(guard, sim)
    # The reads are let through here, to reach the order call with the whole budget in use.
    # (By themselves first-rank reads stop while four slots are left, so this cannot arise from
    # the ladder's own reads; it can from other callers of the reserve.)
    monkeypatch.setattr(guard, "_take_ladder_read_slot", lambda _what: None)
    _spend_to(lane, 0)
    stamp = guard.exit_last_order_call_mono
    mutating = sim.mutating_call_count
    _run(guard)
    assert sim.mutating_call_count == mutating and _exit_orders(sim) == []
    assert guard.exit_skips == 1 and guard.exit_last_order_call_mono == stamp
    assert lane.counters["exit_ladder_skips_total"] == 1
    assert guard.protection_fault_code is None
    # With one slot free the submit goes out, on an exit slot of its own.
    _set_used(lane, _used(lane) - 1)
    _run(guard)
    assert len(_exit_orders(sim)) == 1 and _used(lane) == lane.rate_budget.max_rpm
    assert guard.exit_last_order_call_mono > stamp


def test_every_call_of_the_ladder_takes_one_slot(tmp_path: Path) -> None:
    _farm, sim, guards = _adopted(tmp_path)
    guard = guards["NVDA"]
    lane = guard.lane
    calls, used = len(sim.call_log), _used(lane)

    def spent() -> tuple[int, int]:
        return len(sim.call_log) - calls, _used(lane) - used

    _trigger(guard, sim)  # reads, then the cancel of the stop
    _run(guard)  # reads, then the submit of the first rung
    for _ in range(3):
        _run(guard)  # the position and the working rung
    (rung,) = _exit_orders(sim)
    sim.external_cancel(rung.id)
    _run(guard)  # the ended rung, the not-found check, the submit of the second rung
    for _ in range(2):
        _run(guard)
    sent, slots = spent()
    # No run took a slot at its gate, and no call went out without one.
    assert sent == slots and sent > 15
    assert len(_exit_orders(sim)) == 2 and guard.exit_skips == 0
    assert "exit_read_unslotted_total" not in lane.counters


def _replaced_rung(
    root: Path,
) -> tuple[FaultInjectingAlpacaSim, execution.Guard, Any, Any]:
    """A guard whose resting exit rung was replaced from outside, and the replacement applied.

    Reading the rung by its client order id now returns the replaced order, so the ladder has
    to walk one hop along the chain to reach the order that works.
    """
    sim, guard, rung = _working(root)
    _run(guard)
    assert guard._ladder_read_class(_SESSION) == (3, False)
    lower = float(Decimal(str(rung.limit_price)) - Decimal("0.05"))
    successor = sim.replace_order_by_id(rung.id, execution.ReplaceOrderRequest(limit_price=lower))
    sim.complete_replace(rung.id)
    assert str(sim.inspect_order(rung.id).replaced_by) == str(successor.id)
    return sim, guard, rung, successor


def test_a_hop_along_a_replacement_chain_is_sent_without_a_slot_and_counted(
    tmp_path: Path,
) -> None:
    """A run of the last class has slots for its two reads and none for the hop it then finds.

    The rung it reads by its client id was replaced. The hop to the successor is not cut
    short for want of a slot: it goes out without one, counted, the successor is read as
    working, and the run completes.
    """
    sim, guard, _rung, successor = _replaced_rung(tmp_path)
    lane = guard.lane
    # Room for the two reads a run of the last class starts with (the position, and the rung
    # by its client id), down to the line it stops at; none for a third.
    _starve_above_share(lane, 1)
    before, skips, used = len(sim.call_log), guard.exit_skips, _used(lane)
    _run(guard)
    calls = sim.call_log[before:]
    assert [call.name for call in calls] == [
        "get_open_position",
        "get_order_by_client_id",
        "get_order_by_id",
    ]
    assert str(successor.id) in calls[-1].path
    assert guard.exit_skips == skips and _used(lane) == used + 2
    assert lane.counters["exit_read_unslotted_total"] == 1
    assert guard._ladder_chain_hop is False
    # The successor was read as working: the guard's reads are of the last class again.
    assert guard.exit_reads_rank(_SESSION) == 3


def test_a_hop_along_a_replacement_chain_is_under_the_cap_of_reads_without_a_slot(
    tmp_path: Path,
) -> None:
    sim, guard, _rung, _successor = _replaced_rung(tmp_path)
    lane = guard.lane
    _starve_above_share(lane, 1)
    for _ in range(execution.EXIT_UNSLOTTED_READS_MAX_PER_MINUTE):
        assert execution._unslotted_exit_read_allowed(lane, time.time()) is True
    before, skips = len(sim.call_log), guard.exit_skips
    _run(guard)
    # The hop is not sent: the run ends there as a skip, counted under the cap's own reason.
    assert [call.name for call in sim.call_log[before:]] == [
        "get_open_position",
        "get_order_by_client_id",
    ]
    assert guard.exit_skips == skips + 1
    assert lane.counters["exit_read_unslotted_cap_refused_total"] == 1
    assert "exit_read_unslotted_total" not in lane.counters


def test_order_calls_go_out_through_a_full_minute_of_three_guards_in_exit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Term 2 over a full window: three exits rest on one lane and the ladder ticks once a second.

    The share and the pass run together (term a of the ruling on the share). The three ladders
    read above the floor plus the share, and a guard left unread for thirty seconds reads on
    any read slot; none of them touches the exit reserve. The coverage pass reads its pair on
    every pass, from the cold start on. Every guard is served in turn, and at the end, with the
    read room used up altogether, an exit submit, a stop cancel, a re-peg cancel and a stop
    replace still go out. The stop must be routed before the coverage pass can replace it.
    """
    symbols = ("AAA", "BBB", "CCC", "DDD", "EEE")
    farm, sim, guards = _adopted(tmp_path, symbols)
    lane = farm.lanes[_ACCOUNT]
    budget = lane.rate_budget
    room = budget.max_rpm - budget.exit_reserve_rpm
    floor = execution.effective_passive_entry_repeg_min_headroom_rpm(lane)
    in_exit = [guards[symbol] for symbol in symbols[:3]]
    for guard in in_exit:
        _trigger(guard, sim)
        _run(guard)
        _run(guard)
        assert guard.exit_reads_rank(_SESSION) == 3
    clock = _Clock()
    monkeypatch.setattr(execution, "time", clock)
    _fresh_budget(lane)
    budget = lane.rate_budget

    def used_now() -> int:
        return _used(lane, clock.time())

    share = execution.EXIT_LADDER_LAST_RANK_SHARE_SLOTS
    completed = {guard.symbol: 0 for guard in in_exit}
    passes_read = 0
    reads_before = sim.read_call_count
    peak = 0
    for second in range(180):
        clock.offset += 1.0
        if second == 120:
            # Measure the last minute, once the window has filled.
            completed = dict.fromkeys(completed, 0)
            passes_read, reads_before = 0, sim.read_call_count
        if second % 2 == 0:
            pair, fault = execution._read_lane_broker_snapshot_pair(_ACCOUNT, lane, clock.time())
            assert pair is not None and fault is None, (second, fault)
            passes_read += 1
        now_mono = clock.monotonic()
        for guard in sorted(
            in_exit,
            key=lambda g: g.exit_reads_order(_SESSION, now_mono),
        ):
            skips = guard.exit_skips
            assert execution.advance_guard_exit(guard, _SESSION) is True
            completed[guard.symbol] += int(guard.exit_skips == skips)
            assert guard.protection_fault_code is None
        peak = max(peak, used_now())
        # No read of these guards takes from the exit reserve, at any second: each of them has
        # an exit order known to work.
        assert used_now() <= room, second
    # In the measured minute: every coverage pass read its pair, the broker saw no more reads
    # than the read room, the share was left to the last rank, and each of the three guards
    # completed runs in turn.
    assert passes_read == 30
    assert sim.read_call_count - reads_before <= room
    assert peak <= room and room - floor - share - 2 <= used_now() <= room - floor - share + 2
    assert min(completed.values()) >= 7 and max(completed.values()) - min(completed.values()) <= 2
    assert all(guard.exit_skips > 0 for guard in in_exit)

    # The owner buys five more of the fifth symbol, and the coverage pass reads its pair while
    # there is still a read slot for it.
    fifth_price = str(sim.price("EEE"))
    sim.open_position("EEE", 5, fifth_price)
    pairs, unread = execution._read_broker_snapshots(farm, clock.time())
    assert unread == [] and set(pairs) == set(farm.lanes)
    # Now the read room is used up altogether, and order calls still go out.
    while budget.try_consume(clock.time(), is_exit=False):
        pass
    assert used_now() >= room
    # A stop cancel and an exit submit: a fourth guard is breached and starts its exit from the
    # reserve (first rank).
    fourth = guards["DDD"]
    cancels = len(sim.calls("cancel_order_by_id"))
    _trigger(fourth, sim)
    assert len(sim.calls("cancel_order_by_id")) == cancels + 1
    clock.offset += 1.0
    assert execution.advance_guard_exit(fourth, _SESSION) is True
    assert len(_exit_orders(sim, "DDD")) == 1 and fourth.exit_skips == 0
    # A re-peg cancel: the session has changed, so the first guard is first rank again and its
    # first run of the new session is an acting run: it reads its rung on the reserve and
    # cancels it.
    first = in_exit[0]
    cancels = len(sim.calls("cancel_order_by_id"))
    clock.offset += 1.0
    assert execution.advance_guard_exit(first, "AFTER_HOURS") is True
    assert len(sim.calls("cancel_order_by_id")) == cancels + 1 and first.exit_repeg_count == 1
    # An accepted pre-open stop cannot be patched. Preserve it and spend no order slot.
    replaces, used_before = len(sim.calls("replace_order_by_id")), used_now()
    actions = execution.ensure_native_protective_stops(
        farm,
        guards,
        session=_SESSION,
        now_utc=datetime.fromtimestamp(clock.time(), UTC),
        snapshots=pairs,
    )
    assert actions == [f"{_ACCOUNT}:EEE:STOP_ACCEPTED_NOT_ROUTED"]
    assert len(sim.calls("replace_order_by_id")) == replaces
    assert used_now() == used_before
    assert tiers._stop_cover_qty(sim, "EEE") == 10
    # As soon as the stop routes, the fresh check and PATCH can use the reserve.
    sim.set_session("RTH")
    actions = execution.ensure_native_protective_stops(
        farm,
        {"EEE": guards["EEE"]},
        session="RTH",
        now_utc=datetime.fromtimestamp(clock.time(), UTC),
        snapshots={_ACCOUNT: ([sim.get_open_position("EEE")], sim.get_orders())},
    )
    assert actions == [f"{_ACCOUNT}:EEE:STOP_RESIZED"]
    assert len(sim.calls("replace_order_by_id")) == replaces + 1
    assert sim.calls("replace_order_by_id")[-1].outcome == "ok"
    assert used_now() == used_before + 2
    # All of it came out of the reserve.
    assert room < used_now() <= budget.max_rpm


def test_guards_short_of_read_room_are_served_in_turn(tmp_path: Path) -> None:
    sims = _resting_sims()
    sim = sims[_ACCOUNT]
    for symbol in ("AMD", "NVDA"):
        sim.open_position(symbol, 10, "50.00")
    seen: dict[str, Any] = {}

    def breach(ctx: SimpleNamespace) -> None:
        for symbol in ("AMD", "NVDA"):
            (resting,) = tiers._resting_stops(sim, symbol)
            price = Decimal(str(resting.stop_price)) - Decimal("0.50")
            sim.set_price(symbol, str(price))
            ctx.sip.deliver(symbol, str(price), datetime.now(UTC))

    def pause_over(ctx: SimpleNamespace) -> None:
        for guard in ctx.guards.values():
            guard.last_exit_check = 0.0

    def room_for_one(ctx: SimpleNamespace) -> None:
        # After the coverage pass's pair, one run of two reads fits above the line the repeat
        # reads stop at, not two.
        seen.setdefault("skips_before", {s: g.exit_skips for s, g in ctx.guards.items()})
        lane = ctx.farm.lanes[_ACCOUNT]
        _fresh_budget(lane)
        _starve_above_share(lane, 2 + 2)
        pause_over(ctx)

    run = _supervise(
        tmp_path,
        sims,
        {3: breach, 4: pause_over, 5: pause_over, 6: pause_over}
        | dict.fromkeys(range(7, 13), room_for_one),
        ticks=13,
        scan=False,
    )
    guards = run.ctx.guards
    assert all(guard.exit_reads_rank("PRE_MARKET") == 3 for guard in guards.values())
    skipped = {s: guards[s].exit_skips - seen["skips_before"][s] for s in ("AMD", "NVDA")}
    # Six ticks with room for one run each: the two guards take turns, three runs and three
    # skips apiece. In symbol order one of them would never run.
    assert skipped == {"AMD": 3, "NVDA": 3}, skipped


def test_the_three_classes_of_ladder_reads_and_the_share(tmp_path: Path) -> None:
    """One read slot at a time: what each class may take, and where it stops."""
    assert execution.EXIT_LADDER_LAST_RANK_SHARE_SLOTS == 30
    _sim, guard, _rung = _working(tmp_path)
    lane = guard.lane
    guard._ladder_session = _SESSION
    floor = execution.effective_passive_entry_repeg_min_headroom_rpm(lane)

    def refused() -> bool:
        used = _used(lane)
        try:
            guard._take_ladder_read_slot("a read")
        except execution._ExitLadderDeferred:
            assert _used(lane) == used
            return True
        assert _used(lane) == used + 1
        return False

    # Class 3, a fresh working reading: a read slot at the line (the floor plus the share),
    # none below it, though sixty and more read slots are left on the lane.
    assert guard.exit_reads_rank(_SESSION) == 3
    _starve_above_share(lane, 0)
    assert refused() is False
    assert refused() is True
    assert execution.unused_entry_modify_rpm_headroom(lane) == floor + 30 - 1
    # Class 2, the same reading grown older than thirty seconds: any read slot, the share and
    # the room below the floor included.
    fresh = guard.exit_working_read_mono
    guard.exit_working_read_mono = time.monotonic() - 31.0
    guard.exit_last_order_call_mono = min(guard.exit_last_order_call_mono, fresh - 60.0)
    assert guard.exit_reads_rank(_SESSION) == 2
    assert refused() is False
    _spend_read_room(lane, leave=1)
    assert refused() is False
    # ... and never the exit reserve, which is untouched and free.
    assert refused() is True
    assert _used(lane) == lane.rate_budget.max_rpm - lane.rate_budget.exit_reserve_rpm
    # Class 3 with the read room gone does not go on to the reserve either.
    guard.exit_working_read_mono = time.monotonic()
    assert guard.exit_reads_rank(_SESSION) == 3 and refused() is True
    assert lane.counters["reads_deferred_total"] == 3
    # Class 1 reads on the reserve in an acting run: after an order call of the ladder ...
    guard.exit_last_order_call_mono = time.monotonic()
    guard._note_exit_act()  # as the order call does
    assert guard.exit_reads_rank(_SESSION) == 1 and refused() is False
    # ... and on the first run of another session, whose working reading is of the old one.
    guard.exit_last_order_call_mono = 0.0
    guard.exit_act_due = False
    guard.exit_working_read_mono = time.monotonic()
    assert guard.exit_reads_rank(_SESSION) == 3
    assert guard.exit_reads_rank("AFTER_HOURS") == 1
    assert guard.exit_act_owed(_SESSION) is False and guard.exit_act_owed("AFTER_HOURS") is True
    guard._ladder_session = "AFTER_HOURS"
    assert refused() is False
    # A waiting run of class 1 (nothing new since its last completed run) does not.
    guard.ended_reads_session = "AFTER_HOURS"
    assert guard._ladder_read_class("AFTER_HOURS") == (3, False) and refused() is True


def test_the_order_of_the_tick_drive_within_the_first_class() -> None:
    def guard(
        working_read: float,
        order_call: float,
        complete: float,
        *,
        session: str = "PRE_MARKET",
        act_due: bool = False,
    ) -> execution.Guard:
        made = execution.Guard.__new__(execution.Guard)
        made.exit_working_read_mono = working_read
        made.exit_working_read_session = "PRE_MARKET"
        made.exit_last_order_call_mono = order_call
        made.exit_last_complete_mono = complete
        made.exit_rungs_seen = {}
        # Nothing owed unless said: the session's first run is behind it, no time is armed.
        made.ended_reads_session = session
        made.exit_act_due = act_due
        made.exit_act_at_mono = 0.0
        return made

    now = 1000.0
    none_working = guard(0.0, 990.0, 999.0)
    other_session = guard(995.0, 990.0, 1.0, session="AFTER_HOURS")
    aged = guard(960.0, 950.0, 1.0)
    fresh = guard(995.0, 990.0, 1.0)
    owes_an_act = guard(996.0, 990.0, 999.5, act_due=True)
    order = sorted(
        [fresh, aged, other_session, none_working, owes_an_act],
        key=lambda each: each.exit_reads_order(
            "AFTER_HOURS" if each is other_session else "PRE_MARKET", now
        ),
    )
    # A guard that owes an act, though its rung reads as working and fresh; then no exit order
    # known to work at all, then a reading of another session, then a reading gone old, then
    # a fresh one; the oldest completed run decides only within a class.
    assert order == [owes_an_act, none_working, other_session, aged, fresh]
    assert owes_an_act.exit_reads_order("PRE_MARKET", now)[:2] == (1, 0)
    assert fresh.exit_reads_order("PRE_MARKET", now)[:2] == (3, 1)


def test_a_re_peg_cancel_that_gets_no_exit_slot_is_not_sent_and_is_a_counted_skip(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sim, guard, _rung = _working(tmp_path)
    lane = guard.lane
    # The reads are let through, to reach the cancel with the whole budget in use.
    monkeypatch.setattr(guard, "_take_ladder_read_slot", lambda _what: None)
    _spend_to(lane, 0)
    cancels = len(sim.calls("cancel_order_by_id"))
    # The session has changed, so the resting rung is stale and is to be cancelled.
    _run(guard, "AFTER_HOURS")
    assert len(sim.calls("cancel_order_by_id")) == cancels and guard.exit_repeg_count == 0
    assert guard.exit_skips == 1 and lane.counters["exit_ladder_skips_total"] == 1
    assert guard.protection_fault_code is None
    # That run read the rung as working, so the guard now waits for read room (second rank).
    # With room the cancel goes out, on an exit slot of its own.
    _fresh_budget(lane)
    _run(guard, "AFTER_HOURS")
    assert len(sim.calls("cancel_order_by_id")) == cancels + 1 and guard.exit_repeg_count == 1
    assert _used(lane) == 1 and guard.exit_skips == 1


def test_a_rung_read_as_ended_puts_the_guard_back_in_the_first_rank(tmp_path: Path) -> None:
    sim, guard, rung = _working(tmp_path)
    sim.external_cancel(rung.id)
    # The ladder is backing off, so the run that reads the rung as cancelled sends nothing.
    guard.next_exit_attempt_mono = time.monotonic() + 60.0
    stamp = guard.exit_last_order_call_mono
    _run(guard)
    assert guard.exit_last_order_call_mono == stamp and len(_exit_orders(sim)) == 1
    # No exit order of the guard works any more: its reads are first rank at once, not after
    # the thirty seconds the old reading would have lasted.
    assert guard.exit_reads_rank(_SESSION) == 1


def test_the_tick_drive_serves_the_first_rank_before_the_oldest_run(tmp_path: Path) -> None:
    sims = _resting_sims()
    sim = sims[_ACCOUNT]
    for symbol in ("AMD", "NVDA"):
        sim.open_position(symbol, 10, "50.00")
    marks: dict[str, int] = {}

    def breach(ctx: SimpleNamespace) -> None:
        for symbol in ("AMD", "NVDA"):
            (resting,) = tiers._resting_stops(sim, symbol)
            price = Decimal(str(resting.stop_price)) - Decimal("0.50")
            sim.set_price(symbol, str(price))
            ctx.sip.deliver(symbol, str(price), datetime.now(UTC))

    def pause_over(ctx: SimpleNamespace) -> None:
        for guard in ctx.guards.values():
            guard.last_exit_check = 0.0

    def arrange(ctx: SimpleNamespace) -> None:
        amd, nvda = ctx.guards["AMD"], ctx.guards["NVDA"]
        assert amd.exit_reads_rank("PRE_MARKET") == nvda.exit_reads_rank("PRE_MARKET") == 3
        # NVDA has sent an order call since its rung was read (first rank); AMD's last
        # completed run is the older one by far.
        nvda.exit_last_order_call_mono = time.monotonic()
        amd.exit_last_complete_mono = 1.0
        pause_over(ctx)
        marks["at"] = len(sim.call_log)

    _supervise(
        tmp_path,
        sims,
        {3: breach, 4: pause_over, 5: pause_over, 6: arrange},
        ticks=8,
        scan=False,
    )
    position_reads = [
        call.path.rsplit("/", 1)[-1]
        for call in sim.call_log[marks["at"] :]
        if call.name == "get_open_position"
    ]
    assert position_reads[:2] == ["NVDA", "AMD"], position_reads


# ============================================================================================
# Part 4: the account refresh before an admission
#
# A reverse the cooldown is going to refuse sends no request. The refresh before an admission,
# of a reverse or of an ordinary entry, takes three read slots on every lane or is not made, in
# the last rank (only above the floor); without it nothing is admitted on that print, and the
# deferral is counted on the lane that was short. The quote of an ordinary entry is tested
# before the refresh, under a reason of its own, and taken again after it.
# ============================================================================================

_BROKER_CALLS = (
    "get_account",
    "get_all_positions",
    "get_orders",
    "get_clock",
    "get_asset",
    "get_open_position",
    "get_order_by_id",
    "get_order_by_client_id",
    "submit_order",
    "cancel_order_by_id",
)


def _record_calls(broker: Any, monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Every request the fake broker receives from here on, by name."""
    calls: list[str] = []

    def recording(name: str, real: Any) -> Any:
        def call(*args: Any, **kwargs: Any) -> Any:
            calls.append(name)
            return real(*args, **kwargs)

        return call

    for name in _BROKER_CALLS:
        monkeypatch.setattr(broker, name, recording(name, getattr(broker, name)))
    return calls


def _queued_reverse(root: Path, monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    """A long NVDA guard has just closed flat on PA1: its reverse is queued, its cooldown runs."""
    now = datetime.now(UTC)
    pa1 = rev._FakePaperBroker(etb_symbols={"NVDA"})
    farm, brokers = rev._make_farm(root, pa1=pa1)
    farm.symbol_lock.try_claim("NVDA", _ACCOUNT)
    guard = rev._make_closed_or_open_guard(
        farm, symbol="NVDA", side="LONG", session="RTH", reverse_flatten=True, now_utc=now
    )
    guard.reentry_eligible_after_utc = (now - timedelta(seconds=60)).isoformat()
    pending: dict[str, execution.PendingReverseCandidate] = {}
    cooldowns: dict[str, execution.RapidReentryCooldown] = {}
    closed = execution.reconcile_closed_guards_for_reverse_and_reentry(
        farm,
        prev_guards={"NVDA": guard},
        active_guards={},
        positions=dict.fromkeys(_LANES, {}),
        pending_reverses=pending,
        reentry_cooldowns=cooldowns,
        session="RTH",
        now_utc=now,
    )
    assert closed["enqueued_reverses"] == ["NVDA"] and cooldowns["NVDA"].closed_side == "LONG"
    data = rev._FakeDataClient({"NVDA": (142.98, 143.02)})
    calls = {acct: _record_calls(broker, monkeypatch) for acct, broker in brokers.items()}

    def print_at(when: datetime) -> tuple[bool, str]:
        data.now_override = when
        return execution.admit_pending_reverse_on_tick(
            farm=farm,
            manifest_dir=root,
            data=data,
            trade=SimpleNamespace(symbol="NVDA", price=143.00, timestamp=when),
            feed=DataFeed.SIP,
            session="RTH",
            guards={},
            pending_reverses=pending,
            reentry_cooldowns=cooldowns,
            now_utc=when,
        )

    return SimpleNamespace(
        now=now, farm=farm, brokers=brokers, calls=calls, data=data, pending=pending, admit=print_at
    )


def test_a_reverse_print_inside_the_cooldown_sends_no_request(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    queued = _queued_reverse(tmp_path, monkeypatch)
    lane = queued.farm.lanes[_ACCOUNT]
    # Five prints inside the cooldown: each is refused by it and counted, as before, and not
    # one request goes to a broker or to the data service, and no slot is taken on any lane.
    for second in range(5):
        when = queued.now + timedelta(seconds=second)
        assert queued.admit(when) == (False, "OPPOSITE_SIDE_COOLDOWN_ACTIVE")
        assert lane.counters["reentry_cooldown_blocks"] == second + 1
    assert all(calls == [] for calls in queued.calls.values())
    assert queued.data.requested_feeds == []
    assert all(_used(each, queued.now.timestamp()) == 0 for each in queued.farm.lanes.values())
    assert "NVDA" in queued.pending
    for acct in _LANES[1:]:
        assert "reentry_cooldown_blocks" not in queued.farm.lanes[acct].counters


def test_a_reverse_print_after_the_cooldown_reads_every_lane_once_and_admits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    queued = _queued_reverse(tmp_path, monkeypatch)
    assert queued.admit(queued.now) == (False, "OPPOSITE_SIDE_COOLDOWN_ACTIVE")
    after = queued.now + timedelta(seconds=61)
    assert queued.admit(after) == (True, "AUTO_REVERSE_DISPATCHED")
    # The refresh read the account, the positions and the open orders of every lane, once, on
    # three read slots a lane.
    refresh = ["get_account", "get_all_positions", "get_orders"]
    for acct in _LANES:
        assert queued.calls[acct][:3] == refresh, (acct, queued.calls[acct])
        for name in refresh[:2]:
            assert queued.calls[acct].count(name) == 1, (acct, name)
    for acct in _LANES[1:]:
        assert queued.calls[acct] == refresh
        assert _used(queued.farm.lanes[acct], after.timestamp()) == 3
    assert _used(queued.farm.lanes[_ACCOUNT], after.timestamp()) >= 3
    assert len(queued.brokers[_ACCOUNT].submitted_requests) == 1 and queued.pending == {}
    # The one block of the first print is all the cooldown counted.
    assert queued.farm.lanes[_ACCOUNT].counters["reentry_cooldown_blocks"] == 1


def test_a_reverse_without_read_room_on_one_lane_reads_no_lane_and_admits_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    queued = _queued_reverse(tmp_path, monkeypatch)
    after = queued.now + timedelta(seconds=61)
    short = queued.farm.lanes[_LANES[2]]
    floor = execution.effective_passive_entry_repeg_min_headroom_rpm(short)
    # Two slots above the floor on the third lane: one short of the refresh's three.
    while execution.unused_entry_modify_rpm_headroom(short, after.timestamp()) > floor + 2:
        assert short.rate_budget.try_consume(after.timestamp(), is_exit=False)
    used = _used(short, after.timestamp())
    execution._admission_deferral_logged.clear()
    with caplog.at_level("WARNING", logger="tier0_sota.live.execution"):
        for _ in range(3):
            assert queued.admit(after) == (False, "ADMISSION_REFRESH_DEFERRED")
    # No lane was read, no slot was taken on any lane, nothing was sent, the reverse waits.
    assert all(calls == [] for calls in queued.calls.values())
    assert _used(short, after.timestamp()) == used
    for acct in _LANES[:2]:
        assert _used(queued.farm.lanes[acct], after.timestamp()) == 0
        assert "admission_refresh_deferred_total" not in queued.farm.lanes[acct].counters
    assert queued.data.requested_feeds == [] and "NVDA" in queued.pending
    # Counted on the lane that was short, on every print; said once.
    assert short.counters["admission_refresh_deferred_total"] == 3
    lines = [
        r.getMessage()
        for r in caplog.records
        if "admission_refresh_deferred_total" in r.getMessage()
    ]
    assert len(lines) == 1 and short.account in lines[0] and "the reverse into NVDA" in lines[0]
    # One slot more and the same print is admitted.
    _set_used(short, _used(short, after.timestamp()) - 1, now_s=after.timestamp())
    assert queued.admit(after) == (True, "AUTO_REVERSE_DISPATCHED")
    assert short.counters["admission_refresh_deferred_total"] == 3


def test_a_reverse_with_no_entry_slot_on_any_lane_is_refused_before_any_request(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    queued = _queued_reverse(tmp_path, monkeypatch)
    after = queued.now + timedelta(seconds=61)
    for lane in queued.farm.lanes.values():
        while lane.rate_budget.try_consume(after.timestamp(), is_exit=False):
            pass
    assert queued.admit(after) == (False, "EXIT_RESERVE_EXHAUSTED")
    assert all(calls == [] for calls in queued.calls.values())
    assert all(
        "admission_refresh_deferred_total" not in lane.counters
        for lane in queued.farm.lanes.values()
    )


class _ScriptedQuotes:
    """Market-data stand-in: a fresh tight quote, or the next scripted one for a symbol.

    Every single-symbol request (an entry lookup) is recorded with what ``at_request`` returns
    at that moment; a list of symbols is the guard keepalive poll and is not.
    """

    def __init__(self, at_request: Any = None) -> None:
        self.script: dict[str, list[tuple[float, float]]] = {}
        self.always: dict[str, tuple[float, float]] = {}
        self.requests: list[tuple[str, Any]] = []
        self.at_request = at_request

    def get_stock_latest_quote(self, request: Any) -> dict[str, Any]:
        symbols = request.symbol_or_symbols
        if not isinstance(symbols, str):
            return tiers._FreshQuotes().get_stock_latest_quote(request)
        self.requests.append((symbols, self.at_request() if self.at_request else None))
        queued = self.script.get(symbols)
        bid, ask = queued.pop(0) if queued else self.always.get(symbols, (100.0, 100.01))
        quote = SimpleNamespace(bid_price=bid, ask_price=ask, timestamp=datetime.now(UTC))
        return {symbols: quote}


_CROSSED = (100.05, 100.00)
_REFRESH = ["get_account", "get_all_positions", "get_orders"]


def _admit(
    root: Path,
    sims: dict[str, FaultInjectingAlpacaSim],
    quotes: _ScriptedQuotes,
    script: dict[int, Any],
    *,
    ticks: int = 5,
    movers: tuple[str, ...] = ("NVDA",),
) -> SimpleNamespace:
    """The paper supervisor in the regular session with ``movers`` as candidates, no timer pass."""
    for sim in sims.values():
        for symbol in movers:
            sim.set_price(symbol, "100.00")
    return tiers._run_p3_supervisor(
        root,
        sims,
        session="RTH",
        cadence=3600.0,
        ticks=ticks,
        scan_doc=tiers._scan_with_movers(*movers),
        script=script,
        data_client=quotes,
        constants={"_minute_of_day_et": lambda _now: 11 * 60},  # not the hour it is run at
    )


def test_an_entry_refused_on_its_quote_reads_no_account_and_takes_no_slot(tmp_path: Path) -> None:
    sims = tiers._paper_sims()
    quotes = _ScriptedQuotes()
    quotes.always["NVDA"] = _CROSSED
    marks: dict[str, dict[str, int]] = {}
    seen: dict[str, Any] = {}

    def refused(ctx: SimpleNamespace) -> None:
        _marker(sims, marks, "before")(ctx)
        seen["used"] = {acct: _used(lane) for acct, lane in ctx.farm.lanes.items()}
        for _ in range(3):
            ctx.sip.deliver("NVDA", "100.00")
        _marker(sims, marks, "after")(ctx)
        seen["used_after"] = {acct: _used(lane) for acct, lane in ctx.farm.lanes.items()}

    run = _admit(tmp_path, sims, quotes, {2: refused})
    # Three prints, three requests to the data service, and nothing else: no broker request on
    # any lane, no slot of any budget.
    assert [symbol for symbol, _ in quotes.requests] == ["NVDA"] * 3
    for acct, sim in sims.items():
        assert sim.call_log[marks["before"][acct] : marks["after"][acct]] == [], acct
    assert seen["used_after"] == seen["used"]
    assert tiers._entry_submits(sims, "NVDA") == []
    # Recorded under the early gate's own reason; the test after the read counted nothing.
    skips = run.status["tick_admission_skips"]
    assert skips["QUOTE_MICROSTRUCTURE_OR_STALE_BEFORE_READ"] == 3
    assert "QUOTE_MICROSTRUCTURE_OR_STALE" not in skips


def test_an_admitted_entry_reads_every_lane_once_and_is_priced_on_the_quote_after_the_read(
    tmp_path: Path,
) -> None:
    sims = tiers._paper_sims()
    marks: dict[str, dict[str, int]] = {}
    seen: dict[str, Any] = {}

    def reads_so_far() -> dict[str, list[str]]:
        return {acct: _read_names(sim, marks["before"][acct]) for acct, sim in sims.items()}

    quotes = _ScriptedQuotes(reads_so_far)
    quotes.script["NVDA"] = [(100.00, 100.01), (100.10, 100.11)]

    def admitted(ctx: SimpleNamespace) -> None:
        _marker(sims, marks, "before")(ctx)
        seen["used"] = {acct: _used(lane) for acct, lane in ctx.farm.lanes.items()}
        ctx.sip.deliver("NVDA", "100.00")
        _marker(sims, marks, "after")(ctx)
        seen["used_after"] = {acct: _used(lane) for acct, lane in ctx.farm.lanes.items()}

    run = _admit(tmp_path, sims, quotes, {2: admitted})
    # The quote was asked for twice: before any account read, and again after the refresh had
    # read the account, the positions and the open orders of every lane once.
    (first, before_read), (second, after_read) = quotes.requests
    assert first == second == "NVDA"
    assert all(names == [] for names in before_read.values()), before_read
    for acct in _LANES:
        assert after_read[acct][:3] == _REFRESH, (acct, after_read[acct])
        names = _read_names(sims[acct], marks["before"][acct], marks["after"][acct])
        for name in _REFRESH:
            assert names.count(name) == 1, (acct, names)
        assert seen["used_after"][acct] - seen["used"][acct] >= 3, acct
    # The order is priced on the second quote, the one taken after the read.
    (entry,) = [
        call
        for sim in sims.values()
        for call in sim.calls("submit_order")
        if call.payload["symbol"] == "NVDA" and call.payload["type"] == "limit"
    ]
    seen["limit"] = entry.payload["limit_price"]
    assert Decimal(str(entry.payload["limit_price"])) >= Decimal("100.10"), entry.payload
    assert "ORDER_ACKNOWLEDGED" in run.drive.statuses()
    assert "ADMISSION_REFRESH_DEFERRED" not in run.status["tick_admission_skips"]


def test_an_entry_without_read_room_on_one_lane_is_deferred_on_every_lane_and_counted(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    sims = tiers._paper_sims()
    quotes = _ScriptedQuotes()
    marks: dict[str, dict[str, int]] = {}
    short = _LANES[2]

    def deferred(ctx: SimpleNamespace) -> None:
        # Two slots above the floor on the third lane: one short of the refresh's three.
        _starve_to(ctx.farm.lanes[short], 2)
        execution._admission_deferral_logged.clear()
        _marker(sims, marks, "before")(ctx)
        ctx.sip.deliver("NVDA", "100.00")
        ctx.sip.deliver("NVDA", "100.00")
        _marker(sims, marks, "after")(ctx)

    def room_again(ctx: SimpleNamespace) -> None:
        _fresh_budget(ctx.farm.lanes[short])
        ctx.sip.deliver("NVDA", "100.00")

    with caplog.at_level("WARNING", logger="tier0_sota.live.execution"):
        run = _admit(tmp_path, sims, quotes, {2: deferred, 3: room_again})
    # The two prints passed the quote, found one lane short, and stopped there: no account was
    # read on any lane and nothing was sent.
    for acct, sim in sims.items():
        assert sim.call_log[marks["before"][acct] : marks["after"][acct]] == [], acct
    # Counted by lane and as a skip reason, and said once.
    assert run.status["tick_admission_skips"]["ADMISSION_REFRESH_DEFERRED"] == 2
    counters = {acct: lane.counters for acct, lane in run.farm.lanes.items()}
    assert counters[short]["admission_refresh_deferred_total"] == 2
    for acct in _LANES[:2]:
        assert "admission_refresh_deferred_total" not in counters[acct]
    lines = [
        r.getMessage()
        for r in caplog.records
        if "admission_refresh_deferred_total" in r.getMessage()
    ]
    assert len(lines) == 1 and short in lines[0] and "the entry into NVDA" in lines[0]
    # The candidate was not used up: with room on every lane the next print is admitted.
    assert tiers._entry_submits(sims, "NVDA") == ["ok"]
    assert [symbol for symbol, _ in quotes.requests] == ["NVDA"] * 4


def test_under_the_live_flag_a_print_makes_no_early_quote_request(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The early quote gate is the paper farm's. LIVE stays disabled: nothing is sent here.

    On the funded path the admission is as before this change: the account is refreshed first
    (there that read also refreshes risk state), then the quote is asked for, once, and a bad
    quote refuses the entry under the reason it always had. The refresh itself takes its read
    slots, as on the paper farm.
    """
    events: list[str] = []
    real_slots = execution.take_admission_refresh_slots

    def slots(*args: Any, **kwargs: Any) -> bool:
        events.append("account refresh")
        return real_slots(*args, **kwargs)

    monkeypatch.setattr(execution, "take_admission_refresh_slots", slots)

    def drive(case: str, script: list[tuple[float, float]]) -> SimpleNamespace:
        events.clear()
        quotes = _ScriptedQuotes(lambda: events.append("quote"))
        quotes.script["NVDA"] = list(script)
        run = tiers._drive_live_supervisor(
            tmp_path / case, opt_in=True, grant_at_candidate_build=True, data_client=quotes
        )
        assert run.sim.mutating_call_count == 0 and run.status["entry_fault"] is False
        assert run.lane.counters["orders_submitted"] == 0
        return run

    # A good quote: the account refresh, then the one quote request, then the tier's hold.
    run = drive("good", [(100.10, 100.11)])
    assert events == ["account refresh", "quote"]
    assert run.hold_site == "before submit" and run.status["tick_admission_skips"] == {}
    tiers._assert_live_supervisor_held_quietly(run)
    # A crossed quote: the account is read all the same, and the refusal has the old reason.
    run = drive("crossed", [_CROSSED])
    assert events == ["account refresh", "quote"]
    assert run.status["tick_admission_skips"] == {"QUOTE_MICROSTRUCTURE_OR_STALE": 1}


# --------------------------------------------------------------------------------------------
# What the last rank costs: measured, second by second, on budgets of 180 a minute
#
# The numbers below are what the code does, not targets. A coverage pass reads its pair on every
# lane every two seconds, a guard in exit is driven once a second, a candidate prints once a
# second. "Deferred" is what a print of another candidate would see at that second: on one lane
# at least, three read slots above the floor are not there, so the refresh is not made on any.
# --------------------------------------------------------------------------------------------


def _measure(
    root: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    seconds: int,
    guards_in_exit: int = 0,
    refused_behind_read: int = 0,
    share: int | None = None,
    late_trigger_at: int | None = None,
) -> SimpleNamespace:
    """One lane's minutes, second by second; ``share`` 0 is the build without the share.

    Call it inside ``monkeypatch.context()``: each run sets its own clock.
    """
    symbols = ("AAA", "BBB", "CCC", "DDD")
    farm, sim, guards = _adopted(root, symbols)
    for lane in farm.lanes.values():
        lane.rate_budget = risk.ProtectiveExitRateBudget(180)
    if share is not None:
        monkeypatch.setattr(execution, "EXIT_LADDER_LAST_RANK_SHARE_SLOTS", share)
    in_exit = [guards[symbol] for symbol in symbols[:guards_in_exit]]
    for guard in in_exit:
        _trigger(guard, sim)
        _run(guard)
        _run(guard)
        assert guard.exit_reads_rank(_SESSION) == 3
    clock = _Clock()
    monkeypatch.setattr(execution, "time", clock)
    for lane in farm.lanes.values():
        _fresh_budget(lane)
    floor = {
        acct: execution.effective_passive_entry_repeg_min_headroom_rpm(lane)
        for acct, lane in farm.lanes.items()
    }
    assert set(floor.values()) == {32}
    deferred: list[set[str]] = []
    repeg: list[dict[str, bool]] = []
    exit_slot: list[bool] = []
    rebuild_slot: list[bool] = []
    unread = dict.fromkeys(farm.lanes, 0)
    completed: dict[str, list[int]] = {guard.symbol: [] for guard in in_exit}
    refreshes = 0
    late_submit: int | None = None
    for second in range(seconds):
        clock.offset += 1.0
        now_s = clock.time()
        if second % 2 == 0:
            for acct, lane in farm.lanes.items():
                pair, _fault = execution._read_lane_broker_snapshot_pair(acct, lane, now_s)
                unread[acct] += int(pair is None)
            # What the rebuild the pass asks for would find at its turn: one read slot a lane.
            rebuild_slot.append(
                all(
                    execution.unused_entry_modify_rpm_headroom(lane, now_s) >= 1
                    for lane in farm.lanes.values()
                )
            )
        if second == late_trigger_at:
            late = guards[symbols[guards_in_exit]]
            _trigger(late, sim)
            in_exit.append(late)
            completed[late.symbol] = []
        now_mono = clock.monotonic()
        for guard in sorted(in_exit, key=lambda g: g.exit_reads_order(_SESSION, now_mono)):
            skips = guard.exit_skips
            if guard.last_exit_check and now_mono - guard.last_exit_check < 1.0:
                continue  # triggered within this second: its next run is a second away
            assert execution.advance_guard_exit(guard, _SESSION) is True
            if guard.exit_skips == skips:
                completed[guard.symbol].append(second)
            assert guard.protection_fault_code is None
        if (
            late_trigger_at is not None
            and late_submit is None
            and second >= late_trigger_at
            and _exit_orders(sim, symbols[guards_in_exit])
        ):
            late_submit = second - late_trigger_at
        for _ in range(refused_behind_read):
            refreshes += int(execution.take_admission_refresh_slots(farm, now_s, "an entry"))
        left = {
            acct: execution.unused_entry_modify_rpm_headroom(lane, now_s)
            for acct, lane in farm.lanes.items()
        }
        deferred.append({acct for acct in farm.lanes if left[acct] - 3 < floor[acct]})
        repeg.append({acct: left[acct] >= floor[acct] for acct in farm.lanes})
        exit_slot.append(
            all(_used(lane, now_s) < lane.rate_budget.max_rpm for lane in farm.lanes.values())
        )

    def share_of(marks: list[Any], start: int, end: int) -> int:
        chosen = marks[start:end]
        return round(100 * sum(1 for mark in chosen if mark) / len(chosen))

    def longest_gap(symbol: str) -> int:
        """The longest stretch, in seconds, between two completed runs of one guard."""
        seen = completed[symbol]
        return max(later - earlier for earlier, later in zip(seen, seen[1:], strict=False))

    return SimpleNamespace(
        deferred=deferred,
        repeg=repeg,
        exit_slot=exit_slot,
        rebuild_slot=rebuild_slot,
        unread=unread,
        refreshes=refreshes,
        in_exit=in_exit,
        completed=completed,
        longest_gap=longest_gap,
        late_submit=late_submit,
        share=share_of,
        first_deferred=next((i for i, lanes in enumerate(deferred) if lanes), None),
        last_deferred=max((i for i, lanes in enumerate(deferred) if lanes), default=None),
    )


def _shares(run: SimpleNamespace, *ends: int) -> list[int]:
    """Share of the first ``ends`` seconds in which an admission is deferred, in percent."""
    deferred = [bool(lanes) for lanes in run.deferred]
    return [run.share(deferred, 0, end) for end in ends]


def test_measured_one_guard_in_exit_defers_no_admission_with_the_share(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """One guard in exit on PA1, driven once a second, for 300 seconds, no refused candidate.

    With the share the ladder's repeat reads stop thirty slots above the floor, and the refresh
    before an admission always finds its three slots: no entry waits on any lane. The guard
    completes 113 runs; the longest stretch between two of them is 30 seconds, which is where
    a guard left unread joins the second class. Without the share (the build as it stood) the
    lane reached the floor after 42 seconds and no entry was admitted on any lane from then on.
    """
    with monkeypatch.context() as shipped:
        run = _measure(tmp_path / "share", shipped, seconds=300, guards_in_exit=1)
    assert run.first_deferred is None and _shares(run, 60, 120, 260) == [0, 0, 0]
    (guard,) = run.in_exit
    assert len(run.completed["AAA"]) == 113 and guard.exit_skips == 187
    assert run.longest_gap("AAA") == 30
    assert run.unread == dict.fromkeys(_LANES, 0) and all(run.exit_slot)
    assert all(run.rebuild_slot)
    with monkeypatch.context() as without:
        before = _measure(tmp_path / "none", without, seconds=300, guards_in_exit=1, share=0)
    assert before.first_deferred == 42 and _shares(before, 60, 120, 260) == [30, 65, 84]
    assert all(lanes <= {_ACCOUNT} for lanes in before.deferred)
    assert len(before.completed["AAA"]) == 183 and before.longest_gap("AAA") == 26


def test_measured_three_guards_in_exit_with_the_share_and_the_pass_together(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Three guards in exit on PA1 (the most the paper record shows on one lane), 300 seconds.

    Terms a, c and f of the ruling on the share. With the share the coverage pass reads its
    pair on every pass and the rebuild it asks for finds its slot on every pass. Admissions
    are deferred in part of the first minute only (the cold start, where the three guards go
    unread for thirty seconds and then read below the share). Each guard completes 41 or 42
    runs, and the longest stretch between two completed runs of one guard is 30 seconds, inside
    the 60 seconds after which a position is classed unprotected. Without the share the
    stretch was 42 seconds, the pass went unread on six passes, and no entry was admitted on
    any lane after the first minute.
    """
    with monkeypatch.context() as shipped:
        run = _measure(tmp_path / "share", shipped, seconds=300, guards_in_exit=3)
    assert run.unread == dict.fromkeys(_LANES, 0) and all(run.rebuild_slot)
    assert run.first_deferred == 42 and _shares(run, 60, 120, 260) == [30, 18, 8]
    # Seconds 42 to 62 and never again: a long exit does not stop the entries on other lanes.
    assert run.last_deferred == 62
    assert all(lanes <= {_ACCOUNT} for lanes in run.deferred)
    assert [len(run.completed[symbol]) for symbol in ("AAA", "BBB", "CCC")] == [42, 42, 41]
    assert [run.longest_gap(symbol) for symbol in ("AAA", "BBB", "CCC")] == [30, 30, 30]
    assert all(run.exit_slot)
    with monkeypatch.context() as without:
        before = _measure(tmp_path / "none", without, seconds=300, guards_in_exit=3, share=0)
    assert before.first_deferred == 18 and _shares(before, 60, 120, 260) == [70, 85, 93]
    assert all(before.deferred[60:]) and before.last_deferred == 299
    assert [len(before.completed[symbol]) for symbol in ("AAA", "BBB", "CCC")] == [68, 68, 68]
    assert [before.longest_gap(symbol) for symbol in ("AAA", "BBB", "CCC")] == [42, 30, 30]
    assert before.unread == {_LANES[0]: 6, _LANES[1]: 0, _LANES[2]: 0}
    assert before.share(before.rebuild_slot, 0, 150) == 96


def test_measured_two_guards_in_exit_with_the_share(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with monkeypatch.context() as shipped:
        run = _measure(tmp_path, shipped, seconds=300, guards_in_exit=2)
    assert run.first_deferred == 46 and _shares(run, 60, 120, 260) == [23, 15, 7]
    assert run.last_deferred == 63
    assert [len(run.completed[symbol]) for symbol in ("AAA", "BBB")] == [61, 61]
    assert [run.longest_gap(symbol) for symbol in ("AAA", "BBB")] == [30, 30]
    assert run.unread == dict.fromkeys(_LANES, 0) and all(run.rebuild_slot)


def test_measured_a_guard_that_triggers_while_three_are_in_exit_is_not_held_by_the_share(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Term b of the ruling on the share.

    Ninety seconds into three exits on the lane a fourth guard is breached. Its first run, at
    the trigger, cancels its stop; its next run, a second later, reads the stop as ended and
    submits the first exit order. Neither waits for the share: the guard has no exit order
    known to work, so it reads on any read slot or on the reserve. From the trigger to the
    submit it is one second, with the share and without it.
    """
    with monkeypatch.context() as shipped:
        run = _measure(
            tmp_path / "share", shipped, seconds=150, guards_in_exit=3, late_trigger_at=90
        )
    assert run.late_submit == 1
    late = run.in_exit[-1]
    # Its two first runs complete at once; from the third on its exit order is known to work
    # and it takes its turn with the others.
    assert late.symbol == "DDD" and run.completed["DDD"][:3] == [91, 92, 122]
    assert run.longest_gap("DDD") == 30
    with monkeypatch.context() as without:
        before = _measure(
            tmp_path / "none", without, seconds=150, guards_in_exit=3, late_trigger_at=90, share=0
        )
    assert before.late_submit == 1


def test_measured_a_candidate_refused_behind_the_read_starves_the_other_candidates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A candidate refused after its account read, one print a second, and no guard in exit.

    (A candidate refused on its quote takes no slot at all since the early gate; this is the
    refusal that does need the read.) It takes three slots a lane on every lane until every
    lane stands at the floor, 31 seconds in; from then on it takes each slot as it frees, and a
    print of any other candidate is deferred, on its own lane and on every other alike. The
    share does not change this: it is held back from the ladder, not from another candidate.
    """
    with monkeypatch.context() as alone:
        run = _measure(tmp_path / "alone", alone, seconds=300, refused_behind_read=1)
    assert run.first_deferred == 31 and _shares(run, 60, 120, 260) == [48, 74, 88]
    assert all(run.deferred[60:])
    # Every lane alike: the refresh takes from all of them.
    assert all(lanes in (set(), set(_LANES)) for lanes in run.deferred)
    # The refused candidate itself is read about 25 times a minute.
    assert run.refreshes == 124
    # The coverage pass reads its pair on every pass, a stop attach always has its exit slot,
    # and the entry re-peg, which stands at the same floor line, is allowed 57% of the first
    # minute and all of a later one.
    assert run.unread == dict.fromkeys(_LANES, 0)
    assert all(run.exit_slot)
    repeg = [marks[_ACCOUNT] for marks in run.repeg]
    assert run.share(repeg, 0, 60) == 57 and run.share(repeg, 240, 300) == 100
    # With a guard in exit on the same lane, that candidate also takes the room the ladder's
    # repeat reads would use: the guard completes 26 runs in 300 seconds, one every thirty
    # seconds, each as a guard left unread (second class). It is never left longer than that.
    with monkeypatch.context() as both:
        beside = _measure(
            tmp_path / "beside", both, seconds=300, guards_in_exit=1, refused_behind_read=1
        )
    assert len(beside.completed["AAA"]) == 26 and beside.longest_gap("AAA") == 30
    assert _shares(beside, 60, 120, 260) == [62, 64, 83]
    assert beside.unread == {_LANES[0]: 3, _LANES[1]: 0, _LANES[2]: 0}


def test_measured_an_idle_farm_defers_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with monkeypatch.context() as idle:
        run = _measure(tmp_path, idle, seconds=120)
    assert run.first_deferred is None and run.unread == dict.fromkeys(_LANES, 0)
    assert all(all(marks.values()) for marks in run.repeg) and all(run.exit_slot)


def test_an_account_refresh_with_nothing_new_leaves_the_ledger_signature_as_it_was(
    tmp_path: Path,
) -> None:
    """The refresh before an admission writes the day's fuse row into every lane's ledger.

    A rebuild follows a change of the ledgers' signature (the stat of each ledger and its WAL),
    and that rebuild is never held back. The fuse row does not change from one refresh to the
    next within a day, and writing it again leaves the stat as it was, also after the
    account's equity has moved: an admission refresh is not followed by a rebuild.
    """
    farm, sim, _guards = _adopted(tmp_path)

    def signature() -> list[tuple[int, int, int] | None]:
        stats: list[tuple[int, int, int] | None] = []
        for lane in farm.lanes.values():
            for path in (Path(lane.duckdb_path), Path(f"{lane.duckdb_path}.wal")):
                try:
                    stat = path.stat()
                except FileNotFoundError:
                    stats.append(None)
                else:
                    stats.append((stat.st_mtime_ns, stat.st_size, stat.st_ino))
        return stats

    execution.refresh_accounts(farm, datetime.now(UTC), _SESSION, publish=False)
    first = signature()
    assert any(stat is not None for stat in first)
    for price in ("100.00", "90.00"):
        sim.set_price("NVDA", price)
        time.sleep(0.02)
        execution.refresh_accounts(farm, datetime.now(UTC), _SESSION, publish=False)
        assert signature() == first, price


# --------------------------------------------------------------------------------------------
# No order for shares the broker no longer shows
#
# Three outcomes hold whatever lands between two reads of one run: no order is sent for a
# position the broker no longer shows, no exit order is sent for more shares than it shows, and
# the working exit orders together never exceed that. The four cases below run with the
# broker's free-quantity field taken off the position, so that the field does not do the work.
# --------------------------------------------------------------------------------------------


def _land_between_the_reads(
    monkeypatch: pytest.MonkeyPatch,
    sim: FaultInjectingAlpacaSim,
    guard: execution.Guard,
    event: Any,
) -> dict[str, int]:
    """Run ``event`` right after a ladder run's first position read; show no free quantity."""
    real = sim.get_open_position
    state = {"landed": 0, "position_reads": 0}

    def read(symbol: Any) -> Any:
        state["position_reads"] += 1  # also one the broker answers with "no position"
        position = real(symbol)
        shown = SimpleNamespace(
            symbol=position.symbol,
            qty=position.qty,
            side=position.side,
            avg_entry_price=position.avg_entry_price,
            current_price=position.current_price,
        )
        if guard._in_ladder_fetch and not state["landed"]:
            state["landed"] = 1
            event()
        return shown

    monkeypatch.setattr(sim, "get_open_position", read)
    return state


def _working_exit_qty(sim: FaultInjectingAlpacaSim, symbol: str = "NVDA") -> Decimal:
    """Shares the exit orders still working at the broker ask to sell, together."""
    return sum(
        (
            Decimal(str(order.qty)) - Decimal(str(order.filled_qty or "0"))
            for order in _exit_orders(sim, symbol)
            if str(order.status.value) in execution._EXIT_ORDER_WORKING_STATUSES
        ),
        Decimal("0"),
    )


def test_a_stop_that_fills_between_the_two_reads_of_a_run_sends_no_exit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _farm, sim, guards = _adopted(tmp_path)
    guard = guards["NVDA"]
    (stop,) = tiers._resting_stops(sim, "NVDA")
    # The breach: the run reads ten shares, and before it reads its stop the stop has filled.
    state = _land_between_the_reads(monkeypatch, sim, guard, lambda: sim.fill(stop.id))
    _trigger(guard, sim)
    assert state["landed"] == 1 and tiers._position_qty(sim, "NVDA") == 0
    # The stop was read as filled, so the position was read again and showed nothing held.
    assert state["position_reads"] >= 2
    assert _exit_orders(sim) == [] and guard.lifecycle_closed is True
    # The lifecycle is closed: nothing drives this guard any more.
    assert execution.advance_guard_exit(guard, _SESSION) is False and _exit_orders(sim) == []
    assert guard.protection_fault_code is None


def test_an_exit_that_fills_between_the_two_reads_of_a_run_sends_no_second_exit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _farm, sim, guard, rung = _in_exit(tmp_path)
    state = _land_between_the_reads(monkeypatch, sim, guard, lambda: sim.fill(rung.id))
    _run(guard)
    assert state["landed"] == 1 and tiers._position_qty(sim, "NVDA") == 0
    # The rung was read as filled; the position read before it showed ten shares and is not
    # used: it is read again, shows nothing, and no order goes out for shares no longer held.
    assert state["position_reads"] == 2
    assert len(_exit_orders(sim)) == 1 and _working_exit_qty(sim) == 0
    assert guard.lifecycle_closed is True
    assert execution.advance_guard_exit(guard, _SESSION) is False and len(_exit_orders(sim)) == 1


def test_an_exit_filled_in_part_between_the_two_reads_keeps_the_exits_within_the_position(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _farm, sim, guard, rung = _in_exit(tmp_path)
    _land_between_the_reads(monkeypatch, sim, guard, lambda: sim.fill_partial(rung.id, 4))
    _run(guard)
    # Six shares are left and the one rung still asks for six: nothing more is sent.
    assert tiers._position_qty(sim, "NVDA") == 6
    assert len(_exit_orders(sim)) == 1 and _working_exit_qty(sim) == 6
    for _ in range(3):
        _run(guard)
        assert _working_exit_qty(sim) <= tiers._position_qty(sim, "NVDA")
    assert len(_exit_orders(sim)) == 1 and guard.protection_fault_code is None


def test_an_exit_cancelled_between_the_two_reads_is_replaced_for_what_is_held_and_no_more(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _farm, sim, guard, rung = _in_exit(tmp_path)
    state = _land_between_the_reads(monkeypatch, sim, guard, lambda: sim.external_cancel(rung.id))
    _run(guard)
    # The rung was read as cancelled, the position was read again, and the next rung asks for
    # the ten shares the broker shows: in this run, and for no more than that.
    assert state["position_reads"] == 2
    assert len(_exit_orders(sim)) == 2 and _working_exit_qty(sim) == 10
    assert tiers._position_qty(sim, "NVDA") == 10
    for _ in range(3):
        _run(guard)
        assert _working_exit_qty(sim) <= tiers._position_qty(sim, "NVDA")
    assert len(_exit_orders(sim)) == 2


def test_a_run_refused_a_slot_for_the_order_list_sends_no_order_and_is_a_counted_skip(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _farm, sim, guards = _adopted(tmp_path)
    guard = guards["NVDA"]
    lane = guard.lane
    _trigger(guard, sim)  # the stop is cancelled; no exit order yet
    # Another resting sell order holds the shares, so the run has to list the open orders
    # before it can free them: the read this test refuses.
    holder = sim.submit_order(
        LimitOrderRequest(
            symbol="NVDA",
            qty=10,
            side=OrderSide.SELL,
            time_in_force=TimeInForce.DAY,
            limit_price=150,
            extended_hours=True,
        )
    )
    refused: list[str] = []

    def slots(what: str) -> None:
        if what == "get_orders":
            refused.append(what)
            raise execution._ExitLadderDeferred(what)

    monkeypatch.setattr(guard, "_take_ladder_read_slot", slots)
    mutating = sim.mutating_call_count
    _run(guard)
    # The run ended at that read: nothing was cancelled or submitted, it is a skip and not a
    # fault, and the ladder did not take it for a refusal by the broker.
    assert refused == ["get_orders"] and sim.mutating_call_count == mutating
    assert _exit_orders(sim) == [] and sim.inspect_order(holder.id).status is OrderStatus.NEW
    assert guard.exit_skips == 1 and lane.counters["exit_ladder_skips_total"] == 1
    assert guard.protection_fault_code is None and guard.exit_refusal_count == 0
    assert guard.exit_last_complete_mono == 0.0 or guard.exit_skip_streak == 1


def test_reads_without_a_slot_are_capped_for_a_lane_and_a_minute(tmp_path: Path) -> None:
    # Twenty, by the trading lead's ruling: with the budget of 180 the two together reach the
    # broker's 200 and do not pass it.
    assert execution.EXIT_UNSLOTTED_READS_MAX_PER_MINUTE == 20
    _farm, sim, guards = _adopted(tmp_path)
    guard = guards["NVDA"]
    lane = guard.lane
    _trigger(guard, sim)
    assert guard.exit_act_due is True
    _spend_to(lane, 4)
    # Twenty reads of acting runs have gone out without a slot in the last minute.
    for _ in range(20):
        assert execution._unslotted_exit_read_allowed(lane, time.time()) is True
    assert execution._unslotted_exit_read_allowed(lane, time.time()) is False
    before = len(sim.call_log)
    _run(guard)
    # The twenty-first is not sent: the acting run ends as a skip, counted under a reason of
    # its own, and stays owed. "Never refused" is "never refused up to the cap".
    assert len(sim.call_log) == before and guard.exit_skips == 1 and guard.exit_act_due is True
    assert "exit_read_unslotted_total" not in lane.counters
    assert lane.counters["exit_read_unslotted_cap_refused_total"] == 1
    # The skip counts like any other skip, and the guard's next run is an acting run still.
    assert lane.counters["exit_ladder_skips_total"] == 1
    assert guard._ladder_read_class(_SESSION) == (1, True)
    # (A hop along a replacement chain is under the same cap: the test of the chain above.)
    # A minute later the cap has room again and the run acts, the submit on a kept slot.
    lane.__dict__["_exit_unslotted_stamps"].clear()
    _run(guard)
    assert len(_exit_orders(sim)) == 1 and lane.counters["exit_read_unslotted_total"] >= 1


@pytest.mark.parametrize(
    ("failing", "status", "rate"),
    [
        ("get_open_position", 429, 1),  # raised to the tick drive
        ("get_orders", 429, 1),  # the order list: its helper swallows the error
        ("get_orders", 500, 0),
        ("get_orders", "timeout", 0),
        ("get_order_by_id", 500, 0),
    ],
)
def test_a_read_without_a_slot_that_fails_is_followed_by_no_order_call(
    tmp_path: Path, failing: str, status: Any, rate: int
) -> None:
    """Term b of the ruling on the acting runs, and the read side of term e.

    An acting run with the budget at the four slots kept for order calls sends its reads
    without a slot. One of them fails. Where the error is raised the run ends with it; where a
    helper swallows it (the open-order list) the ladder would go on to its submit, and does
    not: no order call follows in that run. A refusal for rate is counted apart.
    """
    _farm, sim, guards = _adopted(tmp_path)
    guard = guards["NVDA"]
    lane = guard.lane
    _trigger(guard, sim)
    _spend_to(lane, 4)
    sim.fail_next(failing, status)
    mutating, used = sim.mutating_call_count, _used(lane)
    guard.last_exit_check = 0.0
    execution.advance_guard_exit(guard, _SESSION)
    assert sim.mutating_call_count == mutating and _exit_orders(sim) == []
    assert _used(lane) == used  # the slots kept for order calls are still there
    assert lane.counters["exit_read_unslotted_failed_total"] == 1
    assert lane.counters.get("exit_read_unslotted_rate_refused_total", 0) == rate
    assert guard.exit_act_due is True
    # The next run reads again and the exit order goes out on a kept slot.
    _run(guard)
    assert len(_exit_orders(sim)) == 1 and _used(lane) == used + 1


def test_a_read_inside_a_replacement_chain_that_fails_is_followed_by_no_order_call(
    tmp_path: Path,
) -> None:
    """Term b for the walk along a chain: the hop to the successor fails.

    The run ends with the error and makes no order call on a chain it did not read to its
    end. The next run starts the walk again and completes.
    """
    sim, guard, _rung, successor = _replaced_rung(tmp_path)
    sim.fail_next("get_order_by_id", 500)
    before, mutating = len(sim.call_log), sim.mutating_call_count
    guard.last_exit_check = 0.0
    execution.advance_guard_exit(guard, _SESSION)
    calls = sim.call_log[before:]
    assert [call.name for call in calls][-1] == "get_order_by_id"
    assert calls[-1].outcome == "fault:500" and str(successor.id) in calls[-1].path
    assert sim.mutating_call_count == mutating
    assert guard.protection_fault_code == "EXIT_BROKER_ERROR_500"
    # The next run starts the walk again and is free to act.
    skips = guard.exit_skips
    _run(guard)
    assert guard.exit_skips == skips and guard.exit_reads_rank(_SESSION) == 3
    assert sim.mutating_call_count == mutating  # the successor works: nothing to send


def _age_by_the_patched_clock(monkeypatch: pytest.MonkeyPatch) -> None:
    """Let an order's age follow the patched clock (the fake broker stamps its own time)."""
    monkeypatch.setattr(
        execution,
        "_order_age_secs",
        lambda _order, _now_utc, last_submit: max(0.0, execution.time.monotonic() - last_submit),
    )


@pytest.mark.parametrize(("own_time_rule", "cancelled_at"), [(True, 15), (False, 31)])
def test_the_run_at_which_an_unaccepted_exit_order_is_due_for_its_cancel_is_an_acting_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, own_time_rule: bool, cancelled_at: int
) -> None:
    """The third thing that makes a run an acting run: the ladder's own time has come.

    An exit order is submitted and the broker does not accept it (pending_new). The lane has
    no read room for the last class. The guard's runs after the first are waiting runs and
    are not served; the run fifteen seconds after the submit, in which the ladder cancels the
    stuck order, is an acting run and reads on the reserve. Without the rule (the second
    case) that cancel waits until the guard has gone unread for thirty seconds.
    """
    assert execution.EXIT_REPEG_MIN_AGE_SECS == 15.0
    _farm, sim, guards = _adopted(tmp_path)
    guard = guards["NVDA"]
    lane = guard.lane
    _trigger(guard, sim)
    clock = _Clock()
    monkeypatch.setattr(execution, "time", clock)
    _age_by_the_patched_clock(monkeypatch)
    if not own_time_rule:
        # Neither the time the ladder arms nor the re-peg rule on what the guard holds.
        monkeypatch.setattr(execution.Guard, "_arm_exit_act_at", lambda _self, _at: None)
        monkeypatch.setattr(
            execution.Guard, "_exit_repeg_due_locally", lambda *_args, **_kwargs: False
        )
    _run(guard)  # the submit
    (rung,) = _exit_orders(sim)
    sim._orders[rung.id].status = "pending_new"  # submitted, not accepted
    _starve_above_share(lane, 0)
    cancels = len(sim.calls("cancel_order_by_id"))
    served: dict[int, tuple[int, bool]] = {}
    cancelled: int | None = None
    for second in range(1, 40):
        clock.offset += 1.0
        before = len(sim.call_log)
        served_as = guard._ladder_read_class(_SESSION)
        guard.last_exit_check = 0.0
        execution.advance_guard_exit(guard, _SESSION)
        if len(sim.call_log) > before:
            served[second] = served_as
        if len(sim.calls("cancel_order_by_id")) > cancels:
            cancelled = second
            break
    # (The fake broker answers the cancel of an order it has not accepted with 422, so the
    # ladder sends it again on its next runs; what is shown here is when it is first sent.)
    assert cancelled == cancelled_at
    if own_time_rule:
        # Second 1 is the acting run after the submit; it finds the order not accepted and
        # the guard waits. Nothing is read until the acting run of second 15.
        assert served == {1: (1, True), 15: (1, True)}
    else:
        assert served == {1: (1, True), 31: (2, False)}


def test_the_run_at_the_end_of_a_back_off_is_an_acting_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A refused close-position order backs off; the run that ends the back-off acts.

    The guard has neither a stop nor an exit order. With no read room for the last class its
    waiting runs are not served, and the run at the end of the back-off reads on the reserve
    and submits.
    """
    _farm, sim, guards = _adopted(tmp_path)
    guard = guards["NVDA"]
    lane = guard.lane
    _trigger(guard, sim)
    clock = _Clock()
    monkeypatch.setattr(execution, "time", clock)
    guard.next_exit_attempt_mono = clock.monotonic() + 8.0  # as a refused close order leaves it
    _starve_above_share(lane, 0)
    submitted: int | None = None
    read_at: list[int] = []
    for second in range(1, 20):
        clock.offset += 1.0
        before = len(sim.call_log)
        guard.last_exit_check = 0.0
        execution.advance_guard_exit(guard, _SESSION)
        if len(sim.call_log) > before:
            read_at.append(second)
        if _exit_orders(sim):
            submitted = second
            break
    # Seconds 1 and 2: the acting runs after the stop's cancel and after the stop is read as
    # ended find the back-off, and the guard waits. Second 8: the back-off ends, and that run
    # is an acting run.
    assert read_at == [1, 2, 8] and submitted == 8
    assert guard.exit_act_at_mono == 0.0


def test_a_not_found_answer_to_a_read_without_a_slot_is_an_answer(tmp_path: Path) -> None:
    """The first rung does not exist yet: the broker says 404 and the submit follows."""
    _farm, sim, guards = _adopted(tmp_path)
    guard = guards["NVDA"]
    lane = guard.lane
    _trigger(guard, sim)
    _spend_to(lane, 4)
    before = len(sim.call_log)
    used = _used(lane)
    unslotted = len(lane.__dict__.get("_exit_unslotted_stamps", ()))
    _run(guard)
    assert "get_order_by_client_id" in _reads(sim, before)  # answered with 404
    assert len(_exit_orders(sim)) == 1
    assert "exit_read_unslotted_failed_total" not in lane.counters
    # The reads went out without a slot, under the cap (main has no such reads), and the one
    # slot taken is the submit's: the four kept for order calls paid for the exit alone.
    assert len(lane.__dict__.get("_exit_unslotted_stamps", ())) > unslotted
    assert _used(lane) - used == 1


def test_an_order_call_refused_for_rate_is_counted_apart_from_other_refusals(
    tmp_path: Path,
) -> None:
    """Term e: a submit, a cancel and a replace the broker refuses with HTTP 429."""
    _farm, sim, guards = _adopted(tmp_path)
    guard = guards["NVDA"]
    lane = guard.lane
    (stop,) = tiers._resting_stops(sim, "NVDA")
    sim.fail_next("cancel_order_by_id", 429)
    with pytest.raises(APIError):
        lane.broker_cancel(stop.id)
    sim.fail_next("replace_order_by_id", 429)
    with pytest.raises(APIError):
        lane.broker_replace(stop.id, ReplaceOrderRequest(stop_price=90.0))
    # Another refusal is not a refusal for rate.
    sim.fail_next("cancel_order_by_id", 422)
    with pytest.raises(APIError):
        lane.broker_cancel(stop.id)
    assert lane.counters["order_call_rate_refused_cancel"] == 1
    assert lane.counters["order_call_rate_refused_replace"] == 1
    assert lane.counters["order_call_rate_refused_total"] == 2
    # The submit of an exit order, through the ladder.
    _trigger(guard, sim)
    sim.fail_next("submit_order", 429)
    _run(guard)
    assert _exit_orders(sim) == [] and guard.protection_fault_code == "EXIT_REFUSED_HTTP_429"
    assert lane.counters["order_call_rate_refused_submit"] == 1
    assert lane.counters["order_call_rate_refused_total"] == 3


# --------------------------------------------------------------------------------------------
# The rebuild the coverage pass asks for does not wait on another lane's room
# --------------------------------------------------------------------------------------------


def test_a_position_without_a_guard_is_adopted_while_another_lane_has_no_read_slot(
    tmp_path: Path,
) -> None:
    """One lane has used up its read room; a position appears without a guard on another.

    The pass cannot read the busy lane, but it reads the lane with the new position and asks
    for the rebuild. The rebuild's one read on the busy lane is taken from that lane's exit
    reserve in its floored form, and so is the pair of the stop check that ends the rebuild:
    the position is adopted and has its stop within the pass.
    """
    sims = _resting_sims()
    sim = sims[_ACCOUNT]
    busy = _LANES[2]
    seen: dict[str, Any] = {}

    def appears(ctx: SimpleNamespace) -> None:
        _spend_read_room(ctx.farm.lanes[busy])
        sim.open_position("NVDA", 5, "100.00")

    def next_tick(ctx: SimpleNamespace) -> None:
        counters = ctx.farm.lanes[busy].counters
        seen["adopted"] = "NVDA" in ctx.guards
        seen["stop"] = tiers._stop_cover_qty(sim, "NVDA")
        seen["deferred"] = counters.get("rebuild_deferred_total", 0)
        # One read for the rebuild and two for the stop check after it, on the reserve.
        seen["reserve_reads"] = counters.get("rebuild_reserve_reads_total", 0)
        seen["reserve_kept"] = (
            _used(ctx.farm.lanes[busy]) <= ctx.farm.lanes[busy].rate_budget.max_rpm - 4
        )

    _supervise(tmp_path, sims, {3: appears, 4: next_tick}, ticks=5, scan=False)
    assert seen == {
        "adopted": True,
        "stop": 5,
        "deferred": 0,
        "reserve_reads": 3,
        "reserve_kept": True,
    }


def test_an_adoption_deferred_at_the_order_call_slots_follows_on_the_first_pass_with_slots(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """One lane has no read slot and its reserve is down to the four slots kept for order calls.

    A position appears without a guard on another lane. The rebuild the pass asks for is
    deferred whole: the position is not adopted, and the deferral is counted on the lane short
    of room and on the lane that holds the position, in the status document, with a line that
    names the position. On the first pass after the busy lane has slots again the position is
    adopted and has its stop.
    """
    sims = _resting_sims()
    sim = sims[_ACCOUNT]
    busy, other = _LANES[2], _LANES[1]
    seen: dict[str, Any] = {}

    def appears(ctx: SimpleNamespace) -> None:
        _spend_to(ctx.farm.lanes[busy], 4)
        sim.open_position("NVDA", 5, "100.00")

    def still_waiting(ctx: SimpleNamespace) -> None:
        seen["adopted while short"] = "NVDA" in ctx.guards
        seen["deferred on the busy lane"] = ctx.farm.lanes[busy].counters.get(
            "rebuild_deferred_total", 0
        )
        seen["slots kept"] = ctx.farm.lanes[busy].rate_budget.max_rpm - _used(ctx.farm.lanes[busy])
        _fresh_budget(ctx.farm.lanes[busy])  # the room comes back

    def first_pass_with_slots(ctx: SimpleNamespace) -> None:
        seen["adopted"] = "NVDA" in ctx.guards
        seen["stop"] = tiers._stop_cover_qty(sim, "NVDA")
        seen["deferrals after the room came back"] = (
            ctx.farm.lanes[busy].counters.get("rebuild_deferred_total", 0)
            - seen["deferred on the busy lane"]
        )

    with caplog.at_level("WARNING", logger="tier0_sota.live.execution"):
        run = _supervise(
            tmp_path,
            sims,
            {3: appears, 5: still_waiting, 6: first_pass_with_slots},
            ticks=7,
            scan=False,
        )
    assert seen == {
        "adopted while short": False,
        "deferred on the busy lane": 2,  # the passes of ticks 3 and 4
        "slots kept": 4,
        "adopted": True,
        "stop": 5,
        "deferrals after the room came back": 0,
    }
    assert _published_counters(run.status, busy)["rebuild_deferred_total"] == 2
    assert _published_counters(run.status, _ACCOUNT)["rebuild_deferred_total"] == 2
    assert "rebuild_deferred_total" not in _published_counters(run.status, other)
    lines = [r.getMessage() for r in caplog.records if "rebuild_deferred_total" in r.getMessage()]
    assert lines and all(
        "coverage pass" in line and f"{_ACCOUNT}:NVDA" in line and busy in line for line in lines
    )


def test_a_deferred_scan_arms_nothing_and_its_length_is_recorded(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """A new scan arrives while a lane has no room for its account refresh.

    The candidates of the scan before it are cleared, as for a stale scan: the scanner has
    replaced that plan. A print of the old candidate sends nothing. When the room is back the
    new scan is applied, a line says how long it waited, and the candidate is entered.
    """
    sims = tiers._paper_sims()
    quotes = _ScriptedQuotes()
    short = _LANES[2]
    seen: dict[str, Any] = {}
    scan_path = tmp_path / "manifests" / tiers._SCAN_MANIFEST

    def new_scan(ctx: SimpleNamespace) -> None:
        _starve_to(ctx.farm.lanes[short], execution.REBUILD_READS_ACCOUNT_REFRESH - 1)
        scan_path.write_text(json.dumps(tiers._scan_with_movers("NVDA")), encoding="utf-8")

    def old_candidate_prints(ctx: SimpleNamespace) -> None:
        seen["deferred"] = ctx.farm.lanes[short].counters.get("rebuild_deferred_total", 0)
        ctx.sip.deliver("NVDA", "100.00")
        seen["entries_while_deferred"] = tiers._entry_submits(sims, "NVDA")
        seen["quotes_while_deferred"] = len(quotes.requests)

    def room_again(ctx: SimpleNamespace) -> None:
        _fresh_budget(ctx.farm.lanes[short])

    def new_candidate_prints(ctx: SimpleNamespace) -> None:
        ctx.sip.deliver("NVDA", "100.00")

    with caplog.at_level("WARNING", logger="tier0_sota.live.execution"):
        _admit(
            tmp_path,
            sims,
            quotes,
            {2: new_scan, 4: old_candidate_prints, 5: room_again, 7: new_candidate_prints},
            ticks=9,
        )
    assert seen["deferred"] >= 1
    # Nothing armed: the print reached no admission, so not even its quote was asked for.
    assert seen["entries_while_deferred"] == [] and seen["quotes_while_deferred"] == 0
    assert tiers._entry_submits(sims, "NVDA") == ["ok"]
    lines = [r.getMessage() for r in caplog.records if "scan_generation_deferred" in r.getMessage()]
    assert len(lines) == 1 and "waited" in lines[0] and "no candidate was armed" in lines[0]


@pytest.mark.parametrize(("above_floor", "rebuilt"), [(4, False), (5, True)])
def test_a_last_class_rebuild_needs_room_above_the_floor_for_its_stop_check_too(
    tmp_path: Path, above_floor: int, rebuilt: bool
) -> None:
    """Three reads for the refresh and two for the pair of the stop check, all above the floor.

    With four slots above the floor on one lane nothing is read on any lane, and it is
    counted. With five the rebuild runs and ends exactly at the floor: the pair is not read
    below it and not on the reserve.
    """
    sims = _resting_sims()
    marks: dict[str, dict[str, int]] = {}
    short = _LANES[2]
    seen: dict[str, int] = {}

    def fill_recorded(ctx: SimpleNamespace) -> None:
        _starve_to(ctx.farm.lanes[short], above_floor)
        _record_a_fill(ctx)
        _marker(sims, marks, "changed")(ctx)

    def after(ctx: SimpleNamespace) -> None:
        lane = ctx.farm.lanes[short]
        _marker(sims, marks, "after")(ctx)
        seen["above_floor"] = execution.unused_entry_modify_rpm_headroom(
            lane
        ) - execution.effective_passive_entry_repeg_min_headroom_rpm(lane)

    run = _supervise(tmp_path, sims, {3: fill_recorded, 4: after}, ticks=5, cadence=3600.0)
    for acct, sim in sims.items():
        names = _read_names(sim, marks["changed"][acct], marks["after"][acct])
        assert names == ([*_ACCOUNT_REFRESH, *_STOP_CHECK_PAIR] if rebuilt else []), acct
    counters = run.farm.lanes[short].counters
    assert seen["above_floor"] == (0 if rebuilt else above_floor)
    assert (counters.get("rebuild_deferred_total", 0) >= 1) is not rebuilt
    assert "rebuild_reserve_reads_total" not in counters
    assert "coverage_pass_unread_total" not in counters


def test_a_deferred_scan_clears_the_candidates_of_every_venue() -> None:
    """The scan before a deferred one is a replaced plan on every venue, IBKR included.

    The loop test above shows it for an Alpaca candidate, whose print then reaches no
    admission. No loop test here arms an IBKR candidate, so this pins the code itself: the
    branch that defers a new scan clears the Alpaca, the IBKR and the paper candidates before
    it returns.
    """
    source = Path(execution.__file__).read_text(encoding="utf-8")
    start = source.index('if not rebuild_read_room("new scanner generation"):')
    branch = source[start : source.index("            return\n", start)]
    for cleared in ("candidates.clear()", "ibkr_candidates.clear()", "paper_candidates.clear()"):
        assert f"            {cleared}\n" in branch, cleared


def test_a_ledger_change_does_not_lift_a_new_scan_over_the_floor(
    tmp_path: Path,
) -> None:
    sims = _resting_sims()
    marks: dict[str, dict[str, int]] = {}
    short = _LANES[2]
    scan_path = tmp_path / "manifests" / tiers._SCAN_MANIFEST

    def fill_recorded_and_new_scan(ctx: SimpleNamespace) -> None:
        _starve_to(ctx.farm.lanes[short], execution.REBUILD_READS_ACCOUNT_REFRESH - 1)
        _record_a_fill(ctx)
        doc = tiers._scan_with_one_mover("PRE_MARKET", "LONG")[0]
        scan_path.write_text(json.dumps(doc), encoding="utf-8")
        _marker(sims, marks, "changed")(ctx)

    run = _supervise(
        tmp_path,
        sims,
        {3: fill_recorded_and_new_scan, 4: _marker(sims, marks, "after")},
        ticks=5,
        cadence=3600.0,
    )
    # One lane has no room above the floor. Both rebuilds are of the last class, so a ledger
    # change in the same tick changes nothing: no lane is read, and it is counted.
    for acct, sim in sims.items():
        assert _read_names(sim, marks["changed"][acct], marks["after"][acct]) == [], acct
    counters = run.farm.lanes[short].counters
    assert counters["rebuild_deferred_total"] >= 1
    assert "rebuild_reserve_reads_total" not in counters


def test_a_failed_rebuild_after_a_ledger_change_is_held_before_the_next_try(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    assert execution.LEDGER_REBUILD_FAILURE_HOLD_SECS == 5.0

    def account_reads_after_a_failure(root: Path, hold: float, interval: float = 0.0) -> int:
        sims = _resting_sims()
        marks: dict[str, dict[str, int]] = {}
        failing = {"on": False}
        real_adopt = execution.adopt_unmanaged_broker_positions

        def adopt(*args: Any, **kwargs: Any) -> Any:
            if failing["on"]:
                raise RuntimeError("scripted rebuild failure")
            return real_adopt(*args, **kwargs)

        def fill_recorded(ctx: SimpleNamespace) -> None:
            failing["on"] = True
            ledger = ctx.farm.lanes[_ACCOUNT].duckdb_path
            stat = ledger.stat()
            os.utime(ledger, ns=(stat.st_atime_ns, stat.st_mtime_ns + 5_000_000_000))
            _marker(sims, marks, "changed")(ctx)

        with monkeypatch.context() as patched:
            patched.setattr(execution, "adopt_unmanaged_broker_positions", adopt)
            patched.setattr(execution, "LEDGER_REBUILD_FAILURE_HOLD_SECS", hold)
            patched.setattr(execution, "LEDGER_REBUILD_MIN_INTERVAL_SECS", interval)
            _supervise(root, sims, {3: fill_recorded}, ticks=9, cadence=3600.0)
        return len(sims[_ACCOUNT].calls("get_account")) - sum(
            1
            for call in sims[_ACCOUNT].call_log[: marks["changed"][_ACCOUNT]]
            if call.name == "get_account"
        )

    with caplog.at_level("WARNING", logger="tier0_sota.live.execution"):
        held = account_reads_after_a_failure(tmp_path / "held", 3600.0)
    # The rebuild failed once and is held: the ledger still differs, and no later tick takes
    # the read slots of another try.
    assert held == 1
    assert any(
        "held for" in r.getMessage() and "ledger change" in r.getMessage() for r in caplog.records
    )
    # Without a hold it is tried again on every tick, each try with its account refresh.
    assert account_reads_after_a_failure(tmp_path / "unheld", 0.0) >= 4
    # As built the interval governs: the failed try started it, and a failure does not undo
    # that. With no hold at all and the interval of thirty seconds there is still one try.
    assert execution.LEDGER_REBUILD_MIN_INTERVAL_SECS == 30.0
    assert account_reads_after_a_failure(tmp_path / "interval", 0.0, 30.0) == 1


# --------------------------------------------------------------------------------------------
# The shape of a session open: 405 seconds of waiting guards
#
# Three guards on one lane (the most the paper record shows on one lane), each breached and
# waiting on the cancel of its stop, which the broker has accepted and not yet applied, for 405
# seconds (the longest time a guard stayed in exit in the record). During the wait a fourth
# guard on the lane closes, a fifth is breached, and a position appears without a guard on
# another lane. The run is second by second on budgets of 180 with the real ladder, the real
# coverage read and the real slot rule of the rebuild; what it cannot run is the adoption
# itself, which lives in the supervisor's loop, so for the rebuild the figure is the time until
# it gets its slots (the adoption in the loop is shown by the loop tests above).
# --------------------------------------------------------------------------------------------


def _unread_runs(unread_at: list[int]) -> tuple[int, int | None]:
    """Of the seconds at which a lane's coverage pass went unread (one pass every two
    seconds): the most passes in a row, and the last such second (None: every pass read)."""
    longest = run = 0
    before: int | None = None
    for second in unread_at:
        run = run + 1 if before is not None and second - before == 2 else 1
        longest, before = max(longest, run), second
    return longest, (unread_at[-1] if unread_at else None)


def _session_open(
    root: Path,
    monkeypatch: pytest.MonkeyPatch,
    waiting_class: int,
    seconds: int = 405,
    unread_secs: float = 30.0,
    *,
    waiting: tuple[str, ...] = ("AAA", "BBB", "CCC"),
    waiting_on: Literal["stop cancel", "exit accept"] = "stop cancel",
    stuck_cancel: Literal["refused", "accepted"] = "refused",
    resting: tuple[str, ...] = (),
    events: bool = True,
    ledger_changes_a_minute: int = 0,
    ledger_form: Literal["every change", "last class"] = "last class",
    ledger_interval: int = 0,
    widened: bool = False,
) -> SimpleNamespace:
    """Call it inside ``monkeypatch.context()``: each run sets its own clock.

    The account's calls are counted at the fake broker, reads and order calls alike, so a read
    sent without a slot is in the count; the reads of a rebuild that got its slots, which
    this harness does not send, are added to it. The pair of lists a rebuild's stop check
    reads after the adoption is read for real, on every lane: with the rule of its rebuild
    (the last class for the rebuild after a ledger change, where the coverage pass of the
    same second then reads no lane again; read slots and then the reserve for the coverage
    pass's own rebuild).

    ``widened`` adds the acting runs of the second read to the events: the price falls
    through the limit of the exit order of the guard breached in the middle (second 240), so
    that its re-peg falls due on what the guard holds, and that guard stands down and is
    breached again in the same session (second 300).

    ``waiting`` guards wait on the broker for the whole run: for the cancel of their stop, or
    (``waiting_on="exit accept"``) for their exit order to be accepted. The fake broker has
    no state of its own for a fresh order not yet accepted; it is set by hand, and in that
    state the fake broker answers a cancel with 422 (``stuck_cancel="refused"``). With
    ``stuck_cancel="accepted"`` the cancel is accepted and not applied, and the order reads
    pending cancel from then on. ``resting`` guards
    have an exit order working for the whole run. ``events`` are the close, the position
    without a guard and the breach in the middle.

    ``ledger_changes_a_minute`` spreads that many ledger changes evenly over each minute and
    asks for the rebuild after a ledger change in one of two forms. ``last class`` is the
    build: the rule of the rebuild for a new scan (above the floor, every lane or none, never
    on the reserve) and no more often than ``ledger_interval`` seconds, a change seen inside
    the interval being served at its end. ``every change`` is the form that was withdrawn: on
    every change, read slots and then the reserve as for the coverage pass's own rebuild, with
    a hold of five seconds after a deferral. In both the three reads a lane are counted on
    every lane. (The slot rules are the code's; the interval and the hold are this harness's,
    since the supervisor's own live in its loop.)
    """
    farm, sim, guards = _adopted(root, (*waiting, *resting, "DDD", "EEE"))
    other_lane = _LANES[1]
    other_sim = farm.lanes[other_lane].trading_client
    for lane in farm.lanes.values():
        lane.rate_budget = risk.ProtectiveExitRateBudget(180)
    monkeypatch.setattr(execution, "EXIT_WAITING_RUN_CLASS", waiting_class)
    monkeypatch.setattr(execution, "EXIT_WAITING_UNREAD_MAX_SECS", unread_secs)
    # Before the first order: its age must not depend on how fast the machine is.
    clock = _Clock()
    monkeypatch.setattr(execution, "time", clock)
    # The waiting guards: breached, and either the cancel of each stop accepted and not
    # applied, or each exit order submitted and not accepted.
    unaccepted: set[str] = set()
    if stuck_cancel == "accepted":
        cancel_at_broker = sim.cancel_order_by_id

        def accepted_cancel(order_id: Any) -> Any:
            if str(order_id) in unaccepted:
                sim._orders[UUID(str(order_id))].status = "new"
                sim.defer_cancels(order_id, show_pending_cancel=True)
            return cancel_at_broker(order_id)

        monkeypatch.setattr(sim, "cancel_order_by_id", accepted_cancel)
    for symbol in waiting:
        if waiting_on == "stop cancel":
            (stop,) = tiers._resting_stops(sim, symbol)
            sim.defer_cancels(stop.id, show_pending_cancel=True)
            _trigger(guards[symbol], sim)
        else:
            _trigger(guards[symbol], sim)
            _run(guards[symbol])
            (rung,) = _exit_orders(sim, symbol)
            sim._orders[rung.id].status = "pending_new"
            unaccepted.add(str(rung.id))
    for symbol in resting:
        _trigger(guards[symbol], sim)
        _run(guards[symbol])
        _run(guards[symbol])
        assert guards[symbol].exit_reads_rank(_SESSION) == 3
    # The guard that will close: breached, its exit order resting.
    closing = guards["DDD"]
    in_exit = [guards[symbol] for symbol in (*waiting, *resting)]
    closing_rung: Any = None
    if events:
        _trigger(closing, sim)
        _run(closing)
        (closing_rung,) = _exit_orders(sim, "DDD")
        in_exit.append(closing)
    if waiting_on == "exit accept" or widened:
        # The ladder's own time for an order not accepted, and the age of an order due for
        # its re-peg, run by the order's age.
        _age_by_the_patched_clock(monkeypatch)
    lane = farm.lanes[_ACCOUNT]
    for each in farm.lanes.values():
        _fresh_budget(each)
    floor = execution.effective_passive_entry_repeg_min_headroom_rpm(lane)
    pending: dict[str, int] = {}
    rebuild_waits: dict[str, int] = {}
    rebuild_deferrals: list[tuple[int, str]] = []
    deferred: list[bool] = []
    unread = dict.fromkeys(farm.lanes, 0)
    skips_owed: dict[str, int] = dict.fromkeys(guards, 0)
    skips_waiting: dict[str, int] = dict.fromkeys(guards, 0)
    reads: dict[str, int] = dict.fromkeys(guards, 0)
    completed: dict[str, list[int]] = {symbol: [0] for symbol in guards}
    lowest_free = lane.rate_budget.max_rpm
    late_submit: int | None = None
    calls_by_second: list[int] = []
    unslotted_by_guard: dict[str, int] = dict.fromkeys(guards, 0)
    unread_at: list[int] = []
    ledger_since: int | None = None
    ledger_hold_until = 0
    ledger_last_rebuild = -ledger_interval
    ledger_waits: list[int] = []
    ledger_reserve_reads = 0
    ledger_rebuilds = 0
    ledger_deferrals = 0
    stop_check_pairs = 0
    stop_check_unread = 0
    stop_check_reserve_reads = 0
    repeg_cancels = len(sim.calls("cancel_order_by_id"))
    retrigger_run: tuple[int, int] | None = None

    def stop_check_pair(*, of_the_pass: bool) -> bool:
        """Read the pair of a rebuild's stop check on every lane; whether every lane was read."""
        nonlocal stop_check_pairs, stop_check_unread, stop_check_reserve_reads
        before = reserve_reads_of_all_lanes()
        pairs, unread_tags = execution._read_broker_snapshots(
            farm, clock.time(), reserve_when_short=of_the_pass
        )
        stop_check_pairs += 1
        stop_check_unread += len(unread_tags)
        stop_check_reserve_reads += reserve_reads_of_all_lanes() - before
        return len(pairs) == len(farm.lanes)

    def reserve_reads_of_all_lanes() -> int:
        return sum(
            each.counters.get("rebuild_reserve_reads_total", 0) for each in farm.lanes.values()
        )

    for second in range(seconds):
        clock.offset += 1.0
        now_s = clock.time()
        calls_at_start = len(sim.call_log)
        rebuild_reads = 0
        pair_of_this_second = False
        if events and second == 60:
            sim.fill(closing_rung.id)  # the close on this lane
        if events and second == 120:
            other_sim.open_position("FFF", 5, "100.00")  # no guard, on another lane
            pending[f"{other_lane}:FFF"] = second
        if events and second == 180:
            _trigger(guards["EEE"], sim)  # a breach in the middle of the wait
            in_exit.append(guards["EEE"])
        if events and widened and second == 240:
            # The price falls through the limit of the fifth guard's resting exit order.
            fifth_rung = _exit_orders(sim, "EEE")[-1]
            fallen = Decimal(str(fifth_rung.limit_price)) - Decimal("1.00")
            sim.set_price("EEE", str(fallen))
            guards["EEE"].last_price = fallen
            repeg_cancels = len(sim.calls("cancel_order_by_id"))
        if events and widened and second == 300:
            # The fifth guard stands down and its stop level is crossed again.
            guards["EEE"].triggered = False
            guards["EEE"]._set_triggered()
            retrigger_run = (sim.read_call_count, guards["EEE"].exit_skips)
        if ledger_changes_a_minute and (second + 1) * ledger_changes_a_minute // 60 > (
            second * ledger_changes_a_minute // 60
        ):
            ledger_since = second if ledger_since is None else ledger_since
        if ledger_since is not None:
            taken_before = reserve_reads_of_all_lanes()
            if ledger_form == "every change":
                asked = second >= ledger_hold_until
                got = asked and execution._take_rebuild_reads(
                    farm,
                    execution.REBUILD_READS_ACCOUNT_REFRESH,
                    what="ledger change",
                    holders={_ACCOUNT},
                    waiting="the ledger change",
                    note_deferral=lambda _lane, _counter, _why: None,
                )
                if asked and not got:
                    ledger_hold_until = second + int(execution.LEDGER_REBUILD_FAILURE_HOLD_SECS)
            else:
                asked = second - ledger_last_rebuild >= ledger_interval
                got = asked and execution._take_last_class_rebuild_slots(
                    farm,
                    execution.REBUILD_READS_ACCOUNT_REFRESH,
                    "ledger change",
                    lambda _lane, _counter, _why: None,
                    room_for=execution.REBUILD_READS_STOP_CHECK_PAIR,
                )
            ledger_deferrals += int(asked and not got)
            if got:
                ledger_waits.append(second - ledger_since)
                ledger_since, ledger_last_rebuild = None, second
                ledger_rebuilds += 1
                ledger_reserve_reads += reserve_reads_of_all_lanes() - taken_before
                rebuild_reads += execution.REBUILD_READS_ACCOUNT_REFRESH
                if ledger_form == "last class":
                    pair_of_this_second = stop_check_pair(of_the_pass=False)
        if second % 2 == 0:
            for acct, each in farm.lanes.items():
                if pair_of_this_second:
                    break  # the pass acts on the pair the rebuild read after its adoption
                pair, _fault = execution._read_lane_broker_snapshot_pair(acct, each, now_s)
                unread[acct] += int(pair is None)
                if pair is None and acct == _ACCOUNT:
                    unread_at.append(second)
            if events and closing.lifecycle_closed and "DDD" not in rebuild_waits:
                pending.setdefault(f"{_ACCOUNT}:DDD", second)
            if pending and execution._take_pass_rebuild_slots(
                farm,
                set(pending),
                lambda _lane, _counter, why, at=second: rebuild_deferrals.append((at, why)),
            ):
                for key, since in pending.items():
                    rebuild_waits[key.partition(":")[2]] = second - since
                pending.clear()
                rebuild_reads += execution.REBUILD_READS_SECOND_POSITION_LIST
                stop_check_pair(of_the_pass=True)
        now_mono = clock.monotonic()
        for guard in sorted(in_exit, key=lambda g: g.exit_reads_order(_SESSION, now_mono)):
            if guard.lifecycle_closed or (
                guard.last_exit_check and now_mono - guard.last_exit_check < 1.0
            ):
                continue
            # An acting run as the ladder itself will class it: an act owed (an order call, an
            # order newly read as ended, a time of the ladder's own that has come) or a re-peg
            # due on what the guard holds.
            owed = guard.exit_reads_order(_SESSION, now_mono)[:2] == (1, 0)
            first_class = guard.exit_reads_rank(_SESSION, now_mono) == 1
            skips, calls = guard.exit_skips, sim.read_call_count
            without_slot = lane.counters.get("exit_read_unslotted_total", 0)
            execution.advance_guard_exit(guard, _SESSION)
            reads[guard.symbol] += sim.read_call_count - calls
            unslotted_by_guard[guard.symbol] += (
                lane.counters.get("exit_read_unslotted_total", 0) - without_slot
            )
            if guard.exit_skips != skips:
                skips_owed[guard.symbol] += int(owed)
                skips_waiting[guard.symbol] += int(first_class and not owed)
            else:
                completed[guard.symbol].append(second)
            assert guard.protection_fault_code is None, (second, guard.symbol)
        if events and second >= 180 and late_submit is None and _exit_orders(sim, "EEE"):
            late_submit = second - 180
        if retrigger_run is not None and second == 300:
            # The run of the second in which the guard was breached again: (reads, skips).
            retrigger_run = (
                sim.read_call_count - retrigger_run[0],
                guards["EEE"].exit_skips - retrigger_run[1],
            )
        left = {
            acct: execution.unused_entry_modify_rpm_headroom(each, now_s)
            for acct, each in farm.lanes.items()
        }
        deferred.append(any(left[acct] - 3 < floor for acct in farm.lanes))
        lowest_free = min(lowest_free, lane.rate_budget.max_rpm - _used(lane, now_s))
        calls_by_second.append(len(sim.call_log) - calls_at_start + rebuild_reads)

    def share(end: int) -> int:
        return round(100 * sum(deferred[:end]) / end)

    watched = waiting or resting
    return SimpleNamespace(
        stop_check=SimpleNamespace(
            pairs=stop_check_pairs,
            unread=stop_check_unread,
            reserve_reads=stop_check_reserve_reads,
        ),
        widened=SimpleNamespace(
            repeg_cancels=len(sim.calls("cancel_order_by_id")) - repeg_cancels,
            exit_orders=len(_exit_orders(sim, "EEE")),
            retrigger_run=retrigger_run,
        ),
        ledger=SimpleNamespace(
            rebuilds=ledger_rebuilds,
            deferrals=ledger_deferrals,
            reserve_reads=ledger_reserve_reads,
            longest_wait=max(
                [*ledger_waits, *([seconds - ledger_since] if ledger_since is not None else [])],
                default=0,
            ),
            unserved_at_the_end=ledger_since is not None,
        ),
        unread=unread,
        unread_in_a_row=_unread_runs(unread_at)[0],
        last_unread_second=_unread_runs(unread_at)[1],
        skips_owed=skips_owed,
        skips_waiting=skips_waiting,
        reads={symbol: reads[symbol] for symbol in watched},
        lowest_free=lowest_free,
        rebuild_waits=rebuild_waits,
        rebuild_deferrals=rebuild_deferrals,
        late_submit=late_submit,
        shares=[share(end) for end in (60, 120, 260, seconds)],
        unslotted=lane.counters.get("exit_read_unslotted_total", 0),
        unslotted_by_guard=unslotted_by_guard,
        unslotted_by_lane={
            acct: each.counters.get("exit_read_unslotted_total", 0)
            for acct, each in farm.lanes.items()
        },
        busiest_minute=max(
            sum(calls_by_second[max(0, end - 60) : end]) for end in range(1, seconds + 1)
        ),
        reserve_reads=lane.counters.get("rebuild_reserve_reads_total", 0),
        closed=closing.lifecycle_closed,
        longest_wait=max(
            later - earlier
            for symbol in watched
            for earlier, later in zip(completed[symbol], completed[symbol][1:], strict=False)
        ),
        runs={symbol: len(completed[symbol]) - 1 for symbol in watched},
    )


@pytest.mark.parametrize(
    ("waiting_class", "unread_secs", "figures"),
    [
        # A waiting run reads on any read slot and then on the reserve (the first build).
        (
            1,
            30.0,
            {
                "pass_unread": 167,
                "lowest_free": 4,
                "runs": 187,
                "reads": 373,
                "longest_wait": 39,
                "shares": [77, 88, 95, 97],
                "reserve_reads": 3,
                "busiest_minute": 176,
            },
        ),
        # A waiting run reads on any read slot and never on the reserve.
        (
            2,
            30.0,
            {
                "pass_unread": 108,
                "lowest_free": 18,
                "runs": 150,
                "reads": 298,
                "longest_wait": 42,
                "shares": [77, 88, 95, 97],
                "reserve_reads": 0,
                "busiest_minute": 162,
            },
        ),
        # As ruled and built: a waiting run reads above the floor and the share, and on any
        # read slot once the guard has gone unread for thirty seconds.
        (
            3,
            30.0,
            {
                "pass_unread": 0,
                "lowest_free": 24,
                "runs": 46,
                "reads": 90,
                "longest_wait": 30,
                "shares": [37, 21, 10, 6],
                "reserve_reads": 0,
                "busiest_minute": 156,
            },
        ),
        # The same with the unread time at fifteen and at ten seconds.
        (
            3,
            15.0,
            {
                "pass_unread": 1,
                "lowest_free": 18,
                "runs": 48,
                "reads": 94,
                "longest_wait": 20,
                "shares": [47, 27, 12, 8],
                "reserve_reads": 0,
                "busiest_minute": 162,
            },
        ),
        (
            3,
            10.0,
            {
                "pass_unread": 3,
                "lowest_free": 18,
                "runs": 52,
                "reads": 104,
                "longest_wait": 20,
                "shares": [50, 29, 13, 9],
                "reserve_reads": 0,
                "busiest_minute": 162,
            },
        ),
    ],
)
def test_measured_a_session_open_with_three_waiting_guards_for_405_seconds(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    waiting_class: int,
    unread_secs: float,
    figures: dict[str, Any],
) -> None:
    """The test of point 3 of the ruling on the first rank, in its variants. Test figures.

    What the figures say. With the waiting runs in class 1 or in class 2, three guards waiting
    on the cancel of their stops read twice a second each: the coverage pass of their lane
    goes without its pair on most passes, and entries are deferred on every lane for nearly
    all of the wait. With the waiting runs in class 3 and the unread time at thirty seconds
    (as ruled and built) the pass reads on every pass, the exit reserve is not touched, and
    entries are deferred in part of the first minute only; each waiting guard is then read
    every nine seconds on average and never left unread for more than thirty. At fifteen and
    at ten seconds the guards come due together in the cold start, the read room goes to
    nothing there, and the pass loses its pair on one and on three passes.

    In all of them: no order call and no acting run is refused or made to wait (the breach in
    the middle of the wait has its exit order out one second after its trigger), the rebuild
    for the close and for the position without a guard gets its slots on the pass that asks
    for them, no read goes out without a slot, by guard and by lane, and the account's calls
    in the busiest minute, counted at the fake broker, stay inside the budget of 180 and so
    inside the broker's 200.
    """
    with monkeypatch.context() as scoped:
        run = _session_open(tmp_path, scoped, waiting_class, unread_secs=unread_secs)
    # The gates that hold in every variant.
    assert run.skips_owed == dict.fromkeys(run.skips_owed, 0)
    assert run.late_submit == 1 and run.unslotted == 0
    assert run.unslotted_by_guard == dict.fromkeys(run.unslotted_by_guard, 0)
    assert run.unslotted_by_lane == dict.fromkeys(_LANES, 0)
    assert run.closed is True and run.rebuild_waits == {"DDD": 0, "FFF": 0}
    assert run.rebuild_deferrals == []
    assert run.unread[_LANES[1]] == run.unread[_LANES[2]] == 0
    # The figures of this variant.
    measured = {
        "pass_unread": run.unread[_ACCOUNT],
        "lowest_free": run.lowest_free,
        "runs": max(run.runs.values()),
        "reads": min(run.reads.values()),
        "longest_wait": run.longest_wait,
        "shares": run.shares,
        "reserve_reads": run.reserve_reads,
        "busiest_minute": run.busiest_minute,
    }
    assert measured == figures
    # The longest wait is inside the sixty seconds after which a position is classed
    # unprotected, and the busiest minute inside the broker's own allowance, in every variant.
    assert run.longest_wait < 60 and run.busiest_minute <= 180 < 200
    # The stop check of the pass's two rebuilds (the close, the position without a guard)
    # reads its pair after the adoption, both times; as built, never on the reserve. (With
    # the waiting runs in class 1 the read room is gone and both pairs come off the reserve.)
    assert (run.stop_check.pairs, run.stop_check.unread) == (2, 0)
    assert run.stop_check.reserve_reads == (2 if waiting_class == 1 else 0)


def test_measured_a_session_open_with_a_repeg_and_a_second_trigger_in_the_wait(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The shape as built, with the runs this change made acting runs in it. Test figures.

    The exit order of the guard that breaches in the middle of the wait is left behind by the
    price at second 240, so its re-peg is due by the ladder's own rule with no read behind it,
    and the guard is triggered again at second 300. Both runs are served at once as acting
    runs: one cancel for the re-peg and a second exit order, and the run of the second trigger
    makes its four reads with no skip. The waiting guards give up two runs each to them
    (44 runs for 46, 88 reads for 90); the pass still reads on every pass, the lowest free
    level, the shares of deferred entries and the busiest minute are those of the shape as
    built, no read goes out without a slot and no acting run is skipped.
    """
    with monkeypatch.context() as scoped:
        run = _session_open(tmp_path, scoped, 3, widened=True)
    assert (run.widened.repeg_cancels, run.widened.exit_orders) == (1, 2)
    assert run.widened.retrigger_run == (4, 0)
    measured = {
        "pass_unread": run.unread[_ACCOUNT],
        "lowest_free": run.lowest_free,
        "runs": max(run.runs.values()),
        "reads": min(run.reads.values()),
        "longest_wait": run.longest_wait,
        "shares": run.shares,
        "reserve_reads": run.reserve_reads,
        "busiest_minute": run.busiest_minute,
    }
    assert measured == {
        "pass_unread": 0,
        "lowest_free": 24,
        "runs": 44,
        "reads": 88,
        "longest_wait": 30,
        "shares": [37, 21, 10, 6],
        "reserve_reads": 0,
        "busiest_minute": 156,
    }
    assert run.skips_owed == dict.fromkeys(run.skips_owed, 0)
    assert run.late_submit == 1 and run.unslotted == 0
    assert run.unslotted_by_lane == dict.fromkeys(_LANES, 0)
    assert run.closed is True and run.rebuild_waits == {"DDD": 0, "FFF": 0}
    assert (run.stop_check.pairs, run.stop_check.unread, run.stop_check.reserve_reads) == (
        2,
        0,
        0,
    )


@pytest.mark.parametrize(
    ("stuck_cancel", "figures"),
    [
        # The broker refuses the cancel of an order it has not accepted (the fake broker's
        # answer, 422): the first refusal is sent again on the next run, the second is held.
        (
            "refused",
            {
                "pass_unread": 8,
                "lowest_free": 5,
                "runs": 47,
                "longest_wait": 29,
                "shares": [73, 41, 19, 12],
                "busiest_minute": 175,
                "unslotted": 0,
                "acting_runs_skipped": 0,
                "late_submit": 1,
                "rebuild_waits": {"DDD": 0, "FFF": 0},
            },
        ),
        # The broker accepts the cancel and the order reads pending cancel from then on.
        (
            "accepted",
            {
                "pass_unread": 5,
                "lowest_free": 19,
                "runs": 51,
                "longest_wait": 30,
                "shares": [60, 33, 15, 10],
                "busiest_minute": 161,
                "unslotted": 0,
                "acting_runs_skipped": 0,
                "late_submit": 1,
                "rebuild_waits": {"DDD": 0, "FFF": 0},
            },
        ),
    ],
)
def test_measured_a_session_open_with_three_exit_orders_not_accepted_for_405_seconds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stuck_cancel: Any, figures: dict[str, Any]
) -> None:
    """The same shape with the other kind of waiting guard: its exit order is not accepted.

    Test figures. After fifteen seconds the ladder's own rule cancels such an order. What
    follows turns on the broker's answer. If it accepts the cancel, the guards wait as the
    guards of the first shape do (the pass loses its pair on five passes in a row of the first
    minute, where the three acting runs of second fifteen come on top of the cold start). If
    it refuses with 422, the first refusal is sent again on the next run and the second is
    held like an accepted cancel: the pass loses its pair on eight passes in a row, seconds 46
    to 60, the four kept slots are not touched, no acting run is skipped, and the close of the
    fourth guard is seen at once. (Without that hold the ladder sent the refused cancel again
    on every run, as before this change, each an acting run: 193 of 203 passes unread, the
    budget at nothing, 774 acting runs skipped at the cap, and the close not seen. The storm
    rests on the fake broker's answer; the paper record holds no 422 that came a second time
    on one order.)
    """
    with monkeypatch.context() as scoped:
        run = _session_open(
            tmp_path, scoped, 3, waiting_on="exit accept", stuck_cancel=stuck_cancel
        )
    measured = {
        "pass_unread": run.unread[_ACCOUNT],
        "lowest_free": run.lowest_free,
        "runs": max(run.runs.values()),
        "longest_wait": run.longest_wait,
        "shares": run.shares,
        "busiest_minute": run.busiest_minute,
        "unslotted": run.unslotted_by_lane[_ACCOUNT],
        "acting_runs_skipped": sum(run.skips_owed.values()),
        "late_submit": run.late_submit,
        "rebuild_waits": run.rebuild_waits,
    }
    assert measured == figures
    assert (run.unread_in_a_row, run.last_unread_second) == (
        (8, 60) if stuck_cancel == "refused" else (5, 58)
    )
    # The cap holds the account's calls inside the broker's allowance in both.
    assert run.busiest_minute <= 180 + execution.EXIT_UNSLOTTED_READS_MAX_PER_MINUTE <= 200


_LEDGER_SHAPES: dict[str, dict[str, Any]] = {
    "session open": {},
    "one guard in exit": {"waiting": (), "resting": ("AAA",), "events": False},
}


@pytest.mark.parametrize(
    ("shape", "a_minute", "form", "interval", "figures"),
    [
        # (pass unread on PA1, lowest free, reserve reads of this rebuild, runs of a guard,
        #  longest stretch of a guard, entries deferred, longest change-to-rebuild, rebuilds)
        ("session open", 26, "every change", 0, (13, 6, 12, 22, 53, [63, 45, 75, 84], 15, 169)),
        ("session open", 26, "last class", 15, (0, 18, 0, 32, 30, [47, 26, 12, 8], 46, 25)),
        ("session open", 26, "last class", 30, (0, 20, 0, 35, 30, [43, 25, 12, 7], 29, 14)),
        ("session open", 5, "every change", 0, (3, 15, 3, 29, 30, [47, 27, 12, 8], 0, 33)),
        ("session open", 5, "last class", 15, (1, 18, 0, 33, 30, [50, 28, 13, 8], 29, 25)),
        ("session open", 5, "last class", 30, (0, 19, 0, 39, 30, [43, 25, 12, 7], 41, 13)),
        ("one guard in exit", 26, "every change", 0, (7, 6, 14, 35, 42, [40, 70, 86, 91], 0, 175)),
        ("one guard in exit", 26, "last class", 15, (0, 42, 0, 104, 30, [17, 12, 5, 3], 16, 27)),
        ("one guard in exit", 26, "last class", 30, (0, 50, 0, 134, 30, [7, 5, 2, 1], 28, 14)),
        ("one guard in exit", 5, "every change", 0, (0, 43, 0, 109, 30, [13, 11, 5, 3], 0, 33)),
        ("one guard in exit", 5, "last class", 15, (0, 45, 0, 105, 30, [10, 8, 4, 2], 17, 26)),
        ("one guard in exit", 5, "last class", 30, (0, 46, 0, 122, 30, [13, 10, 5, 3], 24, 14)),
    ],
)
def test_measured_the_rebuild_after_a_ledger_change_in_two_forms(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    shape: str,
    a_minute: int,
    form: Any,
    interval: int,
    figures: tuple[Any, ...],
) -> None:
    """The rebuild after a ledger change at the rates of the paper record. Test figures.

    ``last class`` at thirty seconds is the build: above the floor, every lane or none, never
    on the reserve, no more often than the interval, a change inside the interval served at
    its end. ``every change`` is the form that was withdrawn: every change, read slots, then
    the reserve, deferred with a hold. At 26 changes a minute, the busiest minute of the paper
    record, that form takes the read room of every lane and reads on the reserve down to two
    slots above the kept ones; the last class keeps the pass reading and costs the time from a
    change to its rebuild.
    """
    with monkeypatch.context() as scoped:
        run = _session_open(
            tmp_path,
            scoped,
            3,
            ledger_changes_a_minute=a_minute,
            ledger_form=form,
            ledger_interval=interval,
            **_LEDGER_SHAPES[shape],
        )
    measured = (
        run.unread[_ACCOUNT],
        run.lowest_free,
        run.ledger.reserve_reads,
        min(run.runs.values()),
        run.longest_wait,
        run.shares,
        run.ledger.longest_wait,
        run.ledger.rebuilds,
    )
    assert measured == figures
    # No acting run is skipped in any of them, and the reserve keeps the order calls' slots.
    assert sum(run.skips_owed.values()) == 0 and run.lowest_free >= 4
    # The coverage pass's own rebuild is never deferred, and gets its slots on the pass that
    # asks for them; the breach in the middle has its exit order out after one second.
    assert run.rebuild_deferrals == [] and set(run.rebuild_waits.values()) <= {0}
    if shape == "session open":
        assert run.rebuild_waits == {"DDD": 0, "FFF": 0} and run.late_submit == 1
    assert run.unslotted_by_lane == dict.fromkeys(_LANES, 0)
    # The stop check's pair of every rebuild that ran was read, and in the last class (which
    # asks for room for the pair before it starts) never on the reserve.
    assert run.stop_check.unread == 0
    if form == "last class":
        assert run.stop_check.reserve_reads == 0
        assert run.stop_check.pairs >= run.ledger.rebuilds


# --------------------------------------------------------------------------------------------
# A stop that still reads as working after its cancel
#
# The broker accepts the cancel of a triggered guard's stop and the stop goes on reading as
# working (neither ended nor pending cancel). Before this change the ladder sent the cancel
# again on every run. With every call counted, three such guards take the lane's exit slots,
# the four kept for order calls included. EXIT_ACCEPTED_CANCEL_REPEAT_HOLD_SECS is the time
# within which a cancel the broker accepted is not sent again for the same order; at its end
# the guard's run is an acting run, once, and sends the cancel again if the stop still reads
# as working. Ended is never inferred from the cancel: no exit order goes out before a read
# shows the stop ended.
# --------------------------------------------------------------------------------------------


def _stuck_stops(
    root: Path,
    monkeypatch: pytest.MonkeyPatch,
    hold: float,
    *,
    further_at: int = 180,
    seconds: int = 405,
) -> SimpleNamespace:
    """Three guards whose stop reads as working after its cancel, and a further guard.

    Call it inside ``monkeypatch.context()``. Budgets of 180, the ladder driven once a second,
    the coverage pair read every two seconds on every lane, the calls counted at the fake
    broker.
    """
    stuck = ("AAA", "BBB", "CCC")
    farm, sim, guards = _adopted(root, (*stuck, "DDD"))
    lane = farm.lanes[_ACCOUNT]
    for each in farm.lanes.values():
        each.rate_budget = risk.ProtectiveExitRateBudget(180)
    monkeypatch.setattr(execution, "EXIT_ACCEPTED_CANCEL_REPEAT_HOLD_SECS", hold)
    for symbol in stuck:
        (stop,) = tiers._resting_stops(sim, symbol)
        sim.defer_cancels(stop.id, show_pending_cancel=False)
    clock = _Clock()
    monkeypatch.setattr(execution, "time", clock)
    for each in farm.lanes.values():
        _fresh_budget(each)
    floor = execution.effective_passive_entry_repeg_min_headroom_rpm(lane)
    in_exit: list[execution.Guard] = []
    calls_by_second: list[int] = []
    deferred: list[bool] = []
    lowest_free = lane.rate_budget.max_rpm
    unread = dict.fromkeys(farm.lanes, 0)
    unread_at: list[int] = []
    served = {"acting": 0, "acting skipped": 0, "waiting": 0, "waiting skipped": 0}
    further: dict[str, int | None] = {"first read": None, "first order call": None, "exit": None}

    def note_further(made: list[Any], second: int) -> None:
        if further["first read"] is None and any(call.kind == "read" for call in made):
            further["first read"] = second - further_at
        if further["first order call"] is None and any(call.kind == "mutating" for call in made):
            further["first order call"] = second - further_at

    def free_now() -> int:
        return lane.rate_budget.max_rpm - _used(lane, clock.time())

    for second in range(seconds):
        clock.offset += 1.0
        now_s = clock.time()
        start = len(sim.call_log)
        if second == 0:
            for symbol in stuck:
                _trigger(guards[symbol], sim)
                in_exit.append(guards[symbol])
        if second == further_at:
            _trigger(guards["DDD"], sim)  # its first run
            in_exit.append(guards["DDD"])
            note_further(sim.call_log[start:], second)
        lowest_free = min(lowest_free, free_now())
        if second % 2 == 0:
            for acct, each in farm.lanes.items():
                pair, _fault = execution._read_lane_broker_snapshot_pair(acct, each, now_s)
                unread[acct] += int(pair is None)
                if pair is None and acct == _ACCOUNT:
                    unread_at.append(second)
        now_mono = clock.monotonic()
        for guard in sorted(in_exit, key=lambda g: g.exit_reads_order(_SESSION, now_mono)):
            if guard.lifecycle_closed or (
                guard.last_exit_check and now_mono - guard.last_exit_check < 1.0
            ):
                continue
            _rank, acting = guard._ladder_read_class(_SESSION, now_mono)
            skips, before = guard.exit_skips, len(sim.call_log)
            execution.advance_guard_exit(guard, _SESSION)
            lowest_free = min(lowest_free, free_now())
            if guard.symbol in stuck and second > 0:
                kind = "acting" if acting else "waiting"
                served[f"{kind} skipped" if guard.exit_skips != skips else kind] += 1
            if guard.symbol == "DDD":
                note_further(sim.call_log[before:], second)
        if further["exit"] is None and second >= further_at and _exit_orders(sim, "DDD"):
            further["exit"] = second - further_at
        left = {
            acct: execution.unused_entry_modify_rpm_headroom(each, clock.time())
            for acct, each in farm.lanes.items()
        }
        deferred.append(any(left[acct] - 3 < floor for acct in farm.lanes))
        calls_by_second.append(len(sim.call_log) - start)
    return SimpleNamespace(
        further=further,
        lowest_free=lowest_free,
        unread=unread[_ACCOUNT],
        unread_in_a_row=_unread_runs(unread_at)[0],
        last_unread_second=_unread_runs(unread_at)[1],
        unread_elsewhere=sum(unread.values()) - unread[_ACCOUNT],
        shares=[round(100 * sum(deferred[:end]) / end) for end in (60, 120, 260, seconds)],
        deferred_after_the_first_two_minutes=sum(deferred[120:]),
        busiest_minute=max(
            sum(calls_by_second[max(0, end - 60) : end]) for end in range(1, seconds + 1)
        ),
        cancels=len(sim.calls("cancel_order_by_id")),
        served=served,
        unslotted=lane.counters.get("exit_read_unslotted_total", 0),
        cap_refused=lane.counters.get("exit_read_unslotted_cap_refused_total", 0),
        exits_of_the_stuck=sum(len(_exit_orders(sim, symbol)) for symbol in stuck),
    )


def test_a_cancel_the_broker_accepted_is_not_sent_again_within_the_hold(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The hold, second by second, for one guard whose stop reads as working after its cancel.

    The cancel is sent at the trigger and accepted. Within the hold it is not sent again: the
    run after it is an acting run that finds the hold, and the runs after that are waiting
    runs. At the end of the hold the run is an acting run and sends the cancel again, since
    the stop still reads as working. No exit order goes out: the stop was never read as ended.
    """
    monkeypatch.setattr(execution, "EXIT_ACCEPTED_CANCEL_REPEAT_HOLD_SECS", 30.0)
    _farm, sim, guards = _adopted(tmp_path)
    guard = guards["NVDA"]
    (stop,) = tiers._resting_stops(sim, "NVDA")
    sim.defer_cancels(stop.id, show_pending_cancel=False)
    clock = _Clock()
    monkeypatch.setattr(execution, "time", clock)
    _trigger(guard, sim)
    sent_at: list[int] = [0]
    acting_at: list[int] = []
    for second in range(1, 65):
        clock.offset += 1.0
        cancels = len(sim.calls("cancel_order_by_id"))
        _rank, acting = guard._ladder_read_class(_SESSION)
        if acting:
            acting_at.append(second)
        guard.last_exit_check = 0.0
        execution.advance_guard_exit(guard, _SESSION)
        if len(sim.calls("cancel_order_by_id")) > cancels:
            sent_at.append(second)
    assert sent_at == [0, 30, 60]
    # The run after each cancel, and the run at the end of each hold.
    assert acting_at == [1, 30, 31, 60, 61]
    assert _exit_orders(sim) == [] and sim.inspect_order(stop.id).status is OrderStatus.ACCEPTED
    assert guard.protection_fault_code is None


@pytest.mark.parametrize("failure", [429, 500, "timeout", "no exit slot"])
def test_a_cancel_that_was_not_accepted_is_sent_again_on_the_next_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure: Any
) -> None:
    """A rate refusal, another failure, or no exit slot: the hold does not apply."""
    monkeypatch.setattr(execution, "EXIT_ACCEPTED_CANCEL_REPEAT_HOLD_SECS", 30.0)
    _farm, sim, guards = _adopted(tmp_path)
    guard = guards["NVDA"]
    lane = guard.lane
    (stop,) = tiers._resting_stops(sim, "NVDA")
    if failure == "no exit slot":
        monkeypatch.setattr(guard, "_take_ladder_read_slot", lambda _what: False)
        _spend_to(lane, 0)
    else:
        sim.fail_next("cancel_order_by_id", failure)
    _trigger(guard, sim)  # the cancel fails, or finds no slot
    assert sim.inspect_order(stop.id).status is OrderStatus.ACCEPTED  # resting, not cancelled
    assert guard.exit_cancel_accepted == {}
    _fresh_budget(lane)
    cancels = len(sim.calls("cancel_order_by_id"))
    _run(guard)  # the next run sends it again, and the broker applies it
    assert len(sim.calls("cancel_order_by_id")) == cancels + 1
    assert sim.inspect_order(stop.id).status is OrderStatus.CANCELED


@pytest.mark.parametrize(
    ("hold", "passes", "figures"),
    [
        # (first read, first order call and exit order of the further guard in seconds after
        #  its trigger; lowest free level; coverage pass unread on the lane; entries deferred in
        #  60, 120, 260, 405 seconds; busiest minute; cancels sent; acting runs skipped)
        (0.0, False, (1, 1, 2, 0, 187, [80, 90, 95, 97], 200, 424, 792)),
        (5.0, False, (1, 1, 6, 0, 148, [67, 83, 92, 95], 200, 224, 134)),
        (15.0, False, (0, 0, 1, 4, 9, [57, 36, 40, 25], 176, 82, 0)),
        (30.0, True, (0, 0, 1, 20, 0, [48, 30, 14, 9], 160, 43, 0)),
    ],
)
def test_measured_three_stops_that_read_as_working_after_their_cancel_for_405_seconds(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    hold: float,
    passes: bool,
    figures: tuple[Any, ...],
) -> None:
    """The rule for the hold on an accepted cancel: the shortest time that passes. Test figures.

    Three guards on one lane (the most the paper record shows in exit at once), their stops
    reading as working for 405 seconds, and a further guard that triggers at second 180. A
    time passes when the further guard gets its first read and its first order call in its
    first run, at least one exit slot stays free at every moment, the coverage pass reads on
    every pass, entries are not stopped again after the cold start, and the account's calls
    stay inside the broker's 200 in every minute. With no hold (the behaviour before this
    change) and at five seconds the re-sent cancels take every exit slot, the four kept ones
    included; at fifteen the pass loses its pair on nine passes and entries are stopped
    again; thirty passes, and is the value built.
    """
    with monkeypatch.context() as scoped:
        run = _stuck_stops(tmp_path, scoped, hold)
    measured = (
        run.further["first read"],
        run.further["first order call"],
        run.further["exit"],
        run.lowest_free,
        run.unread,
        run.shares,
        run.busiest_minute,
        run.cancels,
        run.served["acting skipped"],
    )
    assert measured == figures
    assert passes is (
        run.further["first read"] == 0
        and run.further["first order call"] == 0
        and run.lowest_free >= 1
        and run.unread == 0
        and run.deferred_after_the_first_two_minutes == 0
        and run.busiest_minute <= 200
    )
    # In every variant: the account's calls stay inside the broker's allowance, the other
    # lanes' passes are read, and no exit order goes out for a stop that was never read as
    # ended. Ended is not inferred from our own cancel.
    assert run.busiest_minute <= 200 and run.unread_elsewhere == 0
    assert run.exits_of_the_stuck == 0


def test_the_hold_on_an_accepted_cancel_is_the_shortest_that_passes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """At the value built, a further guard is served in its first run whenever it triggers."""
    assert execution.EXIT_ACCEPTED_CANCEL_REPEAT_HOLD_SECS == 30.0
    for further_at in (20, 47, 92, 150, 241, 333):
        with monkeypatch.context() as scoped:
            run = _stuck_stops(
                tmp_path / str(further_at),
                scoped,
                execution.EXIT_ACCEPTED_CANCEL_REPEAT_HOLD_SECS,
                further_at=further_at,
                seconds=further_at + 30,
            )
        assert run.further == {"first read": 0, "first order call": 0, "exit": 1}, further_at
        assert run.lowest_free >= 1 and run.served["acting skipped"] == 0, further_at


def test_a_second_422_on_the_same_order_is_held_and_the_first_is_not(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A cancel answered 422: refused for the order's status. Counted by the kind of order.

    The first is sent again on the next run, as before. The second on the same order is held
    like an accepted cancel; the end of the hold is a time at which the ladder is due to act.
    A read that shows the order in another status than the one refused ends the hold.
    """
    assert execution.EXIT_ACCEPTED_CANCEL_REPEAT_HOLD_SECS == 30.0
    _farm, sim, guards = _adopted(tmp_path)
    guard = guards["NVDA"]
    lane = guard.lane
    (stop,) = tiers._resting_stops(sim, "NVDA")
    sim.fail_next("cancel_order_by_id", 422, times=3)
    clock = _Clock()
    monkeypatch.setattr(execution, "time", clock)
    _trigger(guard, sim)  # the first 422
    sent_at = [0]
    for second in range(1, 40):
        clock.offset += 1.0
        cancels = len(sim.calls("cancel_order_by_id"))
        guard.last_exit_check = 0.0
        execution.advance_guard_exit(guard, _SESSION)
        if len(sim.calls("cancel_order_by_id")) > cancels:
            sent_at.append(second)
    # Sent again on the next run; the second 422 is held for thirty seconds; then once more.
    assert sent_at == [0, 1, 31]
    assert lane.counters["exit_cancel_422_stop"] == 3 == lane.counters["exit_cancel_422_total"]
    assert _exit_orders(sim) == []  # the stop was never read as ended
    # The third 422 is held as well. A read that shows the order in another status than the
    # one refused ends the hold: the cancel goes out on that run.
    assert guard._exit_cancel_is_held(sim.inspect_order(stop.id)) is True
    sim._orders[stop.id].status = "new"
    clock.offset += 1.0
    _run(guard)
    assert sim.inspect_order(stop.id).status is OrderStatus.CANCELED
    assert str(stop.id) not in guard.exit_cancel_refused


# --------------------------------------------------------------------------------------------
# The fifth reason: an entry order's unfilled rest
#
# A guard rebuild cancels an entry order whose rest is still unfilled sixty seconds after its
# submit. That rebuild used to come with a ledger change or a new scan; the rebuild after a
# ledger change now waits its turn in the last class. In the regular session the broker stop
# of the filled shares can depend on that cancel, so the coverage pass asks for its own
# rebuild when it sees such an order among the open orders it has just read.
# --------------------------------------------------------------------------------------------


def _backdate(order: Any, seconds: float) -> None:
    order.submitted_at = datetime.now(UTC) - timedelta(seconds=seconds)


def test_the_request_for_an_entrys_unfilled_rest_is_decided_from_what_the_pass_has_read(
    tmp_path: Path,
) -> None:
    sim, farm, guards, _full = tiers._partially_filled_oto_entry(tmp_path, "documented")
    guard = guards["NVDA"]
    lane = farm.lanes[_ACCOUNT]
    key = f"{_ACCOUNT}:NVDA"

    def requests() -> dict[str, tuple[str, bool]]:
        snapshots = {_ACCOUNT: (sim.get_all_positions(), sim.get_orders())}
        before = len(sim.call_log)
        found = execution._entry_rest_rebuild_requests(guards, snapshots, datetime.now(UTC))
        assert len(sim.call_log) == before  # no read is made for it
        return found

    # Fresh: nothing is asked for.
    _backdate(guard.parent, 59.0)
    assert requests() == {}
    # Sixty seconds after its submit, still open, four shares held and no resting stop (the
    # leg is held, and the broker refuses a stop beside the working rest): asked for, and the
    # position is without a broker stop.
    _backdate(guard.parent, 61.0)
    assert requests() == {key: (str(guard.parent.id), True)}
    # A lane the pass could not read decides nothing.
    assert execution._entry_rest_rebuild_requests(guards, {}, datetime.now(UTC)) == {}
    # A guard rebuilt from its position has a stand-in for its entry: never asked for.
    guard._synthetic_parent = True
    assert requests() == {}
    guard._synthetic_parent = False
    # An entry that is no longer among the open orders: not asked for.
    lane.broker_cancel(guard.parent.id)
    assert requests() == {}


def test_a_rebuild_for_an_entrys_rest_reads_on_the_reserve_only_where_a_position_lacks_its_stop(
    tmp_path: Path,
) -> None:
    farm, _sim = _paper_farm(tmp_path)
    busy = farm.lanes[_LANES[2]]
    _spend_read_room(busy)
    noted: list[str] = []

    def note(lane: pf.AlpacaPaperLane, counter: str, why: str) -> None:
        noted.append(f"{lane.account}:{counter}:{why}")

    waiting = {f"{_ACCOUNT}:NVDA"}
    used = _used(busy)
    # It protects no position: read slots only. The busy lane has none, so it is deferred,
    # counted on the lane short of room and on the lane that holds the order.
    assert execution._take_pass_rebuild_slots(farm, waiting, note, on_reserve=False) is False
    assert _used(busy) == used and len(noted) == 2
    assert all("does not read on the reserve" in line for line in noted)
    # The position is without a broker stop: the busy lane reads on its reserve.
    assert execution._take_pass_rebuild_slots(farm, waiting, note, on_reserve=True) is True
    assert _used(busy) == used + 1 and busy.counters["rebuild_reserve_reads_total"] == 1


@pytest.mark.parametrize("cancel_fails_first", [None, 429, 500])
def test_the_coverage_pass_asks_for_the_rebuild_that_cancels_an_entrys_unfilled_rest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cancel_fails_first: int | None
) -> None:
    """The loop test of the fifth reason.

    An entry order rests unfilled. No ledger change and no new scan comes (the rebuild after
    a ledger change is held off by its interval). Sixty seconds after the submit the coverage
    pass sees the order among the open orders it has read and asks for its own rebuild, which
    cancels the rest. It asks once for the order. If the cancel is refused for rate or fails,
    the reason fires again on the next pass.
    """
    monkeypatch.setattr(execution, "LEDGER_REBUILD_MIN_INTERVAL_SECS", 3600.0)
    sims = _resting_sims()
    sim = sims[_ACCOUNT]
    sim.set_price("NVDA", "100.00")
    seen: dict[str, Any] = {}

    def entry(ctx: SimpleNamespace) -> None:
        placed = ctx.farm.lanes[_ACCOUNT].submit_guarded_entry(
            symbol="NVDA",
            side="LONG",
            ref_price=Decimal("100.00"),
            session="PRE_MARKET",
            client_order_id="noesis-entry-rest",
        )
        assert placed is not None
        seen["order"] = placed["broker_order_id"]

    def sixty_seconds_later(ctx: SimpleNamespace) -> None:
        guard = ctx.guards["NVDA"]
        assert guard._synthetic_parent is False
        assert sim.inspect_order(seen["order"]).status in (OrderStatus.NEW, OrderStatus.ACCEPTED)
        seen["cancels before"] = len(sim.calls("cancel_order_by_id"))
        _backdate(sim._orders[UUID(str(seen["order"]))], 61.0)
        _backdate(guard.parent, 61.0)
        if cancel_fails_first is not None:
            sim.fail_next("cancel_order_by_id", cancel_fails_first)

    def after(ctx: SimpleNamespace) -> None:
        seen["status"] = sim.inspect_order(seen["order"]).status
        seen["cancels"] = len(sim.calls("cancel_order_by_id")) - seen["cancels before"]

    run = _supervise(
        tmp_path,
        sims,
        {3: entry, 6: sixty_seconds_later, 10: after},
        ticks=12,
    )
    assert seen["status"] is OrderStatus.CANCELED
    asked = _published_counters(run.status, _ACCOUNT)["pass_rebuild_entry_rest_total"]
    if cancel_fails_first is None:
        # Asked once, cancelled once.
        assert (asked, seen["cancels"]) == (1, 1)
    else:
        # The first cancel failed: the reason fired again on the next pass.
        assert (asked, seen["cancels"]) == (2, 2)
    refused = _published_counters(run.status, _ACCOUNT).get("order_call_rate_refused_cancel", 0)
    assert refused == int(cancel_fails_first == 429)


def test_a_cancel_of_an_entrys_rest_refused_422_twice_is_not_asked_for_again_at_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """The broker answers the rebuild's cancel of the rest with 422, twice.

    As on main, a 422 on that cancel ends the rebuild it was sent in. The first makes the
    reason fire again on the next pass; from the second the request is held like an accepted
    cancel, so the pass does not ask for a rebuild that fails on every pass. Both are counted
    on the lane (``exit_cancel_422_entry``) and the hold is logged.
    """
    monkeypatch.setattr(execution, "LEDGER_REBUILD_MIN_INTERVAL_SECS", 3600.0)
    assert execution.EXIT_ACCEPTED_CANCEL_REPEAT_HOLD_SECS == 30.0
    sims = _resting_sims()
    sim = sims[_ACCOUNT]
    sim.set_price("NVDA", "100.00")
    seen: dict[str, Any] = {}

    def entry(ctx: SimpleNamespace) -> None:
        placed = ctx.farm.lanes[_ACCOUNT].submit_guarded_entry(
            symbol="NVDA",
            side="LONG",
            ref_price=Decimal("100.00"),
            session="PRE_MARKET",
            client_order_id="noesis-entry-rest-422",
        )
        assert placed is not None
        seen["order"] = placed["broker_order_id"]

    def sixty_seconds_later(ctx: SimpleNamespace) -> None:
        seen["cancels before"] = len(sim.calls("cancel_order_by_id"))
        _backdate(sim._orders[UUID(str(seen["order"]))], 61.0)
        _backdate(ctx.guards["NVDA"].parent, 61.0)
        sim.fail_next("cancel_order_by_id", 422, times=5)

    def after(_ctx: SimpleNamespace) -> None:
        seen["cancels"] = len(sim.calls("cancel_order_by_id")) - seen["cancels before"]

    with caplog.at_level("WARNING", logger="tier0_sota.live.execution"):
        run = _supervise(tmp_path, sims, {3: entry, 6: sixty_seconds_later, 12: after}, ticks=14)
    counters = _published_counters(run.status, _ACCOUNT)
    # Asked twice, refused twice, and then held: no third request in the passes that follow.
    assert (counters["pass_rebuild_entry_rest_total"], seen["cancels"]) == (2, 2)
    assert counters["exit_cancel_422_entry"] == 2 and counters["exit_cancel_422_total"] == 2
    assert sim.inspect_order(seen["order"]).status in (OrderStatus.NEW, OrderStatus.ACCEPTED)
    assert any("exit_cancel_422_hold" in r.getMessage() for r in caplog.records)


def test_a_request_left_unresolved_names_its_cause_and_a_settling_fill_is_held_for_less(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """What the coverage pass's rebuild could not resolve, why, and for how long it is held.

    A position of less than one share is not eligible for adoption: held for sixty seconds,
    as before. A guard whose entry filled a moment ago and whose position the broker does not
    show is not closed as flat while the fill settles: held for the settle and one pass.
    No position is without a guard or a stop in that case; what waits is the close of a
    guard that holds nothing.
    """
    assert execution.REBUILD_RETRY_HOLD_SECS == 60.0
    assert execution.REBUILD_SETTLING_RETRY_HOLD_SECS == 12.0
    monkeypatch.setattr(execution, "LEDGER_REBUILD_MIN_INTERVAL_SECS", 3600.0)
    sims = _resting_sims()
    sim = sims[_ACCOUNT]
    other = sims[_LANES[1]]
    sim.set_price("NVDA", "100.00")
    seen: dict[str, Any] = {}

    def entry(ctx: SimpleNamespace) -> None:
        placed = ctx.farm.lanes[_ACCOUNT].submit_guarded_entry(
            symbol="NVDA",
            side="LONG",
            ref_price=Decimal("100.00"),
            session="PRE_MARKET",
            client_order_id="noesis-settling",
        )
        assert placed is not None
        seen["order"] = UUID(str(placed["broker_order_id"]))

    def fills_and_is_not_shown(ctx: SimpleNamespace) -> None:
        assert "NVDA" in ctx.guards
        sim.fill(seen["order"])
        sim._orders[seen["order"]].filled_at = datetime.now(UTC)
        sim._positions.pop("NVDA")  # the broker does not show the position yet
        other.open_position("AMD", "0.5", "50.00")  # and a position of half a share elsewhere

    with caplog.at_level("WARNING", logger="tier0_sota.live.execution"):
        _supervise(tmp_path, sims, {3: entry, 6: fills_and_is_not_shown}, ticks=10)
    lines = [r.getMessage() for r in caplog.records if "left unresolved" in r.getMessage()]
    assert lines, [r.getMessage() for r in caplog.records]
    text = " | ".join(lines)
    assert f"{_ACCOUNT}:NVDA: a fill still settling, 12 s" in text
    assert f"{_LANES[1]}:AMD: not eligible (FRACTIONAL_ONLY), 60 s" in text


def test_the_shorter_hold_for_a_settling_fill_and_a_fill_that_shows_after_the_close(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """The hold of the settle and one pass, its draw, and the late fill.

    A guard's entry fills and the broker does not show the position. The coverage pass asks
    for its rebuild; the rebuild does not close the guard while the fill settles, and the
    request is held for the settle and one pass (the two times are shortened here so that the
    test can wait them out; the values built are 10 and 12 seconds). After the hold the next
    request closes the guard as flat and records the cooldown. The draw: two rebuilds of one
    read a lane, on the reserve only where a lane has no read slot (none here).

    Then the fill shows after all. The position is one without a guard, as on main: the next
    pass asks for the rebuild, which adopts it and gives it its stop. No reverse was queued by
    the flat close; the cooldown it recorded stands.
    """
    monkeypatch.setattr(execution, "LEDGER_REBUILD_MIN_INTERVAL_SECS", 3600.0)
    monkeypatch.setattr(execution, "_FRESH_FILL_SETTLE_SECS", 0.8)
    monkeypatch.setattr(execution, "REBUILD_SETTLING_RETRY_HOLD_SECS", 1.0)
    sims = _resting_sims()
    sim = sims[_ACCOUNT]
    sim.set_price("NVDA", "100.00")
    seen: dict[str, Any] = {}
    handed: dict[str, Any] = {}
    real_handoff = execution.reconcile_closed_guards_for_reverse_and_reentry

    def handoff(*args: Any, **kwargs: Any) -> Any:
        handed["reverses"] = kwargs["pending_reverses"]
        handed["cooldowns"] = kwargs["reentry_cooldowns"]
        return real_handoff(*args, **kwargs)

    monkeypatch.setattr(execution, "reconcile_closed_guards_for_reverse_and_reentry", handoff)

    def state(ctx: SimpleNamespace) -> dict[str, Any]:
        counters = ctx.farm.lanes[_ACCOUNT].counters
        guard = ctx.guards.get("NVDA")
        return {
            "guard": None if guard is None else ("adopted" if guard._synthetic_parent else "own"),
            "flat requests": counters.get("pass_rebuild_flat_total", 0),
            "adoption requests": counters.get("pass_rebuild_unmanaged_total", 0),
            "reserve reads": counters.get("rebuild_reserve_reads_total", 0),
            "stop": int(tiers._stop_cover_qty(sim, "NVDA")),
            "reverses queued": sorted(handed.get("reverses") or {}),
            "cooldowns": sorted(handed.get("cooldowns") or {}),
        }

    def entry(ctx: SimpleNamespace) -> None:
        placed = ctx.farm.lanes[_ACCOUNT].submit_guarded_entry(
            symbol="NVDA",
            side="LONG",
            ref_price=Decimal("100.00"),
            session="PRE_MARKET",
            client_order_id="noesis-settling",
        )
        assert placed is not None
        seen["order"] = UUID(str(placed["broker_order_id"]))
        seen["qty"] = int(placed["qty"])

    def fills_and_is_not_shown(ctx: SimpleNamespace) -> None:
        sim.fill(seen["order"])
        sim._orders[seen["order"]].filled_at = datetime.now(UTC)
        seen["position"] = sim._positions.pop("NVDA")
        ctx.guards["NVDA"].fetch()  # the guard knows of the fill, as after a fill event

    def the_settle_and_the_hold_pass(ctx: SimpleNamespace) -> None:
        seen["while it settles"] = state(ctx)
        time.sleep(1.2)

    def the_fill_shows(ctx: SimpleNamespace) -> None:
        seen["closed as flat"] = state(ctx)
        sim._positions["NVDA"] = seen["position"]

    with caplog.at_level("WARNING", logger="tier0_sota.live.execution"):
        _supervise(
            tmp_path,
            sims,
            {
                3: entry,
                6: fills_and_is_not_shown,
                8: the_settle_and_the_hold_pass,
                11: the_fill_shows,
                13: lambda ctx: seen.update({"two ticks after it shows": state(ctx)}),
            },
            ticks=15,
        )
    qty = seen["qty"]
    assert seen["while it settles"] == {
        "guard": "own",
        "flat requests": 1,  # asked once, then held
        "adoption requests": 0,
        "reserve reads": 0,
        "stop": 0,
        "reverses queued": [],
        "cooldowns": [],
    }
    assert seen["closed as flat"] == {
        "guard": None,
        "flat requests": 2,  # the draw: two rebuilds of one read a lane
        "adoption requests": 0,
        "reserve reads": 0,
        "stop": 0,
        "reverses queued": [],
        "cooldowns": ["NVDA"],
    }
    assert seen["two ticks after it shows"] == {
        "guard": "adopted",
        "flat requests": 2,
        "adoption requests": 1,
        "reserve reads": 0,
        "stop": qty,
        "reverses queued": [],
        "cooldowns": ["NVDA"],
    }
    lines = [r.getMessage() for r in caplog.records if "left unresolved" in r.getMessage()]
    assert lines == [
        "guard rebuild (coverage pass) left unresolved, held before the next try: "
        f"{_ACCOUNT}:NVDA: a fill still settling, 1 s"
    ]


def test_the_end_of_day_trim_records_the_age_of_its_margin_snapshot_and_a_skipped_lane(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    farm, _sim = _paper_farm(tmp_path)
    lane = farm.lanes[_ACCOUNT]
    now = datetime.now(UTC)
    # A lane without a snapshot is skipped by the trim: counted on every pass, logged once.
    assert all(each.margin_snapshot is None for each in farm.lanes.values())
    with caplog.at_level("WARNING", logger="tier0_sota.live.execution"):
        for _ in range(2):
            assert (
                execution.reconcile_eod_regt_trims(
                    farm, {}, session="RTH", now_utc=now, minute_of_day_et=15 * 60 + 55
                )
                == []
            )
    assert lane.counters["regt_eod_trim_skipped_no_snapshot"] == 2
    skips = [r.getMessage() for r in caplog.records if "EOD Reg-T trim skips" in r.getMessage()]
    assert len(skips) == len(farm.lanes) and any(_ACCOUNT in line for line in skips)
    # The age of the snapshot is recorded with each trim; the oldest is kept in the counters.
    caplog.clear()
    with caplog.at_level("WARNING", logger="tier0_sota.live.execution"):
        lane.margin_snapshot_at = now - timedelta(seconds=41)
        execution._record_regt_trim_snapshot_age(lane, "NVDA", now)
        lane.margin_snapshot_at = now - timedelta(seconds=7)
        execution._record_regt_trim_snapshot_age(lane, "AMD", now)
    assert lane.counters["regt_eod_trim_snapshot_age_max_secs"] == 41
    ages = [r.getMessage() for r in caplog.records]
    assert ages == [
        f"EOD Reg-T trim of NVDA on {_ACCOUNT}: margin snapshot 41 s old",
        f"EOD Reg-T trim of AMD on {_ACCOUNT}: margin snapshot 7 s old",
    ]


# --------------------------------------------------------------------------------------------
# Working orders never total more than the shares the broker shows
#
# The mode that keeps working stops: part of the position is covered by a stop the owner
# placed, the guard is breached, and the ladder sells only the shares no stop covers. A fill,
# in part, of any order on the position lands between two reads of one run. The run reads its
# orders first and the position last, so such a fill shows in the position and not yet in an
# order, and the run can only send less than is uncovered. Every gap between two reads of the
# run is tried, with the free-quantity field absent and present.
# --------------------------------------------------------------------------------------------

_RESIDUAL_READS = ("get_open_position", "get_orders", "get_order_by_id", "get_order_by_client_id")


def _residual(
    root: Path, *, long: bool = True
) -> tuple[FaultInjectingAlpacaSim, execution.Guard, Any, Decimal]:
    """Ten shares in the regular session, five under a stop of the owner's, the price through
    the guard's stop. The mode is reached by its own path: the next print finds the cover
    short and starts the exit of the shares no stop covers."""
    farm, sim = _paper_farm(root, "RTH")
    sim.set_price("NVDA", "100.00")
    sim.open_position("NVDA", 10 if long else -10, "100.00")
    owner_stop = sim.submit_order(
        StopOrderRequest(
            symbol="NVDA",
            qty=5,
            side=OrderSide.SELL if long else OrderSide.BUY,
            stop_price=95.0 if long else 105.0,
            time_in_force=TimeInForce.GTC,
        )
    )
    guards: dict[str, execution.Guard] = {}
    execution.adopt_unmanaged_broker_positions(farm, guards, session="RTH")
    guard = guards["NVDA"]
    # The adoption put a stop of the harness under the other five. It is cancelled from
    # outside, and the price crosses the guard's stop before the cover is put back.
    for stop in tiers._resting_stops(sim, "NVDA"):
        if stop.id != owner_stop.id:
            sim.external_cancel(stop.id)
    breach = Decimal(str(guard.stop)) + Decimal("-0.50" if long else "0.50")
    sim.set_price("NVDA", str(breach))
    return sim, guard, owner_stop, breach


def _residual_run(
    monkeypatch: pytest.MonkeyPatch,
    sim: FaultInjectingAlpacaSim,
    guard: execution.Guard,
    breach: Decimal,
    *,
    after_read: int = 0,
    event: Any = None,
    free_quantity_shown: bool = True,
) -> int:
    """One print for the guard; ``event`` lands right after the run's ``after_read``-th read.

    Returns how many reads the run made. With ``free_quantity_shown`` unset the position is
    shown without its free quantity.
    """
    state = {"reads": 0}

    def counted(real: Any, name: str) -> Any:
        def read(*args: Any, **kwargs: Any) -> Any:
            try:
                answer = real(*args, **kwargs)
                if name == "get_open_position" and not free_quantity_shown:
                    answer = SimpleNamespace(
                        symbol=answer.symbol,
                        qty=answer.qty,
                        side=answer.side,
                        avg_entry_price=answer.avg_entry_price,
                        current_price=answer.current_price,
                    )
                return answer
            finally:
                state["reads"] += 1
                if event is not None and state["reads"] == after_read:
                    event()

        return read

    with monkeypatch.context() as patched:
        for name in _RESIDUAL_READS:
            patched.setattr(sim, name, counted(getattr(sim, name), name))
        guard.last_exit_check = 0.0
        guard.partial_cover_check_mono = 0.0
        guard.on_price(breach, "RTH")
    return state["reads"]


def test_a_run_that_could_not_read_the_open_orders_still_owes_its_exit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """In the mode that keeps working stops the open-order read fails, twice in a row.

    Neither run sends anything: the cover could not be read. The guard still owes its exit
    order, so its next run is an acting run and not a wait on the broker: with the lane at the
    four slots kept for order calls it reads without a slot and the exit order goes out.
    (Before this was noted, the second failed run ended as a completed run that had learned
    nothing, the guard was served as a waiting run, and with no read room it was skipped
    while it had no exit order out for the shares no stop covers.)
    """
    sim, guard, _owner_stop, breach = _residual(tmp_path)
    lane = guard.lane
    # The run that enters the mode: its read of the open orders, the seventh, fails.
    _residual_run(
        monkeypatch,
        sim,
        guard,
        breach,
        after_read=6,
        event=lambda: sim.fail_next("get_orders", 500),
    )
    assert guard.deferred_residual_exit is True and _exit_orders(sim) == []
    assert guard.protection_fault_code == "DEFERRED_STOP_FILLED_COVER_UNKNOWN"
    # The next run fails on the same read, with nothing else new in it.
    sim.fail_next("get_orders", 500)
    before = len(sim.call_log)
    _residual_run(monkeypatch, sim, guard, breach)
    assert sim.call_log[-1].name == "get_orders" and sim.call_log[-1].outcome == "fault:500"
    assert not [call for call in sim.call_log[before:] if call.kind != "read"]
    assert _exit_orders(sim) == [] and guard._ladder_read_class("RTH") == (1, True)
    # At the kept slots the run after it is served all the same, and sends the exit order.
    _spend_to(lane, 4)
    skips = guard.exit_skips
    _residual_run(monkeypatch, sim, guard, breach)
    assert guard.exit_skips == skips and len(_exit_orders(sim)) == 1
    assert lane.counters["exit_read_unslotted_total"] >= 1
    assert _reducing_orders_qty(sim) <= Decimal("10")


def _reducing_orders_qty(sim: FaultInjectingAlpacaSim, symbol: str = "NVDA") -> Decimal:
    """Shares all working orders that reduce the position ask to sell, the owner's included."""
    return sum(
        (
            Decimal(str(order.qty)) - Decimal(str(order.filled_qty or "0"))
            for order in sim.inspect_orders("open", symbol)
            if order.side is OrderSide.SELL
        ),
        Decimal("0"),
    )


def _refused_for_quantity(sim: FaultInjectingAlpacaSim, since: int) -> list[str]:
    return [
        call.name
        for call in sim.call_log[since:]
        if call.kind == "mutating" and str(call.outcome).startswith("error:403")
    ]


@pytest.mark.parametrize("free_quantity_shown", [False, True])
@pytest.mark.parametrize(
    "case",
    [
        "the exit fills in part",
        "the owner's stop fills in part",
        "the owner's stop, first exit",
        "the owner's stop, after a release",
    ],
)
def test_a_fill_between_any_two_reads_never_leaves_more_working_orders_than_shares(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case: str, free_quantity_shown: bool
) -> None:
    """The lead's third and fifth case in the mode that keeps working stops.

    Ten shares, five under the owner's stop, five under the ladder's exit order. Two shares of
    one of the two orders fill between two reads of a run: every gap of the run is tried. In
    the third case the fill of the owner's stop lands in the run that sends the first exit
    order. After that run and after each later one, all working orders that reduce the
    position, the owner's stop included, total no more than the shares the broker shows; no
    order is sent that the broker has to refuse for quantity; and the cover ends complete.

    In the fourth case a limit sell of the owner's holds two of the uncovered shares. The run
    releases it, reads the orders again and the position after them, and sends the rest; the
    fill of the owner's stop lands in that run, in every gap, the two after the release
    included. With free quantity missing, the first fallback is refused. Start counting
    at the retry so every gap around the release is exercised in both cases.
    """

    def scenario(root: Path, after_read: int) -> tuple[int, list[Decimal], list[str], Decimal]:
        sim, guard, owner_stop, breach = _residual(root)
        if case == "the owner's stop, after a release":
            sim.submit_order(
                LimitOrderRequest(
                    symbol="NVDA",
                    qty=2,
                    side=OrderSide.SELL,
                    limit_price=150.0,
                    time_in_force=TimeInForce.DAY,
                )
            )
        if case != "the owner's stop, first exit":
            # The run that starts the exit of the uncovered five and sends its order.
            _residual_run(monkeypatch, sim, guard, breach, free_quantity_shown=free_quantity_shown)
            if case == "the owner's stop, after a release" and not free_quantity_shown:
                assert not _exit_orders(sim) and guard.exit_fallback_size_refused
            else:
                (rung,) = _exit_orders(sim)
                assert _reducing_orders_qty(sim) == tiers._position_qty(sim, "NVDA") == 10
        if case == "the owner's stop, after a release":
            # The guard may release orders that are not stops (its own state; set here).
            guard.deferred_residual_allow_nonstop_release = True
        since = len(sim.call_log)

        def lands() -> None:
            if case == "the exit fills in part":
                sim.fill_partial(_exit_orders(sim)[0].id, 2)
            else:
                sim.fill_partial(owner_stop.id, 2)

        reads = _residual_run(
            monkeypatch,
            sim,
            guard,
            breach,
            after_read=after_read,
            event=lands,
            free_quantity_shown=free_quantity_shown,
        )
        over: list[Decimal] = [_reducing_orders_qty(sim) - tiers._position_qty(sim, "NVDA")]
        for _ in range(3):
            _residual_run(monkeypatch, sim, guard, breach, free_quantity_shown=free_quantity_shown)
            over.append(_reducing_orders_qty(sim) - tiers._position_qty(sim, "NVDA"))
        assert guard.deferred_residual_exit is True  # the mode held throughout
        return reads, over, _refused_for_quantity(sim, since), tiers._position_qty(sim, "NVDA")

    reads, _over, _refused, _held = scenario(tmp_path / "rehearsal", after_read=10_000)
    assert reads >= 4
    if case == "the owner's stop, after a release":
        # The first fallback left no working exit rung to read when free quantity was absent.
        assert reads == (8 if free_quantity_shown else 7)
    for after_read in range(1, reads):
        _reads, over, refused, held = scenario(tmp_path / f"gap{after_read}", after_read)
        assert held == 8, after_read
        # Never more working orders than shares, at any point; none refused for quantity.
        assert max(over) <= 0, (after_read, over)
        assert refused == [], (after_read, refused)
        # And the cover ends complete: what is short after the run is sent by a later one.
        assert over[-1] == 0, (after_read, over)


# ============================================================================================
# Part 9: runs that are about to act, widened
#
# A run is an acting run not only after an order call, a newly ended order, a session change
# or a time the ladder armed. It is one too when the guard is triggered again, asked to
# flatten or starts to keep working stops; when the re-peg rule can fire on what the guard
# already holds; every fifteen seconds while its stop is pending at the broker in the regular
# session; and after a rebuild that learned something the ladder has to act on. The class and
# the acting state are set once when a run starts and only rise within it.
# ============================================================================================


def _at_the_order_call_slots(lane: pf.AlpacaPaperLane) -> None:
    """Use the lane's budget until only the four slots kept for order calls are free."""
    _spend_to(lane, 4)
    assert _used(lane) == lane.rate_budget.max_rpm - 4


def test_a_guard_triggered_again_in_the_same_session_acts_on_its_first_run(
    tmp_path: Path,
) -> None:
    """The first run after a re-trigger is an acting run, with the lane at its last four slots.

    The guard's exit rung rested and was read as working; its runs were waiting runs. The
    guard stood down, the rung was cancelled, and the price comes through the stop again in
    the same session. The run of that print reads without a slot and sends the next rung.
    """
    sim, guard, rung = _working(tmp_path)
    lane = guard.lane
    _run(guard)
    # Before the re-trigger: nothing owed, and a fresh reading of the rung as working.
    assert guard.exit_act_owed(_SESSION) is False and guard.exit_reads_rank(_SESSION) == 3
    assert guard._ladder_read_class(_SESSION) == (3, False)
    guard.triggered = False  # stood down, as the ladder does when the shares are covered again
    sim.external_cancel(rung.id)
    _at_the_order_call_slots(lane)
    skips, submits = guard.exit_skips, len(sim.calls("submit_order"))
    price = Decimal(str(sim.price("NVDA")))
    now = datetime.now(UTC)
    guard.last_exit_check = 0.0
    assert execution.drive_guard_price(
        guard, price, _SESSION, trade_ts=now, source="REST_QUOTE", now_utc=now
    )
    assert guard.triggered is True
    # The run read (without a slot, counted) and sent the next rung on an exit slot.
    assert guard.exit_skips == skips
    assert lane.counters.get("exit_read_unslotted_total", 0) >= 1
    assert len(sim.calls("submit_order")) == submits + 1
    assert len(_exit_orders(sim)) == 2


def test_a_re_peg_due_on_what_the_guard_holds_is_an_acting_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A resting rung, read as working in this session, falls due for its re-peg.

    The read room is used up, so a run of the last class is not served. Fifteen seconds after
    the submit, with the price below the rung's limit, the re-peg rule can fire on what the
    guard holds: that run is an acting run, reads on the reserve and cancels the rung. A run
    granted this way that sends nothing is not granted again for fifteen seconds.
    """
    sim, guard, rung = _working(tmp_path)
    lane = guard.lane
    clock = _Clock()
    monkeypatch.setattr(execution, "time", clock)
    _age_by_the_patched_clock(monkeypatch)
    guard.last_exit_submit_mono = clock.monotonic()
    _run(guard)
    _spend_read_room(lane)
    lower = Decimal(str(rung.limit_price)) - Decimal("2.00")
    sim.set_price("NVDA", str(lower))
    guard.last_price = lower
    # Same session, a fresh working reading, nothing owed: class 3, and no read room.
    assert guard.exit_working_read_session == _SESSION
    assert guard._ladder_read_class(_SESSION) == (3, False)
    assert execution.unused_entry_modify_rpm_headroom(lane) == 0
    cancels = len(sim.calls("cancel_order_by_id"))
    # Younger than fifteen seconds: not due, and the run is not served.
    clock.offset += 10.0
    assert guard._exit_repeg_due_locally(lower, _SESSION, clock.monotonic()) is False
    skips = guard.exit_skips
    _run(guard)
    assert guard.exit_skips == skips + 1 and len(sim.calls("cancel_order_by_id")) == cancels
    # Due: the guard sorts as an acting guard of the first class and its run cancels the rung.
    clock.offset += 6.0
    assert guard._exit_repeg_due_locally(lower, _SESSION, clock.monotonic()) is True
    assert guard.exit_reads_order(_SESSION, clock.monotonic())[:2] == (1, 0)
    _run(guard)
    assert guard.exit_skips == skips + 1
    assert len(sim.calls("cancel_order_by_id")) == cancels + 1 and guard.exit_repeg_count == 1
    assert "exit_read_unslotted_total" not in lane.counters  # the reserve had room

    # The cancel was accepted and the rung still reads as working: held, not due again.
    assert guard._exit_repeg_due_locally(lower, _SESSION, clock.monotonic()) is False


def test_a_run_granted_for_a_re_peg_that_sends_nothing_is_not_granted_again_at_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sim, guard, _rung = _working(tmp_path)
    lane = guard.lane
    clock = _Clock()
    monkeypatch.setattr(execution, "time", clock)
    _run(guard)
    _spend_read_room(lane)
    real = execution._should_cancel_stale_exit_for_repeg
    asked = {"n": 0}

    def due_on_what_is_held_only(*args: Any, **kwargs: Any) -> tuple[bool, str]:
        # The rule fires on what the guard holds, and not on what the run then reads.
        asked["n"] += 1
        return (True, "HELD") if guard._ladder_run_rank == 0 else real(*args, **kwargs)

    monkeypatch.setattr(execution, "_should_cancel_stale_exit_for_repeg", due_on_what_is_held_only)
    skips, calls = guard.exit_skips, len(sim.calls(kind="mutating"))
    _run(guard)  # granted: it reads on the reserve, finds nothing to do and sends nothing
    assert guard.exit_skips == skips and len(sim.calls(kind="mutating")) == calls
    assert guard.exit_repeg_grant_spent_mono > 0.0
    # Not granted again: the next runs are of the last class and are not served.
    for _ in range(3):
        clock.offset += 1.0
        _run(guard)
    assert guard.exit_skips == skips + 3
    # After fifteen seconds it may be granted once more.
    clock.offset += execution.EXIT_REPEG_MIN_AGE_SECS
    _run(guard)
    assert guard.exit_skips == skips + 3


def test_a_rebuild_keeps_an_act_it_learned_of_and_adds_none_otherwise(tmp_path: Path) -> None:
    """The merge at a rebuild: the guard goes on as before unless the rebuild learned something.

    A rebuilt guard starts with the acting flag set, so the flag itself says nothing. What
    counts is what the rebuild's own reads showed that the guard before had not read, and a
    guard that is triggered, asked to flatten or keeping working stops where it was not.
    """
    _sim, guard, _rung = _working(tmp_path)
    _run(guard)
    assert guard.exit_act_owed(_SESSION) is False and guard.exit_reads_rank(_SESSION) == 3
    assert guard.ended_order_reads  # the stop, read as cancelled

    def rebuilt(prev: execution.Guard, ended: dict[str, tuple[str, str]], **changes: Any) -> Any:
        fresh = dataclasses.replace(prev, ended_order_reads=ended, exit_act_due=True, **changes)
        return execution._merge_guard_runtime_state(fresh, prev)

    # A rebuild that learned nothing: the guard goes on waiting, in the last class.
    same = rebuilt(guard, {})
    assert same.exit_act_owed(_SESSION) is False and same.exit_reads_rank(_SESSION) == 3
    # An order the guard already knew as ended is nothing new.
    known = rebuilt(guard, dict(list(guard.ended_order_reads.items())[:1]))
    assert known.exit_act_owed(_SESSION) is False and known.exit_reads_rank(_SESSION) == 3
    # The rebuild's own read showed an order as ended that the guard had not read as ended.
    learned = rebuilt(guard, {"another-order": ("filled", "1")})
    assert learned._ladder_read_class(_SESSION) == (1, True)
    # Triggered, asked to flatten or keeping working stops where the guard before was not.
    for change in ("triggered", "reverse_flatten", "deferred_residual_exit"):
        before = dataclasses.replace(guard, **{change: False})
        merged = rebuilt(before, {}, **{change: True})
        assert merged._ladder_read_class(_SESSION) == (1, True), change
        unchanged = rebuilt(dataclasses.replace(guard, **{change: True}), {}, **{change: True})
        assert unchanged.exit_act_owed(_SESSION) is False, change


_LADDER_STATE_CARRIED = (
    "exit_working_read_mono",
    "exit_working_read_session",
    "exit_last_order_call_mono",
    "exit_last_complete_mono",
    "exit_first_run_mono",
    "exit_skips",
    "exit_skip_streak",
    "exit_act_due",
    "exit_act_at_mono",
    "exit_cancel_accepted",
    "exit_cancel_refused",
    "exit_rungs_seen",
    "exit_repeg_grant_spent_mono",
    "exit_fallback_size_refused",
    "exit_release_unverified",
    "ended_order_reads",
    "ended_reads_session",
)
# State of one run, set when it starts and cleared when it ends: nothing to carry.
_LADDER_STATE_OF_ONE_RUN = (
    "_exit_act_at_rearmed",
    "_exit_act_events",
    "_exit_skip_logged_mono",
    "_ladder_chain_hop",
    "_ladder_read_failed",
    "_ladder_reads",
    "_ladder_repeg_granted",
    "_ladder_run_acting",
    "_ladder_run_rank",
    "_ladder_session",
    "_ladder_timer_run",
    "_in_ladder_fetch",
)


def test_every_field_of_the_ladders_state_is_carried_across_a_rebuild(tmp_path: Path) -> None:
    """Each field the ladder keeps between runs is carried, and no field is left unnamed."""
    named = set(_LADDER_STATE_CARRIED) | set(_LADDER_STATE_OF_ONE_RUN)
    ladder_fields = {
        f.name
        for f in dataclasses.fields(execution.Guard)
        if f.name.startswith(("exit_", "_exit_", "_ladder_", "ended_", "_in_ladder"))
    } - {"exit_repeg_count", "exit_refusal_count"}
    assert ladder_fields <= named, sorted(ladder_fields - named)
    _sim, guard, _rung = _working(tmp_path)
    _run(guard)
    guard.exit_skips, guard.exit_skip_streak = 7, 3
    guard.exit_act_at_mono = time.monotonic() + 5.0
    guard.exit_cancel_accepted["a"] = time.monotonic()
    guard.exit_cancel_refused["b"] = (2, "pending_new")
    guard.exit_repeg_grant_spent_mono = time.monotonic()
    guard.exit_fallback_size_refused = True
    guard.exit_release_unverified = True
    assert guard.exit_rungs_seen and guard.ended_order_reads
    fresh = dataclasses.replace(
        guard,
        ended_order_reads={},
        ended_reads_session="",
        exit_working_read_mono=0.0,
        exit_working_read_session="",
        exit_last_order_call_mono=0.0,
        exit_last_complete_mono=0.0,
        exit_first_run_mono=0.0,
        exit_skips=0,
        exit_skip_streak=0,
        exit_act_due=True,
        exit_act_at_mono=0.0,
        exit_cancel_accepted={},
        exit_cancel_refused={},
        exit_rungs_seen={},
        exit_repeg_grant_spent_mono=0.0,
        exit_fallback_size_refused=False,
        exit_release_unverified=False,
    )
    merged = execution._merge_guard_runtime_state(fresh, guard)
    for name in _LADDER_STATE_CARRIED:
        assert getattr(merged, name) == getattr(guard, name), name


def test_no_site_sets_a_guard_triggered_without_noting_it_for_the_ladder() -> None:
    """Every place a guard becomes triggered, is asked to flatten or starts to keep working
    stops goes through the setter that makes the next ladder run an acting run. The only
    plain assignments left are the setters themselves, the carry of a rebuild and the cold
    recovery of a guard that has no earlier state."""
    source = Path(execution.__file__).read_text(encoding="utf-8")
    plain = {
        flag: len(re.findall(rf"^\s*(?:self|guard)\.{flag} = True$", source, flags=re.MULTILINE))
        for flag in ("triggered", "reverse_flatten", "deferred_residual_exit")
    }
    # One in each setter; for the working stops also the journal payload of a restored guard,
    # the carry in the merge and the cold recovery.
    assert plain == {"triggered": 1, "reverse_flatten": 1, "deferred_residual_exit": 4}


def test_an_acting_run_that_reads_a_working_rung_stays_an_acting_run_to_its_end(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The class of a run is set when it starts and does not fall in the middle of it.

    The mode that keeps working stops, with 120 of the lane's 180 slots in use: read room is
    left, but not the room the last class needs. The ladder's exit order for five shares is
    filled in part and still works, and the owner's stop over the other five is cancelled.
    The run after the ladder's order call is an acting run; it reads its rung as working and
    goes on to read the orders and the position, and sends the order for the five shares that
    no order covers any more, in that same run.
    """
    sim, guard, owner_stop, breach = _residual(tmp_path)
    _residual_run(monkeypatch, sim, guard, breach)
    (rung,) = _exit_orders(sim)
    assert guard.deferred_residual_exit is True
    sim.fill_partial(rung.id, 2)
    sim.external_cancel(owner_stop.id)
    assert tiers._position_qty(sim, "NVDA") == 8 and _reducing_orders_qty(sim) == 3
    lane = guard.lane
    while _used(lane) < 120:
        assert lane.rate_budget.try_consume(time.time(), is_exit=False)
    last_class_line = (
        execution.effective_passive_entry_repeg_min_headroom_rpm(lane)
        + execution.EXIT_LADDER_LAST_RANK_SHARE_SLOTS
    )
    assert 0 < execution.unused_entry_modify_rpm_headroom(lane) < last_class_line
    # The run after the order call: an acting run of the first class.
    assert guard._ladder_read_class("RTH") == (1, True)
    skips = guard.exit_skips
    _residual_run(monkeypatch, sim, guard, breach)
    assert guard.exit_skips == skips
    first, second = _exit_orders(sim)
    assert first.id == rung.id and int(Decimal(str(second.qty))) == 5
    assert _reducing_orders_qty(sim) == tiers._position_qty(sim, "NVDA") == 8
    assert "exit_read_unslotted_total" not in lane.counters


def test_two_unaccepted_exit_orders_are_cancelled_when_due_with_the_lane_at_its_last_four_slots(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Two guards on one lane each wait on an exit order the broker has not accepted.

    The lane has 176 of its 180 slots in use: no read slot, no reserve read, the four slots
    kept for order calls. The waiting runs are not served. Fifteen seconds after its submit
    each guard's run is an acting run: it reads without a slot, counted, and sends the cancel
    of its stuck order on an exit slot.
    """
    _farm, sim, guards = _adopted(tmp_path, ("NVDA", "AMD"))
    lane = guards["NVDA"].lane
    clock = _Clock()
    monkeypatch.setattr(execution, "time", clock)
    _age_by_the_patched_clock(monkeypatch)
    for guard in guards.values():
        _trigger(guard, sim)
        _run(guard)  # the submit
        (rung,) = _exit_orders(sim, guard.symbol)
        sim._orders[rung.id].status = "pending_new"  # submitted, not accepted
        clock.offset += 1.0
        _run(guard)  # reads it as not accepted: the guard waits
        assert guard._ladder_read_class(_SESSION) == (3, False)
    _at_the_order_call_slots(lane)
    cancelled: dict[str, int] = {}
    reads_before: dict[int, int] = {}
    for second in range(1, 20):
        clock.offset += 1.0
        reads_before[second] = len(sim.calls(kind="read"))
        for guard in guards.values():
            before = len(sim.calls("cancel_order_by_id"))
            guard.last_exit_check = 0.0
            execution.advance_guard_exit(guard, _SESSION)
            if len(sim.calls("cancel_order_by_id")) > before:
                cancelled.setdefault(guard.symbol, second)
        if len(cancelled) == 2:
            break
    # The second guard's order was submitted two seconds after the first one's; the loop
    # starts two seconds after that.
    first, second_guard = list(guards)
    assert cancelled == {first: 13, second_guard: 14}
    # Nothing was read before the first acting run.
    assert reads_before[13] == reads_before[1]
    assert lane.counters["exit_read_unslotted_total"] >= 2
    assert "exit_read_unslotted_cap_refused_total" not in lane.counters


def test_a_stop_pending_at_the_broker_in_the_regular_session_is_read_every_fifteen_seconds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The ladder waits while its stop is pending replace in the regular session.

    The wait has no end the process knows, and with no read room for the last class the
    waiting runs are not served. Every fifteen seconds one run is an acting run and reads on
    the reserve; the one after the broker has finished with the stop cancels it.
    """
    assert execution.EXIT_PENDING_REPLACE_DUE_SECS == 15.0
    _farm, sim, guards = _adopted(tmp_path)
    guard = guards["NVDA"]
    lane = guard.lane
    (stop,) = tiers._resting_stops(sim, "NVDA")
    clock = _Clock()
    monkeypatch.setattr(execution, "time", clock)
    sim._orders[stop.id].status = "pending_replace"
    guard._set_triggered()
    _, sched = execution.engine.select_pooled_trailing_schedule(guard.natr)
    profile = execution.engine.get_session_protection_profile("RTH", sched)
    price = Decimal(str(stop.stop_price)) - Decimal("0.50")

    def run() -> bool:
        """One run in the regular session; whether it read anything."""
        before = len(sim.call_log)
        guard._run_exit_ladder(
            price, "RTH", profile=profile, force_exit=False, now_utc=datetime.now(UTC)
        )
        return len(sim.call_log) > before

    assert run() is True  # the first run of the session: it reads the stop as pending
    assert run() is True  # and the run after it learns nothing new: the guard waits
    assert guard._ladder_read_class("RTH") == (3, False)
    _starve_above_share(lane, 0)
    cancels = len(sim.calls("cancel_order_by_id"))
    read_at: list[int] = []
    for second in range(1, 33):
        clock.offset += 1.0
        if second == 20:
            sim._orders[stop.id].status = "new"  # the broker has finished with the stop
        if run():
            read_at.append(second)
        if len(sim.calls("cancel_order_by_id")) > cancels:
            break
    # An acting run at fifteen seconds (still pending), and the next at thirty: it reads the
    # stop as working again and cancels it.
    assert read_at == [15, 30]
    assert len(sim.calls("cancel_order_by_id")) == cancels + 1
    assert "exit_read_unslotted_total" not in lane.counters


@pytest.mark.parametrize(
    ("setter", "flag"),
    [
        ("_set_triggered", "triggered"),
        ("_set_reverse_flatten", "reverse_flatten"),
        ("_set_deferred_residual_exit", "deferred_residual_exit"),
    ],
)
def test_a_change_of_what_the_ladder_is_asked_to_do_makes_its_next_run_an_acting_run(
    tmp_path: Path, setter: str, flag: str
) -> None:
    """Triggered, asked to flatten, or starting to keep working stops: once, on the change."""
    _sim, guard, _rung = _working(tmp_path)
    _run(guard)
    setattr(guard, flag, False)
    assert guard._ladder_read_class(_SESSION) == (3, False)
    getattr(guard, setter)()
    assert getattr(guard, flag) is True
    assert guard._ladder_read_class(_SESSION) == (1, True)
    # Set again while it is already set: nothing has changed, and nothing is owed for it.
    guard.exit_act_due = False
    getattr(guard, setter)()
    assert guard.exit_act_owed(_SESSION) is False


# ============================================================================================
# Part 10: the regime flip of a scan whose rebuild is deferred
# ============================================================================================


@pytest.mark.parametrize(
    ("goes_stale", "raises_first"),
    [(False, False), (True, False), (True, True)],
    ids=["rebuilt later", "stale first", "stale first after a try that raised"],
)
def test_the_regime_flip_of_a_new_scan_is_applied_on_its_first_tick_though_its_rebuild_waits(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    goes_stale: bool,
    raises_first: bool,
) -> None:
    """A new scan flips the regime while a lane has no room for the scan's account refresh.

    The rebuild is deferred, and the flip is applied all the same on the scan's first tick,
    to the guards as they stand: the long guard is asked to flatten. When the rebuild runs
    later the same generation is not counted a second time for that guard. And if the scan
    goes stale before its rebuild ever runs, the flatten was still asked for. In the third
    case the policy raises on the scan's first tick: the next tick finishes it, though the
    rebuild still waits.
    """
    real_should_flatten = execution.guard_should_flatten_for_flip
    raised = {"left": 0, "times": 0}

    def should_flatten(guard: execution.Guard, **kwargs: Any) -> bool:
        if raised["left"]:
            raised["left"] -= 1
            raised["times"] += 1
            raise RuntimeError("scripted: the flip policy fails once")
        return real_should_flatten(guard, **kwargs)

    monkeypatch.setattr(execution, "guard_should_flatten_for_flip", should_flatten)
    sims = _resting_sims()
    sims[_ACCOUNT].open_position("AMD", 10, "50.00")
    short = _LANES[2]
    seen: dict[str, Any] = {}
    scan_path = tmp_path / "manifests" / tiers._SCAN_MANIFEST
    age = timedelta(seconds=88.5 if goes_stale else 0.0)

    def flipping_scan(ctx: SimpleNamespace) -> None:
        guard = ctx.guards["AMD"]
        assert guard.side == "LONG" and guard.reverse_flatten is False
        seen["generations_before"] = guard.regime_flip_generations
        _starve_to(ctx.farm.lanes[short], execution.REBUILD_READS_ACCOUNT_REFRESH - 1)
        doc = tiers._scan_with_one_mover("PRE_MARKET", "SHORT", now_utc=datetime.now(UTC) - age)[0]
        assert doc["macro_regime"]["regime"] == -1
        scan_path.write_text(json.dumps(doc), encoding="utf-8")
        seen["account_reads"] = len(sims[_ACCOUNT].calls("get_account"))
        raised["left"] = int(raises_first)  # armed here: it is this scan's first tick that fails

    def first_tick_done(ctx: SimpleNamespace) -> None:
        guard = ctx.guards["AMD"]
        seen["deferred"] = ctx.farm.lanes[short].counters.get("rebuild_deferred_total", 0)
        seen["flatten_while_deferred"] = guard.reverse_flatten
        seen["flip_flatten"] = guard.regime_flip_flatten
        seen["generations_first_tick"] = guard.regime_flip_generations
        seen["not_rebuilt_yet"] = len(sims[_ACCOUNT].calls("get_account")) == seen["account_reads"]

    def still_deferred(ctx: SimpleNamespace) -> None:
        seen["generations_later"] = ctx.guards["AMD"].regime_flip_generations
        # A long position appears that only the scan's rebuild will adopt (no pass is due).
        sims[_ACCOUNT].open_position("TSLA", 5, "100.00")
        if goes_stale:
            time.sleep(1.6)  # the scan passes ninety seconds with its rebuild still waiting
        else:
            _fresh_budget(ctx.farm.lanes[short])

    def room_is_back(ctx: SimpleNamespace) -> None:
        # In the stale case too the short lane has its read room again, one tick later: from
        # here it is the age of the scan alone that keeps its rebuild from running.
        _fresh_budget(ctx.farm.lanes[short])

    def at_the_end(ctx: SimpleNamespace) -> None:
        seen["generations_end"] = ctx.guards["AMD"].regime_flip_generations

    with caplog.at_level("WARNING", logger="tier0_sota.live.execution"):
        run = _supervise(
            tmp_path,
            sims,
            {
                3: flipping_scan,
                5: first_tick_done,  # two ticks on: the one that raised has had its next try
                6: still_deferred,
                7: room_is_back,
                9: at_the_end,
            },
            ticks=10,
            cadence=3600.0,
        )
    # The scan's own rebuild says so when it runs after a wait. (An account refresh alone
    # does not show it: the flatten's own ledger change has a rebuild too.)
    seen["rebuilt"] = any("scan_generation_deferred" in r.getMessage() for r in caplog.records)
    assert seen["deferred"] >= 1 and seen["not_rebuilt_yet"] is True
    assert seen["flatten_while_deferred"] is True and seen["flip_flatten"] is True
    first = seen["generations_before"] + 1
    assert seen["generations_first_tick"] == seen["generations_later"] == first
    assert seen["rebuilt"] is not goes_stale and raised["times"] == int(raises_first)
    # After the rebuild of the same generation the guard was not counted again.
    assert seen["generations_end"] == first
    assert run.ctx.guards["AMD"].reverse_flatten is True
    # The guard that rebuild adopted is reached by the same generation, once: it is asked to
    # flatten too. A scan gone stale is applied to no guard that comes later.
    adopted = run.ctx.guards.get("TSLA")
    if goes_stale:
        assert adopted is None or (adopted.reverse_flatten, adopted.regime_flip_generations) == (
            False,
            0,
        )
    else:
        assert adopted is not None
        assert adopted.reverse_flatten is True and adopted.regime_flip_generations == 1


def test_the_flip_of_a_deferred_scan_reaches_a_position_the_pass_adopts_while_it_waits(
    tmp_path: Path,
) -> None:
    """The owner buys a position just before a scan arrives that flips the regime.

    The scan's rebuild has no room on one lane and waits, and its flip reaches the guards as
    they stand on its first tick. A coverage pass (a fill event asks for it) then adopts the
    owner's position while the rebuild still waits, and the scan goes stale before its rebuild
    ever runs. The adopted position is asked to flatten all the same, once: on main the
    scan's rebuild adopted it before the flip was applied.

    (With the flip applied on the first deferred tick only, the position the pass adopted a
    tick later was never reached by that generation.)
    """
    sims = _resting_sims()
    sims[_ACCOUNT].open_position("AMD", 10, "50.00")
    short = _LANES[2]
    seen: dict[str, Any] = {}
    scan_path = tmp_path / "manifests" / tiers._SCAN_MANIFEST

    def flipping_scan(ctx: SimpleNamespace) -> None:
        sims[_ACCOUNT].open_position("TSLA", 5, "100.00")
        _starve_to(ctx.farm.lanes[short], execution.REBUILD_READS_ACCOUNT_REFRESH - 1)
        doc = tiers._scan_with_one_mover(
            "PRE_MARKET", "SHORT", now_utc=datetime.now(UTC) - timedelta(seconds=88.0)
        )[0]
        assert doc["macro_regime"]["regime"] == -1
        scan_path.write_text(json.dumps(doc), encoding="utf-8")

    def a_pass_is_asked_for(ctx: SimpleNamespace) -> None:
        # The scan's first tick is behind us: the guard that stood was reached, the owner's
        # position has no guard yet, and the rebuild waits.
        seen["first_tick"] = (ctx.guards["AMD"].reverse_flatten, "TSLA" in ctx.guards)
        seen["deferred"] = ctx.farm.lanes[short].counters.get("rebuild_deferred_total", 0)
        order = SimpleNamespace(id="some-order", symbol="XYZ", side="buy", status="filled")
        update = SimpleNamespace(event="fill", order=order, timestamp=datetime.now(UTC))
        asyncio.run(ctx.drive.trade_updates.handler(update))

    def adopted(ctx: SimpleNamespace) -> None:
        seen["adopted_while_deferred"] = "TSLA" in ctx.guards
        time.sleep(2.1)  # the scan passes ninety seconds with its rebuild still waiting

    run = _supervise(
        tmp_path,
        sims,
        {3: flipping_scan, 4: a_pass_is_asked_for, 6: adopted},
        ticks=9,
        cadence=3600.0,
        trade_updates=True,
    )
    assert seen == {"first_tick": (True, False), "deferred": 1, "adopted_while_deferred": True}
    late = run.ctx.guards["TSLA"]
    assert (late.reverse_flatten, late.regime_flip_generations) == (True, 1)
    first = run.ctx.guards["AMD"]
    assert first.reverse_flatten is True and first.regime_flip_generations == 1


def test_a_flip_that_raises_on_one_guard_reaches_it_on_the_next_try_and_no_other_twice(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The policy of a scan generation raises on the second of three guards.

    The first guard is marked as reached, the second and third are not. The next try of the
    same generation reaches the second and the third and leaves the first alone: every guard
    has the generation counted once.
    """
    _farm, _sim, guards = _adopted(tmp_path, ("AAA", "BBB", "CCC"))
    first, second, third = list(guards.values())
    failing = {"on": second.symbol}

    def should_flatten(guard: execution.Guard, **_kwargs: Any) -> bool:
        if guard.symbol == failing["on"]:
            raise RuntimeError("scripted: the policy fails on this guard")
        return True

    monkeypatch.setattr(execution, "guard_should_flatten_for_flip", should_flatten)
    reached: set[str] = set()

    def apply() -> None:
        execution.apply_regime_flip_policy(
            guards,
            market_regime=-1,
            rows={},
            session=_SESSION,
            generation_utc=datetime.now(UTC),
            already_applied=reached,
        )

    with pytest.raises(RuntimeError, match="scripted"):
        apply()
    assert reached == {first.client_id}
    assert (first.reverse_flatten, second.reverse_flatten, third.reverse_flatten) == (
        True,
        False,
        False,
    )
    failing["on"] = ""
    apply()
    assert reached == {first.client_id, second.client_id, third.client_id}
    assert [guard.regime_flip_generations for guard in guards.values()] == [1, 1, 1]
    assert all(guard.reverse_flatten for guard in guards.values())


# ============================================================================================
# Part 11: a rebuild that fails before it reads
# ============================================================================================


@pytest.mark.parametrize("path", ["ledger change", "new scan"])
def test_a_rebuild_that_cannot_open_the_runner_database_takes_no_slot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, path: str
) -> None:
    """The runner database cannot be opened, on every tick, while a rebuild is owed.

    The rebuild takes its read slots only after the database has opened, so each failed try
    takes none: the lanes' budgets move only by what was really read. The coverage pass goes
    on reading on every tick, and a stop cancelled from outside meanwhile is put back by it.
    (The hold after a failed rebuild and its interval are set to nothing here, so that the
    rebuild after a ledger change is tried on every tick like the one for a new scan.)
    """
    sims = _resting_sims()
    sim = sims[_ACCOUNT]
    sim.open_position("AMD", 10, "50.00")
    marks: dict[str, dict[str, int]] = {}
    used: dict[str, dict[str, int]] = {}
    seen: dict[str, Any] = {}
    failing = {"on": False, "tries": 0}
    real_open = execution.open_bounded_duckdb

    def open_database(database: Any, *args: Any, **kwargs: Any) -> Any:
        if failing["on"] and Path(database).name == "paper_farm_runner.duckdb":
            failing["tries"] += 1
            raise RuntimeError("scripted: the runner database cannot be opened")
        return real_open(database, *args, **kwargs)

    monkeypatch.setattr(execution, "open_bounded_duckdb", open_database)
    monkeypatch.setattr(execution, "LEDGER_REBUILD_FAILURE_HOLD_SECS", 0.0)
    monkeypatch.setattr(execution, "LEDGER_REBUILD_MIN_INTERVAL_SECS", 0.0)

    def budgets(ctx: SimpleNamespace, name: str) -> None:
        used[name] = {acct: _used(lane) for acct, lane in ctx.farm.lanes.items()}

    def breaks(ctx: SimpleNamespace) -> None:
        failing["on"] = True
        if path == "ledger change":
            _record_a_fill(ctx)
        else:
            doc = tiers._scan_with_one_mover("PRE_MARKET", "LONG")[0]
            (tmp_path / "manifests" / tiers._SCAN_MANIFEST).write_text(
                json.dumps(doc), encoding="utf-8"
            )
        _marker(sims, marks, "from")(ctx)
        budgets(ctx, "from")

    def stop_cancelled(_ctx: SimpleNamespace) -> None:
        (stop,) = tiers._resting_stops(sim, "AMD")
        sim.external_cancel(stop.id)
        seen["tries_by_then"] = failing["tries"]

    def after(ctx: SimpleNamespace) -> None:
        _marker(sims, marks, "to")(ctx)
        budgets(ctx, "to")
        seen["cover"] = tiers._stop_cover_qty(sim, "AMD")

    _supervise(tmp_path, sims, {3: breaks, 5: stop_cancelled, 7: after}, ticks=8)
    # The rebuild was tried on every tick and failed before it read.
    assert seen["tries_by_then"] >= 2 and failing["tries"] >= 4
    for acct, each in sims.items():
        calls = each.call_log[marks["from"][acct] : marks["to"][acct]]
        names = [call.name for call in calls if call.kind == "read"]
        # Only the coverage pass read: its pair on each of the four ticks, no account refresh.
        assert "get_account" not in names, (acct, names)
        assert names.count("get_all_positions") == 4, (acct, names)
        # No slot went without a call: the budget moved by no more than the calls made (on
        # a lane with nothing held, by exactly the pass's four pairs).
        assert used["to"][acct] - used["from"][acct] <= len(calls), acct
        if acct != _ACCOUNT:
            assert used["to"][acct] - used["from"][acct] == len(calls) == 8, acct
    assert seen["cover"] == 10  # the pass put the stop back


def test_the_pass_rebuild_that_cannot_open_the_runner_database_takes_no_slot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The same for the rebuild the coverage pass asks for, with a lane out of read slots.

    A position appears without a guard, so every pass asks for its rebuild, and the runner
    database cannot be opened. Each failed try takes no slot, on the read room or on the
    reserve, and is not counted as a rebuild. When the database opens again the position is
    adopted.
    """
    sims = _resting_sims()
    other = _LANES[1]
    marks: dict[str, dict[str, int]] = {}
    used: dict[str, dict[str, int]] = {}
    seen: dict[str, Any] = {}
    failing = {"on": False, "tries": 0}
    real_open = execution.open_bounded_duckdb

    def open_database(database: Any, *args: Any, **kwargs: Any) -> Any:
        if failing["on"] and Path(database).name == "paper_farm_runner.duckdb":
            failing["tries"] += 1
            raise RuntimeError("scripted: the runner database cannot be opened")
        return real_open(database, *args, **kwargs)

    monkeypatch.setattr(execution, "open_bounded_duckdb", open_database)

    def appears(ctx: SimpleNamespace) -> None:
        failing["on"] = True
        sims[other].open_position("AMD", 10, "50.00")
        # This lane has no read slot: a rebuild that started would read on its reserve.
        _spend_read_room(ctx.farm.lanes[_ACCOUNT])
        _marker(sims, marks, "from")(ctx)
        used["from"] = {acct: _used(lane) for acct, lane in ctx.farm.lanes.items()}

    def after(ctx: SimpleNamespace) -> None:
        _marker(sims, marks, "to")(ctx)
        used["to"] = {acct: _used(lane) for acct, lane in ctx.farm.lanes.items()}
        seen["reserve"] = {
            acct: lane.counters.get("rebuild_reserve_reads_total", 0)
            for acct, lane in ctx.farm.lanes.items()
        }
        seen["counted"] = ctx.farm.lanes[other].counters.get("pass_rebuild_unmanaged_total", 0)
        seen["guarded"] = "AMD" in ctx.guards
        failing["on"] = False

    run = _supervise(tmp_path, sims, {3: appears, 7: after}, ticks=10)
    assert failing["tries"] >= 3 and seen["guarded"] is False
    for acct, each in sims.items():
        calls = each.call_log[marks["from"][acct] : marks["to"][acct]]
        # No slot went without a call, and nothing was read on the reserve for a rebuild.
        assert used["to"][acct] - used["from"][acct] <= len(calls), acct
    assert seen["reserve"] == dict.fromkeys(_LANES, 0) and seen["counted"] == 0
    # The database opens again: the position is adopted and has its stop, by a pass rebuild
    # that is counted now that it ran (main has no such rebuild, nor its counter).
    assert "AMD" in run.ctx.guards and tiers._stop_cover_qty(sims[other], "AMD") == 10
    assert run.ctx.farm.lanes[other].counters.get("pass_rebuild_unmanaged_total", 0) >= 1


# ============================================================================================
# Part 12: a ratchet replace of the broker stop that gets no slot
# ============================================================================================


def test_a_ratchet_replace_that_gets_no_slot_is_counted_and_its_wait_is_logged(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """The one place this build can be slower than main on a stop, made visible.

    On a paper lane the replace that ratchets the broker stop takes a read-room slot. With
    none free the stop at the broker stays where it is and the next print tries again. Each
    refusal is counted on the lane, the longest wait is kept, and the log says when a wait
    starts and how long it was when the replace goes out.
    """
    farm, sim = _paper_farm(tmp_path, "RTH")
    sim.open_position("NVDA", 10, "100.00")
    guards: dict[str, execution.Guard] = {}
    execution.adopt_unmanaged_broker_positions(farm, guards, session="RTH")
    tiers._cover(farm, guards, "RTH")
    guard = guards["NVDA"]
    lane = guard.lane
    clock = _Clock()
    monkeypatch.setattr(execution, "time", clock)

    def print_at(price: str) -> None:
        sim.set_price("NVDA", price)
        now = datetime.now(UTC)
        guard.last_stop_replace_mono = 0.0  # the lane's cadence between replaces is not the point
        execution.drive_guard_price(
            guard, Decimal(price), "RTH", trade_ts=now, source="REST_QUOTE", now_utc=now
        )

    _spend_read_room(lane)
    with caplog.at_level("WARNING", logger="tier0_sota.live.execution"):
        print_at("101")
        clock.offset += 4.0
        print_at("102")
        clock.offset += 3.0
        assert len(sim.calls("replace_order_by_id")) == 0
        assert lane.counters["stop_ratchet_deferred_total"] == 2
        assert 4000 <= lane.counters["stop_ratchet_deferred_longest_ms"] < 4100
        assert guard.stop_ratchet_deferrals == 2 and guard.stop_ratchet_deferred_since_mono > 0.0
        # The by-ID check and PATCH each take a slot from the modify pool.
        _set_used(lane, _used(lane) - 2)
        before = _used(lane)
        print_at("103")
    assert _used(lane) == before + 2
    assert len(sim.calls("replace_order_by_id")) == 1
    assert lane.counters["stop_ratchet_deferred_total"] == 2
    assert 7000 <= lane.counters["stop_ratchet_deferred_longest_ms"] < 7100
    assert guard.stop_ratchet_deferred_since_mono == 0.0 and guard.stop_ratchet_deferrals == 0
    lines = [r.getMessage() for r in caplog.records if "stop_ratchet_deferred" in r.getMessage()]
    assert len(lines) == 2  # the start of the wait, and its end
    assert "got no slot" in lines[0] and "ALPACA_PA1 NVDA" in lines[0]
    assert "went out after waiting 7.0 s" in lines[1] and "(2 refusals)" in lines[1]
    # A wait still going on is carried across a rebuild of the same lifecycle.
    guard.stop_ratchet_deferred_since_mono, guard.stop_ratchet_deferrals = 5.0, 3
    fresh = dataclasses.replace(
        guard, stop_ratchet_deferred_since_mono=0.0, stop_ratchet_deferrals=0
    )
    rebuilt = execution._merge_guard_runtime_state(fresh, guard)
    assert (rebuilt.stop_ratchet_deferred_since_mono, rebuilt.stop_ratchet_deferrals) == (5.0, 3)


# ============================================================================================
# Part 13: the worst minute of reads sent without a slot
#
# Three guards on one lane are breached in the same second while the lane has no read slot.
# The figures are test figures: the fake broker, budgets of 180, the stop cancels applied at
# once. They are asserted as measured, so that a change of the rules shows here.
#
# Above the read room a full lane has 38 calls in the minute: the reserve of 18 and the 20
# reads without a slot. A guard going from its trigger to its exit order costs 9 of them: 7
# reads (2 in its first run, 5 in its second) and 2 order calls. Three guards cost 27 and four
# cost 36: they fit. A fifth does not, nor a fourth beside a rebuild that reads on the same
# reserve: such a guard cancels its stop and is refused at the cap, with no stop and no exit
# order out, until the lane's earlier calls leave the window. (The cap was 16 until the
# trading lead ruled 20: at 16 the third of three guards waited four seconds at the cap on a
# lane whose earlier calls age out, where main does not.)
# ============================================================================================


def _breached_in_one_second(
    root: Path,
    monkeypatch: pytest.MonkeyPatch,
    free_at_start: Literal["the reserve", "the order-call slots"],
    *,
    adoption_elsewhere: bool,
    budget: int = 180,
    cap: int | None = None,
    needs_order_slot: bool = False,
    how_many: int = 3,
    ageing: bool = False,
    releases: int = 0,
) -> SimpleNamespace:
    """Sixty seconds from the second three stops on one lane are breached.

    For the whole minute the lane has only ``free_at_start`` left of its budget: the reserve
    (the read room is used up: 162 of 180 in use), or the four slots kept for order calls (176
    of 180). The coverage pass runs every two seconds. With ``adoption_elsewhere`` a position
    appears without a guard on another lane in the same second, and the pass's rebuild reads
    this lane's position list and the pair of its stop check on this lane's reserve.

    ``budget``, ``cap`` and ``needs_order_slot`` are for the forms measured beside the build
    (their defaults are the build): another budget, another cap on the reads without a slot,
    and the check of an exit slot before a read goes out without one.

    ``how_many`` is the number of guards breached in that second. With ``ageing`` the lane's
    earlier calls are spread over the minute before and leave the window one by one, so that
    slots come free before the minute ends; without it they were all made at its start.

    For the last ``releases`` guards a limit sell of the owner's holds two of the ten shares
    (the stop covers the other eight): the run that sends the exit order first cancels that
    order and reads the position again.
    """
    symbols = ("AAA", "BBB", "CCC", "DDD", "EEE")[:how_many]
    if releases:
        farm, sim = _paper_farm(root)
        for symbol in symbols:
            sim.open_position(symbol, 10, "100.00")
        for symbol in symbols[how_many - releases :]:
            sim.submit_order(
                LimitOrderRequest(
                    symbol=symbol,
                    qty=2,
                    side=OrderSide.SELL,
                    limit_price=150.0,
                    time_in_force=TimeInForce.DAY,
                    extended_hours=True,
                )
            )
        guards = {}
        execution.adopt_unmanaged_broker_positions(farm, guards, session=_SESSION)
        tiers._cover(farm, guards, _SESSION)
        assert set(guards) == set(symbols)
    else:
        farm, sim, guards = _adopted(root, symbols)
    other_lane = _LANES[1]
    for each in farm.lanes.values():
        each.rate_budget = risk.ProtectiveExitRateBudget(budget)
    if cap is not None:
        monkeypatch.setattr(execution, "EXIT_UNSLOTTED_READS_MAX_PER_MINUTE", cap)
    monkeypatch.setattr(execution, "EXIT_UNSLOTTED_READ_NEEDS_ORDER_SLOT", needs_order_slot)
    lane = farm.lanes[_ACCOUNT]
    read_room = lane.rate_budget.max_rpm - lane.rate_budget.exit_reserve_rpm
    used_at_start = read_room if free_at_start == "the reserve" else lane.rate_budget.max_rpm - 4
    clock = _Clock()
    monkeypatch.setattr(execution, "time", clock)
    if ageing:
        start = clock.time()
        # Real ages: each slot taken through the budget's own method, in time order.
        for i in range(used_at_start):
            assert lane.rate_budget.try_consume(
                start - 60.0 + (i + 1) * 60.0 / used_at_start, is_exit=i >= read_room
            )
    while _used(lane, clock.time()) < used_at_start:
        on_reserve = _used(lane, clock.time()) >= read_room
        assert lane.rate_budget.try_consume(clock.time(), is_exit=on_reserve)
    by_guard = {
        symbol: {"reads": 0, "without a slot": 0, "order calls": 0, "exit order in second": -1}
        for symbol in symbols
    }
    stop_cancelled_in_second = dict.fromkeys(symbols, -1)
    refused_with_no_stop_and_no_exit_order = dict.fromkeys(symbols, 0)
    no_order_slot_with_no_stop_and_no_exit_order = dict.fromkeys(symbols, 0)
    first_runs: dict[str, tuple[int, int]] = {}
    pending: set[str] = set()
    busiest_minute = 0
    reserve_before = lane.counters.get("rebuild_reserve_reads_total", 0)
    # What the broker is sent, counted at the fake broker and not from the budget: the lane's
    # earlier calls still inside the sixty seconds, and every call received since the breach.
    earlier_calls = list(lane.rate_budget._timestamps)
    calls_at_the_breach = len(sim.call_log)
    sent_by_second: list[int] = []
    # Why a run of the ladder ended before it was done, as the ladder itself says it.
    ended_for: list[str] = []
    note_skip = execution.Guard._note_exit_skip

    def noted_skip(guard: execution.Guard, what: str) -> None:
        ended_for.append(what)
        note_skip(guard, what)

    monkeypatch.setattr(execution.Guard, "_note_exit_skip", noted_skip)
    for second in range(60):
        clock.offset += 1.0
        now_s = clock.time()
        if second == 0 and adoption_elsewhere:
            farm.lanes[other_lane].trading_client.open_position("FFF", 5, "100.00")
            pending.add(f"{other_lane}:FFF")
        if second % 2 == 0:
            for acct, each in farm.lanes.items():
                execution._read_lane_broker_snapshot_pair(acct, each, now_s)
            if pending and execution._take_pass_rebuild_slots(
                farm, set(pending), lambda _lane, _counter, _why: None
            ):
                pending.clear()
                # The rebuild's position list has its slot; the stop check's pair is read.
                execution._read_broker_snapshots(farm, now_s, reserve_when_short=True)
        for symbol in symbols:
            guard = guards[symbol]
            reads, order_calls = sim.read_call_count, sim.mutating_call_count
            without_slot = lane.counters.get("exit_read_unslotted_total", 0)
            at_the_cap = lane.counters.get("exit_read_unslotted_cap_refused_total", 0)
            row = by_guard[symbol]
            bare = stop_cancelled_in_second[symbol] >= 0 and row["exit order in second"] < 0
            ended_for.clear()
            if second == 0:
                _trigger(guard, sim)
            else:
                guard.last_exit_check = 0.0
                execution.advance_guard_exit(guard, _SESSION)
            row["reads"] += sim.read_call_count - reads
            row["order calls"] += sim.mutating_call_count - order_calls
            row["without a slot"] += lane.counters.get("exit_read_unslotted_total", 0) - (
                without_slot
            )
            first_runs.setdefault(
                symbol, (sim.read_call_count - reads, sim.mutating_call_count - order_calls)
            )
            if bare and lane.counters.get("exit_read_unslotted_cap_refused_total", 0) > at_the_cap:
                refused_with_no_stop_and_no_exit_order[symbol] += 1
            elif bare and ended_for:
                # Not at the cap: the only other way such a run ends is its order call.
                # (With an order that holds its shares the run can end one order call
                # earlier, at the cancel of that order.)
                assert ended_for in (
                    ["the submit of its exit order"],
                    ["the cancel of an order that holds the shares"] * bool(releases),
                ), (second, symbol, ended_for)
                no_order_slot_with_no_stop_and_no_exit_order[symbol] += 1
            if stop_cancelled_in_second[symbol] < 0 and not tiers._resting_stops(sim, symbol):
                stop_cancelled_in_second[symbol] = second
            if row["exit order in second"] < 0 and _exit_orders(sim, symbol):
                row["exit order in second"] = second
        # The account's calls in the last sixty seconds: every call took a slot of the
        # budget or is one of the reads sent without one.
        without_slot_stamps = lane.__dict__.get("_exit_unslotted_stamps", ())
        busiest_minute = max(
            busiest_minute,
            _used(lane, clock.time())
            + sum(1 for stamp in without_slot_stamps if stamp > clock.time() - 60.0),
        )
        sent_by_second.append(
            sum(1 for stamp in earlier_calls if stamp > clock.time() - 60.0)
            + len(sim.call_log)
            - calls_at_the_breach
        )

    def seconds_with_neither(symbol: str) -> int:
        """From the second of the stop cancel to the second of the exit order, or to the
        end of the minute if none went out."""
        cancelled = stop_cancelled_in_second[symbol]
        exit_second = by_guard[symbol]["exit order in second"]
        return (exit_second if exit_second >= 0 else 60) - cancelled

    return SimpleNamespace(
        with_neither=[seconds_with_neither(symbol) for symbol in symbols],
        no_order_slot_with_no_stop_and_no_exit_order=list(
            no_order_slot_with_no_stop_and_no_exit_order.values()
        ),
        sent_in_the_busiest_minute=max(sent_by_second),
        sent_when_each_exit_order_was_out=[
            sent_by_second[row["exit order in second"]] if row["exit order in second"] >= 0 else -1
            for row in by_guard.values()
        ],
        by_guard={symbol: tuple(row.values()) for symbol, row in by_guard.items()},
        exit_order_seconds=[row["exit order in second"] for row in by_guard.values()],
        stop_cancel_seconds=list(stop_cancelled_in_second.values()),
        refused_with_no_stop_and_no_exit_order=list(
            refused_with_no_stop_and_no_exit_order.values()
        ),
        first_runs=first_runs,
        without_a_slot=lane.counters.get("exit_read_unslotted_total", 0),
        refused_at_the_cap=lane.counters.get("exit_read_unslotted_cap_refused_total", 0),
        no_order_slot=lane.counters.get("exit_read_unslotted_no_order_slot_total", 0),
        used_at_start=used_at_start,
        account_calls=busiest_minute,
        reserve_reads_of_the_rebuild=(
            lane.counters.get("rebuild_reserve_reads_total", 0) - reserve_before
        ),
    )


@pytest.mark.parametrize(
    ("free_at_start", "adoption_elsewhere", "ageing", "figures"),
    [
        # by guard: (reads, of them without a slot, order calls, the second of the exit order)
        # The read room used up and the reserve free: every exit order is out in second 1,
        # and the cap is not reached.
        (
            "the reserve",
            False,
            False,
            {
                "by guard": {"AAA": (11, 2, 2, 1), "BBB": (11, 7, 2, 1), "CCC": (11, 7, 2, 1)},
                "without a slot": 16,
                "refused at the cap": 0,
                "seconds with neither": [1, 1, 1],
                "busiest minute": 195,
            },
        ),
        # The same with the pass's rebuild taking three reads of this lane's reserve.
        (
            "the reserve",
            True,
            False,
            {
                "by guard": {"AAA": (11, 5, 2, 1), "BBB": (11, 7, 2, 1), "CCC": (11, 7, 2, 1)},
                "without a slot": 19,
                "refused at the cap": 0,
                "seconds with neither": [1, 1, 1],
                "busiest minute": 198,
            },
        ),
        # At the four slots kept for order calls: three stop cancels and one exit order, as
        # on main, which took one exit slot a run; the other two exit orders wait for a slot.
        (
            "the order-call slots",
            False,
            False,
            {
                "by guard": {"AAA": (9, 7, 2, 1), "BBB": (10, 7, 2, 59), "CCC": (9, 6, 2, 59)},
                "without a slot": 20,
                "refused at the cap": 172,
                "seconds with neither": [1, 59, 59],
                "busiest minute": 200,
            },
        ),
        # The same on a lane whose earlier calls age out one by one: slots come free.
        (
            "the order-call slots",
            False,
            True,
            {
                "by guard": {"AAA": (40, 6, 2, 1), "BBB": (12, 7, 2, 1), "CCC": (12, 7, 2, 1)},
                "without a slot": 20,
                "refused at the cap": 6,
                "seconds with neither": [1, 1, 1],
                "busiest minute": 198,
            },
        ),
    ],
)
def test_measured_three_guards_breached_in_one_second_on_a_lane_without_read_slots(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    free_at_start: Literal["the reserve", "the order-call slots"],
    adoption_elsewhere: bool,
    ageing: bool,
    figures: dict[str, Any],
) -> None:
    """The record's size: three guards on one lane breached in the same second. Test figures.

    In every variant each guard's first run makes its two reads and sends its stop cancel in
    the second of the breach, and the account's calls do not pass 200 in the minute (180
    slots and the cap of 20). No exit order is later than on main in any of the four: main,
    run on this fake broker from a worktree at origin/main (c6f00d0), has 1, 1, 1 in the
    first, second and fourth and 1, 59, 59 in the third. At the four kept slots the wait of
    the second and third guard is for an order slot, on main as here; this build adds that
    their runs are refused at the cap meanwhile.
    """
    with monkeypatch.context() as scoped:
        run = _breached_in_one_second(
            tmp_path,
            scoped,
            free_at_start,
            adoption_elsewhere=adoption_elsewhere,
            ageing=ageing,
        )
    assert run.first_runs == dict.fromkeys(figures["by guard"], (2, 1))
    assert run.stop_cancel_seconds == [0, 0, 0]
    measured = {
        "by guard": run.by_guard,
        "without a slot": run.without_a_slot,
        "refused at the cap": run.refused_at_the_cap,
        "seconds with neither": run.with_neither,
        "busiest minute": run.account_calls,
    }
    assert measured == figures
    assert run.exit_order_seconds == (
        [1, 59, 59] if (free_at_start, ageing) == ("the order-call slots", False) else [1, 1, 1]
    )
    assert run.without_a_slot <= execution.EXIT_UNSLOTTED_READS_MAX_PER_MINUTE == 20
    # Counted at the fake broker too, not only from the budget: what was sent stays in 200.
    assert run.account_calls <= 180 + 20 <= 200 and run.sent_in_the_busiest_minute <= 200
    assert run.reserve_reads_of_the_rebuild == (3 if adoption_elsewhere else 0)


@pytest.mark.parametrize(
    ("how_many", "free_at_start", "adoption_elsewhere", "ageing", "neither", "at_the_cap", "slot"),
    [
        # (for each guard: the seconds it stands with its stop cancelled and no exit order
        #  out; its runs refused at the cap in that state; its runs that found no order slot)
        (4, "the reserve", False, False, [1, 1, 1, 1], [0, 0, 0, 0], [0, 0, 0, 0]),
        (5, "the reserve", False, False, [1, 1, 1, 59, 59], [0, 0, 0, 57, 58], [0, 0, 0, 1, 0]),
        (4, "the reserve", True, False, [1, 1, 1, 59], [0, 0, 0, 57], [0, 0, 0, 1]),
        (5, "the reserve", True, False, [1, 1, 59, 59, 59], [0, 0, 57, 58, 58], [0, 0, 1, 0, 0]),
        (4, "the order-call slots", False, False, [59] * 4, [57, 57, 58, 58], [1, 1, 0, 0]),
        (
            5,
            "the order-call slots",
            False,
            False,
            [59, 59, 59, 59, 1],
            [57, 57, 58, 58, 0],
            [1, 1, 0, 0, 0],
        ),
        (4, "the order-call slots", False, True, [1, 1, 5, 8], [0, 0, 4, 7], [0, 0, 0, 0]),
        (5, "the order-call slots", False, True, [1, 1, 6, 9, 2], [0, 0, 5, 8, 1], [0, 0, 0, 0, 0]),
    ],
)
def test_measured_above_the_records_size_a_guard_stands_with_neither_stop_nor_exit_order(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    how_many: int,
    free_at_start: Literal["the reserve", "the order-call slots"],
    adoption_elsewhere: bool,
    ageing: bool,
    neither: list[int],
    at_the_cap: list[int],
    slot: list[int],
) -> None:
    """Four and five guards breached in the same second: the exceptions. Test figures.

    The paper record shows no more than three guards in exit at once on one lane. Above
    that, a guard can stand with its stop cancelled and no exit order out for most of a
    minute: the trading lead accepted these for this change as exceptions to its rule that
    no guard stands with neither. Asserted for each guard: the seconds it stands so, and why
    its runs ended meanwhile, refused at the cap or with no order slot free. With the reserve
    free a fourth guard is served like the three; a fifth is not, nor a fourth beside the
    pass's rebuild. At the four kept slots four stop cancels take all four, and no exit
    order goes out until the earlier calls leave the window; a fifth guard cancels its stop
    only then. The account's calls do not pass 200 in any row.

    Main beside it, on this fake broker (origin/main at c6f00d0; it never refuses for rate,
    and main's ladder reads are not counted), seconds with neither and main's count of calls
    sent when its exit orders are out:
    the reserve free, 4: 1, 1, 1, 1 at 198; 5: all 1 at 207 (the rebuild rows are the same on
    main's side, which has no counted rebuild read);
    the kept slots, 4: 59, 59, 59, 59; 5: 59, 59, 59, 59 and 1, as here;
    the ageing lane, 4: 1, 1, 1, 1 at 207; 5: 1, 1, 1, 1 at 210, and the fifth guard cancels
    its stop in the second of the breach and sends no exit order within the minute (60).
    """
    with monkeypatch.context() as scoped:
        run = _breached_in_one_second(
            tmp_path,
            scoped,
            free_at_start,
            adoption_elsewhere=adoption_elsewhere,
            how_many=how_many,
            ageing=ageing,
        )
    assert run.with_neither == neither
    assert run.refused_with_no_stop_and_no_exit_order == at_the_cap
    assert run.no_order_slot_with_no_stop_and_no_exit_order == slot
    assert run.without_a_slot == execution.EXIT_UNSLOTTED_READS_MAX_PER_MINUTE == 20
    assert run.account_calls <= 180 + 20 <= 200 and run.sent_in_the_busiest_minute <= 200


# ============================================================================================
# Part 14: the position is the last read of a run that sends an exit order, in every mode
#
# What a run sends is sized on the position, and the position is read after everything else
# the run reads: the entry order and stop, the rungs, the open orders. A sale that is not
# tracked (the owner's hand, a fill of an order of the owner's) landing between any two reads
# of the run then shows in the position the run acts on. An adopted guard's fetch reads the
# position too, at the start of the run, for the filled quantity; that reading sizes nothing.
# ============================================================================================

_SALES = {"part": 4, "all": 10, "through zero": 15}


def _exit_owed_while_flattening(
    root: Path, owned: bool
) -> tuple[FaultInjectingAlpacaSim, execution.Guard, str, Decimal]:
    """A guard that flattens everything, its stop read as ended and its exit order not out.

    The submit of the run before failed in transit, so this run reads no order as newly ended.
    Returns the session and the price of its prints too.
    """
    if owned:
        sim, guard = _owned(root)
        guard._set_reverse_flatten()
        session, price = "RTH", Decimal("100.00")
        tiers._tick(guard, price, session)  # cancels the stop leg
    else:
        _farm, sim, guards = _adopted(root)
        guard = guards["NVDA"]
        session, price = _SESSION, _trigger(guard, sim)  # the first run cancels the stop
    sim.fail_next("submit_order", 500)
    tiers._tick(guard, price, session)
    assert guard.protection_fault_code == "EXIT_REFUSED_HTTP_500" and _exit_orders(sim) == []
    assert guard.child is None or guard.ended_by_read(guard.child)
    assert tiers._stop_cover_qty(sim, "NVDA") == 0
    return sim, guard, session, price


def _exit_owed_while_keeping_stops(
    root: Path, owned: bool
) -> tuple[FaultInjectingAlpacaSim, execution.Guard, str, Decimal]:
    """A guard about to send its first exit order in the mode that keeps working stops.

    Half the position is under a stop of the owner's, the other half under nothing. The
    adopted guard reaches the mode by its own path (``_residual``). The owned guard is put in
    it by the guard's own setters, with the state the entry leaves behind: its stop leg gone
    and the owner's stop read as the working cover.
    """
    if not owned:
        sim, guard, _owner_stop, breach = _residual(root)
        return sim, guard, "RTH", breach
    sim, guard = _owned(root)
    held = int(tiers._position_qty(sim, "NVDA"))
    sim.external_cancel(guard.child.id)
    sim.submit_order(
        StopOrderRequest(
            symbol="NVDA",
            qty=held // 2,
            side=OrderSide.SELL,
            stop_price=95.0,
            time_in_force=TimeInForce.GTC,
        )
    )
    breach = Decimal(str(guard.stop)) - Decimal("0.50")
    sim.set_price("NVDA", str(breach))
    guard._set_triggered()
    guard._set_deferred_residual_exit()
    guard.deferred_residual_allow_nonstop_release = True
    return sim, guard, "RTH", breach


def _a_run_with_a_sale(
    monkeypatch: pytest.MonkeyPatch,
    sim: FaultInjectingAlpacaSim,
    guard: execution.Guard,
    session: str,
    price: Decimal,
    *,
    after_read: int,
    shares: int,
    free_quantity_shown: bool,
) -> list[str]:
    """One print for the guard; the owner sells ``shares`` right after its ``after_read``-th read.

    Returns the names of the reads the run made, in order. With ``free_quantity_shown`` unset
    every position read comes back without its free quantity.
    """
    names: list[str] = []

    def counted(real: Any, name: str) -> Any:
        def read(*args: Any, **kwargs: Any) -> Any:
            try:
                answer = real(*args, **kwargs)
                if name == "get_open_position" and not free_quantity_shown:
                    answer = SimpleNamespace(
                        symbol=answer.symbol,
                        qty=answer.qty,
                        side=answer.side,
                        avg_entry_price=answer.avg_entry_price,
                        current_price=answer.current_price,
                    )
                return answer
            finally:
                names.append(name)
                if len(names) == after_read:
                    sim.open_position("NVDA", -shares, "99.00")

        return read

    with monkeypatch.context() as patched:
        for name in _RESIDUAL_READS:
            patched.setattr(sim, name, counted(getattr(sim, name), name))
        guard.partial_cover_check_mono = 0.0
        tiers._tick(guard, price, session)
    return names


@pytest.mark.parametrize("free_quantity_shown", [True, False])
@pytest.mark.parametrize("sale", sorted(_SALES))
@pytest.mark.parametrize("owned", [False, True], ids=["adopted", "owned"])
@pytest.mark.parametrize("keeps_stops", [False, True], ids=["flattens", "keeps stops"])
def test_a_sale_between_two_reads_of_a_run_is_in_the_position_the_run_sizes_its_exit_on(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    keeps_stops: bool,
    owned: bool,
    sale: str,
    free_quantity_shown: bool,
) -> None:
    """An untracked sale lands between two reads of the run that sends the exit order.

    Every gap of the run is tried, in both modes, for an owned and an adopted guard, with the
    position's free quantity shown and absent. The owner sells part of the free shares, all of
    them, or sells through zero into a short. After the run no exit order of the ladder works
    for more than the shares the broker shows on the guard's side, none was refused for
    quantity, and a position on the other side is left alone.

    (The adopted guard that flattens everything sized its exit on the position its fetch read
    at the start of the run when no order was newly read as ended in it: a sale of all ten
    shares after that read was followed by an exit order for ten into a flat account.)
    """
    if keeps_stops and sale == "through zero":
        pytest.skip("the owner's stop holds the other shares: the broker refuses such a sale")
    build = _exit_owed_while_keeping_stops if keeps_stops else _exit_owed_while_flattening

    def scenario(root: Path, after_read: int) -> tuple[Decimal, Decimal, Decimal, list[str]]:
        sim, guard, session, price = build(root, owned)
        held = tiers._position_qty(sim, "NVDA")
        free = held - _reducing_orders_qty(sim)
        assert free >= 5 and _exit_orders(sim) == []
        # The sale is 4, 10 or 15 tenths of the shares no order holds.
        shares = int(free * _SALES[sale] / 10)
        since = len(sim.call_log)
        _a_run_with_a_sale(
            monkeypatch,
            sim,
            guard,
            session,
            price,
            after_read=after_read,
            shares=shares,
            free_quantity_shown=free_quantity_shown,
        )
        shown = tiers._position_qty(sim, "NVDA")
        assert shown == held - shares, "the sale landed inside the run"
        return (
            shown,
            _working_exit_qty(sim),
            _reducing_orders_qty(sim),
            _refused_for_quantity(sim, since),
        )

    def rehearsal() -> list[str]:
        sim, guard, session, price = build(tmp_path / "rehearsal", owned)
        names = _a_run_with_a_sale(
            monkeypatch,
            sim,
            guard,
            session,
            price,
            after_read=10_000,
            shares=1,
            free_quantity_shown=free_quantity_shown,
        )
        assert len(_exit_orders(sim)) == 1  # this is the run that sends the exit order
        return names

    reads = rehearsal()
    assert len(reads) >= 2, reads
    for after_read in range(1, len(reads)):
        shown, working, reducing, refused = scenario(tmp_path / f"gap{after_read}", after_read)
        assert working <= max(shown, Decimal("0")), (after_read, shown, working)
        assert reducing <= max(shown, Decimal("0")), (after_read, shown, reducing)
        assert refused == [], (after_read, refused)
    # Which is to say: the position is the last read of the run.
    assert reads[-1] == "get_open_position", reads


# ============================================================================================
# Part 15: an act the ladder owes is served as an acting run, a working rung or not
#
# A reading of an exit order as working puts the guard's runs in the last class: they wait on
# the broker. In the mode that keeps working stops a rung can work while shares stand under
# nothing, because the stop that covered them is gone. A run that learned as much and ended
# before its order call (the open orders not read, a read refused at the cap, no exit slot at
# the submit) owes the act: the next run is an acting run of the first class, whatever the
# same run read of the rung. The same holds once a time the ladder armed has come.
# ============================================================================================

_ENDS_BEFORE_AN_ORDER_CALL = (
    "the open orders are not read",
    "a read is refused at the cap",
    "no exit slot at the submit",
)


def _free_order_call_slots(lane: pf.AlpacaPaperLane) -> None:
    """Leave the lane with exactly the four slots kept for order calls free."""
    _set_used(lane, min(_used(lane), lane.rate_budget.max_rpm - 4))
    _at_the_order_call_slots(lane)


@pytest.mark.parametrize("rung_works", [True, False], ids=["a rung works", "no rung works"])
@pytest.mark.parametrize("ends", _ENDS_BEFORE_AN_ORDER_CALL)
def test_a_run_that_ended_before_its_order_call_is_followed_by_an_acting_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, ends: str, rung_works: bool
) -> None:
    """The owner's stop is cancelled while the ladder's rung for the other half works.

    Ten shares in the mode that keeps working stops: five under the owner's stop, five under
    the ladder's first exit order, which a quiet run has read as working. The owner cancels
    the stop. The next run reads the stop as cancelled and the rung as working, and ends
    before any order call, in each of the three ways a run can. Five shares now stand under
    neither a stop nor an exit order. The run after it is an acting run of the first class:
    with the lane at the four slots kept for order calls it reads without a slot and sends
    the exit order for those five.

    (Before, the reading of the rung as working, later than the ladder's last order call, put
    that run in the last class although the act was owed: it needed the read room above the
    floor and the share, and without it was skipped with no bound.)

    With no rung working (the first exit order was cancelled from outside as well) the same
    three ends are followed by an acting run on either build.
    """
    sim, guard, owner_stop, breach = _residual(tmp_path)
    lane = guard.lane
    _residual_run(monkeypatch, sim, guard, breach)  # sends the exit order for the uncovered five
    (rung,) = _exit_orders(sim)
    _residual_run(monkeypatch, sim, guard, breach)  # a quiet run: reads it as working
    assert guard._ladder_read_class("RTH") == (3, False) and guard.exit_act_due is False
    assert str(guard.child.id) == str(owner_stop.id)
    sim.external_cancel(owner_stop.id)
    if not rung_works:
        sim.external_cancel(rung.id)

    # The run that learns of it. Its reads: the position, the stop (cancelled), the open
    # orders in search of another stop, the rung, the next rung's not-found, the open orders
    # and the position again.
    before = len(sim.call_log)
    if ends == "the open orders are not read":
        _residual_run(
            monkeypatch,
            sim,
            guard,
            breach,
            after_read=5,
            event=lambda: sim.fail_next("get_orders", 500),
        )
        assert sim.call_log[-1].name == "get_orders" and sim.call_log[-1].outcome == "fault:500"
    elif ends == "a read is refused at the cap":

        def no_slot_and_the_cap_reached() -> None:
            _at_the_order_call_slots(lane)
            monkeypatch.setattr(execution, "EXIT_UNSLOTTED_READS_MAX_PER_MINUTE", 0)

        refused = lane.counters.get("exit_read_unslotted_cap_refused_total", 0)
        _residual_run(
            monkeypatch, sim, guard, breach, after_read=4, event=no_slot_and_the_cap_reached
        )
        assert lane.counters["exit_read_unslotted_cap_refused_total"] == refused + 1
        monkeypatch.setattr(execution, "EXIT_UNSLOTTED_READS_MAX_PER_MINUTE", 20)
    else:
        skips = guard.exit_skips
        _residual_run(
            monkeypatch, sim, guard, breach, after_read=7, event=lambda: _spend_to(lane, 0)
        )
        assert guard.exit_skips == skips + 1
        assert _reads(sim, before)[-2:] == ["get_orders", "get_open_position"]
    assert not [call for call in sim.call_log[before:] if call.kind != "read"]
    assert guard.ended_by_read(str(owner_stop.id))  # the run read the stop as cancelled
    # Five shares (ten with no rung working) are under neither a stop nor an exit order.
    assert tiers._position_qty(sim, "NVDA") == 10 and tiers._stop_cover_qty(sim, "NVDA") == 0
    assert _working_exit_qty(sim) == (5 if rung_works else 0)
    assert guard.exit_act_due is True
    if rung_works:
        # The state the finding names: the rung was read as working after the last order call.
        assert guard.exit_working_read_mono > guard.exit_last_order_call_mono

    assert guard._ladder_read_class("RTH") == (1, True)
    _free_order_call_slots(lane)
    skips = guard.exit_skips
    _residual_run(monkeypatch, sim, guard, breach)
    assert guard.exit_skips == skips
    assert _working_exit_qty(sim) == 10 and len(_exit_orders(sim)) == 2
    assert _reducing_orders_qty(sim) == tiers._position_qty(sim, "NVDA") == 10


def test_the_end_of_a_back_off_is_served_as_an_acting_run_while_a_rung_works(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A time the ladder armed comes while another rung of the guard reads as working.

    As above: five shares under the ladder's first exit order, and the owner's stop for the
    other five cancelled. The exit order for those five is refused four times (HTTP 422), the
    fourth as a close-position order, so the ladder backs off. While it does its runs are
    waiting runs: the first rung works and nothing is owed. When the back-off ends the act is
    owed, and the run then is an acting run: at the four slots kept for order calls it reads
    without a slot and sends the exit order.
    """
    monkeypatch.setattr(execution, "EXIT_REFUSAL_BACKOFF_MAX_SECS", 0.3)
    sim, guard, owner_stop, breach = _residual(tmp_path)
    lane = guard.lane
    _residual_run(monkeypatch, sim, guard, breach)
    _residual_run(monkeypatch, sim, guard, breach)
    sim.external_cancel(owner_stop.id)
    sim.fail_next("submit_order", 422, times=4)
    for _ in range(4):
        _residual_run(monkeypatch, sim, guard, breach)
    assert guard.exit_refusal_count == 4 and len(_exit_orders(sim)) == 1
    assert guard.next_exit_attempt_mono > time.monotonic()
    # In the back-off: a run reads the rung as working, arms the end of the back-off and waits.
    _residual_run(monkeypatch, sim, guard, breach)
    assert guard._ladder_read_class("RTH") == (3, False) and guard.exit_act_at_mono > 0.0
    assert _working_exit_qty(sim) == 5 and tiers._stop_cover_qty(sim, "NVDA") == 0
    time.sleep(max(0.0, guard.next_exit_attempt_mono - time.monotonic()) + 0.01)

    assert guard.exit_act_owed("RTH") is True
    assert guard.exit_working_read_mono > guard.exit_last_order_call_mono
    assert guard._ladder_read_class("RTH") == (1, True)
    _at_the_order_call_slots(lane)
    skips = guard.exit_skips
    _residual_run(monkeypatch, sim, guard, breach)
    assert guard.exit_skips == skips
    assert _working_exit_qty(sim) == 10 and len(_exit_orders(sim)) == 2


def test_a_run_that_found_no_slot_for_its_order_call_owes_the_act(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A waiting run finds shares to exit and no exit slot at the submit.

    Five shares under the owner's stop, five under the ladder's first exit order, read as
    working by a quiet run: nothing is owed. The owner buys three more shares. The next run,
    a waiting run with read room, reads the position and has an exit order for three to
    send; the lane's last slot goes in the meantime, and the run ends at the submit. No read
    of that run showed an order as ended, so nothing else notes the act: the refused order
    call itself does. The run after it is an acting run and sends the order at the four slots
    kept for order calls.
    """
    sim, guard, _owner_stop, breach = _residual(tmp_path)
    lane = guard.lane
    _residual_run(monkeypatch, sim, guard, breach)
    _residual_run(monkeypatch, sim, guard, breach)
    assert guard._ladder_read_class("RTH") == (3, False) and guard.exit_act_due is False
    sim.open_position("NVDA", 3, str(breach))
    ended, skips, before = dict(guard.ended_order_reads), guard.exit_skips, len(sim.call_log)
    # The run's six reads: the position, the stop, the rung, the next rung's not-found, the
    # open orders, the position. The lane's last slots go right after the sixth.
    _residual_run(monkeypatch, sim, guard, breach, after_read=6, event=lambda: _spend_to(lane, 0))
    assert guard.exit_skips == skips + 1 and len(_reads(sim, before)) == 6
    assert not [call for call in sim.call_log[before:] if call.kind != "read"]
    assert guard.ended_order_reads == ended  # no read of the run showed an order as ended
    # Three shares stand under neither a stop nor an exit order, and the act is owed.
    assert tiers._position_qty(sim, "NVDA") == 13 and _reducing_orders_qty(sim) == 10
    assert guard.exit_act_due is True and guard._ladder_read_class("RTH") == (1, True)
    _free_order_call_slots(lane)
    skips = guard.exit_skips
    _residual_run(monkeypatch, sim, guard, breach)
    assert guard.exit_skips == skips and len(_exit_orders(sim)) == 2
    assert _reducing_orders_qty(sim) == tiers._position_qty(sim, "NVDA") == 13


# ============================================================================================
# Part 16: after a release the orders are read first and the position last
# ============================================================================================


@pytest.mark.parametrize("sold", [1, 2])
def test_a_sale_of_free_shares_after_a_release_is_in_the_position_the_run_sends_on(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, sold: int
) -> None:
    """The owner sells freed shares at market between the two reads after a release.

    Ten shares in the mode that keeps working stops: five under the owner's stop, three under
    the ladder's first exit order, two held by a limit sell of the owner's. The next run finds
    two uncovered and none free, cancels the limit sell, reads the open orders again and the
    position after them, and sends its exit order. Between those two reads the owner sells
    ``sold`` of the two freed shares at market. The position, read last, shows the sale: the
    run sends an order for what is still uncovered and free (one share, or none), no order
    the broker refuses for quantity, and the working orders that reduce the position total
    the shares the broker shows.

    (With the position read before the orders after the release, the sale is in neither
    read: the run sends two against the shares left free, and the broker refuses the order.)
    """
    sim, guard, _owner_stop, breach = _residual(tmp_path)
    limit_sell = sim.submit_order(
        LimitOrderRequest(
            symbol="NVDA",
            qty=2,
            side=OrderSide.SELL,
            limit_price=150.0,
            time_in_force=TimeInForce.DAY,
        )
    )
    _residual_run(monkeypatch, sim, guard, breach)  # the exit order for the three free shares
    assert _working_exit_qty(sim) == 3 and _reducing_orders_qty(sim) == 10
    guard.deferred_residual_allow_nonstop_release = True  # the guard's own state; set here
    since = len(sim.call_log)
    landed: dict[str, Any] = {}

    def lands() -> None:
        # Right after the open orders were read again, the limit sell already cancelled.
        landed["released"] = sim.inspect_order(limit_sell.id).status is OrderStatus.CANCELED
        landed["last_read"] = sim.call_log[-1].name
        sim.open_position("NVDA", -sold, str(breach))

    reads = _residual_run(monkeypatch, sim, guard, breach, after_read=7, event=lands)
    assert _refused_for_quantity(sim, since) == []
    assert reads == 8 and landed == {"released": True, "last_read": "get_orders"}
    assert _reads(sim, since)[-2:] == ["get_orders", "get_open_position"]
    held = tiers._position_qty(sim, "NVDA")
    assert held == 10 - sold and _reducing_orders_qty(sim) == held
    assert _working_exit_qty(sim) == 3 + (2 - sold)
    for _ in range(2):
        _residual_run(monkeypatch, sim, guard, breach)
        assert _reducing_orders_qty(sim) == tiers._position_qty(sim, "NVDA") == held
    assert _refused_for_quantity(sim, since) == []


def test_a_run_whose_class_cannot_be_worked_out_leaves_no_run_behind(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The class of a run is worked out inside the run: an error there ends it like any other.

    The re-peg rule asked on what the guard holds raises before the run's first read. The
    error reaches the tick drive, and the run's own state is cleared as at the end of every run:
    no reader of the run is left on the guard, so a fetch outside a run is not served by the
    ladder's slot rules, and the next run is classed afresh and completes.
    """
    sim, guard, rung = _working(tmp_path)
    assert guard._ladder_read_class(_SESSION) == (3, False)

    def fails(*_args: Any, **_kwargs: Any) -> bool:
        raise RuntimeError("scripted: the re-peg rule fails")

    before = len(sim.call_log)
    with monkeypatch.context() as patched:
        patched.setattr(guard, "_exit_repeg_due_locally", fails)
        guard.last_exit_check = 0.0
        # The tick drive holds the error on the guard as a supervision fault and goes on.
        assert execution.advance_guard_exit(guard, _SESSION) is False
    assert (guard.protection_fault_code or "").startswith(execution._SUPERVISION_FAULT_PREFIX)
    assert len(sim.call_log) == before  # it failed before any read
    assert guard._ladder_reads is None and guard._in_ladder_fetch is False
    assert (guard._ladder_run_rank, guard._ladder_run_acting) == (0, False)
    assert guard._ladder_timer_run is False and guard._ladder_repeg_granted is False
    # Outside a run again: a fetch reads without the ladder's slot rules, on a full lane too.
    _spend_to(guard.lane, 0)
    skips = guard.exit_skips
    guard.fetch()
    assert guard.exit_skips == skips and len(sim.call_log) > before
    _fresh_budget(guard.lane)
    before = len(sim.call_log)
    _run(guard)
    assert _client_id_reads(sim, before) == [rung.client_order_id]
    assert guard.protection_fault_code is None


# ============================================================================================
# Part 17: a reverse is queued only where the regime flip's own flatten order was sent
#
# The flip of a scan whose rebuild waits is applied to the guards as they stand, and a guard
# whose stop has already filled can be among them: nothing has closed its lifecycle yet. Main
# rebuilt first, dropped that guard and recorded its cooldown, and the flip never reached it.
# The close step now queues the regime flip's reverse only for a guard whose ladder sent an
# exit order; the cooldown is recorded for every close, as before.
# ============================================================================================


def _flip_to(guards: dict[str, execution.Guard], regime: int) -> None:
    """Apply the regime flip policy of one scan generation, as the scan's tick does."""
    execution.apply_regime_flip_policy(
        guards,
        market_regime=regime,
        rows={},
        session="RTH",
        generation_utc=datetime.now(UTC),
        already_applied=set(),
    )


def _close_step(
    farm: pf.PaperFarmCoordinator,
    guards: dict[str, execution.Guard],
    pending: dict[str, execution.PendingReverseCandidate],
    cooldowns: dict[str, execution.RapidReentryCooldown],
) -> tuple[dict[str, execution.Guard], dict[str, list[str]]]:
    """The rebuild's restore and its close step, from a position list read now."""
    positions = {
        acct: {str(pos.symbol): pos for pos in lane.trading_client.get_all_positions()}
        for acct, lane in farm.lanes.items()
    }
    prev = dict(guards)
    active = execution.restore_guards(farm, positions, existing_guards=guards)
    closed = execution.reconcile_closed_guards_for_reverse_and_reentry(
        farm,
        prev_guards=prev,
        active_guards=active,
        positions=positions,
        pending_reverses=pending,
        reentry_cooldowns=cooldowns,
        session="RTH",
        now_utc=datetime.now(UTC),
    )
    return active, closed


@pytest.mark.parametrize(
    "order", ["the flip, then the rebuild", "the rebuild, then the flip"], ids=["deferred", "main"]
)
def test_a_stop_out_the_flip_reaches_before_the_rebuild_queues_no_reverse(
    tmp_path: Path, order: str
) -> None:
    """A long position is stopped out; a scan with the regime at -1 follows.

    In main's order the rebuild comes first: the guard is dropped, its cooldown recorded, and
    the flip finds no guard. With the scan's rebuild waiting the flip comes first and marks
    the guard of the position that is already gone: it is asked to flatten, its ladder finds
    the stop leg filled and sends nothing, and the rebuild then drops it. The outcome is the
    same in both orders: the cooldown is recorded and no reverse entry is queued, because no
    exit order of the flip's flatten was ever sent.
    """
    farm, sim, guard = _owned_on_a_farm(tmp_path)
    guards = {"NVDA": guard}
    farm.symbol_lock.try_claim("NVDA", _ACCOUNT)
    sim.fill(guard.child.id)  # the stop leg fills at the broker
    assert tiers._position_qty(sim, "NVDA") == 0 and guard.lifecycle_closed is False
    pending: dict[str, execution.PendingReverseCandidate] = {}
    cooldowns: dict[str, execution.RapidReentryCooldown] = {}
    if order == "the flip, then the rebuild":
        _flip_to(guards, -1)
        assert guard.reverse_flatten is True and guard.regime_flip_flatten is True
        before = len(sim.call_log)
        tiers._tick(guard, "100.00", "RTH")
        assert not [call for call in sim.call_log[before:] if call.kind != "read"]
    else:
        guard.fetch()  # the guard's own status read shows its stop leg filled
    assert guard.last_exit_submit_mono == 0.0
    active, closed = _close_step(farm, guards, pending, cooldowns)
    if order == "the rebuild, then the flip":
        _flip_to(active, -1)
    assert active == {} and closed["closed_symbols"] == ["NVDA"]
    assert cooldowns["NVDA"].closed_side == "LONG" and closed["recorded_cooldowns"] == ["NVDA"]
    assert closed["enqueued_reverses"] == [] and pending == {}
    not_queued = guard.lane.counters.get("reverse_not_queued_no_flatten_order_total", 0)
    assert not_queued == int(order == "the flip, then the rebuild")


def test_a_close_the_flips_own_flatten_caused_queues_its_reverse_and_a_stop_out_after_it_none(
    tmp_path: Path,
) -> None:
    """The flip's flatten order is sent and fills: its reverse is queued. Then the repeat.

    A long position is asked to flatten by the flip; its ladder cancels the stop leg and
    sends the exit order, which fills. The close step records the cooldown and queues the
    reverse (a short). Inside that cooldown the reverse does not go out. The repeat the
    trading lead names: a short position on the same symbol, the reverse of a moment ago, is
    stopped out, and the regime flips back while its guard still stands. No second reverse is
    queued for it, and its cooldown is recorded.
    """
    farm, sim, guard = _owned_on_a_farm(tmp_path)
    guards = {"NVDA": guard}
    farm.symbol_lock.try_claim("NVDA", _ACCOUNT)
    _flip_to(guards, -1)
    assert guard.regime_flip_flatten is True
    tiers._tick(guard, "100.00", "RTH")  # cancels the stop leg
    tiers._tick(guard, "100.00", "RTH")  # sends the exit order
    (rung,) = _exit_orders(sim)
    assert guard.last_exit_submit_mono > 0.0
    sim.fill(rung.id)
    tiers._tick(guard, "100.00", "RTH")  # reads the exit order as filled
    pending: dict[str, execution.PendingReverseCandidate] = {}
    cooldowns: dict[str, execution.RapidReentryCooldown] = {}
    active, closed = _close_step(farm, guards, pending, cooldowns)
    assert active == {} and closed["enqueued_reverses"] == ["NVDA"]
    assert pending["NVDA"].reverse_side == "SHORT" and cooldowns["NVDA"].closed_side == "LONG"
    assert guard.lane.counters.get("reverse_not_queued_no_flatten_order_total", 0) == 0
    # Inside the cooldown a print for the symbol sends no reverse entry.
    submits = len(sim.calls("submit_order"))
    now = datetime.now(UTC)
    admitted = execution.admit_pending_reverse_on_tick(
        farm=farm,
        manifest_dir=tmp_path,
        data=rev._FakeDataClient({"NVDA": (99.98, 100.02)}),
        trade=SimpleNamespace(symbol="NVDA", price=100.00, timestamp=now),
        feed=DataFeed.SIP,
        session="RTH",
        guards={},
        pending_reverses=pending,
        reentry_cooldowns=cooldowns,
        now_utc=now,
    )
    assert admitted[0] is False and len(sim.calls("submit_order")) == submits

    # The repeat: the short that reverse opened has been stopped out (its entry and its stop
    # leg read as filled, the account flat), and the regime flips back to +1 before any
    # rebuild has dropped its guard. The guard is built as the reverse tests build one.
    pending.clear()
    short = rev._make_closed_or_open_guard(
        farm,
        symbol="NVDA",
        side="SHORT",
        entry_px="100.00",
        stop_px="101.50",
        reverse_flatten=False,
    )
    short_guards = {"NVDA": short}
    farm.symbol_lock.try_claim("NVDA", _ACCOUNT)
    assert tiers._position_qty(sim, "NVDA") == 0 and short.last_exit_submit_mono == 0.0
    _flip_to(short_guards, 1)
    assert short.reverse_flatten is True and short.regime_flip_flatten is True
    active, closed = _close_step(farm, short_guards, pending, cooldowns)
    assert active == {} and closed["closed_symbols"] == ["NVDA"]
    assert closed["enqueued_reverses"] == [] and pending == {}
    assert cooldowns["NVDA"].closed_side == "SHORT"
    assert short.lane.counters["reverse_not_queued_no_flatten_order_total"] == 1


def test_a_journalled_reverse_is_queued_after_a_restart_between_the_close_and_the_close_step(
    tmp_path: Path,
) -> None:
    """A close that a reverse caused still queues its reverse across a restart.

    The reverse armed by the climax reconcile writes its intent to the lifecycle's row when it
    is armed, before the exit order can reach the broker. The rebuild's restore records the
    close on that row; the process stops before the close step has run. The process that
    starts next has no guard and no queue in memory, and restores the reverse from the row.
    (The regime flip's own reverse is in no journal, as on main; the rule above does not
    touch this one: its flatten is not the regime flip's.)
    """
    now = datetime.now(UTC)
    farm, _brokers = rev._make_farm(tmp_path)
    guard = rev._make_closed_or_open_guard(farm, now_utc=now)
    guard.reconcile_reverse_decision = {"flatten_first": True}
    assert guard.regime_flip_flatten is False and guard.last_exit_submit_mono == 0.0
    with pf.open_bounded_duckdb(guard.lane.duckdb_path) as db:
        execution._ensure_entry_decisions_table(db)
        db.execute(
            "INSERT INTO paper_entry_decisions (client_order_id, symbol, side) VALUES (?, ?, ?)",
            [guard.client_id, "NVDA", "LONG"],
        )
    # Armed: one durable write of the guard's state and of the reverse it stages.
    staged: dict[str, execution.PendingReverseCandidate] = {}
    execution.reconcile_closed_guards_for_reverse_and_reentry(
        farm,
        prev_guards={"NVDA": guard},
        active_guards={},
        positions=dict.fromkeys(farm.lanes, {}),
        pending_reverses=staged,
        reentry_cooldowns={},
        session="RTH",
        now_utc=now,
    )
    intent = staged["NVDA"]
    assert intent.journal_account == guard.lane.account
    with pf.open_bounded_duckdb(guard.lane.duckdb_path) as db:
        db.execute(
            "UPDATE paper_entry_decisions SET reverse_queue_state=NULL WHERE client_order_id=?",
            [guard.client_id],
        )
    guard.save(reverse_intent=intent)
    # The restore records the close; the close step never runs in this process.
    execution._close_flat_entry_decision(
        guard.lane, sym="NVDA", cid=guard.client_id, prev_map={"NVDA": guard}
    )
    # The next process: nothing in memory.
    restored: dict[str, execution.PendingReverseCandidate] = {}
    execution._restore_reverse_queue(farm, restored, now_utc=now + timedelta(seconds=5))
    assert restored["NVDA"].source_client_id == guard.client_id
    assert restored["NVDA"].reverse_side == intent.reverse_side == "SHORT"


# ============================================================================================
# Part 18: the position read after a release takes none of the slots kept for order calls
# ============================================================================================


@pytest.mark.parametrize(
    ("releases", "ageing", "neither", "without_a_slot"),
    [
        (1, False, [1, 1, 1], 18),
        (2, False, [1, 1, 59], 20),
        (3, False, [1, 1, 59], 20),
        (1, True, [1, 1, 1], 16),
        (2, True, [1, 1, 1], 18),
        (3, True, [1, 1, 4], 20),
    ],
)
def test_measured_three_guards_breached_in_one_second_with_an_order_that_holds_their_shares(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    releases: int,
    ageing: bool,
    neither: list[int],
    without_a_slot: int,
) -> None:
    """Three guards breached in one second with the reserve free; some must release first.

    Test figures. A limit sell of the owner's holds two shares of the last one, two or three
    guards, so their run cancels it and reads the position again before it sends the exit
    order. That read is a read of an acting run like the others: a read slot, the reserve in
    its floored form, or no slot under the cap; never one of the four slots kept for order
    calls. With one release the three exit orders are out in the second after the breach, as
    on main. (When that read took an exit slot, the release cancel and the read took the
    last two kept slots and the third guard's submit found none until the minute was over:
    1, 1, 59.)

    With two and three releases and nothing ageing out, the last guard still waits (1, 1, 59):
    the release cancels are order calls and take kept slots. Main, on this fake broker, has
    1, 1, 1 in every row here, with 210 to 212 calls in its busiest minute where nothing ages
    out and 370 to 372 at real ages. At real ages the build equals main with one and two
    releases; with three the last guard waits at the cap for three seconds more (4).
    """
    with monkeypatch.context() as scoped:
        run = _breached_in_one_second(
            tmp_path,
            scoped,
            "the reserve",
            adoption_elsewhere=False,
            ageing=ageing,
            releases=releases,
        )
    assert run.with_neither == neither
    assert run.without_a_slot == without_a_slot
    assert run.account_calls <= 200 and run.sent_in_the_busiest_minute <= 200


# ============================================================================================
# Part 19: a position with no stop at the broker does not wait for read room
#
# The stop that protects an adopted position is attached by a stop check, on a pair of lists
# read after the adoption. When that pair cannot be read (the lane is near its limit, or the
# read fails) the guard stands with no stop at the broker. Its lane is then owed a stop
# check: on every tick until the lane's pair has been read, the pair is tried as a
# first-class read (two read slots, else the reserve in its floored form, else no slot under
# the cap) and the stop is attached on it. The same holds for a lane with an entry order out
# whose fill may not have been read.
# ============================================================================================


@pytest.mark.parametrize("minute_et", [11 * 60, 15 * 60 + 55])
@pytest.mark.parametrize("used_later", [175, 170, 161])
@pytest.mark.parametrize("route", ["the lane is at 174 used", "the pair's read fails"])
@pytest.mark.parametrize("what", ["an unmanaged position", "a side flip"])
def test_a_position_the_pass_adopted_has_its_stop_on_the_next_tick_whatever_its_lanes_room(
    tmp_path: Path, what: str, route: str, used_later: int, minute_et: int
) -> None:
    """A position taken over, or repaired after a side flip, on a lane near its limit.

    Regular session, 180 a minute. The pass's rebuild adopts the position and attaches
    nothing; the pair its stop check reads after the adoption cannot be read. By the first
    route the lane is at 174 used and the rebuild was asked for on another lane: after the
    rebuild's own list there is no room for the pair on the floored reserve. By the second the
    first read of the pair fails (and nothing is attached on a pair not read). The lane is
    then held at 175, 170 or 161 used, where the coverage pass's own pair finds no read slot.

    The position has its stop on the next tick: its lane is owed a stop check and its pair
    is read without waiting for read room. (Before, nothing read that lane again until its
    use fell to 160, and the position stood with no stop at the broker for as long.)
    Main, on this fake broker, attaches the stop inside the adoption, in the same pass.
    """
    sims = _resting_sims("RTH")
    sim = sims[_ACCOUNT]
    other = _LANES[1]
    if what == "a side flip":
        sim.open_position("NVDA", 5, "100.00")
    seen: dict[str, Any] = {"stops": []}

    def changes(ctx: SimpleNamespace) -> None:
        for each in ctx.farm.lanes.values():
            each.rate_budget = risk.ProtectiveExitRateBudget(180)  # the host's budget
        lane = ctx.farm.lanes[_ACCOUNT]
        if what == "a side flip":
            assert ctx.guards["NVDA"].side == "LONG" and tiers._stop_cover_qty(sim, "NVDA") == 5
            for stop in tiers._resting_stops(sim, "NVDA"):
                sim.external_cancel(stop.id)
            sim.open_position("NVDA", -10, "100.00")  # sold through zero: short five
        else:
            sim.open_position("NVDA", 5, "100.00")
        if route == "the lane is at 174 used":
            # The pass cannot read this lane; its rebuild is asked for on another lane.
            _set_used(lane, 174)
            sims[other].open_position("AMD", 5, "50.00")
        else:
            # The pass reads the lane on its last two read slots; the first read of the pair
            # after the adoption fails.
            _set_used(lane, 160)
            _after_a_position_list(
                sim, "NVDA", 2, lambda _qty: sim.fail_next("get_all_positions", 500)
            )

    def after_the_pass(ctx: SimpleNamespace) -> None:
        lane = ctx.farm.lanes[_ACCOUNT]
        guard = ctx.guards.get("NVDA")
        seen["side"] = None if guard is None else guard.side
        seen["stops"].append(int(tiers._stop_cover_qty(sim, "NVDA")))
        seen["owed"] = sorted(execution._lanes_owed_a_stop_check(ctx.guards))
        seen["first_class_before"] = lane.counters.get(
            "coverage_pass_reserve_reads_total", 0
        ) + lane.counters.get("coverage_pass_unslotted_reads_total", 0)
        _set_used(lane, used_later)

    def a_tick_later(ctx: SimpleNamespace) -> None:
        lane = ctx.farm.lanes[_ACCOUNT]
        seen["stops"].append(int(tiers._stop_cover_qty(sim, "NVDA")))
        seen["first_class"] = (
            lane.counters.get("coverage_pass_reserve_reads_total", 0)
            + lane.counters.get("coverage_pass_unslotted_reads_total", 0)
            - seen.pop("first_class_before")
        )
        seen["kept_slots_free"] = _used(lane) <= lane.rate_budget.max_rpm - 4 + 1
        seen["owed_after"] = sorted(execution._lanes_owed_a_stop_check(ctx.guards))

    _supervise(
        tmp_path,
        sims,
        {3: changes, 4: after_the_pass, 5: a_tick_later},
        ticks=6,
        scan=False,
        session="RTH",
        minute_et=minute_et,
    )
    assert seen == {
        "side": "SHORT" if what == "a side flip" else "LONG",
        # No stop after the pass that adopted it; its stop one tick later.
        "stops": [0, 5],
        "owed": [_ACCOUNT],
        # The lane's pair: two reads, on the floored reserve or without a slot, counted.
        "first_class": 2,
        # The stop's submit took one of the slots kept for order calls; the pair took none.
        "kept_slots_free": True,
        "owed_after": [],
    }


def test_a_lane_owed_a_stop_check_is_read_without_a_slot_under_the_cap_and_once_for_one_state(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The pair of a lane owed a stop check, with no read slot and no room on the reserve.

    The lane is at its four slots kept for order calls. The pair goes out without a slot and
    draws on the lane's cap for such reads, two for the pair, counted; with the cap used up it
    is not sent and the lane stays unread, counted. And a lane is owed the check once for one
    state: when the broker refuses the stop, the guard still has none, and the pair is not
    read again as a first-class read on every tick for it.
    """
    farm, sim = _paper_farm(tmp_path)
    for lane in farm.lanes.values():
        lane.rate_budget = risk.ProtectiveExitRateBudget(180)
    lane = farm.lanes[_ACCOUNT]
    sim.open_position("NVDA", 5, "100.00")
    guards: dict[str, execution.Guard] = {}
    execution.adopt_unmanaged_broker_positions(farm, guards, session=_SESSION, attach_stops=False)
    owed = execution._lanes_owed_a_stop_check(guards)
    assert set(owed) == {_ACCOUNT} and owed[_ACCOUNT] == {f"{guards['NVDA'].client_id}:no stop"}
    _at_the_order_call_slots(lane)
    now_s = time.time()
    # Not owed: no read slot, and the pass's ordinary pair does not read on the reserve.
    assert execution._read_lane_broker_snapshot_pair(_ACCOUNT, lane, now_s)[1] is not None
    # Owed: without a slot, under the cap, two of its twenty.
    pair, fault = execution._read_lane_broker_snapshot_pair(_ACCOUNT, lane, now_s, first_class=True)
    assert fault is None and pair is not None
    assert lane.counters["coverage_pass_unslotted_reads_total"] == 2
    assert len(lane.__dict__["_exit_unslotted_stamps"]) == 2 and _used(lane) == 176
    # With one slot of the reserve's floored form free it is all or none: still no slot.
    _set_used(lane, _used(lane) - 1)
    execution._read_lane_broker_snapshot_pair(_ACCOUNT, lane, now_s, first_class=True)
    assert lane.counters["coverage_pass_unslotted_reads_total"] == 4
    assert lane.counters.get("coverage_pass_reserve_reads_total", 0) == 0
    # With two free it reads on the reserve and leaves the four kept slots.
    _set_used(lane, _used(lane) - 1)
    execution._read_lane_broker_snapshot_pair(_ACCOUNT, lane, now_s, first_class=True)
    assert lane.counters["coverage_pass_reserve_reads_total"] == 2 and _used(lane) == 176
    # At the cap it is not sent.
    monkeypatch.setattr(execution, "EXIT_UNSLOTTED_READS_MAX_PER_MINUTE", 5)
    deferred = lane.counters.get("reads_deferred_total", 0)
    pair, fault = execution._read_lane_broker_snapshot_pair(_ACCOUNT, lane, now_s, first_class=True)
    assert pair is None and fault == f"{_ACCOUNT}:*:READ_DEFERRED"
    assert lane.counters["reads_deferred_total"] == deferred + 1
    assert lane.counters["coverage_pass_unslotted_reads_total"] == 4
    # A guard in exit does not make its lane one of these: it cancelled its stop itself.
    guards["NVDA"]._set_triggered()
    assert execution._lanes_owed_a_stop_check(guards) == {}


def test_a_stop_the_broker_refuses_is_not_asked_for_on_every_tick(tmp_path: Path) -> None:
    """A lane is owed the stop check once for one state of its guards.

    The broker refuses the stop of an adopted position (scripted: 403 on every submit). The
    guard stands with no stop, tick-supervised, as before. The lane's pair is read as a
    first-class read once for that state and then only by the coverage pass on its own read
    slots: a refused stop does not draw on the reserve or on the cap on every tick.
    """
    sims = _resting_sims()
    sim = sims[_ACCOUNT]
    seen: dict[str, Any] = {}

    def appears(ctx: SimpleNamespace) -> None:
        for each in ctx.farm.lanes.values():
            each.rate_budget = risk.ProtectiveExitRateBudget(180)
        sim.fail_next("submit_order", 403, times=50)
        sim.open_position("NVDA", 5, "100.00")
        _set_used(ctx.farm.lanes[_ACCOUNT], 158)

    def adopted(ctx: SimpleNamespace) -> None:
        lane = ctx.farm.lanes[_ACCOUNT]
        seen["adopted"] = "NVDA" in ctx.guards and ctx.guards["NVDA"].child is None
        seen["refused"] = len([c for c in sim.calls("submit_order") if "403" in str(c.outcome)])
        _set_used(lane, 175)  # no read slot from here on
        seen["calls"] = len(sim.call_log)

    def later(ctx: SimpleNamespace) -> None:
        lane = ctx.farm.lanes[_ACCOUNT]
        seen["reads_since"] = len(sim.call_log) - seen.pop("calls")
        seen["first_class"] = lane.counters.get(
            "coverage_pass_reserve_reads_total", 0
        ) + lane.counters.get("coverage_pass_unslotted_reads_total", 0)
        seen["still_no_stop"] = ctx.guards["NVDA"].child is None

    _supervise(tmp_path, sims, {3: appears, 4: adopted, 9: later}, ticks=10, scan=False)
    assert seen["adopted"] is True and seen["refused"] >= 1 and seen["still_no_stop"] is True
    # Five ticks with the lane out of read slots: no read of this lane at all.
    assert seen["reads_since"] == 0 and seen["first_class"] == 0


def test_an_entry_that_fills_on_a_lane_without_read_room_has_its_stop_after_the_fill_event(
    tmp_path: Path,
) -> None:
    """A lane with an entry order out counts like a lane that holds a guard with no stop.

    The entry rests in the pre-market, where it has no stop leg of its own. The lane then
    runs out of read slots (175 of 180 in use) and the entry fills. The fill event asks for
    a coverage pass; the pass's ordinary pair has no read slot on that lane, and the guard's
    own status read has none either. The lane is owed a stop check for the fill event: its
    pair is read as a first-class read and the stop is attached. Once, for that event: the
    next ticks do not read the lane again.
    """
    sims = _resting_sims()
    sim = sims[_ACCOUNT]
    sim.set_price("NVDA", "100.00")
    seen: dict[str, Any] = {}

    def entry(ctx: SimpleNamespace) -> None:
        for each in ctx.farm.lanes.values():
            each.rate_budget = risk.ProtectiveExitRateBudget(180)
        placed = ctx.farm.lanes[_ACCOUNT].submit_guarded_entry(
            symbol="NVDA",
            side="LONG",
            ref_price=Decimal("100.00"),
            session="PRE_MARKET",
            client_order_id="noesis-entry-fills-unread",
        )
        assert placed is not None
        seen["order"] = placed["broker_order_id"]

    def another_fill_event(ctx: SimpleNamespace) -> None:
        # A fill event for something else, while the lane has read room: the pass it asks
        # for reads the lane and finds the entry unfilled. The lane has had its check.
        order = SimpleNamespace(id="some-order", symbol="XYZ", side="buy", status="filled")
        update = SimpleNamespace(event="fill", order=order, timestamp=datetime.now(UTC))
        asyncio.run(ctx.drive.trade_updates.handler(update))

    def fills(ctx: SimpleNamespace) -> None:
        lane = ctx.farm.lanes[_ACCOUNT]
        guard = ctx.guards["NVDA"]
        assert execution._order_status_text(guard.parent) not in execution.TERMINAL
        assert tiers._stop_cover_qty(sim, "NVDA") == 0
        seen["owed"] = sorted(execution._lanes_owed_a_stop_check(ctx.guards))
        _set_used(lane, 175)
        sim.fill(seen["order"])
        seen["held"] = int(tiers._position_qty(sim, "NVDA"))
        order = SimpleNamespace(id=seen["order"], symbol="NVDA", side="buy", status="filled")
        update = SimpleNamespace(event="fill", order=order, timestamp=datetime.now(UTC))
        asyncio.run(ctx.drive.trade_updates.handler(update))
        seen["first_class_before"] = lane.counters.get(
            "coverage_pass_reserve_reads_total", 0
        ) + lane.counters.get("coverage_pass_unslotted_reads_total", 0)

    def after(ctx: SimpleNamespace) -> None:
        lane = ctx.farm.lanes[_ACCOUNT]
        seen["stop"] = int(tiers._stop_cover_qty(sim, "NVDA"))
        seen["first_class"] = (
            lane.counters.get("coverage_pass_reserve_reads_total", 0)
            + lane.counters.get("coverage_pass_unslotted_reads_total", 0)
            - seen.pop("first_class_before")
        )
        seen["calls"] = len(sim.call_log)
        _set_used(lane, 175)

    def later(_ctx: SimpleNamespace) -> None:
        seen["calls_later"] = len(sim.call_log) - seen.pop("calls")

    _supervise(
        tmp_path,
        sims,
        {3: entry, 5: another_fill_event, 7: fills, 9: after, 12: later},
        ticks=13,
        cadence=3600.0,
        trade_updates=True,
    )
    assert seen["owed"] == [_ACCOUNT] and seen["held"] >= 1
    assert seen["stop"] == seen["held"], seen
    assert seen["first_class"] == 2 and seen["calls_later"] == 0, seen


def test_a_lane_still_owed_its_stop_check_is_tried_on_the_ticks_between_two_passes(
    tmp_path: Path,
) -> None:
    """No coverage pass is due, and the position the last one adopted has no stop.

    A fill event asks for one pass. Its rebuild adopts the position; the first read of the
    pair after the adoption fails, so nothing is attached, and no other pass comes (the
    timer is an hour). The lane is owed a stop check: on the next tick its pair alone is
    read and the stop attached, and the ticks after that read nothing.
    """
    sims = _resting_sims("RTH")
    sim = sims[_ACCOUNT]
    seen: dict[str, Any] = {"stops": []}

    def appears(ctx: SimpleNamespace) -> None:
        sim.open_position("NVDA", 5, "100.00")
        _after_a_position_list(sim, "NVDA", 2, lambda _qty: sim.fail_next("get_all_positions", 500))
        order = SimpleNamespace(id="some-order", symbol="XYZ", side="buy", status="filled")
        update = SimpleNamespace(event="fill", order=order, timestamp=datetime.now(UTC))
        asyncio.run(ctx.drive.trade_updates.handler(update))
        seen["others"] = {acct: len(sims[acct].call_log) for acct in _LANES[1:]}

    def note(ctx: SimpleNamespace) -> None:
        seen["stops"].append(int(tiers._stop_cover_qty(sim, "NVDA")))
        seen.setdefault("adopted", "NVDA" in ctx.guards)
        seen.setdefault("calls", []).append(len(sim.call_log))
        seen.setdefault("other_calls", []).append(
            {acct: len(sims[acct].call_log) for acct in _LANES[1:]}
        )

    run = _supervise(
        tmp_path,
        sims,
        {3: appears, 4: note, 5: note, 6: note, 7: note},
        ticks=8,
        cadence=3600.0,
        scan=False,
        trade_updates=True,
        session="RTH",
    )
    assert seen["adopted"] is True
    # No stop after the pass whose pair failed; the stop one tick later, from the lane's pair.
    assert seen["stops"] == [0, 5, 5, 5]
    assert seen["calls"][2] == seen["calls"][3] == seen["calls"][1]
    # The stop check between passes read no other lane.
    assert seen["other_calls"][0] == seen["other_calls"][3]
    assert _published_counters(run.status, _ACCOUNT)["coverage_pass_unread_total"] == 1


def test_the_status_flag_of_a_stop_does_not_decide_which_lane_is_owed_a_stop_check(
    tmp_path: Path,
) -> None:
    """A stop gone at the broker and its replacements refused: what the flag and the lane say.

    The stop of an owned position is cancelled at the broker and the three attaches that
    follow are refused (403): no stop share rests. The lanes owed a stop check are taken
    from the status of the guard's copy of its stop, which a stop check reads by its id
    before it sends another stop: from the first check on the lane is owed. (Before any read
    the copy still reads as working and the lane is not owed: nothing in the process knows
    yet.)

    ``broker_stop_resting`` in the guard's status row follows the same copy. Before, it was
    true for any copy with a broker order id, whatever its status: through all three refused
    attaches it read resting while the lane was owed its check. It now reads false from the
    first check on.
    """
    farm, sim, guard = _owned_on_a_farm(tmp_path)
    lane = farm.lanes[_ACCOUNT]
    guards = {"NVDA": guard}

    def reads() -> tuple[bool, int, list[str], str]:
        row = guard.to_position_snapshot("RTH")
        assert row["broker_stop_order_id"] == str(guard.child.id)  # the id is not touched
        return (
            row["broker_stop_resting"],
            int(tiers._stop_cover_qty(sim, "NVDA")),
            sorted(execution._lanes_owed_a_stop_check(guards)),
            execution._order_status_text(guard.child),
        )

    assert reads() == (True, 600, [], "new")
    sim.external_cancel(guard.child.id)
    assert reads() == (True, 0, [], "new")  # not read yet
    sim.fail_next("submit_order", 403, times=3)
    acts = []
    for _ in range(3):
        guard.next_stop_attach_mono = 0.0  # the pause between two attaches is over
        now = datetime.now(UTC)
        pair, fault = execution._read_lane_broker_snapshot_pair(_ACCOUNT, lane, now.timestamp())
        assert fault is None and pair is not None
        acts += execution.ensure_native_protective_stops(
            farm, guards, session="RTH", now_utc=now, snapshots={_ACCOUNT: pair}
        )
        assert reads() == (False, 0, [_ACCOUNT], "canceled")
    assert acts == [f"{_ACCOUNT}:NVDA:FAULT_HTTP_403"] * 3


# ============================================================================================
# Part 20: the margin trim's pair of lists is counted.
#
# From 15:50 New York time in the regular session the margin trim reads the pair of lists of
# every lane that holds a guard, on every coverage pass, and hands it to the pass of the same
# tick. That pair took no slot: sixty reads a minute a lane that the budget did not see. It
# now takes the two read slots the pass takes in every other minute. A lane with no two read
# slots is not read by the trim on that pass (counted) as the pass does not read it either,
# and no trim starts there. Only where a trim is under way (the stop sized down, the trim
# order not yet done) is the pair read as a first-class read: on the exit reserve in its
# floored form, else without a slot under the lane's cap.
# ============================================================================================


@pytest.mark.parametrize(
    ("minute_et", "used", "sent", "counted", "trim_unread", "pass_unread"),
    [
        # Mid-session: the pass's own pair, two reads a pass, counted.
        (11 * 60, 0, 6, 6, 0, 0),
        # 15:55: the trim's pair in its place, two reads a pass, counted the same.
        (15 * 60 + 55, 0, 6, 6, 0, 0),
        # No read slot left (162 used, the reserve free). Mid-session the pass reads nothing.
        (11 * 60, 162, 0, 0, 0, 3),
        # 15:55: the trim reads nothing either (no trim is under way), and takes nothing from
        # the exit reserve.
        (15 * 60 + 55, 162, 0, 0, 3, 3),
    ],
)
def test_the_margin_trims_pair_takes_the_two_read_slots_of_the_pass(
    tmp_path: Path,
    minute_et: int,
    used: int,
    sent: int,
    counted: int,
    trim_unread: int,
    pass_unread: int,
) -> None:
    """A lane with a guard over three coverage passes: calls sent against calls counted.

    Regular session, 180 a minute, one position with its stop at the broker, a pass on every
    tick. Every call sent to the lane's broker over the three passes is set against the
    slots its budget counted for them. (Before, at 15:55: six sent and none counted, with
    read room or without.)
    """
    sims = _resting_sims("RTH")
    sim = sims[_ACCOUNT]
    sim.open_position("AMD", 10, "50.00")
    seen: dict[str, Any] = {}

    def host_budget(ctx: SimpleNamespace) -> None:
        for each in ctx.farm.lanes.values():
            each.rate_budget = risk.ProtectiveExitRateBudget(180)

    def start(ctx: SimpleNamespace) -> None:
        lane = ctx.farm.lanes[_ACCOUNT]
        assert lane.margin_snapshot is not None  # the trim does not skip the lane for that
        _set_used(lane, used)
        seen["from"] = len(sim.call_log)
        seen["counters"] = dict(lane.counters)

    def after_three_passes(ctx: SimpleNamespace) -> None:
        lane = ctx.farm.lanes[_ACCOUNT]
        seen["sent"] = collections.Counter(call.name for call in sim.call_log[seen["from"] :])
        seen["counted"] = _used(lane) - used
        before = seen.pop("counters")
        seen["trim_unread"] = lane.counters.get("regt_eod_trim_unread_total", 0) - before.get(
            "regt_eod_trim_unread_total", 0
        )
        seen["pass_unread"] = lane.counters.get("coverage_pass_unread_total", 0) - before.get(
            "coverage_pass_unread_total", 0
        )
        seen["stop"] = int(tiers._stop_cover_qty(sim, "AMD"))

    _supervise(
        tmp_path,
        sims,
        {2: host_budget, 5: start, 8: after_three_passes},
        ticks=9,
        scan=False,
        session="RTH",
        minute_et=minute_et,
    )
    lists = {"get_all_positions": sent // 2, "get_orders": sent // 2} if sent else {}
    assert seen == {
        "from": seen["from"],
        "sent": lists,
        "counted": counted,
        "trim_unread": trim_unread,
        "pass_unread": pass_unread,
        "stop": 10,
    }


def _a_lane_to_trim(
    root: Path,
) -> tuple[pf.PaperFarmCoordinator, FaultInjectingAlpacaSim, execution.Guard]:
    """15:50 New York time: 3000 shares on four times margin, of which 1500 may stay overnight."""
    trim_utc = datetime(2026, 11, 30, 20, 50, tzinfo=UTC)
    sim = FaultInjectingAlpacaSim(
        start=trim_utc,
        session="RTH",
        wash_trade_model="documented",
        replace_pending="until_completed",
    )
    sim.set_account(equity="100000", last_equity="100000", multiplier="4")
    sim.set_asset("NVDA", marginable=True, margin_requirement_long="25")
    sim.set_price("NVDA", "133.33")
    sim.open_position("NVDA", 3000, "133.33")
    others = {acct: FaultInjectingAlpacaSim(start=trim_utc) for acct in _LANES[1:]}
    farm = pf.PaperFarmCoordinator(root, alpaca_clients={_ACCOUNT: sim, **others})
    runner.refresh_accounts(farm, sim.now, "RTH", publish=False)
    guards: dict[str, execution.Guard] = {}
    (guard,) = execution.adopt_unmanaged_broker_positions(
        farm, guards, session="RTH", now_utc=sim.now
    )
    execution.ensure_native_protective_stops(farm, guards, session="RTH", now_utc=sim.now)
    guard.last_stop_replace_mono = 0.0
    farm.lanes[_ACCOUNT].rate_budget = risk.ProtectiveExitRateBudget(180)  # the host's budget
    return farm, sim, guard


def _use_at(lane: pf.AlpacaPaperLane, now_s: float, used: int) -> None:
    """Put the lane at exactly ``used`` slots in use at ``now_s`` (the simulator's clock)."""
    _set_used(lane, used, now_s=now_s)


def test_a_trim_does_not_start_on_a_lane_with_no_read_slot(tmp_path: Path) -> None:
    """15:50, a position over its overnight limit, and its lane has no two read slots.

    The trim's pair is not read: no call goes out, the stop rests at its full size, no trim
    is under way, and the skip is counted and tagged. (Before, the pair took no slot and the
    trim started whatever the lane's use.) With two read slots the trim starts and the pair
    has taken them.
    """
    farm, sim, guard = _a_lane_to_trim(tmp_path)
    lane = farm.lanes[_ACCOUNT]
    guards = {"NVDA": guard}
    now_s = sim.now.timestamp()
    _use_at(lane, now_s, 161)  # one read slot
    calls = len(sim.call_log)
    acts = execution.reconcile_eod_regt_trims(farm, guards, session="RTH", now_utc=sim.now)
    assert acts == [f"{_ACCOUNT}:*:READ_DEFERRED"]
    assert len(sim.call_log) == calls and _used(lane, now_s) == 161
    assert guard.regt_trim_target_qty is None and guard.regt_trim_reserved_exit_ts is None
    assert tiers._stop_cover_qty(sim, "NVDA") == 3000
    assert lane.counters["regt_eod_trim_unread_total"] == 1
    _use_at(lane, now_s, 160)  # two read slots
    acts = execution.reconcile_eod_regt_trims(farm, guards, session="RTH", now_utc=sim.now)
    assert acts == [f"{_ACCOUNT}:NVDA:REGT_TRIM_STOP_RESIZE_PENDING"]
    assert guard.regt_trim_target_qty == 1500
    # The pair, a fresh by-ID check, the resize and the slot taken ahead for the trim.
    assert [c.name for c in sim.call_log[calls:]][-2:] == ["get_order_by_id", "replace_order_by_id"]
    assert _used(lane, now_s) == 165 and lane.counters["regt_eod_trim_unread_total"] == 1


def test_a_trim_under_way_reads_its_pair_whatever_the_lanes_read_room(tmp_path: Path) -> None:
    """The stop is sized down for the trim and the lane then runs out of read slots.

    The shares to trim stand outside the stop until the trim order is sent, so the pair of
    a lane with a trim under way does not wait for read room: it is read on the exit reserve
    in its floored form, then without a slot under the lane's cap, each counted. Only with
    the cap used up is it not read (counted), and the next pass tries again. The trim order
    then goes out on the slot taken ahead for it. (Before, the pair took no slot at all.)
    """
    farm, sim, guard = _a_lane_to_trim(tmp_path)
    lane = farm.lanes[_ACCOUNT]
    guards = {"NVDA": guard}
    now_s = sim.now.timestamp()

    assets: dict[Any, Any] = {}  # the supervisor's cache of asset rows

    def a_pass() -> tuple[list[str], list[str], int]:
        calls, used = len(sim.call_log), _used(lane, now_s)
        acts = execution.reconcile_eod_regt_trims(
            farm, guards, session="RTH", now_utc=sim.now, asset_cache=assets
        )
        return acts, [call.name for call in sim.call_log[calls:]], _used(lane, now_s) - used

    lists = ["get_all_positions", "get_orders"]
    acts, sent, counted = a_pass()
    assert acts == [f"{_ACCOUNT}:NVDA:REGT_TRIM_STOP_RESIZE_PENDING"]
    assert guard.regt_trim_target_qty == 1500
    pending = [f"{_ACCOUNT}:NVDA:REGT_TRIM_PENDING_REPLACE"]  # the resize is not done yet
    assert guard.regt_trim_reserved_exit_ts is not None  # a slot taken ahead for the trim
    assert sent[:2] == lists and counted == 5
    assert sent[-2:] == ["get_order_by_id", "replace_order_by_id"]

    # No read slot, the reserve free: the pair on the reserve in its floored form.
    _use_at(lane, now_s, 162)
    acts, sent, counted = a_pass()
    assert (acts, sent, counted) == (pending, lists, 2)
    assert lane.counters["regt_eod_trim_reserve_reads_total"] == 2
    # The reserve at its floor (the four slots kept for order calls): no slot, under the cap.
    _use_at(lane, now_s, 176)
    acts, sent, counted = a_pass()
    assert (acts, sent, counted) == (pending, lists, 0)
    assert lane.counters["regt_eod_trim_unslotted_reads_total"] == 2
    assert len(lane.__dict__["_exit_unslotted_stamps"]) == 2
    # The cap used up: not read, counted, nothing decided on this pass.
    lane.__dict__["_exit_unslotted_stamps"].extend(
        [now_s] * (execution.EXIT_UNSLOTTED_READS_MAX_PER_MINUTE - 2)
    )
    acts, sent, counted = a_pass()
    assert (acts, sent, counted) == ([f"{_ACCOUNT}:*:READ_DEFERRED"], [], 0)
    assert lane.counters["regt_eod_trim_unread_total"] == 1
    assert guard.regt_trim_target_qty == 1500  # still under way

    # The resize is done at the broker and two reads fit under the cap again: the trim order
    # goes out on the slot taken ahead, with the lane at its four kept slots.
    sim.complete_replace()
    for _ in range(execution.EXIT_UNSLOTTED_READS_MAX_PER_MINUTE - 2):
        lane.__dict__["_exit_unslotted_stamps"].pop()
    acts, sent, counted = a_pass()
    assert acts == [f"{_ACCOUNT}:NVDA:REGT_TRIM_SUBMITTED"] and sent[:2] == lists
    assert counted == 0 and guard.regt_trim_reserved_exit_ts is None
    assert lane.counters["regt_eod_trim_unslotted_reads_total"] == 4
    assert lane.counters["regt_eod_trims"] == 1


def test_a_lane_full_through_the_close_has_its_last_skipped_trim_start_on_record(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """A position over its overnight limit on a lane with no read slot from 15:58 to the close.

    Every pass skips the trim's start: counted on the lane and logged with the time of the
    pass, the last one before the close included. No position list was read, so the line
    carries what the process holds: the Reg-T buying power of the lane's last margin snapshot
    and its age (here negative: the account stood above its overnight limit). Nothing was
    sent, the stop rests at its full size, and the position is carried over the close
    untrimmed; after the close the trim does not run.
    """
    farm, sim, guard = _a_lane_to_trim(tmp_path)
    lane = farm.lanes[_ACCOUNT]
    guards = {"NVDA": guard}
    # 3000 shares at 133.33 on 100000 of equity, of which twice the equity may stay
    # overnight. The simulator's account row does not work out its Reg-T buying power from
    # its positions, so the snapshot the lane holds is given the broker's figure for it.
    assert lane.margin_snapshot is not None
    lane.margin_snapshot = lane.margin_snapshot.model_copy(
        update={"regt_buying_power_usd": Decimal("-199990.00")}
    )
    start = datetime(2026, 11, 30, 20, 58, tzinfo=UTC)  # 15:58 New York time
    lane.margin_snapshot_at = start - timedelta(seconds=20)
    calls = len(sim.call_log)
    passes = [start + timedelta(seconds=2 * n) for n in range(60)]  # to 15:59:58
    with caplog.at_level("WARNING", logger="tier0_sota.live.execution"):
        for now in passes:
            _use_at(lane, now.timestamp(), 176)  # the lane is held full
            acts = execution.reconcile_eod_regt_trims(farm, guards, session="RTH", now_utc=now)
            assert acts == [f"{_ACCOUNT}:*:READ_DEFERRED"]
    assert len(sim.call_log) == calls  # nothing read, nothing sent
    assert lane.counters["regt_eod_trim_unread_total"] == 60
    skips = [r.getMessage() for r in caplog.records if "EOD Reg-T trim skips" in r.getMessage()]
    assert len(skips) == 60
    assert skips[-1] == (
        f"EOD Reg-T trim skips {_ACCOUNT} on the pass of 2026-11-30T20:59:58+00:00 (skip 60): "
        "no slot for its pair of lists and no trim under way; the next pass tries again. "
        "Margin snapshot held (138 s old): Reg-T buying power "
        f"{lane.margin_snapshot.regt_buying_power_usd} USD, negative: above its overnight limit "
        "at that snapshot"
    )
    # Carried over the close: untrimmed, its stop at the full size, no trim under way.
    assert guard.regt_trim_target_qty is None and tiers._stop_cover_qty(sim, "NVDA") == 3000
    carried = sim.inspect_position("NVDA")
    assert carried is not None and carried.qty == "3000"
    after_close = execution.reconcile_eod_regt_trims(
        farm, guards, session="AFTER_HOURS", now_utc=passes[-1] + timedelta(seconds=2)
    )
    assert after_close == [] and len(sim.call_log) == calls


def test_supervise_rest_keepalive_fallback_opt_in_drives_guard_deterministically(
    tmp_path: Path,
) -> None:
    """_supervise pins REST fallback by default and exercises keepalive deterministically on opt-in.

    1. Default _supervise pins GUARD_PRICE_REST_FALLBACK_SECS well above wall-clock jitter so a
       slow runner crossing the 2.0 s production threshold does not poll default _FreshQuotes(100.0)
       and ratchet an AMD 50.00 guard's stop above broker price.
    2. Opting in with GUARD_PRICE_REST_FALLBACK_SECS=0.0 and a matching quote client drives the
       REST keepalive path deterministically with zero faults and intact stop coverage.
    """
    # Part 1: Default _supervise resists a simulated 10 s slow-runner monotonic stall.
    sims_default = _resting_sims()
    sim_default = sims_default[_ACCOUNT]
    sim_default.open_position("AMD", 10, "50.00")

    def age_guard_clock(ctx: SimpleNamespace) -> None:
        ctx.guards["AMD"].supervised_since_mono -= 10.0

    run_default = _supervise(
        tmp_path / "default-pinned",
        sims_default,
        {1: age_guard_clock},
        ticks=4,
    )
    assert run_default.status["data_plane"]["rest_polls"] == 0
    assert run_default.status["supervision_faults"]["rest_poll"] == 0
    assert tiers._stop_cover_qty(sim_default, "AMD") == 10

    # Part 2: Explicit opt-in with GUARD_PRICE_REST_FALLBACK_SECS=0.0 exercises REST keepalive.
    sims_opt_in = _resting_sims()
    sim_opt_in = sims_opt_in[_ACCOUNT]
    sim_opt_in.open_position("AMD", 10, "50.00")
    sim_opt_in.set_price("AMD", "50.50")

    class _AmdQuotes:
        def __init__(self) -> None:
            self.calls = 0

        def get_stock_latest_quote(self, request: Any) -> dict[str, Any]:
            self.calls += 1
            symbols = request.symbol_or_symbols
            wanted = [symbols] if isinstance(symbols, str) else list(symbols)
            quote = SimpleNamespace(bid_price=50.50, ask_price=50.51, timestamp=datetime.now(UTC))
            return dict.fromkeys(wanted, quote)

    quotes = _AmdQuotes()
    run_opt_in = _supervise(
        tmp_path / "opt-in-rest",
        sims_opt_in,
        {},
        ticks=4,
        constants={"GUARD_PRICE_REST_FALLBACK_SECS": 0.0, "GUARD_REST_POLL_SECS": 0.0},
        data_client=quotes,
    )
    assert quotes.calls >= 1
    assert run_opt_in.status["data_plane"]["rest_polls"] >= 1
    assert run_opt_in.status["supervision_faults"]["rest_poll"] == 0
    guard = run_opt_in.ctx.guards["AMD"]
    assert guard.last_price_source == "REST_QUOTE"
    assert guard.last_price == Decimal("50.50")
    assert tiers._stop_cover_qty(sim_opt_in, "AMD") == 10


def test_the_code_from_a_print_at_the_stop_to_the_exit_order_stays_fast(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Two prints at the stop, timed from the stream's callback until the exit order is sent.

    In the time: our own code. Most of it is one write to the ledger on disk. Not in the time:
    the network, the broker, the wait for the supervisor's lock while other work holds it, and
    the one-second pause between two runs of the ladder.
    """
    symbols = ("AMD", "MU", "NVDA", "PLTR", "TSLA")
    sim = tiers._live_sim(session=_SESSION)
    for symbol in symbols:
        sim.open_position(symbol, 10, "100.00")
    submit = sim.submit_order
    sent: dict[str, float] = {}
    took: list[float] = []

    def note_and_submit(request: Any) -> Any:
        sent[request.client_order_id] = time.perf_counter()
        return submit(request)

    monkeypatch.setattr(sim, "submit_order", note_and_submit)

    def fall_to_the_stop(ctx: SimpleNamespace) -> None:
        for symbol in symbols:
            (resting,) = tiers._resting_stops(sim, symbol)
            stop = Decimal(str(resting.stop_price))
            sim.set_price(symbol, str(stop))
            started = time.perf_counter()
            for _ in range(2):  # the first run cancels the resting stop, the second sells
                ctx.guards[symbol].last_exit_check = 0.0
                ctx.sip.deliver(symbol, stop)
            (exit_order,) = _exit_orders(sim, symbol)
            took.append(sent[exit_order.client_order_id] - started)

    tiers._run_p3_supervisor(
        tmp_path, sim, session=_SESSION, cadence=3600.0, ticks=2, script={2: fall_to_the_stop}
    )
    # Usually 0.02 s. Load on the machine only adds time, so the fastest of the five counts.
    assert min(took) < 0.2, took
