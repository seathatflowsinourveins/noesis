"""External fills on the funded timer, with no scanner, real broker or live opt-in."""

from __future__ import annotations

from datetime import datetime, timedelta
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from alpaca.trading.enums import OrderStatus
from tests import test_live_tiers as tiers
from tests.alpaca_sim import FaultInjectingAlpacaSim

from tier0_sota.live import execution
from tier0_sota.live import paper_farm as pf

pytestmark = pytest.mark.usefixtures("no_live_broker_access")

_SYMBOL = "ZZEXT"


@pytest.mark.parametrize("session", ["RTH", "AFTER_HOURS"])
def test_stop_in_adoption_cycle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, session: str
) -> None:
    """Measure against the actual timer loop, including its post-adoption broker reads."""
    sim = tiers._live_sim(session=session)
    adopted: list[tuple[datetime, execution.Guard]] = []
    observed: list[tuple[datetime, bool, bool]] = []
    adopt = execution.adopt_unmanaged_broker_positions

    def owner_fill() -> None:
        sim.open_position(_SYMBOL, 3, "100")

    def record_adoption(*args: Any, **kwargs: Any) -> list[execution.Guard]:
        guards = adopt(*args, **kwargs)
        adopted.extend((sim.virtual_clock.now, g) for g in guards)
        return guards

    def next_cycle() -> None:
        if adopted:
            guard = adopted[0][1]
            process = guard.lane.supervised_stops.get(guard.client_id)
            observed.append(
                (
                    sim.virtual_clock.now,
                    tiers._stop_cover_qty(sim, _SYMBOL) == 3,
                    process is not None and process.status == "ARMED",
                )
            )
        sim.advance(1)

    monkeypatch.setattr(execution, "adopt_unmanaged_broker_positions", record_adoption)
    run = tiers._run_live_supervisor_on_timer(
        tmp_path,
        sim,
        session=session,
        script={
            2: owner_fill,
            3: next_cycle,
            4: next_cycle,
            5: next_cycle,
        },
        ticks=4,
    )
    assert run.lane.live_execution_enabled is False
    assert run.status["stop_coverage"]["reconcile_faults"] == 0
    ((start, guard),) = adopted
    assert guard.adopted_external and guard.entered_session == session
    assert run.lane.counters["stop_attaches"] == 1
    (stop,) = tiers._resting_stops(sim, _SYMBOL)
    assert stop.status is (OrderStatus.NEW if session == "RTH" else OrderStatus.ACCEPTED)
    # A resting GTC is dormant outside RTH. Require process supervision then as well.
    windows = [
        (cycle, (stamp - start).total_seconds())
        for cycle, (stamp, resting, armed) in enumerate(observed)
        if resting and (session == "RTH" or armed)
    ]
    assert windows and windows[0] == (0, 0.0), observed


def test_uncovered_adoption_keeps_entries_held(tmp_path: Path) -> None:
    sim = tiers._live_sim(session="RTH")
    sim.reject_next_order(times=10)

    def owner_fill() -> None:
        sim.open_position(_SYMBOL, 3, "100")

    run = tiers._run_live_supervisor_on_timer(
        tmp_path,
        sim,
        session="RTH",
        script={2: owner_fill},
        ticks=4,
    )
    assert run.lane.live_execution_enabled is False
    assert run.lane.counters["adopted_external"] == 1
    assert sim.calls("submit_order") and not tiers._resting_stops(sim, _SYMBOL)
    assert tiers._position_qty(sim, _SYMBOL) == 3
    assert run.status["entry_hold"]["held"] is True
    assert run.status["entry_hold"]["positions"] == [f"{run.lane.account}:{_SYMBOL}"]


def test_adoption_across_close_distinguishes_native_and_process_stops(tmp_path: Path) -> None:
    sim = tiers._live_sim(session="RTH")
    close = sim.virtual_clock.next_instant_in("AFTER_HOURS")
    sim.set_time(close - timedelta(seconds=2))
    sim.open_position(_SYMBOL, 3, "100")
    farm, lane = tiers._live_farm(tmp_path, sim)
    start = sim.virtual_clock.now
    (guard,) = execution.adopt_unmanaged_broker_positions(farm, {}, session="RTH", now_utc=start)
    assert guard.adopted_external and lane.live_execution_enabled is False
    (stop,) = tiers._resting_stops(sim, _SYMBOL)
    assert stop.status is OrderStatus.NEW and stop.submitted_at == start
    assert guard.client_id not in lane.supervised_stops
    sim.advance(2)
    assert sim.virtual_clock.session == "AFTER_HOURS"
    guard.on_price(Decimal("100"), "AFTER_HOURS")
    assert lane.supervised_stops[guard.client_id].status == "ARMED"
    assert sim.mutating_call_count == 1


def test_working_owner_stop_survives_adoption(tmp_path: Path) -> None:
    sim = tiers._live_sim(session="RTH")
    sim.open_position(_SYMBOL, 3, "100")
    owner = sim.submit_order(tiers._sell_stop(_SYMBOL, 3, 99.9))
    farm, lane = tiers._live_farm(tmp_path, sim)
    guards: dict[str, execution.Guard] = {}
    (guard,) = execution.adopt_unmanaged_broker_positions(farm, guards, session="RTH")
    execution.ensure_native_protective_stops(
        farm, guards, session="RTH", now_utc=sim.virtual_clock.now
    )
    assert lane.live_execution_enabled is False
    assert guard.adopted_external and guard.child.id == str(owner.id)
    assert sim.mutating_call_count == 1  # Only the owner's original stop.
    (resting,) = tiers._resting_stops(sim, _SYMBOL)
    assert resting.id == owner.id and resting.status is OrderStatus.NEW


def test_paper_adoption_preserves_entry_permission(tmp_path: Path) -> None:
    clients = {acct: FaultInjectingAlpacaSim(session="RTH") for acct in pf.ALPACA_LANE_PROFILES}
    farm = pf.PaperFarmCoordinator(tmp_path, alpaca_clients=clients)
    lane = next(iter(farm.lanes.values()))
    assert lane.entry_hold_reason("AUTONOMOUS_ENTRY") is None
    sim = clients[lane.account]
    sim.open_position(_SYMBOL, 3, "100")
    sim.fail_next("submit_order", 429)
    (guard,) = execution.adopt_unmanaged_broker_positions(farm, {}, session="RTH")
    assert guard.adopted_external and not tiers._resting_stops(sim, _SYMBOL)
    assert len(sim.calls("submit_order")) == 1
    guard.next_stop_attach_mono = 0
    execution.ensure_native_protective_stops(farm, {_SYMBOL: guard}, session="RTH", now_utc=sim.now)
    assert len(sim.calls("submit_order")) == 2
    assert tiers._stop_cover_qty(sim, _SYMBOL) == Decimal(3)
    execution.drive_guard_price(guard, Decimal("100"), "RTH", trade_ts=sim.now, now_utc=sim.now)
    for kind, status in (
        ("market", "partially_filled"),
        ("limit", "partially_filled"),
        ("market", "pending_new"),
        ("limit", "pending_replace"),
        ("limit", "held"),
    ):
        order = SimpleNamespace(
            symbol=_SYMBOL,
            side="sell",
            status=status,
            type=kind,
            client_order_id="exit-regt-trim-synthetic",
            qty="4",
            filled_qty="1",
            id="trim",
            time_in_force="day",
        )
        rows, gaps = execution._coverage_rows(
            farm,
            {_SYMBOL: guard},
            {lane.account: {_SYMBOL: sim.get_open_position(_SYMBOL)}},
            {lane.account: [order]},
            session="RTH",
            now_utc=sim.now,
        )
        assert rows[0]["exit_in_flight_shares"] == 3
        assert rows[0]["unprotected_shares_count"] == 3
        assert rows[0]["synthetically_supervised_shares"] == 0
        if status == "partially_filled":
            assert gaps == []
            assert rows[0]["unprotected_reason"] == "RTH_EXIT_UNFILLED"
    assert lane.entry_hold_reason("AUTONOMOUS_ENTRY") is None


def test_process_arming_alone_never_grants_coverage(tmp_path: Path) -> None:
    sim = tiers._live_sim(session="AFTER_HOURS")
    sim.open_position(_SYMBOL, 3, "100")
    farm, lane = tiers._live_farm(tmp_path, sim)
    guards: dict[str, execution.Guard] = {}
    now = sim.virtual_clock.now
    (guard,) = execution.adopt_unmanaged_broker_positions(
        farm, guards, session="AFTER_HOURS", now_utc=now
    )

    def check(expected: int) -> None:
        record = execution.build_lossless_coverage_record(
            farm,
            guards,
            tiers._broker_positions(sim),
            session="AFTER_HOURS",
            now_utc=now,
            last_feed_trade={},
        )
        (row,) = record["share_protection_table"]
        assert row["process_only_armed_shares"] == record["process_only_armed_shares"] == expected
        assert record["synthetically_supervised_shares"] == 0  # No eligible print yet.
        assert record["unprotected_shares_count"] == 3
        assert record["all_shares_protected"] is False
        assert record["entry_hold_positions"] == [f"{lane.account}:{_SYMBOL}"]

    check(3)
    armed = lane.supervised_stops[guard.client_id]
    lane.supervised_stops[guard.client_id] = armed.model_copy(update={"qty": 1})
    check(1)
    lane.supervised_stops[guard.client_id] = armed.model_copy(update={"status": "TRIGGERED"})
    check(0)
    lane.supervised_stops[guard.client_id] = armed.model_copy(update={"session": "PRE_MARKET"})
    check(0)
    lane.supervised_stops[guard.client_id] = armed.model_copy(update={"broker_order_id": "prior"})
    check(0)
    assert sim.mutating_call_count == 0
    lane.supervised_stops[guard.client_id] = armed
    execution.ensure_native_protective_stops(farm, guards, session="AFTER_HOURS", now_utc=now)
    assert tiers._stop_cover_qty(sim, _SYMBOL) == 3
    check(3)  # The resting GTC cannot execute in this session.
    execution.drive_guard_price(
        guard,
        Decimal("100"),
        "AFTER_HOURS",
        trade_ts=now - timedelta(seconds=120),
        source="REST_QUOTE",
        now_utc=now,
    )
    rows, gaps = execution._coverage_rows(
        farm,
        guards,
        tiers._broker_positions(sim),
        {lane.account: sim.inspect_orders("open", _SYMBOL)},
        session="AFTER_HOURS",
        now_utc=now,
    )
    assert rows[0]["unprotected_reason"] == "PROCESS_ONLY_DATA_STALE"
    assert rows[0]["unprotected_shares_count"] == 3
    assert rows[0]["process_only_armed_shares"] == 3
    assert rows[0]["synthetically_supervised_shares"] == 0
    assert gaps == [f"{lane.account}:{_SYMBOL}"]
