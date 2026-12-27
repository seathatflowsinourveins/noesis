"""Item 960 A2. Scripted acceptance, lost responses and delayed visibility."""

from __future__ import annotations

import asyncio
import contextlib
import json
import threading
from collections.abc import Callable
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest import mock
from uuid import uuid4

import pytest
from alpaca.common.exceptions import RetryException
from alpaca.common.rest import RESTClient
from alpaca.data.enums import DataFeed
from alpaca.trading.enums import OrderStatus, OrderType
from alpaca.trading.requests import TrailingStopOrderRequest
from requests import Response
from tests import test_item835_exit_ladder_reads as reads
from tests import test_item851_trim_close as trim
from tests import test_live_tiers as tiers
from tests.alpaca_sim import FaultInjectingAlpacaSim as Sim
from tests.alpaca_sim import _api_error
from tests.test_item960_coverage_admission import _flat

from tier0_sota.live import execution as ex
from tier0_sota.live import paper_farm as pf

pytestmark = pytest.mark.usefixtures("no_live_broker_access")


@pytest.mark.parametrize("route", ["scanner", "same_side"])
@pytest.mark.parametrize("fault", ["timeout", "nested"])
def test_paper_consumer_keeps_guard(tmp_path: Path, route: str, fault: str) -> None:
    submit = Sim.submit_order
    seed = tiers._seed_closed_round_trip
    sent = []

    def accept(sim: Sim, request: Any) -> Any:
        order = submit(sim, request)
        sent.append(order.client_order_id)
        if fault == "timeout":
            sim.fail_next("get_order_by_client_id", 503)
            raise TimeoutError("ack lost")
        sim.fail_next("get_order_by_id", 503)
        return order

    with (
        mock.patch.object(Sim, "submit_order", accept),
        mock.patch.object(
            tiers, "_seed_closed_round_trip", lambda lane, sym, _side: seed(lane, sym, "LONG")
        ),
    ):
        run = tiers._drive_paper_supervisor(tmp_path, reverse_candidate=route == "same_side")
    assert len(sent) == 1
    assert (
        sum(lane.counters.get("entry_handoff_pending", 0) for lane in run.farm.lanes.values()) == 1
    )
    assert run.status["managed_symbols"] == [run.symbol]
    assert sum(tiers._stop_cover_qty(s, run.symbol) for s in run.sims.values()) > 0
    assert ("REENTRY" in run.entry_origins[0]) == (route == "same_side")


def _reverse(root: Path, sim: Sim) -> dict[str, Any]:
    sim.set_price("NVDA", "100")
    sim.set_asset("NVDA", shortable=True, easy_to_borrow=True)
    farm, lane = tiers._live_farm(root, sim)
    lane.start_equity = Decimal("100000")
    lane.equity_verified_at = sim.now.timestamp()
    (root / tiers._TCA_MANIFEST).write_text(json.dumps(tiers._MEASURED_TCA_RECEIPT))
    (root / tiers._SCAN_MANIFEST).write_text(
        json.dumps(tiers._scan_with_one_mover("RTH", "SHORT", now_utc=sim.now)[0])
    )
    reverse = ex.PendingReverseCandidate(
        source_symbol="NVDA",
        source_side="LONG",
        source_client_id="owner-1",
        reverse_symbol="NVDA",
        reverse_side="SHORT",
        reverse_origin="OWNER_LINEAGE_DIRECT_SHORT_ETB",
        fallback_inverse_symbol="NVDS",
        session="RTH",
        natr_pct=Decimal("0.02"),
        spread_bps=Decimal("1"),
        trigger_px=Decimal(100),
        armed_at_utc=sim.now.isoformat(),
        enqueued_at_utc=sim.now.isoformat(),
        preferred_account=lane.account,
        paper_only=False,
        entry_authority="OWNER_LINEAGE",
    )
    return dict(
        farm=farm,
        manifest_dir=root,
        data=tiers._FreshQuotes(sim.now),
        trade=SimpleNamespace(symbol="NVDA", price=100, timestamp=sim.now),
        feed=DataFeed.SIP,
        session="RTH",
        guards={},
        pending_reverses={"NVDA": reverse},
        reentry_cooldowns={},
        now_utc=sim.now,
        coverage_snapshot=_flat(sim.now) | {"observed_mono": ex.time.monotonic()},
    )


def _dispatch(args: dict[str, Any]) -> tuple[bool, str]:
    decision = {"admitted": True, "symbol_quality_tier": "TIER_1_MEGA_FLAGSHIP_LIQUID"}
    with (
        mock.patch.object(ex, "evaluate_mtf_decisive_entry", return_value=decision),
    ):
        return ex.admit_pending_reverse_on_tick(**args)


@pytest.mark.parametrize("fault", ["timeout", "nested", "interrupt"])
def test_owner_reverse_partial_without_another_print(tmp_path: Path, fault: str) -> None:
    sim = tiers._live_sim(session="RTH", start=datetime.now(UTC), auto_fill=False)
    args = _reverse(tmp_path, sim)
    submit = sim.submit_order
    sent = []

    def accept(request: Any) -> Any:
        order = submit(request)
        if not sent:
            sent.append(order)
            sim.fill_partial(order.id, 2)
            if fault == "nested":
                sim.fail_next("get_order_by_id", 503)
            elif fault == "interrupt":
                raise KeyboardInterrupt()
            else:
                sim.fail_next("get_order_by_client_id", 404)
                raise TimeoutError("ack lost")
        return order

    with (
        mock.patch.object(sim, "submit_order", accept),
        pytest.raises(
            {"timeout": TimeoutError, "nested": ex.APIError, "interrupt": KeyboardInterrupt}[fault]
        ),
    ):
        _dispatch(args)
    assert not args["pending_reverses"]
    guard = args["guards"]["NVDA"]
    assert guard.client_id == sent[0].client_order_id
    assert guard.entry_origin == "OWNER_LINEAGE_DIRECT_SHORT_ETB_AUTO_REVERSE"
    assert tiers._stop_cover_qty(sim, "NVDA") == 2
    assert not _dispatch(args)[0]
    assert len([c for c in sim.calls("submit_order") if c.payload["side"] == "sell"]) == 1
    tiers._cover(args["farm"], args["guards"], "RTH")
    assert guard.pending_entry_qty is None
    assert tiers._stop_cover_qty(sim, "NVDA") == 2


def _missing(root: Path) -> tuple[Any, Any, Any, Any]:
    sim = tiers._live_sim(session="RTH", start=datetime.now(UTC), auto_fill=False)
    args = _reverse(root, sim)
    submit = sim.submit_order

    def accept(request: Any) -> Any:
        submit(request)
        sim.fail_next("get_order_by_client_id", 404)
        raise TimeoutError("ambiguous")

    with (
        mock.patch.object(sim, "submit_order", accept),
        mock.patch.object(sim, "get_orders", return_value=[]),
        pytest.raises(TimeoutError),
    ):
        _dispatch(args)
    farm = args["farm"]
    guard = args["guards"]["NVDA"]
    farm.symbol_lock.reconcile({})
    assert farm.symbol_lock.snapshot() == {"NVDA": guard.lane.account}
    assert guard.pending_entry_qty and not guard.lifecycle_closed
    return sim, farm, guard, sim.get_order_by_client_id(guard.client_id)


@pytest.mark.parametrize("first", ["parent", "position"])
def test_cold_pending_requires_matching_generation(tmp_path: Path, first: str) -> None:
    sim, farm, old, order = _missing(tmp_path)
    sim.fill(order.id)
    farm, lane = tiers._live_farm(tmp_path, sim)
    positions = tiers._broker_positions(sim)
    guards = ex.restore_guards(farm, {lane.account: {}})
    guard = guards["NVDA"]
    assert guard.client_id == old.client_id and not guard.adopted_external
    if first == "position":
        stale = sim.get_order_by_client_id(old.client_id).model_copy(
            update={"client_order_id": "prior"}
        )
        with mock.patch.object(sim, "get_order_by_client_id", return_value=stale):
            tiers._cover(farm, guards, "RTH")
    else:
        ex.ensure_native_protective_stops(
            farm,
            guards,
            session="RTH",
            now_utc=sim.now,
            snapshots={lane.account: ([], sim.get_orders())},
        )
    assert guard.pending_entry_qty and not guard.lifecycle_closed
    assert ex.restore_guards(farm, positions)["NVDA"].pending_entry_qty
    tiers._cover(farm, guards, "RTH")
    assert guard.pending_entry_qty is None
    assert tiers._stop_cover_qty(sim, "NVDA") == abs(tiers._position_qty(sim, "NVDA"))
    assert len(sim.calls("submit_order")) == 1


def test_late_fill_and_duplicate_across_session(tmp_path: Path) -> None:
    sim, farm, guard, order = _missing(tmp_path)
    guards = {"NVDA": guard}
    sim.fill_partial(order.id, 2)
    sim.defer_cancels(order.id, show_pending_cancel=True)
    tiers._cover(farm, guards, "RTH")
    pending = sim.get_order_by_client_id(guard.client_id)
    assert pending.status.value == "pending_cancel" and Decimal(pending.filled_qty) == 2
    assert ex._order_remaining_qty(pending) == Decimal(order.qty) - 2
    sim.fill_partial(order.id, 1)
    sim.complete_cancel(order.id)
    sim.set_session("AFTER_HOURS")
    for _ in range(2):
        tiers._cover(farm, guards, "AFTER_HOURS")
        assert tiers._position_qty(sim, "NVDA") == -3
        assert Decimal(guard.parent.filled_qty) == 3
    assert guard.pending_entry_qty is None
    assert tiers._stop_cover_qty(sim, "NVDA") == 3
    guard.last_trade_ts = sim.now
    guard.last_price_mono = ex.time.monotonic()
    guard.last_price = Decimal(100)
    rows, _ = ex._coverage_rows(
        farm,
        guards,
        tiers._broker_positions(sim),
        {guard.lane.account: sim.get_orders()},
        session="AFTER_HOURS",
        now_utc=sim.now,
    )
    assert rows[0]["executable_stop_cover_shares"] == 0
    assert rows[0]["synthetically_supervised_shares"] == 3
    assert rows[0]["unprotected_shares_count"] == 0
    assert len([c for c in sim.calls("submit_order") if c.payload["side"] == "sell"]) == 1
    assert not rows[0]["exit_in_flight"]


@pytest.mark.parametrize("case", ["before", "refused", "accepted"])
def test_reverse_outcomes(tmp_path: Path, case: str) -> None:
    sim = tiers._live_sim(session="RTH", start=datetime.now(UTC))
    args = _reverse(tmp_path, sim)
    lane = next(iter(args["farm"].lanes.values()))
    if case == "accepted":
        assert _dispatch(args) == (True, "AUTO_REVERSE_DISPATCHED")
        assert not args["pending_reverses"]
        assert tiers._stop_cover_qty(sim, "NVDA") > 0
        return
    if case == "before":
        with (
            mock.patch.object(lane, "broker_submit", side_effect=PermissionError),
            pytest.raises(PermissionError),
        ):
            _dispatch(args)
        assert not sim.calls("submit_order")
    else:
        sim.fail_next("submit_order", 422)
        with pytest.raises(ex.APIError):
            _dispatch(args)
        assert len(sim.calls("submit_order")) == 1
        assert not args["pending_reverses"]
    assert not args["guards"] and not args["farm"].symbol_lock.snapshot()
    assert tiers._open_ledger_rows(lane) == 0
    assert not tiers._resting_stops(sim, "NVDA")


def test_paper_reverse_sdk_retry_same_identity(tmp_path: Path) -> None:
    sim = Sim(session="RTH", start=datetime.now(UTC))
    args = _reverse(tmp_path, tiers._live_sim(session="RTH", start=sim.now))
    sim.set_price("NVDA", "100")
    sim.set_asset("NVDA", shortable=True, easy_to_borrow=True)
    sims = tiers._paper_sims()
    sims["ALPACA_PA1"] = sim
    farm = pf.PaperFarmCoordinator(tmp_path, alpaca_clients=sims)
    args["farm"] = farm
    args["pending_reverses"]["NVDA"] = replace(
        args["pending_reverses"]["NVDA"],
        preferred_account="ALPACA_PA1",
        paper_only=True,
        entry_authority="AUTONOMOUS",
        reverse_origin="DIRECT_SHORT_ETB",
    )
    wire = mock.Mock(side_effect=[RetryException(), TimeoutError("lost")])
    sdk = mock.Mock(
        _retry=1,
        _retry_wait=0,
        _base_url="https://synthetic.invalid",
        _api_version="v2",
        _one_request=wire,
    )

    def send(request: Any) -> Any:
        RESTClient._request(
            sdk, "POST", "/orders", data={"client_order_id": request.client_order_id}
        )

    with (
        mock.patch.object(sim, "submit_order", side_effect=send) as application,
        pytest.raises(TimeoutError),
    ):
        _dispatch(args)
    assert not _dispatch(args)[0]
    cid = args["guards"]["NVDA"].client_id
    assert application.call_count == 1
    assert [call.args[2]["json"]["client_order_id"] for call in wire.call_args_list] == [cid, cid]
    assert not args["pending_reverses"]
    guard = args["guards"]["NVDA"]
    assert (
        ex._pyramid_in_memory_preflight_reason(guard.lane, guard, session="RTH", minute_et=630)[0]
        == "ENTRY_HANDOFF_PENDING"
    )


@pytest.mark.parametrize("session", ["AFTER_HOURS", "RTH"])
def test_recovered_terminal_entry_can_exit(tmp_path: Path, session: str) -> None:
    sim, farm, guard, order = _missing(tmp_path)
    sim.fill(order.id)
    sim.set_session(session)
    tiers._cover(farm, {"NVDA": guard}, session)
    assert guard.parent.status.value == "filled"
    assert guard.pending_entry_qty is None
    for stop in tiers._resting_stops(sim, "NVDA"):
        sim.external_cancel(stop.id)
    guard.triggered = True
    _, schedule = ex.engine.select_pooled_trailing_schedule(guard.natr)
    guard._run_exit_ladder(
        Decimal("101"),
        session,
        profile=ex.engine.get_session_protection_profile(session, schedule),
        force_exit=True,
        now_utc=sim.now,
    )
    buys = [
        c
        for c in sim.calls("submit_order")
        if c.payload["side"] == "buy" and c.payload["type"] != "stop"
    ]
    assert len(buys) == 1 and Decimal(str(buys[0].payload["qty"])) == Decimal(order.qty)


@pytest.mark.parametrize("remaining", [0, 2])
def test_terminal_inventory_after_intervening_exit(tmp_path: Path, remaining: int) -> None:
    sim, farm, guard, order = _missing(tmp_path)
    sim.fill(order.id)
    for stop in tiers._resting_stops(sim, "NVDA"):
        sim.external_cancel(stop.id)
    sim.open_position("NVDA", Decimal(order.qty) - remaining, "100")
    sim.advance(ex._FRESH_FILL_SETTLE_SECS)
    actions = ex.ensure_native_protective_stops(
        farm, {"NVDA": guard}, session="RTH", now_utc=sim.now
    )
    assert guard.pending_entry_qty is None
    assert not any(tag.endswith(":ENTRY_HANDOFF_PENDING") for tag in actions)
    assert guard.lifecycle_closed is (remaining == 0)
    assert tiers._open_ledger_rows(guard.lane) == int(remaining > 0)
    assert bool(farm.symbol_lock.snapshot()) is bool(remaining)
    if remaining:
        assert Decimal(guard.parent.filled_qty) == remaining
        assert tiers._stop_cover_qty(sim, "NVDA") == remaining
    else:
        assert ex.restore_guards(farm, {guard.lane.account: {}}) == {}


@pytest.mark.parametrize("cold", [False, True])
@pytest.mark.parametrize("case", ["flip", "canceled", "expired", "rejected"])
def test_pending_releases_unrelated_inventory(tmp_path: Path, cold: bool, case: str) -> None:
    sim, farm, guard, order = _missing(tmp_path)
    if case == "flip":
        sim.fill(order.id)
        for stop in tiers._resting_stops(sim, "NVDA"):
            sim.external_cancel(stop.id)
        sim.open_position("NVDA", Decimal(order.qty) + 2, "100")
    else:
        sim.external_cancel(order.id)
        sim.open_position("NVDA", -2, "100")
    terminal = sim.inspect_order(order.id)
    if case != "flip":
        terminal = terminal.model_copy(update={"status": case})
    positions = tiers._broker_positions(sim)
    with (
        mock.patch.object(sim, "get_order_by_client_id", return_value=terminal),
        mock.patch.object(sim, "get_order_by_id", return_value=terminal),
    ):
        if cold:
            farm, lane = tiers._live_farm(tmp_path, sim)
        else:
            lane = guard.lane
            tiers._cover(farm, {"NVDA": guard}, "RTH")
            assert guard.lifecycle_closed and guard.pending_entry_qty is None
        guards = ex.restore_guards(farm, positions)
    assert guards == {} and not tiers._open_ledger_rows(lane)
    assert farm.symbol_lock.snapshot() == {}
    (adopted,) = ex.adopt_unmanaged_broker_positions(
        farm, guards, positions=positions, session="RTH"
    )
    assert adopted.client_id != guard.client_id
    assert adopted.side == ("LONG" if case == "flip" else "SHORT")
    assert tiers._stop_cover_qty(sim, "NVDA") == 2
    restored = ex.restore_guards(farm, positions)
    assert restored["NVDA"].client_id == adopted.client_id


@pytest.mark.parametrize("case", ["fresh", "working", "unknown_time", "exit_filled"])
def test_pending_flat_404_requires_settled_chain(tmp_path: Path, case: str) -> None:
    sim, farm, guard, order = _missing(tmp_path)
    sim.fill(order.id)
    parent = sim.get_order_by_id(order.id, ex.GetOrderByIdRequest(nested=True))
    child = parent.legs[0]
    sim.external_cancel(child.id)
    sim.open_position("NVDA", Decimal(order.qty), "100")
    if case == "working":
        sim.advance(ex._FRESH_FILL_SETTLE_SECS + 1)
    else:
        status = "filled" if case == "exit_filled" else "canceled"
        parent.legs = [child.model_copy(update={"status": status})]
    if case == "unknown_time":
        parent = parent.model_copy(update={"filled_at": None})
    with mock.patch.object(sim, "get_order_by_id", return_value=parent):
        ex._reconcile_entry_handoff(guard, [], [], sim.now)
    closed = case == "exit_filled"
    assert guard.lifecycle_closed is closed
    assert bool(guard.pending_entry_qty) is not closed
    assert bool(farm.symbol_lock.snapshot()) is not closed
    assert tiers._open_ledger_rows(guard.lane) == int(not closed)
    if case == "fresh":
        ex._reconcile_entry_handoff(
            guard, [], [], sim.now + timedelta(seconds=ex._FRESH_FILL_SETTLE_SECS)
        )
        assert guard.lifecycle_closed and not farm.symbol_lock.snapshot()


@pytest.mark.parametrize("status", ["canceled", "expired"])
def test_pending_partial_flat_404_uses_terminal_time(tmp_path: Path, status: str) -> None:
    sim, farm, guard, order = _missing(tmp_path)
    sim.fill_partial(order.id, 1)
    sim.external_cancel(order.id)
    sim.open_position("NVDA", 1, "100")
    parent = sim.get_order_by_id(order.id, ex.GetOrderByIdRequest(nested=True))
    assert parent.filled_at is None and parent.canceled_at is not None
    if status == "expired":
        parent = parent.model_copy(
            update={"status": status, "expired_at": parent.canceled_at, "canceled_at": None}
        )
    with (
        mock.patch.object(sim, "get_order_by_client_id", return_value=parent),
        mock.patch.object(sim, "get_order_by_id", return_value=parent),
    ):
        ex._reconcile_entry_handoff(guard, [], [], sim.now)
        assert guard.pending_entry_qty and farm.symbol_lock.snapshot()
        sim.advance(ex._FRESH_FILL_SETTLE_SECS)
        ex._reconcile_entry_handoff(guard, [], [], sim.now)
    assert guard.lifecycle_closed and guard.pending_entry_qty is None
    assert not farm.symbol_lock.snapshot() and not tiers._open_ledger_rows(guard.lane)


def _pending_paper(root: Path) -> tuple[dict[str, Sim], ex.Guard]:
    """Synthetic PAPER clients and a journaled working entry, before its handoff."""
    sims = reads._resting_sims("RTH")
    sim = sims[reads._ACCOUNT]
    sim.set_price("NVDA", "100")
    farm = pf.PaperFarmCoordinator(root, alpaca_clients=sims)
    lane = farm.lanes[reads._ACCOUNT]
    lane.start_equity = Decimal("100000")
    lane.equity_verified_at = sim.now.timestamp()
    assert lane.submit_guarded_entry(
        symbol="NVDA",
        side="LONG",
        ref_price=Decimal(100),
        session="RTH",
        max_qty=1,
        client_order_id="noesis-entry-pending",
        handoff_pending=True,
        now_s=sim.now.timestamp(),
    )
    guard = ex.restore_guards(farm, {})["NVDA"]
    assert guard.pending_entry_qty == 1
    return sims, guard


@pytest.mark.parametrize("finish_first", [True, False])
def test_pending_entry_and_legacy_oco_cold_load_and_independent_clear(
    tmp_path: Path, finish_first: bool
) -> None:
    sims, guard = _pending_paper(tmp_path)
    confirmed = sims[reads._ACCOUNT].now
    cid = guard.client_id
    guard.paper_oco_legacy_id = "legacy"
    guard.paper_oco_confirmed_at = confirmed
    guard.save()

    def payload() -> dict[str, Any] | None:
        with ex.open_bounded_duckdb(guard.lane.duckdb_path, read_only=True) as db:
            row = db.execute(
                "SELECT reconcile_reverse_state FROM paper_entry_decisions WHERE client_order_id=?",
                [cid],
            ).fetchone()
        assert row
        return json.loads(row[0]) if row[0] else None

    saved = payload()
    assert saved and saved["pending_entry_cid"] == cid
    assert saved["paper_oco_legacy_id"] == "legacy"
    assert datetime.fromisoformat(saved["paper_oco_confirmed_at"]) == confirmed
    cold = pf.PaperFarmCoordinator(tmp_path, alpaca_clients=sims)
    guard = ex.restore_guards(cold, {})["NVDA"]
    assert guard.client_id == cid and guard.pending_entry_qty == 1
    assert guard.paper_oco_legacy_id == "legacy" and guard.paper_oco_confirmed_at == confirmed
    if finish_first:
        ex._finish_entry_handoff(guard)
        remaining = payload()
        assert remaining and "pending_entry_cid" not in remaining
        assert remaining["paper_oco_legacy_id"] == "legacy"
        assert remaining["paper_oco_confirmed_at"] == saved["paper_oco_confirmed_at"]
    guard.paper_oco_legacy_id = guard.paper_oco_confirmed_at = None
    guard.save()
    if not finish_first:
        remaining = payload()
        assert remaining and remaining["pending_entry_cid"] == cid
        assert "paper_oco_legacy_id" not in remaining and "paper_oco_confirmed_at" not in remaining
        ex._finish_entry_handoff(guard)
        guard.save()
    assert payload() is None

    with ex.open_bounded_duckdb(guard.lane.duckdb_path) as db:
        db.execute(
            "UPDATE paper_entry_decisions SET reconcile_reverse_state=? WHERE client_order_id=?",
            [json.dumps({"reconcile_context": {"era": "older"}}), cid],
        )
    old = ex.restore_guards(pf.PaperFarmCoordinator(tmp_path, alpaca_clients=sims), {})["NVDA"]
    assert old.reconcile_context == {"era": "older"} and old.pending_entry_qty is None
    assert old.paper_oco_legacy_id is None and old.paper_oco_confirmed_at is None


@pytest.mark.parametrize("triggered", [False, True])
def test_inverted_pending_read_sequence_preserves_slots(tmp_path: Path, triggered: bool) -> None:
    sims, guard = _pending_paper(tmp_path)
    sim, lane = sims[reads._ACCOUNT], guard.lane
    sim.fill(sim.get_order_by_client_id(guard.client_id).id)
    guard.triggered = triggered
    budget = ex.risk.ProtectiveExitRateBudget(200)
    lane.rate_budget = budget
    for stamp in [40.125, 40, *([100] * 176)]:
        assert ex._consume_read_slot(lane, stamp)
    positions, orders = sim.get_all_positions(), sim.get_orders()
    sim.reset_call_log()
    ex._reconcile_entry_handoff(guard, positions, orders, datetime.fromtimestamp(100, UTC))
    assert not sim.mutating_call_count
    if triggered:
        assert lane.counters["entry_handoff_exit_reserve_reads_total"] == 2
        assert len(sim.calls()) == 2 and guard.pending_entry_qty is None
    else:
        assert not sim.calls() and guard.pending_entry_qty == 1
        assert lane.counters["reads_deferred_total"] == 1
        for _ in range(2):
            assert budget.try_consume(100, is_exit=False)
    assert not budget.try_consume(100, is_exit=False)
    for _ in range(20):
        assert budget.try_consume(100, is_exit=True)
    assert not budget.try_consume(100, is_exit=True)


def test_pending_restore_charges_the_paper_pass_clock(tmp_path: Path) -> None:
    sims, guard = _pending_paper(tmp_path)
    sim = sims[reads._ACCOUNT]
    sim.external_cancel(sim.get_order_by_client_id(guard.client_id).id)
    sim.open_position("NVDA", 2, "100")
    cold = pf.PaperFarmCoordinator(tmp_path, alpaca_clients=sims)
    budget = ex.risk.ProtectiveExitRateBudget(200)
    cold.lanes[reads._ACCOUNT].rate_budget = budget
    positions = {reads._ACCOUNT: {"NVDA": sim.get_open_position("NVDA")}}
    assert not ex.restore_guards(cold, positions, now_utc=datetime.fromtimestamp(40, UTC))
    # All three restore reads expire exactly when the pass reaches t=100.
    for _ in range(197):
        assert budget.try_consume(99.999, is_exit=True)
    assert not budget.try_consume(99.999, is_exit=True)
    for _ in range(3):
        assert budget.try_consume(100, is_exit=True)
    assert not budget.try_consume(100, is_exit=True)


def test_pending_guard_save_preserves_siblings_on_finish(tmp_path: Path) -> None:
    _sim, _farm, guard, _order = _missing(tmp_path)
    guard.reconcile_context = {"observation": "keep", "nested": {"generation": 7}}
    guard.peak_reverse_armed = True
    guard.save()

    def payload() -> dict[str, Any]:
        with ex.open_bounded_duckdb(guard.lane.duckdb_path, read_only=True) as db:
            row = db.execute(
                "SELECT reconcile_reverse_state FROM paper_entry_decisions WHERE client_order_id=?",
                [guard.client_id],
            ).fetchone()
        assert row
        return json.loads(row[0])

    assert payload()["pending_entry_cid"] == guard.client_id
    ex._finish_entry_handoff(guard)
    saved = payload()
    assert "pending_entry_cid" not in saved and guard.pending_entry_qty is None
    assert saved["reconcile_context"] == guard.reconcile_context and saved["peak_reverse_armed"]


@pytest.mark.parametrize("expire", [False, True])
def test_pending_repeg_keeps_lifecycle_across_replacements(tmp_path: Path, expire: bool) -> None:
    from tier0_sota.live import paper_farm as pf

    sims = tiers._paper_sims()
    sim = sims["ALPACA_PA1"] = Sim(session="RTH", start=datetime.now(UTC), auto_fill=False)
    sim.set_price("NVDA", "100.46")
    farm = pf.PaperFarmCoordinator(tmp_path, alpaca_clients=sims)
    lane = farm.lanes["ALPACA_PA1"]
    cid = "noesis-repeg-lifecycle"
    limit = Decimal("100.25")
    placed = lane.submit_guarded_entry(
        symbol="NVDA",
        side="LONG",
        ref_price=Decimal("100.40"),
        session="RTH",
        client_order_id=cid,
        entry_limit_override=limit,
    )
    assert placed
    guard = ex.restore_guards(farm, {acct: {} for acct in farm.lanes})["NVDA"]
    repeg = ex.PendingEntryRepeg(
        lane=lane,
        symbol="NVDA",
        side="LONG",
        session="RTH",
        client_order_id=cid,
        broker_order_id=placed["broker_order_id"],
        initial_limit_price=limit,
        current_limit_price=limit,
        hard_limit_price=Decimal("100.45"),
        qty=placed["qty"],
        submitted_mono=1.0,
        ttl_secs=15.0 if expire else None,
    )
    data = SimpleNamespace(
        get_stock_latest_quote=lambda _: {
            "NVDA": SimpleNamespace(bid_price=100.00, ask_price=100.40)
        }
    )
    for step in (1, 2, 3):
        previous = repeg.client_order_id
        outcome = ex.reconcile_pending_entry_repeg(
            repeg, data=data, feed=DataFeed.SIP, now_mono=step * 10.0
        )
        if expire and step == 2:
            assert outcome == "TTL_CANCELED_UNFILLED"
            assert sim.inspect_order(repeg.broker_order_id).status.value == "canceled"
            return
        assert outcome == "REPEGGED"
        sim.complete_replace()
        assert repeg.client_order_id != previous and guard.client_id == cid
        assert repeg.matches_guard(guard)
    # The third order can still be refused when it is answered. Done is when it took over.
    assert repeg.replacing and not repeg.completed
    outcome = ex.reconcile_pending_entry_repeg(repeg, data=data, feed=DataFeed.SIP, now_mono=40.0)
    assert outcome == "MAX_REPEGS_REACHED" and repeg.completed and repeg.repeg_count == 3
    guard.pending_entry_qty = Decimal("1")
    assert not repeg.matches_guard(guard)
    guard.pending_entry_qty = None
    guard.client_id = "other-lifecycle"
    assert not repeg.matches_guard(guard)


@pytest.mark.parametrize("terminal", [True, False])
def test_triggered_pending_exit_read_reserve(tmp_path: Path, terminal: bool) -> None:
    sim, _farm, guard, order = _missing(tmp_path)
    if terminal:
        sim.fill(order.id)
    else:
        sim.fill_partial(order.id, 1)
    guard.triggered = True
    lane = guard.lane
    now = sim.now.timestamp()
    for _ in range(ex.unused_entry_modify_rpm_headroom(lane, now)):
        assert lane.rate_budget.try_consume(now, is_exit=False)
    ex._reconcile_entry_handoff(guard, sim.get_all_positions(), sim.get_orders(), sim.now)
    assert lane.counters["entry_handoff_exit_reserve_reads_total"] == 2
    assert lane.rate_budget.try_consume(now, is_exit=True)
    assert not sim.calls("cancel_order_by_id")
    assert (guard.pending_entry_qty is None) is terminal
    assert (guard.parent.status.value == "filled") is terminal


def test_cold_flip_needs_matching_terminal_reads(tmp_path: Path) -> None:
    sim, _farm, original, order = _missing(tmp_path)
    sim.fill(order.id)
    for stop in tiers._resting_stops(sim, "NVDA"):
        sim.external_cancel(stop.id)
    sim.open_position("NVDA", Decimal(order.qty) + 2, "100")
    farm, lane = tiers._live_farm(tmp_path, sim)
    positions = tiers._broker_positions(sim)
    for method in ("get_orders", "get_order_by_id"):
        sim.fail_next(method, 503)
        guards = ex.restore_guards(farm, positions)
        assert guards["NVDA"].client_id == original.client_id
        assert guards["NVDA"].pending_entry_qty and tiers._open_ledger_rows(lane) == 1
        assert farm.symbol_lock.snapshot() == {"NVDA": lane.account}
    assert ex.restore_guards(farm, positions) == {}
    assert not farm.symbol_lock.snapshot() and not tiers._open_ledger_rows(lane)


def test_pending_unfilled_timeout_and_clean_close(tmp_path: Path) -> None:
    sim, farm, guard, order = _missing(tmp_path)
    guards = {"NVDA": guard}

    def check() -> list[str]:
        return ex.ensure_native_protective_stops(farm, guards, session="RTH", now_utc=sim.now)

    sim.advance(59)
    actions = check()
    assert not any(tag.endswith(":FLAT") for tag in actions)
    assert not any(tag.rsplit(":", 1)[1] in ex._REBUILD_ACTIONS for tag in actions)
    assert not sim.calls("cancel_order_by_id")
    assert ex._lanes_owed_a_stop_check(guards, fill_events=1) != ex._lanes_owed_a_stop_check(
        guards, fill_events=2
    )
    sim.advance(1)
    check()
    assert sim.inspect_order(order.id).status.value == "canceled"
    assert len(sim.calls("cancel_order_by_id")) == 1
    actions = check()
    assert guard.lifecycle_closed and guard.pending_entry_qty is None
    assert not any(tag.endswith(":ENTRY_HANDOFF_PENDING") for tag in actions)
    assert not farm.symbol_lock.snapshot()
    assert not tiers._open_ledger_rows(guard.lane)


@pytest.mark.parametrize("missing", [None, ""])
def test_missing_fill_data_does_not_strand_unfilled_cancel(tmp_path: Path, missing: Any) -> None:
    sim, _farm, guard, order = _missing(tmp_path)
    sim.advance(61)
    for status in ("new", "canceled"):
        observed = sim.inspect_order(order.id).model_copy(
            update={"filled_qty": missing, "status": status}
        )
        with (
            mock.patch.object(sim, "get_order_by_client_id", return_value=observed),
            mock.patch.object(sim, "get_order_by_id", return_value=observed),
        ):
            ex._reconcile_entry_handoff(guard, [], [], sim.now)
    assert len(sim.calls("cancel_order_by_id")) == 1
    assert guard.lifecycle_closed and guard.pending_entry_qty is None


def test_second_read_failure_preserves_guard_and_separates_reserve(tmp_path: Path) -> None:
    sim, _farm, guard, order = _missing(tmp_path)
    guard.archetype = "RECOVERY_TEST"
    guard.macro_regime = 1
    guard.spread_bps = Decimal("7")
    guard.parent = order
    guard._synthetic_parent = False
    guards = {"NVDA": guard}
    lane = guard.lane
    for _ in range(ex.unused_entry_modify_rpm_headroom(lane, sim.now.timestamp())):
        assert lane.rate_budget.try_consume(sim.now.timestamp(), is_exit=False)
    sim.fail_next("get_order_by_id", 503)
    with pytest.raises(ex.APIError):
        ex._fetch_submitted_guard(guards, "NVDA", sim.now)
    assert guards["NVDA"] is guard and guard._synthetic_parent
    assert guard.archetype == "RECOVERY_TEST" and guard.macro_regime == 1 and guard.spread_bps == 7
    assert lane.counters["entry_recovery_reserve_reads_total"] == 2
    assert not lane.counters.get("coverage_pass_reserve_reads_total")
    assert guard.pending_entry_qty is not None


@pytest.mark.parametrize("left", [1, 2])
def test_pending_read_headroom_is_atomic(tmp_path: Path, left: int) -> None:
    sim, _farm, guard, _order = _missing(tmp_path)
    lane = guard.lane
    now = sim.now.timestamp()
    for _ in range(ex.unused_entry_modify_rpm_headroom(lane, now) - left):
        assert lane.rate_budget.try_consume(now, is_exit=False)
    calls = len(sim.calls())
    ex._reconcile_entry_handoff(guard, [], [], sim.now)
    assert len(sim.calls()) == calls
    assert ex.unused_entry_modify_rpm_headroom(lane, now) == left
    assert lane.rate_budget.try_consume(now, is_exit=True)


def test_pending_stop_pass_only_spends_reserve_for_new_fill(tmp_path: Path) -> None:
    sims = reads._resting_sims()
    sim = sims[reads._ACCOUNT]
    sim.set_price("NVDA", "100.00")
    seen: dict[str, Any] = {}

    def entry(ctx: SimpleNamespace) -> None:
        lane = ctx.farm.lanes[reads._ACCOUNT]
        lane.rate_budget = ex.risk.ProtectiveExitRateBudget(180)
        cid = "noesis-entry-pending-fill"
        result = lane.submit_guarded_entry(
            symbol="NVDA",
            side="LONG",
            ref_price=Decimal("100"),
            session="PRE_MARKET",
            client_order_id=cid,
            handoff_pending=True,
        )
        assert result
        seen["id"] = result["broker_order_id"]
        ex._recover_entry_handoff(lane, ctx.guards, cid, datetime.now(UTC))

    def starve(ctx: SimpleNamespace) -> None:
        assert ctx.guards["NVDA"].pending_entry_qty is not None
        reads._set_used(ctx.farm.lanes[reads._ACCOUNT], 175)
        seen["before"] = len(sim.call_log)

    def fill(ctx: SimpleNamespace) -> None:
        seen["unfilled_reads"] = reads._read_names(sim, seen["before"])
        sim.fill(seen["id"])
        order = SimpleNamespace(id=seen["id"], symbol="NVDA", side="buy", status="filled")
        event = SimpleNamespace(event="fill", order=order, timestamp=datetime.now(UTC))
        asyncio.run(ctx.drive.trade_updates.handler(event))

    def after(ctx: SimpleNamespace) -> None:
        counters = ctx.farm.lanes[reads._ACCOUNT].counters
        seen["rebuild"] = counters.get("rebuild_reserve_reads_total", 0)
        seen["coverage"] = counters.get("coverage_pass_reserve_reads_total", 0) + counters.get(
            "coverage_pass_unslotted_reads_total", 0
        )
        seen["stop"] = tiers._stop_cover_qty(sim, "NVDA")

    reads._supervise(
        tmp_path,
        sims,
        {3: entry, 5: starve, 8: fill, 10: after},
        ticks=11,
        scan=False,
        trade_updates=True,
    )
    assert seen["unfilled_reads"] == [] and seen["rebuild"] == 0
    assert seen["coverage"] == 2 and seen["stop"] == tiers._position_qty(sim, "NVDA") > 0


def test_pending_lock_normalization_and_conflict() -> None:
    from tier0_sota.live.paper_farm import CrossLaneSymbolLock

    lock = CrossLaneSymbolLock()
    assert lock.try_claim("nvda", "pa1")
    with pytest.raises(PermissionError):
        lock.retain_entry(" Nvda ", "pa2", "foreign")
    lock.retain_entry(" Nvda ", " pa1 ", "original")
    lock.settle_entry("NVDA", "PA1", "stale")
    lock.reconcile({})
    assert lock.snapshot() == {"NVDA": "PA1"}
    lock.settle_entry("nvda ", " pa1", "original")
    lock.release("NVDA", "PA1")
    assert not lock.snapshot()


# ------------------------------------------------------------ W-1650: an order is sent once

_LOST: dict[str, Any] = {"504": 504, "timeout": "timeout", "broken": ConnectionError("reset")}
# How the answer is lost, and how many look-ups after it get none either.
_SILENT = [("504", 0), ("timeout", 1), ("broken", 0), ("504", 3), ("timeout", 60)]
_PROGRAMS = pytest.mark.parametrize("live", [False, True], ids=["paper", "live"])


class _Clock:
    """Both clocks of the process, moved by hand only: a slow computer changes nothing."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.passed = 0.0
        wall, mono = ex.time.time(), ex.time.monotonic()
        monkeypatch.setattr(ex.time, "time", lambda: wall + self.passed)
        monkeypatch.setattr(ex.time, "monotonic", lambda: mono + self.passed)

    def tick(self, *sims: Sim, seconds: float = 1.0) -> None:
        self.passed += seconds
        for sim in sims:
            sim.advance(seconds)


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> _Clock:
    sleep = ex.time.sleep

    def short(seconds: float) -> None:
        # The library waits 3 s between its tries; a locked ledger is retried in milliseconds.
        assert seconds < 0.1, f"slept {seconds} s with the lock held"
        sleep(seconds)

    monkeypatch.setattr(ex.time, "sleep", short)
    return _Clock(monkeypatch)


def _holding(
    root: Path, live: bool, *, side: str = "LONG", session: Any = "RTH", script: Any = None
) -> tuple[Any, Sim, dict[str, Any]]:
    """Ten shares under supervision. ``script`` sets the broker up ahead of the first stop."""
    kwargs: dict[str, Any] = {
        "session": session,
        "start": datetime.now(UTC),
        "replace_pending": "never",
    }
    if live:
        sim = tiers._live_sim(**kwargs)
        farm: Any = tiers._live_farm(root, sim)[0]
    else:
        sims = {acct: Sim(**kwargs) for acct in pf.ALPACA_LANE_PROFILES}
        sim, farm = sims["ALPACA_PA1"], pf.PaperFarmCoordinator(root, alpaca_clients=sims)
    sim.set_asset("NVDA", shortable=True, easy_to_borrow=True)
    sim.open_position("NVDA", 10 if side == "LONG" else -10, "100.00")
    if script is not None:
        script(sim)
    guards: dict[str, Any] = {}
    ex.adopt_unmanaged_broker_positions(farm, guards, session=session)
    return farm, sim, guards


def _sound(sim: Sim, side: str = "LONG") -> None:
    """Never more sold, or promised to a working closing order, than is held."""
    held = tiers._position_qty(sim, "NVDA") * (1 if side == "LONG" else -1)
    closing = ex.OrderSide.SELL if side == "LONG" else ex.OrderSide.BUY
    working = sum(
        Decimal(str(o.qty)) - Decimal(str(o.filled_qty))
        for o in sim.inspect_orders("open", "NVDA")
        if o.side is closing and o.status is not OrderStatus.HELD  # it waits, and reserves nothing
    )
    assert held >= 0 and working <= held


def _sales(sim: Sim) -> list[Any]:
    """Every closing order sent, whatever became of it."""
    return [c for c in sim.calls("submit_order") if c.payload["type"] in ("market", "limit")]


def _ids(calls: list[Any]) -> set[str]:
    return {str(call.payload["client_order_id"]) for call in calls}


def _arrive(sim: Sim, call: Any) -> None:
    """The request of ``call`` reaches the broker now, after the sender gave up on it."""
    try:
        sim.post("/orders", dict(call.payload))
    except ex.APIError as exc:
        assert exc.status_code in (403, 422)
    sim.call_log.pop()  # the log keeps what the program sends


def _breach(sim: Sim, guard: Any, session: str = "RTH") -> Decimal:
    """The price goes through the stop level, and the first run of the exit clears the stop."""
    price = guard.stop * (Decimal("0.99") if guard.side == "LONG" else Decimal("1.01"))
    price = price.quantize(Decimal("0.01"))
    with mock.patch.object(sim, "auto_fill", False):
        sim.set_price("NVDA", price)
        guard._set_triggered()  # as when the broker's own stop did not go off
        tiers._tick(guard, price, session)
    assert not tiers._resting_stops(sim, "NVDA") and not _sales(sim)
    return price


@_PROGRAMS
@pytest.mark.parametrize("side", ["LONG", "SHORT"])
@pytest.mark.parametrize(("lost", "silent"), _SILENT)
def test_exit_that_arrived_is_not_sent_again(
    tmp_path: Path, clock: _Clock, live: bool, side: str, lost: str, silent: int
) -> None:
    """The answer to the exit is lost and the look-ups fail too: once, three times, a minute."""
    _farm, sim, guards = _holding(tmp_path, live, side=side)
    guard = guards["NVDA"]
    price = _breach(sim, guard)
    sim.reset_call_log()
    sim.fail_next("submit_order", _LOST[lost], applied=True)
    if silent:
        sim.fail_next("get_order_by_client_id", 503, times=silent)
    for _ in range(silent + 4):
        clock.tick(sim)
        tiers._tick(guard, price, "RTH")
        _sound(sim, side)
    assert tiers._position_qty(sim, "NVDA") == 0
    assert len(_sales(sim)) == 1
    assert guard.exit_refusal_count == 0


@_PROGRAMS
@pytest.mark.parametrize("side", ["LONG", "SHORT"])
@pytest.mark.parametrize("late", ["never", "before the next try", "after it"])
def test_exit_that_did_not_arrive_goes_again_under_its_id(
    tmp_path: Path, clock: _Clock, live: bool, side: str, late: str
) -> None:
    """ "Not found", and then the first one arrives after all: the broker takes an id once."""
    _farm, sim, guards = _holding(tmp_path, live, side=side)
    guard = guards["NVDA"]
    price = _breach(sim, guard)
    stops = sim.inspect_orders("all", "NVDA")
    sim.reset_call_log()
    sim.fail_next("submit_order", "timeout")
    clock.tick(sim)
    tiers._tick(guard, price, "RTH")
    assert tiers._position_qty(sim, "NVDA") != 0
    assert guard.protection_fault_code == "EXIT_UNCONFIRMED"
    (first,) = _sales(sim)
    if late == "before the next try":
        with mock.patch.object(sim, "auto_fill", False):
            _arrive(sim, first)
            # The ladder's own look-up came a moment too early.
            sim.fail_next("get_order_by_client_id", 404)
            clock.tick(sim)
            tiers._tick(guard, price, "RTH")
        assert sim.calls("submit_order")[-1].outcome == "error:422"
        assert guard.exit_refusal_count == 0
    for _ in range(3):
        clock.tick(sim)
        tiers._tick(guard, price, "RTH")
        _sound(sim, side)
    if late == "after it":
        _arrive(sim, first)
        sim.set_price("NVDA", price)
    assert tiers._position_qty(sim, "NVDA") == 0
    # The one that came early held the shares back, so the ladder cancelled it and went on.
    assert len(_ids(_sales(sim))) == (2 if late == "before the next try" else 1)
    done = [o for o in sim.inspect_orders("all", "NVDA") if o.id not in {s.id for s in stops}]
    assert [str(o.filled_qty) for o in done if str(o.filled_qty) != "0"] == ["10"]


@_PROGRAMS
@pytest.mark.parametrize("code", [504, 429])
def test_next_try_of_an_exit_has_the_current_price(
    tmp_path: Path, clock: _Clock, live: bool, code: int
) -> None:
    _farm, sim, guards = _holding(tmp_path, live, session="AFTER_HOURS")
    guard = guards["NVDA"]
    guard._set_triggered()
    limits = []
    with mock.patch.object(sim, "auto_fill", False):
        sim.fail_next("submit_order", code)
        for price in ("90.00", "88.00"):
            clock.tick(sim)
            tiers._tick(guard, price, "AFTER_HOURS")
            limits.append(Decimal(str(_sales(sim)[-1].payload["limit_price"])))
    assert len(_sales(sim)) == 2 and len(_ids(_sales(sim))) == 1
    assert len(sim.inspect_orders("open", "NVDA")) == 1
    assert limits[1] < Decimal("88.00") < limits[0] < Decimal("90.00")


@_PROGRAMS
@pytest.mark.parametrize("side", ["LONG", "SHORT"])
@pytest.mark.parametrize(("lost", "silent"), _SILENT)
@pytest.mark.parametrize("arrives", ["at once", "late", "after the next try", "never"])
def test_lost_first_stop(
    tmp_path: Path, clock: _Clock, live: bool, side: str, lost: str, arrives: str, silent: int
) -> None:
    """Held shares get exactly one stop, on the first pass that gets an answer."""

    def script(sim: Sim) -> None:
        sim.fail_next("submit_order", _LOST[lost], applied=arrives == "at once")
        if silent:
            sim.fail_next("get_order_by_client_id", 503, times=silent)

    farm, sim, guards = _holding(tmp_path, live, side=side, script=script)
    guard = guards["NVDA"]
    (first,) = sim.calls("submit_order")
    passes = 0
    if arrives == "late":
        _arrive(sim, first)
    while tiers._stop_cover_qty(sim, "NVDA") != 10:
        passes += 1
        assert passes <= silent + 1
        clock.tick(sim, seconds=ex.STOP_COVERAGE_RECONCILE_SECS)
        actions = tiers._cover(farm, guards, "RTH")
        assert not any(a.endswith(":BACKOFF") for a in actions)
        _sound(sim, side)
    if arrives == "after the next try":
        _arrive(sim, first)
    for _ in range(3):
        clock.tick(sim, seconds=ex.STOP_COVERAGE_RECONCILE_SECS)
        tiers._cover(farm, guards, "RTH")
        _sound(sim, side)
    (stop,) = tiers._resting_stops(sim, "NVDA")
    assert _ids(sim.calls("submit_order")) == {stop.client_order_id}
    assert guard.stop_attach_fault_count == 0
    assert "NVDA" in guards and tiers._position_qty(sim, "NVDA") == (10 if side == "LONG" else -10)


@_PROGRAMS
@pytest.mark.parametrize(("lost", "silent"), _SILENT)
@pytest.mark.parametrize("arrived", [False, True])
def test_lost_raise_of_a_stop(
    tmp_path: Path, clock: _Clock, live: bool, lost: str, arrived: bool, silent: int
) -> None:
    """The old stop or its successor, never both and never none, and the raise is made up for."""
    farm, sim, guards = _holding(tmp_path, live)
    guard = guards["NVDA"]
    (old,) = tiers._resting_stops(sim, "NVDA")
    sim.set_price("NVDA", "110.00")
    sim.fail_next("replace_order_by_id", _LOST[lost], applied=arrived)
    if silent:
        sim.fail_next("get_order_by_client_id", 503, times=silent)
    for _ in range(2 * silent + 8):
        clock.tick(sim, seconds=3)
        ex.drive_guard_price(guard, Decimal("110.00"), "RTH", trade_ts=sim.now, now_utc=sim.now)
        tiers._cover(farm, guards, "RTH")
        assert tiers._stop_cover_qty(sim, "NVDA") == 10
        _sound(sim)
    (stop,) = tiers._resting_stops(sim, "NVDA")
    assert Decimal(str(stop.stop_price)) > Decimal(str(old.stop_price))
    assert str(stop.id) == str(guard.child.id)
    assert Decimal(str(stop.stop_price)) == guard.stop
    assert not guard.triggered and len(sim.calls("submit_order")) == 1


@_PROGRAMS
def test_stop_fills_while_its_replacement_is_unknown(
    tmp_path: Path, clock: _Clock, live: bool
) -> None:
    farm, sim, guards = _holding(tmp_path, live)
    guard = guards["NVDA"]
    sim.set_price("NVDA", "110.00")
    sim.fail_next("replace_order_by_id", "timeout")
    sim.fail_next("get_order_by_client_id", 503, times=2)
    clock.tick(sim, seconds=3)
    ex.drive_guard_price(guard, Decimal("110.00"), "RTH", trade_ts=sim.now, now_utc=sim.now)
    assert guard.lane.unsettled_orders
    sim.set_price("NVDA", guard.stop - 1)
    assert tiers._position_qty(sim, "NVDA") == 0
    for _ in range(4):
        clock.tick(sim, seconds=3)
        tiers._tick(guard, guard.stop - 1, "RTH")
        tiers._cover(farm, guards, "RTH")
        assert tiers._position_qty(sim, "NVDA") == 0 and not sim.inspect_orders("open", "NVDA")
    assert not _sales(sim)


@_PROGRAMS
@pytest.mark.parametrize("lost", _LOST)
@pytest.mark.parametrize("arrived", [False, True])
def test_lost_cancel_of_the_stop_before_an_exit(
    tmp_path: Path, clock: _Clock, live: bool, lost: str, arrived: bool
) -> None:
    _farm, sim, guards = _holding(tmp_path, live)
    guard = guards["NVDA"]
    price = guard.stop - 1
    guard._set_triggered()
    with mock.patch.object(sim, "auto_fill", False):
        sim.set_price("NVDA", price)
    sim.fail_next("cancel_order_by_id", _LOST[lost], applied=arrived)
    with mock.patch.object(sim, "auto_fill", False):
        for _ in range(4):
            tiers._tick(guard, price, "RTH")
            _sound(sim)
            clock.tick(sim)
    assert not tiers._resting_stops(sim, "NVDA")
    assert len(sim.calls("cancel_order_by_id")) == (1 if arrived else 2)
    assert len(_sales(sim)) == 1


@_PROGRAMS
@pytest.mark.parametrize("lost", _LOST)
def test_lost_cancel_is_read_back(tmp_path: Path, clock: _Clock, live: bool, lost: str) -> None:
    _farm, sim, guards = _holding(tmp_path, live)
    lane = guards["NVDA"].lane
    (stop,) = tiers._resting_stops(sim, "NVDA")
    sim.fail_next("cancel_order_by_id", _LOST[lost])
    with pytest.raises(pf.OrderUnconfirmed):
        lane.broker_cancel(stop.id)  # it still works, so nobody may count on its shares
    sim.fail_next("cancel_order_by_id", _LOST[lost], applied=True)
    lane.broker_cancel(stop.id)
    assert not tiers._resting_stops(sim, "NVDA")


@_PROGRAMS
@pytest.mark.parametrize("side", ["LONG", "SHORT"])
@pytest.mark.parametrize("when", ["before", "during"])
def test_exit_does_not_wait_for_a_lost_stop(
    tmp_path: Path, clock: _Clock, live: bool, side: str, when: str
) -> None:
    """The first stop is lost, the price goes through its level, and then the stop turns up."""
    farm, sim, guards = _holding(
        tmp_path,
        live,
        side=side,
        script=lambda sim: (
            sim.fail_next("submit_order", "timeout"),
            sim.fail_next("get_order_by_client_id", 503),
        ),
    )
    guard = guards["NVDA"]
    (stop,) = sim.calls("submit_order")
    # The broker still sees the old price, so it takes the late stop.
    price = guard.stop * (Decimal("0.99") if side == "LONG" else Decimal("1.01"))
    price = price.quantize(Decimal("0.01"))
    with mock.patch.object(sim, "auto_fill", False):
        if when == "before":
            _arrive(sim, stop)
        for _ in range(4):
            clock.tick(sim)
            tiers._tick(guard, price, "RTH")
            _sound(sim, side)
            if when == "during" and _sales(sim):
                _arrive(sim, stop)
        assert len([c for c in _sales(sim) if c.outcome == "ok"]) == 1
    sim.set_price("NVDA", price)
    assert tiers._position_qty(sim, "NVDA") == 0 and not sim.inspect_orders("open", "NVDA")
    assert not tiers._cover(farm, {}, "RTH") and guard.lane.unsettled_orders


# The end-of-day sale. 2026-09-21, 15:50 New York: a regular day, ten minutes before the close.


def _ended_day(
    root: Path, clock: _Clock, side: str, live: bool
) -> tuple[Any, Sim, Any, dict[str, Any]]:
    farm, sim, guard = trim._position(root, side, funded=live)
    return farm, sim, guard, {trim._SYM: guard}


def _uncovered(farm: Any, sim: Sim, guard: Any) -> tuple[int, str | None]:
    """Shares without cover and the reason, as the status says it; the price itself is fresh."""
    guard.last_trade_ts, guard.last_price_mono = sim.now, ex.time.monotonic()
    guard.last_heartbeat_mono = guard.last_price_mono
    held = {guard.lane.account: {p.symbol: p for p in sim.get_all_positions()}}
    record = ex.build_lossless_coverage_record(
        farm,
        {trim._SYM: guard},
        held,
        session="RTH",
        now_utc=sim.now,
        last_feed_trade={},
        open_orders={guard.lane.account: sim.get_orders()},
    )
    assert record["all_shares_protected"] is False
    (row,) = record["share_protection_table"]
    return record["unprotected_shares_count"], row["unprotected_reason"]


def _trim_pass(farm: Any, sim: Sim, guards: dict[str, Any]) -> list[str]:
    return ex.reconcile_eod_regt_trims(farm, guards, session="RTH", now_utc=sim.now)


@_PROGRAMS
@pytest.mark.parametrize("side", ["LONG", "SHORT"])
@pytest.mark.parametrize("arrives", ["at once", "late", "after the next try", "never"])
@pytest.mark.parametrize("lost", ["504", "broken"])
def test_lost_full_sale_and_the_next_price(
    tmp_path: Path, clock: _Clock, live: bool, side: str, arrives: str, lost: str
) -> None:
    """The connection breaks after sending, a price comes: no second sale under another id."""
    farm, sim, guard, guards = _ended_day(tmp_path, clock, side, live)
    sim.auto_fill = True  # a market order of the regular session
    sim.fail_next("submit_order", _LOST[lost], applied=arrives == "at once")
    sim.fail_next("get_order_by_client_id", 503)
    assert _trim_pass(farm, sim, guards) == [
        f"{guard.lane.account}:{trim._SYM}:REGT_TRIM_SALE_UNCONFIRMED"
    ]
    (first,) = _sales(sim)
    if arrives == "late":
        _arrive(sim, first)
    for _ in range(3):
        clock.tick(sim)
        tiers._tick(guard, trim._PRICE, "RTH")
        if arrives == "after the next try":
            _arrive(sim, first)
        _trim_pass(farm, sim, guards)
        # Flat with the first price or tick after the loss, and never beyond.
        assert sim.inspect_position(trim._SYM) is None
    assert _ids(_sales(sim)) == _ids([first])
    assert len(_sales(sim)) == (1 if arrives in ("at once", "late") else 2)


@_PROGRAMS
@pytest.mark.parametrize("side", ["LONG", "SHORT"])
@pytest.mark.parametrize("left", [0, 1])
def test_lost_full_sale_goes_again_for_what_is_still_held(
    tmp_path: Path, clock: _Clock, live: bool, side: str, left: int
) -> None:
    if left == 0:
        _assert_a_sale_is_open_until_the_position_shows_it(tmp_path / "lag", clock, live, side)
    else:
        _assert_an_answer_nobody_can_read_is_no_answer(tmp_path / "unread", clock, live, side)
    farm, sim, guard, guards = _ended_day(tmp_path, clock, side, live)
    sim.fail_next("submit_order", "timeout")
    _trim_pass(farm, sim, guards)
    sim.open_position(trim._SYM, (left - 3) * (1 if side == "LONG" else -1), trim._PRICE)
    clock.tick(sim)
    tiers._tick(guard, trim._PRICE, "RTH")
    again = [c.payload["qty"] for c in _sales(sim)[1:]]
    assert [Decimal(str(qty)) for qty in again] == [Decimal(left)] * left


@_PROGRAMS
@pytest.mark.parametrize("side", ["LONG", "SHORT"])
@pytest.mark.parametrize("arrived", [False, True])
@pytest.mark.parametrize("code", [503, 429])
def test_no_other_sale_while_a_full_one_gets_no_answer(
    tmp_path: Path, clock: _Clock, live: bool, side: str, arrived: bool, code: int
) -> None:
    """A minute of silence is not "not found": the sale waits, and then it is the same one."""
    farm, sim, guard, guards = _ended_day(tmp_path, clock, side, live)
    sim.auto_fill = True
    sim.fail_next("submit_order", "timeout", applied=arrived)
    sim.fail_next("get_order_by_client_id", code, times=1000)
    _trim_pass(farm, sim, guards)
    if not arrived:  # no stop is left beside it: uncovered from the first moment, and it says why
        assert _uncovered(farm, sim, guard) == (3, "REGT_TRIM_SALE_UNCONFIRMED")
    for _ in range(60):
        clock.tick(sim)
        tiers._tick(guard, trim._PRICE, "RTH")
        assert len(_sales(sim)) == 1
        if not arrived:
            assert _uncovered(farm, sim, guard) == (3, "EXIT_WAITS_FOR_LOST_SALE")
    sim.clear_faults()
    for _ in range(2):
        clock.tick(sim)
        tiers._tick(guard, trim._PRICE, "RTH")
    assert sim.inspect_position(trim._SYM) is None
    assert len(_ids(_sales(sim))) == 1 and len(_sales(sim)) == (1 if arrived else 2)


@_PROGRAMS
def test_time_counts_from_the_last_try_of_the_library(
    tmp_path: Path, clock: _Clock, live: bool
) -> None:
    """A 504 is the answer to the last of several tries, which take longer than 10 s."""
    _farm, sim, guards = _holding(tmp_path, live)
    lane = guards["NVDA"].lane
    lane.broker_cancel(tiers._resting_stops(sim, "NVDA")[0].id)
    submit = sim.submit_order

    def slow(request: Any) -> Any:
        clock.tick(sim, seconds=12)
        sim.fail_next("submit_order", 504)
        return submit(request)

    with mock.patch.object(sim, "submit_order", slow), pytest.raises(pf.OrderUnconfirmed):
        lane.broker_submit(_sale("first"), intent="PROTECTIVE")
    with pytest.raises(pf.OrderUnconfirmed, match="can still arrive"):
        lane.broker_submit(_sale("second"), intent="PROTECTIVE")
    assert len(_sales(sim)) == 1


def _assert_no_day_order_after_the_close(root: Path, clock: _Clock, live: bool, side: str) -> None:
    """A read that starts at 15:59:59 and takes two seconds: what was a day order must not go."""
    for slow in ("get_order_by_client_id", "get_open_position", "get_all_positions"):
        (root / slow).mkdir(parents=True)
        farm, sim, guard, guards = _ended_day(root / slow, clock, side, live)
        clock.tick(sim, seconds=598)
        read = getattr(sim, slow)

        def late(*args: Any, sim: Sim = sim, read: Any = read) -> Any:
            found = None
            with contextlib.suppress(ex.APIError):
                found = read(*args)
            if sim.market_session == "RTH":
                clock.tick(sim, seconds=2)
            if found is None:
                raise _api_error(404, "order not found")
            return found

        if slow != "get_all_positions":
            sim.fail_next("submit_order", "timeout")
            _trim_pass(farm, sim, guards)
            clock.tick(sim)
        sent = len(_sales(sim))
        now = sim.now
        assert sim.market_session == "RTH" and now.second == (58 if sent == 0 else 59)
        # The host clock can run behind and nobody has noticed: today it says "open" all day.
        real, today = ex.engine.classify_us_equity_session_et, ex.time.time()

        def behind(ns: int, real: Any = real, today: float = today) -> Any:
            return "RTH" if abs(ns / 1e9 - today) < 86400 else real(ns)

        with (
            mock.patch.object(sim, slow, late),
            mock.patch.object(ex.engine, "classify_us_equity_session_et", behind),
        ):
            if slow == "get_all_positions":
                _trim_pass(farm, sim, guards)
            else:
                tiers._tick(guard, trim._PRICE, "RTH")
        assert sim.market_session == "AFTER_HOURS"
        # The trim sends nothing. The exit goes at once, as the order that trades in both sessions.
        crossed = _sales(sim)[sent:]
        assert len(crossed) == (slow != "get_all_positions")
        assert all(c.payload["type"] == "limit" and c.payload["extended_hours"] for c in crossed)
        assert abs(tiers._position_qty(sim, trim._SYM)) == 3
        # The next price finds the session that runs, and the order that goes in it.
        guard._set_triggered()
        for _ in range(12):
            clock.tick(sim)
            tiers._tick(guard, trim._PRICE, "AFTER_HOURS")
        after = _sales(sim)[sent:]
        assert after and all(c.payload["type"] == "limit" for c in after)
        assert all(c.payload["extended_hours"] for c in after)

    # The host clock alone, to the second, and the broker's clock where the host has another day.
    lane = next(iter(farm.lanes.values()))
    at = datetime(2026, 9, 21, 19, 59, 58, tzinfo=UTC)
    reads = len(sim.calls("get_clock"))
    holds = ex._session_holds("RTH", at)
    assert holds(lane)
    clock.tick(seconds=2)
    assert not holds(lane) and len(sim.calls("get_clock")) == reads
    # Read before the close and used after it: by one guard after another on the same tick.
    assert not ex._session_holds("RTH", at + timedelta(seconds=30))(lane)
    assert len(sim.calls("get_clock")) == reads + 1
    noon = datetime(2026, 9, 20, 16, tzinfo=UTC)  # a Sunday
    sunday = ex._session_holds("RTH", noon)
    assert sunday(lane) and len(sim.calls("get_clock")) == reads + 1
    assert not ex._session_holds("RTH", noon, ex.time.monotonic() - 1)(lane)
    clock.tick()
    assert not sunday(lane) and len(sim.calls("get_clock")) == reads + 3
    still = sim.get_clock().model_copy(
        update={"is_open": True, "timestamp": at, "next_close": at + timedelta(seconds=2)}
    )
    with mock.patch.object(sim, "get_clock", return_value=still):
        assert sunday(lane)  # the broker's clock decides, at 15:59:58
    # Without an answer nobody knows it, and that is no permission.
    sim.fail_next("get_clock", 503)
    assert sunday(lane) is None
    # While the host clock still says so, the broker's is asked after a lost order that took time.
    reads = len(sim.calls("get_clock"))
    morning = ex._session_holds("RTH", at - timedelta(hours=5))
    assert morning(lane, True) and morning(lane, False)
    clock.tick()
    assert morning(lane, False) and len(sim.calls("get_clock")) == reads
    assert not morning(lane, True) and len(sim.calls("get_clock")) == reads + 1
    # The time of a pass that began before the close, on the clock of the host itself.
    host = datetime.now(UTC)
    with mock.patch.object(
        ex.engine,
        "classify_us_equity_session_et",
        lambda ns: "RTH" if ns < int(host.timestamp() - 5) * 10**9 else "AFTER_HOURS",
    ):
        assert not ex._session_holds("RTH", host - timedelta(seconds=20))(lane)
    # A host clock that is known to be wrong decides nothing.
    lane.host_clock_skewed = True
    assert not ex._session_holds("RTH", at)(lane)
    lane.host_clock_skewed = False


def _assert_a_day_order_needs_a_session_that_still_runs(
    root: Path, clock: _Clock, live: bool, side: str
) -> None:
    """The broker's own clock crosses the close while it answers, or it does not answer (P1-6)."""
    for case in ("slow clock", "slow look-up, no clock", "no time in it", "no clock at noon"):
        (root / case).mkdir(parents=True)
        farm, sim, guard, guards = _ended_day(root / case, clock, side, live)
        lane, late = guard.lane, case != "no clock at noon"
        clock.tick(sim, seconds=598 if late else 0)
        sim.fail_next("submit_order", "timeout")
        _trim_pass(farm, sim, guards)
        clock.tick(sim)
        lane.host_clock_skewed = True
        ask, look = sim.get_clock, sim.get_order_by_client_id

        def told(case: str = case, sim: Sim = sim, ask: Any = ask) -> Any:
            if "no clock" in case:
                raise _api_error(503, "no answer")
            found = ask()
            clock.tick(sim, seconds=2)
            return found.model_copy(update={"timestamp": None} if case == "no time in it" else {})

        def slow(cid: str, case: str = case, sim: Sim = sim, look: Any = look) -> Any:
            if case.startswith("slow look-up"):
                clock.tick(sim, seconds=2)
            return look(cid)

        sim.auto_fill = True
        with (
            mock.patch.object(sim, "get_clock", told),
            mock.patch.object(sim, "get_order_by_client_id", slow),
        ):
            for _ in range(1 if late else 3):
                tiers._tick(guard, trim._PRICE, "RTH")
        sent = _sales(sim)[1:]
        assert all(c.payload["type"] == "limit" and c.payload["extended_hours"] for c in sent), case
        assert guard.triggered or guard.lifecycle_closed
        # The exit goes on, with what may trade in either session.
        for _ in range(12):
            clock.tick(sim)
            tiers._tick(guard, trim._PRICE, "AFTER_HOURS" if late else "RTH")
        assert sim.inspect_position(trim._SYM) is None
        assert len([c for c in _sales(sim)[1:] if c.outcome == "ok"]) == 1
        lane.host_clock_skewed = False


@_PROGRAMS
@pytest.mark.parametrize("side", ["LONG", "SHORT"])
def test_lost_full_sale_at_the_close(tmp_path: Path, clock: _Clock, live: bool, side: str) -> None:
    """A day order sent after the close would wait for the morning, so the normal exit goes."""
    _assert_no_day_order_after_the_close(tmp_path / "crossing", clock, live, side)
    _assert_a_day_order_needs_a_session_that_still_runs(tmp_path / "told", clock, live, side)
    farm, sim, guard, guards = _ended_day(tmp_path, clock, side, live)
    sim.fail_next("submit_order", "timeout")
    _trim_pass(farm, sim, guards)
    sim.set_session("AFTER_HOURS")
    waited = 0
    while len(_sales(sim)) == 1 and waited < 30:
        clock.tick(sim)
        waited += 1
        tiers._tick(guard, trim._PRICE, "AFTER_HOURS")
    assert waited == pf.ORDER_ARRIVAL_SECS
    first, second = _sales(sim)
    assert second.payload["type"] == "limit" and second.payload["extended_hours"]
    # Under the id of the lost one, so that one can't arrive beside it any more.
    assert second.payload["client_order_id"] == first.payload["client_order_id"]
    _arrive(sim, first)
    held = tiers._position_qty(sim, trim._SYM) * (1 if side == "LONG" else -1)
    working = [o for o in sim.inspect_orders("open", trim._SYM) if o.type != "stop"]
    assert held >= 0 and sum(Decimal(str(o.qty)) for o in working) == held


@_PROGRAMS
@pytest.mark.parametrize("side", ["LONG", "SHORT"])
@pytest.mark.parametrize("found", ["never", "canceled", "filled"])
def test_exit_after_a_lost_partial_sale(
    tmp_path: Path, clock: _Clock, live: bool, side: str, found: str
) -> None:
    """The stop of the shares that stay is not cancelled for an exit that cannot go yet."""
    farm, sim, guards = _holding(tmp_path, live, side=side)
    guard, lane = guards["NVDA"], guards["NVDA"].lane
    closing = ex.OrderSide.SELL if side == "LONG" else ex.OrderSide.BUY
    (stop,) = tiers._resting_stops(sim, "NVDA")
    sim.replace_order_by_id(stop.id, ex.ReplaceOrderRequest(qty=6))
    guard.fetch()
    sale = ex.MarketOrderRequest(
        symbol="NVDA",
        qty=4,
        side=closing,
        time_in_force=ex.TimeInForce.DAY,
        client_order_id=f"{ex._REGT_TRIM_EXIT_PREFIX}{guard._order_id_stem()}-0a1b2c3d",
    )
    with mock.patch.object(sim, "auto_fill", False):
        sim.fail_next("submit_order", "timeout", applied=found != "never")
        sim.fail_next("get_order_by_client_id", 503)
        with pytest.raises(pf.OrderUnconfirmed):
            lane.broker_submit(sale, intent="PROTECTIVE", held=Decimal(10))
        if found != "never":
            (order,) = [o for o in sim.inspect_orders("open", "NVDA") if o.type == "market"]
            (sim.fill if found == "filled" else sim.external_cancel)(order.id)
        guard._set_triggered()
        waited = 0
        while tiers._resting_stops(sim, "NVDA") and waited < 30:
            assert tiers._stop_cover_qty(sim, "NVDA") == 6
            clock.tick(sim)
            waited += 1
            tiers._tick(guard, guard.stop, "RTH")
            _sound(sim, side)
        assert waited == {"never": pf.ORDER_ARRIVAL_SECS, "canceled": 1, "filled": 2}[found]
        clock.tick(sim)
        tiers._tick(guard, guard.stop, "RTH")
    last = _sales(sim)[-1].payload
    assert Decimal(str(last["qty"])) == (6 if found == "filled" else 10)
    # Not found, it goes under the lost id: the first one can't arrive beside it any more.
    own = sale.client_order_id if found == "never" else f"exit-{guard._order_id_stem()}"
    assert last["client_order_id"] == own
    _sound(sim, side)


@_PROGRAMS
@pytest.mark.parametrize("side", ["LONG", "SHORT"])
@pytest.mark.parametrize("silence", [11, 60])
@pytest.mark.parametrize("arrives", ["in the silence", "after the exit", "never"])
def test_silence_about_a_partial_sale_lets_no_other_one_go(
    tmp_path: Path, clock: _Clock, live: bool, side: str, silence: int, arrives: str
) -> None:
    """Four shares in a lost sale, ten held, and the exit is due. The four can arrive any time.

    An exit of ten under an id of its own at 11 s and then the four would sell fourteen.
    """
    _farm, sim, guards = _holding(tmp_path, live, side=side)
    guard = guards["NVDA"]
    (stop,) = tiers._resting_stops(sim, "NVDA")
    sim.replace_order_by_id(stop.id, ex.ReplaceOrderRequest(qty=6))
    guard.fetch()
    read = sim.get_order_by_client_id
    quiet = True

    def silent(cid: str) -> Any:
        if quiet and cid == "exit-regt-lost":
            sim.fail_next("get_order_by_client_id", 503)
        return read(cid)

    sale = _sale("exit-regt-lost", 4)
    sale.side = ex.OrderSide.SELL if side == "LONG" else ex.OrderSide.BUY
    sim.fail_next("submit_order", "timeout")
    with mock.patch.object(sim, "get_order_by_client_id", silent):
        with pytest.raises(pf.OrderUnconfirmed):
            guard.lane.broker_submit(sale, intent="PROTECTIVE", held=Decimal(10))
        (lost,) = _sales(sim)
        guard._set_triggered()
        for second in range(silence):
            clock.tick(sim)
            tiers._tick(guard, guard.stop, "RTH")
            assert len(_sales(sim)) == 1 and tiers._stop_cover_qty(sim, "NVDA") == 6
            assert guard.protection_fault_code == "EXIT_WAITS_FOR_LOST_SALE"
            if arrives == "in the silence" and second == 10:
                _arrive(sim, lost)
            _sound(sim, side)
        quiet = False
        for _ in range(4):
            clock.tick(sim)
            tiers._tick(guard, guard.stop, "RTH")
            _sound(sim, side)
            if arrives == "after the exit" and len(_sales(sim)) == 2:
                _arrive(sim, lost)
                _sound(sim, side)
    assert tiers._position_qty(sim, "NVDA") == 0 and not sim.inspect_orders("open", "NVDA")
    done = [o for o in sim.inspect_orders("all", "NVDA") if o.type == "market"]
    sold = [str(o.filled_qty) for o in done if o.side is sale.side]
    assert sorted(sold) == (["4", "6"] if arrives == "in the silence" else ["10"])


@_PROGRAMS
@pytest.mark.parametrize("side", ["LONG", "SHORT"])
def test_exit_under_a_lost_id_goes_on_after_hours(
    tmp_path: Path, clock: _Clock, live: bool, side: str
) -> None:
    """It rests as a limit order there. The ladder follows the price with it to the last share."""
    _farm, sim, guards = _holding(tmp_path, live, side=side, session="AFTER_HOURS")
    guard = guards["NVDA"]
    for stop in tiers._resting_stops(sim, "NVDA"):
        sim.replace_order_by_id(stop.id, ex.ReplaceOrderRequest(qty=6))
    sale = _sale("exit-regt-lost", 4)
    sale.side = ex.OrderSide.SELL if side == "LONG" else ex.OrderSide.BUY
    sim.fail_next("submit_order", "timeout")
    with pytest.raises(pf.OrderUnconfirmed):
        guard.lane.broker_submit(sale, intent="PROTECTIVE")
    (lost,) = _sales(sim)
    guard._set_triggered()
    price = guard.stop
    with mock.patch.object(sim, "auto_fill", False):
        for _ in range(40):
            clock.tick(sim)
            price *= Decimal("0.999") if side == "LONG" else Decimal("1.001")
            tiers._tick(guard, price.quantize(Decimal("0.01")), "AFTER_HOURS")
            _arrive(sim, lost) if len(_sales(sim)) > 1 else None
            _sound(sim, side)
    sent = [c.payload["client_order_id"] for c in _sales(sim)]
    assert sent[:2] == ["exit-regt-lost"] * 2 and "exit-regt-lost" not in sent[2:]
    # One exit works for all ten shares, near the last price.
    (working,) = [o for o in sim.inspect_orders("open", "NVDA") if o.type == "limit"]
    assert working.qty == "10"
    sim.fill(working.id)
    assert tiers._position_qty(sim, "NVDA") == 0


@_PROGRAMS
@pytest.mark.parametrize("arrived", [False, True])
def test_lost_partial_sale_and_the_next_passes(
    tmp_path: Path, clock: _Clock, live: bool, arrived: bool
) -> None:
    """While the sale can still arrive, no other one goes out and no stop is resized for it."""
    farm, sim, guard, guards = _ended_day(tmp_path, clock, "LONG", live)
    lane = guard.lane
    sim.set_account(equity="400", last_equity="400", multiplier="1")
    trim.runner.refresh_accounts(farm, sim.now, "RTH", publish=False)
    sim.auto_fill = True
    submit = sim.submit_order

    def lose_the_sale(request: Any) -> Any:
        if isinstance(request, ex.MarketOrderRequest):
            sim.fail_next("submit_order", 504, applied=arrived)
            sim.fail_next("get_order_by_client_id", 503)
        return submit(request)

    with mock.patch.object(sim, "submit_order", lose_the_sale):
        assert _trim_pass(farm, sim, guards)[-1].endswith(":REGT_TRIM_SUBMIT_HTTP_504")
    assert tiers._stop_cover_qty(sim, trim._SYM) == 2 and len(_sales(sim)) == 1
    sent = sim.mutating_call_count
    for _ in range(int(pf.ORDER_ARRIVAL_SECS) - 1):
        clock.tick(sim)
        _trim_pass(farm, sim, guards)
        assert sim.mutating_call_count == sent
        # The list of this pass shows two of three shares, which settles the sale of one.
        assert bool(lane.unsettled_orders) != arrived
    clock.tick(sim)
    _trim_pass(farm, sim, guards)
    assert tiers._position_qty(sim, trim._SYM) == tiers._stop_cover_qty(sim, trim._SYM) == 2
    assert len(_sales(sim)) == (1 if arrived else 2) and len(_ids(_sales(sim))) == 1


def _assert_a_short_day_trims_before_its_own_close(root: Path, live: bool) -> None:
    """2026-11-27 and 2026-12-24 end at 13:00 in New York, 2026-09-21 and 2026-11-30 at 16:00."""
    for day, minute, sold in (
        ("2026-09-21T19:49", 950, False),
        ("2026-09-21T19:50", 950, True),
        ("2026-11-27T17:49", 770, False),
        ("2026-11-27T17:50", 770, True),
        ("2026-11-27T17:59", 770, True),
        ("2026-11-30T17:50", 950, False),
        ("2026-12-24T17:49", 770, False),
        ("2026-12-24T17:50", 770, True),
    ):
        now = datetime.fromisoformat(f"{day}:00+00:00")
        root.joinpath(day[:16].replace(":", "")).mkdir(parents=True)
        with mock.patch.object(trim, "_NOW", now):
            farm, sim, guard = trim._position(root / day[:16].replace(":", ""), "LONG", funded=live)
        session = ex.engine.classify_us_equity_session_et(int(now.timestamp()) * 1_000_000_000)
        assert session == sim.market_session == "RTH" and ex._eod_trim_minute_et(now) == minute
        done = ex.reconcile_eod_regt_trims(farm, {trim._SYM: guard}, session=session, now_utc=now)
        assert bool(done) == sold == (len(_sales(sim)) == 1), day
        # No share is added in the minutes in which the day is trimmed.
        reason, _ = ex._pyramid_in_memory_preflight_reason(
            guard.lane,
            guard,
            session=session,
            minute_et=ex._minute_of_day_et(now),
            trim_minute_et=ex._eod_trim_minute_et(now),
        )
        assert (reason == "EOD_REGT_TRIM_WINDOW_NO_NEW_PYRAMID") == sold
    assert ex.conviction.eod_regt_trim_minute_et(datetime(2026, 11, 26).date()) == 950  # closed


def _assert_the_supervisor_asks_for_the_close_of_the_day(root: Path) -> None:
    """Its own gate, at 12:50 on a day that ends at 13:00 and on one that ends at 16:00."""
    for starts, trims in ((770, True), (950, False)):
        sims = tiers._paper_sims()
        sim = sims["ALPACA_PA1"]
        sim.set_account(equity="100000", last_equity="100000", multiplier="4")
        sim.set_asset("NVDA", marginable=True, margin_requirement_long="25")
        sim.open_position("NVDA", 3000, "133.33")
        with mock.patch.object(ex.conviction, "eod_regt_trim_minute_et", lambda _, at=starts: at):
            tiers._run_p3_supervisor(
                root / str(starts),
                sims,
                session="RTH",
                ticks=3,
                constants={"_minute_of_day_et": lambda _now: 770},
            )
        assert bool(sim.calls("replace_order_by_id")) == trims


@_PROGRAMS
def test_full_sale_after_a_lost_partial_one(tmp_path: Path, clock: _Clock, live: bool) -> None:
    """The stop of the shares that stay is not cancelled while no sale can take its place."""
    _assert_a_short_day_trims_before_its_own_close(tmp_path / "short day", live)
    farm, sim, _guard, guards = _ended_day(tmp_path, clock, "LONG", live)
    sim.set_account(equity="400", last_equity="400", multiplier="1")
    trim.runner.refresh_accounts(farm, sim.now, "RTH", publish=False)
    submit = sim.submit_order

    def lose_the_sale(request: Any) -> Any:
        if isinstance(request, ex.MarketOrderRequest):
            sim.fail_next("submit_order", "timeout")
        return submit(request)

    with mock.patch.object(sim, "submit_order", lose_the_sale):
        _trim_pass(farm, sim, guards)
    assert tiers._stop_cover_qty(sim, trim._SYM) == 2 and len(_sales(sim)) == 1
    sim.set_account(equity="71", last_equity="71", multiplier="1")
    for _ in range(int(pf.ORDER_ARRIVAL_SECS) - 1):
        clock.tick(sim)
        trim.runner.refresh_accounts(farm, sim.now, "RTH", publish=False)
        _trim_pass(farm, sim, guards)
        assert tiers._stop_cover_qty(sim, trim._SYM) == 2 and len(_sales(sim)) == 1
    clock.tick(sim)
    trim.runner.refresh_accounts(farm, sim.now, "RTH", publish=False)
    _trim_pass(farm, sim, guards)
    assert len(_sales(sim)) == 2 and Decimal(str(_sales(sim)[1].payload["qty"])) == 3


@_PROGRAMS
def test_lost_resize_of_a_trailing_stop(tmp_path: Path, clock: _Clock, live: bool) -> None:
    """The stop may have its new size: it is not cancelled for one that takes its place."""
    farm, sim, _guard, guards = _ended_day(tmp_path, clock, "LONG", live)
    sim.set_account(equity="400", last_equity="400", multiplier="1")
    trim.runner.refresh_accounts(farm, sim.now, "RTH", publish=False)
    trail = sim.submit_order(
        TrailingStopOrderRequest(
            symbol=trim._SYM,
            qty=3,
            side=ex.OrderSide.SELL,
            trail_percent=2.0,
            time_in_force=ex.TimeInForce.GTC,
            client_order_id="ext-trail",
        )
    )
    sim.reset_call_log()
    sim.fail_next("replace_order_by_id", 504)
    assert _trim_pass(farm, sim, guards)[-1].endswith(":REGT_TRIM_REPLACE_DEFERRED_504")
    assert [c.name for c in sim.calls(kind="mutating")] == ["replace_order_by_id"]
    assert sim.inspect_order(trail.id).status.value == "new"


def _sale(cid: str | None, qty: int = 10) -> Any:
    return ex.MarketOrderRequest(
        symbol="NVDA",
        qty=qty,
        side=ex.OrderSide.SELL,
        time_in_force=ex.TimeInForce.DAY,
        client_order_id=cid,
    )


def _restarted(farm: Any, sim: Sim, live: bool) -> tuple[Any, dict[str, Any]]:
    """A new process over the same ledger and broker."""
    sims = {acct: lane.trading_client for acct, lane in farm.lanes.items()}
    root = next(iter(farm.lanes.values())).manifest_dir
    new = (
        tiers._live_farm(root, sim)[0]
        if live
        else pf.PaperFarmCoordinator(root, alpaca_clients=sims)
    )
    held = {
        acct: {position.symbol: position for position in client.get_all_positions()}
        for acct, client in sims.items()
    }
    return new, ex.restore_guards(new, held)


def _part_of_ten(root: Path, live: bool) -> tuple[Any, Sim, Any]:
    """Ten shares, a stop for six of them, and four that a sale is to take."""
    farm, sim, guards = _holding(root, live)
    (stop,) = tiers._resting_stops(sim, "NVDA")
    sim.replace_order_by_id(stop.id, ex.ReplaceOrderRequest(qty=6))
    guards["NVDA"].fetch()
    sim.reset_call_log()
    return farm, sim, guards["NVDA"]


def _exits(sim: Sim, clock: _Clock, guard: Any, ticks: int, price: str = "100") -> None:
    for _ in range(ticks):
        clock.tick(sim)
        tiers._tick(guard, price, "RTH")
        _sound(sim)


def _assert_a_foreign_answer_settles_no_sale(root: Path, clock: _Clock, live: bool) -> None:
    """The look-up of a lost sale of four shows the stop. The four then arrive late (P1-1)."""
    _farm, sim, guard = _part_of_ten(root, live)
    (stop,) = tiers._resting_stops(sim, "NVDA")
    sim.fail_next("submit_order", "timeout")
    with (
        mock.patch.object(sim, "get_order_by_client_id", return_value=stop),
        pytest.raises(pf.OrderUnconfirmed, match="another order"),
    ):
        guard.lane.broker_submit(_sale("exit-regt-lost", 4), intent="PROTECTIVE", held=Decimal(10))
    (lost,) = _sales(sim)
    slot = ("NVDA", ex.OrderSide.SELL, False)
    assert guard.lane.unsettled_orders[slot].cid == "exit-regt-lost"
    guard._set_triggered()
    _exits(sim, clock, guard, 4)
    assert len(_sales(sim)) == 1 and tiers._stop_cover_qty(sim, "NVDA") == 6
    _arrive(sim, lost)
    _exits(sim, clock, guard, 4)
    assert tiers._position_qty(sim, "NVDA") == 0 and not sim.inspect_orders("open", "NVDA")


def _assert_a_sale_is_open_until_the_position_shows_it(
    root: Path, clock: _Clock, live: bool, side: str
) -> None:
    """All three shares are sold, and the position still shows them, however long (P1-1)."""
    for found in ("later", "at once"):
        (root / found).mkdir(parents=True)
        farm, sim, guard, guards = _ended_day(root / found, clock, side, live)
        sim.auto_fill = True
        sim.set_account(buying_power="5000")  # the broker would take a second sale
        before = sim.get_open_position(trim._SYM)
        sim.fail_next("submit_order", "timeout", applied=True)
        if found == "later":
            sim.fail_next("get_order_by_client_id", 503)
        (done,) = _trim_pass(farm, sim, guards)
        assert done.endswith("UNCONFIRMED" if found == "later" else "FULL_FLATTEN")
        assert sim.inspect_position(trim._SYM) is None and len(_sales(sim)) == 1
        with (
            mock.patch.object(sim, "get_open_position", return_value=before),
            mock.patch.object(sim, "get_all_positions", return_value=[before]),
        ):
            for _ in range(25):  # past every time limit
                clock.tick(sim)
                tiers._tick(guard, trim._PRICE, "RTH")
                _trim_pass(farm, sim, guards)
                assert sim.inspect_position(trim._SYM) is None and len(_sales(sim)) == 1
            assert guard.protection_fault_code == "EXIT_WAITS_FOR_LOST_SALE"
        clock.tick(sim)
        tiers._tick(guard, trim._PRICE, "RTH")
        assert guard.lifecycle_closed and len(_sales(sim)) == 1


def _assert_an_answer_nobody_can_read_is_no_answer(
    root: Path, clock: _Clock, live: bool, side: str
) -> None:
    """The broker sold all three and answers ``{}``. The old position is shown again (P1-2)."""
    for found in ("at once", "later"):
        (root / found).mkdir(parents=True)
        farm, sim, guard, guards = _ended_day(root / found, clock, side, live)
        sim.auto_fill = True
        sim.set_account(buying_power="5000")
        before, post = sim.get_open_position(trim._SYM), sim.post
        if found == "later":
            sim.fail_next("get_order_by_client_id", 503)

        def unread(*args: Any, post: Any = post, **kwargs: Any) -> Any:
            post(*args, **kwargs)
            return {}

        with mock.patch.object(sim, "post", unread), contextlib.suppress(ValueError):
            _trim_pass(farm, sim, guards)
        (sale,) = _sales(sim)
        closing = ex.OrderSide.SELL if side == "LONG" else ex.OrderSide.BUY
        lost = guard.lane.unsettled_orders[trim._SYM, closing, False]
        assert lost.cid == sale.payload["client_order_id"] and lost.held == 3
        assert guard.triggered and sim.inspect_position(trim._SYM) is None
        with (
            mock.patch.object(sim, "get_open_position", return_value=before),
            mock.patch.object(sim, "get_all_positions", return_value=[before]),
        ):
            for _ in range(12):
                clock.tick(sim)
                tiers._tick(guard, trim._PRICE, "RTH")
                _trim_pass(farm, sim, guards)
                assert sim.inspect_position(trim._SYM) is None and len(_sales(sim)) == 1
        clock.tick(sim)
        tiers._tick(guard, trim._PRICE, "RTH")
        assert guard.lifecycle_closed and len(_sales(sim)) == 1
        tiers._cover(farm, guards, "RTH")
        assert not guard.lane.unsettled_orders and len(_sales(sim)) == 1

    # A stop and its raise in the same way: there is one of each, and the guard has it.
    post_all, patch_all = Sim.post, Sim.patch

    def unread_post(sim: Sim, *args: Any, **kwargs: Any) -> Any:
        post_all(sim, *args, **kwargs)
        return {}

    def unread_patch(sim: Sim, *args: Any, **kwargs: Any) -> Any:
        patch_all(sim, *args, **kwargs)
        return {}

    with mock.patch.object(Sim, "post", unread_post):
        farm, sim, held = _holding(root / "stop", live, side=side)
    assert tiers._stop_cover_qty(sim, "NVDA") == 10 and len(sim.calls("submit_order")) == 1
    price = Decimal(110 if side == "LONG" else 90)
    sim.set_price("NVDA", price)
    clock.tick(sim, seconds=3)
    with mock.patch.object(Sim, "patch", unread_patch):
        ex.drive_guard_price(held["NVDA"], price, "RTH", trade_ts=sim.now, now_utc=sim.now)
    (stop,) = tiers._resting_stops(sim, "NVDA")
    assert stop.id == held["NVDA"].child.id and Decimal(str(stop.stop_price)) == held["NVDA"].stop
    assert len(_patches(sim)) == 1 and not held["NVDA"].lane.unsettled_orders


def _assert_only_the_sale_itself_settles_it(root: Path, clock: _Clock, live: bool) -> None:
    """The look-up shows an order with the id of the lost sale and other terms (P1-1)."""
    market = OrderStatus.CANCELED
    for name, change in (
        ("symbol", {"symbol": "MSFT", "status": market}),
        ("side", {"side": ex.OrderSide.BUY, "status": market}),
        ("quantity", {"qty": "6", "type": OrderType.MARKET, "status": market}),
        ("kind", {"qty": "4", "status": market}),
        ("filled", {"qty": "6", "type": OrderType.MARKET, "status": OrderStatus.FILLED}),
    ):
        _farm, sim, guard = _part_of_ten(root / name, live)
        sim.set_account(buying_power="5000")
        (stop,) = tiers._resting_stops(sim, "NVDA")
        filled = "6" if name == "filled" else "0"
        other = stop.model_copy(
            update={"client_order_id": "exit-regt-lost", "filled_qty": filled} | change
        )
        read = sim.get_order_by_client_id

        def shown(cid: str, other: Any = other, read: Any = read) -> Any:
            return other if cid == "exit-regt-lost" else read(cid)

        sim.fail_next("submit_order", "timeout")
        with mock.patch.object(sim, "get_order_by_client_id", shown):
            with pytest.raises(pf.OrderUnconfirmed, match="another order"):
                guard.lane.broker_submit(
                    _sale("exit-regt-lost", 4), intent="PROTECTIVE", held=Decimal(10)
                )
            (lost,) = _sales(sim)
            guard._set_triggered()
            _exits(sim, clock, guard, 14)
            assert len(_sales(sim)) == 1 and tiers._stop_cover_qty(sim, "NVDA") == 6, name
            assert guard.lane.unsettled_orders["NVDA", ex.OrderSide.SELL, False].sold is None
            _arrive(sim, lost)
            _exits(sim, clock, guard, 4)
            assert tiers._position_qty(sim, "NVDA") == 6
        _exits(sim, clock, guard, 4)
        assert tiers._position_qty(sim, "NVDA") == 0 and not sim.inspect_orders("open", "NVDA")


def _assert_the_try_that_arrived_is_the_one_that_counts(
    root: Path, clock: _Clock, live: bool
) -> None:
    """Four of ten are lost, and arrive just ahead of the next try under that id, for six."""
    _farm, sim, guard = _part_of_ten(root, live)
    lane, slot = guard.lane, ("NVDA", ex.OrderSide.SELL, False)
    lane.broker_cancel(tiers._resting_stops(sim, "NVDA")[0].id)
    sim.fail_next("submit_order", "timeout")
    with pytest.raises(pf.OrderUnconfirmed):
        lane.broker_submit(_sale("exit-regt-lost", 4), intent="PROTECTIVE", held=Decimal(10))
    clock.tick(sim, seconds=pf.ORDER_ARRIVAL_SECS)
    submit = sim.submit_order

    def overtaken(again: Any) -> Any:
        _arrive(sim, _sales(sim)[0])
        return submit(again)

    with (
        mock.patch.object(sim, "submit_order", overtaken),
        pytest.raises(pf.OrderUnconfirmed, match="another order"),
    ):
        lane.broker_submit(_sale("exit-new", 6), intent="PROTECTIVE", held=Decimal(6))
    assert _ids(_sales(sim)) == {"exit-regt-lost"} and tiers._position_qty(sim, "NVDA") == 6
    assert lane.unsettled_orders[slot].held == 10
    assert lane.sale_open("NVDA", ex.OrderSide.SELL, Decimal(10))
    assert not lane.sale_open("NVDA", ex.OrderSide.SELL, Decimal(6)) and not lane.unsettled_orders


def _assert_shares_bought_meanwhile_are_sold_too(root: Path, clock: _Clock, live: bool) -> None:
    """Four of ten were sold and five were bought: the position never shows six (P1-1).

    That it shows eleven proves nothing by itself. The broker's own fills have to add up to it.
    """
    _farm, sim, guard = _part_of_ten(root, live)
    sim.fail_next("submit_order", "timeout", applied=True)
    sim.fail_next("get_order_by_client_id", 503)
    with pytest.raises(pf.OrderUnconfirmed):
        guard.lane.broker_submit(_sale("exit-regt-lost", 4), intent="PROTECTIVE", held=Decimal(10))
    sim.open_position("NVDA", 5, "100.00")
    assert tiers._position_qty(sim, "NVDA") == 11
    guard._set_triggered()
    sim.fail_next("get_account_activities", 503, times=1000)
    _exits(sim, clock, guard, 15)
    assert len(_sales(sim)) == 1 and tiers._stop_cover_qty(sim, "NVDA") == 6
    sim.clear_faults()
    # Fills that do not add up to what is shown are no evidence either.
    behind = sim.get_open_position("NVDA").model_copy(update={"qty": "10", "qty_available": "4"})
    with mock.patch.object(sim, "get_open_position", return_value=behind):
        _exits(sim, clock, guard, 15)
    assert len(_sales(sim)) == 1 and tiers._stop_cover_qty(sim, "NVDA") == 6
    _exits(sim, clock, guard, 4)
    assert tiers._position_qty(sim, "NVDA") == 0
    assert [int(float(c.payload["qty"])) for c in _sales(sim)] == [4, 11]


def _assert_a_sale_that_hangs_is_cancelled(root: Path, clock: _Clock, live: bool) -> None:
    """The lost sale of all ten arrived and does not fill. After ten seconds the exit clears it."""
    root.mkdir(parents=True)
    farm, sim, guard, guards = _ended_day(root, clock, "LONG", live)
    sim.fail_next("submit_order", "timeout", applied=True)
    sim.fail_next("get_order_by_client_id", 503)
    _trim_pass(farm, sim, guards)
    (first,) = sim.inspect_orders("open", trim._SYM)
    for _ in range(9):
        clock.tick(sim)
        tiers._tick(guard, trim._PRICE, "RTH")
    assert sim.get_order_by_id(first.id).status.value in ("new", "accepted")
    for _ in range(4):
        clock.tick(sim)
        tiers._tick(guard, trim._PRICE, "RTH")
        working = [o for o in sim.inspect_orders("open", trim._SYM) if o.type == "market"]
        assert sum(Decimal(str(o.qty)) for o in working) <= 3
    assert sim.get_order_by_id(first.id).status.value == "canceled"
    (second,) = sim.inspect_orders("open", trim._SYM)
    assert second.client_order_id == f"exit-{guard._order_id_stem()}" and second.qty == "3"


def _assert_a_new_position_does_not_wait_for_an_old_sale(root: Path, clock: _Clock) -> None:
    """The last sale of ten was lost and arrived. Ten new shares are not the ones it sold."""
    _farm, sim, guards = _holding(root, False)
    lane = guards["NVDA"].lane
    lane.broker_cancel(tiers._resting_stops(sim, "NVDA")[0].id)
    sim.fail_next("submit_order", "timeout", applied=True)
    sim.fail_next("get_order_by_client_id", 503)
    with pytest.raises(pf.OrderUnconfirmed):
        lane.broker_submit(_sale("exit-old"), intent="PROTECTIVE", held=Decimal(10))
    assert tiers._position_qty(sim, "NVDA") == 0
    entry = ex.LimitOrderRequest(
        symbol="NVDA",
        qty=10,
        side=ex.OrderSide.BUY,
        limit_price=101,
        time_in_force=ex.TimeInForce.DAY,
        client_order_id="noesis-new",
    )
    lane.broker_submit(entry, intent="AUTONOMOUS_ENTRY", journaled_entry=True)
    assert tiers._position_qty(sim, "NVDA") == 10
    clock.tick(sim)
    lane.broker_submit(_sale("exit-new"), intent="PROTECTIVE", held=Decimal(10))
    assert tiers._position_qty(sim, "NVDA") == 0 and not lane.unsettled_orders


def _assert_a_restart_remembers_the_sale(
    root: Path, clock: _Clock, live: bool, arrived: bool
) -> None:
    """Four of ten go out under an id nobody can work out again, and the process ends (P1-2)."""
    for ends in ("after the call", "in the call"):
        farm, sim, guard = _part_of_ten(root / ends, live)
        slot = ("NVDA", ex.OrderSide.SELL, False)
        submit = sim.submit_order

        sent: list[Any] = []

        def cut(request: Any, submit: Any = submit, sent: list[Any] = sent) -> Any:
            if arrived:
                submit(request)
            else:
                sent.append(SimpleNamespace(payload=request.to_request_fields()))
            raise KeyboardInterrupt

        if ends == "in the call":
            with mock.patch.object(sim, "submit_order", cut), pytest.raises(KeyboardInterrupt):
                guard.lane.broker_submit(
                    _sale("exit-regt-lost", 4), intent="PROTECTIVE", held=Decimal(10)
                )
        else:
            sim.fail_next("submit_order", "timeout", applied=arrived)
            sim.fail_next("get_order_by_client_id", 503 if arrived else 404)
            with pytest.raises(pf.OrderUnconfirmed):
                guard.lane.broker_submit(
                    _sale("exit-regt-lost", 4), intent="PROTECTIVE", held=Decimal(10)
                )
            sent = _sales(sim)
        clock.tick(sim)
        farm, guards = _restarted(farm, sim, live)
        again = guards["NVDA"]
        known = again.lane.unsettled_orders[slot]
        assert (known.cid, known.held) == ("exit-regt-lost", 10)
        sim.reset_call_log()
        again._set_triggered()
        _exits(sim, clock, again, 4)
        assert arrived or not _sales(sim)
        if not arrived:
            _arrive(sim, sent[0])
        _exits(sim, clock, again, 4)
        assert tiers._position_qty(sim, "NVDA") == 0 and not sim.inspect_orders("open", "NVDA")
        # It is settled for the next process too.
        assert not again.lane.unsettled_orders
        assert not _restarted(farm, sim, live)[0].lanes[again.lane.account].unsettled_orders

    # An id that is not in the ledger is not sent. The ladder's own can be worked out again.
    _farm, sim, guard = _part_of_ten(root / "locked", live)
    with mock.patch.object(pf, "open_bounded_duckdb", side_effect=pf.duckdb.IOException("locked")):
        with pytest.raises(pf.OrderUnconfirmed, match="not sent"):
            guard.lane.broker_submit(_sale("exit-regt-new", 4), intent="PROTECTIVE")
        assert not _sales(sim) and not guard.lane.unsettled_orders
        assert guard.lane.broker_submit(_sale("exit-own", 4), intent="PROTECTIVE", known_id=True)


@_PROGRAMS
def test_every_order_has_an_id_of_our_own(tmp_path: Path, live: bool) -> None:
    _farm, sim, guards = _holding(tmp_path, live)
    lane = guards["NVDA"].lane
    (stop,) = tiers._resting_stops(sim, "NVDA")
    raised = lane.broker_replace(stop.id, ex.ReplaceOrderRequest(stop_price=99))
    lane.broker_cancel(raised.id)
    with mock.patch.object(sim, "auto_fill", False):
        lane.broker_submit(_sale(None), intent="PROTECTIVE")
    sent = [sim.calls("replace_order_by_id")[-1], sim.calls("submit_order")[-1]]
    assert len(_ids(sent) - {"None", str(stop.client_order_id)}) == 2


@_PROGRAMS
@pytest.mark.parametrize("became", ["nothing", "canceled in part", "working"])
def test_another_sale_waits_for_the_lost_one(
    tmp_path: Path, clock: _Clock, live: bool, became: str
) -> None:
    if became == "nothing":
        _assert_a_foreign_answer_settles_no_sale(tmp_path / "foreign", clock, live)
        _assert_only_the_sale_itself_settles_it(tmp_path / "itself", clock, live)
        _assert_the_try_that_arrived_is_the_one_that_counts(tmp_path / "try", clock, live)
        _assert_shares_bought_meanwhile_are_sold_too(tmp_path / "bought", clock, live)
        _assert_a_sale_that_hangs_is_cancelled(tmp_path / "hangs", clock, live)
        if not live:
            _assert_a_new_position_does_not_wait_for_an_old_sale(tmp_path / "new", clock)
    _farm, sim, guards = _holding(tmp_path, live)
    lane = guards["NVDA"].lane
    lane.broker_cancel(tiers._resting_stops(sim, "NVDA")[0].id)
    with mock.patch.object(sim, "auto_fill", False):
        sim.fail_next("submit_order", "timeout", applied=became != "nothing")
        sim.fail_next("get_order_by_client_id", 503, times=2)
        for cid in ("first", "second"):  # no answer to the look-up either time
            with pytest.raises(pf.OrderUnconfirmed):
                lane.broker_submit(_sale(cid), intent="PROTECTIVE", held=Decimal(10))
        if became == "canceled in part":
            (order,) = sim.inspect_orders("open", "NVDA")
            sim.fill_partial(order.id, 4)
            sim.external_cancel(order.id)
        for _ in range(int(pf.ORDER_ARRIVAL_SECS) if became == "nothing" else 1):
            assert len(_sales(sim)) == 1
            # What the caller read before is out of date, so its order does not go either.
            with pytest.raises(pf.OrderUnconfirmed, match="arrive|at the broker"):
                lane.broker_submit(_sale("second"), intent="PROTECTIVE")
            clock.tick(sim)
        if became == "working":
            clock.tick(sim, seconds=pf.ORDER_ARRIVAL_SECS)
            for held in (None, Decimal(10)):
                with pytest.raises(pf.OrderUnconfirmed, match="at the broker"):
                    lane.broker_submit(_sale("second"), intent="PROTECTIVE", held=held)
            return
        lane.broker_submit(_sale("second", 6), intent="PROTECTIVE", held=Decimal(6))
        assert not lane.unsettled_orders
    # An id whose order ended is spent. One that the broker never saw is used again.
    again = "first" if became == "nothing" else "second"
    assert [c.payload["client_order_id"] for c in _sales(sim)] == ["first", again]


@_PROGRAMS
def test_look_up_without_a_slot_is_no_answer(tmp_path: Path, clock: _Clock, live: bool) -> None:
    _farm, sim, guards = _holding(tmp_path, live)
    lane = guards["NVDA"].lane
    lane.broker_cancel(tiers._resting_stops(sim, "NVDA")[0].id)
    while lane.rate_budget.try_consume(ex.time.time(), is_exit=True):
        pass
    sim.fail_next("submit_order", "timeout")
    with pytest.raises(pf.OrderUnconfirmed):
        lane.broker_submit(_sale("first"), intent="PROTECTIVE")
    assert not sim.calls("get_order_by_client_id")
    assert lane.unsettled_orders["NVDA", ex.OrderSide.SELL, False][0] == "first"
    # The clock of the caller can be ahead: the slot of a look-up doesn't stay behind the others.
    ahead = ex.time.time() + 600
    assert lane.rate_budget.try_consume(ahead, is_exit=True)
    assert lane._look_up("get_order_by_client_id", "none") is None
    assert list(lane.rate_budget._timestamps) == [ahead, ahead]


@_PROGRAMS
@pytest.mark.parametrize("by", ["new id", "old id"])
@pytest.mark.parametrize("silent", [False, True])
def test_lost_replacement_is_looked_up_under_both_ids(
    tmp_path: Path, clock: _Clock, live: bool, by: str, silent: bool
) -> None:
    _farm, sim, guards = _holding(tmp_path, live)
    lane = guards["NVDA"].lane
    (stop,) = tiers._resting_stops(sim, "NVDA")
    raised = ex.ReplaceOrderRequest(qty=10, stop_price=99, client_order_id="stop-raised")
    sim.fail_next("replace_order_by_id", "timeout", applied=True)
    if silent:  # the look-up at once finds nothing out, the one before the next try does
        sim.fail_next("get_order_by_client_id", 503)
        with pytest.raises(pf.OrderUnconfirmed):
            lane.broker_replace(stop.id, raised)
    if by == "new id":
        # Only the old stop can say what the new one has to be, so nothing is taken without it.
        sim.fail_next("get_order_by_id", 503)
        with pytest.raises(pf.OrderUnconfirmed, match="No answer"):
            lane.broker_replace(stop.id, raised)
        assert str(stop.id) in lane.unsettled_orders
    else:
        sim.fail_next("get_order_by_client_id", 404)
    assert lane.broker_replace(stop.id, raised).client_order_id == "stop-raised"
    assert len(sim.calls("replace_order_by_id")) == 1


@pytest.mark.parametrize("fault", ["timeout", "reused"])
def test_one_broken_lane_ends_only_its_own_step(tmp_path: Path, clock: _Clock, fault: str) -> None:
    """Three lanes hold shares without a stop, and the first one's connection breaks."""
    farm, _sim, _guards = _holding(tmp_path, False)
    sims = {acct: lane.trading_client for acct, lane in farm.lanes.items()}
    symbols = dict(zip(sims, ("NVDA", "MSFT", "AAPL"), strict=True))
    guards: dict[str, Any] = {}
    for acct, sim in sims.items():
        if acct != "ALPACA_PA1":
            sim.open_position(symbols[acct], 10, "100.00")
    ex.adopt_unmanaged_broker_positions(farm, guards, session="RTH")
    for acct, sim in sims.items():
        for stop in tiers._resting_stops(sim, symbols[acct]):
            sim.external_cancel(stop.id)
    error = "timeout" if fault == "timeout" else ConnectionError("closed after sending")
    sims["ALPACA_PA1"].fail_next("submit_order", error)
    sims["ALPACA_PA1"].fail_next("get_order_by_client_id", error)
    actions = tiers._cover(farm, guards, "RTH")
    assert [tiers._stop_cover_qty(sim, symbols[acct]) for acct, sim in sims.items()] == [0, 10, 10]
    assert [a.rsplit(":", 1)[-1] for a in actions] == [
        "STOP_UNCONFIRMED",
        "STOP_ATTACHED",
        "STOP_ATTACHED",
    ]
    clock.tick(*sims.values(), seconds=2)
    tiers._cover(farm, guards, "RTH")
    assert tiers._stop_cover_qty(sims["ALPACA_PA1"], "NVDA") == 10


def _one_entry(root: Path, live: bool) -> tuple[dict[str, Any], Sim]:
    """The arguments of one supervised entry, a short that follows a long, and its broker."""
    start = datetime.now(UTC)
    args = _reverse(root, tiers._live_sim(session="RTH", start=start))
    if live:
        return args, args["farm"].lanes["ALPACA_LIVE1"].trading_client
    sims = {acct: Sim(session="RTH", start=start) for acct in pf.ALPACA_LANE_PROFILES}
    sim = sims["ALPACA_PA1"]
    sim.set_price("NVDA", "100")
    sim.set_asset("NVDA", shortable=True, easy_to_borrow=True)
    args["farm"] = pf.PaperFarmCoordinator(root, alpaca_clients=sims)
    args["pending_reverses"]["NVDA"] = replace(
        args["pending_reverses"]["NVDA"],
        preferred_account="ALPACA_PA1",
        paper_only=True,
        entry_authority="AUTONOMOUS",
        reverse_origin="DIRECT_SHORT_ETB",
    )
    return args, sim


def _assert_an_entry_nobody_can_look_up_is_sold_all_the_same(
    root: Path, clock: _Clock, live: bool, left: int, covers: bool = True
) -> None:
    """The short is there, and its entry can't be found for good. The stop goes, the price rises.

    With a share ``left`` the entry still works, and the broker lets no cover go beside it. Only
    its fills name it then (P1-7), to the stop pass (``covers``) and to the exit itself.
    """
    root.mkdir()
    args, sim = _one_entry(root, live)
    farm, guards = args["farm"], args["guards"]
    read, listed = sim.get_order_by_client_id, sim.get_orders

    def hidden(cid: str) -> Any:
        if cid.startswith("noesis"):
            raise _api_error(404, "order not found")
        return read(cid)

    def rows(*args: Any, **kwargs: Any) -> list[Any]:
        found = listed(*args, **kwargs)
        return [o for o in found if not str(o.client_order_id).startswith("noesis")]

    with (
        mock.patch.object(sim, "get_order_by_client_id", hidden),
        mock.patch.object(sim, "get_orders", rows),
    ):
        with mock.patch.object(sim, "auto_fill", False):
            sim.fail_next("submit_order", "timeout", applied=True)
            with pytest.raises(pf.OrderUnconfirmed):
                _dispatch(args)
            (entry,) = [o for o in sim.inspect_orders("open", "NVDA") if o.type == "limit"]
            held = int(str(entry.qty)) - left
            sim.fill_partial(entry.id, held)
            if left:
                sim.set_price("NVDA", "99.80")  # the rest of the entry waits at 99.95
        assert tiers._position_qty(sim, "NVDA") == -held
        guard = guards["NVDA"]
        assert guard.parent.id == guard.client_id and guard.pending_entry_qty
        for _ in range(3 if covers else 0):
            clock.tick(sim)
            tiers._cover(farm, guards, "RTH")
        if covers:  # the entry is over for the guard, with the shares it bought
            assert guard.pending_entry_qty is None and tiers._stop_cover_qty(sim, "NVDA") == held
            assert sim.inspect_order(entry.id).status.value == ("canceled" if left else "filled")
        for stop in tiers._resting_stops(sim, "NVDA"):
            sim.external_cancel(stop.id)
        sim.reset_call_log()
        guard._set_triggered()
        price = Decimal(101)
        for tick in range(30):
            clock.tick(sim)
            price += Decimal("0.05")
            tiers._tick(guard, price, "RTH")
            if covers and tick % 2:
                tiers._cover(farm, guards, "RTH")
            _sound(sim, "SHORT")
        assert tiers._position_qty(sim, "NVDA") == 0 and not sim.inspect_orders("open", "NVDA")
    (cover,) = [c for c in _sales(sim) if c.payload["side"] == "buy" and c.outcome == "ok"]
    assert int(float(cover.payload["qty"])) == held


@_PROGRAMS
@pytest.mark.parametrize("lost", _LOST)
@pytest.mark.parametrize("arrives", ["at once", "late", "never"])
def test_lost_entry(tmp_path: Path, clock: _Clock, live: bool, lost: str, arrives: str) -> None:
    """Found at once it is an entry like any other. Not found, the name waits for it."""
    if lost == "timeout" and arrives == "late":
        for name, left, covers in (("all", 0, True), ("part", 1, True), ("exit", 1, False)):
            _assert_an_entry_nobody_can_look_up_is_sold_all_the_same(
                tmp_path / name, clock, live, left, covers
            )
    args, sim = _one_entry(tmp_path, live)
    sim.fail_next("submit_order", _LOST[lost], applied=arrives == "at once")
    if arrives == "at once":
        assert _dispatch(args) == (True, "AUTO_REVERSE_DISPATCHED")
    else:
        with pytest.raises(pf.OrderUnconfirmed):
            _dispatch(args)
        assert args["farm"].symbol_lock.snapshot() == {"NVDA": args["guards"]["NVDA"].lane.account}
    (entry,) = sim.calls("submit_order")
    assert not _dispatch(args)[0]
    if arrives == "late":
        _arrive(sim, entry)
    for _ in range(3):
        clock.tick(sim)
        tiers._cover(args["farm"], args["guards"], "RTH")
    held = abs(tiers._position_qty(sim, "NVDA"))
    assert tiers._stop_cover_qty(sim, "NVDA") == held == (0 if arrives == "never" else held)
    assert (held == 0) == (arrives == "never")
    assert len([c for c in sim.calls("submit_order") if c.payload["type"] == "limit"]) == 1


@_PROGRAMS
@pytest.mark.parametrize("kind", ["entry", "stop", "exit"])
def test_refused_duplicate_is_the_order_itself(
    tmp_path: Path, clock: _Clock, live: bool, kind: str
) -> None:
    """The first try arrived and the library sent another: the answer refuses only the id."""
    taken = _api_error(422, "client_order_id must be unique")
    if kind == "entry":
        args, sim = _one_entry(tmp_path, live)
        sim.fail_next("submit_order", taken, applied=True)
        assert _dispatch(args) == (True, "AUTO_REVERSE_DISPATCHED")
        assert len(_sales(sim)) == 1 and not sim.calls("submit_order")[1:]
        return
    script = (
        (lambda sim: sim.fail_next("submit_order", taken, applied=True))
        if (kind == "stop")
        else None
    )
    _farm, sim, guards = _holding(tmp_path, live, script=script)
    guard = guards["NVDA"]
    if kind == "exit":
        price = _breach(sim, guard)
        sim.fail_next("submit_order", taken, applied=True)
        clock.tick(sim)
        tiers._tick(guard, price, "RTH")
        assert tiers._position_qty(sim, "NVDA") == 0 and guard.exit_refusal_count == 0
    else:
        assert tiers._stop_cover_qty(sim, "NVDA") == 10 and guard.stop_attach_fault_count == 0
    assert len(sim.calls("submit_order")) == (2 if kind == "exit" else 1)


@_PROGRAMS
@pytest.mark.parametrize("arrived", [False, True])
@pytest.mark.parametrize("silent", [0, 1])
def test_lost_replacement_of_a_waiting_entry(
    tmp_path: Path,
    clock: _Clock,
    monkeypatch: pytest.MonkeyPatch,
    live: bool,
    arrived: bool,
    silent: int,
) -> None:
    monkeypatch.setenv("TIER0_LIVE_MICRO_1SHARE_ENABLED", "true")
    if arrived and not silent:
        _assert_the_old_entry_stays_until_the_new_one_took_over(
            tmp_path / "refused", clock, monkeypatch, live
        )
    if silent and not arrived:
        _assert_a_step_the_broker_refuses_changes_nothing(
            tmp_path / "no step", clock, monkeypatch, live
        )
    if arrived and silent:
        _assert_a_successor_is_not_forgotten(tmp_path / "chain", clock, monkeypatch, live)
    args, sim = _one_entry(tmp_path, live)
    lane = next(iter(args["farm"].lanes.values()))
    order = sim.submit_order(
        ex.LimitOrderRequest(
            symbol="NVDA",
            qty=1,
            side=ex.OrderSide.BUY,
            limit_price=99,
            time_in_force=ex.TimeInForce.DAY,
            client_order_id="noesis-waits",
        )
    )
    repeg = ex.PendingEntryRepeg(
        lane=lane,
        symbol="NVDA",
        side="LONG",
        session="RTH",
        client_order_id="noesis-waits",
        broker_order_id=str(order.id),
        initial_limit_price=Decimal(99),
        current_limit_price=Decimal(99),
        hard_limit_price=Decimal("99.90"),
        submitted_mono=ex.time.monotonic(),
        ttl_secs=60.0,
    )
    sim.fail_next("replace_order_by_id", "timeout", applied=arrived)
    if silent:
        sim.fail_next("get_order_by_client_id", 503)
    outcomes = []
    for _ in range(12):
        clock.tick(sim, seconds=3)
        outcomes.append(
            ex.reconcile_pending_entry_repeg(repeg, data=args["data"], feed=DataFeed.SIP)
        )
        sim.complete_replace()
        (working,) = sim.inspect_orders("open", "NVDA")
        assert Decimal(str(working.limit_price)) <= Decimal("99.90")
    # The step the broker made counts as one of the three, and the last one is supervised.
    assert outcomes.count("REPEGGED") == 3 and repeg.repeg_count == 3
    assert repeg.broker_order_id == str(working.id)
    assert Decimal(str(working.limit_price)) == Decimal("99.90")


@_PROGRAMS
def test_two_lost_legs_of_a_reverse(tmp_path: Path, clock: _Clock, live: bool) -> None:
    """The sale of the long and the entry of the short both arrive without an answer."""
    args, sim = _one_entry(tmp_path, live)
    farm, guards = args["farm"], args["guards"]
    sim.open_position("NVDA", 10, "100.00")
    ex.adopt_unmanaged_broker_positions(farm, guards, session="RTH")
    guard = guards["NVDA"]
    guard._set_triggered()
    sim.fail_next("submit_order", "timeout", applied=True)
    for _ in range(3):
        clock.tick(sim)
        tiers._tick(guard, "100", "RTH")
    assert tiers._position_qty(sim, "NVDA") == 0
    guards.clear()
    farm.symbol_lock.release("NVDA", guard.lane.account)
    sim.fail_next("submit_order", "timeout", applied=True)
    assert _dispatch(args) == (True, "AUTO_REVERSE_DISPATCHED")
    assert not _dispatch(args)[0]
    assert [c.payload["side"] for c in _sales(sim)] == ["sell", "sell"]
    assert len(_ids(_sales(sim))) == 2 and tiers._position_qty(sim, "NVDA") < 0


@_PROGRAMS
def test_throttled_entry_frees_its_name(tmp_path: Path, clock: _Clock, live: bool) -> None:
    args, sim = _one_entry(tmp_path, live)
    sim.fail_next("submit_order", 429)
    with pytest.raises(ex.APIError) as refused:
        _dispatch(args)
    assert refused.value.status_code == 429 and len(sim.calls("submit_order")) == 1
    assert not args["guards"] and not args["farm"].symbol_lock.snapshot()
    assert not sim.calls("get_order_by_client_id")
    for lane in args["farm"].lanes.values():
        assert tiers._open_ledger_rows(lane) == 0


def test_throttled_entry_waits_for_the_next_scan(tmp_path: Path) -> None:
    _assert_the_guard_keeps_the_old_entry(tmp_path / "handoff")
    _assert_the_supervisor_asks_for_the_close_of_the_day(tmp_path / "gate")
    sims = tiers._paper_sims()
    for sim in sims.values():
        sim.set_price("NVDA", "100.00")
        sim.fail_next("submit_order", 429)

    def rescan(ctx: SimpleNamespace) -> None:
        for sim in sims.values():
            sim.clear_faults()
        assert tiers._entry_submits(sims, "NVDA") == ["fault:429"]
        (tmp_path / "manifests" / tiers._SCAN_MANIFEST).write_text(
            json.dumps(tiers._scan_with_movers("NVDA"))
        )

    prints = {n: lambda ctx: ctx.sip.deliver("NVDA", "100.00") for n in (2, 3, 4, 7, 8)}
    tiers._run_p3_supervisor(
        tmp_path,
        sims,
        session="RTH",
        cadence=3600.0,
        ticks=9,
        scan_doc=tiers._scan_with_movers("NVDA"),
        script=prints | {5: rescan},
    )
    assert tiers._entry_submits(sims, "NVDA") == ["fault:429", "ok"]


@_PROGRAMS
@pytest.mark.parametrize("method", ["submit_order", "replace_order_by_id"])
def test_throttled_stop_is_not_sent_again_in_the_same_pass(
    tmp_path: Path, clock: _Clock, live: bool, method: str
) -> None:
    first = method == "submit_order"
    script = (lambda sim: sim.fail_next(method, 429)) if first else None
    farm, sim, guards = _holding(tmp_path, live, script=script)
    guard = guards["NVDA"]
    if not first:
        sim.set_price("NVDA", "110.00")
        sim.fail_next(method, 429)
        clock.tick(sim, seconds=3)
        ex.drive_guard_price(guard, Decimal("110.00"), "RTH", trade_ts=sim.now, now_utc=sim.now)
    assert len(sim.calls(method)) == 1 and not sim.calls("get_order_by_client_id")
    assert not guard.lane.unsettled_orders
    assert tiers._stop_cover_qty(sim, "NVDA") == (0 if first else 10)
    for _ in range(4):
        clock.tick(sim, seconds=ex.STOP_COVERAGE_RECONCILE_SECS)
        tiers._cover(farm, guards, "RTH")
        _sound(sim)
    assert tiers._stop_cover_qty(sim, "NVDA") == 10 and not _sales(sim)


@_PROGRAMS
@pytest.mark.parametrize("arrived", [False, True])
def test_restart_while_an_exit_is_unknown(
    tmp_path: Path, clock: _Clock, live: bool, arrived: bool
) -> None:
    _assert_a_restart_remembers_the_sale(tmp_path / "part", clock, live, arrived)
    farm, sim, guards = _holding(tmp_path, live)
    guard = guards["NVDA"]
    price = _breach(sim, guard)
    sim.reset_call_log()
    submit = sim.submit_order

    def lose(request: Any) -> Any:
        sim.fail_next("submit_order", "timeout", applied=arrived)
        sim.fail_next("get_order_by_client_id", 503)  # the look-up at once, not the ladder's own
        return submit(request)

    clock.tick(sim)
    with mock.patch.object(sim, "submit_order", lose), mock.patch.object(sim, "auto_fill", False):
        tiers._tick(guard, price, "RTH")
    assert len(_sales(sim)) == 1 and guard.protection_fault_code == "EXIT_UNCONFIRMED"
    farm, guards = _restarted(farm, sim, live)
    again = guards["NVDA"]
    assert again is not guard and again.lane is not guard.lane
    (known,) = again.lane.unsettled_orders.values()
    assert known.cid == f"exit-{guard._order_id_stem()}" and known.held == 10
    for _ in range(3):
        clock.tick(sim)
        tiers._tick(again, price, "RTH")
        _sound(sim)
    for order in sim.inspect_orders("open", "NVDA") if arrived else []:
        sim.fill(order.id)
    assert tiers._position_qty(sim, "NVDA") == 0
    assert len(_ids(_sales(sim))) == 1 and len(_sales(sim)) == (1 if arrived else 2)


# What a look-up finds is taken for the order that was sent only when it is that order.


class _Wire:
    """alpaca-py's own request loop over a scripted transport. Look-ups get no answer."""

    def __init__(self, client: Any, answers: list[int]) -> None:
        self.answers = answers
        self.sent: list[tuple[str, Any]] = []
        self.limits: list[tuple[str, Any]] = []
        client._session.send = self.send

    def send(self, prepared: Any, **kwargs: Any) -> Response:
        self.limits.append((prepared.method, kwargs["timeout"]))
        response = Response()
        response.status_code = 503
        if prepared.method != "GET":
            self.sent.append((prepared.method, prepared.body))
            response.status_code = self.answers[min(len(self.sent), len(self.answers)) - 1]
        response._content = b'{"code": 1, "message": "offline"}'
        return response


@pytest.mark.parametrize("built", ["for live", "by anybody"])
@pytest.mark.parametrize("answers", [[504, 429, 429, 429], [429], [504]])
def test_a_429_after_a_lost_try_does_not_free_the_name(
    tmp_path: Path, clock: _Clock, built: str, answers: list[int]
) -> None:
    """The first of four tries can have arrived, so the 429 of the last one refuses nothing."""
    lane = tiers._paper_lane(tmp_path)
    key = tiers._FAKE_LIVE_KEY_ID
    client = (
        pf.build_alpaca_live_clients(key, "made-up").trading
        if built == "for live"
        else pf.at.TradingClient("made-up", "made-up", paper=True)
    )
    assert client._retry == (0 if built == "for live" else 3)
    lane.trading_client = client
    wire = _Wire(client, answers)
    entry = ex.LimitOrderRequest(
        symbol="TEST",
        qty=1,
        side=ex.OrderSide.BUY,
        limit_price=10,
        time_in_force=ex.TimeInForce.DAY,
        client_order_id="noesis-lost",
    )
    with pf.open_bounded_duckdb(lane.duckdb_path) as db:
        pf._ensure_entry_decisions_table(db)
        db.execute(
            "INSERT INTO paper_entry_decisions (client_order_id, symbol, side, decision_price, "
            "arrival_price, session, origin) VALUES ('noesis-lost', 'TEST', 'LONG', 10, 10, 'RTH', "
            "'SCAN')"
        )
    assert lane.symbol_lock.try_claim("TEST", lane.account)
    with pytest.raises(ex.APIError) as error:
        lane.broker_submit(entry, intent="AUTONOMOUS_ENTRY", journaled_entry=True)
    assert len(wire.sent) == 1 and error.value.status_code == answers[0]
    lost = answers[0] == 504
    # Neither the order nor its look-up can keep the supervisor waiting without end.
    methods = ["POST", "GET"] if lost else ["POST"]
    assert wire.limits == [(method, pf.BROKER_TIMEOUT_SECS) for method in methods]
    assert isinstance(error.value, pf.OrderUnconfirmed) == lost
    assert tiers._open_ledger_rows(lane) == int(lost)
    assert lane.symbol_lock.snapshot() == ({"TEST": lane.account} if lost else {})
    assert lane.counters.get("entry_rejected_http_429", 0) == int(not lost)


@pytest.mark.parametrize("method", ["PATCH", "DELETE"])
def test_the_library_repeats_no_order_call(tmp_path: Path, clock: _Clock, method: str) -> None:
    lane = tiers._paper_lane(tmp_path)
    lane.trading_client = client = pf.at.TradingClient("made-up", "made-up", paper=True)
    wire = _Wire(client, [504, 429])
    order_id = "904837e3-3b76-47ec-b432-046db621571b"
    with pytest.raises(pf.OrderUnconfirmed):
        if method == "PATCH":
            lane.broker_replace(order_id, ex.ReplaceOrderRequest(qty=1))
        else:
            lane.broker_cancel(order_id)
    assert [sent for sent, _ in wire.sent] == [method]
    # Every other request of the lane's client has the limit too, and so has the price data.
    with contextlib.suppress(ex.APIError):
        client.get_all_positions()
    assert {limit for _, limit in wire.limits} == {pf.BROKER_TIMEOUT_SECS}
    assert all(0 < limit <= 5 for limit in pf.BROKER_TIMEOUT_SECS)
    built = pf.build_alpaca_live_clients(tiers._FAKE_LIVE_KEY_ID, "made-up")
    made = {f"APCA_{name}": "made-up" for name in ("PA1_KEY", "PA1_SECRET")}
    with (
        mock.patch.dict("os.environ", made),
        mock.patch(
            "tier0_sota.live.scanner.resolve_alpaca_env_creds", lambda _acct: ("made-up",) * 2
        ),
    ):
        farm = pf.PaperFarmCoordinator(tmp_path / "farm", auto_wire_ibkr_submitter=False)
    clients = [built.trading, built.data, farm.data_client]
    clients += [each.trading_client for each in farm.lanes.values()]
    assert len(clients) == 3 + len(pf.ALPACA_LANE_PROFILES)
    for each in clients:
        assert each is not None
        wire = _Wire(each, [500])
        with contextlib.suppress(ex.APIError):
            each.get("/any")
        assert wire.limits == [("GET", pf.BROKER_TIMEOUT_SECS)]


_TAKEN = _api_error(422, "client_order_id must be unique")
# What is wrong with the order behind the id. A market sale that filled is right, a stop is not.
_WRONG: dict[str, dict[str, Any]] = {
    "another order": {"symbol": "ELSE", "side": "other", "qty": "20"},
    "symbol": {"symbol": "ELSE"},
    "side": {"side": "other"},
    "less": {"qty": "1"},
    "more": {"qty": "20"},
    "no quantity": {"qty": None},
    "kind": {"type": OrderType.TRAILING_STOP},
    "another id": {"client_order_id": "theirs"},
    **{
        status: {"status": OrderStatus(status)}
        for status in ("canceled", "expired", "rejected", "replaced", "pending_cancel")
    },
}


def _asked(kind: str) -> Any:
    common = {"symbol": "NVDA", "client_order_id": "ours", "time_in_force": ex.TimeInForce.DAY}
    if kind == "entry":
        return ex.LimitOrderRequest(qty=2, side=ex.OrderSide.BUY, limit_price=90, **common)
    if kind == "stop":
        return ex.StopOrderRequest(qty=2, side=ex.OrderSide.SELL, stop_price=90, **common)
    return ex.MarketOrderRequest(qty=2, side=ex.OrderSide.SELL, **common)


@pytest.mark.parametrize("lost", ["duplicate", "timeout"])
@pytest.mark.parametrize("kind", ["entry", "stop", "sale"])
@pytest.mark.parametrize("wrong", [*_WRONG, "price", "filled", "nothing"])
def test_only_the_order_that_was_sent_is_taken_for_it(
    tmp_path: Path, clock: _Clock, kind: str, wrong: str, lost: str
) -> None:
    """BUY 1 TEST is not answered by SELL 20 ELSE, and not by an order that has ended."""
    _farm, sim, guards = _holding(tmp_path, False)
    lane, request = guards["NVDA"].lane, _asked(kind)
    lane.broker_cancel(tiers._resting_stops(sim, "NVDA")[0].id)
    with mock.patch.object(sim, "auto_fill", False):
        found = sim.submit_order(request.model_copy(update={"client_order_id": "seen"}))
    sim.external_cancel(found.id)
    change = dict(_WRONG.get(wrong, {}))
    if change.get("side"):
        change["side"] = next(side for side in ex.OrderSide if side is not request.side)
    if wrong == "price":
        change = {"limit_price": "89", "stop_price": "89"}
    if wrong == "filled":
        change = {"status": OrderStatus.FILLED, "filled_qty": "2"}
    found = found.model_copy(update={"client_order_id": "ours"} | change)
    intent: Any = "AUTONOMOUS_ENTRY" if kind == "entry" else "PROTECTIVE"
    right = wrong == "nothing" or (kind, wrong) in {
        ("sale", "price"),
        ("sale", "filled"),
        ("entry", "filled"),
    }
    sim.reset_call_log()
    sim.fail_next("submit_order", _TAKEN if lost == "duplicate" else "timeout")
    held = Decimal(10) if kind == "sale" else None
    with mock.patch.object(sim, "get_order_by_client_id", return_value=found):
        if right:
            assert lane.broker_submit(request, intent=intent, held=held) is found
        else:
            with pytest.raises(pf.OrderUnconfirmed, match="another order"):
                lane.broker_submit(request, intent=intent, held=held)
    assert len(sim.calls("submit_order")) == 1
    if kind == "entry":
        assert not lane.unsettled_orders
        return
    after = _asked(kind).model_copy(update={"client_order_id": "next"})
    slot = ("NVDA", ex.OrderSide.SELL, kind == "stop")
    # Another id than the one that was asked for says nothing about ours. And a sale is over when
    # it has ended and the shares it sold are gone, not when a look-up shows something else.
    if wrong == "another id" or (kind == "sale" and wrong not in ("canceled", "expired")):
        still = wrong not in ("rejected", "replaced")
        assert lane.unsettled_orders[slot].cid == "ours"
        with (
            mock.patch.object(sim, "auto_fill", False),
            mock.patch.object(sim, "get_order_by_client_id", return_value=found),
            pytest.raises(pf.OrderUnconfirmed) if still else contextlib.nullcontext(),
        ):
            lane.broker_submit(after, intent=intent, held=held)
        assert len(sim.calls("submit_order")) == 1 + (not still)
        assert (slot in lane.unsettled_orders) == still
        if kind == "sale" and wrong in ("symbol", "side"):
            # Not even a filled one, whatever the position shows.
            sold = found.model_copy(update={"status": OrderStatus.FILLED, "filled_qty": "2"})
            with mock.patch.object(sim, "get_order_by_client_id", return_value=sold):
                assert lane.sale_open("NVDA", ex.OrderSide.SELL, Decimal(0))
            assert lane.unsettled_orders[slot].sold is None
        return
    if right:
        return
    # The id belongs to that order, so ours is not there. The next one has an id of its own.
    with (
        mock.patch.object(sim, "auto_fill", False),
        mock.patch.object(sim, "get_order_by_client_id", return_value=found),
    ):
        assert lane.broker_submit(after, intent=intent, held=held).client_order_id == "next"
    assert not lane.unsettled_orders


@_PROGRAMS
@pytest.mark.parametrize("kind", ["stop", "sale"])
def test_first_try_arrives_just_ahead_of_the_second(
    tmp_path: Path, clock: _Clock, live: bool, kind: str
) -> None:
    """The refusal of the second one is the work of the first, so it is not a refusal."""
    _farm, sim, guards = _holding(tmp_path, live)
    lane = guards["NVDA"].lane
    lane.broker_cancel(tiers._resting_stops(sim, "NVDA")[0].id)
    request = _asked(kind)
    sim.fail_next("submit_order", "timeout")
    with pytest.raises(pf.OrderUnconfirmed):
        lane.broker_submit(request, intent="PROTECTIVE", held=Decimal(10))
    first = sim.calls("submit_order")[-1]
    submit = sim.submit_order

    def overtaken(again: Any) -> Any:
        _arrive(sim, first)
        # The shares can be what the broker checks before the id.
        sim.fail_next("submit_order", _api_error(403, "insufficient qty available for order"))
        return submit(again)

    with (
        mock.patch.object(sim, "auto_fill", False),
        mock.patch.object(sim, "submit_order", overtaken),
    ):
        order = lane.broker_submit(request, intent="PROTECTIVE", held=Decimal(10))
    assert order.client_order_id == "ours"
    assert [o.client_order_id for o in sim.inspect_orders("open", "NVDA")] == ["ours"]
    if kind == "stop":
        assert not lane.unsettled_orders
        return
    # A sale that was found stays on record until it has ended and the position shows it.
    assert lane.sale_open("NVDA", ex.OrderSide.SELL, Decimal(10))
    sim.fill(order.id)
    assert lane.sale_open("NVDA", ex.OrderSide.SELL, Decimal(10))
    assert not lane.sale_open("NVDA", ex.OrderSide.SELL, Decimal(8)) and not lane.unsettled_orders


@pytest.mark.parametrize("lost", ["exit-x-1", "exit-x"])
def test_a_lost_rung_is_not_the_one_before_it(tmp_path: Path, clock: _Clock, lost: str) -> None:
    """``exit-x-1`` can still arrive, so a sale under ``exit-x`` does not go beside it."""
    _farm, sim, guards = _holding(tmp_path, False)
    lane = guards["NVDA"].lane
    lane.broker_cancel(tiers._resting_stops(sim, "NVDA")[0].id)
    sim.fail_next("submit_order", "timeout")
    with pytest.raises(pf.OrderUnconfirmed):
        lane.broker_submit(_sale(lost), intent="PROTECTIVE")
    if lost == "exit-x":  # the same one goes again at once
        assert lane.broker_submit(_sale("exit-x"), intent="PROTECTIVE").client_order_id == lost
        return
    with pytest.raises(pf.OrderUnconfirmed, match="can still arrive"):
        lane.broker_submit(_sale("exit-x"), intent="PROTECTIVE")
    clock.tick(sim, seconds=pf.ORDER_ARRIVAL_SECS)
    assert lane.broker_submit(_sale("exit-x"), intent="PROTECTIVE").client_order_id == lost
    assert not lane.unsettled_orders


def test_a_lost_trailing_stop_is_a_stop(tmp_path: Path, clock: _Clock) -> None:
    """A sale does not wait for it, and the next stop goes under its id."""
    _farm, sim, guards = _holding(tmp_path, False)
    lane = guards["NVDA"].lane
    trail = TrailingStopOrderRequest(
        symbol="NVDA",
        qty=10,
        side=ex.OrderSide.SELL,
        trail_percent=2.0,
        time_in_force=ex.TimeInForce.GTC,
        client_order_id="stop-trail",
    )
    sim.fail_next("submit_order", "timeout")
    with pytest.raises(pf.OrderUnconfirmed):
        lane.broker_submit(trail, intent="PROTECTIVE")
    assert list(lane.unsettled_orders) == [("NVDA", ex.OrderSide.SELL, True)]
    assert not lane.sale_open("NVDA", ex.OrderSide.SELL)


# A stop that is being replaced.


def _patch(qty: int = 10, stop: float = 99, cid: str | None = None) -> Any:
    return ex.ReplaceOrderRequest(qty=qty, stop_price=stop, client_order_id=cid)


def _patches(sim: Sim) -> list[Any]:
    return sim.calls("replace_order_by_id")


@_PROGRAMS
@pytest.mark.parametrize("by", ["new id", "old id"])
@pytest.mark.parametrize(("qty", "stop"), [(1, 95), (1, 99), (10, 95), (10, 99)])
def test_a_successor_with_other_terms_is_not_the_answer(
    tmp_path: Path, clock: _Clock, live: bool, by: str, qty: int, stop: int
) -> None:
    """Ten shares at 99 are wanted. An earlier PATCH made one share at 95 of the same stop."""
    _farm, sim, guards = _holding(tmp_path, live)
    lane = guards["NVDA"].lane
    (old,) = tiers._resting_stops(sim, "NVDA")
    sim.fail_next("replace_order_by_id", "timeout", applied=True)
    sim.fail_next("get_order_by_client_id", 503)
    with pytest.raises(pf.OrderUnconfirmed):
        lane.broker_replace(old.id, _patch(qty, stop, "stop-lost"))
    if by == "old id":
        sim.fail_next("get_order_by_client_id", 404)
    if (qty, stop) == (10, 99):
        assert lane.broker_replace(old.id, _patch()).client_order_id == "stop-lost"
    else:
        with pytest.raises(pf.OrderUnconfirmed, match="not the asked replacement"):
            lane.broker_replace(old.id, _patch())
    assert len(_patches(sim)) == 1 and not lane.unsettled_orders
    # What rests is read again, and it can be replaced like any other stop.
    (now,) = tiers._resting_stops(sim, "NVDA")
    assert now.client_order_id == "stop-lost"
    assert lane.broker_replace(now.id, _patch(10, 99.5)).status.value == "new"


def _assert_the_guard_takes_no_other_stop(root: Path, clock: _Clock, live: bool) -> None:
    """The raise arrived. Either look-up shows it with other terms than the stop had (P1-4)."""
    for by in ("new id", "old id"):
        for name, change in (
            ("all", {"symbol": "MSFT", "side": ex.OrderSide.BUY, "qty": "1"}),
            ("symbol", {"symbol": "MSFT"}),
            ("side", {"side": ex.OrderSide.BUY}),
            ("quantity", {"qty": "1"}),
            ("kind", {"type": OrderType.TRAILING_STOP}),
        ):
            farm, sim, guards = _holding(root / by / name, live)
            guard = guards["NVDA"]
            (old,) = tiers._resting_stops(sim, "NVDA")
            by_cid, by_id = sim.get_order_by_client_id, sim.get_order_by_id

            def look(
                cid: str, by: str = by, read: Any = by_cid, change: dict[str, Any] = change
            ) -> Any:
                if by == "old id":
                    raise _api_error(404, "order not found")
                return read(cid).model_copy(update=change)

            def look_by_id(
                order_id: Any,
                *args: Any,
                old: str = str(old.id),
                read: Any = by_id,
                change: dict[str, Any] = change,
            ) -> Any:
                order = read(order_id, *args)
                return order if str(order_id) == old else order.model_copy(update=change)

            sim.set_price("NVDA", "110.00")
            guard.last_stop_replace_mono = 0.0
            clock.tick(sim, seconds=3)
            sim.fail_next("replace_order_by_id", "timeout", applied=True)
            with (
                mock.patch.object(sim, "get_order_by_client_id", look),
                mock.patch.object(sim, "get_order_by_id", look_by_id)
                if by == "old id"
                else contextlib.nullcontext(),
            ):
                ex.drive_guard_price(
                    guard, Decimal("110.00"), "RTH", trade_ts=sim.now, now_utc=sim.now
                )
            assert len(_patches(sim)) == 1
            child = guard.child
            assert (child.symbol, child.side.value, Decimal(child.qty)) == ("NVDA", "sell", 10)
            assert str(child.id) == str(old.id), (by, name)
            for _ in range(3):
                clock.tick(sim, seconds=ex.STOP_COVERAGE_RECONCILE_SECS)
                tiers._cover(farm, guards, "RTH")
            (stop,) = tiers._resting_stops(sim, "NVDA")
            assert str(stop.id) == str(guard.child.id) and tiers._stop_cover_qty(sim, "NVDA") == 10


@_PROGRAMS
@pytest.mark.parametrize("lost", ["now", "before"])
def test_a_successor_of_another_stop_is_not_the_answer(
    tmp_path: Path, clock: _Clock, live: bool, lost: str
) -> None:
    """It has the asked terms and the id, but it took the place of another order."""
    if lost == "now":
        _assert_the_guard_takes_no_other_stop(tmp_path / "guard", clock, live)
    _farm, sim, guards = _holding(tmp_path, live)
    lane = guards["NVDA"].lane
    (old,) = tiers._resting_stops(sim, "NVDA")
    read = sim.get_order_by_client_id

    def other(cid: str) -> Any:
        return read(cid).model_copy(update={"replaces": uuid4()})

    sim.fail_next("replace_order_by_id", "timeout", applied=True)
    if lost == "before":
        sim.fail_next("get_order_by_client_id", 503)
        with pytest.raises(pf.OrderUnconfirmed, match="No answer"):
            lane.broker_replace(old.id, _patch(10, 99))
    with (
        mock.patch.object(sim, "get_order_by_client_id", other),
        pytest.raises(pf.OrderUnconfirmed, match="not the asked replacement"),
    ):
        lane.broker_replace(old.id, _patch(10, 99))
    assert len(_patches(sim)) == 1 and not lane.unsettled_orders

    # The same by way of the old stop: its successor has to have the id that the old stop names,
    # the old stop as its predecessor, and be a stop of the same name and side.
    by_id = sim.get_order_by_id
    for change, match in (
        ({"id": uuid4(), "symbol": "MSFT", "replaces": None}, "another order"),
        ({"symbol": "MSFT", "replaces": None}, "not the asked replacement"),
        ({"symbol": "MSFT"}, "not the asked replacement"),
        ({"side": ex.OrderSide.BUY}, "not the asked replacement"),
        ({"type": OrderType.TRAILING_STOP}, "not the asked replacement"),
        ({"replaces": None}, "not the asked replacement"),
        ({}, None),
    ):
        (old,) = tiers._resting_stops(sim, "NVDA")

        def read_by_id(
            order_id: Any, *args: Any, of: Any = old.id, change: dict[str, Any] = change
        ) -> Any:
            order = by_id(order_id, *args)
            return order if order_id == of else order.model_copy(update=change)

        sim.fail_next("replace_order_by_id", "timeout", applied=True)
        with (
            mock.patch.object(sim, "get_order_by_client_id", side_effect=_api_error(404, "none")),
            mock.patch.object(sim, "get_order_by_id", read_by_id),
        ):
            if match is None:
                assert lane.broker_replace(old.id, _patch(10, 99)).symbol == "NVDA"
            else:
                with pytest.raises(pf.OrderUnconfirmed, match=match):
                    lane.broker_replace(old.id, _patch(10, 99))
        # Another order than the one that was asked for proves nothing, so ours stays open.
        assert (str(old.id) in lane.unsettled_orders) == (match == "another order")


@_PROGRAMS
@pytest.mark.parametrize("by", ["new id", "old id"])
@pytest.mark.parametrize(
    ("first", "second", "right"),
    [
        ({"qty": 1, "stop_price": 99}, {"stop_price": 99}, False),
        ({"qty": 10, "stop_price": 95}, {"qty": 10}, False),
        ({"stop_price": 99}, {"stop_price": 99}, True),
        ({"qty": 10, "stop_price": 99}, {"stop_price": 99}, True),
    ],
)
def test_what_a_patch_leaves_out_has_to_be_as_before(
    tmp_path: Path,
    clock: _Clock,
    live: bool,
    by: str,
    first: dict[str, Any],
    second: dict[str, Any],
    right: bool,
) -> None:
    """Only the price is asked for, and the successor has it, but for one share instead of ten."""
    _farm, sim, guards = _holding(tmp_path, live)
    lane = guards["NVDA"].lane
    (old,) = tiers._resting_stops(sim, "NVDA")
    sim.fail_next("replace_order_by_id", "timeout", applied=True)
    sim.fail_next("get_order_by_client_id", 503)
    with pytest.raises(pf.OrderUnconfirmed):
        lane.broker_replace(old.id, ex.ReplaceOrderRequest(**first, client_order_id="stop-lost"))
    if by == "old id":
        sim.fail_next("get_order_by_client_id", 404)
    asked = ex.ReplaceOrderRequest(**second)
    if right:
        assert lane.broker_replace(old.id, asked).client_order_id == "stop-lost"
    else:
        with pytest.raises(pf.OrderUnconfirmed, match="not the asked replacement"):
            lane.broker_replace(old.id, asked)
    assert len(_patches(sim)) == 1 and not lane.unsettled_orders


@_PROGRAMS
@pytest.mark.parametrize("ends", ["replaced", "rejected"])
@pytest.mark.parametrize("shown", ["no", "yes"])
def test_no_patch_while_the_old_stop_is_being_replaced(
    tmp_path: Path, clock: _Clock, live: bool, ends: str, shown: str
) -> None:
    _farm, sim, guards = _holding(tmp_path, live)
    lane = guards["NVDA"].lane
    (old,) = tiers._resting_stops(sim, "NVDA")
    sim.replace_pending = "until_completed"
    read = sim.get_order_by_client_id

    def look(cid: str) -> Any:
        if shown == "no":
            sim.fail_next("get_order_by_client_id", 404)
        return read(cid)

    with mock.patch.object(sim, "get_order_by_client_id", look):
        sim.fail_next("replace_order_by_id", "timeout", applied=True)
        sim.fail_next("get_order_by_client_id", 503)
        with pytest.raises(pf.OrderUnconfirmed):
            lane.broker_replace(old.id, _patch(10, 99, "stop-lost"))
        assert sim.get_order_by_id(old.id).status.value == "pending_replace"
        # The read of the old stop can be a moment behind the one of its successor.
        behind = sim.get_order_by_id(old.id).model_copy(update={"status": OrderStatus.NEW})
        if shown == "yes":
            with (
                mock.patch.object(sim, "get_order_by_id", return_value=behind),
                pytest.raises(pf.OrderUnconfirmed, match="still being replaced"),
            ):
                lane.broker_replace(old.id, _patch(10, 99))
            assert str(old.id) in lane.unsettled_orders
        for _ in range(15):  # past every time limit
            clock.tick()
            with pytest.raises(pf.OrderUnconfirmed):
                lane.broker_replace(old.id, _patch(10, 99.5))
            assert len(_patches(sim)) == 1 and str(old.id) in lane.unsettled_orders
        if ends == "rejected":  # the old stop goes on as it was
            (successor,) = [
                o for o in sim.inspect_orders("all", "NVDA") if o.client_order_id == "stop-lost"
            ]
            sim.external_cancel(successor.id)
        else:
            sim.complete_replace()
        sim.replace_pending = "never"
        if ends == "rejected" and shown == "yes":
            with pytest.raises(pf.OrderUnconfirmed, match="not the asked replacement"):
                lane.broker_replace(old.id, _patch(10, 99))
        if ends == "replaced":
            assert lane.broker_replace(old.id, _patch(10, 99)).client_order_id == "stop-lost"
            assert len(_patches(sim)) == 1
        elif shown == "yes":
            assert lane.broker_replace(old.id, _patch(10, 99)).status.value == "new"
            assert len(_patches(sim)) == 2
    assert tiers._stop_cover_qty(sim, "NVDA") == 10


@_PROGRAMS
@pytest.mark.parametrize("late", ["never", "just ahead", "after"])
def test_a_patch_that_did_not_arrive_goes_again_under_its_id(
    tmp_path: Path, clock: _Clock, live: bool, late: str
) -> None:
    _farm, sim, guards = _holding(tmp_path, live)
    lane = guards["NVDA"].lane
    (old,) = tiers._resting_stops(sim, "NVDA")
    sim.fail_next("replace_order_by_id", "timeout")
    with pytest.raises(pf.OrderUnconfirmed):
        lane.broker_replace(old.id, _patch(10, 99, "stop-lost"))
    replace_order = sim.replace_order_by_id

    def arrive() -> None:
        with contextlib.suppress(ex.APIError):
            replace_order(old.id, _patch(10, 99, "stop-lost"))
        sim.call_log.pop()

    def overtaken(*args: Any) -> Any:
        if late == "just ahead":
            arrive()
        return replace_order(*args)

    with mock.patch.object(sim, "replace_order_by_id", overtaken):
        if late == "just ahead":  # 422, because the order it names has been replaced
            with pytest.raises(pf.OrderUnconfirmed, match="not the asked replacement"):
                lane.broker_replace(old.id, _patch(10, 99.5, "stop-next"))
        else:
            lane.broker_replace(old.id, _patch(10, 99.5, "stop-next"))
    if late == "after":
        arrive()
    assert _ids(_patches(sim)) == {"stop-lost"} and len(_patches(sim)) == 2
    (stop,) = tiers._resting_stops(sim, "NVDA")
    assert Decimal(str(stop.stop_price)) == (99 if late == "just ahead" else Decimal("99.5"))
    assert not lane.unsettled_orders


@_PROGRAMS
def test_no_patch_for_a_stop_that_ended_meanwhile(
    tmp_path: Path, clock: _Clock, live: bool
) -> None:
    _farm, sim, guards = _holding(tmp_path, live)
    lane = guards["NVDA"].lane
    (old,) = tiers._resting_stops(sim, "NVDA")
    sim.fail_next("replace_order_by_id", "timeout")
    with pytest.raises(pf.OrderUnconfirmed):
        lane.broker_replace(old.id, _patch())
    sim.external_cancel(old.id)
    with pytest.raises(pf.OrderUnconfirmed, match="is canceled"):
        lane.broker_replace(old.id, _patch())
    assert len(_patches(sim)) == 1 and not lane.unsettled_orders


# A waiting entry whose re-peg the broker made without an answer.


def _waiting(
    root: Path, live: bool, monkeypatch: pytest.MonkeyPatch, *, qty: int = 1, ttl: float = 4.0
) -> tuple[Any, Sim, Callable[[], str]]:
    monkeypatch.setenv("TIER0_LIVE_MICRO_1SHARE_ENABLED", "true")
    args, sim = _one_entry(root, live)
    order = sim.submit_order(
        ex.LimitOrderRequest(
            symbol="NVDA",
            qty=qty,
            side=ex.OrderSide.BUY,
            limit_price=99,
            time_in_force=ex.TimeInForce.DAY,
            client_order_id="noesis-waits",
        )
    )
    repeg = ex.PendingEntryRepeg(
        lane=next(iter(args["farm"].lanes.values())),
        symbol="NVDA",
        side="LONG",
        session="RTH",
        client_order_id="noesis-waits",
        broker_order_id=str(order.id),
        initial_limit_price=Decimal(99),
        current_limit_price=Decimal(99),
        hard_limit_price=Decimal("99.90"),
        qty=qty,
        submitted_mono=ex.time.monotonic(),
        last_repeg_mono=ex.time.monotonic(),
        ttl_secs=ttl,
    )
    sim.reset_call_log()

    def step() -> str:
        return ex.reconcile_pending_entry_repeg(repeg, data=args["data"], feed=DataFeed.SIP)

    return repeg, sim, step


def _replaced(sim: Sim, order_id: Any) -> Any:
    """The broker makes the successor, and nobody hears of it."""
    successor = sim.replace_order_by_id(order_id, ex.ReplaceOrderRequest(limit_price=99.3))
    sim.complete_replace()
    sim.reset_call_log()
    return successor


def _assert_the_old_entry_stays_until_the_new_one_took_over(
    root: Path, clock: _Clock, monkeypatch: pytest.MonkeyPatch, live: bool
) -> None:
    """The successor is refused while it is ``pending_new``, and the old order works on."""
    for answer, steps in (("lost", 0), ("in time", 0), ("in time", 2), ("unread", 0)):
        (root / f"{answer} {steps}").mkdir(parents=True)
        repeg, sim, step = _waiting(root / f"{answer} {steps}", live, monkeypatch)
        repeg.repeg_count = steps
        sim.replace_pending = "until_completed"
        old = repeg.broker_order_id
        if answer == "lost":
            sim.fail_next("replace_order_by_id", "timeout", applied=True)
        clock.tick(sim, seconds=3)
        assert step() == ("ORDER_UNCONFIRMED" if answer == "lost" else "REPEGGED")
        assert sim.get_order_by_id(old).status.value == "pending_replace"
        (new,) = [o for o in sim.inspect_orders("all", "NVDA") if str(o.replaces) == old]
        assert not repeg.completed
        clock.tick(sim, seconds=0.5)
        assert step() == "PENDING_REPLACE" and not repeg.completed
        sim.external_cancel(new.id)
        clock.tick(sim, seconds=1.5)
        if answer == "unread":
            # Whether the old one works is not known, so nothing is given up for it.
            with mock.patch.object(sim, "get_order_by_id", side_effect=TimeoutError("none")):
                assert step() == ("ORDER_UNCONFIRMED" if live else "CANCEL_OUTCOME_UNKNOWN")
            read = sim.get_order_by_id

            def silent(order_id: Any, *args: Any, read: Any = read, old: str = old) -> Any:
                if str(order_id) == old:
                    raise TimeoutError("none")
                return read(order_id, *args)

            with mock.patch.object(sim, "get_order_by_id", silent):
                assert step() == ("PENDING_REPLACE" if live else "ORDER_UNCONFIRMED")
                assert not repeg.completed
        outcome = step()
        assert repeg.broker_order_id == old and repeg.current_limit_price == 99
        assert not repeg.replacing
        if live:  # no time limit there, so the entry goes on with its steps, or rests at the last
            assert sim.get_order_by_id(old).status.value in ("new", "pending_replace")
            assert repeg.completed == (steps == 2) == (outcome == "MAX_REPEGS_REACHED")
        else:
            assert outcome == "TTL_CANCELED_UNFILLED" and repeg.completed
            assert not sim.inspect_orders("open", "NVDA")
            assert len(sim.calls("cancel_order_by_id")) == 1
            assert sim.get_order_by_id(old).status.value == "canceled"


def _assert_a_step_the_broker_refuses_changes_nothing(
    root: Path, clock: _Clock, monkeypatch: pytest.MonkeyPatch, live: bool
) -> None:
    """The successor comes back refused, or the PATCH does. The old order works on (P1-3)."""
    for answer in ("rejected", "canceled", 404, 422, "404, then silence"):
        (root / str(answer)).mkdir(parents=True)
        repeg, sim, step = _waiting(root / str(answer), live, monkeypatch)
        old, patch = repeg.broker_order_id, sim.replace_order_by_id
        if answer in ("rejected", "canceled"):
            sim.reject_next_order()
        else:
            sim.fail_next("replace_order_by_id", 422 if answer == 422 else 404)

        def refused(*args: Any, patch: Any = patch, status: Any = answer) -> Any:
            return patch(*args).model_copy(update={"status": OrderStatus(status)})

        clock.tick(sim, seconds=3)
        with (
            mock.patch.object(sim, "replace_order_by_id", refused)
            if answer in ("rejected", "canceled")
            else contextlib.nullcontext()
        ):
            if answer == "404, then silence":
                read = sim.get_order_by_id
                answers = iter([read(old)])  # the read ahead of the step, and none after it

                def dries_up(order_id: Any, *args: Any, answers: Any = answers) -> Any:
                    for found in answers:
                        return found
                    raise TimeoutError("no answer")

                with mock.patch.object(sim, "get_order_by_id", dries_up):
                    outcome = step()
            else:
                outcome = step()
        assert outcome in ("REPLACE_REFUSED", "REPLACE_RACE", "ORDER_UNCONFIRMED"), answer
        assert len(_patches(sim)) == 1 and not repeg.replacing and not repeg.completed
        assert (repeg.broker_order_id, repeg.current_limit_price) == (old, 99)
        assert repeg.repeg_count == 0 and sim.get_order_by_id(old).status.value == "new"
        clock.tick(sim, seconds=3)
        if live:  # the next step is the first
            assert step() == "REPEGGED" and repeg.repeg_count == 1
        else:
            assert step() == "TTL_CANCELED_UNFILLED" and repeg.completed
            assert not sim.inspect_orders("open", "NVDA")
            assert sim.get_order_by_id(old).status.value == "canceled"
    # One that did end is settled by its own read, and leaves nothing behind.
    (root / "ended").mkdir()
    repeg, sim, step = _waiting(root / "ended", live, monkeypatch)
    patch = sim.replace_order_by_id
    clock.tick(sim, seconds=3)
    sim.fail_next("replace_order_by_id", "timeout")
    assert step() == "ORDER_UNCONFIRMED" and repeg.lane.unsettled_orders

    def too_late(order_id: Any, request: Any) -> Any:
        sim.fill(order_id)
        return patch(order_id, request)

    repeg.last_repeg_mono, repeg.ttl_secs = 0.0, 60.0
    with mock.patch.object(sim, "replace_order_by_id", too_late):
        first = step()
    outcomes = {first} if repeg.completed else {first, step()}
    assert "FILLED" in outcomes and repeg.completed and not repeg.lane.unsettled_orders


def _assert_a_successor_is_not_forgotten(
    root: Path, clock: _Clock, monkeypatch: pytest.MonkeyPatch, live: bool
) -> None:
    """A names B once, and from then on no read shows A or B. C works, unlinked (P1-5)."""
    for told in (
        "by the read of A",
        "by the look-up of the step",
        "by the look-up, and B is over",
        "by the cancel of A",
    ):
        (root / told).mkdir(parents=True)
        repeg, sim, step = _waiting(root / told, live, monkeypatch)
        if live and told == "by the cancel of A":
            continue  # no time limit there, so no cancel either
        first = repeg.broker_order_id
        read, listed = sim.get_order_by_id, sim.get_orders
        silent: set[str] = set()

        def quiet(order_id: Any, *args: Any, silent: Any = silent, read: Any = read) -> Any:
            if str(order_id) in silent:
                raise _api_error(404, "order not found") if live else TimeoutError("no answer")
            return read(order_id, *args)

        def rows(*args: Any, listed: Any = listed, **kwargs: Any) -> list[Any]:
            found = listed(*args, **kwargs)
            return [order.model_copy(update={"replaces": None}) for order in found]

        def chain(
            sim: Sim = sim, silent: Any = silent, told: str = told, first: str = first
        ) -> str:
            sim.complete_replace()
            (second,) = sim.inspect_orders("open", "NVDA")
            silent.add(str(second.id))
            if told != "by the read of A":
                silent.add(first)
            return str(_replaced(sim, second.id).id)

        with (
            mock.patch.object(sim, "get_order_by_id", quiet),
            mock.patch.object(sim, "get_orders", rows),
        ):
            clock.tick(sim, seconds=3)
            if told == "by the read of A":
                sim.fail_next("replace_order_by_id", "timeout", applied=True)
                sim.fail_next("get_order_by_client_id", 503)
                assert step() == "ORDER_UNCONFIRMED"
                third = chain()
                clock.tick(sim)
                assert step() in ("ORDER_UNCONFIRMED", "CANCEL_OUTCOME_UNKNOWN")
                silent.add(first)
            elif told.startswith("by the look-up"):
                # The PATCH arrives, A says so, and B can't be read or has been replaced itself.
                over = told.endswith("B is over")
                sim.fail_next("replace_order_by_id", "timeout", applied=True)
                by_cid = mock.Mock(side_effect=_api_error(404, "order not found"))
                look = {"n": 0}

                def once(
                    order_id: Any,
                    *args: Any,
                    look: Any = look,
                    read: Any = read,
                    sim: Sim = sim,
                    first: str = first,
                    over: bool = over,
                ) -> Any:
                    look["n"] += 1
                    if look["n"] == 1:
                        return read(order_id, *args)
                    sim.complete_replace()
                    if str(order_id) != first and not over:
                        raise TimeoutError("no answer")
                    if str(order_id) != first:
                        _replaced(sim, order_id)
                    return read(order_id, *args)

                with (
                    mock.patch.object(sim, "get_order_by_client_id", by_cid),
                    mock.patch.object(sim, "get_order_by_id", once),
                ):
                    assert step() == "ORDER_UNCONFIRMED"
                if over:
                    (last,) = sim.inspect_orders("open", "NVDA")
                    third = str(last.id)
                    silent |= {first, str(last.replaces)}
                else:
                    third = chain()
                # As after a restart: nothing but the entry itself remembers the step.
                repeg.lane.unsettled_orders.clear()
            else:
                # The broker replaced A on its own just ahead of the cancel at the time limit.
                cancel = sim.cancel_order_by_id

                def overtaken(order_id: Any, cancel: Any = cancel, sim: Sim = sim) -> Any:
                    _replaced(sim, order_id)
                    return cancel(order_id)

                clock.tick(sim)
                with mock.patch.object(sim, "cancel_order_by_id", overtaken):
                    assert step() in ("CANCEL_REFUSED", "CANCEL_PENDING")
                third = chain()
            for _ in range(5):
                clock.tick(sim, seconds=31)
                assert step() in ("ORDER_UNCONFIRMED", "CANCEL_OUTCOME_UNKNOWN"), told
                assert not repeg.completed
                assert [str(o.id) for o in sim.inspect_orders("open", "NVDA")] == [third]
        # As soon as B can be read, C is the entry, and its time is over.
        clock.tick(sim)
        assert step() == ("REPEGGED" if live else "TTL_CANCELED_UNFILLED")
        assert repeg.broker_order_id == third and repeg.completed != live
        assert not repeg.lane.unsettled_orders


def _assert_a_refused_step_does_not_hold_the_name_for_good(
    root: Path, clock: _Clock, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The new order was refused and the old one can't be read: only the open book frees it."""
    for steps in (1, 2):
        (root / str(steps)).mkdir(parents=True)
        repeg, sim, step = _waiting(root / str(steps), False, monkeypatch)
        sim.replace_pending = "until_completed"
        for _ in range(steps):
            sim.complete_replace()
            old = repeg.broker_order_id
            clock.tick(sim, seconds=1.5)
            assert step() == "REPEGGED" and repeg.replacing == old
        sim.external_cancel(repeg.broker_order_id)
        read, listed = sim.get_order_by_id, sim.get_orders

        def silent(order_id: Any, *args: Any, read: Any = read, old: str = old) -> Any:
            if str(order_id) == old:
                raise TimeoutError("none")
            return read(order_id, *args)

        def rows(*args: Any, listed: Any = listed, **kwargs: Any) -> list[Any]:
            found = listed(*args, **kwargs)
            return [order.model_copy(update={"replaces": None}) for order in found]

        with (
            mock.patch.object(sim, "get_order_by_id", silent),
            mock.patch.object(sim, "get_orders", rows),
        ):
            for _ in range(4):
                clock.tick(sim, seconds=31)
                assert step() == "ORDER_UNCONFIRMED" and not repeg.completed
            sim.external_cancel(old)
            outcomes = []
            for _ in range(3):
                clock.tick(sim, seconds=31)
                outcomes.append(step())
        assert outcomes == ["ORDER_UNCONFIRMED", "TTL_CONFIRMED_FLAT", "COMPLETED"]


def _assert_the_guard_keeps_the_old_entry(root: Path) -> None:
    """The supervisor hands the guard no successor that can still be refused."""
    from tests import test_item835_exit_ladder_reads as ladder
    from tests.test_item1231_paper_cancel_fill_race import _priority_scan_doc

    sims = ladder._resting_sims(session="PRE_MARKET")
    seen: dict[str, Any] = {}
    reconcile = ex.reconcile_pending_entry_repeg
    for sim in sims.values():
        sim.set_price("NVDA", "100.02")
        sim.replace_pending = "until_completed"

    def spy(repeg: ex.PendingEntryRepeg, *args: Any, **kwargs: Any) -> str:
        if "old" not in seen:  # one step of three cents, and the price stays above it
            seen["old"] = repeg.broker_order_id
            repeg.cadence_secs, repeg.max_repegs = 0.0, 1
            repeg.hard_limit_price = repeg.current_limit_price + Decimal("0.03")
            for sim in sims.values():
                sim.set_price("NVDA", repeg.hard_limit_price + 1)
        outcome = reconcile(repeg, *args, **kwargs)
        seen["repeg"] = repeg
        seen.setdefault("outcomes", []).append(outcome)
        return outcome

    def look(ctx: SimpleNamespace) -> None:
        guard, repeg = ctx.guards.get("NVDA"), seen["repeg"]
        assert "REPEGGED" in seen["outcomes"] and repeg.replacing == seen["old"]
        assert guard is not None and str(guard.parent.id) == seen["old"]
        seen["checked"] = True

    with mock.patch.object(ex, "reconcile_pending_entry_repeg", spy):
        tiers._run_p3_supervisor(
            root,
            sims,
            session="PRE_MARKET",
            ticks=7,
            script={
                2: lambda ctx: ctx.sip.deliver("NVDA", "100.02", datetime.now(UTC)),
                6: look,
            },
            cadence=3600.0,
            scan_doc=_priority_scan_doc("PRE_MARKET"),
            constants={"GUARD_REST_POLL_SECS": 3600.0, "_minute_of_day_et": lambda _now: 660},
        )
    assert seen["checked"]


def _assert_a_chain_nobody_can_follow_is_not_flat(
    root: Path, clock: _Clock, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A was replaced by B and B by C. B, or A and B, can't be read, and C works (P1-5)."""
    for hidden, hops, listed in ((1, 2, True), (2, 2, True), (1, 3, True), (1, 2, False)):
        where = root / f"{hidden} of {hops} {listed}"
        where.mkdir(parents=True)
        repeg, sim, step = _waiting(where, False, monkeypatch)
        chain = [repeg.broker_order_id]
        for _ in range(hops):
            chain.append(str(_replaced(sim, chain[-1]).id))
        silent = set(chain[1:2] if hidden == 1 else chain[:2])
        read, book = sim.get_order_by_id, sim.get_orders

        def quiet(order_id: Any, *args: Any, silent: Any = silent, read: Any = read) -> Any:
            if str(order_id) in silent:
                raise TimeoutError("no answer")
            return read(order_id, *args)

        clock.tick(sim, seconds=4)
        with (
            mock.patch.object(sim, "get_order_by_id", quiet),
            mock.patch.object(sim, "get_orders", book if listed else lambda *a, **k: []),
        ):
            for _ in range(5):
                assert step() in ("ORDER_UNCONFIRMED", "CANCEL_OUTCOME_UNKNOWN")
                clock.tick(sim, seconds=31)
        assert not repeg.completed
        assert [str(o.id) for o in sim.inspect_orders("open", "NVDA")] == chain[-1:]
        assert step() == "TTL_CANCELED_UNFILLED" and not sim.inspect_orders("open", "NVDA")


def _assert_a_settled_step_leaves_nothing_behind(
    root: Path, clock: _Clock, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The step at 2 s is lost, seen at 3 s and cancelled at 4 s. The old order may also end."""
    for became in ("replaced", "canceled"):
        (root / became).mkdir(parents=True)
        repeg, sim, step = _waiting(root / became, False, monkeypatch)
        old = repeg.broker_order_id
        clock.tick(sim, seconds=2)
        sim.fail_next("replace_order_by_id", "timeout", applied=became == "replaced")
        sim.fail_next("get_order_by_client_id", 503)
        assert step() == "ORDER_UNCONFIRMED" and list(repeg.lane.unsettled_orders) == [old]
        if became == "replaced":
            sim.complete_replace()
        else:
            sim.external_cancel(old)
        outcomes = []
        for seconds in (1, 1, 60):
            clock.tick(sim, seconds=seconds)
            outcomes.append(step())
            assert not repeg.lane.unsettled_orders
        done = ["REPEGGED"] if became == "replaced" else []
        assert outcomes == (done + ["TTL_CANCELED_UNFILLED", "COMPLETED", "COMPLETED"])[:3]
    # And when nothing became of the step, the cancel at the time limit settles it.
    (root / "nothing").mkdir()
    repeg, sim, step = _waiting(root / "nothing", False, monkeypatch)
    clock.tick(sim, seconds=2)
    sim.fail_next("replace_order_by_id", "timeout")
    assert step() == "ORDER_UNCONFIRMED" and repeg.lane.unsettled_orders
    clock.tick(sim, seconds=2)
    assert step() == "TTL_CANCELED_UNFILLED" and not repeg.lane.unsettled_orders
    # Nor when shares fill just ahead of that cancel, some of them or all (P2-1).
    for shares, outcome in ((10, "FILLED"), (4, "TTL_CANCELED_PARTIAL")):
        (root / outcome).mkdir()
        repeg, sim, step = _waiting(root / outcome, False, monkeypatch, qty=10)
        clock.tick(sim, seconds=2)
        sim.fail_next("replace_order_by_id", "timeout")
        assert step() == "ORDER_UNCONFIRMED"
        assert list(repeg.lane.unsettled_orders) == [repeg.broker_order_id]
        cancel = sim.cancel_order_by_id

        def overtaken(
            order_id: Any, sim: Sim = sim, shares: int = shares, cancel: Any = cancel
        ) -> Any:
            sim.fill_partial(order_id, shares)
            return cancel(order_id)

        clock.tick(sim, seconds=2)
        with mock.patch.object(sim, "cancel_order_by_id", overtaken):
            assert step() == outcome and repeg.completed
        assert repeg.filled_qty == shares and not repeg.lane.unsettled_orders
        clock.tick(sim, seconds=60)
        assert step() == "COMPLETED" and not sim.inspect_orders("open", "NVDA")


@pytest.mark.parametrize("steps", [0, 1, 2, 3])
def test_a_followed_entry_keeps_its_four_seconds(
    tmp_path: Path, clock: _Clock, monkeypatch: pytest.MonkeyPatch, steps: int
) -> None:
    """At its time limit the successor is cancelled in the same call, and three steps stay three."""
    repeg, sim, step = _waiting(tmp_path, False, monkeypatch)
    repeg.repeg_count = steps
    successor = _replaced(sim, repeg.broker_order_id)
    clock.tick(sim, seconds=4)
    assert step() == "TTL_CANCELED_UNFILLED" and repeg.completed
    assert repeg.repeg_count == min(steps + 1, 3)
    assert repeg.broker_order_id == str(successor.id)
    assert repeg.client_order_id == successor.client_order_id
    assert len(sim.calls("cancel_order_by_id")) == 1 and not _patches(sim)
    assert not sim.inspect_orders("open", "NVDA")


@pytest.mark.parametrize("hops", [1, 2])
def test_time_limit_runs_from_the_first_submit(
    tmp_path: Path, clock: _Clock, monkeypatch: pytest.MonkeyPatch, hops: int
) -> None:
    repeg, sim, step = _waiting(tmp_path, False, monkeypatch)
    for _ in range(hops):
        successor = _replaced(sim, sim.inspect_orders("open", "NVDA")[0].id)
    clock.tick(sim, seconds=3.5)
    assert step() == "REPEGGED" and repeg.repeg_count == hops
    assert repeg.broker_order_id == str(successor.id)
    assert repeg.current_limit_price == Decimal("99.3")
    assert not sim.mutating_call_count
    clock.tick(sim, seconds=0.5)
    assert step() == "TTL_CANCELED_UNFILLED" and not sim.inspect_orders("open", "NVDA")


@_PROGRAMS
@pytest.mark.parametrize(
    ("which", "change"),
    [
        ("old", {"id": uuid4()}),
        ("old", {"symbol": "ELSE"}),
        ("old", {"side": ex.OrderSide.SELL}),
        ("old", {"qty": None}),
        ("new", {"id": uuid4()}),
        ("new", {"symbol": "ELSE"}),
        ("new", {"side": ex.OrderSide.SELL}),
        ("new", {"qty": "20"}),
        ("new", {"replaces": uuid4()}),
    ],
    ids=lambda value: value if isinstance(value, str) else next(iter(value)),
)
@pytest.mark.parametrize("seconds", [2, 4])
def test_an_entry_is_not_followed_to_another_order(
    tmp_path: Path,
    clock: _Clock,
    monkeypatch: pytest.MonkeyPatch,
    live: bool,
    which: str,
    change: dict[str, Any],
    seconds: int,
) -> None:
    repeg, sim, step = _waiting(tmp_path, live, monkeypatch)
    repeg.repeg_count = 2
    old = repeg.broker_order_id
    _replaced(sim, old)
    read = sim.get_order_by_id

    def other(order_id: Any, *args: Any) -> Any:
        order = read(order_id, *args)
        return (
            order.model_copy(update=change) if (str(order_id) == old) == (which == "old") else order
        )

    clock.tick(sim, seconds=seconds)
    with mock.patch.object(sim, "get_order_by_id", other):
        assert step() == "ORDER_UNCONFIRMED"
    assert (repeg.broker_order_id, repeg.repeg_count, repeg.completed) == (old, 2, False)
    assert not sim.mutating_call_count
    if live:
        return
    # It is still there and it can still be cancelled, as soon as the reads agree.
    clock.tick(sim, seconds=4)
    assert step() == "TTL_CANCELED_UNFILLED" and not sim.inspect_orders("open", "NVDA")


@pytest.mark.parametrize("silent", ["the new one", "both", "the new one, and nobody sent it"])
@pytest.mark.parametrize("linked", [True, False])
def test_a_working_successor_is_never_taken_for_flat(
    tmp_path: Path, clock: _Clock, monkeypatch: pytest.MonkeyPatch, linked: bool, silent: str
) -> None:
    """Its read fails for a minute. The list of open orders has it, under an id of its own."""
    if linked and silent == "the new one":
        _assert_a_chain_nobody_can_follow_is_not_flat(tmp_path / "chain", clock, monkeypatch)
    repeg, sim, step = _waiting(tmp_path, False, monkeypatch)
    old = repeg.broker_order_id
    read, listed = sim.get_order_by_id, sim.get_orders

    def quiet(order_id: Any, *args: Any) -> Any:
        if silent == "both" or str(order_id) != old:
            raise TimeoutError("no answer")
        return read(order_id, *args)

    def rows(*args: Any, **kwargs: Any) -> list[Any]:
        found = listed(*args, **kwargs)
        return found if linked else [o.model_copy(update={"replaces": None}) for o in found]

    clock.tick(sim, seconds=2)
    sim.fail_next("replace_order_by_id", "timeout", applied=True)
    sim.fail_next("get_order_by_client_id", 503)
    assert step() == "ORDER_UNCONFIRMED"
    sim.complete_replace()
    if silent.endswith("sent it"):  # as after a restart: only the old order names it
        repeg.lane.unsettled_orders.clear()
    with (
        mock.patch.object(sim, "get_order_by_id", quiet),
        mock.patch.object(sim, "get_orders", rows),
    ):
        for _ in range(20):
            clock.tick(sim, seconds=3)
            assert step() in {"ORDER_UNCONFIRMED", "CANCEL_OUTCOME_UNKNOWN"}
            assert not repeg.completed and len(sim.inspect_orders("open", "NVDA")) == 1
    clock.tick(sim)
    assert step() == "TTL_CANCELED_UNFILLED" and not sim.inspect_orders("open", "NVDA")


@_PROGRAMS
@pytest.mark.parametrize("seconds", [2, 4])
def test_the_read_of_another_entry_moves_nothing(
    tmp_path: Path, clock: _Clock, monkeypatch: pytest.MonkeyPatch, live: bool, seconds: int
) -> None:
    """Another entry of the same name, replaced itself, comes back for this one."""
    repeg, sim, step = _waiting(tmp_path, live, monkeypatch)
    repeg.repeg_count = 3
    old = repeg.broker_order_id
    other = sim.submit_order(
        ex.LimitOrderRequest(
            symbol="NVDA",
            qty=1,
            side=ex.OrderSide.BUY,
            limit_price=98,
            time_in_force=ex.TimeInForce.DAY,
        )
    )
    _replaced(sim, other.id)
    read = sim.get_order_by_id
    clock.tick(sim, seconds=seconds)
    with mock.patch.object(
        sim, "get_order_by_id", lambda i, *a: read(other.id if str(i) == old else i, *a)
    ):
        assert step() == "ORDER_UNCONFIRMED"
    assert (repeg.broker_order_id, repeg.repeg_count, repeg.completed) == (old, 3, False)
    assert not sim.mutating_call_count and len(sim.inspect_orders("open", "NVDA")) == 2


@_PROGRAMS
def test_two_orders_that_name_each_other_are_followed_once(
    tmp_path: Path, clock: _Clock, monkeypatch: pytest.MonkeyPatch, live: bool
) -> None:
    repeg, sim, step = _waiting(tmp_path, live, monkeypatch)
    old = repeg.broker_order_id
    new = _replaced(sim, old)
    read = sim.get_order_by_id
    reads = []

    def circle(order_id: Any, *args: Any) -> Any:
        reads.append(str(order_id))
        assert len(reads) < 9
        other = new.id if str(order_id) == old else old
        change = {"status": OrderStatus.REPLACED, "replaced_by": other, "replaces": other}
        return read(order_id, *args).model_copy(update=change)

    with mock.patch.object(sim, "get_order_by_id", circle):
        step()
    assert reads[:3] == [old, str(new.id), old] and not repeg.completed


def test_a_followed_entry_keeps_the_shares_it_bought(
    tmp_path: Path, clock: _Clock, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Three of ten filled before the step. A successor that shows none of them proves nothing."""
    repeg, sim, step = _waiting(tmp_path, False, monkeypatch, qty=10)
    sim.fill_partial(repeg.broker_order_id, 3)
    successor = _replaced(sim, repeg.broker_order_id)
    read = sim.get_order_by_id

    def rest(order_id: Any, *args: Any) -> Any:
        order = read(order_id, *args)
        if str(order_id) != str(successor.id):
            return order
        return order.model_copy(update={"qty": "7", "filled_qty": "0"})

    clock.tick(sim, seconds=4)
    with mock.patch.object(sim, "get_order_by_id", rest):
        assert step() == "CANCEL_OUTCOME_UNKNOWN"
    assert repeg.filled_qty == 3 and not repeg.completed
    assert len(sim.calls("cancel_order_by_id")) == 1
    assert tiers._position_qty(sim, "NVDA") == 3


def test_a_refused_step_of_a_replaced_entry_keeps_its_time_limit(
    tmp_path: Path, clock: _Clock, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The step is refused because the order was replaced a moment before. Its successor waits."""
    _assert_a_settled_step_leaves_nothing_behind(tmp_path / "left", clock, monkeypatch)
    _assert_a_refused_step_does_not_hold_the_name_for_good(tmp_path / "held", clock, monkeypatch)
    repeg, sim, step = _waiting(tmp_path, False, monkeypatch)
    replace_order = sim.replace_order_by_id

    def overtaken(order_id: Any, request: Any) -> Any:
        replace_order(order_id, ex.ReplaceOrderRequest(limit_price=99.1))
        sim.complete_replace()
        return replace_order(order_id, request)

    clock.tick(sim, seconds=2)
    with mock.patch.object(sim, "replace_order_by_id", overtaken):
        assert step() == "REPLACE_RACE"
    assert not repeg.completed
    clock.tick(sim, seconds=2)
    assert step() == "TTL_CANCELED_UNFILLED" and not sim.inspect_orders("open", "NVDA")


class _Venue(ThreadingHTTPServer):
    """A server on 127.0.0.1 that takes every order and never says so."""

    def __init__(self) -> None:
        super().__init__(("127.0.0.1", 0), _VenueHandler)
        self.orders: list[tuple[Any, dict[str, Any]]] = []
        self.speaks = threading.Event()  # until then a request is taken and left without a word
        self.speaks.set()


class _VenueHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def do_POST(self) -> None:
        body = self.rfile.read(int(self.headers["Content-Length"]))
        assert isinstance(self.server, _Venue)
        self.server.orders.append((self.client_address, json.loads(body)))
        self.server.speaks.wait(30)
        self.close_connection = True

    def do_GET(self) -> None:
        body = json.dumps({"client": self.client_address[1]}).encode()
        self.send_response(404 if "by_client_order_id" in self.path else 200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format: str, *args: Any) -> None:
        pass


@pytest.mark.parametrize("case", ["new", "reused", "refused"])
def test_only_a_failed_connect_is_a_clear_not_sent(tmp_path: Path, case: str) -> None:
    """Over real sockets: nothing below the lane sends an order twice either."""
    venue = _Venue()
    base = f"http://127.0.0.1:{venue.server_address[1]}"
    client = pf.at.TradingClient("made-up", "made-up", paper=True, url_override=base)
    client._retry = 0
    assert {vars(a)["max_retries"].total for a in client._session.adapters.values()} == {0}
    lane = tiers._paper_lane(tmp_path)
    lane.trading_client = client
    stop = ex.StopOrderRequest(
        symbol="NVDA",
        qty=1,
        side=ex.OrderSide.SELL,
        stop_price=90,
        time_in_force=ex.TimeInForce.GTC,
    )
    if case == "refused":
        venue.server_close()
        with pytest.raises(pf.OrderUnconfirmed):
            lane.broker_submit(stop, intent="PROTECTIVE")
        assert not lane.unsettled_orders
        return
    server = threading.Thread(target=venue.serve_forever, kwargs={"poll_interval": 0.01})
    server.start()
    try:
        clock: Any = client.get("/clock") if case == "reused" else {}
        port = clock.get("client")
        for sent in (1, 2):
            again = stop.model_copy(update={"client_order_id": f"stop-{sent}"})
            with pytest.raises(pf.OrderUnconfirmed):
                lane.broker_submit(again, intent="PROTECTIVE")
            assert len(venue.orders) == sent and len(lane.unsettled_orders) == 1
        if case == "new":
            # A venue that keeps the line open and says nothing: the sale is of unknown outcome.
            venue.speaks.clear()
            with mock.patch.object(pf, "BROKER_TIMEOUT_SECS", (0.5, 0.5)):
                quiet = pf.at.TradingClient("made-up", "made-up", paper=True, url_override=base)
                lane.trading_client = quiet
                began = ex.time.monotonic()
                with pytest.raises(pf.OrderUnconfirmed):
                    lane.broker_submit(_sale("exit-quiet"), intent="PROTECTIVE")
            assert ex.time.monotonic() - began < 10
            slot = ("NVDA", ex.OrderSide.SELL, False)
            assert lane.unsettled_orders[slot].cid == "exit-quiet"
            assert venue.orders.pop()[1]["client_order_id"] == "exit-quiet"
            quiet._session.close()
    finally:
        venue.speaks.set()
        venue.shutdown()
        server.join()
        venue.server_close()
        client._session.close()
    assert case == "new" or venue.orders[0][0][1] == port
    assert [order["client_order_id"] for _, order in venue.orders] == ["stop-1"] * 2


def _trace(sim: Sim) -> list[str]:
    """What went over the wire, one word per request. Ids are left out where they are random."""
    out = []
    for call in sim.call_log:
        words = [call.name.removesuffix("_by_id").removesuffix("_by_client_id")]
        if call.kind == "mutating" and isinstance(call.payload, dict):
            names = ("side", "type", "qty", "stop_price", "limit_price")
            words += [str(call.payload[n]) for n in names if call.payload.get(n) is not None]
        out.append(" ".join(words))
    return out


def _table(root: Path, clock: _Clock, live: bool, case: str) -> Sim:
    """One case of the table below, every answer in time."""
    if case == "entry":
        args, sim = _one_entry(root, live)
        assert _dispatch(args)[0]
        tiers._cover(args["farm"], args["guards"], "RTH")
        return sim
    if case.startswith("end of day"):
        farm, sim, guard = trim._position(root, "LONG", funded=live)
        if case == "end of day, a part":
            sim.set_account(equity="400", last_equity="400", multiplier="1")
            trim.runner.refresh_accounts(farm, sim.now, "RTH", publish=False)
        sim.reset_call_log()
        _trim_pass(farm, sim, {trim._SYM: guard})
        return sim
    session = "AFTER_HOURS" if case == "exit after hours" else "RTH"
    farm, sim, guards = _holding(root, live, session=session)
    guard = guards["NVDA"]
    if case == "first stop":
        return sim
    sim.reset_call_log()
    if case == "raised stop":
        sim.set_price("NVDA", "110.00")
        guard.last_stop_replace_mono = 0.0
        ex.drive_guard_price(guard, Decimal("110.00"), "RTH", trade_ts=sim.now, now_utc=sim.now)
        tiers._cover(farm, guards, "RTH")
        return sim
    guard._set_triggered()
    with mock.patch.object(sim, "auto_fill", False):
        for price in ("90.00", "88.00"):
            clock.tick(sim, seconds=20)
            tiers._tick(guard, price, session)
    return sim


# What goes out when every answer comes in time, written down before W-1650: paper, live.
_IN_TIME: dict[str, tuple[str, str]] = {
    "first stop": (
        "get_all_positions, get_asset, get_orders, submit_order sell stop 10.0 98.5",
        "get_all_positions, get_asset, get_orders, submit_order sell stop 10.0 98.5",
    ),
    "raised stop": (
        "get_order, replace_order 109.59, get_all_positions, get_orders",
        "replace_order 109.59, get_all_positions, get_orders",
    ),
    "exit": (
        (
            "get_open_position, get_order, cancel_order, get_open_position, get_order, "
            "get_orders, get_order, get_open_position, submit_order sell market 10.0"
        ),
        (
            "get_open_position, get_order, cancel_order, get_open_position, get_order, "
            "get_orders, get_order, get_open_position, submit_order sell market 10.0"
        ),
    ),
    "exit after hours": (
        (
            "get_open_position, get_order, get_open_position, submit_order sell limit "
            "10.0 89.68, get_open_position, get_order"
        ),
        (
            "get_open_position, get_order, get_open_position, submit_order sell limit "
            "10.0 89.68, get_open_position, get_order"
        ),
    ),
    "end of day, all": (
        "get_all_positions, get_orders, get_asset, submit_order sell market 3.0",
        "get_all_positions, get_orders, get_asset, submit_order sell market 3.0",
    ),
    "end of day, a part": (
        (
            "get_all_positions, get_orders, get_asset, submit_order sell stop 2.0 "
            "170.7, submit_order sell market 1.0"
        ),
        (
            "get_all_positions, get_orders, get_asset, submit_order sell stop 2.0 "
            "170.7, submit_order sell market 1.0"
        ),
    ),
    "entry": (
        (
            "get_account, get_all_positions, get_orders, get_clock, get_asset, "
            "get_asset, submit_order sell limit 452.0 99.95, get_order, get_order, "
            "get_all_positions, get_orders"
        ),
        (
            "get_account, get_all_positions, get_orders, get_clock, get_asset, "
            "get_asset, submit_order sell limit 200.0 99.95, get_order, get_order, "
            "get_all_positions, get_orders"
        ),
    ),
}


@_PROGRAMS
@pytest.mark.parametrize("case", _IN_TIME)
def test_answers_in_time_change_nothing(
    tmp_path: Path, clock: _Clock, live: bool, case: str
) -> None:
    # In the first minute after a close an exit asks the broker's clock too. Not here, at any hour.
    with mock.patch.object(ex, "SESSION_END_DOUBT_SECS", 0.0):
        sim = _table(tmp_path, clock, live, case)
    assert ", ".join(_trace(sim)) == _IN_TIME[case][live]
    sent = sim.calls("submit_order") + sim.calls("replace_order_by_id")
    assert sent and all(call.payload["client_order_id"] for call in sent)
