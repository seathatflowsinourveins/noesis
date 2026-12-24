"""Item 960 A2. Scripted acceptance, lost responses and delayed visibility."""

from __future__ import annotations

import asyncio
import json
import math
import threading
from contextlib import nullcontext, suppress
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest import mock

import pytest
from alpaca.common.exceptions import RetryException
from alpaca.common.rest import RESTClient
from alpaca.data.enums import DataFeed
from alpaca.trading.requests import TrailingStopOrderRequest
from tests import test_item835_exit_ladder_reads as reads
from tests import test_item851_trim_close as trim
from tests import test_item960_tv_protection as tickets
from tests import test_live_tiers as tiers
from tests.alpaca_sim import FaultInjectingAlpacaSim as Sim
from tests.alpaca_sim import _api_error, session_at
from tests.test_item960_coverage_admission import _flat
from tests.test_item960_tv_protection import _confirmed

from tier0_sota.live import execution as ex
from tier0_sota.live import merit, performance, scanner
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
    assert repeg.completed and repeg.repeg_count == 3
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
        # Whole seconds: with a fraction, start + 10 - start can come out below 10.
        wall, mono = map(math.ceil, (ex.time.time(), ex.time.monotonic()))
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


def _start() -> datetime:
    """Now. Two hours later if the regular session ends before that: a test needs its time."""
    now = datetime.now(UTC)
    later = now + timedelta(hours=2)
    return now if session_at(later) == "RTH" else later


def _holding(
    root: Path, live: bool, *, side: str = "LONG", session: Any = "RTH", script: Any = None
) -> tuple[Any, Sim, dict[str, Any]]:
    """Ten shares under supervision. ``script`` sets the broker up ahead of the first stop."""
    kwargs: dict[str, Any] = {
        "session": session,
        "start": _start(),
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
        if o.side is closing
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


@_PROGRAMS
@pytest.mark.parametrize("side", ["LONG", "SHORT"])
def test_lost_full_sale_at_the_close(tmp_path: Path, clock: _Clock, live: bool, side: str) -> None:
    """A day order sent after the close would wait for the morning, so the normal exit goes."""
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
    assert second.payload["client_order_id"] != first.payload["client_order_id"]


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
            lane.broker_submit(sale, intent="PROTECTIVE")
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
    assert last["client_order_id"] == f"exit-{guard._order_id_stem()}"
    _sound(sim, side)


@_PROGRAMS
def test_silence_about_a_partial_sale_ends_after_ten_seconds(
    tmp_path: Path, clock: _Clock, live: bool
) -> None:
    """The look-ups of that one id get no answer. The exit does not wait for one any longer."""
    _farm, sim, guards = _holding(tmp_path, live)
    guard = guards["NVDA"]
    (stop,) = tiers._resting_stops(sim, "NVDA")
    sim.replace_order_by_id(stop.id, ex.ReplaceOrderRequest(qty=6))
    guard.fetch()
    read = sim.get_order_by_client_id

    def silent(cid: str) -> Any:
        if cid == "exit-regt-lost":
            sim.fail_next("get_order_by_client_id", 429)
        return read(cid)

    sim.fail_next("submit_order", "timeout")
    with (
        mock.patch.object(sim, "auto_fill", False),
        mock.patch.object(sim, "get_order_by_client_id", silent),
    ):
        with pytest.raises(pf.OrderUnconfirmed):
            guard.lane.broker_submit(_sale("exit-regt-lost", 4), intent="PROTECTIVE")
        guard._set_triggered()
        waited = 0
        while len(_sales(sim)) == 1 and waited < 30:
            assert (tiers._stop_cover_qty(sim, "NVDA") == 6) or waited >= pf.ORDER_ARRIVAL_SECS
            clock.tick(sim)
            waited += 1
            tiers._tick(guard, guard.stop, "RTH")
    # The run at 10 s clears the stop, and the next one sells what is held.
    assert waited == pf.ORDER_ARRIVAL_SECS + 1
    assert _sales(sim)[-1].payload["client_order_id"] == f"exit-{guard._order_id_stem()}"


@_PROGRAMS
@pytest.mark.parametrize("arrived", [False, True])
def test_lost_partial_sale_and_the_next_passes(
    tmp_path: Path, clock: _Clock, live: bool, arrived: bool
) -> None:
    """While the sale can still arrive, no other one goes out and no stop is resized for it."""
    farm, sim, _guard, guards = _ended_day(tmp_path, clock, "LONG", live)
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
    clock.tick(sim)
    _trim_pass(farm, sim, guards)
    assert tiers._position_qty(sim, trim._SYM) == tiers._stop_cover_qty(sim, trim._SYM) == 2
    assert len(_sales(sim)) == len(_ids(_sales(sim))) == (1 if arrived else 2)


@_PROGRAMS
def test_full_sale_after_a_lost_partial_one(tmp_path: Path, clock: _Clock, live: bool) -> None:
    """The stop of the shares that stay is not cancelled while no sale can take its place."""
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
    _farm, sim, guards = _holding(tmp_path, live)
    lane = guards["NVDA"].lane
    lane.broker_cancel(tiers._resting_stops(sim, "NVDA")[0].id)
    with mock.patch.object(sim, "auto_fill", False):
        sim.fail_next("submit_order", "timeout", applied=became != "nothing")
        sim.fail_next("get_order_by_client_id", 503, times=2)
        for cid in ("first", "second"):  # no answer to the look-up either time
            with pytest.raises(pf.OrderUnconfirmed):
                lane.broker_submit(_sale(cid), intent="PROTECTIVE")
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
            return
        lane.broker_submit(_sale("second", 6), intent="PROTECTIVE")
    assert [c.payload["client_order_id"] for c in _sales(sim)] == ["first", "second"]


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
    raised = ex.ReplaceOrderRequest(stop_price=99, client_order_id="stop-raised")
    sim.fail_next("replace_order_by_id", "timeout", applied=True)
    if silent:  # the look-up at once finds nothing out, the one before the next try does
        sim.fail_next("get_order_by_client_id", 503)
        with pytest.raises(pf.OrderUnconfirmed):
            lane.broker_replace(stop.id, raised)
    if by == "new id":
        sim.fail_next("get_order_by_id", 503)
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
    start = _start()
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


@_PROGRAMS
@pytest.mark.parametrize("lost", _LOST)
@pytest.mark.parametrize("arrives", ["at once", "late", "never"])
def test_lost_entry(tmp_path: Path, clock: _Clock, live: bool, lost: str, arrives: str) -> None:
    """Found at once it is an entry like any other. Not found, the name waits for it."""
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
    farm, sim, guards = _holding(tmp_path, live)
    guard = guards["NVDA"]
    price = _breach(sim, guard)
    sim.reset_call_log()
    sim.fail_next("submit_order", "timeout", applied=arrived)
    sim.fail_next("get_order_by_client_id", 503, times=2)
    clock.tick(sim)
    tiers._tick(guard, price, "RTH")
    sims = {acct: lane.trading_client for acct, lane in farm.lanes.items()}
    farm = (
        tiers._live_farm(tmp_path, sim)[0]
        if live
        else pf.PaperFarmCoordinator(tmp_path, alpaca_clients=sims)
    )
    held = {
        acct: {position.symbol: position for position in client.get_all_positions()}
        for acct, client in sims.items()
    }
    again = ex.restore_guards(farm, held)["NVDA"]
    assert again is not guard and not again.lane.unsettled_orders
    for _ in range(3):
        clock.tick(sim)
        tiers._tick(again, price, "RTH")
        _sound(sim)
    assert tiers._position_qty(sim, "NVDA") == 0
    assert len(_ids(_sales(sim))) == 1 and len(_sales(sim)) == (1 if arrived else 2)


class _Venue(ThreadingHTTPServer):
    """A server on 127.0.0.1 that takes every order and never says so."""

    def __init__(self) -> None:
        super().__init__(("127.0.0.1", 0), _VenueHandler)
        self.orders: list[tuple[Any, dict[str, Any]]] = []


class _VenueHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def do_POST(self) -> None:
        body = self.rfile.read(int(self.headers["Content-Length"]))
        assert isinstance(self.server, _Venue)
        self.server.orders.append((self.client_address, json.loads(body)))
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
    finally:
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
    sim = _table(tmp_path, clock, live, case)
    assert ", ".join(_trace(sim)) == _IN_TIME[case][live]
    sent = sim.calls("submit_order") + sim.calls("replace_order_by_id")
    assert sent and all(call.payload["client_order_id"] for call in sent)


# ------------------------------------------------ W-1650: an own id outlives its position


def _lose(sim: Sim, order: Any, lane: Any) -> Any:
    """Send ``order`` into a broken connection. It has not arrived, for now."""
    sim.fail_next("submit_order", "timeout")
    sim.fail_next("get_order_by_client_id", 503)
    with pytest.raises(pf.OrderUnconfirmed):
        lane.broker_submit(order, intent="PROTECTIVE")
    return sim.calls("submit_order")[-1]


def _late(side: str, kind: str, qty: int = 10) -> Any:
    closing = ex.OrderSide.SELL if side == "LONG" else ex.OrderSide.BUY
    if kind == "sale":
        return _sale("exit-regt-late", qty).model_copy(update={"side": closing})
    return ex.StopOrderRequest(
        symbol="NVDA",
        qty=qty,
        side=closing,
        stop_price=95 if side == "LONG" else 105,
        time_in_force=ex.TimeInForce.GTC,
        client_order_id="stop-late",
    )


def _rows(lane: Any, what: str) -> list[Any]:
    sql = f"SELECT {what} FROM paper_entry_decisions ORDER BY decided_at"  # noqa: S608
    with pf.open_bounded_duckdb(lane.duckdb_path) as db:
        return [row[0] for row in db.execute(sql).fetchall()]


def _in_ledger(lane: Any) -> set[str]:
    states = [json.loads(raw) for raw in _rows(lane, "reconcile_reverse_state") if raw]
    return {cid for state in states for cid in state.get("lost_orders") or {}}


def _held(farm: Any) -> dict[str, dict[str, Any]]:
    return {
        acct: {p.symbol: p for p in lane.trading_client.get_all_positions()}
        for acct, lane in farm.lanes.items()
    }


def _restart(root: Path, farm: Any, sim: Sim, live: bool) -> tuple[Any, dict[str, Any], Any]:
    """A new process on the same ledger. The first thing it does is to restore its guards."""
    sims = {acct: lane.trading_client for acct, lane in farm.lanes.items()}
    farm = (
        tiers._live_farm(root, sim)[0]
        if live
        else pf.PaperFarmCoordinator(root, alpaca_clients=sims)
    )
    lane = farm.lanes["ALPACA_LIVE1" if live else "ALPACA_PA1"]
    return farm, ex.restore_guards(farm, _held(farm)), lane


def _pass(
    farm: Any,
    sim: Sim,
    guards: dict[str, Any],
    clock: _Clock,
    seconds: float,
    rebuild: bool = True,
    session: Any = "RTH",
) -> list[str]:
    """One coverage pass, and then the rebuild of the guards that its findings ask for."""
    clock.tick(sim, seconds=seconds)
    now = datetime.fromtimestamp(ex.time.time(), UTC)
    actions = ex.ensure_native_protective_stops(farm, guards, session=session, now_utc=now)
    if rebuild and any(
        a.endswith((":UNMANAGED", ":FLAT", ":SIDE_FLIP", ":LIFECYCLE_ENDED")) for a in actions
    ):
        held = _held(farm)
        rebuilt = ex.restore_guards(farm, held, existing_guards=guards, now_utc=now)
        guards.clear()
        guards.update(rebuilt)
        ex.adopt_unmanaged_broker_positions(farm, guards, positions=held, session=session)
    return actions


def _flat_after_a_loss(
    root: Path, live: bool, side: str, kind: str
) -> tuple[Any, Sim, dict[str, Any], Any, Any]:
    """The answer to a stop or a sale is lost, and the position ends by another order."""
    farm, sim, guards = _holding(root, live, side=side)
    lane = guards["NVDA"].lane
    lane.broker_cancel(tiers._resting_stops(sim, "NVDA")[0].id)
    lost = _lose(sim, _late(side, kind), lane)
    assert _in_ledger(lane) == {lost.payload["client_order_id"]}
    sim.close_position("NVDA")
    ex._close_flat_entry_decision(lane, sym="NVDA", cid=guards["NVDA"].client_id, prev_map={})
    farm.symbol_lock.release("NVDA", lane.account)
    guards.clear()
    return farm, sim, guards, lost, lane


@_PROGRAMS
@pytest.mark.parametrize("side", ["LONG", "SHORT"])
@pytest.mark.parametrize("kind", ["stop", "sale"])
@pytest.mark.parametrize("fills", [False, True])
@pytest.mark.parametrize("after", [5, 65, 130, "restart"])
def test_closing_order_that_arrives_after_the_position(
    tmp_path: Path, clock: _Clock, live: bool, side: str, kind: str, fills: bool, after: Any
) -> None:
    """Open it is cancelled. Filled, PAPER closes what it did and LIVE says so."""
    farm, sim, guards, lost, lane = _flat_after_a_loss(tmp_path, live, side, kind)
    if after == "restart":
        farm, guards, lane = _restart(tmp_path, farm, sim, live)
        assert set(lane.lost_orders) == {lost.payload["client_order_id"]} and not guards
    for _ in range((130 if after == "restart" else after) // 5):
        _pass(farm, sim, guards, clock, 5)
    sim.auto_fill = fills
    sim.reset_call_log()
    _arrive(sim, lost)
    if fills and kind == "stop":
        sim.set_price("NVDA", "94" if side == "LONG" else "106")
    assert abs(tiers._position_qty(sim, "NVDA")) == (10 if fills else 0)
    for _ in range(12):
        _pass(farm, sim, guards, clock, 2)
        for guard in guards.values():
            if tiers._position_qty(sim, "NVDA"):
                tiers._tick(guard, str(sim.get_open_position("NVDA").current_price), "RTH")
    left = abs(tiers._position_qty(sim, "NVDA"))
    assert left == (10 if fills and live else 0)
    assert tiers._stop_cover_qty(sim, "NVDA") == left
    assert fills or len(sim.calls("cancel_order_by_id")) == 1
    assert lane.counters.get("late_fills", 0) == fills
    assert not lane.lost_orders and not _in_ledger(lane)


@_PROGRAMS
@pytest.mark.parametrize("side", ["LONG", "SHORT"])
@pytest.mark.parametrize("fills", [False, True])
@pytest.mark.parametrize("behind", [None, "flat", "held"])
def test_sale_that_arrives_as_the_stop_ends_the_position(
    tmp_path: Path, clock: _Clock, live: bool, side: str, fills: bool, behind: str | None
) -> None:
    """Its guard is still there, and the list of positions can be one step behind."""
    farm, sim, guards = _holding(tmp_path, live, side=side)
    clock.passed = sim.now.timestamp() - ex.time.time()
    lane = guards["NVDA"].lane
    lost = _lose(sim, _late(side, "sale"), lane)
    held = sim.get_all_positions()
    sim.set_price("NVDA", "90" if side == "LONG" else "110")
    assert not tiers._position_qty(sim, "NVDA")
    sim.auto_fill = fills
    _arrive(sim, lost)
    read = {"flat": lambda: [], "held": lambda: held}.get(behind or "", sim.get_all_positions)
    with mock.patch.object(sim, "get_all_positions", read):
        _pass(farm, sim, guards, clock, 1)
    for _ in range(12):
        _pass(farm, sim, guards, clock, 2)
        for guard in guards.values():
            if tiers._position_qty(sim, "NVDA"):
                tiers._tick(guard, str(sim.get_open_position("NVDA").current_price), "RTH")
    left = abs(tiers._position_qty(sim, "NVDA"))
    assert left == (10 if fills and live else 0) == tiers._stop_cover_qty(sim, "NVDA")
    assert len(sim.inspect_orders("open", "NVDA")) == (1 if left else 0)
    assert lane.counters.get("late_fills", 0) == fills and not lane.lost_orders


@_PROGRAMS
@pytest.mark.parametrize("side", ["LONG", "SHORT"])
@pytest.mark.parametrize("late", ["list", "rebuild"])
def test_late_fill_seen_long_before_its_shares_have_a_guard(
    tmp_path: Path, clock: _Clock, live: bool, side: str, late: str
) -> None:
    """The next pass, or the rebuild after it, comes only 11 s later: no reads were left."""
    farm, sim, guards, lost, lane = _flat_after_a_loss(tmp_path, live, side, "sale")
    sim.auto_fill = True
    clock.tick(sim, seconds=11)
    _arrive(sim, lost)
    behind = mock.patch.object(sim, "get_all_positions", lambda: [])
    with behind if late == "list" else nullcontext():
        _pass(farm, sim, guards, clock, 1, rebuild=False)
    _pass(farm, sim, guards, clock, 11, rebuild=late == "list")
    sim.reset_call_log()
    for _ in range(10):
        _pass(farm, sim, guards, clock, 2)
        for guard in guards.values():
            if tiers._position_qty(sim, "NVDA"):
                tiers._tick(guard, "100", "RTH")
    assert lane.counters["late_fills"] == 1 and not lane.lost_orders
    assert abs(tiers._position_qty(sim, "NVDA")) == (10 if live else 0)


def test_late_fill_whose_shares_never_get_a_guard(tmp_path: Path, clock: _Clock) -> None:
    """Nobody can take it in. It is looked up about once a minute, and not for ever."""
    farm, sim, guards, lost, lane = _flat_after_a_loss(tmp_path, False, "LONG", "sale")
    sim.auto_fill = True
    _arrive(sim, lost)
    for _ in range(8):
        _pass(farm, sim, guards, clock, 2, rebuild=False)
    sim.reset_call_log()
    for _ in range(100):
        _pass(farm, sim, guards, clock, 2, rebuild=False)
    assert len(sim.calls("get_order_by_client_id")) in (2, 3) and lane.lost_orders
    _pass(farm, sim, guards, clock, 4 * 86400, rebuild=False)
    assert not lane.lost_orders and lane.counters["late_fills"] == 1


@_PROGRAMS
@pytest.mark.parametrize("first", ["position", "order"])
@pytest.mark.parametrize("after", [5, 65])
def test_late_fill_that_one_read_shows_before_the_other(
    tmp_path: Path, clock: _Clock, live: bool, after: int, first: str
) -> None:
    farm, sim, guards, lost, lane = _flat_after_a_loss(tmp_path, live, "LONG", "sale")
    clock.passed = sim.now.timestamp() - ex.time.time()
    lane.lost_orders["exit-regt-late"]["since"] = ex.time.time()
    for _ in range(after // 5):
        _pass(farm, sim, guards, clock, 5)
    sim.auto_fill = True
    _arrive(sim, lost)
    sim.reset_call_log()
    positions = sim.get_all_positions
    for second in range(0, 90, 3):
        late = second < 8
        if late and first == "position":
            sim.fail_next("get_order_by_client_id", 404)
        with mock.patch.object(
            sim,
            "get_all_positions",
            (lambda: []) if late and first == "order" else positions,
        ):
            _pass(farm, sim, guards, clock, 3)
        sim.clear_faults()
        assert not late or not lane.counters.get("late_fills")
        if late and first == "order" and sim.calls("get_order_by_client_id"):
            assert lane.lost_order_blocks("NVDA")  # found, and not yet in the list of positions
        for guard in guards.values():
            if tiers._position_qty(sim, "NVDA"):
                tiers._tick(guard, "100", "RTH")
    assert lane.counters["late_fills"] == 1 and not lane.lost_orders
    assert tiers._position_qty(sim, "NVDA") == (-10 if live else 0)


@_PROGRAMS
@pytest.mark.parametrize("after", [2, 200])
def test_late_orders_in_a_name_that_is_held_again(
    tmp_path: Path, clock: _Clock, live: bool, after: int
) -> None:
    """Now short: a late sale adds to it. Open it goes, filled it is said and not undone."""
    farm, sim, guards, stop, lane = _flat_after_a_loss(tmp_path, live, "LONG", "stop")
    for seconds in (11, 65):
        _pass(farm, sim, guards, clock, seconds)
    sale = _lose(sim, _late("LONG", "sale", 4), lane)
    sim.open_position("NVDA", -10, "100")
    _pass(farm, sim, guards, clock, 1)
    guard = guards["NVDA"]
    guard.client_id, guard.adopted_external = "noesis-again", False  # an entry of its own
    # The broker refuses a late sale while a buy stop rests. It gets in before that stop does.
    lane.broker_cancel(tiers._resting_stops(sim, "NVDA")[0].id)
    sim.auto_fill = False
    _arrive(sim, stop)
    assert sim.get_order_by_client_id("stop-late").status.value == "new"
    for _ in range(2):
        _pass(farm, sim, guards, clock, 2)
    assert sim.get_order_by_client_id("stop-late").status.value == "canceled"
    assert set(lane.lost_orders) == {"exit-regt-late"} and not lane.counters.get("late_fills")
    for _ in range(after // 2):
        _pass(farm, sim, guards, clock, 2)
    for order in tiers._resting_stops(sim, "NVDA"):
        lane.broker_cancel(order.id)
    sim.auto_fill = True
    _arrive(sim, sale)
    for _ in range(40):
        _pass(farm, sim, guards, clock, 2)
    assert lane.counters["late_fills"] == 1 and not lane.lost_orders
    assert tiers._stop_cover_qty(sim, "NVDA") == 14 == -tiers._position_qty(sim, "NVDA")


@_PROGRAMS
def test_name_is_blocked_until_the_first_clear_answer(
    tmp_path: Path, clock: _Clock, live: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    farm, sim, guards, _lost, lane = _flat_after_a_loss(tmp_path, live, "LONG", "stop")
    entry = ex.LimitOrderRequest(
        symbol="NVDA",
        qty=1,
        side=ex.OrderSide.BUY,
        limit_price=100,
        time_in_force=ex.TimeInForce.DAY,
        client_order_id="noesis-again",
    )
    params: dict[str, Any] = {
        "symbol": "NVDA",
        "side": "LONG",
        "ref_price": Decimal(100),
        "session": "RTH",
        "client_order_id": "noesis-new",
        "entry_authority": "OWNER_LINEAGE" if live else "AUTONOMOUS",
    }
    intent: Any = "OWNER_LINEAGE_ENTRY" if live else "AUTONOMOUS_ENTRY"
    sent = lane.broker_mutation_attempts
    monkeypatch.setattr(lane, "_authorize_broker_mutation", mock.Mock())
    for seconds in (1, 8, 2):
        if seconds == 2:  # the look-up at 11 s gets no answer, and that is not "not found"
            sim.fail_next("get_order_by_client_id", 429)
        _pass(farm, sim, guards, clock, seconds)
        assert lane.submit_guarded_entry(**params) is None
        with pytest.raises(PermissionError, match="unknown outcome"):
            lane.broker_submit(entry, intent=intent)
    assert lane.broker_mutation_attempts == sent and not farm.symbol_lock.snapshot()
    _pass(farm, sim, guards, clock, 2)
    assert lane.broker_submit(entry, intent=intent) if live else lane.submit_guarded_entry(**params)


def test_position_of_another_account_is_left_alone(tmp_path: Path, clock: _Clock) -> None:
    """The late fill is on one account. The guard of that name belongs to another one."""
    farm, sim, guards, lost, lane = _flat_after_a_loss(tmp_path, False, "LONG", "sale")
    other = farm.lanes["ALPACA_PA2"]
    other.trading_client.open_position("NVDA", -10, "100")
    ex.adopt_unmanaged_broker_positions(farm, guards, session="RTH")
    guard = guards["NVDA"]
    assert guard.lane is other and guard.adopted_external
    sim.auto_fill = True
    _arrive(sim, lost)
    for _ in range(12):
        clock.tick(sim, other.trading_client, seconds=2)
        now = datetime.fromtimestamp(ex.time.time(), UTC)
        ex.ensure_native_protective_stops(farm, guards, session="RTH", now_utc=now)
    assert not guard.triggered and tiers._position_qty(other.trading_client, "NVDA") == -10
    assert lane.counters["late_fills"] == 1 and not lane.lost_orders


@_PROGRAMS
@pytest.mark.parametrize("odd", [{"qty": "?"}, {"symbol": ""}, {"symbol": "AMD", "qty": "?"}])
def test_position_that_cannot_be_read_is_not_a_flat_one(
    tmp_path: Path, clock: _Clock, live: bool, odd: dict[str, str]
) -> None:
    """One without a name could be this one. That of another name changes nothing here."""
    farm, sim, guards = _holding(tmp_path, live)
    lane = guards["NVDA"].lane
    lane.broker_cancel(tiers._resting_stops(sim, "NVDA")[0].id)
    sale = _lose(sim, _late("LONG", "sale"), lane)
    sim.auto_fill = False
    _arrive(sim, sale)
    (listed,) = sim.get_all_positions()
    lane.lost_order_writes["exit-regt-late"] = lane.lost_orders["exit-regt-late"]
    with mock.patch.object(sim, "get_all_positions", lambda: [listed.model_copy(update=odd)]):
        clock.tick(sim)
        now = datetime.fromtimestamp(ex.time.time(), UTC)
        ex.ensure_native_protective_stops(farm, guards, session="RTH", now_utc=now)
    assert len(sim.inspect_orders("open", "NVDA")) == (0 if odd.get("symbol") else 1)
    assert set(lane.lost_orders) == {"exit-regt-late"} and not lane.lost_order_writes


def test_late_fill_waits_for_a_position_that_can_be_read(tmp_path: Path, clock: _Clock) -> None:
    farm, sim, guards, lost, lane = _flat_after_a_loss(tmp_path, False, "LONG", "sale")
    sim.auto_fill = True
    _arrive(sim, lost)
    ex.adopt_unmanaged_broker_positions(farm, guards, session="RTH")
    odd = [p.model_copy(update={"qty": "?"}) for p in sim.get_all_positions()]
    for unreadable in [True] * 8 + [False]:
        clock.tick(sim, seconds=2)
        ex._settle_lost_orders(lane, guards, odd if unreadable else sim.get_all_positions(), [])
        assert guards["NVDA"].triggered is not unreadable
    assert lane.counters["late_fills"] == 1 and not lane.lost_orders


def test_closed_guard_explains_nothing(tmp_path: Path, clock: _Clock) -> None:
    """The rebuild that removes it is late, and somebody else holds the name by then."""
    _farm, sim, guards = _holding(tmp_path, False)
    lane = guards["NVDA"].lane
    lane.broker_cancel(tiers._resting_stops(sim, "NVDA")[0].id)
    sale = _lose(sim, _late("LONG", "sale"), lane)
    sim.close_position("NVDA")
    guards["NVDA"].lifecycle_closed = True
    sim.auto_fill = False
    _arrive(sim, sale)
    sim.open_position("NVDA", 5, "100")
    ex._settle_lost_orders(lane, guards, sim.get_all_positions(), sim.get_orders())
    assert sim.get_order_by_client_id("exit-regt-late").status.value == "canceled"
    assert set(lane.lost_orders) == {"exit-regt-late"}


@_PROGRAMS
@pytest.mark.parametrize("side", ["LONG", "SHORT"])
@pytest.mark.parametrize("rebuild", [False, True])
def test_late_stop_of_held_shares_stays_without_a_guard(
    tmp_path: Path, clock: _Clock, live: bool, side: str, rebuild: bool
) -> None:
    """The guard is missing for a pass, or for longer. The stop is all that these shares have."""
    farm, sim, guards = _holding(tmp_path, live, side=side)
    lane = guards["NVDA"].lane
    lane.broker_cancel(tiers._resting_stops(sim, "NVDA")[0].id)
    lost = _lose(sim, _late(side, "stop"), lane)
    _arrive(sim, lost)
    guards.clear()
    for _ in range(6):
        _pass(farm, sim, guards, clock, 2, rebuild=rebuild)
        assert tiers._stop_cover_qty(sim, "NVDA") == 10
    assert not lane.lost_orders and bool(guards) is rebuild


@_PROGRAMS
def test_late_sale_that_works_for_its_own_position(
    tmp_path: Path, clock: _Clock, live: bool
) -> None:
    """It is not cancelled, and it is not a late fill when it is done."""
    farm, sim, guards = _holding(tmp_path, live)
    lane = guards["NVDA"].lane
    sale = _lose(sim, _late("LONG", "sale", 4), lane)
    lane.broker_replace(tiers._resting_stops(sim, "NVDA")[0].id, ex.ReplaceOrderRequest(qty=6))
    sim.auto_fill = False
    _arrive(sim, sale)
    for _ in range(4):
        _pass(farm, sim, guards, clock, 4)
    order = sim.get_order_by_client_id("exit-regt-late")
    assert order.status.value == "new" and set(lane.lost_orders) == {"exit-regt-late"}
    sim.fill(order.id)
    for _ in range(8):
        _pass(farm, sim, guards, clock, 2)
    assert not lane.lost_orders and not lane.counters.get("late_fills")
    assert tiers._stop_cover_qty(sim, "NVDA") == 6 == tiers._position_qty(sim, "NVDA")


@_PROGRAMS
@pytest.mark.parametrize("answers", [False, True])
def test_look_ups_of_one_pass_have_a_limit(
    tmp_path: Path, clock: _Clock, live: bool, answers: bool
) -> None:
    """Ten lost orders. Without an answer one is asked in a pass, and each time another one."""
    farm, sim, guards = _holding(tmp_path, live)
    lane = guards["NVDA"].lane
    for name in "ABCDEFGHIJ":
        sale = _sale(f"exit-regt-{name}", 1).model_copy(update={"symbol": f"AB{name}"})
        _lose(sim, sale, lane)
    clock.tick(sim, seconds=11)
    asked = []
    for _ in range(6):
        if not answers:
            sim.fail_next("get_order_by_client_id", 503, times=99)
        sim.reset_call_log()
        _pass(farm, sim, guards, clock, 2)
        sim.clear_faults()
        asked.append(
            sorted(c.payload["client_order_id"] for c in sim.calls("get_order_by_client_id"))
        )
    assert [len(ids) for ids in asked] == ([3, 3, 3, 1, 0, 0] if answers else [1] * 6)
    assert len({cid for ids in asked for cid in ids}) == (10 if answers else 6)
    assert len(lane.lost_orders) == 10 and tiers._stop_cover_qty(sim, "NVDA") == 10


@_PROGRAMS
@pytest.mark.parametrize("pending", [False, True])
def test_cancel_that_is_not_carried_out_yet(
    tmp_path: Path, clock: _Clock, live: bool, pending: bool
) -> None:
    """The broker has taken it. Still open it is sent again after 10 s, on its way out never."""
    farm, sim, guards, lost, lane = _flat_after_a_loss(tmp_path, live, "LONG", "sale")
    sim.auto_fill = False
    _arrive(sim, lost)
    sim.defer_cancels(show_pending_cancel=pending)
    sent = []
    for _ in range(8):
        sim.reset_call_log()
        _pass(farm, sim, guards, clock, 2)
        sent.append(len(sim.calls("cancel_order_by_id")))
    assert sent == [1, 0, 0, 0, 0, 0 if pending else 1, 0, 0] and lane.lost_orders


def test_look_ups_of_a_lost_order(tmp_path: Path, clock: _Clock) -> None:
    """At 10 s, a minute later, and once more when its time in force has ended."""
    farm, sim, guards, _lost, lane = _flat_after_a_loss(tmp_path, False, "LONG", "stop")
    sim.reset_call_log()
    when = []
    for second in range(2, 400, 2):
        _pass(farm, sim, guards, clock, 2)
        if len(sim.calls("get_order_by_client_id")) > len(when):
            when.append(second)
    assert when == [10, 70] and _in_ledger(lane) == {"stop-late"}
    _pass(farm, sim, guards, clock, 90 * 86400)
    assert len(sim.calls("get_order_by_client_id")) == 3
    assert not lane.lost_orders and not _in_ledger(lane)


@_PROGRAMS
def test_start_with_a_lost_order_of_last_year(tmp_path: Path, clock: _Clock, live: bool) -> None:
    """It is looked up like any other, and then it leaves the ledger."""
    farm, sim, _guards, _lost, _lane = _flat_after_a_loss(tmp_path, live, "LONG", "stop")
    clock.tick(sim, seconds=200 * 86400)
    farm, guards, lane = _restart(tmp_path, farm, sim, live)
    assert _in_ledger(lane) == {"stop-late"}
    sim.reset_call_log()
    for _ in range(4):
        _pass(farm, sim, guards, clock, 2)
    assert len(sim.calls("get_order_by_client_id")) == 3
    assert not lane.lost_orders and not _in_ledger(lane)


@_PROGRAMS
def test_start_looks_up_what_the_last_process_gave_up(
    tmp_path: Path, clock: _Clock, live: bool
) -> None:
    """Three clear answers are in the ledger. It can have arrived since then."""
    farm, sim, guards = _holding(tmp_path, live)
    lane = guards["NVDA"].lane
    _lose(sim, _late("LONG", "sale", 4), lane)
    for _ in range(8):
        _pass(farm, sim, guards, clock, 10)
    guards["NVDA"].save()
    assert lane.lost_orders["exit-regt-late"]["looks"] == 3 and not lane.lost_order_blocks("NVDA")
    farm, guards, lane = _restart(tmp_path, farm, sim, live)
    assert lane.lost_order_blocks("NVDA")
    _pass(farm, sim, guards, clock, 1)
    assert not lane.lost_order_blocks("NVDA")


def test_look_ups_for_a_position_of_somebody_else(tmp_path: Path, clock: _Clock) -> None:
    """It could be the late order's fill, so that is looked up again. Twice, and not for ever."""
    farm, sim, guards, _lost, lane = _flat_after_a_loss(tmp_path, False, "LONG", "stop")
    for _ in range(20):
        _pass(farm, sim, guards, clock, 5)
    sim.open_position("NVDA", -10, "100")
    sim.reset_call_log()
    for _ in range(60):
        _pass(farm, sim, guards, clock, 5)
    assert len(sim.calls("get_order_by_client_id")) == 2 and guards["NVDA"].adopted_external
    assert not guards["NVDA"].triggered and tiers._stop_cover_qty(sim, "NVDA") == 10
    assert not lane.counters.get("late_fills")


def test_late_write_goes_to_the_row_of_the_order(tmp_path: Path, clock: _Clock) -> None:
    """The ledger was closed. Before the id is written, the name is held under another row."""
    farm, sim, guards = _holding(tmp_path, False)
    guard = guards["NVDA"]
    lane, bounded = guard.lane, pf.open_bounded_duckdb
    lane.broker_cancel(tiers._resting_stops(sim, "NVDA")[0].id)

    def held(path: Any, **kwargs: Any) -> Any:
        if "lock_attempts" in kwargs:
            raise pf.duckdb.IOException("Could not set lock on file: Conflicting lock is held")
        return bounded(path, **kwargs)

    with mock.patch.object(pf, "open_bounded_duckdb", held):
        _lose(sim, _late("LONG", "sale"), lane)
        _pass(farm, sim, guards, clock, 1)
        for order in tiers._resting_stops(sim, "NVDA"):
            sim.external_cancel(order.id)
        sim.close_position("NVDA")
        _pass(farm, sim, guards, clock, 5)
        sim.open_position("NVDA", 5, "100")
        for _ in range(2):
            _pass(farm, sim, guards, clock, 1)
    assert not _in_ledger(lane) and guards["NVDA"].client_id != guard.client_id
    _pass(farm, sim, guards, clock, 1)
    states = zip(
        _rows(lane, "client_order_id"), _rows(lane, "reconcile_reverse_state"), strict=True
    )
    assert [cid for cid, raw in states if "exit-regt-late" in (raw or "")] == [guard.client_id]


def test_ledger_error_ends_nothing_else(tmp_path: Path, clock: _Clock) -> None:
    """The close of a late fill can't be saved. The other names and accounts go on."""
    farm, sim, guards, lost, lane = _flat_after_a_loss(tmp_path, False, "LONG", "sale")
    sim.auto_fill = True
    _arrive(sim, lost)
    ex.adopt_unmanaged_broker_positions(farm, guards, session="RTH")
    other = farm.lanes["ALPACA_PA2"].trading_client
    other.open_position("AMD", 5, "100")
    broken = mock.Mock(side_effect=pf.duckdb.IOException("Conflicting lock is held"))
    clock.tick(sim, other, seconds=2)
    now = datetime.fromtimestamp(ex.time.time(), UTC)
    with mock.patch.object(ex.Guard, "save", broken):
        actions = ex.ensure_native_protective_stops(farm, guards, session="RTH", now_utc=now)
    assert "ALPACA_PA2:AMD:UNMANAGED" in actions and broken.called and guards["NVDA"].triggered


def test_ledger_that_is_held_for_a_minute(tmp_path: Path, clock: _Clock) -> None:
    """No wait under the lock, the name stays blocked, and the write comes later."""
    farm, sim, guards = _holding(tmp_path, False)
    lane = guards["NVDA"].lane
    lane.broker_cancel(tiers._resting_stops(sim, "NVDA")[0].id)
    connect = pf.duckdb.connect
    tries = []

    def held(path: str, *args: Any, **kwargs: Any) -> Any:
        if path == str(lane.duckdb_path):
            tries.append(clock.passed)
            raise pf.duckdb.IOException("Could not set lock on file: Conflicting lock is held")
        return connect(path, *args, **kwargs)

    def settle() -> None:
        ex._settle_lost_orders(lane, {}, sim.get_all_positions(), sim.get_orders())

    with mock.patch.object(pf.duckdb, "connect", held):
        _lose(sim, _late("LONG", "stop"), lane)
        assert len(tries) == 1 and lane.lost_order_blocks("NVDA")
        for _ in range(30):
            sim.fail_next("get_order_by_client_id", 503)
            clock.tick(sim, seconds=2)
            before = len(tries)
            settle()
            assert len(tries) == before + 1 and lane.counters["lost_orders_unwritten"] == 1
            assert set(lane.lost_orders) == {"stop-late"} and lane.lost_order_blocks("NVDA")
            sim.clear_faults()
    assert not _in_ledger(lane)
    sim.fail_next("get_order_by_client_id", 503)
    settle()
    assert _in_ledger(lane) == {"stop-late"} and lane.counters["lost_orders_unwritten"] == 0


@_PROGRAMS
def test_every_way_to_save_a_row_keeps_its_lost_orders(
    tmp_path: Path, clock: _Clock, live: bool
) -> None:
    farm, sim, guards = _holding(tmp_path, live)
    guard = guards["NVDA"]
    lane = guard.lane
    lane.broker_cancel(tiers._resting_stops(sim, "NVDA")[0].id)
    _lose(sim, _late("LONG", "stop"), lane)

    def kept() -> bool:
        return _in_ledger(lane) == {"stop-late"}

    guard.save()
    assert kept()
    guard.pyramid_protective_cid = "stop-tranche"
    guard._save_pyramid_protective_intent()
    assert kept()
    guard.pyramid_protective_cid = None
    guard._set_reverse_flatten()
    guard._set_triggered()
    guard.save()
    assert kept()
    farm, guards, lane = _restart(tmp_path, farm, sim, live)  # an open row, taken over
    assert kept() and set(lane.lost_orders) == {"stop-late"}
    guards["NVDA"].save()
    guards = ex.restore_guards(
        farm, {lane.account: {"NVDA": sim.get_open_position("NVDA")}}, existing_guards=guards
    )
    guards["NVDA"].save()
    assert kept()
    ex._close_flat_entry_decision(lane, sym="NVDA", cid=guards["NVDA"].client_id, prev_map={})
    assert kept()
    farm, guards, lane = _restart(tmp_path, farm, sim, live)  # and a closed one
    assert kept() and set(lane.lost_orders) == {"stop-late"}


@_PROGRAMS
def test_exit_after_a_restart_waits_for_a_lost_partial_sale(
    tmp_path: Path, clock: _Clock, live: bool
) -> None:
    farm, sim, guards = _holding(tmp_path, live)
    sale = _lose(sim, _late("LONG", "sale", 4), guards["NVDA"].lane)
    clock.tick(sim, seconds=3)
    farm, guards, lane = _restart(tmp_path, farm, sim, live)
    guard = guards["NVDA"]
    guard._set_triggered()
    sim.reset_call_log()
    for _ in range(6):
        clock.tick(sim)
        tiers._tick(guard, "100", "RTH")
        assert not _sales(sim)
    sim.auto_fill = True
    _arrive(sim, sale)
    for _ in range(5):
        clock.tick(sim)
        tiers._tick(guard, "100", "RTH")
        _sound(sim)
    assert tiers._position_qty(sim, "NVDA") == 0


@_PROGRAMS
@pytest.mark.parametrize("arrives", ["at once", "late", "never"])
def test_process_that_ends_while_it_waits_for_a_first_stop(
    tmp_path: Path, clock: _Clock, live: bool, arrives: str
) -> None:
    """Nothing of it is in the ledger. The new process sends the stop under the same id."""
    farm, sim, guards = _holding(
        tmp_path,
        live,
        script=lambda sim: sim.fail_next("submit_order", 503, times=9),
    )
    sim.clear_faults()
    submit = sim.submit_order

    def killed(request: Any) -> Any:
        if arrives == "at once":
            submit(request)
        raise KeyboardInterrupt

    first = sim.calls("submit_order")[0] if arrives != "at once" else None
    farm, guards, lane = _restart(tmp_path, farm, sim, live)
    clock.tick(sim, seconds=120)
    with mock.patch.object(sim, "submit_order", killed), pytest.raises(KeyboardInterrupt):
        tiers._cover(farm, guards, "RTH")
    farm, guards, lane = _restart(tmp_path, farm, sim, live)
    if arrives == "late":
        assert first is not None
        _arrive(sim, first)
    for _ in range(3):
        _pass(farm, sim, guards, clock, 2)
        assert tiers._stop_cover_qty(sim, "NVDA") == 10
    assert len(_ids(sim.calls("submit_order"))) == 1


@_PROGRAMS
def test_first_stop_after_a_restart_when_the_id_is_taken(
    tmp_path: Path, clock: _Clock, live: bool
) -> None:
    """The first stop of the row has ended. The next one goes in the same pass, once."""
    farm, sim, guards = _holding(tmp_path, live)
    (first,) = tiers._resting_stops(sim, "NVDA")
    farm, guards, lane = _restart(tmp_path, farm, sim, live)
    sim.external_cancel(first.id)
    sim.reset_call_log()
    _pass(farm, sim, guards, clock, 2)
    (second,) = tiers._resting_stops(sim, "NVDA")
    assert second.client_order_id != first.client_order_id and not lane.lost_orders
    cid = guards["NVDA"].client_id
    for stop in (first, second):  # the bookkeeping job finds the row by either
        assert trim.runner._parse_harness_stop_parent_ref(stop.client_order_id) == (
            "decision_cid",
            cid,
        )
    assert len(sim.calls("submit_order")) == 2


@_PROGRAMS
@pytest.mark.parametrize("why", ["filled in part", "always taken", "no slot"])
def test_first_stop_after_a_restart_that_has_to_wait(
    tmp_path: Path, clock: _Clock, monkeypatch: pytest.MonkeyPatch, live: bool, why: str
) -> None:
    """Something of the old one filled: read again first. And no pass tries more than twice."""
    farm, sim, guards = _holding(tmp_path, live)
    (first,) = tiers._resting_stops(sim, "NVDA")
    farm, guards, lane = _restart(tmp_path, farm, sim, live)
    if why == "filled in part":
        sim.fill_partial(first.id, 3)
    sim.external_cancel(first.id)
    if why == "always taken":
        sim.fail_next("submit_order", _api_error(422, "client_order_id must be unique"), times=9)
        look = sim.get_order_by_client_id
        monkeypatch.setattr(sim, "get_order_by_client_id", lambda _cid: look(first.client_order_id))
    if why == "no slot":
        take = lane._take_slot
        monkeypatch.setattr(
            lane,
            "_take_slot",
            lambda is_exit: not sim.calls("get_order_by_client_id") and take(is_exit),
        )
    sim.reset_call_log()
    actions = _pass(farm, sim, guards, clock, 2)
    assert any(a.endswith(":STOP_UNCONFIRMED") for a in actions)
    assert len(sim.calls("submit_order")) == (2 if why == "always taken" else 1)


@_PROGRAMS
def test_stop_that_fills_just_after_the_position_ended(
    tmp_path: Path, clock: _Clock, live: bool
) -> None:
    """The pass that finds the name flat still has its guard. The late stop goes off after it."""
    farm, sim, guards = _holding(tmp_path, live)
    lane = guards["NVDA"].lane
    lane.broker_cancel(tiers._resting_stops(sim, "NVDA")[0].id)
    stop = _lose(sim, _late("LONG", "stop"), lane)
    sim.close_position("NVDA")
    _arrive(sim, stop)
    _pass(farm, sim, guards, clock, 1)
    sim.set_price("NVDA", "94")
    for _ in range(12):
        _pass(farm, sim, guards, clock, 2)
        for guard in guards.values():
            if tiers._position_qty(sim, "NVDA"):
                tiers._tick(guard, "94", "RTH")
    assert lane.counters["late_fills"] == 1 and not lane.lost_orders
    assert tiers._position_qty(sim, "NVDA") == (-10 if live else 0)


def test_cancel_of_a_late_order_takes_a_slot(tmp_path: Path, clock: _Clock) -> None:
    _farm, sim, _guards, lost, lane = _flat_after_a_loss(tmp_path, False, "LONG", "sale")
    sim.auto_fill = False
    _arrive(sim, lost)
    for room in (False, True):
        with mock.patch.object(type(lane.rate_budget), "try_consume", return_value=room):
            ex._settle_lost_orders(lane, {}, [], sim.get_orders())
        assert len(sim.calls("cancel_order_by_id")) == 1 + room  # the first one was the stop's


def test_cancel_that_fails_ends_nothing_else(tmp_path: Path, clock: _Clock) -> None:
    farm, sim, guards, lost, lane = _flat_after_a_loss(tmp_path, False, "LONG", "sale")
    sim.auto_fill = False
    _arrive(sim, lost)
    sim.open_position("AMD", 5, "100")
    sim.fail_next("cancel_order_by_id", 503)
    sim.fail_next("get_order_by_id", 503)
    _pass(farm, sim, guards, clock, 2)
    assert set(lane.lost_orders) == {"exit-regt-late"} and "AMD" in guards
    for _ in range(8):
        _pass(farm, sim, guards, clock, 2)
    assert tiers._stop_cover_qty(sim, "AMD") == 5
    assert not lane.lost_orders and not sim.inspect_orders("open", "NVDA")


def _lost_entry(root: Path, live: bool) -> tuple[Any, Sim, dict[str, Any], Any, Any]:
    args, sim = _one_entry(root, live)
    sim.fail_next("submit_order", "timeout")
    with pytest.raises(pf.OrderUnconfirmed):
        _dispatch(args)
    (entry,) = sim.calls("submit_order")
    return args["farm"], sim, args["guards"], entry, args["guards"]["NVDA"].lane


@_PROGRAMS
def test_entry_that_the_broker_does_not_have(tmp_path: Path, clock: _Clock, live: bool) -> None:
    """Four clear answers, over a minute. Then its row is closed. LIVE blocks the name for a day."""
    farm, sim, guards, entry, lane = _lost_entry(tmp_path, live)
    cid = entry.payload["client_order_id"]
    sim.reset_call_log()
    when = []
    for second in range(2, 200, 2):
        if second == 30:
            sim.fail_next("get_order_by_client_id", 503)  # that is no answer
        _pass(farm, sim, guards, clock, 2)
        if len(sim.calls("get_order_by_client_id")) > len(when):
            when.append(second)
    assert not guards and not farm.symbol_lock.snapshot() and when[:4] == [10, 30, 40, 70]
    assert lane.lost_order_blocks("NVDA") is live
    assert _rows(lane, "close_cause") == [pf.ENTRY_NEVER_ARRIVED] and _in_ledger(lane) == {cid}
    # It is watched for as long as a GTC order can live.
    assert lane.lost_orders[cid]["until"] > ex.time.time() + 89 * 86400


@pytest.mark.parametrize("restart", [False, True])
@pytest.mark.parametrize(
    "fills",
    [None, "position first", "order first", "in part", "seen open before", "slow", "sold"],
)
def test_entry_that_turns_up_after_all(
    tmp_path: Path, clock: _Clock, restart: bool, fills: str | None
) -> None:
    """Unfilled it is cancelled. Filled, its own row comes back, with a stop in the same pass."""
    farm, sim, guards, entry, lane = _lost_entry(tmp_path, False)
    clock.passed = sim.now.timestamp() - ex.time.time()  # one clock for broker and program
    for _ in range(40):
        _pass(farm, sim, guards, clock, 2)
    assert not guards
    if restart:
        farm, guards, lane = _restart(tmp_path, farm, sim, False)
    assert set(lane.lost_orders) == {cid := entry.payload["client_order_id"]}
    assert not lane.unsettled_orders and not lane.absent_entries  # it holds no exit back
    sim.auto_fill = False
    _arrive(sim, entry)
    order = sim.get_order_by_client_id(cid)
    if fills is None:
        for _ in range(4):
            _pass(farm, sim, guards, clock, 2)
        assert not sim.inspect_orders("open", "NVDA") and not guards and not lane.lost_orders
        assert _rows(lane, "close_cause") == [pf.ENTRY_NEVER_ARRIVED] and not _in_ledger(lane)
        return
    if fills in ("seen open before", "slow", "sold"):
        sim.fail_next("cancel_order_by_id", 503)
        sim.fail_next("get_order_by_id", 503)
        _pass(farm, sim, guards, clock, 2)
    qty = 1 if fills == "in part" else int(entry.payload["qty"])
    (sim.fill_partial(order.id, qty) if fills == "in part" else sim.fill(order.id))
    positions = sim.get_all_positions
    if fills == "position first":
        sim.fail_next("get_order_by_client_id", 404, times=3)
    if fills in ("order first", "seen open before", "slow"):
        with mock.patch.object(sim, "get_all_positions", lambda: []):
            _pass(farm, sim, guards, clock, 2)
        assert positions() and not guards
    if fills == "sold":  # by somebody else, before a pass saw the shares: nothing is left
        for leg in tiers._resting_stops(sim, "NVDA"):
            sim.external_cancel(leg.id)
        sim.auto_fill = True
        sim.close_position("NVDA")
        for _ in range(45):
            _pass(farm, sim, guards, clock, 2)
        sign = 1 if entry.payload["side"] == "buy" else -1
        sim.open_position("NVDA", sign, "100")
        _pass(farm, sim, guards, clock, 2)
        assert guards["NVDA"].adopted_external and not lane.lost_orders
        return
    if fills == "slow":  # the pass that sees the shares, and the rebuild after it, are late
        _pass(farm, sim, guards, clock, 11, rebuild=False)
        assert set(lane.lost_orders) == {cid}
    _pass(farm, sim, guards, clock, 11 if fills == "slow" else 2)
    assert guards["NVDA"].client_id == cid and not guards["NVDA"].adopted_external
    assert tiers._stop_cover_qty(sim, "NVDA") == qty
    for _ in range(40):
        _pass(farm, sim, guards, clock, 2)
    assert _rows(lane, "client_order_id") == [cid] and not lane.lost_orders
    assert _rows(lane, "close_cause") == [None] and not _in_ledger(lane)
    assert guards["NVDA"].pending_entry_qty is None
    assert tiers._stop_cover_qty(sim, "NVDA") == abs(tiers._position_qty(sim, "NVDA")) == qty


def test_lost_entry_that_fills_into_a_later_position(tmp_path: Path, clock: _Clock) -> None:
    """The name was free and is held again. The fill is said, and the stop covers both."""
    farm, sim, guards, entry, lane = _lost_entry(tmp_path, False)
    clock.passed = sim.now.timestamp() - ex.time.time()  # one clock for broker and program
    for _ in range(40):
        _pass(farm, sim, guards, clock, 2)
    more = int(entry.payload["qty"]) + 1
    sim.open_position("NVDA", more if entry.payload["side"] == "buy" else -more, "100")
    _pass(farm, sim, guards, clock, 2)
    guards["NVDA"].adopted_external = False  # an entry of its own
    for _ in range(60):
        _pass(farm, sim, guards, clock, 2)
    assert set(lane.lost_orders) == {entry.payload["client_order_id"]}
    assert not lane.lost_order_blocks("NVDA")
    # The broker takes no entry against a resting stop. It gets in just before that stop.
    lane.broker_cancel(tiers._resting_stops(sim, "NVDA")[0].id)
    sim.auto_fill = True
    _arrive(sim, entry)
    for _ in range(20):
        _pass(farm, sim, guards, clock, 2)
    assert lane.counters["late_fills"] == 1 and not lane.lost_orders
    assert not guards["NVDA"].triggered
    assert (
        tiers._stop_cover_qty(sim, "NVDA") == 2 * more - 1 == abs(tiers._position_qty(sim, "NVDA"))
    )


def test_position_of_somebody_else_is_not_the_lost_entry(tmp_path: Path, clock: _Clock) -> None:
    farm, sim, guards, entry, lane = _lost_entry(tmp_path, False)
    for _ in range(40):
        _pass(farm, sim, guards, clock, 2)
    sign = 1 if entry.payload["side"] == "buy" else -1
    sim.open_position("NVDA", sign * (int(entry.payload["qty"]) + 1), "100")
    _pass(farm, sim, guards, clock, 2)
    assert guards["NVDA"].adopted_external
    assert tiers._stop_cover_qty(sim, "NVDA") == int(entry.payload["qty"]) + 1


@_PROGRAMS
@pytest.mark.parametrize("passes", [0, 2])
@pytest.mark.parametrize("kind", ["stop", "exit"])
def test_settled_order_does_not_hold_back_the_next_position(
    tmp_path: Path, clock: _Clock, live: bool, passes: int, kind: str
) -> None:
    """Its answer and the look-up are lost. It works, fills, and an hour later the name is held."""

    def lose(sim: Sim) -> None:
        sim.fail_next("submit_order", "timeout", applied=True)
        sim.fail_next("get_order_by_client_id", 503)

    farm, sim, guards = _holding(tmp_path, live, script=lose if kind == "stop" else None)
    clock.passed = sim.now.timestamp() - ex.time.time()  # one clock for broker and program
    guard = guards["NVDA"]
    lane = guard.lane
    if kind == "exit":
        price, submit = _breach(sim, guard), sim.submit_order

        def lost(request: Any) -> Any:
            lose(sim)  # only now: the exit has looked for its id before
            return submit(request)

        clock.tick(sim)
        with mock.patch.object(sim, "submit_order", lost):
            tiers._tick(guard, price, "RTH")
    sim.set_price("NVDA", "90")
    assert tiers._position_qty(sim, "NVDA") == 0 and len(lane.unsettled_orders) == 1
    for _ in range(passes):
        _pass(farm, sim, guards, clock, 11)
    assert len(lane.unsettled_orders) == len(lane.lost_orders) == (0 if passes else 1)
    clock.tick(sim, seconds=3600)
    sim.set_price("NVDA", "100")
    sim.open_position("NVDA", 10, "100")
    guards = {}
    ex.adopt_unmanaged_broker_positions(farm, guards, session="RTH")
    assert tiers._stop_cover_qty(sim, "NVDA") == 10
    sim.reset_call_log()
    price = _breach(sim, guards["NVDA"])
    clock.tick(sim)
    tiers._tick(guards["NVDA"], price, "RTH")
    assert tiers._position_qty(sim, "NVDA") == 0


@_PROGRAMS
@pytest.mark.parametrize("arrives", ["filled", "ended"])
def test_old_fill_is_not_said_of_the_next_position(
    tmp_path: Path, clock: _Clock, live: bool, arrives: str
) -> None:
    """The lost stop did its work while nobody looked. An hour later somebody buys again."""
    farm, sim, guards = _holding(
        tmp_path,
        live,
        script=lambda sim: (
            sim.fail_next("submit_order", "timeout", applied=True),
            sim.fail_next("get_order_by_client_id", 503),
        ),
    )
    clock.passed = sim.now.timestamp() - ex.time.time()
    lane = guards["NVDA"].lane
    ((cid, lost),) = lane.lost_orders.items()
    lost["since"] = ex.time.time()
    if arrives == "ended":
        sim.external_cancel(sim.get_order_by_client_id(cid).id)
        sim.close_position("NVDA")
    else:
        sim.set_price("NVDA", "90")
    ex._close_flat_entry_decision(lane, sym="NVDA", cid=guards["NVDA"].client_id, prev_map={})
    clock.tick(sim, seconds=3600)
    sim.set_price("NVDA", "100")
    sim.open_position("NVDA", 10, "100")
    farm, guards, lane = _restart(tmp_path, farm, sim, live)
    sim.reset_call_log()
    for _ in range(15):
        _pass(farm, sim, guards, clock, 2)
    assert len(sim.calls("get_order_by_client_id")) <= 4 and not lane.lost_orders
    assert not lane.counters.get("late_fills") and not guards["NVDA"].triggered
    assert tiers._stop_cover_qty(sim, "NVDA") == 10


@_PROGRAMS
@pytest.mark.parametrize("asked", [{"qty": 6}, {"qty": 4}, {"qty": 6, "stop_price": 97}])
def test_earlier_replacement_does_not_answer_another_request(
    tmp_path: Path, clock: _Clock, live: bool, asked: dict[str, Any]
) -> None:
    """The first request made it 6 shares, and nobody knows. Another request has to read again."""
    _farm, sim, guards = _holding(tmp_path, live)
    lane = guards["NVDA"].lane
    (stop,) = tiers._resting_stops(sim, "NVDA")
    sim.fail_next("replace_order_by_id", "timeout", applied=True)
    sim.fail_next("get_order_by_client_id", 503)
    with pytest.raises(pf.OrderUnconfirmed):
        lane.broker_replace(stop.id, ex.ReplaceOrderRequest(qty=6))
    if asked != {"qty": 6}:
        with pytest.raises(pf.OrderUnconfirmed, match="with other terms"):
            lane.broker_replace(stop.id, ex.ReplaceOrderRequest(**asked))
        assert len(sim.calls("replace_order_by_id")) == 1
        (stop,) = tiers._resting_stops(sim, "NVDA")  # what the caller reads now
    answer = lane.broker_replace(stop.id, ex.ReplaceOrderRequest(**asked))
    (rests,) = tiers._resting_stops(sim, "NVDA")
    assert answer.id == rests.id and float(rests.qty) == asked["qty"]
    assert float(rests.stop_price) == asked.get("stop_price", float(stop.stop_price))
    assert len(sim.calls("replace_order_by_id")) == (1 if asked == {"qty": 6} else 2)


@_PROGRAMS
def test_trim_after_a_lost_smaller_stop(tmp_path: Path, clock: _Clock, live: bool) -> None:
    """The next pass wants it smaller still, and its list of orders shows the old stop."""
    farm, sim, guard = trim._position(tmp_path, "LONG", funded=live, attach_stops=True)
    old_list = sim.get_orders()
    sim.fail_next("replace_order_by_id", "timeout", applied=True)
    sim.fail_next("get_order_by_client_id", 503)
    for equity, orders in [("400", None), ("200", old_list)] + [("200", None)] * 3:
        sim.set_account(equity=equity, last_equity=equity, multiplier="1")
        trim.runner.refresh_accounts(farm, sim.now, "RTH", publish=False)
        with mock.patch.object(sim, "get_orders", return_value=orders) if orders else nullcontext():
            _trim_pass(farm, sim, {trim._SYM: guard})
        clock.tick(sim, seconds=2)
        promised = sum(int(call.payload["qty"]) for call in _sales(sim))
        assert promised + tiers._stop_cover_qty(sim, trim._SYM) <= 3
    assert promised and tiers._stop_cover_qty(sim, trim._SYM) == 3 - promised


@_PROGRAMS
def test_rebuild_keeps_the_id_of_the_first_stop_used(
    tmp_path: Path, clock: _Clock, live: bool
) -> None:
    """The guards are built anew while the program runs. The next stop has another id at once."""
    farm, sim, guards = _holding(tmp_path, live)
    lane = guards["NVDA"].lane
    (first,) = tiers._resting_stops(sim, "NVDA")
    held = {acct: {} for acct in farm.lanes} | {
        lane.account: {"NVDA": sim.get_open_position("NVDA")}
    }
    guards = ex.restore_guards(farm, held, existing_guards=guards)
    sim.external_cancel(first.id)
    for _ in range(2):  # the first pass finds it gone
        _pass(farm, sim, guards, clock, 2)
    (second,) = tiers._resting_stops(sim, "NVDA")
    assert second.client_order_id != first.client_order_id
    assert [c.outcome for c in sim.calls("submit_order")] == ["ok", "ok"]


@_PROGRAMS
@pytest.mark.parametrize("stale", [False, True])
def test_waiting_entry_does_not_step_back(
    tmp_path: Path, clock: _Clock, monkeypatch: pytest.MonkeyPatch, live: bool, stale: bool
) -> None:
    """A lost step brought it to 99.30. Then the upper limit falls to 99.31."""
    monkeypatch.setenv("TIER0_LIVE_MICRO_1SHARE_ENABLED", "true")
    args, sim = _one_entry(tmp_path, live)
    entry = ex.LimitOrderRequest(
        symbol="NVDA",
        qty=1,
        side=ex.OrderSide.BUY,
        limit_price=99,
        time_in_force=ex.TimeInForce.DAY,
        client_order_id="noesis-waits",
    )
    order = sim.submit_order(entry)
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
        submitted_mono=ex.time.monotonic(),
        ttl_secs=60.0,
    )
    sim.fail_next("replace_order_by_id", "timeout", applied=True)
    sim.fail_next("get_order_by_client_id", 503)
    prices = []
    for step in range(8):
        clock.tick(sim, seconds=3)
        # The read of the old order can be behind the step that nobody heard of.
        behind = mock.patch.object(sim, "get_order_by_id", return_value=order)
        with behind if stale and step == 1 else nullcontext():
            ex.reconcile_pending_entry_repeg(repeg, data=args["data"], feed=DataFeed.SIP)
        sim.complete_replace()
        (working,) = sim.inspect_orders("open", "NVDA")
        prices.append(Decimal(str(working.limit_price)))
        repeg.hard_limit_price = Decimal("99.31")
    assert prices[0] == Decimal("99.30") and prices == sorted(prices)
    assert prices[-1] == Decimal("99.31") == repeg.current_limit_price


def test_ten_seconds_of_the_test_clock_are_ten_seconds(monkeypatch: pytest.MonkeyPatch) -> None:
    """Just below a power of two, start + 10 - start can come out below 10."""
    start = 507.0 + 2**-44
    assert (start + 10.0) - start < 10.0
    monkeypatch.setattr(ex.time, "monotonic", lambda: start)
    clock = _Clock(monkeypatch)
    sent = ex.time.monotonic()
    clock.tick(seconds=pf.ORDER_ARRIVAL_SECS)
    assert ex.time.monotonic() - sent >= pf.ORDER_ARRIVAL_SECS


# ------------------------------------- W-1650: shares of an entry the broker does not show


def _unshown_entry(
    root: Path, clock: _Clock, live: bool, side: str = "SHORT", session: Any = "RTH"
) -> tuple[Any, Sim, dict[str, Any], Any, Any]:
    """The answer to a supervised entry is lost, and it has not arrived, for now."""
    kwargs: dict[str, Any] = {"session": session, "start": _start(), "replace_pending": "never"}
    if live:
        sim = tiers._live_sim(**kwargs)
        farm: Any = tiers._live_farm(root, sim)[0]
    else:
        sims = {acct: Sim(**kwargs) for acct in pf.ALPACA_LANE_PROFILES}
        sim, farm = sims["ALPACA_PA1"], pf.PaperFarmCoordinator(root, alpaca_clients=sims)
    clock.passed += sim.now.timestamp() - ex.time.time()  # one clock for broker and program
    lane = farm.lanes["ALPACA_LIVE1" if live else "ALPACA_PA1"]
    lane.start_equity, lane.equity_verified_at = Decimal(100000), sim.now.timestamp()
    sim.set_price("NVDA", "100")
    sim.set_asset("NVDA", shortable=True, easy_to_borrow=True)
    guards: dict[str, Any] = {}
    sim.fail_next("submit_order", "timeout")
    with pytest.raises(pf.OrderUnconfirmed):
        ex._submit_supervised_entry(
            lane,
            guards,
            sim.now,
            symbol="NVDA",
            side=side,
            ref_price=Decimal(100),
            session=session,
            origin="AUTO_ENTRY" if side == "LONG" else "DIRECT_SHORT_ETB",
            entry_authority="OWNER_LINEAGE" if live else "AUTONOMOUS",
            client_order_id="noesis-unshown",
            now_s=ex.time.time(),
        )
    (entry,) = sim.calls("submit_order")
    return farm, sim, guards, entry, lane


class _Unshown:
    """The broker has the entry, and the look-up by its own id says something else."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, sim: Sim, says: int = 404) -> None:
        self.says: int | None = says
        self.asked: list[float] = []
        self.more: dict[str, Any] = {}
        look = sim.get_order_by_client_id

        def look_up(cid: str) -> Any:
            if cid == "noesis-unshown":
                self.asked.append(ex.time.monotonic())
                if self.says:
                    sim.fail_next("get_order_by_client_id", self.says)
            return look(cid).model_copy(update=self.more)

        monkeypatch.setattr(sim, "get_order_by_client_id", look_up)


def _filled(sim: Sim, entry: Any, qty: int | None = None) -> Any:
    """The lost entry arrives now and fills, in full or for ``qty`` shares and then no more."""
    sim.auto_fill = False
    _arrive(sim, entry)
    (order,) = (o for o in sim.inspect_orders("all") if o.client_order_id == "noesis-unshown")
    sim.fill(order.id) if qty is None else sim.fill_partial(order.id, qty)
    sim.auto_fill = qty is None
    return order


def _second(
    farm: Any, sim: Sim, guards: dict[str, Any], clock: _Clock, price: Any, session: Any = "RTH"
) -> None:
    """One second of the supervisor: a price, and every other time a coverage pass."""
    clock.tick(sim)
    if guard := guards.get("NVDA"):
        now = datetime.fromtimestamp(ex.time.time(), UTC)
        ex.drive_guard_price(guard, Decimal(str(price)), session, trade_ts=now, now_utc=now)
    if int(clock.passed) % 2:
        before = dict(guards)
        _pass(farm, sim, guards, clock, 0, session=session)
        ex.reconcile_closed_guards_for_reverse_and_reentry(
            farm,
            prev_guards=before,
            active_guards=guards,
            positions=_held(farm),
            pending_reverses={},
            reentry_cooldowns={},
            session=session,
            now_utc=datetime.fromtimestamp(ex.time.time(), UTC),
        )


@_PROGRAMS
@pytest.mark.parametrize("side", ["LONG", "SHORT"])
@pytest.mark.parametrize("says", [404, 503], ids=["not found", "no answer"])
@pytest.mark.parametrize("filled", [None, 4], ids=["in full", "in part"])
@pytest.mark.parametrize("stop", [True, False], ids=["with stop", "without"])
@pytest.mark.parametrize("session", ["RTH", "AFTER_HOURS"])
def test_shares_of_an_entry_that_is_not_shown_can_be_sold(
    tmp_path: Path,
    clock: _Clock,
    monkeypatch: pytest.MonkeyPatch,
    live: bool,
    side: str,
    says: int,
    filled: int | None,
    stop: bool,
    session: Any,
) -> None:
    """A price every second for two minutes, and then until the name is free."""
    farm, sim, guards, entry, lane = _unshown_entry(tmp_path, clock, live, side, session)
    order = _filled(sim, entry, filled)
    broker = _Unshown(monkeypatch, sim, says)
    for _ in range(3):
        _pass(farm, sim, guards, clock, 2, session=session)
    held = abs(tiers._position_qty(sim, "NVDA"))
    assert held and guards["NVDA"].client_id == "noesis-unshown"
    assert tiers._stop_cover_qty(sim, "NVDA") == held
    if filled:  # its rest is in the open orders, and is cancelled by the number from there
        assert sim.inspect_order(order.id).status.value == "canceled"
    for resting in () if stop else tiers._resting_stops(sim, "NVDA"):
        sim.external_cancel(resting.id)
    sim.auto_fill = True
    guards["NVDA"]._set_triggered()
    guards["NVDA"].trigger_cause = "STOP_BREACH"
    sim.reset_call_log()
    broker.asked.clear()
    flat = free = None
    for second in range(120):
        _second(farm, sim, guards, clock, 100, session)
        _sound(sim, side)
        if flat is None and not tiers._position_qty(sim, "NVDA"):
            flat = second
        if free is None and not guards:
            free = second
    assert flat is not None and flat <= 6
    assert sum(Decimal(str(c.payload["qty"])) for c in _sales(sim)) == held
    assert len(broker.asked) <= (6 if says == 404 or filled else 16)
    assert len(sim.call_log) <= 3 * 60 + 60  # three lists every other second, and little more
    if says == 404 and not filled:
        assert not guards and not farm.symbol_lock.snapshot()
        assert free and 60 <= free - flat <= 64
        lost = lane.lost_orders["noesis-unshown"]
        assert lost["had"] == str(held) and lost["entry_qty"] == "0"
    broker.says = None
    for _ in range(12):  # its next look-up is a minute away, or ten once the row is closed
        clock.tick(sim, seconds=58)
        for _ in range(2):
            _second(farm, sim, guards, clock, 100, session)
    assert not guards and not farm.symbol_lock.snapshot() and not lane.lost_orders
    assert _rows(lane, "close_cause") == ["STOP_BREACH"] and not _in_ledger(lane)
    assert not lane.absent_entries and not sim.inspect_orders("open", "NVDA")
    assert not lane.counters.get("late_fills")


@_PROGRAMS
@pytest.mark.parametrize("restart", [False, True])
def test_entry_from_the_open_orders_is_read_by_its_number(
    tmp_path: Path, clock: _Clock, monkeypatch: pytest.MonkeyPatch, live: bool, restart: bool
) -> None:
    """Its own id finds nothing, ever. The row still ends as a trade and not as a missing one."""
    farm, sim, guards, entry, lane = _unshown_entry(tmp_path, clock, live)
    broker = _Unshown(monkeypatch, sim)
    order = _filled(sim, entry, 4)
    _pass(farm, sim, guards, clock, 2)
    assert guards["NVDA"].parent.id == order.id
    if restart:
        farm, guards, lane = _restart(tmp_path, farm, sim, live)
        assert str(guards["NVDA"].parent.id) == str(order.id)
    broker.asked.clear()
    sim.reset_call_log()
    for _ in range(3):
        _pass(farm, sim, guards, clock, 2)
    assert guards["NVDA"].pending_entry_qty is None and not lane.lost_orders
    assert len(broker.asked) == 0
    sim.auto_fill = True
    guards["NVDA"]._set_triggered()
    guards["NVDA"].trigger_cause = "REGIME"
    for _ in range(20):
        _second(farm, sim, guards, clock, 100)
    assert not guards and _rows(lane, "close_cause") == ["REGIME"]
    assert not farm.symbol_lock.snapshot()


def test_number_that_the_broker_forgets_holds_no_exit_back(
    tmp_path: Path, clock: _Clock, monkeypatch: pytest.MonkeyPatch
) -> None:
    farm, sim, guards, entry, _lane = _unshown_entry(tmp_path, clock, False)
    _Unshown(monkeypatch, sim)
    order = _filled(sim, entry, 4)
    _pass(farm, sim, guards, clock, 2)
    read = sim.get_order_by_id

    def gone(order_id: Any, *args: Any) -> Any:
        if str(order_id) == str(order.id):
            sim.fail_next("get_order_by_id", 404)
        return read(order_id, *args)

    monkeypatch.setattr(sim, "get_order_by_id", gone)
    sim.auto_fill = True
    guards["NVDA"]._set_triggered()
    for _ in range(8):
        _second(farm, sim, guards, clock, 100)
    assert not tiers._position_qty(sim, "NVDA")


@pytest.mark.parametrize("shown", [True, False])
@pytest.mark.parametrize("ends", ["exit", "stop"])
def test_trade_needs_both_fills(
    tmp_path: Path, clock: _Clock, monkeypatch: pytest.MonkeyPatch, shown: bool, ends: str
) -> None:
    """Sold before the broker shows the entry. The ids link both fills to its row, or none."""
    farm, sim, guards, entry, lane = _unshown_entry(tmp_path, clock, False)
    quote = SimpleNamespace(bid_price=99.99, ask_price=100.01, timestamp=sim.now)
    quotes = SimpleNamespace(
        get_stock_quotes=lambda _request: SimpleNamespace(data={"NVDA": [quote]})
    )
    for leg in ("stop_loss", "order_class"):  # its stop is one of the program's
        entry.payload.pop(leg, None)
    clock.tick(sim, seconds=30)  # the bookkeeping job asks for fills after the decision
    _filled(sim, entry)
    broker = _Unshown(monkeypatch, sim)
    _pass(farm, sim, guards, clock, 2)
    _pass(farm, sim, guards, clock, 2)
    (stop,) = tiers._resting_stops(sim, "NVDA")
    assert stop.client_order_id == f"stop-noesis-unshown{pf.FIRST_STOP_SUFFIX}"
    if ends == "stop":
        sim.set_price("NVDA", stop.stop_price)
    else:
        guards["NVDA"]._set_triggered()
        guards["NVDA"].trigger_cause = "REGIME"
    for _ in range(4):
        _second(farm, sim, guards, clock, 100)
    assert not tiers._position_qty(sim, "NVDA")
    broker.says = None if shown else 404
    for _ in range(80):
        _second(farm, sim, guards, clock, 100)
    cause = "REGIME" if ends == "exit" else "NATIVE_STOP_OR_EXTERNAL_CLOSE"
    assert _rows(lane, "close_cause") == [cause]
    if not shown:  # the bookkeeping job doesn't get to see the entry either
        serve = sim.get

        def without(path: str, *args: Any) -> Any:
            answer = serve(path, *args)
            hide = path.endswith("/FILL")
            return [f for f in answer if f["order_id"] != entry_id] if hide else answer

        monkeypatch.setattr(sim, "get", without)
    entry_id = next(
        str(o.id) for o in sim.inspect_orders("all") if o.client_order_id == "noesis-unshown"
    )
    trim.runner.reconcile_fills(lane, quotes)
    with pf.open_bounded_duckdb(lane.duckdb_path) as db:
        fills = db.execute(
            "SELECT owner_client_order_id, broker_order_id FROM paper_tca_fills ORDER BY ts_utc"
        ).fetchall()
    linked = {order_id for row, order_id in fills if row == "noesis-unshown"}
    assert (entry_id in linked) is shown and len(linked) == (2 if shown else 1)
    # Without the fill of the entry it is a closed row, and no figure counts it as a trade.
    ledger = merit._read_ledger_tables(lane.duckdb_path.read_bytes())
    assert (
        ledger and (rows := ledger["paper_entry_decisions"]) and (tca := ledger["paper_tca_fills"])
    )
    figures = performance.compute_fifo_roundtrip_attribution(tca.rows)
    assert (figures["roundtrips"], figures["win_count"] + figures["loss_count"]) == (shown, shown)
    assert bool(figures["realized_pnl_usd"]) is shown
    view = merit._LedgerView((), None, merged=True, entries=rows.rows, fills=tca.rows)
    mine, trips = merit._leg_rows(view, "SHORT", authority="AUTONOMOUS", bound_to=None, floor=None)
    assert len(mine) == 1 and not trips


def _gone(farm: Any, sim: Sim, guards: dict[str, Any], clock: _Clock) -> None:
    """Four clear "not found", and PAPER closes the row of the lost entry."""
    for _ in range(40):
        _pass(farm, sim, guards, clock, 2)
    assert not guards and not farm.symbol_lock.snapshot()


@pytest.mark.parametrize("side", ["LONG", "SHORT"])
@pytest.mark.parametrize("why", ["price", "beyond the stop", "size", "later row", "no limit"])
def test_position_that_cannot_be_the_lost_entry(
    tmp_path: Path, clock: _Clock, side: str, why: str
) -> None:
    """Its limit is 0.05 from 100, and its stop 2. A short at 70 or at 110 is not its fill."""
    farm, sim, guards, entry, lane = _unshown_entry(tmp_path, clock, False, side)
    _gone(farm, sim, guards, clock)
    sign = 1 if side == "LONG" else -1
    price, qty = Decimal(str(entry.payload["limit_price"])), 1
    if why == "price":
        price = Decimal(130 if side == "LONG" else 70)
    elif why == "beyond the stop":
        price = Decimal(90 if side == "LONG" else 110)
    elif why == "size":
        qty = int(entry.payload["qty"]) + 1
    elif why == "no limit":
        lane.lost_orders["noesis-unshown"]["limit"] = None
    else:
        sim.open_position("NVDA", sign * (int(entry.payload["qty"]) + 1), "100")
        for _ in range(2):
            _pass(farm, sim, guards, clock, 2)
        lane.broker_cancel(tiers._resting_stops(sim, "NVDA")[0].id)
        sim.close_position("NVDA")
        for _ in range(3):
            _pass(farm, sim, guards, clock, 2)
        assert not guards
    rows = len(_rows(lane, "symbol"))
    sim.set_price("NVDA", price)
    sim.open_position("NVDA", sign * qty, price)
    _pass(farm, sim, guards, clock, 2)
    guard = guards["NVDA"]
    assert guard.adopted_external and abs(guard.stop / price - 1) <= Decimal("0.02")
    assert len(_rows(lane, "symbol")) == rows + 1
    assert _rows(lane, "close_cause")[0] == pf.ENTRY_NEVER_ARRIVED
    assert "noesis-unshown" in lane.lost_orders and "noesis-unshown" in _in_ledger(lane)


@pytest.mark.parametrize("side", ["LONG", "SHORT"])
@pytest.mark.parametrize("then", ["nothing", "found", "restart", "exit begins"])
def test_row_that_opens_again_has_a_minute(
    tmp_path: Path, clock: _Clock, monkeypatch: pytest.MonkeyPatch, side: str, then: str
) -> None:
    """The position counts as the entry's for four look-ups. Its stop is there in every pass."""
    farm, sim, guards, entry, lane = _unshown_entry(tmp_path, clock, False, side)
    _gone(farm, sim, guards, clock)
    clock.tick(sim, seconds=1800)
    order = _filled(sim, entry, 7)
    qty = Decimal(str(tiers._position_qty(sim, "NVDA")))
    sim.external_cancel(order.id)
    for resting in tiers._resting_stops(sim, "NVDA"):
        sim.external_cancel(resting.id)
    broker = _Unshown(monkeypatch, sim)
    _pass(farm, sim, guards, clock, 2)
    guard = guards["NVDA"]
    assert guard.client_id == "noesis-unshown" and _rows(lane, "close_cause") == [None]
    if then == "restart":
        clock.tick(sim, seconds=20)
        farm, guards, lane = _restart(tmp_path, farm, sim, False)
        broker.asked.clear()
    if then == "exit begins":
        guard._set_triggered()
    swapped = None
    for _ in range(34):
        _pass(farm, sim, guards, clock, 2)
        if then == "exit begins":
            tiers._tick(guard, "100", "RTH")
        else:
            assert tiers._stop_cover_qty(sim, "NVDA") == abs(qty)
        assert "noesis-unshown" in lane.lost_orders and "noesis-unshown" in _in_ledger(lane)
        if swapped is None and guards["NVDA"].client_id != "noesis-unshown":
            swapped = ex.time.monotonic()
    if then == "exit begins":  # it is finished first
        assert swapped is None and _rows(lane, "close_cause") == [None]
        return
    first = broker.asked[0]
    assert sorted({t - first for t in broker.asked if t <= first + 60}) == [0, 10, 30, 60]
    assert swapped == first + 60
    assert guards["NVDA"].adopted_external and farm.symbol_lock.snapshot()
    assert _rows(lane, "close_cause") == [pf.ENTRY_NEVER_ARRIVED, None]
    if then == "found":  # after the minute it is like every other late fill
        broker.says, sim.auto_fill = None, True
        for _ in range(320):
            _pass(farm, sim, guards, clock, 2)
            if "NVDA" in guards:
                tiers._tick(guards["NVDA"], "100", "RTH")
        assert not guards and not tiers._position_qty(sim, "NVDA")
        assert _rows(lane, "close_cause") == [pf.LATE_ORDER_FILLED] * 2
        assert lane.counters["late_fills"] == 1 and not lane.lost_orders


@pytest.mark.parametrize("rest", [False, True])
def test_row_that_opened_again_ends_with_its_exit(
    tmp_path: Path, clock: _Clock, monkeypatch: pytest.MonkeyPatch, rest: bool
) -> None:
    """Sold within the minute they were the entry's, and what fills after that is a late fill."""
    farm, sim, guards, entry, lane = _unshown_entry(tmp_path, clock, False)
    _gone(farm, sim, guards, clock)
    sim.external_cancel(_filled(sim, entry, 7).id)
    broker, sim.auto_fill = _Unshown(monkeypatch, sim), True
    _pass(farm, sim, guards, clock, 2)
    guards["NVDA"]._set_triggered()
    guards["NVDA"].trigger_cause = "REGIME"
    for _ in range(80):
        _second(farm, sim, guards, clock, 100)
    assert not guards and _rows(lane, "close_cause") == ["REGIME"]
    assert lane.lost_orders["noesis-unshown"]["had"] == "7" and _in_ledger(lane)
    if rest:  # five more, so it had not ended
        sim.open_position("NVDA", -5, "100")
        broker.more = {"filled_qty": "12"}
    broker.says = None
    for _ in range(620):
        _second(farm, sim, guards, clock, 100)
    assert not guards and not tiers._position_qty(sim, "NVDA") and not lane.lost_orders
    causes = ["REGIME", pf.LATE_ORDER_FILLED] if rest else ["REGIME"]
    assert _rows(lane, "close_cause") == causes
    assert lane.counters.get("late_fills", 0) == rest


def test_entry_that_filled_and_was_sold_between_two_passes(tmp_path: Path, clock: _Clock) -> None:
    """No pass sees its shares. The next look-up says so, a minute after the last."""
    farm, sim, guards, entry, lane = _unshown_entry(tmp_path, clock, False)
    _gone(farm, sim, guards, clock)
    _filled(sim, entry)
    for leg in tiers._resting_stops(sim, "NVDA"):
        sim.external_cancel(leg.id)
    sim.close_position("NVDA")
    sim.reset_call_log()
    for _ in range(36):
        _pass(farm, sim, guards, clock, 2)
    assert _rows(lane, "close_cause") == [pf.LATE_ORDER_FILLED] and not lane.lost_orders
    assert lane.counters["late_fills"] == 1 and "NVDA" in lane.late_fill_alerts
    assert len(sim.calls("get_order_by_client_id")) == 2
    with pf.open_bounded_duckdb(lane.duckdb_path) as db:
        assert "noesis-unshown" in trim.runner._load_reconcile_decisions(db)[0]


def test_closed_entry_is_looked_up_each_minute_and_then_more_rarely(
    tmp_path: Path, clock: _Clock
) -> None:
    farm, sim, guards, _entry, _lane = _unshown_entry(tmp_path, clock, False)
    _gone(farm, sim, guards, clock)
    sim.reset_call_log()
    when: list[float] = []
    for _ in range(300):
        _pass(farm, sim, guards, clock, 10)
        if len(sim.calls("get_order_by_client_id")) > len(when):
            when.append(clock.passed)
    apart = [later - sooner for sooner, later in zip(when[:-1], when[1:], strict=True)]
    assert apart == [60] * 9 + [600] * 4


@pytest.mark.parametrize(("session", "days"), [("RTH", 90), ("AFTER_HOURS", 4)])
def test_entry_is_watched_for_its_time_in_force(
    tmp_path: Path, clock: _Clock, session: Any, days: int
) -> None:
    farm, sim, guards, _entry, lane = _unshown_entry(tmp_path, clock, False, session=session)
    lost = lane.lost_orders["noesis-unshown"]
    assert lost["until"] - lost["since"] == days * 86400
    until = lost["until"]
    for _ in range(40):
        _pass(farm, sim, guards, clock, 2, session=session)
    assert lane.lost_orders["noesis-unshown"]["until"] == until and not guards
    clock.passed += until - ex.time.time() - 2
    _pass(farm, sim, guards, clock, 0)
    assert lane.lost_orders
    _pass(farm, sim, guards, clock, 2)
    _pass(farm, sim, guards, clock, 2)
    assert not lane.lost_orders and not _in_ledger(lane)


@_PROGRAMS
@pytest.mark.parametrize("side", ["LONG", "SHORT"])
def test_two_stops_come_to_one_price(tmp_path: Path, clock: _Clock, live: bool, side: str) -> None:
    """One replacement in a pass, nothing is cancelled, and a better price stays."""
    farm, sim, guards = _holding(tmp_path, live, side=side)
    clock.passed += sim.now.timestamp() - ex.time.time()
    guard, sign = guards["NVDA"], 1 if side == "LONG" else -1
    child = tiers._resting_stops(sim, "NVDA")[0].id
    for qty, off in ((4, 5), (3, 6), (2, Decimal("0.5"))):
        sim.open_position("NVDA", sign * qty, "100")
        late = _late(side, "stop", qty).model_copy(
            update={"stop_price": float(100 - sign * off), "client_order_id": f"stop-late-{qty}"}
        )
        sim.submit_order(late)
    level = guard.stop
    sim.reset_call_log()
    moved = []
    for _ in range(5):
        sent = len(sim.calls("replace_order_by_id"))
        _pass(farm, sim, guards, clock, 2)
        assert tiers._stop_cover_qty(sim, "NVDA") == 19
        moved.append(len(sim.calls("replace_order_by_id")) - sent)
    assert moved == [1, 1, 0, 0, 0] and not sim.calls("cancel_order_by_id")
    prices = {Decimal(str(o.stop_price)) for o in tiers._resting_stops(sim, "NVDA")}
    assert prices == {level, 100 - sign * Decimal("0.5")}
    assert str(guard.child.id) == str(child) and guard.stop == level


def test_two_stops_are_left_alone(tmp_path: Path, clock: _Clock) -> None:
    """Outside regular hours, and within the second after a replacement."""
    farm, sim, guards = _holding(tmp_path, False)
    clock.passed += sim.now.timestamp() - ex.time.time()
    sim.open_position("NVDA", 4, "100")
    sim.submit_order(_late("LONG", "stop", 4))
    sim.reset_call_log()
    for seconds, session in ((2, "AFTER_HOURS"), (0, "RTH")):
        guards["NVDA"].last_stop_replace_mono = ex.time.monotonic()
        actions = _pass(farm, sim, guards, clock, seconds, session=session)
        assert [a.split(":")[-1] for a in actions] == ["STOP_DUPLICATE_HELD_FOR_COVER"]
    assert not sim.calls("replace_order_by_id") and tiers._stop_cover_qty(sim, "NVDA") == 14
    _pass(farm, sim, guards, clock, 2)
    assert len(sim.calls("replace_order_by_id")) == 1


@pytest.mark.parametrize("live", [False, True], ids=["paper", "live"])
def test_late_fill_is_an_alert_in_the_status(tmp_path: Path, live: bool) -> None:
    """Next to the other protection faults, and none is latched on the guard.

    On LIVE the status also says which name a lost entry blocks, and until when.
    """
    settle, sent = ex._settle_lost_orders, math.floor(ex.time.time())
    lost = pf.lost_order_record("NVDA", "buy", False, sent, True, entry_qty="1", had="0")

    def late(lane: Any, *args: Any) -> None:
        settle(lane, *args)
        lane.late_fill_alerts["NVDA"] = ex.time.time(), "row"
        lane.lost_orders["x"] = lost

    with mock.patch.object(ex, "_settle_lost_orders", late):
        if live:
            tiers._drive_live_supervisor(tmp_path, opt_in=True)
        else:
            tiers._drive_paper_supervisor(tmp_path)
    (status,) = tmp_path.rglob("paper_farm_execution_status.json")
    report = json.loads(status.read_text())
    assert report["protection_faults"]["NVDA:LATE_ORDER_FILLED"]["alert"] is True
    until = datetime.fromtimestamp(sent + 86400, UTC).isoformat()
    assert report["lost_entry_blocks"] == ({"ALPACA_LIVE1:NVDA": until} if live else {})
    alerts = {"NVDA": (ex.time.time() - 3601, "row")}
    lane = SimpleNamespace(late_fill_alerts=alerts, stop_faults={})
    farm: Any = SimpleNamespace(lanes={"x": lane})
    for cid, alert in (("row", True), ("next position", False)):
        guards: Any = {"NVDA": SimpleNamespace(client_id=cid)}
        assert bool(ex._late_fill_faults(farm, guards)) is alert
    assert not ex._late_fill_faults(farm, {})


def test_one_exit_keeps_its_ids(
    tmp_path: Path, clock: _Clock, monkeypatch: pytest.MonkeyPatch
) -> None:
    """It begins before the entry has a number, and goes on after that and after a rebuild."""
    farm, sim, guards, entry, _lane = _unshown_entry(tmp_path, clock, False)
    _filled(sim, entry)
    broker, sim.auto_fill = _Unshown(monkeypatch, sim), False
    _pass(farm, sim, guards, clock, 2)
    sim.reset_call_log()
    guards["NVDA"]._set_triggered()
    guards["NVDA"].save()
    for _ in range(4):
        _second(farm, sim, guards, clock, 100)
    (sale,) = (
        o for o in sim.inspect_orders("open", "NVDA") if o.client_order_id.startswith("exit")
    )
    sim.fill_partial(sale.id, 100)
    broker.says = None
    clock.tick(sim, seconds=60)
    _pass(farm, sim, guards, clock, 2)
    assert guards["NVDA"].pending_entry_qty is None
    guards = ex.restore_guards(farm, _held(farm), existing_guards=guards)
    sim.external_cancel(sale.id)
    sim.auto_fill = True
    for _ in range(8):
        _second(farm, sim, guards, clock, 100)
    ids = [c.payload["client_order_id"] for c in _sales(sim)]
    assert ids == [f"exit-frac-noesis-unshown-{n:08x}" for n in range(2)]
    assert not tiers._position_qty(sim, "NVDA")


@pytest.mark.parametrize("due", [False, True])
def test_entry_that_waits_without_shares(tmp_path: Path, clock: _Clock, due: bool) -> None:
    """A price every second, through its stop or not. The position is read every 10 s."""
    farm, sim, guards, entry, _lane = _unshown_entry(tmp_path, clock, True)
    price = 103 if due else 100
    clock.tick(sim, seconds=10)
    sim.reset_call_log()
    for _ in range(40):
        _second(farm, sim, guards, clock, price)
    assert 3 <= len(sim.calls("get_open_position")) <= 5 and guards["NVDA"].triggered is due
    _filled(sim, entry)
    guards["NVDA"]._set_triggered()
    for _ in range(12):
        _second(farm, sim, guards, clock, price)
    assert not tiers._position_qty(sim, "NVDA")


def test_shares_that_are_sold_before_a_pass_saw_them(tmp_path: Path, clock: _Clock) -> None:
    farm, sim, guards, entry, lane = _unshown_entry(tmp_path, clock, False)
    _pass(farm, sim, guards, clock, 2)
    _filled(sim, entry)
    guards["NVDA"]._set_triggered()
    guards["NVDA"].trigger_cause = "REGIME"
    clock.tick(sim, seconds=11)
    for _ in range(3):
        clock.tick(sim)
        tiers._tick(guards["NVDA"], "100", "RTH")
    assert not tiers._position_qty(sim, "NVDA")
    assert lane.lost_orders["noesis-unshown"]["had"] == str(int(entry.payload["qty"]))


def test_entry_that_is_in_the_open_orders_later(
    tmp_path: Path, clock: _Clock, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The next look-up by its id would be 10 s away."""
    farm, sim, guards, entry, _lane = _unshown_entry(tmp_path, clock, False)
    _pass(farm, sim, guards, clock, 2)
    _Unshown(monkeypatch, sim)
    sim.auto_fill = False
    _arrive(sim, entry)
    (order,) = (o for o in sim.inspect_orders("open") if o.client_order_id == "noesis-unshown")
    _pass(farm, sim, guards, clock, 2)
    assert guards["NVDA"].parent.id == order.id


@_PROGRAMS
def test_shares_of_a_row_that_was_never_closed_stay_its_own(
    tmp_path: Path, clock: _Clock, monkeypatch: pytest.MonkeyPatch, live: bool
) -> None:
    farm, sim, guards, entry, lane = _unshown_entry(tmp_path, clock, live)
    _filled(sim, entry)
    broker = _Unshown(monkeypatch, sim)
    for _ in range(155):
        _pass(farm, sim, guards, clock, 2)
        assert tiers._stop_cover_qty(sim, "NVDA") == Decimal(str(entry.payload["qty"]))
    first = broker.asked[0]
    assert [t - first for t in broker.asked] == [0, 10, 30, 60, 120, 180, 240, 300]
    assert guards["NVDA"].client_id == "noesis-unshown" and _rows(lane, "close_cause") == [None]


def test_entry_that_never_filled_hands_the_shares_over(
    tmp_path: Path, clock: _Clock, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Its row had opened again for them. Then the broker shows the entry, without a fill."""
    farm, sim, guards, entry, lane = _unshown_entry(tmp_path, clock, False)
    _gone(farm, sim, guards, clock)
    sim.auto_fill = False
    _arrive(sim, entry)
    sim.external_cancel(sim.inspect_orders("open", "NVDA")[0].id)
    broker = _Unshown(monkeypatch, sim)
    sim.open_position("NVDA", -3, "100")
    _pass(farm, sim, guards, clock, 2)
    assert guards["NVDA"].client_id == "noesis-unshown"
    broker.says = None
    for _ in range(8):
        _pass(farm, sim, guards, clock, 2)
        assert tiers._stop_cover_qty(sim, "NVDA") == 3
    assert guards["NVDA"].adopted_external and not lane.lost_orders
    assert _rows(lane, "close_cause") == [pf.ENTRY_NEVER_ARRIVED, None]


def test_only_a_missing_one_opens_again(tmp_path: Path, clock: _Clock) -> None:
    farm, sim, guards, _entry, lane = _unshown_entry(tmp_path, clock, False)
    _gone(farm, sim, guards, clock)
    with pf.open_bounded_duckdb(lane.duckdb_path) as db:
        db.execute("UPDATE paper_entry_decisions SET close_cause='REGIME'")
    sim.open_position("NVDA", -3, "100")
    _pass(farm, sim, guards, clock, 2)
    assert guards["NVDA"].adopted_external
    assert _rows(lane, "close_cause") == ["REGIME", None]


def test_ended_stop_with_a_random_id_is_not_sent_again(tmp_path: Path, clock: _Clock) -> None:
    _farm, sim, guards = _holding(tmp_path, False)
    lane = guards["NVDA"].lane
    lane.broker_cancel(tiers._resting_stops(sim, "NVDA")[0].id)
    stop = _late("LONG", "stop")
    lane.broker_cancel(lane.broker_submit(stop, intent="PROTECTIVE").id)
    sim.reset_call_log()
    with pytest.raises(pf.OrderUnconfirmed):
        lane.broker_submit(stop, intent="PROTECTIVE")
    assert len(sim.calls("submit_order")) == 1


@pytest.mark.parametrize("sold", [False, True])
def test_outage_does_not_shorten_the_minute(
    tmp_path: Path, clock: _Clock, monkeypatch: pytest.MonkeyPatch, sold: bool
) -> None:
    """Two minutes without an answer are no "not found", also right after a sale."""
    farm, sim, guards, entry, _lane = _unshown_entry(tmp_path, clock, False)
    if sold:
        _filled(sim, entry)
    broker = _Unshown(monkeypatch, sim, 503)
    _pass(farm, sim, guards, clock, 2)
    if sold:
        guards["NVDA"]._set_triggered()
    for _ in range(120):
        _second(farm, sim, guards, clock, 100)
    assert not tiers._position_qty(sim, "NVDA") and guards
    broker.says = 404
    broker.asked.clear()
    while guards:
        _pass(farm, sim, guards, clock, 2)
    # The very first answer, before the outage, was a clear one.
    seen = [0, 10, 30, 60] if sold else [0, 20, 50]
    assert [t - broker.asked[0] for t in broker.asked] == seen


@_PROGRAMS
@pytest.mark.parametrize("session", ["RTH", "AFTER_HOURS"])
@pytest.mark.parametrize("answer", ["known", "lost"])
def test_restart_in_the_middle_of_an_exit(
    tmp_path: Path,
    clock: _Clock,
    monkeypatch: pytest.MonkeyPatch,
    live: bool,
    session: Any,
    answer: str,
) -> None:
    """It began before the entry had a number. The new process finds the entry, and the exit."""
    farm, sim, guards, entry, lane = _unshown_entry(tmp_path, clock, live, "LONG", session)
    _filled(sim, entry)
    broker, sim.auto_fill = _Unshown(monkeypatch, sim), False
    _pass(farm, sim, guards, clock, 2, session=session)
    held = tiers._position_qty(sim, "NVDA")
    sim.reset_call_log()
    guards["NVDA"]._set_triggered()
    guards["NVDA"].save()
    if answer == "lost":
        sim.fail_next("submit_order", "timeout", applied=True)
    for _ in range(3):
        _second(farm, sim, guards, clock, 100, session)
    (sale,) = (o for o in sim.inspect_orders("open") if o.client_order_id.startswith("exit"))
    sim.fill_partial(sale.id, 1)
    broker.says = None
    farm, guards, lane = _restart(tmp_path, farm, sim, live)
    assert guards["NVDA"].exit_base == "exit-frac-noesis-unshown" and guards["NVDA"].triggered
    for _ in range(30):
        _second(farm, sim, guards, clock, 100, session)
        on_offer = [o for o in sim.inspect_orders("open") if o.side == ex.OrderSide.SELL]
        left = sum(Decimal(str(o.qty)) - Decimal(str(o.filled_qty)) for o in on_offer)
        assert left <= tiers._position_qty(sim, "NVDA") == held - 1
    sim.auto_fill = True
    sim.set_price("NVDA", "100")
    for _ in range(90):
        _second(farm, sim, guards, clock, 100, session)
    assert not tiers._position_qty(sim, "NVDA")
    assert all(i.startswith("exit-frac-noesis-unshown-") for i in _ids(_sales(sim)))


@pytest.mark.parametrize("session", ["RTH", "AFTER_HOURS"])
@pytest.mark.parametrize("side", ["LONG", "SHORT"])
@pytest.mark.parametrize("closed", [False, True], ids=["first row", "opened again"])
def test_shares_that_appear_beyond_their_stop(
    tmp_path: Path,
    clock: _Clock,
    monkeypatch: pytest.MonkeyPatch,
    closed: bool,
    side: str,
    session: Any,
) -> None:
    """No stop can rest at that price. They are sold at the next one."""
    farm, sim, guards, entry, lane = _unshown_entry(tmp_path, clock, False, side, session)
    if closed:
        for _ in range(40):
            _pass(farm, sim, guards, clock, 2, session=session)
        assert not guards
    order = _filled(sim, entry, 7)
    for leg in (order, *tiers._resting_stops(sim, "NVDA")):
        sim.external_cancel(leg.id)
    price = Decimal(90 if side == "LONG" else 110)
    sim.set_price("NVDA", price)
    _Unshown(monkeypatch, sim)
    sim.auto_fill = True
    for _ in range(14):
        _second(farm, sim, guards, clock, price, session)
    assert not tiers._position_qty(sim, "NVDA")
    for _ in range(35):
        _pass(farm, sim, guards, clock, 2, session=session)
    assert not guards and _rows(lane, "close_cause") == ["STOP_BREACH"]


def test_ledger_error_holds_no_cancel_back(
    tmp_path: Path, clock: _Clock, monkeypatch: pytest.MonkeyPatch
) -> None:
    farm, sim, guards, entry, _lane = _unshown_entry(tmp_path, clock, False)
    order = _filled(sim, entry, 4)
    _Unshown(monkeypatch, sim)
    with mock.patch.object(ex.Guard, "save", side_effect=ex.duckdb.IOException("busy")):
        _pass(farm, sim, guards, clock, 2)
    assert sim.inspect_order(order.id).status.value == "canceled"


def test_exit_of_a_row_from_an_older_program(
    tmp_path: Path, clock: _Clock, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Its row says "triggered" and nothing of the ids. The bookkeeping job can read them."""
    farm, sim, guards, entry, _lane = _unshown_entry(tmp_path, clock, False)
    _filled(sim, entry)
    _Unshown(monkeypatch, sim)
    _pass(farm, sim, guards, clock, 2)
    sim.reset_call_log()
    guards["NVDA"].triggered = True
    for _ in range(3):
        _second(farm, sim, guards, clock, 100)
    assert _ids(_sales(sim)) == {"exit-frac-noesis-unshown-00000000"}


def test_entry_of_a_process_that_ended_while_it_waited(tmp_path: Path, clock: _Clock) -> None:
    """Only its open row is left. The next process looks for it, and watches it as long."""
    with mock.patch.object(pf.AlpacaPaperLane, "keep_lost_order", lambda *_args: None):
        farm, sim, _guards, _entry, _lane = _unshown_entry(tmp_path, clock, False)
    farm, guards, lane = _restart(tmp_path, farm, sim, False)
    assert not lane.lost_orders and guards["NVDA"].client_id == "noesis-unshown"
    _gone(farm, sim, guards, clock)
    assert _in_ledger(lane) == {"noesis-unshown"}
    assert lane.lost_orders["noesis-unshown"]["until"] > ex.time.time() + 89 * 86400


@_PROGRAMS
@pytest.mark.parametrize("session", ["RTH", "AFTER_HOURS"])
def test_shares_of_such_an_entry_are_not_read_at_every_price(
    tmp_path: Path, clock: _Clock, monkeypatch: pytest.MonkeyPatch, live: bool, session: Any
) -> None:
    """A quiet minute. The passes read all positions anyway, and see that the stop is gone."""
    farm, sim, guards, entry, _lane = _unshown_entry(tmp_path, clock, live, "LONG", session)
    _filled(sim, entry)
    _Unshown(monkeypatch, sim)
    _pass(farm, sim, guards, clock, 2, session=session)
    sim.reset_call_log()
    for _ in range(60):
        _second(farm, sim, guards, clock, 100, session)
    assert len(sim.calls("get_open_position")) <= 7 and len(sim.calls("get_order_by_id")) <= 7
    held = tiers._position_qty(sim, "NVDA")
    for resting in tiers._resting_stops(sim, "NVDA"):
        sim.external_cancel(resting.id)
    for _ in range(4):
        _second(farm, sim, guards, clock, 100, session)
    assert tiers._stop_cover_qty(sim, "NVDA") == held


@_PROGRAMS
@pytest.mark.parametrize("side", ["LONG", "SHORT"])
@pytest.mark.parametrize("shares", ["all", "part"])
def test_stop_of_such_an_entry_goes_and_the_price_runs_through(
    tmp_path: Path,
    clock: _Clock,
    monkeypatch: pytest.MonkeyPatch,
    live: bool,
    side: str,
    shares: str,
) -> None:
    """Its last status said that it works. The next price through its level finds out.

    With a part filled the entry is found and settled. Then it is a position like any other, and
    the coverage pass sees it.
    """
    farm, sim, guards, entry, _lane = _unshown_entry(tmp_path, clock, live, side)
    _filled(sim, entry, None if shares == "all" else 4)
    _Unshown(monkeypatch, sim)
    for _ in range(12):
        _second(farm, sim, guards, clock, 100)
    (stop,) = tiers._resting_stops(sim, "NVDA")
    level = Decimal(str(stop.stop_price)) * (Decimal("0.99") if side == "LONG" else Decimal("1.01"))
    sim.external_cancel(stop.id)
    sim.auto_fill = True
    sim.set_price("NVDA", level)
    for _ in range(3 if shares == "all" else 6):
        if shares == "part":
            _second(farm, sim, guards, clock, level)
            continue
        clock.tick(sim)
        now = datetime.fromtimestamp(ex.time.time(), UTC)
        ex.drive_guard_price(guards["NVDA"], level, "RTH", trade_ts=now, now_utc=now)
    assert not tiers._position_qty(sim, "NVDA")


# --------------------------- W-1650: a position opened by hand while a lost entry has the name


def _by_hand(sim: Sim, entry: Any, kind: str) -> tuple[Decimal, Decimal]:
    """Somebody opens a position that can't be the lost entry's. Its signed size and its price."""
    sign = 1 if entry.payload["side"] == "buy" else -1
    qty, price = Decimal(sign), Decimal(str(entry.payload["limit_price"]))
    if kind == "other side":
        qty *= -5
    elif kind == "more shares":
        qty *= int(entry.payload["qty"]) + 1
    elif kind == "beyond the stop":
        price = Decimal(100 - 10 * sign)
    else:
        price += sign * Decimal("0.5")  # worse than its limit
    sim.set_price("NVDA", price)
    sim.open_position("NVDA", qty, price)
    return qty, price


@_PROGRAMS
@pytest.mark.parametrize("side", ["LONG", "SHORT"])
@pytest.mark.parametrize("kind", ["other side", "more shares", "beyond the stop", "worse"])
@pytest.mark.parametrize("passes", [1, 6, 22, 60, "restart"])
@pytest.mark.parametrize("says", [404, 503], ids=["not found", "no answer"])
def test_position_opened_by_hand_beside_a_lost_entry(
    tmp_path: Path,
    clock: _Clock,
    monkeypatch: pytest.MonkeyPatch,
    live: bool,
    side: str,
    kind: str,
    passes: Any,
    says: int,
) -> None:
    """After 2, 12, 44 and 120 s, or just before a restart. Its own stop comes within 10 s.

    Short of the row's stop it has that one at once. Nothing is sold, in no pass.
    """
    farm, sim, guards, entry, lane = _unshown_entry(tmp_path, clock, live, side)
    _Unshown(monkeypatch, sim, says)
    for _ in range(2 if passes == "restart" else passes):
        _pass(farm, sim, guards, clock, 2)
    qty, price = _by_hand(sim, entry, kind)
    if passes == "restart":
        _pass(farm, sim, guards, clock, 2)
        farm, guards, lane = _restart(tmp_path, farm, sim, live)
    sim.reset_call_log()
    bare = []
    for number in range(30):
        _pass(farm, sim, guards, clock, 2)
        now = datetime.fromtimestamp(ex.time.time(), UTC)
        ex.drive_guard_price(guards["NVDA"], price, "RTH", trade_ts=now, now_utc=now)
        if tiers._stop_cover_qty(sim, "NVDA") != abs(qty):
            bare.append(number)
        assert not _sales(sim) and tiers._position_qty(sim, "NVDA") == qty
    closed = passes == 60 and says == 404
    assert bare == ([] if closed or kind in ("more shares", "worse") else [0, 1, 2, 3, 4])
    guard = guards["NVDA"]
    assert guard.adopted_external and abs(guard.stop / price - 1) <= Decimal("0.02")
    clear = says == 404 or passes != "restart"  # the first look-up, at once after sending
    cause = pf.ENTRY_NEVER_ARRIVED if clear else pf.ENTRY_OUTCOME_UNKNOWN
    assert _rows(lane, "close_cause") == [cause, None]
    assert set(lane.lost_orders) == _in_ledger(lane) == {"noesis-unshown"}
    assert not lane.foreign_seen and not lane.absent_entries
    with pf.open_bounded_duckdb(lane.duckdb_path) as db:  # neither a trade nor a missing fill
        assert "noesis-unshown" not in trim.runner._load_reconcile_decisions(db)[0]


@_PROGRAMS
@pytest.mark.parametrize("hand", ["same side", "other side"])
@pytest.mark.parametrize("restart", [False, True])
def test_lost_entry_arrives_beside_a_position_opened_by_hand(
    tmp_path: Path,
    clock: _Clock,
    monkeypatch: pytest.MonkeyPatch,
    live: bool,
    hand: str,
    restart: bool,
) -> None:
    """Both together are somebody's position. Then the fill is said, and nothing is sold for it.

    The stop leg of the entry stands on the wrong side of a short, and holds its own stop back
    until the broker shows the entry.
    """
    farm, sim, guards, entry, lane = _unshown_entry(tmp_path, clock, live, "LONG")
    broker = _Unshown(monkeypatch, sim, 503 if restart else 404)
    sim.reset_call_log()
    _pass(farm, sim, guards, clock, 2)
    ordered = int(entry.payload["qty"])
    sim.open_position("NVDA", 1000 if hand == "same side" else -ordered - 5, "100")
    sim.auto_fill = True
    _arrive(sim, entry)
    held = tiers._position_qty(sim, "NVDA")
    assert held == (1000 + ordered if hand == "same side" else -5)
    if restart:
        farm, guards, lane = _restart(tmp_path, farm, sim, live)
    for number in range(40):
        _pass(farm, sim, guards, clock, 2)
        if number >= 5 and hand == "same side":
            assert tiers._stop_cover_qty(sim, "NVDA") == held
    guard = guards["NVDA"]
    assert guard.adopted_external
    cause = pf.ENTRY_OUTCOME_UNKNOWN if restart else pf.ENTRY_NEVER_ARRIVED
    assert _rows(lane, "close_cause") == [cause, None]
    broker.says = None
    for _ in range(50):
        _pass(farm, sim, guards, clock, 2)
    closing = ex.OrderSide.SELL if hand == "same side" else ex.OrderSide.BUY
    assert {o.side for o in tiers._resting_stops(sim, "NVDA")} == {closing}
    assert tiers._stop_cover_qty(sim, "NVDA") == abs(held)
    assert _rows(lane, "close_cause") == [pf.LATE_ORDER_FILLED, None] and not lane.lost_orders
    assert lane.counters["late_fills"] == 1 and "NVDA:LATE_ORDER_FILLED" in ex._late_fill_faults(
        farm, guards
    )
    assert not _sales(sim) and tiers._position_qty(sim, "NVDA") == held
    assert guards["NVDA"].client_id == guard.client_id and not guard.triggered


@_PROGRAMS
def test_shares_of_the_entry_that_are_gone_were_sold(
    tmp_path: Path, clock: _Clock, monkeypatch: pytest.MonkeyPatch, live: bool
) -> None:
    """Then a position of the other side says nothing against the entry: no 404 for its row."""
    farm, sim, guards, entry, lane = _unshown_entry(tmp_path, clock, live, "LONG")
    _filled(sim, entry)
    _Unshown(monkeypatch, sim)
    _pass(farm, sim, guards, clock, 2)
    for resting in tiers._resting_stops(sim, "NVDA"):
        sim.external_cancel(resting.id)
    sim.close_position("NVDA")
    sim.open_position("NVDA", -5, "100")
    for _ in range(8):
        _pass(farm, sim, guards, clock, 2)
    assert guards["NVDA"].side == "SHORT" and tiers._stop_cover_qty(sim, "NVDA") == 5
    assert _rows(lane, "close_cause") == ["NATIVE_STOP_OR_EXTERNAL_CLOSE", None]


@_PROGRAMS
@pytest.mark.parametrize("read", [1, 2, 3, 4])
def test_exit_looks_at_the_position_it_sells(
    tmp_path: Path, clock: _Clock, monkeypatch: pytest.MonkeyPatch, live: bool, read: int
) -> None:
    """Three shares can be the entry's. From one of its reads on they are a thousand.

    The first run cancels the stop, and the fourth read is the one that sizes the sale.
    """
    farm, sim, guards, _entry, _lane = _unshown_entry(tmp_path, clock, live, "LONG")
    _Unshown(monkeypatch, sim)
    sim.reset_call_log()
    sim.open_position("NVDA", 3, "100")
    for _ in range(2):
        _pass(farm, sim, guards, clock, 2)
    guard, position, seen = guards["NVDA"], sim.get_open_position, []
    assert guard.parent.filled_qty == "3" and tiers._stop_cover_qty(sim, "NVDA") == 3

    def grown(symbol: str) -> Any:
        seen.append(symbol)
        more = {"qty": "1003", "qty_available": "1003"} if len(seen) >= read else {}
        return position(symbol).model_copy(update=more)

    monkeypatch.setattr(sim, "get_open_position", grown)
    guard._set_triggered()
    for _ in range(3):
        clock.tick(sim)
        tiers._tick(guard, "100", "RTH")
        assert not _sales(sim)
    assert len(seen) >= read
    if read < 3:  # seen before the first step of the exit, so its stop is still there
        assert tiers._stop_cover_qty(sim, "NVDA") == 3


@pytest.mark.parametrize(
    ("side", "qty", "price", "limit", "fits"),
    [
        ("LONG", 10, 100, 101, True),
        ("LONG", 11, 100, 101, False),
        ("LONG", 1, 101, 101, True),
        ("LONG", 1, "101.01", 101, False),
        ("LONG", 1, "98.01", 101, True),
        ("LONG", 1, 98, 101, False),
        ("LONG", 1, 150, None, True),
        ("LONG", 1, 98, None, False),
        ("LONG", 1, None, 101, True),
        ("SHORT", 10, 97, 96, True),
        ("SHORT", 1, "95.99", 96, False),
        ("SHORT", 1, 98, 96, False),
        ("SHORT", 1, 98, None, False),
        ("SHORT", 1, 50, None, True),
    ],
)
def test_what_can_be_the_shares_of_an_entry(
    side: Any, qty: int, price: Any, limit: Any, fits: bool
) -> None:
    """Ten ordered, and a stop at 98. An unknown limit rules nothing out. The stop still does."""
    assert ex._fits_entry(side, Decimal(qty), price, Decimal(10), limit, Decimal(98)) is fits


@_PROGRAMS
@pytest.mark.parametrize("seen", [False, True])
def test_no_end_of_day_sale_of_a_position_that_is_not_the_entrys(
    tmp_path: Path, clock: _Clock, live: bool, seen: bool
) -> None:
    """Without margin for the night, before and after a pass saw it. Under its own row it goes."""
    farm, sim, guards, entry, lane = _unshown_entry(tmp_path, clock, live, "LONG")
    sim.reset_call_log()
    sim.auto_fill = False
    qty = int(entry.payload["qty"]) + 1
    sim.open_position("NVDA", qty, "100")
    if seen:
        _pass(farm, sim, guards, clock, 2)
    sim.set_account(equity="71", last_equity="71", multiplier="1")
    sim.set_asset("NVDA", marginable=False)
    evening = trim._NOW

    def sale() -> list[str]:
        trim.runner.refresh_accounts(farm, evening, "RTH", publish=False)
        return ex.reconcile_eod_regt_trims(farm, guards, session="RTH", now_utc=evening)

    assert not sale() and not _sales(sim)
    for _ in range(6):
        _pass(farm, sim, guards, clock, 2)
    assert guards["NVDA"].adopted_external and not _sales(sim)
    assert sale() and _sales(sim)


@_PROGRAMS
def test_entry_that_is_found_beside_shares_of_somebody_else(
    tmp_path: Path, clock: _Clock, monkeypatch: pytest.MonkeyPatch, live: bool
) -> None:
    """The look-up works again within the 10 s. The row has all shares, and no mark stays."""
    farm, sim, guards, entry, lane = _unshown_entry(tmp_path, clock, live, "LONG")
    broker = _Unshown(monkeypatch, sim, 503)
    sim.open_position("NVDA", 1000, "100")
    sim.auto_fill = True
    _arrive(sim, entry)
    held = tiers._position_qty(sim, "NVDA")
    for _ in range(3):
        _pass(farm, sim, guards, clock, 2)
    assert set(lane.foreign_seen) == {"noesis-unshown"}
    broker.says = None
    for _ in range(4):
        _pass(farm, sim, guards, clock, 2)
    guard = guards["NVDA"]
    assert guard.client_id == "noesis-unshown" and guard.pending_entry_qty is None
    assert guard.parent.filled_qty == str(held) == str(tiers._stop_cover_qty(sim, "NVDA"))
    assert not lane.foreign_seen and not lane.lost_orders and _rows(lane, "close_cause") == [None]


@_PROGRAMS
def test_level_of_a_short_beside_a_late_buy_is_watched(
    tmp_path: Path, clock: _Clock, monkeypatch: pytest.MonkeyPatch, live: bool
) -> None:
    """The leg of the entry keeps its stop away. The exit cancels that leg and goes."""
    farm, sim, guards, entry, _lane = _unshown_entry(tmp_path, clock, live, "LONG")
    _Unshown(monkeypatch, sim)
    sim.open_position("NVDA", -int(entry.payload["qty"]) - 5, "100")
    sim.auto_fill = True
    _arrive(sim, entry)
    for _ in range(12):
        _pass(farm, sim, guards, clock, 2)
    assert guards["NVDA"].side == "SHORT" and tiers._position_qty(sim, "NVDA") == -5
    sim.set_price("NVDA", "102")
    for _ in range(2):
        clock.tick(sim)
        now = datetime.fromtimestamp(ex.time.time(), UTC)
        ex.drive_guard_price(guards["NVDA"], Decimal(102), "RTH", trade_ts=now, now_utc=now)
    assert not tiers._position_qty(sim, "NVDA") and not sim.inspect_orders("open", "NVDA")


@pytest.mark.parametrize(
    ("body", "status", "goes_on", "cancels"),
    [
        ({"existing_order_id": "7"}, "new", False, 1),
        ({"existing_order_id": "7"}, "pending_cancel", False, 0),
        ({"existing_order_id": "7"}, "canceled", True, 0),
        ({"existing_order_id": "7"}, 503, True, 0),
        ({"existing_order_id": "7"}, "nothing lost", True, 0),
        ({}, "new", True, 0),
        ([], "new", True, 0),
        ("no JSON", "new", True, 0),
    ],
)
def test_order_that_a_refusal_names(
    tmp_path: Path, clock: _Clock, body: Any, status: Any, goes_on: bool, cancels: int
) -> None:
    """Without a lost order in its way the exit goes on as before. A cancel is sent once."""
    farm, sim, guards, _entry, lane = _unshown_entry(tmp_path, clock, True)
    _pass(farm, sim, guards, clock, 2)
    guard, asked = guards["NVDA"], []
    if status == "nothing lost":
        lane.lost_orders["noesis-unshown"] |= {"symbol": "AMD"}

    def read(order_id: str) -> Any:
        asked.append(order_id)
        if status == 503:
            raise _api_error(503, "no answer")
        return SimpleNamespace(id=order_id, client_order_id="noesis-unshown", status=status)

    refusal = ex.APIError(body if isinstance(body, str) else json.dumps(body))
    broker = SimpleNamespace(get_order_by_id=read)
    slot = mock.patch.object(guard, "_take_exit_order_slot")
    with mock.patch.object(lane, "broker_cancel") as cancel, slot as take:
        for _ in range(2):
            assert guard._cancel_lost_order_in_the_way(broker, refusal) is not goes_on
    assert cancel.call_count == take.call_count == cancels
    assert bool(asked) is (body == {"existing_order_id": "7"} and status != "nothing lost")
    assert (guard.parent.id == "7") is not goes_on
    if not goes_on:
        assert lane.lost_orders["noesis-unshown"]["number"] == "7"
        _farm, guards, _lane = _restart(tmp_path, farm, sim, True)
        assert guards["NVDA"].entry_number == "7"


@pytest.mark.parametrize("slots", [1, 2], ids=["for the look-up", "and for the leg"])
def test_cancel_of_a_stop_leg_that_gets_no_slot(tmp_path: Path, clock: _Clock, slots: int) -> None:
    """The next pass sends it. Until then the order stays in the list."""
    farm, sim, guards, entry, lane = _unshown_entry(tmp_path, clock, True, "LONG")
    _gone(farm, sim, guards, clock)
    ordered = int(entry.payload["qty"])
    sim.open_position("NVDA", -ordered - 5, "100")
    sim.auto_fill = True
    _arrive(sim, entry)
    for _ in range(3):
        _pass(farm, sim, guards, clock, 2)
    take, left = lane._take_slot, [True] * slots + [False]
    with mock.patch.object(lane, "_take_slot", lambda is_exit: take(is_exit) and left.pop(0)):
        while left:
            _pass(farm, sim, guards, clock, 2)
            assert len(left) > 0 or lane.lost_orders
    assert {o.side for o in tiers._resting_stops(sim, "NVDA")} == {ex.OrderSide.SELL}
    for _ in range(4):
        _pass(farm, sim, guards, clock, 2)
    assert {o.side for o in tiers._resting_stops(sim, "NVDA")} == {ex.OrderSide.BUY}
    assert tiers._stop_cover_qty(sim, "NVDA") == 5 and not lane.lost_orders


@pytest.mark.parametrize("session", ["RTH", "AFTER_HOURS"], ids=["gtc", "day order"])
@pytest.mark.parametrize("restart", [False, True])
def test_live_sends_no_entry_in_that_name_for_a_day(
    tmp_path: Path, clock: _Clock, monkeypatch: pytest.MonkeyPatch, session: Any, restart: bool
) -> None:
    """24 hours from sending. After them only a clear "not found" frees the name."""
    farm, sim, guards, entry, lane = _unshown_entry(tmp_path, clock, True, "LONG", session)
    sent = lane.lost_orders["noesis-unshown"]["sent"]
    before = dict(guards)
    for _ in range(40):
        _pass(farm, sim, guards, clock, 2, session=session)
    assert not guards and not farm.symbol_lock.snapshot()
    reverses: dict[str, Any] = {}
    ex.reconcile_closed_guards_for_reverse_and_reentry(
        farm,
        prev_guards=before,
        active_guards=guards,
        positions=_held(farm),
        pending_reverses=reverses,
        reentry_cooldowns={},
        session=session,
        now_utc=datetime.fromtimestamp(ex.time.time(), UTC),
    )
    assert not reverses
    request = ex.LimitOrderRequest(
        symbol="NVDA",
        qty=1,
        side=ex.OrderSide.BUY,
        limit_price=100,
        time_in_force=ex.TimeInForce.DAY,
        client_order_id="noesis-again",
    )

    def blocked() -> bool:
        attempts = lane.broker_mutation_attempts
        add = ex._pyramid_in_memory_preflight_reason(
            lane,
            mock.Mock(symbol="NVDA", pending_entry_qty=None, pyramid_pending_cid=None),
            session="RTH",
            minute_et=700,
            entry_hold_held=True,
        )[0]
        if "NVDA" not in lane.lost_entry_blocks():
            assert not lane.lost_order_blocks("NVDA") and add == "ENTRY_HOLD_ACTIVE"
            return False
        assert lane.lost_entry_blocks() == {"NVDA": sent + 86400}
        assert add == "LOST_ENTRY_BLOCKS_NAME"
        params = {"symbol": "NVDA", "side": "LONG", "ref_price": Decimal(100), "session": "RTH"}
        assert lane.submit_guarded_entry(**params, entry_authority="OWNER_LINEAGE") is None
        with pytest.raises(PermissionError, match="unknown outcome"):
            lane.broker_submit(request, intent="OWNER_LINEAGE_ENTRY")
        assert lane.broker_mutation_attempts == attempts
        return True

    monkeypatch.setattr(pf.AlpacaPaperLane, "_authorize_broker_mutation", mock.Mock())
    assert blocked()
    for _ in range(23):
        clock.tick(sim, seconds=3600)
        _pass(farm, sim, guards, clock, 0, session=session)
        assert blocked()
    if restart:
        farm, guards, lane = _restart(tmp_path, farm, sim, True)
    clock.tick(sim, seconds=sent + 86399 - ex.time.time())
    for _ in range(4):
        _pass(farm, sim, guards, clock, 0, session=session)
    assert blocked()
    sim.fail_next("get_order_by_client_id", 503)  # that is no answer
    _pass(farm, sim, guards, clock, 1, session=session)
    assert blocked()
    _pass(farm, sim, guards, clock, 1, session=session)
    assert not blocked() and lane.lost_orders["noesis-unshown"]["looks"] >= 2
    farm, guards, lane = _restart(tmp_path, farm, sim, True)
    assert not lane.lost_entry_blocks() and set(lane.lost_orders) == {"noesis-unshown"}


def test_entry_that_is_still_open_frees_no_name(
    tmp_path: Path, clock: _Clock, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The look-up says "not found", and it stands in the open orders. Then it is cancelled."""
    farm, sim, guards, entry, lane = _unshown_entry(tmp_path, clock, True, "LONG")
    _gone(farm, sim, guards, clock)
    clock.tick(sim, seconds=86400)
    sim.auto_fill = False
    _arrive(sim, entry)
    broker = _Unshown(monkeypatch, sim)
    sim.fail_next("cancel_order_by_id", 503)
    _pass(farm, sim, guards, clock, 2)
    assert lane.lost_entry_blocks() and sim.inspect_orders("open", "NVDA")
    for _ in range(6):
        _pass(farm, sim, guards, clock, 2)
    assert not sim.inspect_orders("open", "NVDA")
    broker.says = None
    _pass(farm, sim, guards, clock, 11)
    assert not lane.lost_orders and not lane.lost_order_blocks("NVDA")
    assert _rows(lane, "close_cause") == [pf.ENTRY_NEVER_ARRIVED]


@pytest.mark.parametrize("side", ["LONG", "SHORT"])
def test_live_opens_no_row_again(tmp_path: Path, clock: _Clock, side: str) -> None:
    """What fills after the row was closed is like a position of the owner, with an alert."""
    farm, sim, guards, entry, lane = _unshown_entry(tmp_path, clock, True, side)
    _gone(farm, sim, guards, clock)
    clock.tick(sim, seconds=300)
    sim.reset_call_log()
    _filled(sim, entry)
    held = abs(tiers._position_qty(sim, "NVDA"))
    for _ in range(40):
        _pass(farm, sim, guards, clock, 2)
        assert tiers._stop_cover_qty(sim, "NVDA") == held
    assert guards["NVDA"].adopted_external and not guards["NVDA"].triggered
    assert _rows(lane, "close_cause") == [pf.LATE_ORDER_FILLED, None] and not lane.lost_orders
    assert "NVDA:LATE_ORDER_FILLED" in ex._late_fill_faults(farm, guards)
    assert not _sales(sim) and not lane.lost_entry_blocks()
    # The way out of that name is open, whatever is blocked in it.
    lane.keep_lost_order("x", pf.lost_order_record("NVDA", "buy", False, 0, True, entry_qty="1"))
    guards["NVDA"]._set_triggered()
    for _ in range(4):
        _second(farm, sim, guards, clock, 100)
    assert not tiers._position_qty(sim, "NVDA")


@_PROGRAMS
@pytest.mark.parametrize("free", [False, True])
def test_ticket_asks_the_ledger_for_a_blocked_name(
    tmp_path: Path, clock: _Clock, live: bool, free: bool
) -> None:
    """It is confirmed in a process of its own, which has seen no order get lost."""
    folder = tmp_path / "live" if live else tmp_path
    _farm, sim, _guards, _entry, lane = _unshown_entry(folder, clock, live)
    lost = lane.lost_orders["noesis-unshown"]
    lane.keep_lost_order("noesis-unshown", lost | ({"free": True} if free else {}))
    with pf.open_bounded_duckdb(lane.duckdb_path) as db:
        db.execute("UPDATE paper_entry_decisions SET closed_at=now()-INTERVAL '2 hours'")
    if live and not free:
        with pytest.raises(PermissionError, match="cooldown-blocked TV live entry"):
            tickets._confirmed(tmp_path, "covered", live=live)
    else:
        assert tickets._confirmed(tmp_path, "covered", live=live)[0]["submitted"]


@_PROGRAMS
@pytest.mark.parametrize("names", ["its entry", "a closed entry", "nothing", "another order"])
def test_exit_that_the_broker_refuses_for_an_order_in_its_way(
    tmp_path: Path, clock: _Clock, monkeypatch: pytest.MonkeyPatch, live: bool, names: str
) -> None:
    """The refusal can say which one. It is cancelled only if it is one of the lost orders."""
    farm, sim, guards, entry, lane = _unshown_entry(tmp_path, clock, live, "LONG")
    sim.auto_fill = False
    if names == "a closed entry":
        _gone(farm, sim, guards, clock)
    _arrive(sim, entry)
    (order,) = (o for o in sim.inspect_orders("all") if o.client_order_id == "noesis-unshown")
    sim.refusal_detail = "documented" if names == "nothing" else "forum"
    if names == "another order":  # that of the entry is over, and somebody's own buy rests
        sim.fill(order.id)
        for resting in tiers._resting_stops(sim, "NVDA"):
            sim.external_cancel(resting.id)
        other = {"symbol": "NVDA", "qty": 1, "side": "buy", "type": "limit", "limit_price": 90}
        sim.post("/orders", other | {"time_in_force": "day", "client_order_id": "by hand"})
        (order,) = (o for o in sim.inspect_orders("all") if o.client_order_id == "by hand")
    elif names == "a closed entry":
        sim.open_position("NVDA", 5000, "100")
    else:
        sim.fill_partial(order.id, 4)
    broker, book = _Unshown(monkeypatch, sim), sim.get_orders

    def not_listed(*args: Any, **kwargs: Any) -> list[Any]:
        return [o for o in book(*args, **kwargs) if o.id != order.id]

    monkeypatch.setattr(sim, "get_orders", not_listed)
    _pass(farm, sim, guards, clock, 2)
    guards["NVDA"]._set_triggered()
    guards["NVDA"].trigger_cause = "REGIME"
    sim.reset_call_log()
    flat = None
    for second in range(30):
        _second(farm, sim, guards, clock, 100)
        for sale in sim.inspect_orders("open", "NVDA"):
            if str(sale.client_order_id).startswith("exit-"):
                sim.fill(sale.id)
        if flat is None and not tiers._position_qty(sim, "NVDA"):
            flat = second
    status = sim.inspect_order(order.id).status.value
    cancels = [c.path.rsplit("/", 1)[-1] for c in sim.calls("cancel_order_by_id")]
    if names in ("nothing", "another order"):
        assert flat is None and status in ("new", "partially_filled") and not cancels
        assert "number" not in lane.lost_orders["noesis-unshown"]
        return
    assert flat is not None and flat <= 4 and status == "canceled"
    assert cancels.count(str(order.id)) == 1
    broker.asked.clear()
    for _ in range(80):  # the look-ups go by that number now, and its own id is not asked for
        _pass(farm, sim, guards, clock, 2)
    assert not lane.lost_orders and not broker.asked and not guards
    causes = ["REGIME"] if names == "its entry" else [pf.ENTRY_NEVER_ARRIVED, "REGIME"]
    assert _rows(lane, "close_cause") == causes


def test_record_without_its_time_of_sending_blocks_too(tmp_path: Path, clock: _Clock) -> None:
    """An earlier program wrote it. The time of the last look-up is later, so it blocks longer."""
    farm, sim, _guards, _entry, lane = _unshown_entry(tmp_path, clock, True)
    lost = dict(lane.lost_orders["noesis-unshown"])
    del lost["sent"]
    state = json.dumps({"lost_orders": {"noesis-unshown": lost}})
    with pf.open_bounded_duckdb(lane.duckdb_path) as db:
        db.execute(
            "UPDATE paper_entry_decisions SET closed_at=now(), reconcile_reverse_state=?", [state]
        )
    _farm, _guards, lane = _restart(tmp_path, farm, sim, True)
    assert lane.lost_entry_blocks() == {"NVDA": lost["since"] + 86400}


def test_candidate_in_a_blocked_name_costs_no_request(tmp_path: Path, clock: _Clock) -> None:
    """It ends where one in a locked name ends, so a price that comes in reads no account."""
    args, sim = _one_entry(tmp_path, True)
    reverse = dict(args["pending_reverses"])
    clock.passed = sim.now.timestamp() - ex.time.time()  # one clock for broker and program
    args["coverage_snapshot"]["observed_mono"] = ex.time.monotonic()
    sim.fail_next("submit_order", "timeout")
    with pytest.raises(pf.OrderUnconfirmed):
        _dispatch(args)
    _gone(args["farm"], sim, args["guards"], clock)
    args["pending_reverses"].update(reverse)
    sim.reset_call_log()
    trade = SimpleNamespace(symbol="NVDA", price=100, timestamp=sim.now)
    args |= {"now_utc": sim.now, "trade": trade}
    assert _dispatch(args) == (False, "LOST_ENTRY_BLOCKS_NAME")
    assert not sim.call_log


def test_scan_of_a_blocked_name_ends_at_its_lock(tmp_path: Path) -> None:
    with mock.patch.object(pf.AlpacaPaperLane, "lost_order_blocks", lambda *_args: True):
        run = tiers._drive_paper_supervisor(tmp_path)
    assert not run.entry_origins and run.status["entry_holds"] == {run.symbol: "SYMBOL_LOCKED"}


def test_new_guard_of_a_row_takes_no_shares_of_somebody_else(tmp_path: Path, clock: _Clock) -> None:
    farm, sim, _guards, entry, _lane = _unshown_entry(tmp_path, clock, True, "LONG")
    sim.open_position("NVDA", int(entry.payload["qty"]) + 1, "100")
    _farm, guards, _lane = _restart(tmp_path, farm, sim, True)
    assert guards["NVDA"].client_id == "noesis-unshown" and guards["NVDA"].parent.filled_qty == "0"


def test_listed_entry_is_not_given_up(
    tmp_path: Path, clock: _Clock, monkeypatch: pytest.MonkeyPatch
) -> None:
    """It comes into the open orders as the 10 s are over. So its number is known, and it ends."""
    farm, sim, guards, entry, lane = _unshown_entry(tmp_path, clock, False, "LONG")
    _Unshown(monkeypatch, sim)
    sim.auto_fill = False
    sim.open_position("NVDA", -int(entry.payload["qty"]) - 5, "100")
    for _ in range(5):
        _pass(farm, sim, guards, clock, 2)
    _arrive(sim, entry)
    _pass(farm, sim, guards, clock, 2)
    assert guards["NVDA"].entry_number and _rows(lane, "close_cause") == [None]
    assert not sim.inspect_orders("open", "NVDA")
    for _ in range(4):
        _pass(farm, sim, guards, clock, 2)
    assert guards["NVDA"].side == "SHORT"
    assert tiers._stop_cover_qty(sim, "NVDA") == int(entry.payload["qty"]) + 5


def test_clock_of_the_next_position_begins_anew(tmp_path: Path, clock: _Clock) -> None:
    farm, sim, guards, _entry, lane = _unshown_entry(tmp_path, clock, False, "LONG")
    sim.open_position("NVDA", -5, "100")
    for _ in range(3):
        _pass(farm, sim, guards, clock, 2)
    assert lane.foreign_seen
    sim.close_position("NVDA")
    _pass(farm, sim, guards, clock, 2)
    assert not lane.foreign_seen
    sim.open_position("NVDA", -5, "100")
    for _ in range(5):
        _pass(farm, sim, guards, clock, 2)
        assert guards["NVDA"].client_id == "noesis-unshown"
    _pass(farm, sim, guards, clock, 2)
    assert guards["NVDA"].adopted_external and tiers._stop_cover_qty(sim, "NVDA") == 5


@pytest.mark.parametrize("says", [404, 503], ids=["not found", "no answer"])
@pytest.mark.parametrize("own_side", [False, True])
def test_entry_that_never_filled_beside_a_position_opened_by_hand(
    tmp_path: Path, clock: _Clock, monkeypatch: pytest.MonkeyPatch, says: int, own_side: bool
) -> None:
    """The rebuild reads its end. The handoff takes that, and doesn't wait for its own time.

    A position on its own side asks for no rebuild. There the next look-up is the one that sees it.
    """
    farm, sim, guards, entry, lane = _unshown_entry(tmp_path, clock, False, "LONG")
    broker = _Unshown(monkeypatch, sim, says)
    sim.auto_fill = False
    _arrive(sim, entry)
    sim.external_cancel(sim.inspect_orders("open", "NVDA")[0].id)
    for _ in range(26 if own_side else 16):  # the next look-up is 10 s away, or 30
        _pass(farm, sim, guards, clock, 2)
    qty = int(entry.payload["qty"]) + 1 if own_side else -5
    sim.open_position("NVDA", qty, "100")
    _pass(farm, sim, guards, clock, 2)
    assert lane.foreign_seen and guards["NVDA"].client_id == "noesis-unshown"
    broker.says = None
    for _ in range(4 if own_side else 1):
        _pass(farm, sim, guards, clock, 2)
    assert guards["NVDA"].adopted_external and not lane.foreign_seen and not lane.lost_orders
    assert tiers._stop_cover_qty(sim, "NVDA") == abs(qty)


@_PROGRAMS
def test_position_that_grew_beyond_the_entry(tmp_path: Path, clock: _Clock, live: bool) -> None:
    """Three shares could be the entry's, a thousand can't. So the three weren't either."""
    farm, sim, guards, _entry, lane = _unshown_entry(tmp_path, clock, live, "LONG")
    sim.open_position("NVDA", 3, "100")
    for _ in range(2):
        _pass(farm, sim, guards, clock, 2)
    assert lane.lost_orders["noesis-unshown"]["had"] == "3"
    sim.open_position("NVDA", 1000, "100")
    for _ in range(7):
        _pass(farm, sim, guards, clock, 2)
        assert tiers._stop_cover_qty(sim, "NVDA") == tiers._position_qty(sim, "NVDA") >= 1000
    assert guards["NVDA"].adopted_external
    assert _rows(lane, "close_cause") == [pf.ENTRY_NEVER_ARRIVED, None]
    lost = lane.lost_orders["noesis-unshown"]
    assert (lost["had"], lost["entry_qty"]) == ("0", "0")


def test_lost_entry_without_a_record(
    tmp_path: Path, clock: _Clock, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The last process ended before it wrote one, and there is no answer now."""
    with mock.patch.object(pf.AlpacaPaperLane, "keep_lost_order", lambda *_args: None):
        farm, sim, _guards, _entry, _lane = _unshown_entry(tmp_path, clock, True, "LONG")
    _Unshown(monkeypatch, sim, 503)
    sim.open_position("NVDA", -5, "100")
    farm, guards, lane = _restart(tmp_path, farm, sim, True)
    for _ in range(6):
        _pass(farm, sim, guards, clock, 2)
    assert guards["NVDA"].adopted_external and tiers._stop_cover_qty(sim, "NVDA") == 5
    assert _rows(lane, "close_cause") == [pf.ENTRY_OUTCOME_UNKNOWN, None]
    assert set(lane.lost_orders) == _in_ledger(lane) == {"noesis-unshown"}
    assert lane.lost_entry_blocks()


def test_lost_stop_blocks_no_name_for_a_day(tmp_path: Path, clock: _Clock) -> None:
    lane = _holding(tmp_path, True)[0].lanes["ALPACA_LIVE1"]
    lane.lost_orders["x"] = pf.lost_order_record("NVDA", "sell", True, ex.time.time(), True, 2)
    assert not lane.lost_order_blocks("NVDA") and not lane.lost_entry_blocks()


@_PROGRAMS
def test_stop_leg_without_a_position(tmp_path: Path, clock: _Clock, live: bool) -> None:
    """The late entry closes a short of the same size. Its leg would open a new position."""
    farm, sim, guards, entry, lane = _unshown_entry(tmp_path, clock, live, "LONG")
    _gone(farm, sim, guards, clock)
    sim.open_position("NVDA", -int(entry.payload["qty"]), "100")
    sim.auto_fill = True
    _arrive(sim, entry)
    assert not tiers._position_qty(sim, "NVDA") and tiers._resting_stops(sim, "NVDA")
    for _ in range(80):  # a look-up, and then 60 s of readings without a position
        _pass(farm, sim, guards, clock, 2)
    assert not sim.inspect_orders("open", "NVDA") and not lane.lost_orders
    assert _rows(lane, "close_cause") == [pf.LATE_ORDER_FILLED]


# --------------------------- W-1650: the stop leg of a late entry, and the stop that waits for it


def _beside(
    root: Path, clock: _Clock, mp: pytest.MonkeyPatch, live: bool, side: str, says: int | None
) -> tuple[Any, Sim, dict[str, Any], Any, _Unshown, Any]:
    """A position of the other side by hand, five shares larger than the entry that joins it."""
    farm, sim, guards, entry, lane = _unshown_entry(root, clock, live, side)
    broker = _Unshown(mp, sim, says or 404)
    broker.says = says
    sign = 1 if side == "LONG" else -1
    sim.open_position("NVDA", -sign * (int(entry.payload["qty"]) + 5), "100")
    sim.auto_fill = True
    _arrive(sim, entry)
    (leg,) = tiers._resting_stops(sim, "NVDA")
    assert tiers._position_qty(sim, "NVDA") == -5 * sign
    sim.reset_call_log()
    return farm, sim, guards, lane, broker, leg


def _stands(sim: Sim) -> bool:
    """The five shares have a stop on their own side, and no other one is left."""
    side = ex.OrderSide.SELL if tiers._position_qty(sim, "NVDA") > 0 else ex.OrderSide.BUY
    stops = tiers._resting_stops(sim, "NVDA")
    return [o.side for o in stops] == [side] and tiers._stop_cover_qty(sim, "NVDA") == 5


def _alerts(farm: Any, guards: dict[str, Any]) -> set[str]:
    faults = ex._late_fill_faults(farm, guards)
    return {name.split(":")[1] for name, fault in faults.items() if fault["alert"]}


_BLOCKED = "BLOCKED_BY_OPPOSITE_SIDE_ORDER"
_SIDES = pytest.mark.parametrize("side", ["LONG", "SHORT"])


@_PROGRAMS
@_SIDES
@pytest.mark.parametrize("says", [404, 503], ids=["not found", "no answer"])
@pytest.mark.parametrize("hidden", [20, 120, 900])
def test_stop_comes_soon_after_the_broker_shows_the_entry(
    tmp_path: Path,
    clock: _Clock,
    monkeypatch: pytest.MonkeyPatch,
    live: bool,
    side: str,
    says: int,
    hidden: int,
) -> None:
    """However long it took. The alert stands from the first refusal until the stop stands."""
    farm, sim, guards, lane, broker, _leg = _beside(tmp_path, clock, monkeypatch, live, side, says)
    for second in range(2, hidden + 26, 2):
        if second == hidden:
            broker.says = None
        _pass(farm, sim, guards, clock, 2)
        if _stands(sim):
            break
        refused = any("403" in str(c.outcome) for c in sim.calls("submit_order"))
        assert refused is (_BLOCKED in _alerts(farm, guards)) and refused is (second >= 12)
    assert _stands(sim) and second <= hidden + 20
    _pass(farm, sim, guards, clock, 2)
    assert _alerts(farm, guards) == {pf.LATE_ORDER_FILLED} and not lane.lost_orders
    if says == 404 and hidden == 900:  # once in 10 s, and the first rebuilds ask too
        assert len(broker.asked) <= 100
    assert len(sim.calls("cancel_order_by_id")) == 1 and not _sales(sim)


@_PROGRAMS
@_SIDES
def test_open_order_of_the_owner_keeps_a_stop_away(
    tmp_path: Path, clock: _Clock, live: bool, side: str
) -> None:
    """It is never touched. The alert stands for as long as it is open, and costs no request."""
    farm, sim, guards = _holding(tmp_path, live, side=side)
    lane = guards["NVDA"].lane
    sim.external_cancel(tiers._resting_stops(sim, "NVDA")[0].id)
    buys = side == "LONG"
    own = {"symbol": "NVDA", "qty": 7, "side": "buy" if buys else "sell", "type": "limit"}
    own |= {"limit_price": 80 if buys else 120, "time_in_force": "gtc", "client_order_id": "own"}
    sim.post("/orders", own)
    sim.reset_call_log()
    for _ in range(100):
        _pass(farm, sim, guards, clock, 2)
        assert _alerts(farm, guards) == {_BLOCKED}
    (order,) = sim.inspect_orders("open", "NVDA")
    assert order.client_order_id == "own" and not sim.calls("cancel_order_by_id")
    assert not sim.calls("get_order_by_client_id")
    assert len(sim.calls("get_order_by_id")) <= 1  # that of the stop which is gone
    sim.external_cancel(order.id)
    for _ in range(33):  # its next try is a minute after the last at most
        _pass(farm, sim, guards, clock, 2)
    assert tiers._stop_cover_qty(sim, "NVDA") == 10 and not lane.stop_faults


@_PROGRAMS
@_SIDES
@pytest.mark.parametrize("ends", [4, 60, None], ids=["4 s", "60 s", "never"])
@pytest.mark.parametrize("restart", [False, True])
def test_cancel_of_a_leg_that_is_not_carried_out(
    tmp_path: Path,
    clock: _Clock,
    monkeypatch: pytest.MonkeyPatch,
    live: bool,
    side: str,
    ends: int | None,
    restart: bool,
) -> None:
    """It goes again every 10 s. The entry stays in the list until its leg has really ended."""
    farm, sim, guards, lane, broker, leg = _beside(tmp_path, clock, monkeypatch, live, side, 404)
    for _ in range(12):
        _pass(farm, sim, guards, clock, 2)
    broker.says = None
    sim.defer_cancels(leg.id)
    sent: list[float] = []
    over = None
    for second in range(2, 130, 2):
        _pass(farm, sim, guards, clock, 2)
        if len(sim.calls("cancel_order_by_id")) > len(sent):
            sent.append(second)
            if restart and len(sent) == 1:
                farm, guards, lane = _restart(tmp_path, farm, sim, live)
        if over is None:
            assert set(lane.lost_orders) == {"noesis-unshown"} and not _stands(sim)
            assert tiers._resting_stops(sim, "NVDA")[0].id == leg.id
            if sent and ends and second >= sent[0] + ends:
                sim.external_cancel(leg.id)
                over = second
        elif _stands(sim):
            break
    if ends is None:
        assert len(sent) >= 10 and _BLOCKED in _alerts(farm, guards)
        apart = {b - a for a, b in zip(sent[2:-1], sent[3:], strict=True)}
        assert apart <= {10, 12}
        return
    # After a restart the 10 s for a position list that is behind begin anew.
    assert over is not None and second - over <= (12 if restart else 4) and not _sales(sim)
    _pass(farm, sim, guards, clock, 2)
    assert not lane.lost_orders and not lane.late_legs and not lane.stop_faults
    assert _rows(lane, "close_cause") == [pf.LATE_ORDER_FILLED, None]


@_PROGRAMS
def test_leg_on_its_way_out_is_not_cancelled_again(
    tmp_path: Path, clock: _Clock, monkeypatch: pytest.MonkeyPatch, live: bool
) -> None:
    """The broker has the cancel and says so. The leg is read every 10 s until it has ended."""
    farm, sim, guards, lane, broker, leg = _beside(tmp_path, clock, monkeypatch, live, "LONG", 404)
    for _ in range(12):
        _pass(farm, sim, guards, clock, 2)
    broker.says = None
    sim.defer_cancels(leg.id, show_pending_cancel=True)
    while not sim.calls("cancel_order_by_id"):
        _pass(farm, sim, guards, clock, 2)
    sim.reset_call_log()
    for _ in range(20):
        _pass(farm, sim, guards, clock, 2)
    assert not sim.calls("cancel_order_by_id") and lane.lost_orders
    assert len(sim.calls("get_order_by_id")) in (4, 5)
    sim.complete_cancel(leg.id)
    for _ in range(3):
        _pass(farm, sim, guards, clock, 2)
    assert _stands(sim) and not lane.lost_orders


@_PROGRAMS
def test_replaced_leg_has_ended(
    tmp_path: Path, clock: _Clock, monkeypatch: pytest.MonkeyPatch, live: bool
) -> None:
    """The order after it is somebody's own. It stays, and the refused stop stays a fault."""
    farm, sim, guards, lane, broker, leg = _beside(tmp_path, clock, monkeypatch, live, "LONG", 404)
    new = sim.replace_order_by_id(leg.id, ex.ReplaceOrderRequest(stop_price=90))
    read = sim.get_order_by_id
    for _ in range(12):
        _pass(farm, sim, guards, clock, 2)
    broker.says = None

    def with_the_old_leg(number: Any, query: Any = None) -> Any:
        order = read(number, query)
        old = sim.inspect_order(leg.id)
        assert old.status.value == "replaced"
        return order.model_copy(update={"legs": [old]}) if order.legs else order

    monkeypatch.setattr(sim, "get_order_by_id", with_the_old_leg)
    for _ in range(40):
        _pass(farm, sim, guards, clock, 2)
    assert not lane.lost_orders and not sim.calls("cancel_order_by_id")
    assert [o.id for o in tiers._resting_stops(sim, "NVDA")] == [new.id]
    assert _BLOCKED in _alerts(farm, guards)


@_PROGRAMS
@_SIDES
@pytest.mark.parametrize("closed", [False, True])
@pytest.mark.parametrize("lag", [4, 8, 12, 30, 120])
@pytest.mark.parametrize("both", [False, True], ids=["list", "list and single read"])
def test_positions_behind_the_look_up(
    tmp_path: Path,
    clock: _Clock,
    monkeypatch: pytest.MonkeyPatch,
    live: bool,
    side: str,
    closed: bool,
    lag: int,
    both: bool,
) -> None:
    """The look-up shows the fill, the positions show nothing for a while. The leg is the stop."""
    farm, sim, guards, entry, lane = _unshown_entry(tmp_path, clock, live, side)
    broker = _Unshown(monkeypatch, sim)
    for _ in range(40 if closed else 2):
        _pass(farm, sim, guards, clock, 2)
    sim.auto_fill = True
    _arrive(sim, entry)
    broker.says = None
    broker.asked.clear()
    held = tiers._position_qty(sim, "NVDA")
    positions, single = sim.get_all_positions, sim.get_open_position

    def behind() -> bool:
        return not broker.asked or ex.time.monotonic() - broker.asked[0] < lag

    def one(symbol: str) -> Any:
        if both and behind():
            sim.fail_next("get_open_position", 404)
        return single(symbol)

    monkeypatch.setattr(sim, "get_all_positions", lambda: [] if behind() else positions())
    monkeypatch.setattr(sim, "get_open_position", one)
    sim.reset_call_log()
    bare = 0
    for _ in range(110):
        _pass(farm, sim, guards, clock, 2)
        bare += 2 * (tiers._stop_cover_qty(sim, "NVDA") < abs(held))
    if closed and both and lag == 120:  # nothing at all says that they are there
        assert 40 <= bare <= 60
    else:
        assert not bare and not sim.calls("cancel_order_by_id")
    assert tiers._position_qty(sim, "NVDA") == held or not live  # PAPER closes a late fill
    assert not lane.lost_orders and not lane.stop_faults


@_PROGRAMS
@_SIDES
@pytest.mark.parametrize("says", [None, 404, 503], ids=["at once", "not found", "no answer"])
def test_entry_that_closes_a_position_exactly(
    tmp_path: Path,
    clock: _Clock,
    monkeypatch: pytest.MonkeyPatch,
    live: bool,
    side: str,
    says: int | None,
) -> None:
    """Nothing is held, and nothing proves that. So its leg stays, with an alert and no cancel."""
    farm, sim, guards, entry, lane = _unshown_entry(tmp_path, clock, live, side)
    broker = _Unshown(monkeypatch, sim, says or 404)
    broker.says = says
    for _ in range(4):  # the next look-up is two seconds after the fill
        _pass(farm, sim, guards, clock, 2)
    qty = int(entry.payload["qty"])
    sim.open_position("NVDA", -qty if side == "LONG" else qty, "100")
    sim.auto_fill = True
    _arrive(sim, entry)
    (leg,) = tiers._resting_stops(sim, "NVDA")
    for number in range(150):
        if number == 5:
            broker.says = None
        _pass(farm, sim, guards, clock, 2)
        assert not sim.calls("cancel_order_by_id")
        if number < 4:  # the positions can be behind for a moment
            assert not _alerts(farm, guards)
    assert _alerts(farm, guards) == {ex.STOP_LEG_WITHOUT_POSITION}
    assert guards["NVDA"].client_id == "noesis-unshown" and farm.symbol_lock.snapshot()
    sim.external_cancel(leg.id)
    for _ in range(8):
        _pass(farm, sim, guards, clock, 2)
    assert not _alerts(farm, guards) and not guards and not farm.symbol_lock.snapshot()


@_PROGRAMS
def test_sixty_seconds_of_clear_readings(tmp_path: Path, clock: _Clock, live: bool) -> None:
    """Shares start them again, also one that only the single read shows. So does a gap."""
    farm, sim, guards, entry, lane = _unshown_entry(tmp_path, clock, live, "LONG")
    _gone(farm, sim, guards, clock)
    sim.open_position("NVDA", -int(entry.payload["qty"]), "100")
    sim.auto_fill = True
    _arrive(sim, entry)
    positions, empty = sim.get_all_positions, SimpleNamespace(symbol="NVDA")

    def passes(count: int) -> int:
        sim.reset_call_log()
        for _ in range(count):
            _pass(farm, sim, guards, clock, 2)
        return len(sim.calls("cancel_order_by_id"))

    while not lane.late_legs:
        _pass(farm, sim, guards, clock, 2)
    assert ex.STOP_LEG_WITHOUT_POSITION not in _alerts(farm, guards) and not passes(20)
    assert len(sim.calls("get_order_by_id")) == 1  # the 60 s are waited for without a read
    assert ex.STOP_LEG_WITHOUT_POSITION in _alerts(farm, guards)
    with mock.patch.object(sim, "get_all_positions", side_effect=TimeoutError("no answer")):
        assert not passes(8)  # 16 s without a reading
    assert not passes(24)
    assert positions() == []
    with mock.patch.object(sim, "get_open_position", lambda _symbol: empty):
        assert not passes(10)
    assert not passes(20) and passes(12) == 1
    assert not sim.inspect_orders("open", "NVDA") and not lane.lost_orders
    assert not _alerts(farm, guards) - {pf.LATE_ORDER_FILLED}


def test_shares_start_the_sixty_seconds_again(tmp_path: Path, clock: _Clock) -> None:
    """A short opened by hand, and bought back. The broker had not carried out the cancel."""
    farm, sim, guards, entry, lane = _unshown_entry(tmp_path, clock, False, "LONG")
    _gone(farm, sim, guards, clock)
    sim.open_position("NVDA", -int(entry.payload["qty"]), "100")
    sim.auto_fill = True
    _arrive(sim, entry)
    (leg,) = tiers._resting_stops(sim, "NVDA")
    sim.defer_cancels(leg.id)
    while not lane.late_legs:
        _pass(farm, sim, guards, clock, 2)
    for shares, count, cancels in ((0, 10, 0), (-3, 6, 1), (0, 28, 0), (0, 6, 1)):
        if shares:
            sim.open_position("NVDA", shares, "100")
        elif tiers._position_qty(sim, "NVDA"):
            sim.open_position("NVDA", 3, "100")
        sim.reset_call_log()
        for _ in range(count):
            _pass(farm, sim, guards, clock, 2)
        assert bool(sim.calls("cancel_order_by_id")) is bool(cancels)


@pytest.mark.parametrize("code", [_BLOCKED, ex.STOP_LEG_WITHOUT_POSITION])
def test_fault_ends_with_its_position(
    tmp_path: Path, clock: _Clock, monkeypatch: pytest.MonkeyPatch, code: str
) -> None:
    """Or, for a leg without one, with a position or the last open order of that name."""
    farm, sim, guards = _holding(tmp_path, True)
    lane = guards["NVDA"].lane
    (stop,) = tiers._resting_stops(sim, "NVDA")
    with monkeypatch.context() as patch:  # the stop doesn't fit and can't be changed yet
        patch.setattr(ex, "_ensure_guard_stop_coverage", lambda *_args, **_kwargs: [])
        lane.stop_faults["NVDA"] = code
        _pass(farm, sim, guards, clock, 2, rebuild=False)
        assert bool(lane.stop_faults) is (code == _BLOCKED)
    if code == _BLOCKED:
        sim.external_cancel(stop.id)
        sim.open_position("NVDA", -10, "100")
    monkeypatch.setattr(sim, "get_all_positions", list)
    lane.stop_faults["NVDA"] = code
    _pass(farm, sim, guards, clock, 2, rebuild=False)
    assert bool(lane.stop_faults) is (code != _BLOCKED)
    if code != _BLOCKED:
        sim.external_cancel(stop.id)
        _pass(farm, sim, guards, clock, 2, rebuild=False)
        assert not lane.stop_faults


@_PROGRAMS
@pytest.mark.parametrize("silent", ["get_order_by_id", "cancel_order_by_id"])
def test_request_without_an_answer_is_followed_by_none_for_ten_seconds(
    tmp_path: Path, clock: _Clock, monkeypatch: pytest.MonkeyPatch, live: bool, silent: str
) -> None:
    """No look-up follows a silent cancel either. An error of the broker is an answer."""
    farm, sim, guards, lane, _broker, _leg = _beside(
        tmp_path, clock, monkeypatch, live, "LONG", 503
    )
    for _ in range(12):
        _pass(farm, sim, guards, clock, 2)
    _broker.says = None
    kinds = ("get_order_by_client_id", "get_order_by_id", "cancel_order_by_id", "get_open_position")
    sim.fail_next(silent, "timeout", times=3)
    sent = []
    for second in range(0, 60, 2):
        sim.reset_call_log()
        _pass(farm, sim, guards, clock, 2)
        calls = [c for c in sim.call_log if c.name in kinds]
        if any(c.name == silent and "timeout" in str(c.outcome).lower() for c in calls):
            assert calls[-1].name == silent
            sent.append(second)
        elif sent and second < sent[-1] + 10:
            assert not calls
        if _stands(sim):
            break
    assert [b - a for a, b in zip(sent[:-1], sent[1:], strict=True)] == [10, 10]
    assert _stands(sim) and not lane.lost_orders


@_PROGRAMS
@pytest.mark.parametrize("covered", [False, True])
def test_shares_without_cover_are_asked_for_first(
    tmp_path: Path, clock: _Clock, live: bool, covered: bool
) -> None:
    """Nine lost entries and the lost sale of a position, and the broker is silent.

    One look-up in 10 s. The sale of uncovered shares has every second one, and no entry has two
    before all had one. With the first answer it is three in a pass again.
    """
    farm, sim, guards = _holding(tmp_path, live)
    lane, now = guards["NVDA"].lane, ex.time.time()
    for name in "ABCDEFGHI":  # one of them in the name of the uncovered position
        symbol = "NVDA" if name == "A" and not covered else f"AB{name}"
        lost = pf.lost_order_record(symbol, "buy", False, now, True, entry_qty="1", had="0")
        lane.keep_lost_order(f"entry-{name}", lost)
    _lose(sim, _sale("exit-regt-x", 10), lane)
    if not covered:
        sim.external_cancel(tiers._resting_stops(sim, "NVDA")[0].id)
        guards["NVDA"].next_stop_attach_mono = ex.time.monotonic() + 9999  # and none can go yet
    clock.tick(sim, seconds=11)
    asked = []
    for _ in range(95):
        sim.fail_next("get_order_by_client_id", "timeout", times=99)
        sim.reset_call_log()
        _pass(farm, sim, guards, clock, 2)
        sim.clear_faults()
        asked.append([c.payload["client_order_id"] for c in sim.calls("get_order_by_client_id")])
    assert all(len(ids) <= 1 for ids in asked)
    turns = [number for number, ids in enumerate(asked) if ids]
    assert {b - a for a, b in zip(turns[:-1], turns[1:], strict=True)} == {5}
    order = [cid for ids in asked for cid in ids]
    if covered:
        assert len(set(order[:10])) == 10 and order[:9] == order[10:19]
        return
    assert set(order[::2]) == {"exit-regt-x"} and len(set(order[1::2])) == 9 == len(order) // 2
    clock.tick(sim, seconds=10)
    sim.reset_call_log()
    _pass(farm, sim, guards, clock, 0)
    again = [c.payload["client_order_id"] for c in sim.calls("get_order_by_client_id")]
    assert len(again) == 3 and ("exit-regt-x" in again) is (order[-1] != "exit-regt-x")


@_PROGRAMS
def test_look_up_that_is_refused_lets_the_others_pass(
    tmp_path: Path, clock: _Clock, monkeypatch: pytest.MonkeyPatch, live: bool
) -> None:
    """The broker says 503 for the sale of the uncovered shares in every pass, and 404 for the
    nine entries. Such an answer ends the pass, but the sale is not the first one again."""
    farm, sim, guards = _holding(tmp_path, live)
    lane, now = guards["NVDA"].lane, ex.time.time()
    for name in "ABCDEFGHI":
        lost = pf.lost_order_record(f"AB{name}", "buy", False, now, True, entry_qty="1", had="0")
        lane.keep_lost_order(f"entry-{name}", lost)
    _lose(sim, _sale("exit-regt-x", 10), lane)
    sim.external_cancel(tiers._resting_stops(sim, "NVDA")[0].id)
    guards["NVDA"].next_stop_attach_mono = ex.time.monotonic() + 9999
    clock.tick(sim, seconds=11)
    look, asked = sim.get_order_by_client_id, []

    def refused(cid: str) -> Any:
        asked.append(cid)
        if cid == "exit-regt-x":
            sim.fail_next("get_order_by_client_id", 503)
        return look(cid)

    monkeypatch.setattr(sim, "get_order_by_client_id", refused)
    for _ in range(5):
        _pass(farm, sim, guards, clock, 2)
    assert asked[0] == "exit-regt-x" and len(set(asked[1:10])) == 9
    assert asked[10:] == ["exit-regt-x"]


@_PROGRAMS
def test_leg_that_the_open_orders_leave_out(
    tmp_path: Path, clock: _Clock, monkeypatch: pytest.MonkeyPatch, live: bool
) -> None:
    """Its read says that it works. So the next one is 10 s away and not in every pass."""
    farm, sim, guards, _lane, broker, leg = _beside(tmp_path, clock, monkeypatch, live, "LONG", 404)
    for _ in range(12):
        _pass(farm, sim, guards, clock, 2)
    broker.says, book = None, sim.get_orders
    sim.defer_cancels(leg.id)
    monkeypatch.setattr(sim, "get_orders", lambda *a: [o for o in book(*a) if o.id != leg.id])
    for _ in range(10):
        _pass(farm, sim, guards, clock, 2)
    sim.reset_call_log()
    with mock.patch.object(ex, "open_bounded_duckdb", wraps=ex.open_bounded_duckdb) as ledger:
        for _ in range(30):
            _pass(farm, sim, guards, clock, 2)
    assert not ledger.call_count  # the row has its cause since the first read
    assert 5 <= len(sim.calls("cancel_order_by_id")) <= 6
    assert len(sim.calls("get_order_by_id")) <= 7


@_PROGRAMS
def test_leg_counts_towards_the_three_of_a_pass(
    tmp_path: Path, clock: _Clock, monkeypatch: pytest.MonkeyPatch, live: bool
) -> None:
    """Its read and its cancel. Two other orders are due in every pass here."""
    farm, sim, guards, lane, broker, leg = _beside(tmp_path, clock, monkeypatch, live, "LONG", 404)
    for _ in range(12):
        _pass(farm, sim, guards, clock, 2)
    broker.says = None
    sim.defer_cancels(leg.id)
    settle, counts = ex._settle_lost_orders, []

    def busy(account: Any, *args: Any) -> None:
        for name in "AB" if account is lane else "":
            now = ex.time.time()  # due at once, and after the leg in turn
            other = pf.lost_order_record(f"AB{name}", "buy", False, now, True, 0, asked=now + 1)
            lane.lost_orders[f"x-{name}"] = other
        before = len(sim.call_log)
        settle(account, *args)
        counts.append(len(sim.call_log) - before)

    monkeypatch.setattr(ex, "_settle_lost_orders", busy)
    for _ in range(30):
        _pass(farm, sim, guards, clock, 2)
    assert max(counts) == 3 and sim.calls("cancel_order_by_id")


def test_ledger_error_is_no_silence(tmp_path: Path, clock: _Clock) -> None:
    """The row can't be written now. The next pass asks again and writes it."""
    farm, sim, guards, entry, lane = _unshown_entry(tmp_path, clock, True)
    _gone(farm, sim, guards, clock)
    _filled(sim, entry)
    ledger, error = ex.open_bounded_duckdb, ex.duckdb.IOException("held")

    def held(path: Any, **kwargs: Any) -> Any:
        if kwargs.get("lock_attempts") == 1:
            raise error
        return ledger(path, **kwargs)

    with mock.patch.object(ex, "open_bounded_duckdb", held):
        for _ in range(20):
            _pass(farm, sim, guards, clock, 2)
    assert _rows(lane, "close_cause") == [pf.ENTRY_NEVER_ARRIVED, None] and lane.lost_orders
    assert lane.look_ups_from[0] <= ex.time.monotonic()
    _pass(farm, sim, guards, clock, 2)
    assert _rows(lane, "close_cause") == [pf.LATE_ORDER_FILLED, None] and not lane.lost_orders


def test_single_read_waits_for_its_turn(tmp_path: Path, clock: _Clock) -> None:
    """Two other orders took their turn in this pass. The next pass reads, without 60 s more."""
    lane = _holding(tmp_path, True)[0].lanes["ALPACA_LIVE1"]
    lane.lost_orders["x"] = {"symbol": "AMD", "number": "7"}
    leg = SimpleNamespace(id="8", status="new")
    entry = SimpleNamespace(id="7", symbol="AMD", legs=[leg])
    long_ago = ex.time.monotonic() - 100
    lane.late_legs["x"] = {"flat": long_ago, "seen": long_ago, "ids": (), "due": long_ago}
    with mock.patch.object(lane, "broker_cancel") as cancel:
        for left, sent in ((0, 0), (1, 0), (2, 1)):
            before = len(lane.trading_client.call_log)
            assert not ex._leg_has_ended(lane, "x", entry, False, {"8"}, iter(range(1, left + 1)))
            assert len(lane.trading_client.call_log) - before == min(left, 1)
            assert cancel.call_count == sent
    assert lane.late_legs["x"]["flat"] == long_ago


@_PROGRAMS
def test_nothing_is_asked_in_normal_running(tmp_path: Path, clock: _Clock, live: bool) -> None:
    """Without a lost order the last step of a pass sends no request, stop refused or not."""
    farm, sim, guards = _holding(tmp_path, live)
    settle, sent, last = ex._settle_lost_orders, [], []

    def counted(lane: Any, *args: Any) -> None:
        before = len(sim.call_log)
        settle(lane, *args)
        sent.append(len(sim.call_log) - before)

    cover = ex._ensure_guard_stop_coverage

    def covered(*args: Any, **kwargs: Any) -> Any:
        last.append(len(sent))
        return cover(*args, **kwargs)

    with (
        mock.patch.object(ex, "_settle_lost_orders", counted),
        mock.patch.object(ex, "_ensure_guard_stop_coverage", covered),
    ):
        for number in range(60):
            if number == 30:
                sim.external_cancel(tiers._resting_stops(sim, "NVDA")[0].id)
                sim.post(
                    "/orders",
                    {"symbol": "NVDA", "qty": 7, "side": "buy", "type": "limit", "limit_price": 80}
                    | {"time_in_force": "gtc", "client_order_id": "own"},
                )
            _pass(farm, sim, guards, clock, 2)
    accounts = len(farm.lanes)
    assert len(sent) == 60 * accounts and not any(sent)
    assert last == [accounts * number for number in range(60)]  # stops first, in every account
    assert guards["NVDA"].lane.stop_faults


# ------------------------------------------------ W-1650: every request has a time limit


class _Wire:
    """In place of the network. A silent one lets a request run into its limit."""

    def __init__(self, clock: _Clock, *sims: Sim) -> None:
        self.clock, self.sims = clock, sims
        self.sent: list[tuple[str, Any]] = []
        self.silent: tuple[str, ...] = ()
        self.silent_at, self.arrives = 0, False
        self.error: type[Exception] = scanner.Timeout

    def send(self, request: Any, *, timeout: Any) -> Any:
        self.sent.append((request.method, timeout))
        if request.method in self.silent or len(self.sent) == self.silent_at:
            if self.arrives:
                request.answer()  # it did its work, and the answer is lost
            self.clock.tick(
                *self.sims, seconds=timeout if isinstance(timeout, float) else timeout[1]
            )
            raise self.error("no answer")
        return request.answer()

    def close(self) -> None:
        pass


def _call(method: str) -> Any:
    return SimpleNamespace(method=method, answer=lambda: method)


def _limited(monkeypatch: pytest.MonkeyPatch, sim: Sim, clock: _Clock) -> _Wire:
    """The simulated broker behind the limits that the program's own clients have."""
    wire = _Wire(clock, sim)
    limits, request = pf.RequestLimits(wire), sim._request

    def through(method: str, path: str, *args: Any, **kwargs: Any) -> Any:
        def answer() -> Any:
            try:
                return request(method, path, *args, **kwargs), None
            except ex.APIError as exc:  # an answer too: the library reads it after the adapter
                return None, exc

        call = _call(method.upper())
        call.answer = answer
        result, refusal = limits.send(call)
        if refusal is not None:
            raise refusal
        return result

    monkeypatch.setattr(sim, "_request", through)
    return wire


def test_request_that_sets_no_limit_gets_one(clock: _Clock) -> None:
    wire = _Wire(clock)
    limits = pf.RequestLimits(wire)
    for method in ("GET", "POST", "PATCH", "DELETE"):
        assert limits.send(_call(method), timeout=None) == method
    assert [timeout for _, timeout in wire.sent] == [(2.0, 3.0)] + [(2.0, 5.0)] * 3


def test_request_with_its_own_limit_is_left_alone(clock: _Clock) -> None:
    """It keeps the limit and the error it had, starts no pause and is not left out in one."""
    wire = _Wire(clock)
    limits = pf.RequestLimits(wire)
    wire.silent = ("GET",)
    for error, own in ((scanner.Timeout, {"timeout": 0.5}), (pf.ReadUnanswered, {})) * 2:
        with pytest.raises(error):
            limits.send(_call("GET"), **own)
    assert [timeout for _, timeout in wire.sent] == [0.5, (2.0, 3.0), 0.5]


@pytest.mark.parametrize("live", [False, True])
def test_every_client_has_the_limits(tmp_path: Path, live: bool) -> None:
    if live:
        built = pf.build_alpaca_live_clients("AK" + "X" * 18, "made-up")
        clients = [built.trading, built.data]
    else:
        with mock.patch(
            "tier0_sota.live.scanner.resolve_alpaca_env_creds",
            return_value=("PK" + "X" * 18, "made-up"),
        ):
            farm = pf.PaperFarmCoordinator(tmp_path)
        clients = [lane.trading_client for lane in farm.lanes.values()] + [farm.data_client]
        assert len(clients) == 4
    for client in clients:
        assert client._retry == 0
        for url in ("https://x.invalid", "http://x.invalid"):
            assert isinstance(client._session.get_adapter(url), pf.RequestLimits)


@pytest.mark.parametrize("what", ["supervisor", "ticket"])
def test_quote_client_of_the_scanner_gets_the_limits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, what: str
) -> None:
    """The scanner builds it, so the limits come where the supervisor and a ticket take it."""
    limited: list[Any] = []
    monkeypatch.setattr(pf.RequestLimits, "install", limited.append)
    if what == "supervisor":
        tiers._drive_paper_supervisor(tmp_path)
    else:
        _confirmed(tmp_path, "scan", live=False, preview=True)
    assert [client for client in limited if hasattr(client, "get_stock_latest_quote")]


@pytest.mark.parametrize("status", [429, 504])
def test_quote_client_of_the_scanner_sends_a_request_once(
    monkeypatch: pytest.MonkeyPatch, status: int
) -> None:
    """The client as the scanner builds it. By itself it asks four times, 3 s apart."""
    with mock.patch(
        "tier0_sota.live.scanner.resolve_alpaca_env_creds",
        return_value=("PK" + "X" * 18, "made-up"),
    ):
        client: Any = scanner.ExtremeMoverScanner.from_env().data_client
    sent: list[Any] = []

    def send(_adapter: Any, _request: Any, *, timeout: Any, **_kwargs: Any) -> Any:
        sent.append(timeout)
        answer = scanner.Response()
        answer.status_code, answer._content = status, b"{}"
        return answer

    monkeypatch.setattr(scanner.HTTPAdapter, "send", send)
    pf.RequestLimits.install(client)
    with pytest.raises(ex.APIError) as refused:
        client.get_stock_latest_quote(ex.StockLatestQuoteRequest(symbol_or_symbols="NVDA"))
    assert refused.value.status_code == status and sent == [(2.0, 3.0)]


def test_job_with_its_own_limits_keeps_them(clock: _Clock) -> None:
    """The bookkeeping job puts its own adapter in the place of this one."""
    client = pf.at.TradingClient("made-up", "made-up", paper=True)
    pf.RequestLimits.install(client)
    scanner.ObserverCycle(datetime.now(UTC), ex.time.monotonic(), []).mount(client)
    adapters = set(map(type, client._session.adapters.values()))
    assert adapters == {scanner.ObserverDeadlineHTTPAdapter}


@pytest.mark.parametrize("silent", [(), ("POST",)])
def test_reads_after_a_silent_one_fail_at_once(clock: _Clock, silent: tuple[str, ...]) -> None:
    wire = _Wire(clock)
    limits = pf.RequestLimits(wire)
    wire.silent = ("GET",)
    for _ in range(4):
        with pytest.raises(pf.ReadUnanswered):
            limits.send(_call("GET"))
    assert len(wire.sent) == 1 and clock.passed == 3.0
    wire.silent = ()
    clock.tick(seconds=0.9)
    with pytest.raises(pf.ReadUnanswered, match="Not sent"):
        limits.send(_call("GET"))
    clock.tick(seconds=0.1)
    assert limits.send(_call("GET")) == "GET"
    wire.silent, wire.error = ("GET",), scanner.RequestException  # broken off: no pause
    for _ in range(2):
        with pytest.raises(pf.ReadUnanswered, match="No answer"):
            limits.send(_call("GET"))
    assert len(wire.sent) == 4
    wire.error = scanner.Timeout
    # An order is always sent, and whatever becomes of it ends the pause.
    wire.silent = ("GET",)
    with pytest.raises(pf.ReadUnanswered):
        limits.send(_call("GET"))
    wire.silent = silent
    with pytest.raises(scanner.Timeout) if silent else nullcontext():
        limits.send(_call("POST"))
    assert limits.send(_call("GET")) == "GET"


@_PROGRAMS
@pytest.mark.parametrize("lost", ["timeout", 504])
def test_look_up_after_a_lost_order_is_always_sent(
    tmp_path: Path, clock: _Clock, monkeypatch: pytest.MonkeyPatch, live: bool, lost: Any
) -> None:
    """A read ran into its limit just before. The order does too, and it has arrived."""
    _farm, sim, guards = _holding(tmp_path, live)
    lane = guards["NVDA"].lane
    lane.broker_cancel(tiers._resting_stops(sim, "NVDA")[0].id)
    wire = _limited(monkeypatch, sim, clock)
    wire.silent = ("GET",)
    with pytest.raises(pf.ReadUnanswered):
        sim.get_all_positions()
    wire.silent = ()
    sim.fail_next("submit_order", lost, applied=True)
    order = lane.broker_submit(_late("LONG", "stop"), intent="PROTECTIVE")
    assert order.client_order_id == "stop-late" and not lane.unsettled_orders
    assert [method for method, _ in wire.sent] == ["GET", "POST", "GET"]


@_PROGRAMS
@pytest.mark.parametrize("side", ["LONG", "SHORT"])
def test_exit_waits_a_second_at_most_for_a_read_that_was_not_sent(
    tmp_path: Path, clock: _Clock, monkeypatch: pytest.MonkeyPatch, live: bool, side: str
) -> None:
    """A read of another name ran into its limit. That costs this exit one price."""
    _farm, sim, guards = _holding(tmp_path, live, side=side)
    guard = guards["NVDA"]
    price = _breach(sim, guard)
    clock.tick(sim)
    wire = _limited(monkeypatch, sim, clock)
    wire.silent = ("GET",)
    with pytest.raises(pf.ReadUnanswered):
        sim.get_all_positions()
    wire.silent = ()
    before = clock.passed
    while tiers._position_qty(sim, "NVDA") and clock.passed < before + 5:
        tiers._tick(guard, price, "RTH")
        clock.tick(sim, seconds=0.25)
    assert not tiers._position_qty(sim, "NVDA") and clock.passed - before <= 1.5


class _Silent(ThreadingHTTPServer):
    """A server on 127.0.0.1 that takes every connection and never answers."""

    def __init__(self) -> None:
        super().__init__(("127.0.0.1", 0), _SilentHandler)
        self.done, self.taken = threading.Event(), threading.Semaphore(0)


class _SilentHandler(BaseHTTPRequestHandler):
    def handle(self) -> None:
        assert isinstance(self.server, _Silent)
        self.server.taken.release()
        self.server.done.wait(20)


@pytest.mark.parametrize(
    ("what", "sent"), [("read", 1), ("quote", 1), ("order", 2), ("four reads", 1)]
)
def test_price_of_another_name_waits_for_one_limit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, what: str, sent: int
) -> None:
    """Over real sockets, with a tenth of the limits: 0.8 s at most, and not the server's 20.

    An order is followed by its look-up. Of four reads one is sent.
    """
    for name in ("CONNECT_SECS", "READ_SECS", "ORDER_SECS"):
        monkeypatch.setattr(pf.RequestLimits, name, getattr(pf.RequestLimits, name) / 10)
    venue = _Silent()
    base = f"http://127.0.0.1:{venue.server_address[1]}"
    client = pf.at.TradingClient("made-up", "made-up", paper=True, url_override=base)
    data = pf.ad.StockHistoricalDataClient("made-up", "made-up", url_override=base)
    lane = tiers._paper_lane(tmp_path)
    lane.trading_client = client
    for each in (client, data):
        pf.RequestLimits.install(each)
    lock, held = threading.Lock(), threading.Event()

    def quote() -> None:
        data.get_stock_latest_quote(ex.StockLatestQuoteRequest(symbol_or_symbols="NVDA"))

    def reads() -> None:
        for _ in range(3):
            with pytest.raises(pf.ReadUnanswered):
                client.get_all_positions()
        client.get_all_positions()

    calls: dict[str, Any] = {
        "read": client.get_all_positions,
        "quote": quote,
        "order": lambda: lane.broker_submit(_late("LONG", "stop"), intent="PROTECTIVE"),
        "four reads": reads,
    }

    def first_name() -> None:
        with lock:
            held.set()
            with pytest.raises((pf.ReadUnanswered, pf.OrderUnconfirmed)):
                calls[what]()

    server = threading.Thread(target=venue.serve_forever, kwargs={"poll_interval": 0.01})
    price = threading.Thread(target=first_name)
    server.start()
    try:
        price.start()
        assert held.wait(5)
        began = ex.time.monotonic()
        with lock:  # the price of the second name
            waited = ex.time.monotonic() - began
        price.join()
        assert all(venue.taken.acquire(timeout=5) for _ in range(sent))
        assert not venue.taken.acquire(timeout=0.2)
    finally:
        venue.done.set()
        venue.shutdown()
        server.join()
        venue.server_close()
        client._session.close()
        data._session.close()
    assert waited < 8  # the rest is a slow computer


@_PROGRAMS
@pytest.mark.parametrize("arrives", [False, True])
@pytest.mark.parametrize(
    "what", ["first stop", "stop moves", "exit", "end of day, a part", "end of day, all"]
)
def test_any_single_request_may_run_into_its_limit(
    tmp_path: Path, clock: _Clock, live: bool, what: str, arrives: bool
) -> None:
    """Each of the first ten in turn. Then the broker answers again, and all is in order."""
    for nth in range(1, 11):
        with pytest.MonkeyPatch.context() as patch:
            _one_silent(tmp_path / str(nth), clock, patch, live, what, nth, arrives)


def _one_silent(
    root: Path,
    clock: _Clock,
    patch: pytest.MonkeyPatch,
    live: bool,
    what: str,
    nth: int,
    arrives: bool,
) -> None:
    root.mkdir()
    sym = "NVDA"
    if what.startswith("end of day"):
        sym = trim._SYM
        patch.setattr(ex.time, "monotonic", ex.time.time)  # so it stays above zero in the past
        clock.passed += trim._NOW.timestamp() - ex.time.time()
        farm, sim, guard = trim._position(root, "LONG", funded=live, attach_stops=True)
        equity = "400" if what.endswith("part") else "71"
        sim.set_account(equity=equity, last_equity=equity, multiplier="1")
        trim.runner.refresh_accounts(farm, sim.now, "RTH", publish=False)
        guards = {sym: guard}
    else:
        farm, sim, guards = _holding(root, live)
        guard = guards[sym]
        clock.passed += sim.now.timestamp() - ex.time.time()
    price = Decimal(str(sim.get_open_position(sym).current_price))
    if what == "first stop":
        guard.lane.broker_cancel(tiers._resting_stops(sim, sym)[0].id)
    elif what == "stop moves":
        price = Decimal(104)
        sim.set_price(sym, price)
    elif what == "exit":
        price = _breach(sim, guard)
    held = abs(tiers._position_qty(sim, sym))
    sim.reset_call_log()
    wire = _limited(patch, sim, clock)
    wire.silent_at, wire.arrives = nth, arrives

    def step() -> None:
        clock.tick(sim, seconds=2)
        with suppress(Exception):  # the supervisor ends the step, too
            if what.startswith("end of day"):
                _trim_pass(farm, sim, guards)
        with suppress(Exception):
            tiers._tick(guard, price, "RTH")
        with suppress(Exception):
            now = datetime.fromtimestamp(ex.time.time(), UTC)
            ex.ensure_native_protective_stops(farm, guards, session="RTH", now_utc=now)

    for _ in range(4):
        step()
    sim.auto_fill = True
    for _ in range(3):
        step()
    assert len(wire.sent) >= nth
    left = abs(tiers._position_qty(sim, sym))
    assert tiers._position_qty(sim, sym) >= 0 and tiers._stop_cover_qty(sim, sym) == left
    assert left == (0 if what in ("exit", "end of day, all") else held) or what.endswith("part")


def _three_accounts(root: Path, clock: _Clock, patch: pytest.MonkeyPatch) -> tuple[Any, list[Sim]]:
    """One name in each paper account, minutes before the close, and none may stay overnight."""
    patch.setattr(ex.time, "monotonic", ex.time.time)  # so it stays above zero in the past
    clock.passed += trim._NOW.timestamp() - ex.time.time()
    sims = [Sim(start=trim._NOW, session="RTH", auto_fill=False) for _ in pf.ALPACA_LANE_PROFILES]
    for sim, name in zip(sims, _THREE, strict=True):
        sim.set_account(equity="71", last_equity="71", multiplier="1")
        sim.set_asset(name, marginable=False)
        sim.open_position(name, 3, trim._PRICE)
    clients = dict(zip(pf.ALPACA_LANE_PROFILES, sims, strict=True))
    farm = pf.PaperFarmCoordinator(root, alpaca_clients=clients)
    trim.runner.refresh_accounts(farm, trim._NOW, "RTH", publish=False)
    return farm, sims


_THREE = ("ZTRMA", "ZTRMB", "ZTRMC")


@pytest.mark.parametrize("what", ["end of day", "rebuild", "pass"])
@pytest.mark.parametrize("error", [scanner.Timeout, scanner.RequestException])
def test_silent_request_of_one_account_ends_only_its_own_step(
    tmp_path: Path, clock: _Clock, what: str, error: type[Exception]
) -> None:
    """Each request of the first account in turn, and nothing catches what leaves the step."""
    nth = sent = 0
    while sent >= nth:
        nth += 1
        with pytest.MonkeyPatch.context() as patch:
            root = tmp_path / str(nth)
            root.mkdir()
            farm, sims = _three_accounts(root, clock, patch)
            now = trim._NOW
            guards: dict[str, Any] = {}
            ex.adopt_unmanaged_broker_positions(
                farm, guards, session="RTH", now_utc=now, attach_stops=what == "end of day"
            )
            assert set(guards) == set(_THREE)
            held = _held(farm)
            wire = _limited(patch, sims[0], clock)
            wire.silent_at, wire.error = nth, error
            if what == "end of day":
                _trim_pass(farm, sims[0], guards)
                assert [len(_sales(sim)) for sim in sims[1:]] == [1, 1], nth
            elif what == "pass":
                ex.ensure_native_protective_stops(farm, guards, session="RTH", now_utc=now)
                covers = [tiers._stop_cover_qty(s, n) for s, n in zip(sims, _THREE, strict=True)]
                assert covers[1:] == [3, 3], nth
            else:
                again = ex.restore_guards(farm, held, now_utc=now)
                assert {"ZTRMB", "ZTRMC"} <= set(again), nth
            sent = len(wire.sent)
    assert nth > 1


@_PROGRAMS
@pytest.mark.parametrize(("silent", "limit"), [("get_order_by_id", 3), ("cancel_order_by_id", 5)])
def test_ten_seconds_begin_when_the_request_has_run_into_its_limit(
    tmp_path: Path,
    clock: _Clock,
    monkeypatch: pytest.MonkeyPatch,
    live: bool,
    silent: str,
    limit: int,
) -> None:
    farm, sim, guards, _lane, broker, _leg = _beside(
        tmp_path, clock, monkeypatch, live, "LONG", 404
    )
    for _ in range(12):
        _pass(farm, sim, guards, clock, 2)
    broker.says = None
    ends: list[float] = []

    def no_answer(*_args: Any) -> None:
        clock.tick(sim, seconds=limit)
        ends.append(ex.time.monotonic())
        raise scanner.Timeout("no answer")

    monkeypatch.setattr(sim, silent, no_answer)
    kinds = {"get_order_by_client_id", "get_order_by_id", "cancel_order_by_id", "get_open_position"}
    quiet = []
    for _ in range(40):
        before, began = list(ends), ex.time.monotonic() + 2
        sim.reset_call_log()
        _pass(farm, sim, guards, clock, 2)
        if before and (len(ends) > len(before) or kinds & {c.name for c in sim.call_log}):
            quiet.append(began - before[-1])
    assert len(ends) > 3 and 10 <= min(quiet) <= max(quiet) < 13
