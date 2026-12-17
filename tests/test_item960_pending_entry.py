"""Item 960 A2. Scripted acceptance, lost responses and delayed visibility."""

from __future__ import annotations

import asyncio
import json
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest import mock

import pytest
from alpaca.common.exceptions import RetryException
from alpaca.common.rest import RESTClient
from alpaca.data.enums import DataFeed
from tests import test_item835_exit_ladder_reads as reads
from tests import test_live_tiers as tiers
from tests.alpaca_sim import FaultInjectingAlpacaSim as Sim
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
    from dataclasses import replace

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
