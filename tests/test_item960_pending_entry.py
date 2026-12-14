"""Item 960 A2. Scripted acceptance, lost responses and delayed visibility."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest import mock

import pytest
from alpaca.common.exceptions import RetryException
from alpaca.common.rest import RESTClient
from alpaca.data.enums import DataFeed
from tests import test_live_tiers as tiers
from tests.alpaca_sim import FaultInjectingAlpacaSim as Sim
from tests.test_item960_coverage_admission import _flat

from tier0_sota.live import execution as ex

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
        mock.patch.object(ex, "_lookup_mover_context", return_value=({"symbol": "NVDA"}, {}, [])),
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

    from tier0_sota.live import paper_farm as pf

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
