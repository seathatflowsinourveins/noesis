"""Item 1231: paper cancel 422 fill-race read-back, guard arming, and counter class.

All tests run strictly against in-memory synthetic broker fakes (``FaultInjectingAlpacaSim``
and lightweight stubs) with zero network, host services, stored data, or live broker contact.
"""

from __future__ import annotations

import hashlib
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from uuid import UUID

import pytest
from alpaca.data.enums import DataFeed
from alpaca.trading.enums import OrderStatus
from tests import test_item835_exit_ladder_reads as ladder
from tests import test_live_tiers as tiers
from tests.alpaca_sim import FaultInjectingAlpacaSim, _api_error

from tier0_sota.live import execution
from tier0_sota.live import paper_farm as pf

_ACCOUNT = "ALPACA_PA1"
_SYM = "NVDA"


def _priority_scan_doc(session: str = "PRE_MARKET") -> dict[str, Any]:
    doc, _sym, _side = tiers._scan_with_one_mover(session, "LONG")
    doc["entries"][0]["potential_priority_score"] = 85.0
    return doc


def _resting_stop_cover_qty(sim: FaultInjectingAlpacaSim, symbol: str) -> Decimal:
    return sum(
        (
            Decimal(str(o.qty or "0")) - Decimal(str(o.filled_qty or "0"))
            for o in tiers._resting_stops(sim, symbol)
        ),
        Decimal("0"),
    )


def _install_cancel_race(
    sim: FaultInjectingAlpacaSim,
    *,
    action: Any,
    message: str | None = None,
    code: int = 42_210_000,
) -> None:
    """Wrap ``sim.cancel_order_by_id`` to run ``action(order_id)`` then raise HTTP 422."""
    orig_cancel = sim.cancel_order_by_id
    fired = {"done": False}

    def racing_cancel(order_id: Any) -> Any:
        if not fired["done"]:
            fired["done"] = True
            action(order_id)
            if message is not None:
                raise _api_error(422, message, code=code)
            return orig_cancel(order_id)
        return orig_cancel(order_id)

    sim.cancel_order_by_id = racing_cancel  # type: ignore[method-assign]


# ---------------------------------------------------------------------------
# Test 1: passive-entry TTL cancel answered 422 with order filled records
# FILLED, keeps symbol lock, requests reconcile, and arms the guard.
# ---------------------------------------------------------------------------


def test_1_passive_entry_ttl_cancel_422_full_fill_records_filled_and_arms_guard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sims = ladder._resting_sims(session="PRE_MARKET")
    sim = sims[_ACCOUNT]
    sim.set_price(_SYM, "100.01")

    seen: dict[str, Any] = {
        "outcomes": [],
        "repegs": [],
        "lock_after_repeg": None,
        "reconcile_after_repeg": 0,
    }
    real_reconcile = execution.reconcile_pending_entry_repeg
    real_ensure = execution.ensure_native_protective_stops

    def spy_reconcile(repeg: execution.PendingEntryRepeg, *args: Any, **kwargs: Any) -> str:
        outcome = real_reconcile(repeg, *args, **kwargs)
        seen["outcomes"].append(outcome)
        seen["repegs"].append(repeg)
        return outcome

    def spy_ensure(*args: Any, **kwargs: Any) -> list[str]:
        if seen["outcomes"]:
            seen["reconcile_after_repeg"] += 1
        return real_ensure(*args, **kwargs)

    monkeypatch.setattr(execution, "reconcile_pending_entry_repeg", spy_reconcile)
    monkeypatch.setattr(execution, "ensure_native_protective_stops", spy_ensure)

    for lane_sim in sims.values():
        lane_sim.set_price(_SYM, "100.01")
        _install_cancel_race(
            lane_sim,
            action=lambda oid, s=lane_sim: s.fill(oid, price="100.01"),
        )

    def deliver_entry(ctx: SimpleNamespace) -> None:
        ctx.sip.deliver(_SYM, "100.01", datetime.now(UTC))

    def snapshot_after(ctx: SimpleNamespace) -> None:
        seen["lock_after_repeg"] = ctx.farm.symbol_lock.snapshot()
        seen["guard"] = ctx.guards.get(_SYM)

    run = tiers._run_p3_supervisor(
        tmp_path,
        sims,
        session="PRE_MARKET",
        ticks=7,
        script={2: deliver_entry, 6: snapshot_after},
        cadence=3600.0,
        scan_doc=_priority_scan_doc("PRE_MARKET"),
        constants={
            "PAPER_PRIORITY_FAST_FILL_TTL_SECS": 0.0,
            "GUARD_REST_POLL_SECS": 3600.0,
            "_minute_of_day_et": lambda _now: 11 * 60,
        },
    )

    assert seen["outcomes"], "TTL reconcile never ran"
    assert seen["outcomes"][0] == "FILLED"
    repeg = seen["repegs"][0]
    acct = repeg.lane.account
    sim = sims[acct]
    full_qty = Decimal(str(repeg.qty))
    assert full_qty >= Decimal("1")
    assert getattr(repeg, "filled_qty", None) == full_qty
    assert getattr(repeg, "filled_avg_price", None) == Decimal("100.01")

    # Symbol lock must stay claimed by the lane after a fill race (never released),
    # and a reconcile pass must be requested even with cadence=3600.0.
    lock_after_repeg = seen["lock_after_repeg"]
    assert isinstance(lock_after_repeg, dict) and lock_after_repeg.get(_SYM) == acct
    assert seen["reconcile_after_repeg"] >= 1

    # Guard must reflect the read-back fill and be armed with a resting protective stop
    # (which also proves reconcile_requested fired despite cadence=3600.0).
    guard = seen["guard"]
    assert guard is not None
    assert guard.parent.status.value == "filled"
    assert Decimal(str(guard.parent.filled_qty)) == full_qty
    assert Decimal(str(guard.parent.filled_avg_price)) == Decimal("100.01")
    assert _resting_stop_cover_qty(sim, _SYM) == full_qty

    # Fill counts normally and carries the fill-race record tag and counter class.
    lane = run.farm.lanes[acct]
    assert lane.counters.get("passive_entry_fills", 0) == 1
    assert getattr(repeg, "fill_tag", None) == "fill race"
    assert lane.counters.get("broker_reason_cancel_422_fill_race_42210000", 0) == 1
    assert lane.counters.get("broker_reason_cancel_422_other_42210000", 0) == 0
    assert lane.counters.get("broker_reason_cancel_422_order_state_42210000", 0) == 0
    assert run.status["supervision_faults"]["process"] == 0


# ---------------------------------------------------------------------------
# Test 2: passive-entry TTL cancel answered 422 with partial fill records the
# partial quantity and average price, keeps symbol lock, requests reconcile,
# and arms a guard for that exact partial quantity.
# ---------------------------------------------------------------------------


def test_2_passive_entry_ttl_cancel_422_partial_fill_records_partial_and_arms_guard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sims = ladder._resting_sims(session="PRE_MARKET")
    sim = sims[_ACCOUNT]
    sim.set_price(_SYM, "100.02")

    partial_qty = Decimal("3")
    seen: dict[str, Any] = {
        "outcomes": [],
        "repegs": [],
        "lock_after_repeg": None,
        "reconcile_after_repeg": 0,
    }
    real_reconcile = execution.reconcile_pending_entry_repeg
    real_ensure = execution.ensure_native_protective_stops

    def spy_reconcile(repeg: execution.PendingEntryRepeg, *args: Any, **kwargs: Any) -> str:
        outcome = real_reconcile(repeg, *args, **kwargs)
        seen["outcomes"].append(outcome)
        seen["repegs"].append(repeg)
        return outcome

    def spy_ensure(*args: Any, **kwargs: Any) -> list[str]:
        if seen["outcomes"]:
            seen["reconcile_after_repeg"] += 1
        return real_ensure(*args, **kwargs)

    monkeypatch.setattr(execution, "reconcile_pending_entry_repeg", spy_reconcile)
    monkeypatch.setattr(execution, "ensure_native_protective_stops", spy_ensure)

    for lane_sim in sims.values():
        lane_sim.set_price(_SYM, "100.02")

        def partial_race(oid: Any, s: FaultInjectingAlpacaSim = lane_sim) -> None:
            s.fill_partial(oid, partial_qty, price="100.02")
            s.external_cancel(oid)

        _install_cancel_race(lane_sim, action=partial_race)

    def deliver_entry(ctx: SimpleNamespace) -> None:
        ctx.sip.deliver(_SYM, "100.02", datetime.now(UTC))

    def snapshot_after(ctx: SimpleNamespace) -> None:
        seen["lock_after_repeg"] = ctx.farm.symbol_lock.snapshot()
        seen["guard"] = ctx.guards.get(_SYM)

    run = tiers._run_p3_supervisor(
        tmp_path,
        sims,
        session="PRE_MARKET",
        ticks=7,
        script={2: deliver_entry, 6: snapshot_after},
        cadence=3600.0,
        scan_doc=_priority_scan_doc("PRE_MARKET"),
        constants={
            "PAPER_PRIORITY_FAST_FILL_TTL_SECS": 0.0,
            "GUARD_REST_POLL_SECS": 3600.0,
            "_minute_of_day_et": lambda _now: 11 * 60,
        },
    )

    assert seen["outcomes"], "TTL reconcile never ran"
    assert seen["outcomes"][0] == "TTL_CANCELED_PARTIAL"
    repeg = seen["repegs"][0]
    acct = repeg.lane.account
    sim = sims[acct]
    assert getattr(repeg, "filled_qty", None) == partial_qty
    assert getattr(repeg, "filled_avg_price", None) == Decimal("100.02")
    assert getattr(repeg, "fill_tag", None) == "fill race"

    # Symbol lock must not be released, reconcile must be requested, and guard must arm
    # for exact partial_qty.
    lock_after_repeg = seen["lock_after_repeg"]
    assert isinstance(lock_after_repeg, dict) and lock_after_repeg.get(_SYM) == acct
    assert seen["reconcile_after_repeg"] >= 1
    guard = seen["guard"]
    assert guard is not None
    assert Decimal(str(guard.parent.filled_qty)) == partial_qty
    assert Decimal(str(guard.parent.filled_avg_price)) == Decimal("100.02")
    assert _resting_stop_cover_qty(sim, _SYM) == partial_qty

    lane = run.farm.lanes[acct]
    assert lane.counters.get("broker_reason_cancel_422_fill_race_42210000", 0) == 1
    assert run.status["supervision_faults"]["process"] == 0


# ---------------------------------------------------------------------------
# Test 3: stale-rest cancel (cancel_entry_rest path) answered 422 reads back,
# re-raises nothing, and records the read state.
# ---------------------------------------------------------------------------


def test_3_stale_rest_cancel_entry_rest_422_fill_race_reads_back_no_raise(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(execution, "LEDGER_REBUILD_MIN_INTERVAL_SECS", 3600.0)
    sims = ladder._resting_sims(session="PRE_MARKET")
    sim = sims[_ACCOUNT]
    sim.set_price(_SYM, "100.05")
    seen: dict[str, Any] = {}

    def submit_entry(ctx: SimpleNamespace) -> None:
        placed = ctx.farm.lanes[_ACCOUNT].submit_guarded_entry(
            symbol=_SYM,
            side="LONG",
            ref_price=Decimal("100.05"),
            session="PRE_MARKET",
            client_order_id="noesis-item1231-stale-rest-race",
        )
        assert placed is not None
        seen["order_id"] = placed["broker_order_id"]
        seen["qty"] = Decimal(str(placed["qty"]))

    def age_and_race(ctx: SimpleNamespace) -> None:
        oid = seen["order_id"]
        ladder._backdate(sim._orders[UUID(str(oid))], 61.0)
        ladder._backdate(ctx.guards[_SYM].parent, 61.0)
        _install_cancel_race(sim, action=lambda o: sim.fill(o, price="100.05"))

    def inspect_after(ctx: SimpleNamespace) -> None:
        seen["guard"] = ctx.guards.get(_SYM)

    run = ladder._supervise(
        tmp_path,
        sims,
        {3: submit_entry, 6: age_and_race, 10: inspect_after},
        ticks=11,
    )

    lane = run.farm.lanes[_ACCOUNT]
    assert run.status["stop_coverage"]["reconcile_faults"] == 0
    assert lane.counters.get("exit_cancel_422_entry", 0) == 0
    assert lane.counters.get("broker_reason_cancel_422_fill_race_42210000", 0) == 1
    guard = seen["guard"]
    assert guard is not None
    assert guard.parent.status.value == "filled"
    assert Decimal(str(guard.parent.filled_qty)) == seen["qty"]
    assert Decimal(str(guard.parent.filled_avg_price)) == Decimal("100.05")
    assert _resting_stop_cover_qty(sim, _SYM) == seen["qty"]


# ---------------------------------------------------------------------------
# Test 4: each of the three unwrapped broker_cancel call sites given a 422
# fill race raises no fault (one test per call site, plus Addendum 1 notes).
# ---------------------------------------------------------------------------


def _pending_handoff_setup(
    tmp_path: Path,
) -> tuple[FaultInjectingAlpacaSim, pf.PaperFarmCoordinator, execution.Guard, str, Decimal]:
    sims = tiers._paper_sims()
    sim = sims[_ACCOUNT] = FaultInjectingAlpacaSim(
        session="RTH", start=datetime.now(UTC), auto_fill=False
    )
    sim.set_price(_SYM, "100.00")
    farm = pf.PaperFarmCoordinator(tmp_path, alpaca_clients=sims)
    lane = farm.lanes[_ACCOUNT]
    cid = "noesis-item1231-handoff-18190"
    placed = lane.submit_guarded_entry(
        symbol=_SYM,
        side="LONG",
        ref_price=Decimal("100.00"),
        session="RTH",
        client_order_id=cid,
    )
    assert placed is not None
    oid = str(placed["broker_order_id"])
    qty = Decimal(str(placed["qty"]))
    # Age the resting order past ENTRY_UNFILLED_REST_CANCEL_SECS so 18190 cancels it.
    sim._orders[UUID(oid)].created_at = sim.now - timedelta(seconds=65)
    sim._orders[UUID(oid)].submitted_at = sim.now - timedelta(seconds=65)
    guard = execution.Guard(
        lane=lane,
        client_id=cid,
        symbol=_SYM,
        side="LONG",
        initial=Decimal(str(placed["stop_price"])),
        stop=Decimal(str(placed["stop_price"])),
        natr=Decimal("0.015"),
        entered_session="RTH",
        triggered=False,
        parent=SimpleNamespace(
            id=oid,
            client_order_id=cid,
            symbol=_SYM,
            status=SimpleNamespace(value="new"),
            filled_qty="0",
            filled_avg_price=None,
            legs=[],
        ),
        pending_entry_qty=qty,
    )
    return sim, farm, guard, oid, qty


def test_4a_unwrapped_cancel_18190_entry_handoff_422_fill_race_no_fault_control(
    tmp_path: Path,
) -> None:
    """Addendum 1 #1: execution.py:18190 is already wrapped by try@18138/except@18250.

    Passing control at base verifying no exception escapes on a 422 fill race.
    """
    sim, _farm, guard, _oid, _qty = _pending_handoff_setup(tmp_path)
    _install_cancel_race(sim, action=lambda o: sim.fill(o, price="100.00"))
    # Must raise no exception (passes both on base and after fix).
    execution._reconcile_entry_handoff(
        guard,
        sim.get_all_positions(),
        sim.get_orders(),
        sim.now,
    )


def test_4a_unwrapped_cancel_18190_entry_handoff_422_fill_race_reads_back_state(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Verify execution.py:18190 reads back on 422 fill race, records state, and logs no fault."""
    sim, _farm, guard, _oid, qty = _pending_handoff_setup(tmp_path)
    _install_cancel_race(sim, action=lambda o: sim.fill(o, price="100.00"))
    with caplog.at_level("WARNING", logger="tier0_sota.live.execution"):
        execution._reconcile_entry_handoff(
            guard,
            sim.get_all_positions(),
            sim.get_orders(),
            sim.now,
        )
    assert not any("Entry handoff unresolved" in r.getMessage() for r in caplog.records)
    assert guard.parent.status.value == "filled"
    assert Decimal(str(guard.parent.filled_qty)) == qty
    assert Decimal(str(guard.parent.filled_avg_price)) == Decimal("100.00")
    assert guard.lane.counters.get("broker_reason_cancel_422_fill_race_42210000", 0) == 1


def test_4b_unwrapped_cancel_18889_restore_guards_422_fill_race_no_fault(
    tmp_path: Path,
) -> None:
    """Call site execution.py:18889 (restore_guards with cancel_rest=None) stops raising on 422."""
    sims = tiers._paper_sims()
    sim = sims[_ACCOUNT] = FaultInjectingAlpacaSim(
        session="PRE_MARKET", start=datetime.now(UTC), auto_fill=False
    )
    sim.set_price(_SYM, "100.05")
    farm = pf.PaperFarmCoordinator(tmp_path, alpaca_clients=sims)
    lane = farm.lanes[_ACCOUNT]
    placed = lane.submit_guarded_entry(
        symbol=_SYM,
        side="LONG",
        ref_price=Decimal("100.05"),
        session="PRE_MARKET",
        client_order_id="noesis-item1231-restore-18889",
    )
    assert placed is not None
    oid = str(placed["broker_order_id"])
    qty = Decimal(str(placed["qty"]))
    ladder._backdate(sim._orders[UUID(oid)], 65.0)
    _install_cancel_race(sim, action=lambda o: sim.fill(o, price="100.05"))

    # Startup restore (cancel_rest=None) must read back and NOT raise on 422 fill race.
    guards = execution.restore_guards(farm, {acct: {} for acct in farm.lanes}, cancel_rest=None)

    assert _SYM in guards
    guard = guards[_SYM]
    assert guard.parent.status.value == "filled"
    assert Decimal(str(guard.parent.filled_qty)) == qty
    assert Decimal(str(guard.parent.filled_avg_price)) == Decimal("100.05")
    assert lane.counters.get("broker_reason_cancel_422_fill_race_42210000", 0) == 1


def test_4c_unwrapped_cancel_8854_trigger_supervised_stop_422_fill_race_no_fault(
    tmp_path: Path,
) -> None:
    """Call site paper_farm.py:8854 (trigger_supervised_stop; unreachable in src/scripts)."""
    sims = tiers._paper_sims()
    sim = sims[_ACCOUNT] = FaultInjectingAlpacaSim(
        session="PRE_MARKET", start=datetime.now(UTC), auto_fill=False
    )
    sim.set_price(_SYM, "100.00")
    farm = pf.PaperFarmCoordinator(tmp_path, alpaca_clients=sims)
    lane = farm.lanes[_ACCOUNT]
    placed = lane.submit_guarded_entry(
        symbol=_SYM,
        side="LONG",
        ref_price=Decimal("100.00"),
        session="PRE_MARKET",
        client_order_id="noesis-item1231-sup-8854",
    )
    assert placed is not None
    oid = str(placed["broker_order_id"])
    full_qty = int(placed["qty"])
    assert full_qty >= 2
    # Partially fill 1 share so state is partially_filled and trigger_supervised_stop cancels rest.
    sim.fill_partial(oid, 1, price="100.00")
    stop_px = Decimal(str(placed["stop_price"]))
    sim.set_price(_SYM, str(stop_px - Decimal("0.10")))
    _install_cancel_race(sim, action=lambda o: sim.fill(o, price="100.00"))

    res = lane.trigger_supervised_stop(oid, trigger_px=stop_px - Decimal("0.10"), now_s=1000.0)

    assert res is not None
    assert lane.counters.get("broker_reason_cancel_422_fill_race_42210000", 0) == 1
    exit_order = sim.inspect_order(res["exit_order_id"])
    assert int(Decimal(str(exit_order.qty))) == full_qty


# ---------------------------------------------------------------------------
# Test 5: failed read-back records "cancel outcome unknown" and reads position
# immediately, deciding what is guarded; never records unfilled by default.
# ---------------------------------------------------------------------------


def test_5_cancel_422_failed_readback_records_unknown_and_reads_position(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Part A: supervisor path when position read finds 5 held shares.
    sims = ladder._resting_sims(session="PRE_MARKET")
    sim = sims[_ACCOUNT]
    sim.set_price(_SYM, "100.03")

    held_qty = Decimal("5")
    seen: dict[str, Any] = {
        "outcomes": [],
        "repegs": [],
        "pos_reads": [],
        "lock_after": None,
        "reconcile_after_repeg": 0,
    }
    real_reconcile = execution.reconcile_pending_entry_repeg
    real_ensure = execution.ensure_native_protective_stops

    def spy_reconcile(repeg: execution.PendingEntryRepeg, *args: Any, **kwargs: Any) -> str:
        outcome = real_reconcile(repeg, *args, **kwargs)
        seen["outcomes"].append(outcome)
        seen["repegs"].append(repeg)
        return outcome

    def spy_ensure(*args: Any, **kwargs: Any) -> list[str]:
        if seen["outcomes"]:
            seen["reconcile_after_repeg"] += 1
        return real_ensure(*args, **kwargs)

    monkeypatch.setattr(execution, "reconcile_pending_entry_repeg", spy_reconcile)
    monkeypatch.setattr(execution, "ensure_native_protective_stops", spy_ensure)

    for lane_sim in sims.values():
        lane_sim.set_price(_SYM, "100.03")
        orig_get_pos = lane_sim.get_open_position

        def spy_get_pos(symbol_or_asset_id: Any, orig: Any = orig_get_pos) -> Any:
            seen["pos_reads"].append(str(symbol_or_asset_id))
            return orig(symbol_or_asset_id)

        lane_sim.get_open_position = spy_get_pos  # type: ignore[method-assign]

        def race_and_fail_readback(oid: Any, s: FaultInjectingAlpacaSim = lane_sim) -> None:
            s.fill_partial(oid, held_qty, price="100.03")
            s.external_cancel(oid)
            s.fail_next("get_order_by_id", 500, times=1)

        _install_cancel_race(lane_sim, action=race_and_fail_readback)

    def deliver_entry(ctx: SimpleNamespace) -> None:
        ctx.sip.deliver(_SYM, "100.03", datetime.now(UTC))

    def snapshot_after(ctx: SimpleNamespace) -> None:
        seen["lock_after"] = ctx.farm.symbol_lock.snapshot()
        seen["guard"] = ctx.guards.get(_SYM)

    run = tiers._run_p3_supervisor(
        tmp_path / "with_pos",
        sims,
        session="PRE_MARKET",
        ticks=7,
        script={2: deliver_entry, 6: snapshot_after},
        cadence=3600.0,
        scan_doc=_priority_scan_doc("PRE_MARKET"),
        constants={
            "PAPER_PRIORITY_FAST_FILL_TTL_SECS": 0.0,
            "GUARD_REST_POLL_SECS": 3600.0,
            "_minute_of_day_et": lambda _now: 11 * 60,
        },
    )

    assert seen["outcomes"], "TTL reconcile never ran"
    assert seen["outcomes"][0] == "CANCEL_OUTCOME_UNKNOWN"
    repeg = seen["repegs"][0]
    acct = repeg.lane.account
    sim = sims[acct]
    assert getattr(repeg, "cancel_outcome", None) == "cancel outcome unknown"
    assert _SYM in seen["pos_reads"]
    lock_after = seen["lock_after"]
    assert isinstance(lock_after, dict) and lock_after.get(_SYM) == acct
    assert seen["reconcile_after_repeg"] >= 1
    assert _resting_stop_cover_qty(sim, _SYM) == held_qty
    lane = run.farm.lanes[acct]
    assert lane.counters.get("cancel_outcome_unknown_total", 0) >= 1

    # Part B: failed read-back with 404 position read still records unknown, never unfilled.
    sims_flat = tiers._paper_sims()
    sim_flat = sims_flat[_ACCOUNT] = FaultInjectingAlpacaSim(
        session="PRE_MARKET", start=datetime.now(UTC), auto_fill=False
    )
    sim_flat.set_price(_SYM, "100.00")
    farm_flat = pf.PaperFarmCoordinator(tmp_path / "flat_pos", alpaca_clients=sims_flat)
    lane_flat = farm_flat.lanes[_ACCOUNT]
    placed_flat = lane_flat.submit_guarded_entry(
        symbol=_SYM,
        side="LONG",
        ref_price=Decimal("100.00"),
        session="PRE_MARKET",
        client_order_id="noesis-item1231-unknown-flat",
    )
    assert placed_flat is not None
    flat_pos_reads: list[str] = []
    orig_flat_pos = sim_flat.get_open_position

    def spy_flat_pos(sym_arg: Any) -> Any:
        flat_pos_reads.append(str(sym_arg))
        return orig_flat_pos(sym_arg)

    sim_flat.get_open_position = spy_flat_pos  # type: ignore[method-assign]
    _install_cancel_race(
        sim_flat,
        action=lambda _oid: sim_flat.fail_next("get_order_by_id", 500, times=1),
        message="order cannot be canceled",
    )
    tracker_flat = execution.PendingEntryRepeg(
        lane=lane_flat,
        symbol=_SYM,
        side="LONG",
        session="PRE_MARKET",
        client_order_id="noesis-item1231-unknown-flat",
        broker_order_id=str(placed_flat["broker_order_id"]),
        initial_limit_price=Decimal("100.00"),
        current_limit_price=Decimal("100.00"),
        hard_limit_price=Decimal("100.10"),
        qty=int(placed_flat["qty"]),
        max_repegs=1,
        cadence_secs=1.5,
        last_repeg_mono=10.0,
        submitted_mono=10.0,
        ttl_secs=4.0,
        is_priority_fast_fill=True,
    )
    outcome_flat = execution.reconcile_pending_entry_repeg(
        tracker_flat, data=None, feed=DataFeed.SIP, now_mono=15.0, now_s=1000.0
    )
    assert outcome_flat == "CANCEL_OUTCOME_UNKNOWN"
    assert getattr(tracker_flat, "cancel_outcome", None) == "cancel outcome unknown"
    assert flat_pos_reads == [_SYM]
    assert lane_flat.counters.get("cancel_outcome_unknown_total", 0) == 1


# ---------------------------------------------------------------------------
# Test 6: refusal counter puts a fill race in the fill_race class keyed on
# 422 + read-back state (not message words). Negative control: a 422 whose
# read-back shows no fill keeps its current class.
# ---------------------------------------------------------------------------


def test_6_refusal_counter_classifies_fill_race_by_readback_not_message_words(
    tmp_path: Path,
) -> None:
    sims = tiers._paper_sims()
    sim = sims[_ACCOUNT] = FaultInjectingAlpacaSim(
        session="PRE_MARKET", start=datetime.now(UTC), auto_fill=False
    )
    sim.set_price(_SYM, "100.00")
    sim.set_price("AMD", "50.00")
    farm = pf.PaperFarmCoordinator(tmp_path, alpaca_clients=sims)
    lane = farm.lanes[_ACCOUNT]

    def _submit_and_tracker(
        sym: str, cid: str, price: str
    ) -> tuple[str, execution.PendingEntryRepeg]:
        placed = lane.submit_guarded_entry(
            symbol=sym,
            side="LONG",
            ref_price=Decimal(price),
            session="PRE_MARKET",
            client_order_id=cid,
            max_qty=10,
        )
        assert placed is not None
        oid = str(placed["broker_order_id"])
        tracker = execution.PendingEntryRepeg(
            lane=lane,
            symbol=sym,
            side="LONG",
            session="PRE_MARKET",
            client_order_id=cid,
            broker_order_id=oid,
            initial_limit_price=Decimal(price),
            current_limit_price=Decimal(price),
            hard_limit_price=Decimal(price),
            qty=int(placed["qty"]),
            max_repegs=1,
            cadence_secs=1.5,
            last_repeg_mono=10.0,
            submitted_mono=10.0,
            ttl_secs=4.0,
            is_priority_fast_fill=True,
        )
        return oid, tracker

    # Positive case: message says "unable to cancel order" (normally order_state),
    # but read-back shows FILLED -> must classify as fill_race, NOT order_state.
    _oid_fill, tracker_fill = _submit_and_tracker(_SYM, "noesis-item1231-cnt-fill", "100.00")
    _install_cancel_race(
        sim,
        action=lambda o: sim.fill(o, price="100.00"),
        message="unable to cancel order",
    )
    out_fill = execution.reconcile_pending_entry_repeg(
        tracker_fill, data=None, feed=DataFeed.SIP, now_mono=15.0, now_s=1000.0
    )
    assert out_fill == "FILLED"
    assert lane.counters.get("broker_reason_cancel_422_fill_race_42210000", 0) == 1
    assert lane.counters.get("broker_reason_cancel_422_order_state_42210000", 0) == 0

    # Negative control 1: same message "unable to cancel order", read-back shows NEW (no fill)
    # -> must keep current class "order_state" and NOT increment fill_race.
    _oid_nofill_1, tracker_nf1 = _submit_and_tracker("AMD", "noesis-item1231-cnt-nofill-1", "50.00")
    _install_cancel_race(
        sim,
        action=lambda _o: None,
        message="unable to cancel order",
    )
    execution.reconcile_pending_entry_repeg(
        tracker_nf1, data=None, feed=DataFeed.SIP, now_mono=15.0, now_s=1001.0
    )
    assert lane.counters.get("broker_reason_cancel_422_order_state_42210000", 0) == 1
    assert lane.counters.get("broker_reason_cancel_422_fill_race_42210000", 0) == 1

    # Negative control 2: generic message "unprocessable entity", read-back shows CANCELED (0 fill)
    # -> must keep current class "other" and NOT increment fill_race.
    sim.set_price("META", "200.00")
    _oid_nofill_2, tracker_nf2 = _submit_and_tracker(
        "META", "noesis-item1231-cnt-nofill-2", "200.00"
    )
    _install_cancel_race(
        sim,
        action=lambda o: sim.external_cancel(o),
        message="unprocessable entity",
    )
    out_nf2 = execution.reconcile_pending_entry_repeg(
        tracker_nf2, data=None, feed=DataFeed.SIP, now_mono=15.0, now_s=1002.0
    )
    assert out_nf2 == "TTL_CANCELED_UNFILLED"
    assert lane.counters.get("broker_reason_cancel_422_other_42210000", 0) == 1
    assert lane.counters.get("broker_reason_cancel_422_fill_race_42210000", 0) == 1

    # Positive case 2: generic message "unprocessable entity" (normally "other"),
    # but read-back shows partial fill -> must classify as fill_race, NOT other.
    sim.set_price("AAPL", "150.00")
    _oid_part, tracker_part = _submit_and_tracker("AAPL", "noesis-item1231-cnt-part", "150.00")

    def _partial_cancel_race(oid: Any) -> None:
        sim.fill_partial(oid, 2, price="150.00")
        sim.external_cancel(oid)

    _install_cancel_race(
        sim,
        action=_partial_cancel_race,
        message="unprocessable entity",
    )
    out_part = execution.reconcile_pending_entry_repeg(
        tracker_part, data=None, feed=DataFeed.SIP, now_mono=15.0, now_s=1003.0
    )
    assert out_part == "TTL_CANCELED_PARTIAL"
    assert lane.counters.get("broker_reason_cancel_422_fill_race_42210000", 0) == 2
    assert lane.counters.get("broker_reason_cancel_422_other_42210000", 0) == 1
    assert lane.counters.get("broker_reason_cancel_422_order_state_42210000", 0) == 1


# ---------------------------------------------------------------------------
# Addendum 2 tests:
#   7. TTL cancel succeeds (2xx) with fill landing between read and cancel
#   8. TTL cancel answers 404 with fill landing between read and cancel
#   9. _end_lifecycle_when_flat holds canceled partial fill (filled_at=None)
#      within the 10 s fresh-fill settle window on a lagging flat position read
# ---------------------------------------------------------------------------


def test_7_ttl_cancel_success_reads_back_partial_fill_keeps_lock_and_requests_reconcile(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Addendum 2 #1: 2xx TTL cancel must still read back and record a racing partial fill."""
    delayed = ladder._resting_sims(session="PRE_MARKET")
    for broker in delayed.values():
        broker.set_price(_SYM, "100.04")
        broker.defer_cancels()
    locks: list[dict[str, str]] = []
    tiers._run_p3_supervisor(
        tmp_path / "delayed",
        delayed,
        session="PRE_MARKET",
        ticks=7,
        script={
            2: lambda c: c.sip.deliver(_SYM, "100.04", datetime.now(UTC)),
            6: lambda c: locks.append(c.farm.symbol_lock.snapshot()),
        },
        cadence=3600.0,
        scan_doc=_priority_scan_doc(),
        constants={
            "PAPER_PRIORITY_FAST_FILL_TTL_SECS": 0.0,
            "GUARD_REST_POLL_SECS": 3600.0,
            "_minute_of_day_et": lambda _: 660,
        },
    )
    assert _SYM in locks[0]
    sims = ladder._resting_sims(session="PRE_MARKET")
    partial_qty = Decimal("4")
    seen: dict[str, Any] = {
        "outcomes": [],
        "repegs": [],
        "lock_after_repeg": None,
        "reconcile_after_repeg": 0,
    }
    real_reconcile = execution.reconcile_pending_entry_repeg
    real_ensure = execution.ensure_native_protective_stops

    def spy_reconcile(repeg: execution.PendingEntryRepeg, *args: Any, **kwargs: Any) -> str:
        outcome = real_reconcile(repeg, *args, **kwargs)
        seen["outcomes"].append(outcome)
        seen["repegs"].append(repeg)
        return outcome

    def spy_ensure(*args: Any, **kwargs: Any) -> list[str]:
        if seen["outcomes"]:
            seen["reconcile_after_repeg"] += 1
        return real_ensure(*args, **kwargs)

    monkeypatch.setattr(execution, "reconcile_pending_entry_repeg", spy_reconcile)
    monkeypatch.setattr(execution, "ensure_native_protective_stops", spy_ensure)

    for lane_sim in sims.values():
        lane_sim.set_price(_SYM, "100.04")
        orig_cancel = lane_sim.cancel_order_by_id
        fired = {"done": False}

        def cancel_succeeds_after_partial_fill(
            order_id: Any,
            s: FaultInjectingAlpacaSim = lane_sim,
            orig: Any = orig_cancel,
            flag: dict[str, bool] = fired,
        ) -> Any:
            if not flag["done"]:
                flag["done"] = True
                # Partial fill lands between pre-cancel get_order_by_id and cancel,
                # then the cancel itself succeeds on the unfilled remainder (HTTP 2xx).
                s.fill_partial(order_id, partial_qty, price="100.04")
            return orig(order_id)

        lane_sim.cancel_order_by_id = cancel_succeeds_after_partial_fill  # type: ignore[method-assign]

    def deliver_entry(ctx: SimpleNamespace) -> None:
        ctx.sip.deliver(_SYM, "100.04", datetime.now(UTC))

    def snapshot_after(ctx: SimpleNamespace) -> None:
        seen["lock_after_repeg"] = ctx.farm.symbol_lock.snapshot()
        seen["guard"] = ctx.guards.get(_SYM)

    run = tiers._run_p3_supervisor(
        tmp_path,
        sims,
        session="PRE_MARKET",
        ticks=7,
        script={2: deliver_entry, 6: snapshot_after},
        cadence=3600.0,
        scan_doc=_priority_scan_doc("PRE_MARKET"),
        constants={
            "PAPER_PRIORITY_FAST_FILL_TTL_SECS": 0.0,
            "GUARD_REST_POLL_SECS": 3600.0,
            "_minute_of_day_et": lambda _now: 11 * 60,
        },
    )

    assert seen["outcomes"], "TTL reconcile never ran"
    assert seen["outcomes"][0] == "TTL_CANCELED_PARTIAL"
    repeg = seen["repegs"][0]
    acct = repeg.lane.account
    sim = sims[acct]
    assert getattr(repeg, "filled_qty", None) == partial_qty
    assert getattr(repeg, "filled_avg_price", None) == Decimal("100.04")
    lock_after_repeg = seen["lock_after_repeg"]
    assert isinstance(lock_after_repeg, dict) and lock_after_repeg.get(_SYM) == acct
    assert seen["reconcile_after_repeg"] >= 1
    guard = seen["guard"]
    assert guard is not None
    assert Decimal(str(guard.parent.filled_qty)) == partial_qty
    assert Decimal(str(guard.parent.filled_avg_price)) == Decimal("100.04")
    assert _resting_stop_cover_qty(sim, _SYM) == partial_qty
    assert run.status["supervision_faults"]["process"] == 0


def test_8_ttl_cancel_404_reads_back_partial_fill_keeps_lock_and_requests_reconcile(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Addendum 2 #1: 404 TTL cancel must read back and record a racing partial fill."""
    sims = ladder._resting_sims(session="PRE_MARKET")
    partial_qty = Decimal("4")
    seen: dict[str, Any] = {
        "outcomes": [],
        "repegs": [],
        "lock_after_repeg": None,
        "reconcile_after_repeg": 0,
    }
    real_reconcile = execution.reconcile_pending_entry_repeg
    real_ensure = execution.ensure_native_protective_stops

    def spy_reconcile(repeg: execution.PendingEntryRepeg, *args: Any, **kwargs: Any) -> str:
        outcome = real_reconcile(repeg, *args, **kwargs)
        seen["outcomes"].append(outcome)
        seen["repegs"].append(repeg)
        return outcome

    def spy_ensure(*args: Any, **kwargs: Any) -> list[str]:
        if seen["outcomes"]:
            seen["reconcile_after_repeg"] += 1
        return real_ensure(*args, **kwargs)

    monkeypatch.setattr(execution, "reconcile_pending_entry_repeg", spy_reconcile)
    monkeypatch.setattr(execution, "ensure_native_protective_stops", spy_ensure)

    for lane_sim in sims.values():
        lane_sim.set_price(_SYM, "100.06")
        orig_cancel = lane_sim.cancel_order_by_id
        fired = {"done": False}

        def cancel_404_after_partial_fill(
            order_id: Any,
            s: FaultInjectingAlpacaSim = lane_sim,
            orig: Any = orig_cancel,
            flag: dict[str, bool] = fired,
        ) -> Any:
            if not flag["done"]:
                flag["done"] = True
                s.fill_partial(order_id, partial_qty, price="100.06")
                s.external_cancel(order_id)
                raise _api_error(404, "order not found", code=40_410_000)
            return orig(order_id)

        lane_sim.cancel_order_by_id = cancel_404_after_partial_fill  # type: ignore[method-assign]

    def deliver_entry(ctx: SimpleNamespace) -> None:
        ctx.sip.deliver(_SYM, "100.06", datetime.now(UTC))

    def snapshot_after(ctx: SimpleNamespace) -> None:
        seen["lock_after_repeg"] = ctx.farm.symbol_lock.snapshot()
        seen["guard"] = ctx.guards.get(_SYM)

    run = tiers._run_p3_supervisor(
        tmp_path,
        sims,
        session="PRE_MARKET",
        ticks=7,
        script={2: deliver_entry, 6: snapshot_after},
        cadence=3600.0,
        scan_doc=_priority_scan_doc("PRE_MARKET"),
        constants={
            "PAPER_PRIORITY_FAST_FILL_TTL_SECS": 0.0,
            "GUARD_REST_POLL_SECS": 3600.0,
            "_minute_of_day_et": lambda _now: 11 * 60,
        },
    )

    assert seen["outcomes"], "TTL reconcile never ran"
    assert seen["outcomes"][0] == "TTL_CANCELED_PARTIAL"
    repeg = seen["repegs"][0]
    acct = repeg.lane.account
    sim = sims[acct]
    assert getattr(repeg, "filled_qty", None) == partial_qty
    assert getattr(repeg, "filled_avg_price", None) == Decimal("100.06")
    lock_after_repeg = seen["lock_after_repeg"]
    assert isinstance(lock_after_repeg, dict) and lock_after_repeg.get(_SYM) == acct
    assert seen["reconcile_after_repeg"] >= 1
    guard = seen["guard"]
    assert guard is not None
    assert Decimal(str(guard.parent.filled_qty)) == partial_qty
    assert Decimal(str(guard.parent.filled_avg_price)) == Decimal("100.06")
    assert _resting_stop_cover_qty(sim, _SYM) == partial_qty
    assert run.status["supervision_faults"]["process"] == 0


def test_9_end_lifecycle_when_flat_holds_canceled_partial_fill_without_filled_at_in_settle_window(
    tmp_path: Path,
) -> None:
    """Addendum 2 #2: canceled partial fill (filled_at=None) must stay open during settle lag."""
    sims = tiers._paper_sims()
    sim = sims[_ACCOUNT] = FaultInjectingAlpacaSim(
        session="PRE_MARKET", start=datetime.now(UTC), auto_fill=False
    )
    sim.set_price(_SYM, "100.00")
    farm = pf.PaperFarmCoordinator(tmp_path, alpaca_clients=sims)
    lane = farm.lanes[_ACCOUNT]
    cid = "noesis-item1231-lagging-flat"
    placed = lane.submit_guarded_entry(
        symbol=_SYM,
        side="LONG",
        ref_price=Decimal("100.00"),
        session="PRE_MARKET",
        client_order_id=cid,
        max_qty=10,
    )
    assert placed is not None
    now_utc = datetime.now(UTC)
    parent = SimpleNamespace(
        id=str(placed["broker_order_id"]),
        client_order_id=cid,
        symbol=_SYM,
        status=OrderStatus.CANCELED,
        filled_qty="3",
        filled_avg_price="100.00",
        filled_at=None,
        canceled_at=now_utc - timedelta(seconds=2),
        updated_at=now_utc - timedelta(seconds=2),
        legs=[],
    )
    guard = execution.Guard(
        lane=lane,
        client_id=cid,
        symbol=_SYM,
        side="LONG",
        initial=Decimal(str(placed["stop_price"])),
        stop=Decimal(str(placed["stop_price"])),
        natr=Decimal("0.015"),
        entered_session="PRE_MARKET",
        triggered=False,
        parent=parent,
    )

    # Within the 10 s fresh-fill settle window, a lagging flat position read must NOT close.
    guard._end_lifecycle_when_flat()
    assert guard.lifecycle_closed is False
    with execution.open_bounded_duckdb(lane.duckdb_path, read_only=True) as db:
        row = db.execute(
            "SELECT closed_at FROM paper_entry_decisions WHERE client_order_id=?",
            [cid],
        ).fetchone()
    assert row is not None and row[0] is None

    # Once past the settle window, a genuinely flat position closes the lifecycle normally.
    parent.canceled_at = now_utc - timedelta(seconds=execution._FRESH_FILL_SETTLE_SECS + 5)
    parent.updated_at = parent.canceled_at
    guard.first_fill_utc = parent.canceled_at
    guard._end_lifecycle_when_flat()
    assert guard.lifecycle_closed is True
    with execution.open_bounded_duckdb(lane.duckdb_path, read_only=True) as db:
        row_after = db.execute(
            "SELECT closed_at FROM paper_entry_decisions WHERE client_order_id=?",
            [cid],
        ).fetchone()
    assert row_after is not None and row_after[0] is not None


# ---------------------------------------------------------------------------
# Addendum 3 test: a closed guard (with closed ledger row) while broker still
# holds shares is tagged LIFECYCLE_ENDED/UNMANAGED and adopted on the next
# coverage pass, respects REBUILD_SETTLING_RETRY_HOLD_SECS before adopting,
# and records adoption_skips when ineligible.
# ---------------------------------------------------------------------------


def test_10_closed_guard_with_held_shares_adopted_by_next_coverage_pass(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Addendum 3: closed guard with held shares is adopted by _reconcile_stop_coverage."""
    monkeypatch.setattr(execution, "LEDGER_REBUILD_MIN_INTERVAL_SECS", 3600.0)
    assert execution.STOP_COVERAGE_RECONCILE_SECS == 2.0
    assert execution.REBUILD_SETTLING_RETRY_HOLD_SECS == 12.0

    # --- Sub-case A: normal coverage pass (STOP_COVERAGE_RECONCILE_SECS = 2.0) ---
    clock_a = {"t": 1000.0}
    monkeypatch.setattr(execution.time, "monotonic", lambda: clock_a["t"])

    sims_a = ladder._resting_sims(session="PRE_MARKET")
    sim_a = sims_a[_ACCOUNT]
    sim_a.set_price(_SYM, "100.00")

    obs_a: dict[str, Any] = {
        "ensure_tags": [],
        "adopt_calls": 0,
        "pos_reads_during_pass": 0,
        "watching": False,
        "guard_after": None,
    }
    real_ensure = execution.ensure_native_protective_stops
    real_adopt = execution.adopt_unmanaged_broker_positions
    orig_get_positions_a = sim_a.get_all_positions

    def spy_ensure_a(*args: Any, **kwargs: Any) -> list[str]:
        tags = real_ensure(*args, **kwargs)
        if obs_a["watching"]:
            obs_a["ensure_tags"].append(list(tags))
        return tags

    def spy_adopt_a(*args: Any, **kwargs: Any) -> list[execution.Guard]:
        if obs_a["watching"]:
            obs_a["adopt_calls"] += 1
        return real_adopt(*args, **kwargs)

    def spy_get_pos_a() -> Any:
        if obs_a["watching"]:
            obs_a["pos_reads_during_pass"] += 1
        return orig_get_positions_a()

    monkeypatch.setattr(execution, "ensure_native_protective_stops", spy_ensure_a)
    monkeypatch.setattr(execution, "adopt_unmanaged_broker_positions", spy_adopt_a)
    sim_a.get_all_positions = spy_get_pos_a  # type: ignore[method-assign]

    def seed_entry_a(ctx: SimpleNamespace) -> None:
        lane = ctx.farm.lanes[_ACCOUNT]
        cid = "noesis-item1231-add3-closed"
        placed = lane.submit_guarded_entry(
            symbol=_SYM,
            side="LONG",
            ref_price=Decimal("100.00"),
            session="PRE_MARKET",
            client_order_id=cid,
            max_qty=10,
        )
        assert placed is not None
        oid = str(placed["broker_order_id"])
        sim_a.fill_partial(oid, 3, price="100.00")
        sim_a.external_cancel(oid)
        obs_a["cid"] = cid
        obs_a["oid"] = oid

    def close_guard_and_trigger_coverage_pass(ctx: SimpleNamespace) -> None:
        lane = ctx.farm.lanes[_ACCOUNT]
        cid = obs_a["cid"]
        # Simulate a prematurely closed guard + closed ledger row while broker holds 3 shares.
        # Cancel any resting stop so coverage pass must also re-arm after adoption.
        for o in tiers._resting_stops(sim_a, _SYM):
            sim_a.external_cancel(o.id)
        ctx.guards[_SYM].lifecycle_closed = True
        with execution.open_bounded_duckdb(lane.duckdb_path) as db:
            db.execute(
                "UPDATE paper_entry_decisions SET closed_at=current_timestamp "
                "WHERE client_order_id=?",
                [cid],
            )
        obs_a["watching"] = True
        clock_a["t"] += execution.STOP_COVERAGE_RECONCILE_SECS + 0.1

    def check_a(ctx: SimpleNamespace) -> None:
        obs_a["guard_after"] = ctx.guards.get(_SYM)

    tiers._run_p3_supervisor(
        tmp_path / "case_a",
        sims_a,
        session="PRE_MARKET",
        ticks=9,
        script={2: seed_entry_a, 5: close_guard_and_trigger_coverage_pass, 8: check_a},
        cadence=execution.STOP_COVERAGE_RECONCILE_SECS,
        scan_doc=tiers._scan_with_one_mover("PRE_MARKET", "LONG")[0],
        constants={"GUARD_REST_POLL_SECS": 3600.0, "_minute_of_day_et": lambda _now: 11 * 60},
    )

    flat_tags_a = [tag for batch in obs_a["ensure_tags"] for tag in batch]
    assert any(
        tag in (f"{_ACCOUNT}:{_SYM}:LIFECYCLE_ENDED", f"{_ACCOUNT}:{_SYM}:UNMANAGED")
        for tag in flat_tags_a
    ), flat_tags_a
    assert obs_a["adopt_calls"] >= 1
    # Coverage snapshot + rebuild position re-read (+ post-rebuild snapshot) => >= 2 reads.
    assert obs_a["pos_reads_during_pass"] >= 2
    guard_a = obs_a["guard_after"]
    assert guard_a is not None and not guard_a.lifecycle_closed
    assert _resting_stop_cover_qty(sim_a, _SYM) == Decimal("3")

    # --- Sub-case B: rebuild hold (REBUILD_SETTLING_RETRY_HOLD_SECS) delays adoption ---
    clock_b = {"t": 2000.0}
    monkeypatch.setattr(execution.time, "monotonic", lambda: clock_b["t"])
    monkeypatch.setattr(execution, "ensure_native_protective_stops", real_ensure)
    monkeypatch.setattr(execution, "adopt_unmanaged_broker_positions", real_adopt)

    sims_b = ladder._resting_sims(session="PRE_MARKET")
    sim_b = sims_b[_ACCOUNT]
    sim_b.set_price(_SYM, "100.00")
    obs_b: dict[str, Any] = {
        "during_hold_guard": None,
        "after_hold_guard": None,
        "adopt_calls_during_hold": 0,
        "adopt_calls_after_hold": 0,
        "phase": "setup",
    }

    def spy_adopt_b(*args: Any, **kwargs: Any) -> list[execution.Guard]:
        if obs_b["phase"] == "hold":
            obs_b["adopt_calls_during_hold"] += 1
        elif obs_b["phase"] == "after_hold":
            obs_b["adopt_calls_after_hold"] += 1
        return real_adopt(*args, **kwargs)

    monkeypatch.setattr(execution, "adopt_unmanaged_broker_positions", spy_adopt_b)
    orig_get_pos_b = sim_b.get_all_positions
    lag_flat = {"active": False}

    def lagging_positions_b() -> Any:
        if lag_flat["active"]:
            return []
        return orig_get_pos_b()

    sim_b.get_all_positions = lagging_positions_b  # type: ignore[method-assign]

    def seed_settling_hold(ctx: SimpleNamespace) -> None:
        # Step 1: submit & fill entry while position read lags flat, causing a rebuild
        # that leaves ALPACA_PA1:NVDA unresolved ("a fill still settling") and puts it
        # on REBUILD_SETTLING_RETRY_HOLD_SECS (12.0 s).
        lane = ctx.farm.lanes[_ACCOUNT]
        cid = "noesis-item1231-add3-hold"
        placed = lane.submit_guarded_entry(
            symbol=_SYM,
            side="LONG",
            ref_price=Decimal("100.00"),
            session="PRE_MARKET",
            client_order_id=cid,
            max_qty=10,
        )
        assert placed is not None
        oid = str(placed["broker_order_id"])
        sim_b.fill(oid, price="100.00")
        parent = sim_b.get_order_by_id(oid)
        parent.filled_at = datetime.now(UTC)
        sim_b._orders[UUID(oid)].filled_at = parent.filled_at
        ctx.guards[_SYM] = execution.Guard(
            lane=lane,
            client_id=cid,
            symbol=_SYM,
            side="LONG",
            initial=Decimal(str(placed["stop_price"])),
            stop=Decimal(str(placed["stop_price"])),
            natr=Decimal("0.015"),
            entered_session="PRE_MARKET",
            triggered=False,
            parent=parent,
        )
        obs_b["cid"] = cid
        lag_flat["active"] = True
        clock_b["t"] += execution.STOP_COVERAGE_RECONCILE_SECS + 0.1

    def close_and_reveal_during_hold(ctx: SimpleNamespace) -> None:
        # Hold is now active for 12 s. Close guard + ledger row and stop lagging positions.
        lane = ctx.farm.lanes[_ACCOUNT]
        lag_flat["active"] = False
        ctx.guards[_SYM].lifecycle_closed = True
        with execution.open_bounded_duckdb(lane.duckdb_path) as db:
            db.execute(
                "UPDATE paper_entry_decisions SET closed_at=current_timestamp "
                "WHERE client_order_id=?",
                [obs_b["cid"]],
            )
        obs_b["phase"] = "hold"
        # Advance 3 s (> 2 s coverage cadence, but still inside the 12 s settling hold).
        clock_b["t"] += 3.0

    def inspect_during_hold_and_expire(ctx: SimpleNamespace) -> None:
        obs_b["during_hold_guard"] = ctx.guards.get(_SYM)
        obs_b["phase"] = "after_hold"
        # Expire the 12 s REBUILD_SETTLING_RETRY_HOLD_SECS hold.
        clock_b["t"] += execution.REBUILD_SETTLING_RETRY_HOLD_SECS + 1.0

    def inspect_after_hold(ctx: SimpleNamespace) -> None:
        obs_b["after_hold_guard"] = ctx.guards.get(_SYM)

    tiers._run_p3_supervisor(
        tmp_path / "case_b",
        sims_b,
        session="PRE_MARKET",
        ticks=11,
        script={
            3: seed_settling_hold,
            5: close_and_reveal_during_hold,
            7: inspect_during_hold_and_expire,
            10: inspect_after_hold,
        },
        cadence=execution.STOP_COVERAGE_RECONCILE_SECS,
        scan_doc=tiers._scan_with_one_mover("PRE_MARKET", "LONG")[0],
        constants={"GUARD_REST_POLL_SECS": 3600.0, "_minute_of_day_et": lambda _now: 11 * 60},
    )

    # Adoption waited while the settling hold was active.
    assert obs_b["adopt_calls_during_hold"] == 0
    assert obs_b["during_hold_guard"] is not None and obs_b["during_hold_guard"].lifecycle_closed
    # Next pass after hold expiry adopted the held position into guards.
    assert obs_b["adopt_calls_after_hold"] >= 1
    guard_b = obs_b["after_hold_guard"]
    assert guard_b is not None and not guard_b.lifecycle_closed
    assert _resting_stop_cover_qty(sim_b, _SYM) == Decimal("10")

    # --- Sub-case C: adoption_skips leaves ineligible position unguarded & reported ---
    clock_c = {"t": 3000.0}
    monkeypatch.setattr(execution.time, "monotonic", lambda: clock_c["t"])
    monkeypatch.setattr(execution, "adopt_unmanaged_broker_positions", real_adopt)

    sims_c = ladder._resting_sims(session="PRE_MARKET")
    sim_c = sims_c[_ACCOUNT]
    sim_c.set_price(_SYM, "100.00")
    # Mark asset untradable so _adoption_ineligible_reason returns ASSET_NOT_TRADABLE.
    orig_get_asset_c = sim_c.get_asset
    untradable_flag = {"on": False}

    def spy_asset_c(symbol_or_asset_id: Any) -> Any:
        asset = orig_get_asset_c(symbol_or_asset_id)
        if untradable_flag["on"] and str(symbol_or_asset_id).upper() == _SYM:
            return SimpleNamespace(
                symbol=_SYM,
                tradable=False,
                shortable=False,
                easy_to_borrow=False,
                marginable=False,
                fractionable=False,
            )
        return asset

    sim_c.get_asset = spy_asset_c  # type: ignore[method-assign]
    obs_c: dict[str, Any] = {"guard_after": None}

    def close_and_mark_untradable(ctx: SimpleNamespace) -> None:
        lane = ctx.farm.lanes[_ACCOUNT]
        cid = "noesis-item1231-add3-skip"
        placed = lane.submit_guarded_entry(
            symbol=_SYM,
            side="LONG",
            ref_price=Decimal("100.00"),
            session="PRE_MARKET",
            client_order_id=cid,
            max_qty=10,
        )
        assert placed is not None
        oid = str(placed["broker_order_id"])
        sim_c.fill_partial(oid, 3, price="100.00")
        sim_c.external_cancel(oid)
        closed_guard = execution.Guard(
            lane=lane,
            client_id=cid,
            symbol=_SYM,
            side="LONG",
            initial=Decimal(str(placed["stop_price"])),
            stop=Decimal(str(placed["stop_price"])),
            natr=Decimal("0.015"),
            entered_session="PRE_MARKET",
            triggered=False,
            parent=sim_c.get_order_by_id(oid),
        )
        closed_guard.lifecycle_closed = True
        ctx.guards[_SYM] = closed_guard
        with execution.open_bounded_duckdb(lane.duckdb_path) as db:
            db.execute(
                "UPDATE paper_entry_decisions SET closed_at=current_timestamp "
                "WHERE client_order_id=?",
                [cid],
            )
        untradable_flag["on"] = True
        clock_c["t"] += execution.STOP_COVERAGE_RECONCILE_SECS + 0.1

    def inspect_skip(ctx: SimpleNamespace) -> None:
        obs_c["guard_after"] = ctx.guards.get(_SYM)

    run_c = tiers._run_p3_supervisor(
        tmp_path / "case_c",
        sims_c,
        session="PRE_MARKET",
        ticks=7,
        script={3: close_and_mark_untradable, 6: inspect_skip},
        cadence=execution.STOP_COVERAGE_RECONCILE_SECS,
        scan_doc=tiers._scan_with_one_mover("PRE_MARKET", "LONG")[0],
        constants={"GUARD_REST_POLL_SECS": 3600.0, "_minute_of_day_et": lambda _now: 11 * 60},
    )

    assert obs_c["guard_after"] is None
    skips = run_c.status["stop_coverage"]["adoption_skipped"]
    assert skips[f"{_ACCOUNT}:{_SYM}"]["reason"] == "ASSET_NOT_TRADABLE"


# ---------------------------------------------------------------------------
# Addenda 4 & 5 test: skipped adoption cases (ineligible ASSET_NOT_TRADABLE
# and FRACTIONAL_ONLY, unreadable prices where _parse_position_for_adoption
# returns None, and other-lane guard skip) are all named as gaps with their
# cover class in the published coverage record on the next coverage pass.
# ---------------------------------------------------------------------------


def _read_published_coverage(root: Path) -> dict[str, Any]:
    import json

    path = root / "manifests" / execution.LOSSLESS_COVERAGE_MANIFEST
    assert path.is_file(), f"Published coverage record missing: {path}"
    return json.loads(path.read_text(encoding="utf-8"))


def test_11_skipped_adoption_cases_named_as_gaps_in_coverage_record(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Addenda 4 & 5: ineligible, unreadable-price, and other-lane skips appear as coverage gaps."""
    monkeypatch.setattr(execution, "LEDGER_REBUILD_MIN_INTERVAL_SECS", 3600.0)

    def _row_for(doc: dict[str, Any], acct: str, sym: str) -> dict[str, Any]:
        matches = [
            r for r in doc["share_protection_table"] if r["account"] == acct and r["symbol"] == sym
        ]
        assert len(matches) == 1, (acct, sym, doc["share_protection_table"])
        return matches[0]

    # --- Case 1a: Ineligible skip (ASSET_NOT_TRADABLE) ---
    clock = {"t": 4000.0}
    monkeypatch.setattr(execution.time, "monotonic", lambda: clock["t"])
    sims_untradable = ladder._resting_sims(session="PRE_MARKET")
    sim_u = sims_untradable[_ACCOUNT]
    sim_u.set_price(_SYM, "100.00")
    orig_asset_u = sim_u.get_asset
    untradable = {"on": False}

    def asset_u(symbol_or_asset_id: Any) -> Any:
        asset = orig_asset_u(symbol_or_asset_id)
        if untradable["on"] and str(symbol_or_asset_id).upper() == _SYM:
            return SimpleNamespace(
                symbol=_SYM,
                tradable=False,
                shortable=False,
                easy_to_borrow=False,
                marginable=False,
                fractionable=False,
            )
        return asset

    sim_u.get_asset = asset_u  # type: ignore[method-assign]

    def seed_untradable(ctx: SimpleNamespace) -> None:
        lane = ctx.farm.lanes[_ACCOUNT]
        cid = "noesis-item1231-add4-untradable"
        placed = lane.submit_guarded_entry(
            symbol=_SYM,
            side="LONG",
            ref_price=Decimal("100.00"),
            session="PRE_MARKET",
            client_order_id=cid,
            max_qty=10,
        )
        assert placed is not None
        oid = str(placed["broker_order_id"])
        sim_u.fill_partial(oid, 3, price="100.00")
        sim_u.external_cancel(oid)
        closed = execution.Guard(
            lane=lane,
            client_id=cid,
            symbol=_SYM,
            side="LONG",
            initial=Decimal(str(placed["stop_price"])),
            stop=Decimal(str(placed["stop_price"])),
            natr=Decimal("0.015"),
            entered_session="PRE_MARKET",
            triggered=False,
            parent=sim_u.get_order_by_id(oid),
        )
        closed.lifecycle_closed = True
        ctx.guards[_SYM] = closed
        with execution.open_bounded_duckdb(lane.duckdb_path) as db:
            db.execute(
                "UPDATE paper_entry_decisions SET closed_at=current_timestamp "
                "WHERE client_order_id=?",
                [cid],
            )
        untradable["on"] = True
        clock["t"] += execution.STOP_COVERAGE_RECONCILE_SECS + 0.1

    root_u = tmp_path / "ineligible_untradable"
    run_u = tiers._run_p3_supervisor(
        root_u,
        sims_untradable,
        session="PRE_MARKET",
        ticks=7,
        script={3: seed_untradable, 5: lambda _ctx: clock.__setitem__("t", clock["t"] + 2.5)},
        cadence=execution.STOP_COVERAGE_RECONCILE_SECS,
        scan_doc=tiers._scan_with_one_mover("PRE_MARKET", "LONG")[0],
        constants={"GUARD_REST_POLL_SECS": 3600.0, "_minute_of_day_et": lambda _now: 11 * 60},
    )
    cov_u = _read_published_coverage(root_u)
    row_u = _row_for(cov_u, _ACCOUNT, _SYM)
    assert row_u["mode"] == "UNPROTECTED:NO_GUARD"
    assert row_u["unprotected_reason"] == "NO_GUARD"
    assert row_u["unprotected_shares_count"] == 3
    assert cov_u["all_shares_protected"] is False
    assert run_u.status["stop_coverage"]["adoption_skipped"][f"{_ACCOUNT}:{_SYM}"]["reason"] == (
        "ASSET_NOT_TRADABLE"
    )

    # --- Case 1b: Ineligible skip (FRACTIONAL_ONLY) ---
    clock_f = {"t": 5000.0}
    monkeypatch.setattr(execution.time, "monotonic", lambda: clock_f["t"])
    sims_frac = ladder._resting_sims(session="PRE_MARKET")
    sim_f = sims_frac[_ACCOUNT]
    sim_f.set_price(_SYM, "100.00")

    def seed_fractional(ctx: SimpleNamespace) -> None:
        lane = ctx.farm.lanes[_ACCOUNT]
        cid = "noesis-item1231-add4-frac"
        placed = lane.submit_guarded_entry(
            symbol=_SYM,
            side="LONG",
            ref_price=Decimal("100.00"),
            session="PRE_MARKET",
            client_order_id=cid,
            max_qty=10,
        )
        assert placed is not None
        oid = str(placed["broker_order_id"])
        sim_f.fill_partial(oid, Decimal("0.5"), price="100.00")
        sim_f.external_cancel(oid)
        closed = execution.Guard(
            lane=lane,
            client_id=cid,
            symbol=_SYM,
            side="LONG",
            initial=Decimal(str(placed["stop_price"])),
            stop=Decimal(str(placed["stop_price"])),
            natr=Decimal("0.015"),
            entered_session="PRE_MARKET",
            triggered=False,
            parent=sim_f.get_order_by_id(oid),
        )
        closed.lifecycle_closed = True
        ctx.guards[_SYM] = closed
        with execution.open_bounded_duckdb(lane.duckdb_path) as db:
            db.execute(
                "UPDATE paper_entry_decisions SET closed_at=current_timestamp "
                "WHERE client_order_id=?",
                [cid],
            )
        clock_f["t"] += execution.STOP_COVERAGE_RECONCILE_SECS + 0.1

    root_f = tmp_path / "ineligible_fractional"
    run_f = tiers._run_p3_supervisor(
        root_f,
        sims_frac,
        session="PRE_MARKET",
        ticks=7,
        script={3: seed_fractional, 5: lambda _ctx: clock_f.__setitem__("t", clock_f["t"] + 2.5)},
        cadence=execution.STOP_COVERAGE_RECONCILE_SECS,
        scan_doc=tiers._scan_with_one_mover("PRE_MARKET", "LONG")[0],
        constants={"GUARD_REST_POLL_SECS": 3600.0, "_minute_of_day_et": lambda _now: 11 * 60},
    )
    cov_f = _read_published_coverage(root_f)
    row_f = _row_for(cov_f, _ACCOUNT, _SYM)
    assert row_f["mode"] == "UNPROTECTED:FRACTIONAL_ONLY"
    assert Decimal(str(row_f["fractional_unprotected_qty"])) == Decimal("0.5")
    assert cov_f["all_shares_protected"] is False
    assert cov_f["fractional_protection_policy"]["has_unprotected_fractional"] is True
    assert run_f.status["stop_coverage"]["adoption_skipped"][f"{_ACCOUNT}:{_SYM}"]["reason"] == (
        "FRACTIONAL_ONLY"
    )

    # --- Case 2: No readable prices (_parse_position_for_adoption returns None) ---
    clock_p = {"t": 6000.0}
    monkeypatch.setattr(execution.time, "monotonic", lambda: clock_p["t"])
    sims_nopx = ladder._resting_sims(session="PRE_MARKET")
    sim_p = sims_nopx[_ACCOUNT]
    sim_p.set_price(_SYM, "100.00")
    blank_prices = {"on": False}
    orig_get_pos_p = sim_p.get_all_positions

    def positions_with_unreadable_prices() -> list[Any]:
        if blank_prices["on"]:
            return [
                SimpleNamespace(
                    symbol=_SYM,
                    qty="3",
                    qty_available="3",
                    side="long",
                    avg_entry_price=None,
                    current_price=None,
                    asset_class="us_equity",
                )
            ]
        return orig_get_pos_p()

    sim_p.get_all_positions = positions_with_unreadable_prices  # type: ignore[method-assign]
    assert (
        execution._parse_position_for_adoption(
            SimpleNamespace(
                symbol=_SYM, qty="3", side="long", avg_entry_price=None, current_price=None
            )
        )
        is None
    )

    def seed_unreadable_prices(ctx: SimpleNamespace) -> None:
        lane = ctx.farm.lanes[_ACCOUNT]
        cid = "noesis-item1231-add4-nopx"
        placed = lane.submit_guarded_entry(
            symbol=_SYM,
            side="LONG",
            ref_price=Decimal("100.00"),
            session="PRE_MARKET",
            client_order_id=cid,
            max_qty=10,
        )
        assert placed is not None
        oid = str(placed["broker_order_id"])
        sim_p.fill_partial(oid, 3, price="100.00")
        sim_p.external_cancel(oid)
        closed = execution.Guard(
            lane=lane,
            client_id=cid,
            symbol=_SYM,
            side="LONG",
            initial=Decimal(str(placed["stop_price"])),
            stop=Decimal(str(placed["stop_price"])),
            natr=Decimal("0.015"),
            entered_session="PRE_MARKET",
            triggered=False,
            parent=sim_p.get_order_by_id(oid),
        )
        closed.lifecycle_closed = True
        ctx.guards[_SYM] = closed
        with execution.open_bounded_duckdb(lane.duckdb_path) as db:
            db.execute(
                "UPDATE paper_entry_decisions SET closed_at=current_timestamp "
                "WHERE client_order_id=?",
                [cid],
            )
        blank_prices["on"] = True
        clock_p["t"] += execution.STOP_COVERAGE_RECONCILE_SECS + 0.1

    root_p = tmp_path / "unreadable_prices"
    tiers._run_p3_supervisor(
        root_p,
        sims_nopx,
        session="PRE_MARKET",
        ticks=7,
        script={
            3: seed_unreadable_prices,
            5: lambda _ctx: clock_p.__setitem__("t", clock_p["t"] + 2.5),
        },
        cadence=execution.STOP_COVERAGE_RECONCILE_SECS,
        scan_doc=tiers._scan_with_one_mover("PRE_MARKET", "LONG")[0],
        constants={"GUARD_REST_POLL_SECS": 3600.0, "_minute_of_day_et": lambda _now: 11 * 60},
    )
    cov_p = _read_published_coverage(root_p)
    row_p = _row_for(cov_p, _ACCOUNT, _SYM)
    assert row_p["mode"] == "UNPROTECTED:NO_GUARD"
    assert row_p["unprotected_reason"] == "NO_GUARD"
    assert row_p["unprotected_shares_count"] == 3
    assert f"{_ACCOUNT}:{_SYM}" in cov_p["entry_hold_positions"]
    assert cov_p["all_shares_protected"] is False

    # --- Case 3 (Addendum 5): Other-lane guard skip ---
    # Shares held on lane A (ALPACA_PA1) while an active guard exists on lane B (ALPACA_PA2).
    lane_a, lane_b = ladder._LANES[0], ladder._LANES[1]
    clock_o = {"t": 7000.0}
    monkeypatch.setattr(execution.time, "monotonic", lambda: clock_o["t"])
    sims_other = ladder._resting_sims(session="PRE_MARKET")
    sims_other[lane_a].set_price(_SYM, "100.00")
    sims_other[lane_b].set_price(_SYM, "100.00")

    def seed_other_lane_guard(ctx: SimpleNamespace) -> None:
        # Hold 3 shares on lane A (closed guard + closed ledger row) and active guard on lane B.
        sims_other[lane_a].open_position(_SYM, 3, "100.00")
        placed_b = ctx.farm.lanes[lane_b].submit_guarded_entry(
            symbol=_SYM,
            side="LONG",
            ref_price=Decimal("100.00"),
            session="PRE_MARKET",
            client_order_id="noesis-item1231-add5-laneb",
            max_qty=5,
        )
        assert placed_b is not None
        sims_other[lane_b].fill(placed_b["broker_order_id"], price="100.00")
        ctx.guards[_SYM] = execution.Guard(
            lane=ctx.farm.lanes[lane_b],
            client_id="noesis-item1231-add5-laneb",
            symbol=_SYM,
            side="LONG",
            initial=Decimal(str(placed_b["stop_price"])),
            stop=Decimal(str(placed_b["stop_price"])),
            natr=Decimal("0.015"),
            entered_session="PRE_MARKET",
            triggered=False,
            parent=sims_other[lane_b].get_order_by_id(placed_b["broker_order_id"]),
        )
        clock_o["t"] += execution.STOP_COVERAGE_RECONCILE_SECS + 0.1

    root_o = tmp_path / "other_lane_guard"
    tiers._run_p3_supervisor(
        root_o,
        sims_other,
        session="PRE_MARKET",
        ticks=7,
        script={
            3: seed_other_lane_guard,
            5: lambda _ctx: clock_o.__setitem__("t", clock_o["t"] + 2.5),
        },
        cadence=execution.STOP_COVERAGE_RECONCILE_SECS,
        scan_doc=tiers._scan_with_one_mover("PRE_MARKET", "LONG")[0],
        constants={"GUARD_REST_POLL_SECS": 3600.0, "_minute_of_day_et": lambda _now: 11 * 60},
    )
    cov_o = _read_published_coverage(root_o)
    row_o = _row_for(cov_o, lane_a, _SYM)
    assert row_o["mode"] == "UNPROTECTED:NO_GUARD"
    assert row_o["unprotected_reason"] == "NO_GUARD"
    assert row_o["unprotected_shares_count"] == 3
    assert f"{lane_a}:{_SYM}" in cov_o["entry_hold_positions"]
    assert cov_o["all_shares_protected"] is False


def test_risk_kernel_sha256_unchanged() -> None:
    risk_path = Path(__file__).resolve().parents[1] / "src" / "tier0_sota" / "risk.py"
    assert hashlib.sha256(risk_path.read_bytes()).hexdigest() == (
        "ad8071dcd4196c4c529c02107114ebfdda6692bc9d7c220031f1b19ea3e4d847"
    )
