"""Item 960 A4. Confirmed callers against in-memory Alpaca adapters only."""

from __future__ import annotations

import json
from datetime import timedelta
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest import mock

import pytest
from tests import test_live_tiers as tiers
from tests.alpaca_sim import FaultInjectingAlpacaSim as Sim

from tier0_sota.live import execution as ex
from tier0_sota.live import paper_farm as pf
from tier0_sota.tv import bridge

pytestmark = pytest.mark.usefixtures("no_live_broker_access")


def _confirmed(
    root: Path, case: str, *, live: bool = True, preview: bool = False
) -> tuple[Any, Any, Any]:
    session = "PRE_MARKET" if case == "offhours" else "RTH"
    sim = (tiers._live_sim if live else Sim)(
        session=session,
        auto_fill=case not in {"unfilled", "unknown", "pending_replace", "partially_filled"},
    )
    sim.set_price("NVDA", "100")
    farm: Any
    if live:
        farm, _ = tiers._live_farm(root / "live", sim)
    else:
        sims = tiers._paper_sims()
        sims["ALPACA_PA1"] = sim
        farm = pf.PaperFarmCoordinator(root, alpaca_clients=sims)
    payload = dict(
        schema_version="tier0.tv-alert.v1",
        ts_utc_ms=int(sim.now.timestamp() * 1000),
        bar_confirmed=True,
        symbol="NVDA",
        side="BUY",
        session=session,
        order_type="STOP_MARKET" if session == "RTH" else "STOP_LIMIT",
        trigger_price=100.0,
        stop_price=98.5,
        limit_collar_bps=0.0 if session == "RTH" else 35.0,
        natr_pct=0.015,
        trailing_schedule="tight_near_lossless",
        auto_reverse=True,
        auto_reentry=True,
        reentry_cooldown_secs=60,
        strategy_id="synthetic",
        qty=1,
        semi_auto_confirmed=False,
    )
    if case in {"pine", "publisher"}:
        payload["data_source"] = "tradingview_pine_v6"
    elif case != "no_source":
        payload["data_source"] = "alpaca_sip"
    if live:
        payload["venue_profile"] = ex.engine.LIVE_TIERED_VENUE_ID
    payload = bridge.validate_tv_alert_payload(payload, venue="ALPACA")
    payload["staged_at_utc"] = sim.now.isoformat()
    alert = payload["alert_id"]
    get = sim.get_order_by_id
    submit = sim.submit_order

    def accept(req: Any) -> Any:
        order = submit(req)
        if case in {"budget_0", "budget_1"}:
            lane = next(iter(farm.lanes.values()))
            now = sim.now.timestamp()
            left = int(case[-1])
            for _ in range(ex.unused_entry_modify_rpm_headroom(lane, now) - left):
                assert lane.rate_budget.try_consume(now, is_exit=False)
            return sim.inspect_order(order.id)
        if case == "unreadable":
            # The acknowledgement itself establishes exposure before the failed read.
            return sim.inspect_order(order.id)
        if case == "missing" and order.legs:
            sim.external_cancel(order.legs[0].id)
        return order

    def read(oid: Any, *a: Any, **kw: Any) -> Any:
        order = get(oid, *a, **kw)
        if case in {"unreadable", "unknown"}:
            raise TimeoutError("nested")
        if case in {"pending_replace", "partially_filled"}:
            return order.model_copy(update={"status": case})
        if not order.legs:
            return order
        child = order.legs[0]
        if case in {"missing", "other_list"}:
            order.legs = []
        elif case == "stale":
            order.legs = [child.model_copy(update={"id": "older-child"})]
        elif case == "older_created":
            earlier = order.created_at - timedelta(seconds=1)
            order.legs = [child.model_copy(update={"created_at": earlier})]
        elif case == "fill_skew":
            order.legs = [child.model_copy(update={"filled_qty": "1"})]
        elif case == "earlier_parent":
            order.legs = [child.model_copy(update={"parent_order_id": "other-generation"})]
        elif case == "replaced":
            order.legs = [child.model_copy(update={"replaced_by": "newer-child"})]
        elif case == "ambiguous":
            order.legs = [child, child.model_copy(update={"id": "another"})]
        elif case in {"pending_new", "pending_cancel", "rejected", "expired", "canceled", "held"}:
            order.legs = [child.model_copy(update={"status": case})]
        elif case == "partial":
            order.legs = [child.model_copy(update={"qty": "1"})]
        elif case == "wrong_side":
            order.legs = [child.model_copy(update={"side": "buy"})]
        elif case == "loose":
            order.legs = [child.model_copy(update={"stop_price": "90"})]
        return order

    kwargs: dict[str, Any] = dict(alert_id=alert, qty=3, now_utc=sim.now, dry_run=preview)
    quotes = tiers._FreshQuotes(sim.now)
    staged = root / "shared" if live else root
    staged.mkdir(parents=True, exist_ok=True)
    # Only the staging writer decides the contract form. Payload fields cannot override it.
    if case == "pine":
        with pytest.raises(ValueError, match="input_form"):
            bridge.TvAlertV1.model_validate({**payload, "input_form": "tv_decision11_intake"})
    contract = bridge.extract_active_preset_contract(
        payload, input_form="tv_decision11_intake" if case == "publisher" else "tv_alert_v1"
    )
    if case not in {"pine", "publisher", "no_source", "legacy"}:
        contract = bridge.staged_contract(payload, origin=bridge.PresetOrigin.SCAN)
        if case == "unknown_origin":
            contract["origin"] = "external"
        if case == "relabel":
            payload["data_source"] = "tradingview_pine_v6"
        if case == "declared":
            contract["market_data_source_policy"] = {"declared_data_source": "tradingview_pine_v6"}
    (staged / "staged_tv_presets.json").write_text(
        json.dumps({"presets": [payload], "preset_contracts_by_alert_id": {alert: contract}})
    )
    assert ex._load_staged_tv_preset(staged, alert)[0] == payload  # display stays available
    with (
        mock.patch.object(ex.runner, "verify_live_environment", return_value=False),
        mock.patch.object(ex, "cost_calibration_allows_entry", return_value=True),
        mock.patch.object(ex, "verify_paper_environment", return_value=None),
        mock.patch.object(ex, "PaperFarmCoordinator", return_value=farm),
        mock.patch.object(
            ex.ExtremeMoverScanner, "from_env", return_value=SimpleNamespace(data_client=quotes)
        ),
        mock.patch.object(sim, "get_order_by_id", read),
        mock.patch.object(sim, "submit_order", accept),
    ):
        if live:
            result = ex.submit_confirmed_tv_preset_live(
                root / "shared",
                live_manifest_dir=root / "live",
                farm=farm,
                data_client=quotes,
                expected_preset_sha256=ex._preset_sha256(payload),
                price_limit=Decimal("101"),
                **kwargs,
            )
        else:
            result = ex.submit_confirmed_tv_preset_paper(
                root, target_account="ALPACA_PA1", **kwargs
            )
    if not preview:
        methods = [call.name for call in sim.calls()]
        after = methods[methods.index("submit_order") + 1 :]
        if case.startswith("budget_"):
            assert after == ["get_order_by_id"] * int(case[-1])
        else:
            assert after in (["get_order_by_id"], ["get_order_by_id", "get_order_by_id"])
    return result, sim, farm


@pytest.mark.parametrize("live", [True, False])
def test_confirmed_fill_missing_child(tmp_path: Path, live: bool) -> None:
    with pytest.raises(PermissionError, match="TradingView"):
        _confirmed(tmp_path / "legacy", "pine", live=live)
    with pytest.raises(PermissionError, match="TradingView"):
        _confirmed(tmp_path / "unknown", "no_source", live=live, preview=True)
    for case in ("publisher", "legacy", "unknown_origin", "relabel", "declared"):
        with pytest.raises(PermissionError, match="TradingView"):
            _confirmed(tmp_path / case, case, live=live, preview=True)
    _confirmed(tmp_path / "scan", "scan", live=live, preview=True)
    receipt, sim, farm = _confirmed(tmp_path, "missing", live=live)
    assert receipt["protection_status"] == "PROTECTION_PENDING"
    assert receipt["eligible_qty"] == 0 and receipt["unresolved_qty"] == 3
    assert len(sim.calls("submit_order")) == 1
    assert sum(tiers._open_ledger_rows(lane) for lane in farm.lanes.values()) == 1
    positions = {
        a: {p.symbol: p for p in lane.trading_client.get_all_positions()}
        for a, lane in farm.lanes.items()
    }
    guards = ex.restore_guards(farm, positions)
    assert guards["NVDA"].client_id == receipt["client_order_id"]
    tiers._cover(farm, guards, "RTH")
    assert tiers._stop_cover_qty(sim, "NVDA") == 3
    assert len(sim.calls("submit_order")) == 2


@pytest.mark.parametrize(
    "case",
    [
        "other_list",
        "stale",
        "older_created",
        "fill_skew",
        "earlier_parent",
        "replaced",
        "ambiguous",
        "pending_new",
        "pending_cancel",
        "rejected",
        "expired",
        "canceled",
        "held",
        "wrong_side",
        "loose",
        "partial",
        "offhours",
    ],
)
def test_child_eligibility(tmp_path: Path, case: str) -> None:
    receipt, sim, _ = _confirmed(tmp_path, case)
    assert receipt["protection_status"] == "PROTECTION_PENDING"
    eligible = 1 if case == "partial" else 0
    assert receipt["eligible_qty"] == eligible
    assert receipt["supervised_qty"] == 0
    assert receipt["unresolved_qty"] == 3 - eligible
    assert len(sim.calls("submit_order")) == 1


@pytest.mark.parametrize("live", [True, False])
def test_verified_chain_and_later_execution(tmp_path: Path, live: bool) -> None:
    receipt, sim, farm = _confirmed(tmp_path, "covered", live=live)
    assert receipt["protection_status"] == "PROTECTED"
    assert receipt["eligible_qty"] == 3 and receipt["unresolved_qty"] == 0
    (child,) = tiers._resting_stops(sim, "NVDA")
    assert receipt["verified_child_id"] == str(child.id)
    sim.fill_partial(child.id, 1)
    for _ in range(2):
        positions = {
            a: {p.symbol: p for p in lane.trading_client.get_all_positions()}
            for a, lane in farm.lanes.items()
        }
        guards = ex.restore_guards(farm, positions)
        assert guards["NVDA"].client_id == receipt["client_order_id"]
        tiers._cover(farm, guards, "RTH")
        assert tiers._position_qty(sim, "NVDA") == 2
        assert tiers._stop_cover_qty(sim, "NVDA") == 2
        guard = guards["NVDA"]
        fresh = ex._tv_protection_receipt(
            guard.lane,
            cid=guard.client_id,
            broker_id=receipt["broker_order_id"],
            symbol="NVDA",
            side="LONG",
            qty=3,
            stop=guard.initial,
            price=Decimal(100),
            session="RTH",
            now=sim.now,
        )
        assert fresh["eligible_qty"] == 2 and fresh["unresolved_qty"] == 0
    assert len(sim.calls("submit_order")) == 1


def test_offhours_needs_a_running_guard_and_a_fresh_print(tmp_path: Path) -> None:
    receipt, sim, farm = _confirmed(tmp_path, "offhours")
    assert receipt["supervised_qty"] == 0
    positions = tiers._broker_positions(sim)
    guards = ex.restore_guards(farm, positions)
    guard = guards["NVDA"]
    assert guard.client_id == receipt["client_order_id"]

    def audit() -> dict[str, Any]:
        return ex._coverage_rows(
            farm,
            guards,
            positions,
            {guard.lane.account: sim.get_orders()},
            session="PRE_MARKET",
            now_utc=sim.now,
        )[0][0]

    assert audit()["synthetically_supervised_shares"] == 0
    ex.drive_guard_price(
        guard, Decimal(100), "PRE_MARKET", trade_ts=sim.now, source="STREAM", now_utc=sim.now
    )
    row = audit()
    assert row["executable_stop_cover_shares"] == 0
    assert row["synthetically_supervised_shares"] == 3
    assert row["unprotected_shares_count"] == 0


@pytest.mark.parametrize("case", ["budget_0", "budget_1"])
def test_read_saturation_preserves_acknowledged_fill(tmp_path: Path, case: str) -> None:
    consume = ex._consume_read_slot
    locked = []

    def take(lane: pf.AlpacaPaperLane, now: float) -> bool:
        locked.append(lane._budget_lock.locked())
        return consume(lane, now)

    with mock.patch.object(ex, "_consume_read_slot", take):
        receipt, sim, farm = _confirmed(tmp_path, case)
    assert locked == [True] * (1 + int(case[-1]))
    assert receipt["protection_status"] == "PROTECTION_PENDING"
    assert receipt["eligible_qty"] == 0 and receipt["unresolved_qty"] == 3
    lane = next(iter(farm.lanes.values()))
    assert ex.unused_entry_modify_rpm_headroom(lane, sim.now.timestamp()) == 0
    assert lane.rate_budget.try_consume(sim.now.timestamp(), is_exit=True)


@pytest.mark.parametrize(
    "case", ["unfilled", "unreadable", "preview", "unknown", "pending_replace", "partially_filled"]
)
def test_no_invented_protection_or_exit(tmp_path: Path, case: str) -> None:
    receipt, sim, _ = _confirmed(tmp_path, case, preview=case == "preview")
    if case == "preview":
        assert receipt["dry_run"] and sim.mutating_call_count == 0
        assert "protection_status" not in receipt
    else:
        assert (
            receipt["protection_status"]
            == (
                {
                    "unfilled": "AWAITING_FILL",
                    "unreadable": "PROTECTION_PENDING",
                    "unknown": "SUBMITTED",
                    "pending_replace": "SUBMITTED",
                    "partially_filled": "SUBMITTED",
                }[case]
            )
        )
        assert receipt["eligible_qty"] == 0
        assert len(sim.calls("submit_order")) == 1
