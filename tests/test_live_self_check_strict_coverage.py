"""Broker-free regressions for ordinary guardless self-check and stop-status coverage.

Covers:
- External stop withdrawal across both sides, withdrawn legs (F30 / G20), non-stop reservations
  (none / partial / full), and corrective market-exit fills (absent / 7-share partial / full),
  verifying that ``run_live_self_check`` (empty guard map) agrees with the active-guard coverage
  reader on strict uncovered shares, ``all_shares_protected``, surviving executable stops,
  separately tracked in-flight exit quantity, entry hold, and bounded corrective sizing.
- Disputed broker order statuses (absent, accepted, pending_replace, pending_cancel) versus
  confirmed ``new`` / ``partially_filled`` and terminal controls across stop-limit price phases.
- Owner-controlled stop replacement and multi-leg cancellation preserving proven predecessor
  terms and keeping all still-needed stops working.
"""

from __future__ import annotations

import time
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Literal
from unittest import mock

import pytest
import tests.test_live_tiers as T
from alpaca.trading.enums import OrderSide, OrderType, TimeInForce
from alpaca.trading.requests import StopLimitOrderRequest, StopOrderRequest
from tests.alpaca_sim import FaultInjectingAlpacaSim

from tier0_sota.live import execution, runner
from tier0_sota.live import paper_farm as pf

pytestmark = pytest.mark.usefixtures("no_live_broker_access")

_EXEC_STOP_STATUSES = frozenset({"new", "partially_filled"})
_OPEN_EXIT_STATUSES = frozenset({"new", "accepted", "partially_filled", "pending_new"})
_STOP_KINDS = frozenset({"stop", "stop_limit", "trailing_stop"})


def _enum_val(value: Any) -> str:
    return str(getattr(value, "value", value) or "")


def _order_rem(order: Any) -> Decimal:
    qty = Decimal(str(getattr(order, "qty", "0") or "0"))
    filled = Decimal(str(getattr(order, "filled_qty", "0") or "0"))
    return max(qty - filled, Decimal("0"))


def _open_market_exits(sim: FaultInjectingAlpacaSim, symbol: str = "NVDA") -> list[Any]:
    return [
        o
        for o in sim.inspect_orders("open", symbol)
        if o.type is OrderType.MARKET
        and str(getattr(o, "client_order_id", "") or "").startswith(execution._HARNESS_EXIT_PREFIX)
    ]


def _run_self_check_on_sim(
    root: Path,
    sim: FaultInjectingAlpacaSim,
    *,
    opt_in: bool = False,
) -> dict[str, Any]:
    """Run ``runner.run_live_self_check`` against an existing offline simulator instance."""
    shared_dir = root / "manifests"
    shared_dir.mkdir(parents=True, exist_ok=True)
    live_dir = root / "live" / "manifests"
    live_dir.mkdir(parents=True, exist_ok=True)

    def build_coordinator(
        manifest_dir: Path, *, autonomous_opt_in: bool
    ) -> pf.AlpacaLiveVenueCoordinator:
        return pf.AlpacaLiveVenueCoordinator(
            manifest_dir, trading_client=sim, autonomous_opt_in=autonomous_opt_in
        )

    with (
        mock.patch.object(runner, "verify_live_environment", lambda: opt_in),
        mock.patch.object(runner, "build_live_venue_coordinator", build_coordinator),
    ):
        return runner.run_live_self_check(live_dir, shared_dir=shared_dir)


def _strict_broker_truth(sim: FaultInjectingAlpacaSim, symbol: str = "NVDA") -> dict[str, Any]:
    """Independent broker-truth tally from simulator positions and open orders."""
    pos = sim.inspect_position(symbol)
    signed = Decimal("0") if pos is None else Decimal(str(pos.qty))
    held = int(abs(signed))
    exit_side = "sell" if signed >= 0 else "buy"
    open_orders = list(sim.inspect_orders("open", symbol))
    exec_stop_cover = sum(
        (
            _order_rem(o)
            for o in open_orders
            if _enum_val(o.type) in _STOP_KINDS
            and _enum_val(o.status) in _EXEC_STOP_STATUSES
            and _enum_val(o.time_in_force) == "gtc"
            and _enum_val(o.side) == exit_side
        ),
        Decimal("0"),
    )
    all_exits = [
        o
        for o in sim.inspect_orders("all", symbol)
        if str(getattr(o, "client_order_id", "") or "").startswith(execution._HARNESS_EXIT_PREFIX)
    ]
    exit_open_rem = sum(
        (_order_rem(o) for o in all_exits if _enum_val(o.status) in _OPEN_EXIT_STATUSES),
        Decimal("0"),
    )
    uncovered = max(Decimal(held) - exec_stop_cover, Decimal("0"))
    return {
        "held": held,
        "exec_stop_cover": int(exec_stop_cover),
        "exit_open_remaining": int(exit_open_rem),
        "strict_gap": int(uncovered),
        "oversize": int(max(exec_stop_cover + exit_open_rem - Decimal(held), Decimal("0"))),
    }


def _coverage_summary(doc: dict[str, Any]) -> dict[str, Any]:
    rows = doc["share_protection_table"]
    if not rows:
        return {
            "held": doc["position_shares_total"],
            "native": doc["natively_protected_shares"],
            "executable_stop": 0,
            "synthetic": doc["synthetically_supervised_shares"],
            "unprotected": doc["unprotected_shares_count"],
            "agg_unprotected": doc["unprotected_shares_count"],
            "all_shares_protected": doc["all_shares_protected"],
            "entry_hold": bool(doc["entry_hold_positions"]),
            "exit_in_flight": False,
            "exit_in_flight_shares": 0,
            "mode": "FLAT",
            "reason": None,
        }
    (row,) = rows
    return {
        "held": row["whole_shares"],
        "native": row["natively_protected_shares"],
        "executable_stop": row["executable_stop_cover_shares"],
        "synthetic": row["synthetically_supervised_shares"],
        "unprotected": row["unprotected_shares_count"],
        "agg_unprotected": doc["unprotected_shares_count"],
        "all_shares_protected": doc["all_shares_protected"],
        "entry_hold": bool(doc["entry_hold_positions"]),
        "exit_in_flight": row["exit_in_flight"],
        "exit_in_flight_shares": row["exit_in_flight_shares"],
        "mode": row["mode"],
        "reason": row["unprotected_reason"],
    }


@pytest.mark.parametrize("side", ["LONG", "SHORT"])
@pytest.mark.parametrize(("leg", "withdrawn_qty"), [("F", 30), ("G", 20)])
@pytest.mark.parametrize("reserve", ["none", "partial", "full"])
@pytest.mark.parametrize("fill", ["absent", "seven", "full"])
def test_run_live_self_check_matches_active_guard_after_external_withdrawal(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    side: str,
    leg: str,
    withdrawn_qty: int,
    reserve: str,
    fill: str,
) -> None:
    """Ordinary guardless ``run_live_self_check`` must match active-guard strict coverage."""
    surviving_leg = "G" if leg == "F" else "F"
    surviving_qty = 50 - withdrawn_qty
    reservation_qty = {"none": 0, "partial": 10, "full": withdrawn_qty}[reserve]
    filled_qty = {"absent": 0, "seven": 7, "full": withdrawn_qty}[fill]
    expected_held = 50 - filled_qty
    expected_gap = withdrawn_qty - filled_qty

    sim, orders = T._r18_adopt(tmp_path / "sup", side)
    clock = T._PrintClock(monkeypatch)
    real_by_id = sim.get_order_by_id
    ctl = {"missing": False}

    def by_id(order_id: Any) -> Any:
        if ctl["missing"] and str(order_id) == str(orders["A"].id):
            sim.fail_next("get_order_by_id", 404)
        return real_by_id(order_id)

    monkeypatch.setattr(sim, "get_order_by_id", by_id)

    exit_submits: list[tuple[Decimal, str]] = []
    oversizes: list[int] = []
    snapshots: dict[str, dict[str, Any]] = {}

    def record_calls_and_truth() -> dict[str, Any]:
        for call in sim.calls():
            if call.name == "submit_order" and str(
                call.payload.get("client_order_id", "")
            ).startswith(execution._HARNESS_EXIT_PREFIX):
                exit_submits.append((Decimal(str(call.payload.get("qty", "0"))), call.outcome))
        truth = _strict_broker_truth(sim)
        oversizes.append(truth["oversize"])
        sim.reset_call_log()
        return truth

    def capture_dual_reads(ctx: SimpleNamespace, tag: str) -> None:
        truth = record_calls_and_truth()
        active_doc = execution.build_lossless_coverage_record(
            ctx.farm,
            ctx.guards,
            T._broker_positions(sim),
            session="RTH",
            now_utc=sim.now,
            last_feed_trade={},
        )
        muts_before = sim.mutating_call_count
        self_check = _run_self_check_on_sim(tmp_path / f"self_check_{tag}", sim)
        assert sim.mutating_call_count == muts_before
        assert self_check["session"] == "RTH"
        (pos_row,) = self_check["positions"]
        snapshots[tag] = {
            "truth": truth,
            "active": _coverage_summary(active_doc),
            "self_check": _coverage_summary(self_check["coverage"]),
            "self_check_action": pos_row["action"],
            "self_check_native": pos_row["natively_protected_shares"],
        }

    def breach(ctx: SimpleNamespace) -> None:
        sim.reset_call_log()
        T._r20_tick(ctx, sim, clock, side, "94", 2)
        sim.external_cancel(orders["L"].id)
        clock.advance(sim, 0.01)
        sim.fill(orders["A"].id, price=T._mirrored("99.90", side))
        for name, qty in (("F", 30), ("G", 20)):
            orders[name] = sim.submit_order(
                T._owner_stop("NVDA", side, T._mirrored("99.90", side), qty)
            )
        ctl["missing"] = True
        record_calls_and_truth()

    def timer(ctx: SimpleNamespace) -> None:
        record_calls_and_truth()
        T._r21_notice(ctx, sim.inspect_order(orders["A"].id), 50, side, "fill", "p12-late")
        record_calls_and_truth()
        for i in range(18):
            if i == 8:
                sim.external_cancel(orders[leg].id)
                if reservation_qty:
                    orders["R"] = sim.submit_order(T._owner_limit(side, reservation_qty))
                record_calls_and_truth()
            if i == 14 and fill != "absent":
                exits = _open_market_exits(sim)
                assert len(exits) == 1
                if fill == "seven":
                    sim.fill_partial(exits[0].id, 7, price=T._mirrored("95", side))
                else:
                    sim.fill(exits[0].id, price=T._mirrored("95", side))
                record_calls_and_truth()
            px = "100" if i < 8 else "94"
            T._r20_tick(ctx, sim, clock, side, px, 0.2 if i < 12 else 2)
            if i == 13:
                capture_dual_reads(ctx, "pre_fill")
            elif i == 17:
                capture_dual_reads(ctx, "final")
            else:
                record_calls_and_truth()

    T._run_p3_supervisor(
        tmp_path / "sup",
        sim,
        session="RTH",
        ticks=3,
        cadence=0.0,
        trade_updates=True,
        script={1: breach, 2: timer},
    )

    # Bounded correction & surviving stop leg invariants across the entire trace.
    assert all(over == 0 for over in oversizes)
    assert exit_submits and all(outcome == "ok" for _, outcome in exit_submits)
    assert sum((qty for qty, _ in exit_submits), Decimal("0")) <= Decimal(withdrawn_qty)
    assert _enum_val(sim.inspect_order(orders[surviving_leg].id).status) == "new"

    # No retrospective zero-gap claim: pre-fill callback must report the full withdrawal gap.
    pre = snapshots["pre_fill"]
    assert pre["truth"]["held"] == 50
    assert pre["truth"]["exec_stop_cover"] == surviving_qty
    assert pre["truth"]["strict_gap"] == withdrawn_qty
    for view in (pre["active"], pre["self_check"]):
        assert view["held"] == 50
        assert view["native"] == surviving_qty
        assert view["executable_stop"] == surviving_qty
        assert view["synthetic"] == 0
        assert view["unprotected"] == withdrawn_qty
        assert view["agg_unprotected"] == withdrawn_qty
        assert view["all_shares_protected"] is False
        assert view["entry_hold"] is True
        assert view["exit_in_flight"] is True
        assert view["exit_in_flight_shares"] == withdrawn_qty

    # Final callback: active guard and guardless run_live_self_check must match on strict gap.
    fin = snapshots["final"]
    assert fin["truth"]["held"] == expected_held
    assert fin["truth"]["exec_stop_cover"] == surviving_qty
    assert fin["truth"]["strict_gap"] == expected_gap
    assert fin["truth"]["exit_open_remaining"] == expected_gap
    assert fin["self_check_native"] == surviving_qty
    expected_action = "NONE_EXIT_IN_FLIGHT" if expected_gap > 0 else "NONE_COVERED"
    assert fin["self_check_action"] == expected_action

    for name, view in (("active", fin["active"]), ("self_check", fin["self_check"])):
        assert view["held"] == expected_held, name
        assert view["native"] == surviving_qty, name
        assert view["executable_stop"] == surviving_qty, name
        assert view["synthetic"] == 0, name
        assert view["unprotected"] == expected_gap, name
        assert view["agg_unprotected"] == expected_gap, name
        assert view["all_shares_protected"] is (expected_gap == 0), name
        assert view["exit_in_flight"] is (expected_gap > 0), name
        assert view["exit_in_flight_shares"] == expected_gap, name

    assert fin["active"]["entry_hold"] is (expected_gap > 0)
    assert fin["self_check"]["entry_hold"] is True
    for shared_field in (
        "held",
        "native",
        "executable_stop",
        "synthetic",
        "unprotected",
        "agg_unprotected",
        "all_shares_protected",
        "exit_in_flight",
        "exit_in_flight_shares",
        "mode",
    ):
        assert fin["active"][shared_field] == fin["self_check"][shared_field], shared_field


@pytest.mark.parametrize("side", ["LONG", "SHORT"])
@pytest.mark.parametrize(
    "status",
    [
        "absent",
        "accepted",
        "pending_replace",
        "pending_cancel",
        "pending_new",
        "canceled",
        "new",
        "partially_filled",
    ],
)
@pytest.mark.parametrize("phase", ["before", "within", "through"])
def test_ordinary_coverage_and_self_check_disputed_statuses_and_stop_limit_band(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    side: str,
    status: str,
    phase: str,
) -> None:
    """Disputed statuses never count without provenance; positive and band controls match."""
    is_long = side == "LONG"
    sim = T._live_sim(session="RTH")
    sim.open_position("NVDA", 50 if is_long else -50, "100")
    farm, _lane = T._live_farm(tmp_path / "farm", sim)
    guards: dict[str, execution.Guard] = {}
    execution.adopt_unmanaged_broker_positions(farm, guards, session="PRE_MARKET")
    guard = guards["NVDA"]

    price = (
        {"before": "100", "within": "99.85", "through": "94"}
        if is_long
        else {"before": "100", "within": "100.15", "through": "106"}
    )[phase]
    sim.set_price("NVDA", price)
    exit_side = "sell" if is_long else "buy"

    leg_f = SimpleNamespace(
        id="F",
        client_order_id="owner-F",
        symbol="NVDA",
        side=exit_side,
        type="stop",
        time_in_force="gtc",
        qty="30",
        filled_qty="0",
        stop_price="90" if is_long else "110",
        status="new",
    )
    leg_g = SimpleNamespace(
        id="G",
        client_order_id="owner-G",
        symbol="NVDA",
        side=exit_side,
        type="stop_limit",
        time_in_force="gtc",
        qty="27" if status == "partially_filled" else "20",
        filled_qty="7" if status == "partially_filled" else "0",
        stop_price="99.90" if is_long else "100.10",
        limit_price="99.80" if is_long else "100.20",
    )
    if status != "absent":
        leg_g.status = status

    reads: list[str] = []

    def fake_get_orders(req: Any) -> list[Any]:
        reads.append(type(req).__name__)
        return [leg_f, leg_g]

    monkeypatch.setattr(sim, "get_orders", fake_get_orders)

    now = datetime(2026, 12, 7, 16, tzinfo=UTC)
    active_doc = execution.build_lossless_coverage_record(
        farm,
        guards,
        T._broker_positions(sim),
        session="RTH",
        now_utc=now,
        last_feed_trade={},
    )
    assert reads == ["GetOrdersRequest"]
    self_check = _run_self_check_on_sim(tmp_path / "self_check", sim)
    assert self_check["session"] == "RTH"

    summed = execution._working_stop_cover_qty(
        [leg_f, leg_g],
        "NVDA",
        exit_side,
        session="RTH",
        market_price=Decimal(price),
        require_gtc=True,
    )
    guard.last_price = Decimal(price)
    if phase == "within":
        guard._reconcile_crossed_partial_stop_shortfall(price=Decimal(price), session="RTH")

    counted = status in {"new", "partially_filled"} and phase != "through"
    expected_native = 50 if counted else 30
    expected_gap = 50 - expected_native

    assert int(summed) == expected_native
    active = _coverage_summary(active_doc)
    guardless = _coverage_summary(self_check["coverage"])
    for view in (active, guardless):
        assert view["held"] == 50
        assert view["native"] == expected_native
        assert view["executable_stop"] == expected_native
        assert view["synthetic"] == 0
        assert view["unprotected"] == expected_gap
        assert view["agg_unprotected"] == expected_gap
        assert view["all_shares_protected"] is counted

    assert active["entry_hold"] is (not counted)
    assert guardless["entry_hold"] is True
    if phase == "within":
        assert guard.deferred_full_cover_observed is counted


@pytest.mark.parametrize("side", ["LONG", "SHORT"])
@pytest.mark.parametrize("sizes", [(30, 20), (20, 10)])
def test_owner_controlled_stop_replacement_and_cancellation_preserve_protection(
    tmp_path: Path,
    side: str,
    sizes: tuple[int, int],
) -> None:
    """Owner-controlled replace retains proven predecessor terms; needed stops stay live."""
    is_long = side == "LONG"
    sim = T._live_sim(session="RTH", replace_pending="until_completed")
    sim.open_position("NVDA", 50 if is_long else -50, "100")
    farm, _lane = T._live_farm(tmp_path / "farm", sim)
    guards: dict[str, execution.Guard] = {}
    execution.adopt_unmanaged_broker_positions(farm, guards, session="PRE_MARKET")

    for tag, qty in zip(("keep", "extra"), sizes, strict=True):
        sim.submit_order(
            StopOrderRequest(
                symbol="NVDA",
                side=OrderSide.SELL if is_long else OrderSide.BUY,
                qty=qty,
                stop_price=95 if is_long else 105,
                time_in_force=TimeInForce.GTC,
                client_order_id=f"stop-controlled-{tag}",
            )
        )
    sim.reset_call_log()

    def sample_active() -> dict[str, Any]:
        doc = execution.build_lossless_coverage_record(
            farm,
            guards,
            T._broker_positions(sim),
            session="RTH",
            now_utc=sim.now,
            last_feed_trade={},
        )
        return _coverage_summary(doc)

    initial = sample_active()
    expected_initial = sum(sizes)
    assert initial["native"] == expected_initial
    assert initial["unprotected"] == 50 - expected_initial

    actions = T._cover(farm, guards, "RTH")
    after_first = sample_active()

    if sizes == (20, 10):
        assert len(sim.calls("replace_order_by_id")) == 1
        assert any("STOP_RESIZED" in action for action in actions)
        # While the 40-share successor is pending_replace, proven predecessor (20) + leg (10)
        # still cover 30; original 20-share deficit persists without dropping below 30.
        assert after_first["native"] == 30
        assert after_first["unprotected"] == 20
        assert after_first["all_shares_protected"] is False
        assert after_first["entry_hold"] is True

        T._cover(farm, guards, "RTH")
        pending = sample_active()
        assert pending["native"] == 30
        assert pending["unprotected"] == 20

        sim.complete_replace()
        T._cover(farm, guards, "RTH")
        settled = sample_active()
    else:
        # Both are needed, and behind the guard's price. One of them is replaced in this pass.
        assert after_first["native"] == 50
        assert len(sim.calls("replace_order_by_id")) == 1
        sim.complete_replace()
        settled = sample_active()

    assert settled["native"] == 50
    assert settled["unprotected"] == 0
    assert settled["all_shares_protected"] is True
    assert settled["entry_hold"] is False
    assert not sim.calls("cancel_order_by_id")

    self_check = _run_self_check_on_sim(tmp_path / "self_check_settled", sim)
    guardless = _coverage_summary(self_check["coverage"])
    assert guardless["native"] == 50
    assert guardless["unprotected"] == 0
    assert guardless["all_shares_protected"] is True


@pytest.mark.parametrize("side", ["LONG", "SHORT"])
@pytest.mark.parametrize("pending_status", ["pending_replace", "pending_cancel"])
def test_proven_predecessor_terms_retained_only_when_corroborated(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    side: str,
    pending_status: str,
) -> None:
    """Proven predecessor retains working cover on active guard; guardless stays conservative."""
    is_long = side == "LONG"
    sim = T._live_sim(session="RTH")
    sim.open_position("NVDA", 50 if is_long else -50, "100")
    farm, _lane = T._live_farm(tmp_path / "farm", sim)
    guards: dict[str, execution.Guard] = {}
    execution.adopt_unmanaged_broker_positions(farm, guards, session="PRE_MARKET")

    exit_side = "sell" if is_long else "buy"
    stop_px = "95" if is_long else "105"
    leg_f = SimpleNamespace(
        id="F",
        client_order_id="owner-F",
        symbol="NVDA",
        side=exit_side,
        type="stop",
        time_in_force="gtc",
        qty="30",
        filled_qty="0",
        stop_price=stop_px,
        status="new",
    )
    leg_g_confirmed = SimpleNamespace(
        id="G",
        client_order_id="owner-G",
        symbol="NVDA",
        side=exit_side,
        type="stop",
        time_in_force="gtc",
        qty="20",
        filled_qty="0",
        stop_price=stop_px,
        status="new",
    )
    leg_g_pending = SimpleNamespace(
        id="G",
        client_order_id="owner-G",
        symbol="NVDA",
        side=exit_side,
        type="stop",
        time_in_force="gtc",
        qty="20",
        filled_qty="0",
        stop_price=stop_px,
        status=pending_status,
    )

    page = [leg_f, leg_g_confirmed]
    monkeypatch.setattr(sim, "get_orders", lambda _req: list(page))
    now = datetime(2026, 12, 7, 16, tzinfo=UTC)

    # First read corroborates leg G as confirmed working stop on the active guard.
    initial_doc = execution.build_lossless_coverage_record(
        farm, guards, T._broker_positions(sim), session="RTH", now_utc=now, last_feed_trade={}
    )
    assert _coverage_summary(initial_doc)["native"] == 50

    # Transition leg G to pending_replace / pending_cancel: active guard retains proven terms,
    # while guardless run_live_self_check has no provenance and refuses unconfirmed status.
    page = [leg_f, leg_g_pending]
    active_pending = _coverage_summary(
        execution.build_lossless_coverage_record(
            farm, guards, T._broker_positions(sim), session="RTH", now_utc=now, last_feed_trade={}
        )
    )
    assert active_pending["native"] == 50
    assert active_pending["unprotected"] == 0
    assert active_pending["all_shares_protected"] is True

    self_check_pending = _coverage_summary(
        _run_self_check_on_sim(tmp_path / "self_check_pending", sim)["coverage"]
    )
    assert self_check_pending["native"] == 30
    assert self_check_pending["unprotected"] == 20
    assert self_check_pending["all_shares_protected"] is False


@pytest.mark.parametrize("side", ["LONG", "SHORT"])
@pytest.mark.parametrize(("leg", "withdrawn_qty"), [("F", 30), ("G", 20)])
@pytest.mark.parametrize("reserve", ["none", "partial", "full"])
@pytest.mark.parametrize("fill", ["absent", "seven", "full"])
def test_cold_supervisor_restart_preserves_strict_coverage_and_entry_hold(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    side: str,
    leg: str,
    withdrawn_qty: int,
    reserve: str,
    fill: str,
) -> None:
    """Cold supervisor restart on the same journal and broker book must keep strict coverage."""
    surviving_leg = "G" if leg == "F" else "F"
    surviving_qty = 50 - withdrawn_qty
    reservation_qty = {"none": 0, "partial": 10, "full": withdrawn_qty}[reserve]
    filled_qty = {"absent": 0, "seven": 7, "full": withdrawn_qty}[fill]
    expected_held = 50 - filled_qty
    expected_gap = withdrawn_qty - filled_qty
    expected_hold_positions = [f"{T._LIVE_ACCOUNT}:NVDA"] if expected_gap > 0 else []

    root = tmp_path / "sup"
    sim, orders = T._r18_adopt(root, side)
    clock = T._PrintClock(monkeypatch)
    real_by_id = sim.get_order_by_id
    ctl = {"missing": False}

    def by_id(order_id: Any) -> Any:
        if ctl["missing"] and str(order_id) == str(orders["A"].id):
            sim.fail_next("get_order_by_id", 404)
        return real_by_id(order_id)

    monkeypatch.setattr(sim, "get_order_by_id", by_id)

    readings: dict[str, dict[str, Any]] = {}
    pre_state: dict[str, Any] = {}

    def capture_reading(ctx: SimpleNamespace, tag: str) -> None:
        truth = _strict_broker_truth(sim)
        doc = execution.build_lossless_coverage_record(
            ctx.farm,
            ctx.guards,
            T._broker_positions(sim),
            session="RTH",
            now_utc=sim.now,
            last_feed_trade={},
        )
        guard = ctx.guards.get("NVDA")
        readings[tag] = {
            "truth": truth,
            "active": _coverage_summary(doc),
            "guard": guard,
            "client_id": guard.client_id if guard is not None else None,
        }

    def breach(ctx: SimpleNamespace) -> None:
        sim.reset_call_log()
        T._r20_tick(ctx, sim, clock, side, "94", 2)
        sim.external_cancel(orders["L"].id)
        clock.advance(sim, 0.01)
        sim.fill(orders["A"].id, price=T._mirrored("99.90", side))
        for name, qty in (("F", 30), ("G", 20)):
            orders[name] = sim.submit_order(
                T._owner_stop("NVDA", side, T._mirrored("99.90", side), qty)
            )
        ctl["missing"] = True

    def timer(ctx: SimpleNamespace) -> None:
        T._r21_notice(ctx, sim.inspect_order(orders["A"].id), 50, side, "fill", "p12-late")
        for i in range(18):
            if i == 8:
                sim.external_cancel(orders[leg].id)
                if reservation_qty:
                    orders["R"] = sim.submit_order(T._owner_limit(side, reservation_qty))
            if i == 14 and fill != "absent":
                exits = _open_market_exits(sim)
                assert len(exits) == 1
                if fill == "seven":
                    sim.fill_partial(exits[0].id, 7, price=T._mirrored("95", side))
                else:
                    sim.fill(exits[0].id, price=T._mirrored("95", side))
            px = "100" if i < 8 else "94"
            T._r20_tick(ctx, sim, clock, side, px, 0.2 if i < 12 else 2)
            if i == 17:
                capture_reading(ctx, "before_restart")
                pre_state["farm"] = ctx.farm
                pre_state["guard"] = ctx.guards["NVDA"]

    first_run = T._run_p3_supervisor(
        root,
        sim,
        session="RTH",
        ticks=3,
        cadence=0.0,
        trade_updates=True,
        script={1: breach, 2: timer},
    )
    lane = first_run.farm.lanes[T._LIVE_ACCOUNT]
    assert lane.duckdb_path.is_file()

    # Restart a fresh supervisor with brand-new in-memory guards against the same durable
    # journal directory and unchanged synthetic broker book.
    sim.reset_call_log()
    published_after_reconcile: dict[str, Any] = {}

    def at_startup(ctx: SimpleNamespace) -> None:
        assert ctx.farm is not pre_state["farm"]
        assert ctx.guards["NVDA"] is not pre_state["guard"]
        assert ctx.guards["NVDA"].client_id == pre_state["guard"].client_id
        capture_reading(ctx, "at_startup")

    def after_reconcile(ctx: SimpleNamespace) -> None:
        capture_reading(ctx, "after_reconcile")
        published_after_reconcile["coverage"] = ctx.drive.docs[T._COVERAGE_MANIFEST][-1]
        published_after_reconcile["status"] = ctx.drive.docs[T._EXECUTION_STATUS][-1]

    restarted = T._run_p3_supervisor(
        root,
        sim,
        session="RTH",
        ticks=3,
        cadence=0.0,
        trade_updates=True,
        script={1: at_startup, 2: after_reconcile},
    )

    # Zero order submissions, replacements, or cancellations during cold recovery and reconcile.
    assert sim.calls(kind="mutating") == []
    assert _enum_val(sim.inspect_order(orders[surviving_leg].id).status) == "new"
    assert len(_open_market_exits(sim)) == (1 if expected_gap > 0 else 0)

    final_truth = _strict_broker_truth(sim)
    for tag in ("before_restart", "at_startup", "after_reconcile"):
        snap = readings[tag]
        truth = snap["truth"]
        view = snap["active"]
        assert truth == final_truth, tag
        assert truth["held"] == expected_held, tag
        assert truth["exec_stop_cover"] == surviving_qty, tag
        assert truth["exit_open_remaining"] == expected_gap, tag
        assert truth["strict_gap"] == expected_gap, tag
        assert truth["oversize"] == 0, tag

        assert view["held"] == expected_held, tag
        assert view["native"] == surviving_qty, tag
        assert view["executable_stop"] == surviving_qty, tag
        assert view["synthetic"] == 0, tag
        assert view["unprotected"] == expected_gap, tag
        assert view["agg_unprotected"] == expected_gap, tag
        assert view["all_shares_protected"] is (expected_gap == 0), tag
        assert view["entry_hold"] is (expected_gap > 0), tag
        assert view["exit_in_flight"] is (expected_gap > 0), tag
        assert view["exit_in_flight_shares"] == expected_gap, tag

    # Real coverage publications at startup reconcile and through the next reconcile.
    cov_docs = restarted.drive.docs[T._COVERAGE_MANIFEST]
    assert cov_docs
    for cov_doc in (*cov_docs, published_after_reconcile["coverage"], restarted.coverage):
        summary = _coverage_summary(cov_doc)
        assert summary["held"] == expected_held
        assert summary["native"] == surviving_qty
        assert summary["executable_stop"] == surviving_qty
        assert summary["synthetic"] == 0
        assert summary["unprotected"] == expected_gap
        assert summary["agg_unprotected"] == expected_gap
        assert summary["all_shares_protected"] is (expected_gap == 0)
        assert summary["exit_in_flight"] is (expected_gap > 0)
        assert summary["exit_in_flight_shares"] == expected_gap
        assert cov_doc["entry_hold_positions"] == expected_hold_positions
        assert cov_doc["entry_hold"]["held"] is (expected_gap > 0)
        assert cov_doc["entry_hold"]["cause"] == ("PROTECTION_GAP" if expected_gap > 0 else None)
        assert cov_doc["entry_hold"]["positions"] == expected_hold_positions

    # Every real status publication from startup through shutdown must preserve hold and coverage.
    status_docs = restarted.drive.docs[T._EXECUTION_STATUS]
    assert status_docs
    for status_doc in (*status_docs, published_after_reconcile["status"], restarted.status):
        assert status_doc["entry_hold"]["held"] is (expected_gap > 0)
        assert status_doc["entry_hold"]["cause"] == ("PROTECTION_GAP" if expected_gap > 0 else None)
        assert status_doc["entry_hold"]["positions"] == expected_hold_positions
        assert status_doc["entry_fault"] is (expected_gap > 0)
        assert status_doc["lossless_coverage"]["unprotected_shares_count"] == expected_gap
        assert status_doc["lossless_coverage"]["all_shares_protected"] is (expected_gap == 0)
    assert ("ENTRY_HELD" in restarted.drive.statuses()) is (expected_gap > 0)


@pytest.mark.parametrize("side", ["LONG", "SHORT"])
@pytest.mark.parametrize("limit", ["99.80", "100.10"])
def test_ordinary_stop_limit_rebound_records_election_and_holds_uncovered(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    side: str,
    limit: str,
) -> None:
    """Ordinary stop-limit election persists across rebounds until the limit becomes marketable."""
    is_long = side == "LONG"
    clock = T._PrintClock(monkeypatch)
    sim = T._live_sim(session="RTH")
    sim.set_price("NVDA", "100")
    sim.open_position("NVDA", 50 if is_long else -50, "100")
    order = sim.submit_order(
        StopLimitOrderRequest(
            symbol="NVDA",
            qty=50,
            side=OrderSide.SELL if is_long else OrderSide.BUY,
            time_in_force=TimeInForce.GTC,
            stop_price=float(T._mirrored("99.90", side)),
            limit_price=float(T._mirrored(limit, side)),
        )
    )
    farm, _lane = T._live_farm(tmp_path / "farm", sim)
    guards: dict[str, execution.Guard] = {}
    execution.adopt_unmanaged_broker_positions(farm, guards, session="RTH")
    guard = guards["NVDA"]

    stages: dict[str, tuple[dict[str, Any], Decimal]] = {}
    for stage, raw_px in (("through", "99.70"), ("rebound", "100.00"), ("at_limit", "100.10")):
        clock.print_at(sim, T._mirrored(raw_px, side), 1, guard)
        doc = execution.build_lossless_coverage_record(
            farm,
            guards,
            T._broker_positions(sim),
            session="RTH",
            now_utc=sim.now,
            last_feed_trade={},
        )
        observed = sim.inspect_order(order.id)
        assert str(order.id) in guard.elected_stop_order_ids
        stages[stage] = (_coverage_summary(doc), Decimal(str(observed.filled_qty or "0")))

    through_view, through_fill = stages["through"]
    assert through_fill == Decimal("0")
    assert through_view["held"] == 50
    assert through_view["native"] == 0
    assert through_view["unprotected"] == 50
    assert through_view["entry_hold"] is True

    rebound_view, rebound_fill = stages["rebound"]
    if limit == "100.10":
        assert rebound_fill == Decimal("0")
        assert rebound_view["held"] == 50
        assert rebound_view["native"] == 0
        assert rebound_view["unprotected"] == 50
        assert rebound_view["all_shares_protected"] is False
        assert rebound_view["entry_hold"] is True
    else:
        assert rebound_fill == Decimal("50")
        assert rebound_view["held"] == 0
        assert rebound_view["unprotected"] == 0

    at_limit_view, at_limit_fill = stages["at_limit"]
    assert at_limit_fill == Decimal("50")
    assert at_limit_view["held"] == 0
    assert at_limit_view["unprotected"] == 0


@pytest.mark.parametrize("side", ["LONG", "SHORT"])
def test_note_observed_stop_elections_gates_terminal_superseded_and_rejected_replacements(
    tmp_path: Path,
    side: str,
) -> None:
    """Election skips terminal/superseded IDs, preserves elected IDs, and keeps rejected preds."""
    is_long = side == "LONG"
    exit_side = "sell" if is_long else "buy"
    stop_px = str(T._mirrored("99.90", side))
    limit_px = str(T._mirrored("100.10", side))
    through_px = T._mirrored("99.70", side)
    rebound_px = T._mirrored("100.00", side)

    sim = T._live_sim(session="RTH")
    sim.open_position("NVDA", 50 if is_long else -50, "100")
    farm, _lane = T._live_farm(tmp_path / "farm", sim)
    guards: dict[str, execution.Guard] = {}
    execution.adopt_unmanaged_broker_positions(farm, guards, session="PRE_MARKET")
    guard = guards["NVDA"]

    def _stop_limit(oid: str, status: str, **extra: Any) -> SimpleNamespace:
        return SimpleNamespace(
            id=oid,
            symbol="NVDA",
            side=exit_side,
            type="stop_limit",
            time_in_force="gtc",
            qty="50",
            filled_qty="0",
            stop_price=stop_px,
            limit_price=limit_px,
            status=status,
            **extra,
        )

    guard.terminal_stop_order_ids.add("term-id")
    guard.superseded_stop_order_ids.add("rec-sup-id")
    # Corroborate predecessor whose replacement is rejected.
    guard._observe_order_provenance(_stop_limit("rej-pred", "new"), exit_side=exit_side)

    page = [
        _stop_limit("term-id", "new"),
        _stop_limit("rec-sup-id", "new"),
        _stop_limit("page-sup-pred", "new", replaced_by="page-sup-succ"),
        _stop_limit("page-sup-succ", "new", replaces="page-sup-pred"),
        _stop_limit("rej-pred", "pending_replace", replaced_by="rej-succ"),
        _stop_limit("rej-succ", "rejected", replaces="rej-pred"),
    ]
    guard._note_observed_stop_elections(page, through_px, "RTH")
    assert guard.elected_stop_order_ids == {"page-sup-succ", "rej-pred"}

    # Later reads above stop price must preserve recorded elected identities.
    guard._note_observed_stop_elections(page, rebound_px, "RTH")
    assert guard.elected_stop_order_ids == {"page-sup-succ", "rej-pred"}


@pytest.mark.parametrize("with_gap", [False, True], ids=["protected", "protection-gap"])
def test_startup_rth_coverage_audit_stays_off_cadence_snapshot_helper(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    with_gap: bool,
) -> None:
    """RTH startup coverage audit runs before first status without invoking cadence reads."""
    sim = T._live_sim(session="RTH")
    sim.set_price("NVDA", "100")
    sim.open_position("NVDA", 10, "100")
    if with_gap:
        # Partial owner-controlled stop leaves 4 uncovered shares on startup; fail-closed hold.
        sim.submit_order(T._owner_stop("NVDA", "LONG", Decimal("99.90"), 6))
        sim.submit_order(T._owner_limit("LONG", 4))
    else:
        sim.submit_order(T._owner_stop("NVDA", "LONG", Decimal("99.90"), 10))

    cadence_calls: list[int] = []
    orig_read_snapshots = execution._read_broker_snapshots

    def observe_cadence(*args: Any, **kwargs: Any) -> Any:
        cadence_calls.append(len(sim.calls()))
        return orig_read_snapshots(*args, **kwargs)

    monkeypatch.setattr(execution, "_read_broker_snapshots", observe_cadence)
    expected_gap = 4 if with_gap else 0
    observed_before_due: dict[str, Any] = {}

    with mock.patch.object(execution, "time", wraps=time) as clock:
        clock.monotonic.return_value = 100.0

        def before_due(ctx: SimpleNamespace) -> None:
            clock.monotonic.return_value = 101.99
            observed_before_due["cadence_calls"] = list(cadence_calls)
            observed_before_due["coverage_docs"] = list(ctx.drive.docs[T._COVERAGE_MANIFEST])
            observed_before_due["status_docs"] = list(ctx.drive.docs[T._EXECUTION_STATUS])

        def due(_ctx: SimpleNamespace) -> None:
            assert cadence_calls == []
            clock.monotonic.return_value = 102.0

        run = T._run_p3_supervisor(
            tmp_path / ("gap" if with_gap else "covered"),
            sim,
            session="RTH",
            ticks=2,
            script={1: before_due, 2: due},
            cadence=execution.STOP_COVERAGE_RECONCILE_SECS,
        )

    assert observed_before_due["cadence_calls"] == []
    assert observed_before_due["coverage_docs"]
    assert observed_before_due["status_docs"]
    startup_status = observed_before_due["status_docs"][0]
    assert startup_status["entry_hold"]["held"] is with_gap
    assert startup_status["entry_fault"] is with_gap
    assert startup_status["lossless_coverage"]["unprotected_shares_count"] == expected_gap
    assert startup_status["lossless_coverage"]["all_shares_protected"] is (not with_gap)
    assert len(cadence_calls) == 1
    assert run.coverage["complete"] is True
    assert run.coverage["unprotected_shares_count"] == expected_gap


def test_read_startup_coverage_snapshots_reuses_unmutated_and_budgets_fresh_reads(
    tmp_path: Path,
) -> None:
    """Startup snapshot helper reuses unmutated refresh pairs and respects R14 on fallback."""
    sim = T._live_sim(session="RTH")
    sim.open_position("NVDA", 10, "100")
    stop = sim.submit_order(T._owner_stop("NVDA", "LONG", Decimal("99.00"), 10))
    farm, lane = T._live_farm(tmp_path / "farm", sim)
    now_s = datetime.now(UTC).timestamp()

    raw_positions = list(sim.get_all_positions())
    raw_orders = list(sim.inspect_orders("open"))
    sim.reset_call_log()
    slots_before = T._budget_slots_used(lane)

    # 1. Unmutated lane with refresh_accounts snapshot: zero extra HTTP calls or budget slots.
    reused = execution._read_startup_coverage_snapshots(
        farm,
        now_s,
        raw_snapshots={T._LIVE_ACCOUNT: (raw_positions, raw_orders)},
        lane_mutation_attempts={T._LIVE_ACCOUNT: lane.broker_mutation_attempts},
    )
    assert list(reused) == [T._LIVE_ACCOUNT]
    assert [str(o.id) for o in reused[T._LIVE_ACCOUNT][1]] == [str(stop.id)]
    assert sim.calls() == []
    assert T._budget_slots_used(lane) == slots_before

    # 2. Mutated lane: forces fresh budgeted reads outside the exit reserve.
    lane.broker_mutation_attempts += 1
    refreshed = execution._read_startup_coverage_snapshots(
        farm,
        now_s,
        raw_snapshots={T._LIVE_ACCOUNT: (raw_positions, raw_orders)},
        lane_mutation_attempts={T._LIVE_ACCOUNT: lane.broker_mutation_attempts - 1},
    )
    assert list(refreshed) == [T._LIVE_ACCOUNT]
    assert [c.name for c in sim.calls()] == ["get_all_positions", "get_orders"]
    assert T._budget_slots_used(lane) == slots_before + 2

    # 3. Non-exit read budget exhausted: defers cleanly with zero broker calls and intact reserve.
    budget = lane.rate_budget
    spare = budget.max_rpm - budget.exit_reserve_rpm - T._budget_slots_used(lane)
    for _ in range(spare):
        assert budget.try_consume(now_s, is_exit=False) is True
    sim.reset_call_log()
    deferred = execution._read_startup_coverage_snapshots(farm, now_s)
    assert deferred == {}
    assert sim.calls() == []
    assert T._budget_slots_used(lane) == budget.max_rpm - budget.exit_reserve_rpm


@pytest.mark.parametrize("side", ["LONG", "SHORT"])
def test_classify_stop_order_protection_stop_limit_marketability_at_trigger(
    side: Literal["LONG", "SHORT"],
) -> None:
    """RTH stop-limit pre-election cover requires limit marketable at stop trigger."""
    is_long = side == "LONG"
    exit_side = "sell" if is_long else "buy"
    stop_px = T._mirrored("99.90", side)
    pre_px = T._mirrored("100.00", side)
    beyond_px = T._mirrored("105.00", side)
    at_inverted_limit_px = T._mirrored("100.10", side)

    def _order(limit_raw: str) -> SimpleNamespace:
        return SimpleNamespace(
            id="sl-1",
            symbol="NVDA",
            side=exit_side,
            type="stop_limit",
            time_in_force="gtc",
            qty="50",
            filled_qty="0",
            stop_price=str(stop_px),
            limit_price=str(T._mirrored(limit_raw, side)),
            status="new",
        )

    # Marketable at stop trigger: limit <= stop (sell/LONG) or limit >= stop (buy/SHORT).
    for marketable_limit in ("99.90", "99.80"):
        cls = execution.classify_stop_order_protection(
            _order(marketable_limit),
            side=side,
            session="RTH",
            market_price=pre_px,
            require_gtc=True,
        )
        assert cls.state == "ACCEPTED_PRE_ELECTION"
        assert cls.counts_as_executable_cover is True
        assert cls.reserves_shares is True
        assert cls.reason == "BEFORE_STOP_ELECTION"
        assert cls.evidence["limit_marketable_at_stop"] is True

    # Inverted stop-limit: limit > stop (sell/LONG) or limit < stop (buy/SHORT) never counts
    # as pre-election executable cover even when market price is well above/below the limit.
    inverted_order = _order("100.10")
    for market_px in (pre_px, beyond_px):
        cls = execution.classify_stop_order_protection(
            inverted_order,
            side=side,
            session="RTH",
            market_price=market_px,
            require_gtc=True,
        )
        assert cls.state == "ACCEPTED_PRE_ELECTION"
        assert cls.counts_as_executable_cover is False
        assert cls.reserves_shares is True
        assert cls.reason == "PRE_ELECTION_LIMIT_NOT_MARKETABLE_AT_STOP"
        assert cls.evidence["limit_marketable_at_stop"] is False

    # Once proven elected, an inverted stop-limit is blocked until market reaches the limit.
    elected_blocked = execution.classify_stop_order_protection(
        inverted_order,
        side=side,
        session="RTH",
        market_price=pre_px,
        require_gtc=True,
        previously_elected=True,
    )
    assert elected_blocked.state == "ELECTED_LIMIT_BLOCKED"
    assert elected_blocked.counts_as_executable_cover is False

    elected_exec = execution.classify_stop_order_protection(
        inverted_order,
        side=side,
        session="RTH",
        market_price=at_inverted_limit_px,
        require_gtc=True,
        previously_elected=True,
    )
    assert elected_exec.state == "ELECTED_EXECUTABLE"
    assert elected_exec.counts_as_executable_cover is True


@pytest.mark.parametrize("side", ["LONG", "SHORT"])
@pytest.mark.parametrize("limit_kind", ["inverted", "equal", "collared"])
def test_inverted_stop_limit_never_triggered_and_marketable_control_coverage(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    side: str,
    limit_kind: str,
) -> None:
    """Never-triggered inverted stop-limit fails closed; marketable-at-stop controls cover."""
    is_long = side == "LONG"
    exit_side = "sell" if is_long else "buy"
    limit_raw = {"inverted": "100.10", "equal": "99.90", "collared": "99.80"}[limit_kind]
    expect_cover = limit_kind != "inverted"

    clock = T._PrintClock(monkeypatch)
    sim = T._live_sim(session="RTH")
    sim.set_price("NVDA", "100")
    sim.open_position("NVDA", 50 if is_long else -50, "100")
    order = sim.submit_order(
        StopLimitOrderRequest(
            symbol="NVDA",
            qty=50,
            side=OrderSide.SELL if is_long else OrderSide.BUY,
            time_in_force=TimeInForce.GTC,
            stop_price=float(T._mirrored("99.90", side)),
            limit_price=float(T._mirrored(limit_raw, side)),
        )
    )
    farm, _lane = T._live_farm(tmp_path / "farm", sim)
    guards: dict[str, execution.Guard] = {}
    execution.adopt_unmanaged_broker_positions(farm, guards, session="RTH")
    guard = guards["NVDA"]
    # Deliver a fresh trade print at 100.00 (never dipping to stop 99.90 / 100.10) with fresh
    # guard heartbeat so synthetic supervision would otherwise report 0 unprotected if not gated.
    clock.print_at(sim, Decimal("100"), 1, guard)
    guard.last_trade_ts = sim.now
    guard.last_heartbeat_mono = time.monotonic()

    assert str(order.id) not in guard.elected_stop_order_ids
    active_doc = execution.build_lossless_coverage_record(
        farm,
        guards,
        T._broker_positions(sim),
        session="RTH",
        now_utc=sim.now,
        last_feed_trade={},
    )
    self_check = _run_self_check_on_sim(tmp_path / "self_check", sim)
    summed = execution._working_stop_cover_qty(
        list(sim.inspect_orders("open", "NVDA")),
        "NVDA",
        exit_side,
        session="RTH",
        market_price=Decimal("100"),
        require_gtc=True,
    )

    expected_native = 50 if expect_cover else 0
    expected_gap = 0 if expect_cover else 50
    assert int(summed) == expected_native
    active = _coverage_summary(active_doc)
    guardless = _coverage_summary(self_check["coverage"])
    for view in (active, guardless):
        assert view["held"] == 50
        assert view["native"] == expected_native
        assert view["executable_stop"] == expected_native
        assert view["synthetic"] == 0
        assert view["unprotected"] == expected_gap
        assert view["agg_unprotected"] == expected_gap
        assert view["all_shares_protected"] is expect_cover
    assert active["entry_hold"] is (not expect_cover)
    assert guardless["entry_hold"] is True
    if not expect_cover:
        assert active["reason"] == "STOP_LIMIT_NOT_MARKETABLE_AT_STOP"


@pytest.mark.parametrize("side", ["LONG", "SHORT"])
def test_inverted_stop_limit_cold_restart_after_dip_and_rebound_fails_closed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    side: str,
) -> None:
    """Cold restart after inverted stop-limit dip+rebound stays fail-closed without mutating."""
    is_long = side == "LONG"
    root = tmp_path / "restart_inverted"
    clock = T._PrintClock(monkeypatch)
    sim = T._live_sim(session="RTH")
    sim.set_price("NVDA", "100")
    sim.open_position("NVDA", 50 if is_long else -50, "100")
    order = sim.submit_order(
        StopLimitOrderRequest(
            symbol="NVDA",
            qty=50,
            side=OrderSide.SELL if is_long else OrderSide.BUY,
            time_in_force=TimeInForce.GTC,
            stop_price=float(T._mirrored("99.90", side)),
            limit_price=float(T._mirrored("100.10", side)),
        )
    )

    pre_state: dict[str, Any] = {}

    def dip(ctx: SimpleNamespace) -> None:
        T._r20_tick(ctx, sim, clock, side, "99.70", 1)
        assert Decimal(str(sim.inspect_order(order.id).filled_qty or "0")) == Decimal("0")

    def rebound(ctx: SimpleNamespace) -> None:
        assert str(order.id) in ctx.guards["NVDA"].elected_stop_order_ids
        T._r20_tick(ctx, sim, clock, side, "100.00", 1)
        assert Decimal(str(sim.inspect_order(order.id).filled_qty or "0")) == Decimal("0")
        doc = execution.build_lossless_coverage_record(
            ctx.farm,
            ctx.guards,
            T._broker_positions(sim),
            session="RTH",
            now_utc=sim.now,
            last_feed_trade={},
        )
        view = _coverage_summary(doc)
        assert view["native"] == 0
        assert view["unprotected"] == 50
        assert view["all_shares_protected"] is False
        assert view["entry_hold"] is True
        pre_state["farm"] = ctx.farm
        pre_state["guard"] = ctx.guards["NVDA"]

    first_run = T._run_p3_supervisor(
        root,
        sim,
        session="RTH",
        ticks=3,
        cadence=0.0,
        trade_updates=True,
        script={1: dip, 2: rebound},
    )
    lane = first_run.farm.lanes[T._LIVE_ACCOUNT]
    assert lane.duckdb_path.is_file()

    # Cold restart on the same root/journal with fresh in-memory guards at rebound price 100.00.
    sim.reset_call_log()
    restarted_readings: dict[str, dict[str, Any]] = {}

    def on_restart_tick(ctx: SimpleNamespace) -> None:
        assert ctx.farm is not pre_state["farm"]
        assert ctx.guards["NVDA"] is not pre_state["guard"]
        assert str(order.id) not in ctx.guards["NVDA"].elected_stop_order_ids
        T._r20_tick(ctx, sim, clock, side, "100.00", 1)
        guard = ctx.guards["NVDA"]
        guard.last_trade_ts = sim.now
        guard.last_heartbeat_mono = time.monotonic()
        doc = execution.build_lossless_coverage_record(
            ctx.farm,
            ctx.guards,
            T._broker_positions(sim),
            session="RTH",
            now_utc=sim.now,
            last_feed_trade={},
        )
        restarted_readings["after_rebound_tick"] = _coverage_summary(doc)

    restarted = T._run_p3_supervisor(
        root,
        sim,
        session="RTH",
        ticks=3,
        cadence=0.0,
        trade_updates=True,
        script={1: on_restart_tick},
    )

    assert sim.calls(kind="mutating") == []
    assert Decimal(str(sim.inspect_order(order.id).filled_qty or "0")) == Decimal("0")
    assert _enum_val(sim.inspect_order(order.id).status) == "new"

    expected_hold_positions = [f"{T._LIVE_ACCOUNT}:NVDA"]
    cov_docs = restarted.drive.docs[T._COVERAGE_MANIFEST]
    assert cov_docs
    for cov_doc in (*cov_docs, restarted.coverage):
        summary = _coverage_summary(cov_doc)
        assert summary["held"] == 50
        assert summary["native"] == 0
        assert summary["executable_stop"] == 0
        assert summary["synthetic"] == 0
        assert summary["unprotected"] == 50
        assert summary["agg_unprotected"] == 50
        assert summary["all_shares_protected"] is False
        assert summary["entry_hold"] is True
        assert cov_doc["entry_hold_positions"] == expected_hold_positions
        assert cov_doc["entry_hold"]["held"] is True
        assert cov_doc["entry_hold"]["cause"] == "PROTECTION_GAP"

    tick_view = restarted_readings["after_rebound_tick"]
    assert tick_view["native"] == 0
    assert tick_view["synthetic"] == 0
    assert tick_view["unprotected"] == 50
    assert tick_view["all_shares_protected"] is False
    assert tick_view["entry_hold"] is True
    assert tick_view["reason"] == "STOP_LIMIT_NOT_MARKETABLE_AT_STOP"

    status_docs = restarted.drive.docs[T._EXECUTION_STATUS]
    assert status_docs
    for status_doc in (*status_docs, restarted.status):
        assert status_doc["entry_hold"]["held"] is True
        assert status_doc["entry_hold"]["cause"] == "PROTECTION_GAP"
        assert status_doc["entry_hold"]["positions"] == expected_hold_positions
        assert status_doc["entry_fault"] is True
        assert status_doc["lossless_coverage"]["unprotected_shares_count"] == 50
        assert status_doc["lossless_coverage"]["all_shares_protected"] is False
    assert "ENTRY_HELD" in restarted.drive.statuses()
