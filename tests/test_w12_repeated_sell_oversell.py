"""W12. A position snapshot that lags an exit's own fill never sizes a second sale (#664 P1-1)."""

import time
from collections.abc import Generator
from contextlib import contextmanager
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from alpaca.trading.enums import OrderSide, TimeInForce
from alpaca.trading.requests import LimitOrderRequest, ReplaceOrderRequest, StopOrderRequest
from tests.alpaca_sim import FaultInjectingAlpacaSim, _api_error
from tests.test_item851_trim_close import _NOW, _SYM, _position

from tier0_sota.live import execution, runner
from tier0_sota.live import paper_farm as pf

pytestmark = pytest.mark.usefixtures("no_live_broker_access")
_MODES = pytest.mark.parametrize("funded", [False, True], ids=["PAPER", "LIVE"])
_FEED = "/account/activities/FILL"
_Setup = tuple[pf.PaperFarmCoordinator, FaultInjectingAlpacaSim, execution.Guard]


def _open(root: Path, funded: bool, side: str = "LONG", *, auto_fill: bool = False) -> _Setup:
    farm, sim, guard = _position(root, side, funded=funded)
    sim.set_account(buying_power="5000")
    sim.auto_fill = auto_fill
    runner.refresh_accounts(farm, _NOW, "RTH", publish=False)
    return farm, sim, guard


def _trim(farm: pf.PaperFarmCoordinator, guard: execution.Guard) -> list[str]:
    return execution.reconcile_eod_regt_trims(farm, {_SYM: guard}, session="RTH", now_utc=_NOW)


def _tick(sim: FaultInjectingAlpacaSim, guard: execution.Guard) -> None:
    """One RTH print through the stop, a second after the last."""
    sim.advance(1)
    guard.last_exit_check = 0.0
    guard.on_price(Decimal("100") if guard.side == "LONG" else Decimal("250"), "RTH")


def _sell(path: str, farm: pf.PaperFarmCoordinator, sim: Any, guard: execution.Guard) -> None:
    if path in ("trim", "replaced"):
        assert _trim(farm, guard)[0].endswith(":REGT_TRIM_FULL_FLATTEN")
        return
    guard.triggered = guard.deferred_residual_exit = path == "residual"
    _tick(sim, guard)


@contextmanager
def _replay(sim: FaultInjectingAlpacaSim, position: Any, **changes: str) -> Generator[None]:
    stale = position.model_copy(update=changes)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(sim, "get_open_position", lambda symbol: stale)
        patch.setattr(sim, "get_all_positions", lambda: [stale])
        yield


def _exits(sim: FaultInjectingAlpacaSim) -> list[int]:
    orders = sim.inspect_orders("all", _SYM)
    exits = [o for o in orders if str(o.client_order_id).startswith("exit-")]
    return [int(Decimal(str(o.qty))) for o in sorted(exits, key=lambda o: o.submitted_at)]


@_MODES
@pytest.mark.parametrize("late", [False, True], ids=["auto-fill", "fill-after-ack"])
@pytest.mark.parametrize("path", ["trim", "ladder", "short", "residual"])
def test_lagging_snapshot_sells_once(tmp_path: Path, funded: bool, late: bool, path: str) -> None:
    side = "SHORT" if path == "short" else "LONG"
    farm, sim, guard = _open(tmp_path, funded, side, auto_fill=not late)
    held = sim.get_open_position(_SYM)
    _sell(path, farm, sim, guard)
    for order in sim.inspect_orders("open", _SYM):
        sim.fill(order.id)
    with _replay(sim, held):
        for _ in range(3):
            _tick(sim, guard)
            _trim(farm, guard)
            assert sim.inspect_position(_SYM) is None
        assert not guard.lifecycle_closed
        assert guard.deferred_residual_exit is (path == "residual")
    assert _exits(sim) == [3]
    _tick(sim, guard)
    assert guard.lifecycle_closed and guard.exit_fill_claims == {}


@_MODES
@pytest.mark.parametrize("path", ["trim", "replaced", "ladder"])
@pytest.mark.parametrize(("sold", "stale"), [(1, False), (1, True), (0, True)])
def test_canceled_exit_leaves_only_its_remainder(
    tmp_path: Path, funded: bool, path: str, sold: int, stale: bool
) -> None:
    farm, sim, guard = _open(tmp_path, funded)
    held = sim.get_open_position(_SYM)
    _sell(path, farm, sim, guard)
    (order,) = sim.inspect_orders("open", _SYM)
    if path == "replaced":
        order = sim.replace_order_by_id(order.id, ReplaceOrderRequest(qty=2))
        sim.advance(1)
    if sold:
        sim.fill_partial(order.id, sold)
    sim.external_cancel(order.id)
    sim.auto_fill = True
    with _replay(sim, held if stale else sim.get_open_position(_SYM)):
        for _ in range(3):
            _tick(sim, guard)
    assert _exits(sim) == [3, 3 - sold]
    assert sim.inspect_position(_SYM) is None


@_MODES
@pytest.mark.parametrize("status", [None, 404, 500], ids=["working", "404", "500"])
def test_unsettled_flatten_blocks_second_sale(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, funded: bool, status: int | None
) -> None:
    farm, sim, guard = _open(tmp_path, funded)
    held = sim.get_open_position(_SYM)
    _sell("trim", farm, sim, guard)
    read = sim.get_order_by_client_id

    def lookup(cid: str) -> Any:
        if status and cid.startswith(execution._REGT_TRIM_EXIT_PREFIX):
            raise _api_error(status, "scripted")
        return read(cid)

    monkeypatch.setattr(sim, "get_order_by_client_id", lookup)
    with _replay(sim, held):
        _tick(sim, guard)
        guard.triggered = guard.reverse_flatten = False  # reach the flatten branch itself
        monkeypatch.setattr(execution, "_read_open_order_book", lambda broker: ([], True))
        assert _trim(farm, guard) == [f"{guard.lane.account}:{_SYM}:REGT_TRIM_AWAITING_FLAT"]
    assert _exits(sim) == [3]
    assert bool(guard.protection_fault_code) is bool(status)


@_MODES
@pytest.mark.parametrize("cold", [False, True], ids=["warm", "cold"])
@pytest.mark.parametrize("path", ["trim", "ladder"])
@pytest.mark.parametrize("available", ["3", "0"])
def test_claims_survive_rebuild(
    tmp_path: Path, funded: bool, cold: bool, path: str, available: str
) -> None:
    farm, sim, guard = _open(tmp_path, funded, auto_fill=True)
    assert guard._reconcile_state_payload() is None
    held = sim.get_open_position(_SYM)
    _sell(path, farm, sim, guard)
    assert list(guard.exit_fill_claims.values()) == [(Decimal("3"), Decimal("0"))]
    with _replay(sim, held, qty_available=available):
        if not cold:
            _tick(sim, guard)  # read the fill, which only the merge can then carry over
        listed = runner.refresh_accounts(farm, _NOW, "RTH", publish=False)
        known = None if cold else {_SYM: guard}
        rebuilt = execution.restore_guards(farm, listed, existing_guards=known, now_utc=_NOW)[_SYM]
        assert rebuilt is not guard and rebuilt.exit_fill_claims == guard.exit_fill_claims
        rebuilt.triggered = rebuilt.reverse_flatten = False  # the trim reads the ladder's rung
        _trim(farm, rebuilt)
        for _ in range(3):
            _tick(sim, rebuilt)
    assert _exits(sim) == [3] and sim.inspect_position(_SYM) is None


def _claims(guard: execution.Guard) -> list[tuple[int, int]]:
    return [(int(basis), int(sold)) for basis, sold in guard.exit_fill_claims.values()]


def _held(sim: FaultInjectingAlpacaSim) -> int:
    position = sim.inspect_position(_SYM)
    return 0 if position is None else int(Decimal(str(position.qty)))


def _stop_two(sim: FaultInjectingAlpacaSim) -> Any:
    """An owner's working stop over two of the three shares."""
    return sim.submit_order(
        StopOrderRequest(
            symbol=_SYM,
            qty=2,
            side=OrderSide.SELL,
            stop_price=50.0,
            time_in_force=TimeInForce.GTC,
        )
    )


def _cold(farm: pf.PaperFarmCoordinator) -> execution.Guard:
    listed = runner.refresh_accounts(farm, _NOW, "RTH", publish=False)
    return execution.restore_guards(farm, listed, now_utc=_NOW)[_SYM]


@pytest.mark.parametrize(
    ("raw", "left"),
    [(3, [(3, 1), (3, 2)]), (2, [(2, 2)]), (1, [(1, 1)]), (0, []), (4, None)],
)
def test_one_drop_settles_shared_claims_once(
    tmp_path: Path, raw: int, left: list[tuple[int, int]] | None
) -> None:
    _farm, _sim, guard = _open(tmp_path, False)
    for cid, sold in (("exit-a", 1), ("exit-b", 2)):
        guard._record_exit_fill_claim(cid, Decimal(3), Decimal(sold))
        guard.ended_order_reads[cid] = ("filled", str(sold))
    before = _claims(guard)
    capped = guard._cap_held_by_exit_claims(Decimal(raw), fills={})
    assert capped == (0 if left == [] else None)
    assert _claims(guard) == (before if left is None else left)
    if raw == 1:  # the order's cumulative fill, read again, does not bring back a settled share
        guard._settle_exit_fill_claim("exit-b", "filled", Decimal(2))
        assert _claims(guard) == [(1, 1)]


@_MODES
def test_changing_snapshots_never_reopen_a_sale(tmp_path: Path, funded: bool) -> None:
    farm, sim, guard = _open(tmp_path, funded)
    three = sim.get_open_position(_SYM)
    _sell("ladder", farm, sim, guard)
    (order,) = sim.inspect_orders("open", _SYM)
    sim.fill_partial(order.id, 1)
    two = sim.get_open_position(_SYM)
    sim.external_cancel(order.id)
    sim.auto_fill = True
    for stale in (three, two, three, two):
        with _replay(sim, stale, qty_available=str(stale.qty)):
            _tick(sim, guard)
            _tick(sim, guard)
        assert _held(sim) == 0 and _exits(sim) == [3, 2]


@_MODES
@pytest.mark.parametrize("cold", [False, True], ids=["warm", "cold"])
@pytest.mark.parametrize("resting", [False, True], ids=["new-buy", "resting-buy"])
def test_replenished_share_is_sold(tmp_path: Path, funded: bool, cold: bool, resting: bool) -> None:
    farm, sim, guard = _open(tmp_path, funded, auto_fill=True)
    _stop_two(sim)
    if resting:  # submitted before the exit, filled after it
        sim.wash_trade_protection = False
        bid = sim.submit_order(
            LimitOrderRequest(
                symbol=_SYM,
                qty=1,
                side=OrderSide.BUY,
                limit_price=60.0,
                time_in_force=TimeInForce.DAY,
            )
        )
    _sell("residual", farm, sim, guard)
    assert _exits(sim) == [1] and _held(sim) == 2
    sim.advance(1)
    if resting:
        sim.fill(bid.id)
    else:
        sim.open_position(_SYM, 1, "173.29")
    three = sim.get_open_position(_SYM)
    if cold:
        guard.save()
        guard = _cold(farm)
        assert guard.triggered and guard.exit_claim_timestamps
    assert _claims(guard)
    _tick(sim, guard)
    assert _exits(sim) == [1, 1] and _held(sim) == 2
    with _replay(sim, three):  # the buy stood in for the first sale only
        _tick(sim, guard)
        _tick(sim, guard)
    assert _exits(sim) == [1, 1] and _held(sim) == 2


@_MODES
@pytest.mark.parametrize("fault", ["403", "not-a-list", "page-bound"])
def test_unreadable_entry_fills_block_the_sale(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, funded: bool, fault: str
) -> None:
    farm, sim, guard = _open(tmp_path, funded, auto_fill=True)
    _stop_two(sim)
    held = sim.get_open_position(_SYM)
    _sell("residual", farm, sim, guard)
    pages: list[Any] = []
    get = sim.get

    def feed(path: str, params: Any = None, **kwargs: Any) -> Any:
        if path != _FEED:
            return get(path, params, **kwargs)
        pages.append(params.get("page_token"))
        if fault == "403":
            raise _api_error(403, "scripted")
        if fault == "not-a-list":
            return {"message": "scripted"}
        size = int(params["page_size"])
        return [{"id": f"{len(pages)}-{n}", "symbol": "OTHER"} for n in range(size)]

    monkeypatch.setattr(sim, "get", feed)
    assert guard._unclaimed_entry_fills(SimpleNamespace(), lambda: None) is None  # no feed
    sim.open_position(_SYM, 1, "173.29")
    with _replay(sim, held):
        _tick(sim, guard)
    assert _exits(sim) == [1] and _claims(guard) == [(3, 1)]
    assert guard.protection_fault_code == "EXIT_CLAIM_UNCONFIRMED"
    if fault == "page-bound":  # each page asked for after the last row of the one before
        size = execution._DEFERRED_OWNER_ACTIVITY_PAGE_SIZE
        bound = execution._DEFERRED_OWNER_ACTIVITY_PAGES
        assert pages == [None, *(f"{n}-{size - 1}" for n in range(1, bound))]


@_MODES
@pytest.mark.parametrize("submit", ["ok", "refused", "rejected"])
def test_trim_settles_before_it_releases_cover(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, funded: bool, submit: str
) -> None:
    farm, sim, guard = _open(tmp_path, funded, auto_fill=True)
    stop = _stop_two(sim)
    three = sim.get_open_position(_SYM)
    _sell("residual", farm, sim, guard)
    guard = _cold(farm)
    guard.triggered = guard.deferred_residual_exit = guard.reverse_flatten = False
    stale = [three.model_copy(update={"qty_available": free}) for free in ("0", "3")]
    monkeypatch.setattr(sim, "get_all_positions", lambda: [stale[0]])
    monkeypatch.setattr(sim, "get_open_position", lambda symbol: stale[1])
    if submit == "refused":
        sim.fail_next("submit_order", 403)
    elif submit == "rejected":
        sim.reject_next_order()
    (action,) = _trim(farm, guard)
    assert sim.inspect_order(stop.id).status.value == "canceled"
    assert guard.triggered and guard.reverse_flatten and guard.regt_trim_target_qty == 0
    if submit == "ok":
        assert action.endswith(":REGT_TRIM_FULL_FLATTEN")
        assert _exits(sim) == [1, 2] and _held(sim) == 0
        return
    assert guard.protection_fault_code
    assert _held(sim) == 2
    _tick(sim, guard)  # still armed: the ladder sells the two shares left without cover
    assert _held(sim) == 0


@_MODES
@pytest.mark.parametrize("cold", [False, True], ids=["warm", "cold"])
def test_side_flip_disarms_the_lifecycle(tmp_path: Path, funded: bool, cold: bool) -> None:
    farm, sim, guard = _open(tmp_path, funded, auto_fill=True)
    held = sim.get_open_position(_SYM)
    _sell("ladder", farm, sim, guard)
    sim.open_position(_SYM, -3, "173.29")
    _tick(sim, guard)
    assert guard.side_flip_detected and _held(sim) == -3
    with _replay(sim, held):
        if cold:
            guard = _cold(farm)
        assert guard.side_flip_detected
        for _ in range(3):
            _tick(sim, guard)
            assert _trim(farm, guard) == []
    assert _exits(sim) == [3] and _held(sim) == -3


@_MODES
@pytest.mark.parametrize("path", ["trim", "ladder"])
@pytest.mark.parametrize("ack", [False, True], ids=["later-read", "ack"])
def test_filled_order_that_states_no_shares_blocks_the_next(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, funded: bool, path: str, ack: bool
) -> None:
    farm, sim, guard = _open(tmp_path, funded, auto_fill=True)
    held = sim.get_open_position(_SYM)
    read, submit = sim.get_order_by_client_id, sim.submit_order

    def contradictory(order: Any) -> Any:
        return order.model_copy(update={"status": "filled", "filled_qty": "0"})

    monkeypatch.setattr(sim, "get_order_by_client_id", lambda cid: contradictory(read(cid)))
    if ack:
        monkeypatch.setattr(sim, "submit_order", lambda request: contradictory(submit(request)))
    _sell(path, farm, sim, guard)
    assert _claims(guard) == [(3, 3 if ack else 0)]
    assert (guard.protection_fault_code == "EXIT_CLAIM_UNCONFIRMED") is ack
    with _replay(sim, held):
        for _ in range(3):
            _tick(sim, guard)
            _trim(farm, guard)
    assert guard.protection_fault_code == "EXIT_CLAIM_UNCONFIRMED"
    assert _exits(sim) == [3] and _held(sim) == 0


@_MODES
@pytest.mark.parametrize(
    "granted", [0, 1, 2, 3], ids=["order", "replacement-hop", "entry-fills", "position"]
)
def test_trim_claim_reads_are_all_charged(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, funded: bool, granted: int
) -> None:
    farm, sim, guard = _open(tmp_path, funded)
    held = sim.get_open_position(_SYM)
    _sell("ladder", farm, sim, guard)
    (order,) = sim.inspect_orders("open", _SYM)
    successor = sim.replace_order_by_id(order.id, ReplaceOrderRequest(qty=2))
    sim.advance(1)
    sim.fill_partial(successor.id, 1)
    sim.external_cancel(successor.id)
    guard = _cold(farm)
    guard.triggered = guard.reverse_flatten = False
    budget, taken = guard.lane.rate_budget, []
    consume = budget.try_consume

    def scripted(now_s: float, *, is_exit: bool = False) -> bool:
        if not is_exit:
            return consume(now_s, is_exit=is_exit)
        taken.append(now_s)
        return len(taken) <= granted

    monkeypatch.setattr(budget, "try_consume", scripted)
    with _replay(sim, held):
        monkeypatch.setattr(execution, "_read_open_order_book", lambda broker: ([], True))
        sim.reset_call_log()
        assert _trim(farm, guard) == [f"{guard.lane.account}:{_SYM}:REGT_TRIM_DEFERRED_RATE_BUDGET"]
    reads = ["get_order_by_client_id", "get_order_by_id", "get_account_activities"]
    assert [c.name for c in sim.calls() if c.name in reads] == reads[:granted]
    assert len(taken) == granted + 1
    assert _held(sim) == 2 and not guard.triggered  # nothing more was sold, nor left armed


@_MODES
def test_acknowledged_rung_lost_to_404_is_not_resubmitted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, funded: bool
) -> None:
    farm, sim, guard = _open(tmp_path, funded, auto_fill=True)
    held = sim.get_open_position(_SYM)
    _sell("ladder", farm, sim, guard)

    def missing(cid: str) -> Any:
        raise _api_error(404, "scripted")

    monkeypatch.setattr(sim, "get_order_by_client_id", missing)
    with _replay(sim, held):
        for _ in range(2):
            _tick(sim, guard)
            assert guard.protection_fault_code == "EXIT_CLAIM_UNCONFIRMED"
    assert len(sim.calls("submit_order")) == 1 and _held(sim) == 0


def _attempts(sim: FaultInjectingAlpacaSim) -> list[int]:
    """Shares of every exit order sent, one the broker refused included."""
    sent = [call.payload or {} for call in sim.calls("submit_order")]
    return [
        int(Decimal(str(order["qty"])))
        for order in sent
        if str(order.get("client_order_id")).startswith("exit-")
    ]


def _bid(sim: FaultInjectingAlpacaSim, qty: int) -> Any:
    """An owner's resting buy, far below the market."""
    sim.wash_trade_protection = False
    return sim.submit_order(
        LimitOrderRequest(
            symbol=_SYM,
            qty=qty,
            side=OrderSide.BUY,
            limit_price=60.0,
            time_in_force=TimeInForce.DAY,
        )
    )


def _spend_all_but(guard: execution.Guard, left: int) -> None:
    budget = guard.lane.rate_budget
    while execution._rate_budget_has_capacity(budget, time.time(), is_exit=True, slots=left + 1):
        assert budget.try_consume(time.time(), is_exit=True)


@_MODES
@pytest.mark.parametrize("rebuild", ["none", "warm", "cold"])
@pytest.mark.parametrize("bought", [0, 1], ids=["stale-rise", "later-buy"])
def test_ceiling_outlives_the_last_claim(
    tmp_path: Path, funded: bool, rebuild: str, bought: int
) -> None:
    farm, sim, guard = _open(tmp_path, funded, auto_fill=True)
    stop = _stop_two(sim)
    three = sim.get_open_position(_SYM)
    _sell("residual", farm, sim, guard)
    _tick(sim, guard)  # the genuine two shares settle the claim
    assert guard.exit_fill_claims == {} and guard.exit_inventory_ceiling == 2
    sim.external_cancel(stop.id)
    if bought:
        sim.advance(1)
        sim.open_position(_SYM, 1, "173.29")
    if rebuild == "cold":
        guard = _cold(farm)
    elif rebuild == "warm":
        listed = runner.refresh_accounts(farm, _NOW, "RTH", publish=False)
        known = {_SYM: guard}
        rebuilt = execution.restore_guards(farm, listed, existing_guards=known, now_utc=_NOW)
        assert rebuilt[_SYM] is not guard
        guard = rebuilt[_SYM]
    assert guard.exit_inventory_ceiling == 2 and guard.exit_ceiling_at
    assert len(guard.exit_acknowledged_rungs) == 1
    with _replay(sim, three, qty_available="3"):
        for _ in range(3):
            _tick(sim, guard)
    assert _attempts(sim) == [1, 2 + bought] and _held(sim) == 0
    _tick(sim, guard)
    assert guard.lifecycle_closed and guard._reconcile_state_payload() is None


def test_buy_the_position_does_not_show_yet_is_not_used_up(tmp_path: Path) -> None:
    _farm, _sim, guard = _open(tmp_path, False)
    guard._record_exit_fill_claim("exit-a", Decimal(3), Decimal(1), sized_at=_NOW)
    guard.ended_order_reads["exit-a"] = ("filled", "1")
    fills = {"buy": Decimal(2)}
    assert guard._cap_held_by_exit_claims(Decimal(2), fills=fills) == 2
    assert guard.exit_fill_claims == {} and guard.exit_claim_replenishments == {}
    assert guard.exit_ceiling_at == _NOW.isoformat()  # still the time of the exit
    assert guard._cap_held_by_exit_claims(Decimal(3), fills=fills) == 3
    assert guard.exit_claim_replenishments == {"buy": Decimal(1)}
    assert guard._cap_held_by_exit_claims(Decimal(5), fills={"buy": Decimal(1)}) == 4
    assert guard.exit_claim_replenishments == {"buy": Decimal(2)}
    assert guard._cap_held_by_exit_claims(Decimal(5), fills={}) == 4


@_MODES
@pytest.mark.parametrize("cold", [False, True], ids=["warm", "cold"])
@pytest.mark.parametrize("then", ["partial", "canceled", "replaced"])
def test_share_of_an_unfinished_buy_is_sold(
    tmp_path: Path, funded: bool, cold: bool, then: str
) -> None:
    farm, sim, guard = _open(tmp_path, funded, auto_fill=True)
    _stop_two(sim)
    bid = _bid(sim, 2)
    _sell("residual", farm, sim, guard)
    sim.advance(1)
    sim.fill_partial(bid.id, 1)
    if then == "canceled":
        sim.external_cancel(bid.id)
    elif then == "replaced":
        sim.replace_order_by_id(bid.id, ReplaceOrderRequest(limit_price=61.0))
    if cold:
        guard.save()
        guard = _cold(farm)
    _tick(sim, guard)
    assert _attempts(sim) == [1, 1] and _held(sim) == 2


@_MODES
@pytest.mark.parametrize("cold", [False, True], ids=["warm", "cold"])
@pytest.mark.parametrize("chain", ["replaced", "same-order", "pre-claim"])
def test_no_execution_is_credited_twice(
    tmp_path: Path, funded: bool, cold: bool, chain: str
) -> None:
    farm, sim, guard = _open(tmp_path, funded, auto_fill=True)
    bid = _bid(sim, 2)
    if chain == "pre-claim":
        sim.fill_partial(bid.id, 1)
        sim.advance(1)
    held = sim.get_open_position(_SYM)
    _sell("ladder", farm, sim, guard)
    sim.advance(1)
    if chain != "pre-claim":
        sim.fill_partial(bid.id, 1)
        with _replay(sim, held, qty_available="1"):
            _tick(sim, guard)
        assert _exits(sim) == [3, 1] and _held(sim) == 0
        sim.advance(1)
        if chain == "replaced":
            bid = sim.replace_order_by_id(bid.id, ReplaceOrderRequest(limit_price=61.0))
            sim.advance(1)
    sim.fill(bid.id)
    assert _held(sim) == 1
    if cold:
        guard = _cold(farm)
    for free in ("1", str(held.qty)):
        with _replay(sim, held, qty_available=free):
            for _ in range(2):
                _tick(sim, guard)
    assert _attempts(sim) == ([4, 1] if chain == "pre-claim" else [3, 1, 1])
    assert _held(sim) == 0


@_MODES
@pytest.mark.parametrize("cold", [False, True], ids=["warm", "cold"])
def test_side_flip_seen_by_the_coverage_pass_is_durable(
    tmp_path: Path, funded: bool, cold: bool
) -> None:
    farm, sim, guard = _open(tmp_path, funded)
    held = sim.get_open_position(_SYM)
    _sell("ladder", farm, sim, guard)
    (order,) = sim.inspect_orders("open", _SYM)
    sim.fill_partial(order.id, 1)
    sim.external_cancel(order.id)
    sim.open_position(_SYM, -5, "173.29")
    actions = execution.ensure_native_protective_stops(
        farm, {_SYM: guard}, session="RTH", now_utc=_NOW
    )
    assert f"{guard.lane.account}:{_SYM}:SIDE_FLIP" in actions
    sim.auto_fill = True
    with _replay(sim, held):
        lifecycle = guard.client_id
        if cold:
            guard = _cold(farm)
        assert guard.side_flip_detected and guard.client_id == lifecycle
        for _ in range(3):
            _tick(sim, guard)
            assert _trim(farm, guard) == []
    assert _attempts(sim) == [3] and _held(sim) == -3


def test_every_side_flip_goes_through_the_journaled_disarm() -> None:
    source = Path(execution.__file__).read_text(encoding="utf-8")
    assert source.count("side_flip_detected = True") == 1
    assert source.count("._disarm_for_side_flip()") == 8


@_MODES
@pytest.mark.parametrize("left", [4, None], ids=["four-exit-slots", "read-slots"])
def test_claim_reads_never_take_order_capacity(
    tmp_path: Path, funded: bool, left: int | None
) -> None:
    farm, sim, guard = _open(tmp_path, funded, auto_fill=True)
    held = sim.get_open_position(_SYM)
    _sell("ladder", farm, sim, guard)
    lane, budget = guard.lane, guard.lane.rate_budget
    with _replay(sim, held):
        _tick(sim, guard)  # reads the rung as filled
        _tick(sim, guard)  # and learns nothing new: from here on the guard waits
        if left is not None:
            _spend_all_but(guard, left)
        sent = guard.exit_last_order_call_mono
        for _ in range(4):
            used = len(budget._timestamps)
            _tick(sim, guard)
            if left is None:
                assert len(budget._timestamps) > used
            else:
                assert len(budget._timestamps) == used
            assert guard.exit_last_order_call_mono == sent and not guard.exit_act_due
    # Every read was paid for out of the read slots: the exit reserve is whole.
    if left is None:
        assert sim.calls("get_account_activities")
        assert len(budget._timestamps) <= budget.max_rpm - budget.exit_reserve_rpm
    assert not lane.counters.get("exit_read_unslotted_total")
    assert _exits(sim) == [3] and _held(sim) == 0


@_MODES
def test_claim_read_without_a_read_slot_is_not_sent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, funded: bool
) -> None:
    farm, sim, guard = _open(tmp_path, funded, auto_fill=True)
    held = sim.get_open_position(_SYM)
    _sell("ladder", farm, sim, guard)
    lane = guard.lane
    _spend_all_but(guard, lane.rate_budget.exit_reserve_rpm)
    with _replay(sim, held):
        guard._note_exit_act()  # an acting run: its other reads may use the reserve
        skipped: list[str] = []
        monkeypatch.setattr(guard, "_note_exit_skip", skipped.append)
        sent = guard.exit_last_order_call_mono
        sim.reset_call_log()
        _tick(sim, guard)
    assert skipped == ["the read of its exit fill claim"]
    assert sim.calls("get_account_activities") == [] == sim.calls("submit_order")
    assert not lane.counters.get("exit_read_unslotted_total")
    assert guard.exit_act_due and guard.exit_last_order_call_mono == sent


@_MODES
@pytest.mark.parametrize("side", ["LONG", "SHORT"])
@pytest.mark.parametrize("path", ["ladder", "trim"])
@pytest.mark.parametrize("at", ["order", "feed"])
def test_position_is_read_after_every_claim_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, funded: bool, side: str, path: str, at: str
) -> None:
    farm, sim, guard = _open(tmp_path, funded, side)
    _sell("trim", farm, sim, guard)
    (order,) = sim.inspect_orders("open", _SYM)
    sim.fill_partial(order.id, 1)
    sim.external_cancel(order.id)
    sim.auto_fill = True
    guard = _cold(farm)
    if path == "trim":
        guard.triggered = guard.reverse_flatten = False
    get = sim.get
    hook = "/orders:by_client_order_id" if at == "order" else _FEED

    def owner_closes_first(where: str, params: Any = None, **kwargs: Any) -> Any:
        claimed = at == "feed" or str((params or {}).get("client_order_id")) in (
            guard.exit_fill_claims
        )
        if where == hook and claimed and _held(sim):
            sim.open_position(_SYM, -_held(sim), "173.29")
        return get(where, params, **kwargs)

    monkeypatch.setattr(sim, "get", owner_closes_first)
    sim.reset_call_log()
    if path == "trim":
        assert _trim(farm, guard)[0].endswith(":REGT_TRIM_FULL_FLATTEN")
    else:
        _tick(sim, guard)
    assert _held(sim) == 0 and sim.calls("submit_order") == []
    assert sim.calls("get_account_activities")
    assert sim.calls()[-1].name == "get_open_position"


@_MODES
@pytest.mark.parametrize("path", ["trim", "ladder"])
def test_contradictory_memo_is_never_taken_for_an_unsold_order(
    tmp_path: Path, funded: bool, path: str
) -> None:
    farm, sim, guard = _open(tmp_path, funded, auto_fill=True)
    held = sim.get_open_position(_SYM)
    _sell(path, farm, sim, guard)
    guard.ended_reads_session = "RTH"  # a new session would forget the memo
    (cid,) = guard.exit_fill_claims
    guard.note_order_read(SimpleNamespace(status="filled", filled_qty="0"), key=cid)
    with _replay(sim, held):
        for _ in range(2):
            _tick(sim, guard)
            assert guard.protection_fault_code == "EXIT_CLAIM_UNCONFIRMED"
        guard.triggered = guard.reverse_flatten = False  # reach the flatten branch itself
        assert _trim(farm, guard)[0].endswith(":REGT_TRIM_AWAITING_FLAT")
    assert _attempts(sim) == [3] and _held(sim) == 0


@_MODES
def test_settled_rung_lost_to_404_is_not_resubmitted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, funded: bool
) -> None:
    farm, sim, guard = _open(tmp_path, funded, auto_fill=True)
    stop = _stop_two(sim)
    _sell("residual", farm, sim, guard)
    _tick(sim, guard)
    assert guard.exit_fill_claims == {}
    sim.external_cancel(stop.id)
    guard = _cold(farm)

    def missing(cid: str) -> Any:
        raise _api_error(404, "scripted")

    monkeypatch.setattr(sim, "get_order_by_client_id", missing)
    for _ in range(2):
        _tick(sim, guard)
        assert guard.protection_fault_code == "EXIT_CLAIM_UNCONFIRMED"
    assert _attempts(sim) == [1] and _held(sim) == 2
