"""W12. A position snapshot that lags an exit's own fill never sizes a second sale (#664 P1-1)."""

from collections.abc import Generator
from contextlib import contextmanager
from decimal import Decimal
from pathlib import Path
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
    ("raw", "held", "left"),
    [(3, 0, [(3, 1), (3, 2)]), (2, 0, [(2, 2)]), (1, 0, [(1, 1)]), (0, 0, []), (4, 0, None)],
)
def test_one_drop_settles_shared_claims_once(
    tmp_path: Path, raw: int, held: int, left: list[tuple[int, int]] | None
) -> None:
    _farm, _sim, guard = _open(tmp_path, False)
    for cid, sold in (("exit-a", 1), ("exit-b", 2)):
        guard._record_exit_fill_claim(cid, Decimal(3), Decimal(sold))
        guard.ended_order_reads[cid] = ("filled", str(sold))
    before = _claims(guard)
    effective, _ = guard._effective_held_after_exit_claims(Decimal(raw), prune=True)
    assert effective == held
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
@pytest.mark.parametrize("fault", ["403", "full-page"])
def test_unreadable_entry_fills_block_the_sale(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, funded: bool, fault: str
) -> None:
    farm, sim, guard = _open(tmp_path, funded, auto_fill=True)
    _stop_two(sim)
    held = sim.get_open_position(_SYM)
    _sell("residual", farm, sim, guard)
    read = sim.get_orders

    def orders(request: Any = None) -> Any:
        if getattr(request, "after", None) is None:
            return read(request)
        if fault == "403":
            raise _api_error(403, "scripted")
        return read(request)[:1] * runner.OPEN_ORDER_READ_LIMIT

    monkeypatch.setattr(sim, "get_orders", orders)
    sim.open_position(_SYM, 1, "173.29")
    with _replay(sim, held):
        _tick(sim, guard)
    assert _exits(sim) == [1] and _claims(guard) == [(3, 1)]
    assert guard.protection_fault_code == "EXIT_CLAIM_UNCONFIRMED"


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
@pytest.mark.parametrize("granted", [0, 1, 2], ids=["order", "replacement-hop", "entry-fills"])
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
    reads = [c.name for c in sim.calls() if c.name in ("get_orders", "get_order_by_id")]
    reads += [c.name for c in sim.calls("get_order_by_client_id")]
    assert len(reads) == granted and len(taken) == granted + 1
    assert _held(sim) == 2  # nothing more was sold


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
