"""W12. A position snapshot that lags an exit's own fill never sizes a second sale (#664 P1-1)."""

from collections.abc import Generator
from contextlib import contextmanager
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest
from alpaca.trading.requests import ReplaceOrderRequest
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
