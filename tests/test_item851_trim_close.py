"""Item 851. Follow an owner-opened position from the trim to the flat rebuild."""

from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from uuid import UUID

import pytest
from tests.alpaca_sim import FaultInjectingAlpacaSim

from tier0_sota.live import execution, runner
from tier0_sota.live import paper_farm as pf

pytestmark = pytest.mark.usefixtures("no_live_broker_access")
_SYM = "ZTRMX"
_PRICE = Decimal("173.29")
_NOW = datetime(2026, 9, 21, 19, 50, tzinfo=UTC)


def _position(
    root: Path, side: str, *, funded: bool = False, attach_stops: bool = False
) -> tuple[pf.PaperFarmCoordinator, FaultInjectingAlpacaSim, execution.Guard]:
    sim = FaultInjectingAlpacaSim(start=_NOW, session="RTH", auto_fill=False, paper=not funded)
    sim.set_account(equity="71", last_equity="71", multiplier="1")
    sim.set_asset(_SYM, marginable=False)
    sim.open_position(_SYM, 3 if side == "LONG" else -3, _PRICE)
    farm: pf.PaperFarmCoordinator
    if funded:
        farm = pf.AlpacaLiveVenueCoordinator(root, trading_client=sim)
    else:
        clients = {key: FaultInjectingAlpacaSim(start=_NOW) for key in pf.ALPACA_LANE_PROFILES}
        clients[next(iter(clients))] = sim
        farm = pf.PaperFarmCoordinator(root, alpaca_clients=clients)
    runner.refresh_accounts(farm, _NOW, "RTH", publish=False)
    (guard,) = execution.adopt_unmanaged_broker_positions(
        farm, {}, session="RTH", now_utc=_NOW, attach_stops=attach_stops
    )
    assert guard.side == side
    if funded:
        assert guard.lane.environment == "LIVE" and guard.lane.live_execution_enabled is False
        assert guard.entry_authority == "OWNER_LINEAGE"
    return farm, sim, guard


def _trim(farm: pf.PaperFarmCoordinator, guard: execution.Guard) -> None:
    assert execution.reconcile_eod_regt_trims(farm, {_SYM: guard}, session="RTH", now_utc=_NOW) == [
        f"{guard.lane.account}:{_SYM}:REGT_TRIM_FULL_FLATTEN"
    ]
    assert guard.reverse_flatten and guard.triggered and guard.regt_trim_target_qty == 0
    assert guard.reverse_candidate is None


def _restart(farm: pf.PaperFarmCoordinator, guard: execution.Guard) -> execution.Guard:
    positions = runner.refresh_accounts(farm, _NOW, "RTH", publish=False)
    restored = execution.restore_guards(farm, positions, now_utc=_NOW)[_SYM]
    assert restored is not guard and restored.client_id == guard.client_id
    return restored


def _fill_and_close(
    farm: pf.PaperFarmCoordinator, sim: FaultInjectingAlpacaSim, guard: execution.Guard
) -> dict[str, execution.PendingReverseCandidate]:
    (order,) = sim.inspect_orders("open", _SYM)
    sim.fill(order.id)
    assert sim.inspect_position(_SYM) is None
    return _close(farm, guard)


def _close(
    farm: pf.PaperFarmCoordinator, guard: execution.Guard
) -> dict[str, execution.PendingReverseCandidate]:
    positions = runner.refresh_accounts(farm, _NOW, "RTH", publish=False)
    prev = {_SYM: guard}
    active = execution.restore_guards(farm, positions, existing_guards=prev, now_utc=_NOW)
    pending: dict[str, execution.PendingReverseCandidate] = {}
    result = execution.reconcile_closed_guards_for_reverse_and_reentry(
        farm,
        prev_guards=prev,
        active_guards=active,
        positions=positions,
        pending_reverses=pending,
        reentry_cooldowns={},
        session="RTH",
        now_utc=_NOW,
    )
    assert result["closed_symbols"] == result["recorded_cooldowns"] == [_SYM]
    assert result["enqueued_reverses"] == list(pending)
    return pending


@pytest.mark.parametrize("side", ["LONG", "SHORT"])
@pytest.mark.parametrize("restart", [False, True], ids=["warm", "restart"])
def test_full_trim_queues_no_reverse(tmp_path: Path, side: str, restart: bool) -> None:
    farm, sim, guard = _position(tmp_path, side)
    _trim(farm, guard)
    (order,) = sim.inspect_orders("open", _SYM)
    assert order.client_order_id.startswith("exit-regt-trim-")
    assert order.type and order.type.value == "market" and order.time_in_force.value == "day"
    if restart:
        guard = _restart(farm, guard)
    assert _fill_and_close(farm, sim, guard) == {}


@pytest.mark.parametrize("funded", [False, True], ids=["paper", "funded"])
@pytest.mark.parametrize("restart", [False, True], ids=["warm", "restart"])
def test_real_reverse_still_queues(tmp_path: Path, funded: bool, restart: bool) -> None:
    farm, sim, guard = _position(tmp_path, "LONG", funded=funded)
    guard.flatten_first_climax_reverse(_PRICE, "RTH", now_utc=_NOW)
    if restart:
        guard = _restart(farm, guard)
    pending = _fill_and_close(farm, sim, guard)
    if funded and restart:
        assert pending == {}
        return
    assert pending[_SYM].reverse_origin == "DIRECT_SHORT_ETB"
    if funded:
        assert pending[_SYM].entry_authority == "OWNER_LINEAGE"


def test_funded_trim_live_execution_off(tmp_path: Path) -> None:
    farm, sim, guard = _position(tmp_path, "LONG", funded=True)
    _trim(farm, guard)
    assert _fill_and_close(farm, sim, _restart(farm, guard)) == {}


@pytest.mark.parametrize("funded", [False, True], ids=["paper", "funded"])
def test_stop_fills_during_trim_cancel(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, funded: bool
) -> None:
    farm, sim, guard = _position(tmp_path, "LONG", funded=funded, attach_stops=True)
    (stop,) = sim.inspect_orders("open", _SYM)
    assert guard.child is not None and str(guard.child.id) == str(stop.id)
    assert Decimal(str(sim.get_open_position(_SYM).qty_available)) == 0
    cancel = sim.cancel_order_by_id

    def fill_before_cancel(order_id: UUID | str) -> None:
        assert str(order_id) == str(stop.id)
        sim.fill(stop.id)
        cancel(order_id)

    monkeypatch.setattr(sim, "cancel_order_by_id", fill_before_cancel)
    sim.reset_call_log()
    assert execution.reconcile_eod_regt_trims(farm, {_SYM: guard}, session="RTH", now_utc=_NOW) == [
        f"{guard.lane.account}:{_SYM}:REGT_TRIM_FULL_FLATTEN"
    ]
    assert [(c.name, c.outcome) for c in sim.calls()[-2:]] == [
        ("cancel_order_by_id", "error:422"),
        ("get_open_position", "error:404"),
    ]
    assert not sim.calls("submit_order")
    # The close step requires the terminal child as well as the flat position.
    guard.child = sim.get_order_by_id(stop.id)
    assert _close(farm, guard) == {}
    with pf.open_bounded_duckdb(guard.lane.duckdb_path, read_only=True) as db:
        assert db.execute(
            "SELECT json_extract_string(reconcile_reverse_state, '$.regt_trim_flatten') "
            "FROM paper_entry_decisions WHERE client_order_id=?",
            [guard.client_id],
        ).fetchone() == ("true",)
    assert guard.is_regt_trim_flatten and guard.triggered and guard.reverse_flatten


@pytest.mark.parametrize("restart", [False, True], ids=["warm", "restart"])
def test_short_real_reverse_queues_long(tmp_path: Path, restart: bool) -> None:
    farm, sim, guard = _position(tmp_path, "SHORT")
    guard.flatten_first_climax_reverse(_PRICE, "RTH", now_utc=_NOW)
    if restart:
        guard = _restart(farm, guard)
    reverse = _fill_and_close(farm, sim, guard)[_SYM]
    assert reverse.reverse_side == "LONG"
    assert reverse.reverse_origin == "DIRECT_LONG_REVERSAL"


def test_restart_preserves_trim_exclusion_for_candidate_recorders(tmp_path: Path) -> None:
    farm, _, guard = _position(tmp_path, "LONG")
    _trim(farm, guard)
    restored = _restart(farm, guard)
    # Both on_price checks, the generation flip and the trade handler read this target.
    assert restored.regt_trim_target_qty == guard.regt_trim_target_qty == 0
    assert restored.is_regt_trim_flatten and guard.is_regt_trim_flatten
    assert restored.trigger_cause == guard.trigger_cause == "REVERSE_FLATTEN"
    assert restored.triggered and restored.reverse_flatten
    restored.on_price(_PRICE, "RTH")
    assert restored.reverse_candidate is None


def test_paper_trim_records_cause_at_handoff(tmp_path: Path) -> None:
    farm, _, guard = _position(tmp_path, "SHORT")
    _trim(farm, guard)
    with pf.open_bounded_duckdb(guard.lane.duckdb_path, read_only=True) as db:
        assert db.execute(
            "SELECT json_extract_string(reconcile_reverse_state, '$.paper_close_cause') "
            "FROM paper_entry_decisions WHERE client_order_id=?",
            [guard.client_id],
        ).fetchone() == ("REGT_EOD_TRIM",)
