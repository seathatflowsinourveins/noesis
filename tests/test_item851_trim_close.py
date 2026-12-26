"""Item 851. Follow an owner-opened position from the trim to the flat rebuild."""

import json
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Literal, cast
from uuid import UUID

import pytest
from tests import test_item736_early_below_entry_autosell as early
from tests import test_item835_exit_ladder_reads as ladder
from tests import test_live_tiers as tiers
from tests.alpaca_sim import FaultInjectingAlpacaSim

from tier0_sota.live import execution, runner
from tier0_sota.live import paper_farm as pf

pytestmark = pytest.mark.usefixtures("no_live_broker_access")
_SYM = "ZTRMX"
_PRICE = Decimal("173.29")
_NOW = datetime(2026, 9, 21, 19, 50, tzinfo=UTC)


def _position(
    root: Path,
    side: str,
    *,
    funded: bool = False,
    attach_stops: bool = False,
    symbol: str = _SYM,
) -> tuple[pf.PaperFarmCoordinator, FaultInjectingAlpacaSim, execution.Guard]:
    sim = FaultInjectingAlpacaSim(start=_NOW, session="RTH", auto_fill=False, paper=not funded)
    sim.set_account(equity="71", last_equity="71", multiplier="1")
    sim.set_asset(symbol, marginable=False)
    sim.open_position(symbol, 3 if side == "LONG" else -3, _PRICE)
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
def test_real_reverse_still_queues(
    tmp_path: Path, funded: bool, restart: bool, caplog: pytest.LogCaptureFixture
) -> None:
    farm, sim, guard = _position(tmp_path, "LONG", funded=funded)
    guard.flatten_first_climax_reverse(_PRICE, "RTH", now_utc=_NOW)
    if restart:
        guard = _restart(farm, guard)
    pending = _fill_and_close(farm, sim, guard)
    if funded and restart:
        assert pending == {}
        assert guard.lane.counters["reverse_restart_dropped"] == 1
        assert sum(_SYM in line and "candidate" in line for line in caplog.messages) == 1
        assert guard.reverse_candidate is None and not guard.peak_reverse_armed
        return
    assert pending[_SYM].reverse_origin == "DIRECT_SHORT_ETB"
    if funded:
        assert pending[_SYM].entry_authority == "OWNER_LINEAGE"


@pytest.mark.parametrize(
    "switch, explicit, history",
    [
        ("off", False, None),
        ("micro", False, None),
        ("scaled", False, None),
        ("micro", True, None),
        ("scaled", True, None),
        ("micro", False, False),
        ("scaled", False, False),
    ],
)
def test_funded_reverse_origin_on_handoff(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    switch: str,
    explicit: bool,
    history: bool | None,
) -> None:
    farm, sim, guard = _position(tmp_path, "LONG", funded=True)
    guard.flatten_first_climax_reverse(_PRICE, "RTH", now_utc=_NOW)
    assert guard.reconcile_reverse_decision is None
    tag = (
        execution._format_micro_live_origin
        if switch == "micro"
        else execution._format_confidence_scaled_live_origin
    )
    if explicit:
        guard.entry_origin = tag("TREND_ALIGNED_LONG")
        guard.entry_authority = "OPERATOR_CONFIRMED"
    monkeypatch.setattr(execution, "is_live_micro_1share_enabled", lambda: switch == "micro")
    monkeypatch.setattr(
        execution, "is_live_dynamic_confidence_sizing_enabled", lambda: switch == "scaled"
    )
    monkeypatch.setattr(execution, "_symbol_has_owner_lineage", lambda lane, symbol: history)
    pending = _fill_and_close(farm, sim, guard)
    lost = history is None and not explicit
    assert bool(pending) is not lost
    assert guard.lane.counters.get("reverse_lineage_unread", 0) == int(lost)
    assert sum("reverse_lineage_unread" in line for line in caplog.messages) == int(lost)
    if pending:
        assert pending[_SYM].entry_authority == "OPERATOR_CONFIRMED"
        assert pending[_SYM].reverse_origin == tag("DIRECT_SHORT_ETB")


def test_funded_trim_live_execution_off(tmp_path: Path) -> None:
    farm, sim, guard = _position(tmp_path, "LONG", funded=True)
    _trim(farm, guard)
    assert _fill_and_close(farm, sim, _restart(farm, guard)) == {}
    assert not guard.lane.counters.get("reverse_restart_dropped")


@pytest.mark.parametrize("event", ["flip", "peak", "climax"])
def test_funded_reverse_rebuild(tmp_path: Path, event: str) -> None:
    farm, sim, guard = _position(tmp_path, "LONG", funded=True)
    if event == "flip":
        for seconds in (0, 90, 180):
            execution.apply_regime_flip_policy(
                {_SYM: guard},
                market_regime=-1,
                rows={},
                session="RTH",
                generation_utc=_NOW + timedelta(seconds=seconds),
            )
        assert guard.regime_flip_flatten
        guard.on_price(_PRICE, "RTH")
    elif event == "peak":
        guard.on_price(Decimal("185"), "AFTER_HOURS")
        assert guard.peak_reverse_armed
        positions = runner.refresh_accounts(farm, _NOW, "RTH", publish=False)
        guard = execution.restore_guards(
            farm, positions, existing_guards={_SYM: guard}, now_utc=_NOW
        )[_SYM]
        assert guard.peak_reverse_armed and guard.peak_favorable_px == Decimal("185")
        guard.on_price(_PRICE, "AFTER_HOURS")
    else:
        guard.flatten_first_climax_reverse(_PRICE, "RTH", now_utc=_NOW)
    assert guard.reverse_candidate and guard.reverse_armed_here
    positions = runner.refresh_accounts(farm, _NOW, "RTH", publish=False)
    rebuilt = execution.restore_guards(
        farm, positions, existing_guards={_SYM: guard}, now_utc=_NOW
    )[_SYM]
    assert rebuilt is not guard and rebuilt.reverse_candidate == guard.reverse_candidate
    assert rebuilt._reconcile_state_payload() == guard._reconcile_state_payload()
    assert rebuilt.reverse_armed_here and not guard.lane.counters.get("reverse_restart_dropped")
    assert _fill_and_close(farm, sim, rebuilt)[_SYM].reverse_side == "SHORT"


@pytest.mark.parametrize("form", ["decision", "flatten", "candidate"])
def test_funded_restart_rebuild(
    tmp_path: Path, form: str, caplog: pytest.LogCaptureFixture
) -> None:
    farm, _, guard = _position(tmp_path, "LONG", funded=True)
    if form == "decision":
        guard.reconcile_reverse_decision = {"flatten_first": True}
    elif form == "candidate":
        guard.reverse_candidate = {"reverse_symbol": _SYM}
    else:
        guard._set_reverse_flatten()
    guard.save()
    restored = _restart(farm, guard)
    assert restored.lane.counters["reverse_restart_dropped"] == 1
    assert restored.reconcile_reverse_decision is None
    # Even a stale copy on a rebuild is not an authority. Only the running guard is.
    guard.save()
    positions = runner.refresh_accounts(farm, _NOW, "RTH", publish=False)
    for _ in range(2):
        restored = execution.restore_guards(
            farm, positions, existing_guards={_SYM: restored}, now_utc=_NOW
        )[_SYM]
        assert restored.reconcile_reverse_decision is None
        assert restored.reverse_candidate is None
        assert restored.reverse_flatten is (form == "flatten")
        restored.save()
    restored = _restart(farm, restored)
    restored.on_price(Decimal("185") if form == "flatten" else _PRICE, "RTH")
    assert not restored.peak_reverse_armed
    assert not restored.reverse_candidate and not restored.reverse_armed_here
    assert restored.lane.counters["reverse_restart_dropped"] == 1
    assert sum(_SYM in line and form in line for line in caplog.messages) == 1


@pytest.mark.parametrize("journalled", [False, True])
@pytest.mark.parametrize(
    "raw",
    ['{"reverse_flatten":true,}', '{"peak_reverse_armed":true,"x":nan}'],
    ids=["trailing-comma", "lowercase-nan"],
)
def test_funded_unreadable_reverse_state(
    tmp_path: Path, raw: str, journalled: bool, caplog: pytest.LogCaptureFixture
) -> None:
    farm, sim, guard = _position(tmp_path, "LONG", funded=True, attach_stops=True)
    (stop,) = sim.inspect_orders("open", _SYM)
    with pf.open_bounded_duckdb(guard.lane.duckdb_path) as db:
        db.execute(
            "UPDATE paper_entry_decisions SET reconcile_reverse_state=?,reverse_queue_state=?",
            [raw, "{}" if journalled else None],
        )
    sim.reset_call_log()
    restored = _restart(farm, guard)
    assert restored.child is not None and str(restored.child.id) == str(stop.id)
    assert restored.stop == guard.stop and not restored.reverse_flatten
    assert not restored.peak_reverse_armed and restored.reverse_candidate is None
    assert all(call.kind == "read" for call in sim.calls())
    assert restored.lane.counters.get("reverse_restart_dropped", 0) == int(journalled)
    assert sum(_SYM in line and "journalled" in line for line in caplog.messages) == int(journalled)
    with pf.open_bounded_duckdb(guard.lane.duckdb_path, read_only=True) as db:
        assert db.execute(
            "SELECT reconcile_reverse_state,reverse_queue_state FROM paper_entry_decisions"
        ).fetchall() == [(raw, None)]


@pytest.mark.parametrize("with_payload", [True, False])
def test_funded_restart_above_peak_trigger(tmp_path: Path, with_payload: bool) -> None:
    farm, _, guard = _position(tmp_path, "LONG", funded=True)
    guard.on_price(Decimal("190"), "AFTER_HOURS")
    guard.on_price(Decimal("187"), "AFTER_HOURS")
    assert guard.triggered and guard.reverse_candidate and not guard.reverse_flatten
    if not with_payload:
        with pf.open_bounded_duckdb(guard.lane.duckdb_path) as db:
            db.execute("UPDATE paper_entry_decisions SET reconcile_reverse_state=NULL")
    restored = _restart(farm, guard)
    assert restored.triggered
    restored.on_price(Decimal("187"), "AFTER_HOURS")
    assert not restored.peak_reverse_armed and restored.reverse_candidate is None
    assert not restored.reverse_armed_here


@pytest.mark.parametrize("journalled", [False, True])
def test_funded_restart_closed_reverse(
    tmp_path: Path, journalled: bool, caplog: pytest.LogCaptureFixture
) -> None:
    farm, sim, guard = _position(tmp_path, "LONG", funded=True)
    if journalled:
        guard.reconcile_reverse_decision = {"flatten_first": True}
    guard.flatten_first_climax_reverse(_PRICE, "RTH", now_utc=_NOW)
    assert _SYM in _fill_and_close(farm, sim, guard)
    with pf.open_bounded_duckdb(guard.lane.duckdb_path, read_only=True) as db:
        assert db.execute(
            "SELECT closed_at IS NOT NULL,reverse_queue_state IS NOT NULL,"
            "json_extract_string(reconcile_reverse_state,'$.reverse_candidate.reverse_symbol') "
            "FROM paper_entry_decisions"
        ).fetchall() == [(True, journalled, _SYM)]
    caplog.clear()
    for _ in range(2):
        positions = runner.refresh_accounts(farm, _NOW, "RTH", publish=False)
        assert not execution.restore_guards(farm, positions, now_utc=_NOW)
        assert guard.lane.counters.get("reverse_restart_dropped", 0) == int(journalled)
    lines = [line for line in caplog.messages if "restart" in line and "reverse" in line]
    assert len(lines) == int(journalled)
    if journalled:
        assert _SYM in lines[0] and "journalled" in lines[0]
    with pf.open_bounded_duckdb(guard.lane.duckdb_path, read_only=True) as db:
        assert db.execute("SELECT reverse_queue_state FROM paper_entry_decisions").fetchall() == [
            (None,)
        ]


@pytest.mark.parametrize("form", ["peak", "flip"])
@pytest.mark.parametrize("fault", ["none", "parent", "close", "side", "save", "before"])
def test_live_restart_after_read_fault(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    form: str,
    fault: str,
) -> None:
    _, sim, guard = _position(tmp_path, "LONG", funded=True, attach_stops=True)
    guard.peak_reverse_armed = form == "peak"
    if form == "flip":
        guard._set_reverse_flatten()
        guard.regime_flip_flatten = True
    if fault == "save":
        guard.triggered = guard.deferred_residual_exit = True
    guard.save()
    if fault in {"parent", "none"}:
        sim.set_time(_NOW + timedelta(seconds=1))
        sim.open_position("SECOND", 1, "100")
        with pf.open_bounded_duckdb(guard.lane.duckdb_path) as db:
            db.execute(
                "INSERT INTO paper_entry_decisions SELECT * REPLACE "
                "('noesis-entry-2' AS client_order_id, 'SECOND' AS symbol,"
                "'TREND_ALIGNED_LONG' AS origin, decided_at+INTERVAL 1 SECOND AS decided_at,"
                "NULL AS reconcile_reverse_state) FROM paper_entry_decisions"
            )
    if fault != "save":
        (stop,) = sim.inspect_orders("open", _SYM)
        sim.fill(stop.id)
        assert sim.inspect_position(_SYM) is None
        if fault == "side":
            sim.open_position(_SYM, -1, "100")

    class Killed(BaseException):
        pass

    def interrupt(*args: object, **kwargs: object) -> None:
        if fault == "parent":
            with pf.open_bounded_duckdb(guard.lane.duckdb_path, read_only=True) as db:
                assert db.execute(
                    "SELECT closed_at IS NOT NULL FROM paper_entry_decisions WHERE symbol=?", [_SYM]
                ).fetchone() == (True,)
            raise TimeoutError("second parent")
        raise Killed

    def interrupt_after_write(faults: pytest.MonkeyPatch) -> None:
        owner, method = {
            "close": (execution, "_close_flat_entry_decision"),
            "side": (execution, "_close_flipped_lifecycle"),
            "save": (execution.Guard, "save"),
        }[fault]
        original = getattr(owner, method)

        def after_write(*args: object, **kwargs: object) -> None:
            original(*args, **kwargs)
            interrupt()

        faults.setattr(owner, method, after_write)

    sim.reset_call_log()
    caplog.clear()
    counts = []
    for start in range(3):
        fresh = pf.AlpacaLiveVenueCoordinator(tmp_path, trading_client=sim)
        (lane,) = fresh.lanes.values()
        positions = runner.refresh_accounts(fresh, sim.now, "RTH", publish=False)
        if start == 0 and fault != "none":
            with monkeypatch.context() as faults:
                if fault == "parent":
                    faults.setattr(sim, "get_order_by_client_id", interrupt)
                elif fault == "before":
                    faults.setattr(execution, "_retire_live_reverses", interrupt)
                else:
                    interrupt_after_write(faults)
                with pytest.raises(TimeoutError if fault == "parent" else Killed):
                    execution.restore_guards(fresh, positions, now_utc=sim.now)
        else:
            guards = execution.restore_guards(fresh, positions, now_utc=sim.now)
            if _SYM in guards:
                assert (
                    guards[_SYM].reverse_candidate is None and not guards[_SYM].peak_reverse_armed
                )
        counts.append(lane.counters.get("reverse_restart_dropped", 0))
    assert counts == ([0, 1, 0] if fault == "before" else [1, 0, 0])
    cause = "peak arm" if form == "peak" else "flatten"
    assert [m for m in caplog.messages if "restart dropped" in m] == [
        f"LIVE restart dropped reverse for {_SYM} ({cause})"
    ]
    with pf.open_bounded_duckdb(guard.lane.duckdb_path, read_only=True) as db:
        ((raw,),) = db.execute(
            "SELECT reconcile_reverse_state FROM paper_entry_decisions WHERE symbol=?", [_SYM]
        ).fetchall()
        assert not json.loads(raw or "{}").get("peak_reverse_armed")
        if form == "flip":
            assert json.loads(raw)["restart_exit_only"]
    assert all(call.kind == "read" for call in sim.calls())


def test_live_restart_print_after_recovery(tmp_path: Path) -> None:
    farm, _, guard = _position(tmp_path, "LONG", funded=True, attach_stops=True)
    guard.triggered = guard.deferred_residual_exit = True
    guard.peak_reverse_armed = True
    guard.save()
    restored = _restart(farm, guard)
    assert not restored.triggered and not restored.reverse_flatten
    assert restored.restart_exit_only and not restored.peak_reverse_armed
    assert restored.lane.counters["reverse_restart_dropped"] == 1
    with pf.open_bounded_duckdb(guard.lane.duckdb_path, read_only=True) as db:
        ((raw,),) = db.execute(
            "SELECT reconcile_reverse_state FROM paper_entry_decisions"
        ).fetchall()
    assert not json.loads(raw or "{}").get("deferred_residual_exit")
    restored.on_price(Decimal("190"), "RTH")
    assert not restored.restart_exit_only and restored.peak_reverse_armed


@pytest.mark.parametrize(
    ("form", "journal", "expected"),
    [
        ("memory", False, ""),
        ("withdrawn", False, ""),
        ("arm", False, "peak arm"),
        ("flip", False, "flatten"),
        ("candidate", False, "candidate"),
        ("decision", False, "decision"),
        ("climax", False, "candidate, peak arm, flatten, decision"),
        ("climax", True, "journalled, candidate, peak arm, flatten, decision"),
        ("rerouted", True, "journalled"),
        ("cleared", False, ""),
    ],
)
def test_live_restart_boundaries(
    tmp_path: Path, form: str, journal: bool, expected: str, caplog: pytest.LogCaptureFixture
) -> None:
    farm, sim, guard = _position(tmp_path, "LONG", funded=True, attach_stops=True)
    (stop,) = sim.inspect_orders("open", _SYM)
    guard.peak_reverse_armed = form in {"arm", "climax", "memory"}
    if form in {"flip", "climax", "withdrawn"}:
        guard._set_reverse_flatten()
        guard.regime_flip_flatten = form != "climax"
    if form in {"candidate", "climax"}:
        guard.reverse_candidate = {"reverse_symbol": _SYM, "reverse_side": "SHORT"}
    if form in {"decision", "climax"}:
        guard.reconcile_reverse_decision = {"flatten_first": True}
    if form != "memory":
        guard.save()
    if form == "withdrawn":
        execution._withdraw_regime_flip_flatten(guard)
    if journal or form == "cleared":
        with pf.open_bounded_duckdb(guard.lane.duckdb_path) as db:
            db.execute(
                "UPDATE paper_entry_decisions SET reverse_queue_state=?",
                [
                    json.dumps(
                        {
                            "reverse_symbol": "OTHER",
                            "enqueued_at_utc": (_NOW - timedelta(seconds=400)).isoformat(),
                        }
                    )
                ],
            )
            if form == "cleared":
                db.execute("UPDATE paper_entry_decisions SET reverse_queue_state=NULL")
    caplog.clear()
    sim.reset_call_log()
    for _ in range(2):
        guard = _restart(farm, guard)
        assert guard.child is not None and str(guard.child.id) == str(stop.id)
        assert not guard.peak_reverse_armed and guard.reverse_candidate is None
        assert guard.reconcile_reverse_decision is None
        assert guard.reverse_flatten is (form in {"flip", "climax"})
        assert guard.lane.counters.get("reverse_restart_dropped", 0) == int(bool(expected))
    assert all(call.kind == "read" for call in sim.calls())
    lines = [line for line in caplog.messages if "restart dropped" in line]
    assert lines == ([f"LIVE restart dropped reverse for {_SYM} ({expected})"] if expected else [])
    with pf.open_bounded_duckdb(guard.lane.duckdb_path, read_only=True) as db:
        ((raw, queued),) = db.execute(
            "SELECT reconcile_reverse_state,reverse_queue_state FROM paper_entry_decisions"
        ).fetchall()
    state = json.loads(raw or "{}")
    assert queued is None and not state.get("peak_reverse_armed")
    assert not state.get("reverse_candidate") and not state.get("reconcile_reverse_decision")
    assert bool(state.get("restart_exit_only")) is guard.reverse_flatten


def test_funded_restart_new_flip(tmp_path: Path) -> None:
    farm, sim, guard = _position(tmp_path, "LONG", funded=True)

    def generation(regime: int, seconds: int) -> None:
        execution.apply_regime_flip_policy(
            {_SYM: guard},
            market_regime=regime,
            rows={},
            session="RTH",
            generation_utc=_NOW + timedelta(seconds=seconds),
        )

    for seconds in (-270, -180, -90):
        generation(-1, seconds)
    assert guard.regime_flip_flatten
    guard.save()
    guard = _restart(farm, guard)
    assert guard.restart_exit_only and guard.reverse_flatten
    generation(0, 0)
    assert not guard.reverse_flatten and not guard.regime_flip_flatten
    for seconds in (90, 180, 270):
        generation(-1, seconds)
        assert guard.reverse_flatten is (seconds == 270)
    guard.on_price(_PRICE, "RTH")
    assert guard.reverse_armed_here and guard.reverse_candidate
    assert _fill_and_close(farm, sim, guard)[_SYM].reverse_side == "SHORT"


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


# Item 1645: scans whose market regime the scanner could not confirm. Only paper asks for it.

_BOOKS = pytest.mark.parametrize(
    ("side", "symbol", "against"),
    [("LONG", _SYM, -1), ("SHORT", _SYM, 1), ("LONG", "SQQQ", 1)],
    ids=["long", "short", "inverse"],
)
_LANES = pytest.mark.parametrize("funded", [False, True], ids=["paper", "funded"])


def _row(side: str, /, **fields: object) -> dict[str, object]:
    """A row that flips a guard of ``side`` in a neutral market; ``fields`` replace the cause."""
    cause = fields or {"peak_confirmed" if side == "LONG" else "reversal_confirmed": True}
    return {"side": "BUY", "extreme_mover_eligible": True, "session": "RTH", **cause}


def _scan(
    guard: execution.Guard,
    second: int,
    regime: int | None,
    row: dict[str, object] | None = None,
    *,
    session: str = "RTH",
    **options: Any,
) -> str:
    """One scan generation (``regime`` None: unknown), and what it did to the guard."""
    options.setdefault("regime_known", regime is not None)
    tags = execution.apply_regime_flip_policy(
        {guard.symbol: guard},
        market_regime=regime or 0,
        rows={guard.symbol: row} if row else {},
        session=session,
        generation_utc=_NOW + timedelta(seconds=second),
        **options,
    )
    return ",".join(tag.rpartition(":")[2].removeprefix("REGIME_") for tag in tags)


def _flip(guard: execution.Guard) -> tuple[int, int | None, bool]:
    """The count, the second it began at and whether the exit is armed."""
    since = guard.regime_flip_since
    assert guard.reverse_flatten is guard.regime_flip_flatten
    return (
        guard.regime_flip_generations,
        None if since is None else int((since - _NOW).total_seconds()),
        guard.regime_flip_flatten,
    )


@_BOOKS
def test_unknown_regime_scan_is_left_out(
    tmp_path: Path, side: str, symbol: str, against: int
) -> None:
    _, _, guard = _position(tmp_path, side, symbol=symbol)
    ends = []
    for start, unknown in ((0, False), (1000, True)):
        for second in (0, 90):
            _scan(guard, start + second, against)
        before = _flip(guard)
        assert before == (2, start, True)
        if unknown:
            assert _scan(guard, start + 135, None) == "" and _flip(guard) == before
        ends.append((_scan(guard, start + 180, against), *_flip(guard)))
        _scan(guard, start + 270, 0)
    assert ends == [("", 3, 0, True), ("", 3, 1000, True)]


@_BOOKS
def test_unknown_regime_keeps_an_armed_exit(
    tmp_path: Path, side: str, symbol: str, against: int
) -> None:
    _, _, guard = _position(tmp_path, side, symbol=symbol)
    for second in (0, 90, 180):
        _scan(guard, second, against)
    for second in (270, 360, 900):  # far more than 180 s
        assert _scan(guard, second, None) == "" and guard.regime_flip_flatten
    # The row flips and flips back meanwhile: the exit was not the row's.
    _scan(guard, 950, None, _row(side))
    assert _scan(guard, 960, None) == "" and guard.regime_flip_flatten
    assert _scan(guard, 990, 0) == "FLIP_CLEARED" and _flip(guard) == (0, None, False)


def test_unknown_regime_keeps_a_sent_exit(tmp_path: Path) -> None:
    _, _, guard = _position(tmp_path, "LONG")
    _scan(guard, 0, -1)
    guard.last_exit_submit_mono = 1.0
    assert _scan(guard, 60, None) == "" and guard.regime_flip_flatten
    assert _scan(guard, 120, 0) == "REVERTED_EXIT_ALREADY_SENT"
    assert guard.reverse_flatten and not guard.regime_flip_flatten


@pytest.mark.parametrize(
    ("length", "end"), [(179, (3, 0, True)), (180, (3, 0, True)), (181, (1, 281, True))]
)
def test_unknown_regime_stretch_length(
    tmp_path: Path, length: int, end: tuple[int, int, bool]
) -> None:
    _, _, guard = _position(tmp_path, "LONG")
    for second, regime in ((0, -1), (90, -1), (100, None), (170, None)):
        _scan(guard, second, regime)
    assert _flip(guard) == (2, 0, True)
    _scan(guard, 100 + length, -1)
    assert _flip(guard) == end


def test_row_does_not_build_on_an_old_market_count(tmp_path: Path) -> None:
    _, _, guard = _position(tmp_path, "LONG")
    for second, regime in ((0, -1), (60, -1), (90, None)):
        _scan(guard, second, regime)
    assert _scan(guard, 300, None, _row("LONG")) == ""
    assert _flip(guard) == (1, 300, True)


@_BOOKS
def test_row_flips_while_the_regime_is_unknown(
    tmp_path: Path, side: str, symbol: str, against: int
) -> None:
    _, _, guard = _position(tmp_path, side, symbol=symbol)
    _scan(guard, 0, 0)
    assert _scan(guard, 60, None, _row(side)) == "FLIP_FLATTEN"
    assert _scan(guard, 120, None) == "FLIP_CLEARED" and _flip(guard) == (0, None, False)
    _scan(guard, 180, against)
    _scan(guard, 240, None, _row(side))
    assert _scan(guard, 300, None) == "" and _flip(guard) == (1, 180, True)


def test_restart_holds_an_exit_whose_cause_is_lost(tmp_path: Path) -> None:
    farm, _, guard = _position(tmp_path, "LONG")
    for second in (0, 90, 180):
        _scan(guard, second, 0, _row("LONG"))
    guard = _renew(farm, guard, restart=True)
    assert _scan(guard, 270, None) == "" and guard.regime_flip_flatten
    assert _scan(guard, 360, 0) == "FLIP_CLEARED" and not guard.reverse_flatten


# A row that flips in a neutral market, but not in the regime that suits the position.
_LEANS: dict[str, dict[str, object]] = {
    "SHORT": {"mtf_sync_state": "STRONG_LONG"},
    "LONG": {"side": "SELL", "mtf_sync_state": "STRONG_SHORT"},
}
# A row that flips the position in either.
_BOTH: dict[str, dict[str, object]] = {
    "SHORT": {"mtf_sync_state": "PULLBACK_LONG_DIP", "index_daily_change_pct": 4},
    "LONG": {"peak_confirmed": True},
}
_SUITED = pytest.mark.parametrize(
    ("side", "suits"), [("SHORT", -1), ("LONG", 1)], ids=["short-crash", "long-rise"]
)


@_SUITED
def test_one_unknown_scan_starts_no_flip(tmp_path: Path, side: str, suits: int) -> None:
    _, _, guard = _position(tmp_path, side)
    row = _row(side, **_LEANS[side])
    for second, regime in ((0, suits), (60, None), (120, suits), (180, None), (240, suits)):
        assert _scan(guard, second, regime, row) == "" and _flip(guard) == (0, None, False)


@_SUITED
def test_row_starts_a_flip_after_180_unknown_seconds(tmp_path: Path, side: str, suits: int) -> None:
    _, _, guard = _position(tmp_path, side)
    row = _row(side, **_LEANS[side])
    _scan(guard, 0, suits, row)
    for second in (60, 120, 180, 240):  # 240 is 180 s after the first unknown scan
        assert _scan(guard, second, None, row) == "" and _flip(guard) == (0, None, False)
        assert guard.regime_flip_unknown is not None
        assert not guard.regime_flip_unknown.row_flips
    closed = [s for s in (241, 300, 360, 430) if _scan(guard, s, None, row) == "FLIP_FLATTEN"]
    assert closed == [241] and _flip(guard) == (4, 241, True)
    # The regime is known again before the exit was sent.
    assert _scan(guard, 490, suits, row) == "FLIP_CLEARED" and _flip(guard) == (0, None, False)


@_SUITED
def test_row_that_changes_meanwhile_starts_by_the_same_rule(
    tmp_path: Path, side: str, suits: int
) -> None:
    _, _, guard = _position(tmp_path, side)
    row = _row(side, **_LEANS[side])
    _scan(guard, 0, suits)
    _scan(guard, 60, None)
    _scan(guard, 120, None, row)
    assert _flip(guard) == (0, None, False)
    _scan(guard, 180, None, _row(side, **_BOTH[side]))
    assert _flip(guard) == (1, 180, True)
    # A running count and an armed exit are not held back when the row changes again.
    _scan(guard, 230, None, row)
    assert _flip(guard) == (2, 180, True)
    _scan(guard, 360, None, row)
    assert _flip(guard) == (3, 180, True)


@_LANES
@_SUITED
def test_running_flip_goes_on_when_the_row_changes(
    tmp_path: Path, funded: bool, side: str, suits: int
) -> None:
    _, _, guard = _position(tmp_path, side, funded=funded)
    row = _row(side, **_LEANS[side])
    for second in (0, 90):
        _scan(guard, second, suits, _row(side, **_BOTH[side]))
    _scan(guard, 120, None, row)
    assert _flip(guard) == (3, 0, not funded)
    _scan(guard, 180, None, row)
    assert _flip(guard) == (4, 0, True)
    # An exit stays also when its count began again: here none is running.
    guard.regime_flip_generations, guard.regime_flip_since = 0, None
    _scan(guard, 240, None, row)
    assert _flip(guard) == (1, 240, True)


@_LANES
@_SUITED
def test_row_starts_at_once_without_a_known_regime(
    tmp_path: Path, funded: bool, side: str, suits: int
) -> None:
    _, _, guard = _position(tmp_path, side, funded=funded)
    row = _row(side, **_LEANS[side])
    seen = [_scan(guard, second, None, row) for second in (60, 120, 180, 240)]
    assert seen.index("FLIP_FLATTEN") == (3 if funded else 0) and _flip(guard) == (4, 60, True)


def test_held_back_row_then_put_off_scans(tmp_path: Path) -> None:
    """The hold and the scans that are put off, together."""
    _, sim, guard = _position(tmp_path, "LONG", symbol="SOXL")
    row, account = _row("LONG", **_LEANS["LONG"]), guard.lane.account
    _scan(guard, 0, 1, row)
    for second in (60, 120, 240):  # held back: there is nothing to decide after the rebuild
        assert _scan(guard, second, None, row, lane_positions={account: None}) == ""
        assert guard.regime_flip_unknown is not None
        assert not guard.regime_flip_unknown.row_flips
    for second in (250, 310):
        tag = _scan(guard, second, None, row, lane_positions={account: None})
        assert tag == "FLIP_DEFERRED_TO_REBUILD" and _flip(guard) == (0, None, False)
    held = {account: sim.get_all_positions()}
    assert _scan(guard, 400, None, row, lane_positions=held) == "FLIP_FLATTEN"
    assert _flip(guard) == (1, 400, True)


def test_hold_leaves_a_count_under_a_held_pair_alone(tmp_path: Path) -> None:
    _, sim, guard = _position(tmp_path, "LONG", symbol="SOXL")
    sim.open_position("SOXS", 3, "30.00")
    held = {guard.lane.account: sim.get_all_positions()}
    _scan(guard, 0, 1)
    # The first row flips the position in either market, the second only in a neutral one.
    for second, cause in ((60, _BOTH["LONG"]), (120, _LEANS["LONG"])):
        tag = _scan(guard, second, None, _row("LONG", **cause), lane_positions=held)
        assert tag == "FLIP_HELD_OPPOSING_PAIR"
    assert _flip(guard) == (2, 60, False)


@pytest.mark.parametrize("last", [None, 0], ids=["unknown", "known"])
def test_unreadable_pair_list_does_not_end_the_row_count(tmp_path: Path, last: int | None) -> None:
    """The other leg is held at first, so the row counts and no exit is armed."""
    _, sim, guard = _position(tmp_path, "LONG", symbol="SOXL")
    row, account = _row("LONG"), guard.lane.account
    alone = {account: sim.get_all_positions()}
    sim.open_position("SOXS", 3, "30.00")
    held = {account: sim.get_all_positions()}
    for second in (0, 60):
        assert _scan(guard, second, 0, row, lane_positions=held) == "FLIP_HELD_OPPOSING_PAIR"
    for second in (120, 180, 240):
        tag = _scan(guard, second, None, row, lane_positions={account: None})
        assert tag == "FLIP_DEFERRED_TO_REBUILD"
    if last is None:  # the scan that is decided is first put off too
        _scan(guard, 310, None, row, lane_positions={account: None})
    assert _flip(guard) == (2, 0, False)
    assert _scan(guard, 310, last, row, lane_positions=alone) == "FLIP_FLATTEN"
    assert _flip(guard) == (3, 0, True)


@pytest.mark.parametrize("cause", ["no read room", "unreadable pair list"])
@pytest.mark.parametrize("last", [None, 0], ids=["unknown", "known"])
def test_put_off_scans_do_not_end_the_row_count(
    tmp_path: Path, cause: str, last: int | None
) -> None:
    symbol = "SOXL" if cause == "unreadable pair list" else _SYM
    _, sim, guard = _position(tmp_path, "LONG", funded=True, symbol=symbol)
    row, account = _row("LONG"), guard.lane.account
    late: dict[str, Any] = (
        {"lane_positions": {account: None}} if symbol == "SOXL" else {"defer_live_arming": True}
    )
    held = {account: sim.get_all_positions()}
    for second in (0, 60):
        _scan(guard, second, 0, row, lane_positions=held)
    for second in (120, 180, 240):
        assert _scan(guard, second, None, row, **late) == "FLIP_DEFERRED_TO_REBUILD"
    if last is None:  # the scan that is decided is first put off too
        _scan(guard, 310, None, row, **late)
    assert _flip(guard) == (2, 0, False)
    assert _scan(guard, 310, last, row, lane_positions=held) == "FLIP_FLATTEN"
    assert _flip(guard) == (3, 0, True)


def test_put_off_scans_under_the_supervisor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The row flips in five scans. The third and fourth find no read room for their rebuild."""
    sim = tiers._live_sim(session="RTH", auto_fill=False)
    sim.open_position("AMD", 10, "100.00")
    path = tmp_path / "manifests" / tiers._SCAN_MANIFEST
    start = datetime.now(UTC) - timedelta(seconds=12)
    monkeypatch.setattr(execution.engine, "REGIME_FLIP_MIN_SECONDS", 4)
    # Second of the scan, regime known, read room, and the count and exit it leaves.
    steps = [
        (1, True, True, (1, False)),
        (3, True, True, (2, False)),
        (5, False, False, (2, False)),
        (8, False, False, (2, False)),
        (11, False, True, (3, True)),
    ]
    seen = []

    def document(second: int, known: bool, *rows: dict[str, object]) -> str:
        return json.dumps(
            {
                "generated_at_utc": (start + timedelta(seconds=second)).isoformat(),
                "macro_regime": {"regime": 0, "regime_known": known},
                "entries": rows,
            }
        )

    def play(index: int) -> Callable[[SimpleNamespace], None]:
        def step(ctx: SimpleNamespace) -> None:
            if index:
                guard = ctx.guards["AMD"]
                seen.append((guard.regime_flip_generations, guard.regime_flip_flatten))
            if index < len(steps):
                second, known, room, _ = steps[index]
                (lane,) = ctx.farm.lanes.values()
                old = lane.rate_budget
                lane.rate_budget = type(old)(old.max_rpm, old.exit_reserve_fraction)
                if not room:
                    ladder._starve_to(lane, execution.REBUILD_READS_ACCOUNT_REFRESH - 1)
                path.write_text(document(second, known, {"symbol": "AMD", **_row("LONG")}))

        return step

    tiers._run_p3_supervisor(
        tmp_path,
        sim,
        session="RTH",
        ticks=4 * len(steps) + 6,
        script={4 + 4 * index: play(index) for index in range(len(steps) + 1)},
        cadence=3600.0,
        scan_doc=json.loads(document(0, True)),
        constants={
            "GUARD_REST_POLL_SECS": 0.0,
            "GUARD_PRICE_REST_FALLBACK_SECS": 3600.0,
            "_minute_of_day_et": lambda _now: 11 * 60,
        },
    )
    assert seen == [state for *_, state in steps]


@_LANES
def test_row_count_goes_on_through_a_long_unknown_stretch(tmp_path: Path, funded: bool) -> None:
    _, _, guard = _position(tmp_path, "LONG", funded=funded)
    row = _row("LONG")
    _scan(guard, 0, 0, row)
    _scan(guard, 10, None, row)
    # 185 s of unknown scans, but the row counted in each of them: nothing is out of date.
    assert _scan(guard, 195, 0, row) == ("FLIP_FLATTEN" if funded else "")
    assert _flip(guard) == (3, 0, True)


def test_market_and_row_both_flip_and_one_ends(tmp_path: Path) -> None:
    _, _, guard = _position(tmp_path, "LONG")
    row = _row("LONG")
    # The row ends while the market is unknown: what the last known scan left stays.
    for second in (0, 90):
        _scan(guard, second, -1, row)
    before = _flip(guard)
    assert _scan(guard, 120, None) == "" and _flip(guard) == before == (2, 0, True)
    # The market ends in a known scan and the row goes on. Then the row ends too.
    _scan(guard, 180, 0, row)
    assert _flip(guard) == (3, 0, True)
    assert _scan(guard, 200, None) == "FLIP_CLEARED" and _flip(guard) == (0, None, False)


def test_unchanged_row_does_not_end_with_the_regime(tmp_path: Path) -> None:
    """On a green tape this row flips the short in a falling market, but not in a neutral one."""
    _, _, guard = _position(tmp_path, "SHORT")
    row = _row("SHORT", mtf_sync_state="INTRADAY_GAP_FADE_IN_GREEN_TAPE", index_daily_change_pct=4)
    _scan(guard, 0, -1, row)
    assert _flip(guard) == (1, 0, True)
    assert _scan(guard, 60, None, row) == "" and _flip(guard) == (1, 0, True)
    # Without the row there is nothing left that asked for it.
    _scan(guard, 90, None)
    assert _flip(guard) == (0, None, False)
    _scan(guard, 100, None, row)
    assert _flip(guard) == (0, None, False)


def test_unknown_regime_holds_an_opposing_pair(tmp_path: Path) -> None:
    _, sim, guard = _position(tmp_path, "LONG", symbol="SOXL")
    sim.open_position("SOXS", 3, "30.00")
    held = {guard.lane.account: sim.get_all_positions()}
    sim.reset_call_log()
    seen = [
        _scan(guard, second, regime, lane_positions=held)
        for second, regime in ((0, -1), (60, -1), (90, None), (180, -1))
    ]
    pair = "FLIP_HELD_OPPOSING_PAIR"
    assert seen == [pair, pair, "", pair] and _flip(guard) == (3, 0, False)
    assert _scan(guard, 200, None) == "" and sim.calls() == []  # no read for an unknown scan
    # The owner sells the other leg: the count that stood is used, as without unknown scans.
    alone = {guard.lane.account: [p for p in sim.get_all_positions() if p.symbol == "SOXL"]}
    row = _row("LONG")
    assert _scan(guard, 210, None, row, lane_positions=alone) == "FLIP_FLATTEN"
    # The market began the count and the row armed the exit. The row takes back its own part.
    assert _scan(guard, 220, None) == "FLIP_CLEARED" and _flip(guard) == (3, 0, False)
    assert _scan(guard, 240, -1, lane_positions=alone) == "FLIP_FLATTEN"


@pytest.mark.parametrize(("side", "against"), [("LONG", -1), ("SHORT", 1)])
def test_unknown_regime_ends_the_single_print_cut(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, side: Literal["LONG", "SHORT"], against: int
) -> None:
    monkeypatch.setenv(early._FLAG, "true")
    guard = early._guard(early._paper_lane(tmp_path), side=side)
    prints = []
    for second, regime in ((0, against), (60, None), (120, against)):
        _scan(guard, second, regime)
        guard.adverse_below_entry_ticks = 0
        prints.append(early._evaluate(guard, early._mirror("99.88", side)))
    assert prints == [True, False, True]
    _scan(guard, 180, None)
    assert guard.adverse_macro_regime == 0


_HOLDINGS = pytest.mark.parametrize(
    ("side", "symbol", "asked", "against"),
    [
        ("LONG", _SYM, None, -1),
        ("SHORT", _SYM, None, 1),
        ("LONG", "SQQQ", None, 1),
        ("SHORT", "SQQQ", None, -1),
        ("LONG", "TZA", None, 1),  # known only from the verified proxies
        ("LONG", _SYM, "SHORT", 1),  # the plan asked for a short and got a fund
        ("LONG", _SYM, "LONG", -1),
        ("SHORT", _SYM, "SHORT", 1),
    ],
    ids=[
        "long",
        "short",
        "inverse-long",
        "inverse-short",
        "proxy-long",
        "long-for-short",
        "plan-long",
        "plan-short",
    ],
)


def _ask(guard: execution.Guard, asked: str | None) -> None:
    """Give the guard a plan whose opportunity asked for ``asked``."""
    if asked is not None:
        plan = SimpleNamespace(auto_leverage=SimpleNamespace(requested_side=asked))
        guard.strategy_assignment = cast("pf.PaperLaneEntryPlan", plan)


@_LANES
@_HOLDINGS
def test_market_against_the_position_flips_it(
    tmp_path: Path, funded: bool, side: str, symbol: str, asked: str | None, against: int
) -> None:
    _, _, guard = _position(tmp_path, side, funded=funded, symbol=symbol)
    _ask(guard, asked)
    armed = {}
    for block, regime in enumerate((-1, 0, 1, None)):
        for second in (0, 90, 180):
            _scan(guard, 1000 * block + second, regime)
        armed[regime] = _flip(guard)[::2]
        _scan(guard, 1000 * block + 270, 0)
    assert armed == {r: (3, True) if r == against else (0, False) for r in (-1, 0, 1, None)}


@_LANES
@_HOLDINGS
def test_prints_until_the_early_cut(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    funded: bool,
    side: Literal["LONG", "SHORT"],
    symbol: str,
    asked: str | None,
    against: int,
) -> None:
    monkeypatch.setenv(early._FLAG, "true")
    lane = early._live_lane(tmp_path) if funded else early._paper_lane(tmp_path)
    guard = early._guard(lane, side=side, symbol=symbol, non_noise_min_trail_pct=Decimal("0.001"))
    _ask(guard, asked)
    price, enough = early._mirror("99.88", side), 3 if funded else 2
    prints = {}
    for second, regime in enumerate((-1, 0, 1, None)):
        _scan(guard, second, regime)
        guard.adverse_below_entry_ticks = 0
        prints[regime] = next(n for n in range(1, 9) if early._evaluate(guard, price))
    assert prints == {r: 1 if r == against else enough for r in (-1, 0, 1, None)}


def test_own_row_still_closes_an_inverse_short(tmp_path: Path) -> None:
    """The row's route, not the market, still closes the short in a rise."""
    _, _, guard = _position(tmp_path, "SHORT", symbol="SQQQ")
    row = _row("SHORT", mtf_sync_state="")
    assert _scan(guard, 0, 0, row) == "" and _scan(guard, 60, 1) == ""
    assert _scan(guard, 120, 1, row) == "FLIP_FLATTEN"


def _renew(
    farm: pf.PaperFarmCoordinator, guard: execution.Guard, *, restart: bool
) -> execution.Guard:
    """The guard after a restart, or after a rebuild that still has the old one."""
    guard.save()
    if restart:
        return _restart(farm, guard)
    positions = runner.refresh_accounts(farm, _NOW, "RTH", publish=False)
    new = execution.restore_guards(farm, positions, existing_guards={_SYM: guard}, now_utc=_NOW)
    assert new[_SYM] is not guard
    return new[_SYM]


@pytest.mark.parametrize("restart", [False, True], ids=["rebuild", "restart"])
def test_closed_session_ends_a_flip_with_the_regime_unknown(tmp_path: Path, restart: bool) -> None:
    farm, _, guard = _position(tmp_path, "LONG")
    _scan(guard, 0, -1)
    guard = _renew(farm, guard, restart=restart)
    assert _scan(guard, 30, None) == "" and guard.regime_flip_flatten
    assert _scan(guard, 60, None, session="CLOSED") == "FLIP_CLEARED"
    assert _flip(guard) == (0, None, False)
    execution.apply_regime_flip_policy(
        {_SYM: guard},
        market_regime=-1,
        rows={},
        session="CLOSED",
        generation_utc=_NOW + timedelta(seconds=120),
        regime_known=False,
    )
    assert guard.adverse_macro_regime == 0 and guard.regime_flip_known is None


@_LANES
@_SUITED
@pytest.mark.parametrize("closed", ["unknown", "confirmed", "no-scan"])
def test_regime_known_before_a_closed_session_holds_nothing_back(
    tmp_path: Path, funded: bool, side: str, suits: int, closed: str
) -> None:
    _, _, guard = _position(tmp_path, side, funded=funded)
    row = _row(side, **_LEANS[side], session="OVERNIGHT")
    if closed == "no-scan":  # nothing was read for two days
        _scan(guard, -172_800, suits, row)
    else:
        _scan(guard, -60, suits, row)
        regime = suits if closed == "confirmed" else None
        assert _scan(guard, 0, regime, row, session="CLOSED") == ""
    seen = [_scan(guard, s, None, row, session="OVERNIGHT") for s in (60, 160, 260)]
    assert seen.index("FLIP_FLATTEN") == (2 if funded else 0) and _flip(guard) == (3, 60, True)


@_SUITED
def test_open_session_confirms_the_regime_again(tmp_path: Path, side: str, suits: int) -> None:
    _, _, guard = _position(tmp_path, side)
    row = _row(side, **_LEANS[side], session="OVERNIGHT")
    _scan(guard, 0, None, row, session="CLOSED")
    _scan(guard, 60, None, row, session="OVERNIGHT")
    assert _flip(guard) == (1, 60, True)
    for second, regime in ((120, suits), (180, None)):  # it withdraws, then holds back again
        _scan(guard, second, regime, row, session="OVERNIGHT")
        assert _flip(guard) == (0, None, False)


@_SUITED
@pytest.mark.parametrize(("first", "start"), [(180, 361), (181, 181)])
def test_age_of_the_last_known_regime(
    tmp_path: Path, side: str, suits: int, first: int, start: int
) -> None:
    """The regime was known at 0 s, and ``first`` is the first scan that does not know it."""
    _, _, guard = _position(tmp_path, side)
    row = _row(side, **_LEANS[side])
    _scan(guard, 0, suits, row)
    for second in (first, 240, 360, 361):
        _scan(guard, second, None, row)
        assert (guard.regime_flip_generations > 0) is (second >= start)
    assert guard.regime_flip_since == _NOW + timedelta(seconds=start)


@_LANES
def test_old_known_regime_still_tells_the_row_from_the_market(tmp_path: Path, funded: bool) -> None:
    _, _, guard = _position(tmp_path, "LONG", funded=funded)
    for second in (0, 90, 180):
        _scan(guard, second, 0, _row("LONG"))
    assert guard.regime_flip_flatten
    # The first unknown scan comes 420 s later. The row alone had armed the exit, and it ended.
    assert _scan(guard, 600, None) == "FLIP_CLEARED" and _flip(guard) == (0, None, False)


@_LANES
@_SUITED
@pytest.mark.parametrize("known", [False, True], ids=["closed-unknown", "closed-confirmed"])
def test_closed_session_opens_again_under_the_supervisor(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    funded: bool,
    side: str,
    suits: int,
    known: bool,
) -> None:
    sims: Any = ladder._resting_sims("RTH")
    sim = tiers._live_sim(session="RTH", auto_fill=False) if funded else sims[ladder._ACCOUNT]
    sim.open_position("AMD", 10 if side == "LONG" else -10, "100.00")
    path = tmp_path / "manifests" / tiers._SCAN_MANIFEST
    start = datetime.now(UTC) - timedelta(seconds=50)
    monkeypatch.setattr(execution.engine, "REGIME_FLIP_MIN_SECONDS", 20)
    clock = {"session": "OVERNIGHT"}
    monkeypatch.setattr(
        tiers, "_session_classifier", lambda _session: lambda *_a, **_k: clock["session"]
    )
    # Second of the scan, session, regime known, and the count and exit it leaves.
    steps = [
        (5, "OVERNIGHT", False, (0, False)),  # held back
        (10, "CLOSED", known, (0, False)),
        (15, "OVERNIGHT", False, (0, False) if funded else (1, True)),
    ]
    seen = []

    def document(second: int, known: bool) -> dict[str, Any]:
        row = _row(side, **_LEANS[side], session="OVERNIGHT")
        macro = {"regime": suits, "crash_detected": suits == -1, "regime_known": known}
        return {
            "generated_at_utc": (start + timedelta(seconds=second)).isoformat(),
            "macro_regime": macro,
            "entries": [{"symbol": "AMD", **row}],
        }

    def play(index: int) -> Callable[[SimpleNamespace], None]:
        def step(ctx: SimpleNamespace) -> None:
            if index:
                guard = ctx.guards["AMD"]
                seen.append((guard.regime_flip_generations, guard.regime_flip_flatten))
            if index < len(steps):
                second, clock["session"], regime_known, _ = steps[index]
                path.write_text(json.dumps(document(second, regime_known)))

        return step

    tiers._run_p3_supervisor(
        tmp_path,
        sim if funded else sims,
        session="RTH",
        ticks=4 * len(steps) + 6,
        script={4 + 4 * index: play(index) for index in range(len(steps) + 1)},
        cadence=3600.0,
        scan_doc=document(0, known=True),
        constants={"GUARD_REST_POLL_SECS": 0.0, "GUARD_PRICE_REST_FALLBACK_SECS": 3600.0},
    )
    assert seen == [state for *_, state in steps]


def test_rebuild_keeps_what_the_unknown_regime_needs(tmp_path: Path) -> None:
    farm, _, guard = _position(tmp_path, "LONG")
    # The length of the unknown stretch: 190 s with a rebuild in the middle.
    for second, regime in ((0, -1), (60, -1), (90, None)):
        _scan(guard, second, regime)
    guard = _renew(farm, guard, restart=False)
    _scan(guard, 200, None)
    _scan(guard, 280, -1)
    assert _flip(guard) == (1, 280, True)
    # The cause: this exit is the row's, and the row ends after the rebuild.
    for second in (300, 390, 480):
        _scan(guard, second, 0, _row("LONG"))
    guard = _renew(farm, guard, restart=False)
    assert guard.regime_flip_flatten
    assert _scan(guard, 570, None) == "FLIP_CLEARED" and _flip(guard) == (0, None, False)


def test_scan_repeated_after_its_rebuild_counts_once(tmp_path: Path) -> None:
    _, _, guard = _position(tmp_path, "LONG", funded=True)
    for second, regime in ((0, -1), (90, -1), (100, None)):
        _scan(guard, second, regime)
    done: set[str] = set()
    for deferred in (True, True, False, False):
        _scan(guard, 300, -1, already_applied=done, defer_live_arming=deferred)
    assert _flip(guard) == (1, 300, False)


@pytest.mark.parametrize("restart", [False, True], ids=["rebuild", "restart"])
def test_unknown_regime_across_a_new_guard(tmp_path: Path, restart: bool) -> None:
    farm, _, guard = _position(tmp_path, "LONG")
    for second in (270, 360, 450):
        _scan(guard, second, -1)
    _scan(guard, 460, None)
    guard = _renew(farm, guard, restart=restart)
    assert guard.regime_flip_flatten and guard.adverse_macro_regime == (None if restart else 0)
    for second in (480, 700):
        assert _scan(guard, second, None) == "" and guard.regime_flip_flatten
    assert _scan(guard, 720, 0) == "FLIP_CLEARED" and not guard.reverse_flatten


@_LANES
@pytest.mark.parametrize("field", ["missing", True, False, None])
def test_no_add_while_the_regime_is_unknown(
    tmp_path: Path, funded: bool, field: str | bool | None
) -> None:
    """NVDA has earned an add. In the same scan the early cut sells AMD, above its stop."""
    sims: Any = ladder._resting_sims("RTH")
    sim = FaultInjectingAlpacaSim(
        session="RTH", paper=not funded, wash_trade_protection=False, replace_pending="never"
    )
    sims = sim if funded else sims | {ladder._ACCOUNT: sim}
    sim.set_account(equity="100000", last_equity="100000", multiplier="4")
    for symbol, held in (("NVDA", 500), ("AMD", 10)):
        sim.set_asset(symbol, marginable=True, margin_requirement_long="25")
        sim.set_price(symbol, "100")
        sim.open_position(symbol, held, "100")
    path = tmp_path / "manifests" / tiers._SCAN_MANIFEST

    def document(field: str | bool | None) -> dict[str, Any]:
        doc = tiers._scan_with_movers("NVDA")
        # With ``false`` the scanner writes the crash it cannot confirm. That refuses the add by
        # itself, so the other documents say 1 and leave it to the field.
        macro: dict[str, object] = {
            "regime": -1 if field is False else 1,
            "crash_detected": field is False,
            "stress_vix_level": 16,
        }
        doc["macro_regime"] = macro if field == "missing" else macro | {"regime_known": field}
        doc["entries"][0].update(
            research_conviction_score="90",
            realized_vol_annual="0.15",
            confidence_tier="DECISIVE_TIER_S",
            mtf_sync_state="STRONG_LONG",
            last_price=105,
        )
        return doc

    seen: dict[str, Any] = {}
    reasons: set[str | None] = set()
    check = execution._pyramid_in_memory_preflight_reason

    def checked(*args: Any, **kwargs: Any) -> tuple[str | None, dict[str, Any]]:
        reason, details = check(*args, **kwargs)
        reasons.add(reason)
        return reason, details

    def prints(ctx: SimpleNamespace) -> None:
        for symbol, price in (("NVDA", "105"), ("AMD", "99.10")):
            if sim.inspect_position(symbol) is not None:
                sim.set_price(symbol, price)
                ctx.sip.deliver(symbol, price)
        for guard in ctx.guards.values():
            guard.last_pyramid_mono = guard.last_stop_replace_mono = guard.last_exit_check = 0.0
            # The driver's own account refresh leaves this out on the live unit.
            guard.lane.margin_snapshot = execution.conviction.extract_broker_margin_snapshot(
                guard.lane.trading_client.get_account()
            )

    def known_again(ctx: SimpleNamespace) -> None:
        seen["unknown"] = tiers._position_qty(sim, "NVDA")
        seen["exit"] = [
            (call.payload["type"], call.payload["side"], call.payload["qty"])
            for call in sim.calls("submit_order")
            if call.payload["symbol"] == "AMD" and call.payload["type"] != "stop"
        ]
        path.write_text(json.dumps(document(field=True)), encoding="utf-8")

    def quote(request: Any) -> dict[str, Any]:
        asked = request.symbol_or_symbols
        return {
            symbol: SimpleNamespace(
                bid_price=price - 0.01,
                ask_price=price,
                bid_size=1,
                ask_size=1,
                timestamp=datetime.now(UTC),
            )
            for symbol, price in (("NVDA", 105.01), ("AMD", 99.10))
            if symbol == asked or symbol in asked
        }

    run = tiers._run_p3_supervisor(
        tmp_path,
        sims,
        session="RTH",
        ticks=22,
        script=dict.fromkeys(range(2, 22), prints) | {12: known_again},
        scan_doc=document(field),
        data_client=SimpleNamespace(get_stock_latest_quote=quote),
        constants={
            "GUARD_REST_POLL_SECS": 0.0,
            "GUARD_PRICE_REST_FALLBACK_SECS": 3600.0,
            "_minute_of_day_et": lambda _now: 11 * 60,
            "_pyramid_in_memory_preflight_reason": checked,
        },
    )
    # The live unit does not ask for the field: the number and the crash decide, as before.
    refused = not funded and field not in ("missing", True)
    skips = run.status["tick_admission_skips"]
    assert (seen["unknown"] > 500) is not (refused or field is False)
    assert ("REGIME_OR_STRESS_VETO" in reasons) is (funded and field is False)
    assert seen["exit"] == [("market", "sell", 10.0)] and sim.inspect_position("AMD") is None
    assert (skips.get("PYRAMID_REGIME_UNKNOWN", 0) > 0) is refused
    assert tiers._position_qty(sim, "NVDA") > 500  # the first known scan allows it again
    assert tiers._stop_cover_qty(sim, "NVDA") == tiers._position_qty(sim, "NVDA")


def test_regime_field_of_the_scan_document(tmp_path: Path) -> None:
    """Only a missing field or ``true`` is a known regime. The reason decides nothing."""
    sims = ladder._resting_sims("RTH")
    sims[ladder._ACCOUNT].open_position("AMD", 10, "50.00")
    path = tmp_path / "manifests" / tiers._SCAN_MANIFEST
    missing = "DAILY_MOVES_MISSING:SPY,QQQ"
    steps: list[tuple[dict[str, object], tuple[int, bool, int]]] = [
        ({"regime": -1, "regime_known": None}, (0, False, 0)),
        ({"regime": -1, "regime_known": 1}, (0, False, 0)),
        ({"regime": -1, "regime_known": "true"}, (0, False, 0)),
        ({"regime": -1, "regime_unknown_reason": missing}, (1, True, -1)),
        ({"regime": 0, "regime_known": False, "regime_unknown_reason": missing}, (1, True, 0)),
        ({"regime": 0, "regime_known": True, "regime_unknown_reason": missing}, (0, False, 0)),
        ({"regime": -1, "regime_known": True, "regime_unknown_reason": None}, (1, True, -1)),
    ]
    seen = []

    def step(index: int) -> Callable[[SimpleNamespace], None]:
        def play(ctx: SimpleNamespace) -> None:
            if index:
                guard = ctx.guards["AMD"]
                flip = (guard.regime_flip_generations, guard.regime_flip_flatten)
                seen.append((*flip, guard.adverse_macro_regime))
            if index < len(steps):
                path.write_text(json.dumps(_document(steps[index][0])), encoding="utf-8")

        return play

    def _document(macro: dict[str, object]) -> dict[str, object]:
        return {
            "generated_at_utc": datetime.now(UTC).isoformat(),
            "macro_regime": macro,
            "entries": [],
        }

    tiers._run_p3_supervisor(
        tmp_path,
        sims,
        session="RTH",
        ticks=2 * len(steps) + 5,
        script={3 + 2 * index: step(index) for index in range(len(steps) + 1)},
        cadence=3600.0,
        scan_doc=_document({"regime": 1}),
        constants={
            "GUARD_REST_POLL_SECS": 0.0,
            "GUARD_PRICE_REST_FALLBACK_SECS": 3600.0,
            "_minute_of_day_et": lambda _now: 11 * 60,
        },
    )
    assert seen == [state for _, state in steps]


_KNOWN_SCANS = (-1, -1, -1, 0, 1, 1, 1, 1, -1, 0, 0, 1, 0, -1, 1, -1, -1)
_KNOWN_ROWS: tuple[dict[str, object], ...] = (
    {},
    {"mtf_sync_state": ""},
    {"peak_confirmed": True, "reversal_confirmed": True},
    {"mtf_sync_state": "STRONG_LONG"},
    {"mtf_sync_state": "INTRADAY_GAP_FADE_IN_GREEN_TAPE", "index_daily_change_pct": 4},
)


@pytest.mark.parametrize(
    ("funded", "known"),
    [(False, True), (True, True), (True, False)],
    ids=["paper", "funded", "funded-field-false"],
)
@pytest.mark.parametrize(
    ("side", "symbol", "counts"),
    [
        (
            "LONG",
            _SYM,
            "12300000100001012 12300000100001012 12345012345012345 "
            "12300000100001012 12300000100001012",
        ),
        (
            "SHORT",
            _SYM,
            "00001234000100100 00001234000100100 00001234000100100 "
            "00012345012340100 12301234500101234",
        ),
        (
            "LONG",
            "SQQQ",
            "00001234000100100 00001234000100100 00012345012340100 "
            "00001234000100100 00001234000100100",
        ),
    ],
    ids=["long", "short", "inverse"],
)
def test_known_regime_decides_as_before(
    tmp_path: Path, funded: bool, known: bool, side: str, symbol: str, counts: str
) -> None:
    """The counts after each scan, one group a row, as 8e0ed04b decided them."""
    _, _, guard = _position(tmp_path, side, funded=funded, symbol=symbol)
    for block, (fields, expected) in enumerate(zip(_KNOWN_ROWS, counts.split(), strict=True)):
        for index, (regime, count) in enumerate(zip(_KNOWN_SCANS, expected, strict=True)):
            # The row is missing in every sixth scan.
            row = _row(side, **fields) if fields and index % 6 != 5 else None
            _scan(guard, 5000 * block + 95 * index, regime, row, regime_known=known)
            armed = int(count) >= (3 if funded else 1)
            assert _flip(guard)[::2] == (int(count), armed), (fields, index)
            assert guard.adverse_macro_regime == regime
        _scan(guard, 5000 * block + 4000, 0)


@_LANES
def test_only_paper_waits_for_an_unconfirmed_crash(tmp_path: Path, funded: bool) -> None:
    """Three scans over three minutes whose crash the scanner cannot confirm."""
    sims: Any = ladder._resting_sims("RTH")
    sim = tiers._live_sim(session="RTH", auto_fill=False) if funded else sims[ladder._ACCOUNT]
    sim.open_position("AMD", 10, "100.00")
    path = tmp_path / "manifests" / tiers._SCAN_MANIFEST
    start = datetime.now(UTC) - timedelta(seconds=200)
    unconfirmed = {"regime": -1, "crash_detected": True, "regime_known": False}
    seen = []

    def document(second: int, macro: dict[str, Any]) -> dict[str, Any]:
        at = (start + timedelta(seconds=second)).isoformat()
        return {"generated_at_utc": at, "macro_regime": macro, "entries": []}

    def play(index: int) -> Callable[[SimpleNamespace], None]:
        def step(ctx: SimpleNamespace) -> None:
            if index:
                guard = ctx.guards["AMD"]
                flip = (guard.regime_flip_generations, guard.regime_flip_flatten)
                seen.append((*flip, guard.adverse_macro_regime))
            if index < 3:
                path.write_text(json.dumps(document(10 + 90 * index, unconfirmed)))

        return step

    tiers._run_p3_supervisor(
        tmp_path,
        sim if funded else sims,
        session="RTH",
        ticks=18,
        script={4 + 4 * index: play(index) for index in range(4)},
        cadence=3600.0,
        scan_doc=document(0, {"regime": 0, "crash_detected": False, "regime_known": True}),
        constants={
            "PAPER_SCANNER_BAR_FRESHNESS_SECS": 600.0,  # the scans are written in quick succession
            "GUARD_REST_POLL_SECS": 0.0,
            "GUARD_PRICE_REST_FALLBACK_SECS": 3600.0,
            "_minute_of_day_et": lambda _now: 11 * 60,
        },
    )
    live = [(1, False, -1), (2, False, -1), (3, True, -1)]
    assert seen == (live if funded else [(0, False, 0)] * 3)


# The scans of the paper tests above on the live unit, with the counts 8e0ed04b gives ("!": the
# exit is armed). A scan is its second, the regime (A against the position, S suits it, N neutral,
# ? a crash that is not confirmed) and what else it has: the row r, l (leans), b (both) or g (gap
# fade), d put off, c closed, o overnight, B after a rebuild, R after a restart.
_LIVE_SCANS = {
    "scan_is_left_out": "0A 90A 135? 180A 270N",
    "keeps_an_armed_exit": "0A 90A 180A 270? 360? 900? 950?r 960? 990N",
    "stretch_length": "0A 90A 100? 170? 281A",
    "row_flips": "0N 90?r 180?r 280?r 370? 400A 490A 580?r 600? 620A",
    "restart_cause_lost": "0Nr 90Nr 180Nr 270?R 360N",
    "one_unknown_scan": "0Sl 60?l 120Sl 180?l 240Sl",
    "row_after_180": "0Sl 60?l 120?l 180?l 240?l 241?l 300?l 360?l 430?l 490Sl",
    "row_changes_meanwhile": "0S 60? 120?l 180?b 230?l 360?l",
    "held_back_then_put_off": "0Sl 60?ld 120?ld 240?ld 250?l 310?ld 370?ld 400?l 430?l",
    "market_and_row": "0Ar 90Ar 120? 180Nr 200?",
    "unchanged_row": "0?g 60?g 90? 100?g",
    "opposing_pair": "0A 60A 90? 180A 200? 240A",
    "open_session_confirms": "0?lc 60?lo 120Slo 180?lo",
    "age_of_known_regime": "0Sl 180?l 240?l 360?l 361?l",
    "rebuild": "0A 60A 90? 120?B 180A 270A 360A 450A 460? 480?B 700? 720N",
    "restart": "0A 60A 90? 120?R 180A 270A 360A 450A 460? 480?R 700? 720N",
}


_LIVE_COUNTS = {
    ("scan_is_left_out", "long"): "1 2 3 4! 0",
    ("scan_is_left_out", "short"): "1 2 0 1 0",
    ("scan_is_left_out", "inverse"): "1 2 0 1 0",
    ("keeps_an_armed_exit", "long"): "1 2 3! 4! 5! 6! 7! 8! 0",
    ("keeps_an_armed_exit", "short"): "1 2 3! 0 0 0 0 0 0",
    ("keeps_an_armed_exit", "inverse"): "1 2 3! 0 0 0 0 0 0",
    ("row_flips", "long"): "0 1 2 3! 4! 5! 6! 7! 8! 9!",
    ("row_flips", "short"): "0 0 0 0 0 1 2 0 0 1",
    ("row_flips", "inverse"): "0 0 0 0 0 1 2 0 0 1",
    ("one_unknown_scan", "long"): "0 1 0 1 0",
    ("one_unknown_scan", "short"): "0 0 0 0 0",
    ("row_after_180", "long"): "0 1 2 3 4! 5! 6! 7! 8! 0",
    ("row_after_180", "short"): "0 0 0 0 0 0 0 0 0 0",
    ("row_changes_meanwhile", "long"): "0 1 2 3 4 5!",
    ("row_changes_meanwhile", "short"): "0 0 0 1 0 0",
    ("open_session_confirms", "long"): "0 1 0 1",
    ("open_session_confirms", "short"): "0 0 0 0",
    ("age_of_known_regime", "long"): "0 1 2 3! 4!",
    ("age_of_known_regime", "short"): "0 0 0 0 0",
    ("stretch_length", "long"): "1 2 3 4 5!",
    ("restart_cause_lost", "long"): "1 2 3! 1! 0",
    ("held_back_then_put_off", "short"): "0 0 0 0 0 0 0 0 0",
    ("market_and_row", "long"): "1 2 3 4! 5!",
    ("unchanged_row", "short"): "1 2 0 1",
    ("opposing_pair", "pair"): "1 2 3 4 5 6",
    ("rebuild", "long"): "1 2 3 4 5! 6! 7! 8! 9! 10! 11! 0",
    ("restart", "long"): "1 2 3 1 2 3 4! 5! 6! 1! 2! 0",
}


@pytest.mark.parametrize(("scans", "book"), list(_LIVE_COUNTS))
def test_unknown_regime_changes_nothing_on_the_live_unit(
    tmp_path: Path, scans: str, book: str
) -> None:
    side = "SHORT" if book == "short" else "LONG"
    symbol = {"inverse": "SQQQ", "pair": "SOXL"}.get(book, _SYM)
    farm, sim, guard = _position(tmp_path, side, funded=True, symbol=symbol)
    if book == "pair":
        sim.open_position("SOXS", 3, "30.00")
    held = {guard.lane.account: sim.get_all_positions()}
    against = -1 if book in ("long", "pair") else 1
    fade = {"mtf_sync_state": "INTRADAY_GAP_FADE_IN_GREEN_TAPE", "index_daily_change_pct": 4}
    fields = {"r": {}, "l": _LEANS[side], "b": _BOTH[side], "g": fade}
    seen = []
    for scan in _LIVE_SCANS[scans].split():
        digits = scan.rstrip("ANS?rlbgdcoBR")
        letter, *flags = scan[len(digits) :]
        if "B" in flags or "R" in flags:
            guard = _renew(farm, guard, restart="R" in flags)
        session = "CLOSED" if "c" in flags else "OVERNIGHT" if "o" in flags else "RTH"
        cause = next((fields[flag] for flag in flags if flag in fields), None)
        _scan(
            guard,
            int(digits),
            {"A": against, "S": -against, "N": 0, "?": -1}[letter],
            None if cause is None else _row(side, **cause) | {"session": session},
            session=session,
            regime_known=letter != "?",
            defer_live_arming="d" in flags,
            lane_positions=held,
        )
        count, _, armed = _flip(guard)
        seen.append(f"{count}{'!' if armed else ''}")
    assert " ".join(seen) == _LIVE_COUNTS[scans, book]
