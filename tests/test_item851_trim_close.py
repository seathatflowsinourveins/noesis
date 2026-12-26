"""Item 851. Follow an owner-opened position from the trim to the flat rebuild."""

import json
from datetime import UTC, datetime, timedelta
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
    root: Path,
    side: str,
    *,
    funded: bool = False,
    attach_stops: bool = False,
    broker_price: str | None = None,
) -> tuple[pf.PaperFarmCoordinator, FaultInjectingAlpacaSim, execution.Guard]:
    sim = FaultInjectingAlpacaSim(start=_NOW, session="RTH", auto_fill=False, paper=not funded)
    sim.set_account(equity="71", last_equity="71", multiplier="1")
    sim.set_asset(_SYM, marginable=False)
    sim.open_position(_SYM, 3 if side == "LONG" else -3, _PRICE)
    if broker_price is not None:
        sim.set_price(_SYM, broker_price)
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


@pytest.mark.parametrize(("side", "peak"), [("LONG", "190"), ("SHORT", "155")])
@pytest.mark.parametrize("restart", [False, True], ids=["adopt", "restore"])
def test_live_broker_peak_protects_without_arming_reverse(
    tmp_path: Path, side: str, peak: str, restart: bool
) -> None:
    farm, sim, guard = _position(
        tmp_path, side, funded=True, broker_price=None if restart else peak
    )
    if restart:
        sim.set_price(_SYM, peak)
        guard = _restart(farm, guard)
    assert guard.peak_favorable_px == Decimal(peak)
    assert not guard.peak_reverse_armed
    guard.on_price(_PRICE, "AFTER_HOURS")
    assert not guard.peak_reverse_armed and not guard.reverse_candidate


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
