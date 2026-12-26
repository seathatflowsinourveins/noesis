"""Item 851. Follow an owner-opened position from the trim to the flat rebuild."""

import json
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Literal
from uuid import UUID

import duckdb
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
    broker_price: str | None = None,
) -> tuple[pf.PaperFarmCoordinator, FaultInjectingAlpacaSim, execution.Guard]:
    sim = FaultInjectingAlpacaSim(start=_NOW, session="RTH", auto_fill=False, paper=not funded)
    sim.set_account(equity="71", last_equity="71", multiplier="1")
    sim.set_asset(symbol, marginable=False)
    sim.open_position(symbol, 3 if side == "LONG" else -3, _PRICE)
    if broker_price is not None:
        sim.set_price(symbol, broker_price)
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


# Item 1645: scans whose market regime the scanner could not confirm. Paper and LIVE decide alike.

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
    """One scan generation, and what it did to the guard.

    ``regime`` None is a crash the scanner cannot confirm: it writes -1 beside the field.
    """
    tags = execution.apply_regime_flip_policy(
        {guard.symbol: guard},
        market_regime=-1 if regime is None else regime,
        rows={guard.symbol: row} if row else {},
        session=session,
        generation_utc=_NOW + timedelta(seconds=second),
        regime_known=regime is not None,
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


@_LANES
@_BOOKS
def test_unknown_regime_scan_is_left_out(
    tmp_path: Path, funded: bool, side: str, symbol: str, against: int
) -> None:
    _, _, guard = _position(tmp_path, side, funded=funded, symbol=symbol)
    ends = []
    for start, unknown in ((0, False), (1000, True)):
        for second in (0, 90):
            _scan(guard, start + second, against)
        before = _flip(guard)
        assert before == (2, start, not funded)
        if unknown:
            assert _scan(guard, start + 135, None) == "" and _flip(guard) == before
        ends.append((_scan(guard, start + 180, against), *_flip(guard)))
        _scan(guard, start + 270, 0)
    armed = "FLIP_FLATTEN" if funded else ""
    assert ends == [(armed, 3, 0, True), (armed, 3, 1000, True)]


@_LANES
@_BOOKS
def test_unknown_regime_keeps_an_armed_exit(
    tmp_path: Path, funded: bool, side: str, symbol: str, against: int
) -> None:
    _, _, guard = _position(tmp_path, side, funded=funded, symbol=symbol)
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
    ("length", "end"), [(179, (3, 0, True)), (180, (3, 0, True)), (181, (1, 281, False))]
)
def test_unknown_regime_stretch_length(
    tmp_path: Path, length: int, end: tuple[int, int, bool]
) -> None:
    _, _, guard = _position(tmp_path, "LONG", funded=True)
    for second, regime in ((0, -1), (90, -1), (100, None), (170, None)):
        _scan(guard, second, regime)
    assert _flip(guard) == (2, 0, False)
    _scan(guard, 100 + length, -1)
    assert _flip(guard) == end


def test_row_does_not_build_on_an_old_market_count(tmp_path: Path) -> None:
    _, _, guard = _position(tmp_path, "LONG", funded=True)
    for second, regime in ((0, -1), (60, -1), (90, None)):
        _scan(guard, second, regime)
    assert _scan(guard, 300, None, _row("LONG")) == "FLIP_PENDING"
    assert _flip(guard) == (1, 300, False)


@_BOOKS
def test_row_flips_while_the_regime_is_unknown(
    tmp_path: Path, side: str, symbol: str, against: int
) -> None:
    _, _, guard = _position(tmp_path, side, funded=True, symbol=symbol)
    row = _row(side)
    # The row alone, from nothing: it counts, arms after three scans and 180 s, and withdraws.
    _scan(guard, 0, 0)
    ends = [_scan(guard, second, None, row) for second in (90, 180, 280)]
    assert ends == ["FLIP_PENDING", "FLIP_PENDING", "FLIP_FLATTEN"]
    assert _flip(guard) == (3, 90, True)
    assert _scan(guard, 370, None) == "FLIP_CLEARED" and _flip(guard) == (0, None, False)
    # The market began the count and the row armed the exit. The row takes back its own part.
    for second in (400, 490):
        _scan(guard, second, against)
    assert _scan(guard, 580, None, row) == "FLIP_FLATTEN"
    assert _scan(guard, 600, None) == "FLIP_CLEARED" and _flip(guard) == (2, 400, False)
    assert _scan(guard, 620, against) == "FLIP_FLATTEN" and _flip(guard) == (3, 400, True)


@_BOOKS
def test_paper_row_flips_while_the_regime_is_unknown(
    tmp_path: Path, side: str, symbol: str, against: int
) -> None:
    _, _, guard = _position(tmp_path, side, symbol=symbol)
    _scan(guard, 0, 0)
    assert _scan(guard, 60, None, _row(side)) == "FLIP_FLATTEN"
    assert _scan(guard, 120, None) == "FLIP_CLEARED" and _flip(guard) == (0, None, False)
    _scan(guard, 180, against)
    _scan(guard, 240, None, _row(side))
    assert _scan(guard, 300, None) == "" and _flip(guard) == (1, 180, True)


@_LANES
def test_restart_holds_an_exit_whose_cause_is_lost(tmp_path: Path, funded: bool) -> None:
    farm, _, guard = _position(tmp_path, "LONG", funded=funded)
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


@_LANES
@_SUITED
def test_one_unknown_scan_starts_no_flip(
    tmp_path: Path, funded: bool, side: str, suits: int
) -> None:
    _, _, guard = _position(tmp_path, side, funded=funded)
    row = _row(side, **_LEANS[side])
    for second, regime in ((0, suits), (60, None), (120, suits), (180, None), (240, suits)):
        assert _scan(guard, second, regime, row) == "" and _flip(guard) == (0, None, False)


@_LANES
@_SUITED
def test_row_starts_a_flip_after_180_unknown_seconds(
    tmp_path: Path, funded: bool, side: str, suits: int
) -> None:
    _, _, guard = _position(tmp_path, side, funded=funded)
    row = _row(side, **_LEANS[side])
    _scan(guard, 0, suits, row)
    for second in (60, 120, 180, 240):  # 240 is 180 s after the first unknown scan
        assert _scan(guard, second, None, row) == "" and _flip(guard) == (0, None, False)
        assert guard.regime_flip_unknown is not None
        assert not guard.regime_flip_unknown.row_flips
    closed = [s for s in (241, 300, 360, 430) if _scan(guard, s, None, row) == "FLIP_FLATTEN"]
    assert closed == [430 if funded else 241] and _flip(guard) == (4, 241, True)
    # The regime is known again before the exit was sent.
    assert _scan(guard, 490, suits, row) == "FLIP_CLEARED" and _flip(guard) == (0, None, False)


@_LANES
@_SUITED
@pytest.mark.parametrize("older", [(), (None,), (0,)], ids=["in-order", "unknown", "known"])
def test_older_scan_does_not_shorten_the_hold(
    tmp_path: Path, funded: bool, side: str, suits: int, older: tuple[int | None, ...]
) -> None:
    """A scan of second -80 arrives at second 1, after the known one of second 0."""
    _, _, guard = _position(tmp_path, side, funded=funded)
    row = _row(side, **_LEANS[side])
    _scan(guard, 0, suits, row)
    for regime in older:
        assert _scan(guard, -80, regime, row) == "" and _flip(guard) == (0, None, False)
        assert guard.regime_flip_known == (suits, _NOW) and guard.regime_flip_unknown is None
    for second in (10, 102, 190):  # 190 is 180 s after the first unknown scan in order
        assert _scan(guard, second, None, row) == "" and _flip(guard) == (0, None, False)
    assert _scan(guard, 191, None, row) == ("FLIP_PENDING" if funded else "FLIP_FLATTEN")
    assert _flip(guard) == (1, 191, not funded)


@_LANES
@pytest.mark.parametrize("regime", [-1, 0, 1, None], ids=["against", "neutral", "suits", "unknown"])
@pytest.mark.parametrize("newest", [-1, None], ids=["after-known", "after-unknown"])
def test_older_scan_changes_nothing(
    tmp_path: Path, funded: bool, regime: int | None, newest: int | None
) -> None:
    farm, _, guard = _position(tmp_path, "LONG", funded=funded)
    for second in (0, 90, 180):
        _scan(guard, second, -1)
    _scan(guard, 200, newest)
    guard = _renew(farm, guard, restart=False)

    def state() -> tuple[object, ...]:
        flip = (guard.regime_flip_known, guard.regime_flip_unknown, guard.regime_flip_scan)
        return (*_flip(guard), *flip, guard.adverse_macro_regime)

    before = state()
    assert before[:3] == (3 if newest is None else 4, 0, True)
    for second in (-80, 100, 199):
        assert _scan(guard, second, regime, _row("LONG")) == "" and state() == before
    # The session is the present one, whatever the age of the scan: closed still ends a flip.
    assert _scan(guard, 199, regime, session="CLOSED") == "FLIP_CLEARED"
    assert _flip(guard) == (0, None, False) and state()[5:] == before[5:]


@_LANES
@_SUITED
def test_row_that_changes_meanwhile_starts_by_the_same_rule(
    tmp_path: Path, funded: bool, side: str, suits: int
) -> None:
    _, _, guard = _position(tmp_path, side, funded=funded)
    row = _row(side, **_LEANS[side])
    _scan(guard, 0, suits)
    _scan(guard, 60, None)
    _scan(guard, 120, None, row)
    assert _flip(guard) == (0, None, False)
    _scan(guard, 180, None, _row(side, **_BOTH[side]))
    assert _flip(guard) == (1, 180, not funded)
    # A running count and an armed exit are not held back when the row changes again.
    _scan(guard, 230, None, row)
    assert _flip(guard) == (2, 180, not funded)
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
    _, _, guard = _position(tmp_path, "SHORT", funded=True)
    row = _row("SHORT", **_LEANS["SHORT"])
    _scan(guard, 0, -1, row)
    for second in (60, 120, 240):  # held back: there is nothing to decide after the rebuild
        assert _scan(guard, second, None, row, defer_live_arming=True) == ""
        assert guard.regime_flip_unknown is not None
        assert not guard.regime_flip_unknown.row_flips
    _scan(guard, 250, None, row)
    for second in (310, 370):
        assert _scan(guard, second, None, row, defer_live_arming=True) == "FLIP_DEFERRED_TO_REBUILD"
    assert _scan(guard, 400, None, row) == "FLIP_PENDING" and _flip(guard) == (2, 250, False)
    assert _scan(guard, 430, None, row) == "FLIP_FLATTEN" and _flip(guard) == (3, 250, True)


@_LANES
def test_hold_leaves_a_count_under_a_held_pair_alone(tmp_path: Path, funded: bool) -> None:
    _, sim, guard = _position(tmp_path, "LONG", funded=funded, symbol="SOXL")
    sim.open_position("SOXS", 3, "30.00")
    held = {guard.lane.account: sim.get_all_positions()}
    _scan(guard, 0, 1)
    # The first row flips the position in either market, the second only in a neutral one.
    for second, cause in ((60, _BOTH["LONG"]), (120, _LEANS["LONG"])):
        tag = _scan(guard, second, None, _row("LONG", **cause), lane_positions=held)
        assert tag == "FLIP_HELD_OPPOSING_PAIR"
    assert _flip(guard) == (2, 60, False)


@_LANES
@pytest.mark.parametrize("last", [None, 0], ids=["unknown", "known"])
def test_unreadable_pair_list_does_not_end_the_row_count(
    tmp_path: Path, funded: bool, last: int | None
) -> None:
    """The other leg is held at first, so the row counts and no exit is armed."""
    _, sim, guard = _position(tmp_path, "LONG", funded=funded, symbol="SOXL")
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


def test_row_count_goes_on_through_a_long_unknown_stretch(tmp_path: Path) -> None:
    _, _, guard = _position(tmp_path, "LONG", funded=True)
    row = _row("LONG")
    _scan(guard, 0, 0, row)
    _scan(guard, 10, None, row)
    # 185 s of unknown scans, but the row counted in each of them: nothing is out of date.
    assert _scan(guard, 195, 0, row) == "FLIP_FLATTEN" and _flip(guard) == (3, 0, True)


@_LANES
def test_market_and_row_both_flip_and_one_ends(tmp_path: Path, funded: bool) -> None:
    _, _, guard = _position(tmp_path, "LONG", funded=funded)
    row = _row("LONG")
    # The row ends while the market is unknown: what the last known scan left stays.
    for second in (0, 90):
        _scan(guard, second, -1, row)
    before = _flip(guard)
    assert _scan(guard, 120, None) == "" and _flip(guard) == before == (2, 0, not funded)
    # The market ends in a known scan and the row goes on. Then the row ends too.
    _scan(guard, 180, 0, row)
    assert _flip(guard) == (3, 0, True)
    assert _scan(guard, 200, None) == "FLIP_CLEARED" and _flip(guard) == (0, None, False)


@_LANES
def test_unchanged_row_does_not_end_with_the_regime(tmp_path: Path, funded: bool) -> None:
    """On a green tape this row flips the short in a falling market, but not in a neutral one."""
    _, _, guard = _position(tmp_path, "SHORT", funded=funded)
    row = _row("SHORT", mtf_sync_state="INTRADAY_GAP_FADE_IN_GREEN_TAPE", index_daily_change_pct=4)
    _scan(guard, 0, -1, row)
    assert _flip(guard) == (1, 0, not funded)
    assert _scan(guard, 60, None, row) == "" and _flip(guard) == (1, 0, not funded)
    # Without the row there is nothing left that asked for it.
    _scan(guard, 90, None)
    assert _flip(guard) == (0, None, False)
    _scan(guard, 100, None, row)
    assert _flip(guard) == (0, None, False)


@_LANES
def test_unknown_regime_holds_an_opposing_pair(tmp_path: Path, funded: bool) -> None:
    _, sim, guard = _position(tmp_path, "LONG", funded=funded, symbol="SOXL")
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


def _renew(
    farm: pf.PaperFarmCoordinator, guard: execution.Guard, *, restart: bool
) -> execution.Guard:
    """The guard after a restart, or after a rebuild that still has the old one.

    Nothing is saved here: a restart finds only what the guard wrote when it armed.
    """
    if restart:
        return _restart(farm, guard)
    positions = runner.refresh_accounts(farm, _NOW, "RTH", publish=False)
    new = execution.restore_guards(farm, positions, existing_guards={_SYM: guard}, now_utc=_NOW)
    assert new[_SYM] is not guard
    return new[_SYM]


@_LANES
@pytest.mark.parametrize("restart", [False, True], ids=["rebuild", "restart"])
@pytest.mark.parametrize(
    "later",
    [(), (None,), (-1,), (0,)],
    ids=["no-scan", "unknown", "crash-confirmed", "flip-confirmed"],
)
def test_flip_of_unknown_scans_closes_without_a_reverse(
    tmp_path: Path, funded: bool, restart: bool, later: tuple[int | None, ...]
) -> None:
    """The row closes a short while a crash is suspected. No later scan turns that into a buy."""
    farm, sim, guard = _position(tmp_path, "SHORT", funded=funded)
    row = _row("SHORT", **_LEANS["SHORT"])
    for second in (0, 90, 180):
        _scan(guard, second, None, row)
    guard = _renew(farm, guard, restart=restart)
    guard.on_price(_PRICE, "RTH")
    assert guard.last_exit_submit_mono > 0
    for regime in later:
        _scan(guard, 270, regime, row)
    guard = _renew(farm, guard, restart=False)
    assert _fill_and_close(farm, sim, guard) == {}
    held_back = guard.lane.counters.get("reverse_not_queued_regime_unknown_total", 0)
    assert held_back == int(not (funded and restart))  # LIVE has no reverse after a restart


@_LANES
@pytest.mark.parametrize(("side", "against"), [("LONG", -1), ("SHORT", 1)])
@pytest.mark.parametrize("unknown", [135, 200], ids=["while-counting", "after-arming"])
def test_unknown_scan_inside_a_known_flip_holds_back_the_reverse(
    tmp_path: Path, funded: bool, side: str, against: int, unknown: int
) -> None:
    """The scan is left out of the count, so the exit goes out. It opens nothing on top."""
    farm, sim, guard = _position(tmp_path, side, funded=funded)
    for second in sorted((0, 90, 180, unknown)):
        _scan(guard, second, None if second == unknown else against)
    assert _flip(guard) == (3, 0, True)
    guard.on_price(_PRICE, "RTH")
    assert guard.last_exit_submit_mono > 0
    assert _fill_and_close(farm, sim, guard) == {}


@_LANES
def test_unknown_flip_above_a_climax_stop_holds_back_the_reverse(
    tmp_path: Path, funded: bool
) -> None:
    """A peak is latched, but its stop is not reached: the flip alone closes the position."""
    farm, sim, guard = _position(tmp_path, "LONG", funded=funded)
    guard.on_price(Decimal("190"), "RTH")
    for second in (0, 90, 180):
        _scan(guard, second, None, _row("LONG"))
    guard.on_price(Decimal("190"), "RTH")
    assert guard.peak_reverse_armed and guard.trigger_cause == "REVERSE_FLATTEN"
    assert _fill_and_close(farm, sim, guard) == {}


@_LANES
def test_unknown_scan_before_a_rebuild_still_holds_back_the_reverse(
    tmp_path: Path, funded: bool
) -> None:
    """LIVE arms in the third scan. The first of the three did not know the regime."""
    farm, sim, guard = _position(tmp_path, "LONG", funded=funded)
    _scan(guard, 0, None, _row("LONG"))
    guard = _renew(farm, guard, restart=False)
    for second in (90, 180):
        _scan(guard, second, 0, _row("LONG"))
    assert _flip(guard) == (3, 0, True)
    guard.on_price(_PRICE, "RTH")
    assert _fill_and_close(farm, sim, guard) == {}


@_LANES
@pytest.mark.parametrize("cause", ["known-scans", "withdrawn", "peak", "climax", "climax-stop"])
def test_unknown_scan_holds_back_no_other_reverse(tmp_path: Path, funded: bool, cause: str) -> None:
    farm, sim, guard = _position(tmp_path, "LONG", funded=funded)
    last = _PRICE
    if cause == "climax-stop":  # the peak lifts the stop, and the price falls through that
        guard.on_price(Decimal("190"), "RTH")
        assert guard.peak_reverse_armed and guard.stop > (last := Decimal("187"))
    if cause == "known-scans":  # an unknown scan before the first of them is not part of it
        for second, regime in ((-30, None), (0, -1), (90, -1), (180, -1)):
            _scan(guard, second, regime)
    else:
        for second in (0, 90, 180):
            _scan(guard, second, None, _row("LONG"))
        assert guard.regime_flip_flatten and guard.regime_flip_exit_only
    if cause == "withdrawn":  # the row ended, and the scanner confirms a crash after that
        assert _scan(guard, 270, None) == "FLIP_CLEARED"
        for second in (300, 390, 480):
            _scan(guard, second, -1)
    if cause == "peak":  # the flip was withdrawn, and the trailing stop of a peak closes later
        assert _scan(guard, 270, None) == "FLIP_CLEARED"
        guard.on_price(Decimal("190"), "AFTER_HOURS")
        guard.on_price(Decimal("187"), "AFTER_HOURS")
        assert guard.triggered and not guard.reverse_flatten
    elif cause == "climax":
        guard.flatten_first_climax_reverse(_PRICE, "RTH", now_utc=_NOW)
        _scan(guard, 270, None, _row("LONG"))
    else:
        guard.on_price(last, "RTH")
    assert _fill_and_close(farm, sim, guard)[_SYM].reverse_side == "SHORT"


@_LANES
@pytest.mark.parametrize("breached", [False, True], ids=["no-breach", "stop-breach"])
def test_withdrawn_flip_stays_withdrawn_when_the_ledger_was_locked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, funded: bool, breached: bool
) -> None:
    """The ledger still has the armed exit. The running process knows better, a restart then too.

    With ``breached`` the flip had triggered, and the price fell through the stop meanwhile.
    """
    farm, sim, guard = _position(tmp_path, "LONG", funded=funded)
    for second in (0, 90, 180):
        _scan(guard, second, -1)
    if breached:
        guard.triggered, guard.trigger_cause = True, "REVERSE_FLATTEN"
        guard.save()

    def locked(*_args: object, **_kwargs: object) -> None:
        raise duckdb.IOException("ledger locked")

    with monkeypatch.context() as patched:
        patched.setattr(execution.Guard, "save", locked)
        if breached:
            guard.trigger_cause = "STOP_BREACH"
        assert _scan(guard, 270, 0) == "FLIP_CLEARED"
        guard = _renew(farm, guard, restart=False)  # the ledger is locked here too
        assert not guard.reverse_flatten and guard.triggered is breached
    for restart in (False, True):
        guard = _renew(farm, guard, restart=restart)
        assert not guard.reverse_flatten and not guard.regime_flip_flatten
        assert guard.triggered is breached and (breached or not guard.restart_exit_only)
    guard.on_price(_PRICE, "RTH")
    assert (guard.last_exit_submit_mono > 0) is breached
    assert len(sim.calls("submit_order")) == int(breached)


@_LANES
def test_armed_flip_outlives_a_restart(tmp_path: Path, funded: bool) -> None:
    """The process ends after the scan that armed the exit and before the next print."""
    farm, sim, guard = _position(tmp_path, "LONG", funded=funded)
    for second in (0, 90, 180):
        _scan(guard, second, -1)
    assert guard.regime_flip_flatten and not guard.triggered
    guard = _restart(farm, guard)
    assert guard.regime_flip_flatten and guard.reverse_flatten and not guard.triggered
    assert _scan(guard, 270, None) == "" and guard.regime_flip_flatten
    guard.on_price(_PRICE, "RTH")
    (order,) = sim.inspect_orders("open", _SYM)
    assert order.side is not None and order.side.value == "sell"


@_LANES
def test_flip_stays_armed_when_the_ledger_cannot_be_written(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, funded: bool
) -> None:
    _, _, guard = _position(tmp_path, "LONG", funded=funded)

    def locked(*_args: object, **_kwargs: object) -> None:
        raise duckdb.IOException("ledger locked")

    monkeypatch.setattr(execution.Guard, "save", locked)
    tags = [_scan(guard, second, -1) for second in (0, 90, 180)]
    assert tags.count("FLIP_FLATTEN") == 1 and _flip(guard) == (3, 0, True)
    assert guard.lane.counters["protection_faults"] == 1 and guard.protection_fault_code is None


@pytest.mark.parametrize("restart", [False, True], ids=["rebuild", "restart"])
def test_closed_session_ends_a_flip_with_the_regime_unknown(tmp_path: Path, restart: bool) -> None:
    farm, _, guard = _position(tmp_path, "LONG")
    _scan(guard, 0, -1)
    guard = _renew(farm, guard, restart=restart)
    assert _scan(guard, 30, None) == "" and guard.regime_flip_flatten
    assert _scan(guard, 60, None, session="CLOSED") == "FLIP_CLEARED"
    assert _flip(guard) == (0, None, False)
    _scan(guard, 120, None, session="CLOSED")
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


@_LANES
@_SUITED
def test_open_session_confirms_the_regime_again(
    tmp_path: Path, funded: bool, side: str, suits: int
) -> None:
    _, _, guard = _position(tmp_path, side, funded=funded)
    row = _row(side, **_LEANS[side], session="OVERNIGHT")
    _scan(guard, 0, None, row, session="CLOSED")
    _scan(guard, 60, None, row, session="OVERNIGHT")
    assert _flip(guard) == (1, 60, not funded)
    for second, regime in ((120, suits), (180, None)):  # it withdraws, then holds back again
        _scan(guard, second, regime, row, session="OVERNIGHT")
        assert _flip(guard) == (0, None, False)


@_LANES
@_SUITED
@pytest.mark.parametrize(("first", "start"), [(180, 361), (181, 181)])
def test_age_of_the_last_known_regime(
    tmp_path: Path, funded: bool, side: str, suits: int, first: int, start: int
) -> None:
    """The regime was known at 0 s, and ``first`` is the first scan that does not know it."""
    _, _, guard = _position(tmp_path, side, funded=funded)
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
        (15, "OVERNIGHT", False, (1, not funded)),
        (25, "OVERNIGHT", False, (2, False)),
        (36, "OVERNIGHT", False, (3, True)),
    ][: 5 if funded else 3]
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
    farm, _, guard = _position(tmp_path, "LONG", funded=True)
    # The length of the unknown stretch: 190 s with a rebuild in the middle.
    for second, regime in ((0, -1), (60, -1), (90, None)):
        _scan(guard, second, regime)
    guard = _renew(farm, guard, restart=False)
    _scan(guard, 200, None)
    _scan(guard, 280, -1)
    assert _flip(guard) == (1, 280, False)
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


@_LANES
@pytest.mark.parametrize("restart", [False, True], ids=["rebuild", "restart"])
def test_unknown_regime_across_a_new_guard(tmp_path: Path, funded: bool, restart: bool) -> None:
    farm, _, guard = _position(tmp_path, "LONG", funded=funded)

    if funded:
        for second, regime in ((0, -1), (60, -1), (90, None)):
            _scan(guard, second, regime)
        guard = _renew(farm, guard, restart=restart)
        # The count is not in the ledger, so a restart loses it with or without this rule.
        assert _flip(guard) == ((0, None, False) if restart else (2, 0, False))
        assert _scan(guard, 120, None) == "" and not guard.reverse_flatten
        assert _scan(guard, 180, -1) == ("FLIP_PENDING" if restart else "FLIP_FLATTEN")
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
    """NVDA has earned an add. In the same scan the early cut sells AMD, above its stop.

    A tick is 100 ms on the supervisor's own clock, and nothing else moves its cooldowns.
    """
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

    clock = {"now": execution.time.monotonic()}
    seen: dict[str, float] = {}
    refused: list[float] = []
    quoted: list[float] = []
    check = execution._pyramid_in_memory_preflight_reason

    def checked(*args: Any, **kwargs: Any) -> tuple[str | None, dict[str, Any]]:
        reason, details = check(*args, **kwargs)
        if reason == "PYRAMID_REGIME_UNKNOWN":
            refused.append(clock["now"])
        return reason, details

    def prints(ctx: SimpleNamespace) -> None:
        clock["now"] += 0.1
        if refused and "known" not in seen:  # the regime is known 100 ms after the refusal
            seen["known"] = clock["now"]
            path.write_text(json.dumps(document(field=True)), encoding="utf-8")
        for symbol, price in (("NVDA", "105"), ("AMD", "99.10")):
            if sim.inspect_position(symbol) is not None:
                sim.set_price(symbol, price)
                ctx.sip.deliver(symbol, price)
        if tiers._position_qty(sim, "NVDA") > 500:
            seen.setdefault("added", clock["now"])
        for guard in ctx.guards.values():
            if field is None:  # as for a position adopted after this scan was applied
                guard.regime_flip_unknown = None
            # The driver's own account refresh leaves this out on the live unit.
            guard.lane.margin_snapshot = execution.conviction.extract_broker_margin_snapshot(
                guard.lane.trading_client.get_account()
            )

    def quote(request: Any) -> dict[str, Any]:
        asked = request.symbol_or_symbols
        if asked == "NVDA":  # the lookup that prices an add
            quoted.append(clock["now"])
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
        ticks=40,
        script=dict.fromkeys(range(2, 40), prints),
        scan_doc=document(field),
        data_client=SimpleNamespace(get_stock_latest_quote=quote),
        constants={
            "GUARD_REST_POLL_SECS": 0.0,
            "GUARD_PRICE_REST_FALLBACK_SECS": 3600.0,
            "_minute_of_day_et": lambda _now: 11 * 60,
            "_pyramid_in_memory_preflight_reason": checked,
            "time": SimpleNamespace(**vars(execution.time) | {"monotonic": lambda: clock["now"]}),
        },
    )
    known = field in ("missing", True)
    assert run.status["tick_admission_skips"].get("PYRAMID_REGIME_UNKNOWN", 0) == len(refused)
    assert len(refused) == int(not known)
    if not known:
        # The refusal asked for no quote. The known scan came inside its cooldown of one second,
        # and the add went out when that had run out by itself.
        assert seen["known"] - refused[0] == pytest.approx(0.1)
        assert min(quoted) - refused[0] == pytest.approx(1.0, abs=0.11)
    assert seen["added"] == min(quoted)
    sold = [
        (call.payload["type"], call.payload["side"], call.payload["qty"])
        for call in sim.calls("submit_order")
        if call.payload["symbol"] == "AMD" and call.payload["type"] != "stop"
    ]
    assert sold == [("market", "sell", 10.0)] and sim.inspect_position("AMD") is None
    assert tiers._stop_cover_qty(sim, "NVDA") == tiers._position_qty(sim, "NVDA") > 500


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


@_LANES
@pytest.mark.parametrize(
    ("side", "symbol", "counts"),
    [
        (
            "LONG",
            _SYM,
            (
                (1, 2, 3, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 1, 2),
                (1, 2, 3, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 1, 2),
                (1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5),
                (1, 2, 3, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 1, 2),
                (1, 2, 3, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 1, 2),
            ),
        ),
        (
            "SHORT",
            _SYM,
            (
                (0, 0, 0, 0, 1, 2, 3, 4, 0, 0, 0, 1, 0, 0, 1, 0, 0),
                (0, 0, 0, 0, 1, 2, 3, 4, 0, 0, 0, 1, 0, 0, 1, 0, 0),
                (0, 0, 0, 0, 1, 2, 3, 4, 0, 0, 0, 1, 0, 0, 1, 0, 0),
                (0, 0, 0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 0, 1, 0, 0),
                (1, 2, 3, 0, 1, 2, 3, 4, 5, 0, 0, 1, 0, 1, 2, 3, 4),
            ),
        ),
        (
            "LONG",
            "SQQQ",
            (
                (0, 0, 0, 0, 1, 2, 3, 4, 0, 0, 0, 1, 0, 0, 1, 0, 0),
                (0, 0, 0, 0, 1, 2, 3, 4, 0, 0, 0, 1, 0, 0, 1, 0, 0),
                (0, 0, 0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 0, 1, 0, 0),
                (0, 0, 0, 0, 1, 2, 3, 4, 0, 0, 0, 1, 0, 0, 1, 0, 0),
                (0, 0, 0, 0, 1, 2, 3, 4, 0, 0, 0, 1, 0, 0, 1, 0, 0),
            ),
        ),
    ],
    ids=["long", "short", "inverse"],
)
def test_known_regime_decides_as_before(
    tmp_path: Path, funded: bool, side: str, symbol: str, counts: tuple[tuple[int, ...], ...]
) -> None:
    """The counts after each scan, one line a row, as 8e0ed04b decided them."""
    _, _, guard = _position(tmp_path, side, funded=funded, symbol=symbol)
    for block, (fields, expected) in enumerate(zip(_KNOWN_ROWS, counts, strict=True)):
        for index, (regime, count) in enumerate(zip(_KNOWN_SCANS, expected, strict=True)):
            # The row is missing in every sixth scan.
            row = _row(side, **fields) if fields and index % 6 != 5 else None
            _scan(guard, 5000 * block + 95 * index, regime, row)
            assert _flip(guard)[::2] == (count, count >= (3 if funded else 1)), (fields, index)
            assert guard.adverse_macro_regime == regime
        _scan(guard, 5000 * block + 4000, 0)


@_LANES
@pytest.mark.parametrize("confirmed", [False, True], ids=["unconfirmed", "confirmed"])
def test_crash_under_the_supervisor(tmp_path: Path, funded: bool, confirmed: bool) -> None:
    """Three crash scans over three minutes and no print. Unconfirmed, no program counts them."""
    sims: Any = ladder._resting_sims("RTH")
    sim = tiers._live_sim(session="RTH", auto_fill=False) if funded else sims[ladder._ACCOUNT]
    sim.open_position("AMD", 10, "100.00")
    path = tmp_path / "manifests" / tiers._SCAN_MANIFEST
    start = datetime.now(UTC) - timedelta(seconds=200)
    crash = {"regime": -1, "crash_detected": True, "regime_known": confirmed}
    seen: list[tuple[int, bool, int | None]] = []
    ledger: list[tuple[object, ...]] = []

    def document(second: int, macro: dict[str, Any]) -> dict[str, Any]:
        at = (start + timedelta(seconds=second)).isoformat()
        return {"generated_at_utc": at, "macro_regime": macro, "entries": []}

    def play(index: int) -> Callable[[SimpleNamespace], None]:
        def step(ctx: SimpleNamespace) -> None:
            guard = ctx.guards["AMD"]
            if index:
                flip = (guard.regime_flip_generations, guard.regime_flip_flatten)
                seen.append((*flip, guard.adverse_macro_regime))
            if index < 3:
                path.write_text(json.dumps(document(10 + 90 * index, crash)))
                return
            with pf.open_bounded_duckdb(guard.lane.duckdb_path, read_only=True) as db:
                ledger.extend(
                    db.execute(
                        "SELECT exit_triggered,"
                        "json_extract_string(reconcile_reverse_state,'$.regime_flip_flatten') "
                        "FROM paper_entry_decisions"
                    ).fetchall()
                )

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
            "GUARD_REST_POLL_SECS": 3600.0,
            "GUARD_PRICE_REST_FALLBACK_SECS": 3600.0,
            "_minute_of_day_et": lambda _now: 11 * 60,
        },
    )
    if not confirmed:
        assert seen == [(0, False, 0)] * 3 and ledger == [(False, None)]
        return
    # LIVE waits for three scans over 180 s. The ledger has the armed exit before any print.
    assert seen == [(count, not funded or count == 3, -1) for count in (1, 2, 3)]
    assert ledger == [(False, "true")]


def test_older_scan_under_the_supervisor(tmp_path: Path) -> None:
    """The file goes back to older scans that are still young enough to be read."""
    sims = ladder._resting_sims("RTH")
    sims[ladder._ACCOUNT].open_position("AMD", 10, "50.00")
    path = tmp_path / "manifests" / tiers._SCAN_MANIFEST
    now = datetime.now(UTC)
    # Age of the scan, its regime, if that is known, the count and exit it leaves, and whether
    # the guard then stands in an unknown stretch.
    steps = [
        (20, -1, True, (1, True, False)),
        (80, -1, False, (1, True, False)),
        (15, -1, False, (1, True, True)),
        (80, 0, True, (1, True, True)),
        (10, 0, True, (0, False, False)),
    ]
    seen = []

    def document(age: int, regime: int, known: bool) -> str:
        at = (now - timedelta(seconds=age)).isoformat()
        macro = {"regime": regime, "regime_known": known}
        return json.dumps({"generated_at_utc": at, "macro_regime": macro, "entries": []})

    def play(index: int) -> Callable[[SimpleNamespace], None]:
        def step(ctx: SimpleNamespace) -> None:
            if index:
                guard = ctx.guards["AMD"]
                flip = (guard.regime_flip_generations, guard.regime_flip_flatten)
                seen.append((*flip, guard.regime_flip_unknown is not None))
            if index < len(steps):
                path.write_text(document(*steps[index][:3]), encoding="utf-8")

        return step

    tiers._run_p3_supervisor(
        tmp_path,
        sims,
        session="RTH",
        ticks=4 * len(steps) + 6,
        script={4 + 4 * index: play(index) for index in range(len(steps) + 1)},
        cadence=3600.0,
        scan_doc=json.loads(document(30, 0, known=True)),
        constants={"GUARD_REST_POLL_SECS": 3600.0, "GUARD_PRICE_REST_FALLBACK_SECS": 3600.0},
    )
    assert seen == [state for *_, state in steps]
