import ast
import json
import subprocess
import sys
from copy import copy
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace

import pytest
from alpaca.common.exceptions import APIError
from alpaca.data.enums import DataFeed
from alpaca.trading.enums import AssetClass, OrderSide, TimeInForce
from alpaca.trading.requests import LimitOrderRequest, MarketOrderRequest
from tests import test_live_tiers as tiers

from tier0_sota.live import execution
from tier0_sota.live import paper_farm as pf

SCANNER = pf.MICRO_LIVE_ORIGIN_PREFIX + "TREND_ALIGNED_LONG"


def _holding(tmp_path, *, price="100", side="LONG", session="RTH"):
    sim = tiers._live_sim(session=session, start=datetime(2026, 11, 30, 16, tzinfo=UTC))
    sim.set_price("NVDA", price)
    sim.open_position("NVDA", 1 if side == "LONG" else -1, price)
    farm, lane = tiers._live_farm(tmp_path, sim)
    return sim, farm, lane


def _scanner_row(lane, *, side="LONG", initial=98, active=None):
    with pf.open_bounded_duckdb(lane.duckdb_path) as db:
        pf._ensure_entry_decisions_table(db)
        db.execute(
            "INSERT INTO paper_entry_decisions (client_order_id, symbol, side, origin, "
            "entry_authority, decision_price, initial_stop, active_stop, natr_pct, session, "
            "entry_qty, decided_at) VALUES ('scanner-parent', 'NVDA', ?, ?, "
            "'OPERATOR_CONFIRMED', 100, ?, ?, 0.03, 'OVERNIGHT', 5, '2026-11-01')",
            [side, SCANNER, initial, active],
        )


def _open_row(
    lane,
    cid,
    *,
    side="LONG",
    origin=SCANNER,
    authority="OPERATOR_CONFIRMED",
    source=None,
    triggered=False,
    decided_at="2026-11-01",
    held=False,
):
    """An open flagged NVDA row at entry 100: initial stop 98, stored stop 99 (SHORT mirrors).

    ``held`` marks it as a row restore held open across a flat (``held_flat_at``)."""
    with pf.open_bounded_duckdb(lane.duckdb_path) as db:
        pf._ensure_entry_decisions_table(db)
        db.execute(
            "INSERT INTO paper_entry_decisions (client_order_id, symbol, side, origin, "
            "entry_authority, decision_price, initial_stop, active_stop, natr_pct, session, "
            "entry_qty, adopted_external, exit_triggered, decided_at) VALUES "
            "(?, 'NVDA', ?, ?, ?, 100, ?, ?, 0.03, 'RTH', 1, true, ?, ?)",
            [cid, side, origin, authority, _mirror(side, "98"), _mirror(side, "99")]
            + [triggered, decided_at],
        )
        if source is not None:
            db.execute(
                "UPDATE paper_entry_decisions SET attribution_source_client_id=? "
                "WHERE client_order_id=?",
                [source, cid],
            )
        if held:
            db.execute(
                "UPDATE paper_entry_decisions SET held_flat_at=current_timestamp "
                "WHERE client_order_id=?",
                [cid],
            )


def _adopt(sim, farm, session="RTH"):
    positions = tiers._broker_positions(sim)
    guards = execution.restore_guards(farm, positions)
    assert not guards
    execution.adopt_unmanaged_broker_positions(farm, guards, positions=positions, session=session)
    tiers._cover(farm, guards, session)
    assert tiers._stop_cover_qty(sim, "NVDA") == 1
    return guards["NVDA"]


def _warm_pass(farm, guards, positions, skipped=None):
    """One running-supervisor rebuild: restore, hand-off and adoption, then stop coverage.

    ``skipped`` receives adoption's skips, as the supervisor's own map does."""
    bound = []
    adopted = execution._restore_and_adopt(
        farm,
        positions,
        guards,
        bind=bound.append,
        skipped={} if skipped is None else skipped,
        session="RTH",
        movers_by_symbol=None,
        calibration_trails=None,
        now_utc=datetime.now(UTC),
    )
    (guards,) = bound
    tiers._cover(farm, guards, "RTH")
    return guards, [guard.client_id for guard in adopted]


def _guard_state(guard):
    return (
        guard.client_id,
        guard.stop,
        int(guard.lock_tier),
        bool(guard.fast_sell_armed),
        bool(guard.triggered),
    )


def _supervisor_start(monkeypatch, live_dir, sim, *, prints=0):
    """Start the live supervisor itself (``run_execution``, RTH) on ``live_dir``'s journal.

    Its start-up rebuild runs, then ``prints`` NVDA prints at 100 reach the guards, then it
    stops. ``started`` is each guard's state right after the start-up stop-coverage pass.
    """
    drive = tiers._SupervisorDrive(DataFeed.SIP, ("NVDA",) * prints)
    passes = []
    cover = execution.ensure_native_protective_stops

    def record_cover(farm, guards, **kwargs):
        actions = cover(farm, guards, **kwargs)
        passes.append((guards, {sym: _guard_state(guard) for sym, guard in guards.items()}))
        return actions

    def build_coordinator(manifest_dir, *, autonomous_opt_in):
        return pf.AlpacaLiveVenueCoordinator(
            manifest_dir,
            trading_client=sim,
            data_client=tiers._FreshQuotes(),
            autonomous_opt_in=autonomous_opt_in,
            market_streams=drive.streams,
        )

    def refresh_accounts(farm, now, _session, **_kwargs):
        # Stand-in for runner.refresh_accounts, which still demands the three paper accounts.
        inventory = {}
        for acct, lane in farm.lanes.items():
            account = lane.trading_client.get_account()
            lane.broker_account_id = str(account.id).strip()
            lane.start_equity = Decimal(str(account.equity))
            inventory[acct] = {p.symbol: p for p in lane.trading_client.get_all_positions()}
        return inventory

    for name, value in (
        ("build_live_venue_coordinator", build_coordinator),
        ("refresh_accounts", refresh_accounts),
        ("wait", drive.wait),
        ("ensure_native_protective_stops", record_cover),
        ("_measure_broker_clock_skew", lambda _broker: None),
    ):
        monkeypatch.setattr(execution, name, value)
    monkeypatch.setattr(
        execution.engine, "classify_us_equity_session_et", tiers._session_classifier("RTH")
    )
    monkeypatch.setattr(execution.runner, "verify_live_environment", lambda: False, raising=False)
    shared_dir = live_dir.parent / "shared"
    shared_dir.mkdir(exist_ok=True)
    execution.run_execution(
        live_dir, venue_profile=tiers.LIVE_TIERED_VENUE_ID, shared_dir=shared_dir
    )
    monkeypatch.setattr(execution, "ensure_native_protective_stops", cover)
    return SimpleNamespace(started=passes[0][1], guards=passes[-1][0])


def test_repro_journal_1(tmp_path):
    sim, farm, lane = _holding(tmp_path, price="150")
    _scanner_row(lane)
    adopted = _adopt(sim, farm)
    assert adopted.client_id == "scanner-parent" and sim.calls("get_order_by_client_id")
    restored = execution.restore_guards(farm, tiers._broker_positions(sim))["NVDA"]

    def parameters(g):
        return g.initial, g.stop, g.natr, g.entered_session, g.entry_origin, g.entry_authority

    assert parameters(restored) == parameters(adopted)
    assert (restored.entry_origin, restored.entry_authority) == (SCANNER, "OPERATOR_CONFIRMED")
    with pf.open_bounded_duckdb(lane.duckdb_path, read_only=True) as db:
        assert db.execute(
            "SELECT entry_qty, decision_price FROM paper_entry_decisions WHERE client_order_id=?",
            [adopted.client_id],
        ).fetchone() == (1, 100)


@pytest.mark.parametrize("alias_exists", [True, False])
def test_repro_journal_2(tmp_path, alias_exists):
    sim, farm, lane = _holding(tmp_path)
    owner_id = _adopt(sim, farm).client_id if alias_exists else None
    _scanner_row(lane)
    with pf.open_bounded_duckdb(lane.duckdb_path) as db:
        db.execute(
            "INSERT INTO paper_entry_decisions (client_order_id, symbol, side, origin, "
            "entry_authority, adopted_external, decided_at, closed_at, close_cause) "
            "VALUES ('adopted-earlier', 'NVDA', 'LONG', 'ADOPTED_EXTERNAL_POSITION', "
            "'OWNER_ADOPTED', true, '2026-11-10', '2026-11-11', 'NATIVE_STOP_OR_EXTERNAL_CLOSE')"
        )
    guards = execution.restore_guards(farm, tiers._broker_positions(sim))
    execution.adopt_unmanaged_broker_positions(farm, guards, session="RTH")
    guard = guards["NVDA"]
    assert guard.client_id == owner_id if alias_exists else guard.client_id.startswith("adopted-")
    assert (guard.entry_origin, guard.entry_authority) == (
        "ADOPTED_EXTERNAL_POSITION",
        "OWNER_LINEAGE",
    )
    with pf.open_bounded_duckdb(lane.duckdb_path, read_only=True) as db:
        assert db.execute(
            "SELECT origin, entry_authority FROM paper_entry_decisions WHERE client_order_id=?",
            [guard.client_id],
        ).fetchone() == ("ADOPTED_EXTERNAL_POSITION", "OWNER_ADOPTED")
    assert tiers._stop_cover_qty(sim, "NVDA") == 1


def test_ambiguous_alias_repair_is_visible_and_idempotent(tmp_path, caplog):
    sim, farm, lane = _holding(tmp_path)
    alias = _adopt(sim, farm).client_id
    _scanner_row(lane)
    # A later refusal did not open a lifecycle.
    with pf.open_bounded_duckdb(lane.duckdb_path) as db:
        db.execute(
            "INSERT INTO paper_entry_decisions (client_order_id, symbol, side, decided_at, "
            "closed_at, close_cause) VALUES ('refused', 'NVDA', 'LONG', '2026-11-10', "
            "'2026-11-10', 'ENTRY_REJECTED_HTTP_422')"
        )
    for _ in range(2):
        guards = execution.restore_guards(farm, tiers._broker_positions(sim))
        assert (guards["NVDA"].client_id, guards["NVDA"].entry_authority) == (
            alias,
            "OPERATOR_CONFIRMED",
        )
        assert tiers._cover(farm, guards, "RTH") == []
        assert len(tiers._resting_stops(sim, "NVDA")) == tiers._stop_cover_qty(sim, "NVDA") == 1
        with pf.open_bounded_duckdb(lane.duckdb_path, read_only=True) as db:
            assert db.execute(
                "SELECT prior_origin, prior_entry_authority, attribution_source_client_id "
                "FROM paper_entry_decisions WHERE client_order_id=?",
                [alias],
            ).fetchone() == ("ADOPTED_EXTERNAL_POSITION", "OWNER_ADOPTED", "scanner-parent")
    warnings = [
        r.getMessage()
        for r in caplog.records
        if r.levelname == "WARNING" and alias in r.getMessage()
    ]
    assert len(warnings) == 1
    assert all(
        value in warnings[0]
        for value in (
            "scanner-parent",
            "ADOPTED_EXTERNAL_POSITION",
            "OWNER_ADOPTED",
            SCANNER,
            "OPERATOR_CONFIRMED",
        )
    )


@pytest.mark.parametrize("side", ["LONG", "SHORT"])
@pytest.mark.parametrize("previously_adopted", [False, True], ids=["first", "flagged"])
@pytest.mark.parametrize(
    "case", ["tighter", "initial_only", "looser", "at_market", "through_market"]
)
def test_adoption_builds_a_retained_row_at_its_own_stop_and_resets_it(
    tmp_path, side, previously_adopted, case
):
    """Adoption takes only identity from a row: no stop, no trigger, flagged row or not."""
    sim, farm, lane = _holding(tmp_path, side=side)
    sign = 1 if side == "LONG" else -1
    offset = {
        "tighter": "0.05",
        "initial_only": "0.05",
        "looser": "8",
        "at_market": "0",
        "through_market": "-1",
    }[case]
    journal_stop = Decimal(100) - sign * Decimal(offset)
    _scanner_row(
        lane,
        side=side,
        initial=journal_stop if case == "initial_only" else 100 - sign * 2,
        active=None if case == "initial_only" else journal_stop,
    )
    with pf.open_bounded_duckdb(lane.duckdb_path) as db:
        db.execute(
            "UPDATE paper_entry_decisions SET adopted_external=?, exit_triggered=true, "
            "decision_price=120",
            [previously_adopted],
        )
    positions = tiers._broker_positions(sim)
    if not previously_adopted:
        assert not execution.restore_guards(farm, positions)
    (guard,) = execution.adopt_unmanaged_broker_positions(
        farm, {}, positions=positions, session="RTH"
    )
    assert guard.client_id == "scanner-parent"
    expected = guard.initial
    assert sign * (Decimal(100) - expected) > Decimal("0.06")
    assert (guard.stop, guard.lock_tier, guard.fast_sell_armed) == (expected, 0, False)
    (stop,) = tiers._resting_stops(sim, "NVDA")
    assert Decimal(str(stop.stop_price)) == expected
    with pf.open_bounded_duckdb(lane.duckdb_path, read_only=True) as db:
        assert db.execute(
            "SELECT active_stop, exit_triggered FROM paper_entry_decisions"
        ).fetchone() == (expected, False)
    # Inside the row's old tighter stop, far clear of the harness's own.
    price = Decimal(100) - sign * Decimal("0.06")
    sim.set_price("NVDA", price)
    tiers._tick(guard, price, "RTH")
    assert not guard.triggered and abs(tiers._position_qty(sim, "NVDA")) == 1


@pytest.mark.parametrize("side", ["LONG", "SHORT"])
@pytest.mark.parametrize("previously_adopted", [False, True], ids=["first", "flagged"])
@pytest.mark.parametrize("stale_active", [None, "120"], ids=["null_active", "stale_active"])
def test_adoption_cold_restore_round_trips_every_journal_guard_field(
    tmp_path, monkeypatch, side, previously_adopted, stale_active
):
    def px(price):  # LONG prices; SHORT mirrors them about the entry (150)
        return Decimal(price) if side == "LONG" else Decimal(300) - Decimal(price)

    sim, farm, lane = _holding(tmp_path, price="150", side=side)
    sim.set_price("NVDA", px("145"))  # under water: adoption anchors the stop here
    # The previous lifecycle's stops, both looser than adoption's.
    _scanner_row(
        lane,
        side=side,
        initial=px("98"),
        active=None if stale_active is None else px(stale_active),
    )
    # The previous lifecycle's reverse state: restore applies it to the guard built from the row.
    stale_reverse = json.dumps(
        {
            "reconcile_reverse_decision": {"reverse_route": "DIRECT_SHORT_ETB"},
            "reverse_candidate": {"reverse_symbol": "NVDA", "reverse_side": "SHORT"},
            "reverse_flatten": True,
            "peak_reverse_armed": True,
            "reconcile_context": {"reconcile_level_px": 160.0},
        }
    )
    with pf.open_bounded_duckdb(lane.duckdb_path) as db:
        db.execute(
            "UPDATE paper_entry_decisions SET exit_triggered=true, adoption_anchor_price=90, "
            "macro_regime=-1, reconcile_reverse_state=?, adopted_external=?",
            [stale_reverse, previously_adopted],
        )
    positions = tiers._broker_positions(sim)
    guards = {}
    if not previously_adopted:
        # A flagged row is restored raw on a cold start; this one goes to adoption.
        guards = execution.restore_guards(farm, positions)
        assert not guards
    execution.adopt_unmanaged_broker_positions(farm, guards, positions=positions, session="RTH")
    adopted = guards["NVDA"]
    # Read before any guard save can rewrite the columns.
    with pf.open_bounded_duckdb(lane.duckdb_path, read_only=True) as db:
        assert db.execute(
            "SELECT initial_stop, active_stop, exit_triggered, reconcile_reverse_state "
            "FROM paper_entry_decisions"
        ).fetchone() == (adopted.initial, adopted.stop, False, None)
    tiers._cover(farm, guards, "RTH")
    assert tiers._stop_cover_qty(sim, "NVDA") == 1
    decide = execution._live_restore_decisions
    columns = []

    def record_columns(*args):
        # Restore has closed the ledger by now (its pair lookups ask the broker).
        query = args[1]
        with pf.open_bounded_duckdb(lane.duckdb_path, read_only=True) as db:
            description = db.execute(query + " LIMIT 0").description
        columns.extend(col[0].lower().replace(" ", "") for col in description)
        return decide(*args)

    monkeypatch.setattr(execution, "_live_restore_decisions", record_columns)
    restored = execution.restore_guards(farm, tiers._broker_positions(sim))["NVDA"]
    fields = {
        "client_order_id": ("client_id",),
        "lifecycle_id": ("lifecycle_id",),
        "symbol": ("symbol",),
        "side": ("side",),
        "initial_stop": ("initial",),
        "coalesce(active_stop,initial_stop)": ("stop",),
        "natr_pct": ("natr",),
        "session": ("entered_session",),
        "exit_triggered": ("triggered",),
        "origin": ("entry_origin",),
        "adoption_anchor_price": ("adoption_anchor_price",),
        "entry_authority": ("entry_authority",),
        "adopted_external": ("adopted_external", "_synthetic_parent"),
        "strategy_assignment": ("strategy_assignment",),  # Paper-only. Both live guards have None.
        "reconcile_reverse_state": (
            "reconcile_reverse_decision",
            "reverse_candidate",
            "reconcile_context",
            "reverse_flatten",
            "peak_reverse_armed",
        ),
    }
    exemptions = {
        "macro_regime",  # Restore reads scanner context. Adoption has no regime input.
        "attribution_source_client_id",  # Selects the flat-settlement path, never a Guard field.
        "held_flat_at",  # Selects the hand-off of a row held across a flat, never a Guard field.
        "leg_anchor_order_id",  # Broker fill-continuity watermark, never a Guard field.
        "entry_qty",  # Legacy continuity check input, never a Guard field.
        "leg_entry_price",  # Per-lifecycle broker entry cost watermark for continuity checks.
    }

    def journal_fields(guard):
        return {
            column: tuple(getattr(guard, attr) for attr in attrs)
            for column, attrs in fields.items()
        }

    cold_fields = journal_fields(restored)
    assert adopted.adoption_anchor_price == px("145") and not adopted.triggered
    assert (adopted.macro_regime, restored.macro_regime) == (None, -1)
    before = tuple(len(sim.calls(op)) for op in ("cancel_order_by_id", "submit_order"))
    (original_stop,) = tiers._resting_stops(sim, "NVDA")
    for _ in range(3):
        tiers._tick(restored, px("145"), "RTH")
    assert abs(tiers._position_qty(sim, "NVDA")) == 1
    assert [s.id for s in tiers._resting_stops(sim, "NVDA")] == [original_stop.id]
    assert tuple(len(sim.calls(op)) for op in ("cancel_order_by_id", "submit_order")) == before
    assert cold_fields == journal_fields(adopted)
    assert set(columns) == set(fields) | exemptions
    with pf.open_bounded_duckdb(lane.duckdb_path, read_only=True) as db:
        assert db.execute(
            "SELECT entry_qty, exit_triggered FROM paper_entry_decisions"
        ).fetchone() == (1, False)


def _repaired_pair(sim, farm, lane):
    alias = _adopt(sim, farm).client_id
    _scanner_row(lane)
    guard = execution.restore_guards(farm, tiers._broker_positions(sim))["NVDA"]
    assert (guard.client_id, guard.entry_authority) == (alias, "OPERATOR_CONFIRMED")
    return guard


@pytest.mark.parametrize("new_alias", [False, True])
def test_closed_repaired_alias_does_not_spend_its_source(tmp_path, new_alias):
    sim, farm, lane = _holding(tmp_path)
    alias = _repaired_pair(sim, farm, lane)
    # Simulate a legacy ledger state where the repaired alias row closed while its source
    # remained open (live _end_lifecycle_when_flat refuses uncorroborated flat closure).
    with pf.open_bounded_duckdb(lane.duckdb_path) as db:
        db.execute(
            "UPDATE paper_entry_decisions SET closed_at=current_timestamp, "
            "close_cause='NATIVE_STOP_OR_EXTERNAL_CLOSE' WHERE client_order_id=?",
            [alias.client_id],
        )
    assert tiers._open_ledger_rows(lane) == 1
    if new_alias:
        with pf.open_bounded_duckdb(lane.duckdb_path) as db:
            db.execute(
                "INSERT INTO paper_entry_decisions (client_order_id, symbol, side, origin, "
                "entry_authority, adopted_external, initial_stop, natr_pct, session) VALUES "
                "('adopted-next', 'NVDA', 'LONG', 'ADOPTED_EXTERNAL_POSITION', 'OWNER_ADOPTED', "
                "true, 98, 0.015, 'RTH')"
            )
    guards = execution.restore_guards(farm, tiers._broker_positions(sim))
    execution.adopt_unmanaged_broker_positions(farm, guards, session="RTH")
    guard = guards["NVDA"]
    assert (guard.client_id, guard.entry_origin, guard.entry_authority) == (
        "adopted-next" if new_alias else "scanner-parent",
        SCANNER,
        "OPERATOR_CONFIRMED",
    )
    assert tiers._stop_cover_qty(sim, "NVDA") == 1


@pytest.mark.parametrize("orders", ["readable", "stop_resting", "unreadable"])
def test_truly_flat_pair_closed_by_its_guard_settles_the_source(tmp_path, monkeypatch, orders):
    sim, farm, lane = _holding(tmp_path)
    alias = _repaired_pair(sim, farm, lane)
    listed = execution._read_open_orders(sim)
    assert listed is not None and execution._has_working_exit_stop(listed, "NVDA", "LONG")
    # A real flat, seen first by the alias guard: it closes its own row only.
    sim.close_all_positions(cancel_orders=True)
    alias._end_lifecycle_when_flat()
    assert tiers._open_ledger_rows(lane) == 1
    if orders == "stop_resting":
        monkeypatch.setattr(execution, "_read_open_orders", lambda _broker: listed)
    elif orders == "unreadable":
        monkeypatch.setattr(execution, "_read_open_orders", lambda _broker: None)
    guards = execution.restore_guards(
        farm, tiers._broker_positions(sim), existing_guards={"NVDA": alias}
    )
    assert guards == {}
    if orders != "readable":
        # A listed working stop, or an unknown list, may still protect a held share.
        assert tiers._open_ledger_rows(lane) == 1
        return
    assert tiers._open_ledger_rows(lane) == 0
    # The owner reopens the same side by hand: an owner lifecycle, not the scanner's row.
    sim.open_position("NVDA", 1, "100")
    positions = tiers._broker_positions(sim)
    readopt = {}
    guards = execution.restore_guards(farm, positions, existing_guards=guards, readopt=readopt)
    execution.adopt_unmanaged_broker_positions(
        farm, guards, positions=positions, session="RTH", readopt=readopt
    )
    guard = guards["NVDA"]
    assert guard.client_id.startswith("adopted-") and guard.client_id != alias.client_id
    assert (guard.entry_origin, guard.entry_authority) == (
        "ADOPTED_EXTERNAL_POSITION",
        "OWNER_LINEAGE",
    )
    assert tiers._stop_cover_qty(sim, "NVDA") == 1


def test_repaired_pair_survives_missing_reading_and_closes_together_when_flat(tmp_path):
    sim, farm, lane = _holding(tmp_path)
    alias = _repaired_pair(sim, farm, lane)
    guards = execution.restore_guards(farm, {lane.account: {}}, existing_guards={"NVDA": alias})
    assert guards == {"NVDA": alias} and tiers._open_ledger_rows(lane) == 2
    # The hold marked the pair: the next pass hands the alias to adoption, which rebinds it at
    # its own stop with the source's attribution (main closed its alias and adopts afresh).
    guards, adopted = _warm_pass(farm, guards, tiers._broker_positions(sim))
    assert adopted == [alias.client_id]
    guard = guards["NVDA"]
    assert (guard.client_id, guard.entry_origin, guard.entry_authority) == (
        alias.client_id,
        SCANNER,
        "OPERATOR_CONFIRMED",
    )
    assert tiers._stop_cover_qty(sim, "NVDA") == 1
    sim.close_all_positions(cancel_orders=True)
    assert execution.restore_guards(farm, tiers._broker_positions(sim)) == {}
    assert tiers._open_ledger_rows(lane) == 0


def test_second_reattribution_keeps_first_prior_values(tmp_path):
    sim, farm, lane = _holding(tmp_path)
    alias = _repaired_pair(sim, farm, lane)
    with pf.open_bounded_duckdb(lane.duckdb_path) as db:
        db.execute(
            "INSERT INTO paper_entry_decisions (client_order_id, symbol, side, origin, "
            "entry_authority, decided_at) VALUES ('new-source', 'NVDA', 'LONG', "
            "'RAPID_REENTRY', 'AUTONOMOUS', '2026-11-15')"
        )
    guard = execution.restore_guards(farm, tiers._broker_positions(sim))["NVDA"]
    assert (guard.client_id, guard.entry_origin, guard.entry_authority) == (
        alias.client_id,
        "RAPID_REENTRY",
        "AUTONOMOUS",
    )
    with pf.open_bounded_duckdb(lane.duckdb_path, read_only=True) as db:
        assert db.execute(
            "SELECT prior_origin, prior_entry_authority, attribution_source_client_id "
            "FROM paper_entry_decisions WHERE client_order_id=?",
            [alias.client_id],
        ).fetchone() == ("ADOPTED_EXTERNAL_POSITION", "OWNER_ADOPTED", "new-source")


def test_retained_row_survives_missing_position_with_resting_stop(tmp_path):
    sim, farm, lane = _holding(tmp_path)
    _scanner_row(lane)
    guard = _adopt(sim, farm)
    guards = execution.restore_guards(farm, {lane.account: {}}, existing_guards={"NVDA": guard})
    assert guards == {"NVDA": guard}
    assert tiers._open_ledger_rows(lane) == 1
    # The hold marked the row: the next pass hands it to adoption, which rebinds it at its own
    # stop (main closed its alias on that reading and adopts afresh).
    guards, adopted = _warm_pass(farm, guards, tiers._broker_positions(sim))
    assert adopted == ["scanner-parent"]
    assert (guards["NVDA"].client_id, guards["NVDA"].entry_authority) == (
        "scanner-parent",
        "OPERATOR_CONFIRMED",
    )
    assert tiers._stop_cover_qty(sim, "NVDA") == 1
    sim.close_all_positions(cancel_orders=True)
    assert execution.restore_guards(farm, tiers._broker_positions(sim)) == {}
    assert tiers._open_ledger_rows(lane) == 0


def test_failed_order_read_for_another_row_cannot_confirm_retained_row_flat(tmp_path, monkeypatch):
    sim, farm, lane = _holding(tmp_path)
    sim.open_position("AMD", 1, "100")
    positions = tiers._broker_positions(sim)[lane.account]
    partial = {lane.account: {"AMD": positions["AMD"]}}
    execution.adopt_unmanaged_broker_positions(farm, {}, positions=partial, session="RTH")
    _scanner_row(lane)
    execution.adopt_unmanaged_broker_positions(
        farm, {}, positions={lane.account: {"NVDA": positions["NVDA"]}}, session="RTH"
    )
    # Read the other guard first. Its unavailable order inventory cannot establish a flat.
    decide = execution._live_restore_decisions
    monkeypatch.setattr(
        execution,
        "_live_restore_decisions",
        lambda *args: sorted(decide(*args), key=lambda row: row[1]),
    )
    monkeypatch.setattr(execution, "_read_open_orders", lambda _: None)
    assert set(execution.restore_guards(farm, partial)) == {"AMD"}
    assert tiers._open_ledger_rows(lane) == 2


@pytest.mark.parametrize("side", ["LONG", "SHORT"])
@pytest.mark.parametrize(
    ("triggered", "stale_stop"), [(True, "99"), (False, "100.5")], ids=["triggered", "stale_stop"]
)
def test_row_held_open_across_a_real_flat_is_not_rebuilt_for_the_next_position(
    tmp_path, monkeypatch, side, triggered, stale_stop
):
    sim, farm, lane = _holding(tmp_path, side=side)
    _scanner_row(lane, side=side)
    _adopt(sim, farm)
    # The previous lifecycle's state: a trigger, or a stop the rebuy price is through.
    with pf.open_bounded_duckdb(lane.duckdb_path) as db:
        db.execute(
            "UPDATE paper_entry_decisions SET exit_triggered=?, active_stop=?",
            [triggered, _mirror(side, stale_stop)],
        )
    guards = execution.restore_guards(farm, tiers._broker_positions(sim))
    assert guards["NVDA"].client_id == "scanner-parent"
    # A real flat, read while the order list is unreadable: the row is held open, no guard.
    sim.close_all_positions(cancel_orders=True)
    read = execution._read_open_orders
    monkeypatch.setattr(execution, "_read_open_orders", lambda _broker: None)
    guards = execution.restore_guards(farm, tiers._broker_positions(sim), existing_guards=guards)
    assert guards == {} and tiers._open_ledger_rows(lane) == 1
    monkeypatch.setattr(execution, "_read_open_orders", read)
    # The owner buys the same side by hand before any other pass.
    sim.open_position("NVDA", 1 if side == "LONG" else -1, "100")
    positions = tiers._broker_positions(sim)
    guards = execution.restore_guards(farm, positions, existing_guards=guards)
    execution.adopt_unmanaged_broker_positions(farm, guards, positions=positions, session="RTH")
    guard = guards["NVDA"]
    for _ in range(3):
        tiers._tick(guard, "100", "RTH")
    assert abs(tiers._position_qty(sim, "NVDA")) == 1
    assert tiers._stop_cover_qty(sim, "NVDA") == 1
    assert guard.client_id == "scanner-parent" and not guard.triggered
    assert (Decimal(100) - guard.stop) * (1 if side == "LONG" else -1) > 0


def test_held_repaired_pair_rebinds_its_alias_after_a_drop_without_a_reset_loop(
    tmp_path, monkeypatch
):
    sim, farm, lane = _holding(tmp_path)
    alias = _repaired_pair(sim, farm, lane)
    read = execution._read_open_orders
    monkeypatch.setattr(execution, "_read_open_orders", lambda _broker: None)
    guards = execution.restore_guards(farm, {lane.account: {}}, existing_guards={"NVDA": alias})
    assert guards == {"NVDA": alias} and tiers._open_ledger_rows(lane) == 2
    monkeypatch.setattr(execution, "_read_open_orders", read)
    positions = tiers._broker_positions(sim)
    sent = len(sim.calls("submit_order"))

    def state(guard):
        return (
            guard.client_id,
            guard.entry_origin,
            guard.entry_authority,
            guard.stop,
            guard.initial,
            guard.triggered,
            guard.lock_tier,
        )

    passes = []
    for _ in range(3):
        # The supervisor's own rebuild: warm restore, hand-off, adoption.
        bound = []
        adopted = execution._restore_and_adopt(
            farm,
            positions,
            guards,
            bind=bound.append,
            skipped={},
            session="RTH",
            movers_by_symbol=None,
            calibration_trails=None,
            now_utc=datetime.now(UTC),
        )
        (guards,) = bound
        tiers._cover(farm, guards, "RTH")
        passes.append(([g.client_id for g in adopted], state(guards["NVDA"])))
    # The first pass hands the alias over and adoption rebinds it; later passes keep its guard.
    assert [adopted for adopted, _ in passes] == [[alias.client_id], [], []]
    assert [s for _, s in passes] == [state(alias)] * 3
    assert state(alias)[:3] == (alias.client_id, SCANNER, "OPERATOR_CONFIRMED")
    assert tiers._open_ledger_rows(lane) == 2 and tiers._stop_cover_qty(sim, "NVDA") == 1
    assert len(sim.calls("submit_order")) == sent


def _open_marks(lane):
    """``client_order_id -> held_flat_at is set`` for every open row."""
    with pf.open_bounded_duckdb(lane.duckdb_path, read_only=True) as db:
        return dict(
            db.execute(
                "SELECT client_order_id, held_flat_at IS NOT NULL FROM paper_entry_decisions "
                "WHERE closed_at IS NULL"
            ).fetchall()
        )


def _exit_orders(sim, since=0):
    return [
        str(call.payload.get("client_order_id"))
        for call in sim.calls("submit_order")[since:]
        if str(call.payload.get("client_order_id", "")).startswith("exit-")
    ]


@pytest.mark.parametrize("side", ["LONG", "SHORT"])
@pytest.mark.parametrize("hold", ["unreadable", "stop_listed"])
@pytest.mark.parametrize(
    ("triggered", "stale_stop"), [(True, "99"), (False, "100.5")], ids=["trigger", "stop"]
)
@pytest.mark.parametrize("kind", ["flagged_scanner", "sourced_alias"])
def test_supervisor_start_after_a_flat_hold_adopts_the_owners_rebuy_fresh(
    tmp_path, monkeypatch, kind, triggered, stale_stop, hold, side
):
    """A row is held across a real flat; the supervisor is then down while the owner buys the same
    side by hand. On these events main closed its alias at the flat and adopts the re-buy at its
    own stop, restarted or not. The supervisor's own start does the same: no exit, a fresh stop,
    the owner's shares held. The row keeps its id: the identity crossing is a follow-up."""
    live_dir = tmp_path / "live"
    live_dir.mkdir()
    sim, farm, lane = _holding(live_dir, side=side)
    cid = "scanner-parent" if kind == "flagged_scanner" else "adopted-prior"
    _open_row(lane, cid, side=side, source=None if kind == "flagged_scanner" else "scanner-parent")
    guards = execution.restore_guards(farm, tiers._broker_positions(sim))
    tiers._cover(farm, guards, "RTH")
    listed = execution._read_open_orders(sim)
    assert listed is not None and execution._has_working_exit_stop(listed, "NVDA", side)
    # The lifecycle's last saved state: a trigger, or a trailed stop the re-buy price is through.
    with pf.open_bounded_duckdb(lane.duckdb_path) as db:
        db.execute(
            "UPDATE paper_entry_decisions SET exit_triggered=?, active_stop=?",
            [triggered, _mirror(side, stale_stop)],
        )
    # A real flat, read while the order list is unreadable or still lists the stop.
    sim.close_all_positions(cancel_orders=True)
    read = execution._read_open_orders
    monkeypatch.setattr(
        execution, "_read_open_orders", lambda _broker: None if hold == "unreadable" else listed
    )
    guards, _ = _warm_pass(farm, guards, tiers._broker_positions(sim))
    assert guards == {} and tiers._open_ledger_rows(lane) == 1
    monkeypatch.setattr(execution, "_read_open_orders", read)
    # The supervisor is down while the owner opens the same side by hand.
    owner_qty = 5 if side == "LONG" else -5
    sim.open_position("NVDA", owner_qty, "100")
    sent = len(sim.calls("submit_order"))
    run = _supervisor_start(monkeypatch, live_dir, sim, prints=3)
    fresh = _mirror(side, "98.50")
    assert _exit_orders(sim, sent) == []
    assert tiers._position_qty(sim, "NVDA") == owner_qty
    assert run.started["NVDA"] == (cid, fresh, 0, False, False)
    assert [Decimal(str(s.stop_price)) for s in tiers._resting_stops(sim, "NVDA")] == [fresh]
    assert tiers._stop_cover_qty(sim, "NVDA") == 5
    with pf.open_bounded_duckdb(lane.duckdb_path, read_only=True) as db:
        assert db.execute(
            "SELECT closed_at IS NULL, exit_triggered, active_stop FROM paper_entry_decisions "
            "WHERE client_order_id=?",
            [cid],
        ).fetchone() == (True, False, fresh)


@pytest.mark.parametrize("side", ["LONG", "SHORT"])
@pytest.mark.parametrize("journal", ["trail", "trigger"])
def test_supervisor_start_rebuilds_an_unmarked_lifecycle_from_its_row(
    tmp_path, monkeypatch, side, journal
):
    """The review's cold_journal_trail and cold_journal_trigger rows: when the supervisor starts,
    only the journal carries the trailed stop or the trigger. The row was never held across a
    flat, so it is not marked, and the start rebuilds it from the row as main rebuilds its alias:
    stop 100.36 at lock tier 1 with fast-sell armed, and a saved trigger resumes the exit."""
    live_dir = tmp_path / "live"
    live_dir.mkdir()
    sim = tiers._live_sim(session="RTH", start=datetime(2026, 11, 30, 16, tzinfo=UTC))
    sim.set_price("NVDA", _mirror(side, "100.10"))
    sim.open_position("NVDA", 1 if side == "LONG" else -1, "100")
    farm, lane = tiers._live_farm(live_dir, sim)
    _scanner_row(lane, side=side, initial=_mirror(side, "98"))
    guard = _adopt(sim, farm)
    guards = {"NVDA": guard}
    for px in ("100.60", "101.00", "101.40", "101.80"):
        price = _mirror(side, px)
        sim.set_price("NVDA", price)
        for _ in range(2):
            tiers._tick(guard, price, "RTH")
            sim.advance(2)
        tiers._cover(farm, guards, "RTH")
    trailed = _mirror(side, "100.36")
    assert _guard_state(guard) == ("scanner-parent", trailed, 2, True, False)
    guard.triggered = journal == "trigger"
    guard.save()
    for order in tiers._resting_stops(sim, "NVDA"):
        sim.cancel_order_by_id(order.id)
    sent = len(sim.calls("submit_order"))
    run = _supervisor_start(monkeypatch, live_dir, sim, prints=3 if journal == "trigger" else 0)
    assert run.started["NVDA"] == ("scanner-parent", trailed, 1, True, journal == "trigger")
    if journal == "trigger":
        assert _exit_orders(sim, sent) == ["exit-scanner-parent"]
        assert tiers._position_qty(sim, "NVDA") == 0
    else:
        assert [Decimal(str(s.stop_price)) for s in tiers._resting_stops(sim, "NVDA")] == [trailed]


@pytest.mark.parametrize("how", ["no_qty", "no_prices"])
@pytest.mark.parametrize("state", ["trailed", "mid_exit"])
@pytest.mark.parametrize("side", ["LONG", "SHORT"])
@pytest.mark.parametrize("kind", ["flagged_scanner", "sourced_alias"])
def test_position_unparsable_for_one_pass_keeps_its_lifecycle(tmp_path, kind, side, state, how):
    """One warm pass reads a position the parser rejects, the next reads it again. Nothing was
    flat, so the row is not marked and is rebuilt from its stored state, as main rebuilds its
    alias: the trailed stop that rests and the trigger stay, and the same exits follow."""
    sim, farm, lane = _holding(tmp_path, side=side)
    if kind == "flagged_scanner":
        _scanner_row(lane, side=side, initial=_mirror(side, "98"))
        guard = _adopt(sim, farm)  # binds and flags the 404 scanner row
    else:
        alias = _adopt(sim, farm)  # an older release's own alias, then its 404 source
        _scanner_row(lane, side=side, initial=_mirror(side, "98"))
        guard = execution.restore_guards(farm, tiers._broker_positions(sim))["NVDA"]
        assert (guard.client_id, guard.entry_authority) == (alias.client_id, "OPERATOR_CONFIRMED")
    cid, guards = guard.client_id, {"NVDA": guard}
    if state == "trailed":
        for px in ("100.60", "101.00", "101.40", "101.80"):
            price = _mirror(side, px)
            sim.set_price("NVDA", price)
            for _ in range(2):
                tiers._tick(guard, price, "RTH")
                sim.advance(2)
            tiers._cover(farm, guards, "RTH")
        expected = (cid, _mirror(side, "100.36"), 0, False, False)
    else:
        # Mid-exit: the guard's own exit works, unfilled, and its trigger is saved.
        for stop in tiers._resting_stops(sim, "NVDA"):
            sim.external_cancel(stop.id)
        sim.auto_fill = False
        price = _mirror(side, "98.00")
        sim.set_price("NVDA", price)
        guards, _ = _warm_pass(farm, guards, tiers._broker_positions(sim))
        for _ in range(2):
            tiers._tick(guards["NVDA"], price, "RTH")
        assert _exit_orders(sim) == [f"exit-{cid}"]
        expected = (cid, _mirror(side, "98.50"), 0, False, True)
    (held,) = [p for p in sim.get_all_positions() if p.symbol == "NVDA"]
    fields = ("symbol", "qty", "side", "avg_entry_price", "current_price", "asset_class")
    unparsable = SimpleNamespace(**{name: getattr(held, name, None) for name in fields})
    if how == "no_qty":
        unparsable.qty = None
    else:
        unparsable.avg_entry_price = unparsable.current_price = None
    guards, adopted = _warm_pass(farm, guards, {lane.account: {"NVDA": unparsable}})
    assert (guards, adopted) == ({}, [])
    guards, adopted = _warm_pass(farm, guards, tiers._broker_positions(sim))
    guard = guards["NVDA"]
    assert adopted == [] and _guard_state(guard) == expected
    with pf.open_bounded_duckdb(lane.duckdb_path, read_only=True) as db:
        assert db.execute(
            "SELECT active_stop, exit_triggered FROM paper_entry_decisions WHERE client_order_id=?",
            [cid],
        ).fetchone() == (_mirror(side, "98.50"), state == "mid_exit")
    if state == "trailed":
        resting = [Decimal(str(s.stop_price)) for s in tiers._resting_stops(sim, "NVDA")]
        assert resting == [expected[1]]
        # A pullback to 101.00 gives back the gain: the guard exits, as main's does.
        price = _mirror(side, "101.00")
        sim.set_price("NVDA", price)
        for _ in range(2):
            tiers._tick(guard, price, "RTH")
            sim.advance(2)
        assert guard.triggered and _exit_orders(sim) == [f"exit-{cid}"]
    else:
        # The working exit fills and the lifecycle's own row closes, as main's alias row does.
        sim.auto_fill = True
        price = _mirror(side, "97.90")
        sim.set_price("NVDA", price)
        sim.advance(1)
        for _ in range(2):
            tiers._tick(guard, price, "RTH")
        assert _exit_orders(sim) == [f"exit-{cid}"] and guard.lifecycle_closed
        with pf.open_bounded_duckdb(lane.duckdb_path, read_only=True) as db:
            assert db.execute(
                "SELECT closed_at IS NOT NULL FROM paper_entry_decisions WHERE client_order_id=?",
                [cid],
            ).fetchone() == (True,)
    assert tiers._position_qty(sim, "NVDA") == 0


def test_flat_hold_marks_its_row_once_and_the_rebind_clears_it(tmp_path, monkeypatch):
    sim, farm, lane = _holding(tmp_path)
    _open_row(lane, "scanner-parent")
    guards = execution.restore_guards(farm, tiers._broker_positions(sim))

    def mark():
        with pf.open_bounded_duckdb(lane.duckdb_path, read_only=True) as db:
            row = db.execute(
                "SELECT held_flat_at FROM paper_entry_decisions "
                "WHERE client_order_id='scanner-parent'"
            ).fetchone()
        assert row is not None
        return row[0]

    assert mark() is None
    sim.close_all_positions(cancel_orders=True)
    read = execution._read_open_orders
    monkeypatch.setattr(execution, "_read_open_orders", lambda _broker: None)
    marks = []
    for _ in range(3):
        guards, _ = _warm_pass(farm, guards, tiers._broker_positions(sim))
        marks.append(mark())
    # Set once when the hold first fires; later holds of the same row write nothing.
    assert guards == {} and marks[0] is not None and marks == [marks[0]] * 3
    monkeypatch.setattr(execution, "_read_open_orders", read)
    sim.open_position("NVDA", 1, "100")
    guards, adopted = _warm_pass(farm, guards, tiers._broker_positions(sim))
    assert adopted == ["scanner-parent"] and mark() is None


def test_rebound_held_row_keeps_its_trailed_stop_on_the_next_pass(tmp_path, monkeypatch):
    """Adoption's rebind clears the mark, so the next pass restores the running lifecycle from its
    row and merges the guard; a second hand-off would reset the trailed stop on every pass."""
    sim, farm, lane = _holding(tmp_path)
    _open_row(lane, "scanner-parent")
    guards = execution.restore_guards(farm, tiers._broker_positions(sim))
    sim.close_all_positions(cancel_orders=True)
    read = execution._read_open_orders
    monkeypatch.setattr(execution, "_read_open_orders", lambda _broker: None)
    guards, _ = _warm_pass(farm, guards, tiers._broker_positions(sim))
    monkeypatch.setattr(execution, "_read_open_orders", read)
    sim.open_position("NVDA", 1, "100")
    guards, adopted = _warm_pass(farm, guards, tiers._broker_positions(sim))
    assert adopted == ["scanner-parent"]
    guard = guards["NVDA"]
    for px in ("100.60", "101.00", "101.40", "101.80"):
        sim.set_price("NVDA", px)
        for _ in range(2):
            tiers._tick(guard, px, "RTH")
            sim.advance(2)
        tiers._cover(farm, guards, "RTH")
    trailed = _guard_state(guard)
    assert trailed[1] > Decimal("98.50") and trailed[2] >= 1
    for _ in range(2):
        guards, adopted = _warm_pass(farm, guards, tiers._broker_positions(sim))
        assert adopted == [] and _guard_state(guards["NVDA"]) == trailed


def test_rebind_drops_the_held_lifecycles_staged_reverse(tmp_path, monkeypatch):
    """A reverse the ended lifecycle staged stays on the row the flat hold keeps open. Adoption's
    rebind clears it with the reconcile state, so the new lifecycle's close cannot bring back the
    old lifecycle's reverse: a staged order neither baseline sends."""
    sim, farm, lane = _holding(tmp_path)
    _open_row(lane, "scanner-parent")
    guards = execution.restore_guards(farm, tiers._broker_positions(sim))
    staged = datetime.now(UTC).isoformat()
    guards["NVDA"].save(
        reverse_intent=execution.PendingReverseCandidate(
            source_symbol="NVDA",
            source_side="LONG",
            source_client_id="scanner-parent",
            reverse_symbol="NVDS",
            reverse_side="LONG",
            reverse_origin=pf.MICRO_LIVE_ORIGIN_PREFIX + "INVERSE_HEDGE_NVDS",
            fallback_inverse_symbol="NVDS",
            session="RTH",
            natr_pct=Decimal("0.015"),
            spread_bps=Decimal("2"),
            trigger_px=Decimal("99"),
            armed_at_utc=staged,
            enqueued_at_utc=staged,
            preferred_account=lane.account,
            paper_only=False,
            live_execution_enabled=lane.live_execution_enabled,
            entry_authority="OPERATOR_CONFIRMED",
            journal_account=lane.account,
        )
    )
    # The exit fills: a real flat, read while the order list is unreadable. The row is held.
    sim.close_all_positions(cancel_orders=True)
    read = execution._read_open_orders
    monkeypatch.setattr(execution, "_read_open_orders", lambda _broker: None)
    guards, _ = _warm_pass(farm, guards, tiers._broker_positions(sim))
    monkeypatch.setattr(execution, "_read_open_orders", read)
    # The owner buys back by hand; adoption rebinds the held row to that position.
    sim.open_position("NVDA", 1, "100")
    guards, adopted = _warm_pass(farm, guards, tiers._broker_positions(sim))
    assert adopted == ["scanner-parent"]
    with pf.open_bounded_duckdb(lane.duckdb_path, read_only=True) as db:
        kept = db.execute(
            "SELECT reverse_queue_state IS NOT NULL FROM paper_entry_decisions "
            "WHERE client_order_id='scanner-parent'"
        ).fetchone()
    # The new lifecycle ends within the reverse's lifetime.
    sim.close_all_positions(cancel_orders=True)
    guards, _ = _warm_pass(farm, guards, tiers._broker_positions(sim))
    assert guards == {} and tiers._open_ledger_rows(lane) == 0
    pending = {}
    execution._restore_reverse_queue(farm, pending, now_utc=datetime.now(UTC))
    assert (kept, pending) == ((False,), {})


@pytest.mark.parametrize("held", [True, False], ids=["held_row", "no_row"])
def test_held_row_refuses_a_fresh_same_side_candidate_at_the_open_row_gate(
    tmp_path, monkeypatch, held
):
    """The review's SCN-2 refutation through the real ``handle`` path: while a row is held across
    a flat, a fresh scanner candidate for its symbol and side is refused by the entry journal's
    open-row gate. It returns before the lane's second hold check and records no hold."""
    live_dir = tmp_path / "live" / "manifests"
    live_dir.mkdir(parents=True)
    monkeypatch.setattr(execution, "_read_open_orders", lambda _broker: None)
    if held:
        seed = tiers._live_sim(session="RTH", start=datetime(2026, 11, 30, 16, tzinfo=UTC))
        seed.set_price("NVDA", "100")
        seed.open_position("NVDA", 1, "100")
        farm, lane = tiers._live_farm(live_dir, seed)
        _open_row(lane, "scanner-parent")
        guards = execution.restore_guards(farm, tiers._broker_positions(seed))
        seed.close_all_positions(cancel_orders=True)
        guards, _ = _warm_pass(farm, guards, tiers._broker_positions(seed))
        assert guards == {} and tiers._open_ledger_rows(lane) == 1
    run = tiers._drive_live_supervisor(
        tmp_path, opt_in=True, grant_at_candidate_build=True, live_dir=live_dir
    )
    assert run.hold_site == "before submit" and not run.sim.calls("submit_order")
    if held:
        assert run.hold_checks == ["AUTONOMOUS_ENTRY"] and run.status["entry_holds"] == {}
        assert tiers._open_ledger_rows(run.lane) == 1
    else:
        assert run.hold_checks == ["AUTONOMOUS_ENTRY", "AUTONOMOUS_ENTRY"]
        assert run.status["entry_holds"] == {"NVDA": "HOLD_TIER_NOT_GRANTED"}


def test_cold_and_warm_rebuilds_go_through_the_hand_off_helper():
    """The supervisor's start-up rebuild and both of its running rebuilds call
    ``_restore_and_adopt``, which owns the hand-off between restore and adoption; no other
    supervisor code restores or adopts, and no other code restores warm."""
    tree = ast.parse(Path(execution.__file__).read_text(encoding="utf-8"))
    parents = {child: node for node in ast.walk(tree) for child in ast.iter_child_nodes(node)}

    def owner(node):
        while not isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.Module):
            node = parents[node]
        return getattr(node, "name", None)

    calls = [
        (owner(call), call.func.id, {keyword.arg for keyword in call.keywords})
        for call in ast.walk(tree)
        if isinstance(call, ast.Call) and isinstance(call.func, ast.Name)
    ]
    by_owner = {}
    for caller, name, _ in calls:
        by_owner.setdefault(caller, set()).add(name)
    for caller in ("run_execution", "_reconcile_live_guards", "_reconcile_stop_coverage"):
        assert "_restore_and_adopt" in by_owner[caller]
        assert not by_owner[caller] & {"restore_guards", "adopt_unmanaged_broker_positions"}
    warm = {
        caller
        for caller, name, keywords in calls
        if name == "restore_guards" and "existing_guards" in keywords
    }
    assert warm == {"_restore_and_adopt"}


def test_paper_warm_restore_without_a_guard_still_rebuilds_from_the_row(tmp_path):
    sims = tiers._paper_sims()
    farm = pf.PaperFarmCoordinator(tmp_path, alpaca_clients=sims)
    lane = next(iter(farm.lanes.values()))
    sims[lane.account].open_position("NVDA", 1, "100")
    (adopted,) = execution.adopt_unmanaged_broker_positions(farm, {}, session="RTH")
    positions = {
        acct: {position.symbol: position for position in sim.get_all_positions()}
        for acct, sim in sims.items()
    }
    readopt = {}
    guards = execution.restore_guards(farm, positions, existing_guards={}, readopt=readopt)
    assert readopt == {} and guards["NVDA"].client_id == adopted.client_id
    assert execution.adopt_unmanaged_broker_positions(farm, guards, positions=positions) == []
    assert tiers._open_ledger_rows(lane) == 1


@pytest.mark.parametrize("row", ["retained", "repaired_pair"])
def test_warm_restore_keeps_a_same_id_guard_mid_exit(tmp_path, row):
    sim, farm, lane = _holding(tmp_path)
    if row == "retained":
        _scanner_row(lane)
        guard = _adopt(sim, farm)
    else:
        guard = _repaired_pair(sim, farm, lane)
    guard.triggered = True
    guard.save()
    positions = tiers._broker_positions(sim)
    readopt = {}
    guards = execution.restore_guards(
        farm, positions, existing_guards={"NVDA": guard}, readopt=readopt
    )
    adopted = execution.adopt_unmanaged_broker_positions(
        farm, guards, positions=positions, session="RTH", readopt=readopt
    )
    assert (readopt, adopted) == ({}, [])
    assert guards["NVDA"].client_id == guard.client_id and guards["NVDA"].triggered
    with pf.open_bounded_duckdb(lane.duckdb_path, read_only=True) as db:
        assert db.execute(
            "SELECT exit_triggered FROM paper_entry_decisions WHERE client_order_id=?",
            [guard.client_id],
        ).fetchone() == (True,)


@pytest.mark.parametrize("side", ["LONG", "SHORT"])
def test_warm_restore_keeps_a_hand_opened_adoptions_stored_state(tmp_path, side):
    """A plain adoption row (no recorded source) closes on a flat reading, so its stored stop and
    trigger are those of the lifecycle that still holds the share. A running supervisor without
    its guard rebuilds it from the row, as main does; adoption leaves it alone."""
    sim, farm, lane = _holding(tmp_path, side=side)
    cid = "adopted-alpaca_live1-nvda-0a1b2c3d4e5f"
    _open_row(
        lane,
        cid,
        side=side,
        origin="ADOPTED_EXTERNAL_POSITION",
        authority="OWNER_ADOPTED",
        triggered=True,
    )
    positions = tiers._broker_positions(sim)
    guards = execution.restore_guards(farm, positions, existing_guards={})
    adopted = execution.adopt_unmanaged_broker_positions(
        farm, guards, positions=positions, session="RTH"
    )
    guard = guards["NVDA"]
    assert adopted == []
    assert (guard.client_id, guard.triggered, guard.stop, guard.initial) == (
        cid,
        True,
        _mirror(side, "99"),
        _mirror(side, "98"),
    )
    with pf.open_bounded_duckdb(lane.duckdb_path, read_only=True) as db:
        assert db.execute(
            "SELECT active_stop, exit_triggered FROM paper_entry_decisions"
        ).fetchone() == (_mirror(side, "99"), True)


def _report_as_global_equity(monkeypatch, sim):
    """The broker classes the NVDA position as a global equity, not a US one (adoption declines
    it). The simulator states every position as ``us_equity``, so its position reads are
    rewritten: the supervisor's start, adoption and coverage all read them."""
    read = sim.get_all_positions

    def positions():
        return [
            position.model_copy(update={"asset_class": AssetClass.GLOBAL_EQUITY})
            if position.symbol == "NVDA"
            else position
            for position in read()
        ]

    monkeypatch.setattr(sim, "get_all_positions", positions)


_DECLINE_REASONS = {"not_tradable": "ASSET_NOT_TRADABLE", "not_us_equity": "NOT_US_EQUITY"}


@pytest.mark.parametrize("marked", [True, False], ids=["marked", "unmarked"])
@pytest.mark.parametrize("decline", ["fractional_only", "not_tradable", "not_us_equity"])
@pytest.mark.parametrize("row", ["flagged_scanner", "sourced_alias"])
def test_position_adoption_declines_under_a_hold_eligible_row(
    tmp_path, monkeypatch, row, decline, marked
):
    """Step G. An unmarked row never left a flat behind: restore rebuilds it from its stored state
    whether or not adoption would take the position, as main rebuilds its alias. A marked row's
    stored state may be an ended lifecycle's, and main closed its alias at that flat: restore
    leaves the position to adoption, which declines it and records the skip. No guard, and the
    mark stays, as main leaves the position. A fractional-only position under a marked row is
    still rebuilt from the row: that guard has no whole share to sell."""
    sim = tiers._live_sim(session="RTH", start=datetime(2026, 11, 30, 16, tzinfo=UTC))
    sim.set_price("NVDA", "100")
    sim.open_position("NVDA", "0.5" if decline == "fractional_only" else 1, "100")
    if decline == "not_tradable":
        sim.set_asset("NVDA", tradable=False)
    elif decline == "not_us_equity":
        _report_as_global_equity(monkeypatch, sim)
    farm, lane = tiers._live_farm(tmp_path, sim)
    cid = "scanner-parent" if row == "flagged_scanner" else "adopted-prior"
    _open_row(lane, cid, source=None if row == "flagged_scanner" else "scanner-parent", held=marked)
    positions = tiers._broker_positions(sim)
    readopt, skipped = {}, {}
    guards = execution.restore_guards(farm, positions, existing_guards={}, readopt=readopt)
    adopted = execution.adopt_unmanaged_broker_positions(
        farm, guards, positions=positions, session="RTH", readopt=readopt, skipped=skipped
    )
    assert adopted == []
    if marked and decline in _DECLINE_REASONS:
        key = f"{lane.account}:NVDA"
        assert (readopt, guards) == ({key: cid}, {})
        assert skipped == {key: {"reason": _DECLINE_REASONS[decline], "qty": "1", "side": "LONG"}}
        assert _open_marks(lane) == {cid: True}
        return
    assert (readopt, sorted(guards), skipped) == ({}, ["NVDA"], {})
    guard = guards["NVDA"]
    if marked and decline == "fractional_only":
        # P0-2: Marked fractional re-entry starts fresh non-triggered exit state from the
        # current live position (never resurrects stale stop/trigger), keeping restrictive
        # attribution.
        assert (guard.client_id, guard.triggered, guard.stop, guard.initial) == (
            cid,
            False,
            Decimal("98.00"),
            Decimal("98.00"),
        )
    else:
        assert (guard.client_id, guard.triggered, guard.stop, guard.initial) == (cid, False, 99, 98)
    assert (guard.entry_origin, guard.entry_authority) == (SCANNER, "OPERATOR_CONFIRMED")


@pytest.mark.parametrize("final", ["warm", "start"])
@pytest.mark.parametrize("decline", ["not_tradable", "not_us_equity", "fractional"])
@pytest.mark.parametrize("state", ["trigger", "stop"])
@pytest.mark.parametrize("kind", ["scanner", "alias"])
def test_held_row_whose_rebuy_adoption_declines_sends_no_order(
    tmp_path, monkeypatch, kind, state, decline, final
):
    """id-e3. A row is held across a real flat and marked; its lifecycle saved a trigger, or a stop
    the re-buy price is through. The owner then buys back a position adoption declines. Main
    closed its alias at the flat and leaves that position unguarded, restarted or not: no order.
    The branch sends none either, warm and at the supervisor's own start. Not tradable or not a US
    equity: no guard, adoption records the skip on every pass, and the row stays open with its
    mark and stored state. Fractional only: the guard rebuilt from the row has no whole share to
    sell; it ends the lifecycle and closes the row, which leaves main's end state."""
    live_dir = tmp_path / "live"
    live_dir.mkdir()
    sim, farm, lane = _holding(live_dir)
    if kind == "scanner":
        _scanner_row(lane)
        guard = _adopt(sim, farm)  # binds and flags the 404 scanner row
    else:
        guard = _repaired_pair(sim, farm, lane)  # an older release's alias and its 404 source
    cid = guard.client_id
    if state == "trigger":
        guard.triggered = True
    else:
        guard.stop = Decimal("100.5")
    guard.save()

    def held_row():
        with pf.open_bounded_duckdb(lane.duckdb_path, read_only=True) as db:
            return db.execute(
                "SELECT closed_at IS NULL, held_flat_at IS NOT NULL, exit_triggered, active_stop "
                "FROM paper_entry_decisions WHERE client_order_id=?",
                [cid],
            ).fetchone()

    # A real flat, read while the order list is unreadable: the row is held open and marked.
    sim.close_all_positions(cancel_orders=True)
    read = execution._read_open_orders
    monkeypatch.setattr(execution, "_read_open_orders", lambda _broker: None)
    guards, _ = _warm_pass(farm, {"NVDA": guard}, tiers._broker_positions(sim))
    monkeypatch.setattr(execution, "_read_open_orders", read)
    stored = held_row()
    assert guards == {} and stored[:3] == (True, True, state == "trigger")
    # The owner buys back a position adoption declines.
    owner_qty = Decimal("0.5") if decline == "fractional" else Decimal(5)
    if decline == "not_tradable":
        sim.set_asset("NVDA", tradable=False)
    elif decline == "not_us_equity":
        _report_as_global_equity(monkeypatch, sim)
    sim.open_position("NVDA", owner_qty, "100")
    sent = len(sim.calls("submit_order"))
    key, skips = f"{lane.account}:NVDA", []
    if final == "warm":
        for _ in range(3):
            skipped = {}
            guards, adopted = _warm_pass(farm, guards, tiers._broker_positions(sim), skipped)
            assert adopted == []
            skips.append(skipped.get(key, {}).get("reason"))
            for running in guards.values():
                for _ in range(2):
                    tiers._tick(running, "100", "RTH")
                    sim.advance(1)
    else:
        run = _supervisor_start(monkeypatch, live_dir, sim, prints=3)
        status = json.loads((live_dir / tiers._EXECUTION_STATUS).read_text(encoding="utf-8"))
        skips.append(status["stop_coverage"]["adoption_skipped"].get(key, {}).get("reason"))
        guards = {sym: g for sym, g in run.guards.items() if not g.lifecycle_closed}
    assert len(sim.calls("submit_order")) == sent  # neither an exit nor a stop
    assert tiers._position_qty(sim, "NVDA") == owner_qty
    if decline == "fractional":
        # P0-2: Fractional held re-entry starts a fresh non-triggered guard from the live
        # position (stop 98.50, triggered=False) and sends zero exits.
        assert "NVDA" in guards
        assert guards["NVDA"].triggered is False and guards["NVDA"].stop == Decimal("98.50")
        assert held_row()[0] is True and held_row()[2] is False
    else:
        assert "NVDA" not in guards
        assert held_row() == stored
        assert skips == [_DECLINE_REASONS[decline]] * len(skips)


def _restore_order(monkeypatch, first):
    """Restore reads the row ``first`` before the others."""
    decide = execution._live_restore_decisions
    monkeypatch.setattr(
        execution,
        "_live_restore_decisions",
        lambda *args: sorted(decide(*args), key=lambda row: row[0] != first),
    )


def _overlap_row(lane, kind, name, *, held=True):
    """A flagged scanner row, or an alias with a source; ``held`` (marked held across a flat),
    restore leaves it to adoption while its position is held."""
    if kind == "scanner":
        cid = f"scanner-{name}"
        _open_row(lane, cid, held=held)
    else:
        cid = f"adopted-{name}"
        _open_row(lane, cid, source=f"gone-{name}", held=held)
    return cid


@pytest.mark.parametrize("first", ["guarded", "unguarded"])
@pytest.mark.parametrize("kind", ["scanner", "alias"])
def test_row_left_to_adoption_beside_a_guarded_row_still_overlaps(
    tmp_path, monkeypatch, kind, first
):
    """Two open rows for one held symbol: main builds two alias rows and the second raises, and
    the branch's cold restore raises for both kinds. A row left to adoption does not hide that,
    whichever row restore reads first."""
    sim, farm, lane = _holding(tmp_path)
    guarded = _overlap_row(lane, kind, "a", held=False)
    positions = tiers._broker_positions(sim)
    running = execution.restore_guards(farm, positions)["NVDA"]
    assert running.client_id == guarded
    unguarded = _overlap_row(lane, kind, "b")
    _restore_order(monkeypatch, guarded if first == "guarded" else unguarded)
    with pytest.raises(PermissionError, match="Overlapping managed paper orders"):
        execution.restore_guards(farm, positions, existing_guards={"NVDA": running}, readopt={})


@pytest.mark.parametrize("handoff", [True, False], ids=["readopt", "no_readopt"])
@pytest.mark.parametrize("kind", ["scanner", "alias"])
def test_two_rows_left_to_adoption_overlap(tmp_path, kind, handoff):
    sim, farm, lane = _holding(tmp_path)
    _overlap_row(lane, kind, "a")
    _overlap_row(lane, kind, "b")
    with pytest.raises(PermissionError, match="Overlapping managed paper orders"):
        execution.restore_guards(
            farm,
            tiers._broker_positions(sim),
            existing_guards={},
            readopt={} if handoff else None,
        )


@pytest.mark.parametrize("first", ["adoption", "entry"])
@pytest.mark.parametrize("entry", ["opposite_side_pending", "same_side_filled"])
def test_row_left_to_adoption_and_a_harness_entry_overlap(tmp_path, monkeypatch, entry, first):
    """A harness entry restored from its own order while a row of the symbol was left to
    adoption: two open rows for one symbol, so the restore raises in either row order."""
    sim = tiers._live_sim(session="RTH", start=datetime(2026, 11, 30, 16, tzinfo=UTC))
    sim.set_price("NVDA", "100")
    farm, lane = tiers._live_farm(tmp_path, sim)
    if entry == "opposite_side_pending":
        # A sourced alias holds the share while a short entry still rests unfilled.
        sim.open_position("NVDA", 1, "100")
        adoption, side = _overlap_row(lane, "alias", "a"), "SHORT"
        order = LimitOrderRequest(
            symbol="NVDA",
            qty=1,
            side=OrderSide.SELL,
            limit_price=150,
            time_in_force=TimeInForce.DAY,
            client_order_id="entry-x",
        )
    else:
        # A retained scanner row and a filled harness entry both claim the held share.
        adoption, side = _overlap_row(lane, "scanner", "a"), "LONG"
        order = MarketOrderRequest(
            symbol="NVDA",
            qty=1,
            side=OrderSide.BUY,
            time_in_force=TimeInForce.DAY,
            client_order_id="entry-x",
        )
    sim.submit_order(order)
    assert tiers._position_qty(sim, "NVDA") == 1
    with pf.open_bounded_duckdb(lane.duckdb_path) as db:
        db.execute(
            "INSERT INTO paper_entry_decisions (client_order_id, symbol, side, origin, "
            "entry_authority, initial_stop, natr_pct, session, entry_qty, decided_at) VALUES "
            "('entry-x', 'NVDA', ?, ?, 'AUTONOMOUS', ?, 0.03, 'RTH', 1, '2026-11-20')",
            [side, pf.MICRO_LIVE_ORIGIN_PREFIX + f"TREND_ALIGNED_{side}", _mirror(side, "98")],
        )
    _restore_order(monkeypatch, adoption if first == "adoption" else "entry-x")
    with pytest.raises(PermissionError, match="Overlapping managed paper orders"):
        execution.restore_guards(farm, tiers._broker_positions(sim), existing_guards={}, readopt={})


def _owner_alias(lane, decided_at, *, qty=1):
    """An owner adoption row as main's adoption writes it: OWNER_ADOPTED, stop 98.50."""
    with pf.open_bounded_duckdb(lane.duckdb_path) as db:
        pf._ensure_entry_decisions_table(db)
        db.execute(
            "INSERT INTO paper_entry_decisions (client_order_id, symbol, side, origin, "
            "entry_authority, decision_price, initial_stop, active_stop, natr_pct, session, "
            "entry_qty, adopted_external, decided_at) VALUES ('adopted-alias', 'NVDA', 'LONG', "
            "'ADOPTED_EXTERNAL_POSITION', 'OWNER_ADOPTED', 100, 98.5, 98.5, 0.015, 'RTH', ?, "
            "true, ?)",
            [qty, decided_at],
        )


def _harness_entry(sim, lane, decided_at, *, resting=False):
    """A same-side scanner entry 'src', journaled as the scanner journals it; the broker knows
    its order: filled at once, or ``resting`` as a buy limit far under the market."""
    request = (
        LimitOrderRequest(
            symbol="NVDA",
            qty=1,
            side=OrderSide.BUY,
            limit_price=90,
            time_in_force=TimeInForce.DAY,
            client_order_id="src",
        )
        if resting
        else MarketOrderRequest(
            symbol="NVDA",
            qty=1,
            side=OrderSide.BUY,
            time_in_force=TimeInForce.DAY,
            client_order_id="src",
        )
    )
    sim.submit_order(request)
    _source_row(lane, decided_at)


def _source_row(lane, decided_at):
    with pf.open_bounded_duckdb(lane.duckdb_path) as db:
        pf._ensure_entry_decisions_table(db)
        db.execute(
            "INSERT INTO paper_entry_decisions (client_order_id, symbol, side, origin, "
            "entry_authority, decision_price, initial_stop, natr_pct, session, entry_qty, "
            "decided_at) VALUES ('src', 'NVDA', 'LONG', ?, 'AUTONOMOUS', 100, 98, 0.03, 'RTH', "
            "1, ?)",
            [SCANNER, decided_at],
        )


@pytest.mark.parametrize("phase", ["cold", "warm"])
@pytest.mark.parametrize(
    "case",
    [
        "src404_before",
        "src404_after",
        "filled_before",
        "filled_after",
        "owner_shares_plus_filled",
        "owner_shares_plus_resting",
    ],
)
def test_alias_pairs_only_with_a_source_the_broker_never_saw(tmp_path, case, phase):
    """The legacy repair pairs an alias with a same-side source only in main's legacy shape: the
    broker answers 404 for the source's order. A source whose order the broker knows, filled or
    working, is a second lifecycle on the symbol: both rows go to restore and its overlap check
    raises, as main raises, instead of putting the alias's shares under the source's authority
    (the review's q3 probes)."""
    sim = tiers._live_sim(session="RTH", start=datetime(2026, 11, 30, 16, tzinfo=UTC))
    sim.set_price("NVDA", "100")
    farm, lane = tiers._live_farm(tmp_path, sim)
    if case.startswith("src404"):
        sim.open_position("NVDA", 1, "100")
        _owner_alias(lane, "2026-11-25")
        _source_row(lane, "2026-11-20" if case == "src404_before" else "2026-11-28")
    elif case.startswith("filled"):
        _harness_entry(sim, lane, "2026-11-20" if case == "filled_before" else "2026-11-28")
        _owner_alias(lane, "2026-11-25")
    else:
        sim.open_position("NVDA", 5, "100")  # the owner's shares, adopted as an owner row
        _owner_alias(lane, "2026-11-10", qty=5)
        _harness_entry(sim, lane, "2026-11-20", resting=case.endswith("resting"))
    positions = tiers._broker_positions(sim)

    def rebuild():
        if phase == "cold":
            return execution.restore_guards(farm, positions)
        return _warm_pass(farm, {}, positions)[0]

    if not case.startswith("src404"):
        with pytest.raises(PermissionError, match="Overlapping managed paper orders"):
            rebuild()
        with pf.open_bounded_duckdb(lane.duckdb_path, read_only=True) as db:
            assert db.execute(
                "SELECT origin, entry_authority, attribution_source_client_id "
                "FROM paper_entry_decisions WHERE client_order_id='adopted-alias'"
            ).fetchone() == ("ADOPTED_EXTERNAL_POSITION", "OWNER_ADOPTED", None)
        return
    # The source's lookup 404s: main's own legacy pair, repaired to the source's attribution.
    guard = rebuild()["NVDA"]
    assert (guard.client_id, guard.entry_origin, guard.entry_authority) == (
        "adopted-alias",
        SCANNER,
        "AUTONOMOUS",
    )


def _ledger_free(path):
    """Another process can open the ledger for writing: no connection of this one holds it."""
    probe = "import duckdb, sys; duckdb.connect(sys.argv[1]).close()"
    opened = subprocess.run(
        [sys.executable, "-I", "-c", probe, str(path)],
        capture_output=True,
        timeout=120,
        check=False,
    )
    return opened.returncode == 0


@pytest.mark.parametrize("source", ["unknown", "known"])
def test_pair_repair_asks_the_broker_once_per_pass_with_the_ledger_closed(
    tmp_path, monkeypatch, source
):
    """The repair reads the broker only when a symbol and side has more than one open row, and
    only once restore has closed the lane ledger, as main's restore makes its parent lookups: a
    slow lookup blocks no other process that opens the ledger. A source the broker never saw
    (404) pairs with the alias. A source the broker knows is a second lifecycle: restore's parent
    path reuses the order the repair read, and the overlap raises, as on main. Either way the
    pair costs one lookup per pass, as main's parent lookup of the source row does."""
    sim = tiers._live_sim(session="RTH", start=datetime(2026, 11, 30, 16, tzinfo=UTC))
    sim.set_price("NVDA", "100")
    farm, lane = tiers._live_farm(tmp_path, sim)
    if source == "known":
        sim.submit_order(
            MarketOrderRequest(
                symbol="NVDA",
                qty=1,
                side=OrderSide.BUY,
                time_in_force=TimeInForce.DAY,
                client_order_id="src",
            )
        )
    else:
        sim.open_position("NVDA", 1, "100")
    _owner_alias(lane, "2026-11-25")
    positions = tiers._broker_positions(sim)
    execution.restore_guards(farm, positions)
    assert sim.calls("get_order_by_client_id") == []
    _source_row(lane, "2026-11-20")
    lookup = sim.get_order_by_client_id
    ledger_free = []

    def lookup_seen_by_another_process(client_id):
        ledger_free.append(_ledger_free(lane.duckdb_path))
        return lookup(client_id)

    monkeypatch.setattr(sim, "get_order_by_client_id", lookup_seen_by_another_process)
    for passes in (1, 2):
        if source == "known":
            with pytest.raises(PermissionError, match="Overlapping managed paper orders"):
                execution.restore_guards(farm, positions)
        else:
            assert execution.restore_guards(farm, positions)["NVDA"].client_id == "adopted-alias"
        lookups = sim.calls("get_order_by_client_id")
        assert len(lookups) == passes and all("src" in str(c.payload) for c in lookups)
    assert ledger_free == [True, True]


@pytest.mark.parametrize("times", [2, 1], ids=["persists", "one_call"])
@pytest.mark.parametrize("fault", [500, "timeout"])
def test_pair_source_lookup_error_lets_the_rows_ahead_of_the_source_take_effect(
    tmp_path, monkeypatch, fault, times
):
    """Main looks a pair's source up at the source row's own turn, so on a pass whose lookup
    fails the rows ahead of the source have taken effect: a flat alias ahead of it is closed.
    The pair repair looks every source up before any row. On an error other than 404 it leaves
    that pair unpaired for the pass, and restore's own parent lookup of the source raises at
    the source's turn, as on main, while the error lasts; an error on one call only lets the
    pass end unpaired. That costs one more lookup, on the failing pass only, with the ledger
    closed for both. Either way the flat alias is closed on the failing pass, and the owner's
    next buy of its symbol is adopted afresh instead of sold on the closed lifecycle's trigger.
    """
    sim = tiers._live_sim(session="RTH", start=datetime(2026, 11, 30, 16, tzinfo=UTC))
    sim.set_price("AMD", "100")
    sim.set_price("NVDA", "100")
    farm, lane = tiers._live_farm(tmp_path, sim)
    sim.open_position("AMD", 1, "100")
    guards, _ = _warm_pass(farm, {}, tiers._broker_positions(sim))
    sim.open_position("NVDA", 1, "100")
    guards, _ = _warm_pass(farm, guards, tiers._broker_positions(sim))
    _scanner_row(lane)  # NVDA's 404 scanner row: a legacy pair with NVDA's alias
    guards, _ = _warm_pass(farm, guards, tiers._broker_positions(sim))
    nvda = guards["NVDA"].client_id
    assert nvda.startswith("adopted-") and guards["NVDA"].entry_authority == "OPERATOR_CONFIRMED"
    # AMD's lifecycle has triggered, and its native stop fills while no restore runs: AMD is
    # flat, and its alias is the row restore reads first.
    amd = guards["AMD"]
    amd.triggered = True
    amd.save()
    sim.set_price("AMD", "98")
    sim.advance(1)
    assert tiers._position_qty(sim, "AMD") == 0
    _restore_order(monkeypatch, amd.client_id)
    lookup = sim.get_order_by_client_id
    ledger_free = []

    def lookup_seen_by_another_process(client_id):
        ledger_free.append(_ledger_free(lane.duckdb_path))
        return lookup(client_id)

    monkeypatch.setattr(sim, "get_order_by_client_id", lookup_seen_by_another_process)
    sim.fail_next("get_order_by_client_id", fault, times=times)
    looked = len(sim.calls("get_order_by_client_id"))
    raised = None
    try:
        guards, _ = _warm_pass(farm, guards, tiers._broker_positions(sim))
    except (APIError, TimeoutError) as exc:
        raised = type(exc).__name__  # the running map is kept, as the supervisor keeps it
    lookups = len(sim.calls("get_order_by_client_id")) - looked
    sim.clear_faults()  # the error lasts for the failing pass only
    monkeypatch.setattr(sim, "get_order_by_client_id", lookup)
    with pf.open_bounded_duckdb(lane.duckdb_path, read_only=True) as db:
        amd_row = db.execute(
            "SELECT closed_at IS NOT NULL FROM paper_entry_decisions WHERE client_order_id=?",
            [amd.client_id],
        ).fetchone()
    # The owner buys AMD back; the next pass, then three prints at 100.
    sim.set_price("AMD", "100")
    sim.open_position("AMD", 5, "100")
    sent = len(sim.calls("submit_order"))
    guards, _ = _warm_pass(farm, guards, tiers._broker_positions(sim))
    fresh = guards["AMD"]
    for _ in range(3):
        tiers._tick(fresh, "100", "RTH")
        sim.advance(1)
    assert (_exit_orders(sim, sent), tiers._position_qty(sim, "AMD")) == ([], 5)
    assert fresh.client_id != amd.client_id and not fresh.triggered
    assert amd_row == (True,)  # closed on the failing pass
    # P0-1: Single deterministic lookup per source per pass; failed pair lookup keeps NVDA
    # protection active at restricted AUTONOMOUS authority without a second lookup.
    assert raised is None and guards["NVDA"].client_id == nvda
    assert lookups == 1 and ledger_free == [True]


@pytest.mark.parametrize("sequence", ["hold_rebind", "flat_read_first", "no_hold"])
@pytest.mark.parametrize("marked", [True, False], ids=["marked", "unmarked"])
def test_flagged_pair_source_keeps_its_mark_when_the_alias_rebinds(
    tmp_path, monkeypatch, marked, sequence
):
    """A roll-forward journal: this branch's flagged scanner row (its old trigger and stop 99,
    marked or not) beside main's alias of the owner's 5 shares at 98.50. A held flat marks both
    rows of the repaired pair; the alias's rebind clears only its own mark. The source keeps
    its mark, so when the alias's guard exits by itself and closes only its own row, and the
    owner buys again before a restore reads that flat, the source's next position goes to
    adoption, bound fresh at 98.50, with no exit. Clearing the source's mark at the rebind
    rebuilt the source from its row and sold the 5 shares on its old trigger.

    Controls, the same either way: a restore that reads the flat first closes the source and
    the next buy is adopted fresh; with no hold, a marked source is handed off. One row still
    sells: a flagged source never marked, with no hold, is rebuilt from its row. Main writes no
    flagged scanner row, so only a rollback and then a roll-forward leave one beside main's
    alias; the operator's roll-forward gate removes that row first.
    """
    sim = tiers._live_sim(session="RTH", start=datetime(2026, 11, 30, 16, tzinfo=UTC))
    sim.set_price("NVDA", "100")
    sim.open_position("NVDA", 5, "100")
    farm, lane = tiers._live_farm(tmp_path, sim)
    _open_row(lane, "scanner-parent", triggered=True, held=marked)
    _owner_alias(lane, "2026-11-03", qty=5)
    guards, _ = _warm_pass(farm, {}, tiers._broker_positions(sim))
    marks_after_rebind = None
    if sequence != "no_hold":
        # The owner sells; a restore reads the flat while the order list is unreadable: the
        # hold keeps both rows of the pair open and marks both.
        sim.close_all_positions(cancel_orders=True)
        read = execution._read_open_orders
        monkeypatch.setattr(execution, "_read_open_orders", lambda _broker: None)
        guards, _ = _warm_pass(farm, guards, tiers._broker_positions(sim))
        monkeypatch.setattr(execution, "_read_open_orders", read)
        assert guards == {}
        assert _open_marks(lane) == {"scanner-parent": True, "adopted-alias": True}
        # The owner buys 5 again: the alias is handed off, and adoption rebinds it.
        sim.open_position("NVDA", 5, "100")
        guards, adopted = _warm_pass(farm, guards, tiers._broker_positions(sim))
        assert adopted == ["adopted-alias"]
        marks_after_rebind = _open_marks(lane)
    # The alias's guard exits by itself, an adverse cut at 99.00, then ends its own lifecycle:
    # it closes its own row only.
    guard = guards["NVDA"]
    assert guard.client_id == "adopted-alias"
    sim.set_price("NVDA", "99.00")
    for _ in range(10):
        tiers._tick(guard, "99.00", "RTH")
        sim.advance(1)
        if guard.lifecycle_closed:
            break
    assert guard.lifecycle_closed and tiers._position_qty(sim, "NVDA") == 0
    if sequence == "flat_read_first":
        guards, _ = _warm_pass(farm, guards, tiers._broker_positions(sim))
    # The owner buys 5 again at 100; one pass, then three prints at 100.
    sim.set_price("NVDA", "100")
    sim.open_position("NVDA", 5, "100")
    sent = len(sim.calls("submit_order"))
    guards, _ = _warm_pass(farm, guards, tiers._broker_positions(sim))
    guard = guards["NVDA"]
    for _ in range(3):
        tiers._tick(guard, "100", "RTH")
        sim.advance(1)
    exits, held = _exit_orders(sim, sent), tiers._position_qty(sim, "NVDA")
    assert (exits, held) == ([], 5)
    assert (guard.stop, guard.triggered, guard.lock_tier) == (Decimal("98.50"), False, 0)
    if sequence == "hold_rebind":
        assert marks_after_rebind == {"scanner-parent": True, "adopted-alias": False}


@pytest.mark.parametrize(
    ("authority", "origin", "cid", "expected"),
    [
        (None, "TV_HALF_AUTO_CONFIRMED", "ticket", "OWNER_LINEAGE"),
        (None, "TV_HALF_AUTO_CONFIRMED_LIVE", "ticket", "OWNER_LINEAGE"),
        (None, "ADOPTED_EXTERNAL_POSITION", "adopted-prior", "OWNER_LINEAGE"),
        (None, "", "adopted-prior", "OWNER_LINEAGE"),
        (None, "", "noesis-tv-ticket", "OWNER_LINEAGE"),
        (None, SCANNER, "scanner-parent", "AUTONOMOUS"),
        (None, SCANNER, "adopted-prior", "AUTONOMOUS"),
        ("unknown", SCANNER, "scanner-parent", "AUTONOMOUS"),
        (None, "", "ordinary", "AUTONOMOUS"),
        ("OWNER_ADOPTED", SCANNER, "scanner-parent", "AUTONOMOUS"),
        (None, SCANNER, "noesis-tv-legacy", "AUTONOMOUS"),
        ("OPERATOR_CONFIRMED", "ADOPTED_EXTERNAL_POSITION", "adopted-prior", "OPERATOR_CONFIRMED"),
    ],
)
def test_journal_guard_authority(authority, origin, cid, expected):
    assert execution._journal_guard_authority(authority, origin, cid) == expected


@pytest.mark.parametrize("live", [True, False])
def test_runtime_authority_merge_and_paper_adoption(tmp_path, live):
    if live:
        sim, farm, lane = _holding(tmp_path)
    else:
        sims = tiers._paper_sims()
        farm = pf.PaperFarmCoordinator(tmp_path, alpaca_clients=sims)
        lane = next(iter(farm.lanes.values()))
        sim = sims[lane.account]
        sim.open_position("NVDA", 1, "100")
    _scanner_row(lane)
    (guard,) = execution.adopt_unmanaged_broker_positions(farm, {}, session="RTH")
    assert tiers._stop_cover_qty(sim, "NVDA") == 1
    if not live:
        assert guard.client_id.startswith("adopted-") and guard.entry_origin == ""
        assert guard.entry_authority == "OWNER_LINEAGE" and tiers._open_ledger_rows(lane) == 2
    previous = copy(guard)
    previous.entry_authority = "OWNER_LINEAGE"
    guard.entry_authority = "AUTONOMOUS"
    assert execution._merge_guard_runtime_state(guard, previous).entry_authority == (
        "AUTONOMOUS" if live else "OWNER_LINEAGE"
    )


def test_paired_rows_close_on_side_flip(tmp_path):
    sim, farm, lane = _holding(tmp_path)
    alias = _adopt(sim, farm)
    _scanner_row(lane)
    (stop,) = tiers._resting_stops(sim, "NVDA")
    sim.external_cancel(stop.id)
    sim.open_position("NVDA", -2, "100")
    guards = execution.restore_guards(
        farm, tiers._broker_positions(sim), existing_guards={"NVDA": alias}
    )
    assert not guards and tiers._open_ledger_rows(lane) == 0
    (short,) = execution.adopt_unmanaged_broker_positions(farm, guards, session="RTH")
    assert (short.side, short.entry_authority) == ("SHORT", "OWNER_LINEAGE")
    assert short.client_id != alias.client_id and tiers._stop_cover_qty(sim, "NVDA") == 1


@pytest.mark.parametrize("session", ["RTH", "PRE_MARKET"])
def test_retained_lifecycle_exits_and_readopts_with_unique_ids(tmp_path, session):
    sim, farm, lane = _holding(tmp_path, session=session)
    _scanner_row(lane)
    for lifecycle in ("retained", "owner"):
        guard = _adopt(sim, farm, session)
        if lifecycle == "retained":
            assert guard.client_id == "scanner-parent"
        else:
            assert (
                guard.client_id.startswith("adopted-") and guard.entry_authority == "OWNER_LINEAGE"
            )
        if session == "PRE_MARKET":
            assert guard.client_id in pf.load_armed_supervised_stops_duckdb(lane.duckdb_path)
        guard.reverse_flatten = True
        for _ in range(3):
            tiers._tick(guard, "100", session)
        assert guard.lifecycle_closed and sim.inspect_position("NVDA") is None
        assert tiers._open_ledger_rows(lane) == 0
        assert execution.restore_guards(farm, tiers._broker_positions(sim)) == {}
        if lifecycle == "retained":
            sim.open_position("NVDA", 1, "100")
    ids = [c.payload["client_order_id"] for c in sim.calls("submit_order")]
    assert len(ids) == len(set(ids)) == 4
    assert any(cid.startswith("exit-scanner-parent") for cid in ids)
    assert any(cid.startswith("stop-scanner-parent-") for cid in ids)
    assert {c.outcome for c in sim.calls(kind=tiers.MUTATING)} == {"ok"}


# Journal-carry probe. An open adopted_external row carries a stop on the profit side of a new
# same-side position's entry (100); the new position is adopted, or cold-restored, adopted and
# then covered by the stop-coverage pass that ends every supervisor rebuild. Each row asserts the
# outcome main (b7ee85e) showed. "fresh" is main's re-adoption at the harness's own stop; "raw"
# is main's cold restore of the row itself (an `adopted-` row), whose stop the coverage pass
# rests at the broker. Prices are for LONG; SHORT mirrors them about the entry. Without the
# feedback policy, main's own re-adoption arms on the 0.8% rise and the giveback triggers: that
# is main's outcome too.
# The 12 scanner cold-restore rows are keyed "raw". Main restarted on the same row gives "raw"
# only when the `scanner-parent` order resolves: main then rebuilds the guard from the row, and
# equals the branch on all 12 rows. Here the parent lookup 404s, and main restarted adopts the
# row fresh, as one warm reconcile pass of a running main does: all 12 rows differ at build.
# With coverage neither tree sends an exit order on them. On the "through" rows the branch's
# resting stop at 100.02 fills at the broker where main holds at 98.50. On the giveback rows
# without the policy main's guard triggers and the branch's does not; on both trees the rise
# replaces the resting stop with one at 100.48, still pending in the sim, so the share is held
# when these rows end. Once the replacement takes effect, both trees exit through that stop.
_CARRY_ROWS = {
    "scanner": ("scanner-parent", SCANNER, "OPERATOR_CONFIRMED"),
    "alias": ("adopted-prior", "ADOPTED_EXTERNAL_POSITION", "OWNER_ADOPTED"),
}
_FRESH = ("98.50", "98.50", 0, False)  # stop, initial stop, lock tier, fast-sell armed
_RAW = ("100.02", "98", 1, True)
_HELD = (False, 1, 0)  # triggered, shares held, exit orders sent
_STOP_FILLED = (False, 0, 0)  # the resting stop filled at the broker
_MAIN_CARRY_OUTCOMES = {  # (built, after the rise: stop, tier, fast-sell, after the pullback)
    ("fresh", "clear", False): (_FRESH, None, _HELD),
    ("fresh", "clear", True): (_FRESH, None, _HELD),
    ("fresh", "through", False): (_FRESH, None, _HELD),
    ("fresh", "through", True): (_FRESH, None, _HELD),
    ("fresh", "rise_then_giveback", False): (_FRESH, ("98.50", 1, True), (True, 1, 0)),
    ("fresh", "rise_then_giveback", True): (_FRESH, ("98.50", 0, False), _HELD),
    ("raw", "clear", False): (_RAW, None, _HELD),
    ("raw", "clear", True): (_RAW, None, _HELD),
    ("raw", "through", False): (_RAW, None, _STOP_FILLED),
    ("raw", "through", True): (_RAW, None, _STOP_FILLED),
    # The guard reads the resting stop until its pending replacement takes effect.
    ("raw", "rise_then_giveback", False): (_RAW, ("100.02", 1, True), _HELD),
    ("raw", "rise_then_giveback", True): (_RAW, ("100.02", 1, True), _HELD),
}


def _mirror(side, price):
    return Decimal(price) if side == "LONG" else Decimal(200) - Decimal(price)


def _carry_setup(tmp_path, side, kind, policy, stop):
    """A new 1-share position at entry 100 (price 100.10) and an open adopted_external row."""
    sim = tiers._live_sim(session="RTH")
    sim.set_price("NVDA", _mirror(side, "100.10"))
    sim.open_position("NVDA", 1 if side == "LONG" else -1, "100")
    farm, lane = tiers._live_farm(tmp_path, sim)
    if policy:
        # The compounding feedback policy raises the break-even trigger to 0.65 R.
        (tmp_path / "compounding_feedback_policy_manifest.json").write_text(
            json.dumps(
                {
                    "schema_version": "tier0.compounding-feedback-policy.v1",
                    "be_activation_r_multiple": 0.65,
                    "be_plus_fee_bps_by_session": {"RTH": 12.0},
                    "symbol_rules": {},
                }
            ),
            encoding="utf-8",
        )
    cid, origin, authority = _CARRY_ROWS[kind]
    with pf.open_bounded_duckdb(lane.duckdb_path) as db:
        pf._ensure_entry_decisions_table(db)
        db.execute(
            "INSERT INTO paper_entry_decisions (client_order_id, symbol, side, origin, "
            "entry_authority, decision_price, initial_stop, active_stop, natr_pct, session, "
            "entry_qty, adopted_external, exit_triggered, decided_at) VALUES "
            "(?, 'NVDA', ?, ?, ?, 95, ?, ?, 0.03, 'RTH', 1, true, false, '2026-11-01')",
            [cid, side, origin, authority, _mirror(side, "98"), stop],
        )
    return sim, farm, cid


@pytest.mark.parametrize("policy", [False, True], ids=["no_policy", "feedback_policy"])
@pytest.mark.parametrize("dip", ["clear", "through", "rise_then_giveback"])
@pytest.mark.parametrize("path", ["adopt", "cold_restore"])
@pytest.mark.parametrize("kind", ["scanner", "alias"])
@pytest.mark.parametrize("side", ["LONG", "SHORT"])
def test_journal_carry_probe_matches_main(tmp_path, side, kind, path, dip, policy):
    sim, farm, cid = _carry_setup(tmp_path, side, kind, policy, _mirror(side, "100.02"))
    positions = tiers._broker_positions(sim)
    if path == "adopt":
        (guard,) = execution.adopt_unmanaged_broker_positions(
            farm, {}, positions=positions, session="RTH"
        )
    else:
        guards = execution.restore_guards(farm, positions)
        execution.adopt_unmanaged_broker_positions(farm, guards, positions=positions, session="RTH")
        tiers._cover(farm, guards, "RTH")
        guard = guards["NVDA"]
    # A cold restore rebuilds from the row only when it keeps the row's id. Main keeps the id of
    # an `adopted-` row, and of a scanner row only when its parent order resolves; this input's
    # parent lookup 404s, so main adopts the scanner row afresh. The branch keeps the scanner
    # row's id either way: its "raw" rows equal main restarted with a resolvable parent, not main
    # restarted on this input; see the block above.
    family = "raw" if path == "cold_restore" and guard.client_id == cid else "fresh"
    built = (guard.stop, guard.initial, int(guard.lock_tier), bool(guard.fast_sell_armed))
    risen = None
    if dip == "rise_then_giveback":
        rise = _mirror(side, "100.80")  # under the break-even trigger with the policy
        sim.set_price("NVDA", rise)
        for _ in range(2):
            tiers._tick(guard, rise, "RTH")
        risen = (guard.stop, int(guard.lock_tier), bool(guard.fast_sell_armed))
    # "clear" stays clear of the carried stop, "through" goes just through it, and the giveback
    # is more than the 0.45% fast-sell giveback while far clear of the carried stop.
    pullback = _mirror(
        side, {"clear": "100.03", "through": "100.01", "rise_then_giveback": "100.34"}[dip]
    )
    sim.set_price("NVDA", pullback)
    for _ in range(2):
        tiers._tick(guard, pullback, "RTH")
    exits = [
        c
        for c in sim.calls("submit_order")
        if str(c.payload.get("client_order_id", "")).startswith("exit-")
    ]
    after = (bool(guard.triggered), int(abs(tiers._position_qty(sim, "NVDA"))), len(exits))
    observed = (built, risen, after)
    print(
        "PROBE", json.dumps([side, kind, path, dip, policy, guard.client_id, observed], default=str)
    )
    built_main, risen_main, after_main = _MAIN_CARRY_OUTCOMES[(family, dip, policy)]
    expected = (
        (_mirror(side, built_main[0]), _mirror(side, built_main[1]), *built_main[2:]),
        None if risen_main is None else (_mirror(side, risen_main[0]), *risen_main[1:]),
        after_main,
    )
    assert observed == expected


@pytest.mark.parametrize("policy", [False, True], ids=["no_policy", "feedback_policy"])
@pytest.mark.parametrize("placement", ["loss_side", "profit_side"])
@pytest.mark.parametrize("placed_by", ["harness", "owner"])
@pytest.mark.parametrize("kind", ["scanner", "alias"])
@pytest.mark.parametrize("side", ["LONG", "SHORT"])
def test_tighter_resting_stop_is_unchanged_by_adoption(
    tmp_path, side, kind, placed_by, placement, policy
):
    """A stop tighter than the harness's own already rests when the new position is adopted.

    "harness" is the stop of the dropped guard, its client id carrying the row's id; "owner" is
    the owner's own stop for the whole position. Main leaves both resting as they are.
    """
    level = _mirror(side, "99.50" if placement == "loss_side" else "100.02")
    sim, farm, cid = _carry_setup(tmp_path, side, kind, policy, level)
    request = tiers._owner_stop("NVDA", side, level)
    if placed_by == "harness":
        request = request.model_copy(update={"client_order_id": f"stop-{cid}-0a1b2c3d"})
    resting = sim.submit_order(request)
    (guard,) = execution.adopt_unmanaged_broker_positions(
        farm, {}, positions=tiers._broker_positions(sim), session="RTH"
    )
    tiers._cover(farm, {"NVDA": guard}, "RTH")
    for _ in range(2):
        tiers._tick(guard, _mirror(side, "100.10"), "RTH")
    stops = tiers._resting_stops(sim, "NVDA")
    print(
        "PROBE",
        json.dumps(
            [
                side,
                kind,
                placed_by,
                placement,
                policy,
                guard.client_id,
                [
                    (str(s.id) == str(resting.id), str(s.client_order_id), s.stop_price)
                    for s in stops
                ],
                (guard.stop, int(guard.lock_tier), bool(guard.fast_sell_armed), guard.triggered),
            ],
            default=str,
        ),
    )
    assert [(s.id, Decimal(str(s.stop_price))) for s in stops] == [(resting.id, level)]
    assert not guard.triggered and abs(tiers._position_qty(sim, "NVDA")) == 1


# ---------------------------------------------------------------------------
# Round-5 adversarial regression tests (P0-1, P0-2, P0-3, P1-1, P1-2 — LONG & SHORT)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("side", ["LONG", "SHORT"])
@pytest.mark.parametrize("fault", [500, 429, "timeout", ConnectionResetError("offline reset")])
def test_p0_1_ambiguous_scanner_alias_transient_fault_never_escalates_or_pyramids(
    tmp_path, monkeypatch, side, fault
):
    """P0-1: A real filled scanner-parent alongside a legacy OWNER_ADOPTED alias under a
    transient lookup fault followed by 404 resolves once per pass, keeps protection active at
    restricted AUTONOMOUS authority, and NEVER escalates to OWNER_LINEAGE or pyramids."""
    from tier0_sota import conviction

    sim = tiers._live_sim(session="RTH", start=datetime(2026, 11, 30, 16, tzinfo=UTC))
    sim.set_price("NVDA", "100")
    farm, lane = tiers._live_farm(tmp_path, sim)
    sim.submit_order(
        MarketOrderRequest(
            symbol="NVDA",
            qty=1,
            side=OrderSide.BUY if side == "LONG" else OrderSide.SELL,
            time_in_force=TimeInForce.DAY,
            client_order_id="scanner-parent",
        )
    )
    _scanner_row(lane, side=side, initial=_mirror(side, "98"))
    _open_row(
        lane,
        "adopted-legacy",
        side=side,
        origin="ADOPTED_EXTERNAL_POSITION",
        authority="OWNER_ADOPTED",
    )
    sim.set_price("NVDA", _mirror(side, "103"))
    lane.margin_snapshot = conviction.extract_broker_margin_snapshot(sim.get_account())
    lane.equity_verified_at = sim.now.timestamp()
    before_lookups = len(sim.calls("get_order_by_client_id"))
    sim.fail_next("get_order_by_client_id", fault)
    sim.fail_next("get_order_by_client_id", 404)
    guards = execution.restore_guards(farm, tiers._broker_positions(sim))
    tiers._cover(farm, guards, "RTH")
    assert len(sim.calls("get_order_by_client_id")) - before_lookups == 1
    guard = guards["NVDA"]
    assert guard.entry_authority == "AUTONOMOUS"
    assert tiers._stop_cover_qty(sim, "NVDA") == 1
    guard.lock_tier = 1
    guard.stop = _mirror(side, "100.20")
    guard.last_stop_replace_mono = 0.0
    monkeypatch.setenv("TIER0_LIVE_MICRO_1SHARE_ENABLED", "true")
    monkeypatch.setenv("TIER0_LIVE_AUTO_LEVERAGE_HIGH_CONFIDENCE_ENABLED", "false")
    monkeypatch.setenv("TIER0_LIVE_DYNAMIC_CONFIDENCE_SIZING_ENABLED", "false")
    res = execution.execute_house_money_pyramid_tranche(
        lane,
        guard,
        session="RTH",
        now_utc=sim.now,
        quote_price=_mirror(side, "103"),
        spread_bps=Decimal("2"),
        macro_regime=1 if side == "LONG" else -1,
        conviction_score=Decimal("85"),
        realized_vol_annual=Decimal("0.15"),
        entry_authority=guard.entry_authority,
    )
    assert res["ok"] is False and res["allowed"] is False and res["add_qty"] == 0
    assert abs(tiers._position_qty(sim, "NVDA")) == 1
    assert tiers._stop_cover_qty(sim, "NVDA") == 1


@pytest.mark.parametrize("side", ["LONG", "SHORT"])
@pytest.mark.parametrize("phase", ["cold", "warm"])
@pytest.mark.parametrize("trigger", [True, False])
def test_p0_2_manual_reentry_between_polls_never_liquidates_owner(tmp_path, side, phase, trigger):
    """P0-2: Closing a scanner leg and reopening an unrelated manual same-side position between
    polls (with no intervening flat poll) detects broken broker fill continuity and starts fresh
    exit state so stale scanner triggers/stops NEVER liquidate the owner's shares."""
    sim, farm, lane = _holding(tmp_path, side=side)
    _scanner_row(lane, side=side, initial=_mirror(side, "98"))
    old = _adopt(sim, farm)
    old.triggered = trigger
    old.stop = _mirror(side, "100.5")
    old.save()
    sim.close_all_positions(cancel_orders=True)
    assert tiers._position_qty(sim, "NVDA") == 0
    owner_qty = 3 if side == "LONG" else -3
    sim.open_position("NVDA", owner_qty, "100")
    before = len(sim.calls("submit_order"))
    guards, _ = _warm_pass(
        farm, {} if phase == "cold" else {"NVDA": old}, tiers._broker_positions(sim)
    )
    fresh = guards["NVDA"]
    assert fresh.triggered is False
    assert fresh.stop == _mirror(side, "98.50")
    assert fresh.lifecycle_id != old.lifecycle_id
    for _ in range(3):
        tiers._tick(fresh, "100", "RTH")
        sim.advance(1)
    assert _exit_orders(sim, before) == []
    assert tiers._position_qty(sim, "NVDA") == owner_qty
    assert tiers._stop_cover_qty(sim, "NVDA") == 3


@pytest.mark.parametrize("side", ["LONG", "SHORT"])
def test_p0_2_supervisor_startup_after_manual_reopen_never_liquidates(tmp_path, monkeypatch, side):
    """P0-2: Full supervisor startup after same-side manual close+reopen sends zero exits."""
    live = tmp_path / "live"
    live.mkdir()
    sim, farm, lane = _holding(live, side=side)
    _scanner_row(lane, side=side, initial=_mirror(side, "98"))
    old = _adopt(sim, farm)
    old.stop = _mirror(side, "99")
    old.triggered = True
    old.save()
    sim.close_all_positions(cancel_orders=True)
    owner_qty = 3 if side == "LONG" else -3
    sim.open_position("NVDA", owner_qty, "100")
    monkeypatch.setenv("TIER0_LIVE_MICRO_1SHARE_ENABLED", "true")
    _supervisor_start(monkeypatch, live, sim, prints=4)
    assert tiers._position_qty(sim, "NVDA") == owner_qty
    assert _exit_orders(sim) == []
    assert tiers._stop_cover_qty(sim, "NVDA") == 3


@pytest.mark.parametrize("side", ["LONG", "SHORT"])
@pytest.mark.parametrize("mark_ts", ["1999-01-01", "2099-01-01"])
def test_p0_2_fractional_held_reentry_then_whole_never_liquidates(tmp_path, side, mark_ts):
    """P0-2: Even when a held re-entry begins at 0.5 shares and fills to 1.0 share, prior
    exit_triggered=True NEVER resurrects to liquidate the owner's share on LONG or SHORT."""
    sim, farm, lane = _holding(tmp_path, side=side)
    _scanner_row(lane, side=side, initial=_mirror(side, "98"))
    old = _adopt(sim, farm)
    old.triggered = True
    old.save()
    sim.close_all_positions(cancel_orders=True)
    sim.fail_next("get_orders", "timeout")
    execution.restore_guards(farm, tiers._broker_positions(sim))
    with pf.open_bounded_duckdb(lane.duckdb_path) as db:
        db.execute("UPDATE paper_entry_decisions SET held_flat_at=?", [mark_ts])
    sign = 1 if side == "LONG" else -1
    sim.open_position("NVDA", Decimal("0.5") * sign, "100")
    guards, _ = _warm_pass(farm, {}, tiers._broker_positions(sim))
    guard = guards["NVDA"]
    assert guard.triggered is False
    assert (Decimal("100") - guard.stop) * sign > 0
    sim.open_position("NVDA", Decimal("0.5") * sign, "100")
    sent = len(sim.calls("submit_order"))
    for _ in range(4):
        tiers._tick(guard, "100", "RTH")
        sim.advance(1)
    assert _exit_orders(sim, sent) == []
    assert tiers._position_qty(sim, "NVDA") == Decimal(sign)


@pytest.mark.parametrize("side", ["LONG", "SHORT"])
def test_p0_3_rebound_lifecycle_gets_fresh_exit_namespace_and_exhaustion_preserves_stop(
    tmp_path, side
):
    """P0-3: (1) After 15 terminal historical exits on leg 1, a held re-entry allocates a fresh
    durable lifecycle_id and exit ladder namespace so it exits cleanly with 0 gap;
    (2) Even if all 15 rungs of the active lifecycle_id are exhausted, _run_exit_ladder NEVER
    cancels the resting native protective stop."""
    max_rungs = execution.MAX_SUPERVISED_EXIT_ATTEMPTS + execution.CLOSE_RUNG_MAX_ATTEMPTS
    order_side = OrderSide.SELL if side == "LONG" else OrderSide.BUY
    sign = 1 if side == "LONG" else -1

    # Part 1: 15 spent IDs on leg 1 -> rebind gets fresh lifecycle_id and exits cleanly.
    rebind_dir = tmp_path / "rebind"
    rebind_dir.mkdir()
    sim, farm, lane = _holding(rebind_dir, side=side)
    _scanner_row(lane, side=side, initial=_mirror(side, "98"))
    old = _adopt(sim, farm)
    for stop in tiers._resting_stops(sim, "NVDA"):
        sim.external_cancel(stop.id)
    for i in range(max_rungs):
        cid = f"exit-{old._order_id_stem()}" + (f"-{i}" if i else "")
        if i + 1 == max_rungs:
            sim.submit_order(
                MarketOrderRequest(
                    symbol="NVDA",
                    qty=1,
                    side=order_side,
                    time_in_force=TimeInForce.DAY,
                    client_order_id=cid,
                )
            )
        else:
            order = sim.submit_order(
                LimitOrderRequest(
                    symbol="NVDA",
                    qty=1,
                    side=order_side,
                    limit_price=120 if side == "LONG" else 80,
                    time_in_force=TimeInForce.DAY,
                    client_order_id=cid,
                )
            )
            sim.external_cancel(order.id)
    assert tiers._position_qty(sim, "NVDA") == 0
    sim.fail_next("get_orders", "timeout")
    assert execution.restore_guards(farm, tiers._broker_positions(sim)) == {}
    sim.open_position("NVDA", sign, "100")
    guards, _ = _warm_pass(farm, {}, tiers._broker_positions(sim))
    guard = guards["NVDA"]
    assert guard.lifecycle_id != old.lifecycle_id
    assert guard._order_id_stem() != old._order_id_stem()
    start = len(sim.calls("submit_order"))
    guard.reverse_flatten = True
    for _ in range(5):
        tiers._tick(guard, "100", "RTH")
        sim.advance(1)
    assert _exit_orders(sim, start)
    assert guard.protection_fault_code is None
    assert tiers._position_qty(sim, "NVDA") == 0
    rec = execution.build_lossless_coverage_record(
        farm,
        guards,
        tiers._broker_positions(sim),
        session="RTH",
        now_utc=sim.now,
        last_feed_trade={},
    )
    assert rec["unprotected_shares_count"] == 0

    # Part 2: Exhausting ALL 15 rungs of the CURRENT lifecycle retains the resting native stop.
    exhausted_dir = tmp_path / "exhausted"
    exhausted_dir.mkdir()
    sim2, farm2, lane2 = _holding(exhausted_dir, side=side)
    _scanner_row(lane2, side=side, initial=_mirror(side, "98"))
    g2 = _adopt(sim2, farm2)
    for stop in tiers._resting_stops(sim2, "NVDA"):
        sim2.external_cancel(stop.id)
    for i in range(max_rungs):
        cid = f"exit-{g2._order_id_stem()}" + (f"-{i}" if i else "")
        order = sim2.submit_order(
            LimitOrderRequest(
                symbol="NVDA",
                qty=1,
                side=order_side,
                limit_price=120 if side == "LONG" else 80,
                time_in_force=TimeInForce.DAY,
                client_order_id=cid,
            )
        )
        sim2.external_cancel(order.id)
    tiers._cover(farm2, {"NVDA": g2}, "RTH")
    assert tiers._stop_cover_qty(sim2, "NVDA") == 1
    g2.reverse_flatten = True
    for _ in range(3):
        tiers._tick(g2, "100", "RTH")
        sim2.advance(1)
    assert g2.protection_fault_code == "EXIT_LADDER_EXHAUSTED"
    assert abs(tiers._position_qty(sim2, "NVDA")) == 1
    assert tiers._stop_cover_qty(sim2, "NVDA") == 1
    rec2 = execution.build_lossless_coverage_record(
        farm2,
        {"NVDA": g2},
        tiers._broker_positions(sim2),
        session="RTH",
        now_utc=sim2.now,
        last_feed_trade={},
    )
    assert rec2["unprotected_shares_count"] == 0


@pytest.mark.parametrize("side", ["LONG", "SHORT"])
def test_p1_1_single_false_flat_empty_book_preserves_scanner_identity(tmp_path, side):
    """P1-1: With resting stop canceled and a readable empty open-order book, one transient wrong
    flat position snapshot persists held_flat_at instead of closing scanner identity and minting
    an adopted-... OWNER_LINEAGE row."""
    sim, farm, lane = _holding(tmp_path, side=side)
    _scanner_row(lane, side=side, initial=_mirror(side, "98"))
    guard = _adopt(sim, farm)
    for stop in tiers._resting_stops(sim, "NVDA"):
        sim.external_cancel(stop.id)
    sim.advance(2)
    assert execution._read_open_orders(sim) == []
    execution.restore_guards(farm, {lane.account: {}}, existing_guards={"NVDA": guard})
    assert tiers._open_ledger_rows(lane) == 1
    assert _open_marks(lane) == {"scanner-parent": True}
    guards, _ = _warm_pass(farm, {}, tiers._broker_positions(sim))
    rebound = guards["NVDA"]
    assert rebound.client_id == "scanner-parent"
    assert rebound.entry_authority == "OPERATOR_CONFIRMED"
    assert tiers._stop_cover_qty(sim, "NVDA") == 1
    # Real flat with broker closing fill still settles cleanly.
    sim.close_all_positions(cancel_orders=True)
    assert execution.restore_guards(farm, tiers._broker_positions(sim)) == {}
    assert tiers._open_ledger_rows(lane) == 0


@pytest.mark.parametrize("side", ["LONG", "SHORT"])
def test_p1_2_alias_repair_revalidates_transactionally_and_syncs_source_id(
    tmp_path, monkeypatch, side
):
    """P1-2: Concurrent close of alias or source during unlocked lookup prevents stale repair,
    and selecting a newer source with matching (origin, authority) syncs source ID."""
    # Case A: Concurrent close of alias leaves archived provenance untouched.
    close_alias_dir = tmp_path / "close_alias"
    close_alias_dir.mkdir()
    sim_a, farm_a, lane_a = _holding(close_alias_dir, side=side)
    alias_id = _adopt(sim_a, farm_a).client_id
    _scanner_row(lane_a, side=side)
    orig_lookup_a = sim_a.get_order_by_client_id

    def close_alias_mid_io(cid):
        with pf.open_bounded_duckdb(lane_a.duckdb_path) as db:
            db.execute(
                "UPDATE paper_entry_decisions SET closed_at=current_timestamp, "
                "close_cause='NATIVE_STOP_OR_EXTERNAL_CLOSE' WHERE client_order_id=?",
                [alias_id],
            )
        return orig_lookup_a(cid)

    monkeypatch.setattr(sim_a, "get_order_by_client_id", close_alias_mid_io)
    guards_a = execution.restore_guards(farm_a, tiers._broker_positions(sim_a))
    assert "NVDA" not in guards_a
    with pf.open_bounded_duckdb(lane_a.duckdb_path, read_only=True) as db:
        row_a = db.execute(
            "SELECT origin, entry_authority, attribution_source_client_id, closed_at IS NOT NULL "
            "FROM paper_entry_decisions WHERE client_order_id=?",
            [alias_id],
        ).fetchone()
    assert row_a == ("ADOPTED_EXTERNAL_POSITION", "OWNER_ADOPTED", None, True)

    # Case B: Concurrent close of owner source prevents attaching closed source to scanner alias.
    close_source_dir = tmp_path / "close_source"
    close_source_dir.mkdir()
    sim_b, farm_b, lane_b = _holding(close_source_dir, side=side)
    _open_row(
        lane_b,
        "adopted-legacy",
        side=side,
        origin=SCANNER,
        authority="OPERATOR_CONFIRMED",
        source="historic-scanner",
    )
    _open_row(
        lane_b,
        "former-owner",
        side=side,
        origin="TV_HALF_AUTO_CONFIRMED",
        authority="OWNER_LINEAGE",
        decided_at="2026-10-01",
    )
    orig_lookup_b = sim_b.get_order_by_client_id

    def close_source_mid_io(cid):
        with pf.open_bounded_duckdb(lane_b.duckdb_path) as db:
            db.execute(
                "UPDATE paper_entry_decisions SET closed_at=current_timestamp "
                "WHERE client_order_id=?",
                [cid],
            )
        return orig_lookup_b(cid)

    monkeypatch.setattr(sim_b, "get_order_by_client_id", close_source_mid_io)
    guards_b = execution.restore_guards(farm_b, tiers._broker_positions(sim_b))
    assert guards_b["NVDA"].entry_authority == "OPERATOR_CONFIRMED"

    # Case C: Newer source with same (origin, authority) syncs attribution_source_client_id.
    same_auth_dir = tmp_path / "same_auth_src"
    same_auth_dir.mkdir()
    sim_c, farm_c, lane_c = _holding(same_auth_dir, side=side)
    alias_c = _adopt(sim_c, farm_c).client_id
    _scanner_row(lane_c, side=side)
    execution.restore_guards(farm_c, tiers._broker_positions(sim_c))
    with pf.open_bounded_duckdb(lane_c.duckdb_path) as db:
        db.execute(
            "INSERT INTO paper_entry_decisions "
            "(client_order_id,symbol,side,initial_stop,natr_pct,session,"
            "origin,entry_authority,decided_at) "
            "SELECT 'source-b',symbol,side,initial_stop,natr_pct,session,"
            "origin,entry_authority,decided_at+INTERVAL '1 day' "
            "FROM paper_entry_decisions WHERE client_order_id='scanner-parent'"
        )
    execution.restore_guards(farm_c, tiers._broker_positions(sim_c))
    with pf.open_bounded_duckdb(lane_c.duckdb_path, read_only=True) as db:
        synced = db.execute(
            "SELECT attribution_source_client_id, prior_origin, prior_entry_authority "
            "FROM paper_entry_decisions WHERE client_order_id=?",
            [alias_c],
        ).fetchone()
    assert synced == ("source-b", "ADOPTED_EXTERNAL_POSITION", "OWNER_ADOPTED")


# ---------------------------------------------------------------------------
# Round-6 regression suite (P0-1..P0-3, P1-1..P1-4) — full LONG & SHORT parity
# ---------------------------------------------------------------------------


def _submit_broker_scanner_parent(
    sim, lane, *, side: str = "LONG", cid: str = "scanner-broker-parent"
) -> None:
    """Submit a real 1-share broker-backed GTC OTO scanner order and persist its open ledger row."""
    from alpaca.trading.enums import OrderClass
    from alpaca.trading.requests import StopLossRequest

    sim.set_price("NVDA", "100")
    sim.submit_order(
        LimitOrderRequest(
            symbol="NVDA",
            qty=1,
            side=OrderSide.BUY if side == "LONG" else OrderSide.SELL,
            limit_price=101.0 if side == "LONG" else 99.0,
            time_in_force=TimeInForce.GTC,
            order_class=OrderClass.OTO,
            stop_loss=StopLossRequest(stop_price=float(_mirror(side, "98"))),
            client_order_id=cid,
        )
    )
    _open_row(
        lane,
        cid,
        side=side,
        origin=SCANNER,
        authority="OPERATOR_CONFIRMED",
    )
    with pf.open_bounded_duckdb(lane.duckdb_path) as db:
        db.execute(
            "UPDATE paper_entry_decisions SET entry_qty=1, session='RTH', adopted_external=false "
            "WHERE client_order_id=?",
            [cid],
        )


@pytest.mark.parametrize("side", ["LONG", "SHORT"])
@pytest.mark.parametrize("phase", ["cold", "warm", "startup"])
@pytest.mark.parametrize("trigger", [True, False])
def test_r6_p0_1_ordinary_broker_parent_replacement_never_liquidates_owner(
    tmp_path, monkeypatch, side, phase, trigger
):
    """P0-1: A filled ordinary broker-backed scanner order with persisted trigger or crossed
    stop closed between polls and replaced by 3 owner shares on the same side NEVER liquidates
    the owner's shares across warm restore, cold restore, or supervisor startup."""
    live = tmp_path / "live"
    live.mkdir()
    sim = tiers._live_sim(session="RTH", start=datetime(2026, 11, 30, 16, tzinfo=UTC))
    farm, lane = tiers._live_farm(live, sim)
    _submit_broker_scanner_parent(sim, lane, side=side)
    initial_guards = execution.restore_guards(farm, tiers._broker_positions(sim))
    old = initial_guards["NVDA"]
    assert old._synthetic_parent is False
    old.triggered = trigger
    old.stop = _mirror(side, "100.50")
    old.save()
    sim.close_all_positions(cancel_orders=True)
    assert tiers._position_qty(sim, "NVDA") == 0
    owner_qty = 3 if side == "LONG" else -3
    sim.open_position("NVDA", owner_qty, "100")
    before = len(sim.calls("submit_order"))
    if phase == "startup":
        monkeypatch.setenv("TIER0_LIVE_MICRO_1SHARE_ENABLED", "true")
        _supervisor_start(monkeypatch, live, sim, prints=4)
    else:
        guards, _ = _warm_pass(
            farm, {} if phase == "cold" else {"NVDA": old}, tiers._broker_positions(sim)
        )
        fresh = guards["NVDA"]
        assert fresh.triggered is False
        assert fresh.lifecycle_id != old.lifecycle_id
        for _ in range(3):
            tiers._tick(fresh, "100", "RTH")
            sim.advance(1)
    assert _exit_orders(sim, before) == []
    assert tiers._position_qty(sim, "NVDA") == owner_qty
    assert tiers._stop_cover_qty(sim, "NVDA") == 3


@pytest.mark.parametrize("side", ["LONG", "SHORT"])
@pytest.mark.parametrize("row_kind", ["adopted", "broker_parent"])
def test_r6_p0_2_lagging_fill_history_never_liquidates_replacement_owner(
    tmp_path, monkeypatch, side, row_kind
):
    """P0-2: Lagging fill history reconstructing only the prior 1-share leg (even with matching
    leg anchor) while broker positions report 3 owner shares treats continuity as broken and
    preserves all 3 owner shares on both adopted and broker-backed parent rows."""
    sim = tiers._live_sim(session="RTH", start=datetime(2026, 11, 30, 16, tzinfo=UTC))
    farm, lane = tiers._live_farm(tmp_path, sim)
    if row_kind == "adopted":
        sim.set_price("NVDA", "100")
        sim.open_position("NVDA", 1 if side == "LONG" else -1, "100")
        _scanner_row(lane, side=side, initial=_mirror(side, "98"))
        old = _adopt(sim, farm)
    else:
        _submit_broker_scanner_parent(sim, lane, side=side)
        old = execution.restore_guards(farm, tiers._broker_positions(sim))["NVDA"]
    old.triggered = True
    old.stop = _mirror(side, "100.50")
    old.save()
    # Snapshot lagging 1-share fill history before closing and opening 3 replacement shares.
    from alpaca.trading.enums import QueryOrderStatus
    from alpaca.trading.requests import GetOrdersRequest

    lagging_hist = list(
        sim.get_orders(GetOrdersRequest(status=QueryOrderStatus.ALL, symbols=["NVDA"], limit=500))
    )
    assert lagging_hist
    sim.close_all_positions(cancel_orders=True)
    owner_qty = 3 if side == "LONG" else -3
    sim.open_position("NVDA", owner_qty, "100")
    real_get_orders = sim.get_orders

    def lagging_get_orders(req=None):
        if req is not None and getattr(req, "status", None) == QueryOrderStatus.ALL:
            return list(lagging_hist)
        return real_get_orders(req)

    monkeypatch.setattr(sim, "get_orders", lagging_get_orders)
    before = len(sim.calls("submit_order"))
    guards, _ = _warm_pass(farm, {"NVDA": old}, tiers._broker_positions(sim))
    fresh = guards["NVDA"]
    assert fresh.triggered is False
    assert fresh.lifecycle_id != old.lifecycle_id
    for _ in range(3):
        tiers._tick(fresh, "100", "RTH")
        sim.advance(1)
    assert _exit_orders(sim, before) == []
    assert tiers._position_qty(sim, "NVDA") == owner_qty
    assert tiers._stop_cover_qty(sim, "NVDA") == 3


@pytest.mark.parametrize("side", ["LONG", "SHORT"])
@pytest.mark.parametrize("coverage_case", ["missing_stop", "partial_stop"])
def test_r6_p0_3_exhausted_exit_ladder_restores_missing_and_partial_native_stops(
    tmp_path, side, coverage_case
):
    """P0-3: On EXIT_LADDER_EXHAUSTED (all 15 exit IDs spent), full native stop coverage is
    restored while triggered/flattening for both missing stop (0/2) and partial stop (1/2)."""
    sim = tiers._live_sim(session="RTH", start=datetime(2026, 11, 30, 16, tzinfo=UTC))
    sim.set_price("NVDA", "100")
    sim.open_position("NVDA", 2 if side == "LONG" else -2, "100")
    farm, _lane = tiers._live_farm(tmp_path, sim)
    guards_init: dict[str, execution.Guard] = {}
    execution.adopt_unmanaged_broker_positions(
        farm, guards_init, positions=tiers._broker_positions(sim), session="RTH", now_utc=sim.now
    )
    guard = guards_init["NVDA"]
    assert tiers._stop_cover_qty(sim, "NVDA") == 2
    # Release initial stop so all 15 exit ladder client IDs can be submitted and cancelled.
    for st in tiers._resting_stops(sim, "NVDA"):
        sim.external_cancel(st.id)
    stem = guard._order_id_stem()
    exit_side = OrderSide.SELL if side == "LONG" else OrderSide.BUY
    max_orders = execution.MAX_SUPERVISED_EXIT_ATTEMPTS + execution.CLOSE_RUNG_MAX_ATTEMPTS
    for i in range(max_orders):
        cid = (
            f"{execution._HARNESS_EXIT_PREFIX}{stem}"
            if i == 0
            else f"{execution._HARNESS_EXIT_PREFIX}{stem}-{i}"
        )
        o = sim.submit_order(
            LimitOrderRequest(
                symbol="NVDA",
                qty=1,
                side=exit_side,
                time_in_force=TimeInForce.DAY,
                limit_price=float(_mirror(side, "120")),
                client_order_id=cid,
            )
        )
        sim.cancel_order_by_id(o.id)
    # Leave either 0 stops (missing_stop) or a 1-share partial cover against 2 held shares.
    if coverage_case == "partial_stop":
        from alpaca.trading.requests import StopOrderRequest

        sim.submit_order(
            StopOrderRequest(
                symbol="NVDA",
                qty=1,
                side=exit_side,
                stop_price=98.5 if side == "LONG" else 101.5,
                time_in_force=TimeInForce.GTC,
            )
        )
        assert tiers._stop_cover_qty(sim, "NVDA") == 1
    else:
        assert tiers._stop_cover_qty(sim, "NVDA") == 0
    guard.fetch()
    guard.reverse_flatten = True
    guard.last_stop_replace_mono = 0.0
    for _ in range(4):
        tiers._tick(guard, "100", "RTH")
        sim.advance(1)
    assert guard.protection_fault_code == "EXIT_LADDER_EXHAUSTED"
    assert abs(tiers._position_qty(sim, "NVDA")) == 2
    assert tiers._stop_cover_qty(sim, "NVDA") == 2


@pytest.mark.parametrize("side", ["LONG", "SHORT"])
@pytest.mark.parametrize("fault", [500, "timeout"])
def test_r6_p1_1_ambiguous_authority_preserved_across_adoption_handoff(
    tmp_path, monkeypatch, side, fault
):
    """P1-1: Legacy OWNER_ADOPTED alias + failing parent lookup + unreadable fill history +
    stored trigger hands off to adoption while preserving restricted AUTONOMOUS authority."""
    sim, farm, lane = _holding(tmp_path, side=side)
    _open_row(
        lane,
        "adopted-legacy",
        side=side,
        origin="ADOPTED_EXTERNAL_POSITION",
        authority="OWNER_ADOPTED",
        triggered=True,
    )
    _scanner_row(lane, side=side)
    sim.fail_next("get_order_by_client_id", fault)
    real_get_orders = sim.get_orders
    from alpaca.trading.enums import QueryOrderStatus

    def fail_fill_history(req=None):
        if req is not None and getattr(req, "status", None) == QueryOrderStatus.ALL:
            raise TimeoutError("simulated fill history timeout")
        return real_get_orders(req)

    monkeypatch.setattr(sim, "get_orders", fail_fill_history)
    guards, _ = _warm_pass(farm, {}, tiers._broker_positions(sim))
    rebuilt = guards["NVDA"]
    assert rebuilt.entry_authority == "AUTONOMOUS"
    assert rebuilt.triggered is False
    assert tiers._stop_cover_qty(sim, "NVDA") == 1


@pytest.mark.parametrize("side", ["LONG", "SHORT"])
@pytest.mark.parametrize("fault", [500, "timeout"])
def test_r6_p1_2_recovered_scanner_lookup_reconciles_already_linked_alias(tmp_path, side, fault):
    """P1-2: Error -> 404 -> recovered real parent lookup reconciles the already-linked alias
    as one lifecycle without raising overlap, while unrelated unlinked rows still raise."""
    sim = tiers._live_sim(session="RTH", start=datetime(2026, 11, 30, 16, tzinfo=UTC))
    farm, lane = tiers._live_farm(tmp_path, sim)
    _submit_broker_scanner_parent(sim, lane, side=side, cid="src-linked")
    _open_row(
        lane,
        "adopted-legacy",
        side=side,
        origin="ADOPTED_EXTERNAL_POSITION",
        authority="OWNER_ADOPTED",
    )
    positions = tiers._broker_positions(sim)
    # Pass 1: lookup error -> AUTONOMOUS.
    sim.fail_next("get_order_by_client_id", fault)
    g1, _ = _warm_pass(farm, {}, positions)
    assert g1["NVDA"].entry_authority == "AUTONOMOUS"
    # Pass 2: lookup 404 -> alias linked to src-linked at OPERATOR_CONFIRMED.
    sim.fail_next("get_order_by_client_id", 404)
    g2, _ = _warm_pass(farm, g1, positions)
    assert g2["NVDA"].entry_authority == "OPERATOR_CONFIRMED"
    assert g2["NVDA"].client_id == "adopted-legacy"
    # Pass 3: parent lookup recovers and returns real filled order -> single lifecycle, no error!
    g3, _ = _warm_pass(farm, g2, positions)
    assert g3["NVDA"].client_id == "adopted-legacy"
    assert g3["NVDA"].entry_authority == "OPERATOR_CONFIRMED"
    assert tiers._stop_cover_qty(sim, "NVDA") == 1

    # Control: genuinely unrelated unlinked alias + known broker order STILL raises overlap!
    ctrl_dir = tmp_path / "unrelated"
    ctrl_dir.mkdir()
    sim_u = tiers._live_sim(session="RTH", start=datetime(2026, 11, 30, 16, tzinfo=UTC))
    farm_u, lane_u = tiers._live_farm(ctrl_dir, sim_u)
    _submit_broker_scanner_parent(sim_u, lane_u, side=side, cid="src-unrelated")
    _open_row(
        lane_u,
        "adopted-unlinked",
        side=side,
        origin="ADOPTED_EXTERNAL_POSITION",
        authority="OWNER_ADOPTED",
    )
    with pytest.raises(PermissionError, match="Overlapping managed paper orders"):
        execution.restore_guards(farm_u, tiers._broker_positions(sim_u))


@pytest.mark.parametrize("side", ["LONG", "SHORT"])
@pytest.mark.parametrize("path", ["ordinary_parent_empty_snapshot", "adopted_tick_exit_404"])
def test_r6_p1_3_single_flat_read_never_retires_ordinary_parent_or_tick_exit_fetch(
    tmp_path, side, path
):
    """P1-3: Single uncorroborated flat read never retires scanner identity on either an
    ordinary filled broker-backed parent OR a tick-driven adopted exit-ladder fetch."""
    sim = tiers._live_sim(session="RTH", start=datetime(2026, 11, 30, 16, tzinfo=UTC))
    farm, lane = tiers._live_farm(tmp_path, sim)
    if path == "ordinary_parent_empty_snapshot":
        _submit_broker_scanner_parent(sim, lane, side=side, cid="scanner-parent")
        for st in tiers._resting_stops(sim, "NVDA"):
            sim.external_cancel(st.id)
        # Single bogus empty position snapshot while broker still holds the share.
        execution.restore_guards(farm, {lane.account: {}})
        assert tiers._open_ledger_rows(lane) == 1
        guards, _ = _warm_pass(farm, {}, tiers._broker_positions(sim))
        tiers._cover(farm, guards, "RTH")
        assert guards["NVDA"].entry_authority == "OPERATOR_CONFIRMED"
        assert guards["NVDA"].entry_origin == SCANNER
        assert tiers._stop_cover_qty(sim, "NVDA") == 1
    else:
        sim.set_price("NVDA", "100")
        sim.open_position("NVDA", 1 if side == "LONG" else -1, "100")
        _scanner_row(lane, side=side)
        guard = _adopt(sim, farm)
        assert guard.entry_authority == "OPERATOR_CONFIRMED"
        # Inject ONE transient 404 on get_open_position during triggered tick exit fetch.
        guard.triggered = True
        guard.last_exit_check = 0.0
        guard.checked = 0.0
        sim.fail_next("get_open_position", 404, times=1)
        tiers._tick(guard, _mirror(side, "97"), "RTH")
        assert guard.lifecycle_closed is False
        assert tiers._open_ledger_rows(lane) == 1
        guards, _ = _warm_pass(farm, {}, tiers._broker_positions(sim))
        assert guards["NVDA"].entry_authority == "OPERATOR_CONFIRMED"
        # Genuine closure DOES retire the row cleanly.
        sim.close_all_positions(cancel_orders=True)
        assert execution.restore_guards(farm, tiers._broker_positions(sim)) == {}
        assert tiers._open_ledger_rows(lane) == 0


@pytest.mark.parametrize("side", ["LONG", "SHORT"])
def test_r6_p1_4_post_io_transaction_never_commits_superseded_owner_source(
    tmp_path, monkeypatch, side
):
    """P1-4: Inserting a newer scanner source while unlocked lookup of an older owner source
    is in flight never commits the superseded OWNER_LINEAGE source."""
    sim, farm, lane = _holding(tmp_path, side=side)
    _open_row(
        lane,
        "adopted-legacy",
        side=side,
        origin="ADOPTED_EXTERNAL_POSITION",
        authority="OWNER_ADOPTED",
    )
    _open_row(
        lane,
        "src-owner-older",
        side=side,
        origin="TV_HALF_AUTO_CONFIRMED",
        authority="OWNER_LINEAGE",
        decided_at="2026-11-20",
    )
    with pf.open_bounded_duckdb(lane.duckdb_path) as db:
        db.execute(
            "UPDATE paper_entry_decisions SET adopted_external=false "
            "WHERE client_order_id='src-owner-older'"
        )
    orig_lookup = sim.get_order_by_client_id
    inserted = False
    ledger_free_during_io = []

    def insert_newer_scanner_mid_io(cid):
        nonlocal inserted
        ledger_free_during_io.append(_ledger_free(lane.duckdb_path))
        if not inserted and cid == "src-owner-older":
            inserted = True
            _open_row(
                lane,
                "src-scanner-newer",
                side=side,
                origin=SCANNER,
                authority="OPERATOR_CONFIRMED",
                decided_at="2026-11-25",
            )
            with pf.open_bounded_duckdb(lane.duckdb_path) as db:
                db.execute(
                    "UPDATE paper_entry_decisions SET adopted_external=false "
                    "WHERE client_order_id='src-scanner-newer'"
                )
        return orig_lookup(cid)

    monkeypatch.setattr(sim, "get_order_by_client_id", insert_newer_scanner_mid_io)
    positions = tiers._broker_positions(sim)
    # Pass 1: stale owner source must NOT be committed; alias stays restricted AUTONOMOUS.
    g1 = execution.restore_guards(farm, positions)
    assert ledger_free_during_io == [True]
    assert g1["NVDA"].entry_authority == "AUTONOMOUS"
    with pf.open_bounded_duckdb(lane.duckdb_path, read_only=True) as db:
        row1 = db.execute(
            "SELECT origin, entry_authority, attribution_source_client_id "
            "FROM paper_entry_decisions WHERE client_order_id='adopted-legacy'"
        ).fetchone()
    assert row1 != ("TV_HALF_AUTO_CONFIRMED", "OWNER_LINEAGE", "src-owner-older")
    # Pass 2: newer scanner source wins cleanly.
    g2 = execution.restore_guards(farm, positions)
    assert g2["NVDA"].entry_authority == "OPERATOR_CONFIRMED"
    assert g2["NVDA"].entry_origin == SCANNER
    with pf.open_bounded_duckdb(lane.duckdb_path, read_only=True) as db:
        row2 = db.execute(
            "SELECT origin, entry_authority, attribution_source_client_id "
            "FROM paper_entry_decisions WHERE client_order_id='adopted-legacy'"
        ).fetchone()
    assert row2 == (SCANNER, "OPERATOR_CONFIRMED", "src-scanner-newer")


# ---------------------------------------------------------------------------
# Round-7 regression suite (P0-1..P0-5, P1-1..P1-3) — full LONG & SHORT parity
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("side", ["LONG", "SHORT"])
@pytest.mark.parametrize("row_kind", ["adopted", "broker_parent"])
def test_r7_p0_1_trade_print_before_restore_never_liquidates_replacement_owner(
    tmp_path, side, row_kind
):
    """P0-1: Trade prints arriving at an existing triggered 1-share guard AFTER external close
    and 3-share owner replacement (before next restore) NEVER liquidate the replacement."""
    sim = tiers._live_sim(session="RTH", start=datetime(2026, 11, 30, 16, tzinfo=UTC))
    farm, lane = tiers._live_farm(tmp_path, sim)
    if row_kind == "adopted":
        sim.set_price("NVDA", "100")
        sim.open_position("NVDA", 1 if side == "LONG" else -1, "100")
        _scanner_row(lane, side=side, initial=_mirror(side, "98"))
        guard = _adopt(sim, farm)
    else:
        _submit_broker_scanner_parent(sim, lane, side=side)
        guard = execution.restore_guards(farm, tiers._broker_positions(sim))["NVDA"]
    guard.triggered = True
    guard.stop = _mirror(side, "100.50")
    guard.save()
    sim.close_all_positions(cancel_orders=True)
    assert tiers._position_qty(sim, "NVDA") == 0
    owner_qty = 3 if side == "LONG" else -3
    sim.open_position("NVDA", owner_qty, "100")
    before = len(sim.calls("submit_order"))
    # Deliver trade prints directly to the existing triggered guard BEFORE any restore runs!
    for _ in range(4):
        guard.last_exit_check = 0.0
        tiers._tick(guard, "100", "RTH")
        sim.advance(1)
    assert _exit_orders(sim, before) == []
    assert tiers._position_qty(sim, "NVDA") == owner_qty
    assert guard.triggered is False
    assert guard.lifecycle_closed is True


@pytest.mark.parametrize("side", ["LONG", "SHORT"])
def test_r7_p0_2_unparseable_ordinary_parent_snapshot_holds_destructive_actions(tmp_path, side):
    """P0-2: An Alpaca-validated position with avg_entry_price='0' and current_price=None on
    an ordinary broker-backed parent NEVER bypasses continuity checks or liquidates 3 shares."""
    from alpaca.trading.models import Position

    sim = tiers._live_sim(session="RTH", start=datetime(2026, 11, 30, 16, tzinfo=UTC))
    farm, lane = tiers._live_farm(tmp_path, sim)
    _submit_broker_scanner_parent(sim, lane, side=side)
    old = execution.restore_guards(farm, tiers._broker_positions(sim))["NVDA"]
    old.triggered = True
    old.stop = _mirror(side, "100.50")
    old.save()
    sim.close_all_positions(cancel_orders=True)
    owner_qty = 3 if side == "LONG" else -3
    sim.open_position("NVDA", owner_qty, "100")
    bad_pos = Position.model_validate(
        {
            "asset_id": "00000000-0000-0000-0000-000000000001",
            "symbol": "NVDA",
            "exchange": "NASDAQ",
            "asset_class": "us_equity",
            "avg_entry_price": "0",
            "qty": str(owner_qty),
            "side": "long" if side == "LONG" else "short",
            "market_value": None,
            "cost_basis": "0",
            "unrealized_pl": None,
            "unrealized_plpc": None,
            "unrealized_intraday_pl": None,
            "unrealized_intraday_plpc": None,
            "current_price": None,
            "lastday_price": None,
            "change_today": None,
        }
    )
    # Pass 1: unparseable price snapshot retains journal and installs NO triggered guard.
    g_bad = execution.restore_guards(farm, {lane.account: {"NVDA": bad_pos}})
    assert "NVDA" not in g_bad
    assert tiers._open_ledger_rows(lane) == 1
    # Pass 2: valid snapshot runs continuity check, hands off to adoption, preserves all 3 shares.
    before = len(sim.calls("submit_order"))
    g_ok, _ = _warm_pass(farm, g_bad, tiers._broker_positions(sim))
    fresh = g_ok["NVDA"]
    assert fresh.triggered is False
    for _ in range(3):
        tiers._tick(fresh, "100", "RTH")
        sim.advance(1)
    assert _exit_orders(sim, before) == []
    assert tiers._position_qty(sim, "NVDA") == owner_qty
    assert tiers._stop_cover_qty(sim, "NVDA") == 3


@pytest.mark.parametrize("side", ["LONG", "SHORT"])
@pytest.mark.parametrize("row_kind", ["adopted", "broker_parent"])
def test_r7_p0_3_stale_equal_qty_fill_cannot_override_contradictory_cost_basis(
    tmp_path, monkeypatch, side, row_kind
):
    """P0-3: Lagging equal-quantity fills ($100) with matching anchor NEVER override a
    contradictory broker cost basis ($101 LONG / $99 SHORT) to liquidate the replacement."""
    from alpaca.trading.enums import QueryOrderStatus
    from alpaca.trading.requests import GetOrdersRequest

    sim = tiers._live_sim(session="RTH", start=datetime(2026, 11, 30, 16, tzinfo=UTC))
    farm, lane = tiers._live_farm(tmp_path, sim)
    if row_kind == "adopted":
        sim.set_price("NVDA", "100")
        sim.open_position("NVDA", 1 if side == "LONG" else -1, "100")
        _scanner_row(lane, side=side, initial=_mirror(side, "98"))
        old = _adopt(sim, farm)
    else:
        _submit_broker_scanner_parent(sim, lane, side=side)
        old = execution.restore_guards(farm, tiers._broker_positions(sim))["NVDA"]
    old.triggered = True
    old.stop = _mirror(side, "100.50")
    old.save()
    lagging_hist = list(
        sim.get_orders(GetOrdersRequest(status=QueryOrderStatus.ALL, symbols=["NVDA"], limit=500))
    )
    assert lagging_hist
    sim.close_all_positions(cancel_orders=True)
    new_px = "101" if side == "LONG" else "99"
    sim.set_price("NVDA", new_px)
    sim.open_position("NVDA", 1 if side == "LONG" else -1, new_px)
    real_get_orders = sim.get_orders

    def lagging_orders(req=None):
        if req is not None and getattr(req, "status", None) == QueryOrderStatus.ALL:
            return list(lagging_hist)
        return real_get_orders(req)

    monkeypatch.setattr(sim, "get_orders", lagging_orders)
    before = len(sim.calls("submit_order"))
    guards, _ = _warm_pass(farm, {"NVDA": old}, tiers._broker_positions(sim))
    fresh = guards["NVDA"]
    assert fresh.triggered is False
    assert fresh.lifecycle_id != old.lifecycle_id
    for _ in range(3):
        tiers._tick(fresh, new_px, "RTH")
        sim.advance(1)
    assert _exit_orders(sim, before) == []
    assert tiers._position_qty(sim, "NVDA") == (1 if side == "LONG" else -1)
    assert tiers._stop_cover_qty(sim, "NVDA") == 1


@pytest.mark.parametrize("side", ["LONG", "SHORT"])
def test_r7_p0_4_stale_final_exit_on_15th_id_restores_full_native_stop_coverage(tmp_path, side):
    """P0-4: Spending the first 14 exit IDs and leaving a stale 1-share extended-hours limit
    on the 15th (last) ID settles the stale exit and restores 2/2 native stop coverage."""
    sim = tiers._live_sim(session="PRE_MARKET", start=datetime(2026, 11, 30, 13, tzinfo=UTC))
    sim.set_price("NVDA", "100")
    sim.open_position("NVDA", 2 if side == "LONG" else -2, "100")
    farm, _lane = tiers._live_farm(tmp_path, sim)
    guards: dict[str, execution.Guard] = {}
    execution.adopt_unmanaged_broker_positions(
        farm, guards, positions=tiers._broker_positions(sim), session="PRE_MARKET", now_utc=sim.now
    )
    guard = guards["NVDA"]
    stem = guard._order_id_stem()
    exit_side = OrderSide.SELL if side == "LONG" else OrderSide.BUY
    max_orders = execution.MAX_SUPERVISED_EXIT_ATTEMPTS + execution.CLOSE_RUNG_MAX_ATTEMPTS
    for i in range(max_orders - 1):
        cid = (
            f"{execution._HARNESS_EXIT_PREFIX}{stem}"
            if i == 0
            else f"{execution._HARNESS_EXIT_PREFIX}{stem}-{i}"
        )
        o = sim.submit_order(
            LimitOrderRequest(
                symbol="NVDA",
                qty=1,
                side=exit_side,
                time_in_force=TimeInForce.DAY,
                limit_price=float(_mirror(side, "120")),
                extended_hours=True,
                client_order_id=cid,
            )
        )
        sim.cancel_order_by_id(o.id)
    # Leave a stale 1-share extended-hours limit on the 15th (last) ID.
    last_cid = f"{execution._HARNESS_EXIT_PREFIX}{stem}-{max_orders - 1}"
    sim.submit_order(
        LimitOrderRequest(
            symbol="NVDA",
            qty=1,
            side=exit_side,
            time_in_force=TimeInForce.DAY,
            limit_price=float(_mirror(side, "120")),
            extended_hours=True,
            client_order_id=last_cid,
        )
    )
    sim.set_session("RTH")
    guard.triggered = True
    guard.last_stop_replace_mono = 0.0
    for _ in range(5):
        guard.last_exit_check = 0.0
        tiers._tick(guard, "100", "RTH")
        sim.advance(1)
    for _ in range(2):
        execution.ensure_native_protective_stops(farm, guards, session="RTH", now_utc=sim.now)
        sim.advance(1)
    assert guard.protection_fault_code == "EXIT_LADDER_EXHAUSTED"
    assert abs(tiers._position_qty(sim, "NVDA")) == 2
    assert tiers._stop_cover_qty(sim, "NVDA") == 2


@pytest.mark.parametrize("side", ["LONG", "SHORT"])
def test_r7_p0_5_retained_regt_trim_target_never_caps_exhausted_ladder_protection(tmp_path, side):
    """P0-5: A retained unsubmitted Reg-T trim target (1 share) with 2 held shares and 15
    terminal exit IDs NEVER caps exhausted-ladder native stop coverage below 2/2 shares."""
    sim = tiers._live_sim(session="RTH", start=datetime(2026, 11, 30, 16, tzinfo=UTC))
    sim.set_price("NVDA", "100")
    sim.open_position("NVDA", 2 if side == "LONG" else -2, "100")
    farm, _lane = tiers._live_farm(tmp_path, sim)
    guards: dict[str, execution.Guard] = {}
    execution.adopt_unmanaged_broker_positions(
        farm, guards, positions=tiers._broker_positions(sim), session="RTH", now_utc=sim.now
    )
    guard = guards["NVDA"]
    for st in tiers._resting_stops(sim, "NVDA"):
        sim.external_cancel(st.id)
    stem = guard._order_id_stem()
    exit_side = OrderSide.SELL if side == "LONG" else OrderSide.BUY
    max_orders = execution.MAX_SUPERVISED_EXIT_ATTEMPTS + execution.CLOSE_RUNG_MAX_ATTEMPTS
    for i in range(max_orders):
        cid = (
            f"{execution._HARNESS_EXIT_PREFIX}{stem}"
            if i == 0
            else f"{execution._HARNESS_EXIT_PREFIX}{stem}-{i}"
        )
        o = sim.submit_order(
            LimitOrderRequest(
                symbol="NVDA",
                qty=1,
                side=exit_side,
                time_in_force=TimeInForce.DAY,
                limit_price=float(_mirror(side, "120")),
                client_order_id=cid,
            )
        )
        sim.cancel_order_by_id(o.id)
    guard.fetch()
    guard.regt_trim_target_qty = 1
    guard.reverse_flatten = True
    guard.last_stop_replace_mono = 0.0
    for _ in range(5):
        guard.last_exit_check = 0.0
        tiers._tick(guard, "100", "RTH")
        sim.advance(1)
    for _ in range(2):
        execution.ensure_native_protective_stops(farm, guards, session="RTH", now_utc=sim.now)
        sim.advance(1)
    assert guard.protection_fault_code == "EXIT_LADDER_EXHAUSTED"
    assert abs(tiers._position_qty(sim, "NVDA")) == 2
    assert tiers._stop_cover_qty(sim, "NVDA") == 2


@pytest.mark.parametrize("side", ["LONG", "SHORT"])
def test_r7_p1_1_linked_alias_does_not_suppress_unrelated_second_filled_parent(tmp_path, side):
    """P1-1: Recognizing one linked (alias, source) pair MUST NOT suppress an unrelated second
    filled broker-backed scanner parent on the same (symbol, side)."""
    sim = tiers._live_sim(session="RTH", start=datetime(2026, 11, 30, 16, tzinfo=UTC))
    farm, lane = tiers._live_farm(tmp_path, sim)
    _submit_broker_scanner_parent(sim, lane, side=side, cid="src-older")
    for st in tiers._resting_stops(sim, "NVDA"):
        sim.external_cancel(st.id)
    _submit_broker_scanner_parent(sim, lane, side=side, cid="src-newer")
    with pf.open_bounded_duckdb(lane.duckdb_path) as db:
        db.execute(
            "UPDATE paper_entry_decisions SET decided_at='2026-11-20' "
            "WHERE client_order_id='src-older'"
        )
        db.execute(
            "UPDATE paper_entry_decisions SET decided_at='2026-11-25' "
            "WHERE client_order_id='src-newer'"
        )
    _open_row(
        lane,
        "adopted-linked",
        side=side,
        origin=SCANNER,
        authority="OPERATOR_CONFIRMED",
        source="src-newer",
    )
    with pytest.raises(PermissionError, match="Overlapping managed paper orders"):
        execution.restore_guards(farm, tiers._broker_positions(sim))


@pytest.mark.parametrize("side", ["LONG", "SHORT"])
def test_r7_p1_2_single_empty_list_never_archives_unlinked_ambiguous_legacy_alias(tmp_path, side):
    """P1-2: A single empty inventory list NEVER archives an unlinked ambiguous legacy alias
    whose scanner parent lookup failed while the live share and native stop still exist."""
    sim, farm, lane = _holding(tmp_path, side=side)
    _open_row(
        lane,
        "adopted-legacy",
        side=side,
        origin="ADOPTED_EXTERNAL_POSITION",
        authority="OWNER_ADOPTED",
    )
    _scanner_row(lane, side=side)
    # Pass 1: parent lookup fails -> alias rebuilt at restricted AUTONOMOUS with native stop.
    sim.fail_next("get_order_by_client_id", 500)
    g1, _ = _warm_pass(farm, {}, tiers._broker_positions(sim))
    tiers._cover(farm, g1, "RTH")
    assert g1["NVDA"].entry_authority == "AUTONOMOUS"
    assert tiers._stop_cover_qty(sim, "NVDA") == 1
    # Pass 2: parent lookup fails again AND broker returns a single empty inventory list.
    sim.fail_next("get_order_by_client_id", 500)
    execution.restore_guards(farm, {lane.account: {}}, existing_guards=g1)
    assert tiers._open_ledger_rows(lane) == 2
    with pf.open_bounded_duckdb(lane.duckdb_path, read_only=True) as db:
        alias_state = db.execute(
            "SELECT closed_at, held_flat_at FROM paper_entry_decisions "
            "WHERE client_order_id='adopted-legacy'"
        ).fetchone()
    assert alias_state is not None and alias_state[0] is None and alias_state[1] is not None
    assert tiers._stop_cover_qty(sim, "NVDA") == 1


@pytest.mark.parametrize("side", ["LONG", "SHORT"])
def test_r7_p1_3_invalid_direct_position_nan_never_corroborates_false_flat(
    tmp_path, monkeypatch, side
):
    """P1-3: Returning an Alpaca Position with qty='NaN' on direct get_open_position lookup
    NEVER corroborates flat closure of a held ordinary scanner parent."""
    from alpaca.trading.models import Position

    sim = tiers._live_sim(session="RTH", start=datetime(2026, 11, 30, 16, tzinfo=UTC))
    farm, lane = tiers._live_farm(tmp_path, sim)
    _submit_broker_scanner_parent(sim, lane, side=side, cid="scanner-parent")
    for st in tiers._resting_stops(sim, "NVDA"):
        sim.external_cancel(st.id)
    # Pass 1: first empty list marks row held_flat_at without retiring.
    execution.restore_guards(farm, {lane.account: {}})
    assert tiers._open_ledger_rows(lane) == 1
    # Pass 2: second empty list + invalid NaN position from direct lookup MUST NOT retire row.
    nan_pos = Position.model_validate(
        {
            "asset_id": "00000000-0000-0000-0000-000000000001",
            "symbol": "NVDA",
            "exchange": "NASDAQ",
            "asset_class": "us_equity",
            "avg_entry_price": "100",
            "qty": "NaN",
            "side": "long" if side == "LONG" else "short",
            "market_value": "0",
            "cost_basis": "100",
            "unrealized_pl": "0",
            "unrealized_plpc": "0",
            "unrealized_intraday_pl": "0",
            "unrealized_intraday_plpc": "0",
            "current_price": "100",
            "lastday_price": "100",
            "change_today": "0",
        }
    )
    orig_get_pos = sim.get_open_position
    monkeypatch.setattr(sim, "get_open_position", lambda _sym: nan_pos)
    execution.restore_guards(farm, {lane.account: {}})
    assert tiers._open_ledger_rows(lane) == 1
    # Restore real get_open_position and verify scanner identity survived intact.
    monkeypatch.setattr(sim, "get_open_position", orig_get_pos)
    guards, _ = _warm_pass(farm, {}, tiers._broker_positions(sim))
    assert guards["NVDA"].entry_authority == "OPERATOR_CONFIRMED"
    assert guards["NVDA"].entry_origin == SCANNER


@pytest.mark.parametrize("side", ["LONG", "SHORT"])
@pytest.mark.parametrize("guard_kind", ["ordinary", "adopted"])
def test_r8_p0_1_empty_orders_page_never_liquidates_equal_price_replacement(
    tmp_path, monkeypatch, side, guard_kind
):
    """R8 P0-1: Empty ALL-orders page NEVER liquidates an equal-price replacement share across
    ordinary/adopted x LONG/SHORT, and empty history without activities holds fail-closed."""
    sim = tiers._live_sim(session="RTH", start=datetime(2026, 11, 30, 16, tzinfo=UTC))
    farm, lane = tiers._live_farm(tmp_path, sim)
    if guard_kind == "ordinary":
        _submit_broker_scanner_parent(sim, lane, side=side, cid="scanner-r8-p0-1")
        guard = execution.restore_guards(farm, tiers._broker_positions(sim))["NVDA"]
    else:
        sim.open_position("NVDA", 1 if side == "LONG" else -1, "100.00")
        guard = _adopt(sim, farm)
    assert guard.bound_leg_anchor is not None
    guard.triggered = True
    guard.save()

    # Externally cancel resting stop, close position, and reopen 1 owner share at the SAME $100.
    for st in tiers._resting_stops(sim, "NVDA"):
        sim.external_cancel(st.id)
    guard.child = None
    sim.open_position("NVDA", -1 if side == "LONG" else 1, "100.00")
    sim.open_position("NVDA", 1 if side == "LONG" else -1, "100.00")
    sim.reset_call_log()

    breach = guard.stop - Decimal("0.50") if side == "LONG" else guard.stop + Decimal("0.50")
    sim.set_price("NVDA", str(breach))

    # Case A: get_orders(ALL) returns empty page [] while /account/activities/FILL is healthy.
    with monkeypatch.context() as mp:
        mp.setattr(sim, "get_orders", lambda *_a, **_kw: [])
        for _ in range(5):
            guard.last_exit_check = 0.0
            guard.checked = 0.0
            tiers._tick(guard, breach, "RTH")
            sim.advance(1)
    assert not sim.calls("submit_order")
    assert abs(tiers._position_qty(sim, "NVDA")) == 1
    assert guard.lifecycle_closed is True
    assert guard.triggered is False

    # Case B: BOTH get_orders(ALL) AND /account/activities/FILL return empty [] -> hold fail-closed.
    both_empty_dir = tmp_path / "both_empty"
    both_empty_dir.mkdir()
    sim2 = tiers._live_sim(session="RTH", start=datetime(2026, 11, 30, 16, tzinfo=UTC))
    farm2, lane2 = tiers._live_farm(both_empty_dir, sim2)
    sim2.open_position("NVDA", 1 if side == "LONG" else -1, "100.00")
    guard2 = _adopt(sim2, farm2)
    guard2.triggered = True
    guard2.save()
    for st in tiers._resting_stops(sim2, "NVDA"):
        sim2.external_cancel(st.id)
    guard2.child = None
    sim2.open_position("NVDA", -1 if side == "LONG" else 1, "100.00")
    sim2.open_position("NVDA", 1 if side == "LONG" else -1, "100.00")
    sim2.reset_call_log()
    breach2 = guard2.stop - Decimal("0.50") if side == "LONG" else guard2.stop + Decimal("0.50")
    sim2.set_price("NVDA", str(breach2))
    orig_get2 = sim2.get

    def empty_activities_only(path, *args, **kwargs):
        if "activities/FILL" in str(path):
            return []
        return orig_get2(path, *args, **kwargs)

    with monkeypatch.context() as mp:
        mp.setattr(sim2, "get_orders", lambda *_a, **_kw: [])
        mp.setattr(sim2, "get", empty_activities_only)
        for _ in range(5):
            guard2.last_exit_check = 0.0
            guard2.checked = 0.0
            tiers._tick(guard2, breach2, "RTH")
            sim2.advance(1)
    assert not sim2.calls("submit_order")
    assert abs(tiers._position_qty(sim2, "NVDA")) == 1
    assert guard2.protection_fault_code == "EXIT_BINDING_UNVERIFIED"


@pytest.mark.parametrize("side", ["LONG", "SHORT"])
def test_r8_p0_2_exhausted_15_id_ladder_never_attaches_old_stop_to_replacement(tmp_path, side):
    """R8 P0-2: Exhausted 15-ID ladder checks lifecycle ownership BEFORE acting on any ladder
    branch or attaching old guard stops to a 3-share owner replacement (LONG & SHORT)."""
    from alpaca.trading.enums import OrderSide, TimeInForce
    from alpaca.trading.requests import LimitOrderRequest

    t0 = datetime(2026, 11, 30, 16, 0, tzinfo=UTC)
    sim = tiers._live_sim(session="RTH", start=t0, auto_fill=False)
    sim.open_position("NVDA", 2 if side == "LONG" else -2, "100.00")
    farm, lane = tiers._live_farm(tmp_path, sim)
    (guard,) = execution.adopt_unmanaged_broker_positions(farm, {}, session="RTH")
    guard.stop = Decimal("99.99") if side == "LONG" else Decimal("100.01")
    guard.triggered = True
    guard.save()
    for st in tiers._resting_stops(sim, "NVDA"):
        sim.external_cancel(st.id)

    # Spend all 15 exit IDs (terminal canceled orders).
    exit_side = OrderSide.SELL if side == "LONG" else OrderSide.BUY
    far_px = 130.0 if side == "LONG" else 70.0
    base_id = f"exit-{guard._order_id_stem()}"
    for idx in range(15):
        cid = base_id if idx == 0 else f"{base_id}-{idx}"
        order = sim.submit_order(
            LimitOrderRequest(
                symbol="NVDA",
                qty=1,
                side=exit_side,
                time_in_force=TimeInForce.DAY,
                limit_price=far_px,
                client_order_id=cid,
            )
        )
        sim.external_cancel(order.id)

    # Replace 2-share position with 3 owner shares BEFORE restore.
    sim.open_position("NVDA", -2 if side == "LONG" else 2, "100.00")
    sim.open_position("NVDA", 3 if side == "LONG" else -3, "100.00")
    sim.reset_call_log()

    # RTH print at old guard stop MUST retire old guard and attach ZERO old stops.
    sim.set_price("NVDA", "100.00")
    guard.last_exit_check = 0.0
    guard.checked = 0.0
    tiers._tick(guard, Decimal("100.00"), "RTH")
    assert guard.lifecycle_closed is True
    assert guard.triggered is False
    assert not tiers._resting_stops(sim, "NVDA")
    assert not sim.calls("submit_order")

    # $1 adverse move leaves all 3 replacement shares intact.
    adverse = Decimal("99.00") if side == "LONG" else Decimal("101.00")
    sim.set_price("NVDA", str(adverse))
    assert abs(tiers._position_qty(sim, "NVDA")) == 3

    # Reconcile/warm restore hands the 3 shares to a fresh guard with fresh independent stop.
    fresh_guards, _ = _warm_pass(farm, {"NVDA": guard}, tiers._broker_positions(sim))
    assert "NVDA" in fresh_guards
    assert fresh_guards["NVDA"].lifecycle_id != guard.lifecycle_id
    assert fresh_guards["NVDA"].triggered is False
    assert abs(tiers._position_qty(sim, "NVDA")) == 3


@pytest.mark.parametrize("side", ["LONG", "SHORT"])
def test_r8_p0_3_adopted_replacement_missing_filled_avg_price_never_restores_trigger(
    tmp_path, monkeypatch, side
):
    """R8 P0-3: Adopted replacement at $101 LONG / $99 SHORT with old order ID and omitted
    filled_avg_price MUST NOT restore persisted trigger or liquidate replacement share."""
    from alpaca.trading.enums import QueryOrderStatus

    sim = tiers._live_sim(session="RTH", start=datetime(2026, 11, 30, 16, tzinfo=UTC))
    sim.open_position("NVDA", 1 if side == "LONG" else -1, "100.00")
    farm, lane = tiers._live_farm(tmp_path, sim)
    guard = _adopt(sim, farm)
    old_anchor = guard.bound_leg_anchor
    assert old_anchor is not None
    guard.triggered = True
    guard.save()
    for st in tiers._resting_stops(sim, "NVDA"):
        sim.external_cancel(st.id)

    # Reopen 1 share at $101 LONG / $99 SHORT.
    sim.open_position("NVDA", -1 if side == "LONG" else 1, "100.00")
    new_px = "101.00" if side == "LONG" else "99.00"
    sim.open_position("NVDA", 1 if side == "LONG" else -1, new_px)
    sim.reset_call_log()

    # Lagging get_orders(ALL) preserves old order ID and qty=1, but omits filled_avg_price.
    stale_order = SimpleNamespace(
        id=old_anchor,
        client_order_id="owner-old",
        symbol="NVDA",
        side="buy" if side == "LONG" else "sell",
        status="filled",
        qty="1",
        filled_qty="1",
        filled_avg_price=None,
        filled_at=datetime(2026, 11, 30, 16, 0, tzinfo=UTC),
    )
    orig_get_orders = sim.get_orders

    def lagging_missing_price(req=None):
        if req is not None and getattr(req, "status", None) == QueryOrderStatus.ALL:
            return [stale_order]
        return orig_get_orders(req)

    monkeypatch.setattr(sim, "get_orders", lagging_missing_price)
    readopt: dict[str, str] = {}
    restored = execution.restore_guards(farm, tiers._broker_positions(sim), readopt=readopt)
    assert "NVDA" not in restored
    assert f"{lane.account}:NVDA" in readopt

    # Adopt fresh replacement -> non-triggered; prints at old stop do not liquidate replacement.
    adopted_fresh = execution.adopt_unmanaged_broker_positions(
        farm, restored, session="RTH", readopt=readopt
    )
    assert len(adopted_fresh) == 1
    assert adopted_fresh[0].triggered is False
    assert abs(tiers._position_qty(sim, "NVDA")) == 1


@pytest.mark.parametrize("side", ["LONG", "SHORT"])
def test_r8_p0_4_sub_dollar_replacement_not_liquidated_by_coarse_cost_tolerance(
    tmp_path, monkeypatch, side
):
    """R8 P0-4: Sub-dollar replacement ($0.5000 -> $0.5010 LONG / $0.4990 SHORT) MUST NOT be
    accepted by a coarse $0.005 tolerance on tick or restore."""
    from alpaca.trading.enums import QueryOrderStatus

    sim = tiers._live_sim(session="RTH", start=datetime(2026, 11, 30, 16, tzinfo=UTC))
    sim.open_position("NVDA", 1 if side == "LONG" else -1, "0.5000")
    farm, lane = tiers._live_farm(tmp_path, sim)
    guard = _adopt(sim, farm)
    old_anchor = guard.bound_leg_anchor
    assert old_anchor is not None
    guard.triggered = True
    guard.save()
    for st in tiers._resting_stops(sim, "NVDA"):
        sim.external_cancel(st.id)

    # Close and reopen 1 owner share at $0.5010 LONG / $0.4990 SHORT (10 sub-dollar ticks away).
    sim.open_position("NVDA", -1 if side == "LONG" else 1, "0.5000")
    repl_px = "0.5010" if side == "LONG" else "0.4990"
    sim.open_position("NVDA", 1 if side == "LONG" else -1, repl_px)
    sim.reset_call_log()

    stale_sub_dollar = SimpleNamespace(
        id=old_anchor,
        client_order_id="owner-subdollar",
        symbol="NVDA",
        side="buy" if side == "LONG" else "sell",
        status="filled",
        qty="1",
        filled_qty="1",
        filled_avg_price="0.5000",
        filled_at=datetime(2026, 11, 30, 16, 0, tzinfo=UTC),
    )
    orig_get_orders = sim.get_orders

    def lagging_sub_dollar(req=None):
        if req is not None and getattr(req, "status", None) == QueryOrderStatus.ALL:
            return [stale_sub_dollar]
        return orig_get_orders(req)

    monkeypatch.setattr(sim, "get_orders", lagging_sub_dollar)
    # Restore MUST detect broken cost continuity and hand off to readopt.
    readopt: dict[str, str] = {}
    restored = execution.restore_guards(farm, tiers._broker_positions(sim), readopt=readopt)
    assert "NVDA" not in restored
    assert f"{lane.account}:NVDA" in readopt

    # Direct ticks on the old in-memory guard MUST also retire without submitting exits.
    guard.child = None
    breach = guard.stop - Decimal("0.0100") if side == "LONG" else guard.stop + Decimal("0.0100")
    sim.set_price("NVDA", str(breach))
    for _ in range(3):
        guard.last_exit_check = 0.0
        guard.checked = 0.0
        tiers._tick(guard, breach, "RTH")
        sim.advance(1)
    assert not sim.calls("submit_order")
    assert guard.lifecycle_closed is True
    assert abs(tiers._position_qty(sim, "NVDA")) == 1


@pytest.mark.parametrize("side", ["LONG", "SHORT"])
@pytest.mark.parametrize("guard_kind", ["ordinary", "adopted"])
def test_r8_p1_1_stale_retirement_update_never_clobbers_concurrently_rebound_row(
    tmp_path, monkeypatch, side, guard_kind
):
    """R8 P1-1: Stale guard retirement UPDATE predicates on observed lifecycle_id/leg_anchor
    so it modifies 0 rows after a concurrent warm restore/adopt rebinds client_order_id."""
    from alpaca.trading.enums import QueryOrderStatus

    sim = tiers._live_sim(session="RTH", start=datetime(2026, 11, 30, 16, tzinfo=UTC))
    farm, lane = tiers._live_farm(tmp_path, sim)
    if guard_kind == "ordinary":
        _submit_broker_scanner_parent(sim, lane, side=side, cid="scanner-r8-p1-1")
        old_guard = execution.restore_guards(farm, tiers._broker_positions(sim))["NVDA"]
    else:
        sim.open_position("NVDA", 1 if side == "LONG" else -1, "100.00")
        old_guard = _adopt(sim, farm)
    old_guard.triggered = True
    old_guard.save()
    for st in tiers._resting_stops(sim, "NVDA"):
        sim.external_cancel(st.id)
    old_guard.child = None

    # Replace with 3 owner shares.
    sim.open_position("NVDA", -1 if side == "LONG" else 1, "100.00")
    sim.open_position("NVDA", 3 if side == "LONG" else -3, "100.00")

    rebound_lifecycle: list[str] = []
    orig_get_orders = sim.get_orders
    injected = False

    def rebind_during_unlocked_lookup(req=None):
        nonlocal injected
        res = orig_get_orders(req)
        if (
            not injected
            and req is not None
            and getattr(req, "status", None) == QueryOrderStatus.ALL
        ):
            injected = True
            new_guards, _ = _warm_pass(farm, {}, tiers._broker_positions(sim))
            new_g = new_guards["NVDA"]
            assert new_g.client_id == old_guard.client_id
            assert new_g.lifecycle_id != old_guard.lifecycle_id
            new_g.triggered = True
            new_g.save()
            rebound_lifecycle.append(new_g.lifecycle_id)
        return res

    monkeypatch.setattr(sim, "get_orders", rebind_during_unlocked_lookup)
    breach = (
        old_guard.stop - Decimal("0.50") if side == "LONG" else old_guard.stop + Decimal("0.50")
    )
    sim.set_price("NVDA", str(breach))
    old_guard.last_exit_check = 0.0
    old_guard.checked = 0.0
    tiers._tick(old_guard, breach, "RTH")

    assert len(rebound_lifecycle) == 1
    assert old_guard.lifecycle_closed is True
    with pf.open_bounded_duckdb(lane.duckdb_path, read_only=True) as db:
        row = db.execute(
            "SELECT exit_triggered, held_flat_at, lifecycle_id FROM paper_entry_decisions "
            "WHERE client_order_id=?",
            [old_guard.client_id],
        ).fetchone()
    assert row is not None
    assert row[0] is True
    assert row[1] is None
    assert row[2] == rebound_lifecycle[0]


@pytest.mark.parametrize("side", ["LONG", "SHORT"])
@pytest.mark.parametrize("bad_field", ["qty", "avg_entry_price", "current_price"])
def test_r8_p1_2_unparseable_unavailable_position_field_holds_symbol_and_restores_others(
    tmp_path, side, bad_field
):
    """R8 P1-2: Alpaca Position with 'unavailable' in qty, avg_entry_price, or current_price
    holds only the affected symbol without raising InvalidOperation and restores other symbols."""
    from alpaca.trading.models import Position

    sim = tiers._live_sim(session="RTH", start=datetime(2026, 11, 30, 16, tzinfo=UTC))
    farm, lane = tiers._live_farm(tmp_path, sim)
    _submit_broker_scanner_parent(sim, lane, side=side, cid="scanner-nvda")
    sim.open_position("AAPL", 1 if side == "LONG" else -1, "200.00")
    adopted_list = execution.adopt_unmanaged_broker_positions(farm, {}, session="RTH")
    assert any(g.symbol == "AAPL" for g in adopted_list)

    pos_payload = {
        "asset_id": "00000000-0000-0000-0000-000000000001",
        "symbol": "NVDA",
        "exchange": "NASDAQ",
        "asset_class": "us_equity",
        "avg_entry_price": "100.00",
        "qty": "1" if side == "LONG" else "-1",
        "side": "long" if side == "LONG" else "short",
        "market_value": "100.00",
        "cost_basis": "100.00",
        "unrealized_pl": "0",
        "unrealized_plpc": "0",
        "unrealized_intraday_pl": "0",
        "unrealized_intraday_plpc": "0",
        "current_price": "100.00",
        "lastday_price": "100.00",
        "change_today": "0",
    }
    pos_payload[bad_field] = "unavailable"
    bad_nvda = Position.model_validate(pos_payload)

    positions = tiers._broker_positions(sim)
    positions[lane.account]["NVDA"] = bad_nvda
    restored = execution.restore_guards(farm, positions)
    assert "NVDA" not in restored
    assert "AAPL" in restored
    assert tiers._open_ledger_rows(lane) == 2


@pytest.mark.parametrize("side", ["LONG", "SHORT"])
def test_r8_p1_3_single_empty_inventory_retains_unlinked_owner_lineage_adoption(tmp_path, side):
    """R8 P1-3: Single empty inventory observation NEVER retires an unlinked OWNER_LINEAGE
    adoption or drops its stop while the broker still holds the share and native stop."""
    sim, farm, lane = _holding(tmp_path, side=side)
    g1 = {"NVDA": _adopt(sim, farm)}
    tiers._cover(farm, g1, "RTH")
    assert g1["NVDA"].entry_authority == "OWNER_LINEAGE"
    assert tiers._stop_cover_qty(sim, "NVDA") == 1

    execution.restore_guards(farm, {lane.account: {}}, existing_guards=g1)
    assert tiers._open_ledger_rows(lane) == 1
    with pf.open_bounded_duckdb(lane.duckdb_path, read_only=True) as db:
        state = db.execute(
            "SELECT closed_at, held_flat_at FROM paper_entry_decisions WHERE client_order_id=?",
            [g1["NVDA"].client_id],
        ).fetchone()
    assert state is not None and state[0] is None and state[1] is not None
    assert tiers._stop_cover_qty(sim, "NVDA") == 1


@pytest.mark.parametrize("side", ["LONG", "SHORT"])
@pytest.mark.parametrize("guard_kind", ["ordinary", "adopted"])
def test_r9_p0_1_nonempty_stale_orders_page_never_liquidates_equal_price_replacement(
    tmp_path, monkeypatch, side, guard_kind
):
    """R9 P0-1: A nonempty stale ALL-orders page showing the old $100 fill MUST NOT liquidate
    an equal-price replacement when independent FILL activities show the new leg anchor."""
    from alpaca.trading.enums import QueryOrderStatus

    sim = tiers._live_sim(session="RTH", start=datetime(2026, 11, 30, 16, tzinfo=UTC))
    farm, lane = tiers._live_farm(tmp_path, sim)
    if guard_kind == "ordinary":
        _submit_broker_scanner_parent(sim, lane, side=side, cid="scanner-r9-p0-1")
        guard = execution.restore_guards(farm, tiers._broker_positions(sim))["NVDA"]
    else:
        sim.open_position("NVDA", 1 if side == "LONG" else -1, "100.00")
        guard = _adopt(sim, farm)
    assert guard.bound_leg_anchor is not None
    # Capture the original nonempty ALL-orders page BEFORE replacing the position.
    captured_stale_all_orders = list(
        sim.get_orders(
            execution.GetOrdersRequest(status=QueryOrderStatus.ALL, symbols=["NVDA"], limit=500)
        )
    )
    assert len(captured_stale_all_orders) >= 1
    guard.triggered = True
    guard.save()

    for st in tiers._resting_stops(sim, "NVDA"):
        sim.external_cancel(st.id)
    guard.child = None
    sim.open_position("NVDA", -1 if side == "LONG" else 1, "100.00")
    sim.open_position("NVDA", 1 if side == "LONG" else -1, "100.00")
    sim.reset_call_log()

    orig_get_orders = sim.get_orders

    def serve_stale_all(req=None):
        if req is not None and getattr(req, "status", None) == QueryOrderStatus.ALL:
            return list(captured_stale_all_orders)
        return orig_get_orders(req)

    monkeypatch.setattr(sim, "get_orders", serve_stale_all)
    breach = guard.stop - Decimal("0.50") if side == "LONG" else guard.stop + Decimal("0.50")
    sim.set_price("NVDA", str(breach))
    for _ in range(5):
        guard.last_exit_check = 0.0
        guard.checked = 0.0
        tiers._tick(guard, breach, "RTH")
        sim.advance(1)
    assert not sim.calls("submit_order")
    assert abs(tiers._position_qty(sim, "NVDA")) == 1
    assert guard.lifecycle_closed is True
    assert guard.triggered is False

    # Restore MUST also detect broken continuity via FILL activities and request readopt.
    readopt: dict[str, str] = {}
    restored = execution.restore_guards(farm, tiers._broker_positions(sim), readopt=readopt)
    assert "NVDA" not in restored
    assert f"{lane.account}:NVDA" in readopt


@pytest.mark.parametrize("side", ["LONG", "SHORT"])
@pytest.mark.parametrize("ladder_case", ["free_rung", "spent_15_rungs"])
def test_r9_p0_2_ladder_io_replacement_revalidated_before_submit_or_stop_attach(
    tmp_path, monkeypatch, side, ladder_case
):
    """R9 P0-2: Replacing the position INSIDE get_order_by_client_id after the initial binding
    check MUST be caught by post-ladder revalidation before submit, cancel, or stop attach."""
    from alpaca.trading.enums import OrderSide, TimeInForce
    from alpaca.trading.requests import LimitOrderRequest

    t0 = datetime(2026, 11, 30, 16, 0, tzinfo=UTC)
    sim = tiers._live_sim(session="RTH", start=t0, auto_fill=(ladder_case == "free_rung"))
    init_qty = 1 if ladder_case == "free_rung" else 2
    sim.open_position("NVDA", init_qty if side == "LONG" else -init_qty, "100.00")
    farm, lane = tiers._live_farm(tmp_path, sim)
    (guard,) = execution.adopt_unmanaged_broker_positions(farm, {}, session="RTH")
    guard.stop = Decimal("99.99") if side == "LONG" else Decimal("100.01")
    guard.triggered = True
    guard.save()
    for st in tiers._resting_stops(sim, "NVDA"):
        sim.external_cancel(st.id)
    guard.child = None

    exit_side = OrderSide.SELL if side == "LONG" else OrderSide.BUY
    far_px = 130.0 if side == "LONG" else 70.0
    base_id = f"exit-{guard._order_id_stem()}"
    if ladder_case == "spent_15_rungs":
        for idx in range(15):
            cid = base_id if idx == 0 else f"{base_id}-{idx}"
            ord_i = sim.submit_order(
                LimitOrderRequest(
                    symbol="NVDA",
                    qty=1,
                    side=exit_side,
                    time_in_force=TimeInForce.DAY,
                    limit_price=far_px,
                    client_order_id=cid,
                )
            )
            sim.external_cancel(ord_i.id)
    sim.reset_call_log()

    orig_get_by_cid = sim.get_order_by_client_id
    replaced = False
    target_cid = base_id if ladder_case == "free_rung" else f"{base_id}-14"

    def replace_during_ladder_io(cid_arg: str):
        nonlocal replaced
        if not replaced and cid_arg == target_cid:
            replaced = True
            sim.open_position("NVDA", -init_qty if side == "LONG" else init_qty, "100.00")
            sim.open_position("NVDA", 3 if side == "LONG" else -3, "100.00")
        return orig_get_by_cid(cid_arg)

    monkeypatch.setattr(sim, "get_order_by_client_id", replace_during_ladder_io)
    sim.set_price("NVDA", "100.00")
    guard.last_exit_check = 0.0
    guard.checked = 0.0
    tiers._tick(guard, Decimal("100.00"), "RTH")

    assert replaced is True
    assert guard.lifecycle_closed is True
    assert not sim.calls("submit_order")
    assert not tiers._resting_stops(sim, "NVDA")
    adverse = Decimal("99.00") if side == "LONG" else Decimal("101.00")
    sim.set_price("NVDA", str(adverse))
    assert tiers._position_qty(sim, "NVDA") == (Decimal("3") if side == "LONG" else Decimal("-3"))


@pytest.mark.parametrize("side", ["LONG", "SHORT"])
def test_r9_p1_1_transient_empty_inventory_retains_running_owner_guard(tmp_path, side):
    """R9 P1-1: Passing one empty inventory map to _restore_and_adopt while direct broker lookup
    and native stop confirm the open position MUST retain the running guard (not bind {})."""
    sim, farm, lane = _holding(tmp_path, side=side)
    g1 = {"NVDA": _adopt(sim, farm)}
    tiers._cover(farm, g1, "RTH")
    assert g1["NVDA"].entry_authority == "OWNER_LINEAGE"
    assert tiers._stop_cover_qty(sim, "NVDA") == 1

    bound: dict[str, execution.Guard] = {}

    def _bind(m: dict[str, execution.Guard]) -> None:
        bound.clear()
        bound.update(m)

    execution._restore_and_adopt(
        farm,
        {lane.account: {}},
        g1,
        bind=_bind,
        skipped={},
        session="RTH",
        movers_by_symbol=None,
        calibration_trails=None,
        now_utc=sim.now,
    )
    assert "NVDA" in bound and bound["NVDA"] is g1["NVDA"]
    assert tiers._open_ledger_rows(lane) == 1
    assert tiers._stop_cover_qty(sim, "NVDA") == 1


@pytest.mark.parametrize("side", ["LONG", "SHORT"])
def test_r9_p1_2_unlinked_owner_guard_never_closes_on_single_tick_path_404(
    tmp_path, monkeypatch, side
):
    """R9 P1-2: A single transient 404 on the tick path MUST NOT close an unlinked OWNER_LINEAGE
    adoption guard or persist closed_at while the share and working stop are still open."""
    sim, farm, lane = _holding(tmp_path, side=side)
    guard = _adopt(sim, farm)
    tiers._cover(farm, {"NVDA": guard}, "RTH")
    guard.triggered = True
    guard.save()
    guard.child = None
    assert tiers._stop_cover_qty(sim, "NVDA") == 1

    orig_get_pos = sim.get_open_position
    calls = 0

    def transient_first_404(sym_arg: str):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise APIError(
                '{"message": "position does not exist"}',
                http_error=SimpleNamespace(response=SimpleNamespace(status_code=404)),
            )
        return orig_get_pos(sym_arg)

    monkeypatch.setattr(sim, "get_open_position", transient_first_404)
    # Triggered guard ticks at $100.00 (without crossing/filling the resting native stop).
    guard.last_exit_check = 0.0
    guard.checked = 0.0
    tiers._tick(guard, Decimal("100.00"), "RTH")

    assert calls >= 2
    assert guard.lifecycle_closed is False
    assert tiers._open_ledger_rows(lane) == 1
    with pf.open_bounded_duckdb(lane.duckdb_path, read_only=True) as db:
        row = db.execute(
            "SELECT closed_at, held_flat_at FROM paper_entry_decisions WHERE client_order_id=?",
            [guard.client_id],
        ).fetchone()
    assert row is not None and row[0] is None and row[1] is not None
    assert abs(tiers._position_qty(sim, "NVDA")) == 1
    assert tiers._stop_cover_qty(sim, "NVDA") == 1


@pytest.mark.parametrize("side", ["LONG", "SHORT"])
@pytest.mark.parametrize("write_kind", ["held_flat", "close_flat"])
def test_r9_p1_3_unlocked_flat_restore_never_clobbers_concurrently_rebound_row(
    tmp_path, monkeypatch, side, write_kind
):
    """R9 P1-3: Unlocked flat restore writes (held_flat_at and closed_at) predicate on observed
    lifecycle/anchor/adoption and MUST NOT clobber a concurrently rebound replacement row."""
    from alpaca.trading.enums import QueryOrderStatus

    sim, farm, lane = _holding(tmp_path, side=side)
    old_guard = _adopt(sim, farm)
    old_cid = old_guard.client_id
    old_lid = old_guard.lifecycle_id
    for st in tiers._resting_stops(sim, "NVDA"):
        sim.external_cancel(st.id)
    sim.open_position("NVDA", -1 if side == "LONG" else 1, "100.00")
    assert sim.inspect_position("NVDA") is None

    rebound_lid: list[str] = []
    orig_get_orders = sim.get_orders
    orig_get_pos = sim.get_open_position
    injected = False

    def _do_concurrent_rebind() -> None:
        nonlocal injected
        if injected:
            return
        injected = True
        sim.open_position("NVDA", 3 if side == "LONG" else -3, "100.00")
        with monkeypatch.context() as inner:
            inner.setattr(sim, "get_orders", orig_get_orders)
            inner.setattr(sim, "get_open_position", orig_get_pos)
            # Rebind the existing open row onto the 3-share replacement and persist its trigger.
            new_guards: dict[str, execution.Guard] = {}
            execution.adopt_unmanaged_broker_positions(
                farm,
                new_guards,
                positions=tiers._broker_positions(sim),
                session="RTH",
                readopt={f"{lane.account}:NVDA": old_cid},
            )
            new_g = new_guards["NVDA"]
            assert new_g.client_id == old_cid and new_g.lifecycle_id != old_lid
            new_g.triggered = True
            new_g.save()
            rebound_lid.append(new_g.lifecycle_id)

    if write_kind == "close_flat":

        def rebind_after_fill_read(req=None):
            res = orig_get_orders(req)
            if req is not None and getattr(req, "status", None) == QueryOrderStatus.ALL:
                _do_concurrent_rebind()
            return res

        monkeypatch.setattr(sim, "get_orders", rebind_after_fill_read)

        # Ensure direct 404 returns before rebind happens during fill history read.
        def direct_404_before_rebind(sym_arg: str):
            if not injected:
                return orig_get_pos(sym_arg)
            return orig_get_pos(sym_arg)

        monkeypatch.setattr(sim, "get_open_position", direct_404_before_rebind)
    else:

        def rebind_on_direct_lookup(sym_arg: str):
            _do_concurrent_rebind()
            return orig_get_pos(sym_arg)

        monkeypatch.setattr(sim, "get_open_position", rebind_on_direct_lookup)

    restored = execution.restore_guards(farm, {lane.account: {}})
    assert len(rebound_lid) == 1
    with pf.open_bounded_duckdb(lane.duckdb_path, read_only=True) as db:
        row = db.execute(
            "SELECT closed_at, held_flat_at, exit_triggered, lifecycle_id "
            "FROM paper_entry_decisions WHERE client_order_id=?",
            [old_cid],
        ).fetchone()
    assert row is not None
    assert row[0] is None
    assert row[1] is None
    assert row[2] is True
    assert row[3] == rebound_lid[0]
    assert "NVDA" in restored and restored["NVDA"].lifecycle_id == rebound_lid[0]
