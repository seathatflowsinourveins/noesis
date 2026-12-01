import json
from copy import copy
from datetime import UTC, datetime
from decimal import Decimal

import pytest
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


def _adopt(sim, farm, session="RTH"):
    positions = tiers._broker_positions(sim)
    guards = execution.restore_guards(farm, positions)
    assert not guards
    execution.adopt_unmanaged_broker_positions(farm, guards, positions=positions, session=session)
    tiers._cover(farm, guards, session)
    assert tiers._stop_cover_qty(sim, "NVDA") == 1
    return guards["NVDA"]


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
def test_adoption_only_retains_a_flagged_rows_tighter_valid_stop(
    tmp_path, side, previously_adopted, case
):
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
    expected = guard.initial
    if previously_adopted and case in {"tighter", "initial_only"}:
        expected = journal_stop
    assert guard.stop == expected
    (stop,) = tiers._resting_stops(sim, "NVDA")
    assert Decimal(str(stop.stop_price)) == expected
    with pf.open_bounded_duckdb(lane.duckdb_path, read_only=True) as db:
        assert db.execute(
            "SELECT active_stop, exit_triggered FROM paper_entry_decisions"
        ).fetchone() == (expected, False)
    price = Decimal(100) if previously_adopted else Decimal(100) - sign * Decimal("0.06")
    sim.set_price("NVDA", price)
    tiers._tick(guard, price, "RTH")
    assert not guard.triggered and abs(tiers._position_qty(sim, "NVDA")) == 1


def test_adoption_cold_restore_round_trips_every_journal_guard_field(tmp_path, monkeypatch):
    sim, farm, lane = _holding(tmp_path, price="150")
    sim.set_price("NVDA", "145")
    _scanner_row(lane)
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
            "macro_regime=-1, reconcile_reverse_state=?",
            [stale_reverse],
        )
    positions = tiers._broker_positions(sim)
    guards = execution.restore_guards(farm, positions)
    assert not guards
    execution.adopt_unmanaged_broker_positions(farm, guards, positions=positions, session="RTH")
    adopted = guards["NVDA"]
    # Read before any guard save can rewrite the column.
    with pf.open_bounded_duckdb(lane.duckdb_path, read_only=True) as db:
        assert db.execute(
            "SELECT reconcile_reverse_state FROM paper_entry_decisions"
        ).fetchone() == (None,)
    tiers._cover(farm, guards, "RTH")
    assert tiers._stop_cover_qty(sim, "NVDA") == 1
    decide = execution._live_restore_decisions
    columns = []

    def record_columns(db, query, rows, positions):
        columns.extend(
            col[0].lower().replace(" ", "") for col in db.execute(query + " LIMIT 0").description
        )
        return decide(db, query, rows, positions)

    monkeypatch.setattr(execution, "_live_restore_decisions", record_columns)
    restored = execution.restore_guards(farm, tiers._broker_positions(sim))["NVDA"]
    fields = {
        "client_order_id": ("client_id", "lifecycle_id"),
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
    }

    def journal_fields(guard):
        return {
            column: tuple(getattr(guard, attr) for attr in attrs)
            for column, attrs in fields.items()
        }

    cold_fields = journal_fields(restored)
    assert adopted.adoption_anchor_price == Decimal("145") and not adopted.triggered
    assert (adopted.macro_regime, restored.macro_regime) == (None, -1)
    before = tuple(len(sim.calls(op)) for op in ("cancel_order_by_id", "submit_order"))
    (original_stop,) = tiers._resting_stops(sim, "NVDA")
    for _ in range(3):
        tiers._tick(restored, "145", "RTH")
    assert tiers._position_qty(sim, "NVDA") == 1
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
    # The guard's flat reading can close just its own row while the source stays open.
    alias._end_lifecycle_when_flat()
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


def test_repaired_pair_survives_missing_reading_and_closes_together_when_flat(tmp_path):
    sim, farm, lane = _holding(tmp_path)
    alias = _repaired_pair(sim, farm, lane)
    guards = execution.restore_guards(farm, {lane.account: {}}, existing_guards={"NVDA": alias})
    assert guards == {} and tiers._open_ledger_rows(lane) == 2
    guards = execution.restore_guards(farm, tiers._broker_positions(sim))
    assert execution.adopt_unmanaged_broker_positions(farm, guards, session="RTH") == []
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
    assert execution.restore_guards(farm, {lane.account: {}}, existing_guards={"NVDA": guard}) == {}
    assert tiers._open_ledger_rows(lane) == 1
    guards = execution.restore_guards(farm, tiers._broker_positions(sim))
    assert execution.adopt_unmanaged_broker_positions(farm, guards, session="RTH") == []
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
        ("OWNER_ADOPTED", SCANNER, "scanner-parent", "OWNER_LINEAGE"),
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
