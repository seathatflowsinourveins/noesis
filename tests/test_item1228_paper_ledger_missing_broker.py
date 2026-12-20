"""Item 1228: Paper ledger rows the broker no longer has (Case 1 ghost row, Case 2 orphan stop).

All tests use isolated fake farms and in-memory ``FaultInjectingAlpacaSim`` brokers only, with zero
live broker, network, or production data access.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest import mock

import duckdb
import pytest
from alpaca.common.exceptions import APIError
from alpaca.data.enums import DataFeed
from alpaca.trading.enums import OrderSide, OrderType, TimeInForce
from alpaca.trading.requests import MarketOrderRequest
from tests import test_live_tiers as tiers
from tests.alpaca_sim import FaultInjectingAlpacaSim, _api_error
from tests.test_item960_coverage_admission import _flat

from tier0_sota.live import execution, merit, performance, runner
from tier0_sota.live import paper_farm as pf

pytestmark = pytest.mark.usefixtures("no_live_broker_access")

_NOW = datetime(2026, 9, 21, 15, 30, tzinfo=UTC)
_RISK_SHA256 = "ad8071dcd4196c4c529c02107114ebfdda6692bc9d7c220031f1b19ea3e4d847"


def _make_paper_farm(
    root: Path,
    *,
    start: datetime = _NOW,
    auto_fill: bool = True,
) -> tuple[pf.PaperFarmCoordinator, dict[str, FaultInjectingAlpacaSim]]:
    root.mkdir(parents=True, exist_ok=True)
    sims = {
        acct: FaultInjectingAlpacaSim(start=start, session="RTH", auto_fill=auto_fill)
        for acct in pf.ALPACA_LANE_PROFILES
    }
    for sim in sims.values():
        sim.set_price("NVDA", "100.00")
        sim.set_price("TQQQ", "50.00")
        sim.set_price("SQQQ", "20.00")
        sim.set_asset("NVDA", shortable=True, easy_to_borrow=True)
        sim.set_asset("TQQQ", shortable=True, easy_to_borrow=True)
        sim.set_asset("SQQQ", shortable=True, easy_to_borrow=True)
    farm = pf.PaperFarmCoordinator(root, alpaca_clients=sims)
    return farm, sims


def _seed_open_entry_row(
    lane: pf.AlpacaPaperLane,
    *,
    cid: str,
    symbol: str = "NVDA",
    side: str = "LONG",
    origin: str = "AUTO_ENTRY",
    entry_authority: str = "AUTONOMOUS",
    entry_qty: Decimal = Decimal("10"),
    decision_price: Decimal = Decimal("100.00"),
    initial_stop: Decimal = Decimal("98.00"),
    active_stop: Decimal = Decimal("98.00"),
    adopted_external: bool = False,
    decided_at: datetime | None = None,
    dossier_hypothesis_id: str | None = None,
    macro_regime: int = 1,
) -> None:
    lane.duckdb_path.parent.mkdir(parents=True, exist_ok=True)
    with pf.open_bounded_duckdb(lane.duckdb_path) as db:
        pf._ensure_entry_decisions_table(db)
        if dossier_hypothesis_id is not None:
            db.execute(
                "ALTER TABLE paper_entry_decisions ADD COLUMN IF NOT EXISTS "
                "dossier_hypothesis_id VARCHAR"
            )
            db.execute(
                "INSERT INTO paper_entry_decisions "
                "(client_order_id, symbol, side, decision_price, arrival_price, session, origin, "
                "annual_rate, prior_close, initial_stop, natr_pct, closed_at, active_stop, "
                "exit_triggered, decided_at, adopted_external, entry_authority, entry_qty, "
                "macro_regime, dossier_hypothesis_id) "
                "VALUES (?, ?, ?, ?, ?, 'RTH', ?, 0, NULL, ?, 0.02, NULL, ?, false, ?, ?, ?, ?, "
                "?, ?)",
                [
                    cid,
                    symbol,
                    side,
                    decision_price,
                    decision_price,
                    origin,
                    initial_stop,
                    active_stop,
                    decided_at or _NOW,
                    adopted_external,
                    entry_authority,
                    entry_qty,
                    macro_regime,
                    dossier_hypothesis_id,
                ],
            )
        else:
            db.execute(
                "INSERT INTO paper_entry_decisions "
                "(client_order_id, symbol, side, decision_price, arrival_price, session, origin, "
                "annual_rate, prior_close, initial_stop, natr_pct, closed_at, active_stop, "
                "exit_triggered, decided_at, adopted_external, entry_authority, entry_qty, "
                "macro_regime) "
                "VALUES (?, ?, ?, ?, ?, 'RTH', ?, 0, NULL, ?, 0.02, NULL, ?, false, ?, ?, ?, ?, "
                "?)",
                [
                    cid,
                    symbol,
                    side,
                    decision_price,
                    decision_price,
                    origin,
                    initial_stop,
                    active_stop,
                    decided_at or _NOW,
                    adopted_external,
                    entry_authority,
                    entry_qty,
                    macro_regime,
                ],
            )


def _open_rows(lane: pf.AlpacaPaperLane) -> list[tuple[Any, ...]]:
    if not lane.duckdb_path.is_file():
        return []
    with duckdb.connect(str(lane.duckdb_path), read_only=True) as db:
        if ("paper_entry_decisions",) not in db.execute("SHOW TABLES").fetchall():
            return []
        return db.execute(
            "SELECT client_order_id, symbol, side, close_cause FROM paper_entry_decisions "
            "WHERE closed_at IS NULL ORDER BY client_order_id"
        ).fetchall()


def _all_decision_rows(lane: pf.AlpacaPaperLane) -> list[tuple[Any, ...]]:
    if not lane.duckdb_path.is_file():
        return []
    with duckdb.connect(str(lane.duckdb_path), read_only=True) as db:
        if ("paper_entry_decisions",) not in db.execute("SHOW TABLES").fetchall():
            return []
        return db.execute(
            "SELECT client_order_id, symbol, side, closed_at, close_cause "
            "FROM paper_entry_decisions ORDER BY client_order_id"
        ).fetchall()


def _quarantine_rows(lane: pf.AlpacaPaperLane) -> list[tuple[Any, ...]]:
    if not lane.duckdb_path.is_file():
        return []
    with duckdb.connect(str(lane.duckdb_path), read_only=True) as db:
        if ("paper_entry_decisions_quarantine",) not in db.execute("SHOW TABLES").fetchall():
            return []
        return db.execute(
            "SELECT client_order_id, account, symbol, side, quarantine_reason "
            "FROM paper_entry_decisions_quarantine ORDER BY client_order_id"
        ).fetchall()


def _setup_filled_oto_with_working_child_and_gone_position(
    root: Path,
    *,
    advance_secs: float = 15.0,
    symbol: str = "NVDA",
    lane_acct: str = "ALPACA_PA1",
) -> tuple[
    pf.PaperFarmCoordinator,
    dict[str, FaultInjectingAlpacaSim],
    pf.AlpacaPaperLane,
    Any,
    Any,
]:
    """Submit a real OTO entry that fills and arms a working child stop, then drop the position."""
    farm, sims = _make_paper_farm(root, start=_NOW, auto_fill=True)
    lane = farm.lanes[lane_acct]
    sim = sims[lane_acct]
    runner.refresh_accounts(farm, _NOW, "RTH", publish=False)
    rec = lane.submit_guarded_entry(
        symbol=symbol,
        side="LONG",
        ref_price=Decimal("100.00"),
        natr_pct=Decimal("0.02"),
        session="RTH",
        origin="AUTO_ENTRY",
        client_order_id=f"m1228-oto-{symbol.lower()}",
    )
    assert rec is not None
    parent = sim.get_order_by_client_id(rec["client_order_id"])
    assert parent.status.value == "filled"
    open_stops = [
        o for o in sim.inspect_orders("open", symbol) if getattr(o, "stop_price", None) is not None
    ]
    assert len(open_stops) == 1
    child = open_stops[0]
    # Remove the broker position directly while leaving the OTO child stop working.
    sim._positions.pop(symbol, None)
    assert sim.inspect_position(symbol) is None
    if advance_secs > 0:
        for s in sims.values():
            s.advance(advance_secs)
    return farm, sims, lane, parent, child


# ---------------------------------------------------------------------------
# Failing controls (a1-a4, b1-b2): MUST fail on base 9a2588fe, pass on head
# ---------------------------------------------------------------------------


def test_a1_ghost_404_row_quarantined_unblocks_scanner_tick_entry(tmp_path: Path) -> None:
    """a1: A ghost 404 row with symbol not held must not silently block a scanner tick entry."""
    manifest_dir = tmp_path / "manifests"
    manifest_dir.mkdir(parents=True)
    scan_doc, symbol, _side = tiers._scan_with_one_mover("RTH", "LONG")
    (manifest_dir / tiers._SCAN_MANIFEST).write_text(json.dumps(scan_doc), encoding="utf-8")
    sims = {acct: FaultInjectingAlpacaSim(session="RTH") for acct in pf.ALPACA_LANE_PROFILES}
    for sim in sims.values():
        sim.set_price(symbol, "100.00")
    farm = pf.PaperFarmCoordinator(manifest_dir, alpaca_clients=sims)
    ghost_lane = farm.lanes["ALPACA_PA1"]
    _seed_open_entry_row(
        ghost_lane,
        cid="ghost-scanner-404-pa1",
        symbol=symbol,
        side="LONG",
        origin="AUTO_ENTRY",
    )
    drive = tiers._SupervisorDrive(DataFeed.SIP, (symbol,))
    with contextlib.ExitStack() as stack:
        for target, name, replacement in (
            (execution, "verify_paper_environment", lambda: None),
            (execution, "resolve_alpaca_env_creds", lambda: ("", "")),
            (execution, "PaperFarmCoordinator", lambda _dir: farm),
            (execution, "StockDataStream", lambda *_args, feed: drive.streams[feed]),
            (execution, "wait", drive.wait),
            (execution, "_atomic_write_json", drive.write_json),
            (execution.engine, "classify_us_equity_session_et", tiers._session_classifier("RTH")),
            (execution, "_measure_broker_clock_skew", lambda _broker: None),
            (
                execution.ExtremeMoverScanner,
                "from_env",
                lambda: SimpleNamespace(data_client=tiers._FreshQuotes()),
            ),
        ):
            stack.enter_context(mock.patch.object(target, name, replacement))
        execution.run_execution(manifest_dir)

    # Ghost row was quarantined with recorded fault reason and counter, never silent.
    q_rows = _quarantine_rows(ghost_lane)
    assert len(q_rows) == 1
    assert q_rows[0][0] == "ghost-scanner-404-pa1"
    assert q_rows[0][4] == "LEDGER_ENTRY_ORDER_NOT_AT_BROKER"
    assert ghost_lane.counters.get("ledger_ghost_rows_quarantined", 0) == 1
    # Scanner tick entry was admitted and submitted on the symbol.
    total_submitted = sum(
        len(
            [
                o
                for o in s.inspect_orders("all", symbol)
                if o.client_order_id != "ghost-scanner-404-pa1"
            ]
        )
        for s in sims.values()
    )
    assert total_submitted >= 1
    status_doc = json.loads(
        (manifest_dir / "paper_farm_execution_status.json").read_text(encoding="utf-8")
    )
    assert symbol in status_doc.get("managed_symbols", [])
    assert status_doc.get("ledger_ghost_rows_quarantined_total", 0) == 1


def test_a2_ghost_404_row_quarantined_unblocks_reverse_admission(tmp_path: Path) -> None:
    """a2: A ghost 404 row must not block reverse admission with DUPLICATE_OR_OPEN_IN_LEDGER."""
    farm, sims = _make_paper_farm(tmp_path, start=_NOW)
    pa1 = farm.lanes["ALPACA_PA1"]
    pa2 = farm.lanes["ALPACA_PA2"]
    _seed_open_entry_row(pa2, cid="ghost-rev-404-pa2", symbol="NVDA", side="LONG")

    positions = runner.refresh_accounts(farm, _NOW, "RTH", publish=False)
    guards = execution.restore_guards(farm, positions, now_utc=_NOW)
    assert guards == {}
    assert _open_rows(pa2) == []
    assert _quarantine_rows(pa2) == [
        ("ghost-rev-404-pa2", "ALPACA_PA2", "NVDA", "LONG", "LEDGER_ENTRY_ORDER_NOT_AT_BROKER")
    ]

    reverse = execution.PendingReverseCandidate(
        source_symbol="NVDA",
        source_side="LONG",
        source_client_id="prior-closed-src",
        reverse_symbol="NVDA",
        reverse_side="SHORT",
        reverse_origin="DIRECT_SHORT_ETB",
        fallback_inverse_symbol="NVDS",
        session="RTH",
        natr_pct=Decimal("0.02"),
        spread_bps=Decimal("1"),
        trigger_px=Decimal("100.00"),
        armed_at_utc=_NOW.isoformat(),
        enqueued_at_utc=_NOW.isoformat(),
        preferred_account=pa1.account,
        paper_only=True,
        live_execution_enabled=False,
        entry_authority="AUTONOMOUS",
    )
    decision = {"admitted": True, "symbol_quality_tier": "TIER_1_MEGA_FLAGSHIP_LIQUID"}
    with mock.patch.object(execution, "evaluate_mtf_decisive_entry", return_value=decision):
        ok, reason = execution.admit_pending_reverse_on_tick(
            farm=farm,
            manifest_dir=tmp_path,
            data=tiers._FreshQuotes(_NOW),
            trade=SimpleNamespace(symbol="NVDA", price=Decimal("100.00"), timestamp=_NOW),
            feed=DataFeed.SIP,
            session="RTH",
            guards=guards,
            pending_reverses={"NVDA": reverse},
            reentry_cooldowns={},
            now_utc=_NOW,
            coverage_snapshot=_flat(_NOW) | {"observed_mono": execution.time.monotonic()},
        )
    assert reason not in {"DUPLICATE_OR_OPEN_IN_LEDGER", "REENTRY_COOLDOWN_ACTIVE"}
    assert ok is True


def test_a3_ghost_404_row_quarantined_unblocks_inverse_pair_and_adoption(tmp_path: Path) -> None:
    """a3: A ghost 404 row must not trigger the inverse-pair veto or UNRESOLVED_ADOPTION."""
    farm, sims = _make_paper_farm(tmp_path, start=_NOW)
    pa1 = farm.lanes["ALPACA_PA1"]
    _seed_open_entry_row(
        pa1, cid="ghost-inv-404-pa1", symbol="TQQQ", side="LONG", decision_price=Decimal("50.00")
    )
    positions = runner.refresh_accounts(farm, _NOW, "RTH", publish=False)
    guards = execution.restore_guards(farm, positions, now_utc=_NOW)
    assert guards == {}

    active = execution._collect_open_symbol_sides(farm, positions=positions, guards=guards)
    assert "TQQQ" not in active
    assert execution.find_opposing_inverse_pair_conflict("SQQQ", "LONG", active) is None

    # A later broker position on the same lane and symbol is adopted cleanly, not UNRESOLVED.
    sims["ALPACA_PA1"].open_position("TQQQ", 5, Decimal("50.00"))
    positions_after = runner.refresh_accounts(farm, _NOW, "RTH", publish=False)
    adopted = execution.adopt_unmanaged_broker_positions(
        farm, guards, positions=positions_after, session="RTH", now_utc=_NOW, attach_stops=False
    )
    assert len(adopted) == 1
    assert adopted[0].entry_origin == execution._ADOPTED_EXTERNAL_ORIGIN
    assert adopted[0].entry_authority == "OWNER_LINEAGE"


def test_a4_ghost_404_row_does_not_survive_second_restore_and_is_not_silent(
    tmp_path: Path,
) -> None:
    """a4: A ghost 404 row is quarantined on restore #1 and never silently survives rebuild #2."""
    farm, _sims = _make_paper_farm(tmp_path, start=_NOW)
    pa1 = farm.lanes["ALPACA_PA1"]
    _seed_open_entry_row(pa1, cid="ghost-rebuild-404", symbol="NVDA", side="LONG")

    positions = runner.refresh_accounts(farm, _NOW, "RTH", publish=False)
    positions[pa1.account]["NVDA"] = SimpleNamespace(symbol="NVDA", qty="NaN")
    execution.restore_guards(farm, positions, now_utc=_NOW)
    assert _open_rows(pa1) and not _quarantine_rows(pa1)
    del positions[pa1.account]["NVDA"]
    guards1 = execution.restore_guards(farm, positions, now_utc=_NOW)
    assert guards1 == {}
    assert _open_rows(pa1) == []
    assert _all_decision_rows(pa1) == []
    assert _quarantine_rows(pa1) == [
        ("ghost-rebuild-404", "ALPACA_PA1", "NVDA", "LONG", "LEDGER_ENTRY_ORDER_NOT_AT_BROKER")
    ]
    assert pa1.counters.get("ledger_ghost_rows_quarantined", 0) == 1
    last_q = getattr(pa1, "last_ghost_row_quarantine", None)
    assert isinstance(last_q, dict)
    assert last_q["client_order_id"] == "ghost-rebuild-404"
    assert last_q["reason"] == "LEDGER_ENTRY_ORDER_NOT_AT_BROKER"

    # Second restore/rebuild is clean and idempotent.
    guards2 = execution.restore_guards(farm, positions, existing_guards=guards1, now_utc=_NOW)
    assert guards2 == {}
    assert _open_rows(pa1) == []
    assert len(_quarantine_rows(pa1)) == 1
    assert pa1.counters.get("ledger_ghost_rows_quarantined", 0) == 1


def test_b1_orphaned_stop_leg_released_after_settle_and_lifecycle_ended(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """b1: Filled entry, position gone, working child stop after 10 s cancels child & closes."""
    farm, sims, pa1, _parent, child = _setup_filled_oto_with_working_child_and_gone_position(
        tmp_path, advance_secs=15.0
    )
    sim = sims["ALPACA_PA1"]
    now_after = sim.now
    positions = runner.refresh_accounts(farm, now_after, "RTH", publish=False)

    with (
        mock.patch.object(execution, "_consume_read_slot", return_value=False),
        mock.patch.object(pa1, "broker_cancel") as cancel,
    ):
        for _ in range(2):
            assert not execution._paper_orphan_cancel_confirmed(
                pa1, child.id, now_after.timestamp()
            )
        cancel.assert_called_once_with(child.id)
    assert not execution._paper_orphan_cancel_confirmed(pa1, child.id, now_after.timestamp())

    for code in (404, 422, 429, 504):
        sim.fail_next("cancel_order_by_id", code)
        guards = execution.restore_guards(farm, positions, now_utc=now_after)
        assert guards["NVDA"].position_flat_observed
        assert _open_rows(pa1) and not pa1.counters.get("orphan_stop_leg_releases")
    cancel_calls: list[tuple[Any, str]] = []
    orig_cancel = pa1.broker_cancel

    def spy_cancel(order_id: Any, *, intent: Any = "PROTECTIVE") -> Any:
        cancel_calls.append((order_id, str(intent)))
        return orig_cancel(order_id, intent=intent)

    with mock.patch.object(pa1, "broker_cancel", side_effect=spy_cancel):
        guards = execution.restore_guards(farm, positions, now_utc=now_after)

    assert guards == {}
    assert cancel_calls == [(child.id, "PROTECTIVE")]
    updated_child = sim.get_order_by_id(child.id)
    assert updated_child.status.value == "canceled"
    assert str(child.id) not in pa1.cancel_outcomes
    assert str(child.id) not in pa1.pending_orphan_cancels
    assert pa1.counters.get("orphan_stop_leg_releases", 0) == 1
    assert _open_rows(pa1) == []
    rows = _all_decision_rows(pa1)
    assert len(rows) == 1
    assert rows[0][3] is not None
    assert rows[0][4] == "ORPHAN_STOP_LEG_RELEASED"

    # Standalone cancels can disappear from the open book before confirmation.
    stop = SimpleNamespace(
        id="stop-x", client_order_id="stop-x", symbol="NVDA", status="new", type="stop"
    )
    for answer in ("404", "pending_cancel"):
        caplog.clear()
        with (
            mock.patch.object(pa1, "broker_cancel") as cancel,
            mock.patch.object(sim, "get_order_by_id") as get,
        ):
            if answer == "404":
                get.side_effect = _api_error(404, "gone")
            else:
                get.return_value = SimpleNamespace(id=stop.id, status=answer)

            def reconcile(seconds: int, positions: list[Any], orders: list[Any]) -> list[str]:
                return execution.ensure_native_protective_stops(
                    farm,
                    {},
                    session="RTH",
                    now_utc=now_after + timedelta(seconds=seconds),
                    snapshots={pa1.account: (positions, orders)},
                )

            reconcile(0, [], [stop])
            reconcile(59, [], [])
            assert stop.id in pa1.pending_orphan_cancels
            reconcile(60, [], [])
            reconcile(61, [], [])
            assert stop.id not in pa1.pending_orphan_cancels
            assert get.call_count == 2
            assert sum(r.levelname == "ERROR" and stop.id in r.message for r in caplog.records) == 1
            reconcile(62, [SimpleNamespace(symbol="NVDA", qty="1")], [stop])
            reconcile(63, [SimpleNamespace(symbol="NVDA", qty="NaN")], [stop])
            # A missing positions response cannot establish that the stop is orphaned.
            with (
                mock.patch.object(sim, "get_all_positions", return_value=None),
                mock.patch.object(sim, "get_orders", return_value=[stop]),
            ):
                execution.ensure_native_protective_stops(
                    farm, {}, session="RTH", now_utc=now_after + timedelta(seconds=63)
                )
            cancel.assert_called_once_with(stop.id)
            with mock.patch.object(stop, "symbol", None), mock.patch.object(stop, "id", answer):
                assert reconcile(63, [], [stop, stop]) == [
                    f"{pa1.account}:{answer}:STOP_SYMBOL_UNKNOWN"
                ]
                assert reconcile(63, [SimpleNamespace(symbol="NVDA", qty="1")], [stop]) == []
                assert (
                    sum(
                        "missing symbol" in r.message and answer in r.message
                        for r in caplog.records
                    )
                    == 1
                )
            cancel.assert_called_once_with(stop.id)
            get.side_effect = None
            get.return_value = SimpleNamespace(id=stop.id, status="canceled")
            reconcile(64, [], [stop])
            assert cancel.call_count == 2
            assert not pa1.pending_orphan_cancels

    caplog.clear()
    with (
        mock.patch.object(pa1, "broker_cancel"),
        mock.patch.object(execution, "_consume_read_slot", return_value=False),
        mock.patch.object(execution, "_MAX_PENDING_ORPHAN_CANCELS", 2),
    ):
        for oid in ("first", "second", "third"):
            assert not execution._paper_orphan_cancel_confirmed(pa1, oid, now_after.timestamp())
    assert list(pa1.pending_orphan_cancels) == ["second", "third"]
    assert sum(r.levelname == "ERROR" and "first" in r.message for r in caplog.records) == 1


def test_b2_orphan_stop_leg_never_supervised_or_ratcheted_with_broker_replace(
    tmp_path: Path,
) -> None:
    """b2: Once position is gone, guard is never supervised or able to broker_replace orphan."""
    farm, sims, pa1, _parent, child = _setup_filled_oto_with_working_child_and_gone_position(
        tmp_path, advance_secs=15.0
    )
    sim = sims["ALPACA_PA1"]
    now_after = sim.now
    positions = runner.refresh_accounts(farm, now_after, "RTH", publish=False)
    sim.defer_cancels(child.id, show_pending_cancel=True)
    waiting = execution.restore_guards(farm, positions, now_utc=now_after)
    assert waiting["NVDA"].position_flat_observed
    assert _open_rows(pa1) and not pa1.counters.get("orphan_stop_leg_releases")
    # The guard can disappear while the OTO cancel is still pending. No
    # standalone symbol exists to drive the confirmation helper on these passes.
    assert pa1.pending_orphan_cancels[str(child.id)] is None
    for seconds in (59, 60):
        execution.ensure_native_protective_stops(
            farm,
            {},
            session="RTH",
            now_utc=now_after + timedelta(seconds=seconds),
            snapshots={pa1.account: ([], [])},
        )
        assert (str(child.id) in pa1.pending_orphan_cancels) == (seconds < 60)
    sim.complete_cancel(child.id)

    replace_calls: list[Any] = []
    orig_replace = pa1.broker_replace

    def spy_replace(order_id: Any, req: Any, *, intent: Any = "PROTECTIVE") -> Any:
        replace_calls.append(order_id)
        return orig_replace(order_id, req, intent=intent)

    with mock.patch.object(pa1, "broker_replace", side_effect=spy_replace):
        guards = execution.restore_guards(farm, positions, now_utc=now_after)
        # If a broken build kept the guard, a favorable print would broker_replace the orphan leg.
        if "NVDA" in guards:
            guards["NVDA"].on_price(Decimal("112.00"), "RTH")

    assert "NVDA" not in guards
    assert replace_calls == []
    assert str(child.id) not in pa1.cancel_outcomes
    assert str(child.id) not in pa1.pending_orphan_cancels
    assert sim.get_order_by_id(child.id).status.value == "canceled"


def test_b2_in_memory_guard_observed_flat_never_ratchets_before_rebuild(tmp_path: Path) -> None:
    """b2 (in-memory): A guard observed flat by coverage never calls broker_replace on prints."""
    farm, sims = _make_paper_farm(tmp_path, start=_NOW, auto_fill=True)
    pa1 = farm.lanes["ALPACA_PA1"]
    sim = sims["ALPACA_PA1"]
    positions = runner.refresh_accounts(farm, _NOW, "RTH", publish=False)
    rec = pa1.submit_guarded_entry(
        symbol="NVDA",
        side="LONG",
        ref_price=Decimal("100.00"),
        natr_pct=Decimal("0.02"),
        session="RTH",
        origin="AUTO_ENTRY",
        client_order_id="m1228-mem-flat",
    )
    assert rec is not None
    positions = runner.refresh_accounts(farm, _NOW, "RTH", publish=False)
    guards = execution.restore_guards(farm, positions, now_utc=_NOW)
    assert "NVDA" in guards

    # Now position vanishes at broker while child stop stays working; coverage observes FLAT.
    sim._positions.pop("NVDA", None)
    for s in sims.values():
        s.advance(15.0)
    actions = execution.ensure_native_protective_stops(farm, guards, session="RTH", now_utc=sim.now)
    assert f"{pa1.account}:NVDA:FLAT" in actions

    # A pending ID can outlive its deadline metadata. Rebuild the deadline once,
    # without issuing another cancel or extending it on every confirmation.
    pa1.pending_orphan_cancels["orphan-manual"] = "NVDA"
    with mock.patch.object(pa1, "broker_cancel") as cancel:
        for seconds in (0, 59, 60):
            assert not execution._paper_orphan_cancel_confirmed(
                pa1, "orphan-manual", sim.now.timestamp() + seconds, standalone_symbol="NVDA"
            )
            assert ("orphan-manual" in pa1.pending_orphan_cancels) == (seconds < 60)
        cancel.assert_not_called()

    replace_calls: list[Any] = []
    orig_replace = pa1.broker_replace

    def spy_replace(order_id: Any, req: Any, *, intent: Any = "PROTECTIVE") -> Any:
        replace_calls.append(order_id)
        return orig_replace(order_id, req, intent=intent)

    with mock.patch.object(pa1, "broker_replace", side_effect=spy_replace):
        guards["NVDA"].on_price(Decimal("112.00"), "RTH")

    assert replace_calls == []


# ---------------------------------------------------------------------------
# Addendum 1 proof tests: Condition 1 (every lane) & Condition 2 (merit/perf)
# ---------------------------------------------------------------------------


def test_addendum1_quarantined_ghost_row_unseen_by_entry_readers_all_lanes(
    tmp_path: Path,
) -> None:
    """Addendum 1 Condition 1: Quarantined ghost rows on every lane are unseen by entry readers."""
    farm, _sims = _make_paper_farm(tmp_path, start=_NOW)
    for idx, (acct, sym) in enumerate(
        (("ALPACA_PA1", "NVDA"), ("ALPACA_PA2", "TQQQ"), ("ALPACA_PA3", "AAPL")), start=1
    ):
        _seed_open_entry_row(
            farm.lanes[acct],
            cid=f"ghost-all-lanes-{idx}",
            symbol=sym,
            side="LONG",
        )
    positions = runner.refresh_accounts(farm, _NOW, "RTH", publish=False)
    guards = execution.restore_guards(farm, positions, now_utc=_NOW)
    assert guards == {}

    active = execution._collect_open_symbol_sides(farm, positions=positions, guards=guards)
    for acct, sym in (("ALPACA_PA1", "NVDA"), ("ALPACA_PA2", "TQQQ"), ("ALPACA_PA3", "AAPL")):
        assert sym not in active
        assert _open_rows(farm.lanes[acct]) == []
        assert len(_quarantine_rows(farm.lanes[acct])) == 1
        assert farm.lanes[acct].counters.get("ledger_ghost_rows_quarantined", 0) == 1
        # Direct SQL check matching scanner tick handler (execution.py:24795) and reverse (19933)
        with duckdb.connect(str(farm.lanes[acct].duckdb_path), read_only=True) as db:
            assert (
                db.execute(
                    "SELECT 1 FROM paper_entry_decisions WHERE symbol=? AND closed_at IS NULL",
                    [sym],
                ).fetchone()
                is None
            )
            assert (
                db.execute(
                    "SELECT 1 FROM paper_entry_decisions WHERE symbol=? "
                    "AND closed_at > now() - INTERVAL '60 seconds'",
                    [sym],
                ).fetchone()
                is None
            )
    assert execution.find_opposing_inverse_pair_conflict("SQQQ", "LONG", active) is None


def test_addendum1_quarantined_ghost_row_excluded_from_merit_and_performance(
    tmp_path: Path,
) -> None:
    """Addendum 1 Condition 2: Quarantined ghost rows count as 0 trades/fills in merit & perf."""
    farm, _sims = _make_paper_farm(tmp_path, start=_NOW)
    pa1 = farm.lanes["ALPACA_PA1"]
    _seed_open_entry_row(
        pa1,
        cid="ghost-merit-perf-404",
        symbol="NVDA",
        side="SHORT",
        origin="AUTO_ENTRY_AUTO_REVERSE",
        entry_authority="AUTONOMOUS",
        dossier_hypothesis_id="H_TEST_M1228",
    )
    positions = runner.refresh_accounts(farm, _NOW, "RTH", publish=False)
    guards = execution.restore_guards(farm, positions, now_utc=_NOW)
    assert guards == {}
    assert len(_quarantine_rows(pa1)) == 1

    # 1. Real performance manifest & DuckDB stats readers
    duck_stats = performance._read_duckdb_counts(pa1.duckdb_path)
    assert duck_stats["duckdb_entries"] == 0
    assert duck_stats["roundtrips"] == 0
    assert duck_stats["wins"] == 0
    assert duck_stats["realized_pnl_usd"] == 0.0
    assert duck_stats["tca_fills_count"] == 0
    assert duck_stats["auto_shorts_db"] == 0
    assert duck_stats["reverses_db"] == 0
    assert duck_stats["reentries_db"] == 0

    perf_manifest = performance.aggregate_paper_farm_performance(
        manifest_dir=tmp_path, now_utc=_NOW
    )
    summary = perf_manifest["summary"]
    assert summary["roundtrips"] == 0
    assert summary["tca_fills_count"] == 0
    assert summary["win_rate"] == 0.0
    assert summary["profit_factor"] is None
    assert summary["realized_pnl_usd"] == 0.0
    for lane_row in perf_manifest["per_lane"].values():
        assert lane_row["roundtrips"] == 0
        assert lane_row["duckdb_entries"] == 0
        assert lane_row["win_rate"] == 0.0
        assert lane_row["profit_factor"] is None

    # 2. Real merit readers (_read_ledger_tables and compute_live_promotion_merit)
    tables = merit._read_ledger_tables(pa1.duckdb_path.read_bytes())
    assert tables is not None
    entry_table = tables.get("paper_entry_decisions")
    assert entry_table is not None
    assert entry_table.rows == ()
    merit_doc = merit.compute_live_promotion_merit(
        tmp_path,
        now_utc=_NOW,
        prior_state=merit.initial_promotion_state(now_utc=_NOW - timedelta(days=1)),
    )
    for leg in ("LONG", "SHORT"):
        leg_doc = merit_doc["legs"][leg]
        assert leg_doc["criteria"]["paper_round_trips"].get("observed") in (None, 0)
        cohorts = leg_doc.get("paper_breaker_cohorts", {})
        if cohorts:
            assert cohorts["all_paper_trades"]["entries_count"] == 0
            assert cohorts["all_paper_trades"]["round_trips_count"] == 0


def test_c2_incomplete_read_records_deferral_reason_for_case1_and_case2(tmp_path: Path) -> None:
    """c2 (deferral reason): Incomplete read or read_faults keeps row/stop and records why."""
    # Case 1 with explicit read_faults
    farm1, _sims1 = _make_paper_farm(tmp_path / "case1", start=_NOW)
    pa1 = farm1.lanes["ALPACA_PA1"]
    _seed_open_entry_row(pa1, cid="ghost-incomplete-c2", symbol="NVDA", side="LONG")
    positions1 = runner.refresh_accounts(farm1, _NOW, "RTH", publish=False)
    execution.restore_guards(
        farm1,
        positions1,
        now_utc=_NOW,
        read_faults=("ALPACA_PA2:*:READ_FAULT",),
    )
    assert len(_open_rows(pa1)) == 1
    assert _quarantine_rows(pa1) == []
    assert pa1.counters.get("ghost_row_quarantine_deferred_incomplete_read", 0) == 1
    assert getattr(pa1, "last_ledger_reconcile_deferral_reason", None) is not None

    # Case 2 with missing lane in positions dict
    farm2, sims2, pa1_c2, _parent, child = _setup_filled_oto_with_working_child_and_gone_position(
        tmp_path / "case2", advance_secs=15.0
    )
    now2 = sims2["ALPACA_PA1"].now
    partial_positions = {"ALPACA_PA1": {}, "ALPACA_PA3": {}}  # ALPACA_PA2 missing
    guards2 = execution.restore_guards(farm2, partial_positions, now_utc=now2)
    assert "NVDA" in guards2
    assert sims2["ALPACA_PA1"].get_order_by_id(child.id).status.value == "new"
    assert len(_open_rows(pa1_c2)) == 1
    assert pa1_c2.counters.get("orphan_stop_leg_deferred_incomplete_read", 0) == 1
    assert getattr(pa1_c2, "last_ledger_reconcile_deferral_reason", None) is not None


def test_case2_only_cancels_rows_own_tracked_child_not_unrelated_order(tmp_path: Path) -> None:
    """Case 2 releases ONLY the row's own tracked child stop, leaving unrelated orders intact."""
    farm, sims, pa1, _parent, child = _setup_filled_oto_with_working_child_and_gone_position(
        tmp_path, advance_secs=15.0
    )
    sim = sims["ALPACA_PA1"]
    # Submit an unrelated resting entry on another symbol on the same lane
    sim.set_price("AAPL", "150.00")
    sim.auto_fill = False
    unrelated = sim.submit_order(
        MarketOrderRequest(
            symbol="AAPL",
            qty=1,
            side=OrderSide.BUY,
            type=OrderType.MARKET,
            time_in_force=TimeInForce.DAY,
            client_order_id="unrelated-working-order",
        )
    )
    positions = runner.refresh_accounts(farm, sim.now, "RTH", publish=False)
    guards = execution.restore_guards(farm, positions, now_utc=sim.now)
    assert guards == {}
    assert sim.get_order_by_id(child.id).status.value == "canceled"
    assert sim.get_order_by_id(unrelated.id).status.value not in execution.TERMINAL


# ---------------------------------------------------------------------------
# Controls (c1-c8) + LIVE fail-closed: MUST pass both before (base) and after
# ---------------------------------------------------------------------------


def test_c1_404_parent_with_position_held_under_operator_confirmed(tmp_path: Path) -> None:
    """c1: A 404 parent with position held under OPERATOR_CONFIRMED stays restored and open."""
    sim = FaultInjectingAlpacaSim.for_live_branch(start=_NOW, session="RTH", auto_fill=False)
    sim.set_account(equity="100000", last_equity="100000")
    sim.set_price("NVDA", "100.00")
    sim.open_position("NVDA", 1, Decimal("100.00"))
    farm = pf.AlpacaLiveVenueCoordinator(tmp_path, trading_client=sim)
    lane = next(iter(farm.lanes.values()))
    _seed_open_entry_row(
        lane,
        cid="op-confirmed-404-held",
        symbol="NVDA",
        side="LONG",
        origin=f"{pf.MICRO_LIVE_ORIGIN_PREFIX}AUTO_ENTRY",
        entry_authority="OPERATOR_CONFIRMED",
        entry_qty=Decimal("1"),
    )
    positions = runner.refresh_accounts(farm, _NOW, "RTH", publish=False)
    guards = execution.restore_guards(farm, positions, now_utc=_NOW)
    assert "NVDA" in guards
    assert guards["NVDA"].client_id == "op-confirmed-404-held"
    assert guards["NVDA"].entry_authority == "OPERATOR_CONFIRMED"
    assert len(_open_rows(lane)) == 1
    assert _quarantine_rows(lane) == []


def test_c2_incomplete_read_keeps_row_and_stop(tmp_path: Path) -> None:
    """c2: An incomplete read (one lane missing from broker positions) keeps ghost row & stop."""
    farm, _sims = _make_paper_farm(tmp_path / "ghost", start=_NOW)
    pa1 = farm.lanes["ALPACA_PA1"]
    _seed_open_entry_row(pa1, cid="ghost-c2-missing-lane", symbol="NVDA", side="LONG")
    incomplete_positions = {"ALPACA_PA1": {}, "ALPACA_PA3": {}}  # PA2 missing (read fault)
    execution.restore_guards(farm, incomplete_positions, now_utc=_NOW)
    assert len(_open_rows(pa1)) == 1
    assert _quarantine_rows(pa1) == []

    farm2, sims2, pa1_2, _parent, child = _setup_filled_oto_with_working_child_and_gone_position(
        tmp_path / "orphan", advance_secs=15.0
    )
    guards2 = execution.restore_guards(
        farm2, {"ALPACA_PA1": {}, "ALPACA_PA3": {}}, now_utc=sims2["ALPACA_PA1"].now
    )
    assert "NVDA" in guards2
    assert sims2["ALPACA_PA1"].get_order_by_id(child.id).status.value == "new"
    assert len(_open_rows(pa1_2)) == 1

    sim = sims2[pa1_2.account]
    sim.open_position("NVDA", _parent.filled_qty, "100")
    positions = runner.refresh_accounts(farm2, sim.now, "RTH", publish=False)
    for attrs in ({"qty": "NaN"}, {"qty": "bad"}, {}, {"qty": None}):
        positions[pa1_2.account]["NVDA"] = SimpleNamespace(symbol="NVDA", side="long", **attrs)
        guards = execution.restore_guards(farm2, positions, now_utc=sim.now)
        assert sim.get_order_by_id(child.id).status.value == "new"
        assert "NVDA" in guards and _open_rows(pa1_2)
        record = execution.build_lossless_coverage_record(
            farm2, guards, positions, session="RTH", now_utc=sim.now, last_feed_trade={}
        )
        assert not record["all_shares_protected"]
        assert record["positions_unreadable"] == ["ALPACA_PA1:NVDA"]


def test_c3_fresh_fill_under_10s_is_kept(tmp_path: Path) -> None:
    """c3: A filled entry under 10 s settle time keeps its guard, row, and working child stop."""
    farm, sims, pa1, _parent, child = _setup_filled_oto_with_working_child_and_gone_position(
        tmp_path, advance_secs=3.0
    )
    sim = sims["ALPACA_PA1"]
    positions = runner.refresh_accounts(farm, sim.now, "RTH", publish=False)
    guards = execution.restore_guards(farm, positions, now_utc=sim.now)
    assert "NVDA" in guards
    assert sim.get_order_by_id(child.id).status.value == "new"
    assert len(_open_rows(pa1)) == 1


def test_c4_adopted_or_synthetic_row_closes_by_existing_path(tmp_path: Path) -> None:
    """c4: An adopted or synthetic row with no position closes via _close_flat_entry_decision."""
    farm, _sims = _make_paper_farm(tmp_path, start=_NOW)
    pa1 = farm.lanes["ALPACA_PA1"]
    _seed_open_entry_row(
        pa1,
        cid="adopted-alpaca_pa1-nvda-1234567890ab",
        symbol="NVDA",
        side="LONG",
        origin=execution._ADOPTED_EXTERNAL_ORIGIN,
        entry_authority="OWNER_ADOPTED",
        adopted_external=True,
    )
    positions = runner.refresh_accounts(farm, _NOW, "RTH", publish=False)
    guards = execution.restore_guards(farm, positions, now_utc=_NOW)
    assert guards == {}
    assert _open_rows(pa1) == []
    assert _quarantine_rows(pa1) == []
    rows = _all_decision_rows(pa1)
    assert len(rows) == 1
    assert rows[0][3] is not None
    assert rows[0][4] == "NATIVE_STOP_OR_EXTERNAL_CLOSE"


def test_c5_non_404_api_error_still_raises(tmp_path: Path) -> None:
    """c5: A non-404 APIError from get_order_by_client_id still raises."""
    farm, sims = _make_paper_farm(tmp_path, start=_NOW)
    pa1 = farm.lanes["ALPACA_PA1"]
    _seed_open_entry_row(pa1, cid="api-500-row", symbol="NVDA", side="LONG")
    positions = runner.refresh_accounts(farm, _NOW, "RTH", publish=False)
    sims["ALPACA_PA1"].fail_next("get_order_by_client_id", 500)
    with pytest.raises(APIError) as exc_info:
        execution.restore_guards(farm, positions, now_utc=_NOW)
    assert exc_info.value.status_code == 500
    assert len(_open_rows(pa1)) == 1


def test_c6_partial_fill_with_position_held_keeps_stop(tmp_path: Path) -> None:
    """c6: A held position of any size (including a partial fill) keeps its row and stop."""
    start = datetime.now(UTC).replace(microsecond=0) - timedelta(seconds=20)
    farm, sims = _make_paper_farm(tmp_path, start=start, auto_fill=False)
    pa1 = farm.lanes["ALPACA_PA1"]
    sim = sims["ALPACA_PA1"]
    runner.refresh_accounts(farm, start, "RTH", publish=False)
    rec = pa1.submit_guarded_entry(
        symbol="NVDA",
        side="LONG",
        ref_price=Decimal("100.00"),
        natr_pct=Decimal("0.02"),
        session="RTH",
        origin="AUTO_ENTRY",
        client_order_id="m1228-partial-fill",
    )
    assert rec is not None
    parent = sim.get_order_by_client_id(rec["client_order_id"])
    sim.fill_partial(parent.id, Decimal("2"))
    for s in sims.values():
        s.advance(15.0)
    positions = runner.refresh_accounts(farm, sim.now, "RTH", publish=False)
    assert "NVDA" in positions["ALPACA_PA1"]
    guards = execution.restore_guards(farm, positions, now_utc=sim.now)
    assert "NVDA" in guards
    assert len(_open_rows(pa1)) == 1
    assert _quarantine_rows(pa1) == []
    # The OTO child stop leg stays held (non-terminal) while the partial fill is held.
    open_stops = [
        o for o in sim.inspect_orders("open", "NVDA") if getattr(o, "stop_price", None) is not None
    ]
    assert len(open_stops) == 1
    assert sim.get_order_by_id(open_stops[0].id).status.value not in execution.TERMINAL

    # Also test a filled entry with a partially reduced held position and working stop > 10 s.
    farm2, sims2 = _make_paper_farm(tmp_path / "partial_held", start=_NOW, auto_fill=True)
    pa1_2 = farm2.lanes["ALPACA_PA1"]
    sim2 = sims2["ALPACA_PA1"]
    runner.refresh_accounts(farm2, _NOW, "RTH", publish=False)
    rec2 = pa1_2.submit_guarded_entry(
        symbol="NVDA",
        side="LONG",
        ref_price=Decimal("100.00"),
        natr_pct=Decimal("0.02"),
        session="RTH",
        origin="AUTO_ENTRY",
        client_order_id="m1228-partial-held-oto",
    )
    assert rec2 is not None
    child2 = [
        o for o in sim2.inspect_orders("open", "NVDA") if getattr(o, "stop_price", None) is not None
    ][0]
    # Reduce held position to 1 share (partial position still held) and advance past 10 s settle.
    sim2._positions["NVDA"].qty = Decimal("1")
    for s in sims2.values():
        s.advance(15.0)
    positions2 = runner.refresh_accounts(farm2, sim2.now, "RTH", publish=False)
    assert "NVDA" in positions2["ALPACA_PA1"]
    guards2 = execution.restore_guards(farm2, positions2, now_utc=sim2.now)
    assert "NVDA" in guards2
    assert sim2.get_order_by_id(child2.id).status.value == "new"
    assert len(_open_rows(pa1_2)) == 1


def test_c7_lane_scope_other_lane_read_or_position_does_not_close_row(tmp_path: Path) -> None:
    """c7: A row on one lane is not closed by a flat read or position on another lane."""
    # (1) PA1 holds NVDA with a 404 parent; PA2 and PA3 are flat -> PA1 row stays open.
    farm, sims = _make_paper_farm(tmp_path, start=_NOW)
    pa1 = farm.lanes["ALPACA_PA1"]
    sims["ALPACA_PA1"].open_position("NVDA", 5, Decimal("100.00"))
    _seed_open_entry_row(pa1, cid="pa1-404-but-held", symbol="NVDA", side="LONG")
    positions = runner.refresh_accounts(farm, _NOW, "RTH", publish=False)
    assert "NVDA" in positions["ALPACA_PA1"]
    assert "NVDA" not in positions["ALPACA_PA2"]
    assert "NVDA" not in positions["ALPACA_PA3"]
    execution.restore_guards(farm, positions, now_utc=_NOW)
    assert len(_open_rows(pa1)) == 1
    assert _quarantine_rows(pa1) == []

    # (2) PA1 holds NVDA with filled OTO + working stop; PA2/PA3 flat -> PA1 stop stays working.
    farm2, sims2 = _make_paper_farm(tmp_path / "oto", start=_NOW, auto_fill=True)
    pa1_2 = farm2.lanes["ALPACA_PA1"]
    sim1_2 = sims2["ALPACA_PA1"]
    runner.refresh_accounts(farm2, _NOW, "RTH", publish=False)
    rec = pa1_2.submit_guarded_entry(
        symbol="NVDA",
        side="LONG",
        ref_price=Decimal("100.00"),
        natr_pct=Decimal("0.02"),
        session="RTH",
        origin="AUTO_ENTRY",
        client_order_id="pa1-oto-held-lane-scope",
    )
    assert rec is not None
    child = [
        o
        for o in sim1_2.inspect_orders("open", "NVDA")
        if getattr(o, "stop_price", None) is not None
    ][0]
    for s in sims2.values():
        s.advance(15.0)
    positions2 = runner.refresh_accounts(farm2, sim1_2.now, "RTH", publish=False)
    guards2 = execution.restore_guards(farm2, positions2, now_utc=sim1_2.now)
    assert "NVDA" in guards2
    assert sim1_2.get_order_by_id(child.id).status.value == "new"
    assert len(_open_rows(pa1_2)) == 1


def test_c8_risk_py_sha256_unchanged() -> None:
    """c8: Immutable src/tier0_sota/risk.py hash stays byte-identical."""
    risk_path = Path(__file__).resolve().parents[1] / "src" / "tier0_sota" / "risk.py"
    digest = hashlib.sha256(risk_path.read_bytes()).hexdigest()
    assert digest == _RISK_SHA256


def test_live_path_unchanged_for_case1_and_case2(tmp_path: Path) -> None:
    """Fail-closed: LIVE lanes never quarantine Case 1 ghost rows or cancel Case 2 child stops."""
    # Case 1 on LIVE
    sim = FaultInjectingAlpacaSim.for_live_branch(start=_NOW, session="RTH", auto_fill=False)
    sim.set_account(equity="100000", last_equity="100000")
    sim.set_price("NVDA", "100.00")
    farm = pf.AlpacaLiveVenueCoordinator(tmp_path / "live1", trading_client=sim)
    (tmp_path / "live1").mkdir(parents=True, exist_ok=True)
    lane = next(iter(farm.lanes.values()))
    _seed_open_entry_row(
        lane,
        cid="live-ghost-404",
        symbol="NVDA",
        side="LONG",
        origin="AUTO_ENTRY",
        entry_authority="AUTONOMOUS",
    )
    positions = runner.refresh_accounts(farm, _NOW, "RTH", publish=False)
    guards = execution.restore_guards(farm, positions, now_utc=_NOW)
    assert guards == {}
    assert len(_open_rows(lane)) == 1
    assert _quarantine_rows(lane) == []

    # Case 2 on LIVE: filled OTO entry with position gone and working child stop > 10s
    sim2 = FaultInjectingAlpacaSim.for_live_branch(start=_NOW, session="RTH", auto_fill=True)
    sim2.set_account(equity="100000", last_equity="100000")
    sim2.set_price("NVDA", "100.00")
    live2_dir = tmp_path / "live2"
    live2_dir.mkdir(parents=True, exist_ok=True)
    farm2 = pf.AlpacaLiveVenueCoordinator(live2_dir, trading_client=sim2)
    lane2 = next(iter(farm2.lanes.values()))
    from alpaca.trading.enums import OrderClass
    from alpaca.trading.requests import StopLossRequest

    order = sim2.submit_order(
        MarketOrderRequest(
            symbol="NVDA",
            qty=1,
            side=OrderSide.BUY,
            type=OrderType.MARKET,
            time_in_force=TimeInForce.DAY,
            order_class=OrderClass.OTO,
            stop_loss=StopLossRequest(stop_price=98.0),
            client_order_id="live-case2-oto",
        )
    )
    order = sim2.get_order_by_id(order.id)
    assert order.status.value == "filled"
    child = [
        o for o in sim2.inspect_orders("open", "NVDA") if getattr(o, "stop_price", None) is not None
    ][0]
    _seed_open_entry_row(
        lane2,
        cid="live-case2-oto",
        symbol="NVDA",
        side="LONG",
        origin="AUTO_ENTRY",
        entry_authority="OPERATOR_CONFIRMED",
        entry_qty=Decimal("1"),
    )
    sim2._positions.pop("NVDA", None)
    sim2.advance(15.0)
    positions2 = runner.refresh_accounts(farm2, sim2.now, "RTH", publish=False)
    guards2 = execution.restore_guards(farm2, positions2, now_utc=sim2.now)
    assert "NVDA" in guards2
    assert sim2.get_order_by_id(child.id).status.value == "new"
    assert len(_open_rows(lane2)) == 1
    # A standalone funded orphan still uses the funded exit slot and direct cancel.
    stop = SimpleNamespace(id="stop-live", client_order_id="stop-live", symbol="AMD", status="new")
    with mock.patch.object(lane2, "broker_cancel") as cancel:
        actions = execution.ensure_native_protective_stops(
            farm2, {}, session="RTH", now_utc=sim2.now, snapshots={lane2.account: ([], [stop])}
        )
        cancel.assert_called_once_with(stop.id)
    assert actions == [f"{lane2.account}:AMD:STOP_ORPHAN_RELEASED"]
    assert not lane2.pending_orphan_cancels
    # The paper sweep and symbol diagnostics never run for a funded lane.
    lane2.pending_orphan_cancels.update({"no-deadline": None, "expired": None})
    lane2.__dict__["_orphan_cancel_deadlines"] = {"expired": 0.0}
    stop.symbol = None
    with mock.patch.object(lane2, "broker_cancel") as cancel:
        actions = execution.ensure_native_protective_stops(
            farm2, {}, session="RTH", now_utc=sim2.now, snapshots={lane2.account: ([], [stop])}
        )
        cancel.assert_called_once_with(stop.id)
    assert actions == [f"{lane2.account}::STOP_ORPHAN_RELEASED"]
    assert lane2.pending_orphan_cancels == {"no-deadline": None, "expired": None}
    assert lane2.__dict__["_orphan_cancel_deadlines"] == {"expired": 0.0}
