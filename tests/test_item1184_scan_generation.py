"""Item 1184. Synthetic scans, adopted positions and queued reverses only."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from alpaca.data.enums import DataFeed
from tests import test_live_merit as evidence
from tests import test_live_tiers as tiers
from tests import test_paper_lane_strategy_assignment as strategy
from tests.test_execution_auto_reverse_reentry import (
    _FakeDataClient,
    _make_closed_or_open_guard,
    _make_farm,
)
from tests.test_execution_pyramid_protection import _covered
from tests.test_ibkr_paper_native_submitter import _du_test_account, _StubIbkrTransport
from tests.test_item736_feed_backlog_honest_liveness import _touch_a_ledger
from tests.test_item960_coverage_admission import _flat
from tests.test_item960_pending_entry import _reverse

from tier0_sota.live import execution as ex
from tier0_sota.live import paper_farm

pytestmark = pytest.mark.usefixtures("no_live_broker_access")

_ROW = {
    "symbol": "NVDA",
    "research_conviction_score": "90",
    "realized_vol_annual": "0.15",
    "confidence_tier": "DECISIVE_TIER_S",
    "mtf_sync_state": "STRONG_LONG",
}


@pytest.mark.parametrize("live", [True, False])
@pytest.mark.parametrize("present", [True, False])
def test_adopted_long_add(tmp_path: Path, live: bool, present: bool) -> None:
    _, guard, sim = _covered(tmp_path, live=live)
    assert guard.adopted_external and guard.entry_authority == "OWNER_LINEAGE"
    guard.entry_origin = "TV_HALF_AUTO_CONFIRMED"
    path = tmp_path / tiers._SCAN_MANIFEST
    for age, rows in [(45, [_ROW]), (1, [_ROW] if present else [])]:
        stamp = (sim.now - timedelta(seconds=age)).isoformat()
        path.write_text(json.dumps({"generated_at_utc": stamp, "entries": rows}))
        row = ex._lookup_mover_entry(tmp_path, "NVDA")
        ex._sync_guard_pyramid_metadata(
            guard,
            macro_regime=1,
            stress_vix_level=Decimal("16"),
            row_meta=row,
            scan_generation=stamp,
        )
    guard.last_stop_replace_mono = guard.last_pyramid_mono = 0
    result = ex.execute_house_money_pyramid_tranche(
        guard.lane,
        guard,
        session="RTH",
        now_utc=sim.now,
        quote_price=Decimal("105"),
        spread_bps=Decimal("2"),
        entry_authority=guard.entry_authority,
        coverage_snapshot=_flat(sim.now) | {"observed_mono": ex.time.monotonic()} if live else None,
    )
    assert result["ok"] is present, result["reason"]
    assert (tiers._position_qty(sim, "NVDA") > 1000) is present
    assert guard.macro_regime == 1 and guard.stress_vix_level == 16
    if present:
        with ex.open_bounded_duckdb(guard.lane.duckdb_path, read_only=True) as db:
            assert db.execute(
                "SELECT pyramid_scan_generation FROM paper_wire_orders "
                "WHERE order_type='PYRAMID_IOC_LIMIT'"
            ).fetchall() == [(stamp,)]
    else:
        assert guard.conviction_score is guard.realized_vol_annual is None
        assert guard.confidence_tier is guard.mtf_sync_state is None


@pytest.mark.parametrize("state", ["gone", "stopped", "sparse", "present"])
def test_supervisor_generation(tmp_path: Path, state: str) -> None:
    sim = tiers._live_sim(session="RTH")
    sim.set_price("NVDA", "100")
    sim.open_position("NVDA", 10, "100")
    doc = tiers._scan_with_movers("NVDA")
    doc["entries"][0].update(_ROW)
    observed: list[Decimal | None] = []

    def advance(ctx: Any) -> None:
        observed.append(ctx.guards["NVDA"].conviction_score)
        doc["generated_at_utc"] = (
            datetime.now(UTC) - timedelta(seconds=3600 if state == "stopped" else 1)
        ).isoformat()
        if state == "gone":
            doc["entries"] = []
        if state == "sparse":
            doc["entries"] = [{"symbol": "NVDA"}]
        (tmp_path / "manifests" / tiers._SCAN_MANIFEST).write_text(json.dumps(doc))

    def inspect(ctx: Any) -> None:
        current = ctx.guards["NVDA"]
        observed.append(current.conviction_score)
        if state == "present":
            assert current.pyramid_scan_generation == doc["generated_at_utc"]

    run = tiers._run_p3_supervisor(
        tmp_path, sim, session="RTH", ticks=6, scan_doc=doc, script={2: advance, 5: inspect}
    )
    assert observed == [90, 90 if state == "present" else None]
    if state == "stopped":
        assert any(d["status"] == "STALE_SCAN" for d in run.drive.docs[tiers._EXECUTION_STATUS])


@pytest.mark.parametrize(
    ("live", "age", "real"),
    [
        (True, 3600, True),
        (True, 3600, False),
        (True, 45, True),
        (True, 45, False),
        (True, 90, True),
        (True, -1, True),
        (True, None, False),
        (True, "bad", True),
        (False, 3600, True),
        (False, 45, True),
        (False, None, False),
    ],
)
def test_reverse_scan(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, live: bool, age: int | str | None, real: bool
) -> None:
    now = datetime.now(UTC)
    if live:
        sim = tiers._live_sim(session="RTH", start=now)
        sim.set_price("NVDA", "100.00")
        sim.set_asset("NVDA", shortable=True, easy_to_borrow=True)
        farm, lane = tiers._live_farm(tmp_path, sim)
        lane.start_equity = Decimal("100000")
        lane.equity_verified_at = now.timestamp()
        (tmp_path / tiers._TCA_MANIFEST).write_text(json.dumps(tiers._MEASURED_TCA_RECEIPT))
    else:
        farm, brokers = _make_farm(tmp_path)
        for broker in brokers.values():
            broker.etb_symbols.add("NVDA")
        lane = farm.lanes["ALPACA_PA1"]
    doc: dict[str, Any] = {"entries": [{"symbol": "NVDA"}] if real else []}
    if age is not None:
        doc["generated_at_utc"] = (
            (now - timedelta(seconds=age)).isoformat() if isinstance(age, int) else age
        )
    (tmp_path / tiers._SCAN_MANIFEST).write_text(json.dumps(doc))
    reverse = ex.PendingReverseCandidate(
        source_symbol="NVDA",
        source_side="LONG",
        source_client_id="owner-1",
        reverse_symbol="NVDA",
        reverse_side="SHORT",
        reverse_origin="DIRECT_SHORT_ETB",
        fallback_inverse_symbol="NVDS",
        session="RTH",
        natr_pct=Decimal("0.02"),
        spread_bps=Decimal("1"),
        trigger_px=Decimal("100"),
        armed_at_utc=now.isoformat(),
        enqueued_at_utc=now.isoformat(),
        preferred_account=lane.account,
        paper_only=not live,
        entry_authority="OWNER_LINEAGE",
    )
    monkeypatch.setattr(
        ex,
        "evaluate_mtf_decisive_entry",
        lambda *a, **kw: {"admitted": True, "symbol_quality_tier": "TIER_1_MEGA_FLAGSHIP_LIQUID"},
    )
    guards: dict[str, ex.Guard] = {}
    pending = {"NVDA": reverse}
    result = ex.admit_pending_reverse_on_tick(
        farm=farm,
        manifest_dir=tmp_path,
        data=tiers._FreshQuotes(now),
        trade=SimpleNamespace(symbol="NVDA", price=100, timestamp=now),
        feed=DataFeed.SIP,
        session="RTH",
        guards=guards,
        pending_reverses=pending,
        reentry_cooldowns={},
        now_utc=now,
        coverage_snapshot=_flat(now) | {"observed_mono": ex.time.monotonic()},
    )
    stale = not isinstance(age, int) or not 0 <= age < 90
    if live and stale:
        assert result == (False, "REVERSE_SCAN_STALE")
        assert not sim.calls("submit_order")
        decision = pending["NVDA"].to_dict()["reverse_scan_decision"]
        assert decision["reason"] == result[1]
    else:
        assert result == (True, "AUTO_REVERSE_DISPATCHED")
        if live:
            assert (int(sim.calls("submit_order")[0].payload["qty"]) > 1) is real
            return
        guard = guards["NVDA"]
        assert guard.reconcile_reverse_decision is None
        with ex.open_bounded_duckdb(guard.lane.duckdb_path, read_only=True) as db:
            stored = db.execute(
                "SELECT reconcile_reverse_state FROM paper_entry_decisions WHERE client_order_id=?",
                [guard.client_id],
            ).fetchone()
        assert stored is not None
        decision = json.loads(stored[0])["reverse_scan_decision"]
        assert decision == guard.reverse_scan_decision
        assert decision.get("source_account") == reverse.preferred_account
        assert decision.get("source_client_id") == reverse.source_client_id
    assert decision is not None
    assert decision["scan_age_seconds"] == (age if isinstance(age, int) else None)
    assert ("scan age" in decision.get("tags", [])) is stale


def test_ledger_rebuild_preserves_current_derived_signal(tmp_path: Path) -> None:
    sim = tiers._live_sim(session="RTH")
    sim.set_price("NVDA", "100")
    sim.open_position("NVDA", 10, "100")
    doc = tiers._scan_with_movers("NVDA")
    previous: list[ex.Guard] = []

    def enrich(ctx: Any) -> None:
        guard = ctx.guards["NVDA"]
        previous.append(guard)
        # Derived after the raw scan was published.
        guard.conviction_score = Decimal("93")
        guard.confidence_tier = "DECISIVE_TIER_S"
        guard.mtf_sync_state = "STRONG_LONG"
        _touch_a_ledger(ctx)

    def inspect(ctx: Any) -> None:
        guard = ctx.guards["NVDA"]
        assert guard is not previous[0]
        assert guard.pyramid_scan_generation == doc["generated_at_utc"]
        assert guard.conviction_score == 93
        assert guard.confidence_tier == "DECISIVE_TIER_S"
        assert guard.mtf_sync_state == "STRONG_LONG"

    tiers._run_p3_supervisor(
        tmp_path,
        sim,
        session="RTH",
        ticks=6,
        scan_doc=doc,
        script={2: enrich, 5: inspect},
        constants={"LEDGER_REBUILD_MIN_INTERVAL_SECS": 0.0},
    )


def test_rebuild_and_expiry_between_refreshes(tmp_path: Path) -> None:
    _, old, sim = _covered(tmp_path)
    stamp = sim.now.isoformat()
    ex._sync_guard_pyramid_metadata(old, row_meta=_ROW, scan_generation=stamp, macro_regime=1)
    old.last_stop_replace_mono = old.last_pyramid_mono = 0
    fresh = ex.Guard(
        old.lane,
        old.client_id,
        old.symbol,
        old.side,
        old.initial,
        old.stop,
        old.natr,
        "RTH",
        False,
        old.parent,
    )
    ex._merge_guard_runtime_state(fresh, old, scan_generation=stamp)
    assert fresh.conviction_score == 90
    reason, _ = ex._pyramid_in_memory_preflight_reason(
        fresh.lane,
        fresh,
        session="RTH",
        minute_et=660,
        now_s=sim.now.timestamp() + 90,
        scan_generation=stamp,
    )
    assert reason == "PYRAMID_METADATA_UNAVAILABLE"
    ex._merge_guard_runtime_state(
        fresh, old, scan_generation=(sim.now + timedelta(seconds=1)).isoformat()
    )
    assert fresh.conviction_score is fresh.pyramid_scan_generation is None
    assert fresh.macro_regime == 1 and fresh.stop == old.stop


@pytest.mark.parametrize("tagged", [True, False])
@pytest.mark.parametrize("ibkr", [True, False])
def test_reverse_leg_merit(tmp_path: Path, tagged: bool, ibkr: bool) -> None:
    plan = evidence._base_plan()
    # Move shorts to a different ledger so an Alpaca reverse must link across accounts.
    paper = plan["paper"]
    plan["paper2"] = evidence._idle_spec(paper, 2)
    for key, split in (("entries", 8), ("fills", 16)):
        plan["paper2"][key] = paper[key][split:]
        paper[key] = paper[key][:split]
    plan["paper2"]["entries"][0]["origin"] = "DIRECT_SHORT_ETB_AUTO_REVERSE"
    path = evidence._write_plan(tmp_path / "proof", plan)
    ledger = path / evidence.PAPER_FILES[0 if ibkr else 1]
    # An IBKR opening order is outside merit. Its Alpaca exit carries the tag.
    key = "reverse_exit_scan_decision" if ibkr else "reverse_scan_decision"
    decision = {
        "tags": ["scan age"] if tagged else [],
        "source_account": "ALPACA_PA1",
        "source_client_id": "rt-LONG-0",
    }
    with ex.open_bounded_duckdb(ledger) as db:
        db.execute("ALTER TABLE paper_entry_decisions ADD COLUMN reconcile_reverse_state VARCHAR")
        db.execute(
            "UPDATE paper_entry_decisions SET reconcile_reverse_state=? WHERE client_order_id=?",
            [json.dumps({key: decision}), "rt-LONG-0" if ibkr else "rt-SHORT-0"],
        )
    evidence._stamp(ledger, evidence.NOW - timedelta(hours=1))
    report = evidence.compute_live_promotion_merit(
        path, now_utc=evidence.NOW, thresholds=evidence.SMALL, prior_state=evidence.NO_HISTORY
    )
    counts = {
        side: report["legs"][side]["criteria"]["paper_round_trips"]["observed"]
        for side in ("SHORT", "LONG")
    }
    assert counts == {"SHORT": 8 - (tagged and not ibkr), "LONG": 8 - tagged}
    assert report["all_paper_trades"]["tca_fills_count"] == 2 * sum(counts.values())


@pytest.mark.parametrize("tagged", [True, False])
def test_ibkr_reverse_ledger(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, tagged: bool) -> None:
    now = strategy._PRE_CUTOVER_OVERNIGHT_BOATS_UTC
    monkeypatch.setattr(paper_farm, "datetime", strategy._anchored_datetime_cls(now))
    farm, brokers = _make_farm(tmp_path)
    broker = brokers["ALPACA_PA1"]
    broker.overnight_symbols.add("NVDA")
    broker.etb_symbols.add("NVDA")
    farm.ibkr.attach_native_submitter(
        account_id=_du_test_account("1234567"),
        transport=_StubIbkrTransport(),
        synthetic_supervisor_armed=True,
        overnight_permission_verified=True,
    )
    farm.ibkr.write_status(gateway_ready=True, equity=100000.0, now_utc=now)
    guard = _make_closed_or_open_guard(farm, symbol="NVDA", now_utc=now)
    with ex.open_bounded_duckdb(guard.lane.duckdb_path) as db:
        paper_farm._ensure_entry_decisions_table(db)
        db.execute(
            "INSERT INTO paper_entry_decisions (client_order_id,symbol,side,closed_at) "
            "VALUES (?, 'NVDA', 'LONG', ?)",
            [guard.client_id, now],
        )
    pending: dict[str, ex.PendingReverseCandidate] = {}
    cooldowns: dict[str, Any] = {}
    ex.reconcile_closed_guards_for_reverse_and_reentry(
        farm,
        prev_guards={"NVDA": guard},
        active_guards={},
        positions={k: {} for k in farm.lanes},
        pending_reverses=pending,
        reentry_cooldowns=cooldowns,
        session="OVERNIGHT",
        now_utc=now,
    )
    age = 3600 if tagged else 45
    stamp = (now - timedelta(seconds=age)).isoformat()
    (tmp_path / tiers._SCAN_MANIFEST).write_text(json.dumps({"generated_at_utc": stamp}))
    quotes = _FakeDataClient({"NVDA": (139.99, 140.01)})
    quotes.now_override = now
    result = ex.admit_pending_reverse_on_tick(
        farm=farm,
        manifest_dir=tmp_path,
        data=quotes,
        guards={},
        pending_reverses=pending,
        reentry_cooldowns=cooldowns,
        session="OVERNIGHT",
        feed=DataFeed.BOATS,
        trade=SimpleNamespace(symbol="NVDA", price=140, timestamp=now),
        now_utc=now,
    )
    assert result == (True, "IBKR_NATIVE_ORDER_SUBMITTED")
    submitter = farm.ibkr.submitter
    assert submitter is not None
    with ex.open_bounded_duckdb(submitter.duckdb_path, read_only=True) as db:
        order = db.execute("SELECT * FROM ibkr_paper_orders WHERE NOT is_exit")
        [values] = order.fetchall()
        row = dict(zip([column[0] for column in order.description], values, strict=True))
    assert row.get("reverse_scan_decision")
    decision = json.loads(row["reverse_scan_decision"])
    assert decision["scan_age_seconds"] == age
    assert decision["tags"] == (["scan age"] if tagged else [])
    with ex.open_bounded_duckdb(guard.lane.duckdb_path, read_only=True) as db:
        state = db.execute(
            "SELECT reconcile_reverse_state FROM paper_entry_decisions WHERE client_order_id=?",
            [guard.client_id],
        ).fetchall()[0][0]
    assert json.loads(state)["reverse_exit_scan_decision"] == decision


@pytest.mark.parametrize("present", [True, False])
def test_restore_legacy_add(tmp_path: Path, present: bool) -> None:
    farm, guard, sim = _covered(tmp_path, live=False)
    positions = ex.refresh_accounts(farm, sim.now, "RTH", publish=False)
    lane = guard.lane
    with ex.open_bounded_duckdb(lane.duckdb_path) as db:
        if present:
            db.execute(
                "ALTER TABLE paper_wire_orders DROP COLUMN IF EXISTS pyramid_scan_generation"
            )
        db.execute(
            "INSERT INTO paper_wire_orders (ts_utc,account,broker_order_id,symbol,side,order_type) "
            "SELECT decided_at + INTERVAL 1 MINUTE, ?, "
            "'old-add', symbol, side, 'PYRAMID_IOC_LIMIT' FROM paper_entry_decisions "
            "WHERE client_order_id=?",
            [lane.account, guard.client_id],
        )
        if not present:
            # A later add with durable scan provenance must never be labeled legacy.
            db.execute(
                "ALTER TABLE paper_wire_orders "
                "ADD COLUMN IF NOT EXISTS pyramid_scan_generation VARCHAR"
            )
            db.execute(
                "INSERT INTO paper_wire_orders SELECT * REPLACE ('new-add' AS broker_order_id, "
                "? AS pyramid_scan_generation) FROM paper_wire_orders "
                "WHERE broker_order_id='old-add'",
                [sim.now.isoformat()],
            )
        before = db.execute("SELECT * FROM paper_wire_orders").fetchall()
        assert any(row[3] == "old-add" for row in before)
    restored = ex.restore_guards(farm, positions)["NVDA"]
    ex._sync_guard_pyramid_metadata(restored, scan_generation=None, row_meta=None)
    assert "pyramid_add_tags" not in restored.to_position_snapshot("RTH")
    stamp = sim.now.isoformat()
    ex._sync_guard_pyramid_metadata(
        restored, scan_generation=stamp, row_meta=_ROW if present else None
    )
    expected = {} if present else {"old-add": ["row gone"]}
    assert restored.to_position_snapshot("RTH").get("pyramid_add_tags", {}) == expected
    again = ex.restore_guards(farm, positions, existing_guards={"NVDA": restored})["NVDA"]
    ex._sync_guard_pyramid_metadata(
        again, scan_generation=stamp, row_meta=None if present else _ROW
    )
    assert again.to_position_snapshot("RTH").get("pyramid_add_tags", {}) == expected
    with ex.open_bounded_duckdb(lane.duckdb_path, read_only=True) as db:
        assert db.execute("SELECT * FROM paper_wire_orders").fetchall() == before


@pytest.mark.parametrize("changed", [None, 30])
def test_restore_existing_generation(tmp_path: Path, changed: int | None) -> None:
    farm, guard, sim = _covered(tmp_path)
    positions = ex.refresh_accounts(farm, sim.now, "RTH", publish=False)
    ex._sync_guard_pyramid_metadata(
        guard,
        scan_generation=sim.now.isoformat(),
        macro_regime=1,
        row_meta=_ROW,
    )
    assert guard.conviction_score == 90
    generation = (sim.now + timedelta(seconds=changed)).isoformat() if changed else None
    rebuilt = ex.restore_guards(
        farm,
        positions,
        existing_guards={"NVDA": guard},
        scan_generation=generation,
    )["NVDA"]
    assert rebuilt.pyramid_scan_generation is rebuilt.conviction_score is None
    assert rebuilt.realized_vol_annual is rebuilt.mtf_sync_state is rebuilt.confidence_tier is None
    assert rebuilt.stop >= guard.stop and rebuilt.lock_tier >= guard.lock_tier
    assert rebuilt.macro_regime == 1


def test_stale_before_broker(tmp_path: Path) -> None:
    sim = tiers._live_sim(session="RTH", start=datetime.now(UTC))
    args = _reverse(tmp_path, sim)
    stamp = (sim.now - timedelta(seconds=3600)).isoformat()
    (tmp_path / tiers._SCAN_MANIFEST).write_text(json.dumps({"generated_at_utc": stamp}))
    sim.reset_call_log()
    assert ex.admit_pending_reverse_on_tick(**args) == (False, "REVERSE_SCAN_STALE")
    assert not sim.calls()
    args["now_utc"] = args["trade"].timestamp = sim.now + timedelta(seconds=301)
    assert ex.admit_pending_reverse_on_tick(**args) == (False, "PENDING_REVERSE_EXPIRED")
    assert not args["pending_reverses"] and not sim.calls()


def test_reverse_crosses_boundary(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    sim = tiers._live_sim(session="RTH", start=datetime.now(UTC))
    args = _reverse(tmp_path, sim)
    del args["now_utc"]
    stamp = (sim.now - timedelta(seconds=89)).isoformat()
    (tmp_path / tiers._SCAN_MANIFEST).write_text(json.dumps({"generated_at_utc": stamp}))
    monkeypatch.setattr(ex, "datetime", strategy._anchored_datetime_cls(sim.now))

    def score(*args: Any, **kwargs: Any) -> dict[str, Any]:
        monkeypatch.setattr(
            ex, "datetime", strategy._anchored_datetime_cls(sim.now + timedelta(seconds=2))
        )
        return {"admitted": True, "symbol_quality_tier": "TIER_1_MEGA_FLAGSHIP_LIQUID"}

    monkeypatch.setattr(ex, "evaluate_mtf_decisive_entry", score)
    assert ex.admit_pending_reverse_on_tick(**args) == (False, "REVERSE_SCAN_STALE")
    assert args["pending_reverses"]["NVDA"].reverse_scan_decision["scan_age_seconds"] == 91
    assert not sim.calls("submit_order")
