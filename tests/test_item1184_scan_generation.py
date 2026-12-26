"""Item 1184. Synthetic scans, adopted positions and queued reverses only."""

from __future__ import annotations

import asyncio
import json
import shutil
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import pytest
from alpaca.data.enums import DataFeed
from tests import test_live_merit as evidence
from tests import test_live_tiers as tiers
from tests import test_paper_lane_strategy_assignment as strategy
from tests.alpaca_sim import FaultInjectingAlpacaSim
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
    doc: dict[str, Any] = {
        "entries": [{"symbol": "NVDA", "bar_close_utc": now.isoformat()}] if real else []
    }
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


_START = datetime(2026, 11, 30, 15, tzinfo=UTC)
_CLIMAX = dict(
    symbol="NVDA",
    last_price=136.60,
    climax_bar_vol_ratio=5.5,
    rejection_wick_ratio=0.45,
    vwap_price=129,
    reconcile_level_px=136.5,
    favorable_r_multiple=3,
    vwap_extension_natr=2.4,
    tod_rvol=4.2,
    climax_vol_zscore=3.8,
    failed_continuation=True,
    n_reconcile_events=25,
    reconcile_reversal_hit_rate=0.68,
    etb_available=True,
    bar_close_utc=_START.isoformat(),
)


def _short_row(now: datetime) -> dict[str, Any]:
    return dict(
        symbol="NVDA",
        side="SHORT",
        decisive_confidence_score=90,
        rvol=5,
        mtf_aligned_count=5,
        setup_archetype="EXHAUSTION_HAMMER",
        last_price=100,
        bar_close_utc=now.isoformat(),
    )


def _drive_position(root: Path, patch: pytest.MonkeyPatch, case: str, *, add: bool = False) -> Any:
    sim = tiers._live_sim(
        session="RTH", start=_START, wash_trade_protection=False, replace_pending="never"
    )
    sim.set_account(equity="100000", last_equity="100000", multiplier="4")
    sim.set_asset(
        "NVDA", marginable=True, shortable=True, easy_to_borrow=True, margin_requirement_long="25"
    )
    sim.set_price("NVDA", "100")
    sim.open_position("NVDA", 1000 if add else 3, "100")
    row = dict(_ROW, last_price=105, bar_close_utc=_START.isoformat()) if add else dict(_CLIMAX)
    doc: dict[str, Any] = dict(
        generated_at_utc=_START.isoformat(),
        entries=[row],
        macro_regime=dict(regime=int(add), crash_detected=False, stress_vix_level=16),
    )
    shared = root / "manifests"
    shared.mkdir()
    path = shared / tiers._SCAN_MANIFEST
    (shared / tiers._TCA_MANIFEST).write_text(json.dumps(tiers._MEASURED_TCA_RECEIPT))
    if add:
        _fault_evidence(shared, row, case)
    path.write_text(json.dumps(doc))

    def step(ctx: Any) -> None:
        i = ctx.drive.loop_ticks
        sim.set_time(
            _START
            + timedelta(seconds=i + (90 if case == "elapsed" and i >= 4 else 68 if i >= 8 else 0))
        )
        if case == "queue rebuild" and i == 6:
            _touch_a_ledger(ctx)
        if case == "expired reverse" and i == 7:
            (lane,) = ctx.farm.lanes.values()
            with ex.open_bounded_duckdb(lane.duckdb_path, read_only=True) as db:
                assert db.execute(
                    "SELECT reverse_queue_state IS NOT NULL FROM paper_entry_decisions "
                    "WHERE symbol='NVDA' AND closed_at IS NOT NULL"
                ).fetchall() == [(True,)]
            sim.set_time(sim.now + timedelta(seconds=301))
            _touch_a_ledger(ctx)
            return  # Rebuild without a trade that could prune the queue on admission.
        if case == "queue pass" and i == 10:
            sim.set_price("AMD", "100")
            sim.open_position("AMD", 1, "100")
        if case.startswith("reverse") and i >= 8:
            if i == 8:
                doc.update(
                    generated_at_utc=sim.now.isoformat(),
                    entries=[_short_row(sim.now) | {"last_price": 136.45}],
                )
                path.write_text(json.dumps(doc))
                return
            if case not in {"reverse", "reverse missing"}:
                asyncio.run(
                    ctx.sip.status_cb(
                        SimpleNamespace(symbol="NVDA", status_code=case[-1], timestamp=sim.now)
                    )
                )
        if i == 2 and not add:
            if case == "deleted":
                path.unlink()
            elif case == "torn":
                path.write_text("{")
            elif case in {"withdrawn", "breach", "race"}:
                path.write_text(
                    json.dumps(dict(doc, entries=[], generated_at_utc=sim.now.isoformat()))
                )
            elif case == "no level":
                row.pop("reconcile_level_px")
                path.write_text(json.dumps(doc))
            elif case in {"aged", "missing", "unreadable", "future"}:
                doc["generated_at_utc"] = {
                    "aged": "2020-01-01T00:00:00Z",
                    "future": (sim.now + timedelta(seconds=60)).isoformat(),
                    "missing": None,
                    "unreadable": "bad",
                }[case]
                path.write_text(json.dumps(doc))
        if add and case in {"H", "2", "P", "Q"}:
            asyncio.run(
                ctx.sip.status_cb(
                    SimpleNamespace(symbol="NVDA", status_code=case, timestamp=sim.now)
                )
            )
        price = "105" if add else "136.60" if i < (2 if case == "race" else 4) else "136.45"
        if case == "breach" and i >= 4:
            price = "135"
        sim.set_price("NVDA", price)
        ctx.sip.deliver("NVDA", price, sim.now)

    ticks = 10 if case == "queue pass" else 9 if case.startswith("reverse") else 7
    if case == "queue pass":
        patch.setattr(ex, "STOP_COVERAGE_RECONCILE_SECS", 0)
    drive = tiers._P3Drive(dict.fromkeys(range(1, ticks + 1), step), ticks)
    data = SimpleNamespace(
        get_stock_latest_quote=lambda req: (
            {}
            if case == "reverse missing" and sim.now >= _START + timedelta(seconds=77)
            else {"NVDA": _quote(case, sim.now, 105 if add else 136.46)}
        )
    )
    if case.startswith("get_"):
        sim.fail_next(case, "timeout")
        with pytest.raises(TimeoutError):
            _run_live(root, patch, sim, drive, data)
        assert all(c.kind == "read" for c in sim.calls())
        return sim, {}
    status = _run_live(root, patch, sim, drive, data)
    if case.startswith("queue"):
        (lane,) = drive.ctx.farm.lanes.values()
        if case == "queue pass":
            assert lane.counters["pass_rebuild_unmanaged_total"] >= 1
        with ex.open_bounded_duckdb(lane.duckdb_path, read_only=True) as db:
            assert db.execute(
                "SELECT reverse_queue_state IS NOT NULL FROM paper_entry_decisions "
                "WHERE symbol='NVDA'"
            ).fetchall() == [(True,)]
        assert not lane.counters.get("reverse_restart_dropped")
    if case == "withdrawn":
        (lane,) = drive.ctx.farm.lanes.values()
        assert lane.counters["reconcile_context_cleared"] == 1
    reads = [call.name for call in sim.calls()]
    assert max(reads.index("get_all_positions"), reads.index("get_orders")) < reads.index(
        "submit_order"
    )
    return sim, status


def _run_live(
    root: Path, patch: pytest.MonkeyPatch, sim: Any, drive: tiers._P3Drive, data: Any
) -> dict[str, Any]:
    class Clock(datetime, metaclass=tiers._AnchoredDateTimeMeta):
        @classmethod
        def now(cls, tz: Any = None) -> Any:
            return sim.now.astimezone(tz) if tz else sim.now.replace(tzinfo=None)

    for stream in drive.streams.values():
        patch.setattr(
            stream,
            "subscribe_trading_statuses",
            lambda cb, *syms, s=stream: setattr(s, "status_cb", cb),
            raising=False,
        )
    for module in (ex, ex.runner, paper_farm):
        patch.setattr(module, "datetime", Clock)
    patch.setattr(
        ex,
        "time",
        SimpleNamespace(
            monotonic=lambda: sim.now.timestamp(),
            time=lambda: sim.now.timestamp(),
            time_ns=lambda: int(sim.now.timestamp() * 1e9),
            sleep=ex.time.sleep,
        ),
    )
    patch.setattr(ex, "wait", drive.wait)
    patch.setattr(ex, "_measure_broker_clock_skew", lambda _: Decimal(0))
    patch.setattr(ex.runner, "verify_live_environment", lambda: False)
    live = root / "live" / "manifests"

    def build(directory: Path, **kw: Any) -> Any:
        drive.ctx.farm = paper_farm.AlpacaLiveVenueCoordinator(
            directory, trading_client=sim, data_client=data, market_streams=drive.streams, **kw
        )
        return drive.ctx.farm

    patch.setattr(ex, "build_live_venue_coordinator", build)
    patch.setattr(ex, "_atomic_write_json", drive.write_json)
    ex.run_execution(
        live,
        venue_profile=tiers.LIVE_TIERED_VENUE_ID,
        shared_dir=root / "manifests",
        valkey_publisher=ex.ValkeyExecutionPublisher(enabled=False),
    )
    return json.loads((live / tiers._EXECUTION_STATUS).read_text())


@pytest.mark.parametrize("case", ["get_all_positions", "get_orders"])
def test_live_startup_needs_both_reads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case: str
) -> None:
    _drive_position(tmp_path, monkeypatch, case)


@pytest.mark.parametrize(
    "case",
    ["reverse", "reverse H", "reverse Q", "reverse 2", "reverse M", "reverse D", "reverse missing"],
)
def test_live_running_reverse(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case: str) -> None:
    sim, status = _drive_position(tmp_path, monkeypatch, case)
    assert status["reentry_cooldown_blocks_total"] > 0
    assert (tiers._position_qty(sim, "NVDA") < 0) is (case in {"reverse", "reverse M", "reverse D"})
    if case == "reverse missing":
        assert status["tick_admission_skips"]["QUOTE_UNAVAILABLE"] == 1
    elif case in {"reverse H", "reverse Q", "reverse 2"}:
        assert status["tick_admission_skips"]["TRADING_STATUS_HALTED"] > 0


@pytest.mark.parametrize("read_fault", [False, True])
def test_live_climax_stop_fills_before_cancel(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    read_fault: bool,
) -> None:
    cancel = FaultInjectingAlpacaSim.cancel_order_by_id

    def fill_first(sim: FaultInjectingAlpacaSim, order_id: Any) -> None:
        (stop,) = tiers._resting_stops(sim, "NVDA")
        assert str(stop.id) == str(order_id)
        sim.fill(stop.id)
        if read_fault:
            sim.fail_next("get_order_by_id", "timeout")
        cancel(sim, order_id)

    monkeypatch.setattr(FaultInjectingAlpacaSim, "cancel_order_by_id", fill_first)
    sim, status = _drive_position(tmp_path, monkeypatch, "reverse")
    assert [c.outcome for c in sim.calls("cancel_order_by_id")] == ["error:422"]
    assert sum(
        str(c.payload.get("client_order_id")).startswith("noesis-rev-")
        for c in sim.calls("submit_order")
    ) == int(not read_fault)
    assert not status["pending_reverse_queue"]
    if read_fault:
        assert status["auto_reverses_dispatched_total"] == 0
        assert tiers._position_qty(sim, "NVDA") == 0
        assert any("reverse_stop_unconfirmed" in line for line in caplog.messages)
        return
    assert status["auto_reverses_dispatched_total"] == 1
    assert status["reentry_cooldown_blocks_total"] > 0
    assert tiers._position_qty(sim, "NVDA") == -1
    assert tiers._stop_cover_qty(sim, "NVDA") == 1


def test_live_rebuild_expires_journal_before_restart(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    sim, status = _drive_position(tmp_path, monkeypatch, "expired reverse")
    assert not status["pending_reverse_queue"]
    farm, lane = tiers._live_farm(tmp_path / "live" / "manifests", sim)
    with ex.open_bounded_duckdb(lane.duckdb_path, read_only=True) as db:
        assert db.execute(
            "SELECT reverse_queue_state FROM paper_entry_decisions WHERE symbol='NVDA'"
        ).fetchall() == [(None,)]
    positions = ex.runner.refresh_accounts(farm, sim.now, "RTH", publish=False)
    assert not ex.restore_guards(farm, positions, now_utc=sim.now)
    assert not lane.counters.get("reverse_restart_dropped")
    assert not any("restart dropped reverse" in line for line in caplog.messages)


@pytest.mark.parametrize("case", ["owner", "other", "readable", "no history"])
def test_live_reverse_lineage_handoff(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, case: str
) -> None:
    reconcile = ex.reconcile_closed_guards_for_reverse_and_reentry
    deliver = tiers._P3Stream.deliver
    unread = case in {"owner", "other"}
    eligible = case == "readable"
    closed = []
    opens = []

    def handoff(farm: Any, **kwargs: Any) -> Any:
        guard = kwargs["prev_guards"].get("NVDA")
        if guard is None or "NVDA" in kwargs["active_guards"]:
            return reconcile(farm, **kwargs)
        if case in {"other", "no history"}:
            guard.entry_authority = "AUTONOMOUS"
        if unread:
            with patch.object(
                ex, "open_bounded_duckdb", side_effect=ex.duckdb.IOException("ledger busy")
            ) as failed:
                result = reconcile(farm, **kwargs)
            failed.assert_called_once_with(guard.lane.duckdb_path, read_only=True)
        else:
            if case == "no history":
                with ex.open_bounded_duckdb(guard.lane.duckdb_path) as db:
                    db.execute("UPDATE paper_entry_decisions SET entry_authority='AUTONOMOUS'")
            with patch.object(ex, "_write_reverse_queue", wraps=ex._write_reverse_queue) as write:
                result = reconcile(farm, **kwargs)
            assert write.call_count == int(eligible)
        closed.append((guard.lane, result["enqueued_reverses"]))
        return result

    def burst(stream: Any, *args: Any) -> None:
        if stream.drive.loop_ticks != 7:
            return deliver(stream, *args)
        assert closed
        with patch.object(ex.duckdb, "connect", wraps=ex.duckdb.connect) as connect:
            for _ in range(32):
                deliver(stream, *args)
            opens.append(connect.call_count)

    monkeypatch.setattr(ex, "reconcile_closed_guards_for_reverse_and_reentry", handoff)
    monkeypatch.setattr(tiers._P3Stream, "deliver", burst)
    sim, status = _drive_position(tmp_path, monkeypatch, "reverse")
    ((lane, queued),) = closed
    assert opens == [0]
    assert queued == (["NVDA"] if eligible else [])
    assert not status["pending_reverse_queue"]
    assert tiers._position_qty(sim, "NVDA") == (-1 if eligible else 0)
    assert lane.counters.get("reverse_lineage_unread", 0) == int(unread)
    warnings = [line for line in caplog.messages if "reverse_lineage_unread" in line]
    if not unread:
        assert not warnings
        if eligible:
            assert status["reentry_cooldown_blocks_total"] >= 32
        return
    assert warnings == [f"reverse_lineage_unread {lane.account} NVDA, owner history unreadable"]
    sim.reset_call_log()
    for expected in (1, 0):
        farm, fresh = tiers._live_farm(tmp_path / "live" / "manifests", sim)
        positions = ex.runner.refresh_accounts(farm, sim.now, "RTH", publish=False)
        assert not ex.restore_guards(farm, positions, now_utc=sim.now)
        assert fresh.counters.get("reverse_restart_dropped", 0) == expected
    assert (
        sum("restart dropped reverse for NVDA (journalled" in line for line in caplog.messages) == 1
    )
    assert all(call.kind == "read" for call in sim.calls())


@pytest.mark.parametrize("code", ["M", "D", "2", ""])
def test_live_entry_status(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, code: str) -> None:
    for module in (ex, paper_farm):
        monkeypatch.setattr(module, "is_live_micro_1share_enabled", lambda: True)
    sim = tiers._live_sim(session="RTH", start=_START)
    for symbol in ("NVDA", "NVDS"):
        sim.set_price(symbol, "100")
        sim.set_asset(symbol, marginable=True, shortable=True, easy_to_borrow=True)
    shared = tmp_path / "manifests"
    shared.mkdir()
    doc, _, _ = tiers._scan_with_one_mover("RTH", "LONG", now_utc=_START)
    (shared / tiers._SCAN_MANIFEST).write_text(json.dumps(doc))
    (shared / tiers._TCA_MANIFEST).write_text(json.dumps(tiers._MEASURED_TCA_RECEIPT))

    def step(ctx: Any) -> None:
        sim.set_time(sim.now + timedelta(seconds=1))
        if code:
            asyncio.run(
                ctx.sip.status_cb(
                    SimpleNamespace(symbol="NVDA", status_code=code, timestamp=sim.now)
                )
            )
        if ctx.drive.loop_ticks >= 2:
            ctx.sip.deliver("NVDA", "100", sim.now)

    drive = tiers._P3Drive(dict.fromkeys(range(1, 6), step), 5)
    data = SimpleNamespace(get_stock_latest_quote=lambda req: {"NVDA": _quote("", sim.now)})
    status = _run_live(tmp_path, monkeypatch, sim, drive, data)
    assert bool(sim.calls("submit_order")) is (not code)
    if code:
        assert status["tick_admission_skips"]["TRADING_STATUS_HALTED"] > 0


def test_live_restart_opened_reverse(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    sim, status = _drive_position(tmp_path, monkeypatch, "reverse")
    assert status["auto_reverses_dispatched_total"] == 1
    assert tiers._position_qty(sim, "NVDA") == -1
    (stop,) = tiers._resting_stops(sim, "NVDA")
    farm, lane = tiers._live_farm(tmp_path / "live" / "manifests", sim)

    def opening_record() -> str:
        with ex.open_bounded_duckdb(lane.duckdb_path, read_only=True) as db:
            ((cid, raw, journal),) = db.execute(
                "SELECT client_order_id,reconcile_reverse_state,reverse_queue_state "
                "FROM paper_entry_decisions WHERE closed_at IS NULL"
            ).fetchall()
        assert cid.startswith("noesis-rev-") and journal is None
        assert json.loads(raw)["reconcile_reverse_decision"]
        return raw

    original = opening_record()
    sim.reset_call_log()
    caplog.clear()
    positions = ex.runner.refresh_accounts(farm, sim.now, "RTH", publish=False)
    guards = ex.restore_guards(farm, positions, now_utc=sim.now)
    ex.ensure_native_protective_stops(farm, guards, session="RTH", now_utc=sim.now)
    guard = guards["NVDA"]
    assert guard.reconcile_reverse_decision is None and guard.reverse_candidate is None
    assert not lane.counters.get("reverse_restart_dropped")
    assert not any("restart" in line and "reverse" in line for line in caplog.messages)
    assert opening_record() == original
    assert [o.id for o in tiers._resting_stops(sim, "NVDA")] == [stop.id]
    assert tiers._stop_cover_qty(sim, "NVDA") == 1
    assert all(call.kind == "read" for call in sim.calls())


@pytest.mark.parametrize("window", ["before send", "accepted", "locked"])
def test_live_restart_claimed_reverse(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, window: str
) -> None:
    ledger = tmp_path / "live" / "manifests"
    snapshot = tmp_path / "snapshot"
    submit = FaultInjectingAlpacaSim.submit_order
    write = ex._write_reverse_queue
    locked = False

    def interrupt(sim: Any, order_data: Any) -> Any:
        if str(order_data.client_order_id).startswith("noesis-rev-"):
            if window == "before send":
                shutil.copytree(ledger, snapshot)
                raise TimeoutError("interrupted before send")
            order = submit(sim, order_data)
            if window == "accepted":
                shutil.copytree(ledger, snapshot)
            return order
        return submit(sim, order_data)

    def fail_clear(lane: Any, item: Any, *, clear: bool = False) -> None:
        nonlocal locked
        if clear and not locked:
            locked = True
            raise ex.duckdb.IOException("Could not set lock on file")
        write(lane, item, clear=clear)

    with monkeypatch.context() as faults:
        if window == "locked":
            faults.setattr(ex, "_write_reverse_queue", fail_clear)
        else:
            faults.setattr(FaultInjectingAlpacaSim, "submit_order", interrupt)
        sim, _ = _drive_position(tmp_path, faults, "reverse")
    if window == "locked":
        assert locked
        sim.set_time(sim.now + timedelta(seconds=120))
    farm, lane = tiers._live_farm(ledger if locked else snapshot, sim)

    def records() -> list[Any]:
        with ex.open_bounded_duckdb(lane.duckdb_path, read_only=True) as db:
            return db.execute(
                "SELECT client_order_id,lineage_parent_id,reverse_queue_state IS NOT NULL,"
                "json_extract(reconcile_reverse_state,'$.reconcile_reverse_decision') "
                "FROM paper_entry_decisions ORDER BY decided_at"
            ).fetchall()

    source, leg = records()
    assert leg[0].startswith("noesis-rev-") and leg[1] == source[0]
    assert source[2] and not leg[2] and source[3] and source[3] == leg[3]
    stops = [o.id for o in tiers._resting_stops(sim, "NVDA")]
    sim.reset_call_log()
    caplog.clear()
    positions = ex.runner.refresh_accounts(farm, sim.now, "RTH", publish=False)
    guards = ex.restore_guards(farm, positions, now_utc=sim.now)
    ex.adopt_unmanaged_broker_positions(
        farm, guards, positions=positions, session="RTH", now_utc=sim.now
    )
    ex.ensure_native_protective_stops(farm, guards, session="RTH", now_utc=sim.now)
    assert not lane.counters.get("reverse_restart_dropped")
    assert not any("restart dropped" in line for line in caplog.messages)
    assert all(call.kind == "read" for call in sim.calls())
    if window != "before send":
        assert tiers._position_qty(sim, "NVDA") == -1 and tiers._stop_cover_qty(sim, "NVDA") == 1
        assert [o.id for o in tiers._resting_stops(sim, "NVDA")] == stops
        assert guards["NVDA"].reconcile_reverse_decision is None
        guards["NVDA"].save()
    else:
        assert sim.inspect_position("NVDA") is None
    after, child = records()
    assert after == (*source[:2], False, source[3])
    assert child[:3] == leg[:3]


@pytest.mark.parametrize("case", ["queue rebuild", "queue pass"])
def test_live_queue_survives_rebuild(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case: str
) -> None:
    sim, status = _drive_position(tmp_path, monkeypatch, case)
    assert status["pending_reverse_queue"]
    farm, lane = tiers._live_farm(tmp_path / "live" / "manifests", sim)
    pending: dict[str, ex.PendingReverseCandidate] = {}
    ex._restore_reverse_queue(farm, pending, now_utc=sim.now)
    assert not pending and not lane.counters.get("reverse_restart_dropped")
    with ex.open_bounded_duckdb(lane.duckdb_path, read_only=True) as db:
        assert db.execute(
            "SELECT reverse_queue_state IS NOT NULL FROM paper_entry_decisions WHERE symbol='NVDA'"
        ).fetchall() == [(True,)]


def test_live_cta_resume() -> None:
    buffer = ex.LiveMTFSyncBuffer()
    stamp = int(_START.timestamp() * 1e9)
    for code in ("2", "3"):
        buffer.on_trading_status({"S": "NVDA", "sc": code, "t": stamp}, live=True)
    end = stamp + 60_000_000_000
    assert buffer.is_symbol_halted_or_cooling("NVDA", now_ns=end - 1) == (
        True,
        "TRADING_STATUS_RESUME_COOLDOWN",
    )
    assert buffer.is_symbol_halted_or_cooling("NVDA", now_ns=end) == (False, None)


@pytest.mark.parametrize(
    "case",
    [
        "withdrawn",
        "torn",
        "aged",
        "deleted",
        "missing",
        "unreadable",
        "future",
        "elapsed",
        "no level",
        "race",
        "current",
        "breach",
    ],
)
def test_live_signal_print(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case: str) -> None:
    sim, status = _drive_position(tmp_path, monkeypatch, case)
    if case == "future":
        scan = json.loads((tmp_path / "manifests" / tiers._SCAN_MANIFEST).read_text())
        assert ex._live_increase_hold(scan, "NVDA", {}, sim.now) == "SCAN_STALE"
    if case in {"current", "breach"}:
        assert sim.inspect_position("NVDA") is None
        if case == "current":
            assert status["pending_reverse_queue"]
            (cancel,) = sim.calls("cancel_order_by_id")
            (sale,) = (c for c in sim.calls("submit_order") if c.payload["type"] == "market")
            assert sale.at - cancel.at == timedelta(seconds=1)
        return
    assert tiers._position_qty(sim, "NVDA") == 3
    assert tiers._stop_cover_qty(sim, "NVDA") == 3
    assert not sim.calls("cancel_order_by_id")
    assert not status["pending_reverse_queue"]


def test_live_row_replaced_during_sync(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    sync = ex._sync_guard_pyramid_metadata
    path = tmp_path / "manifests" / tiers._SCAN_MANIFEST

    def replace(guard: ex.Guard, **kwargs: Any) -> None:
        sync(guard, **kwargs)
        if guard.reconcile_context:
            path.write_text(json.dumps(dict(entries=[], generated_at_utc=_START.isoformat())))

    monkeypatch.setattr(ex, "_sync_guard_pyramid_metadata", replace)
    monkeypatch.setattr(
        ex.Guard,
        "evaluate_live_climax_reconcile_from_row",
        lambda *a, **kw: pytest.fail("withdrawn row reached scoring"),
    )
    sim, _ = _drive_position(tmp_path, monkeypatch, "current")
    assert tiers._position_qty(sim, "NVDA") == tiers._stop_cover_qty(sim, "NVDA") == 3
    assert not json.loads(path.read_text())["entries"]


def _quote(case: str, now: datetime, ask: float = 100.01) -> SimpleNamespace:
    quote = SimpleNamespace(
        bid_price=ask - 0.01,
        ask_price=ask,
        bid_size=10,
        ask_size=10,
        timestamp=now,
        conditions=["H"] if case == "manual" else ["Z"] if case == "no resume" else [],
    )
    if case.startswith("missing "):
        delattr(quote, case.split()[1])
    elif case.startswith("zero "):
        setattr(quote, case.split()[1], 0)
    elif case in {"locked", "crossed"}:
        quote.bid_price = ask + int(case == "crossed")
    elif case in {"expired", "boundary"}:
        quote.timestamp -= timedelta(seconds=6 if case == "expired" else 5)
    return quote


def _fault_evidence(root: Path, row: dict[str, Any], case: str) -> None:
    old = "2020-01-01T00:00:00Z"
    if case.endswith("row"):
        row["bar_close_utc"] = old if case == "old row" else None
    elif case == "embedded":
        row["mtf_summary"] = {"generated_at_utc": old}
    elif case.endswith("mtf"):
        published = {"old mtf": old, "inner mtf": _START.isoformat()}.get(case)
        (root / "multi_interval_sota_decision_manifest.json").write_text(
            json.dumps(
                {
                    "generated_at_utc": published,
                    "market_indicator_mtf_sync": {
                        **({"generated_at_utc": old} if case == "inner mtf" else {}),
                        "mtf_sync_state": "STRONG_SHORT",
                        "index_daily_change_pct": 4,
                    },
                }
            )
        )


_FAULTS = [
    "missing bid_size",
    "missing ask_size",
    "zero bid_size",
    "zero ask_size",
    "no resume",
    "locked",
    "crossed",
    "expired",
    "old row",
    "untimed row",
    "old mtf",
    "inner mtf",
    "untimed mtf",
    "embedded",
]
_GOOD = ["manual", "boundary"]


@pytest.mark.parametrize("case", _FAULTS + _GOOD + ["H", "P", "2", "Q"])
def test_live_add_evidence(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case: str) -> None:
    sim, status = _drive_position(tmp_path, monkeypatch, case, add=True)
    assert (tiers._position_qty(sim, "NVDA") > 1000) is (case in _GOOD)
    assert tiers._stop_cover_qty(sim, "NVDA") >= 1000
    if case == "inner mtf":
        assert status["tick_admission_skips"]["PYRAMID_MTF_STALE"] > 0
    if case not in _GOOD:
        assert any(k.startswith("PYRAMID_") for k in status["tick_admission_skips"])


@pytest.mark.parametrize("reason", ["SCAN_CHANGED", "MTF_STALE"])
def test_live_add_final_check(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, reason: str) -> None:
    save = ex.Guard.save
    shared = tmp_path / "manifests"

    def save_then_change(guard: ex.Guard, **kwargs: Any) -> None:
        save(guard, **kwargs)
        if guard.pyramid_pending_cid:
            if reason == "SCAN_CHANGED":
                path = shared / tiers._SCAN_MANIFEST
                path.write_text(path.read_text() + " ")
            else:
                _fault_evidence(shared, {}, "old mtf")

    monkeypatch.setattr(ex.Guard, "save", save_then_change)
    sim, status = _drive_position(tmp_path, monkeypatch, "manual", add=True)
    assert status["tick_admission_skips"][f"PYRAMID_{reason}"] >= 1
    assert tiers._position_qty(sim, "NVDA") == tiers._stop_cover_qty(sim, "NVDA") == 1000
    assert not any(c.payload["side"] == "buy" for c in sim.calls("submit_order"))


@pytest.mark.parametrize("case", _FAULTS + _GOOD + ["untimed benchmark"])
def test_live_reverse_evidence(tmp_path: Path, case: str) -> None:
    sim = tiers._live_sim(session="RTH", start=_START)
    args = _reverse(tmp_path, sim)
    row = _short_row(sim.now)
    if case.endswith("mtf"):
        row.pop("setup_archetype")
    _fault_evidence(tmp_path, row, case)
    scan: dict[str, Any] = dict(generated_at_utc=sim.now.isoformat(), entries=[row])
    if case == "untimed benchmark":
        scan["first_hint_unusual_volume_movers"] = [dict(symbol="QQQ", daily_change_pct=4)]
    (tmp_path / tiers._SCAN_MANIFEST).write_text(json.dumps(scan))
    args["data"] = SimpleNamespace(
        get_stock_latest_quote=lambda req: {"NVDA": _quote(case, sim.now)}
    )
    ok, reason = ex.admit_pending_reverse_on_tick(**args)
    if case == "inner mtf":
        assert reason == "REVERSE_MTF_STALE"
    assert ok is (case in _GOOD), reason
    assert bool(sim.calls("submit_order")) is ok


@pytest.mark.parametrize(
    "reason", ["QUOTE_STALE", "REVERSE_SCAN_CHANGED", "TRADING_STATUS_HALTED", "REVERSE_ROW_STALE"]
)
def test_live_reverse_final_check(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, reason: str
) -> None:
    sim = tiers._live_sim(session="RTH", start=_START)
    args = _reverse(tmp_path, sim)
    del args["now_utc"]
    monkeypatch.setattr(ex, "datetime", strategy._anchored_datetime_cls(_START))
    args["data"] = tiers._FreshQuotes(
        _START - timedelta(seconds=4 if reason == "QUOTE_STALE" else 0)
    )
    buffer = ex.LiveMTFSyncBuffer()
    args["status_buffer"] = buffer
    path = tmp_path / tiers._SCAN_MANIFEST
    row_time = _START - timedelta(seconds=89 if reason == "REVERSE_ROW_STALE" else 0)
    scan = dict(generated_at_utc=_START.isoformat(), entries=[_short_row(row_time)])
    path.write_text(json.dumps(scan))
    score = ex.evaluate_mtf_decisive_entry

    def score_then_change(*args: Any, **kwargs: Any) -> dict[str, Any]:
        decision = score(*args, **kwargs)
        if reason in {"QUOTE_STALE", "REVERSE_ROW_STALE"}:
            # Only the selected evidence ages out while scoring.
            monkeypatch.setattr(
                ex, "datetime", strategy._anchored_datetime_cls(_START + timedelta(seconds=2))
            )
        elif reason == "TRADING_STATUS_HALTED":
            buffer.on_trading_status({"S": "NVDA", "sc": "2", "t": _START}, live=True)
        else:
            path.write_text(json.dumps(dict(scan, entries=[])))
        return decision

    monkeypatch.setattr(ex, "evaluate_mtf_decisive_entry", score_then_change)
    result = ex.admit_pending_reverse_on_tick(**args)
    assert (result, len(sim.calls("submit_order"))) == ((False, reason), 0)


@pytest.mark.parametrize("delay", [0, 7, 61, 301])
def test_live_restart_drops_reverse(
    tmp_path: Path, delay: int, caplog: pytest.LogCaptureFixture
) -> None:
    sim = tiers._live_sim(session="RTH", start=_START)
    sim.set_price("NVDA", "136")
    sim.open_position("NVDA", 3, "100")
    farm, lane = tiers._live_farm(tmp_path, sim)
    ex.runner.refresh_accounts(farm, sim.now, "RTH", publish=False)
    (guard,) = ex.adopt_unmanaged_broker_positions(farm, {}, session="RTH", now_utc=sim.now)
    assert guard.evaluate_live_climax_reconcile_from_row(
        _CLIMAX, current_price=Decimal(136), session="RTH", now_utc=sim.now
    )
    if delay:
        for order in sim.inspect_orders("open"):
            sim.external_cancel(order.id)
        if sim.inspect_position("NVDA") is not None:
            sim.close_position("NVDA")
    sim.set_time(_START + timedelta(seconds=delay))
    farm, lane = tiers._live_farm(tmp_path, sim)
    positions = ex.runner.refresh_accounts(farm, sim.now, "RTH", publish=False)
    restored = ex.restore_guards(farm, positions, now_utc=sim.now)
    pending: dict[str, ex.PendingReverseCandidate] = {}
    ex._restore_reverse_queue(farm, pending, now_utc=sim.now)
    if not delay:
        assert restored["NVDA"].reverse_flatten
        tiers._tick(restored["NVDA"], "136", "RTH")
        assert sim.inspect_position("NVDA") is None
        active = ex.restore_guards(
            farm, {lane.account: {}}, existing_guards=restored, now_utc=sim.now
        )
        closed = ex.reconcile_closed_guards_for_reverse_and_reentry(
            farm,
            prev_guards=restored,
            active_guards=active,
            positions={lane.account: {}},
            pending_reverses=pending,
            reentry_cooldowns={},
            session="RTH",
            now_utc=sim.now,
        )
        assert closed["closed_symbols"] == ["NVDA"]
    else:
        assert not restored
    assert not pending
    assert lane.counters["reverse_restart_dropped"] == 1
    assert sum("NVDA" in line and "journalled" in line for line in caplog.messages) == 1
    with ex.open_bounded_duckdb(lane.duckdb_path, read_only=True) as db:
        ((journal, raw),) = db.execute(
            "SELECT reverse_queue_state, reconcile_reverse_state FROM paper_entry_decisions"
        ).fetchall()
        assert journal is None
        state = json.loads(raw or "{}")
        assert not state.get("reconcile_reverse_decision")
        assert not state.get("reverse_candidate")
        assert not state.get("peak_reverse_armed")


@pytest.mark.parametrize(
    ("case", "cause"),
    [
        ("peak", "peak arm"),
        ("broker peak", "peak arm"),
        ("fresh peak", "peak arm"),
        ("peak exit", "candidate"),
        ("flip", "candidate"),
        ("flatten", "flatten"),
    ],
)
def test_live_restart_in_supervisor(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    case: str,
    cause: str,
) -> None:
    flip = case in {"flip", "flatten"}
    working = flip or case == "peak exit"
    start = _START if flip else _START + timedelta(hours=6, minutes=30)
    session = "RTH" if flip else "AFTER_HOURS"
    sim = tiers._live_sim(
        session=session, start=start, wash_trade_protection=False, replace_pending="never"
    )
    sim.set_account(equity="100000", last_equity="100000", multiplier="4")
    sim.set_asset("NVDA", marginable=True, shortable=True, easy_to_borrow=True)
    sim.set_price("NVDA", "101" if flip else "100")
    sim.open_position("NVDA", 3, "100")
    shared = tmp_path / "manifests"
    shared.mkdir()
    (shared / tiers._TCA_MANIFEST).write_text(json.dumps(tiers._MEASURED_TCA_RECEIPT))

    def quote(_request: Any) -> dict[str, SimpleNamespace]:
        price = sim.price("NVDA")
        assert price is not None
        return {"NVDA": _quote("ok", sim.now, float(price))}

    data = SimpleNamespace(get_stock_latest_quote=quote)

    def publish(price: str | None = None) -> None:
        entries = (
            []
            if price is None
            else [_short_row(sim.now) | {"last_price": float(price), "session": session}]
        )
        (shared / tiers._SCAN_MANIFEST).write_text(
            json.dumps(
                dict(
                    generated_at_utc=sim.now.isoformat(),
                    entries=entries,
                    macro_regime=dict(
                        regime=-1 if flip else 0, crash_detected=False, stress_vix_level=16
                    ),
                )
            )
        )

    def first(ctx: Any) -> None:
        i = ctx.drive.loop_ticks
        if flip:
            sim.set_time(start + timedelta(seconds=30 * i))
            price = "101"
            publish(price)
        elif working:
            sim.set_time(start + timedelta(seconds=2 * i))
            price = str(min(106, 100 + 2 * i)) if i < 5 else "103"
        else:
            sim.set_time(start + timedelta(seconds=i))
            price = str(min(106, 100 + i))
        sim.set_price("NVDA", price)
        ctx.sip.deliver("NVDA", price, sim.now)

    if working:
        sim.defer_cancels()
    publish()
    ticks = 12 if flip else 9
    drive = tiers._P3Drive(dict.fromkeys(range(1, ticks + 1), first), ticks)
    before = _run_live(tmp_path, monkeypatch, sim, drive, data)
    assert bool(before["reverse_candidates"]) is working
    if not flip:
        assert before["peak_reverse_armed_count"] == 1
    if case == "flatten":
        # The old process stopped between saving the flatten and recording a candidate.
        (lane,) = drive.ctx.farm.lanes.values()
        with ex.open_bounded_duckdb(lane.duckdb_path) as db:
            db.execute("""UPDATE paper_entry_decisions SET reconcile_reverse_state=
                json_merge_patch(reconcile_reverse_state, '{"reverse_candidate":null}')""")
    if working:
        assert sim.calls("cancel_order_by_id")
    restart = sim.now + timedelta(seconds=40)
    sim.set_time(restart)
    low = "101" if flip else "103" if working else "100.5"
    fresh = case == "fresh peak"
    broker_price = "106" if case in {"broker peak", "fresh peak"} else low
    sim.set_price("NVDA", broker_price)
    sim.reset_call_log()
    caplog.clear()
    publish(low if flip else None)
    counts = []

    def second(ctx: Any) -> None:
        i = ctx.drive.loop_ticks
        (lane,) = ctx.farm.lanes.values()
        counts.append(lane.counters.get("reverse_restart_dropped", 0))
        sim.set_time(restart + timedelta(seconds=i if i < 8 else 70 + 5 * i))
        if i == 1:
            _touch_a_ledger(ctx)
        if working and i == 3:
            assert tiers._position_qty(sim, "NVDA") == 3
            sim.clear_faults()
            sim.complete_cancel()
        if i >= 8:
            publish(low)
        price = "106" if fresh and i < 4 else low
        sim.set_price("NVDA", price)
        ctx.sip.deliver("NVDA", price, sim.now)

    drive = tiers._P3Drive(dict.fromkeys(range(1, 15), second), 14)
    after = _run_live(tmp_path, monkeypatch, sim, drive, data)
    orders = [
        (c.payload["side"], c.payload["type"], float(c.payload["qty"]))
        for c in sim.calls("submit_order")
    ]
    assert orders[0] == ("sell", "market" if flip else "limit", 3)
    assert sum(
        str(c.payload.get("client_order_id")).startswith("noesis-rev-")
        for c in sim.calls("submit_order")
    ) == int(fresh)
    assert tiers._position_qty(sim, "NVDA") == (-1 if fresh else 0)
    assert after["auto_reverses_dispatched_total"] == int(fresh)
    assert not after["pending_reverse_queue"]
    assert set(counts) == {1}
    (line,) = [line for line in caplog.messages if "restart" in line and "reverse" in line]
    assert "NVDA" in line and cause in line
    docs = drive.docs[tiers._EXECUTION_STATUS]
    assert not docs[0]["reverse_candidates"] and not docs[0]["peak_reverse_armed_count"]
    if not fresh:
        assert len(orders) == 1
        assert all(
            not doc["reverse_candidates"] and not doc["peak_reverse_armed_count"] for doc in docs
        )
