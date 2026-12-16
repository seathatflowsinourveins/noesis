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
from tests import test_live_tiers as tiers
from tests.test_execution_auto_reverse_reentry import _make_farm
from tests.test_execution_pyramid_protection import _covered
from tests.test_item736_feed_backlog_honest_liveness import _touch_a_ledger
from tests.test_item960_coverage_admission import _flat

from tier0_sota.live import execution as ex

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
            guard, macro_regime=1, stress_vix_level=Decimal("16"), row_meta=row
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
    if not present:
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
