"""Item 960 A5. Restart authority belongs to the current lane and lifecycle."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace

import duckdb
import pytest
from tests.alpaca_sim import FaultInjectingAlpacaSim
from tests.test_live_tiers import (
    _MEASURED_TCA_RECEIPT,
    _TCA_MANIFEST,
    _clear_ssr,
    _cover,
    _live_farm,
    _live_sim,
    _paper_sims,
    _position_qty,
    _resting_stops,
    _stop_cover_qty,
    _tick,
)

from tier0_sota import conviction
from tier0_sota.live import execution as ex
from tier0_sota.live import paper_farm as pf

pytestmark = pytest.mark.usefixtures("no_live_broker_access")

_MICRO = "OWNER_1SHARE_MICRO_LIVE_EARLY_EP"
_TIER = "TIER_1_MEGA_FLAGSHIP_LIQUID"


def _decision(
    lane: pf.AlpacaPaperLane,
    cid: str,
    *,
    side: str = "LONG",
    origin: str = _MICRO,
    authority: str | None = "OPERATOR_CONFIRMED",
    closed: bool = False,
) -> None:
    lane.duckdb_path.parent.mkdir(parents=True, exist_ok=True)
    with duckdb.connect(str(lane.duckdb_path)) as db:
        pf._ensure_entry_decisions_table(db)
        db.execute(
            "INSERT INTO paper_entry_decisions "
            "(client_order_id,symbol,side,decision_price,arrival_price,session,origin,"
            "annual_rate,initial_stop,natr_pct,entry_authority,entry_qty,closed_at) "
            "VALUES (?, 'NVDA', ?, 100, 100, 'RTH', ?, 0, 98, 0.015, ?, 1, "
            "IF(?, now() - INTERVAL '10 minutes', NULL))",
            [cid, side, origin, authority, closed],
        )


def _restart(farm: pf.PaperFarmCoordinator, prev: ex.Guard | None = None) -> ex.Guard:
    positions = {
        acct: {p.symbol: p for p in lane.trading_client.get_all_positions()}
        for acct, lane in farm.lanes.items()
    }
    guards = ex.restore_guards(farm, positions, existing_guards={"NVDA": prev} if prev else None)
    ex.adopt_unmanaged_broker_positions(farm, guards, positions=positions, session="RTH")
    _cover(farm, guards, "RTH")
    return guards["NVDA"]


def _add_reason(guard: ex.Guard) -> str | None:
    lane = guard.lane
    lane.margin_snapshot = conviction.extract_broker_margin_snapshot(
        lane.trading_client.get_account()
    )
    guard.lock_tier = 1
    guard.stop = Decimal("101")
    guard.confidence_tier = "DECISIVE_TIER_S"
    guard.symbol_quality_tier = _TIER
    guard.mtf_sync_state = "STRONG_LONG"
    reason, _ = ex._pyramid_in_memory_preflight_reason(
        lane,
        guard,
        session="RTH",
        minute_et=630,
        macro_regime=1,
        quote_price=Decimal("105"),
        spread_bps=Decimal("2"),
        conviction_score=Decimal("95"),
        realized_vol_annual=Decimal("0.20"),
    )
    return reason


def _flatten(
    farm: pf.PaperFarmCoordinator, guard: ex.Guard, sim: FaultInjectingAlpacaSim
) -> dict[str, ex.PendingReverseCandidate]:
    sim.set_price("NVDA", "105")
    guard.flatten_first_climax_reverse(Decimal("105"), "RTH", now_utc=sim.now)
    for _ in range(2):
        _tick(guard, "105", "RTH")
    assert sim.inspect_position("NVDA") is None
    positions = {acct: {} for acct in farm.lanes}
    prev = {"NVDA": guard}
    active = ex.restore_guards(farm, positions, existing_guards=prev)
    pending: dict[str, ex.PendingReverseCandidate] = {}
    report = ex.reconcile_closed_guards_for_reverse_and_reentry(
        farm,
        prev_guards=prev,
        active_guards=active,
        positions=positions,
        pending_reverses=pending,
        reentry_cooldowns={},
        session="RTH",
        now_utc=sim.now,
    )
    assert report["closed_symbols"] == ["NVDA"]
    ex._restore_reverse_queue(farm, pending, now_utc=sim.now)
    return pending


@pytest.mark.parametrize("micro", [False, True])
def test_micro_404_restart_preserves_stage_through_late_parent_and_flat_close(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, micro: bool
) -> None:
    sim = _live_sim(session="RTH", start=datetime(2025, 12, 1, 16, tzinfo=UTC))
    sim.set_price("NVDA", "100")
    farm, lane = _live_farm(tmp_path, sim)
    _decision(
        lane, "old", origin="ADOPTED_EXTERNAL_POSITION", authority="OWNER_ADOPTED", closed=True
    )
    lane.equity_verified_at = sim.now.timestamp()
    monkeypatch.setenv("TIER0_LIVE_MICRO_1SHARE_ENABLED", "true")
    assert lane.submit_guarded_entry(
        symbol="NVDA",
        side="LONG",
        session="RTH",
        ref_price=Decimal("100"),
        client_order_id="scanner",
        origin=_MICRO,
        entry_authority="OPERATOR_CONFIRMED",
        max_qty=1,
        now_s=sim.now.timestamp(),
    )
    if not micro:
        monkeypatch.delenv("TIER0_LIVE_MICRO_1SHARE_ENABLED")
    (stop,) = _resting_stops(sim, "NVDA")
    sim.fail_next("get_order_by_client_id", 404, times=2)
    guard = _restart(farm)
    for restart in range(3):
        if restart:
            guard = _restart(farm, guard if restart == 2 else None)
        assert guard.entry_authority == "OPERATOR_CONFIRMED"
        assert guard.client_id == "scanner" and guard.entry_origin == _MICRO
        assert _stop_cover_qty(sim, "NVDA") == 1
        assert _resting_stops(sim, "NVDA")[0].id == stop.id
        assert _add_reason(guard) == "HOLD_LIVE_MICRO_STAGE_CAP"
    assert [call.outcome for call in sim.calls("get_order_by_client_id")] == [
        "fault:404",
        "fault:404",
        "ok",
    ]
    pending = _flatten(farm, guard, sim)
    with duckdb.connect(str(lane.duckdb_path)) as db:
        assert db.execute(
            "SELECT client_order_id FROM paper_entry_decisions WHERE entry_authority LIKE 'OWNER%'"
        ).fetchall() == [("old",)]
    if not micro:
        assert not pending
        return
    (candidate,) = pending.values()
    assert candidate.entry_authority == "OPERATOR_CONFIRMED"
    assert pf.is_micro_live_origin(candidate.reverse_origin)
    # A tier-one score avoids the independent missing-score and tier-three clamps.
    (tmp_path / "live_whole_market_movers_manifest.json").write_text(
        json.dumps(
            {
                **_clear_ssr(sim.now),
                "entries": [{"symbol": "NVDA", "bar_close_utc": sim.now.isoformat()}],
            }
        )
    )
    monkeypatch.setattr(
        ex,
        "evaluate_mtf_decisive_entry",
        lambda *_a, **_kw: {
            "admitted": True,
            "symbol_quality_tier": _TIER,
            "decisive_confidence_score": 95,
        },
    )
    (tmp_path / _TCA_MANIFEST).write_text(json.dumps(_MEASURED_TCA_RECEIPT))
    quote = SimpleNamespace(
        bid_price=104.99, ask_price=105.01, bid_size=1, ask_size=1, timestamp=sim.now
    )
    ok, reason = ex.admit_pending_reverse_on_tick(
        farm=farm,
        manifest_dir=tmp_path,
        data=SimpleNamespace(get_stock_latest_quote=lambda _: {"NVDA": quote}),
        trade=SimpleNamespace(symbol="NVDA", price=105.0, timestamp=sim.now),
        feed=ex.resolve_session_market_feed("RTH", int(sim.now.timestamp() * 1e9)),
        session="RTH",
        guards={},
        pending_reverses=pending,
        reentry_cooldowns={},
        now_utc=sim.now,
    )
    assert ok, reason
    assert _position_qty(sim, "NVDA") == -1


@pytest.mark.parametrize(
    "case", ["unknown", "side", "two", "legacy", "duplicate", "quantity", "missing-token"]
)
def test_unresolved_restart_protects_and_exits_without_increases(tmp_path: Path, case: str) -> None:
    sim = _live_sim(session="RTH")
    qty = 2 if case == "quantity" else 1
    sim.open_position("NVDA", qty, "100")
    farm, lane = _live_farm(tmp_path, sim)
    if case == "missing-token":
        _decision(lane, "adopted-legacy", origin="ADOPTED_EXTERNAL_POSITION", authority=None)
    elif case == "unknown":
        _decision(lane, "ambiguous", origin="", authority=None)
    else:
        _decision(lane, "scanner", side="SHORT" if case == "side" else "LONG")
    if case == "two":
        _decision(lane, "another")
    if case == "duplicate":
        _decision(
            lane, "adopted-other", origin="ADOPTED_EXTERNAL_POSITION", authority="OWNER_ADOPTED"
        )
    if case in {"legacy", "duplicate"}:
        _decision(
            lane, "adopted-legacy", origin="ADOPTED_EXTERNAL_POSITION", authority="OWNER_ADOPTED"
        )
        # A prior version already armed this owner's reverse before the cold restart.
        stale = ex.PendingReverseCandidate(
            source_symbol="NVDA",
            source_side="LONG",
            source_client_id="adopted-legacy",
            reverse_symbol="NVDA",
            reverse_side="SHORT",
            reverse_origin="DIRECT_SHORT_ETB",
            fallback_inverse_symbol="NVDS",
            session="RTH",
            natr_pct=Decimal("0.015"),
            spread_bps=Decimal("2"),
            trigger_px=Decimal("100"),
            armed_at_utc=sim.now.isoformat(),
            enqueued_at_utc=sim.now.isoformat(),
            preferred_account=lane.account,
            paper_only=False,
            entry_authority="OWNER_LINEAGE",
            journal_account=lane.account,
        )
        ex._write_reverse_queue(lane, stale)
    guard = _restart(farm)
    assert _stop_cover_qty(sim, "NVDA") == qty
    assert guard.entry_authority == "AUTONOMOUS"
    assert _add_reason(guard) == "HOLD_LIVE_LINEAGE_UNRESOLVED"
    again = _restart(farm)
    assert again.client_id == guard.client_id
    assert _add_reason(again) == "HOLD_LIVE_LINEAGE_UNRESOLVED"
    assert _stop_cover_qty(sim, "NVDA") == qty
    assert not _flatten(farm, again, sim)
    assert not ex._symbol_has_owner_lineage(lane, "NVDA")


def test_independent_owner_still_adopts_and_exits(tmp_path: Path) -> None:
    sim = _live_sim(session="RTH")
    sim.open_position("NVDA", 5, "100")
    farm, lane = _live_farm(tmp_path, sim)
    _decision(lane, "past", closed=True)
    guard = _restart(farm)
    assert guard.entry_authority == "OWNER_LINEAGE"
    assert _stop_cover_qty(sim, "NVDA") == 5
    assert _add_reason(guard) is None
    assert _flatten(farm, guard, sim)["NVDA"].entry_authority == "OWNER_LINEAGE"
    assert ex._symbol_has_owner_lineage(lane, "NVDA")


@pytest.mark.parametrize("conflict", [False, True])
def test_paper_ambiguity_does_not_gate_or_cross_accounts(tmp_path: Path, conflict: bool) -> None:
    sims = _paper_sims()
    sim = sims["ALPACA_PA1"]
    sim.open_position("NVDA", 1, "100")
    farm = pf.PaperFarmCoordinator(tmp_path, alpaca_clients=sims)
    _decision(farm.lanes["ALPACA_PA2"], "other")
    if conflict:
        _decision(farm.lanes["ALPACA_PA1"], "ambiguous", origin="", authority=None)
    guard = _restart(farm)
    assert guard.lane.account == "ALPACA_PA1"
    assert _stop_cover_qty(sim, "NVDA") == 1
    assert guard.entry_authority == ("AUTONOMOUS" if conflict else "OWNER_LINEAGE")
    assert _add_reason(guard) is None
    assert _flatten(farm, guard, sim)["NVDA"].entry_authority == "AUTONOMOUS"
