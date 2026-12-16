"""Item 960 A1. Invented broker snapshots and orders only."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest import mock

import pytest
from alpaca.data.enums import DataFeed
from tests import test_item736_feed_backlog_honest_liveness as ticks
from tests import test_live_8pm_transition_drill as drill
from tests import test_live_tiers as tiers

from tier0_sota.live import execution as exe
from tier0_sota.openbb_backend.main import _check_summary


def _flat(now: datetime) -> dict[str, Any]:
    return {
        "schema_version": exe.LOSSLESS_COVERAGE_SCHEMA,
        "environment": "LIVE",
        "paper_only": False,
        "generated_at_utc": now.isoformat(),
        "rate_budget": {tiers._LIVE_ACCOUNT: {}},
        "complete": True,
        "accounts_not_read": [],
        "orders_unreadable_accounts": [],
        "entry_hold_positions": [],
        "all_shares_protected": True,
        "unprotected_shares_count": 0,
        "fractional_unprotected_qty": "0",
    }


@pytest.mark.parametrize(
    "fault",
    [
        "absent",
        "unreadable",
        "missing_count",
        "invalid_json",
        "non_object",
        {"unprotected_shares_count": False},
        {"unprotected_shares_count": 0.75},
        {"unprotected_shares_count": -1},
        {"unprotected_shares_count": "0"},
        {"unprotected_shares_count": None},
        {"fractional_unprotected_qty": "NaN"},
        {"fractional_unprotected_qty": "0.01"},
        {"fractional_unprotected_qty": False},
        {"environment": "PAPER"},
        {"rate_budget": {"ALPACA_PA1": {}}},
        {"complete": 1},
        {"accounts_not_read": [tiers._LIVE_ACCOUNT]},
        {"orders_unreadable_accounts": [tiers._LIVE_ACCOUNT]},
        {"all_shares_protected": False},
        {"generated_at_utc": "2020-01-01T00:00:00Z"},
        {"generated_at_utc": "2099-01-01T00:00:00Z"},
    ],
)
def test_file_never_supplies_a_false_zero(tmp_path: Path, fault: Any) -> None:
    path = tmp_path / exe.LOSSLESS_COVERAGE_MANIFEST
    doc = _flat(datetime.now(UTC))
    if fault == "unreadable":
        path.mkdir()
    elif fault == "missing_count":
        del doc["unprotected_shares_count"]
        path.write_text(json.dumps(doc))
    elif fault == "invalid_json":
        path.write_text("{")
    elif fault == "non_object":
        path.write_text("[]")
    elif fault != "absent":
        path.write_text(json.dumps(doc | fault))
    assert exe._read_unprotected_shares_count(tmp_path) is None


@pytest.mark.parametrize(
    "case",
    [
        "absent",
        "partial",
        "stale",
        "fraction",
        "gap",
        "flat",
        "memory_empty",
        "memory_failed",
        "memory_partial",
        "memory_flat",
        "bare_zero",
    ],
)
def test_uncapped_owner_reverse(tmp_path: Path, case: str) -> None:
    sim = tiers._live_sim(session="RTH", start=datetime.now(UTC))
    sim.set_price("NVDA", "100.00")
    sim.set_asset("NVDA", shortable=True, easy_to_borrow=True)
    farm, lane = tiers._live_farm(tmp_path, sim)
    lane.start_equity = Decimal("100000")
    lane.equity_verified_at = sim.now.timestamp()
    (tmp_path / tiers._TCA_MANIFEST).write_text(json.dumps(tiers._MEASURED_TCA_RECEIPT))
    (tmp_path / tiers._SCAN_MANIFEST).write_text(
        json.dumps(tiers._scan_with_one_mover("RTH", "SHORT", now_utc=sim.now)[0])
    )
    doc = _flat(sim.now)
    if case == "partial":
        doc["complete"] = False
    elif case == "stale":
        doc["generated_at_utc"] = (sim.now - timedelta(minutes=1)).isoformat()
    elif case == "fraction":
        doc.update(fractional_unprotected_qty="0.25", all_shares_protected=False)
    elif case == "gap":
        doc.update(unprotected_shares_count=1, all_shares_protected=False)
    if case != "absent":
        (tmp_path / exe.LOSSLESS_COVERAGE_MANIFEST).write_text(json.dumps(doc))
    args: dict[str, Any] = {}
    if case.startswith("memory_"):
        # Even a fresh, clean file cannot replace an explicit unknown audit.
        snapshot = doc | {"observed_mono": exe.time.monotonic()}
        if case == "memory_empty":
            snapshot.clear()
        elif case == "memory_failed":
            snapshot["orders_unreadable_accounts"] = [lane.account]
        elif case == "memory_partial":
            snapshot["complete"] = False
        args["coverage_snapshot"] = snapshot
    if case == "bare_zero":
        args["unprotected_shares_count"] = 0
    reverse = exe.PendingReverseCandidate(
        source_symbol="NVDA",
        source_side="LONG",
        source_client_id="owner-1",
        reverse_symbol="NVDA",
        reverse_side="SHORT",
        reverse_origin="OWNER_LINEAGE_DIRECT_SHORT_ETB",
        fallback_inverse_symbol="NVDS",
        session="RTH",
        natr_pct=Decimal("0.02"),
        spread_bps=Decimal("1"),
        trigger_px=Decimal("100"),
        armed_at_utc=sim.now.isoformat(),
        enqueued_at_utc=sim.now.isoformat(),
        preferred_account=lane.account,
        paper_only=False,
        live_execution_enabled=False,
        flatten_first=True,
        entry_authority="OWNER_LINEAGE",
    )
    decision = {"admitted": True, "symbol_quality_tier": "TIER_1_MEGA_FLAGSHIP_LIQUID"}
    with (
        mock.patch.object(exe, "evaluate_mtf_decisive_entry", return_value=decision),
    ):
        result = exe.admit_pending_reverse_on_tick(
            farm=farm,
            manifest_dir=tmp_path,
            data=tiers._FreshQuotes(sim.now),
            trade=SimpleNamespace(symbol="NVDA", price=100, timestamp=sim.now),
            feed=DataFeed.SIP,
            session="RTH",
            guards={},
            pending_reverses={"NVDA": reverse},
            reentry_cooldowns={},
            now_utc=sim.now,
            **args,
        )
    if case in {"flat", "memory_flat"}:
        assert result == (True, "AUTO_REVERSE_DISPATCHED")
        assert int(sim.calls("submit_order")[0].payload["qty"]) > 1
    else:
        assert result == (
            False,
            "UNPROTECTED_SHARES_PRESENT" if case in {"gap", "fraction"} else "COVERAGE_UNKNOWN",
        )
        assert not sim.calls("submit_order")


@pytest.mark.parametrize(
    "fault", ["empty", "partial", "full_page", "failed", "publication", "expired", "clean"]
)
def test_supervisor_add_after_refresh(
    tmp_path: Path, fault: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    quotes = ticks._ScriptedQuotes()
    quotes.nbbo["NVDA"] = ("100.00", "100.02")
    if fault == "empty":
        monkeypatch.setattr(exe, "_read_startup_coverage_snapshots", lambda *a, **kw: {})

    def refresh(ctx: Any, guard: Any, fire: Any) -> None:
        if fault == "expired":
            monkeypatch.setattr(exe, "COVERAGE_MAX_AGE_SECS", 0.0)
        if fault in {"failed", "partial", "full_page", "publication"}:
            assert ctx.drive.docs[exe.LOSSLESS_COVERAGE_MANIFEST][-1]["all_shares_protected"]
            # _pyramid_run owns and restores its cadence patch on return.
            exe.STOP_COVERAGE_RECONCILE_SECS = 0.0
            if fault == "full_page":
                # One observed resting stop fills the page. Repair can still see it.
                monkeypatch.setattr(exe.runner, "OPEN_ORDER_READ_LIMIT", 1)
                return
            if fault == "publication":
                monkeypatch.setattr(exe, "LOSSLESS_COVERAGE_REPORT_SECS", 0.0)
                monkeypatch.setattr(
                    exe,
                    "build_lossless_coverage_record",
                    mock.Mock(side_effect=OSError("invented publication failure")),
                )
                return
            reader = mock.Mock(return_value=({}, ["READ_FAULT"]))
            if fault == "failed":
                reader.side_effect = OSError("invented read failure")
            monkeypatch.setattr(exe, "_read_broker_snapshots", reader)

    def attempt(ctx: Any, guard: Any, fire: Any) -> None:
        assert fire("100.01", datetime.now(UTC))[0]

    run, adds, _ = ticks._pyramid_run(tmp_path, quotes, [refresh, attempt])
    assert len(adds) == int(fault == "clean")
    if fault != "clean":
        summary = run.status["lossless_coverage"]
        assert summary["coverage_state"] == "COVERAGE_UNKNOWN"
        assert summary.get("unprotected_shares_count") is None
        assert not summary.get("all_shares_protected")


@pytest.mark.parametrize(
    ("now_mono", "wall_delta", "hold"),
    [
        (108.0, 3.0, "COVERAGE_UNKNOWN"),  # Eight seconds elapsed, wall stepped back five.
        (100.1, -0.1, None),
        (105.0, 15.0, None),
        (99.9, 0.1, "COVERAGE_UNKNOWN"),
    ],
)
def test_memory_age_ignores_wall_steps(
    now_mono: float, wall_delta: float, hold: str | None
) -> None:
    wall = datetime(2026, 9, 15, 12, tzinfo=UTC)
    with mock.patch.object(exe, "time", monotonic=lambda: now_mono):
        assert (
            exe._coverage_increase_hold(
                _flat(wall) | {"observed_mono": 100.0},
                environment="LIVE",
                now_utc=wall + timedelta(seconds=wall_delta),
            )
            == hold
        )


@pytest.mark.parametrize("reading", [None, False, "100", float("nan"), float("inf")])
def test_memory_requires_monotonic_observation(reading: Any) -> None:
    wall = datetime.now(UTC)
    doc = _flat(wall)
    if reading is not None:
        doc["observed_mono"] = reading
    with mock.patch.object(exe, "time", monotonic=lambda: 100.0):
        assert (
            exe._coverage_increase_hold(doc, environment="LIVE", now_utc=wall) == "COVERAGE_UNKNOWN"
        )


def test_throttled_status_matches_published_coverage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sim = tiers._live_sim(session="RTH", start=drill._OPEN)
    drill._use_sim_clock(monkeypatch, sim)
    initial = sim.now

    def stop_reads(ctx: Any) -> None:
        # The initial observation has expired, but the last throttled read is fresh.
        # _run_p3_supervisor restores this patched cadence on return.
        exe.STOP_COVERAGE_RECONCILE_SECS = 3600.0
        sim.advance(4.75)

    run = tiers._run_p3_supervisor(
        tmp_path,
        sim,
        session="RTH",
        ticks=3,
        cadence=0.2,
        script={1: lambda ctx: sim.advance(0.3), 2: lambda ctx: sim.advance(0.3), 3: stop_reads},
        constants={"STATUS_HEARTBEAT_SECS": 0.0},
    )
    (published,) = run.drive.docs[exe.LOSSLESS_COVERAGE_MANIFEST]
    assert datetime.fromisoformat(published["generated_at_utc"]) == initial
    assert (sim.now - initial).total_seconds() > exe.COVERAGE_MAX_AGE_SECS
    assert run.status["lossless_coverage"]["coverage_state"] == "PROTECTED"
    assert "observed_mono" not in published
    statuses = run.drive.docs[tiers._EXECUTION_STATUS]
    assert len(statuses) >= 2
    for status in statuses:
        nested = status["lossless_coverage"]
        assert "observed_mono" not in nested
        assert nested["generated_at_utc"] == published["generated_at_utc"]
        _check_summary(published, status)


def test_file_fresh_through_jitter_then_stalled_writer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sim = tiers._live_sim(session="RTH", start=drill._OPEN)
    drill._use_sim_clock(monkeypatch, sim)
    directory = tmp_path / "live" / "manifests"
    reads: list[int | None] = []

    def tick(ctx: Any) -> None:
        sim.advance(steps[ctx.drive.loop_ticks - 1])
        # A reader just before the next audit sees the oldest healthy publication.
        reads.append(exe._read_unprotected_shares_count(directory))

    steps = [2.6, 2.75, 2.1, 2.95]
    run = tiers._run_p3_supervisor(
        tmp_path,
        sim,
        session="RTH",
        ticks=len(steps),
        cadence=exe.STOP_COVERAGE_RECONCILE_SECS,
        script=dict.fromkeys(range(1, len(steps) + 1), tick),
    )
    assert reads == [0] * len(steps)
    assert exe.COVERAGE_MAX_AGE_SECS == 5.0
    assert run.coverage["generated_at_utc"] == sim.now.isoformat()
    sim.advance(5.01)
    assert exe._read_unprotected_shares_count(directory) is None


def test_pyramid_uses_supplied_clock_before_touching_stop(tmp_path: Path) -> None:
    sim = tiers._live_sim(session="RTH", start=datetime(2026, 9, 15, 15, tzinfo=UTC))
    sim.set_account(equity="100000", last_equity="100000", multiplier="4")
    sim.set_asset("NVDA", marginable=True, margin_requirement_long="25")
    sim.set_price("NVDA", "103.00")
    sim.open_position("NVDA", 1000, "100.00")
    farm, lane = tiers._live_farm(tmp_path, sim)
    lane.start_equity = Decimal("100000")
    lane.equity_verified_at = sim.now.timestamp()
    lane.margin_snapshot = exe.conviction.extract_broker_margin_snapshot(sim.get_account())
    (guard,) = exe.adopt_unmanaged_broker_positions(farm, {}, session="RTH", now_utc=sim.now)
    guard.lock_tier = 1
    guard.stop = Decimal("100.20")
    guard.last_stop_replace_mono = 0.0
    with mock.patch.object(
        exe, "_coverage_increase_hold", wraps=exe._coverage_increase_hold
    ) as check:
        result = exe.execute_house_money_pyramid_tranche(
            lane,
            guard,
            session="RTH",
            now_utc=sim.now,
            quote_price=Decimal("103"),
            spread_bps=Decimal("2"),
            macro_regime=1,
            conviction_score=Decimal("85"),
            realized_vol_annual=Decimal("0.15"),
            stress_vix_level=Decimal("16"),
            entry_authority="OWNER_LINEAGE",
        )
    assert result["reason"] == "COVERAGE_UNKNOWN"
    check.assert_called_once_with(None, environment="LIVE", account=lane.account, now_utc=sim.now)
    assert not sim.calls("cancel_order_by_id")
    assert tiers._stop_cover_qty(sim, "NVDA") == 1000


def test_rebuild_failure_invalidates_clean_audit(tmp_path: Path) -> None:
    sim = tiers._live_sim(session="RTH")
    adopt = exe.adopt_unmanaged_broker_positions

    def fail_rebuild(*args: Any, **kwargs: Any) -> Any:
        if kwargs.get("attach_stops") is False:
            raise OSError("invented rebuild failure")
        return adopt(*args, **kwargs)

    with mock.patch.object(exe, "adopt_unmanaged_broker_positions", fail_rebuild):
        run = tiers._run_p3_supervisor(
            tmp_path,
            sim,
            session="RTH",
            ticks=2,
            cadence=3600,
            scan_doc=tiers._scan_with_movers("NVDA"),
        )
    assert run.coverage["all_shares_protected"] is True
    assert run.status["supervision_faults"]["reconcile"] > 0
    assert run.status["lossless_coverage"]["coverage_state"] == "COVERAGE_UNKNOWN"
    assert run.status["lossless_coverage"].get("unprotected_shares_count") is None


def test_file_distinguishes_zero_and_known_whole_gap(tmp_path: Path) -> None:
    path = tmp_path / exe.LOSSLESS_COVERAGE_MANIFEST
    doc = _flat(datetime.now(UTC))
    path.write_text(json.dumps(doc))
    assert exe._read_unprotected_shares_count(tmp_path) == 0
    doc.update(unprotected_shares_count=2, all_shares_protected=False)
    path.write_text(json.dumps(doc))
    assert exe._read_unprotected_shares_count(tmp_path) == 2


def test_paper_unknown_is_record_only(tmp_path: Path) -> None:
    sims = tiers._paper_sims()
    for sim in sims.values():
        sim.set_price("NVDA", "100")
    with mock.patch.object(exe, "_read_startup_coverage_snapshots", return_value={}):
        run = tiers._run_p3_supervisor(
            tmp_path,
            sims,
            session="RTH",
            cadence=3600,
            ticks=3,
            scan_doc=tiers._scan_with_movers("NVDA"),
            script={2: lambda ctx: ctx.sip.deliver("NVDA", "100.00")},
        )
    assert run.status["lossless_coverage"]["coverage_state"] == "COVERAGE_UNKNOWN"
    assert run.status["entry_hold"]["held"] is False
    assert tiers._entry_submits(sims, "NVDA") == ["ok"]


@pytest.mark.parametrize("clean", [True, False])
def test_dynamic_sizing_needs_a_clean_audit(
    tmp_path: Path, clean: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    sim = tiers._live_sim(session="RTH")
    sim.set_price("NVDA", "100")
    shared = tmp_path / "manifests"
    shared.mkdir()
    (shared / tiers._TCA_MANIFEST).write_text(json.dumps(tiers._MEASURED_TCA_RECEIPT))
    if not clean:
        monkeypatch.setattr(exe, "_read_startup_coverage_snapshots", lambda *a, **kw: {})
    monkeypatch.setattr(exe, "is_live_dynamic_confidence_sizing_enabled", lambda: True)
    with mock.patch.object(
        exe, "resolve_dynamic_confidence_sizing", return_value={"admitted": False}
    ) as size:
        run = tiers._run_p3_supervisor(
            tmp_path,
            sim,
            session="RTH",
            cadence=3600,
            ticks=3,
            scan_doc=tiers._scan_with_movers("NVDA"),
            script={2: lambda ctx: ctx.sip.deliver("NVDA", "100.00")},
        )
    assert size.call_count == int(clean)
    if not clean:
        assert run.status["entry_holds"]["NVDA"] == "COVERAGE_UNKNOWN"
    assert not sim.calls("submit_order")


def test_unknown_coverage_keeps_protective_exit(tmp_path: Path) -> None:
    sim = tiers._live_sim(session="RTH")
    sim.set_price("NVDA", "100")
    sim.open_position("NVDA", 10, "100")

    def breach(ctx: Any) -> None:
        guard = ctx.guards["NVDA"]
        guard.triggered, guard.trigger_cause = True, "STOP_BREACH"
        guard.last_exit_check = 0.0
        ctx.sip.deliver("NVDA", "100.00", datetime.now(UTC))

    with mock.patch.object(exe, "_read_startup_coverage_snapshots", return_value={}):
        tiers._run_p3_supervisor(
            tmp_path,
            sim,
            session="RTH",
            cadence=3600,
            ticks=6,
            script={2: breach, 3: breach},
            constants=ticks._MIDDAY_ET,
        )
    assert sim.inspect_position("NVDA") is None
    assert ticks._exit_orders(sim)[0]["side"] == "sell"
