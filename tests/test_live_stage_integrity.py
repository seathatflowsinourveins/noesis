import json
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from typing import Literal

import pytest
from alpaca.data.enums import DataFeed
from tests import test_live_tiers as tiers
from tests.test_execution_auto_reverse_reentry import _make_closed_or_open_guard

from tier0_sota import conviction
from tier0_sota.live import execution
from tier0_sota.live import paper_farm as pf


@pytest.fixture(autouse=True)
def micro_stage(monkeypatch):
    monkeypatch.setenv("TIER0_LIVE_MICRO_1SHARE_ENABLED", "true")
    monkeypatch.setenv("TIER0_LIVE_DYNAMIC_CONFIDENCE_SIZING_ENABLED", "false")
    monkeypatch.setenv("TIER0_LIVE_AUTO_LEVERAGE_HIGH_CONFIDENCE_ENABLED", "false")


def test_owner_and_journaled_scanner_adoption_keep_coverage_and_authority(tmp_path: Path):
    origin = pf.MICRO_LIVE_ORIGIN_PREFIX + "TREND_ALIGNED_LONG"
    for source in ("owner", "scanner"):
        sim = tiers._live_sim(session="RTH", start=datetime(2026, 11, 30, 16, tzinfo=UTC))
        sim.set_price("NVDA", "103")
        sim.open_position("NVDA", 1, "100")
        (tmp_path / source).mkdir()
        farm, lane = tiers._live_farm(tmp_path / source, sim)
        lane.margin_snapshot = conviction.extract_broker_margin_snapshot(sim.get_account())
        lane.broker_account_id = str(sim.get_account().id)
        lane.equity_verified_at = sim.now.timestamp()
        if source == "scanner":
            with pf.open_bounded_duckdb(lane.duckdb_path) as db:
                pf._ensure_entry_decisions_table(db)
                db.execute(
                    "INSERT INTO paper_entry_decisions (client_order_id, symbol, side, "
                    "origin, entry_authority, initial_stop, natr_pct, session) "
                    "VALUES ('scanner-parent', 'NVDA', 'LONG', ?, 'OPERATOR_CONFIRMED', "
                    "98, 0.015, 'RTH')",
                    [origin],
                )
        positions = tiers._broker_positions(sim)
        guards = execution.restore_guards(farm, positions)
        execution.adopt_unmanaged_broker_positions(farm, guards, positions=positions, session="RTH")
        execution.ensure_native_protective_stops(farm, guards, session="RTH", now_utc=sim.now)
        assert tiers._stop_cover_qty(sim, "NVDA") == 1
        guard = guards["NVDA"]
        if source == "scanner":
            assert sim.calls("get_order_by_client_id")
            assert (guard.entry_origin, guard.entry_authority) == (origin, "OPERATOR_CONFIRMED")
            assert guard.client_id == "scanner-parent"
            restarted = execution.restore_guards(farm, positions)["NVDA"]
            assert (restarted.entry_origin, restarted.entry_authority) == (
                origin,
                "OPERATOR_CONFIRMED",
            )
            # An earlier release could adopt this fill with multiple unresolved submissions.
            with pf.open_bounded_duckdb(lane.duckdb_path) as db:
                db.execute(
                    "UPDATE paper_entry_decisions SET adopted_external=false "
                    "WHERE client_order_id='scanner-parent'"
                )
                db.execute(
                    "INSERT INTO paper_entry_decisions (client_order_id, symbol, side, "
                    "origin, entry_authority, decided_at) VALUES ('older-parent', 'NVDA', "
                    "'LONG', 'RAPID_REENTRY', 'AUTONOMOUS', '2020-01-01')"
                )
                db.execute(
                    "INSERT INTO paper_entry_decisions (client_order_id, symbol, side, origin, "
                    "entry_authority, initial_stop, natr_pct, session, adopted_external) "
                    "VALUES ('adopted-prior', 'NVDA', 'LONG', 'ADOPTED_EXTERNAL_POSITION', "
                    "'OWNER_ADOPTED', 98, 0.015, 'RTH', true)"
                )
            guard = execution.restore_guards(farm, positions)["NVDA"]
            assert guard.client_id == "adopted-prior"
            assert (guard.entry_origin, guard.entry_authority) == (origin, "OPERATOR_CONFIRMED")
            with pf.open_bounded_duckdb(lane.duckdb_path, read_only=True) as db:
                assert db.execute(
                    "SELECT entry_authority FROM paper_entry_decisions "
                    "WHERE client_order_id='older-parent'"
                ).fetchone() == ("AUTONOMOUS",)
        else:
            assert guard.entry_authority == "OWNER_LINEAGE"
        guard.lock_tier = 1
        guard.stop = Decimal("100.20")
        guard.last_stop_replace_mono = 0
        cov_ok = execution.build_lossless_coverage_record(
            farm,
            guards,
            tiers._broker_positions(sim),
            session="RTH",
            now_utc=sim.now,
            last_feed_trade={},
        )
        cov_ok["complete"] = True
        lane.record_verified_coverage_audit(cov_ok)
        result = execution.execute_house_money_pyramid_tranche(
            lane,
            guard,
            session="RTH",
            now_utc=sim.now,
            quote_price=Decimal("103"),
            spread_bps=Decimal("2"),
            macro_regime=1,
            conviction_score=Decimal("85"),
            realized_vol_annual=Decimal("0.15"),
            entry_authority=guard.entry_authority,
        )
        if source == "owner":
            assert result["ok"], result["reason"]
        else:
            assert result["reason"] == "HOLD_LIVE_AUTO_LEVERAGE_DISABLED"
            assert not sim.calls("cancel_order_by_id")
            assert tiers._stop_cover_qty(sim, "NVDA") == 1
            sim.close_all_positions(cancel_orders=True)
            assert execution.restore_guards(farm, tiers._broker_positions(sim)) == {}
            assert tiers._open_ledger_rows(lane) == 0
            assert not execution._symbol_has_owner_lineage(lane, "NVDA")


@pytest.mark.parametrize("path", ["scanner", "reentry", "reverse"])
@pytest.mark.parametrize("reason", ["UNPROTECTED_SHARES_PRESENT", "QUOTE_MICROSTRUCTURE_REJECTED"])
def test_stage_holds_are_visible_without_broker_entries(tmp_path, monkeypatch, path, reason):
    if reason == "UNPROTECTED_SHARES_PRESENT":
        sim = tiers._live_sim(session="OVERNIGHT")
        sim.open_position("AMD", 1, "100")
        sim.set_asset("AMD", tradable=False)
        monkeypatch.setattr(tiers, "_live_sim", lambda **_: sim)
        monkeypatch.setattr(execution, "STOP_COVERAGE_RECONCILE_SECS", 0)
    else:
        monkeypatch.setattr(tiers._FreshQuotes, "get_stock_latest_quote", lambda *_: {})
    if path == "reverse":
        reconcile = execution.reconcile_closed_guards_for_reverse_and_reentry

        def queue_reverse(farm, **kwargs):
            result = reconcile(farm, **kwargs)
            stamp = kwargs["now_utc"].isoformat()
            kwargs["pending_reverses"]["NVDA"] = execution.PendingReverseCandidate(
                source_symbol="NVDA",
                source_side="SHORT",
                source_client_id="prior-scanner",
                reverse_symbol="NVDA",
                reverse_side="LONG",
                reverse_origin=pf.MICRO_LIVE_ORIGIN_PREFIX + "DIRECT_LONG_REVERSAL",
                fallback_inverse_symbol="NVDS",
                session="OVERNIGHT",
                natr_pct=Decimal("0.015"),
                spread_bps=Decimal("2"),
                trigger_px=Decimal("100"),
                armed_at_utc=stamp,
                enqueued_at_utc=stamp,
                preferred_account=next(iter(farm.lanes)),
                paper_only=False,
                entry_authority="OPERATOR_CONFIRMED",
            )
            return result

        monkeypatch.setattr(
            execution, "reconcile_closed_guards_for_reverse_and_reentry", queue_reverse
        )
    run = tiers._drive_live_supervisor(
        tmp_path,
        opt_in=False,
        session="OVERNIGHT",
        candidate="REENTRY" if path == "reentry" else "FIRST",
    )
    if reason == "UNPROTECTED_SHARES_PRESENT":
        assert run.status["lossless_coverage"]["unprotected_shares_count"] >= 1
        assert tiers._position_qty(run.sim, run.symbol) == 0
    assert run.status["entry_holds"].get(run.symbol) == reason
    assert run.status["supervision_faults"]["process"] == 0
    assert not run.sim.calls("submit_order")


def test_micro_inverse_without_prior_close_holds(tmp_path):
    sim = tiers._live_sim()
    _, lane = tiers._live_farm(tmp_path, sim)
    lane.equity_verified_at = sim.now.timestamp()
    result = lane.submit_guarded_entry(
        symbol="NVDS",
        side="LONG",
        ref_price=Decimal("100"),
        origin=pf.MICRO_LIVE_ORIGIN_PREFIX + "INVERSE_HEDGE_NVDS",
        entry_authority="OPERATOR_CONFIRMED",
        annual_borrow_rate=Decimal("0.01"),
    )
    assert result is None
    assert not sim.calls("submit_order")


@pytest.mark.parametrize("last_count", [1, 0])
def test_failed_coverage_audit_keeps_pyramid_blocked_and_micro_entry_held(
    tmp_path, monkeypatch, last_count
):
    sim = tiers._live_sim(session="RTH")
    if last_count:
        sim.open_position("AMD", 1, "100")
        sim.set_asset("AMD", tradable=False)
    sim.open_position("MSFT", 1, "100")
    sim.submit_order(tiers._sell_stop("MSFT", 1, 98.5))
    margin = conviction.extract_broker_margin_snapshot(sim.get_account())
    sim.reset_call_log()
    monkeypatch.setattr(tiers, "_live_sim", lambda **_: sim)
    monkeypatch.setattr(execution, "STOP_COVERAGE_RECONCILE_SECS", 0)
    monkeypatch.setattr(execution, "LOSSLESS_COVERAGE_REPORT_SECS", 0)
    monkeypatch.setattr(execution, "_minute_of_day_et", lambda _: 600)
    init = tiers._SupervisorDrive.__init__
    monkeypatch.setattr(
        tiers._SupervisorDrive,
        "__init__",
        lambda drive, feed, prints: init(drive, feed, ("MSFT", *prints)),
    )
    write = tiers._SupervisorDrive.write_json
    counts = []

    def fail_after_first_coverage_write(drive, path, record):
        if path.name == "lossless_coverage_manifest.json":
            counts.append(record["unprotected_shares_count"])
            if len(counts) > 1:
                raise OSError("simulated coverage write failure")
        write(drive, path, record)

    monkeypatch.setattr(tiers._SupervisorDrive, "write_json", fail_after_first_coverage_write)
    handle = execution.drive_guard_price
    owner_prints = []

    def eligible_owner(guard, *args, **kwargs):
        result = handle(guard, *args, **kwargs)
        assert guard.symbol == "MSFT" and guard.entry_authority == "OWNER_LINEAGE"
        guard.lock_tier = 1
        guard.lane.margin_snapshot = margin
        guard.last_pyramid_mono = guard.last_stop_replace_mono = 0
        owner_prints.append(len(counts))
        return result

    if last_count:
        # The pyramid half: the last good count (1) keeps the owner's pyramid blocked.
        monkeypatch.setattr(execution, "drive_guard_price", eligible_owner)
    preflight = execution._pyramid_in_memory_preflight_reason
    pyramid_counts = []

    def record_pyramid(*args, **kwargs):
        pyramid_counts.append(kwargs["unprotected_shares_count"])
        return preflight(*args, **kwargs)

    monkeypatch.setattr(execution, "_pyramid_in_memory_preflight_reason", record_pyramid)
    run = tiers._drive_live_supervisor(tmp_path, session="RTH", opt_in=False)
    assert counts[0] == last_count and len(counts) > 1
    # With a last good count of 0 only the unknown coverage of the failed audit holds it.
    assert run.status["entry_holds"].get("NVDA") == "UNPROTECTED_SHARES_PRESENT"
    assert run.status["supervision_faults"]["process"] == 0 and not sim.calls("submit_order")
    assert run.status["lossless_coverage"]["complete"] is False
    assert run.status["lossless_coverage"]["all_shares_protected"] is False
    assert not pyramid_counts
    assert run.status["lossless_coverage"]["unprotected_shares_count"] is None
    assert run.status["lossless_coverage"]["last_known_unprotected_shares_count"] == last_count
    if last_count:
        assert owner_prints and min(owner_prints) >= 2


def _queue_micro_reverse(monkeypatch):
    reconcile = execution.reconcile_closed_guards_for_reverse_and_reentry

    def reconcile_short_exit(farm, **kwargs):
        closed = _make_closed_or_open_guard(
            farm,
            account=next(iter(farm.lanes)),
            side="SHORT",
            entry_px="100",
            stop_px="101.50",
            session=kwargs["session"],
            now_utc=kwargs["now_utc"],
        )
        closed.entry_origin = pf.MICRO_LIVE_ORIGIN_PREFIX + "DIRECT_SHORT_ETB"
        kwargs["prev_guards"] = {closed.symbol: closed}
        return reconcile(farm, **kwargs)

    monkeypatch.setattr(
        execution, "reconcile_closed_guards_for_reverse_and_reentry", reconcile_short_exit
    )


@pytest.mark.parametrize("path", ["scanner", "reverse"])
@pytest.mark.parametrize("audit", ["first_print", "incomplete"])
def test_micro_paths_require_complete_coverage(tmp_path, monkeypatch, path, audit):
    sim = tiers._live_sim(session="OVERNIGHT")
    monkeypatch.setattr(tiers, "_live_sim", lambda **_: sim)
    if audit == "first_print":
        sim.open_position("AMD", 1, "100")
        sim.set_asset("AMD", tradable=False)
        monkeypatch.setattr(execution, "STOP_COVERAGE_RECONCILE_SECS", 10**9)
    else:
        monkeypatch.setattr(execution, "_read_broker_snapshots", lambda *_: ({}, []))
        monkeypatch.setattr(execution, "STOP_COVERAGE_RECONCILE_SECS", 0)
    if path == "reverse":
        _queue_micro_reverse(monkeypatch)
    run = tiers._drive_live_supervisor(tmp_path, opt_in=False, session="OVERNIGHT")
    assert not sim.calls("submit_order")
    assert run.status["entry_holds"][run.symbol] == "UNPROTECTED_SHARES_PRESENT"
    coverage = run.status["lossless_coverage"]
    assert coverage["complete"] is (audit == "first_print")
    assert coverage["all_shares_protected"] is False
    assert coverage["unprotected_shares_count"] == (1 if audit == "first_print" else None)


@pytest.mark.parametrize("path", ["scanner", "reentry", "reverse"])
def test_hold_is_on_disk_while_supervisor_is_running(tmp_path, monkeypatch, path):
    monkeypatch.setattr(tiers._FreshQuotes, "get_stock_latest_quote", lambda *_: {})
    if path == "reverse":
        _queue_micro_reverse(monkeypatch)
    write = tiers._SupervisorDrive.write_json
    running_holds = []

    def read_live_status(drive, file, payload):
        write(drive, file, payload)
        if file.name == tiers._EXECUTION_STATUS and payload["status"] != "STOPPED":
            running_holds.append(json.loads(file.read_text())["entry_holds"])

    monkeypatch.setattr(tiers._SupervisorDrive, "write_json", read_live_status)
    run = tiers._drive_live_supervisor(
        tmp_path,
        opt_in=False,
        session="OVERNIGHT",
        candidate="REENTRY" if path == "reentry" else "FIRST",
    )
    assert {run.symbol: "QUOTE_MICROSTRUCTURE_REJECTED"} in running_holds


def test_reverse_hold_is_published_when_set_not_when_only_its_reason_changes(tmp_path, monkeypatch):
    """adm-2: a pending reverse is refused on every print, its reason alternating with the quote's
    freshness: a stale quote, then the 60 s re-entry cooldown of a same-side row that just closed.
    The hold is published once, when it is set; a print that changes only its reason writes no
    status file."""
    _queue_micro_reverse(monkeypatch)
    live_dir = tmp_path / "live" / "manifests"
    live_dir.mkdir(parents=True)
    _, lane = tiers._live_farm(live_dir, tiers._live_sim())
    with pf.open_bounded_duckdb(lane.duckdb_path) as db:
        pf._ensure_entry_decisions_table(db)
        db.execute(
            "INSERT INTO paper_entry_decisions (client_order_id, symbol, side, decision_price, "
            "session, origin, initial_stop, natr_pct, closed_at, close_cause) VALUES "
            "('noesis-just-closed', 'NVDA', 'LONG', 100, 'OVERNIGHT', 'TREND_ALIGNED_LONG', 98, "
            "0.012, now(), 'NATIVE_STOP_OR_EXTERNAL_CLOSE')"
        )
    quotes = []

    def alternating_quote(_client, request):
        quotes.append(request.symbol_or_symbols)
        age = 30 if len(quotes) % 2 else 0  # stale, fresh, stale, ...
        quote = SimpleNamespace(
            bid_price=100.0,
            ask_price=100.01,
            timestamp=datetime.now(UTC) - timedelta(seconds=age),
        )
        return {request.symbol_or_symbols: quote}

    monkeypatch.setattr(tiers._FreshQuotes, "get_stock_latest_quote", alternating_quote)
    init = tiers._SupervisorDrive.__init__
    monkeypatch.setattr(
        tiers._SupervisorDrive,
        "__init__",
        lambda drive, feed, prints: init(drive, feed, prints * 6),
    )
    admit = execution.admit_pending_reverse_on_tick
    results = []

    def observe(**kwargs):
        results.append(admit(**kwargs))
        return results[-1]

    monkeypatch.setattr(execution, "admit_pending_reverse_on_tick", observe)
    write = tiers._SupervisorDrive.write_json
    published = []

    def record(drive, path, payload):
        write(drive, path, payload)
        if path.name == tiers._EXECUTION_STATUS and payload["status"] != "STOPPED":
            published.append((len(results), payload["entry_holds"].get("NVDA")))

    monkeypatch.setattr(tiers._SupervisorDrive, "write_json", record)
    run = tiers._drive_live_supervisor(
        tmp_path, opt_in=False, session="OVERNIGHT", live_dir=live_dir
    )
    stale, fresh = (False, "QUOTE_MICROSTRUCTURE_REJECTED"), (False, "REENTRY_COOLDOWN_ACTIVE")
    assert results == [stale, fresh] * 3
    assert not run.sim.calls("submit_order")
    # One status write after the first refused print, when the hold was set; none after.
    assert [entry for entry in published if entry[0]] == [(1, "QUOTE_MICROSTRUCTURE_REJECTED")]
    assert run.status["entry_holds"] == {"NVDA": "REENTRY_COOLDOWN_ACTIVE"}


def test_reverse_hold_reason_change_forces_no_write_while_a_guard_prints(tmp_path, monkeypatch):
    """SCN-D2, the two-symbol variant of the test above, in RTH: an owner's AMD share, adopted at
    the start, prints after each refused NVDA print, and every AMD print reports. The hold is
    published when it is set, and a reason change alone forces no write. The writes left are
    main's own transitions: the status change at AMD's first print, and each re-entry cooldown
    block, which the lane counters carry (refusals 2, 4 and 6). The steady-state and heartbeat
    writes are pinned out, so that only transitions write."""
    _queue_micro_reverse(monkeypatch)
    make_sim = tiers._live_sim

    def with_an_owner_amd_share(**kwargs):
        sim = make_sim(**kwargs)
        sim.set_price("AMD", "100")
        sim.open_position("AMD", 1, "100")
        return sim

    monkeypatch.setattr(tiers, "_live_sim", with_an_owner_amd_share)
    monkeypatch.setattr(execution, "STEADY_STATE_REPORT_INTERVAL_SECS", 10**6)
    monkeypatch.setattr(execution, "STATUS_HEARTBEAT_SECS", 10**6)
    live_dir = tmp_path / "live" / "manifests"
    live_dir.mkdir(parents=True)
    _, lane = tiers._live_farm(live_dir, tiers._live_sim())
    with pf.open_bounded_duckdb(lane.duckdb_path) as db:
        pf._ensure_entry_decisions_table(db)
        db.execute(
            "INSERT INTO paper_entry_decisions (client_order_id, symbol, side, decision_price, "
            "session, origin, initial_stop, natr_pct, closed_at, close_cause) VALUES "
            "('noesis-just-closed', 'NVDA', 'LONG', 100, 'OVERNIGHT', 'TREND_ALIGNED_LONG', 98, "
            "0.012, now(), 'NATIVE_STOP_OR_EXTERNAL_CLOSE')"
        )
    nvda_quotes = []

    def alternating_quote(_client, request):
        symbol = request.symbol_or_symbols
        if symbol == "NVDA":
            nvda_quotes.append(symbol)
        age = 30 if len(nvda_quotes) % 2 else 0  # NVDA's quotes: stale, fresh, stale, ...
        quote = SimpleNamespace(
            bid_price=100.0,
            ask_price=100.01,
            timestamp=datetime.now(UTC) - timedelta(seconds=age),
        )
        return {symbol: quote}

    monkeypatch.setattr(tiers._FreshQuotes, "get_stock_latest_quote", alternating_quote)
    init = tiers._SupervisorDrive.__init__
    monkeypatch.setattr(
        tiers._SupervisorDrive,
        "__init__",
        lambda drive, feed, prints: init(
            drive, feed, tuple(sym for p in prints for sym in (p, "AMD")) * 6
        ),
    )
    admit = execution.admit_pending_reverse_on_tick
    results = []

    def observe(**kwargs):
        results.append(admit(**kwargs))
        return results[-1]

    monkeypatch.setattr(execution, "admit_pending_reverse_on_tick", observe)
    write = tiers._SupervisorDrive.write_json
    published = []

    def record(drive, path, payload):
        write(drive, path, payload)
        if path.name == tiers._EXECUTION_STATUS and payload["status"] != "STOPPED":
            published.append((len(results), payload["entry_holds"].get("NVDA")))

    monkeypatch.setattr(tiers._SupervisorDrive, "write_json", record)
    run = tiers._drive_live_supervisor(tmp_path, opt_in=False, session="RTH", live_dir=live_dir)
    stale, fresh = (False, "QUOTE_MICROSTRUCTURE_REJECTED"), (False, "REENTRY_COOLDOWN_ACTIVE")
    assert results == [stale, fresh] * 3
    # The only order is the native stop the start-up adoption attached to the AMD share.
    assert [call.payload.get("symbol") for call in run.sim.calls("submit_order")] == ["AMD"]
    held = [entry for entry in published if entry[0]]
    assert held == [(1, stale[1]), (1, stale[1]), (2, fresh[1]), (4, fresh[1]), (6, fresh[1])]
    assert run.status["entry_holds"] == {"NVDA": fresh[1]}


@pytest.mark.parametrize("coverage", ["known_gap", "no_manifest", "partial_manifest"])
def test_reverse_refuses_gap_before_reads_and_checks_unsupplied_coverage(
    tmp_path, monkeypatch, coverage
):
    _queue_micro_reverse(monkeypatch)
    sim = tiers._live_sim(session="OVERNIGHT")
    monkeypatch.setattr(tiers, "_live_sim", lambda **_: sim)
    admit = execution.admit_pending_reverse_on_tick
    observations = []

    def admit_with_coverage(**kwargs):
        if coverage == "partial_manifest":
            (kwargs["manifest_dir"] / "lossless_coverage_manifest.json").write_text(
                json.dumps({"complete": False, "unprotected_shares_count": 0})
            )
        kwargs["unprotected_shares_count"] = 1 if coverage == "known_gap" else None
        before = len(sim.call_log)
        result = admit(**kwargs)
        observations.append((result, [c.name for c in sim.call_log[before:]]))
        return result

    monkeypatch.setattr(execution, "admit_pending_reverse_on_tick", admit_with_coverage)
    run = tiers._drive_live_supervisor(tmp_path, opt_in=False, session="OVERNIGHT")
    (observation,) = observations
    result, calls = observation
    assert result == (False, "UNPROTECTED_SHARES_PRESENT") and not run.sim.calls("submit_order")
    if coverage == "known_gap":
        assert calls == []


# ---------------------------------------------------------------------------
# Round-5 adversarial regression tests (P1-3, P1-4, P1-5, P1-6, P1-7 — LONG & SHORT)
# ---------------------------------------------------------------------------


def test_p1_3_publication_failure_after_zero_clears_all_protected_disk_and_blocks_pyramid(
    tmp_path, monkeypatch
):
    """P1-3: A coverage publication OSError after a good 0 audit sets complete=False,
    all_shares_protected=False, unprotected_shares_count=None, invalidates the disk manifest,
    and blocks eligible owner pyramid preflight."""
    sim = tiers._live_sim(session="RTH")
    sim.open_position("MSFT", 1, "100")
    sim.submit_order(tiers._sell_stop("MSFT", 1, 98.5))
    margin = conviction.extract_broker_margin_snapshot(sim.get_account())
    sim.reset_call_log()
    monkeypatch.setenv("TIER0_LIVE_MICRO_1SHARE_ENABLED", "true")
    monkeypatch.setenv("TIER0_LIVE_DYNAMIC_CONFIDENCE_SIZING_ENABLED", "false")
    monkeypatch.setattr(tiers, "_live_sim", lambda **_: sim)
    monkeypatch.setattr(execution, "STOP_COVERAGE_RECONCILE_SECS", 0)
    monkeypatch.setattr(execution, "LOSSLESS_COVERAGE_REPORT_SECS", 0)
    monkeypatch.setattr(execution, "_minute_of_day_et", lambda _: 600)
    init = tiers._SupervisorDrive.__init__
    monkeypatch.setattr(
        tiers._SupervisorDrive,
        "__init__",
        lambda drive, feed, prints: init(drive, feed, ("MSFT", *prints)),
    )
    old_write = tiers._SupervisorDrive.write_json
    writes = []

    def fail_second_write(drive, path, record):
        if path.name == "lossless_coverage_manifest.json":
            writes.append(record["unprotected_shares_count"])
            if len(writes) > 1:
                raise OSError("offline publication failure")
        old_write(drive, path, record)

    monkeypatch.setattr(tiers._SupervisorDrive, "write_json", fail_second_write)
    orig_drive = execution.drive_guard_price

    def mark_eligible(guard, *args, **kwargs):
        res = orig_drive(guard, *args, **kwargs)
        guard.lock_tier = 1
        guard.lane.margin_snapshot = margin
        guard.last_pyramid_mono = guard.last_stop_replace_mono = 0.0
        return res

    monkeypatch.setattr(execution, "drive_guard_price", mark_eligible)
    preflight_calls = []
    orig_pre = execution._pyramid_in_memory_preflight_reason

    def spy_pre(*args, **kwargs):
        preflight_calls.append(kwargs["unprotected_shares_count"])
        return orig_pre(*args, **kwargs)

    monkeypatch.setattr(execution, "_pyramid_in_memory_preflight_reason", spy_pre)
    run = tiers._drive_live_supervisor(tmp_path, session="RTH", opt_in=False)
    cov = run.status["lossless_coverage"]
    assert cov["complete"] is False
    assert cov["all_shares_protected"] is False
    assert cov["unprotected_shares_count"] is None
    assert cov["last_known_unprotected_shares_count"] == 0
    assert not (run.live_dir / "lossless_coverage_manifest.json").exists()
    assert preflight_calls == []
    assert not sim.calls("submit_order")


@pytest.mark.parametrize("scaled", [False, True], ids=["micro", "scaled"])
@pytest.mark.parametrize(
    "variant", ["deferred", "unexpected", "none_positions", "none_orders", "truncated"]
)
def test_p1_4_snapshot_faults_none_and_truncated_orders_invalidate_prior_zero(
    tmp_path, monkeypatch, scaled, variant
):
    """P1-4: After a good startup 0-gap audit and a newly exposed AMD share, deferred reads,
    RuntimeError, get_all_positions() -> None, get_orders() -> None, and truncated order pages
    immediately invalidate the prior 0 audit across both micro and scaled paths."""
    sim = tiers._live_sim(session="OVERNIGHT")
    calls = []
    raw_snap = execution._read_broker_snapshots

    def faulty_snapshot(farm, now, *args, **kwargs):
        calls.append(len(calls))
        if len(calls) == 1:
            return raw_snap(farm, now, *args, **kwargs)
        sim.open_position("AMD", 1, "100")
        sim.set_asset("AMD", tradable=False)
        if variant == "unexpected":
            sim.fail_next("get_all_positions", RuntimeError("unexpected snapshot error"))
            return raw_snap(farm, now)
        with pytest.MonkeyPatch.context() as inner:
            if variant == "deferred":
                inner.setattr(execution, "_consume_read_slot", lambda *_a, **_kw: False)
            elif variant == "none_positions":
                inner.setattr(sim, "get_all_positions", lambda: None)
            elif variant == "none_orders":
                inner.setattr(sim, "get_orders", lambda *_a, **_kw: None)
            elif variant == "truncated":
                inner.setattr(
                    sim,
                    "get_orders",
                    lambda *_a, **_kw: (
                        [SimpleNamespace(symbol="ZZZ", legs=[])]
                        * execution.runner.OPEN_ORDER_READ_LIMIT
                    ),
                )
            return raw_snap(farm, now)

    monkeypatch.setenv("TIER0_LIVE_MICRO_1SHARE_ENABLED", "true")
    monkeypatch.setenv("TIER0_LIVE_DYNAMIC_CONFIDENCE_SIZING_ENABLED", str(scaled).lower())
    monkeypatch.setenv("TIER0_LIVE_AUTO_LEVERAGE_HIGH_CONFIDENCE_ENABLED", "false")
    monkeypatch.setattr(tiers, "_live_sim", lambda **_: sim)
    monkeypatch.setattr(execution, "_read_broker_snapshots", faulty_snapshot)
    monkeypatch.setattr(execution, "STOP_COVERAGE_RECONCILE_SECS", 0)
    run = tiers._drive_live_supervisor(tmp_path, opt_in=False, session="OVERNIGHT")
    cov = run.status["lossless_coverage"]
    assert cov["complete"] is False
    assert cov["all_shares_protected"] is False
    assert cov["unprotected_shares_count"] is None
    assert not sim.calls("submit_order")
    assert run.status["entry_holds"].get("NVDA") == "UNPROTECTED_SHARES_PRESENT"


@pytest.mark.parametrize("side", ["LONG", "SHORT"])
@pytest.mark.parametrize("unprot", [1, -1], ids=["known_gap", "unknown"])
def test_p1_5_clamped_confidence_scaled_reverse_requires_zero_coverage(
    tmp_path, monkeypatch, side, unprot
):
    """P1-5: Confidence-scaled live reverses clamped to 1 share require 0 unprotected shares
    before sizing/submitting on both LONG and SHORT."""
    sim = tiers._live_sim(session="RTH")
    sim.set_price("NVDA", "100")
    sim.set_asset("NVDA", shortable=True, easy_to_borrow=True, attributes=["overnight_tradable"])
    farm, lane = tiers._live_farm(tmp_path, sim)
    lane.broker_account_id = str(sim.get_account().id)
    lane.equity_verified_at = sim.now.timestamp()
    now = sim.now
    doc, _, _ = tiers._scan_with_one_mover("RTH", side)
    (tmp_path / tiers._SCAN_MANIFEST).write_text(json.dumps(doc))
    (tmp_path / tiers._TCA_MANIFEST).write_text(json.dumps(tiers._MEASURED_TCA_RECEIPT))
    stamp = now.isoformat()
    rev = execution.PendingReverseCandidate(
        source_symbol="NVDA",
        source_side="SHORT" if side == "LONG" else "LONG",
        source_client_id="prior",
        reverse_symbol="NVDA",
        reverse_side=side,
        reverse_origin=pf.CONFIDENCE_SCALED_LIVE_ORIGIN_PREFIX
        + ("DIRECT_LONG_REVERSAL" if side == "LONG" else "DIRECT_SHORT_ETB"),
        fallback_inverse_symbol="NVDS",
        session="RTH",
        natr_pct=Decimal("0.015"),
        spread_bps=Decimal("2"),
        trigger_px=Decimal("100"),
        armed_at_utc=stamp,
        enqueued_at_utc=stamp,
        preferred_account=lane.account,
        paper_only=False,
        entry_authority="OPERATOR_CONFIRMED",
    )
    data = SimpleNamespace(
        get_stock_latest_quote=lambda _: {
            "NVDA": SimpleNamespace(bid_price=99.98, ask_price=100.02, timestamp=now)
        }
    )
    orig_sizer = execution.resolve_dynamic_confidence_sizing
    monkeypatch.setattr(
        execution,
        "resolve_dynamic_confidence_sizing",
        lambda *a, **kw: {**orig_sizer(*a, **kw), "force_qty_one": True},
    )
    monkeypatch.setenv("TIER0_LIVE_MICRO_1SHARE_ENABLED", "true")
    monkeypatch.setenv("TIER0_LIVE_DYNAMIC_CONFIDENCE_SIZING_ENABLED", "true")
    ok, reason = execution.admit_pending_reverse_on_tick(
        farm=farm,
        manifest_dir=tmp_path,
        data=data,
        trade=SimpleNamespace(symbol="NVDA", timestamp=now, price=100.0),
        feed=DataFeed.SIP,
        session="RTH",
        guards={},
        pending_reverses={"NVDA": rev},
        reentry_cooldowns={},
        now_utc=now,
        unprotected_shares_count=unprot,
    )
    assert (ok, reason) == (False, "UNPROTECTED_SHARES_PRESENT")
    assert not sim.calls("submit_order")


@pytest.mark.parametrize("side", ["LONG", "SHORT"])
@pytest.mark.parametrize(
    "bad_manifest",
    [
        {
            "complete": True,
            "unprotected_shares_count": 0,
            "generated_at_utc": "1999-01-01T00:00:00Z",
        },
        {
            "complete": True,
            "unprotected_shares_count": 0,
            "environment": "LIVE",
            "paper_only": False,
            "accounts": ["ALPACA_LIVE1"],
            "inputs_hash": "abc",
            "generated_at_utc": "2099-01-01T00:00:00Z",
        },
        {
            "complete": True,
            "unprotected_shares_count": 0,
            "environment": "PAPER",
            "paper_only": True,
            "accounts": ["ALPACA_PA1"],
            "inputs_hash": "abc",
        },
        {
            "complete": True,
            "unprotected_shares_count": 0,
            "environment": "LIVE",
            "paper_only": False,
            "accounts": ["ALPACA_PA1"],
            "inputs_hash": "abc",
        },
    ],
    ids=["stale_1999", "future_2099", "paper_manifest", "wrong_account"],
)
def test_p1_6_reverse_disk_fallback_rejects_stale_future_paper_and_wrong_account(
    tmp_path, monkeypatch, side, bad_manifest
):
    """P1-6: Disk fallback for micro reverse enforces freshness, rejects future/stale/missing
    timestamps, and requires LIVE environment + account binding on both LONG and SHORT."""
    sim = tiers._live_sim(session="RTH")
    sim.set_price("NVDA", "100")
    sim.set_asset("NVDA", shortable=True, easy_to_borrow=True, attributes=["overnight_tradable"])
    farm, lane = tiers._live_farm(tmp_path, sim)
    lane.broker_account_id = str(sim.get_account().id)
    lane.equity_verified_at = sim.now.timestamp()
    now = sim.now
    doc, _, _ = tiers._scan_with_one_mover("RTH", side)
    (tmp_path / tiers._SCAN_MANIFEST).write_text(json.dumps(doc))
    (tmp_path / tiers._TCA_MANIFEST).write_text(json.dumps(tiers._MEASURED_TCA_RECEIPT))
    payload = dict(bad_manifest)
    payload.setdefault("generated_at_utc", now.isoformat())
    (tmp_path / "lossless_coverage_manifest.json").write_text(json.dumps(payload))
    stamp = now.isoformat()
    rev = execution.PendingReverseCandidate(
        source_symbol="NVDA",
        source_side="SHORT" if side == "LONG" else "LONG",
        source_client_id="prior",
        reverse_symbol="NVDA",
        reverse_side=side,
        reverse_origin=pf.MICRO_LIVE_ORIGIN_PREFIX
        + ("DIRECT_LONG_REVERSAL" if side == "LONG" else "DIRECT_SHORT_ETB"),
        fallback_inverse_symbol="NVDS",
        session="RTH",
        natr_pct=Decimal("0.015"),
        spread_bps=Decimal("2"),
        trigger_px=Decimal("100"),
        armed_at_utc=stamp,
        enqueued_at_utc=stamp,
        preferred_account=lane.account,
        paper_only=False,
        entry_authority="OPERATOR_CONFIRMED",
    )
    data = SimpleNamespace(
        get_stock_latest_quote=lambda _: {
            "NVDA": SimpleNamespace(bid_price=99.98, ask_price=100.02, timestamp=now)
        }
    )
    monkeypatch.setenv("TIER0_LIVE_MICRO_1SHARE_ENABLED", "true")
    monkeypatch.setenv("TIER0_LIVE_DYNAMIC_CONFIDENCE_SIZING_ENABLED", "false")
    ok, reason = execution.admit_pending_reverse_on_tick(
        farm=farm,
        manifest_dir=tmp_path,
        data=data,
        trade=SimpleNamespace(symbol="NVDA", timestamp=now, price=100.0),
        feed=DataFeed.SIP,
        session="RTH",
        guards={},
        pending_reverses={"NVDA": rev},
        reentry_cooldowns={},
        now_utc=now,
        unprotected_shares_count=None,
    )
    assert (ok, reason) == (False, "UNPROTECTED_SHARES_PRESENT")
    assert not sim.calls("submit_order")


@pytest.mark.parametrize("scaled", [False, True], ids=["micro", "scaled"])
@pytest.mark.parametrize("side", ["LONG", "SHORT"])
def test_p1_7_submit_guarded_entry_live_boundary_enforces_verified_coverage(
    tmp_path, monkeypatch, scaled, side
):
    """P1-7: Direct AlpacaPaperLane.submit_guarded_entry on a LIVE lane enforces fresh,
    complete, account-bound 0-gap coverage before claiming a symbol or submitting an order
    for both micro (1 share) and confidence-scaled entries on LONG and SHORT."""
    sim = tiers._live_sim(session="RTH")
    sim.set_price("NVDA", "100")
    sim.open_position("AMD", 1, "100")
    farm, lane = tiers._live_farm(tmp_path, sim)
    lane.broker_account_id = str(sim.get_account().id)
    lane.equity_verified_at = sim.now.timestamp()
    monkeypatch.setenv("TIER0_LIVE_MICRO_1SHARE_ENABLED", "true")
    monkeypatch.setenv("TIER0_LIVE_DYNAMIC_CONFIDENCE_SIZING_ENABLED", str(scaled).lower())
    risk_pct = Decimal("0.005") if scaled else None
    notional_pct = Decimal("0.18") if scaled else None
    quality_tier = "TIER_1_MEGA_FLAGSHIP_LIQUID" if scaled else None
    origin = (
        pf.CONFIDENCE_SCALED_LIVE_ORIGIN_PREFIX if scaled else pf.MICRO_LIVE_ORIGIN_PREFIX
    ) + "EARLY_EP"

    def _submit() -> dict[str, object] | None:
        return lane.submit_guarded_entry(
            symbol="NVDA",
            side=side,
            ref_price=Decimal("100"),
            origin=origin,
            entry_authority="OPERATOR_CONFIRMED",
            now_s=sim.now.timestamp(),
            confidence_risk_pct=risk_pct,
            confidence_notional_pct=notional_pct,
            symbol_quality_tier=quality_tier,
        )

    # 1. Missing coverage manifest/audit -> fail-closed None, symbol_lock untouched.
    blocked = _submit()
    assert blocked is None
    assert not sim.calls("submit_order")
    assert farm.symbol_lock.snapshot() == {}

    # 2. Stale 1999-01-01 disk manifest -> fail-closed None.
    (tmp_path / "lossless_coverage_manifest.json").write_text(
        json.dumps(
            {
                "complete": True,
                "unprotected_shares_count": 0,
                "environment": "LIVE",
                "paper_only": False,
                "accounts": [lane.account],
                "inputs_hash": "stale-hash",
                "generated_at_utc": "1999-01-01T00:00:00Z",
            }
        )
    )
    blocked_stale = _submit()
    assert blocked_stale is None
    assert not sim.calls("submit_order")
    assert farm.symbol_lock.snapshot() == {}

    # 3. Real broker audit sees AMD's 1 uncovered share -> fail-closed None.
    cov_gap = execution.build_lossless_coverage_record(
        farm, {}, tiers._broker_positions(sim), session="RTH", now_utc=sim.now, last_feed_trade={}
    )
    cov_gap["complete"] = True
    lane.record_verified_coverage_audit(cov_gap)
    assert cov_gap["unprotected_shares_count"] == 1
    blocked_gap = _submit()
    assert blocked_gap is None
    assert not sim.calls("submit_order")

    # 4. Once AMD is protected and fresh complete 0-gap LIVE audit is recorded -> admitted!
    sim.submit_order(tiers._sell_stop("AMD", 1, 98.5))
    cov_ok = execution.build_lossless_coverage_record(
        farm, {}, tiers._broker_positions(sim), session="RTH", now_utc=sim.now, last_feed_trade={}
    )
    cov_ok["complete"] = True
    assert cov_ok["unprotected_shares_count"] == 0
    lane.record_verified_coverage_audit(cov_ok)
    admitted = _submit()
    assert admitted is not None
    qty = admitted["qty"]
    assert isinstance(qty, int)
    assert qty == 1 if not scaled else qty > 1


# ---------------------------------------------------------------------------
# Round-6 regression suite (P1-5..P1-10, P2-1) — full LONG & SHORT parity
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("side", ["LONG", "SHORT"])
def test_r6_p1_5_publication_and_unlink_failure_never_leaves_zero_admissible(
    tmp_path: Path, monkeypatch, side: Literal["LONG", "SHORT"]
):
    """P1-5: When coverage publication fails AND unlinking the prior zero disk manifest fails,
    invalidation stays active on the lane, revocation failure is surfaced loudly, and direct
    lane verification/submission rejects the stale on-disk zero file."""
    from alpaca.trading.enums import OrderSide, TimeInForce
    from alpaca.trading.requests import StopOrderRequest

    sim = tiers._live_sim(session="RTH")
    sim.open_position("MSFT", 1 if side == "LONG" else -1, "100")
    sim.submit_order(
        StopOrderRequest(
            symbol="MSFT",
            qty=1,
            side=OrderSide.SELL if side == "LONG" else OrderSide.BUY,
            stop_price=98.5 if side == "LONG" else 101.5,
            time_in_force=TimeInForce.GTC,
        )
    )
    monkeypatch.setenv("TIER0_LIVE_MICRO_1SHARE_ENABLED", "true")
    monkeypatch.setattr(tiers, "_live_sim", lambda **_: sim)
    old_write = tiers._SupervisorDrive.write_json
    writes = []

    def fail_second_cov_write(drive, path, record):
        if path.name == "lossless_coverage_manifest.json":
            writes.append(record["unprotected_shares_count"])
            if len(writes) > 1:
                raise OSError("simulated read-only mount write error")
        old_write(drive, path, record)

    monkeypatch.setattr(tiers._SupervisorDrive, "write_json", fail_second_cov_write)
    orig_unlink = Path.unlink

    def fail_cov_unlink(self, *args, **kwargs):
        if self.name == "lossless_coverage_manifest.json":
            raise PermissionError("simulated read-only mount unlink failure")
        return orig_unlink(self, *args, **kwargs)

    monkeypatch.setattr(Path, "unlink", fail_cov_unlink)
    monkeypatch.setattr(execution, "STOP_COVERAGE_RECONCILE_SECS", 0)
    run = tiers._drive_live_supervisor(tmp_path, session="RTH", opt_in=False, side=side)
    cov = run.status["lossless_coverage"]
    assert cov["complete"] is False
    assert cov["all_shares_protected"] is False
    assert cov["unprotected_shares_count"] is None
    assert cov["manifest_revocation_failed"] is True
    assert run.status["supervision_faults"]["coverage_audit"] >= 2
    # The old disk file is still physically present, yet direct lane verifier MUST reject it!
    assert (run.live_dir / "lossless_coverage_manifest.json").is_file()
    assert run.lane.verify_live_coverage_for_entry(now_s=sim.now.timestamp()) is not None
    res = run.lane.submit_guarded_entry(
        symbol="NVDA",
        side=side,
        ref_price=Decimal("100"),
        session="RTH",
        origin=pf.MICRO_LIVE_ORIGIN_PREFIX + f"TREND_ALIGNED_{side}",
        now_s=sim.now.timestamp(),
        entry_authority="OPERATOR_CONFIRMED",
        max_qty=1,
    )
    assert res is None


@pytest.mark.parametrize("side", ["LONG", "SHORT"])
def test_r6_p1_6_public_owner_pyramid_requires_verified_live_coverage_when_omitted(
    tmp_path: Path, side: str
):
    """P1-6: Omitting unprotected_shares_count in execute_house_money_pyramid_tranche on LIVE
    never defaults to 0 — uncovered AMD with no verified audit blocks pyramid on LONG & SHORT."""
    sim = tiers._live_sim(session="RTH", start=datetime(2026, 11, 30, 16, tzinfo=UTC))
    quote_px = Decimal("103") if side == "LONG" else Decimal("97")
    sim.set_price("NVDA", str(quote_px))
    sim.set_price("AMD", "100")
    sim.open_position("NVDA", 1 if side == "LONG" else -1, "100")
    sim.open_position("AMD", 1, "100")  # Uncovered!
    farm, lane = tiers._live_farm(tmp_path, sim)
    lane.margin_snapshot = conviction.extract_broker_margin_snapshot(sim.get_account())
    lane.broker_account_id = str(sim.get_account().id)
    lane.equity_verified_at = sim.now.timestamp()
    # Adopt NVDA only (leaving AMD uncovered and no verified audit recorded on lane).
    positions = {lane.account: {"NVDA": sim.get_open_position("NVDA")}}
    guards: dict[str, execution.Guard] = {}
    execution.adopt_unmanaged_broker_positions(
        farm, guards, positions=positions, session="RTH", now_utc=sim.now
    )
    guard = guards["NVDA"]
    assert guard.entry_authority == "OWNER_LINEAGE"
    guard.lock_tier = 1
    guard.stop = Decimal("100.20") if side == "LONG" else Decimal("99.80")
    guard.last_stop_replace_mono = 0.0
    before = len(sim.calls("submit_order"))
    res_blocked = execution.execute_house_money_pyramid_tranche(
        lane,
        guard,
        session="RTH",
        now_utc=sim.now,
        quote_price=quote_px,
        spread_bps=Decimal("2"),
        macro_regime=1 if side == "LONG" else -1,
        conviction_score=Decimal("85"),
        realized_vol_annual=Decimal("0.15"),
        entry_authority="OWNER_LINEAGE",
    )
    assert res_blocked["ok"] is False
    assert res_blocked["reason"] == "UNPROTECTED_SHARES_PRESENT"
    assert res_blocked["add_qty"] == 0
    assert len(sim.calls("submit_order")) == before
    # Once AMD is protected and fresh verified 0-gap live audit is recorded -> pyramid succeeds.
    sim.submit_order(tiers._sell_stop("AMD", 1, 98.5))
    cov_ok = execution.build_lossless_coverage_record(
        farm,
        guards,
        tiers._broker_positions(sim),
        session="RTH",
        now_utc=sim.now,
        last_feed_trade={},
    )
    cov_ok["complete"] = True
    assert cov_ok["unprotected_shares_count"] == 0
    lane.record_verified_coverage_audit(cov_ok)
    guard.last_pyramid_mono = 0.0
    res_ok = execution.execute_house_money_pyramid_tranche(
        lane,
        guard,
        session="RTH",
        now_utc=sim.now,
        quote_price=quote_px,
        spread_bps=Decimal("2"),
        macro_regime=1 if side == "LONG" else -1,
        conviction_score=Decimal("85"),
        realized_vol_annual=Decimal("0.15"),
        entry_authority="OWNER_LINEAGE",
    )
    assert res_ok["ok"] is True and res_ok["add_qty"] > 0


@pytest.mark.parametrize("scaled", [False, True], ids=["micro", "scaled"])
@pytest.mark.parametrize("side", ["LONG", "SHORT"])
@pytest.mark.parametrize("bad_kind", ["missing_qty", "nan_qty"])
def test_r6_p1_7_unreadable_position_in_valid_response_invalidates_coverage(
    tmp_path: Path, monkeypatch, scaled: bool, side: str, bad_kind: str
):
    """P1-7: Any unreadable position inside a valid get_all_positions() list (missing qty or
    NaN qty) invalidates the lane coverage snapshot instead of silently certifying zero gap."""
    from alpaca.trading.models import Position

    sim = tiers._live_sim(session="RTH")
    monkeypatch.setattr(tiers, "_live_sim", lambda **_: sim)
    monkeypatch.setenv("TIER0_LIVE_MICRO_1SHARE_ENABLED", "true")
    monkeypatch.setenv(
        "TIER0_LIVE_DYNAMIC_CONFIDENCE_SIZING_ENABLED", "true" if scaled else "false"
    )
    real_pos = sim.get_all_positions
    calls = 0

    def inject_bad_position():
        nonlocal calls
        calls += 1
        if calls == 1:
            return real_pos()
        if bad_kind == "missing_qty":
            return [SimpleNamespace(symbol="AMD", side="long")]
        return [
            Position.model_validate(
                {
                    "asset_id": "00000000-0000-0000-0000-000000000001",
                    "symbol": "AMD",
                    "exchange": "NASDAQ",
                    "asset_class": "us_equity",
                    "avg_entry_price": "100",
                    "qty": "NaN",
                    "side": "long",
                    "market_value": "100",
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
        ]

    monkeypatch.setattr(sim, "get_all_positions", inject_bad_position)
    monkeypatch.setattr(execution, "STOP_COVERAGE_RECONCILE_SECS", 0)
    run = tiers._drive_live_supervisor(tmp_path, opt_in=False, session="RTH", side=side)
    cov = run.status["lossless_coverage"]
    assert cov["complete"] is False
    assert cov["all_shares_protected"] is False
    assert cov["unprotected_shares_count"] is None
    assert not sim.calls("submit_order")
    assert run.status["entry_holds"].get("NVDA") == "UNPROTECTED_SHARES_PRESENT"


@pytest.mark.parametrize("scaled", [False, True], ids=["micro", "scaled"])
@pytest.mark.parametrize("side", ["LONG", "SHORT"])
@pytest.mark.parametrize("order_fault", ["none_orders", "truncated_500"])
def test_r6_p1_8_reverse_fallback_audit_enforces_order_page_completeness(
    tmp_path: Path, monkeypatch, scaled: bool, side: Literal["LONG", "SHORT"], order_fault: str
):
    """P1-8: Reverse fallback audit carries order-page completeness and rejects None orders
    or a full 500-order truncated page before sizing or submitting on micro & scaled."""
    now = datetime(2026, 11, 30, 16, 5, tzinfo=UTC)
    sim = tiers._live_sim(session="RTH", start=now)
    sim.set_price("NVDA", "100")
    farm, lane = tiers._live_farm(tmp_path, sim)
    lane.broker_account_id = str(sim.get_account().id)
    lane.equity_verified_at = now.timestamp()
    lane.broker_account_id = str(sim.get_account().id)
    monkeypatch.setenv("TIER0_LIVE_MICRO_1SHARE_ENABLED", "true")
    monkeypatch.setenv(
        "TIER0_LIVE_DYNAMIC_CONFIDENCE_SIZING_ENABLED", "true" if scaled else "false"
    )
    doc, _, _ = tiers._scan_with_one_mover("RTH", side)
    (tmp_path / tiers._SCAN_MANIFEST).write_text(json.dumps(doc))
    (tmp_path / tiers._TCA_MANIFEST).write_text(json.dumps(tiers._MEASURED_TCA_RECEIPT))
    stamp = now.isoformat()
    rev = execution.PendingReverseCandidate(
        source_symbol="NVDA",
        source_side="SHORT" if side == "LONG" else "LONG",
        source_client_id="prior",
        reverse_symbol="NVDA",
        reverse_side=side,
        reverse_origin=(
            pf.CONFIDENCE_SCALED_LIVE_ORIGIN_PREFIX if scaled else pf.MICRO_LIVE_ORIGIN_PREFIX
        )
        + ("DIRECT_LONG_REVERSAL" if side == "LONG" else "DIRECT_SHORT_ETB"),
        fallback_inverse_symbol="NVDS",
        session="RTH",
        natr_pct=Decimal("0.015"),
        spread_bps=Decimal("2"),
        trigger_px=Decimal("100"),
        armed_at_utc=stamp,
        enqueued_at_utc=stamp,
        preferred_account=lane.account,
        paper_only=False,
        entry_authority="OPERATOR_CONFIRMED",
    )
    # Let call #1 (inventory refresh inside admit_pending_reverse_on_tick) succeed cleanly,
    # then inject None or a full 500-order page on call #2 (the reverse fallback coverage audit).
    real_get_orders = sim.get_orders
    order_read_calls = 0

    def fault_on_fallback_audit(req=None):
        nonlocal order_read_calls
        order_read_calls += 1
        if order_read_calls == 1:
            return real_get_orders(req)
        if order_fault == "none_orders":
            return None
        return [
            SimpleNamespace(id=f"ord-{i}", symbol="MSFT", side="sell", status="new")
            for i in range(500)
        ]

    monkeypatch.setattr(sim, "get_orders", fault_on_fallback_audit)
    sizing_called = False
    orig_sizing = execution.resolve_dynamic_confidence_sizing

    def track_sizing(*args, **kwargs):
        nonlocal sizing_called
        sizing_called = True
        return orig_sizing(*args, **kwargs)

    monkeypatch.setattr(execution, "resolve_dynamic_confidence_sizing", track_sizing)
    data = SimpleNamespace(
        get_stock_latest_quote=lambda _: {
            "NVDA": SimpleNamespace(bid_price=99.98, ask_price=100.02, timestamp=now)
        }
    )
    trade = SimpleNamespace(symbol="NVDA", price=100.0, size=100, timestamp=now)
    ok, reason = execution.admit_pending_reverse_on_tick(
        farm=farm,
        manifest_dir=tmp_path,
        data=data,
        trade=trade,
        feed=DataFeed.SIP,
        session="RTH",
        guards={},
        pending_reverses={"NVDA": rev},
        reentry_cooldowns={},
        now_utc=now,
        unprotected_shares_count=0,
    )
    assert (ok, reason) == (False, "UNPROTECTED_SHARES_PRESENT")
    assert sizing_called is False
    assert not sim.calls("submit_order")


@pytest.mark.parametrize("side", ["LONG", "SHORT"])
@pytest.mark.parametrize("variant", ["micro_direct", "scaled_direct", "micro_reverse"])
def test_r6_p1_9_disk_evidence_bound_to_broker_account_uuid_not_lane_name(
    tmp_path: Path, monkeypatch, side: Literal["LONG", "SHORT"], variant: str
):
    """P1-9: A fresh genuine zero manifest from broker account A under lane ALPACA_LIVE1 is
    rejected by distinct broker account B under the same lane name across all live variants."""
    now = datetime(2026, 11, 30, 16, 5, tzinfo=UTC)
    sim_a = tiers._live_sim(session="RTH", start=now)
    sim_b = tiers._live_sim(session="RTH", start=now)
    assert str(sim_a.get_account().id) != str(sim_b.get_account().id)
    sim_b.set_price("NVDA", "100")
    sim_b.set_price("AMD", "100")
    sim_b.open_position("AMD", 1, "100")  # Uncovered on Account B!
    dir_a = tmp_path / "acct_a"
    dir_b = tmp_path / "acct_b"
    dir_a.mkdir()
    dir_b.mkdir()
    farm_a, lane_a = tiers._live_farm(dir_a, sim_a)
    lane_a.broker_account_id = str(sim_a.get_account().id)
    cov_a = execution.build_lossless_coverage_record(
        farm_a,
        {},
        {"ALPACA_LIVE1": {}},
        session="RTH",
        now_utc=now,
        last_feed_trade={},
    )
    cov_a["complete"] = True
    assert cov_a["unprotected_shares_count"] == 0
    assert cov_a["broker_account_ids"]["ALPACA_LIVE1"] == str(sim_a.get_account().id)
    # Write Account A's fresh genuine zero manifest into Account B's manifest directory.
    (dir_b / "lossless_coverage_manifest.json").write_text(json.dumps(cov_a))
    farm_b, lane_b = tiers._live_farm(dir_b, sim_b)
    lane_b.equity_verified_at = now.timestamp()
    lane_b.broker_account_id = str(sim_b.get_account().id)
    scaled = variant == "scaled_direct"
    monkeypatch.setenv("TIER0_LIVE_MICRO_1SHARE_ENABLED", "true")
    monkeypatch.setenv(
        "TIER0_LIVE_DYNAMIC_CONFIDENCE_SIZING_ENABLED", "true" if scaled else "false"
    )
    if variant == "micro_reverse":
        doc, _, _ = tiers._scan_with_one_mover("RTH", side)
        (dir_b / tiers._SCAN_MANIFEST).write_text(json.dumps(doc))
        (dir_b / tiers._TCA_MANIFEST).write_text(json.dumps(tiers._MEASURED_TCA_RECEIPT))
        stamp = now.isoformat()
        rev = execution.PendingReverseCandidate(
            source_symbol="NVDA",
            source_side="SHORT" if side == "LONG" else "LONG",
            source_client_id="prior",
            reverse_symbol="NVDA",
            reverse_side=side,
            reverse_origin=pf.MICRO_LIVE_ORIGIN_PREFIX
            + ("DIRECT_LONG_REVERSAL" if side == "LONG" else "DIRECT_SHORT_ETB"),
            fallback_inverse_symbol="NVDS",
            session="RTH",
            natr_pct=Decimal("0.015"),
            spread_bps=Decimal("2"),
            trigger_px=Decimal("100"),
            armed_at_utc=stamp,
            enqueued_at_utc=stamp,
            preferred_account=lane_b.account,
            paper_only=False,
            entry_authority="OPERATOR_CONFIRMED",
        )
        data = SimpleNamespace(
            get_stock_latest_quote=lambda _: {
                "NVDA": SimpleNamespace(bid_price=99.98, ask_price=100.02, timestamp=now)
            }
        )
        trade = SimpleNamespace(symbol="NVDA", price=100.0, size=100, timestamp=now)
        ok, reason = execution.admit_pending_reverse_on_tick(
            farm=farm_b,
            manifest_dir=dir_b,
            data=data,
            trade=trade,
            feed=DataFeed.SIP,
            session="RTH",
            guards={},
            pending_reverses={"NVDA": rev},
            reentry_cooldowns={},
            now_utc=now,
            unprotected_shares_count=None,
        )
        assert (ok, reason) == (False, "UNPROTECTED_SHARES_PRESENT")
    else:
        origin = (
            pf.CONFIDENCE_SCALED_LIVE_ORIGIN_PREFIX if scaled else pf.MICRO_LIVE_ORIGIN_PREFIX
        ) + f"TREND_ALIGNED_{side}"
        res = lane_b.submit_guarded_entry(
            symbol="NVDA",
            side=side,
            ref_price=Decimal("100"),
            session="RTH",
            origin=origin,
            now_s=now.timestamp(),
            entry_authority="OPERATOR_CONFIRMED",
            max_qty=None if scaled else 1,
            confidence_risk_pct=Decimal("0.005") if scaled else None,
            confidence_notional_pct=Decimal("0.18") if scaled else None,
        )
        assert res is None
    assert not sim_b.calls("submit_order")


@pytest.mark.parametrize("scaled", [False, True], ids=["micro", "scaled"])
@pytest.mark.parametrize("side", ["LONG", "SHORT"])
def test_r6_p1_10_older_caller_supplied_zero_never_overrides_newer_verified_gap(
    tmp_path: Path, monkeypatch, scaled: bool, side: Literal["LONG", "SHORT"]
):
    """P1-10: An older caller-supplied 0-gap audit record can never override a newer verified
    coverage gap recorded on the same lane."""
    t1 = datetime(2026, 11, 30, 16, 5, 0, tzinfo=UTC)
    t2 = t1 + timedelta(seconds=1)
    sim = tiers._live_sim(session="RTH", start=t1)
    sim.set_price("NVDA", "100")
    sim.set_price("AMD", "100")
    farm, lane = tiers._live_farm(tmp_path, sim)
    lane.broker_account_id = str(sim.get_account().id)
    lane.equity_verified_at = t1.timestamp()
    monkeypatch.setenv("TIER0_LIVE_MICRO_1SHARE_ENABLED", "true")
    monkeypatch.setenv(
        "TIER0_LIVE_DYNAMIC_CONFIDENCE_SIZING_ENABLED", "true" if scaled else "false"
    )
    cov_zero_t1 = execution.build_lossless_coverage_record(
        farm, {}, tiers._broker_positions(sim), session="RTH", now_utc=t1, last_feed_trade={}
    )
    cov_zero_t1["complete"] = True
    assert cov_zero_t1["unprotected_shares_count"] == 0
    lane.record_verified_coverage_audit(cov_zero_t1)
    # Advance 1 second, open uncovered AMD, record actual gap=1 audit.
    sim.set_time(t2)
    sim.open_position("AMD", 1, "100")
    cov_gap_t2 = execution.build_lossless_coverage_record(
        farm, {}, tiers._broker_positions(sim), session="RTH", now_utc=t2, last_feed_trade={}
    )
    cov_gap_t2["complete"] = True
    assert cov_gap_t2["unprotected_shares_count"] == 1
    lane.record_verified_coverage_audit(cov_gap_t2)
    # Supplying the older T1 zero record to submit_guarded_entry MUST be rejected!
    origin = (
        pf.CONFIDENCE_SCALED_LIVE_ORIGIN_PREFIX if scaled else pf.MICRO_LIVE_ORIGIN_PREFIX
    ) + f"TREND_ALIGNED_{side}"
    res = lane.submit_guarded_entry(
        symbol="NVDA",
        side=side,
        ref_price=Decimal("100"),
        session="RTH",
        origin=origin,
        now_s=t2.timestamp(),
        entry_authority="OPERATOR_CONFIRMED",
        max_qty=None if scaled else 1,
        confidence_risk_pct=Decimal("0.005") if scaled else None,
        confidence_notional_pct=Decimal("0.18") if scaled else None,
        coverage_evidence=cov_zero_t1,
    )
    assert res is None
    assert not sim.calls("submit_order")


@pytest.mark.parametrize("scaled", [False, True], ids=["micro", "scaled"])
def test_r6_p2_1_inverse_entry_cost_check_applies_to_micro_and_confidence_scaled(
    tmp_path: Path, monkeypatch, scaled: bool
):
    """P2-1: Inverse-entry cost-input check (requiring annual_borrow_rate & prior_close)
    applies identically to BOTH micro and confidence-scaled stage prefixes."""
    now = datetime(2026, 11, 30, 16, 5, tzinfo=UTC)
    sim = tiers._live_sim(session="RTH", start=now)
    sim.set_price("NVDS", "100")
    farm, lane = tiers._live_farm(tmp_path, sim)
    lane.broker_account_id = str(sim.get_account().id)
    lane.equity_verified_at = now.timestamp()
    monkeypatch.setenv("TIER0_LIVE_MICRO_1SHARE_ENABLED", "true")
    monkeypatch.setenv(
        "TIER0_LIVE_DYNAMIC_CONFIDENCE_SIZING_ENABLED", "true" if scaled else "false"
    )
    cov_ok = execution.build_lossless_coverage_record(
        farm, {}, tiers._broker_positions(sim), session="RTH", now_utc=now, last_feed_trade={}
    )
    cov_ok["complete"] = True
    lane.record_verified_coverage_audit(cov_ok)
    origin = (
        pf.CONFIDENCE_SCALED_LIVE_ORIGIN_PREFIX if scaled else pf.MICRO_LIVE_ORIGIN_PREFIX
    ) + "INVERSE_HEDGE_NVDA_SHORT"
    res = lane.submit_guarded_entry(
        symbol="NVDS",
        side="LONG",
        ref_price=Decimal("100"),
        session="RTH",
        origin=origin,
        now_s=now.timestamp(),
        entry_authority="OPERATOR_CONFIRMED",
        max_qty=None if scaled else 1,
        confidence_risk_pct=Decimal("0.005") if scaled else None,
        confidence_notional_pct=Decimal("0.18") if scaled else None,
    )
    assert res is None
    assert not sim.calls("submit_order")


# ---------------------------------------------------------------------------
# Round-7 regression suite (P1-4, P1-5) — full LONG & SHORT parity
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("side", ["LONG", "SHORT"])
def test_r7_p1_4_cold_readers_reject_revoked_superseded_and_readonly_disk_evidence(
    tmp_path: Path, monkeypatch, side: Literal["LONG", "SHORT"]
):
    """P1-4: Cold/fresh lanes reject (a) explicitly supplied revoked zero (incl. micro reverse),
    (b) older zero when a 1s-newer gap exists on disk, and (c) prior zero on a read-only
    directory where both coverage and status writes are denied."""
    t1 = datetime(2026, 11, 30, 16, 5, 0, tzinfo=UTC)
    t2 = t1 + timedelta(seconds=1)
    monkeypatch.setenv("TIER0_LIVE_MICRO_1SHARE_ENABLED", "true")
    monkeypatch.setenv("TIER0_LIVE_DYNAMIC_CONFIDENCE_SIZING_ENABLED", "true")

    # (a) Revoked zero on status file -> cold lane rejects BOTH implicit & explicit + micro reverse.
    dir_a = tmp_path / "revoked"
    dir_a.mkdir()
    sim_a = tiers._live_sim(session="RTH", start=t1)
    sim_a.set_price("NVDA", "100")
    sim_a.set_price("AMD", "100")
    farm_a1, lane_a1 = tiers._live_farm(dir_a, sim_a)
    lane_a1.broker_account_id = str(sim_a.get_account().id)
    cov_zero_a = execution.build_lossless_coverage_record(
        farm_a1, {}, tiers._broker_positions(sim_a), session="RTH", now_utc=t1, last_feed_trade={}
    )
    cov_zero_a["complete"] = True
    (dir_a / "lossless_coverage_manifest.json").write_text(json.dumps(cov_zero_a))
    # Publish status revocation while old disk manifest stays present and AMD opens uncovered.
    sim_a.set_time(t2)
    sim_a.open_position("AMD", 1, "100")
    (dir_a / "paper_farm_execution_status.json").write_text(
        json.dumps(
            {
                "lossless_coverage": {
                    "complete": False,
                    "all_shares_protected": False,
                    "unprotected_shares_count": None,
                    "generated_at_utc": t2.isoformat(),
                    "revoked_audit_generation": cov_zero_a["audit_generation"],
                    "broker_account_ids": cov_zero_a["broker_account_ids"],
                }
            }
        )
    )
    # Build a cold coordinator/lane on dir_a (clear process epoch cache to test disk path).
    pf._LIVE_COVERAGE_EPOCHS.pop(str(sim_a.get_account().id), None)
    cold_farm_a, cold_lane_a = tiers._live_farm(dir_a, sim_a)
    cold_lane_a.broker_account_id = str(sim_a.get_account().id)
    cold_lane_a.equity_verified_at = t2.timestamp()
    assert cold_lane_a.verify_live_coverage_for_entry(now_s=t2.timestamp()) is not None
    assert (
        cold_lane_a.verify_live_coverage_for_entry(
            coverage_evidence=cov_zero_a, now_s=t2.timestamp()
        )
        is not None
    )
    doc, _, _ = tiers._scan_with_one_mover("RTH", side)
    (dir_a / tiers._SCAN_MANIFEST).write_text(json.dumps(doc))
    (dir_a / tiers._TCA_MANIFEST).write_text(json.dumps(tiers._MEASURED_TCA_RECEIPT))
    stamp_a = t2.isoformat()
    rev_a = execution.PendingReverseCandidate(
        source_symbol="NVDA",
        source_side="SHORT" if side == "LONG" else "LONG",
        source_client_id="prior",
        reverse_symbol="NVDA",
        reverse_side=side,
        reverse_origin=pf.MICRO_LIVE_ORIGIN_PREFIX
        + ("DIRECT_LONG_REVERSAL" if side == "LONG" else "DIRECT_SHORT_ETB"),
        fallback_inverse_symbol="NVDS",
        session="RTH",
        natr_pct=Decimal("0.015"),
        spread_bps=Decimal("2"),
        trigger_px=Decimal("100"),
        armed_at_utc=stamp_a,
        enqueued_at_utc=stamp_a,
        preferred_account=cold_lane_a.account,
        paper_only=False,
        entry_authority="OPERATOR_CONFIRMED",
    )
    data_a = SimpleNamespace(
        get_stock_latest_quote=lambda _: {
            "NVDA": SimpleNamespace(bid_price=99.98, ask_price=100.02, timestamp=t2)
        }
    )
    ok_rev, reason_rev = execution.admit_pending_reverse_on_tick(
        farm=cold_farm_a,
        manifest_dir=dir_a,
        data=data_a,
        trade=SimpleNamespace(symbol="NVDA", price=100.0, size=100, timestamp=t2),
        feed=DataFeed.SIP,
        session="RTH",
        guards={},
        pending_reverses={"NVDA": rev_a},
        reentry_cooldowns={},
        now_utc=t2,
        unprotected_shares_count=None,
    )
    assert (ok_rev, reason_rev) == (False, "UNPROTECTED_SHARES_PRESENT")
    assert not sim_a.calls("submit_order")

    # (b) Cold direct micro & scaled entry with explicit older zero while 1s-newer gap is on disk.
    dir_b = tmp_path / "newer_gap_disk"
    dir_b.mkdir()
    sim_b = tiers._live_sim(session="RTH", start=t1)
    sim_b.set_price("NVDA", "100")
    sim_b.set_price("AMD", "100")
    farm_b1, lane_b1 = tiers._live_farm(dir_b, sim_b)
    lane_b1.broker_account_id = str(sim_b.get_account().id)
    cov_zero_b = execution.build_lossless_coverage_record(
        farm_b1, {}, tiers._broker_positions(sim_b), session="RTH", now_utc=t1, last_feed_trade={}
    )
    cov_zero_b["complete"] = True
    sim_b.set_time(t2)
    sim_b.open_position("AMD", 1, "100")
    cov_gap_b = execution.build_lossless_coverage_record(
        farm_b1, {}, tiers._broker_positions(sim_b), session="RTH", now_utc=t2, last_feed_trade={}
    )
    cov_gap_b["complete"] = True
    assert cov_gap_b["unprotected_shares_count"] == 1
    (dir_b / "lossless_coverage_manifest.json").write_text(json.dumps(cov_gap_b))
    pf._LIVE_COVERAGE_EPOCHS.pop(str(sim_b.get_account().id), None)
    _cold_farm_b, cold_lane_b = tiers._live_farm(dir_b, sim_b)
    cold_lane_b.broker_account_id = str(sim_b.get_account().id)
    cold_lane_b.equity_verified_at = t2.timestamp()
    for scaled in (False, True):
        origin_b = (
            pf.CONFIDENCE_SCALED_LIVE_ORIGIN_PREFIX if scaled else pf.MICRO_LIVE_ORIGIN_PREFIX
        ) + f"TREND_ALIGNED_{side}"
        res_b = cold_lane_b.submit_guarded_entry(
            symbol="NVDA",
            side=side,
            ref_price=Decimal("100"),
            session="RTH",
            origin=origin_b,
            now_s=t2.timestamp(),
            entry_authority="OPERATOR_CONFIRMED",
            max_qty=None if scaled else 1,
            confidence_risk_pct=Decimal("0.005") if scaled else None,
            confidence_notional_pct=Decimal("0.18") if scaled else None,
            coverage_evidence=cov_zero_b,
        )
        assert res_b is None
    assert not sim_b.calls("submit_order")

    # (c) Actual read-only directory denying BOTH coverage and status writes -> cold reader holds!
    dir_c = tmp_path / "readonly_dir"
    dir_c.mkdir()
    sim_c = tiers._live_sim(session="RTH", start=t1)
    sim_c.set_price("NVDA", "100")
    farm_c1, lane_c1 = tiers._live_farm(dir_c, sim_c)
    lane_c1.broker_account_id = str(sim_c.get_account().id)
    cov_zero_c = execution.build_lossless_coverage_record(
        farm_c1, {}, tiers._broker_positions(sim_c), session="RTH", now_utc=t1, last_feed_trade={}
    )
    cov_zero_c["complete"] = True
    (dir_c / "lossless_coverage_manifest.json").write_text(json.dumps(cov_zero_c))
    dir_c.chmod(0o555)
    try:
        # Simulate both same-process invalidation AND cross-process cold verification.
        lane_c1.record_verified_coverage_audit(
            None,
            invalid_reason="COVERAGE_AUDIT_EXCEPTION:MANIFEST_REVOCATION_FAILED",
            now_utc=t2,
            revoked_generation=cov_zero_c["audit_generation"],
        )
        _cold_farm_c, cold_lane_c = tiers._live_farm(dir_c, sim_c)
        cold_lane_c.broker_account_id = str(sim_c.get_account().id)
        cold_lane_c.equity_verified_at = t2.timestamp()
        assert cold_lane_c.verify_live_coverage_for_entry(now_s=t2.timestamp()) is not None
        # Even after clearing process epoch state (fresh process), read-only dir holds!
        pf._LIVE_COVERAGE_EPOCHS.pop(str(sim_c.get_account().id), None)
        _cold_farm_c2, cold_lane_c2 = tiers._live_farm(dir_c, sim_c)
        cold_lane_c2.broker_account_id = str(sim_c.get_account().id)
        cold_lane_c2.equity_verified_at = t2.timestamp()
        assert cold_lane_c2.verify_live_coverage_for_entry(now_s=t2.timestamp()) is not None
    finally:
        dir_c.chmod(0o755)


@pytest.mark.parametrize("scaled", [False, True], ids=["micro", "scaled"])
@pytest.mark.parametrize("side", ["LONG", "SHORT"])
def test_r7_p1_5_equal_timestamp_zero_redelivery_never_reopens_lane_with_gap(
    tmp_path: Path, monkeypatch, scaled: bool, side: Literal["LONG", "SHORT"]
):
    """P1-5: Recording zero G1, then gap=1 G2 at the SAME timestamp, then redelivering G1
    rejects G1 on ingestion and keeps direct micro/scaled entries blocked."""
    t1 = datetime(2026, 11, 30, 16, 5, 0, tzinfo=UTC)
    sim = tiers._live_sim(session="RTH", start=t1)
    sim.set_price("NVDA", "100")
    sim.set_price("AMD", "100")
    farm, lane = tiers._live_farm(tmp_path, sim)
    lane.broker_account_id = str(sim.get_account().id)
    lane.equity_verified_at = t1.timestamp()
    monkeypatch.setenv("TIER0_LIVE_MICRO_1SHARE_ENABLED", "true")
    monkeypatch.setenv(
        "TIER0_LIVE_DYNAMIC_CONFIDENCE_SIZING_ENABLED", "true" if scaled else "false"
    )
    cov_zero = execution.build_lossless_coverage_record(
        farm, {}, tiers._broker_positions(sim), session="RTH", now_utc=t1, last_feed_trade={}
    )
    cov_zero["complete"] = True
    assert cov_zero["unprotected_shares_count"] == 0
    lane.record_verified_coverage_audit(cov_zero)

    # Same timestamp: open uncovered AMD and record gap=1.
    sim.open_position("AMD", 1, "100")
    cov_gap = execution.build_lossless_coverage_record(
        farm, {}, tiers._broker_positions(sim), session="RTH", now_utc=t1, last_feed_trade={}
    )
    cov_gap["complete"] = True
    assert cov_gap["unprotected_shares_count"] == 1
    assert cov_gap["audit_generation"] != cov_zero["audit_generation"]
    lane.record_verified_coverage_audit(cov_gap)

    # Redeliver original equal-timestamp zero -> MUST NOT overwrite gap or reopen lane!
    lane.record_verified_coverage_audit(cov_zero)
    assert lane.verified_coverage_audit is not None
    assert lane.verified_coverage_audit["unprotected_shares_count"] == 1
    assert lane.verify_live_coverage_for_entry(now_s=t1.timestamp()) is not None
    assert (
        lane.verify_live_coverage_for_entry(coverage_evidence=cov_zero, now_s=t1.timestamp())
        is not None
    )
    origin = (
        pf.CONFIDENCE_SCALED_LIVE_ORIGIN_PREFIX if scaled else pf.MICRO_LIVE_ORIGIN_PREFIX
    ) + f"TREND_ALIGNED_{side}"
    res = lane.submit_guarded_entry(
        symbol="NVDA",
        side=side,
        ref_price=Decimal("100"),
        session="RTH",
        origin=origin,
        now_s=t1.timestamp(),
        entry_authority="OPERATOR_CONFIRMED",
        max_qty=None if scaled else 1,
        confidence_risk_pct=Decimal("0.005") if scaled else None,
        confidence_notional_pct=Decimal("0.18") if scaled else None,
    )
    assert res is None
    assert not sim.calls("submit_order")


@pytest.mark.parametrize("side", ["LONG", "SHORT"])
def test_r8_p1_4_cold_verifier_rejects_stale_zero_after_mode_0555_failure_and_recovery(
    tmp_path: Path, monkeypatch, side: Literal["LONG", "SHORT"]
):
    """R8 P1-4: Cold verifier rejects both implicit and explicit stale zero while manifest_dir
    is mode-0555 AND after chmod 0755 recovery without a new audit while AMD is uncovered."""
    import os

    t1 = datetime(2026, 11, 30, 16, 5, 0, tzinfo=UTC)
    t2 = t1 + timedelta(seconds=10)
    sim = tiers._live_sim(session="RTH", start=t1)
    sim.set_price("NVDA", "100")
    sim.set_price("AMD", "100")
    dir_m = tmp_path / "ro_recover"
    dir_m.mkdir()
    farm, lane = tiers._live_farm(dir_m, sim)
    acct_uid = str(sim.get_account().id)
    lane.broker_account_id = acct_uid
    monkeypatch.setenv("TIER0_LIVE_MICRO_1SHARE_ENABLED", "true")

    cov_zero = execution.build_lossless_coverage_record(
        farm, {}, tiers._broker_positions(sim), session="RTH", now_utc=t1, last_feed_trade={}
    )
    cov_zero["complete"] = True
    assert cov_zero["unprotected_shares_count"] == 0
    (dir_m / "lossless_coverage_manifest.json").write_text(json.dumps(cov_zero))

    # Uncovered AMD share opens; directory becomes mode-0555 so publication & unlink fail.
    sim.open_position("AMD", 1, "100")
    sim.advance(10.0)
    os.chmod(dir_m, 0o500)
    try:
        # Fresh cold interpreter state: clear process epoch & build fresh lane.
        pf._LIVE_COVERAGE_EPOCHS.pop(acct_uid, None)
        _, cold_ro = tiers._live_farm(dir_m, sim)
        cold_ro.broker_account_id = acct_uid
        cold_ro.equity_verified_at = t2.timestamp()
        assert cold_ro.verify_live_coverage_for_entry(now_s=t2.timestamp()) is not None
        assert (
            cold_ro.verify_live_coverage_for_entry(coverage_evidence=cov_zero, now_s=t2.timestamp())
            is not None
        )
    finally:
        os.chmod(dir_m, 0o700)

    # Write access returns WITHOUT a new audit: cold verifier MUST STILL reject stale disk &
    # explicit zero because broker independently holds an uncovered AMD share!
    pf._LIVE_COVERAGE_EPOCHS.pop(acct_uid, None)
    _, cold_rw = tiers._live_farm(dir_m, sim)
    cold_rw.broker_account_id = acct_uid
    cold_rw.equity_verified_at = t2.timestamp()
    assert (
        cold_rw.verify_live_coverage_for_entry(now_s=t2.timestamp()) == "UNPROTECTED_SHARES_PRESENT"
    )
    assert (
        cold_rw.verify_live_coverage_for_entry(coverage_evidence=cov_zero, now_s=t2.timestamp())
        == "UNPROTECTED_SHARES_PRESENT"
    )
    res = cold_rw.submit_guarded_entry(
        symbol="NVDA",
        side=side,
        ref_price=Decimal("100"),
        session="RTH",
        origin=f"{pf.MICRO_LIVE_ORIGIN_PREFIX}TREND_ALIGNED_{side}",
        now_s=t2.timestamp(),
        entry_authority="OPERATOR_CONFIRMED",
        max_qty=1,
    )
    assert res is None
    assert not sim.calls("submit_order")


@pytest.mark.parametrize("side", ["LONG", "SHORT"])
def test_r8_p1_5_unreadable_status_file_carrying_gap_holds_cold_verifier(
    tmp_path: Path, monkeypatch, side: Literal["LONG", "SHORT"]
):
    """R8 P1-5: Unreadable newer paper_farm_execution_status.json carrying a gap returns a
    fail-closed coverage hold on cold verifier instead of swallowing the read error."""
    import os

    t1 = datetime(2026, 11, 30, 16, 5, 0, tzinfo=UTC)
    t2 = t1 + timedelta(seconds=1)
    sim = tiers._live_sim(session="RTH", start=t1)
    sim.set_price("NVDA", "100")
    sim.set_price("AMD", "100")
    dir_s = tmp_path / "unreadable_status"
    dir_s.mkdir()
    farm, lane = tiers._live_farm(dir_s, sim)
    acct_uid = str(sim.get_account().id)
    lane.broker_account_id = acct_uid
    monkeypatch.setenv("TIER0_LIVE_MICRO_1SHARE_ENABLED", "true")

    cov_zero = execution.build_lossless_coverage_record(
        farm, {}, tiers._broker_positions(sim), session="RTH", now_utc=t1, last_feed_trade={}
    )
    cov_zero["complete"] = True
    (dir_s / "lossless_coverage_manifest.json").write_text(json.dumps(cov_zero))

    # Write a 1-second-newer status document carrying a verified gap and deny read access.
    cov_gap = dict(cov_zero)
    cov_gap["audit_generation"] = "gap-gen-p1-5"
    cov_gap["generated_at_utc"] = t2.isoformat()
    cov_gap["unprotected_shares_count"] = 1
    status_path = dir_s / "paper_farm_execution_status.json"
    status_path.write_text(json.dumps({"lossless_coverage": cov_gap}))
    os.chmod(status_path, 0o000)
    try:
        pf._LIVE_COVERAGE_EPOCHS.pop(acct_uid, None)
        _, cold = tiers._live_farm(dir_s, sim)
        cold.broker_account_id = acct_uid
        cold.equity_verified_at = t2.timestamp()
        assert (
            cold.verify_live_coverage_for_entry(now_s=t2.timestamp())
            == "COVERAGE_STATUS_UNREADABLE"
        )
        assert (
            cold.verify_live_coverage_for_entry(coverage_evidence=cov_zero, now_s=t2.timestamp())
            == "COVERAGE_STATUS_UNREADABLE"
        )
        res = cold.submit_guarded_entry(
            symbol="NVDA",
            side=side,
            ref_price=Decimal("100"),
            session="RTH",
            origin=f"{pf.MICRO_LIVE_ORIGIN_PREFIX}TREND_ALIGNED_{side}",
            now_s=t2.timestamp(),
            entry_authority="OPERATOR_CONFIRMED",
            max_qty=1,
        )
        assert res is None
        assert not sim.calls("submit_order")
    finally:
        os.chmod(status_path, 0o644)


@pytest.mark.parametrize("scaled", [False, True])
@pytest.mark.parametrize("side", ["LONG", "SHORT"])
def test_r8_p1_6_distinct_equal_timestamp_zero_b_never_reopens_after_gap(
    tmp_path: Path, monkeypatch, scaled: bool, side: Literal["LONG", "SHORT"]
):
    """R8 P1-6: Delivering zero A, then gap=1, then distinct equal-timestamp zero B captured
    before the gap MUST keep all 4/4 micro/scaled x LONG/SHORT entries blocked."""
    t1 = datetime(2026, 11, 30, 16, 5, 0, tzinfo=UTC)
    sim = tiers._live_sim(session="RTH", start=t1)
    sim.set_price("NVDA", "100")
    sim.set_price("AMD", "100")
    farm, lane = tiers._live_farm(tmp_path, sim)
    acct_uid = str(sim.get_account().id)
    lane.broker_account_id = acct_uid
    lane.equity_verified_at = t1.timestamp()
    monkeypatch.setenv("TIER0_LIVE_MICRO_1SHARE_ENABLED", "true")
    monkeypatch.setenv(
        "TIER0_LIVE_DYNAMIC_CONFIDENCE_SIZING_ENABLED", "true" if scaled else "false"
    )

    # Capture TWO distinct genuine zero audits at t1 BEFORE the gap.
    zero_a = execution.build_lossless_coverage_record(
        farm, {}, tiers._broker_positions(sim), session="RTH", now_utc=t1, last_feed_trade={}
    )
    zero_a["complete"] = True
    zero_b = execution.build_lossless_coverage_record(
        farm, {}, tiers._broker_positions(sim), session="RTH", now_utc=t1, last_feed_trade={}
    )
    zero_b["complete"] = True
    assert zero_a["audit_generation"] != zero_b["audit_generation"]

    # Open uncovered AMD share and build gap=1 at the SAME timestamp t1.
    sim.open_position("AMD", 1, "100")
    gap_1 = execution.build_lossless_coverage_record(
        farm, {}, tiers._broker_positions(sim), session="RTH", now_utc=t1, last_feed_trade={}
    )
    gap_1["complete"] = True
    assert gap_1["unprotected_shares_count"] == 1

    # Deliver zero A -> gap=1 -> previously undelivered zero B (and also a seq-less zero).
    lane.record_verified_coverage_audit(zero_a)
    lane.record_verified_coverage_audit(gap_1)
    lane.record_verified_coverage_audit(zero_b)
    zero_no_seq = {k: v for k, v in zero_b.items() if k not in ("audit_seq", "audit_origin_id")}
    zero_no_seq["audit_generation"] = "distinct-zero-no-seq"
    lane.record_verified_coverage_audit(zero_no_seq)

    assert lane.verified_coverage_audit is not None
    assert lane.verified_coverage_audit["unprotected_shares_count"] == 1
    assert lane.verify_live_coverage_for_entry(now_s=t1.timestamp()) is not None
    assert (
        lane.verify_live_coverage_for_entry(coverage_evidence=zero_b, now_s=t1.timestamp())
        is not None
    )
    assert (
        lane.verify_live_coverage_for_entry(coverage_evidence=zero_no_seq, now_s=t1.timestamp())
        is not None
    )
    origin = (
        pf.CONFIDENCE_SCALED_LIVE_ORIGIN_PREFIX if scaled else pf.MICRO_LIVE_ORIGIN_PREFIX
    ) + f"TREND_ALIGNED_{side}"
    res = lane.submit_guarded_entry(
        symbol="NVDA",
        side=side,
        ref_price=Decimal("100"),
        session="RTH",
        origin=origin,
        now_s=t1.timestamp(),
        entry_authority="OPERATOR_CONFIRMED",
        max_qty=None if scaled else 1,
        confidence_risk_pct=Decimal("0.005") if scaled else None,
        confidence_notional_pct=Decimal("0.18") if scaled else None,
    )
    assert res is None
    assert not sim.calls("submit_order")

    # Authoritative recovery built strictly after gap_1 clears the hold cleanly.
    sim.open_position("AMD", -1, "100")
    recovery = execution.build_lossless_coverage_record(
        farm, {}, tiers._broker_positions(sim), session="RTH", now_utc=t1, last_feed_trade={}
    )
    recovery["complete"] = True
    lane.record_verified_coverage_audit(recovery)
    assert lane.verify_live_coverage_for_entry(now_s=t1.timestamp()) is None


def test_r8_p2_1_superseded_audit_generation_retention_bounded_with_watermark(tmp_path: Path):
    """R8 P2-1: Recording 4,097 five-second generations keeps superseded generation ID maps
    strictly bounded while the monotonic watermark continues rejecting evicted older records."""
    t0 = datetime(2026, 11, 30, 16, 0, 0, tzinfo=UTC)
    sim = tiers._live_sim(session="RTH", start=t0)
    farm, lane = tiers._live_farm(tmp_path, sim)
    acct_uid = str(sim.get_account().id)
    lane.broker_account_id = acct_uid
    pf._LIVE_COVERAGE_EPOCHS.pop(acct_uid, None)

    base = execution.build_lossless_coverage_record(
        farm, {}, tiers._broker_positions(sim), session="RTH", now_utc=t0, last_feed_trade={}
    )
    base["complete"] = True
    first_rec = dict(base)
    first_rec["audit_generation"] = "gen-0"
    first_rec["generated_at_utc"] = t0.isoformat()
    first_rec["audit_seq"] = 1
    lane.record_verified_coverage_audit(first_rec)

    last_dt = t0
    for idx in range(1, 4097):
        dt_i = t0 + timedelta(seconds=5 * idx)
        rec_i = dict(base)
        rec_i["audit_generation"] = f"gen-{idx}"
        rec_i["generated_at_utc"] = dt_i.isoformat()
        rec_i["audit_seq"] = idx + 1
        lane.record_verified_coverage_audit(rec_i)
        last_dt = dt_i

    epoch = pf._LIVE_COVERAGE_EPOCHS[acct_uid]
    assert len(lane._coverage_superseded_generations) <= 64
    assert len(epoch.superseded_generations) <= 64
    # Evicted older generation is STILL rejected by monotonic watermark and freshness.
    lane.record_verified_coverage_audit(first_rec)
    assert lane._coverage_current_generation == "gen-4096"
    assert (
        lane.verify_live_coverage_for_entry(coverage_evidence=first_rec, now_s=last_dt.timestamp())
        is not None
    )
    assert lane.verify_live_coverage_for_entry(now_s=last_dt.timestamp()) is None


@pytest.mark.parametrize("side", ["LONG", "SHORT"])
@pytest.mark.parametrize(
    "case",
    ["distant_exit_limit", "held_stop", "duplicate_stop", "after_hours_dormant_gtc"],
)
def test_r9_p1_4_cold_coverage_matches_canonical_audit_on_unusable_orders_and_offhours(
    tmp_path: Path, monkeypatch, side: Literal["LONG", "SHORT"], case: str
):
    """R9 P1-4: Cold broker coverage rejects distant exit- limits, HELD stops, duplicate stop
    representations, and dormant after-hours GTC stops, matching canonical gap=1."""
    from alpaca.trading.enums import OrderSide, OrderStatus, OrderType, TimeInForce
    from alpaca.trading.requests import LimitOrderRequest, StopOrderRequest

    is_ah = case == "after_hours_dormant_gtc"
    t1 = (
        datetime(2026, 11, 30, 21, 5, 0, tzinfo=UTC)
        if is_ah
        else datetime(2026, 11, 30, 16, 5, 0, tzinfo=UTC)
    )
    sess = "AFTER_HOURS" if is_ah else "RTH"
    sim = tiers._live_sim(session=sess, start=t1, auto_fill=False)
    sim.set_price("NVDA", "100")
    sim.set_price("AMD", "100")
    farm, lane = tiers._live_farm(tmp_path, sim)
    acct_uid = str(sim.get_account().id)
    lane.broker_account_id = acct_uid
    monkeypatch.setenv("TIER0_LIVE_MICRO_1SHARE_ENABLED", "true")

    # Capture an old genuine zero BEFORE AMD opens.
    cov_zero = execution.build_lossless_coverage_record(
        farm, {}, tiers._broker_positions(sim), session=sess, now_utc=t1, last_feed_trade={}
    )
    cov_zero["complete"] = True
    (tmp_path / "lossless_coverage_manifest.json").write_text(json.dumps(cov_zero))

    amd_qty = 2 if case == "duplicate_stop" else 1
    sim.open_position("AMD", amd_qty if side == "LONG" else -amd_qty, "100")
    exit_side = OrderSide.SELL if side == "LONG" else OrderSide.BUY

    if case == "distant_exit_limit":
        sim.submit_order(
            LimitOrderRequest(
                symbol="AMD",
                qty=1,
                side=exit_side,
                time_in_force=TimeInForce.DAY,
                limit_price=150.0 if side == "LONG" else 50.0,
                client_order_id="exit-distant-limit",
            )
        )
    elif case == "held_stop":
        fake_held = SimpleNamespace(
            id="held-stop-1",
            client_order_id="stop-held-1",
            symbol="AMD",
            side=exit_side,
            type=OrderType.STOP,
            time_in_force=TimeInForce.GTC,
            status=OrderStatus.HELD,
            qty="1",
            filled_qty="0",
            stop_price="98.5" if side == "LONG" else "101.5",
            legs=[],
        )
        monkeypatch.setattr(sim, "get_orders", lambda *_a, **_kw: [fake_held])
    elif case == "duplicate_stop":
        one_stop = sim.submit_order(
            StopOrderRequest(
                symbol="AMD",
                qty=1,
                side=exit_side,
                time_in_force=TimeInForce.GTC,
                stop_price=98.5 if side == "LONG" else 101.5,
                client_order_id="stop-dup-1",
            )
        )
        orig_get_orders = sim.get_orders

        def dup_orders(req=None):
            base_orders = orig_get_orders(req)
            return [*base_orders, one_stop]

        monkeypatch.setattr(sim, "get_orders", dup_orders)
    elif case == "after_hours_dormant_gtc":
        sim.submit_order(
            StopOrderRequest(
                symbol="AMD",
                qty=1,
                side=exit_side,
                time_in_force=TimeInForce.GTC,
                stop_price=98.5 if side == "LONG" else 101.5,
                client_order_id="stop-ah-dormant",
            )
        )

    # Canonical audit sees gap >= 1, and cold verifier MUST agree and block micro entry!
    canon = execution.build_lossless_coverage_record(
        farm, {}, tiers._broker_positions(sim), session=sess, now_utc=t1, last_feed_trade={}
    )
    assert canon["unprotected_shares_count"] >= 1

    pf._LIVE_COVERAGE_EPOCHS.pop(acct_uid, None)
    _, cold = tiers._live_farm(tmp_path, sim)
    cold.broker_account_id = acct_uid
    cold.equity_verified_at = t1.timestamp()
    assert (
        cold.verify_live_coverage_for_entry(
            coverage_evidence=cov_zero, now_s=t1.timestamp(), session=sess
        )
        == "UNPROTECTED_SHARES_PRESENT"
    )
    sim.reset_call_log()
    res = cold.submit_guarded_entry(
        symbol="NVDA",
        side=side,
        ref_price=Decimal("100"),
        session=sess,
        origin=f"{pf.MICRO_LIVE_ORIGIN_PREFIX}TREND_ALIGNED_{side}",
        now_s=t1.timestamp(),
        entry_authority="OPERATOR_CONFIRMED",
        max_qty=1,
    )
    assert res is None
    assert not sim.calls("submit_order")


@pytest.mark.parametrize("scaled", [False, True])
@pytest.mark.parametrize("side", ["LONG", "SHORT"])
def test_r9_p1_5_delayed_older_gap_never_rewinds_last_gap_sequence(
    tmp_path: Path, monkeypatch, scaled: bool, side: Literal["LONG", "SHORT"]
):
    """R9 P1-5: Delivering A(zero)->G2(gap)->G1(older gap)->B(pre-G2 zero) at one timestamp
    MUST NOT rewind last_gap_seq to G1 and MUST keep 4/4 micro/scaled x LONG/SHORT blocked."""
    t1 = datetime(2026, 11, 30, 16, 5, 0, tzinfo=UTC)
    sim = tiers._live_sim(session="RTH", start=t1)
    sim.set_price("NVDA", "100")
    sim.set_price("AMD", "100")
    farm, lane = tiers._live_farm(tmp_path, sim)
    acct_uid = str(sim.get_account().id)
    lane.broker_account_id = acct_uid
    lane.equity_verified_at = t1.timestamp()
    pf._LIVE_COVERAGE_EPOCHS.pop(acct_uid, None)
    monkeypatch.setenv("TIER0_LIVE_MICRO_1SHARE_ENABLED", "true")
    monkeypatch.setenv(
        "TIER0_LIVE_DYNAMIC_CONFIDENCE_SIZING_ENABLED", "true" if scaled else "false"
    )

    zero_a = execution.build_lossless_coverage_record(
        farm, {}, tiers._broker_positions(sim), session="RTH", now_utc=t1, last_feed_trade={}
    )
    zero_a["complete"] = True
    sim.open_position("AMD", 1, "100")
    gap_g1 = execution.build_lossless_coverage_record(
        farm, {}, tiers._broker_positions(sim), session="RTH", now_utc=t1, last_feed_trade={}
    )
    gap_g1["complete"] = True
    sim.open_position("AMD", -1, "100")
    zero_b = execution.build_lossless_coverage_record(
        farm, {}, tiers._broker_positions(sim), session="RTH", now_utc=t1, last_feed_trade={}
    )
    zero_b["complete"] = True
    sim.open_position("AMD", 1, "100")
    gap_g2 = execution.build_lossless_coverage_record(
        farm, {}, tiers._broker_positions(sim), session="RTH", now_utc=t1, last_feed_trade={}
    )
    gap_g2["complete"] = True

    assert zero_a["audit_seq"] < gap_g1["audit_seq"] < zero_b["audit_seq"] < gap_g2["audit_seq"]

    lane.record_verified_coverage_audit(zero_a)
    lane.record_verified_coverage_audit(gap_g2)
    lane.record_verified_coverage_audit(gap_g1)
    assert lane._coverage_last_gap_seq == gap_g2["audit_seq"]
    assert pf._LIVE_COVERAGE_EPOCHS[acct_uid].last_gap_seq == gap_g2["audit_seq"]

    lane.record_verified_coverage_audit(zero_b)
    assert lane.verified_coverage_audit is not None
    assert lane.verified_coverage_audit["unprotected_shares_count"] == 1
    assert lane.verify_live_coverage_for_entry(now_s=t1.timestamp()) is not None
    assert (
        lane.verify_live_coverage_for_entry(coverage_evidence=zero_b, now_s=t1.timestamp())
        is not None
    )
    origin = (
        pf.CONFIDENCE_SCALED_LIVE_ORIGIN_PREFIX if scaled else pf.MICRO_LIVE_ORIGIN_PREFIX
    ) + f"TREND_ALIGNED_{side}"
    res = lane.submit_guarded_entry(
        symbol="NVDA",
        side=side,
        ref_price=Decimal("100"),
        session="RTH",
        origin=origin,
        now_s=t1.timestamp(),
        entry_authority="OPERATOR_CONFIRMED",
        max_qty=None if scaled else 1,
        confidence_risk_pct=Decimal("0.005") if scaled else None,
        confidence_notional_pct=Decimal("0.18") if scaled else None,
    )
    assert res is None
    assert not sim.calls("submit_order")


@pytest.mark.parametrize("scaled", [False, True])
@pytest.mark.parametrize("side", ["LONG", "SHORT"])
def test_r9_p1_6_overlapping_and_stale_snapshot_zero_audit_never_clears_gap(
    tmp_path: Path, monkeypatch, scaled: bool, side: Literal["LONG", "SHORT"]
):
    """R9 P1-6: Both an overlapping zero audit paused during open-order read AND a stale
    pre-gap position snapshot MUST NOT obtain a higher sequence or clear a verified gap."""
    t1 = datetime(2026, 11, 30, 16, 5, 0, tzinfo=UTC)
    sim = tiers._live_sim(session="RTH", start=t1)
    sim.set_price("NVDA", "100")
    sim.set_price("AMD", "100")
    farm, lane = tiers._live_farm(tmp_path, sim)
    acct_uid = str(sim.get_account().id)
    lane.broker_account_id = acct_uid
    lane.equity_verified_at = t1.timestamp()
    pf._LIVE_COVERAGE_EPOCHS.pop(acct_uid, None)
    monkeypatch.setenv("TIER0_LIVE_MICRO_1SHARE_ENABLED", "true")
    monkeypatch.setenv(
        "TIER0_LIVE_DYNAMIC_CONFIDENCE_SIZING_ENABLED", "true" if scaled else "false"
    )

    # Case A: Pause older zero audit during open-order read, open uncovered AMD, finish gap audit.
    stale_pre_gap_positions = tiers._broker_positions(sim)
    gap_holder: list[dict[str, object]] = []
    orig_read_orders = execution._read_open_order_book
    paused_once = False

    def interleave_gap_during_order_read(broker_arg):
        nonlocal paused_once
        if not paused_once:
            paused_once = True
            sim.open_position("AMD", 1, "100")
            gap_rec = execution.build_lossless_coverage_record(
                farm,
                {},
                tiers._broker_positions(sim),
                session="RTH",
                now_utc=t1,
                last_feed_trade={},
                open_orders={lane.account: []},
            )
            gap_rec["complete"] = True
            gap_holder.append(gap_rec)
            lane.record_verified_coverage_audit(gap_rec)
        return orig_read_orders(broker_arg)

    monkeypatch.setattr(execution, "_read_open_order_book", interleave_gap_during_order_read)
    overlapped_zero = execution.build_lossless_coverage_record(
        farm, {}, stale_pre_gap_positions, session="RTH", now_utc=t1, last_feed_trade={}
    )
    overlapped_zero["complete"] = True
    monkeypatch.setattr(execution, "_read_open_order_book", orig_read_orders)

    assert len(gap_holder) == 1
    assert overlapped_zero["audit_overlapped"] is True
    assert overlapped_zero["audit_seq"] is None
    lane.record_verified_coverage_audit(overlapped_zero)
    assert lane.verified_coverage_audit is not None
    assert lane.verified_coverage_audit["unprotected_shares_count"] == 1

    # Case B: Non-overlapping audit built later from stale_pre_gap_positions while AMD still open.
    stale_snap_zero = execution.build_lossless_coverage_record(
        farm,
        {},
        stale_pre_gap_positions,
        session="RTH",
        now_utc=t1,
        last_feed_trade={},
        open_orders={lane.account: []},
    )
    stale_snap_zero["complete"] = True
    lane.record_verified_coverage_audit(stale_snap_zero)
    assert lane.verified_coverage_audit["unprotected_shares_count"] == 1
    assert lane.verify_live_coverage_for_entry(now_s=t1.timestamp()) is not None

    origin = (
        pf.CONFIDENCE_SCALED_LIVE_ORIGIN_PREFIX if scaled else pf.MICRO_LIVE_ORIGIN_PREFIX
    ) + f"TREND_ALIGNED_{side}"
    res = lane.submit_guarded_entry(
        symbol="NVDA",
        side=side,
        ref_price=Decimal("100"),
        session="RTH",
        origin=origin,
        now_s=t1.timestamp(),
        entry_authority="OPERATOR_CONFIRMED",
        max_qty=None if scaled else 1,
        confidence_risk_pct=Decimal("0.005") if scaled else None,
        confidence_notional_pct=Decimal("0.18") if scaled else None,
    )
    assert res is None
    assert not sim.calls("submit_order")


@pytest.mark.parametrize("side", ["LONG", "SHORT"])
def test_r9_p1_7_cold_admission_rechecks_publication_state_after_unlocked_broker_reads(
    tmp_path: Path, monkeypatch, side: Literal["LONG", "SHORT"]
):
    """R9 P1-7: Recording gap=1 on the lane between cold get_all_positions and get_orders
    MUST be caught on post-I/O recheck and block submission on both LONG and SHORT."""
    t1 = datetime(2026, 11, 30, 16, 5, 0, tzinfo=UTC)
    sim = tiers._live_sim(session="RTH", start=t1)
    sim.set_price("NVDA", "100")
    sim.set_price("AMD", "100")
    farm, lane = tiers._live_farm(tmp_path, sim)
    acct_uid = str(sim.get_account().id)
    lane.broker_account_id = acct_uid
    lane.equity_verified_at = t1.timestamp()
    monkeypatch.setenv("TIER0_LIVE_MICRO_1SHARE_ENABLED", "true")

    cov_zero = execution.build_lossless_coverage_record(
        farm, {}, tiers._broker_positions(sim), session="RTH", now_utc=t1, last_feed_trade={}
    )
    cov_zero["complete"] = True
    (tmp_path / "lossless_coverage_manifest.json").write_text(json.dumps(cov_zero))
    pf._LIVE_COVERAGE_EPOCHS.pop(acct_uid, None)

    orig_get_positions = sim.get_all_positions
    injected = False

    def inject_gap_after_pos_read():
        nonlocal injected
        res = orig_get_positions()
        if not injected:
            injected = True
            sim.open_position("AMD", 1, "100")
            gap_rec = execution.build_lossless_coverage_record(
                farm,
                {},
                tiers._broker_positions(sim),
                session="RTH",
                now_utc=t1,
                last_feed_trade={},
                open_orders={lane.account: []},
            )
            gap_rec["complete"] = True
            lane.record_verified_coverage_audit(gap_rec)
        return res

    monkeypatch.setattr(sim, "get_all_positions", inject_gap_after_pos_read)
    res = lane.submit_guarded_entry(
        symbol="NVDA",
        side=side,
        ref_price=Decimal("100"),
        session="RTH",
        origin=f"{pf.MICRO_LIVE_ORIGIN_PREFIX}TREND_ALIGNED_{side}",
        now_s=t1.timestamp(),
        entry_authority="OPERATOR_CONFIRMED",
        max_qty=1,
        coverage_evidence=cov_zero,
    )
    assert injected is True
    assert res is None
    assert not sim.calls("submit_order")


@pytest.mark.parametrize("side", ["LONG", "SHORT"])
def test_r9_p1_8_owner_pyramid_revalidates_coverage_after_stop_cancel_and_restores_stop(
    tmp_path: Path, monkeypatch, side: Literal["LONG", "SHORT"]
):
    """R9 P1-8: Opening uncovered AMD and publishing gap=2 during protective-stop cancellation
    MUST abort the owner pyramid tranche, restore protection on NVDA, and submit 0 IOC orders;
    the no-gap positive control still succeeds on both LONG and SHORT."""
    t1 = datetime(2026, 11, 30, 16, 5, 0, tzinfo=UTC)
    quote_px = Decimal("103") if side == "LONG" else Decimal("97")

    # 1. Adversarial gap during stop cancellation -> abort + restore stop.
    dir_gap = tmp_path / "gap"
    dir_gap.mkdir()
    sim = tiers._live_sim(session="RTH", start=t1)
    sim.set_price("NVDA", str(quote_px))
    sim.set_price("AMD", "100")
    sim.open_position("NVDA", 1 if side == "LONG" else -1, "100")
    farm, lane = tiers._live_farm(dir_gap, sim)
    acct_uid = str(sim.get_account().id)
    lane.margin_snapshot = conviction.extract_broker_margin_snapshot(sim.get_account())
    lane.broker_account_id = acct_uid
    lane.equity_verified_at = t1.timestamp()
    pf._LIVE_COVERAGE_EPOCHS.pop(acct_uid, None)
    guards: dict[str, execution.Guard] = {}
    execution.adopt_unmanaged_broker_positions(farm, guards, session="RTH", now_utc=t1)
    guard = guards["NVDA"]
    guard.lock_tier = 1
    guard.stop = Decimal("100.20") if side == "LONG" else Decimal("99.80")
    guard.last_stop_replace_mono = 0.0

    cov_zero = execution.build_lossless_coverage_record(
        farm, guards, tiers._broker_positions(sim), session="RTH", now_utc=t1, last_feed_trade={}
    )
    cov_zero["complete"] = True
    assert cov_zero["unprotected_shares_count"] == 0
    lane.record_verified_coverage_audit(cov_zero)

    orig_cancel = lane.broker_cancel
    gap_injected = False

    def publish_gap_during_cancel(order_id):
        nonlocal gap_injected
        out = orig_cancel(order_id)
        if not gap_injected:
            gap_injected = True
            sim.open_position("AMD", 2, "100")
            cov_gap = execution.build_lossless_coverage_record(
                farm,
                guards,
                tiers._broker_positions(sim),
                session="RTH",
                now_utc=t1,
                last_feed_trade={},
            )
            cov_gap["complete"] = True
            assert cov_gap["unprotected_shares_count"] >= 2
            lane.record_verified_coverage_audit(cov_gap)
        return out

    monkeypatch.setattr(lane, "broker_cancel", publish_gap_during_cancel)
    res_abort = execution.execute_house_money_pyramid_tranche(
        lane,
        guard,
        session="RTH",
        now_utc=t1,
        quote_price=quote_px,
        spread_bps=Decimal("2"),
        macro_regime=1 if side == "LONG" else -1,
        conviction_score=Decimal("85"),
        realized_vol_annual=Decimal("0.15"),
        entry_authority="OWNER_LINEAGE",
        coverage_evidence=cov_zero,
    )
    assert gap_injected is True
    assert res_abort["ok"] is False
    assert res_abort["reason"] == "UNPROTECTED_SHARES_PRESENT"
    assert res_abort["add_qty"] == 0
    assert abs(tiers._position_qty(sim, "NVDA")) == 1
    assert tiers._stop_cover_qty(sim, "NVDA") == 1

    # 2. Positive control (no gap during cancel) -> pyramid succeeds cleanly.
    dir_ok = tmp_path / "ok"
    dir_ok.mkdir()
    sim_ok = tiers._live_sim(session="RTH", start=t1)
    sim_ok.set_price("NVDA", str(quote_px))
    sim_ok.open_position("NVDA", 1 if side == "LONG" else -1, "100")
    farm_ok, lane_ok = tiers._live_farm(dir_ok, sim_ok)
    uid_ok = str(sim_ok.get_account().id)
    lane_ok.margin_snapshot = conviction.extract_broker_margin_snapshot(sim_ok.get_account())
    lane_ok.broker_account_id = uid_ok
    lane_ok.equity_verified_at = t1.timestamp()
    pf._LIVE_COVERAGE_EPOCHS.pop(uid_ok, None)
    guards_ok: dict[str, execution.Guard] = {}
    execution.adopt_unmanaged_broker_positions(farm_ok, guards_ok, session="RTH", now_utc=t1)
    guard_ok = guards_ok["NVDA"]
    guard_ok.lock_tier = 1
    guard_ok.stop = Decimal("100.20") if side == "LONG" else Decimal("99.80")
    guard_ok.last_stop_replace_mono = 0.0
    cov_ok = execution.build_lossless_coverage_record(
        farm_ok,
        guards_ok,
        tiers._broker_positions(sim_ok),
        session="RTH",
        now_utc=t1,
        last_feed_trade={},
    )
    cov_ok["complete"] = True
    lane_ok.record_verified_coverage_audit(cov_ok)
    res_ok = execution.execute_house_money_pyramid_tranche(
        lane_ok,
        guard_ok,
        session="RTH",
        now_utc=t1,
        quote_price=quote_px,
        spread_bps=Decimal("2"),
        macro_regime=1 if side == "LONG" else -1,
        conviction_score=Decimal("85"),
        realized_vol_annual=Decimal("0.15"),
        entry_authority="OWNER_LINEAGE",
        coverage_evidence=cov_ok,
    )
    assert res_ok["ok"] is True
    assert res_ok["add_qty"] > 0
    assert tiers._stop_cover_qty(sim_ok, "NVDA") == abs(tiers._position_qty(sim_ok, "NVDA"))
