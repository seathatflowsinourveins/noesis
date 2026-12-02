import json
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace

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
