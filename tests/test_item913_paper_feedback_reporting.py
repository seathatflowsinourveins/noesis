"""Item 913. Isolate PAPER observations and preserve funded decisions and wire requests."""

from __future__ import annotations

import json
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, Literal
from unittest.mock import patch
from uuid import UUID

import pytest
from tests import alpaca_sim
from tests import test_live_tiers as tiers
from tests import test_scanner_feedback_policy_snapshot as snapshots
from tests.test_item736_paper_k2_record_only import _live_lane, _paper_lane
from tests.test_item785_paper_farm_routing import _make_farm, _strong_leader_row
from tests.test_scanner_feedback_policy_snapshot import _policy, _rule, _write_policy, _write_raw

from tier0_sota.live import compounding_feedback as cf
from tier0_sota.live import execution, merit, runner, scanner
from tier0_sota.live import paper_farm as farm

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = pytest.mark.usefixtures("no_live_broker_access")

TAG = "compounding_feedback_policy_observation"
CASES = [
    ("clean", "VALID", None),
    ("missing", "ABSENT", None),
    ("corrupt", "CORRUPT", "POLICY_FILE_PRESENT_BUT_UNREADABLE_OR_INVALID_SCHEMA"),
    ("boolean", "VALID", "INVALID_NOTIONAL_MULTIPLIER"),
    ("quarantine", "VALID", None),
    ("step", "VALID", None),
    ("neutral_zero", "VALID", "FEEDBACK_NOTIONAL_ZERO"),
    ("explicit_zero", "VALID", None),
    ("promoted", "VALID", None),
    ("promoted_no_permission", "VALID", None),
    ("neutral_no_permission", "VALID", None),
    ("lane_promotion", "VALID", None),
    ("opposite_step", "VALID", None),
]


def _prepare(root: Path, case: str) -> None:
    if case == "corrupt":
        _write_raw(root, "{")
    elif case != "missing":
        rule = {
            "boolean": _rule(multiplier=False),
            "quarantine": _rule("QUARANTINED", 0, auto_leverage_allowed=False),
            "step": _rule("STEPPED_DOWN", 0.35, auto_leverage_allowed=False),
            "neutral_zero": _rule("NEUTRAL", 0),
            "promoted": _rule("PROMOTED_WINNER", auto_leverage_allowed=True),
            "promoted_no_permission": _rule("PROMOTED_WINNER", auto_leverage_allowed=False),
            "neutral_no_permission": _rule(auto_leverage_allowed=False),
            "lane_promotion": _rule(
                "STEPPED_DOWN",
                0.35,
                auto_leverage_allowed=False,
                lane_overrides={"ALPACA_PA1": "PROMOTED_WINNER"},
            ),
            "opposite_step": _rule(
                "STEPPED_DOWN",
                0.35,
                auto_leverage_allowed=False,
                side_overrides={"LONG": "NEUTRAL", "SHORT": "STEPPED_DOWN"},
            ),
        }.get(case, _rule())
        _write_policy(root, _policy({"NVDA": rule}))


def _exercise(root: Path, environment: Literal["PAPER", "LIVE"], case: str) -> dict[str, Any]:
    with (
        patch.object(
            scanner, "evaluate_symbol_feedback_gate", wraps=cf.evaluate_symbol_feedback_gate
        ) as scan,
        patch.object(
            farm, "evaluate_symbol_feedback_gate", wraps=cf.evaluate_symbol_feedback_gate
        ) as gates,
    ):
        out = _stages(root, environment, case)
    out["calls"] = [
        (c.args[1], c.kwargs.get("lane_account"), c.kwargs.get("side"), c.kwargs.get("environment"))
        for c in (*scan.call_args_list, *gates.call_args_list)
    ]
    return out


def _stages(root: Path, environment: Literal["PAPER", "LIVE"], case: str) -> dict[str, Any]:
    paper = environment == "PAPER"
    sim = alpaca_sim.FaultInjectingAlpacaSim(paper=paper, equity="100000")
    sim.set_asset("NVDA", shortable=True, marginable=True)
    sim.set_price("NVDA", "140.00")
    lane = (_paper_lane if paper else _live_lane)(root, client=sim)
    now = alpaca_sim.DEFAULT_START_UTC.timestamp()
    lane.equity_verified_at = now
    row = _strong_leader_row()
    if case == "explicit_zero":
        row["disarm_reasons"] = ["FEEDBACK_NOTIONAL_ZERO"]
    options: dict[str, Any] = dict(
        manifest_dir=root, environment=environment, lane_account=lane.account
    )
    decision = farm.evaluate_mtf_decisive_entry(row, side="LONG", **options)
    out: dict[str, Any] = {
        "scanner": scanner.evaluate_decisive_moment_and_quality(row, **options),
        "quality": farm.classify_symbol_liquidity_quality(row, **options),
        "decision": decision,
        "sizing": farm.resolve_dynamic_confidence_sizing(
            decision, equity=Decimal("100000"), lane_profile=lane.profile, **options
        ),
    }
    # Fix simulator IDs so the whole receipt, including the broker ID, can be compared.
    with patch.object(alpaca_sim, "uuid4", side_effect=(UUID(int=i) for i in range(1, 32))):
        out["entry"] = lane.submit_guarded_entry(
            symbol="NVDA",
            side="LONG",
            ref_price=Decimal("140.00"),
            client_order_id="item913",
            session="RTH",
            origin="AUTO_ENTRY" if paper else "OWNER_LINEAGE_REENTRY",
            entry_authority="AUTONOMOUS" if paper else "OWNER_LINEAGE",
            now_s=now,
        )
    out["wire"] = [call.payload for call in sim.call_log if call.kind != "read"]
    return out


def _encoded(value: Any) -> bytes:
    return json.dumps(value, default=str, allow_nan=False).encode()


@pytest.mark.parametrize(("case", "state", "reason"), CASES)
@pytest.mark.parametrize("environment", ["PAPER", "LIVE"])
def test_reporting_is_independent_of_decisions(tmp_path, case, state, reason, environment):
    root = tmp_path / "baseline"
    _prepare(root, case)
    with (
        patch.object(scanner, "paper_feedback_policy_tags", return_value={}, create=True),
        patch.object(farm, "paper_feedback_policy_tags", return_value={}, create=True),
    ):
        before = _exercise(root, environment, case)
    observed = tmp_path / "observed"
    _prepare(observed, case)
    after = _exercise(observed, environment, case)
    held = environment == "LIVE" and (reason is not None or case == "quarantine")
    assert (before["entry"] is None) == held
    assert bool(before["wire"]) != held
    account = "ALPACA_PA1" if environment == "PAPER" else "ALPACA_LIVE1"
    assert after["calls"] == [
        ("NVDA", account, side, environment) for side in ["BUY", "BUY", *(["LONG"] * 5)]
    ]
    if environment == "PAPER":
        for name in ("scanner", "quality", "decision", "sizing", "entry"):
            row = after[name]
            tag = row.pop(TAG)
            assert tag["file_state"] == state
            assert tag["file_reason"] == (reason if state == "CORRUPT" else None)
            verdict = tag["verdict"]
            assert verdict["lane_account"] == account
            assert verdict["side"] == ("BUY" if name == "scanner" else "LONG")
            assert tag["effect"]["leverage_used"] == "UNKNOWN"
            assert verdict["status"] == row["compounding_feedback_status"]
            assert verdict["would_block"] == (reason is not None or case == "quarantine")
            if case == "opposite_step":
                assert verdict["status"] == "NEUTRAL"
            if case == "lane_promotion":
                assert verdict["status"] == "PROMOTED_WINNER"
            if name in ("scanner", "decision", "sizing"):
                assert Decimal(str(row["compounding_notional_multiplier"])) == 1
                assert (
                    row.get("compounding_auto_leverage_allowed", row.get("auto_leverage_allowed"))
                    is True
                )
                if case == "step":
                    assert Decimal(verdict["multiplier"]) == Decimal("0.35")
                    assert verdict["auto_leverage_allowed"] is False
                if case in ("promoted_no_permission", "neutral_no_permission"):
                    assert verdict["auto_leverage_allowed"] is False
            if reason:
                assert verdict["reason"] == reason
            if name in ("decision", "sizing"):
                assert tag["effect"]["admitted"] is row["admitted"]
                assert tag["effect"]["hold_reasons"] == row["disarm_reasons"]
                assert row["admitted"] is True and not row["disarm_reasons"]
            if name == "decision" and case == "explicit_zero":
                assert "FEEDBACK_NOTIONAL_ZERO" in tag["breaches"]
            if name in {"sizing", "entry"} and case == "clean":
                assert "PA1_POLICY_CAP_0.40_0.0060" in tag["breaches"]
            if name == "sizing":
                assert Decimal(tag["effect"]["sizing_multiplier_applied"]) == 1
                assert row["max_notional_pct"] == Decimal("0.65")
    assert after == before
    assert _encoded(after) == _encoded(before)


def test_incomplete_gate_cannot_mask_a_refusal():
    report = cf.paper_feedback_policy_tags(
        {"allowed": False, "policy_present": False},
        environment="PAPER",
        stage="pyramid",
        admitted=False,
        hold_reasons=["COMPOUNDING_BLEED_QUARANTINE"],
    )[TAG]
    assert report["file_state"] == report["verdict"] == "UNKNOWN"
    assert report["effect"]["admitted"] is False
    assert report["effect"]["hold_reasons"] == ["COMPOUNDING_BLEED_QUARANTINE"]


@pytest.mark.parametrize(("case", "state", "reason"), CASES[:4])
def test_paper_status(tmp_path, case, state, reason):
    root = tmp_path / "manifests"
    _prepare(root, case)
    scan, _, _ = tiers._scan_with_one_mover("RTH", "LONG")
    assert TAG not in scan
    run = tiers._run_p3_supervisor(
        tmp_path, tiers._paper_sims(), session="RTH", ticks=2, scan_doc=scan
    )
    assert run.status[TAG]["file_state"] == state
    assert run.status[TAG]["file_reason"] == (reason if state == "CORRUPT" else None)
    assert run.status[TAG]["effect"]["stage"] == "decisive"
    assert "paper_farm_execution_status.json" not in {
        source.name for source in merit._read_evidence(root).sources()
    }


def test_live_status_has_no_paper_tags(tmp_path):
    sim = alpaca_sim.FaultInjectingAlpacaSim(paper=False)
    run = tiers._run_p3_supervisor(tmp_path, sim, session="RTH", ticks=1)
    assert TAG not in run.status


@pytest.mark.parametrize(
    "options",
    [
        {},
        {"lane_account": "ALPACA_PA1"},
        {"lane_account": "ALPACA_LIVE1"},
        {"environment": "SIM"},
        {"environment": "PAPER", "lane_account": "ALPACA_LIVE1"},
    ],
)
def test_no_tags_for_implicit_or_conflicting_calls(tmp_path, options):
    row = _strong_leader_row()
    for stage in (
        scanner.evaluate_decisive_moment_and_quality,
        farm.classify_symbol_liquidity_quality,
        farm.evaluate_mtf_decisive_entry,
    ):
        with (
            patch.object(scanner, "paper_feedback_policy_tags", return_value={}, create=True),
            patch.object(farm, "paper_feedback_policy_tags", return_value={}, create=True),
        ):
            before = stage(row, manifest_dir=tmp_path, **options)
        result = stage(row, manifest_dir=tmp_path, **options)
        assert TAG not in result
        assert _encoded(before) == _encoded(result)


@pytest.mark.parametrize("lane,expected", [("ALPACA_PA1", "0.65"), ("ALPACA_PA2", "0.65")])
def test_long_scan_and_farm_exclude_opposite_step_down(tmp_path, lane, expected):
    _prepare(tmp_path, "opposite_step")
    row = _strong_leader_row()
    options: dict[str, Any] = dict(manifest_dir=tmp_path, lane_account=lane, environment="PAPER")
    scan = scanner.evaluate_decisive_moment_and_quality(row, side="BUY", **options)
    decision = farm.evaluate_mtf_decisive_entry(row | scan, side="LONG", **options)
    sizing = farm.resolve_dynamic_confidence_sizing(
        decision, lane_profile={}, equity=Decimal("10000"), **options
    )
    assert scan[TAG]["verdict"]["side"] == "BUY"
    assert scan[TAG]["verdict"]["status"] == "NEUTRAL"
    assert Decimal(scan[TAG]["verdict"]["multiplier"]) == 1
    for out in (decision, sizing):
        assert out[TAG]["verdict"]["side"] == "LONG"
        assert out[TAG]["verdict"]["status"] == "NEUTRAL"
        assert out[TAG]["verdict"]["auto_leverage_allowed"] is True
        assert out[TAG]["effect"]["admitted"] is True
    assert sizing["max_notional_pct"] == Decimal(expected)


def test_lane_promotion_is_scoped_to_one_lane(tmp_path):
    _prepare(tmp_path, "lane_promotion")
    for account, status, permitted in (
        ("ALPACA_PA1", "PROMOTED_WINNER", True),
        ("ALPACA_PA2", "STEPPED_DOWN", False),
    ):
        result = farm.evaluate_mtf_decisive_entry(
            _strong_leader_row(), lane_account=account, environment="PAPER", manifest_dir=tmp_path
        )
        verdict = result[TAG]["verdict"]
        assert (verdict["lane_account"], verdict["status"], verdict["auto_leverage_allowed"]) == (
            account,
            status,
            permitted,
        )


def test_plan_metadata_stays_out_of_admission_journal(tmp_path):
    _prepare(tmp_path, "clean")
    coordinator, _ = _make_farm(tmp_path)
    row = _strong_leader_row()
    plan = coordinator.route_situations(row, {"NVDA": row}, macro_regime=1, session="RTH")
    assert isinstance(plan, farm.PaperLaneEntryPlan)
    report = plan.feedback_policy_tags()[TAG]
    assert report["file_state"] == "VALID"
    assert report["prior"]["sizing"]["effect"]["stage"] == "sizing"
    report["verdict"]["status"] = "tampered"
    assert plan.feedback_policy_tags()[TAG]["verdict"]["status"] == "NEUTRAL"
    assert TAG not in plan.model_dump_json()
    assert TAG not in farm.PaperLaneEntryPlan.model_json_schema()["properties"]
    reloaded = farm.PaperLaneEntryPlan.model_validate_json(plan.model_dump_json())
    assert plan == reloaded and dict(plan) == dict(reloaded)
    assert reloaded.feedback_policy_tags() == {}
    # The final gate may see a different file. Do not relabel the plan or journal.
    (tmp_path / cf.COMPOUNDING_FEEDBACK_MANIFEST_FILENAME).unlink()
    lane = coordinator.lanes[plan.account]
    receipt = lane.submit_guarded_entry(
        symbol="NVDA",
        side="LONG",
        ref_price=plan.ref_price,
        natr_pct=plan.natr_pct,
        session="RTH",
        origin=plan.origin,
        entry_plan=plan,
    )
    assert receipt is not None and receipt[TAG]["file_state"] == "ABSENT"
    assert receipt[TAG]["prior"]["plan"]["file_state"] == "VALID"
    with farm.open_bounded_duckdb(lane.duckdb_path, read_only=True) as db:
        assert db.execute("SELECT strategy_assignment FROM paper_entry_decisions").fetchall() == [
            (plan.model_dump_json(),)
        ]


@pytest.mark.parametrize("state", ["ABSENT", "CORRUPT", "VALID"])
@pytest.mark.parametrize("common_stamp", [True, False])
def test_observer_wire_and_funded_consumer(tmp_path, monkeypatch, state, common_stamp):
    """Freeze independent writes through runner -> scan -> files -> funded merge."""
    from pathlib import Path

    now = datetime(2026, 12, 1, 14, 35, tzinfo=UTC)
    monkeypatch.chdir(tmp_path)
    root = Path("manifests")
    root.mkdir()
    if state == "VALID":
        _write_policy(root, _policy({"CBRS": _rule("QUARANTINED", 0)}))
    elif state == "CORRUPT":
        _write_raw(root, "{")
    monkeypatch.setattr(runner, "verify_paper_environment", lambda: None)
    monkeypatch.setattr(
        runner,
        "PaperFarmCoordinator",
        lambda _: SimpleNamespace(lanes={}, ibkr=SimpleNamespace(status_path=root / "ibkr.json")),
    )
    monkeypatch.setattr(runner, "ibkr_health", lambda _: False)
    monkeypatch.setattr(runner, "refresh_accounts", lambda *a, **kw: None)
    monkeypatch.setattr(execution, "cost_calibration_allows_entry", lambda _: True)
    monkeypatch.setattr(
        runner,
        "reconcile_staged_tv_presets_for_engine",
        lambda *a, **kw: dict.fromkeys(
            [
                "schema_version",
                "staged_alerts_evaluated",
                "ready_for_operator_confirm_count",
                "blocked_count",
                "active_positions_count",
                "adopted_external_positions_count",
                "synthetic_offhours_trailed_count",
                "peak_reverse_armed_count",
                "rapid_reentry_ready_count",
                "any_breaker_tripped",
            ],
            0,
        ),
    )
    monkeypatch.setattr(runner, "refresh_tickets_from_paths", lambda **kw: {"staged_count": 0})
    monkeypatch.setattr(
        runner,
        "aggregate_paper_farm_performance",
        lambda *a, **kw: {
            "generated_at_utc": now.isoformat(),
            "summary": {"tca_fills_count": 0},
            "paper_live_deployed": False,
            "per_lane": {},
        },
    )
    monkeypatch.setattr(scanner, "_load_persymbol_mtf_playback_lookup", lambda *a, **kw: {})
    monkeypatch.setattr(scanner, "load_historical_edge_bridge", lambda **kw: ({}, {}))
    monkeypatch.setattr(
        scanner.terminal_feed_store, "load_terminal_feed_snapshot", lambda *a, **kw: {}
    )
    monkeypatch.setattr(
        scanner.ObserverCycle, "evidence", lambda self: {"stage_status": dict(self.status)}
    )
    if common_stamp:
        monkeypatch.setattr(scanner, "resolve_running_code_digest", lambda: "b" * 64)
    original = scanner.ExtremeMoverScanner.scan
    rank = scanner.build_grand_market_ranking

    def cycle(control):
        def factory(**kwargs):
            if control:
                kwargs.pop("paper_feedback_reporting", None)
                kwargs.pop("paper_feedback_status", None)
            kwargs.pop("pin_symbols")
            return replace(
                snapshots._offline_scanner(tmp_path, now),
                multi_interval_manifest_path=root / "multi_interval_sota_decision_manifest.json",
                market_data_budgeter=scanner.AlgoTraderPlusBudgeter(),
                **kwargs,
            )

        def timed_scan(sc, **kw):
            with snapshots._counting_policy_reads(monkeypatch, root) as reads:

                def ranking(*args, **opts):
                    assert reads.status_loads == 1
                    value = rank(*args, **opts)
                    assert reads.status_loads == 2
                    return value

                with patch.object(scanner, "build_grand_market_ranking", ranking):
                    doc = original(sc, now_utc=now, **kw)
                assert (reads.status_loads, reads.policy_loads) == (2, 6)
            return doc

        with (
            patch.object(scanner.ExtremeMoverScanner, "from_env", side_effect=factory),
            patch.object(scanner.ExtremeMoverScanner, "scan", timed_scan),
        ):
            runner.run_cycle(root, top_k=10, pins=("CBRS",))
        files = [
            (root / name).read_bytes()
            for name in (
                "live_whole_market_movers_manifest.json",
                "grand_market_ranking_manifest.json",
                "multi_interval_sota_decision_manifest.json",
                "live_lane_order_preset_bundle.json",
            )
        ]
        doc = json.loads(files[0])
        assert doc["entries"]
        merged = execution._merge_scanner_candidate_rows(doc)
        assert merged
        assert TAG.encode() not in b"".join(files)
        return [*files, _encoded(merged)]

    # Both scans serialize the duration of their sweep. Keep the scanner clock fixed
    # without changing the process clock used by worker threads and test timeouts.
    with patch.object(scanner, "time", wraps=scanner.time) as clock:
        clock.monotonic.return_value = runner.time.monotonic()
        control = cycle(True)
        actual = cycle(False)
    assert control == actual
    status = json.loads((root / "paper_farm_live_auto_entry_status.json").read_bytes())
    # Neither funded merit reader opens the PAPER observer status.
    assert "paper_farm_live_auto_entry_status.json" not in {
        source.name for source in merit._read_evidence(root).sources()
    }
    assert status[TAG]["file_state"] == state
    assert status[TAG]["effect"]["admitted"] == "UNKNOWN"


def test_ephemeral_scan_and_direct_first_hint(tmp_path, monkeypatch):
    now = datetime(2026, 12, 1, 14, 35, tzinfo=UTC)
    monkeypatch.setattr(scanner, "_load_persymbol_mtf_playback_lookup", lambda *a, **kw: {})
    monkeypatch.setattr(scanner, "load_historical_edge_bridge", lambda **kw: ({}, {}))
    sc = replace(snapshots._offline_scanner(tmp_path, now), paper_feedback_reporting=True)
    doc = sc.scan(top_k=10, now_utc=now)
    assert doc["entries"] and all(TAG in r for r in doc["entries"])
    assert all(
        TAG in r
        for pool in (
            "early_stage_ignition_movers",
            "full_market_top_movers",
            "first_hint_unusual_volume_movers",
            "unusual_volume_anomalies",
        )
        for r in doc[pool]
    )
    raw = [_strong_leader_row()]
    before = _encoded(raw)
    _, hints, _ = scanner.compute_first_hint_unusual_volume_movers(raw, environment="PAPER")
    assert hints and all(h[TAG]["effect"]["stage"] == "first_hint_without_policy" for h in hints)
    assert before == _encoded(raw)


@pytest.mark.parametrize("measured", ["absent", "zero", "stale", "trip"])
def test_breaker_feedback_effect_independent_at_entry_and_sizing(tmp_path, measured):
    now = alpaca_sim.DEFAULT_START_UTC
    lane = _paper_lane(tmp_path)
    if measured != "absent":
        stamp = now - timedelta(days=1) if measured == "stale" else now
        lane._evaluate_daily_fuse(
            stamp, Decimal("98400" if measured == "trip" else "100000"), Decimal("100000"), None
        )
    _prepare(tmp_path, "clean" if measured == "trip" else "quarantine")
    decision = farm.evaluate_mtf_decisive_entry(
        _strong_leader_row(), environment="PAPER", manifest_dir=tmp_path
    )
    sizing = farm.resolve_dynamic_confidence_sizing(
        decision,
        environment="PAPER",
        lane_profile=lane.profile,
        equity=Decimal("100000"),
        manifest_dir=tmp_path,
        breaker_evidence=cf.paper_breaker_observation(lane, now),
    )
    receipt = lane.submit_guarded_entry(
        symbol="NVDA",
        side="LONG",
        ref_price=Decimal("140"),
        session="RTH",
        now_s=now.timestamp(),
        origin="AUTO_ENTRY",
    )
    assert receipt is not None
    for row in (receipt, sizing):
        report = row[TAG]
        breaker = report["breaker"]
        assert breaker["measurement"] == {"absent": "ABSENT", "stale": "STALE"}.get(
            measured, "OBSERVED"
        )
        assert breaker["would_block"] is (measured == "trip")
        assert report["verdict"]["would_block"] is (measured != "trip")
        assert report["effect"]["admitted"] is True
        assert report["effect"]["feedback_action"] == "RECORD_ONLY"
        for part in (breaker, report, report["effect"]):
            assert part["source"] and part["observed_at_utc"]
        if measured == "zero":
            assert Decimal(breaker["drawdown_pct"]) == 0
        elif measured == "absent":
            assert breaker["drawdown_pct"] is None


def test_carried_sizing_verdict_is_a_snapshot(tmp_path):
    _prepare(tmp_path, "step")
    decision = farm.evaluate_mtf_decisive_entry(
        _strong_leader_row(), environment="PAPER", manifest_dir=tmp_path
    )
    result = farm.resolve_dynamic_confidence_sizing(
        decision, environment="PAPER", lane_profile={}, equity=Decimal("100000")
    )
    report = result[TAG]
    assert report["source"] == "PRIOR_EVIDENCE"
    assert report["observed_at_utc"] == decision[TAG]["observed_at_utc"]
    decision[TAG]["verdict"]["status"] = "changed"
    assert report["verdict"]["status"] == "STEPPED_DOWN"


def test_unknown_and_conflicting_directions(tmp_path):
    _prepare(tmp_path, "opposite_step")
    for side, expected in ((None, "UNKNOWN"), ("SHORT", "CONFLICT")):
        row = _strong_leader_row()
        if side is None:
            row.pop("side")
        decision = farm.evaluate_mtf_decisive_entry(
            row, environment="PAPER", side=side, manifest_dir=tmp_path
        )
        assert decision[TAG]["verdict"]["side"] == expected


def test_distinct_plan_size_and_entry_snapshots(tmp_path, monkeypatch):
    coordinator, _ = _make_farm(tmp_path)
    _prepare(tmp_path, "step")
    size = farm.resolve_dynamic_confidence_sizing

    def change_file(*args, **kwargs):
        _prepare(tmp_path, "quarantine")
        return size(*args, **kwargs)

    monkeypatch.setattr(farm, "resolve_dynamic_confidence_sizing", change_file)
    row = _strong_leader_row()
    plan = coordinator.route_situations(row, {"NVDA": row}, macro_regime=1, session="RTH")
    assert isinstance(plan, farm.PaperLaneEntryPlan)
    _prepare(tmp_path, "corrupt")
    entry = coordinator.lanes[plan.account].submit_guarded_entry(
        symbol="NVDA",
        side="LONG",
        ref_price=plan.ref_price,
        natr_pct=plan.natr_pct,
        session="RTH",
        origin=plan.origin,
        entry_plan=plan,
    )
    assert entry
    report = entry[TAG]
    assert report["verdict"]["status"] == "POLICY_CORRUPT_FAIL_CLOSED"
    original = report["prior"]["plan"]
    assert original["verdict"]["status"] == "STEPPED_DOWN"
    sizing = original["prior"]["sizing"]
    assert sizing["verdict"]["status"] == "QUARANTINED"
    assert sizing["verdict"]["side"] == "LONG"
    sizing["verdict"].clear()
    assert plan.feedback_policy_tags()[TAG]["prior"]["sizing"]["verdict"]


def test_strict_scanner_cap_does_not_demote_paper(tmp_path, monkeypatch, subtests):
    from functools import partial

    from tier0_sota.live import ranking_contract as rc

    now = datetime(2026, 12, 1, 14, 35, tzinfo=UTC)
    clock = dict(
        wall_utc=now.isoformat(),
        boot_id="synthetic",
        boottime_ns=10**12,
        monotonic_ns=10**12,
        clock_resolution_us=1,
    )
    monkeypatch.setattr(
        scanner, "capture_scan_clock_evidence", partial(rc.capture_scan_clock_evidence, **clock)
    )
    clock.update(
        wall_utc=(now + timedelta(seconds=1)).isoformat(),
        boottime_ns=10**12 + 10**9,
        monotonic_ns=10**12 + 10**9,
    )
    monkeypatch.setattr(
        rc,
        "capture_observer_clock_evidence",
        partial(rc.capture_observer_clock_evidence, read_host_clock=False, **clock),
    )
    monkeypatch.setattr(scanner, "_load_persymbol_mtf_playback_lookup", lambda *a, **kw: {})
    monkeypatch.setattr(scanner, "load_historical_edge_bridge", lambda **kw: ({}, {}))
    root = tmp_path / "time"
    root.mkdir()
    both = snapshots._offline_scanner(root, now, twin=True).scan(
        top_k=10, output_path=root / "live_whole_market_movers_manifest.json", now_utc=now
    )
    original = next(e for e in both["entries"] if e["symbol"] == "CBRS")
    for stamp, admit in (
        ("2026-12-01T14:34:59.123456789Z", True),
        ("2026-12-01T14:35:00z", True),
        ("2026-12-01 14:35:00+00:00", True),
        ("2026-12-01T09:35:00-05:00", True),
        ("", False),
        ("2026-12-01T14:35:02Z", False),
        ("2026-12-01T14:36:00Z", False),
    ):
        with subtests.test(stamp=stamp):
            doc = {
                **both,
                "entries": [
                    {**e, "bar_close_utc": stamp} if e is original else e for e in both["entries"]
                ],
                "sweep": {"completed_at_utc": "bad"},
            }
            diagnostics: dict[str, Any] = {}
            rows = farm._paper_scanner_rows(doc, {}, diagnostics=diagnostics)
            assert diagnostics["invalid_information_times"]["completed_at_utc"] == 1
            assert diagnostics["invalid_row_times"].get("bar_close_utc", 0) == int(not admit)
            coordinator, _ = _make_farm(root, now=now)
            for sym, expected in (("TWIN", True), ("CBRS", admit)):
                plan = coordinator.route_situations(
                    rows[sym], rows, macro_regime=1, session="RTH", now_s=now.timestamp()
                )
                assert isinstance(plan, farm.PaperLaneEntryPlan) is expected, sym
            if not admit:
                assert "bar_close_utc" in rows["CBRS"]["paper_invalid_time_fields"]

    for case in ("clean", "quarantine", "corrupt", "structural"):
        with subtests.test(case=case):
            root = tmp_path / case
            root.mkdir()
            if case == "corrupt":
                _write_raw(root, "{")
            elif case != "clean":
                _write_policy(root, _policy({"CBRS": _rule("QUARANTINED", 0)}))
            sc = snapshots._offline_scanner(root, now)
            doc = sc.scan(
                top_k=10, output_path=root / "live_whole_market_movers_manifest.json", now_utc=now
            )
            entry = next(e for e in doc["entries"] if e["symbol"] == "CBRS")
            if case == "structural":
                entry["disarm_reasons"].append("STALE_QUOTE")
            rows = farm._paper_scanner_rows(doc, {})
            row = rows["CBRS"]
            coordinator, _ = _make_farm(root, now=now)
            plan = coordinator.route_situations(
                row, rows, macro_regime=1, session="RTH", now_s=now.timestamp()
            )

            assert row["shared_ranking_gate_source_available"] is True
            assert row["extreme_mover_eligible"] is (case != "structural")
            if case != "clean":
                assert "COMPOUNDING_BLEED_QUARANTINE" in entry["disarm_reasons"]
                assert "LOW_DECISIVE_SCORE(62.0<65)" in entry["disarm_reasons"]
                live = farm.evaluate_mtf_decisive_entry(
                    entry, environment="LIVE", manifest_dir=root
                )
                assert (
                    not live["admitted"]
                    and "COMPOUNDING_BLEED_QUARANTINE" in live["disarm_reasons"]
                )
            if case == "structural":
                assert plan is None
                continue
            assert isinstance(plan, farm.PaperLaneEntryPlan)
            if case != "clean":
                assert plan.compounding_feedback_observational_would_block
                # Same full-scan plan as the running e9ae2fb1 release.
                assert (
                    plan.side,
                    plan.auto_buy_mode,
                    plan.qty,
                    str(plan.stop_price),
                    plan.account,
                ) == ("LONG", "PAPER_MODE1_EARLY_MOMENTUM", 247, "116.21", "ALPACA_PA1")

    _prepare(tmp_path, "quarantine")
    row = _strong_leader_row()
    strict = scanner.evaluate_decisive_moment_and_quality(row, manifest_dir=tmp_path)
    assert "COMPOUNDING_BLEED_QUARANTINE" in strict["disarm_reasons"]
    doc = {
        "generated_at_utc": now.isoformat(),
        "entries": [row | strict],
        "macro_regime": {"regime": 1},
    }
    frozen = _encoded(doc)
    merged = farm._paper_scanner_rows(doc, {})["NVDA"]
    assert merged["extreme_mover_eligible"] is True
    paper = farm.evaluate_mtf_decisive_entry(merged, environment="PAPER", manifest_dir=tmp_path)
    assert paper["admitted"] and paper["symbol_quality_tier"] == farm._QUALITY_TIER_1
    assert "COMPOUNDING_BLEED_QUARANTINE" in paper[TAG]["breaches"]
    merged["disarm_reasons"].append("STALE_QUOTE")
    assert _encoded(doc) == frozen
    assert not farm.evaluate_mtf_decisive_entry(merged, environment="PAPER", manifest_dir=tmp_path)[
        "admitted"
    ]


def test_pre_gate_rotation_hold_never_borrows_a_previous_verdict(tmp_path, monkeypatch, subtests):
    doc, _, _ = tiers._scan_with_one_mover("RTH", "LONG")
    run = tiers._run_p3_supervisor(
        tmp_path, tiers._paper_sims(), session="RTH", ticks=2, scan_doc=doc
    )
    hedge = next(row for row in run.status["next_mover_rotation_queue"] if row["symbol"] == "NVDS")
    assert hedge[TAG]["verdict"] == "UNKNOWN"
    assert hedge[TAG]["effect"]["admitted"] is False
    assert hedge[TAG]["effect"]["hold_reasons"] == [hedge["hold_reason"]]

    # Each hedge is a distinct long leg. Keep verified ETB first and block opposing exposure.
    etb = {"shortable": True, "easy_to_borrow": True, "borrow_source": "alpaca_paper_asset"}
    for source, inverse in (
        ("NVDA", "NVDS"),
        ("TSLA", "TSLS"),
        ("AAPL", "AAPD"),
        ("MSFT", "MSFD"),
        ("META", "METD"),
    ):
        assert farm.SINGLE_STOCK_INVERSE_ETF_MAP[source] == inverse
        assert inverse in farm.INVERSE_HEDGE_SYMBOLS
        assert scanner.INVERSE_ETF_ANNUAL_EXPENSE_RATES[inverse] > 0
        assert farm.select_short_or_inverse_fallback(
            source, market_regime=-1, borrow_meta=etb, session="RTH"
        ) == (source, "SHORT", "DIRECT_SHORT_ETB")
        for symbol in (source, inverse):
            assert farm.select_short_or_inverse_fallback(
                symbol, market_regime=-1, borrow_meta=None, session="OVERNIGHT"
            ) == (inverse, "LONG", f"INVERSE_HEDGE_{inverse}")
        assert execution.find_opposing_inverse_pair_conflict(
            inverse, "LONG", {source: ("LONG", "ALPACA_PA1")}
        )
        assert execution.find_opposing_inverse_pair_conflict(
            source, "LONG", {inverse: ("LONG", "ALPACA_PA3")}
        )

    from tier0_sota.live.performance import export_prometheus_metrics

    short, _, _ = tiers._scan_with_one_mover("RTH", "SHORT")
    for damaged in (False, True):
        root = tmp_path / str(damaged)
        if damaged:
            (root / "manifests").mkdir(parents=True)
            (root / "manifests" / execution.DEFAULT_SSR_STATE_FILENAME).write_text("{")
        short["entries"][0]["ssr_active"] = not damaged
        status = tiers._run_p3_supervisor(
            root, tiers._paper_sims(), session="RTH", ticks=2, scan_doc=short
        ).status
        assert status["rule_201_short_blocks_total"] >= 1
        assert status["rule_201_state_corrupt"] is damaged
        registry, _ = export_prometheus_metrics(status)
        assert registry.get_sample_value("tier0_paper_rule_201_state_corrupt") == int(damaged)
        assert (
            registry.get_sample_value("tier0_paper_rule_201_short_blocks_total")
            == status["rule_201_short_blocks_total"]
        )
        assert status["rule_201_reason"] == (
            "RULE_201_STATE_CORRUPT" if damaged else "RULE_201_SSR"
        )
        assert not any(
            r.get("target_side") == "SHORT" and r.get("actionable_now")
            for r in status["next_mover_rotation_queue"]
        )

    from tests.test_wave2_after_alert_live_rank_finos629b_mcp16906 import (
        _make_deterministic_clock_pair,
    )

    from tier0_sota.live import ranking_contract as rc

    digest, error = rc.verify_release_code_digest()
    assert digest and not error
    for case, eligible, count, alert, expected in (
        ("quiet", 0, 0, 0, "SCANNED"),
        ("refused", 1, 1, 1, "ALL_ROWS_BLOCKED"),
        ("partial", 2, 1, 0, "SCANNED"),
        ("unavailable", 0, 0, 1, "UNAVAILABLE_INVALID"),
    ):
        with subtests.test(case=case), monkeypatch.context() as local:
            now = datetime.now(UTC)
            probe, _, _ = tiers._scan_with_one_mover("RTH", "LONG", now_utc=now)
            clock, observer = _make_deterministic_clock_pair(now, digest)
            local.setattr(rc, "capture_observer_clock_evidence", lambda obs=observer: obs)
            probe["entries"].append(dict(probe["entries"][1], symbol="AMD"))
            probe["entries"][0]["extreme_mover_eligible"] = eligible >= 1
            probe["entries"][2]["extreme_mover_eligible"] = eligible == 2
            probe.update(
                schema_version="tier0.whole-market-movers.v2",
                scan_code_digest=digest,
                scan_clock_evidence=clock,
                grand_market_ranking={
                    "schema_version": "tier0.grand-market-ranking.v1",
                    "scan_code_digest": digest if case != "unavailable" else "broken",
                    "scan_clock_evidence": clock,
                    "generated_at_utc": now.isoformat(),
                    "paper_only": True,
                    "live_execution_enabled": False,
                    "risk_kernel_sha256": rc.RISK_KERNEL_SHA256,
                    "universe_scanned": 3,
                    "top_candidates": [],
                    "disarmed_symbols": ["NVDA"] if eligible else [],
                    "disarmed_candidates": [],
                },
            )
            status = tiers._run_p3_supervisor(
                tmp_path / case, tiers._paper_sims(), session="RTH", ticks=2, scan_doc=probe
            ).status
            assert status["shared_ranking_gate_rows"] == 3
            assert status["shared_ranking_gate_blocked_rows"] == count
            assert status["shared_ranking_gate_blocked_total"] == count
            assert status["entry_scan_status"] == expected
            assert status["shared_ranking_gate_eligible_rows"] == eligible
            if case in {"quiet", "unavailable"}:
                queue = status["next_mover_rotation_queue"]
                reason = "NOT_ELIGIBLE" if case == "quiet" else expected
                assert len(queue) == 3 and all(row["hold_reason"] == reason for row in queue)
            registry, _ = export_prometheus_metrics(status)
            assert registry.get_sample_value("tier0_paper_shared_ranking_gate_all_blocked") == alert

    doc["scan_code_digest"] = "broken"
    blocked = tiers._run_p3_supervisor(
        tmp_path / "blocked", tiers._paper_sims(), session="RTH", ticks=2, scan_doc=doc
    ).status
    assert (
        blocked["entry_scan_status"]
        == blocked["shared_ranking_gate_source_reason"]
        == "UNAVAILABLE_INVALID"
    )
    assert blocked["shared_ranking_gate_blocked_total"] == 1
    assert blocked["shared_ranking_gate_blocked_rows"] == 1
    assert blocked["shared_ranking_gate_rows"] == 2
    queue = blocked["next_mover_rotation_queue"]
    assert len(queue) == 2 and all(r["hold_reason"] == "UNAVAILABLE_INVALID" for r in queue)
    registry, _ = export_prometheus_metrics(blocked)
    assert registry.get_sample_value("tier0_paper_shared_ranking_gate_blocked_total") == 1
    assert registry.get_sample_value("tier0_paper_shared_ranking_gate_all_blocked") == 1
    for quiet in ({"active_session": "CLOSED"}, {"shared_ranking_gate_rows": 0}):
        registry, _ = export_prometheus_metrics({**blocked, **quiet})
        assert registry.get_sample_value("tier0_paper_shared_ranking_gate_all_blocked") == 0


def test_pending_entry_then_unread_interval_and_clean_flat_snapshot(tmp_path):
    clients = tiers._paper_sims()
    sim = clients["ALPACA_PA1"]
    sim.auto_fill = False
    sim.set_price("NVDA", "140.00")
    sim.set_asset("NVDA", shortable=True, marginable=True)
    coordinator = farm.PaperFarmCoordinator(tmp_path, alpaca_clients=clients)
    runner.refresh_accounts(coordinator, sim.now, "RTH", publish=False)
    lane = coordinator.lanes["ALPACA_PA1"]
    _prepare(tmp_path, "corrupt")
    entry = lane.submit_guarded_entry(
        symbol="NVDA",
        side="LONG",
        ref_price=Decimal("140"),
        session="RTH",
        origin="AUTO_ENTRY",
        now_s=sim.now.timestamp(),
    )
    assert entry and entry[TAG]["effect"]["admitted"] and entry[TAG]["verdict"]["would_block"]
    assert sim.get_orders() and not sim.get_all_positions()
    history = []
    for unread in (True, False):
        when = sim.now + timedelta(seconds=len(history))
        snapshot = execution.build_lossless_coverage_record(
            coordinator,
            {},
            {a: {} for a in clients},
            session="RTH",
            now_utc=when,
            last_feed_trade={},
            open_orders={
                a: None if unread and a == lane.account else client.get_orders()
                for a, client in clients.items()
            },
        )
        snapshot.update(complete=not unread, accounts_not_read=[lane.account] if unread else [])
        history.append(
            (
                execution._coverage_increase_hold(
                    snapshot, environment="PAPER", now_utc=when, from_file=True
                ),
                snapshot,
            )
        )
    assert history[0][0] == "COVERAGE_UNKNOWN"
    assert history[0][1]["all_shares_protected"] is False
    assert history[0][1]["orders_unreadable_accounts"] == [lane.account]
    assert history[1][0] is None
    assert history[1][1]["unprotected_shares_count"] == 0
    assert history[1][1]["natively_protected_shares"] == 0
    assert history[1][1]["synthetically_supervised_shares"] == 0


def test_protected_projections_and_nested_snapshot(tmp_path, monkeypatch):
    """Freeze the same ledger and all reader inputs across PAPER reporting."""
    from pathlib import Path

    from tests.test_closed_loop_compounding_feedback import (
        _make_roundtrip_fills,
        _seed_full_tca_duckdb,
    )

    from tier0_sota.live.tca_parity import run_tca_parity_reconciliation

    monkeypatch.chdir(tmp_path)
    root = Path("manifests")
    root.mkdir()
    db = root / "paper_lane_pa1.duckdb"
    _seed_full_tca_duckdb(
        db,
        _make_roundtrip_fills(
            account="ALPACA_PA1",
            lane_id="L1_ORB_BURST",
            symbol="NVDA",
            entry_px=100.0,
            exit_px=92.0,
            qty=100.0,
            count=4,
        ),
    )
    now = datetime(2026, 11, 30, 16, tzinfo=UTC)

    def protected():
        parity = run_tca_parity_reconciliation(
            manifests_dir=root, compounding_run_id="item913-phase-b"
        )
        cal = json.loads((root / "tca_calibration_manifest.json").read_bytes())
        calibration = {
            k: cal[k]
            for k in (
                "schema_version",
                "paper_only",
                "live_execution_enabled",
                "duckdb_errors",
                "duckdb_tca_rows",
                "parity_within_2x_envelope",
                "liquid_ge10_within_2x_envelope",
                "liquid_ge10_tca_rows",
                "min_liquid_entry_price_usd",
            )
        }
        inputs = {
            k: parity[k]
            for k in ("recommendations", "adverse_execution_cost_bps", "parity_within_2x_envelope")
        }
        fallback = [
            cf.resolve_session_be_plus_fee_bps(root, s) for s in ("RTH", "PRE", "POST", "OVN")
        ]
        policy = cf.build_compounding_feedback_policy(root, now_utc=now)
        assert "NVDA" in policy["symbol_rules"]
        policy_file = root / cf.COMPOUNDING_FEEDBACK_MANIFEST_FILENAME
        result = [
            _encoded(calibration),
            _encoded(inputs),
            _encoded(fallback),
            policy_file.read_bytes(),
        ]
        policy_file.unlink()
        return result

    before = protected()
    # Exercise the reporting route between two independent reads of the frozen ledger.
    _prepare(root, "quarantine")
    farm.evaluate_mtf_decisive_entry(_strong_leader_row(), environment="PAPER", manifest_dir=root)
    (root / cf.COMPOUNDING_FEEDBACK_MANIFEST_FILENAME).unlink()
    after = protected()
    assert before == after
    _prepare(root, "opposite_step")
    snapshot = cf.snapshot_compounding_feedback_policy(root)
    assert snapshot.policy is not None
    public = cf.load_compounding_feedback_policy(root)
    assert public
    public["symbol_rules"]["NVDA"]["side_overrides"]["LONG"] = "QUARANTINED"
    with pytest.raises(TypeError):
        snapshot.policy["symbol_rules"]["NVDA"]["side_overrides"]["LONG"] = "STEPPED_DOWN"
    for frozen in (snapshot, cf.snapshot_compounding_feedback_policy(root)):
        assert (
            cf.evaluate_symbol_feedback_gate(root, "NVDA", side="LONG", policy_snapshot=frozen)[
                "status"
            ]
            == "NEUTRAL"
        )


def test_empty_merit_hashes_match_main(tmp_path):
    record = merit.compute_live_promotion_merit(
        tmp_path, now_utc=datetime(2026, 11, 30, 16, tzinfo=UTC)
    )
    assert (
        record["inputs_hash"] == "3be09901c65e66f2b2ddded723db55ba4cbaf9e88bffbec559122473336d26e4"
    )
    assert (
        record["record_sha256"]
        == "c20edf4e9efb32d102c43c3129f55bb9c7802745fa4d5cd01ae9952610aad94b"
    )


def test_merit_ledger_columns_and_record_fields_match_main(tmp_path):
    clients = tiers._paper_sims()
    sim = clients["ALPACA_PA1"]
    sim.set_asset("NVDA", shortable=True, marginable=True)
    sim.set_price("NVDA", "140.00")
    coordinator = farm.PaperFarmCoordinator(tmp_path, alpaca_clients=clients)
    runner.refresh_accounts(coordinator, sim.now, "RTH", publish=False)
    lane = coordinator.lanes["ALPACA_PA1"]
    entry = lane.submit_guarded_entry(
        symbol="NVDA",
        side="LONG",
        ref_price=Decimal("140"),
        client_order_id="item913",
        session="RTH",
        origin="AUTO_ENTRY",
        now_s=sim.now.timestamp(),
    )
    assert entry is not None
    runner.reconcile_fills(lane)
    with farm.open_bounded_duckdb(lane.duckdb_path, read_only=True) as db:
        columns = {name: sorted(db.table(name).columns) for name, _ in merit._LEDGER_QUERIES}
    record = merit.compute_live_promotion_merit(tmp_path, now_utc=sim.now)
    # Frozen from 0bcef80b, plus Wave 24's two nullable decision lineage columns.
    assert columns == {
        "paper_entry_decisions": [
            "active_stop",
            "adopted_external",
            "adoption_anchor_price",
            "adverse_cut_elapsed_secs",
            "adverse_cut_entry_px",
            "adverse_cut_excursion_bps",
            "adverse_cut_mode",
            "adverse_cut_tolerance_bps",
            "adverse_cut_trigger_px",
            "annual_rate",
            "arrival_price",
            "auto_buy_mode",
            "buy_vol_source",
            "client_order_id",
            "close_cause",
            "closed_at",
            "compounding_feedback_observational_would_block",
            "compounding_feedback_status",
            "consec_buyin_bars",
            "decided_at",
            "decision_price",
            "dossier_hypothesis_id",
            "entry_authority",
            "entry_qty",
            "excluded_from_fit",
            "exit_triggered",
            "initial_stop",
            "lane_aggressiveness_profile",
            "lineage_depth",
            "lineage_parent_id",
            "lineage_root_id",
            "macro_regime",
            "mode4_subpattern",
            "natr_pct",
            "observational_postwall_paper",
            "origin",
            "oto_group_id",
            "parameter_provenance",
            "potential_priority_score",
            "prior_close",
            "reconcile_reverse_state",
            "reverse_queue_state",
            "scan_id",
            "session",
            "side",
            "strategy_assignment",
            "symbol",
            "taken_under_paper_breaker_override",
        ],
        "paper_tca_fills": [
            "account",
            "arrival_price",
            "attribution_status",
            "borrow_bps",
            "borrow_days",
            "borrow_fee_usd",
            "borrow_tier",
            "broker_order_id",
            "causal_quote_status",
            "commission_bps",
            "commission_usd",
            "decision_price",
            "delay_bps",
            "execution_bps",
            "execution_id",
            "fill_price",
            "filled_qty",
            "horizon_price",
            "implementation_shortfall_bps",
            "lane_id",
            "markout_60s_bps",
            "opportunity_bps",
            "order_qty",
            "owner_client_order_id",
            "protective_stop_mode",
            "route",
            "session",
            "side",
            "symbol",
            "taken_under_paper_breaker_override",
            "total_is_usd",
            "total_net_cost_bps",
            "ts_utc",
        ],
        "paper_daily_fuse": [
            "account_id",
            "day",
            "interim_last_equity",
            "interim_start_equity",
            "last_equity",
            "tripped",
        ],
    }
    assert set(record) == {
        "all_paper_trades",
        "computed_at",
        "generator",
        "inputs",
        "inputs_hash",
        "legs",
        "prior_state_sha256",
        "record_sha256",
        "schema",
        "strict_k2_filtered_paper_trades",
        "thresholds",
        "valid_until",
    }
    assert set(record["legs"]) == {"LONG", "SHORT"}
    for leg in record["legs"].values():
        assert set(leg) == {
            "all_paper_trades",
            "capital_step",
            "criteria",
            "evidence_floor",
            "evidence_oldest_at",
            "merit",
            "reasons",
            "strict_k2_filtered_paper_trades",
            "unattributed_ledger_rows",
        }
