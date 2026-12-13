"""Item 913 phase A. Preserve the entire decision and wire request on both venues."""

from __future__ import annotations

import json
from dataclasses import replace
from datetime import UTC, datetime
from decimal import Decimal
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
from tier0_sota.live import paper_farm as farm
from tier0_sota.live import scanner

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
def test_only_reporting_fields_change(tmp_path, case, state, reason, environment):
    root = tmp_path / "baseline"
    _prepare(root, case)
    with (
        patch.object(scanner, "paper_feedback_policy_tags", return_value={}),
        patch.object(farm, "paper_feedback_policy_tags", return_value={}),
    ):
        before = _exercise(root, environment, case)
    observed = tmp_path / "observed"
    _prepare(observed, case)
    after = _exercise(observed, environment, case)
    held = reason is not None or (case == "quarantine" and environment == "LIVE")
    assert (before["entry"] is None) == held
    assert bool(before["wire"]) != held
    account = "ALPACA_PA1" if environment == "PAPER" else "ALPACA_LIVE1"
    assert after["calls"] == [
        ("NVDA", account, side, environment) for side in ["BUY", "BUY", *([None] * 5)]
    ]
    if environment == "PAPER":
        for name in ("scanner", "quality", "decision", "sizing", "entry"):
            row = after[name]
            if name == "entry" and held:
                assert row is None
                continue
            tag = row.pop(TAG)
            assert tag["file_state"] == state
            assert tag["file_reason"] == (reason if state == "CORRUPT" else None)
            verdict = tag["verdict"]
            assert verdict["lane_account"] == account
            assert verdict["side"] == ("BUY" if name == "scanner" else None)
            assert tag["effect"]["leverage_used"] == "UNKNOWN"
            assert verdict["status"] == row["compounding_feedback_status"]
            assert verdict["would_block"] == (held or case == "quarantine")
            if case == "opposite_step":
                assert verdict["status"] == ("NEUTRAL" if name == "scanner" else "STEPPED_DOWN")
            if case == "lane_promotion":
                assert verdict["status"] == "PROMOTED_WINNER"
            if name in ("scanner", "decision", "sizing"):
                assert Decimal(verdict["multiplier"]) == Decimal(
                    str(row["compounding_notional_multiplier"])
                )
                if case == "explicit_zero" and name == "sizing":
                    # The gate permitted leverage. An independent zero hold refused sizing.
                    assert verdict["auto_leverage_allowed"] is True
                    assert row["auto_leverage_allowed"] is False
                else:
                    assert verdict["auto_leverage_allowed"] is row.get(
                        "compounding_auto_leverage_allowed", row.get("auto_leverage_allowed")
                    )
            if reason:
                assert verdict["reason"] == reason
            if name in ("decision", "sizing"):
                assert tag["effect"]["admitted"] is row["admitted"]
                assert tag["effect"]["hold_reasons"] == row["disarm_reasons"]
                assert row["admitted"] is (not held and case != "explicit_zero")
                if case == "explicit_zero":
                    assert row["disarm_reasons"] == ["FEEDBACK_NOTIONAL_ZERO"]
            if name == "sizing" and row["admitted"]:
                assert Decimal(tag["effect"]["sizing_multiplier_applied"]) == (
                    Decimal("0.35") if case in ("step", "opposite_step") else 1
                )
                if case in ("clean", "missing", "quarantine", "step"):
                    assert row["max_notional_pct"] == Decimal(
                        {"missing": "0.65", "step": "0.1400"}.get(case, "0.40")
                    )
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
    scan.update(
        cf.paper_feedback_policy_tags(
            None,
            environment="PAPER",
            stage="scan",
            snapshot=cf.snapshot_compounding_feedback_policy(root),
        )
    )
    run = tiers._run_p3_supervisor(
        tmp_path, tiers._paper_sims(), session="RTH", ticks=2, scan_doc=scan
    )
    assert run.status[TAG]["file_state"] == state
    assert run.status[TAG]["file_reason"] == (reason if state == "CORRUPT" else None)
    assert run.status[TAG]["effect"]["admitted"] == "UNKNOWN"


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
            patch.object(scanner, "paper_feedback_policy_tags", return_value={}),
            patch.object(farm, "paper_feedback_policy_tags", return_value={}),
        ):
            before = stage(row, manifest_dir=tmp_path, **options)
        result = stage(row, manifest_dir=tmp_path, **options)
        assert TAG not in result
        assert _encoded(before) == _encoded(result)


@pytest.mark.parametrize("lane,expected", [("ALPACA_PA1", "0.1400"), ("ALPACA_PA2", "0.2275")])
def test_long_scan_and_side_omitted_farm_keep_their_own_verdict(tmp_path, lane, expected):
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
        assert out[TAG]["verdict"]["side"] is None
        assert out[TAG]["verdict"]["status"] == "STEPPED_DOWN"
        assert out[TAG]["verdict"]["auto_leverage_allowed"] is False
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
    assert plan.feedback_policy_tags()[TAG]["file_state"] == "VALID"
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
    with farm.open_bounded_duckdb(lane.duckdb_path, read_only=True) as db:
        assert db.execute("SELECT strategy_assignment FROM paper_entry_decisions").fetchall() == [
            (plan.model_dump_json(),)
        ]


def test_observer_keeps_strict_scoring_and_scan_read_count(tmp_path, monkeypatch):
    now = datetime(2026, 12, 1, 14, 35, tzinfo=UTC)
    root = tmp_path / "manifests"
    output = root / "live_whole_market_movers_manifest.json"
    _write_policy(root, _policy({"CBRS": _rule("QUARANTINED", 0.0)}))
    monkeypatch.setattr(scanner, "_load_persymbol_mtf_playback_lookup", lambda *a, **kw: {})
    monkeypatch.setattr(scanner, "load_historical_edge_bridge", lambda **kw: ({}, {}))
    observer = snapshots._offline_scanner(tmp_path, now)
    assert observer.environment is None
    rank = scanner.build_grand_market_ranking

    def run(sc):
        with snapshots._counting_policy_reads(monkeypatch, root) as reads:

            def check_ranking(*args, **kwargs):
                # One snapshot for scan entries, then a separate one for ranking.
                assert reads.status_loads == 1
                result = rank(*args, **kwargs)
                assert reads.status_loads == 2
                return result

            with patch.object(scanner, "build_grand_market_ranking", check_ranking):
                doc = sc.scan(top_k=10, output_path=output, now_utc=now)
            # Four additional, pre-existing break-even fee lookups.
            assert reads.status_loads == 2 and reads.policy_loads == 6
        return doc

    before = run(observer)
    after = run(replace(observer, paper_feedback_reporting=True))
    assert after[TAG]["file_state"] == "VALID"
    for pool in (
        "entries",
        "early_stage_ignition_movers",
        "full_market_top_movers",
        "first_hint_unusual_volume_movers",
        "unusual_volume_anomalies",
    ):
        assert all(row[TAG]["file_state"] == "VALID" for row in after[pool])
    for hint in after["unusual_volume_anomalies"]:
        assert hint[TAG]["effect"]["stage"] == "first_hint_without_policy"
        assert hint[TAG]["verdict"]["status"] == hint["compounding_feedback_status"]
    refused = after["grand_market_ranking"]["disarmed_candidates"]
    assert any(row["symbol"] == "CBRS" and row[TAG]["file_state"] == "VALID" for row in refused)

    def strip_tags(value):
        if isinstance(value, dict):
            return {k: strip_tags(v) for k, v in value.items() if k != TAG}
        if isinstance(value, list):
            return [strip_tags(v) for v in value]
        return value

    # The market-data budgeter's per-request counters advance each time.
    before.pop("market_data_budgeter")
    after.pop("market_data_budgeter")
    assert strip_tags(after) == before
