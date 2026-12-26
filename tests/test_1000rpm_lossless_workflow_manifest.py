"""Tests for Unified 1000 RPM Lossless Workflow Manifest & 1000 RPM defaults."""

from __future__ import annotations

import json
import math
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from pydantic import ValidationError
from scripts import generate_1000rpm_lossless_manifest as gen_cli

from tier0_sota.live import paper_farm as pf
from tier0_sota.live.performance import PaperPerformanceAggregator
from tier0_sota.live.workflow_manifest import (
    EXPECTED_RISK_SHA256,
    WORKFLOW_MANIFEST_FILENAME,
    WORKFLOW_MANIFEST_SCHEMA,
    GrandRankingGainProtectV1,
    WorkflowManifestV1,
    build_1000rpm_lossless_workflow_manifest,
    write_1000rpm_lossless_workflow_manifest,
)


def _write_json(path: Path, doc: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc, indent=2), encoding="utf-8")


def _seed_full_disk_z_fixture(root: Path, now: datetime) -> None:
    now_iso = now.isoformat()
    m_dir = root / "manifests"
    l_dir = root / "live" / "manifests"

    _write_json(
        l_dir / "lossless_coverage_manifest.json",
        {
            "schema_version": "tier0.lossless-coverage.v1",
            "generated_at_utc": now_iso,
            "environment": "LIVE",
            "paper_only": False,
            "live_execution_enabled": False,
            "session": "OVERNIGHT",
            "all_shares_protected": True,
            "position_shares_total": 1,
            "natively_protected_shares": 0,
            "synthetically_supervised_shares": 1,
            "unprotected_shares_count": 0,
            "fractional_unprotected_qty": "0",
            "share_protection_table": [
                {
                    "account": "ALPACA_LIVE1",
                    "symbol": "SOXL",
                    "side": "LONG",
                    "position_qty": "1",
                    "whole_shares": 1,
                    "resting_stop_shares": 0,
                    "natively_protected_shares": 0,
                    "synthetically_supervised_shares": 1,
                    "unprotected_shares_count": 0,
                    "mode": "SYNTHETIC_TICK_SUPERVISED",
                    "native_stop_waiting_for_price": True,
                    "protection_fault_code": None,
                    "protection_fault_count": 0,
                }
            ],
            "rate_budget": {
                "ALPACA_LIVE1": {
                    "used_rpm_60s": 55,
                    "max_rpm": 1000,
                    "entry_modify_rpm_budget": 900,
                    "exit_reserve_rpm": 100,
                }
            },
            "entry_hold": {"held": False, "cause": None, "positions": [], "holds_total": 2},
            "last_feed_trade_utc": {"boats": now_iso},
        },
    )
    _write_json(
        l_dir / "paper_farm_execution_status.json",
        {
            "generated_at_utc": now_iso,
            "status": "SUPERVISING",
            "active_session": "OVERNIGHT",
            "streams": ["sip", "boats"],
            "active_positions": [
                {
                    "symbol": "SOXL",
                    "account": "ALPACA_LIVE1",
                    "side": "LONG",
                    "qty": 1,
                    "entry_price": 38.45,
                    "initial_stop": 38.07,
                    "active_stop": 38.76,
                    "peak_favorable_px": 38.97,
                    "lock_tier": 2,
                    "trailing_schedule": "tight_near_lossless",
                    "execution_mechanism": "SYNTHETIC_BOATS_COLLARED_LIMIT",
                    "fast_sell_armed": True,
                    "peak_reverse_armed": False,
                    "reverse_trigger_px": 39.40,
                    "rapid_reentry_ready": True,
                    "reentry_eligible_after_utc": (now + timedelta(seconds=45)).isoformat(),
                }
            ],
            "rate_budget_live_rpm": {
                "per_account": {
                    "ALPACA_LIVE1": {
                        "lane_id": "LV1_LOSSLESS_TRAIL",
                        "venue_profile": "ALPACA_LIVE_PRO_LINE_1000",
                        "used_rpm_60s": 55,
                        "max_rpm": 1000,
                        "entry_modify_budget_rpm": 900,
                        "exit_reserve_rpm": 100,
                        "utilization_pct": 5.5,
                    }
                }
            },
            "reentry_cooldowns": {},
            "reverse_candidates": [],
            "auto_reverses_dispatched_total": 1,
            "rapid_reentries_admitted_total": 2,
            "reentry_cooldown_blocks_total": 4,
        },
    )
    _write_json(
        l_dir / "live_promotion_state.json",
        {
            "schema": "tier0.live-promotion-state.v1",
            "updated_at": now_iso,
            "legs": {
                "LONG": {
                    "status": "PAPER",
                    "hold_reasons": ["NO_MERIT_RECORD_YET"],
                    "capital_step": {"index": 0, "name": "MICRO_LIVE", "max_qty": 1},
                },
                "SHORT": {
                    "status": "PAPER",
                    "hold_reasons": ["NO_MERIT_RECORD_YET"],
                    "capital_step": {"index": 0, "name": "MICRO_LIVE", "max_qty": 1},
                },
            },
        },
    )
    _write_json(
        m_dir / "live_account_tier1_telemetry_manifest.json",
        {
            "schema_version": "tier0.live-account-tier1-telemetry.v1",
            "generated_at_utc": now_iso,
            "live_open_positions_count": 1,
            "open_orders": [],
        },
    )
    _write_json(
        m_dir / "lossless_coverage_manifest.json",
        {
            "schema_version": "tier0.lossless-coverage.v1",
            "generated_at_utc": now_iso,
            "environment": "PAPER",
            "paper_only": True,
            "live_execution_enabled": False,
            "session": "OVERNIGHT",
            "all_shares_protected": True,
            "position_shares_total": 204,
            "natively_protected_shares": 0,
            "synthetically_supervised_shares": 204,
            "unprotected_shares_count": 0,
            "fractional_unprotected_qty": "0",
            "share_protection_table": [
                {
                    "account": "ALPACA_PA3",
                    "symbol": "SOXS",
                    "side": "LONG",
                    "position_qty": "204",
                    "whole_shares": 204,
                    "resting_stop_shares": 0,
                    "natively_protected_shares": 0,
                    "synthetically_supervised_shares": 204,
                    "unprotected_shares_count": 0,
                    "mode": "SYNTHETIC_TICK_SUPERVISED",
                    "protection_fault_code": None,
                    "protection_fault_count": 0,
                }
            ],
            "rate_budget": {
                "ALPACA_PA1": {
                    "used_rpm_60s": 54,
                    "max_rpm": 1000,
                    "entry_modify_rpm_budget": 900,
                    "exit_reserve_rpm": 100,
                },
                "ALPACA_PA2": {
                    "used_rpm_60s": 52,
                    "max_rpm": 1000,
                    "entry_modify_rpm_budget": 900,
                    "exit_reserve_rpm": 100,
                },
                "ALPACA_PA3": {
                    "used_rpm_60s": 59,
                    "max_rpm": 1000,
                    "entry_modify_rpm_budget": 900,
                    "exit_reserve_rpm": 100,
                },
            },
            "entry_hold": {"held": False, "cause": None, "positions": [], "holds_total": 10},
            "last_feed_trade_utc": {"boats": now_iso},
        },
    )
    _write_json(
        m_dir / "paper_farm_execution_status.json",
        {
            "generated_at_utc": now_iso,
            "status": "SUPERVISING",
            "active_session": "OVERNIGHT",
            "hold_reason_detail": "none",
            "streams": ["sip", "boats"],
            "active_positions": [
                {
                    "symbol": "SOXS",
                    "account": "ALPACA_PA3",
                    "side": "LONG",
                    "qty": 204,
                    "entry_price": 8.00,
                    "initial_stop": 7.92,
                    "active_stop": 8.02,
                    "peak_favorable_px": 8.15,
                    "lock_tier": 1,
                    "trailing_schedule": "baseline",
                    "execution_mechanism": "SYNTHETIC_BOATS_COLLARED_LIMIT",
                    "fast_sell_armed": False,
                    "peak_reverse_armed": False,
                }
            ],
            "rate_budget_live_rpm": {
                "per_account": {
                    "ALPACA_PA1": {
                        "lane_id": "L1_ORB_BURST",
                        "venue_profile": "ALPACA_PAPER_1000",
                        "used_rpm_60s": 54,
                        "max_rpm": 1000,
                        "entry_modify_budget_rpm": 900,
                        "exit_reserve_rpm": 100,
                        "utilization_pct": 5.4,
                    },
                    "ALPACA_PA2": {
                        "lane_id": "L2_STRUCTURAL_TREND",
                        "venue_profile": "ALPACA_PAPER_1000",
                        "used_rpm_60s": 52,
                        "max_rpm": 1000,
                        "entry_modify_budget_rpm": 900,
                        "exit_reserve_rpm": 100,
                        "utilization_pct": 5.2,
                    },
                    "ALPACA_PA3": {
                        "lane_id": "L3_AVWAP_TIGHT_LOCK",
                        "venue_profile": "ALPACA_PAPER_1000",
                        "used_rpm_60s": 59,
                        "max_rpm": 1000,
                        "entry_modify_budget_rpm": 900,
                        "exit_reserve_rpm": 100,
                        "utilization_pct": 5.9,
                    },
                }
            },
            "reentry_cooldowns": {
                "SNDK": {
                    "account": "ALPACA_PA1",
                    "reentry_eligible": False,
                    "cooldown_remaining_secs": 28.5,
                }
            },
            "reverse_candidates": ["SNDK"],
            "auto_reverses_dispatched_total": 2,
            "rapid_reentries_admitted_total": 7,
            "reentry_cooldown_blocks_total": 96,
        },
    )
    _write_json(
        m_dir / "paper_farm_live_performance_manifest.json",
        {
            "schema_version": "tier0.paper-farm-live-performance.v1",
            "generated_at_utc": now_iso,
            "alpaca_venue_profile": "ALPACA_PAPER_1000",
            "per_lane": {},
        },
    )
    _write_json(
        m_dir / "ibkr_du_4002_live_automation_status.json",
        {
            "schema_version": "tier0.ibkr-paper-lane.v1",
            "generated_at_utc": now_iso,
            "account_alias": "IBKR_DU_4002",
            "ready": True,
            "rate_budget_max_rpm": 3000,
            "exit_reserve_rpm": 300,
            "entry_modify_rpm_budget": 2700,
        },
    )
    _write_json(
        m_dir / "tv_sota_pack" / "tv_compounding_manifest.json",
        {
            "schema_version": "tier0.tv-compounding-manifest.v1",
            "generated_at_et": now_iso,
            "venue_profile": "ALPACA_PAPER_1000",
            "semi_auto_confirmed": False,
            "tickets_count": 2,
            "ready_tickets_count": 0,
            "staged_presets_total": 1,
            "tv_cloud_mcp_sync_summary": {"cloud_watchlist_symbol_count": 67},
            "paper_farm_lanes_summary": {"ready_for_operator_confirm_count": 1},
        },
    )
    _write_json(
        m_dir / "tv_sota_pack" / "staged_tv_presets.json",
        {
            "schema_version": "tier0.staged-tv-presets.v1",
            "updated_at_utc": now_iso,
            "presets": [
                {
                    "symbol": "SOXL",
                    "data_source": "alpaca_boats",
                    "trigger_price": 38.32,
                    "quote": {
                        "entry_ref": 38.32,
                        "sip_reference_price": 35.86,
                        "boats_vs_sip_delta_usd": 2.46,
                        "boats_vs_sip_delta_bps": 686.0,
                    },
                }
            ],
        },
    )
    from tests.tv_pack_fixtures import complete_pack

    complete_pack(m_dir / "tv_sota_pack", now)
    _write_json(
        m_dir / "live_whole_market_movers_manifest.json",
        {"schema_version": "tier0.whole-market-movers.v2", "generated_at_utc": now_iso},
    )
    _write_json(
        m_dir / "h119_prewall_dossier.json",
        {
            "schema_version": "tier0.h119.dossier.v1",
            "generated_at_utc": now_iso,
            "hypothesis_id": "H119_CAUSAL_DECISION_REGIME_AGREEMENT_GATE_V1",
            "verdict": "DISCARD",
            "per_leg_verdict": {"LONG": "DISCARD", "SHORT": "DISCARD"},
            "prewall_cutoff_iso": "2026-10-15",
            "risk_kernel_sha256": EXPECTED_RISK_SHA256,
            "unprotected_shares_count": 0,
        },
    )


def test_workflow_manifest_happy_path_and_wave7_fields(
    tmp_path: Path, subtests: pytest.Subtests
) -> None:
    now = datetime(2026, 11, 30, 3, 25, 0, tzinfo=UTC)
    _seed_full_disk_z_fixture(tmp_path, now)

    doc = build_1000rpm_lossless_workflow_manifest(data_root=tmp_path, now_utc=now)
    validated = WorkflowManifestV1.model_validate(doc)
    assert validated.schema_version == WORKFLOW_MANIFEST_SCHEMA
    assert validated.manifest_health == "OK"
    assert validated.paper_only_enforced is True
    assert validated.live_execution_enabled is False
    assert validated.risk_kernel_sha256 == EXPECTED_RISK_SHA256

    assert validated.venues.live_max_rpm == 1000
    assert validated.venues.live_exit_reserve_rpm == 100
    assert validated.venues.live_used_rpm_60s == 55
    assert validated.venues.paper_combined_max_rpm == 6000
    assert validated.venues.paper_combined_exit_reserve_rpm == 600
    assert validated.venues.paper_alpaca_used_rpm_60s == 165
    assert validated.venues.ibkr_gateway_ready is True

    assert validated.lossless_trailing.be_fee_protected_count == 2
    assert validated.lossless_trailing.auto_gain_lock_tiers.tier_1_be_fee_count == 1
    assert validated.lossless_trailing.auto_gain_lock_tiers.tier_2_1r_lock_count == 1
    assert validated.lossless_trailing.all_shares_protected is True
    assert validated.lossless_trailing.unprotected_shares_count == 0
    assert (
        validated.lossless_trailing.reentry_cooldowns["PAPER:SNDK"]["cooldown_remaining_secs"]
        == 28.5
    )
    live_pos = next(
        p for p in validated.lossless_trailing.protected_positions if p.environment == "LIVE"
    )
    assert live_pos.reverse_trigger_px == 39.40
    assert live_pos.rapid_reentry_ready is True

    assert validated.coverage.live.native_stop_waiting_for_price_shares == 1
    assert validated.coverage.live.native_stop_waiting_source == "explicit"
    assert validated.coverage.paper.entry_hold["hold_reason_detail"] == "none"

    assert validated.feeds.delta_status == "COMPUTED"
    assert validated.feeds.delta_bps == 686.0
    assert validated.feeds.delta_usd == 2.46
    assert validated.tiers.tier3_merit_gate["h119_regime_gate"]["verdict"] == "DISCARD"
    assert validated.tiers.tier3_merit_gate["h119_regime_gate"]["ready_for_tier3"] is False
    assert validated.decision_quality_scarcity.live_active_slots_count == 1
    assert validated.decision_quality_scarcity.paper_active_slots_count == 1
    assert validated.decision_quality_scarcity.live_rpm_budget_max == 1000
    assert validated.decision_quality_scarcity.live_rpm_headroom_per_active_slot == 845.0
    assert validated.decision_quality_scarcity.mtf_manifest_present is False
    assert validated.decision_quality_scarcity.mtf_intervals == ["1m", "5m", "15m", "1h", "1D"]
    pack = tmp_path / "manifests" / "tv_sota_pack"
    path = pack / "tv_compounding_manifest.json"
    comp = json.loads(path.read_bytes())
    with subtests.test("local figures complete without a cloud count"):
        comp["tv_cloud_mcp_sync_summary"] = {"present": True, "cloud_watchlist_symbol_count": None}
        _write_json(path, comp)
        doc = build_1000rpm_lossless_workflow_manifest(data_root=tmp_path, now_utc=now)
        tv = doc["tiers"]["tier2_tv_half_auto"]
        assert tv["ready_tickets_count"] == 0
        assert tv["cloud_watchlist_symbol_count"] is None
        assert tv["reason"] is None
    with subtests.test("missing local count"):
        del comp["ready_tickets_count"]
        _write_json(path, comp)
        doc = build_1000rpm_lossless_workflow_manifest(data_root=tmp_path, now_utc=now)
        assert doc["tiers"]["tier2_tv_half_auto"]["reason"] == "MISSING_TV_FIGURES"
    receipt = pack / "tv_mcp_sync_receipt.json"
    _write_json(receipt, {"error": "REFRESH_FAILED"})
    failed = build_1000rpm_lossless_workflow_manifest(data_root=tmp_path, now_utc=now)
    tv = failed["tiers"]["tier2_tv_half_auto"]
    assert tv["tickets_count"] is None and tv["reason"] == "REFRESH_FAILED"
    assert failed["feeds"]["delta_bps"] is None


def test_fresh_execution_status_reports_persistent_reconcile_failure(tmp_path: Path) -> None:
    now = datetime(2026, 11, 30, 3, 25, tzinfo=UTC)
    _seed_full_disk_z_fixture(tmp_path, now)
    path = tmp_path / "manifests" / "paper_farm_execution_status.json"
    status = json.loads(path.read_text(encoding="utf-8"))
    for reconcile_status in ("RETRYING", "FAILING", "OK"):
        status["reconcile_health"] = {
            "status": reconcile_status,
            "last_error_type": "PermissionError",
        }
        _write_json(path, status)
        doc = build_1000rpm_lossless_workflow_manifest(data_root=tmp_path, now_utc=now)
        if reconcile_status == "FAILING":
            assert doc["manifest_health"] == "DEGRADED"
            assert doc["degraded_reasons"] == ["paper_reconcile_failing:PermissionError"]
        else:
            assert doc["manifest_health"] == "OK"
            assert doc["degraded_reasons"] == []

    path.write_text("null", encoding="utf-8")
    doc = build_1000rpm_lossless_workflow_manifest(data_root=tmp_path, now_utc=now)
    assert "corrupt:paper_execution_status" in doc["degraded_reasons"]


def test_workflow_manifest_fail_closed_missing_stale_and_sha_mismatch(tmp_path: Path) -> None:
    now = datetime(2026, 11, 30, 3, 25, 0, tzinfo=UTC)

    # 1. Missing all Disk-Z inputs -> INCOMPLETE & all_shares_protected=False
    empty_doc = build_1000rpm_lossless_workflow_manifest(data_root=tmp_path / "empty", now_utc=now)
    assert empty_doc["manifest_health"] == "INCOMPLETE"
    assert empty_doc["coverage"]["live"]["available"] is False
    assert empty_doc["coverage"]["paper"]["available"] is False
    assert empty_doc["lossless_trailing"]["all_shares_protected"] is False
    assert empty_doc["tiers"]["tier1_protective"]["owner_lineage_enabled"] is False
    assert "missing:live_lossless_coverage" in empty_doc["degraded_reasons"]

    # 2. Stale runtime inputs -> DEGRADED & stale=True
    _seed_full_disk_z_fixture(tmp_path / "stale", now - timedelta(seconds=600))
    stale_doc = build_1000rpm_lossless_workflow_manifest(
        data_root=tmp_path / "stale", now_utc=now, max_age_secs=300.0
    )
    assert stale_doc["manifest_health"] == "DEGRADED"
    assert stale_doc["coverage"]["live"]["stale"] is True
    assert "stale:live_lossless_coverage" in stale_doc["degraded_reasons"]

    # 3. Tampered risk.py SHA -> RuntimeError
    bad_risk = tmp_path / "risk.py"
    bad_risk.write_text("# tampered\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="SHA-256 mismatch"):
        build_1000rpm_lossless_workflow_manifest(
            data_root=tmp_path / "stale", now_utc=now, risk_path=bad_risk
        )

    # 4. Extra unknown top-level key rejected by ConfigDict(extra="forbid")
    forged = dict(stale_doc)
    forged["unexpected_field"] = 123
    with pytest.raises(ValidationError):
        WorkflowManifestV1.model_validate(forged)


def test_workflow_manifest_cli_and_performance_auto_emission(tmp_path: Path, capsys) -> None:
    now = datetime.now(UTC)
    _seed_full_disk_z_fixture(tmp_path, now)
    out_file = tmp_path / "manifests" / WORKFLOW_MANIFEST_FILENAME

    rc = gen_cli.main(["--data-root", str(tmp_path), "--json", "--strict"])
    assert rc == 0
    cli_out = json.loads(capsys.readouterr().out)
    assert cli_out["WORKFLOW_MANIFEST_OK"] == 1
    assert cli_out["manifest_health"] == "OK"
    assert out_file.is_file()

    # Degraded/incomplete run returns exit code 2 under --strict.
    rc_bad = gen_cli.main(["--data-root", str(tmp_path / "missing"), "--strict"])
    assert rc_bad == 2

    # PaperPerformanceAggregator automatically emits 1000rpm_lossless_workflow_manifest.json
    # and defaults missing lane status metadata to ALPACA_PAPER_1000 / 1000 / 100.
    perf_dir = tmp_path / "perf_only" / "manifests"
    perf_dir.mkdir(parents=True)
    perf_doc = PaperPerformanceAggregator(perf_dir).aggregate()
    assert perf_doc["alpaca_venue_profile"] == "ALPACA_PAPER_1000"
    assert perf_doc["per_lane"]["ALPACA_PA1"]["venue_profile"] == "ALPACA_PAPER_1000"
    assert perf_doc["per_lane"]["ALPACA_PA1"]["rate_budget_max_rpm"] == 1000
    assert perf_doc["per_lane"]["ALPACA_PA1"]["exit_reserve_rpm"] == 100
    assert (perf_dir / WORKFLOW_MANIFEST_FILENAME).is_file()

    # Atomic writer helper round-trip works independently.
    written_path, _ = write_1000rpm_lossless_workflow_manifest(data_root=tmp_path, now_utc=now)
    assert written_path == out_file


def test_workflow_manifest_owner_lineage_fail_closed_and_split_brain_safety(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    now = datetime(2026, 11, 30, 3, 25, 0, tzinfo=UTC)

    # 1a. Missing live_cov / live_exec -> owner_lineage_enabled MUST be False (never True).
    empty_doc = build_1000rpm_lossless_workflow_manifest(data_root=tmp_path / "empty", now_utc=now)
    assert empty_doc["tiers"]["tier1_protective"]["owner_lineage_enabled"] is False

    # 1b. LIVE_LINEAGE_ENTRIES_ENABLED=False in paper_farm -> False when telemetry omits key.
    _seed_full_disk_z_fixture(tmp_path / "gate_off", now)
    monkeypatch.setattr(pf, "LIVE_LINEAGE_ENTRIES_ENABLED", False)
    gate_off_doc = build_1000rpm_lossless_workflow_manifest(
        data_root=tmp_path / "gate_off", now_utc=now
    )
    assert gate_off_doc["tiers"]["tier1_protective"]["owner_lineage_enabled"] is False

    # 1c. Runtime live_exec["owner_lineage_enabled"]=False overrides LIVE_LINEAGE_ENTRIES_ENABLED.
    monkeypatch.setattr(pf, "LIVE_LINEAGE_ENTRIES_ENABLED", True)
    _seed_full_disk_z_fixture(tmp_path / "exec_off", now)
    live_exec_path = (
        tmp_path / "exec_off" / "live" / "manifests" / "paper_farm_execution_status.json"
    )
    live_exec_data = json.loads(live_exec_path.read_text(encoding="utf-8"))
    live_exec_data["owner_lineage_enabled"] = False
    _write_json(live_exec_path, live_exec_data)
    exec_off_doc = build_1000rpm_lossless_workflow_manifest(
        data_root=tmp_path / "exec_off", now_utc=now
    )
    assert exec_off_doc["tiers"]["tier1_protective"]["owner_lineage_enabled"] is False

    # 1d. Runtime live_exec["owner_lineage_enabled"]=True surfaces True when live_cov agrees/omits.
    live_exec_data["owner_lineage_enabled"] = True
    _write_json(live_exec_path, live_exec_data)
    exec_on_doc = build_1000rpm_lossless_workflow_manifest(
        data_root=tmp_path / "exec_off", now_utc=now
    )
    assert exec_on_doc["tiers"]["tier1_protective"]["owner_lineage_enabled"] is True

    # 2a. Split-brain live_execution_enabled (live_cov=False, live_exec=True) degrades.
    _seed_full_disk_z_fixture(tmp_path / "split_exec", now)
    split_exec_path = (
        tmp_path / "split_exec" / "live" / "manifests" / "paper_farm_execution_status.json"
    )
    split_exec_data = json.loads(split_exec_path.read_text(encoding="utf-8"))
    split_exec_data["live_execution_enabled"] = True
    _write_json(split_exec_path, split_exec_data)
    split_doc = build_1000rpm_lossless_workflow_manifest(
        data_root=tmp_path / "split_exec", now_utc=now
    )
    assert split_doc["live_execution_enabled"] is True
    assert split_doc["paper_only_enforced"] is False
    assert split_doc["manifest_health"] == "DEGRADED"
    assert "live_execution_enabled_mismatch" in split_doc["degraded_reasons"]
    assert "paper_only_not_enforced" in split_doc["degraded_reasons"]

    # 2b. paper_cov["paper_only"]=False degrades manifest with paper_only_not_enforced.
    _seed_full_disk_z_fixture(tmp_path / "paper_false", now)
    paper_cov_path = tmp_path / "paper_false" / "manifests" / "lossless_coverage_manifest.json"
    paper_cov_data = json.loads(paper_cov_path.read_text(encoding="utf-8"))
    paper_cov_data["paper_only"] = False
    _write_json(paper_cov_path, paper_cov_data)
    paper_false_doc = build_1000rpm_lossless_workflow_manifest(
        data_root=tmp_path / "paper_false", now_utc=now
    )
    assert paper_false_doc["paper_only_enforced"] is False
    assert paper_false_doc["manifest_health"] == "DEGRADED"
    assert "paper_only_not_enforced" in paper_false_doc["degraded_reasons"]


def test_workflow_manifest_preserves_dict_hold_reason_detail(tmp_path: Path) -> None:
    now = datetime(2026, 11, 30, 3, 25, 0, tzinfo=UTC)
    _seed_full_disk_z_fixture(tmp_path, now)
    paper_exec_path = tmp_path / "manifests" / "paper_farm_execution_status.json"
    paper_exec_data = json.loads(paper_exec_path.read_text(encoding="utf-8"))
    detail_payload = {
        "ANT": {"symbol": "ANT", "reason": "NO_AVAILABLE_LANE", "tier": "PAPER"},
        "NVDA": {"symbol": "NVDA", "reason": "DIRECTION_REGIME_MISMATCH", "tier": "PAPER"},
    }
    paper_exec_data["hold_reason_detail"] = detail_payload
    _write_json(paper_exec_path, paper_exec_data)

    doc = build_1000rpm_lossless_workflow_manifest(data_root=tmp_path, now_utc=now)
    validated = WorkflowManifestV1.model_validate(doc)
    assert validated.coverage.paper.entry_hold["hold_reason_detail"] == detail_payload


def test_workflow_manifest_rejects_nan_and_infinity_strict_rfc8259(tmp_path: Path) -> None:
    now = datetime(2026, 11, 30, 3, 25, 0, tzinfo=UTC)
    _seed_full_disk_z_fixture(tmp_path, now)

    live_cov_path = tmp_path / "live" / "manifests" / "lossless_coverage_manifest.json"
    live_cov_data = json.loads(live_cov_path.read_text(encoding="utf-8"))
    live_cov_data["share_protection_table"][0]["position_qty"] = "NaN"
    _write_json(live_cov_path, live_cov_data)

    live_exec_path = tmp_path / "live" / "manifests" / "paper_farm_execution_status.json"
    live_exec_data = json.loads(live_exec_path.read_text(encoding="utf-8"))
    live_exec_data["active_positions"][0]["qty"] = "NaN"
    live_exec_data["active_positions"][0]["entry_price"] = "inf"
    live_exec_data["active_positions"][0]["reverse_trigger_px"] = "-Infinity"
    live_exec_data["reentry_cooldowns"] = {"SOXL": {"cooldown_remaining_secs": float("nan")}}
    _write_json(live_exec_path, live_exec_data)

    staged_path = tmp_path / "manifests" / "tv_sota_pack" / "staged_tv_presets.json"
    staged_data = json.loads(staged_path.read_text(encoding="utf-8"))
    staged_data["presets"][0]["trigger_price"] = "nan"
    staged_data["presets"][0]["quote"]["entry_ref"] = "nan"
    staged_data["presets"][0]["quote"]["boats_vs_sip_delta_bps"] = float("inf")
    _write_json(staged_path, staged_data)

    out_path, payload = write_1000rpm_lossless_workflow_manifest(data_root=tmp_path, now_utc=now)

    def _reject_non_rfc8259(token: str) -> None:
        raise ValueError(f"Non-RFC8259 JSON constant: {token}")

    strict_loaded = json.loads(
        out_path.read_text(encoding="utf-8"), parse_constant=_reject_non_rfc8259
    )
    assert strict_loaded["lossless_trailing"]["protected_positions"][0]["qty"] == 0.0
    assert strict_loaded["lossless_trailing"]["protected_positions"][0]["entry_price"] is None
    assert strict_loaded["feeds"]["delta_bps"] is None

    # Direct Pydantic validation rejects NaN/Inf on float fields.
    bad_payload = json.loads(json.dumps(payload))
    bad_payload["feeds"]["delta_bps"] = math.nan
    with pytest.raises(ValidationError):
        WorkflowManifestV1.model_validate(bad_payload)


def test_workflow_manifest_rejects_fractional_and_negative_unprotected_shares(
    tmp_path: Path,
) -> None:
    now = datetime(2026, 11, 30, 3, 25, 0, tzinfo=UTC)

    # Fractional float 0.5 must NOT truncate to 0; marks coverage incomplete & unprotected.
    _seed_full_disk_z_fixture(tmp_path / "frac", now)
    frac_cov_path = tmp_path / "frac" / "live" / "manifests" / "lossless_coverage_manifest.json"
    frac_cov = json.loads(frac_cov_path.read_text(encoding="utf-8"))
    frac_cov["unprotected_shares_count"] = 0.5
    frac_cov["all_shares_protected"] = True
    _write_json(frac_cov_path, frac_cov)
    frac_doc = build_1000rpm_lossless_workflow_manifest(data_root=tmp_path / "frac", now_utc=now)
    assert frac_doc["coverage"]["live"]["complete"] is False
    assert frac_doc["coverage"]["live"]["all_shares_protected"] is False
    assert frac_doc["manifest_health"] == "DEGRADED"
    assert "live_unprotected_shares" in frac_doc["degraded_reasons"]

    # Negative unprotected_shares_count must NOT leave complete=True.
    _seed_full_disk_z_fixture(tmp_path / "neg", now)
    neg_cov_path = tmp_path / "neg" / "live" / "manifests" / "lossless_coverage_manifest.json"
    neg_cov = json.loads(neg_cov_path.read_text(encoding="utf-8"))
    neg_cov["unprotected_shares_count"] = -5
    neg_cov["all_shares_protected"] = True
    _write_json(neg_cov_path, neg_cov)
    neg_doc = build_1000rpm_lossless_workflow_manifest(data_root=tmp_path / "neg", now_utc=now)
    assert neg_doc["coverage"]["live"]["complete"] is False
    assert neg_doc["coverage"]["live"]["all_shares_protected"] is False
    assert neg_doc["coverage"]["live"]["unprotected_shares_count"] == 0
    assert neg_doc["manifest_health"] == "DEGRADED"
    assert "live_unprotected_shares" in neg_doc["degraded_reasons"]


def test_workflow_manifest_preserves_explicit_zero_and_flags_future_clock_skew(
    tmp_path: Path,
) -> None:
    now = datetime(2026, 11, 30, 3, 25, 0, tzinfo=UTC)
    _seed_full_disk_z_fixture(tmp_path / "zeros", now)

    # Explicit 0 values must not be overridden by `or` fallbacks.
    live_t1_path = tmp_path / "zeros" / "manifests" / "live_account_tier1_telemetry_manifest.json"
    live_t1 = json.loads(live_t1_path.read_text(encoding="utf-8"))
    live_t1["live_open_positions_count"] = 0
    _write_json(live_t1_path, live_t1)

    tv_comp_path = (
        tmp_path / "zeros" / "manifests" / "tv_sota_pack" / "tv_compounding_manifest.json"
    )
    tv_comp = json.loads(tv_comp_path.read_text(encoding="utf-8"))
    tv_comp["staged_presets_total"] = 0
    _write_json(tv_comp_path, tv_comp)

    paper_cov_path = tmp_path / "zeros" / "manifests" / "lossless_coverage_manifest.json"
    paper_cov = json.loads(paper_cov_path.read_text(encoding="utf-8"))
    paper_cov["rate_budget"]["ALPACA_PA1"]["entry_modify_rpm_budget"] = 0
    _write_json(paper_cov_path, paper_cov)

    live_exec_path = tmp_path / "zeros" / "live" / "manifests" / "paper_farm_execution_status.json"
    live_exec = json.loads(live_exec_path.read_text(encoding="utf-8"))
    live_exec["active_positions"][0]["qty"] = 0.0
    _write_json(live_exec_path, live_exec)

    ibkr_path = tmp_path / "zeros" / "manifests" / "ibkr_du_4002_live_automation_status.json"
    ibkr_doc = json.loads(ibkr_path.read_text(encoding="utf-8"))
    ibkr_doc["rate_budget_max_rpm"] = 0
    ibkr_doc["exit_reserve_rpm"] = 0
    ibkr_doc["entry_modify_rpm_budget"] = 0
    _write_json(ibkr_path, ibkr_doc)

    zeros_doc = build_1000rpm_lossless_workflow_manifest(data_root=tmp_path / "zeros", now_utc=now)
    assert zeros_doc["tiers"]["tier1_protective"]["live_open_positions_count"] == 0
    assert zeros_doc["tiers"]["tier2_tv_half_auto"]["staged_presets_total"] == 0
    assert zeros_doc["venues"]["per_account"]["ALPACA_PA1"]["entry_modify_rpm_budget"] == 0
    assert zeros_doc["venues"]["per_account"]["IBKR_DU_4002"]["max_rpm"] == 0
    assert zeros_doc["venues"]["per_account"]["IBKR_DU_4002"]["exit_reserve_rpm"] == 0
    assert zeros_doc["venues"]["per_account"]["IBKR_DU_4002"]["entry_modify_rpm_budget"] == 0
    live_pos = next(
        p
        for p in zeros_doc["lossless_trailing"]["protected_positions"]
        if p["environment"] == "LIVE"
    )
    assert live_pos["qty"] == 0.0

    # IBKR rate_budget_max_rpm=0 with exit_reserve_rpm & entry_modify_rpm_budget omitted
    # must compute lazily without ProtectiveExitRateBudget(0) ValueError.
    _seed_full_disk_z_fixture(tmp_path / "ibkr_zero_omit", now)
    ibkr_omit_path = (
        tmp_path / "ibkr_zero_omit" / "manifests" / "ibkr_du_4002_live_automation_status.json"
    )
    ibkr_omit = json.loads(ibkr_omit_path.read_text(encoding="utf-8"))
    ibkr_omit["rate_budget_max_rpm"] = 0
    ibkr_omit.pop("exit_reserve_rpm", None)
    ibkr_omit.pop("entry_modify_rpm_budget", None)
    _write_json(ibkr_omit_path, ibkr_omit)

    ibkr_omit_doc = build_1000rpm_lossless_workflow_manifest(
        data_root=tmp_path / "ibkr_zero_omit", now_utc=now
    )
    assert ibkr_omit_doc["venues"]["per_account"]["IBKR_DU_4002"]["max_rpm"] == 0
    assert ibkr_omit_doc["venues"]["per_account"]["IBKR_DU_4002"]["exit_reserve_rpm"] == 0
    assert ibkr_omit_doc["venues"]["per_account"]["IBKR_DU_4002"]["entry_modify_rpm_budget"] == 0

    # Negative IBKR rate_budget_max_rpm clamps to 0 and flags corrupt_ibkr_rate_budget.
    ibkr_omit["rate_budget_max_rpm"] = -10
    _write_json(ibkr_omit_path, ibkr_omit)
    ibkr_neg_doc = build_1000rpm_lossless_workflow_manifest(
        data_root=tmp_path / "ibkr_zero_omit", now_utc=now
    )
    assert ibkr_neg_doc["venues"]["per_account"]["IBKR_DU_4002"]["max_rpm"] == 0
    assert ibkr_neg_doc["venues"]["per_account"]["IBKR_DU_4002"]["exit_reserve_rpm"] == 0
    assert ibkr_neg_doc["venues"]["per_account"]["IBKR_DU_4002"]["entry_modify_rpm_budget"] == 0
    assert ibkr_neg_doc["manifest_health"] == "DEGRADED"
    assert "corrupt_ibkr_rate_budget" in ibkr_neg_doc["degraded_reasons"]

    # Minor NTP jitter (-10s) stays fresh=True; >60s future skew (+1h) is flagged fresh=False.
    _seed_full_disk_z_fixture(tmp_path / "jitter", now + timedelta(seconds=10))
    jitter_doc = build_1000rpm_lossless_workflow_manifest(
        data_root=tmp_path / "jitter", now_utc=now
    )
    # The pack has a stricter five-second clock bound than the independent scanner.
    assert jitter_doc["manifest_health"] == "DEGRADED"
    assert jitter_doc["tiers"]["tier2_tv_half_auto"]["reason"] == "INVALID_PACK_CLOCK"
    assert jitter_doc["manifests"]["live_lossless_coverage"]["fresh"] is True

    _seed_full_disk_z_fixture(tmp_path / "future", now + timedelta(hours=1))
    future_doc = build_1000rpm_lossless_workflow_manifest(
        data_root=tmp_path / "future", now_utc=now
    )
    assert future_doc["manifest_health"] == "DEGRADED"
    assert future_doc["manifests"]["live_lossless_coverage"]["fresh"] is False
    assert future_doc["manifests"]["live_lossless_coverage"]["age_secs"] == -3600.0
    assert "future_clock_skew:live_lossless_coverage" in future_doc["degraded_reasons"]
    assert future_doc["feeds"]["delta_bps"] is None
    assert future_doc["tiers"]["tier2_tv_half_auto"]["reason"] == "INVALID_PACK_CLOCK"
    assert future_doc["feeds"]["boats"]["active_in_session"] is False

    from tests.tv_pack_fixtures import complete_pack

    complete_pack(tmp_path / "future" / "manifests" / "tv_sota_pack", now)
    checked = build_1000rpm_lossless_workflow_manifest(data_root=tmp_path / "future", now_utc=now)
    assert checked["feeds"]["delta_status"] == "STALE"


def test_workflow_manifest_clamps_negative_account_rpm_and_surfaces_wave8_micro_live(
    tmp_path: Path,
) -> None:
    now = datetime(2026, 11, 30, 3, 25, 0, tzinfo=UTC)
    _seed_full_disk_z_fixture(tmp_path / "neg_acct", now)

    # Negative ALPACA_PA1 rate budget fields clamp cleanly to 0 and flag corrupt_rate_budget.
    neg_cov_path = tmp_path / "neg_acct" / "manifests" / "lossless_coverage_manifest.json"
    neg_cov = json.loads(neg_cov_path.read_text(encoding="utf-8"))
    neg_cov["rate_budget"]["ALPACA_PA1"] = {
        "used_rpm_60s": -5,
        "max_rpm": -100,
        "entry_modify_rpm_budget": -90,
        "exit_reserve_rpm": -10,
    }
    _write_json(neg_cov_path, neg_cov)

    neg_exec_path = tmp_path / "neg_acct" / "manifests" / "paper_farm_execution_status.json"
    neg_exec = json.loads(neg_exec_path.read_text(encoding="utf-8"))
    neg_exec["rate_budget_live_rpm"]["per_account"]["ALPACA_PA1"]["used_rpm_60s"] = -5
    _write_json(neg_exec_path, neg_exec)

    neg_doc = build_1000rpm_lossless_workflow_manifest(data_root=tmp_path / "neg_acct", now_utc=now)
    pa1_neg = neg_doc["venues"]["per_account"]["ALPACA_PA1"]
    assert pa1_neg["max_rpm"] == 0
    assert pa1_neg["exit_reserve_rpm"] == 0
    assert pa1_neg["entry_modify_rpm_budget"] == 0
    assert pa1_neg["used_rpm_60s"] == 0
    assert neg_doc["manifest_health"] == "DEGRADED"
    assert "corrupt_rate_budget:ALPACA_PA1" in neg_doc["degraded_reasons"]

    # Wave 8 happy path: micro_live_1share, broker X-Ratelimit-Limit, adverse cut,
    # early Long/Short movers, and sanitized nonstop compounding loop status.
    _seed_full_disk_z_fixture(tmp_path / "wave8", now)
    w_m = tmp_path / "wave8" / "manifests"
    w_l = tmp_path / "wave8" / "live" / "manifests"

    live_exec = json.loads((w_l / "paper_farm_execution_status.json").read_text(encoding="utf-8"))
    live_exec["micro_live_1share_enabled"] = True
    live_exec["micro_live_max_qty"] = 1
    live_exec["orders_submitted_total"] = 4
    live_exec["fills_confirmed_total"] = 3
    live_exec["auto_reverses_dispatched_total"] = 1
    live_exec["rapid_reentries_admitted_total"] = 2
    live_exec["reentry_cooldown_blocks_total"] = 1
    live_exec["adverse_below_entry_cuts_total"] = 1
    live_exec["active_positions"][0]["adverse_below_entry_cut_armed"] = True
    live_exec["active_positions"][0]["adverse_below_entry_trigger_px"] = 38.28
    live_exec["active_positions"][0]["effective_non_noise_min_trail_pct"] = 0.0044
    live_exec["rate_budget_live_rpm"]["per_account"]["ALPACA_LIVE1"]["broker_ratelimit_limit"] = (
        1000
    )
    live_exec["rate_budget_live_rpm"]["per_account"]["ALPACA_LIVE1"][
        "broker_ratelimit_remaining"
    ] = 945
    _write_json(w_l / "paper_farm_execution_status.json", live_exec)

    _write_json(
        w_m / "live_whole_market_movers_manifest.json",
        {
            "schema_version": "tier0.whole-market-movers.v2",
            "generated_at_utc": now.isoformat(),
            "ranked_count": 3,
            "macro_regime": {"regime": 1, "regime_label": "BULL"},
            "entries": [
                {
                    "symbol": "MU",
                    "side": "BUY",
                    "stage": "EARLY_STAGE_IGNITION",
                    "early_ignition_detected": True,
                    "extreme_mover_eligible": True,
                },
                {
                    "symbol": "SNDK",
                    "side": "BUY",
                    "setup_archetype": "AVWAP_RECLAIM_PULLBACK",
                    "extreme_mover_eligible": True,
                },
                {
                    "symbol": "SNDQ",
                    "side": "SELL",
                    "setup_archetype": "PARABOLIC_PEAK_REVERSAL",
                    "extreme_mover_eligible": True,
                },
            ],
        },
    )
    home_probe = "/" + "home" + "/sota/private/cmd"
    _write_json(
        w_m / "nonstop_compounding_loop_status.json",
        {
            "schema_version": "tier0.nonstop-compounding-loop.v1",
            "completed_at_utc": now.isoformat(),
            "next_scheduled_utc": (now + timedelta(hours=2)).isoformat(),
            "interval_secs": 7200,
            "iteration": 44,
            "overall_verdict": "PASS",
            "risk_kernel_sha256": EXPECTED_RISK_SHA256,
            "risk_kernel_sha256_ok": True,
            "stages": {"secret_path_probe": {"command": [home_probe]}},
            "compounding_totals": {
                "cycles_completed": 44,
                "early_mover_calibration_runs": 42,
                "optuna_trials_total": 153,
                "mlflow_runs_logged": 44,
                "tca_rows_calibrated": 390,
                "xerj_lessons_pushed": 44,
            },
        },
    )

    w8_doc = build_1000rpm_lossless_workflow_manifest(data_root=tmp_path / "wave8", now_utc=now)
    WorkflowManifestV1.model_validate(w8_doc)
    assert w8_doc["manifest_health"] == "OK"
    assert w8_doc["micro_live_1share_enabled"] is True
    assert w8_doc["micro_live_max_qty"] == 1
    assert w8_doc["venues"]["live_broker_ratelimit_limit"] == 1000
    assert w8_doc["venues"]["live_broker_ratelimit_remaining"] == 945
    assert w8_doc["venues"]["live_utilization_vs_broker_limit_pct"] == 5.5
    assert w8_doc["lossless_trailing"]["adverse_below_entry_cuts_total"] == 1
    assert w8_doc["lossless_trailing"]["adverse_below_entry_armed_count"] == 1
    live_pos = next(
        p for p in w8_doc["lossless_trailing"]["protected_positions"] if p["environment"] == "LIVE"
    )
    assert live_pos["adverse_below_entry_cut_armed"] is True
    assert live_pos["adverse_below_entry_trigger_px"] == 38.28
    assert live_pos["effective_non_noise_min_trail_pct"] == 0.0044
    t1 = w8_doc["tiers"]["tier1_protective"]
    assert t1["micro_live_1share_enabled"] is True
    assert t1["live_1share_counters"]["entries_submitted"] == 4
    assert t1["live_1share_counters"]["fills_confirmed"] == 3
    assert t1["live_1share_counters"]["adverse_below_entry_cuts"] == 1
    assert w8_doc["movers_summary"]["early_long_count"] == 2
    assert w8_doc["movers_summary"]["early_short_count"] == 1
    assert w8_doc["movers_summary"]["extreme_mover_eligible_count"] == 3
    assert w8_doc["compounding_status"]["cycles_completed"] == 44
    assert w8_doc["compounding_status"]["overall_verdict"] == "PASS"
    assert w8_doc["compounding_status"]["fresh"] is True
    assert home_probe not in json.dumps(w8_doc["compounding_status"])


def test_wave10_cli_enriches_rpm_breakdown_and_mtf_with_graceful_fallback(
    tmp_path: Path, capsys
) -> None:
    now = datetime.now(UTC)
    _seed_full_disk_z_fixture(tmp_path, now)
    m_dir = tmp_path / "manifests"

    # 1. Absent MTF decision manifest & rpm_activity_breakdown_60s -> graceful fallback.
    rc = gen_cli.main(["--data-root", str(tmp_path), "--json"])
    assert rc == 0
    out_absent = json.loads(capsys.readouterr().out)
    assert out_absent["rpm_activity_breakdown_60s"]["entries_60s"] == 0
    assert out_absent["rpm_activity_breakdown_60s"]["exit_reserve_rpm_remaining"] >= 0
    assert out_absent["multi_interval_sota_decisions"]["present"] is False
    assert out_absent["multi_interval_sota_decisions"]["mtf_sync_state"] == "UNAVAILABLE"

    # 2. Present rpm_activity_breakdown_60s + MTF manifest -> surfaced cleanly.
    exec_path = m_dir / "paper_farm_execution_status.json"
    exec_doc = json.loads(exec_path.read_text(encoding="utf-8"))
    exec_doc["rpm_activity_breakdown_60s"] = {
        "entries_60s": 5,
        "exits_60s": 3,
        "stop_ratchets_60s": 24,
        "entry_repegs_60s": 6,
        "nbbo_keepalive_polls_60s": 9,
    }
    exec_path.write_text(json.dumps(exec_doc), encoding="utf-8")
    _write_json(
        m_dir / "multi_interval_sota_decision_manifest.json",
        {
            "schema_version": "tier0.multi-interval-sota-decision.v1",
            "generated_at_utc": now.isoformat(),
            "market_indicator_mtf_sync": {
                "mtf_sync_state": "STRONG_LONG",
                "long_bias_score": 0.91,
                "short_bias_score": 0.05,
            },
            "symbol_mtf_decisions": {
                "SOXL": {
                    "symbol": "SOXL",
                    "mtf_alignment_score": 0.88,
                    "recommended_side": "LONG",
                }
            },
        },
    )
    rc2 = gen_cli.main(["--data-root", str(tmp_path), "--json"])
    assert rc2 == 0
    out_present = json.loads(capsys.readouterr().out)
    assert out_present["rpm_activity_breakdown_60s"]["stop_ratchets_60s"] == 24
    assert out_present["multi_interval_sota_decisions"]["present"] is True
    assert out_present["multi_interval_sota_decisions"]["mtf_sync_state"] == "STRONG_LONG"
    persisted = json.loads((m_dir / WORKFLOW_MANIFEST_FILENAME).read_text(encoding="utf-8"))
    validated_persisted = WorkflowManifestV1.model_validate(persisted)
    assert (
        persisted["compounding_status"]["multi_interval_sota_decisions"]["mtf_sync_state"]
        == "STRONG_LONG"
    )
    assert validated_persisted.decision_quality_scarcity.mtf_manifest_present is True
    assert validated_persisted.decision_quality_scarcity.mtf_sync_state == "STRONG_LONG"
    assert validated_persisted.decision_quality_scarcity.mtf_symbols_evaluated_count == 1


def test_wave3_grand_ranking_gain_protect_absent_defaults_ok(tmp_path: Path) -> None:
    now = datetime.now(UTC)
    _seed_full_disk_z_fixture(tmp_path, now)
    assert not (tmp_path / "manifests" / "grand_market_ranking_manifest.json").exists()

    doc = build_1000rpm_lossless_workflow_manifest(data_root=tmp_path, now_utc=now)
    WorkflowManifestV1.model_validate(doc)
    assert doc["manifest_health"] == "OK"
    gp = doc["grand_ranking_gain_protect"]
    assert gp["available"] is False
    assert gp["source"] == "unavailable"
    assert gp["mega_trend_unanimous_count"] == 0
    assert gp["landscape_extreme_movers_count"] == 0
    assert gp["lossless_high_liq_mid_large_caps_count"] == 0
    assert gp["landscape_rocket_cadence_secs"] == 0.60
    assert gp["mid_large_cap_cadence_secs"] == 0.75
    assert gp["exit_reserve_rpm"] >= 100
    assert gp["unprotected_shares_count"] == 0
    assert gp["per_track_policies"]["landscape_extreme_movers"]["lane_id"] == "L1_ORB_BURST"
    assert (
        gp["per_track_policies"]["lossless_high_liq_mid_large_caps"]["ratchet_cadence_secs"] == 0.75
    )

    with pytest.raises(ValidationError):
        GrandRankingGainProtectV1.model_validate({"unknown_key": 1})
    with pytest.raises(ValidationError):
        GrandRankingGainProtectV1.model_validate({"landscape_rocket_cadence_secs": math.nan})


def test_wave3_grand_ranking_gain_protect_present_movers_fallback_and_safety(
    tmp_path: Path,
) -> None:
    now = datetime.now(UTC)
    _seed_full_disk_z_fixture(tmp_path, now)
    m_dir = tmp_path / "manifests"

    grand_doc = {
        "schema_version": "tier0.grand-market-ranking.v1",
        "generated_at_utc": now.isoformat(),
        "paper_only": True,
        "live_execution_enabled": False,
        "risk_kernel_sha256": EXPECTED_RISK_SHA256,
        "unprotected_shares_count": 0,
        "summary": {
            "mega_trend_unanimous_count": 2,
            "landscape_extreme_movers_count": 1,
            "lossless_high_liq_mid_large_caps_count": 1,
            "exit_reserve_rpm": 100,
            "unprotected_shares_count": 0,
        },
        "tracks": {
            "mega_trend_mtf_unanimous": [
                {
                    "symbol": "RETO",
                    "early_momentum_rocket": True,
                    "mtf_mega_trend": {
                        "aligned": True,
                        "aligned_intervals_count": 5,
                        "mega_trend_tier": "UNANIMOUS_5_OF_5_MEGA_TREND",
                    },
                },
                {
                    "symbol": "NVDA",
                    "mtf_mega_trend": {
                        "aligned": True,
                        "aligned_intervals_count": 5,
                        "mega_trend_tier": "UNANIMOUS_5_OF_5_MEGA_TREND",
                    },
                },
            ]
        },
        "landscape_extreme_movers": [
            {
                "symbol": "RETO",
                "early_momentum_rocket": True,
                "lossless_1000rpm_plan": {
                    "venue_profile": "ALPACA_PAPER_1000",
                    "max_rpm": 1000,
                    "exit_reserve_rpm": 100,
                    "ratchet_cadence_secs": 0.60,
                    "unprotected_shares_count": 0,
                },
            }
        ],
        "lossless_high_liq_mid_large_caps": [
            {
                "symbol": "NVDA",
                "lossless_1000rpm_plan": {
                    "venue_profile": "ALPACA_PAPER_1000",
                    "max_rpm": 1000,
                    "exit_reserve_rpm": 100,
                    "ratchet_cadence_secs": 0.75,
                    "unprotected_shares_count": 0,
                },
            }
        ],
    }
    grand_path = m_dir / "grand_market_ranking_manifest.json"
    _write_json(grand_path, grand_doc)

    doc_present = build_1000rpm_lossless_workflow_manifest(data_root=tmp_path, now_utc=now)
    WorkflowManifestV1.model_validate(doc_present)
    assert doc_present["manifest_health"] == "OK"
    gp = doc_present["grand_ranking_gain_protect"]
    assert gp["available"] is True
    assert gp["source"] == "grand_market_ranking_manifest"
    assert gp["mega_trend_unanimous_count"] == 2
    assert gp["landscape_extreme_movers_count"] == 1
    assert gp["lossless_high_liq_mid_large_caps_count"] == 1
    assert gp["landscape_rocket_cadence_secs"] == 0.60
    assert gp["mid_large_cap_cadence_secs"] == 0.75
    assert gp["exit_reserve_rpm"] >= 100
    assert gp["unprotected_shares_count"] == 0
    assert gp["top_mega_trend_symbols"] == ["RETO", "NVDA"]
    assert gp["top_landscape_extreme_symbols"] == ["RETO"]
    assert gp["top_high_liq_mid_large_symbols"] == ["NVDA"]

    # Fallback via whole_market_movers["grand_market_ranking"] when standalone file absent
    grand_path.unlink()
    movers_path = m_dir / "live_whole_market_movers_manifest.json"
    movers_doc = json.loads(movers_path.read_text(encoding="utf-8"))
    movers_doc["grand_market_ranking"] = grand_doc
    _write_json(movers_path, movers_doc)

    doc_fb = build_1000rpm_lossless_workflow_manifest(data_root=tmp_path, now_utc=now)
    WorkflowManifestV1.model_validate(doc_fb)
    assert doc_fb["manifest_health"] == "OK"
    assert doc_fb["grand_ranking_gain_protect"]["available"] is True
    assert doc_fb["grand_ranking_gain_protect"]["source"] == "whole_market_movers"
    assert doc_fb["grand_ranking_gain_protect"]["top_landscape_extreme_symbols"] == ["RETO"]

    # Safety mismatch on grand_market_ranking_manifest fails closed
    bad_grand = dict(grand_doc)
    bad_grand["live_execution_enabled"] = True
    _write_json(grand_path, bad_grand)
    doc_bad = build_1000rpm_lossless_workflow_manifest(data_root=tmp_path, now_utc=now)
    WorkflowManifestV1.model_validate(doc_bad)
    assert doc_bad["manifest_health"] == "DEGRADED"
    assert "grand_market_ranking_safety_mismatch" in doc_bad["degraded_reasons"]
    assert doc_bad["grand_ranking_gain_protect"]["available"] is False
