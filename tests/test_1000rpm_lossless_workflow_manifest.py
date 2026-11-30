"""Tests for Unified 1000 RPM Lossless Workflow Manifest & 1000 RPM defaults."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from pydantic import ValidationError
from scripts import generate_1000rpm_lossless_manifest as gen_cli

from tier0_sota.live.performance import PaperPerformanceAggregator
from tier0_sota.live.workflow_manifest import (
    EXPECTED_RISK_SHA256,
    WORKFLOW_MANIFEST_FILENAME,
    WORKFLOW_MANIFEST_SCHEMA,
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


def test_workflow_manifest_happy_path_and_wave7_fields(tmp_path: Path) -> None:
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


def test_workflow_manifest_fail_closed_missing_stale_and_sha_mismatch(tmp_path: Path) -> None:
    now = datetime(2026, 11, 30, 3, 25, 0, tzinfo=UTC)

    # 1. Missing all Disk-Z inputs -> INCOMPLETE & all_shares_protected=False
    empty_doc = build_1000rpm_lossless_workflow_manifest(data_root=tmp_path / "empty", now_utc=now)
    assert empty_doc["manifest_health"] == "INCOMPLETE"
    assert empty_doc["coverage"]["live"]["available"] is False
    assert empty_doc["coverage"]["paper"]["available"] is False
    assert empty_doc["lossless_trailing"]["all_shares_protected"] is False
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
