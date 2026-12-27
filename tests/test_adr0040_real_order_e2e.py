"""Tests for ADR-0040 real-order E2E manifest, live wiring & fail-closed safety invariants."""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import pathlib
import shutil
import subprocess
import sys
from datetime import UTC, datetime
from decimal import Decimal
from types import SimpleNamespace
from typing import Any, Literal, cast
from unittest.mock import patch

import polars as pl
import pytest
from alpaca.trading.enums import OrderSide, TimeInForce
from alpaca.trading.requests import LimitOrderRequest, StopOrderRequest
from pydantic import ValidationError
from scripts import build_persymbol_mtf_playback_manifest as pb_builder
from scripts import nautilus_mcp_server as mcp_server
from scripts import run_adr0040_real_order_e2e as e2e
from scripts import run_nonstop_compounding_loop as comp_loop
from tests.alpaca_sim import FaultInjectingAlpacaSim

from tier0_sota import conviction as conv
from tier0_sota import definitions as defs
from tier0_sota import engine as eng
from tier0_sota import release_digest
from tier0_sota.live import execution, node_pilot, scanner, stage_manifest, workflow_manifest
from tier0_sota.live import paper_farm as pf
from tier0_sota.provenance import compute_canonical_sha256

EXPECTED_RISK_SHA256 = "ad8071dcd4196c4c529c02107114ebfdda6692bc9d7c220031f1b19ea3e4d847"
REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]


def _write_playback_manifest(
    manifest_dir: pathlib.Path,
    *,
    strict_causal_pit: bool = True,
    cutoff: str = "2026-10-15",
) -> pathlib.Path:
    manifest_dir.mkdir(parents=True, exist_ok=True)
    path = manifest_dir / scanner.DEFAULT_PERSYMBOL_MTF_PLAYBACK_FILENAME
    payload = {
        "schema_version": "tier0.persymbol-mtf-volume-playback-quality.v1",
        "generated_at_utc": "2026-11-30T12:00:00Z",
        "prewall_cutoff_iso": cutoff,
        "strict_causal_pit": strict_causal_pit,
        "zero_postwall_data": True,
        "max_observed_bar_close_utc": f"{cutoff}T23:59:00Z",
        "per_symbol_profiles": {
            "NVDA": {
                "symbol": "NVDA",
                "intervals_available_count": 5,
                "intervals_available_session": 5.0,
                "n_ignition_events": 145,
                "n_reconcile_events": 32,
                "ignition_1r_hit_rate": 0.64,
                "ignition_stop_survival_rate": 0.88,
                "reconcile_reversal_hit_rate": 0.68,
                "dollar_vol_20d_usd": 25_000_000_000.0,
                "natr_pct_median": 0.015,
                "spread_bps_est": 4.0,
                "max_bar_close_utc": f"{cutoff}T23:59:00Z",
            },
            "SOXL": {
                "symbol": "SOXL",
                "intervals_available_count": 5,
                "intervals_available_session": 5.0,
                "n_ignition_events": 220,
                "n_reconcile_events": 40,
                "ignition_1r_hit_rate": 0.56,
                "ignition_stop_survival_rate": 0.72,
                "reconcile_reversal_hit_rate": 0.55,
                "dollar_vol_20d_usd": 9_000_000_000.0,
                "natr_pct_median": 0.032,
                "spread_bps_est": 5.0,
                "max_bar_close_utc": f"{cutoff}T23:59:00Z",
            },
            "THIN": {
                "symbol": "THIN",
                "intervals_available_count": 2,
                "intervals_available_session": 2.0,
                "n_ignition_events": 2,
                "n_reconcile_events": 1,
                "ignition_1r_hit_rate": 0.90,
                "ignition_stop_survival_rate": 0.85,
                "reconcile_reversal_hit_rate": 0.50,
                "dollar_vol_20d_usd": 12_000_000.0,
                "natr_pct_median": 0.025,
                "spread_bps_est": 18.0,
                "max_bar_close_utc": f"{cutoff}T20:00:00Z",
            },
        },
    }
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


@pytest.fixture()
def simulated_tcp_table(
    tmp_path_factory: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch
) -> pathlib.Path:
    """A successful offline simulation still has to inspect a real table fixture."""
    table = tmp_path_factory.mktemp("isolated_table") / "tcp"
    table.write_text("sl local_address rem_address st\n")
    monkeypatch.setattr(pf, "DEFAULT_PROC_NET_PATHS", (table,))
    return table


@pytest.mark.usefixtures("simulated_tcp_table")
def test_adr0040_sim_e2e_manifest_schema_and_lifecycle_invariants(
    tmp_path: pathlib.Path,
) -> None:
    """`--mode sim` emits validated Adr0040RealOrderE2EManifestV1 with full lifecycle proofs."""
    playback_path = _write_playback_manifest(tmp_path / "manifests")
    output_path = tmp_path / "manifests" / "adr0040_real_order_placed_e2e_manifest.json"
    ledger_path = tmp_path / "manifests" / "adr0040_e2e_ledger.duckdb"

    manifest = e2e.run_adr0040_e2e(
        mode="sim",
        account="ALPACA_PA1",
        symbol="NVDA",
        max_qty=1,
        output_path=output_path,
        ledger_path=ledger_path,
        playback_manifest_path=playback_path,
    )

    assert manifest.schema_version == "tier0.adr0040-real-order-e2e-manifest.v1"
    assert manifest.mode == "sim"
    assert manifest.paper_only is True
    assert manifest.live_execution_enabled is False
    assert manifest.endpoint == "https://paper-api.alpaca.markets"
    assert manifest.sanitized_no_secrets_or_account_ids is True
    assert manifest.risk_kernel_sha256 == EXPECTED_RISK_SHA256
    assert manifest.risk_kernel_sha256_ok is True
    assert manifest.forbidden_live_ports_open == []
    assert manifest.unprotected_shares_count == 0
    assert manifest.all_shares_protected is True
    assert manifest.target_symbol_flat_after_cleanup is True
    assert manifest.verdict == "PASS"
    assert manifest.prewall_playback_proof["soxl_finra4210_cap"]["capped_le_1x"] is True
    assert manifest.prewall_playback_proof["scarce_eb_shrinkage"]["k_prior"] == 15
    assert manifest.prewall_playback_proof["scarce_eb_shrinkage"]["scarcity_penalized"] is True
    assert manifest.sim_lifecycle_proof["climax_reconcile_reverse_triggered"] is True
    assert manifest.sim_lifecycle_proof["climax_reverse_route"] == "DIRECT_SHORT_ETB"
    assert (
        manifest.sim_lifecycle_proof["rth_pyramid_documented_refusal"]
        == "PYRAMID_ENTRY_REFUSED_HTTP_403"
    )
    assert (
        manifest.sim_lifecycle_proof["rth_pyramid_positive_control"]
        == "sim_permits_ioc_with_resting_stop"
    )
    assert manifest.sim_lifecycle_proof["rth_pyramid_ok"] is True
    assert (
        manifest.sim_lifecycle_proof["rth_pyramid_total_qty_after"]
        > manifest.sim_lifecycle_proof["pm_initial_qty"]
    )
    assert manifest.sim_lifecycle_proof["max_lock_tier_reached"] == 4
    assert output_path.is_file()
    assert ledger_path.is_file()

    reloaded = e2e.Adr0040RealOrderE2EManifestV1.model_validate(
        json.loads(output_path.read_text(encoding="utf-8"))
    )
    assert reloaded.verdict == "PASS"


def test_scanner_playback_lookup_enrichment_and_route_situations_opportunity_leverage(
    tmp_path: pathlib.Path,
) -> None:
    """Scanner playback enrichment feeds PaperFarmCoordinator.route_situations -> non-null opp."""
    m_dir = tmp_path / "manifests"
    _write_playback_manifest(m_dir)

    lookup = scanner._load_persymbol_mtf_playback_lookup(m_dir)
    assert "NVDA" in lookup
    assert lookup["NVDA"]["n_ignition_events"] == 145
    assert lookup["THIN"]["n_ignition_events"] == 2

    # Fail-closed rejection when strict_causal_pit is False or post-wall cutoff is present.
    bad_dir = tmp_path / "bad_manifests"
    _write_playback_manifest(bad_dir, strict_causal_pit=False)
    assert scanner._load_persymbol_mtf_playback_lookup(bad_dir) == {}
    postwall_dir = tmp_path / "postwall_manifests"
    _write_playback_manifest(postwall_dir, cutoff="2026-10-16")
    assert scanner._load_persymbol_mtf_playback_lookup(postwall_dir) == {}

    first_hint, _anom, _meta = scanner.compute_first_hint_unusual_volume_movers(
        [
            {
                "symbol": "NVDA",
                "side": "BUY",
                "session": "RTH",
                "price": 135.0,
                "daily_change_pct": 2.6,
                "dollar_vol": 250_000_000.0,
                "spread_bps": 4.0,
                "rvol_normalized": 3.4,
                "vol_buildup_ratio": 2.2,
                "bar_vol_ratio": 4.2,
                "vol_zscore": 3.4,
                "macro_regime": 1,
                "stress_vix_level": 16.0,
                "research_conviction_score": 90.0,
                "mtf_summary": {"mtf_alignment_score": 92.0, "intervals_available_count": 5},
            }
        ],
        playback_manifest_dir=m_dir,
        top_n=5,
    )
    assert len(first_hint) == 1
    row = first_hint[0]
    assert row["recommended_auto_leverage_tier"] == "MAX_AUTO_LEVERAGE_EXTREME_VOLUME"
    assert row["scarcity_penalized"] is False
    assert row["playback_event_count"] == 177

    now_utc = datetime(2026, 11, 30, 16, 0, tzinfo=UTC)
    sims = {
        acct: FaultInjectingAlpacaSim(start=now_utc, session="RTH")
        for acct in ("ALPACA_PA1", "ALPACA_PA2", "ALPACA_PA3")
    }
    for s in sims.values():
        s.set_account(equity="100000", last_equity="100000", multiplier="4")
        s.set_asset(
            "NVDA",
            marginable=True,
            shortable=True,
            margin_requirement_long="25",
            margin_requirement_short="30",
        )
        s.set_price("NVDA", "135.00")

    paper_dir = tmp_path / "paper"
    paper_dir.mkdir(parents=True, exist_ok=True)
    farm = pf.PaperFarmCoordinator(paper_dir, alpaca_clients=sims)
    item = dict(row) | {
        "last_price": 135.0,
        "natr_pct": 0.015,
        "extreme_mover_eligible": True,
        "borrow_source": "alpaca_paper_asset",
        "shortable": True,
        "easy_to_borrow": True,
        "historical_context": dict(lookup["NVDA"]),
        "mtf_summary": {
            "mtf_alignment_score": 92.0,
            "intervals_available_count": 5,
            "mtf_sync_state": "SYNCHRONIZED_BULL",
            "historical_edge_tier": "PROVEN_POSITIVE_EDGE",
        },
        "research_conviction_score": 90.0,
        "avwap_reclaim": True,
    }
    plan = farm.route_situations(
        item,
        {"NVDA": item},
        macro_regime=1,
        session="RTH",
        market_indicator_mtf_sync={"mtf_sync_state": "SYNCHRONIZED_BULL", "macro_regime": 1},
        now_s=now_utc.timestamp(),
    )
    assert isinstance(plan, pf.PaperLaneEntryPlan)
    assert plan.opportunity_leverage is not None
    assert plan.opportunity_leverage.leverage_tier == "MAX_AUTO_LEVERAGE_EXTREME_VOLUME"
    assert plan.opportunity_leverage.unprotected_shares_count == 0


def test_guard_evaluate_live_climax_reconcile_from_row_and_snapshot_telemetry(
    tmp_path: pathlib.Path,
) -> None:
    """Guard.evaluate_live_climax_reconcile_from_row rejects shallow & triggers climax + snap."""
    now_utc = datetime(2026, 11, 30, 16, 0, tzinfo=UTC)
    sim = FaultInjectingAlpacaSim(start=now_utc, session="RTH")
    sim.set_account(equity="100000", last_equity="100000", multiplier="4")
    sim.set_asset(
        "NVDA",
        marginable=True,
        shortable=True,
        margin_requirement_long="25",
        margin_requirement_short="30",
    )
    sim.set_price("NVDA", "130.00")
    sim_pa2 = FaultInjectingAlpacaSim(start=now_utc, session="RTH")
    sim_pa3 = FaultInjectingAlpacaSim(start=now_utc, session="RTH")
    paper_dir = tmp_path / "paper"
    paper_dir.mkdir(parents=True, exist_ok=True)
    farm = pf.PaperFarmCoordinator(
        paper_dir,
        alpaca_clients={"ALPACA_PA1": sim, "ALPACA_PA2": sim_pa2, "ALPACA_PA3": sim_pa3},
    )
    lane = farm.lanes["ALPACA_PA1"]

    opp = conv.evaluate_symbol_opportunity_confidence(
        conv.SymbolPlaybackQualityInput(
            symbol="NVDA",
            side="LONG",
            session="RTH",
            spread_bps=Decimal("4.0"),
            dollar_vol_usd=Decimal("50000000"),
            natr_pct=Decimal("0.015"),
            mtf_alignment_score=Decimal("92.0"),
            intervals_available_count=5,
            tod_rvol=Decimal("3.4"),
            bar_vol_ratio=Decimal("4.2"),
            vol_buildup_ratio=Decimal("2.1"),
            vol_zscore=Decimal("3.4"),
            move_from_open_pct=Decimal("2.6"),
            n_ignition_events=145,
            n_reconcile_events=25,
            ignition_1r_hit_rate=Decimal("0.64"),
            ignition_stop_survival_rate=Decimal("0.88"),
            reconcile_reversal_hit_rate=Decimal("0.68"),
            macro_regime=1,
            stress_vix_level=Decimal("16.0"),
            research_conviction_score=Decimal("90.0"),
        )
    )
    sig = conv.ConvictionSignalInput(
        symbol="NVDA",
        as_of_ns=conv.PREWALL_CUTOFF_UTC_NS - 60_000_000_000,
        prewall_cutoff_date=conv.PREWALL_CUTOFF_ISO,
        side="LONG",
        session="RTH",
        entry_price=Decimal("130.00"),
        natr_pct=Decimal("0.015"),
        macro_regime=1,
        etb_available=True,
        research_conviction_score=Decimal("90.0"),
        archetype="EARLY_EP_MOMENTUM_BURST",
    )
    plan = pf.resolve_lane_entry_plan(
        {"ALPACA_PA1": lane},
        symbol="NVDA",
        side="LONG",
        session="RTH",
        origin="FIRST_HINT",
        conviction_stage="STAGE2_VOL_MARGIN",
        market_rows={"NVDA": {"last_price": Decimal("130.00"), "natr_pct": Decimal("0.015")}},
        signal=sig,
        opportunity=opp,
        now_s=now_utc.timestamp(),
    )
    assert plan is not None and plan.opportunity_leverage is not None
    res = lane.submit_guarded_entry(
        symbol="NVDA",
        side="LONG",
        ref_price=Decimal("130.00"),
        natr_pct=Decimal("0.015"),
        session="RTH",
        origin="FIRST_HINT",
        entry_plan=plan,
        now_s=now_utc.timestamp(),
    )
    assert res is not None
    guards = execution.restore_guards(
        farm,
        positions={
            "ALPACA_PA1": {"NVDA": sim.get_open_position("NVDA")},
            "ALPACA_PA2": {},
            "ALPACA_PA3": {},
        },
    )
    guard = guards["NVDA"]
    execution.ensure_native_protective_stops(farm, guards, session="RTH", now_utc=now_utc)
    guard.fetch()

    # Snapshot telemetry must include serialized opportunity_leverage from strategy_assignment.
    snap = guard.to_position_snapshot("RTH")
    assert snap["opportunity_leverage"] is not None
    assert snap["opportunity_leverage"]["leverage_tier"] == "MAX_AUTO_LEVERAGE_EXTREME_VOLUME"

    # Shallow pullback row must return None and leave guard un-armed.
    shallow_row = {
        "symbol": "NVDA",
        "climax_bar_vol_ratio": 1.2,
        "rejection_wick_ratio": 0.10,
        "vwap_price": 130.0,
        "reconcile_level_px": 131.5,
        "favorable_r_multiple": 0.8,
        "vwap_extension_natr": 0.6,
        "failed_continuation": False,
        "n_reconcile_events": 25,
        "reconcile_reversal_hit_rate": 0.68,
        "etb_available": True,
    }
    assert (
        guard.evaluate_live_climax_reconcile_from_row(
            shallow_row, current_price=Decimal("131.20"), session="RTH", now_utc=now_utc
        )
        is None
    )
    assert guard.reverse_flatten is False

    # Extreme climax row must arm flatten-first reverse and populate reconcile_reverse_decision.
    climax_row = {
        "symbol": "NVDA",
        "climax_bar_vol_ratio": 5.5,
        "rejection_wick_ratio": 0.45,
        "vwap_price": 129.0,
        "reconcile_level_px": 136.5,
        "favorable_r_multiple": 3.0,
        "vwap_extension_natr": 2.4,
        "tod_rvol": 4.2,
        "climax_vol_zscore": 3.8,
        "failed_continuation": True,
        "n_reconcile_events": 25,
        "reconcile_reversal_hit_rate": 0.68,
        "etb_available": True,
    }
    cand = guard.evaluate_live_climax_reconcile_from_row(
        climax_row, current_price=Decimal("136.00"), session="RTH", now_utc=now_utc
    )
    assert cand is not None
    assert guard.reverse_flatten is True
    assert cand["reconcile_reverse_decision"]["flatten_first"] is True
    assert cand["reconcile_reverse_decision"]["reverse_route"] == "DIRECT_SHORT_ETB"


@pytest.mark.usefixtures("simulated_tcp_table")
def test_workflow_manifest_optional_adr0040_real_order_e2e_block(
    tmp_path: pathlib.Path,
) -> None:
    """workflow_manifest exposes optional adr0040_real_order_e2e without degrading when absent."""
    data_root = tmp_path / "sota-data"
    m_dir = data_root / "manifests"
    l_dir = data_root / "live" / "manifests"
    m_dir.mkdir(parents=True, exist_ok=True)
    l_dir.mkdir(parents=True, exist_ok=True)

    now_iso = datetime.now(UTC).isoformat()
    core_cov = {
        "generated_at_utc": now_iso,
        "session": "RTH",
        "all_shares_protected": True,
        "position_shares_total": 0,
        "natively_protected_shares": 0,
        "synthetically_supervised_shares": 0,
        "native_stop_waiting_for_price_shares": 0,
        "unprotected_shares_count": 0,
        "fractional_unprotected_qty": "0",
    }
    core_exec = {"generated_at_utc": now_iso, "active_session": "RTH", "status": "OK"}
    (m_dir / "lossless_coverage_manifest.json").write_text(json.dumps(core_cov), encoding="utf-8")
    (l_dir / "lossless_coverage_manifest.json").write_text(json.dumps(core_cov), encoding="utf-8")
    (m_dir / "paper_farm_execution_status.json").write_text(json.dumps(core_exec), encoding="utf-8")
    (l_dir / "paper_farm_execution_status.json").write_text(json.dumps(core_exec), encoding="utf-8")

    # 1. Absent adr0040_real_order_e2e must report present=False cleanly.
    wf_absent = workflow_manifest.build_1000rpm_lossless_workflow_manifest(data_root=data_root)
    assert wf_absent["adr0040_real_order_e2e"] == {"present": False}
    assert "missing:adr0040_real_order_e2e" not in wf_absent["degraded_reasons"]

    # 2. Present adr0040_real_order_e2e summarizes verified fields cleanly.
    playback_path = _write_playback_manifest(m_dir)
    e2e.run_adr0040_e2e(
        mode="sim",
        account="ALPACA_PA1",
        symbol="NVDA",
        max_qty=1,
        output_path=m_dir / "adr0040_real_order_placed_e2e_manifest.json",
        ledger_path=m_dir / "adr0040_e2e_ledger.duckdb",
        playback_manifest_path=playback_path,
    )
    wf_present = workflow_manifest.build_1000rpm_lossless_workflow_manifest(data_root=data_root)
    summary = wf_present["adr0040_real_order_e2e"]
    assert summary is not None
    assert summary["present"] is True
    assert summary["schema_version"] == "tier0.adr0040-real-order-e2e-manifest.v1"
    assert summary["paper_only"] is True
    assert summary["live_execution_enabled"] is False
    assert summary["risk_kernel_sha256_ok"] is True
    assert summary["unprotected_shares_count"] == 0
    assert summary["verdict"] == "PASS"
    assert summary["climax_reconcile_reverse_triggered"] is True


def test_adr0040_e2e_fail_closed_refusals(
    tmp_path: pathlib.Path, simulated_tcp_table: pathlib.Path
) -> None:
    """Fail-closed refusals on live endpoint, AK key, live_execution_enabled & bad schema."""
    # ADR-0040 retains its more conservative check of every TCP state.
    header = simulated_tcp_table.read_text()
    simulated_tcp_table.write_text(header + "0: 0100007F:C350 0100007F:0FA1 06\n")
    with pytest.raises(PermissionError, match="4001"):
        e2e.verify_paper_safety_invariants(env={})
    out = tmp_path / "refused-receipt.json"
    unsafe: dict[str, Any] = {"check_ports": False}
    with pytest.raises(TypeError, match="check_ports"):
        e2e.run_sim_e2e_prewall_replay_and_live_lifecycle(
            symbols=("NVDA",), output_path=out, lake_root=tmp_path / "absent", **unsafe
        )
    with pytest.raises(PermissionError, match="4001"):
        e2e.run_sim_e2e_prewall_replay_and_live_lifecycle(
            symbols=("NVDA",), output_path=out, lake_root=tmp_path / "absent"
        )
    assert not out.exists() and not out.with_name(f"{out.name}.sha256").exists()
    simulated_tcp_table.write_text(header)
    with pytest.raises(PermissionError, match="endpoint"):
        e2e.verify_paper_safety_invariants(
            endpoint="https://api.alpaca.markets",
        )
    with pytest.raises(PermissionError, match="AK"):
        e2e.verify_paper_safety_invariants(
            api_key="AK_TEST_REFUSE",
        )
    with pytest.raises(PermissionError, match="live_execution_enabled"):
        e2e.verify_paper_safety_invariants(
            live_execution_enabled=True,
        )
    with pytest.raises(PermissionError, match="paper_only"):
        e2e.verify_paper_safety_invariants(
            paper_only=False,
        )

    playback_path = _write_playback_manifest(tmp_path / "manifests")
    valid = e2e.run_adr0040_e2e(
        mode="sim",
        account="ALPACA_PA1",
        symbol="NVDA",
        max_qty=1,
        output_path=tmp_path / "manifests" / "adr0040_real_order_placed_e2e_manifest.json",
        ledger_path=tmp_path / "manifests" / "adr0040_e2e_ledger.duckdb",
        playback_manifest_path=playback_path,
    )
    base_doc: dict[str, Any] = valid.model_dump(mode="json")

    for bad_patch in (
        {"live_execution_enabled": True},
        {"paper_only": False},
        {"endpoint": "https://api.alpaca.markets"},
        {"unprotected_shares_count": 1},
        {"risk_kernel_sha256": "0" * 64},
    ):
        with pytest.raises(ValidationError):
            e2e.Adr0040RealOrderE2EManifestV1.model_validate(base_doc | bad_patch)


class _StubSipDataClient:
    """Minimal read-only SIP quote stub for offline 24x5 session execution tests."""

    def __init__(self, bid: Decimal, ask: Decimal) -> None:
        self._bid = str(bid)
        self._ask = str(ask)

    def get_stock_latest_quote(self, req: Any) -> dict[str, Any]:
        sym = str(getattr(req, "symbol_or_symbols", "NVDA"))
        return {
            sym: SimpleNamespace(
                bid_price=self._bid,
                ask_price=self._ask,
                timestamp=datetime(2026, 11, 30, 16, 0, tzinfo=UTC),
            )
        }


@pytest.mark.usefixtures("simulated_tcp_table")
def test_select_paper_lane_account_auto_skips_latched_and_sanitizes_ids(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: pathlib.Path,
) -> None:
    """`--account auto` skips latched/blocked lanes and selects first eligible lane."""
    now_utc = datetime(2026, 11, 30, 16, 0, tzinfo=UTC)
    m_dir = tmp_path / "manifests"
    m_dir.mkdir(parents=True, exist_ok=True)
    # Latch ALPACA_PA1 via persisted daily fuse performance manifest; leave PA2/PA3 unlatched.
    (m_dir / "paper_farm_live_performance_manifest.json").write_text(
        json.dumps(
            {
                "schema_version": "tier0.paper-farm-performance.v1",
                "generated_at_utc": now_utc.isoformat(),
                "lanes": {
                    "ALPACA_PA1": {"breaker_latched": True},
                    "ALPACA_PA2": {"breaker_latched": False},
                    "ALPACA_PA3": {"breaker_latched": False},
                },
            }
        ),
        encoding="utf-8",
    )

    class _FakeTradingClient:
        def __init__(self, key: str, secret: str, *, paper: bool = True) -> None:
            self.key = key
            self.secret = secret
            self.paper = paper

        def get_account(self) -> Any:
            return SimpleNamespace(
                id="RAW-UUID-MUST-NOT-LEAK",
                account_number="RAW-ACCT-MUST-NOT-LEAK",
                status="ACTIVE",
                trading_blocked=False,
                account_blocked=False,
                equity="100000.00",
                last_equity="100000.00",
            )

    monkeypatch.setattr(
        e2e.scanner,
        "resolve_alpaca_env_creds",
        lambda acct: (f"PK_TEST_SYNTHETIC_{acct}", f"SEC_TEST_{acct}"),
    )
    monkeypatch.setattr(e2e.at, "TradingClient", _FakeTradingClient)
    monkeypatch.setattr(e2e.ad, "StockHistoricalDataClient", lambda key, secret: object())

    selected, audit, ctx = e2e._select_paper_lane_account(
        "auto",
        mode="paper-live",
        now_utc=now_utc,
        manifest_dir=m_dir,
    )
    assert selected == "ALPACA_PA2"
    assert ctx is not None and ctx["account"] == "ALPACA_PA2"
    assert audit["requested_account"] == "auto"
    assert audit["selected_account"] == "ALPACA_PA2"
    assert audit["sanitized_no_secrets_or_account_ids"] is True

    probed_by_acct = {row["account"]: row for row in audit["probed_lanes"]}
    assert probed_by_acct["ALPACA_PA1"]["breaker_latched"] is True
    assert probed_by_acct["ALPACA_PA1"]["selected"] is False
    assert probed_by_acct["ALPACA_PA1"]["reason"] == "breaker_latched"
    assert probed_by_acct["ALPACA_PA2"]["selected"] is True
    assert probed_by_acct["ALPACA_PA2"]["reason"] == "eligible"
    assert probed_by_acct["ALPACA_PA3"]["selected"] is False

    serialized_audit = json.dumps(audit)
    for forbidden in ("RAW-UUID-MUST-NOT-LEAK", "RAW-ACCT-MUST-NOT-LEAK", "PK_TEST_", "SEC_TEST_"):
        assert forbidden not in serialized_audit


@pytest.mark.parametrize(
    ("session_name", "expected_mode"),
    [
        ("RTH", "RTH_OTO_NATIVE_BRACKET"),
        ("PRE_MARKET", "EXTENDED_HOURS_SUPERVISED_COLLARED"),
        ("AFTER_HOURS", "EXTENDED_HOURS_SUPERVISED_COLLARED"),
        ("OVERNIGHT", "OFFHOURS_GUARDED_PLAN"),
    ],
)
def test_24x5_session_adaptation_rth_extended_and_overnight(
    tmp_path: pathlib.Path,
    session_name: Literal["PRE_MARKET", "RTH", "AFTER_HOURS", "OVERNIGHT"],
    expected_mode: str,
) -> None:
    """24x5 paper-live execution adapts cleanly across RTH, PM/AH, and OVERNIGHT with 0 gaps."""
    session_ts = {
        "PRE_MARKET": datetime(2026, 11, 30, 13, 0, tzinfo=UTC),
        "RTH": datetime(2026, 11, 30, 16, 0, tzinfo=UTC),
        "AFTER_HOURS": datetime(2026, 11, 30, 22, 0, tzinfo=UTC),
        "OVERNIGHT": datetime(2026, 12, 1, 2, 0, tzinfo=UTC),
    }[session_name]
    ref_px = Decimal("150.00")
    bid_px = Decimal("149.98")
    ask_px = Decimal("150.00")
    natr_d = Decimal("0.015")
    spread_bps_d = Decimal("1.33")

    sim = FaultInjectingAlpacaSim(start=session_ts, session=session_name, replace_pending="never")
    sim.set_account(equity="100000", last_equity="100000", multiplier="4")
    sim.set_asset(
        "NVDA",
        marginable=True,
        shortable=True,
        attributes=("overnight_tradable",),
        margin_requirement_long="25",
        margin_requirement_short="30",
    )
    sim.set_price("NVDA", str(ref_px))

    m_dir = tmp_path / "manifests"
    m_dir.mkdir(parents=True, exist_ok=True)
    lane = pf.AlpacaPaperLane(
        account="ALPACA_PA1",
        manifest_dir=m_dir,
        trading_client=sim,
        symbol_lock=pf.CrossLaneSymbolLock(),
        venue_profile="ALPACA_PAPER_1000",
    )
    asset_pol = conv.extract_asset_margin_policy(sim.get_asset("NVDA"), side="LONG")
    opp, sig, _ = e2e._build_target_opportunity_and_signal(
        symbol="NVDA",
        session=session_name,
        ref_price=ref_px,
        spread_bps=spread_bps_d,
        playback_prof={
            "n_ignition_events": 145,
            "n_reconcile_events": 32,
            "ignition_1r_hit_rate": 0.64,
            "ignition_stop_survival_rate": 0.88,
            "reconcile_reversal_hit_rate": 0.68,
            "intervals_available_count": 5,
            "dollar_vol_20d_usd": 25_000_000_000.0,
            "natr_pct_median": 0.015,
        },
    )
    entry_plan = pf.resolve_lane_entry_plan(
        {"ALPACA_PA1": lane},
        symbol="NVDA",
        side="LONG",
        session=session_name,
        origin="FIRST_HINT",
        conviction_stage="STAGE2_VOL_MARGIN",
        market_rows={
            "NVDA": {
                "last_price": ref_px,
                "natr_pct": natr_d,
                "spread_bps": spread_bps_d,
                "asset_margin_policy": asset_pol,
            }
        },
        signal=sig,
        opportunity=opp,
        symbol_lock=lane.symbol_lock,
        now_s=session_ts.timestamp(),
    )
    assert entry_plan is not None

    orders_log: list[dict[str, Any]] = []
    sess_mode, proof, pre_untouched = e2e._run_paper_live_session_execution(
        lane=lane,
        trading_client=sim,
        data_client=_StubSipDataClient(bid_px, ask_px),
        account="ALPACA_PA1",
        target_sym="NVDA",
        eff_session=session_name,
        sess_profile=eng.get_session_protection_profile(session_name),
        ref_price_d=ref_px,
        bid_d=bid_px,
        natr_d=natr_d,
        spread_bps_d=spread_bps_d,
        equity_d=Decimal("100000"),
        breaker_latched=False,
        asset_policy=asset_pol,
        entry_plan=entry_plan,
        max_qty=1,
        opp=opp,
        sig=sig,
        playback_prof={"n_reconcile_events": 32, "reconcile_reversal_hit_rate": 0.68},
        pre_positions=[],
        manifest_dir=m_dir,
        orders_log=orders_log,
    )
    assert sess_mode == expected_mode
    assert pre_untouched is True
    assert proof["unprotected_shares_count"] == 0
    assert proof["all_shares_protected"] is True
    assert proof["target_symbol_flat_after_cleanup"] is True
    if session_name == "RTH":
        assert proof["protective_stop_mode"] == "NATIVE_OTO_STOP"
        assert proof["ratchet_tick_delta"] > 0
        assert [o["leg"] for o in orders_log] == [
            "ENTRY_OTO_PARENT",
            "NATIVE_OTO_STOP",
            "RATCHETED_NATIVE_STOP",
            "FLATTEN_FIRST_CLOSE",
        ]
    elif session_name in ("PRE_MARKET", "AFTER_HOURS"):
        assert proof["protective_stop_mode"] == "COLLARED_STOP_LIMIT_SUPERVISED"
        assert proof["ratchet_tick_delta"] > 0
        assert [o["leg"] for o in orders_log] == [
            "ENTRY_EXTENDED_COLLARED_LIMIT",
            "SUPERVISED_COLLARED_STOP_FLOOR",
            "RATCHETED_SUPERVISED_STOP_FLOOR",
            "FLATTEN_FIRST_CLOSE",
        ]
    else:
        assert proof["naked_order_prevented"] is True
        assert proof["paired_sim_guarded_plan"] is not None
        assert proof["paired_sim_guarded_plan"]["unprotected_shares_count"] == 0
        assert proof["paired_sim_guarded_plan"]["target_symbol_flat_after_cleanup"] is True


def test_build_persymbol_mtf_playback_manifest_smoke_pit_and_fresh_cache(
    tmp_path: pathlib.Path,
) -> None:
    """`build_persymbol_mtf_playback_manifest --mode smoke` enforces PIT & fresh-cache hits."""
    out_path = tmp_path / "manifests" / "persymbol_mtf_volume_playback_quality_manifest.json"
    exit_code = pb_builder.main(
        [
            "--mode",
            "smoke",
            "--data-root",
            str(tmp_path),
            "--output-path",
            str(out_path),
        ]
    )
    assert exit_code == 0
    assert out_path.is_file()

    doc = json.loads(out_path.read_text(encoding="utf-8"))
    assert doc["schema_version"] == "tier0.persymbol-mtf-volume-playback-quality.v1"
    assert doc["prewall_cutoff_iso"] == "2026-10-15"
    assert doc["strict_causal_pit"] is True
    assert doc["zero_postwall_data"] is True
    assert doc["max_observed_bar_close_utc"][:10] <= "2026-10-15"
    assert doc["paper_only"] is True
    assert doc["live_execution_enabled"] is False
    assert doc["risk_kernel_sha256"] == EXPECTED_RISK_SHA256
    assert doc["symbol_count"] >= 3
    assert "NVDA" in doc["per_symbol_profiles"]

    _, cached_doc, skipped = pb_builder.build_persymbol_mtf_playback_manifest(
        mode="smoke",
        data_root=tmp_path,
        output_path=out_path,
        skip_if_fresh_secs=3600.0,
    )
    assert skipped is True
    assert cached_doc["generated_at_utc"] == doc["generated_at_utc"]


def test_justfile_seamless_e2e_recipes_present() -> None:
    """Verify justfile exposes `e2e-sim`, `e2e-paper`, and `e2e-playback` recipes."""
    jf = (REPO_ROOT / "justfile").read_text(encoding="utf-8")
    assert "\ne2e-sim *args:" in jf
    assert "scripts/run_adr0040_real_order_e2e.py --mode sim" in jf
    assert 'e2e-paper symbol="NVDA" max_qty="1" account="auto":' in jf
    assert "fnox exec --profile paper" in jf
    assert "--refresh-workflow-manifest" in jf
    assert "\ne2e-playback *args:" in jf
    assert "scripts/build_persymbol_mtf_playback_manifest.py" in jf


_OFFLINE_JUSTFILE = (REPO_ROOT / "justfile").read_text(encoding="utf-8")


def _run_offline_recipe(tmp_path: pathlib.Path, recipe: str, body: str, *, accept: bool) -> None:
    # Resolve project tools before isolating HOME from mise's shim configuration.
    path = os.environ["PATH"]
    if "mise/shims" in path:
        mise = shutil.which("mise")
        assert mise
        bins = subprocess.check_output(
            [mise, "bin-paths", "just", "uv", "jq"], cwd=REPO_ROOT, text=True
        )
        path = os.pathsep.join([*bins.splitlines(), path])
    just = shutil.which("just", path=path)
    assert just
    (tmp_path / "justfile").write_text(
        f"{recipe}:\n    #!/usr/bin/env bash\n    set -euo pipefail\n{body}\n", encoding="utf-8"
    )
    thread_vars = _OFFLINE_JUSTFILE.split('pytest_thread_vars := "', 1)[1].split('"')[0].split()
    result = subprocess.run(
        [just, recipe],
        cwd=tmp_path,
        env={
            "PATH": os.pathsep.join((str(pathlib.Path(sys.executable).parent), path)),
            **dict.fromkeys(thread_vars, "1"),
            "HOME": str(tmp_path),
            "TMPDIR": str(tmp_path),
            "VIRTUAL_ENV": sys.prefix,
            "PYTHONPATH": os.pathsep.join((str(REPO_ROOT), str(REPO_ROOT / "src"))),
            "UV_OFFLINE": "1",
            "LIVE_EXECUTION_ENABLED": "false",
        },
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert (result.returncode == 0) == accept, result.stdout + result.stderr


@pytest.mark.parametrize(
    "change",
    [
        pytest.param(".", id="writer"),
        pytest.param('.steps[0].status = "completed"', id="completed"),
        pytest.param('.steps[0].status = "failed"', id="failed"),
        pytest.param(".steps[0].status = null", id="null-status"),
        pytest.param(".steps[0].produced = [null]", id="null-produced"),
        pytest.param('.steps[0].produced = ["other"]', id="wrong-produced"),
        pytest.param(".artifact_ids = [null]", id="null-artifact"),
        pytest.param('.artifact_ids = [""]', id="empty-artifact"),
        pytest.param('.steps[0].skill = "vcp-screener"', id="wrong-skill"),
        pytest.param('.steps[0].executor = "swing_vcp_screen"', id="wrong-executor"),
        pytest.param("., .", id="duplicate"),
    ],
)
def test_replay_receipt(tmp_path: pathlib.Path, change: str) -> None:
    # First required step from the pinned replay, workflow and writer, in isolation.
    step = {
        "step": 1,
        "skill": "drawdown-circuit-breaker",
        "executor": "swing_circuit_breaker",
        "executor_mode": "native_cli",
        "gate_policy": "continue",
        "consumed": [],
        "produced": ["circuit_breaker_decision"],
    }
    report = {
        "schema_version": 1,
        "workflow_id": "swing-opportunity-daily",
        "variant": "required-only",
        "network_policy": "offline-input-required",
        "status": "completed",
        "steps": [step],
        "artifact_ids": step["produced"],
    }
    (tmp_path / "report").write_text(json.dumps(report))
    (tmp_path / "replay.yaml").write_text(
        "variants: {required-only: {enabled_steps: [1]}}\n"
        "steps:\n  - step: 1\n    executor: swing_circuit_breaker\n"
        "    output_files:\n      circuit_breaker_decision:\n"
        "        canonical: 01_circuit_breaker_decision.json\n"
    )
    (tmp_path / "workflows").mkdir()
    (tmp_path / "workflows/swing-opportunity-daily.yaml").write_text(
        "steps:\n  - step: 1\n    skill: drawdown-circuit-breaker\n"
        "    produces: [circuit_breaker_decision]\n"
    )
    check = _OFFLINE_JUSTFILE.split('diff -qr "$expected" "$tmp/$variant"\n', 1)[1].split(
        "\n    done", 1
    )[0]
    body = f"""    tmp=. cases=. src=. variant=required-only
    jq '{change}' report > "$variant.json"
{check}"""
    _run_offline_recipe(
        tmp_path, "skill-replay", body, accept=change in (".", '.steps[0].status = "completed"')
    )


@pytest.fixture(scope="module")
def offline_sim_files(tmp_path_factory: pytest.TempPathFactory) -> pathlib.Path:
    path = tmp_path_factory.mktemp("sim")
    table = path / "tcp"
    table.write_text("sl local_address rem_address st\n")
    with patch.object(pf, "DEFAULT_PROC_NET_PATHS", (table,)):
        e2e.run_adr0040_e2e(
            mode="sim",
            output_path=path / "manifest",
            ledger_path=path / "ledger",
            playback_manifest_path=path / "synthetic",
        )
    return path


@pytest.mark.parametrize(
    "change",
    [
        pytest.param(".", id="writer"),
        pytest.param("del(.generated_at_utc)", id="missing"),
        pytest.param('.generated_at_utc = "2000-01-01T00:00:00Z"', id="stale"),
        pytest.param('.generated_at_utc = "2100-01-01T00:00:00Z"', id="future"),
        pytest.param('.generated_at_utc = "bad"', id="invalid"),
        pytest.param('.generated_at_utc |= split("+")[0]', id="naive"),
        pytest.param('.risk_kernel_sha256 = "bad"', id="risk"),
        pytest.param(".orders_placed_count = 1", id="orders"),
        pytest.param(".unprotected_shares_count = 1", id="unprotected"),
        pytest.param("., .", id="duplicate"),
    ],
)
def test_sim_receipt(tmp_path: pathlib.Path, offline_sim_files: pathlib.Path, change: str) -> None:
    _check_sim(tmp_path, offline_sim_files, change=change, accept=change == ".")


@pytest.mark.parametrize(
    "fault",
    [
        'touch "$ledger"',
        'ln -s "$HOME/missing" "$ledger"',
        'ln -s "$HOME/missing" "$manifest"',
        'mv "$root/manifests" "$HOME/out"; ln -s "$HOME/out" "$root/manifests"',
    ],
    ids=["ledger", "dangling-ledger", "dangling-manifest", "parent"],
)
def test_preexisting_sim_paths(
    tmp_path: pathlib.Path, offline_sim_files: pathlib.Path, fault: str
) -> None:
    _check_sim(tmp_path, offline_sim_files, before=fault)
    assert not (tmp_path / "started").exists()


@pytest.mark.parametrize(
    "fault",
    [
        pytest.param('rm "$ledger"', id="missing-ledger"),
        pytest.param(': > "$ledger"', id="empty-ledger"),
        pytest.param('rm "$ledger"; mkdir "$ledger"', id="directory-ledger"),
        pytest.param('mv "$ledger" "$HOME/out"; ln -s "$HOME/out" "$ledger"', id="redirect-ledger"),
        pytest.param(
            'mv "$manifest" "$HOME/out"; ln -s "$HOME/out" "$manifest"', id="redirect-manifest"
        ),
        pytest.param(
            'mv "$root/manifests" "$HOME/out"; ln -s "$HOME/out" "$root/manifests"', id="parent"
        ),
        pytest.param('rm "$manifest"', id="missing-manifest"),
        pytest.param(': > "$manifest"', id="empty-manifest"),
        pytest.param('rm "$manifest"; mkdir "$manifest"', id="directory-manifest"),
    ],
)
def test_sim_output_paths(
    tmp_path: pathlib.Path, offline_sim_files: pathlib.Path, fault: str
) -> None:
    _check_sim(tmp_path, offline_sim_files, after=fault)


def _check_sim(
    tmp_path: pathlib.Path,
    offline_sim_files: pathlib.Path,
    *,
    change: str = ".",
    before: str = ":",
    after: str = ":",
    accept: bool = False,
) -> None:
    check = _OFFLINE_JUSTFILE.split("    just pine-ci\n", 1)[1].split("    just test ", 1)[0]
    # Rebind the genuine fixture to this invocation before applying one fault.
    body = f"""    root=$(cd "$(mktemp -d)" && pwd -P)
    mkdir "$root/manifests"
    ledger="$root/manifests/adr0040_e2e_ledger.duckdb"
    manifest="$root/manifests/adr0040_sim_e2e_manifest.json"
    {before}
{check}"""
    fixture = f"""touch "$HOME/started"
    cp "{offline_sim_files}/ledger" "$ledger"
    now=$(python -c 'from datetime import UTC, datetime; print(datetime.now(UTC).isoformat())')
    jq --arg now "$now" --arg path "$ledger" '
      .generated_at_utc=$now | .duckdb_ledger_path=$path | ({change})
    ' "{offline_sim_files}/manifest" > "$manifest"
    {after}"""
    assert check.count("    just e2e-sim\n") == 1
    _run_offline_recipe(
        tmp_path, "e2e-offline", body.replace("just e2e-sim", fixture), accept=accept
    )
    if before == ":":
        assert (tmp_path / "started").exists()


@pytest.mark.usefixtures("simulated_tcp_table")
def test_dagster_mcp_and_compounding_loop_stage4_telemetry_convergence(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: pathlib.Path,
) -> None:
    """Dagster asset, MCP tool, and compounding-loop Stage 4 expose sanitized ADR-0040 state."""
    data_root = tmp_path / "sota-data"
    m_dir = data_root / "manifests"
    m_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("TIER0_DATA_ROOT", str(data_root))

    playback_path, _, _ = pb_builder.build_persymbol_mtf_playback_manifest(
        mode="smoke",
        data_root=data_root,
        output_path=m_dir / scanner.DEFAULT_PERSYMBOL_MTF_PLAYBACK_FILENAME,
    )
    e2e.run_adr0040_e2e(
        mode="sim",
        account="ALPACA_PA1",
        symbol="NVDA",
        max_qty=1,
        output_path=m_dir / "adr0040_sim_e2e_manifest.json",
        ledger_path=m_dir / "adr0040_sim_e2e_ledger.duckdb",
        playback_manifest_path=playback_path,
    )
    e2e.run_adr0040_e2e(
        mode="sim",
        account="ALPACA_PA1",
        symbol="NVDA",
        max_qty=1,
        output_path=m_dir / "adr0040_real_order_placed_e2e_manifest.json",
        ledger_path=m_dir / "adr0040_e2e_ledger.duckdb",
        playback_manifest_path=playback_path,
        refresh_workflow_manifest=False,
    )
    perf_path = m_dir / "paper_farm_live_performance_manifest.json"
    perf_path.write_text(
        json.dumps(
            {
                "schema_version": "tier0.paper-farm-performance.v1",
                "generated_at_utc": datetime.now(UTC).isoformat(),
                "paper_only": True,
                "live_execution_enabled": False,
                "lanes": {"ALPACA_PA1": {"breaker_latched": False}},
            }
        ),
        encoding="utf-8",
    )

    # 1. Dagster conviction_universe_bridge_snapshot surfaces ADR-0040 & playback summaries.
    dag_snap = cast(dict[str, Any], defs.conviction_universe_bridge_snapshot())
    assert dag_snap["paper_only"] is True
    assert dag_snap["live_execution_enabled"] is False
    assert dag_snap["unprotected_shares_count"] == 0
    dag_adr: Any = dag_snap["adr0040_real_order_e2e"]
    dag_pb: Any = dag_snap["persymbol_mtf_playback_quality"]
    assert dag_adr["present"] is True
    assert dag_adr["verdict"] == "PASS"
    assert dag_adr["unprotected_shares_count"] == 0
    assert dag_pb["present"] is True
    assert dag_pb["strict_causal_pit"] is True
    assert dag_pb["zero_postwall_data"] is True

    # 2. MCP get_live_performance_manifest returns sanitized ADR-0040 & playback summaries.
    mcp_res = mcp_server.get_live_performance_manifest(str(perf_path))
    assert mcp_res["ok"] is True
    assert mcp_res["adr0040_real_order_e2e"]["present"] is True
    assert mcp_res["adr0040_real_order_e2e"]["verdict"] == "PASS"
    assert mcp_res["adr0040_real_order_e2e"]["unprotected_shares_count"] == 0
    assert mcp_res["persymbol_mtf_playback_quality"]["present"] is True
    assert mcp_res["persymbol_mtf_playback_quality"]["strict_causal_pit"] is True

    # 3. Compounding loop Stage 4 manifest summaries cover real, sim, and playback manifests.
    stage4 = comp_loop._summarize_stage4_manifests(m_dir)
    for key in ("adr0040_real_order_e2e", "adr0040_sim_e2e", "persymbol_mtf_playback_quality"):
        assert stage4[key]["present"] is True
        assert stage4[key]["paper_only"] is True
        assert stage4[key]["live_execution_enabled"] is False
    assert stage4["adr0040_real_order_e2e"]["unprotected_shares_count"] == 0
    assert stage4["adr0040_sim_e2e"]["unprotected_shares_count"] == 0
    assert stage4["persymbol_mtf_playback_quality"]["strict_causal_pit"] is True
    assert stage4["persymbol_mtf_playback_quality"]["zero_postwall_data"] is True


@pytest.mark.usefixtures("simulated_tcp_table")
def test_sim_e2e_live_branch_fault_injected_lifecycle_and_receipt_determinism(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`sim-e2e-live` runs pre-wall replay + LIVE lifecycle with deterministic SHA."""
    monkeypatch.setenv("LIVE_EXECUTION_ENABLED", "false")
    monkeypatch.delenv("ALPACA_LIVE_API_KEY", raising=False)
    monkeypatch.delenv("TIER0_LIVE_DYNAMIC_CONFIDENCE_SIZING_ENABLED", raising=False)
    monkeypatch.delenv("TIER0_LIVE_AUTO_LEVERAGE_HIGH_CONFIDENCE_ENABLED", raising=False)

    out1 = tmp_path / "run1" / "sim_e2e_prewall_live_receipt.json"
    out2 = tmp_path / "run2" / "sim_e2e_prewall_live_receipt.json"
    missing_lake = tmp_path / "no-local-lake"

    r1, sha1 = e2e.run_sim_e2e_prewall_replay_and_live_lifecycle(
        symbols=("NVDA", "AAPL"),
        output_path=out1,
        lake_root=missing_lake,
    )
    r2, sha2 = e2e.run_sim_e2e_prewall_replay_and_live_lifecycle(
        symbols=("NVDA", "AAPL"),
        output_path=out2,
        lake_root=missing_lake,
    )

    assert r1.schema_version == "tier0.sim-e2e-prewall-live-receipt.v1"
    assert r1.prewall_cutoff_date == "2026-10-15"
    assert r1.sandbox_only is True
    assert r1.live_execution_enabled is False
    assert r1.broker_calls_real == 0
    assert r1.provenance_tier == "DETERMINISTIC_CI_FIXTURE"
    assert r1.lake_replay_certified is False
    assert r1.unprotected_shares_count == 0
    assert r1.final_unprotected_shares_count == 0
    assert r1.peak_unprotected_shares_count == 1
    assert r1.all_shares_protected is False
    assert r1.final_all_shares_protected is True
    assert r1.non_fault_all_shares_protected is True
    assert r1.risk_kernel_sha256 == EXPECTED_RISK_SHA256
    assert r1.risk_kernel_sha256_ok is True
    assert r1.verdict == "PASS"

    replay = r1.lake_bar_replay
    assert replay["bar_provenance"]["source"] == "deterministic_prewall_fixture"
    assert replay["bar_provenance"]["zero_postwall_data"] is True
    assert replay["scanner_candidates_count"] >= 1
    assert replay["session_scale_verified"] is True

    lc = r1.live_branch_lifecycle
    assert lc["environment"] == "LIVE"
    assert lc["lifecycle_kind"] == "RTH_SYNTHETIC_PRICE_LIFECYCLE"
    assert lc["stage_cap_qty"] == 1
    assert lc["entry_qty"] == 1
    assert lc["sizer_shadow_qty"] > 1
    assert lc["autonomous_live_entry_held"] is True
    assert lc["qty2_choke_point_refused"] is True
    assert lc["pre_entry_coverage_audit"]["verified"] is True
    assert lc["replace_422_checkpoint"]["fault_observed"] is True
    assert lc["replace_422_checkpoint"]["attempted_verb"] == "PATCH"
    assert lc["replace_422_checkpoint"]["rejected_status"] == 422
    assert lc["replace_422_checkpoint"]["prior_order_id_matched"] is True
    assert lc["replace_422_checkpoint"]["subsequent_admitted_ok"] is True
    assert lc["replace_422_fault_recovered"] is True
    assert lc["partial_stop_fault_detected"] is True
    assert lc["partial_stop_fault_repaired"] is True
    assert lc["cold_restart_guard_restored"] is True
    assert lc["cold_restart_entry_authority"] == "OPERATOR_CONFIRMED"
    assert lc["flattened_cleanly"] is True
    assert lc["remaining_positions_count"] == 0
    assert lc["open_orders_count"] == 0
    assert lc["open_nested_legs_count"] == 0
    assert lc["unexpected_open_orders_count"] == 0
    assert lc["broker_calls_real"] == 0
    assert lc["unprotected_shares_count"] == 0
    assert lc["peak_unprotected_shares_count"] == 1
    assert lc["all_shares_protected"] is False
    assert lc["final_all_shares_protected"] is True
    assert lc["non_fault_all_shares_protected"] is True
    assert lc["exercised_families"]["patch_422_replace_fault"] is True
    assert lc["exercised_families"]["off_hours_extended_lifecycle"] is False
    assert lc["exercised_families"]["rate_limit_429_retry"] is False

    # Deterministic canonical digest, file SHA-256, and LIVE_E2E_STAGE_MANIFEST evidence schema.
    assert r1.receipt_sha256 == r2.receipt_sha256
    assert sha1 == sha2
    assert out1.read_bytes() == out2.read_bytes()
    assert hashlib.sha256(out1.read_bytes()).hexdigest() == sha1
    reloaded_raw = json.loads(out1.read_text(encoding="utf-8"))
    reloaded = e2e.SimE2EPrewallLiveReceiptV1.model_validate(reloaded_raw)
    body_without_digest = {k: v for k, v in reloaded_raw.items() if k != "receipt_sha256"}
    assert reloaded.receipt_sha256 == compute_canonical_sha256(body_without_digest)
    sidecar = out1.with_name(f"{out1.name}.sha256").read_text(encoding="utf-8").strip()
    assert sidecar == f"{sha1}  {out1.name}"
    ev = stage_manifest.Evidence.model_validate(
        {"kind": "artifact", "ref": str(out1), "sha256": sha1}
    )
    assert ev.sha256 == sha1


@pytest.mark.usefixtures("simulated_tcp_table")
def test_sim_e2e_live_fails_closed_on_postwall_bars_and_live_flags(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Post-wall bar inputs and LIVE_EXECUTION_ENABLED=true must fail closed before execution."""
    monkeypatch.setenv("LIVE_EXECUTION_ENABLED", "false")
    monkeypatch.delenv("ALPACA_LIVE_API_KEY", raising=False)
    monkeypatch.delenv("TIER0_LIVE_DYNAMIC_CONFIDENCE_SIZING_ENABLED", raising=False)
    monkeypatch.delenv("TIER0_LIVE_AUTO_LEVERAGE_HIGH_CONFIDENCE_ENABLED", raising=False)

    good = node_pilot.build_deterministic_prewall_fixture_bars(("NVDA",))
    postwall_ts = int(datetime.fromisoformat("2026-10-16T10:00:00-04:00").timestamp()) * 10**9
    bad = pl.concat(
        [
            good,
            pl.DataFrame(
                [
                    {
                        "symbol": "NVDA",
                        "t_ns": postwall_ts,
                        "o": 140.0,
                        "h": 141.0,
                        "l": 139.0,
                        "c": 140.5,
                        "v": 25_000.0,
                    }
                ]
            ),
        ]
    )
    with pytest.raises(ValueError, match="Post-wall bar timestamp refused"):
        e2e.run_sim_e2e_prewall_replay_and_live_lifecycle(
            symbols=("NVDA",),
            output_path=tmp_path / "postwall.json",
            fixture_bars=bad,
        )

    monkeypatch.setenv("LIVE_EXECUTION_ENABLED", "true")
    with pytest.raises(PermissionError, match="LIVE_EXECUTION_ENABLED"):
        e2e.run_sim_e2e_prewall_replay_and_live_lifecycle(
            symbols=("NVDA",),
            output_path=tmp_path / "live_flag.json",
            fixture_bars=good,
        )


@pytest.mark.usefixtures("simulated_tcp_table")
def test_p1_1_suppressed_patch_422_fails_checkpoint_and_receipt(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """P1-1: Suppressing the scheduled PATCH 422 must fail closed and never emit PASS."""
    monkeypatch.setenv("LIVE_EXECUTION_ENABLED", "false")
    monkeypatch.delenv("ALPACA_LIVE_API_KEY", raising=False)
    monkeypatch.delenv("TIER0_LIVE_DYNAMIC_CONFIDENCE_SIZING_ENABLED", raising=False)
    monkeypatch.delenv("TIER0_LIVE_AUTO_LEVERAGE_HIGH_CONFIDENCE_ENABLED", raising=False)
    missing_lake = tmp_path / "no-lake"

    with pytest.raises(AssertionError, match="REPLACE_422_FAULT_NOT_OBSERVED"):
        e2e.run_sim_e2e_prewall_replay_and_live_lifecycle(
            symbols=("NVDA", "AAPL"),
            output_path=tmp_path / "suppressed_raise.json",
            lake_root=missing_lake,
            before_replace_fault_hook=lambda sim: sim.clear_faults(),
        )

    fail_receipt, _ = e2e.run_sim_e2e_prewall_replay_and_live_lifecycle(
        symbols=("NVDA", "AAPL"),
        output_path=tmp_path / "suppressed_fail.json",
        lake_root=missing_lake,
        before_replace_fault_hook=lambda sim: sim.clear_faults(),
        allow_fail_receipt=True,
    )
    assert fail_receipt.verdict == "FAIL"
    assert "REPLACE_422_FAULT_NOT_OBSERVED" in fail_receipt.errors
    assert fail_receipt.live_branch_lifecycle["replace_422_fault_recovered"] is False
    assert fail_receipt.live_branch_lifecycle["replace_422_checkpoint"]["fault_observed"] is False
    assert (
        fail_receipt.live_branch_lifecycle["exercised_families"]["patch_422_replace_fault"] is False
    )

    forged = fail_receipt.model_dump(mode="json") | {"verdict": "PASS", "errors": []}
    with pytest.raises(ValidationError, match="Cannot certify PASS verdict"):
        e2e.SimE2EPrewallLiveReceiptV1.model_validate(forged)


@pytest.mark.usefixtures("simulated_tcp_table")
def test_p1_2_surviving_gtc_buy_fails_clean_flatten_and_verdict(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """P1-2: A surviving 1-share nonmarketable GTC buy fails clean flatten and top-level PASS."""
    monkeypatch.setenv("LIVE_EXECUTION_ENABLED", "false")
    monkeypatch.delenv("ALPACA_LIVE_API_KEY", raising=False)
    monkeypatch.delenv("TIER0_LIVE_DYNAMIC_CONFIDENCE_SIZING_ENABLED", raising=False)
    monkeypatch.delenv("TIER0_LIVE_AUTO_LEVERAGE_HIGH_CONFIDENCE_ENABLED", raising=False)
    missing_lake = tmp_path / "no-lake"

    def _leave_working_gtc_buy(sim: Any) -> None:
        sim.submit_order(
            LimitOrderRequest(
                symbol="AAPL",
                qty=1,
                side=OrderSide.BUY,
                time_in_force=TimeInForce.GTC,
                limit_price=1.00,
            )
        )

    with pytest.raises(AssertionError, match="OPEN_ORDERS_SURVIVED_FLATTEN"):
        e2e.run_sim_e2e_prewall_replay_and_live_lifecycle(
            symbols=("NVDA", "AAPL"),
            output_path=tmp_path / "gtc_raise.json",
            lake_root=missing_lake,
            post_flatten_hook=_leave_working_gtc_buy,
        )

    fail_receipt, _ = e2e.run_sim_e2e_prewall_replay_and_live_lifecycle(
        symbols=("NVDA", "AAPL"),
        output_path=tmp_path / "gtc_fail.json",
        lake_root=missing_lake,
        post_flatten_hook=_leave_working_gtc_buy,
        allow_fail_receipt=True,
    )
    assert fail_receipt.verdict == "FAIL"
    assert "OPEN_ORDERS_SURVIVED_FLATTEN" in fail_receipt.errors
    lc = fail_receipt.live_branch_lifecycle
    assert lc["remaining_positions_count"] == 0
    assert lc["flattened_cleanly"] is False
    assert lc["open_orders_count"] == 1
    assert lc["clean_flatten_readback"]["remaining_executable_qty"] == pytest.approx(1.0)
    assert lc["clean_flatten_readback"]["surviving_open_orders"][0]["status"] == "new"

    forged = fail_receipt.model_dump(mode="json") | {"verdict": "PASS", "errors": []}
    with pytest.raises(ValidationError, match="Cannot certify PASS verdict"):
        e2e.SimE2EPrewallLiveReceiptV1.model_validate(forged)


@pytest.mark.usefixtures("simulated_tcp_table")
def test_p1_3_honest_coverage_gap_and_receipt_cross_validation(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """P1-3: Receipt preserves intentional 1-share fault and rejects forged all_shares_protected."""
    monkeypatch.setenv("LIVE_EXECUTION_ENABLED", "false")
    monkeypatch.delenv("ALPACA_LIVE_API_KEY", raising=False)
    monkeypatch.delenv("TIER0_LIVE_DYNAMIC_CONFIDENCE_SIZING_ENABLED", raising=False)
    monkeypatch.delenv("TIER0_LIVE_AUTO_LEVERAGE_HIGH_CONFIDENCE_ENABLED", raising=False)

    receipt, _ = e2e.run_sim_e2e_prewall_replay_and_live_lifecycle(
        symbols=("NVDA", "AAPL"),
        output_path=tmp_path / "honest_cov.json",
        lake_root=tmp_path / "no-lake",
    )
    cps = receipt.live_branch_lifecycle["coverage_checkpoints"]
    fault_cps = [c for c in cps if c["is_intentional_fault_window"]]
    assert len(fault_cps) == 1
    assert fault_cps[0]["step"] == "intentional_partial_stop_fault"
    assert fault_cps[0]["expected_uncovered_shares"] == 1
    assert fault_cps[0]["measured_uncovered_shares"] == 1
    assert fault_cps[0]["all_shares_protected"] is False
    assert receipt.peak_unprotected_shares_count == 1
    assert receipt.final_unprotected_shares_count == 0
    assert receipt.all_shares_protected is False
    assert receipt.final_all_shares_protected is True
    assert receipt.non_fault_all_shares_protected is True

    raw = receipt.model_dump(mode="json")
    with pytest.raises(ValidationError, match="all_shares_protected"):
        e2e.SimE2EPrewallLiveReceiptV1.model_validate(raw | {"all_shares_protected": True})
    with pytest.raises(ValidationError, match="peak_unprotected_shares_count"):
        e2e.SimE2EPrewallLiveReceiptV1.model_validate(raw | {"peak_unprotected_shares_count": 0})


@pytest.mark.usefixtures("simulated_tcp_table")
def test_p1_4_pre_entry_coverage_audit_blocks_missing_truncated_or_gap(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """P1-4: Missing/truncated order snapshots or real uncovered gaps block entry fail-closed."""
    monkeypatch.setenv("LIVE_EXECUTION_ENABLED", "false")
    monkeypatch.delenv("ALPACA_LIVE_API_KEY", raising=False)
    monkeypatch.delenv("TIER0_LIVE_DYNAMIC_CONFIDENCE_SIZING_ENABLED", raising=False)
    monkeypatch.delenv("TIER0_LIVE_AUTO_LEVERAGE_HIGH_CONFIDENCE_ENABLED", raising=False)
    missing_lake = tmp_path / "no-lake"

    # (a) Unreadable/missing open-orders snapshot -> COVERAGE_ORDERS_UNREADABLE
    def _break_orders(sim: Any) -> None:
        sim.fail_next("get_orders", 500, times=1)

    with pytest.raises(PermissionError, match="COVERAGE_ORDERS_UNREADABLE"):
        e2e.run_sim_e2e_prewall_replay_and_live_lifecycle(
            symbols=("NVDA", "AAPL"),
            output_path=tmp_path / "missing_orders.json",
            lake_root=missing_lake,
            pre_entry_hook=_break_orders,
        )

    # (b) Truncated open-orders page (len == 500 cap) -> COVERAGE_AUDIT_INCOMPLETE
    def _truncate_orders(sim: Any) -> None:
        sim.get_orders = lambda *_a, **_kw: [SimpleNamespace(symbol="X")] * 500

    with pytest.raises(PermissionError, match="COVERAGE_AUDIT_INCOMPLETE"):
        e2e.run_sim_e2e_prewall_replay_and_live_lifecycle(
            symbols=("NVDA", "AAPL"),
            output_path=tmp_path / "truncated_orders.json",
            lake_root=missing_lake,
            pre_entry_hook=_truncate_orders,
        )

    # (c) Real uncovered position gap on simulator -> UNPROTECTED_SHARES_PRESENT
    def _inject_uncovered_position(sim: Any) -> None:
        sim.set_asset("AMD", marginable=True, shortable=True)
        sim.open_position("AMD", 1, "150.00")

    with pytest.raises(PermissionError, match="UNPROTECTED_SHARES_PRESENT"):
        e2e.run_sim_e2e_prewall_replay_and_live_lifecycle(
            symbols=("NVDA", "AAPL"),
            output_path=tmp_path / "uncovered_gap.json",
            lake_root=missing_lake,
            pre_entry_hook=_inject_uncovered_position,
        )

    # (d) Compatibility with #232 lane.record_verified_coverage_audit hook.
    recorded: list[tuple[Any, Any, Any]] = []

    def _spy_record(
        self: Any,
        record: Any,
        *,
        invalid_reason: str | None = None,
        now_utc: datetime | None = None,
    ) -> None:
        recorded.append((record, invalid_reason, now_utc))

    monkeypatch.setattr(
        pf.AlpacaPaperLane, "record_verified_coverage_audit", _spy_record, raising=False
    )
    receipt, _ = e2e.run_sim_e2e_prewall_replay_and_live_lifecycle(
        symbols=("NVDA", "AAPL"),
        output_path=tmp_path / "r5_hook_ok.json",
        lake_root=missing_lake,
    )
    assert receipt.verdict == "PASS"
    assert (
        receipt.live_branch_lifecycle["pre_entry_coverage_audit"][
            "record_verified_coverage_audit_supported"
        ]
        is True
    )
    assert len(recorded) == 1
    audit_doc, inv_reason, audit_now = recorded[0]
    assert inv_reason is None
    assert audit_now == datetime(2026, 10, 15, 14, 0, tzinfo=UTC)
    assert audit_doc["complete"] is True
    assert audit_doc["environment"] == "LIVE"
    assert audit_doc["paper_only"] is False
    assert audit_doc["unprotected_shares_count"] == 0
    assert audit_doc["broker_account_ids"]["ALPACA_LIVE1"]
    assert audit_doc["inputs_hash"]
    assert audit_doc["audit_generation"]


@pytest.mark.usefixtures("simulated_tcp_table")
def test_wave7_receipt_readback_rejects_predecessor_loss_and_omitted_fault_window(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Wave-7 P1-1 & P1-3: Re-hashed forged PASS receipts fail closed on readback validation."""
    monkeypatch.setenv("LIVE_EXECUTION_ENABLED", "false")
    monkeypatch.delenv("ALPACA_LIVE_API_KEY", raising=False)
    monkeypatch.delenv("TIER0_LIVE_DYNAMIC_CONFIDENCE_SIZING_ENABLED", raising=False)
    monkeypatch.delenv("TIER0_LIVE_AUTO_LEVERAGE_HIGH_CONFIDENCE_ENABLED", raising=False)

    receipt, _ = e2e.run_sim_e2e_prewall_replay_and_live_lifecycle(
        symbols=("NVDA", "AAPL"),
        output_path=tmp_path / "baseline.json",
        lake_root=tmp_path / "no-lake",
    )
    assert receipt.verdict == "PASS"

    def _rehash(doc: dict[str, Any]) -> dict[str, Any]:
        body = {k: v for k, v in doc.items() if k != "receipt_sha256"}
        body["receipt_sha256"] = e2e.compute_canonical_sha256(body)
        return body

    # 1. P1-1: Predecessor loss after 422 fault must never certify PASS even with fresh SHA-256.
    raw_pred_loss = receipt.model_dump(mode="json")
    raw_pred_loss["live_branch_lifecycle"]["replace_422_checkpoint"][
        "predecessor_intact_after_fault"
    ] = False
    with pytest.raises(ValidationError, match="replace_422_fault_recovered"):
        e2e.SimE2EPrewallLiveReceiptV1.model_validate(_rehash(raw_pred_loss))

    # 2. P1-3: Stripping coverage_checkpoints down to post_flatten must fail PASS certification.
    raw_omitted_fault = receipt.model_dump(mode="json")
    lc = raw_omitted_fault["live_branch_lifecycle"]
    lc["coverage_checkpoints"] = [lc["coverage_checkpoints"][-1]]
    for part in (raw_omitted_fault, lc):
        part["peak_unprotected_shares_count"] = 0
        part["all_shares_protected"] = True
    with pytest.raises(ValidationError, match="missing required coverage checkpoint"):
        e2e.SimE2EPrewallLiveReceiptV1.model_validate(_rehash(raw_omitted_fault))


def test_wave7_p1_4_full_open_order_snapshot_and_unidentified_position_fail_closed(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Wave-7 P1-4: Audit reads >50 resting orders via limit=500 and fails on blank-symbol rows."""
    sim = FaultInjectingAlpacaSim.for_live_branch(
        start=datetime(2026, 10, 15, 14, 0, tzinfo=UTC),
    )
    sim.set_asset("AMD", marginable=True, shortable=True)
    sim.set_price("AMD", "100.00")
    farm = pf.AlpacaLiveVenueCoordinator(
        tmp_path / "live_audit",
        trading_client=sim,
        autonomous_opt_in=False,
    )
    lane = farm.lanes["ALPACA_LIVE1"]

    for idx in range(51):
        sim.submit_order(
            LimitOrderRequest(
                symbol="AMD",
                qty=1,
                side=OrderSide.BUY,
                time_in_force=TimeInForce.GTC,
                limit_price=1.00,
                client_order_id=f"wave7-resting-{idx}",
            )
        )
    assert len(sim.inspect_orders("open", "AMD")) == 51

    before_get_orders = sum(1 for c in sim.call_log if c.name == "get_orders")
    record = e2e._run_verified_pre_entry_coverage_audit(
        farm,
        lane,
        {},
        session="RTH",
        now_utc=sim.now,
    )
    after_get_orders = sum(1 for c in sim.call_log if c.name == "get_orders")
    assert record["verified"] is True
    assert record["open_orders_read"] == 51
    # Captured orders passed via open_orders=... to build_lossless_coverage_record (no extra read).
    assert after_get_orders - before_get_orders == 1

    # Unidentified position row (blank symbol, non-zero qty) must fail closed.
    monkeypatch.setattr(
        sim,
        "get_all_positions",
        lambda: [SimpleNamespace(symbol="", qty="3")],
    )
    with pytest.raises(PermissionError, match="COVERAGE_POSITIONS_UNREADABLE"):
        e2e._run_verified_pre_entry_coverage_audit(
            farm,
            lane,
            {},
            session="RTH",
            now_utc=sim.now,
        )


@pytest.mark.usefixtures("simulated_tcp_table")
def test_wave7_p1_2_reopened_protected_position_on_final_coverage_read_fails_verdict(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Wave-7 P1-2: Position reopened after first flat read invalidates clean flatten and PASS."""
    monkeypatch.setenv("LIVE_EXECUTION_ENABLED", "false")
    monkeypatch.delenv("ALPACA_LIVE_API_KEY", raising=False)
    monkeypatch.delenv("TIER0_LIVE_DYNAMIC_CONFIDENCE_SIZING_ENABLED", raising=False)
    monkeypatch.delenv("TIER0_LIVE_AUTO_LEVERAGE_HIGH_CONFIDENCE_ENABLED", raising=False)

    observed: dict[int, list[tuple[str, str]]] = {}

    def _reopen_on_second_read(sim: Any) -> None:
        original = sim.get_all_positions
        calls = 0

        def _wrapped(*args: Any, **kwargs: Any) -> list[Any]:
            nonlocal calls
            calls += 1
            if calls == 2:
                sim.set_asset("AMD", marginable=True, shortable=True)
                sim.open_position("AMD", 1, "100.00")
                sim.submit_order(
                    StopOrderRequest(
                        symbol="AMD",
                        qty=1,
                        side=OrderSide.SELL,
                        stop_price=90.0,
                        time_in_force=TimeInForce.GTC,
                        client_order_id="wave7-reopened-stop",
                    )
                )
            positions = original(*args, **kwargs)
            observed[calls] = [(str(p.symbol), str(p.qty)) for p in positions]
            return positions

        sim.get_all_positions = _wrapped

    fail_receipt, _ = e2e.run_sim_e2e_prewall_replay_and_live_lifecycle(
        symbols=("NVDA", "AAPL"),
        output_path=tmp_path / "reopen_fail.json",
        lake_root=tmp_path / "no-lake",
        post_flatten_hook=_reopen_on_second_read,
        allow_fail_receipt=True,
    )
    assert observed[1] == []
    assert any(sym == "AMD" and float(qty) == 1.0 for sym, qty in observed[2])
    assert fail_receipt.verdict == "FAIL"
    assert "POSITIONS_SURVIVED_FLATTEN" in fail_receipt.errors
    assert "OPEN_ORDERS_SURVIVED_FLATTEN" in fail_receipt.errors
    lc = fail_receipt.live_branch_lifecycle
    assert lc["flattened_cleanly"] is False
    assert lc["clean_flatten_readback"]["remaining_positions_count"] == 1
    assert lc["clean_flatten_readback"]["open_orders_count"] == 1


@pytest.mark.usefixtures("simulated_tcp_table")
def test_r4_p1_1_hidden_uncovered_shares_outside_selected_symbols_fail_verdict(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """R4 P1 #1: Uncovered shares outside selected symbols fail intermediate checkpoints."""
    monkeypatch.setenv("LIVE_EXECUTION_ENABLED", "false")
    monkeypatch.delenv("ALPACA_LIVE_API_KEY", raising=False)
    monkeypatch.delenv("TIER0_LIVE_DYNAMIC_CONFIDENCE_SIZING_ENABLED", raising=False)
    monkeypatch.delenv("TIER0_LIVE_AUTO_LEVERAGE_HIGH_CONFIDENCE_ENABLED", raising=False)

    def _open_hidden_orcl(sim: Any) -> None:
        sim.set_asset("ORCL", marginable=True, shortable=True)
        sim.set_price("ORCL", "160.00")
        sim.open_position("ORCL", 3, "160.00")

    def _close_hidden_orcl(sim: Any) -> None:
        assert sim.inspect_position("ORCL") is not None
        for ord_obj in sim.inspect_orders("open", "ORCL"):
            sim.cancel_order_by_id(ord_obj.id)
        sim.close_position("ORCL")

    fail_receipt, _ = e2e.run_sim_e2e_prewall_replay_and_live_lifecycle(
        symbols=("NVDA", "AAPL"),
        output_path=tmp_path / "hidden_orcl.json",
        lake_root=tmp_path / "no-lake",
        before_replace_fault_hook=_open_hidden_orcl,
        post_flatten_hook=_close_hidden_orcl,
        allow_fail_receipt=True,
    )
    assert fail_receipt.verdict == "FAIL"
    assert fail_receipt.non_fault_all_shares_protected is False
    assert fail_receipt.peak_unprotected_shares_count >= 3
    cps = {
        c["step"]: c["measured_uncovered_shares"]
        for c in fail_receipt.live_branch_lifecycle["coverage_checkpoints"]
    }
    assert cps["post_patch_422_fault"] == 3
    assert cps["rth_ratchet_1"] == 3
    assert any(err.startswith("NON_FAULT_UNPROTECTED_SHARES:") for err in fail_receipt.errors)


@pytest.mark.usefixtures("simulated_tcp_table")
def test_r4_p1_2_post_flatten_unreadable_qty_none_fails_verdict(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """R4 P1 #2: Post-flatten position with qty=None fails clean flatten and PASS verdict."""
    monkeypatch.setenv("LIVE_EXECUTION_ENABLED", "false")
    monkeypatch.delenv("ALPACA_LIVE_API_KEY", raising=False)
    monkeypatch.delenv("TIER0_LIVE_DYNAMIC_CONFIDENCE_SIZING_ENABLED", raising=False)
    monkeypatch.delenv("TIER0_LIVE_AUTO_LEVERAGE_HIGH_CONFIDENCE_ENABLED", raising=False)

    def _return_unreadable_qty(sim: Any) -> None:
        sim.get_all_positions = lambda: [SimpleNamespace(symbol="AMD", qty=None)]

    fail_receipt, _ = e2e.run_sim_e2e_prewall_replay_and_live_lifecycle(
        symbols=("NVDA", "AAPL"),
        output_path=tmp_path / "qty_none.json",
        lake_root=tmp_path / "no-lake",
        post_flatten_hook=_return_unreadable_qty,
        allow_fail_receipt=True,
    )
    assert fail_receipt.verdict == "FAIL"
    assert "POSITIONS_UNREADABLE_AFTER_FLATTEN" in fail_receipt.errors
    assert "POSITIONS_SURVIVED_FLATTEN" in fail_receipt.errors
    clean = fail_receipt.live_branch_lifecycle["clean_flatten_readback"]
    assert clean["flattened_cleanly"] is False
    assert clean["unreadable_positions_count"] == 1
    assert clean["remaining_positions_count"] == 1


@pytest.mark.usefixtures("simulated_tcp_table")
def test_r4_p1_3_overlapping_imported_calls_never_leak_micro_live_env(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """R4 P1 #3: Overlapping concurrent runs never fail or leak TIER0_LIVE_MICRO_1SHARE_ENABLED."""
    import os
    import threading

    monkeypatch.setenv("LIVE_EXECUTION_ENABLED", "false")
    monkeypatch.delenv("ALPACA_LIVE_API_KEY", raising=False)
    monkeypatch.delenv("TIER0_LIVE_MICRO_1SHARE_ENABLED", raising=False)
    monkeypatch.delenv("TIER0_LIVE_DYNAMIC_CONFIDENCE_SIZING_ENABLED", raising=False)
    monkeypatch.delenv("TIER0_LIVE_AUTO_LEVERAGE_HIGH_CONFIDENCE_ENABLED", raising=False)

    a_paused = threading.Event()
    b_started = threading.Event()
    a_done = threading.Event()
    results: dict[str, Any] = {}
    errs: dict[str, BaseException] = {}

    def _run_a() -> None:
        try:

            def _hook_a(_sim: Any) -> None:
                assert "TIER0_LIVE_MICRO_1SHARE_ENABLED" not in os.environ
                a_paused.set()
                assert b_started.wait(timeout=15.0)

            rec, _ = e2e.run_sim_e2e_prewall_replay_and_live_lifecycle(
                symbols=("NVDA", "AAPL"),
                output_path=tmp_path / "a.json",
                lake_root=tmp_path / "no-lake",
                pre_entry_hook=_hook_a,
            )
            results["a"] = rec.verdict
        except BaseException as exc:  # noqa: BLE001
            errs["a"] = exc
        finally:
            a_done.set()

    def _run_b() -> None:
        try:

            def _hook_b(_sim: Any) -> None:
                assert "TIER0_LIVE_MICRO_1SHARE_ENABLED" not in os.environ
                b_started.set()
                assert a_done.wait(timeout=15.0)

            rec, _ = e2e.run_sim_e2e_prewall_replay_and_live_lifecycle(
                symbols=("NVDA", "AAPL"),
                output_path=tmp_path / "b.json",
                lake_root=tmp_path / "no-lake",
                pre_entry_hook=_hook_b,
            )
            results["b"] = rec.verdict
        except BaseException as exc:  # noqa: BLE001
            errs["b"] = exc

    t_a = threading.Thread(target=_run_a)
    t_a.start()
    assert a_paused.wait(timeout=15.0)
    t_b = threading.Thread(target=_run_b)
    t_b.start()
    t_a.join(timeout=30.0)
    t_b.join(timeout=30.0)

    assert not errs, f"Overlapping runs raised errors: {errs}"
    assert results == {"a": "PASS", "b": "PASS"}
    assert "TIER0_LIVE_MICRO_1SHARE_ENABLED" not in os.environ
    assert pf.is_live_micro_1share_enabled() is False


@pytest.mark.usefixtures("simulated_tcp_table")
def test_r4_p1_4_cli_rejects_incompatible_account_and_max_qty_before_sim(
    tmp_path: pathlib.Path,
) -> None:
    """R4 P1 #4: sim-e2e-live refuses --max-qty!=1, --account!=auto, and unsupported flags."""
    out_zero = tmp_path / "cap0.json"
    with pytest.raises(SystemExit) as exc0:
        e2e.main(["--mode", "sim-e2e-live", "--max-qty", "0", "--output", str(out_zero)])
    assert exc0.value.code != 0
    assert not out_zero.exists()

    out_live = tmp_path / "live_acct.json"
    with pytest.raises(SystemExit) as exc1:
        e2e.main(
            [
                "--mode",
                "sim-e2e-live",
                "--account",
                "ALPACA_LIVE1",
                "--max-qty",
                "2",
                "--output",
                str(out_live),
            ]
        )
    assert exc1.value.code != 0
    assert not out_live.exists()

    with pytest.raises(ValueError, match="max_qty"):
        e2e.run_sim_e2e_prewall_replay_and_live_lifecycle(
            output_path=tmp_path / "api_cap0.json",
            lake_root=tmp_path / "no-lake",
            max_qty=0,
        )


@pytest.mark.usefixtures("simulated_tcp_table")
def test_r4_p1_5_receipt_readback_rejects_nested_contradictions_and_stale_digest(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """R4 P1 #5: Readback rejects nested broker_calls_real=1, qty2=False, cands=0, & stale SHA."""
    monkeypatch.setenv("LIVE_EXECUTION_ENABLED", "false")
    monkeypatch.delenv("ALPACA_LIVE_API_KEY", raising=False)
    monkeypatch.delenv("TIER0_LIVE_DYNAMIC_CONFIDENCE_SIZING_ENABLED", raising=False)
    monkeypatch.delenv("TIER0_LIVE_AUTO_LEVERAGE_HIGH_CONFIDENCE_ENABLED", raising=False)

    receipt, _ = e2e.run_sim_e2e_prewall_replay_and_live_lifecycle(
        symbols=("NVDA", "AAPL"),
        output_path=tmp_path / "p1_5_base.json",
        lake_root=tmp_path / "no-lake",
    )
    assert receipt.verdict == "PASS"

    def _rehash(doc: dict[str, Any]) -> dict[str, Any]:
        body = {k: v for k, v in doc.items() if k != "receipt_sha256"}
        body["receipt_sha256"] = compute_canonical_sha256(body)
        return body

    # 1. All-zero stale digest on otherwise untouched receipt fails closed.
    stale = receipt.model_dump(mode="json") | {"receipt_sha256": "0" * 64}
    with pytest.raises(ValidationError, match="receipt_sha256 mismatch"):
        e2e.SimE2EPrewallLiveReceiptV1.model_validate(stale)

    # 2. Contradictory nested real broker calls = 1 fails closed even with fresh digest.
    bad_calls = receipt.model_dump(mode="json")
    bad_calls["live_branch_lifecycle"]["broker_calls_real"] = 1
    with pytest.raises(ValidationError, match="broker_calls_real"):
        e2e.SimE2EPrewallLiveReceiptV1.model_validate(_rehash(bad_calls))

    # 3. Contradictory qty2_choke_point_refused=False fails closed even with fresh digest.
    bad_qty2 = receipt.model_dump(mode="json")
    bad_qty2["live_branch_lifecycle"]["qty2_choke_point_refused"] = False
    with pytest.raises(ValidationError, match="Cannot certify PASS verdict"):
        e2e.SimE2EPrewallLiveReceiptV1.model_validate(_rehash(bad_qty2))

    # 4. Contradictory scanner_candidates_count=0 (even with recomputed replay_sha256) fails closed.
    bad_cands = receipt.model_dump(mode="json")
    bad_cands["lake_bar_replay"]["scanner_candidates_count"] = 0
    rp = {k: v for k, v in bad_cands["lake_bar_replay"].items() if k != "replay_sha256"}
    bad_cands["lake_bar_replay"]["replay_sha256"] = compute_canonical_sha256(rp)
    with pytest.raises(ValidationError, match="Cannot certify PASS verdict"):
        e2e.SimE2EPrewallLiveReceiptV1.model_validate(_rehash(bad_cands))


@pytest.mark.usefixtures("simulated_tcp_table")
def test_r4_p1_9_short_setup_executes_short_entry_stop_ratchet_and_flatten(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """R4 P1 #9: Mirrored SHORT fixture executes SHORT entry, stop above entry, downward ratchet."""
    monkeypatch.setenv("LIVE_EXECUTION_ENABLED", "false")
    monkeypatch.delenv("ALPACA_LIVE_API_KEY", raising=False)
    monkeypatch.delenv("TIER0_LIVE_DYNAMIC_CONFIDENCE_SIZING_ENABLED", raising=False)
    monkeypatch.delenv("TIER0_LIVE_AUTO_LEVERAGE_HIGH_CONFIDENCE_ENABLED", raising=False)

    base = node_pilot.build_deterministic_prewall_fixture_bars(("AMD",))
    mirrored = base.with_columns(
        (300.0 - pl.col("o")).alias("o"),
        (300.0 - pl.col("l")).alias("h"),
        (300.0 - pl.col("h")).alias("l"),
        (300.0 - pl.col("c")).alias("c"),
    )
    receipt, _ = e2e.run_sim_e2e_prewall_replay_and_live_lifecycle(
        symbols=("AMD",),
        output_path=tmp_path / "short_e2e.json",
        fixture_bars=mirrored,
    )
    assert receipt.verdict == "PASS"
    lead = receipt.lake_bar_replay["sized_candidates"][0]
    lc = receipt.live_branch_lifecycle
    assert lead["side"] == "SHORT"
    assert lc["side"] == "SHORT"
    assert lc["initial_stop_price"] > lc["entry_price"]
    assert lc["ratcheted_stop_price"] < lc["initial_stop_price"]
    assert lc["flattened_cleanly"] is True


@pytest.mark.usefixtures("simulated_tcp_table")
def test_r5_f1_malformed_non_list_final_responses_fail_clean_flatten(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """R5 F1: Empty dict/non-list final positions or orders responses fail closed, never PASS."""
    monkeypatch.setenv("LIVE_EXECUTION_ENABLED", "false")
    monkeypatch.delenv("ALPACA_LIVE_API_KEY", raising=False)
    monkeypatch.delenv("TIER0_LIVE_DYNAMIC_CONFIDENCE_SIZING_ENABLED", raising=False)
    monkeypatch.delenv("TIER0_LIVE_AUTO_LEVERAGE_HIGH_CONFIDENCE_ENABLED", raising=False)

    # (a) Exposed ORCL position + get_all_positions() returning {} must FAIL.
    def _bad_positions_response(sim: Any) -> None:
        sim.set_asset("ORCL", marginable=True, shortable=True)
        sim.set_price("ORCL", "160.00")
        sim.open_position("ORCL", 3, "160.00")
        assert sim.inspect_position("ORCL") is not None
        sim.get_all_positions = lambda *_a, **_kw: {}

    r_pos, _ = e2e.run_sim_e2e_prewall_replay_and_live_lifecycle(
        symbols=("NVDA", "AAPL"),
        output_path=tmp_path / "f1_pos.json",
        lake_root=tmp_path / "no-lake",
        post_flatten_hook=_bad_positions_response,
        allow_fail_receipt=True,
    )
    assert r_pos.verdict == "FAIL"
    assert r_pos.final_all_shares_protected is False
    assert "POSITIONS_UNREADABLE_AFTER_FLATTEN" in r_pos.errors
    assert (
        r_pos.live_branch_lifecycle["clean_flatten_readback"]["positions_response_valid"] is False
    )

    # (b) Resting ORCL buy + get_orders() returning {} must FAIL.
    def _bad_orders_response(sim: Any) -> None:
        sim.set_asset("ORCL", marginable=True, shortable=True)
        sim.set_price("ORCL", "160.00")
        sim.submit_order(
            LimitOrderRequest(
                symbol="ORCL",
                qty=1,
                side=OrderSide.BUY,
                time_in_force=TimeInForce.GTC,
                limit_price=1.00,
            )
        )
        assert len(sim.inspect_orders("open", "ORCL")) == 1
        sim.get_orders = lambda *_a, **_kw: {}

    r_ord, _ = e2e.run_sim_e2e_prewall_replay_and_live_lifecycle(
        symbols=("NVDA", "AAPL"),
        output_path=tmp_path / "f1_ord.json",
        lake_root=tmp_path / "no-lake",
        post_flatten_hook=_bad_orders_response,
        allow_fail_receipt=True,
    )
    assert r_ord.verdict == "FAIL"
    assert r_ord.final_all_shares_protected is False
    assert "OPEN_ORDERS_UNREADABLE_AFTER_FLATTEN" in r_ord.errors
    assert r_ord.live_branch_lifecycle["clean_flatten_readback"]["orders_response_valid"] is False


@pytest.mark.usefixtures("simulated_tcp_table")
def test_r5_f2_and_f3_readback_rejects_fake_fault_window_blank_lead_and_contrary_stops(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """R5 F2 & F3: Readback rejects post_entry fault flag, blank [{}] lead, & inverted stops."""
    monkeypatch.setenv("LIVE_EXECUTION_ENABLED", "false")
    monkeypatch.delenv("ALPACA_LIVE_API_KEY", raising=False)
    monkeypatch.delenv("TIER0_LIVE_DYNAMIC_CONFIDENCE_SIZING_ENABLED", raising=False)
    monkeypatch.delenv("TIER0_LIVE_AUTO_LEVERAGE_HIGH_CONFIDENCE_ENABLED", raising=False)

    receipt, _ = e2e.run_sim_e2e_prewall_replay_and_live_lifecycle(
        symbols=("NVDA", "AAPL"),
        output_path=tmp_path / "f23_base.json",
        lake_root=tmp_path / "no-lake",
    )
    assert receipt.verdict == "PASS"

    def _rehash(doc: dict[str, Any]) -> dict[str, Any]:
        rp = doc.get("lake_bar_replay")
        if isinstance(rp, dict) and "replay_sha256" in rp:
            rp_body = {k: v for k, v in rp.items() if k != "replay_sha256"}
            rp["replay_sha256"] = compute_canonical_sha256(rp_body)
        body = {k: v for k, v in doc.items() if k != "receipt_sha256"}
        body["receipt_sha256"] = compute_canonical_sha256(body)
        return body

    # F2: Marking post_entry as is_intentional_fault_window=True with 1 uncovered share must fail.
    f2_doc = receipt.model_dump(mode="json")
    for cp in f2_doc["live_branch_lifecycle"]["coverage_checkpoints"]:
        if cp["step"] == "post_entry":
            cp["measured_uncovered_shares"] = 1
            cp["all_shares_protected"] = False
            cp["is_intentional_fault_window"] = True
    with pytest.raises(ValidationError, match="intentional_partial_stop_fault"):
        e2e.SimE2EPrewallLiveReceiptV1.model_validate(_rehash(f2_doc))

    # F3a: Replacing sized_candidates with [{}] must fail PASS readback.
    f3a_doc = receipt.model_dump(mode="json")
    f3a_doc["lake_bar_replay"]["sized_candidates"] = [{}]
    with pytest.raises(ValidationError, match="Cannot certify PASS verdict"):
        e2e.SimE2EPrewallLiveReceiptV1.model_validate(_rehash(f3a_doc))

    # F3b: Contrary stop prices ($900 initial -> $1 ratcheted on LONG) must fail PASS readback.
    f3b_doc = receipt.model_dump(mode="json")
    f3b_doc["live_branch_lifecycle"]["initial_stop_price"] = 900.0
    f3b_doc["live_branch_lifecycle"]["ratcheted_stop_price"] = 1.0
    f3b_doc["live_branch_lifecycle"]["ratchet_trace"][-1]["stop_price"] = 1.0
    with pytest.raises(ValidationError, match="Cannot certify PASS verdict"):
        e2e.SimE2EPrewallLiveReceiptV1.model_validate(_rehash(f3b_doc))


@pytest.mark.usefixtures("simulated_tcp_table")
def test_r6_codex_r3_findings_1_to_4_receipt_readback_hardening(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """R6 (Codex R3 #1-#4): Reject omitted readback flags, bad types, retreats & post-wall lead."""
    monkeypatch.setenv("LIVE_EXECUTION_ENABLED", "false")
    monkeypatch.delenv("ALPACA_LIVE_API_KEY", raising=False)
    monkeypatch.delenv("TIER0_LIVE_DYNAMIC_CONFIDENCE_SIZING_ENABLED", raising=False)
    monkeypatch.delenv("TIER0_LIVE_AUTO_LEVERAGE_HIGH_CONFIDENCE_ENABLED", raising=False)

    receipt, _ = e2e.run_sim_e2e_prewall_replay_and_live_lifecycle(
        symbols=("NVDA", "AAPL"),
        output_path=tmp_path / "r6_base.json",
        lake_root=tmp_path / "no-lake",
    )
    assert receipt.verdict == "PASS"

    def _rehash(doc: dict[str, Any]) -> dict[str, Any]:
        rp = doc.get("lake_bar_replay")
        if isinstance(rp, dict) and "replay_sha256" in rp:
            rp_body = {k: v for k, v in rp.items() if k != "replay_sha256"}
            rp["replay_sha256"] = compute_canonical_sha256(rp_body)
        body = {k: v for k, v in doc.items() if k != "receipt_sha256"}
        body["receipt_sha256"] = compute_canonical_sha256(body)
        return body

    # R3-1: Omitting positions_response_valid or orders_response_valid (R2 receipt) must fail.
    for omitted_key in ("positions_response_valid", "orders_response_valid"):
        d1 = receipt.model_dump(mode="json")
        d1["live_branch_lifecycle"]["clean_flatten_readback"].pop(omitted_key, None)
        with pytest.raises(ValidationError, match="Cannot certify PASS verdict"):
            e2e.SimE2EPrewallLiveReceiptV1.model_validate(_rehash(d1))

    # R3-2a: Fractional measured_uncovered_shares (0.5) must fail validation (never truncate to 0).
    d2a = receipt.model_dump(mode="json")
    for cp in d2a["live_branch_lifecycle"]["coverage_checkpoints"]:
        if cp["step"] == "post_entry":
            cp["measured_uncovered_shares"] = 0.5
    with pytest.raises(ValidationError, match="measured_uncovered_shares"):
        e2e.SimE2EPrewallLiveReceiptV1.model_validate(_rehash(d2a))

    # R3-2b: String "false" for complete / all_shares_protected must fail strict bool validation.
    d2b = receipt.model_dump(mode="json")
    for cp in d2b["live_branch_lifecycle"]["coverage_checkpoints"]:
        if cp["step"] == "post_entry":
            cp["complete"] = "false"
            cp["all_shares_protected"] = "false"
    with pytest.raises(ValidationError, match="all_shares_protected|complete"):
        e2e.SimE2EPrewallLiveReceiptV1.model_validate(_rehash(d2b))

    # R3-3a: Intermediate LONG ratchet retreat ($1.00 mid-trace) fails even with rising endpoints.
    d3a = receipt.model_dump(mode="json")
    d3a["live_branch_lifecycle"]["ratchet_trace"].insert(
        1,
        {"step": "mid_retreat", "stop_price": 1.0, "mark_price": 150.0},
    )
    with pytest.raises(ValidationError, match="Cannot certify PASS verdict"):
        e2e.SimE2EPrewallLiveReceiptV1.model_validate(_rehash(d3a))

    # R3-3b: Intermediate SHORT ratchet retreat ($900 mid-trace) fails even with falling endpoints.
    d3b = receipt.model_dump(mode="json")
    d3b["live_branch_lifecycle"]["side"] = "SHORT"
    d3b["lake_bar_replay"]["sized_candidates"][0]["side"] = "SHORT"
    d3b["live_branch_lifecycle"]["initial_stop_price"] = 160.0
    d3b["live_branch_lifecycle"]["ratcheted_stop_price"] = 150.0
    d3b["live_branch_lifecycle"]["ratchet_trace"] = [
        {"step": "init", "stop_price": 160.0},
        {"step": "bad_widening", "stop_price": 900.0},
        {"step": "final", "stop_price": 150.0},
    ]
    with pytest.raises(ValidationError, match="Cannot certify PASS verdict"):
        e2e.SimE2EPrewallLiveReceiptV1.model_validate(_rehash(d3b))

    # R3-4a: Post-wall as_of_ns on lead candidate fails PASS readback even after rehashing.
    d4a = receipt.model_dump(mode="json")
    d4a["lake_bar_replay"]["sized_candidates"][0]["as_of_ns"] = 1792108800000000000
    d4a["lake_bar_replay"]["sized_candidates"][0]["as_of_utc"] = "2026-10-16T00:00:00+00:00"
    with pytest.raises(ValidationError, match="Cannot certify PASS verdict"):
        e2e.SimE2EPrewallLiveReceiptV1.model_validate(_rehash(d4a))

    # R3-4b: Forged lead last_close inconsistent with lifecycle entry_price fails PASS readback.
    d4b = receipt.model_dump(mode="json")
    d4b["lake_bar_replay"]["sized_candidates"][0]["last_close"] = 999.0
    with pytest.raises(ValidationError, match="Cannot certify PASS verdict"):
        e2e.SimE2EPrewallLiveReceiptV1.model_validate(_rehash(d4b))


@pytest.mark.usefixtures("simulated_tcp_table")
def test_r7_codex_r4_f1_lead_open_outside_recorded_bar_span_rejected(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """R7 (Codex R4 F1): Receipt rejects lead open outside recorded bar span or != symbol last."""
    monkeypatch.setenv("LIVE_EXECUTION_ENABLED", "false")
    monkeypatch.delenv("ALPACA_LIVE_API_KEY", raising=False)
    monkeypatch.delenv("TIER0_LIVE_DYNAMIC_CONFIDENCE_SIZING_ENABLED", raising=False)
    monkeypatch.delenv("TIER0_LIVE_AUTO_LEVERAGE_HIGH_CONFIDENCE_ENABLED", raising=False)

    receipt, _ = e2e.run_sim_e2e_prewall_replay_and_live_lifecycle(
        symbols=("NVDA", "AAPL"),
        output_path=tmp_path / "r7_f1_base.json",
        lake_root=tmp_path / "no-lake",
    )
    assert receipt.verdict == "PASS"
    bar_prov = receipt.lake_bar_replay["bar_provenance"]
    lead_sym = receipt.lake_bar_replay["sized_candidates"][0]["symbol"]
    assert (
        bar_prov["last_bar_open_ns_by_symbol"][lead_sym]
        == (receipt.lake_bar_replay["sized_candidates"][0]["last_bar_open_ns"])
    )

    def _rehash(doc: dict[str, Any]) -> dict[str, Any]:
        rp = doc["lake_bar_replay"]
        rp_body = {k: v for k, v in rp.items() if k != "replay_sha256"}
        rp["replay_sha256"] = compute_canonical_sha256(rp_body)
        body = {k: v for k, v in doc.items() if k != "receipt_sha256"}
        body["receipt_sha256"] = compute_canonical_sha256(body)
        return body

    # (a) Move lead open to 23:49 UTC and close to 23:50 UTC on 2026-10-15 (in-wall, outside span).
    f1_beyond = receipt.model_dump(mode="json")
    open_2349 = int(datetime.fromisoformat("2026-10-15T23:49:00+00:00").timestamp()) * 1_000_000_000
    close_2350 = open_2349 + 60_000_000_000
    f1_beyond["lake_bar_replay"]["sized_candidates"][0]["last_bar_open_ns"] = open_2349
    f1_beyond["lake_bar_replay"]["sized_candidates"][0]["as_of_ns"] = close_2350
    f1_beyond["lake_bar_replay"]["sized_candidates"][0]["as_of_utc"] = "2026-10-15T23:50:00+00:00"
    with pytest.raises(ValidationError, match="Cannot certify PASS verdict"):
        e2e.SimE2EPrewallLiveReceiptV1.model_validate(_rehash(f1_beyond))

    # (b) Move lead open 5 minutes earlier (inside overall span but != symbol's recorded last open).
    f1_stale = receipt.model_dump(mode="json")
    orig_open = int(f1_stale["lake_bar_replay"]["sized_candidates"][0]["last_bar_open_ns"])
    earlier_open = orig_open - 5 * 60_000_000_000
    earlier_close = earlier_open + 60_000_000_000
    f1_stale["lake_bar_replay"]["sized_candidates"][0]["last_bar_open_ns"] = earlier_open
    f1_stale["lake_bar_replay"]["sized_candidates"][0]["as_of_ns"] = earlier_close
    f1_stale["lake_bar_replay"]["sized_candidates"][0]["as_of_utc"] = datetime.fromtimestamp(
        earlier_close / 1_000_000_000, UTC
    ).isoformat()
    with pytest.raises(ValidationError, match="Cannot certify PASS verdict"):
        e2e.SimE2EPrewallLiveReceiptV1.model_validate(_rehash(f1_stale))


# --------------------------------------------------------------------------------------------
# R8 (Codex R5 finding 1): every observed replay endpoint recorded in more than one form
# (numeric vs UTC, global vs per-symbol, bars vs playback decision) must agree on readback.
# --------------------------------------------------------------------------------------------
_R8_NS = 1_000_000_000
_R8_BAR_NS = 60 * _R8_NS
_R8_OPEN_2349_NS = int(datetime.fromisoformat("2026-10-15T23:49:00+00:00").timestamp()) * _R8_NS
_R8_TIME_ERR = "time provenance inconsistent"


def _r8_iso(ns: int) -> str:
    return datetime.fromtimestamp(ns // _R8_NS, UTC).isoformat()


def _r8_rehash(doc: dict[str, Any]) -> dict[str, Any]:
    """Recompute replay + receipt digests so a tampered receipt stays digest-consistent."""
    rp = doc["lake_bar_replay"]
    if "replay_sha256" in rp:
        rp["replay_sha256"] = compute_canonical_sha256(
            {k: v for k, v in rp.items() if k != "replay_sha256"}
        )
    body = {k: v for k, v in doc.items() if k != "receipt_sha256"}
    body["receipt_sha256"] = compute_canonical_sha256(body)
    # Prove internal digest consistency: any later rejection cannot be a digest mismatch.
    if "replay_sha256" in body["lake_bar_replay"]:
        assert body["lake_bar_replay"]["replay_sha256"] == compute_canonical_sha256(
            {k: v for k, v in body["lake_bar_replay"].items() if k != "replay_sha256"}
        )
    assert body["receipt_sha256"] == compute_canonical_sha256(
        {k: v for k, v in body.items() if k != "receipt_sha256"}
    )
    return body


def _r8_certified_lake_receipt(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    symbols: tuple[str, ...],
    label: str,
    *,
    drop_last_bar_of: str | None = None,
) -> e2e.SimE2EPrewallLiveReceiptV1:
    """Certified REAL_PREWALL_SIP_LAKE receipt from a synthetic 2026-10-15 parquet partition."""
    monkeypatch.setenv("LIVE_EXECUTION_ENABLED", "false")
    monkeypatch.delenv("ALPACA_LIVE_API_KEY", raising=False)
    monkeypatch.delenv("TIER0_LIVE_DYNAMIC_CONFIDENCE_SIZING_ENABLED", raising=False)
    monkeypatch.delenv("TIER0_LIVE_AUTO_LEVERAGE_HIGH_CONFIDENCE_ENABLED", raising=False)
    lake_root = tmp_path / f"{label}_lake"
    part_dir = lake_root / "2026-10-15"
    part_dir.mkdir(parents=True)
    day_open_ns = int(datetime.fromisoformat("2026-10-15T00:00:00-04:00").timestamp()) * _R8_NS
    day_bars = node_pilot.build_deterministic_prewall_fixture_bars(symbols).filter(
        pl.col("t_ns") >= day_open_ns
    )
    assert day_bars.height == 180 * len(symbols)
    if drop_last_bar_of is not None:
        last_ns = int(cast(int, day_bars["t_ns"].max()))
        day_bars = day_bars.filter(
            ~((pl.col("symbol") == drop_last_bar_of) & (pl.col("t_ns") == last_ns))
        )
        assert day_bars.height == 180 * len(symbols) - 1
    day_bars.write_parquet(part_dir / "bars.parquet")
    receipt, _ = e2e.run_sim_e2e_prewall_replay_and_live_lifecycle(
        symbols=symbols,
        output_path=tmp_path / f"{label}.json",
        lake_root=lake_root,
        trading_date="2026-10-15",
        require_real_lake=True,
    )
    assert receipt.verdict == "PASS"
    assert receipt.lake_replay_certified is True
    assert receipt.provenance_tier == "REAL_PREWALL_SIP_LAKE"
    return receipt


def _r8_assert_time_rejection(doc: dict[str, Any], reason: str) -> None:
    """Readback must refuse on the named time cross-check, never on a digest mismatch."""
    with pytest.raises(ValidationError) as exc_info:
        e2e.SimE2EPrewallLiveReceiptV1.model_validate(_r8_rehash(doc))
    msgs = [str(err["msg"]) for err in exc_info.value.errors()]
    assert len(msgs) == 1, msgs
    assert _R8_TIME_ERR in msgs[0], msgs
    assert reason in msgs[0], msgs
    assert "mismatch" not in msgs[0]
    assert "replay_sha256" not in msgs[0]


def _r8_forge_reviewer_tamper(doc: dict[str, Any], lead_sym: str) -> dict[str, Any]:
    """The reviewer's five-field tamper: lead (3 fields) + both numeric last-open fields."""
    rp = doc["lake_bar_replay"]
    rp["sized_candidates"][0]["last_bar_open_ns"] = _R8_OPEN_2349_NS
    rp["sized_candidates"][0]["as_of_ns"] = _R8_OPEN_2349_NS + _R8_BAR_NS
    rp["sized_candidates"][0]["as_of_utc"] = _r8_iso(_R8_OPEN_2349_NS + _R8_BAR_NS)
    rp["bar_provenance"]["last_bar_open_ns"] = _R8_OPEN_2349_NS
    rp["bar_provenance"]["last_bar_open_ns_by_symbol"][lead_sym] = _R8_OPEN_2349_NS
    return doc


@pytest.mark.usefixtures("simulated_tcp_table")
def test_r8_codex_r5_f1_contradictory_observed_times_never_certify_a_replay(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """R8 (Codex R5 F1): numeric last-open moved to 23:49 while UTC + playback stay at 14:59."""
    receipt = _r8_certified_lake_receipt(tmp_path, monkeypatch, ("AMD",), "r8_f1")
    prov = receipt.lake_bar_replay["bar_provenance"]
    lead = receipt.lake_bar_replay["sized_candidates"][0]
    assert prov["bars_count"] == 180
    assert prov["symbols"] == ["AMD"]
    assert prov["max_bar_open_utc"] == "2026-10-15T14:59:00+00:00"
    assert lead["as_of_utc"] == "2026-10-15T15:00:00+00:00"
    assert receipt.lake_bar_replay["playback_lookup_provenance"]["as_of_utc"] == (
        "2026-10-15T15:00:00+00:00"
    )

    # CONTROL (passes at 76df4e0d): the untampered receipt still certifies after a rehash.
    ok = e2e.SimE2EPrewallLiveReceiptV1.model_validate(_r8_rehash(receipt.model_dump(mode="json")))
    assert ok.verdict == "PASS"
    assert ok.lake_replay_certified is True

    # CONTROL (passes at 76df4e0d): moving the lead alone is already refused.
    lead_only = receipt.model_dump(mode="json")
    lead_only["lake_bar_replay"]["sized_candidates"][0]["last_bar_open_ns"] = _R8_OPEN_2349_NS
    lead_only["lake_bar_replay"]["sized_candidates"][0]["as_of_ns"] = _R8_OPEN_2349_NS + _R8_BAR_NS
    lead_only["lake_bar_replay"]["sized_candidates"][0]["as_of_utc"] = _r8_iso(
        _R8_OPEN_2349_NS + _R8_BAR_NS
    )
    with pytest.raises(ValidationError, match="Cannot certify PASS verdict"):
        e2e.SimE2EPrewallLiveReceiptV1.model_validate(_r8_rehash(lead_only))

    # REGRESSION (finding 1): lead + both numeric last-open fields say 23:49, while the recorded
    # max_bar_open_utc (14:59), playback decision (15:00), parquet and bar digests are kept.
    forged = _r8_forge_reviewer_tamper(receipt.model_dump(mode="json"), "AMD")
    f_rp = forged["lake_bar_replay"]
    assert f_rp["bar_provenance"]["max_bar_open_utc"] == "2026-10-15T14:59:00+00:00"
    assert f_rp["playback_lookup_provenance"]["as_of_utc"] == "2026-10-15T15:00:00+00:00"
    assert f_rp["bar_provenance"]["bars_sha256"] == prov["bars_sha256"]
    assert f_rp["bar_provenance"]["parquet_files_sha256"] == prov["parquet_files_sha256"]
    _r8_assert_time_rejection(forged, "max_bar_open_utc disagrees with last_bar_open_ns")

    # The same forged times with verdict flipped to FAIL must not keep lake_replay_certified=True.
    forged_fail = json.loads(json.dumps(forged))
    forged_fail["verdict"] = "FAIL"
    forged_fail["errors"] = ["SYNTHETIC_FAIL_REASON"]
    assert forged_fail["lake_replay_certified"] is True
    _r8_assert_time_rejection(forged_fail, "max_bar_open_utc disagrees with last_bar_open_ns")

    # ISOLATING NEIGHBOUR (A/N2): the forger also rewrites max_bar_open_utc, so every bar endpoint
    # agrees on 23:49; only the recorded playback decision (15:00) contradicts the 23:50 close.
    forged_utc = json.loads(json.dumps(forged))
    forged_utc["lake_bar_replay"]["bar_provenance"]["max_bar_open_utc"] = _r8_iso(_R8_OPEN_2349_NS)
    _r8_assert_time_rejection(
        forged_utc, "playback decision disagrees with per-symbol bar close times"
    )

    # ISOLATING NEIGHBOUR (A/N3): the forger instead rewrites the playback decision to 23:50, so
    # the playback check agrees; only the UTC twin of the last open (14:59) can catch it.
    forged_pb = json.loads(json.dumps(forged))
    forged_pb["lake_bar_replay"]["playback_lookup_provenance"]["as_of_ns"] = (
        _R8_OPEN_2349_NS + _R8_BAR_NS
    )
    forged_pb["lake_bar_replay"]["playback_lookup_provenance"]["as_of_utc"] = _r8_iso(
        _R8_OPEN_2349_NS + _R8_BAR_NS
    )
    _r8_assert_time_rejection(forged_pb, "max_bar_open_utc disagrees with last_bar_open_ns")

    # NEIGHBOUR (A/N9): dropping the nested replay digest instead of recomputing it.
    no_digest = json.loads(json.dumps(forged))
    del no_digest["lake_bar_replay"]["replay_sha256"]
    with pytest.raises(ValidationError) as exc_info:
        e2e.SimE2EPrewallLiveReceiptV1.model_validate(_r8_rehash(no_digest))
    assert "replay_sha256 is required" in str(exc_info.value.errors()[0]["msg"])
    clean_no_digest = receipt.model_dump(mode="json")
    del clean_no_digest["lake_bar_replay"]["replay_sha256"]
    with pytest.raises(ValidationError) as exc_info:
        e2e.SimE2EPrewallLiveReceiptV1.model_validate(_r8_rehash(clean_no_digest))
    assert "replay_sha256 is required" in str(exc_info.value.errors()[0]["msg"])


@pytest.mark.usefixtures("simulated_tcp_table")
def test_r8_codex_r5_f1_single_form_time_disagreements_each_refuse_certification(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """R8 (Codex R5 F1 class): one endpoint form changed at a time; each must refuse."""
    receipt = _r8_certified_lake_receipt(tmp_path, monkeypatch, ("AMD",), "r8_f1_single")
    base_doc = receipt.model_dump(mode="json")
    bp0 = base_doc["lake_bar_replay"]["bar_provenance"]
    orig_last = int(bp0["last_bar_open_ns"])

    def _mut(path: tuple[str, ...], value: Any) -> dict[str, Any]:
        doc = json.loads(json.dumps(base_doc))
        node: Any = doc["lake_bar_replay"]
        for key in path[:-1]:
            node = node[key]
        node[path[-1]] = value
        return doc

    # A/N1: only the GLOBAL numeric last open disagrees (per-symbol, lead and UTC untouched).
    _r8_assert_time_rejection(
        _mut(("bar_provenance", "last_bar_open_ns"), _R8_OPEN_2349_NS),
        "max_bar_open_utc disagrees with last_bar_open_ns",
    )
    # A/N8: only the global UTC form disagrees, or is malformed.
    for bad_utc in ("2026-10-15T23:49:00+00:00", "2026-10-15T14:59:00Z", "not-a-time", None):
        _r8_assert_time_rejection(
            _mut(("bar_provenance", "max_bar_open_utc"), bad_utc),
            "max_bar_open_utc disagrees with last_bar_open_ns",
        )
    # A/N7: the first-bar twins disagree (UTC form moved, then numeric form moved).
    _r8_assert_time_rejection(
        _mut(("bar_provenance", "first_bar_open_utc"), "2026-10-15T12:01:00+00:00"),
        "first_bar_open_utc disagrees with first_bar_open_ns",
    )
    _r8_assert_time_rejection(
        _mut(("bar_provenance", "first_bar_open_ns"), orig_last),
        "first_bar_open_utc disagrees with first_bar_open_ns",
    )
    # A/M3: only the playback decision clock disagrees (recorded after every bar close).
    late_pb = _mut(("playback_lookup_provenance", "as_of_ns"), _R8_OPEN_2349_NS + _R8_BAR_NS)
    late_pb["lake_bar_replay"]["playback_lookup_provenance"]["as_of_utc"] = _r8_iso(
        _R8_OPEN_2349_NS + _R8_BAR_NS
    )
    _r8_assert_time_rejection(
        late_pb, "playback decision disagrees with per-symbol bar close times"
    )
    # A/N8: only the playback UTC form disagrees with its numeric twin.
    _r8_assert_time_rejection(
        _mut(("playback_lookup_provenance", "as_of_utc"), "2026-10-15T15:01:00+00:00"),
        "playback as_of_utc disagrees with as_of_ns",
    )
    # The numeric cutoff disagrees with the recorded cutoff date.
    _r8_assert_time_rejection(
        _mut(("bar_provenance", "prewall_cutoff_utc_ns"), orig_last + _R8_BAR_NS),
        "prewall_cutoff_utc_ns disagrees with prewall_cutoff_date",
    )
    # A/N10: the partition date disagrees with the Eastern date of the recorded opens.
    for bad_partition in ("2026-10-14", None, "not-a-date"):
        _r8_assert_time_rejection(
            _mut(("bar_provenance", "partition_date"), bad_partition),
            "partition_date disagrees with recorded bar opens",
        )
    # A/M1: dropping the per-symbol map (and symbols) removes the per-symbol binding; with it
    # gone a lead moved to an earlier open inside the span used to certify.
    for dropped in (("last_bar_open_ns_by_symbol",), ("last_bar_open_ns_by_symbol", "symbols")):
        unbound = json.loads(json.dumps(base_doc))
        for key in dropped:
            del unbound["lake_bar_replay"]["bar_provenance"][key]
        early_open = orig_last - 59 * _R8_BAR_NS
        lead_c = unbound["lake_bar_replay"]["sized_candidates"][0]
        lead_c["last_bar_open_ns"] = early_open
        lead_c["as_of_ns"] = early_open + _R8_BAR_NS
        lead_c["as_of_utc"] = _r8_iso(early_open + _R8_BAR_NS)
        if "symbols" in dropped:
            _r8_assert_time_rejection(unbound, "last_bar_open_ns_by_symbol disagrees with symbols")
        else:
            # Single symbol + no map: the pre-existing global fallback already refuses the lead.
            with pytest.raises(ValidationError, match="Cannot certify PASS verdict"):
                e2e.SimE2EPrewallLiveReceiptV1.model_validate(_r8_rehash(unbound))
        # With the lead untouched, the missing map alone is refused by the new cross-check.
        only_dropped = json.loads(json.dumps(base_doc))
        for key in dropped:
            del only_dropped["lake_bar_replay"]["bar_provenance"][key]
        _r8_assert_time_rejection(only_dropped, "last_bar_open_ns_by_symbol disagrees with symbols")


@pytest.mark.usefixtures("simulated_tcp_table")
def test_r8_codex_r5_f1_per_symbol_only_disagreement_refuses_certification(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """R8 (Codex R5 F1 class): a NON-lead symbol's per-symbol last open disagrees on its own."""
    receipt = _r8_certified_lake_receipt(tmp_path, monkeypatch, ("AMD", "NVDA"), "r8_f1_two")
    rp = receipt.lake_bar_replay
    lead_sym = str(rp["sized_candidates"][0]["symbol"])
    other_sym = next(s for s in rp["bar_provenance"]["symbols"] if s != lead_sym)
    orig_last = int(rp["bar_provenance"]["last_bar_open_ns"])
    assert rp["bar_provenance"]["last_bar_open_ns_by_symbol"][other_sym] == orig_last

    # CONTROL: the untampered two-symbol receipt certifies.
    ok = e2e.SimE2EPrewallLiveReceiptV1.model_validate(_r8_rehash(receipt.model_dump(mode="json")))
    assert ok.lake_replay_certified is True

    # A/N6: only the non-lead per-symbol entry moves 30 minutes earlier. Global last open, lead
    # and UTC forms are untouched, yet the recorded 15:00 playback decision now postdates that
    # symbol's close (14:30), i.e. the scan would have consumed profiles from its future.
    stale = receipt.model_dump(mode="json")
    stale["lake_bar_replay"]["bar_provenance"]["last_bar_open_ns_by_symbol"][other_sym] = (
        orig_last - 30 * _R8_BAR_NS
    )
    _r8_assert_time_rejection(stale, "playback decision disagrees with per-symbol bar close times")

    # A/N5: only the non-lead per-symbol entry moves LATER than the recorded global last open.
    late = receipt.model_dump(mode="json")
    late["lake_bar_replay"]["bar_provenance"]["last_bar_open_ns_by_symbol"][other_sym] = (
        orig_last + 5 * _R8_BAR_NS
    )
    _r8_assert_time_rejection(late, "last_bar_open_ns disagrees with last_bar_open_ns_by_symbol")

    # A per-symbol entry for a symbol the bars never covered.
    ghost = receipt.model_dump(mode="json")
    ghost["lake_bar_replay"]["bar_provenance"]["last_bar_open_ns_by_symbol"]["GHOST"] = orig_last
    _r8_assert_time_rejection(ghost, "last_bar_open_ns_by_symbol disagrees with symbols")

    # A/M1 (two symbols): with the per-symbol map dropped, the lead moved five minutes earlier
    # inside the span has no binding left; the missing map itself must refuse.
    unbound = receipt.model_dump(mode="json")
    del unbound["lake_bar_replay"]["bar_provenance"]["last_bar_open_ns_by_symbol"]
    lead_c = unbound["lake_bar_replay"]["sized_candidates"][0]
    lead_c["last_bar_open_ns"] = orig_last - 5 * _R8_BAR_NS
    lead_c["as_of_ns"] = orig_last - 4 * _R8_BAR_NS
    lead_c["as_of_utc"] = _r8_iso(orig_last - 4 * _R8_BAR_NS)
    _r8_assert_time_rejection(unbound, "last_bar_open_ns_by_symbol disagrees with symbols")

    # A/M2: a non-lead sized candidate whose own clock disagrees with its per-symbol last open.
    cands = rp["sized_candidates"]
    assert len(cands) == 2
    skew = receipt.model_dump(mode="json")
    c1 = skew["lake_bar_replay"]["sized_candidates"][1]
    c1["last_bar_open_ns"] = int(c1["last_bar_open_ns"]) - 5 * _R8_BAR_NS
    c1["as_of_ns"] = int(c1["as_of_ns"]) - 5 * _R8_BAR_NS
    c1["as_of_utc"] = _r8_iso(int(c1["as_of_ns"]))
    _r8_assert_time_rejection(skew, "sized candidate clock disagrees with per-symbol last open")
    skew_utc = receipt.model_dump(mode="json")
    skew_utc["lake_bar_replay"]["sized_candidates"][1]["as_of_utc"] = "2026-10-15T23:50:00+00:00"
    _r8_assert_time_rejection(skew_utc, "sized candidate clock disagrees with per-symbol last open")


@pytest.mark.usefixtures("simulated_tcp_table")
def test_r8_codex_r5_f1_staggered_last_bars_still_certify(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """R8 control (A/N12): legitimate staggered last bars certify; playback = earliest close."""
    probe = _r8_certified_lake_receipt(tmp_path, monkeypatch, ("AMD", "NVDA"), "r8_stagger_probe")
    lead_sym = str(probe.lake_bar_replay["sized_candidates"][0]["symbol"])
    other_sym = next(s for s in probe.lake_bar_replay["bar_provenance"]["symbols"] if s != lead_sym)
    for label, dropped in (("other", other_sym), ("lead", lead_sym)):
        receipt = _r8_certified_lake_receipt(
            tmp_path, monkeypatch, ("AMD", "NVDA"), f"r8_stagger_{label}", drop_last_bar_of=dropped
        )
        rp = receipt.lake_bar_replay
        by_sym = rp["bar_provenance"]["last_bar_open_ns_by_symbol"]
        kept = next(s for s in by_sym if s != dropped)
        assert by_sym[dropped] == by_sym[kept] - _R8_BAR_NS
        assert rp["bar_provenance"]["last_bar_open_ns"] == by_sym[kept]
        # The playback decision is the EARLIEST per-symbol close, not the lead's own close.
        assert rp["playback_lookup_provenance"]["as_of_ns"] == by_sym[dropped] + _R8_BAR_NS
        clocks = {str(c["symbol"]): int(c["as_of_ns"]) for c in rp["sized_candidates"]}
        assert clocks[kept] == by_sym[kept] + _R8_BAR_NS
        reread = e2e.SimE2EPrewallLiveReceiptV1.model_validate(
            _r8_rehash(receipt.model_dump(mode="json"))
        )
        assert reread.verdict == "PASS"
        assert reread.lake_replay_certified is True


# --------------------------------------------------------------------------------------------
# R9 (independent review of bf4b1a9e, P1-A and P1-B): a receipt states where its evidence came
# from. One certification rule is derived from bar_provenance and must hold at the receipt, the
# replay and bar_provenance; code digests are measured or the run aborts; the digest match is
# derived on write and on read-back. Every receipt below is written by the real writer first.
# --------------------------------------------------------------------------------------------
_R9_CERT_ERR = "lake replay certification inconsistent"
_R9_DIGEST_ERR = "replay code digest inconsistent"
_R9_UNAVAILABLE = "replay code digest unavailable"
_R9_REAL = "REAL_PREWALL_SIP_LAKE"
_R9_FIXTURE = "DETERMINISTIC_CI_FIXTURE"
# What the removed fallback recorded when source hashing failed (evidence/head-followup.log:26).
_R9_LEGACY_PLACEHOLDER = "3b785d23c5f916f21e6b6f5dc6b0dcc76ccf20f20ab524506a56f6aca6427d1a"


def _r9_offline_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LIVE_EXECUTION_ENABLED", "false")
    monkeypatch.delenv("ALPACA_LIVE_API_KEY", raising=False)
    monkeypatch.delenv("TIER0_LIVE_DYNAMIC_CONFIDENCE_SIZING_ENABLED", raising=False)
    monkeypatch.delenv("TIER0_LIVE_AUTO_LEVERAGE_HIGH_CONFIDENCE_ENABLED", raising=False)


@pytest.fixture(scope="module")
def r9_receipts(tmp_path_factory: pytest.TempPathFactory) -> dict[str, str]:
    """Two honest receipts, written once by the real writer; tests tamper with parsed copies."""
    root = tmp_path_factory.mktemp("r9_receipts")
    with pytest.MonkeyPatch.context() as mp:
        _r9_offline_env(mp)
        table = root / "tcp"
        table.write_text("sl local_address rem_address st\n")
        mp.setattr(pf, "DEFAULT_PROC_NET_PATHS", (table,))
        fixture, _ = e2e.run_sim_e2e_prewall_replay_and_live_lifecycle(
            symbols=("NVDA", "AAPL"),
            output_path=root / "fixture.json",
            lake_root=root / "no-lake",
        )
        certified = _r8_certified_lake_receipt(root, mp, ("AMD",), "r9_certified")
    assert fixture.verdict == "PASS"
    assert fixture.provenance_tier == _R9_FIXTURE
    assert fixture.lake_replay_certified is False
    return {
        "fixture": json.dumps(fixture.model_dump(mode="json")),
        "certified": json.dumps(certified.model_dump(mode="json")),
    }


def _r9_doc(r9_receipts: dict[str, str], name: str) -> dict[str, Any]:
    return cast(dict[str, Any], json.loads(r9_receipts[name]))


def _r9_as_fail(doc: dict[str, Any]) -> dict[str, Any]:
    doc["verdict"] = "FAIL"
    doc["errors"] = ["R9_SYNTHETIC_FAIL_REASON"]
    return doc


def _r9_as_uncovered_lake(doc: dict[str, Any]) -> dict[str, Any]:
    """The honest shape of a lake load that missed a requested symbol: real tier, uncertified."""
    rp = doc["lake_bar_replay"]
    bp = rp["bar_provenance"]
    assert bp["requested_symbols"] == ["AMD"]
    bp["requested_symbols"] = ["AMD", "MSFT"]
    bp["missing_symbols"] = ["MSFT"]
    for layer in (doc, rp, bp):
        layer["lake_replay_certified"] = False
    return doc


def _r9_read_back(doc: dict[str, Any]) -> e2e.SimE2EPrewallLiveReceiptV1:
    return e2e.SimE2EPrewallLiveReceiptV1.model_validate(_r8_rehash(doc))


def _r9_assert_single_refusal(doc: dict[str, Any], marker: str) -> str:
    """Readback refuses a digest-consistent receipt with exactly one message naming ``marker``."""
    with pytest.raises(ValidationError) as exc_info:
        _r9_read_back(doc)
    msgs = [str(err["msg"]) for err in exc_info.value.errors()]
    assert len(msgs) == 1, msgs
    assert marker in msgs[0], msgs
    assert "receipt_sha256" not in msgs[0], msgs
    return msgs[0]


def _r9_lake_partition(root: pathlib.Path, symbols: tuple[str, ...]) -> pathlib.Path:
    """A synthetic 2026-10-15 parquet partition, as _r8_certified_lake_receipt builds it."""
    lake_root = root / "lake"
    part_dir = lake_root / "2026-10-15"
    part_dir.mkdir(parents=True)
    day_open_ns = int(datetime.fromisoformat("2026-10-15T00:00:00-04:00").timestamp()) * _R8_NS
    node_pilot.build_deterministic_prewall_fixture_bars(symbols).filter(
        pl.col("t_ns") >= day_open_ns
    ).write_parquet(part_dir / "bars.parquet")
    return lake_root


def _r9_published_files(folder: pathlib.Path) -> list[str]:
    return sorted(p.name for p in folder.iterdir() if p.is_file())


# ---- P1-A, reader -----------------------------------------------------------------------------


def test_r9_control_untouched_fixture_receipt_reads_back_uncertified(
    r9_receipts: dict[str, str],
) -> None:
    """R9 control: an honest fixture receipt is PASS, fixture tier and explicitly uncertified."""
    doc = _r9_doc(r9_receipts, "fixture")
    bp = doc["lake_bar_replay"]["bar_provenance"]
    assert bp["source"] == "deterministic_prewall_fixture"
    assert "parquet_files_sha256" not in bp
    reread = _r9_read_back(doc)
    assert reread.verdict == "PASS"
    assert reread.provenance_tier == _R9_FIXTURE
    assert reread.lake_replay_certified is False
    for layer in (reread.lake_bar_replay, reread.lake_bar_replay["bar_provenance"]):
        assert layer["provenance_tier"] == _R9_FIXTURE
        assert layer["lake_replay_certified"] is False


def test_r9_control_untouched_certified_receipt_reads_back_certified(
    r9_receipts: dict[str, str],
) -> None:
    """R9 control: an honest, fully covered parquet load is PASS, real tier and certified."""
    doc = _r9_doc(r9_receipts, "certified")
    bp = doc["lake_bar_replay"]["bar_provenance"]
    assert bp["source"] == "sip_parquet_lake"
    assert bp["partition_date"] == "2026-10-15"
    assert bp["partition_path"] == "r9_certified_lake/2026-10-15"
    assert list(bp["parquet_files_sha256"]) == ["bars.parquet"]
    assert bp["requested_symbols"] == bp["covered_symbols"] == bp["symbols"] == ["AMD"]
    assert bp["missing_symbols"] == []
    reread = _r9_read_back(doc)
    assert reread.verdict == "PASS"
    assert reread.provenance_tier == _R9_REAL
    assert reread.lake_replay_certified is True
    for layer in (reread.lake_bar_replay, reread.lake_bar_replay["bar_provenance"]):
        assert layer["provenance_tier"] == _R9_REAL
        assert layer["lake_replay_certified"] is True


def test_r9_control_honest_uncovered_lake_receipt_reads_back_real_uncertified(
    r9_receipts: dict[str, str],
) -> None:
    """R9 control: a lake load that missed a requested symbol stays readable, uncertified."""
    reread = _r9_read_back(_r9_as_uncovered_lake(_r9_doc(r9_receipts, "certified")))
    assert reread.verdict == "PASS"
    assert reread.provenance_tier == _R9_REAL
    assert reread.lake_replay_certified is False


def test_r9_control_outer_only_tier_or_flag_flip_stays_refused(
    r9_receipts: dict[str, str],
) -> None:
    """R9 control: the outer-vs-replay disagreement refused before the repair is still refused."""
    for key, value in (("lake_replay_certified", False), ("provenance_tier", _R9_FIXTURE)):
        doc = _r9_doc(r9_receipts, "certified")
        doc[key] = value
        with pytest.raises(ValidationError):
            _r9_read_back(doc)


@pytest.mark.parametrize("claim", ["flag_only", "flag_and_tier", "flag_at_all_three_layers"])
def test_r9_p1a_fixture_receipt_claiming_certification_is_refused(
    r9_receipts: dict[str, str],
    claim: str,
) -> None:
    """R9 P1-A: a fixture source never reads back as certified, whatever the flags or tier say."""
    doc = _r9_doc(r9_receipts, "fixture")
    rp = doc["lake_bar_replay"]
    bp = rp["bar_provenance"]
    assert bp["source"] == "deterministic_prewall_fixture"
    assert bp["lake_replay_certified"] is False
    assert bp.get("parquet_files_sha256") is None
    layers = (doc, rp, bp) if claim == "flag_at_all_three_layers" else (doc, rp)
    for layer in layers:
        layer["lake_replay_certified"] = True
        if claim == "flag_and_tier":
            layer["provenance_tier"] = _R9_REAL
    _r9_assert_single_refusal(doc, _R9_CERT_ERR)


_R9_BROKEN_EVIDENCE: tuple[str, ...] = (
    "file_digests_removed",
    "file_digests_empty",
    "file_digest_not_hex",
    "file_digest_uppercase",
    "file_digests_a_list",
    "file_digest_value_a_list",
    "source_deterministic_fixture",
    "source_fixture_bars",
    "source_removed",
    "source_unknown",
    "partition_path_other_date",
    "partition_date_compact",
    "requested_symbol_missing",
    "missing_symbols_only",
    "covered_symbols_differ",
    "requested_symbols_duplicated",
    "requested_symbols_nested_list",
    "requested_symbols_not_a_list",
    "bar_provenance_flag_false",
    "bar_provenance_flag_removed",
    "bar_provenance_tier_fixture",
    "bar_provenance_tier_removed",
    "replay_flag_string_false",
    "replay_flag_int_one",
    "replay_tier_removed",
)


def _r9_break_certified_evidence(doc: dict[str, Any], variant: str) -> None:
    rp = doc["lake_bar_replay"]
    bp = rp["bar_provenance"]
    file_digest = bp["parquet_files_sha256"]["bars.parquet"]
    if variant == "file_digests_removed":
        del bp["parquet_files_sha256"]
    elif variant == "file_digests_empty":
        bp["parquet_files_sha256"] = {}
    elif variant == "file_digest_not_hex":
        bp["parquet_files_sha256"] = {"bars.parquet": "x"}
    elif variant == "file_digest_uppercase":
        bp["parquet_files_sha256"] = {"bars.parquet": file_digest.upper()}
    elif variant == "file_digests_a_list":
        bp["parquet_files_sha256"] = [file_digest]
    elif variant == "file_digest_value_a_list":
        bp["parquet_files_sha256"] = {"bars.parquet": [file_digest]}
    elif variant == "source_deterministic_fixture":
        bp["source"] = "deterministic_prewall_fixture"
    elif variant == "source_fixture_bars":
        bp["source"] = "fixture_bars"
    elif variant == "source_removed":
        del bp["source"]
    elif variant == "source_unknown":
        bp["source"] = "sip_parquet_lake_v2"
    elif variant == "partition_path_other_date":
        bp["partition_path"] = "r9_certified_lake/2026-10-14"
    elif variant == "partition_date_compact":
        bp["partition_date"] = "20261015"
    elif variant == "requested_symbol_missing":
        bp["requested_symbols"] = ["AMD", "MSFT"]
        bp["missing_symbols"] = ["MSFT"]
    elif variant == "missing_symbols_only":
        bp["missing_symbols"] = ["MSFT"]
    elif variant == "covered_symbols_differ":
        bp["covered_symbols"] = ["AMD", "MSFT"]
    elif variant == "requested_symbols_duplicated":
        bp["requested_symbols"] = ["AMD", "AMD"]
    elif variant == "requested_symbols_nested_list":
        bp["requested_symbols"] = [["AMD"]]
    elif variant == "requested_symbols_not_a_list":
        bp["requested_symbols"] = "AMD"
    elif variant == "bar_provenance_flag_false":
        bp["lake_replay_certified"] = False
    elif variant == "bar_provenance_flag_removed":
        del bp["lake_replay_certified"]
    elif variant == "bar_provenance_tier_fixture":
        bp["provenance_tier"] = _R9_FIXTURE
    elif variant == "bar_provenance_tier_removed":
        del bp["provenance_tier"]
    elif variant == "replay_flag_string_false":
        rp["lake_replay_certified"] = "false"
    elif variant == "replay_flag_int_one":
        rp["lake_replay_certified"] = 1
    elif variant == "replay_tier_removed":
        del rp["provenance_tier"]
    else:
        raise AssertionError(f"unknown variant {variant}")


@pytest.mark.parametrize("variant", _R9_BROKEN_EVIDENCE)
def test_r9_p1a_certified_receipt_with_broken_evidence_is_refused(
    r9_receipts: dict[str, str],
    variant: str,
) -> None:
    """R9 P1-A: one broken piece of real-data evidence refuses the certified receipt."""
    doc = _r9_doc(r9_receipts, "certified")
    assert doc["lake_replay_certified"] is True
    _r9_break_certified_evidence(doc, variant)
    _r9_assert_single_refusal(doc, _R9_CERT_ERR)


@pytest.mark.parametrize(
    ("base", "raw_flag"),
    [("certified", "true"), ("certified", 1), ("fixture", "false"), ("fixture", 0)],
)
def test_r9_p1a_receipt_flag_must_be_a_real_boolean(
    r9_receipts: dict[str, str],
    base: str,
    raw_flag: Any,
) -> None:
    """R9 P1-A: the outer flag is a real boolean; a coercible stand-in is a field error.

    The digest is computed over the honest boolean first, as lax coercion would have dumped it,
    so nothing but the type of the outer flag can refuse this receipt. It is refused by the
    strict field itself (pydantic ``bool_type``), before the cross-layer rule runs.
    """
    doc = _r8_rehash(_r9_doc(r9_receipts, base))
    doc["lake_replay_certified"] = raw_flag
    with pytest.raises(ValidationError) as exc_info:
        e2e.SimE2EPrewallLiveReceiptV1.model_validate(doc)
    errors = exc_info.value.errors()
    assert [(err["type"], err["loc"]) for err in errors] == [
        ("bool_type", ("lake_replay_certified",))
    ]


@pytest.mark.parametrize("base", ["fixture", "uncovered_lake"])
@pytest.mark.parametrize(
    "deleted",
    [
        "lake_bar_replay.provenance_tier",
        "lake_bar_replay.lake_replay_certified",
        "bar_provenance.provenance_tier",
        "bar_provenance.lake_replay_certified",
        "bar_provenance.symbols",
    ],
)
def test_r9_p1a_fail_uncertified_receipt_with_a_missing_layer_key_is_refused(
    r9_receipts: dict[str, str],
    base: str,
    deleted: str,
) -> None:
    """R9 P1-A: the rule runs for a FAIL, uncertified receipt too; a missing key disagrees."""

    def _fail_uncertified() -> dict[str, Any]:
        if base == "fixture":
            return _r9_as_fail(_r9_doc(r9_receipts, "fixture"))
        return _r9_as_fail(_r9_as_uncovered_lake(_r9_doc(r9_receipts, "certified")))

    # CONTROL: the untouched FAIL, uncertified receipt reads back.
    ok = _r9_read_back(_fail_uncertified())
    assert ok.verdict == "FAIL"
    assert ok.lake_replay_certified is False

    doc = _fail_uncertified()
    layer_name, key = deleted.split(".")
    rp = doc["lake_bar_replay"]
    del (rp if layer_name == "lake_bar_replay" else rp["bar_provenance"])[key]
    _r9_assert_single_refusal(doc, _R9_CERT_ERR)


def test_r9_control_readback_of_junk_provenance_is_a_validation_error_or_a_clean_read(
    r9_receipts: dict[str, str],
) -> None:
    """R9 control: arbitrary JSON in the fields the new rules read never escapes as a crash.

    Totality only: each of the 704 tampered receipts is either refused with a ValidationError
    or read back; no other exception type may leave the model. Which ones are refused is pinned
    by the parametrized regressions above.
    """
    junk_values: tuple[Any, ...] = (None, True, 0, 1.5, "", "x", [], {}, [[]], [{}], {"a": []})
    replay_keys = (
        "provenance_tier",
        "lake_replay_certified",
        "scan_code_digest",
        "release_code_digest",
        "scan_release_digest_match",
        "bar_provenance",
    )
    evidence_keys = (
        "source",
        "provenance_tier",
        "lake_replay_certified",
        "symbols",
        "partition_date",
        "partition_path",
        "parquet_files_sha256",
        "requested_symbols",
        "covered_symbols",
        "missing_symbols",
    )
    bases = (
        lambda: _r9_doc(r9_receipts, "fixture"),
        lambda: _r9_doc(r9_receipts, "certified"),
        lambda: _r9_as_fail(_r9_doc(r9_receipts, "fixture")),
        lambda: _r9_as_fail(_r9_as_uncovered_lake(_r9_doc(r9_receipts, "certified"))),
    )
    outcomes = 0
    for make in bases:
        for layer_name, keys in (("replay", replay_keys), ("evidence", evidence_keys)):
            for key in keys:
                for junk in junk_values:
                    doc = make()
                    rp = doc["lake_bar_replay"]
                    (rp if layer_name == "replay" else rp["bar_provenance"])[key] = junk
                    with contextlib.suppress(ValidationError):
                        _r9_read_back(doc)
                    outcomes += 1
    assert outcomes == len(bases) * (len(replay_keys) + len(evidence_keys)) * len(junk_values)
    assert outcomes == 704


# ---- P1-B, reader -----------------------------------------------------------------------------

_R9_DIGEST_CONTRADICTIONS: tuple[str, ...] = (
    "pass_scan_digest_zeroed",
    "pass_release_digest_changed",
    "pass_both_removed_flag_true",
    "pass_both_null",
    "pass_both_empty",
    "pass_both_not_hex",
    "pass_both_uppercased",
    "pass_both_all_zero",
    "pass_both_legacy_placeholder",
    "certified_release_digest_changed",
    "fail_both_removed_flag_true",
    "fail_flag_removed",
    "fail_flag_string_true",
    "fail_both_all_zero",
    "fail_both_legacy_placeholder",
)


@pytest.mark.parametrize("variant", _R9_DIGEST_CONTRADICTIONS)
def test_r9_p1b_code_digest_contradiction_is_refused(
    r9_receipts: dict[str, str],
    variant: str,
) -> None:
    """R9 P1-B: the match is recomputed from the two digests for every verdict."""
    doc = _r9_doc(r9_receipts, "certified" if variant.startswith("certified_") else "fixture")
    if variant.startswith("fail_"):
        _r9_as_fail(doc)
    rp = doc["lake_bar_replay"]
    honest = rp["scan_code_digest"]
    assert rp["release_code_digest"] == honest
    assert rp["scan_release_digest_match"] is True
    shape = variant.split("_", 1)[1]
    if shape == "scan_digest_zeroed":
        rp["scan_code_digest"] = "0" * 64
    elif shape == "release_digest_changed":
        rp["release_code_digest"] = "f" * 64
    elif shape == "both_removed_flag_true":
        del rp["scan_code_digest"], rp["release_code_digest"]
    elif shape == "both_null":
        rp["scan_code_digest"] = rp["release_code_digest"] = None
    elif shape == "both_empty":
        rp["scan_code_digest"] = rp["release_code_digest"] = ""
    elif shape == "both_not_hex":
        rp["scan_code_digest"] = rp["release_code_digest"] = "x"
    elif shape == "both_uppercased":
        rp["scan_code_digest"] = rp["release_code_digest"] = honest.upper()
    elif shape == "both_all_zero":
        rp["scan_code_digest"] = rp["release_code_digest"] = "0" * 64
    elif shape == "both_legacy_placeholder":
        rp["scan_code_digest"] = rp["release_code_digest"] = _R9_LEGACY_PLACEHOLDER
    elif shape == "flag_removed":
        del rp["scan_release_digest_match"]
    elif shape == "flag_string_true":
        rp["scan_release_digest_match"] = "true"
    else:
        raise AssertionError(f"unknown variant {variant}")
    _r9_assert_single_refusal(doc, _R9_DIGEST_ERR)


def test_r9_control_code_digest_readback_controls(r9_receipts: dict[str, str]) -> None:
    """R9 controls: an honest record with no digest claim reads back; PASS needs the flag."""
    # Honest receipts record one measurement twice: equal, valid, the running tree's digest.
    measured = stage_manifest.resolve_running_code_digest()
    for name in ("fixture", "certified"):
        rp = _r9_doc(r9_receipts, name)["lake_bar_replay"]
        assert rp["scan_code_digest"] == rp["release_code_digest"] == measured
        assert stage_manifest.is_valid_sha256_hex(rp["scan_code_digest"])
        assert rp["scan_release_digest_match"] is True

    # A FAIL receipt that records no digests and says so (flag False) still reads back.
    no_claim = _r9_as_fail(_r9_doc(r9_receipts, "fixture"))
    rp = no_claim["lake_bar_replay"]
    del rp["scan_code_digest"], rp["release_code_digest"]
    rp["scan_release_digest_match"] = False
    assert _r9_read_back(no_claim).verdict == "FAIL"

    # A PASS receipt whose flag is False keeps its existing diagnostic.
    unflagged = _r9_doc(r9_receipts, "fixture")
    unflagged["lake_bar_replay"]["scan_release_digest_match"] = False
    with pytest.raises(ValidationError, match="Cannot certify PASS verdict"):
        _r9_read_back(unflagged)


# ---- P1-B, writer: a failed measurement aborts the run ------------------------------------------


@pytest.mark.parametrize("allow_fail_receipt", [False, True])
@pytest.mark.parametrize("bars", ["fixture", "lake"])
@pytest.mark.parametrize("exc_type", [OSError, ValueError, FileNotFoundError])
@pytest.mark.usefixtures("simulated_tcp_table")
def test_r9_p1b_unmeasurable_source_digest_aborts_the_run(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    exc_type: type[Exception],
    bars: str,
    allow_fail_receipt: bool,
) -> None:
    """R9 P1-B: no measured source digest means no receipt, with allow_fail_receipt as well.

    The fault is injected into the file walk under the hashing function, so the repository's own
    resolver runs and raises what it really raises. (Decided by MASTER: the reviewer's probe
    expected a receipt back; an unmeasured run aborts instead.)
    """
    _r9_offline_env(monkeypatch)
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    out = out_dir / "receipt.json"
    kwargs: dict[str, Any] = (
        {"symbols": ("NVDA", "AAPL"), "lake_root": tmp_path / "no-lake"}
        if bars == "fixture"
        else {
            "symbols": ("AMD",),
            "lake_root": _r9_lake_partition(tmp_path, ("AMD",)),
            "trading_date": "2026-10-15",
            "require_real_lake": True,
        }
    )
    with (
        patch.object(
            release_digest, "_source_files", side_effect=exc_type("r9 synthetic unreadable source")
        ),
        pytest.raises(RuntimeError, match=_R9_UNAVAILABLE) as exc_info,
    ):
        e2e.run_sim_e2e_prewall_replay_and_live_lifecycle(
            output_path=out,
            allow_fail_receipt=allow_fail_receipt,
            **kwargs,
        )
    message = str(exc_info.value)
    assert "source digest measurement failed" in message
    assert exc_type.__name__ in message
    assert "r9 synthetic unreadable source" in message
    assert _r9_published_files(out_dir) == []


@pytest.mark.usefixtures("simulated_tcp_table")
def test_r9_p1b_unresolvable_code_root_aborts_the_run(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """R9 P1-B: a code root the resolver cannot find aborts, naming that measurement."""
    _r9_offline_env(monkeypatch)
    with (
        patch.object(
            stage_manifest,
            "resolve_running_code_root",
            side_effect=FileNotFoundError("r9 synthetic: no code root"),
        ),
        pytest.raises(RuntimeError, match=_R9_UNAVAILABLE) as exc_info,
    ):
        e2e.run_sim_e2e_prewall_replay_and_live_lifecycle(
            symbols=("NVDA", "AAPL"),
            output_path=tmp_path / "receipt.json",
            lake_root=tmp_path / "no-lake",
        )
    assert "code root resolution failed" in str(exc_info.value)
    assert "FileNotFoundError" in str(exc_info.value)
    assert _r9_published_files(tmp_path) == []


@pytest.mark.usefixtures("simulated_tcp_table")
def test_r9_p1b_script_outside_the_measured_root_aborts_the_run(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """R9 P1-B: the script refuses when tier0_sota is measured in another tree than its own."""
    _r9_offline_env(monkeypatch)
    monkeypatch.setattr(e2e, "REPO_ROOT", tmp_path / "another-checkout")
    with pytest.raises(RuntimeError, match=_R9_UNAVAILABLE) as exc_info:
        e2e.run_sim_e2e_prewall_replay_and_live_lifecycle(
            symbols=("NVDA", "AAPL"),
            output_path=tmp_path / "receipt.json",
            lake_root=tmp_path / "no-lake",
        )
    assert "script root check failed" in str(exc_info.value)
    assert str(tmp_path / "another-checkout") in str(exc_info.value)
    assert _r9_published_files(tmp_path) == []


# ---- A previous receipt is never the result of a failed run ------------------------------------

_R9_ABORTS: tuple[str, ...] = (
    "unmeasurable_source_digest",
    "unmeasurable_source_digest_allow_fail_receipt",
    "script_outside_the_measured_root",
    "lifecycle_errors_without_allow_fail_receipt",
    "exception_during_the_lifecycle",
    "refused_max_qty",
    "refused_live_execution_flag",
)


@pytest.mark.parametrize("abort", _R9_ABORTS)
@pytest.mark.usefixtures("simulated_tcp_table")
def test_r9_aborted_run_leaves_no_receipt_from_an_earlier_run(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    abort: str,
) -> None:
    """R9: whatever aborts a run, the output path holds no receipt or .sha256 afterwards."""
    _r9_offline_env(monkeypatch)
    out = tmp_path / "receipt.json"
    sidecar = tmp_path / "receipt.json.sha256"
    base: dict[str, Any] = {
        "symbols": ("NVDA", "AAPL"),
        "output_path": out,
        "lake_root": tmp_path / "no-lake",
    }
    earlier, earlier_sha = e2e.run_sim_e2e_prewall_replay_and_live_lifecycle(**base)
    assert earlier.verdict == "PASS"
    assert sidecar.read_text().split()[0] == earlier_sha
    assert earlier_sha == hashlib.sha256(out.read_bytes()).hexdigest()

    def _crash(_sim: Any) -> None:
        raise ZeroDivisionError("r9 synthetic lifecycle crash")

    expected: type[BaseException] = RuntimeError
    extra: dict[str, Any] = {}
    unreadable_source = patch.object(
        release_digest, "_source_files", side_effect=OSError("r9 synthetic unreadable source")
    )
    patches: list[Any] = []
    if abort == "unmeasurable_source_digest":
        patches.append(unreadable_source)
    elif abort == "unmeasurable_source_digest_allow_fail_receipt":
        patches.append(unreadable_source)
        extra = {"allow_fail_receipt": True}
    elif abort == "script_outside_the_measured_root":
        monkeypatch.setattr(e2e, "REPO_ROOT", tmp_path / "another-checkout")
    elif abort == "lifecycle_errors_without_allow_fail_receipt":
        expected = AssertionError
        extra = {"before_replace_fault_hook": lambda sim: sim.clear_faults()}
    elif abort == "exception_during_the_lifecycle":
        expected = ZeroDivisionError
        extra = {"pre_entry_hook": _crash}
    elif abort == "refused_max_qty":
        expected = ValueError
        extra = {"max_qty": 2}
    elif abort == "refused_live_execution_flag":
        expected = PermissionError
        monkeypatch.setenv("LIVE_EXECUTION_ENABLED", "true")
    else:
        raise AssertionError(f"unknown abort {abort}")
    with contextlib.ExitStack() as stack:
        for active in patches:
            stack.enter_context(active)
        stack.enter_context(pytest.raises(expected))
        e2e.run_sim_e2e_prewall_replay_and_live_lifecycle(**base, **extra)
    assert not out.exists()
    assert not sidecar.exists()
    assert _r9_published_files(tmp_path) == []


@pytest.mark.usefixtures("simulated_tcp_table")
def test_r9_control_cli_argument_rejection_never_reaches_the_output_path(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """R9 control: argparse rejects before the run starts, so an earlier receipt is untouched."""
    _r9_offline_env(monkeypatch)
    out = tmp_path / "receipt.json"
    sidecar = tmp_path / "receipt.json.sha256"
    e2e.run_sim_e2e_prewall_replay_and_live_lifecycle(
        symbols=("NVDA", "AAPL"),
        output_path=out,
        lake_root=tmp_path / "no-lake",
    )
    before = out.read_bytes()
    with pytest.raises(SystemExit) as exc_info:
        e2e.main(["--mode", "sim-e2e-live", "--max-qty", "0", "--output", str(out)])
    assert exc_info.value.code != 0
    assert out.read_bytes() == before
    assert sidecar.read_text().split()[0] == hashlib.sha256(before).hexdigest()


# ---- Child processes: which tree ran is which tree was measured ---------------------------------


def _r9_run_harness_child(
    tmp_path: pathlib.Path,
    *,
    pythonpath: list[pathlib.Path],
    label: str,
) -> tuple[subprocess.CompletedProcess[str], pathlib.Path]:
    """Start this worktree's harness script as a child with an explicit import path."""
    out = tmp_path / f"{label}.json"
    env = dict(os.environ)
    for key in (
        "ALPACA_LIVE_API_KEY",
        "APCA_API_BASE_URL",
        "TIER0_LIVE_DYNAMIC_CONFIDENCE_SIZING_ENABLED",
        "TIER0_LIVE_AUTO_LEVERAGE_HIGH_CONFIDENCE_ENABLED",
        "TIER0_LIVE_MICRO_1SHARE_ENABLED",
        "TIER0_MARKET_DATA_ROOT",
        "SOTA_DATA_ROOT",
        "TIER0_STATE_ROOT",
    ):
        env.pop(key, None)
    env["PYTHONPATH"] = os.pathsep.join(str(entry) for entry in pythonpath)
    env["LIVE_EXECUTION_ENABLED"] = "false"
    env["TIER0_DATA_ROOT"] = str(tmp_path / "data-root")
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    proc = subprocess.run(
        [
            sys.executable,
            str(e2e.REPO_ROOT / "scripts" / "run_adr0040_real_order_e2e.py"),
            "--mode",
            "sim-e2e-live",
            "--lake-root",
            str(tmp_path / "absent-lake"),
            "--output",
            str(out),
        ],
        env=env,
        cwd=e2e.REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=600,
        check=False,
    )
    return proc, out


def _r9_copy_of_src(tmp_path: pathlib.Path) -> pathlib.Path:
    """Another checkout in miniature: a byte copy of this worktree's src/ under a new root."""
    other_root = tmp_path / "other-checkout"
    shutil.copytree(
        e2e.REPO_ROOT / "src", other_root / "src", ignore=shutil.ignore_patterns("__pycache__")
    )
    return other_root


def test_r9_p1b_child_that_imports_another_checkout_writes_no_receipt(
    tmp_path: pathlib.Path,
) -> None:
    """R9 P1-B: a child whose tier0_sota comes from another tree than the script refuses.

    The script only puts its own ``src`` first when that exact path is not yet on ``sys.path``,
    so the copy is listed ahead of this worktree's ``src`` with both present: the script then
    inserts nothing and the copy is what loads. Everything inside the copy is self-consistent;
    the refusal is the script-root check.
    """
    other_root = _r9_copy_of_src(tmp_path)
    proc, out = _r9_run_harness_child(
        tmp_path,
        pythonpath=[other_root / "src", e2e.REPO_ROOT / "src"],
        label="other-checkout-receipt",
    )
    assert proc.returncode != 0, proc.stdout
    assert _R9_UNAVAILABLE in proc.stderr, proc.stderr
    assert "script root check failed" in proc.stderr, proc.stderr
    assert f"tier0_sota is measured at {other_root.resolve()}" in proc.stderr, proc.stderr
    assert not out.exists()
    assert not out.with_name(f"{out.name}.sha256").exists()


@pytest.mark.usefixtures("simulated_tcp_table")
def test_r9_control_child_that_imports_this_worktree_writes_an_uncertified_fixture_receipt(
    tmp_path: pathlib.Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The real child requires host inspection. A fixture can only prove the offline path."""
    proc, out = _r9_run_harness_child(
        tmp_path, pythonpath=[e2e.REPO_ROOT / "src"], label="control-receipt"
    )
    if sys.platform == "darwin":
        assert proc.returncode != 0
        assert "PermissionError: socket inspection unavailable" in proc.stderr
        assert not out.exists() and not out.with_name(f"{out.name}.sha256").exists()
        assert (
            e2e.main(
                [
                    "--mode",
                    "sim-e2e-live",
                    "--lake-root",
                    str(tmp_path / "absent-lake"),
                    "--output",
                    str(out),
                ]
            )
            == 0
        )
        summary = json.loads(capsys.readouterr().out)
    else:
        assert proc.returncode == 0, proc.stderr
        summary = json.loads(proc.stdout)
    assert summary["verdict"] == "PASS"
    assert summary["provenance_tier"] == _R9_FIXTURE
    assert summary["lake_replay_certified"] is False
    receipt = e2e.SimE2EPrewallLiveReceiptV1.model_validate_json(out.read_bytes())
    rp = receipt.lake_bar_replay
    assert receipt.verdict == "PASS"
    assert receipt.broker_calls_real == 0
    assert rp["bar_provenance"]["source"] == "deterministic_prewall_fixture"
    for layer in (receipt.model_dump(mode="json"), rp, rp["bar_provenance"]):
        assert layer["provenance_tier"] == _R9_FIXTURE
        assert layer["lake_replay_certified"] is False
    assert rp["scan_code_digest"] == rp["release_code_digest"]
    assert rp["scan_code_digest"] == stage_manifest.resolve_running_code_digest()
    assert rp["scan_release_digest_match"] is True
    sidecar = out.with_name(f"{out.name}.sha256")
    assert sidecar.read_text().split()[0] == hashlib.sha256(out.read_bytes()).hexdigest()
