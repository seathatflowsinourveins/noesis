"""Tests for ADR-0040 real-order E2E manifest, live wiring & fail-closed safety invariants."""

from __future__ import annotations

import hashlib
import json
import pathlib
from datetime import UTC, datetime
from decimal import Decimal
from types import SimpleNamespace
from typing import Any, Literal, cast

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
    assert manifest.sim_lifecycle_proof["rth_pyramid_ok"] is True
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


def test_adr0040_e2e_fail_closed_refusals(tmp_path: pathlib.Path) -> None:
    """Fail-closed refusals on live endpoint, AK key, live_execution_enabled & bad schema."""
    with pytest.raises(PermissionError, match="endpoint"):
        e2e.verify_paper_safety_invariants(
            endpoint="https://api.alpaca.markets",
            check_ports=False,
        )
    with pytest.raises(PermissionError, match="AK"):
        e2e.verify_paper_safety_invariants(
            api_key="AK_TEST_REFUSE",
            check_ports=False,
        )
    with pytest.raises(PermissionError, match="live_execution_enabled"):
        e2e.verify_paper_safety_invariants(
            live_execution_enabled=True,
            check_ports=False,
        )
    with pytest.raises(PermissionError, match="paper_only"):
        e2e.verify_paper_safety_invariants(
            paper_only=False,
            check_ports=False,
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
        check_ports=False,
    )
    r2, sha2 = e2e.run_sim_e2e_prewall_replay_and_live_lifecycle(
        symbols=("NVDA", "AAPL"),
        output_path=out2,
        lake_root=missing_lake,
        check_ports=False,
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
            check_ports=False,
        )

    monkeypatch.setenv("LIVE_EXECUTION_ENABLED", "true")
    with pytest.raises(PermissionError, match="LIVE_EXECUTION_ENABLED"):
        e2e.run_sim_e2e_prewall_replay_and_live_lifecycle(
            symbols=("NVDA",),
            output_path=tmp_path / "live_flag.json",
            fixture_bars=good,
            check_ports=False,
        )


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
            check_ports=False,
            before_replace_fault_hook=lambda sim: sim.clear_faults(),
        )

    fail_receipt, _ = e2e.run_sim_e2e_prewall_replay_and_live_lifecycle(
        symbols=("NVDA", "AAPL"),
        output_path=tmp_path / "suppressed_fail.json",
        lake_root=missing_lake,
        check_ports=False,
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
            check_ports=False,
            post_flatten_hook=_leave_working_gtc_buy,
        )

    fail_receipt, _ = e2e.run_sim_e2e_prewall_replay_and_live_lifecycle(
        symbols=("NVDA", "AAPL"),
        output_path=tmp_path / "gtc_fail.json",
        lake_root=missing_lake,
        check_ports=False,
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
        check_ports=False,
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
            check_ports=False,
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
            check_ports=False,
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
            check_ports=False,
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
        check_ports=False,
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
        check_ports=False,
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
        check_ports=False,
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
        check_ports=False,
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
        check_ports=False,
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
                check_ports=False,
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
                check_ports=False,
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
            check_ports=False,
        )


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
        check_ports=False,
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
        check_ports=False,
    )
    assert receipt.verdict == "PASS"
    lead = receipt.lake_bar_replay["sized_candidates"][0]
    lc = receipt.live_branch_lifecycle
    assert lead["side"] == "SHORT"
    assert lc["side"] == "SHORT"
    assert lc["initial_stop_price"] > lc["entry_price"]
    assert lc["ratcheted_stop_price"] < lc["initial_stop_price"]
    assert lc["flattened_cleanly"] is True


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
        check_ports=False,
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
        check_ports=False,
        post_flatten_hook=_bad_orders_response,
        allow_fail_receipt=True,
    )
    assert r_ord.verdict == "FAIL"
    assert r_ord.final_all_shares_protected is False
    assert "OPEN_ORDERS_UNREADABLE_AFTER_FLATTEN" in r_ord.errors
    assert r_ord.live_branch_lifecycle["clean_flatten_readback"]["orders_response_valid"] is False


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
        check_ports=False,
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
        check_ports=False,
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
        check_ports=False,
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
        check_ports=False,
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
