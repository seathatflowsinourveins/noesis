"""ADR-0041 tests: Decision-Making Quality Under Scarcity (1,000 RPM + Capital Utilization)."""

from __future__ import annotations

import hashlib
import json
import math
import pathlib
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from typing import Any
from uuid import uuid4

import pytest
from alpaca.trading.enums import AccountStatus, AssetExchange
from alpaca.trading.models import Asset, TradeAccount
from pydantic import ValidationError

from tier0_sota import conviction as conv
from tier0_sota import risk as rk
from tier0_sota.live import paper_farm as pf
from tier0_sota.live import scanner
from tier0_sota.live.workflow_manifest import (
    EXPECTED_RISK_SHA256,
    DecisionQualityScarcitySummaryV1,
    WorkflowManifestV1,
    build_1000rpm_lossless_workflow_manifest,
    write_1000rpm_lossless_workflow_manifest,
)

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
PREWALL_NS = conv.PREWALL_CUTOFF_UTC_NS - 3_600_000_000_000  # 2026-10-15T22:59:59.999999999Z


def _write_json(path: pathlib.Path, doc: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc, indent=2), encoding="utf-8")


def _make_trade_account(*, equity: str = "100000", multiplier: str = "4") -> TradeAccount:
    eq_d = Decimal(equity)
    mult_d = Decimal(multiplier)
    return TradeAccount(
        id=uuid4(),
        account_number="ALPACA_TEST_041",
        status=AccountStatus.ACTIVE,
        equity=equity,
        last_equity=equity,
        buying_power=str(eq_d * mult_d),
        effective_buying_power=str(eq_d * mult_d),
        regt_buying_power=str(eq_d * Decimal("2")),
        non_marginable_buying_power=equity,
        multiplier=multiplier,
        initial_margin="0",
        maintenance_margin="0",
        sma=equity,
        daytrading_buying_power=None,
        pattern_day_trader=None,
        daytrade_count=None,
    )


def _make_asset(
    symbol: str,
    *,
    marginable: bool = True,
    shortable: bool = True,
    margin_requirement_long: str = "25",
    margin_requirement_short: str = "30",
    exchange: AssetExchange = AssetExchange.NASDAQ,
) -> Asset:
    return Asset.model_validate(
        {
            "id": str(uuid4()),
            "class": "us_equity",
            "exchange": exchange.value,
            "symbol": symbol,
            "status": "active",
            "tradable": True,
            "marginable": marginable,
            "shortable": shortable,
            "fractionable": True,
            "margin_requirement_long": margin_requirement_long,
            "margin_requirement_short": margin_requirement_short,
        }
    )


def _make_signal(symbol: str = "NVDA", **overrides: Any) -> conv.ConvictionSignalInput:
    base: dict[str, Any] = {
        "symbol": symbol,
        "exchange": "NASDAQ",
        "as_of_ns": PREWALL_NS,
        "sec_accepted_ns": PREWALL_NS - 600_000_000_000,
        "prewall_cutoff_date": "2026-10-15",
        "enforce_prewall": True,
        "research_conviction_score": Decimal("90.00"),
        "thesis_horizon": "LONG_TERM_COMPOUNDER",
        "side": "LONG",
        "realized_vol_annual": Decimal("0.22"),
        "target_vol_annual": Decimal("0.30"),
        "macro_regime": 1,
        "crash_detected": False,
        "stress_vix_level": Decimal("16.0"),
        "etb_available": True,
        "session": "RTH",
        "natr_pct": Decimal("0.015"),
        "entry_price": Decimal("130.00"),
        "equity_usd": Decimal("100000"),
        "hold_days_estimate": 5,
    }
    base.update(overrides)
    return conv.ConvictionSignalInput.model_validate(base)


def _seed_base_runtime_manifests(root: pathlib.Path, now: datetime) -> None:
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
            "session": "RTH",
            "all_shares_protected": True,
            "position_shares_total": 10,
            "natively_protected_shares": 10,
            "synthetically_supervised_shares": 0,
            "unprotected_shares_count": 0,
            "fractional_unprotected_qty": "0",
            "share_protection_table": [
                {
                    "account": "ALPACA_LIVE1",
                    "symbol": "NVDA",
                    "side": "LONG",
                    "position_qty": "10",
                    "whole_shares": 10,
                    "resting_stop_shares": 10,
                    "natively_protected_shares": 10,
                    "synthetically_supervised_shares": 0,
                    "unprotected_shares_count": 0,
                    "mode": "NATIVE_STOP_PROTECTED",
                    "native_stop_waiting_for_price": False,
                    "protection_fault_code": None,
                    "protection_fault_count": 0,
                }
            ],
            "rate_budget": {
                "ALPACA_LIVE1": {
                    "used_rpm_60s": 60,
                    "max_rpm": 1000,
                    "entry_modify_rpm_budget": 900,
                    "exit_reserve_rpm": 100,
                }
            },
            "entry_hold": {"held": False, "cause": None, "positions": [], "holds_total": 0},
            "last_feed_trade_utc": {"sip": now_iso, "boats": now_iso},
        },
    )
    _write_json(
        l_dir / "paper_farm_execution_status.json",
        {
            "generated_at_utc": now_iso,
            "status": "SUPERVISING",
            "active_session": "RTH",
            "live_execution_enabled": False,
            "streams": ["sip", "boats"],
            "active_positions": [
                {
                    "symbol": "NVDA",
                    "account": "ALPACA_LIVE1",
                    "side": "LONG",
                    "qty": 10,
                    "entry_price": 130.0,
                    "initial_stop": 128.05,
                    "active_stop": 131.50,
                    "peak_favorable_px": 134.0,
                    "lock_tier": 2,
                    "trailing_schedule": "tight_near_lossless",
                    "execution_mechanism": "NATIVE_STOP_PROTECTED",
                    "confidence_tier": "DECISIVE_TIER_S",
                    "symbol_quality_tier": "TIER_1_MEGA_FLAGSHIP_LIQUID",
                    "decisive_confidence_score": 92.0,
                }
            ],
            "rate_budget_live_rpm": {
                "per_account": {
                    "ALPACA_LIVE1": {
                        "lane_id": "LV1_LOSSLESS_TRAIL",
                        "venue_profile": "ALPACA_LIVE_PRO_LINE_1000",
                        "used_rpm_60s": 60,
                        "max_rpm": 1000,
                        "entry_modify_budget_rpm": 900,
                        "exit_reserve_rpm": 100,
                        "utilization_pct": 6.0,
                        "rpm_governor_mode": "HIGH_RPM_1000",
                    }
                }
            },
        },
    )
    _write_json(
        l_dir / "live_promotion_state.json",
        {
            "schema": "tier0.live-promotion-state.v1",
            "updated_at": now_iso,
            "legs": {
                "LONG": {"status": "PAPER", "hold_reasons": ["NO_MERIT_RECORD_YET"]},
                "SHORT": {"status": "PAPER", "hold_reasons": ["NO_MERIT_RECORD_YET"]},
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
            "session": "RTH",
            "all_shares_protected": True,
            "position_shares_total": 50,
            "natively_protected_shares": 50,
            "synthetically_supervised_shares": 0,
            "unprotected_shares_count": 0,
            "fractional_unprotected_qty": "0",
            "share_protection_table": [
                {
                    "account": "ALPACA_PA1",
                    "symbol": "MRNA",
                    "side": "LONG",
                    "position_qty": "50",
                    "whole_shares": 50,
                    "resting_stop_shares": 50,
                    "natively_protected_shares": 50,
                    "synthetically_supervised_shares": 0,
                    "unprotected_shares_count": 0,
                    "mode": "NATIVE_STOP_PROTECTED",
                    "protection_fault_code": None,
                    "protection_fault_count": 0,
                }
            ],
            "rate_budget": {
                "ALPACA_PA1": {
                    "used_rpm_60s": 40,
                    "max_rpm": 1000,
                    "entry_modify_rpm_budget": 900,
                    "exit_reserve_rpm": 100,
                },
                "ALPACA_PA2": {
                    "used_rpm_60s": 25,
                    "max_rpm": 1000,
                    "entry_modify_rpm_budget": 900,
                    "exit_reserve_rpm": 100,
                },
                "ALPACA_PA3": {
                    "used_rpm_60s": 20,
                    "max_rpm": 1000,
                    "entry_modify_rpm_budget": 900,
                    "exit_reserve_rpm": 100,
                },
            },
            "entry_hold": {"held": False, "cause": None, "positions": [], "holds_total": 0},
            "last_feed_trade_utc": {"sip": now_iso, "boats": now_iso},
        },
    )
    _write_json(
        m_dir / "paper_farm_execution_status.json",
        {
            "generated_at_utc": now_iso,
            "status": "SUPERVISING",
            "active_session": "RTH",
            "paper_only": True,
            "live_execution_enabled": False,
            "streams": ["sip", "boats"],
            "active_positions": [
                {
                    "symbol": "MRNA",
                    "account": "ALPACA_PA1",
                    "side": "LONG",
                    "qty": 50,
                    "entry_price": 48.0,
                    "initial_stop": 47.04,
                    "active_stop": 48.20,
                    "peak_favorable_px": 49.50,
                    "lock_tier": 1,
                    "trailing_schedule": "baseline",
                    "execution_mechanism": "NATIVE_STOP_PROTECTED",
                    "confidence_tier": "CONFIDENT_TIER_A",
                    "symbol_quality_tier": "TIER_2_MID_INSTITUTIONAL_LIQUID",
                    "decisive_confidence_score": 78.0,
                }
            ],
            "rate_budget_live_rpm": {
                "per_account": {
                    "ALPACA_PA1": {
                        "lane_id": "L1_ORB_BURST",
                        "venue_profile": "ALPACA_PAPER_1000",
                        "used_rpm_60s": 40,
                        "max_rpm": 1000,
                        "entry_modify_budget_rpm": 900,
                        "exit_reserve_rpm": 100,
                        "utilization_pct": 4.0,
                        "rpm_governor_mode": "HIGH_RPM_1000",
                    },
                    "ALPACA_PA2": {
                        "lane_id": "L2_STRUCTURAL_TREND",
                        "venue_profile": "ALPACA_PAPER_1000",
                        "used_rpm_60s": 25,
                        "max_rpm": 1000,
                        "entry_modify_budget_rpm": 900,
                        "exit_reserve_rpm": 100,
                        "utilization_pct": 2.5,
                        "rpm_governor_mode": "HIGH_RPM_1000",
                    },
                    "ALPACA_PA3": {
                        "lane_id": "L3_AVWAP_TIGHT_LOCK",
                        "venue_profile": "ALPACA_PAPER_1000",
                        "used_rpm_60s": 20,
                        "max_rpm": 1000,
                        "entry_modify_budget_rpm": 900,
                        "exit_reserve_rpm": 100,
                        "utilization_pct": 2.0,
                        "rpm_governor_mode": "HIGH_RPM_1000",
                    },
                }
            },
        },
    )
    _write_json(
        m_dir / "paper_farm_live_performance_manifest.json",
        {
            "schema_version": "tier0.paper-farm-live-performance.v1",
            "generated_at_utc": now_iso,
            "alpaca_venue_profile": "ALPACA_PAPER_1000",
            "per_lane": {
                "ALPACA_PA1": {"equity": 100_000.0, "cash": 65_000.0},
                "ALPACA_PA2": {"equity": 100_000.0, "cash": 85_000.0},
                "ALPACA_PA3": {"equity": 100_000.0, "cash": 90_000.0},
            },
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
            "ready_tickets_count": 1,
            "staged_presets_total": 1,
        },
    )
    _write_json(
        m_dir / "tv_sota_pack" / "staged_tv_presets.json",
        {
            "schema_version": "tier0.staged-tv-presets.v1",
            "updated_at_utc": now_iso,
            "presets": [],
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

    from tests.tv_pack_fixtures import complete_pack

    complete_pack(m_dir / "tv_sota_pack", now)


def test_risk_kernel_sha256_preserved_for_adr0041() -> None:
    """ADR-0041 keeps src/tier0_sota/risk.py byte-identical and enforces strict Pydantic guards."""
    risk_path = REPO_ROOT / "src" / "tier0_sota" / "risk.py"
    digest = hashlib.sha256(risk_path.read_bytes()).hexdigest()
    assert digest == EXPECTED_RISK_SHA256
    assert conv.RISK_KERNEL_SHA256 == EXPECTED_RISK_SHA256
    assert Decimal("0.0200") == rk.MAX_STOP_LOSS_PCT
    assert Decimal("0.0150") == rk.DAILY_DRAWDOWN_BREAKER_PCT
    assert Decimal("0.10") == rk.MIN_EXIT_RATE_RESERVE_FRACTION

    with pytest.raises(ValidationError):
        DecisionQualityScarcitySummaryV1.model_validate({"unexpected_field": 1})
    with pytest.raises(ValidationError):
        DecisionQualityScarcitySummaryV1.model_validate({"fastest_ratchet_cadence_secs": math.nan})
    with pytest.raises(ValidationError):
        DecisionQualityScarcitySummaryV1.model_validate(
            {"decisive_confidence_score_median": math.inf}
        )


def test_philosophy_and_agents_encode_decision_quality_under_scarcity() -> None:
    """PHILOSOPHY_COMPOUNDING_MANIFEST.json and AGENTS.md encode ADR-0041 scarcity pillar."""
    manifest_path = REPO_ROOT / "PHILOSOPHY_COMPOUNDING_MANIFEST.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["schema_version"] == "tier0.philosophy-compounding-manifest.v1"
    assert (
        manifest["source_of_truth_hierarchy"]["sole_source_of_truth"]
        == "sota-upstream-convergence-per-core-trading-philosophy"
    )
    core = manifest["core_trading_philosophy"]
    assert core["immutable_risk_kernel"]["sha256"] == EXPECTED_RISK_SHA256

    scarcity = core["decision_making_quality_under_scarcity"]
    assert scarcity["co_equal_main_harness_rule"] is True
    assert scarcity["applied_to_all_future_sessions_and_peers"] is True
    assert scarcity["authoritative_adr"] == "ADR-0041"
    primary_obj = str(scarcity["primary_objective"]).lower()
    assert "capital utilization" in primary_obj
    assert any(tok in primary_obj for tok in ("1,000 rpm", "1000 rpm", "scarcity"))

    rpm = scarcity["rpm_order_budget_scarcity"]
    assert rpm["live_max_rpm"] == 1000
    assert rpm["active_entry_modify_rpm"] == 900
    assert rpm["protective_exit_reserve_rpm"] == 100
    assert rpm["exit_reserve_min_pct"] == pytest.approx(0.10)
    assert rpm["paper_combined_max_rpm"] == 6000
    assert rpm["paper_combined_exit_reserve_rpm"] == 600
    assert rpm["ibkr_paper_max_rpm"] == 3000

    assert scarcity["market_focus"] == "24x5_whole_market_top_potential_only"
    arch = scarcity["high_technical_liquidity_foundation_archetypes"]
    flagship_syms = {str(item["symbol"]).upper() for item in arch["flagship_examples"]}
    assert {"NVDA", "MRNA"} <= flagship_syms
    tiers = arch["foundation_tiers"]
    assert "TIER_1_MEGA_FLAGSHIP_LIQUID" in tiers
    assert "TIER_2_MID_INSTITUTIONAL_LIQUID" in tiers
    assert "TIER_3_SMALL_CAP_OR_WIDE_SPREAD" in tiers
    assert tiers["TIER_3_SMALL_CAP_OR_WIDE_SPREAD"]["live_hard_qty_cap"] == 1

    lev = scarcity["situation_and_foundation_scaled_leverage"]
    assert {"ADR-0035", "ADR-0036", "ADR-0039", "ADR-0040", "ADR-0041"} <= set(lev["adrs"])
    assert lev["empirical_bayes_prior_k"] == 15
    assert lev["min_events_for_max_leverage"] == 8
    assert lev["max_leverage_confidence_min"] == pytest.approx(0.80)
    assert lev["max_leverage_quality_min"] == pytest.approx(82.0)
    assert lev["scarce_or_low_confidence_derate_mult"] == pytest.approx(0.50)
    assert lev["max_rth_house_money_pyramid_mult"] == pytest.approx(4.00)
    assert lev["offhours_regt_max_mult"] == pytest.approx(2.00)
    assert lev["leveraged_etf_margin_stacking_allowed"] is False
    assert lev["finra_4210_and_immutable_risk_kernel_enforced"] is True

    assert scarcity["mtf_manifest_intervals"] == ["1m", "5m", "15m", "1h", "1D"]
    mtf_cap = scarcity["mtf_manifest_capabilities"]
    assert mtf_cap["early_momentum_detection"] is True
    assert {"SPY", "QQQ", "SOXX", "RSP", "VIX"} <= set(mtf_cap["market_indicator_directional_sync"])
    climax = mtf_cap["climax_reversal_thresholds"]
    assert climax["climax_bar_vol_ratio_min"] == pytest.approx(3.50)
    assert climax["high_conviction_vol_ratio_min"] == pytest.approx(5.00)
    assert climax["rejection_wick_ratio_min"] == pytest.approx(0.35)
    assert climax["vwap_extension_natr_min"] == pytest.approx(2.00)
    assert climax["flatten_first_climax_reverse"] is True
    conf_tiers = mtf_cap["decisive_confidence_tiers"]
    assert conf_tiers["DECISIVE_TIER_S_min"] == 85
    assert conf_tiers["CONFIDENT_TIER_A_min"] == 70
    assert conf_tiers["MICRO_WATCH_min"] == 65
    assert conf_tiers["DISARMED_FALSE_ALARM_below"] == 65

    sla = scarcity["extreme_momentum_reaction_sla_secs"]
    assert sla["event_driven_admission_target_secs"] == pytest.approx(1.0)
    assert sla["adaptive_ratchet_cadence_high_rpm_secs"] == pytest.approx(0.35)
    assert sla["adaptive_ratchet_cadence_normal_rpm_secs"] == pytest.approx(1.00)
    assert sla["rapid_winner_reentry_min_secs"] == pytest.approx(5.0)
    assert sla["non_winner_or_adverse_cooldown_secs"] == pytest.approx(60.0)
    assert {
        "src/tier0_sota/discovery.py",
        "src/tier0_sota/conviction.py",
        "src/tier0_sota/live/scanner.py",
        "src/tier0_sota/live/paper_farm.py",
        "src/tier0_sota/live/execution.py",
        "src/tier0_sota/live/workflow_manifest.py",
    } <= set(scarcity["realization_modules"])

    agents_text = (REPO_ROOT / "AGENTS.md").read_text(encoding="utf-8")
    assert len(agents_text.splitlines()) <= 45
    assert len(agents_text) <= 1600
    assert len(agents_text.encode("utf-8")) <= 20_000
    for required_tok in (
        "PHILOSOPHY_COMPOUNDING_MANIFEST.json",
        "LLM_HARNESS_MANIFEST.json",
        "ARCHITECTURE_MANIFEST.json",
        "SOTA_STARRED_AND_BEYOND_MANIFEST.json",
        "upstream-map.toml",
        "docs/adr/ADR-*.md",
        EXPECTED_RISK_SHA256,
        "live_execution_enabled=False",
        "live E2E stage: scanner entries 1 share, sizing flags off",
        "unprotected_shares_count == 0",
        "just check",
        "prek run --all-files",
    ):
        assert required_tok in agents_text

    agents_lower = agents_text.lower()
    assert "scarcity" in agents_lower
    assert any(tok in agents_lower for tok in ("1,000 rpm", "1000 rpm", "1,000-rpm"))
    assert "24/5" in agents_lower
    assert any(tok in agents_lower for tok in ("1m/5m/15m/1h/1d", "mtf"))
    assert "leverage" in agents_lower
    assert any(tok in agents_lower for tok in ("capital utilization", "capital-utilization"))
    assert "sim" in agents_lower
    assert "paper" in agents_lower
    assert "live" in agents_lower
    assert "sim==paper==live" in agents_lower
    assert "2026-10-15" in agents_text


def test_workflow_manifest_emits_decision_quality_scarcity_summary(tmp_path: pathlib.Path) -> None:
    """WorkflowManifestV1 emits typed DecisionQualityScarcitySummaryV1 with safe fallbacks."""
    now = datetime(2026, 11, 30, 15, 30, 0, tzinfo=UTC)

    # 1. Backward-compatible defaults when optional MTF / live performance manifests are absent.
    base_root = tmp_path / "base"
    _seed_base_runtime_manifests(base_root, now)
    base_doc = build_1000rpm_lossless_workflow_manifest(data_root=base_root, now_utc=now)
    base_val = WorkflowManifestV1.model_validate(base_doc)
    assert base_val.manifest_health == "OK"
    dqs_base = base_val.decision_quality_scarcity
    assert dqs_base.live_active_slots_count == 1
    assert dqs_base.paper_active_slots_count == 1
    assert dqs_base.total_active_slots_count == 2
    assert dqs_base.live_rpm_budget_max == 1000
    assert dqs_base.live_rpm_entry_modify_budget == 900
    assert dqs_base.live_rpm_exit_reserve == 100
    assert dqs_base.live_rpm_used_60s == 60
    assert dqs_base.live_rpm_headroom_per_active_slot == pytest.approx(840.0)
    assert dqs_base.mtf_manifest_present is False
    assert dqs_base.mtf_manifest_fresh is False
    assert dqs_base.mtf_intervals == ["1m", "5m", "15m", "1h", "1D"]
    assert dqs_base.mtf_sync_state == "UNAVAILABLE"
    assert dqs_base.fastest_ratchet_cadence_secs is None
    assert dqs_base.subsecond_reaction_ready is False
    assert dqs_base.active_positions_foundation_distribution["TIER_1_MEGA_FLAGSHIP_LIQUID"] == 1
    assert dqs_base.active_positions_foundation_distribution["TIER_2_MID_INSTITUTIONAL_LIQUID"] == 1
    assert dqs_base.paper_cash_utilization_pct == pytest.approx(20.0)

    # Legacy serialized WorkflowManifestV1 omitting decision_quality_scarcity still validates.
    legacy_doc = dict(base_doc)
    legacy_doc.pop("decision_quality_scarcity")
    legacy_val = WorkflowManifestV1.model_validate(legacy_doc)
    assert legacy_val.decision_quality_scarcity.mtf_sync_state == "UNAVAILABLE"

    # 2. Full rich runtime fixture exercising all 6 scarcity & decision-quality dimensions.
    rich_root = tmp_path / "rich"
    _seed_base_runtime_manifests(rich_root, now)
    m_dir = rich_root / "manifests"
    l_dir = rich_root / "live" / "manifests"

    live_exec = json.loads((l_dir / "paper_farm_execution_status.json").read_text(encoding="utf-8"))
    live_exec["dynamic_confidence_sizing_enabled"] = True
    live_exec["auto_leverage_high_confidence_enabled"] = True
    live_exec["pyramid_tranches_executed_total"] = 2
    live_exec["confidence_scaled_entries_total"] = 3
    live_exec["disarmed_false_alarms_total"] = 4
    live_exec["next_mover_rotation_queue"] = ["AMD", "MU"]
    live_exec["dynamic_ratchet_cadence_secs"] = {"ALPACA_LIVE1": 0.40}
    _write_json(l_dir / "paper_farm_execution_status.json", live_exec)

    paper_exec = json.loads(
        (m_dir / "paper_farm_execution_status.json").read_text(encoding="utf-8")
    )
    paper_exec["pyramid_tranches_executed_total"] = 5
    paper_exec["confidence_scaled_entries_total"] = 7
    paper_exec["disarmed_false_alarms_total"] = 9
    paper_exec["next_mover_rotation_queue"] = ["SOXL"]
    paper_exec["dynamic_ratchet_cadence_secs"] = {
        "ALPACA_PA1": 0.35,
        "ALPACA_PA2": 0.75,
        "ALPACA_PA3": 0.40,
    }
    _write_json(m_dir / "paper_farm_execution_status.json", paper_exec)

    _write_json(
        m_dir / "live_lane_performance_manifest.json",
        {
            "schema_version": "tier0.live-lane-performance-manifest.v1",
            "generated_at_utc": now.isoformat(),
            "cash_utilization_pct": 38.5,
            "live_summary": {
                "present": True,
                "cash_utilization_pct": 38.5,
                "dynamic_confidence_sizing_enabled": True,
                "auto_leverage_high_confidence_enabled": True,
            },
            "unified_performance_scoreboard": {
                "live": {"cash_utilization_pct": 38.5},
                "paper": {"cash_utilization_pct": 20.0},
            },
        },
    )
    _write_json(
        m_dir / "live_whole_market_movers_manifest.json",
        {
            "schema_version": "tier0.whole-market-movers.v2",
            "generated_at_utc": now.isoformat(),
            "ranked_count": 4,
            "macro_regime": {"regime": 1, "regime_label": "BULL"},
            "first_hint_unusual_volume_movers": [
                {
                    "symbol": "NVDA",
                    "side": "BUY",
                    "stage": "FIRST_HINT_UNUSUAL_VOLUME",
                    "early_stage_opportunity": True,
                    "early_extreme_volume_confirmed": True,
                    "symbol_quality_tier": "TIER_1_MEGA_FLAGSHIP_LIQUID",
                    "recommended_auto_leverage_tier": "MAX_AUTO_LEVERAGE_EXTREME_VOLUME",
                    "scarcity_penalized": False,
                },
                {
                    "symbol": "MRNA",
                    "side": "BUY",
                    "stage": "ACTIVE_EXTREME_EXPANSION",
                    "symbol_quality_tier": "TIER_2_MID_INSTITUTIONAL_LIQUID",
                    "recommended_auto_leverage_tier": "STANDARD_CONVICTION",
                    "scarcity_penalized": False,
                },
                {
                    "symbol": "RETO",
                    "side": "BUY",
                    "stage": "EARLY_RUNNER_SCOUT",
                    "early_stage_opportunity": True,
                    "symbol_quality_tier": "TIER_3_SMALL_CAP_OR_WIDE_SPREAD",
                    "recommended_auto_leverage_tier": "SCARCE_OR_LOW_CONFIDENCE",
                    "scarcity_penalized": True,
                },
            ],
        },
    )
    _write_json(
        m_dir / "multi_interval_sota_decision_manifest.json",
        {
            "schema_version": "tier0.multi-interval-sota-decision.v1",
            "generated_at_utc": now.isoformat(),
            "intervals": ["1m", "5m", "15m", "1h", "1D"],
            "market_indicator_mtf_sync": {
                "mtf_sync_state": "STRONG_LONG",
                "long_bias_score": 88.5,
                "short_bias_score": 6.0,
            },
            "symbol_mtf_decisions": {
                "NVDA": {
                    "symbol": "NVDA",
                    "decisive_confidence_score": 92.0,
                    "confidence_tier": "DECISIVE_TIER_S",
                    "decisive_setup_mode": "MTF_CONFIDENT_MOVER_LONG",
                    "symbol_quality_tier": "TIER_1_MEGA_FLAGSHIP_LIQUID",
                    "disarm_reasons": [],
                },
                "MRNA": {
                    "symbol": "MRNA",
                    "decisive_confidence_score": 78.0,
                    "confidence_tier": "CONFIDENT_TIER_A",
                    "decisive_setup_mode": "MTF_DECISIVE_REVERSE_LONG",
                    "symbol_quality_tier": "TIER_2_MID_INSTITUTIONAL_LIQUID",
                    "disarm_reasons": [],
                },
                "RETO": {
                    "symbol": "RETO",
                    "decisive_confidence_score": 66.0,
                    "confidence_tier": "MICRO_WATCH",
                    "decisive_setup_mode": "EARLY_RUNNER_SCOUT_LONG",
                    "symbol_quality_tier": "TIER_3_SMALL_CAP_OR_WIDE_SPREAD",
                    "disarm_reasons": [],
                },
                "NOIZ": {
                    "symbol": "NOIZ",
                    "decisive_confidence_score": 48.0,
                    "confidence_tier": "DISARMED_FALSE_ALARM",
                    "decisive_setup_mode": "DISARMED_FALSE_ALARM",
                    "symbol_quality_tier": "TIER_3_SMALL_CAP_OR_WIDE_SPREAD",
                    "disarm_reasons": ["WIDE_SPREAD_NOISE(45.0bps)", "LOW_DECISIVE_SCORE(48.0<65)"],
                },
            },
        },
    )

    out_path, rich_doc = write_1000rpm_lossless_workflow_manifest(data_root=rich_root, now_utc=now)
    assert out_path.is_file()
    rich_val = WorkflowManifestV1.model_validate(rich_doc)
    assert rich_val.manifest_health == "OK"
    dqs = rich_val.decision_quality_scarcity
    assert dqs.live_active_slots_count == 1
    assert dqs.paper_active_slots_count == 1
    assert dqs.total_active_slots_count == 2
    assert dqs.live_rpm_governor_mode == "HIGH_RPM_1000"
    assert dqs.entry_hold_active_lanes_count == 0
    assert dqs.rotation_queue_depth == 3
    assert dqs.liquidity_foundation_distribution == {
        "TIER_1_MEGA_FLAGSHIP_LIQUID": 1,
        "TIER_2_MID_INSTITUTIONAL_LIQUID": 1,
        "TIER_3_SMALL_CAP_OR_WIDE_SPREAD": 2,
        "UNCLASSIFIED": 0,
    }
    assert dqs.decisive_confidence_tier_distribution == {
        "DECISIVE_TIER_S": 1,
        "CONFIDENT_TIER_A": 1,
        "MICRO_WATCH": 1,
        "DISARMED_FALSE_ALARM": 1,
    }
    assert dqs.decisive_confidence_score_min == pytest.approx(48.0)
    assert dqs.decisive_confidence_score_median == pytest.approx(72.0)
    assert dqs.decisive_confidence_score_max == pytest.approx(92.0)
    assert dqs.disarmed_false_alarms_manifest_count == 1
    assert dqs.disarmed_false_alarms_runtime_total == 13
    assert dqs.mtf_manifest_present is True
    assert dqs.mtf_manifest_fresh is True
    assert dqs.mtf_intervals == ["1m", "5m", "15m", "1h", "1D"]
    assert dqs.mtf_sync_state == "STRONG_LONG"
    assert dqs.mtf_long_bias_score == pytest.approx(88.5)
    assert dqs.mtf_short_bias_score == pytest.approx(6.0)
    assert dqs.mtf_symbols_evaluated_count == 4
    assert dqs.mtf_decisive_candidates_count == 3
    assert dqs.mtf_reversal_ready_count == 1
    assert dqs.early_stage_ignition_ready_count == 2
    assert dqs.dynamic_ratchet_cadence_secs == {
        "ALPACA_LIVE1": 0.4,
        "ALPACA_PA1": 0.35,
        "ALPACA_PA2": 0.75,
        "ALPACA_PA3": 0.4,
    }
    assert dqs.fastest_ratchet_cadence_secs == pytest.approx(0.35)
    assert dqs.subsecond_reaction_ready is True
    assert dqs.live_cash_utilization_pct == pytest.approx(38.5)
    assert dqs.paper_cash_utilization_pct == pytest.approx(20.0)
    assert dqs.live_dynamic_confidence_sizing_enabled is True
    assert dqs.live_auto_leverage_high_confidence_enabled is True
    assert dqs.pyramid_tranches_executed_total == 7
    assert dqs.confidence_scaled_entries_total == 10
    assert dqs.recommended_auto_leverage_tiers == {
        "MAX_AUTO_LEVERAGE_EXTREME_VOLUME": 1,
        "STANDARD_CONVICTION": 1,
        "SCARCE_OR_LOW_CONFIDENCE": 1,
    }
    assert dqs.scarcity_penalized_candidates_count == 1
    assert dqs.active_lane_posture["ALPACA_LIVE1"]["dynamic_ratchet_cadence_secs"] == 0.4
    assert dqs.active_lane_posture["ALPACA_LIVE1"]["cash_utilization_pct"] == 38.5
    assert dqs.active_lane_posture["ALPACA_LIVE1"]["highest_lock_tier"] == 2
    assert dqs.active_lane_posture["ALPACA_PA1"]["active_slots_count"] == 1
    assert dqs.active_lane_posture["ALPACA_PA1"]["cash_utilization_pct"] == 35.0

    # 3. Corrupt optional MTF manifest degrades manifest_health fail-closed.
    corrupt_root = tmp_path / "corrupt_mtf"
    _seed_base_runtime_manifests(corrupt_root, now - timedelta(seconds=10))
    (corrupt_root / "manifests" / "multi_interval_sota_decision_manifest.json").write_text(
        "{not-valid-json", encoding="utf-8"
    )
    corrupt_doc = build_1000rpm_lossless_workflow_manifest(data_root=corrupt_root, now_utc=now)
    assert corrupt_doc["manifest_health"] == "DEGRADED"
    assert "corrupt:multi_interval_sota_decision" in corrupt_doc["degraded_reasons"]
    assert corrupt_doc["decision_quality_scarcity"]["mtf_manifest_present"] is False


def test_scarcity_foundation_leverage_and_mtf_contract_parity() -> None:
    """High-foundation NVDA/MRNA vs scarce/thin de-rating, MTF intervals & <65 disarm parity."""
    # 1. Canonical 5-interval MTF contract parity.
    assert [lbl for lbl, _, _ in scanner.MTF_INTERVALS] == ["1m", "5m", "15m", "1h", "1D"]

    mtf_sync_long = {"mtf_sync_state": "STRONG_LONG"}

    # 2. High-foundation NVDA (TIER_1) & catalyst-volume MRNA (TIER_2) vs thin microcap (TIER_3).
    nvda_row = {
        "symbol": "NVDA",
        "session": "PRE_MARKET",
        "last_price": 130.0,
        "daily_change_pct": 2.8,
        "move_from_open_pct": 2.8,
        "dollar_vol": 150_000_000.0,
        "spread_bps": 6.0,
        "tod_rvol": 3.2,
        "bar_vol_ratio": 4.2,
        "vol_buildup_ratio": 2.4,
        "vol_zscore": 3.5,
        "first_hint_uv_ignition": True,
        "is_flagship_liquid": True,
        "historical_edge_tier": "PROVEN_POSITIVE_EDGE",
        "mtf_summary": {
            "mtf_alignment_score": 92.0,
            "intervals_aligned_long": 5,
            "intervals_available_count": 5,
        },
        "macro_regime": 1,
        "stress_vix_level": 16.0,
    }
    mrna_row = {
        "symbol": "MRNA",
        "session": "RTH",
        "last_price": 48.0,
        "daily_change_pct": 4.5,
        "dollar_vol": 35_000_000.0,
        "spread_bps": 11.0,
        "tod_rvol": 3.0,
        "vol_buildup_ratio": 2.1,
        "first_hint_uv_ignition": True,
        "historical_edge_tier": "MIXED_POSITIVE_WINRATE",
        "mtf_summary": {
            "mtf_alignment_score": 84.0,
            "intervals_aligned_long": 4,
            "intervals_available_count": 5,
        },
    }
    thin_noise_row = {
        "symbol": "KRSA",
        "session": "PRE_MARKET",
        "last_price": 12.0,
        "daily_change_pct": 1.1,
        "dollar_vol": 4_000_000.0,
        "spread_bps": 42.0,
        "tod_rvol": 1.2,
        "vol_buildup_ratio": 1.1,
        "mtf_summary": {
            "mtf_alignment_score": 45.0,
            "intervals_aligned_long": 1,
            "intervals_available_count": 2,
        },
    }

    assert scanner.classify_symbol_liquidity_quality(nvda_row) == (
        "TIER_1_MEGA_FLAGSHIP_LIQUID",
        1.0,
        False,
    )
    assert (
        pf.classify_symbol_liquidity_quality(nvda_row)["symbol_quality_tier"]
        == "TIER_1_MEGA_FLAGSHIP_LIQUID"
    )
    assert scanner.classify_symbol_liquidity_quality(mrna_row) == (
        "TIER_2_MID_INSTITUTIONAL_LIQUID",
        0.65,
        False,
    )
    assert (
        pf.classify_symbol_liquidity_quality(mrna_row)["symbol_quality_tier"]
        == "TIER_2_MID_INSTITUTIONAL_LIQUID"
    )
    assert scanner.classify_symbol_liquidity_quality(thin_noise_row) == (
        "TIER_3_SMALL_CAP_OR_WIDE_SPREAD",
        0.15,
        True,
    )
    thin_qual_pf = pf.classify_symbol_liquidity_quality(thin_noise_row)
    assert thin_qual_pf["symbol_quality_tier"] == "TIER_3_SMALL_CAP_OR_WIDE_SPREAD"
    assert thin_qual_pf["live_qty_cap_one"] is True

    # 3. < 65 false-alarm disarming parity across scanner & paper_farm.
    nvda_sc = scanner.evaluate_decisive_moment_and_quality(
        nvda_row, mtf_sync=mtf_sync_long, side="LONG"
    )
    nvda_pf = pf.evaluate_mtf_decisive_entry(nvda_row, mtf_sync=mtf_sync_long, side="LONG")
    assert nvda_sc["confidence_tier"] == "DECISIVE_TIER_S"
    assert nvda_pf["admitted"] is True
    assert nvda_pf["confidence_tier"] == "DECISIVE_TIER_S"
    assert nvda_sc["decisive_confidence_score"] >= 85.0

    mrna_sc = scanner.evaluate_decisive_moment_and_quality(
        mrna_row, mtf_sync=mtf_sync_long, side="LONG"
    )
    mrna_pf = pf.evaluate_mtf_decisive_entry(mrna_row, mtf_sync=mtf_sync_long, side="LONG")
    assert mrna_sc["confidence_tier"] in {"DECISIVE_TIER_S", "CONFIDENT_TIER_A"}
    assert mrna_pf["admitted"] is True

    noise_sc = scanner.evaluate_decisive_moment_and_quality(
        thin_noise_row, mtf_sync=mtf_sync_long, side="LONG"
    )
    noise_pf = pf.evaluate_mtf_decisive_entry(thin_noise_row, mtf_sync=mtf_sync_long, side="LONG")
    assert noise_sc["decisive_confidence_score"] < 65.0
    assert noise_sc["confidence_tier"] == "DISARMED_FALSE_ALARM"
    assert noise_sc["decisive_setup_mode"] == "DISARMED_FALSE_ALARM"
    assert noise_sc["recommended_cash_alloc_pct"] == 0.0
    assert noise_sc["disarm_reasons"]
    assert noise_pf["admitted"] is False
    assert noise_pf["confidence_tier"] == "DISARMED_FALSE_ALARM"
    assert noise_pf["decisive_setup_mode"] == "DISARMED_FALSE_ALARM"
    assert noise_pf["disarm_reasons"]

    # 4. High-foundation NVDA unlocks MAX_AUTO_LEVERAGE_EXTREME_VOLUME vs scarce thin de-rating.
    nvda_opp = conv.evaluate_symbol_opportunity_confidence(
        conv.SymbolPlaybackQualityInput(
            symbol="NVDA",
            side="LONG",
            session="PRE_MARKET",
            spread_bps=Decimal("6.0"),
            dollar_vol_usd=Decimal("150000000"),
            natr_pct=Decimal("0.015"),
            mtf_alignment_score=Decimal("92.0"),
            intervals_available_count=5,
            tod_rvol=Decimal("3.2"),
            bar_vol_ratio=Decimal("4.2"),
            vol_zscore=Decimal("3.5"),
            move_from_open_pct=Decimal("2.8"),
            n_ignition_events=145,
            n_reconcile_events=12,
            ignition_1r_hit_rate=Decimal("0.64"),
            ignition_stop_survival_rate=Decimal("0.88"),
            macro_regime=1,
            stress_vix_level=Decimal("16.0"),
            research_conviction_score=Decimal("90.0"),
        )
    )
    assert nvda_opp.scarcity_penalized is False
    assert nvda_opp.leverage_tier == "MAX_AUTO_LEVERAGE_EXTREME_VOLUME"

    snap = conv.extract_broker_margin_snapshot(_make_trade_account(equity="100000", multiplier="4"))
    nvda_policy = conv.extract_asset_margin_policy(_make_asset("NVDA"), side="LONG")
    pm_dec = conv.resolve_quality_confidence_auto_leverage(
        _make_signal("NVDA", session="PRE_MARKET"),
        nvda_opp,
        margin_snapshot=snap,
        asset_policy=nvda_policy,
        prefer_etf_proxy=False,
    )
    assert pm_dec.leverage_tier == "MAX_AUTO_LEVERAGE_EXTREME_VOLUME"
    assert pm_dec.arm_rth_pyramid_on_open is True
    assert pm_dec.rule_612_stop_distance_pct <= Decimal("0.0150")
    assert pm_dec.unprotected_shares_count == 0
    assert pm_dec.paper_only is True and pm_dec.live_execution_enabled is False

    # Stage-1 leveraged ETF proxy (NVDL) never stacks margin > 1.00x.
    etf_dec = conv.resolve_quality_confidence_auto_leverage(
        _make_signal("NVDA", session="RTH"),
        conv.evaluate_symbol_opportunity_confidence(
            conv.SymbolPlaybackQualityInput(
                symbol="NVDA",
                side="LONG",
                session="RTH",
                spread_bps=Decimal("6.0"),
                dollar_vol_usd=Decimal("150000000"),
                natr_pct=Decimal("0.015"),
                mtf_alignment_score=Decimal("92.0"),
                intervals_available_count=5,
                tod_rvol=Decimal("3.2"),
                bar_vol_ratio=Decimal("4.2"),
                vol_zscore=Decimal("3.5"),
                move_from_open_pct=Decimal("2.8"),
                n_ignition_events=145,
                n_reconcile_events=12,
                ignition_1r_hit_rate=Decimal("0.64"),
                ignition_stop_survival_rate=Decimal("0.88"),
                macro_regime=1,
                stress_vix_level=Decimal("16.0"),
                research_conviction_score=Decimal("90.0"),
            )
        ),
        margin_snapshot=snap,
        prefer_etf_proxy=True,
    )
    assert etf_dec.is_leveraged_or_inverse is True
    assert etf_dec.target_cumulative_notional_mult == Decimal("1.00")
    assert etf_dec.arm_house_money_pyramid is False

    scarce_opp = conv.evaluate_symbol_opportunity_confidence(
        conv.SymbolPlaybackQualityInput(
            symbol="KRSA",
            side="LONG",
            session="PRE_MARKET",
            spread_bps=Decimal("22.0"),
            dollar_vol_usd=Decimal("7000000"),
            natr_pct=Decimal("0.025"),
            mtf_alignment_score=Decimal("88.0"),
            intervals_available_count=2,
            tod_rvol=Decimal("3.2"),
            bar_vol_ratio=Decimal("4.5"),
            vol_zscore=Decimal("3.4"),
            move_from_open_pct=Decimal("3.0"),
            n_ignition_events=2,
            n_reconcile_events=0,
            ignition_1r_hit_rate=Decimal("1.00"),
            ignition_stop_survival_rate=Decimal("1.00"),
            macro_regime=1,
            stress_vix_level=Decimal("16.0"),
            research_conviction_score=Decimal("80.0"),
        )
    )
    assert scarce_opp.scarcity_penalized is True
    assert scarce_opp.leverage_tier == "SCARCE_OR_LOW_CONFIDENCE"
    scarce_dec = conv.resolve_quality_confidence_auto_leverage(
        _make_signal("KRSA", session="PRE_MARKET", natr_pct=Decimal("0.025")),
        scarce_opp,
    )
    assert scarce_dec.risk_per_trade_pct == Decimal("0.002500")
    assert scarce_dec.single_tranche_notional_pct == Decimal("0.1000")
    assert scarce_dec.arm_rth_pyramid_on_open is False
    assert scarce_dec.arm_house_money_pyramid is False

    # 5. Scanner First-Hint parity bridges NVDA MAX_AUTO_LEVERAGE vs KRSA scarcity penalty.
    top_fh, _, _ = scanner.compute_first_hint_unusual_volume_movers(
        [
            nvda_row,
            {
                "symbol": "KRSA",
                "session": "PRE_MARKET",
                "last_price": 14.0,
                "daily_change_pct": 3.0,
                "move_from_open_pct": 3.0,
                "dollar_vol": 7_000_000.0,
                "spread_bps": 22.0,
                "tod_rvol": 3.2,
                "bar_vol_ratio": 4.5,
                "vol_buildup_ratio": 2.1,
                "vol_zscore": 3.4,
                "mtf_summary": {"mtf_alignment_score": 88.0, "intervals_available_count": 2},
                "macro_regime": 1,
                "stress_vix_level": 16.0,
            },
        ],
        historical_edge_by_symbol={
            "NVDA": {
                "n_ignition_events": 145,
                "n_reconcile_events": 12,
                "ignition_1r_hit_rate": 0.64,
                "ignition_stop_survival_rate": 0.88,
                "research_conviction_score": 90.0,
            },
            "KRSA": {
                "n_ignition_events": 2,
                "n_reconcile_events": 0,
                "ignition_1r_hit_rate": 1.0,
                "ignition_stop_survival_rate": 1.0,
                "research_conviction_score": 80.0,
            },
        },
        market_indicator_mtf_sync=mtf_sync_long,
    )
    by_sym = {row["symbol"]: row for row in top_fh}
    assert by_sym["NVDA"]["recommended_auto_leverage_tier"] == "MAX_AUTO_LEVERAGE_EXTREME_VOLUME"
    assert by_sym["NVDA"]["scarcity_penalized"] is False
    assert by_sym["NVDA"]["symbol_quality_tier"] == "TIER_1_MEGA_FLAGSHIP_LIQUID"
    assert by_sym["KRSA"]["recommended_auto_leverage_tier"] == "SCARCE_OR_LOW_CONFIDENCE"
    assert by_sym["KRSA"]["scarcity_penalized"] is True
    assert by_sym["KRSA"]["symbol_quality_tier"] == "TIER_3_SMALL_CAP_OR_WIDE_SPREAD"
