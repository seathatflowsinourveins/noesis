"""Tests for closed-loop compounding bleed quarantine, BE+fee floors, and sizing discipline."""

from __future__ import annotations

import ast
import inspect
import json
import time
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from alpaca.data.enums import DataFeed
from tests.alpaca_sim import FaultInjectingAlpacaSim
from tests.test_live_runner_modes import _paper_farm
from tests.test_live_tiers import (
    _drive_live_supervisor,
    _live_farm,
    _live_sim,
    _scan_with_one_mover,
)

from tier0_sota import engine
from tier0_sota.live import execution, paper_farm, runner, scanner
from tier0_sota.live.compounding_feedback import (
    COMPOUNDING_FEEDBACK_MANIFEST_FILENAME,
    evaluate_symbol_feedback_gate,
)


def _write_policy_manifest(manifest_dir: Path, payload: dict[str, Any]) -> Path:
    manifest_dir.mkdir(parents=True, exist_ok=True)
    path = manifest_dir / "compounding_feedback_policy_manifest.json"
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path


def _sample_policy_payload() -> dict[str, Any]:
    return {
        "schema_version": "tier0.compounding-feedback-policy.v1",
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "be_activation_r_multiple": 0.65,
        "be_plus_fee_bps_by_session": {
            "PRE": 24.0,
            "RTH": 12.0,
            "AFTER": 30.0,
            "OVN": 28.0,
        },
        "symbol_rules": {
            "ANDD": {
                "status": "QUARANTINED",
                "notional_multiplier": 0.0,
                "auto_leverage_allowed": False,
                "reasons": ["ZERO_WIN_RATE_BLEED"],
                "lane_overrides": {},
            },
            "SOXL": {
                "status": "STEPPED_DOWN",
                "notional_multiplier": 0.35,
                "auto_leverage_allowed": False,
                "reasons": ["NEGATIVE_EXPECTANCY_STEPDOWN"],
                "lane_overrides": {
                    "ALPACA_PA1": "QUARANTINED",
                    "ALPACA_PA2": "PROMOTED_WINNER",
                },
            },
            "CRWV": {
                "status": "STEPPED_DOWN",
                "notional_multiplier": 0.35,
                "auto_leverage_allowed": False,
                "reasons": ["ADVERSE_MARKOUT_60S"],
                "lane_overrides": {},
            },
            "NVDA": {
                "status": "PROMOTED_WINNER",
                "notional_multiplier": 1.0,
                "auto_leverage_allowed": True,
                "reasons": ["STRONG_POSITIVE_EXPECTANCY"],
                "lane_overrides": {},
            },
        },
    }


def _strong_row(symbol: str, *, price: float = 150.0) -> dict[str, Any]:
    return {
        "symbol": symbol,
        "side": "BUY",
        "session": "RTH",
        "last_price": price,
        "daily_change_pct": 4.2,
        "tod_rvol": 4.8,
        "rvol_normalized": 4.8,
        "vol_buildup_ratio": 2.4,
        "hidden_volume_ratio": 2.2,
        "darkpool_trf_ratio": 0.50,
        "dollar_vol": 450_000_000.0,
        "spread_bps": 4.0,
        "vwap_dist_pct": 1.2,
        "technical_alignment_score": 85.0,
        "natr_pct": "0.015",
        "extreme_mover_eligible": True,
        "is_flagship_liquid": symbol in {"NVDA", "MSFT", "AAPL", "AMD"},
        "historical_edge_tier": "PROVEN_POSITIVE_EDGE",
        "mtf_summary": {
            "intervals_aligned_long": 5,
            "intervals_aligned_short": 0,
            "mtf_alignment_score": 92.0,
            "mtf_sync_state": "STRONG_LONG",
            "per_interval_votes": {
                "1m": "UP",
                "5m": "UP",
                "15m": "UP",
                "1h": "UP",
                "1D": "UP",
            },
        },
    }


def test_execution_ast_has_no_paper_only_attribute_or_literal_stamps() -> None:
    src_path = Path(inspect.getfile(execution))
    tree = ast.parse(src_path.read_text(encoding="utf-8"))
    bad_attrs = [
        node.lineno
        for node in ast.walk(tree)
        if isinstance(node, ast.Attribute) and node.attr == "paper_only"
    ]
    assert bad_attrs == [], (
        f"Forbidden .paper_only attribute access in execution.py lines {bad_attrs}"
    )
    for node in ast.walk(tree):
        if isinstance(node, ast.Dict):
            for key, value in zip(node.keys, node.values, strict=True):
                if isinstance(key, ast.Constant) and key.value in (
                    "paper_only",
                    "live_execution_enabled",
                ):
                    assert not isinstance(value, ast.Constant), (
                        f"Literal {key.value} at line {value.lineno}"
                    )
    run_exec_names = {
        node.id
        for fn in ast.walk(tree)
        if isinstance(fn, ast.FunctionDef) and fn.name == "run_execution"
        for node in ast.walk(fn)
        if isinstance(node, ast.Name)
    }
    assert "ALPACA_LANE_PROFILES" not in run_exec_names


def test_scanner_quarantine_and_flagship_quiet_tier_fallback(tmp_path: Path) -> None:
    _write_policy_manifest(tmp_path, _sample_policy_payload())

    # 1. Neutral / promoted winner keeps high tier & neutral/promoted metadata.
    nvda_dec = scanner.evaluate_decisive_moment_and_quality(
        _strong_row("NVDA"), manifest_dir=tmp_path, side="BUY"
    )
    assert nvda_dec["confidence_tier"] == "DECISIVE_TIER_S"
    assert nvda_dec["compounding_feedback_status"] == "PROMOTED_WINNER"
    assert nvda_dec["compounding_notional_multiplier"] == 1.0
    assert nvda_dec["compounding_auto_leverage_allowed"] is True

    # 2. Quarantined symbol disarms cleanly even with strong technicals.
    andd_row = _strong_row("ANDD", price=25.0)
    andd_dec = scanner.evaluate_decisive_moment_and_quality(
        andd_row, manifest_dir=tmp_path, side="BUY"
    )
    assert andd_dec["confidence_tier"] == "DISARMED_FALSE_ALARM"
    assert andd_dec["recommended_cash_alloc_pct"] == 0.0
    assert "COMPOUNDING_BLEED_QUARANTINE" in andd_dec["disarm_reasons"]
    assert andd_dec["compounding_feedback_status"] == "QUARANTINED"
    assert andd_dec["compounding_auto_leverage_allowed"] is False

    # 3. Stepped-down symbol attaches 0.35x multiplier and disables auto-leverage.
    crwv_dec = scanner.evaluate_decisive_moment_and_quality(
        _strong_row("CRWV", price=80.0), manifest_dir=tmp_path, side="BUY"
    )
    assert crwv_dec["compounding_feedback_status"] == "STEPPED_DOWN"
    assert crwv_dec["compounding_notional_multiplier"] == 0.35
    assert crwv_dec["compounding_auto_leverage_allowed"] is False

    # 4. Fail-closed liquidity tiering: missing or thin dollar volume never upgrades a flagship
    #    symbol (Opus audit BLOCKING #2); measured deep liquidity still reaches TIER_1.
    tier_none_dvol, scale_none, cap_none = scanner.classify_symbol_liquidity_quality(
        {"symbol": "NVDA", "last_price": 150.0, "is_flagship_liquid": True}
    )
    assert tier_none_dvol == "TIER_3_SMALL_CAP_OR_WIDE_SPREAD"
    assert scale_none == 0.15 and cap_none is True
    tier_thin_ext, _, _ = scanner.classify_symbol_liquidity_quality(
        {
            "symbol": "NVDA",
            "session": "AFTER_HOURS",
            "last_price": 150.0,
            "dollar_vol": 2_000_000.0,
            "prior_day_dollar_vol": 300_000_000.0,
            "spread_bps": 6.0,
            "is_flagship_liquid": True,
        }
    )
    assert tier_thin_ext == "TIER_3_SMALL_CAP_OR_WIDE_SPREAD"
    pf_none = paper_farm.classify_symbol_liquidity_quality(
        {"symbol": "NVDA", "last_price": 150.0, "is_flagship_liquid": True}
    )
    assert pf_none["symbol_quality_tier"] == "TIER_3_SMALL_CAP_OR_WIDE_SPREAD"
    assert pf_none["live_qty_cap_one"] is True
    tier_deep, _, _ = scanner.classify_symbol_liquidity_quality(
        {"symbol": "NVDA", "last_price": 150.0, "dollar_vol": 450_000_000.0, "spread_bps": 4.0}
    )
    assert tier_deep == "TIER_1_MEGA_FLAGSHIP_LIQUID"

    # 5. Preset bundle resolves session-calibrated be_plus_fee_bps.
    scan_doc = {
        "entries": [
            {
                "symbol": "NVDA",
                "side": "BUY",
                "session": "AFTER_HOURS",
                "last_price": 100.0,
                "natr_pct": 0.015,
                "spread_bps": 5.0,
                "extreme_mover_eligible": True,
                "potential_category": "EARLY_EP_MOMENTUM_BURST",
            }
        ],
        "macro_regime": {"regime": 1},
    }
    bundle = scanner.build_live_lane_preset_bundle(
        scan_doc,
        output_path=tmp_path / "live_lane_order_preset_bundle.json",
        playback_manifest_dir=tmp_path,
    )
    sym_entry = bundle["top_potential_symbols"][0]
    # AFTER_HOURS is 30 bps => 100.0 * 1.0030 = 100.30
    assert sym_entry["lossless_trailing"]["be_plus_fee_price"] == 100.30


@pytest.mark.parametrize(
    ("spread_bps", "tier", "cash_pct"),
    [
        (None, "TIER_3_SMALL_CAP_OR_WIDE_SPREAD", 2.0),
        (8.0, "TIER_1_MEGA_FLAGSHIP_LIQUID", 20.0),
        (8.1, "TIER_2_MID_INSTITUTIONAL_LIQUID", 12.0),
        (18.0, "TIER_2_MID_INSTITUTIONAL_LIQUID", 12.0),
        (18.1, "TIER_3_SMALL_CAP_OR_WIDE_SPREAD", 2.0),
    ],
)
def test_scanner_and_order_side_judge_a_spread_the_same(
    spread_bps: float | None, tier: str, cash_pct: float
) -> None:
    """ADR-0039: tier 1 needs at most 8 bps and tier 2 at most 18. Unknown is not enough."""
    row = _strong_row("NVDA") | {"spread_bps": spread_bps}
    decision = scanner.evaluate_decisive_moment_and_quality(row, side="BUY")
    assert decision["symbol_quality_tier"] == tier
    assert decision["recommended_cash_alloc_pct"] == cash_pct
    assert paper_farm.classify_symbol_liquidity_quality(row)["symbol_quality_tier"] == tier


def test_paper_farm_pa1_sizing_and_feedback_gates(tmp_path: Path) -> None:
    _write_policy_manifest(tmp_path, _sample_policy_payload())

    # 1. ALPACA_PA1 static profile preserves 0.75/0.0090 when no feedback policy is active,
    #    while the former policy cap is reported separately from confidence sizing.
    pa1_prof = paper_farm.ALPACA_LANE_PROFILES["ALPACA_PA1"]
    assert pa1_prof["max_notional_pct"] == Decimal("0.75")
    assert pa1_prof["risk_per_trade_pct"] == Decimal("0.0090")
    pa1_capped = paper_farm.resolve_dynamic_confidence_sizing(
        _strong_row("META", price=120.0)
        | {
            "admitted": True,
            "decisive_confidence_score": 90.0,
            "confidence_tier": "DECISIVE_TIER_S",
            "symbol_quality_tier": "TIER_1_MEGA_FLAGSHIP_LIQUID",
        },
        environment="PAPER",
        lane_profile=pa1_prof,
        equity=Decimal("100000"),
        manifest_dir=tmp_path,
        symbol="META",
        lane_account="ALPACA_PA1",
    )
    assert pa1_capped["admitted"] is True
    assert pa1_capped["max_notional_pct"] == Decimal("0.90")
    assert pa1_capped["risk_per_trade_pct"] == Decimal("0.0100")
    assert (
        "PA1_POLICY_CAP_0.40_0.0060"
        in pa1_capped["compounding_feedback_policy_observation"]["breaches"]
    )

    # 2. Lane-scoped feedback: SOXL quarantined on ALPACA_PA1, allowed on ALPACA_PA2.
    soxl_pa1_dec = paper_farm.evaluate_mtf_decisive_entry(
        _strong_row("SOXL", price=30.0),
        side="LONG",
        manifest_dir=tmp_path,
        lane_account="ALPACA_PA1",
    )
    # Dec 8/9 PAPER-un-gated mandate: PAPER quarantine is record-only, tagged would-block.
    assert soxl_pa1_dec["compounding_feedback_observational_would_block"] is True
    assert soxl_pa1_dec["admitted"] is True
    assert soxl_pa1_dec["compounding_feedback_status"] == "QUARANTINED"

    soxl_pa2_dec = paper_farm.evaluate_mtf_decisive_entry(
        _strong_row("SOXL", price=30.0),
        side="LONG",
        manifest_dir=tmp_path,
        lane_account="ALPACA_PA2",
    )
    assert soxl_pa2_dec["admitted"] is True
    assert soxl_pa2_dec["compounding_feedback_status"] == "PROMOTED_WINNER"

    # 3. PAPER observes step-down and retains the underlying confidence size.
    crwv_dec = paper_farm.evaluate_mtf_decisive_entry(
        _strong_row("CRWV", price=80.0),
        side="LONG",
        manifest_dir=tmp_path,
        lane_account="ALPACA_PA2",
    )
    assert crwv_dec["admitted"] is True
    assert crwv_dec["compounding_feedback_status"] == "STEPPED_DOWN"

    nvda_dec = paper_farm.evaluate_mtf_decisive_entry(
        _strong_row("NVDA", price=150.0),
        side="LONG",
        manifest_dir=tmp_path,
        lane_account="ALPACA_PA2",
    )
    base_sz = paper_farm.resolve_dynamic_confidence_sizing(
        nvda_dec,
        environment="PAPER",
        lane_profile=paper_farm.ALPACA_LANE_PROFILES["ALPACA_PA2"],
        equity=Decimal("100000"),
        manifest_dir=tmp_path,
        symbol="NVDA",
        lane_account="ALPACA_PA2",
    )
    step_sz = paper_farm.resolve_dynamic_confidence_sizing(
        crwv_dec,
        environment="PAPER",
        lane_profile=paper_farm.ALPACA_LANE_PROFILES["ALPACA_PA2"],
        equity=Decimal("100000"),
        manifest_dir=tmp_path,
        symbol="CRWV",
        lane_account="ALPACA_PA2",
    )
    assert base_sz["admitted"] is True
    assert base_sz["auto_leverage_allowed"] is True
    assert step_sz["admitted"] is True
    assert step_sz["auto_leverage_allowed"] is True
    assert step_sz["max_notional_pct"] == base_sz["max_notional_pct"]
    verdict = step_sz["compounding_feedback_policy_observation"]["verdict"]
    assert Decimal(verdict["multiplier"]) == Decimal("0.35")
    assert verdict["auto_leverage_allowed"] is False

    # 4. build_symbol_24x5_session_presets preserves default when None and honors session bps.
    presets_default = paper_farm.build_symbol_24x5_session_presets(
        symbol="NVDA", side="LONG", ref_price=Decimal("100.00"), natr_pct=Decimal("0.015")
    )
    # Rule-612 stop quantization rounds LONG stops up by at most one sub-dollar tick.
    rth_def = presets_default["RTH"]
    assert 0.0 <= rth_def["be_plus_fee_price"] - rth_def["entry_limit_price"] * 1.0010 <= 0.01

    presets_cal = paper_farm.build_symbol_24x5_session_presets(
        symbol="NVDA",
        side="LONG",
        ref_price=Decimal("100.00"),
        natr_pct=Decimal("0.015"),
        be_plus_fee_bps_by_session={"AFTER_HOURS": 35, "RTH": 12},
    )
    ah = presets_cal["AFTER_HOURS"]
    assert ah["be_plus_fee_price"] < ah["lock_at_1r"] < ah["lock_at_2r"] < ah["lock_at_3r"]


def pytest_approx_round(val: float) -> float:
    return round(val, 2)


# Fixed 10:30 ET RTH instant so pyramid gates never hit the wall-clock EOD RegT trim window.
_FIXED_RTH_UTC = datetime(2026, 11, 30, 15, 30, tzinfo=UTC)


def test_execution_r_lock_ordering_and_t1_breathing_activation(tmp_path: Path) -> None:
    # 1. Default _compute_r_lock_levels preserves 1.0010 / 0.9990.
    long_def = execution._compute_r_lock_levels(Decimal("100.00"), Decimal("98.00"), "LONG")
    assert long_def["be_plus_fee"] == 100.10
    assert (
        long_def["be_plus_fee"]
        < long_def["lock_at_1r"]
        < long_def["lock_at_2r"]
        < long_def["lock_at_3r"]
    )

    short_def = execution._compute_r_lock_levels(Decimal("100.00"), Decimal("102.00"), "SHORT")
    assert short_def["be_plus_fee"] == 99.90
    assert (
        short_def["be_plus_fee"]
        > short_def["lock_at_1r"]
        > short_def["lock_at_2r"]
        > short_def["lock_at_3r"]
    )

    # 2. High session bps (35 bps) with tight risk_r (0.50 -> 0.45*risk_r = 0.225 < 0.35)
    #    must still guarantee strict ordering!
    long_tight = execution._compute_r_lock_levels(
        Decimal("100.00"),
        Decimal("99.50"),
        "LONG",
        be_plus_fee_bps=Decimal("35"),
    )
    assert long_tight["be_plus_fee"] == 100.35
    assert (
        long_tight["be_plus_fee"]
        < long_tight["lock_at_1r"]
        < long_tight["lock_at_2r"]
        < long_tight["lock_at_3r"]
    )

    short_tight = execution._compute_r_lock_levels(
        Decimal("100.00"),
        Decimal("100.50"),
        "SHORT",
        be_plus_fee_bps=Decimal("35"),
    )
    assert short_tight["be_plus_fee"] == 99.65
    assert (
        short_tight["be_plus_fee"]
        > short_tight["lock_at_1r"]
        > short_tight["lock_at_2r"]
        > short_tight["lock_at_3r"]
    )

    # 3. T1 BE promotion helper leaves synthetic unit-test behavior unchanged when manifest absent.
    _, schedule = engine.select_pooled_trailing_schedule(Decimal("0.015"))
    spec = engine.compute_non_noise_min_trail_spec(
        symbol="NVDA",
        entry_price=Decimal("100.00"),
        side="LONG",
        session="AFTER_HOURS",
        natr_pct=Decimal("0.015"),
        spread_bps=Decimal("6"),
        archetype="EARLY_EP_MOMENTUM_BURST",
        venue_profile="ALPACA_PAPER_1000",
    )
    default_trig = spec["adaptive_breakeven_trigger_pct"]
    trig_absent, floor_absent, active_absent = execution._resolve_be_activation_excursion_and_floor(
        tmp_path,
        entry_px=Decimal("100.00"),
        initial_stop=Decimal("98.00"),
        side="LONG",
        session="AFTER_HOURS",
        default_be_trigger_pct=default_trig,
    )
    assert active_absent is False
    assert floor_absent is None
    assert trig_absent == default_trig

    # 4. When compounding_feedback_policy_manifest.json IS active, requires
    #    max(0.65 * risk_r, 2.2 * be_pct * entry_price) and sets session BE+fee floor.
    _write_policy_manifest(tmp_path, _sample_policy_payload())
    trig_active, floor_active, active_flag = execution._resolve_be_activation_excursion_and_floor(
        tmp_path,
        entry_px=Decimal("100.00"),
        initial_stop=Decimal("98.00"),
        side="LONG",
        session="AFTER_HOURS",
        default_be_trigger_pct=default_trig,
    )
    assert active_flag is True
    # risk_r = 2.00 => 0.65 * 2.00 = 1.30 (1.30%); 2.2 * 0.0030 * 100 = 0.66 => req = 1.30%
    assert trig_active >= Decimal("0.0130")
    assert floor_active == Decimal("100.30")


def test_live_and_paper_entry_admission_pyramid_and_guard_on_price(tmp_path: Path) -> None:
    _write_policy_manifest(tmp_path, _sample_policy_payload())

    # 1. LIVE dynamic confidence sizing scales STEPPED_DOWN by 0.35x & blocks QUARANTINED.
    nvda_dec = _strong_row("NVDA", price=150.0) | {
        "admitted": True,
        "decisive_confidence_score": 90.0,
        "confidence_tier": "DECISIVE_TIER_S",
        "symbol_quality_tier": "TIER_1_MEGA_FLAGSHIP_LIQUID",
    }
    crwv_dec = _strong_row("CRWV", price=80.0) | {
        "admitted": True,
        "decisive_confidence_score": 90.0,
        "confidence_tier": "DECISIVE_TIER_S",
        "symbol_quality_tier": "TIER_1_MEGA_FLAGSHIP_LIQUID",
    }
    live_prof = paper_farm.ALPACA_LIVE_LANE_PROFILES["ALPACA_LIVE1"]
    live_env = {"TIER0_LIVE_DYNAMIC_CONFIDENCE_SIZING_ENABLED": "true"}
    live_nvda = paper_farm.resolve_dynamic_confidence_sizing(
        nvda_dec,
        environment="LIVE",
        lane_profile=live_prof,
        equity=Decimal("200000"),
        env=live_env,
        manifest_dir=tmp_path,
        symbol="NVDA",
        lane_account="ALPACA_LIVE1",
    )
    live_crwv = paper_farm.resolve_dynamic_confidence_sizing(
        crwv_dec,
        environment="LIVE",
        lane_profile=live_prof,
        equity=Decimal("200000"),
        env=live_env,
        manifest_dir=tmp_path,
        symbol="CRWV",
        lane_account="ALPACA_LIVE1",
    )
    live_andd = paper_farm.resolve_dynamic_confidence_sizing(
        nvda_dec | {"symbol": "ANDD"},
        environment="LIVE",
        lane_profile=live_prof,
        equity=Decimal("200000"),
        env=live_env,
        manifest_dir=tmp_path,
        symbol="ANDD",
        lane_account="ALPACA_LIVE1",
    )
    assert live_nvda["admitted"] is True
    assert live_nvda["auto_leverage_allowed"] is True
    assert live_crwv["admitted"] is True
    assert live_crwv["auto_leverage_allowed"] is False
    assert live_crwv["max_notional_pct"] == (
        live_nvda["max_notional_pct"] * Decimal("0.35")
    ).quantize(Decimal("0.0001"))
    assert live_andd["admitted"] is False
    assert "COMPOUNDING_BLEED_QUARANTINE" in live_andd["disarm_reasons"]

    # 2. PaperFarmCoordinator.route_situations + AlpacaPaperLane.submit_guarded_entry
    clients = {
        acct: FaultInjectingAlpacaSim(session="RTH") for acct in paper_farm.ALPACA_LANE_PROFILES
    }
    coord = paper_farm.PaperFarmCoordinator(tmp_path, alpaca_clients=clients)
    andd_row = _strong_row("ANDD", price=25.0)
    crwv_row = _strong_row("CRWV", price=80.0)
    rows = {"ANDD": andd_row, "CRWV": crwv_row}
    # Dec 8/9 PAPER-un-gated mandate: ANDD quarantine is record-only on PAPER (LIVE blocks above).
    assert coord.route_situations(andd_row, rows, macro_regime=1, session="RTH") is not None
    crwv_plan = coord.route_situations(crwv_row, rows, macro_regime=1, session="RTH")
    assert isinstance(crwv_plan, paper_farm.PaperLaneEntryPlan)
    assert crwv_plan.auto_leverage is None
    assert crwv_plan.opportunity_leverage is None

    # Direct lane submit_guarded_entry: QUARANTINED is record-only on PAPER (Dec 8/9 mandate).
    pa1_lane = coord.lanes["ALPACA_PA1"]
    blocked_res = pa1_lane.submit_guarded_entry(
        symbol="ANDD",
        side="LONG",
        ref_price=Decimal("25.00"),
        session="RTH",
        origin="EXTREME_MOVER_LONG",
        natr_pct=Decimal("0.015"),
    )
    assert blocked_res is not None
    assert blocked_res["compounding_feedback_status"] == "QUARANTINED"
    assert blocked_res["compounding_feedback_observational_would_block"] is True

    # 3. Guard.on_price holds T1 BE promotion below breathing threshold when policy active,
    #    and promotes to >= session BE+fee floor once reached.
    sim = FaultInjectingAlpacaSim(session="AFTER_HOURS")
    sim.set_price("NVDA", "100.00")
    sim.open_position("NVDA", 10, "100.00")
    lane = paper_farm.AlpacaPaperLane("ALPACA_PA2", tmp_path, sim, paper_farm.CrossLaneSymbolLock())
    guard = execution.Guard(
        lane=lane,
        client_id="closed-loop-t1-test",
        symbol="NVDA",
        side="LONG",
        initial=Decimal("98.00"),
        stop=Decimal("98.00"),
        natr=Decimal("0.015"),
        entered_session="AFTER_HOURS",
        triggered=False,
        parent=SimpleNamespace(
            id="parent-t1-1",
            status=SimpleNamespace(value="filled"),
            filled_qty="10",
            filled_avg_price="100.00",
            legs=[],
        ),
    )
    # Small excursion (+0.50% < 1.30% required) must NOT promote to T1 BE yet.
    guard.on_price(Decimal("100.50"), "AFTER_HOURS")
    assert guard.fast_sell_armed is False
    assert guard.stop == Decimal("98.00")

    # Excursion >= 1.30% (101.40) arms T1 BE and locks >= session_be_floor (100.30).
    guard.on_price(Decimal("101.40"), "AFTER_HOURS")
    assert guard.fast_sell_armed is True
    assert guard.lock_tier >= 1
    assert guard.stop >= Decimal("100.30")

    # 4. Feedback is observed. The independent position refusal remains authoritative.
    lane.margin_snapshot = SimpleNamespace(buying_power_usd=Decimal("100000"))
    q_guard = execution.Guard(
        lane=lane,
        client_id="pyr-q",
        symbol="ANDD",
        side="LONG",
        initial=Decimal("24.00"),
        stop=Decimal("25.50"),
        natr=Decimal("0.015"),
        entered_session="RTH",
        triggered=False,
        lock_tier=1,
        parent=SimpleNamespace(
            id="pyr-q-p",
            status=SimpleNamespace(value="filled"),
            filled_qty="10",
            filled_avg_price="25.00",
            legs=[],
        ),
    )
    q_pyr = execution.execute_house_money_pyramid_tranche(
        lane,
        q_guard,
        session="RTH",
        now_utc=_FIXED_RTH_UTC,
        quote_price=Decimal("26.00"),
        macro_regime=1,
        conviction_score=Decimal("80"),
        realized_vol_annual=Decimal("0.20"),
        target_vol_annual=Decimal("0.30"),
        already_realized_pnl_usd=Decimal("0"),
        manifest_dir=tmp_path,
    )
    assert q_pyr["allowed"] is False
    assert q_pyr["reason"] == "POSITION_UNREADABLE_HTTP_404"
    assert q_pyr["compounding_feedback_policy_observation"]["verdict"]["would_block"]

    s_guard = execution.Guard(
        lane=lane,
        client_id="pyr-s",
        symbol="CRWV",
        side="LONG",
        initial=Decimal("78.00"),
        stop=Decimal("80.50"),
        natr=Decimal("0.015"),
        entered_session="RTH",
        triggered=False,
        lock_tier=1,
        parent=SimpleNamespace(
            id="pyr-s-p",
            status=SimpleNamespace(value="filled"),
            filled_qty="10",
            filled_avg_price="80.00",
            legs=[],
        ),
    )
    s_pyr = execution.execute_house_money_pyramid_tranche(
        lane,
        s_guard,
        session="RTH",
        now_utc=_FIXED_RTH_UTC,
        quote_price=Decimal("82.00"),
        macro_regime=1,
        conviction_score=Decimal("80"),
        realized_vol_annual=Decimal("0.20"),
        target_vol_annual=Decimal("0.30"),
        already_realized_pnl_usd=Decimal("0"),
        manifest_dir=tmp_path,
    )
    assert s_pyr["allowed"] is False
    assert s_pyr["reason"] == "POSITION_UNREADABLE_HTTP_404"
    assert "FEEDBACK_STEP_DOWN" in s_pyr["compounding_feedback_policy_observation"]["breaches"]


def test_paper_lane_order_stream(tmp_path: Path) -> None:
    farm, sims = _paper_farm(tmp_path)
    entries = []
    symbols = ("NVDA", "MSFT", "AMD")
    archetypes = ("EARLY_EP_MOMENTUM_BURST", "VCP_BREAKOUT", "EXHAUSTION_HAMMER")
    for symbol, archetype in zip(symbols, archetypes, strict=True):
        entry = _scan_with_one_mover("RTH", "LONG")[0]["entries"][0]
        entries.append(entry | {"symbol": symbol, "archetype": archetype})
        for sim in sims.values():
            sim.set_price(symbol, "100.00")
    farm.dispatch_movers(entries, macro_regime=1, session="RTH")
    for idx, symbol in enumerate(symbols, start=1):
        (call,) = sims[f"ALPACA_PA{idx}"].calls("submit_order")
        assert {k: v for k, v in call.payload.items() if k != "client_order_id"} == {
            "symbol": symbol,
            "qty": 500,
            "side": "buy",
            "type": "limit",
            "time_in_force": "gtc",
            "order_class": "oto",
            "extended_hours": False,
            "stop_loss": {"stop_price": 98.55},
            "limit_price": 100.05,
        }


def test_one_bad_row_holds_only_itself(tmp_path: Path) -> None:
    farm, sims = _paper_farm(tmp_path)
    good = _scan_with_one_mover("RTH", "LONG")[0]["entries"][0]
    bad = good | {"symbol": "AMD", "conviction_signal": {"entry_price": "invalid"}}
    assert farm.route_situations(bad, {}, session="RTH", macro_regime=1) == paper_farm.RouteHold(
        "HOLD_INVALID_ROW"
    )
    for sim in sims.values():
        sim.set_price("NVDA", "100")
    farm.dispatch_movers([bad, good], macro_regime=1, session="RTH")
    assert [c.payload["symbol"] for sim in sims.values() for c in sim.calls("submit_order")] == [
        "NVDA"
    ]


@pytest.mark.parametrize("venue_refusal", [True, False])
def test_planner_permission_boundary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, venue_refusal
):
    farm, _ = _paper_farm(tmp_path)

    def denied(*args, **kwargs):
        raise PermissionError(paper_farm._NON_PAPER_REFUSAL if venue_refusal else "row denied")

    monkeypatch.setattr(farm, "_plan_situation", denied)
    if venue_refusal:
        with pytest.raises(PermissionError) as exc:
            farm.route_situations({}, {}, session="RTH", macro_regime=1)
        assert str(exc.value) == paper_farm._NON_PAPER_REFUSAL
    else:
        assert farm.route_situations({}, {}, session="RTH", macro_regime=1) == paper_farm.RouteHold(
            "HOLD_ROW_PERMISSION_DENIED"
        )


def _sizing(environment="LIVE", open_notional="0", dynamic=True, **fields):
    return paper_farm.resolve_dynamic_confidence_sizing(
        {
            "admitted": True,
            "confidence_tier": "DECISIVE_TIER_S",
            "symbol_quality_tier": "TIER_2_MID_INSTITUTIONAL_LIQUID",
            "decisive_confidence_score": 90,
            **fields,
        },
        environment=environment,
        equity=Decimal("10000"),
        lane_profile={},
        current_open_notional_usd=Decimal(open_notional),
        env={
            "TIER0_LIVE_DYNAMIC_CONFIDENCE_SIZING_ENABLED": str(dynamic).lower(),
            "TIER0_LIVE_MAX_PORTFOLIO_NOTIONAL_PCT": "0.60",
            "TIER0_LIVE_MICRO_1SHARE_ENABLED": "true",
        },
    )


@pytest.mark.parametrize("environment", ["PAPER", "LIVE"])
@pytest.mark.parametrize("multiplier", ["0", "-0.1", "0.000001"])
def test_zero_multiplier_holds(environment, multiplier):
    result = _sizing(environment, compounding_notional_multiplier=multiplier)
    if environment == "PAPER":
        assert result["admitted"] and result["max_notional_pct"] > 0
        assert result["compounding_feedback_policy_observation"]["breaches"]
        return
    assert not result["admitted"] and result["qty_cap"] == 0 and not result["force_qty_one"]
    assert result["max_notional_pct"] == 0 and result["disarm_reasons"] == [
        "FEEDBACK_NOTIONAL_ZERO"
    ]


@pytest.mark.parametrize("environment", ["PAPER", "LIVE"])
def test_explicit_null_multiplier_is_neutral(environment):
    result = _sizing(environment, compounding_notional_multiplier=None)
    assert result["admitted"] and result["compounding_notional_multiplier"] == Decimal("1")
    baseline = _sizing(environment)
    if environment == "PAPER":
        for sample in (result, baseline):
            assert (
                sample.pop("compounding_feedback_policy_observation")["effect"]["admitted"] is True
            )
    assert result == baseline


@pytest.mark.parametrize("multiplier", ["NaN", "inf", "-inf"])
def test_nonfinite_decision_multiplier_refuses_sizing(multiplier):
    with pytest.raises(ValueError, match="notional_multiplier must be finite"):
        _sizing(compounding_notional_multiplier=multiplier)


def test_corrupt_status_without_policy_holds_sizing():
    result = _sizing(compounding_feedback_status="POLICY_CORRUPT_FAIL_CLOSED")
    assert not result["admitted"] and not result["auto_leverage_allowed"] and result["qty_cap"] == 0


@pytest.mark.parametrize("dynamic", [True, False])
def test_portfolio_cap_after_step_down(dynamic):
    result = _sizing(open_notional="5995", dynamic=dynamic, compounding_notional_multiplier="0.5")
    assert result["admitted"] and result["max_notional_pct"] == Decimal("0.0005")
    assert result["recommended_cash_alloc_pct"] == result["max_notional_pct"]
    assert not _sizing(open_notional="6000", dynamic=dynamic)["admitted"]


@pytest.mark.parametrize("label", [None, "", "  "])
def test_legacy_fallback_takes_unmapped_cap(label):
    result = _sizing(**({} if label is None else {"historical_edge_tier": label}))
    assert result["max_notional_pct"] == Decimal("0.06")
    assert result["risk_per_trade_pct"] == Decimal("0.0030")
    assert _sizing(historical_edge_tier="PROVEN_POSITIVE_EDGE")["max_notional_pct"] > Decimal(
        "0.06"
    )


def test_corrupt_policy_holds_micro_entry(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    sim = _live_sim(session="RTH")
    sim.set_price("NVDA", "100")
    _, lane = _live_farm(tmp_path, sim)
    lane.equity_verified_at = time.time()
    (tmp_path / COMPOUNDING_FEEDBACK_MANIFEST_FILENAME).write_text("{", encoding="utf-8")
    monkeypatch.setattr(paper_farm, "is_live_micro_1share_enabled", lambda: True)
    assert (
        lane.submit_guarded_entry(
            symbol="NVDA",
            side="LONG",
            session="RTH",
            ref_price=Decimal("100"),
            origin="OWNER_1SHARE_MICRO_LIVE_EARLY_EP",
            entry_authority="OPERATOR_CONFIRMED",
            max_qty=1,
        )
        is None
    )
    assert sim.mutating_call_count == 0


@pytest.mark.parametrize(
    "shared_quarantine", [False, True], ids=["unusable-policy", "shared-policy"]
)
def test_pyramid_keeps_independent_holds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, shared_quarantine: bool
):
    farm, sims = _paper_farm(tmp_path)
    now = datetime(2026, 11, 30, 15, 30, tzinfo=UTC)
    runner.refresh_accounts(farm, now, "RTH", publish=False)
    lane = farm.lanes["ALPACA_PA2"]
    guard = execution.Guard(
        lane=lane,
        client_id="pyramid",
        symbol="NVDA",
        side="LONG",
        initial=Decimal("24"),
        stop=Decimal("25.50"),
        natr=Decimal("0.015"),
        entered_session="RTH",
        triggered=False,
        lock_tier=1,
        parent=SimpleNamespace(
            id="parent",
            filled_qty="10",
            status=SimpleNamespace(value="filled"),
            filled_avg_price="25.00",
            legs=[],
        ),
    )
    shared = tmp_path / "shared"
    if shared_quarantine:
        policy = _sample_policy_payload()
        policy["symbol_rules"]["NVDA"] = policy["symbol_rules"]["ANDD"]
        _write_policy_manifest(shared, policy)
    else:
        # Refusal remains authoritative even if a producer reports no usable policy.
        monkeypatch.setattr(
            execution,
            "evaluate_symbol_feedback_gate",
            lambda *args, **kwargs: {"allowed": False, "policy_present": False},
        )
    result = execution.execute_house_money_pyramid_tranche(
        lane,
        guard,
        session="RTH",
        now_utc=now,
        quote_price=Decimal("26"),
        macro_regime=1,
        conviction_score=Decimal("80"),
        realized_vol_annual=Decimal("0.20"),
        target_vol_annual=Decimal("0.30"),
        manifest_dir=tmp_path,
        evidence_dir=shared if shared_quarantine else None,
    )
    assert not result["allowed"]
    if shared_quarantine:
        assert result["reason"] == "POSITION_UNREADABLE_HTTP_404"
        assert result["compounding_feedback_policy_observation"]["verdict"]["would_block"]
    else:
        assert result["reason"] == "COMPOUNDING_BLEED_QUARANTINE"
    assert sims[lane.account].mutating_call_count == 0


def test_sparse_row_is_not_admitted(tmp_path: Path):
    farm, sims = _paper_farm(tmp_path)
    row = {"symbol": "NVDA", "last_price": 100, "extreme_mover_eligible": True}
    decision = paper_farm.evaluate_mtf_decisive_entry(row)
    assert not decision["admitted"] and decision["disarm_reasons"] == ["HOLD_SPARSE_EVIDENCE"]
    assert farm.dispatch_movers([row], macro_regime=1, session="RTH") == []
    assert all(sim.mutating_call_count == 0 for sim in sims.values())


@pytest.mark.parametrize("quarantine_at", ["rotation", "submit"])
def test_live_supervisor_honors_shared_lane_quarantine(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, quarantine_at: str
) -> None:
    monkeypatch.setenv("TIER0_LIVE_MICRO_1SHARE_ENABLED", "true")
    fixed_now = datetime(2026, 12, 4, 3, 0, 0, tzinfo=UTC)  # 2026-12-03 22:00 ET (BOATS)
    shared = tmp_path / "manifests"
    policy = _sample_policy_payload()
    policy["generated_at_utc"] = fixed_now.isoformat()
    policy["symbol_rules"]["NVDA"]["lane_overrides"] = {"ALPACA_LIVE1": "QUARANTINED"}
    if quarantine_at == "rotation":
        _write_policy_manifest(shared, policy)
    seen: list[tuple[Path, bool]] = []

    def feedback(directory: Path, symbol: str, **kwargs: Any) -> dict[str, Any]:
        result = evaluate_symbol_feedback_gate(directory, symbol, **kwargs)
        if symbol == "NVDA" and kwargs.get("lane_account") == "ALPACA_LIVE1":
            seen.append((directory, result["allowed"]))
            if quarantine_at == "submit" and len(seen) == 1:
                _write_policy_manifest(shared, policy)
        return result

    monkeypatch.setattr(execution, "evaluate_symbol_feedback_gate", feedback)
    run = _drive_live_supervisor(tmp_path, opt_in=False, session="OVERNIGHT", now_utc=fixed_now)
    assert run.feed == DataFeed.BOATS
    assert not (run.live_dir / COMPOUNDING_FEEDBACK_MANIFEST_FILENAME).exists()
    assert (shared, False) in seen
    assert run.sim.mutating_call_count == 0
    assert run.status["micro_live_1share_entries_total"] == 0


def test_live_supervisor_honors_shared_lane_quarantine_post_cutover_sip_23x5(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Post-cutover 21:00 ET SIP 23x5 OVERNIGHT reaches submit-time quarantine on DataFeed.SIP."""
    monkeypatch.setenv("TIER0_LIVE_MICRO_1SHARE_ENABLED", "true")
    fixed_now = datetime(2026, 12, 7, 2, 0, 0, tzinfo=UTC)  # 2026-12-06 21:00 ET (SIP 23x5)
    shared = tmp_path / "manifests"
    policy = _sample_policy_payload()
    policy["generated_at_utc"] = fixed_now.isoformat()
    policy["symbol_rules"]["NVDA"]["lane_overrides"] = {"ALPACA_LIVE1": "QUARANTINED"}
    seen: list[tuple[Path, bool]] = []

    def feedback(directory: Path, symbol: str, **kwargs: Any) -> dict[str, Any]:
        result = evaluate_symbol_feedback_gate(directory, symbol, **kwargs)
        if symbol == "NVDA" and kwargs.get("lane_account") == "ALPACA_LIVE1":
            seen.append((directory, result["allowed"]))
            if len(seen) == 1:
                _write_policy_manifest(shared, policy)
        return result

    monkeypatch.setattr(execution, "evaluate_symbol_feedback_gate", feedback)
    run = _drive_live_supervisor(tmp_path, opt_in=False, session="OVERNIGHT", now_utc=fixed_now)
    assert run.feed == DataFeed.SIP
    assert list(run.status["last_trade_utc"]) == ["sip"]
    assert not (run.live_dir / COMPOUNDING_FEEDBACK_MANIFEST_FILENAME).exists()
    assert (shared, False) in seen
    assert run.sim.mutating_call_count == 0
    assert run.status["micro_live_1share_entries_total"] == 0


def test_dangling_policy_link_denies_entry(tmp_path: Path):
    assert evaluate_symbol_feedback_gate(tmp_path, "NVDA")["allowed"]
    (tmp_path / COMPOUNDING_FEEDBACK_MANIFEST_FILENAME).symlink_to(tmp_path / "missing.json")
    gate = evaluate_symbol_feedback_gate(tmp_path, "NVDA")
    assert gate["policy_present"] and gate["status"] == "POLICY_CORRUPT_FAIL_CLOSED"
    assert not gate["allowed"] and not gate["auto_leverage_allowed"]
    assert gate["notional_multiplier"] == Decimal("0")


@pytest.mark.parametrize("raw", ["NaN", "inf", "-inf", "garbage", True, False, [], {}, 0, -1])
@pytest.mark.parametrize("symbol,lane", [("NVDA", None), ("CRWV", None), ("SOXL", "ALPACA_PA2")])
def test_unusable_rule_multiplier_denies_entry_and_leverage(tmp_path: Path, raw, symbol, lane):
    policy = _sample_policy_payload()
    policy["symbol_rules"][symbol]["notional_multiplier"] = raw
    _write_policy_manifest(tmp_path, policy)
    gate = evaluate_symbol_feedback_gate(tmp_path, symbol, lane_account=lane)
    assert gate["policy_present"] and not gate["allowed"] and not gate["auto_leverage_allowed"]
    assert gate["notional_multiplier"] == Decimal("0")
    if type(raw) is int:
        assert gate["disarm_reason"] == f"FEEDBACK_NOTIONAL_ZERO:{symbol}"
    else:
        assert gate["status"] == "POLICY_CORRUPT_FAIL_CLOSED"
        assert gate["disarm_reason"] == f"FEEDBACK_INVALID_NOTIONAL_MULTIPLIER:{symbol}"


def test_zero_policy_multiplier_only_observed_on_verified_paper(tmp_path: Path):
    policy = _sample_policy_payload()
    policy["symbol_rules"]["CRWV"]["notional_multiplier"] = 0
    _write_policy_manifest(tmp_path, policy)
    farm, sims = _paper_farm(tmp_path)
    row = _strong_row("CRWV")
    assert not paper_farm.evaluate_mtf_decisive_entry(row, manifest_dir=tmp_path)["admitted"]
    submitted = farm.dispatch_movers([row], macro_regime=1, session="RTH")
    assert len(submitted) == 1
    assert submitted[0]["compounding_feedback_policy_observation"]["verdict"]["would_block"]
    assert sum(sim.mutating_call_count for sim in sims.values()) == 1
