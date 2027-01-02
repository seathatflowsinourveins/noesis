"""Regression suite for Item 785 Wave 2B: Paper Farm routing, observer-PID & ownership.

Verifies:
1. Observer PID preservation on AlpacaPaperLane & IbkrPaperAdapter (zero PID clobber).
2. PAPER_NEVER_GATED feedback quarantine (record-only on PAPER, strictly fail-closed on LIVE)
   plus Bug 9 D(ii) K2 -1.50% record-only parity (base 1.0x, 0 K2 pyramid bypass).
3. Multi-pool merge in `_paper_scanner_rows` eliminating 15-entry / disarmed_candidates starvation
   with deterministic causal priority sorting.
4. Per-lane aggressiveness profiles (`PA1_AGGRESSIVE_EARLY_IGNITION`,
   `PA2_BALANCED_META_TREND_LEVERAGE`, `PA3_SURGICAL_CONCESSION_ABSORPTION`,
   `IBKR_OVERFLOW_NATIVE_V2`), 4-mode routing, Mode 2 4/5 (0.50x, 0 pyramid) -> 5/5 (1.00x)
   escalation, 200 RPM (180 active + 20 untouchable exit reserve), CrossLaneSymbolLock, and
   `first_broker_exercise_qualified` gating for IBKR overflow.
5. Pre-submit deterministic ownership (`noesis-pmtf-<sha256[:24]>`) & provenance persistence into
   `paper_entry_decisions` BEFORE broker submit (zero parked-fill orphans, dedup on replay).
6. 24/5 session hygiene (`18:00-20:30 EST` exclusion LIVE-only; PAPER 24/5, SIM deterministic,
   zero overnight shorting on Alpaca, `LIVE_EXECUTION_ENABLED=false`, immutable `risk.py` SHA-256).
"""

from __future__ import annotations

import hashlib
import json
import os
import threading
import time
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest
from tests.alpaca_sim import MOVER_ADMISSION_EVIDENCE, FaultInjectingAlpacaSim
from tests.test_live_tiers import _live_lane

from tier0_sota import conviction, risk
from tier0_sota.live import compounding_feedback, execution, scanner
from tier0_sota.live import paper_farm as pf

pytestmark = pytest.mark.usefixtures("no_live_broker_access")

D = Decimal
_RISK_PY_SHA256 = "ad8071dcd4196c4c529c02107114ebfdda6692bc9d7c220031f1b19ea3e4d847"
_RTH_NOW = datetime(2026, 12, 9, 15, 30, 0, tzinfo=UTC)  # 10:30 EST (RTH)
_EST_EXCLUSION_NOW = datetime(2026, 12, 10, 0, 15, 0, tzinfo=UTC)  # 2026-12-09 19:15 EST
_EST_POST_EXCLUSION_NOW = datetime(2026, 12, 10, 1, 30, 0, tzinfo=UTC)  # 2026-12-09 20:30 EST


def _make_farm(
    tmp_path: Path,
    *,
    now: datetime = _RTH_NOW,
    rpm: int = 200,
) -> tuple[pf.PaperFarmCoordinator, dict[str, FaultInjectingAlpacaSim]]:
    clients = {
        acct: FaultInjectingAlpacaSim(start=now, equity="100000")
        for acct in pf.ALPACA_LANE_PROFILES
    }
    for sim in clients.values():
        sim.set_asset("NVDA", shortable=True, marginable=True)
        sim.set_asset("AAPL", shortable=True, marginable=True)
        sim.set_asset("MOD", shortable=True, marginable=True)
        sim.set_asset("META", shortable=True, marginable=True)
        sim.set_price("NVDA", "140.00")
        sim.set_price("AAPL", "220.00")
        sim.set_price("MOD", "150.00")
        sim.set_price("META", "580.00")
    farm = pf.PaperFarmCoordinator(
        tmp_path,
        alpaca_clients=clients,
        alpaca_rate_budget_max_rpm=rpm,
        auto_wire_ibkr_submitter=False,
    )
    return farm, clients


def _strong_leader_row(symbol: str = "NVDA", **overrides: Any) -> dict[str, Any]:
    row: dict[str, Any] = {
        **MOVER_ADMISSION_EVIDENCE,
        "symbol": symbol,
        "side": "BUY",
        "session": "RTH",
        "last_price": 140.0,
        "dollar_vol": 450_000_000.0,
        "spread_bps": 4.0,
        "daily_change_pct": 3.2,
        "tod_rvol": 3.4,
        "rvol_normalized": 3.4,
        "bar_vol_ratio": 3.1,
        "vol_buildup_ratio": 2.2,
        "natr_pct": 0.020,
        "extreme_mover_eligible": True,
        "is_flagship_liquid": True,
        "shortable": True,
        "easy_to_borrow": True,
        "borrow_source": "alpaca_paper_asset",
        "mtf_aligned_count": 5,
        "substantiated_count": 5,
        "daily_aligned": True,
        "mtf_summary": {
            "mtf_alignment_score": 92.0,
            "intervals_aligned_long": 5,
            "intervals_aligned_short": 0,
            "intervals_available_count": 5,
            "substantiated_count": 5,
        },
        "mtf_mega_trend": {
            "aligned": True,
            "aligned_intervals_count": 5,
            "substantiated_count": 5,
            "daily_aligned": True,
            "mega_trend_tier": "UNANIMOUS_5_OF_5_MEGA_TREND",
            "unanimous_five_of_five": True,
            "four_of_five_actionable": True,
        },
    }
    row.update(overrides)
    return row


def _write_quarantine_policy(manifest_dir: Path, symbol: str = "NVDA") -> dict[str, Any]:
    policy = {
        "schema_version": compounding_feedback.COMPOUNDING_FEEDBACK_SCHEMA,
        "generated_at_utc": _RTH_NOW.isoformat(),
        "symbol_rules": {
            symbol: {
                "symbol": symbol,
                "status": "QUARANTINED",
                "notional_multiplier": 0.0,
                "auto_leverage_allowed": False,
                "lane_overrides": {"ALPACA_PA1": "QUARANTINED", "ALPACA_LIVE1": "QUARANTINED"},
                "reasons": ["NET_NEGATIVE_BLEED_TEST"],
            }
        },
    }
    manifest_dir.mkdir(parents=True, exist_ok=True)
    (manifest_dir / compounding_feedback.COMPOUNDING_FEEDBACK_MANIFEST_FILENAME).write_text(
        json.dumps(policy), encoding="utf-8"
    )
    return policy


# ---------------------------------------------------------------------------
# 1. Observer PID preservation (root cause of EXTERNAL_FARM_ACTIVE)
# ---------------------------------------------------------------------------


def test_observer_write_status_preserves_live_writer_pid_and_runner_id(tmp_path: Path) -> None:
    farm, _ = _make_farm(tmp_path)
    pa1 = farm.lanes["ALPACA_PA1"]

    # Seed status as written by the live tier0-paper-farm-execution.service daemon.
    daemon_pid = 2_924_823
    daemon_runner = "paper-farm-2924823-live0001"
    daemon_hb = _RTH_NOW.isoformat()
    pa1.write_status(equity=100_000.0, session="RTH", observation=False)
    seeded = json.loads(pa1.status_path.read_text("utf-8")) | {
        "writer_pid": daemon_pid,
        "runner_id": daemon_runner,
        "heartbeat_utc": daemon_hb,
    }
    pa1.status_path.write_text(json.dumps(seeded), encoding="utf-8")

    # Transient --observe tick MUST preserve live writer_pid/runner_id/heartbeat_utc
    # and stamp last_observer_pid / last_observer_utc separately.
    obs_doc = pa1.write_status(equity=100_250.0, session="RTH", observation=True)
    assert obs_doc["writer_pid"] == daemon_pid
    assert obs_doc["runner_id"] == daemon_runner
    assert obs_doc["heartbeat_utc"] == daemon_hb
    assert obs_doc["last_observer_pid"] == os.getpid()
    assert isinstance(obs_doc["last_observer_utc"], str) and obs_doc["last_observer_utc"]
    assert obs_doc["equity"] == 100_250.0

    # Same invariant on IbkrPaperAdapter.write_status(observation=True).
    farm.ibkr.write_status(
        gateway_ready=True, equity=200_000.0, observation=False, now_utc=_RTH_NOW
    )
    ibkr_seeded = json.loads(farm.ibkr.status_path.read_text("utf-8")) | {
        "writer_pid": daemon_pid,
        "runner_id": daemon_runner,
    }
    farm.ibkr.status_path.write_text(json.dumps(ibkr_seeded), encoding="utf-8")
    ibkr_obs = farm.ibkr.write_status(
        gateway_ready=True, equity=200_500.0, observation=True, now_utc=_RTH_NOW
    )
    assert ibkr_obs["writer_pid"] == daemon_pid
    assert ibkr_obs["runner_id"] == daemon_runner
    assert ibkr_obs["last_observer_pid"] == os.getpid()
    assert ibkr_obs["last_observer_utc"] == _RTH_NOW.isoformat()

    # Non-observation daemon write updates writer_pid to current process and never self-locks.
    live_doc = pa1.write_status(equity=100_300.0, session="RTH", observation=False)
    assert live_doc["writer_pid"] == os.getpid()
    assert live_doc["runner_id"] == pf._PAPER_FARM_RUNNER_ID
    # Observer tick keeps the daemon's own PID so _has_live_external_farm_owner stays False.
    pa1.write_status(equity=100_350.0, session="RTH", observation=True)
    ext_active, ext_info = execution._has_live_external_farm_owner(farm, datetime.now(UTC))
    assert ext_active is False and ext_info is None


# ---------------------------------------------------------------------------
# 2. PAPER_NEVER_GATED feedback + Bug 9 D(ii) K2 -1.50% parity
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("history", "spikes"),
    [
        ({"n_ignition_events": 1, "n_reconcile_events": 10}, 1),
        ({"early_extreme_volume_events": 1, "climax_reverse_events": 10}, 1),
        ({"ignition_events": 0, "playback_event_count": 11}, 0),
        # As in the ranking, the total stands in for a missing number and is the upper limit.
        ({"playback_event_count": 11}, 11),
        ({"n_ignition_events": 35, "n_reconcile_events": 12, "playback_event_count": 2}, 2),
    ],
)
def test_an_order_without_a_rank_does_not_count_reversals_as_volume_spikes(
    tmp_path: Path, history: dict[str, int], spikes: int
) -> None:
    """Only the history of a scanned stock has both numbers. Its row has their total."""
    farm, _ = _make_farm(tmp_path)
    leader = _strong_leader_row("NVDA")
    edge = history | {"ignition_1r_hit_rate": 0.55, "ignition_stop_survival_rate": 0.8}
    (scanned,), _, _ = scanner.compute_first_hint_unusual_volume_movers(
        [leader], historical_edge_by_symbol={"NVDA": edge}
    )
    assert scanned["playback_event_count"] == history.get("playback_event_count", 11)
    assert "n_ignition_events" not in scanned
    row = leader | {k: scanned[k] for k in ("playback_event_count", "historical_context")}
    opportunity = pf.build_opportunity_from_mover_row(row)
    assert opportunity is not None
    assert opportunity.n_ignition_events == spikes

    def order(source: dict[str, Any]) -> tuple[int, str]:
        plan = farm.route_situations(source, {"NVDA": source}, macro_regime=1, session="RTH")
        assert isinstance(plan, pf.PaperLaneEntryPlan)
        assert plan.opportunity_leverage is not None
        return plan.qty, plan.opportunity_leverage.leverage_tier

    qty, tier = order(row)
    assert (qty, tier) == order(row | {"n_ignition_events": spikes})
    assert (tier == "SCARCE_OR_LOW_CONFIDENCE") is (spikes < 8)


@pytest.mark.parametrize("name", ["n_ignition_events", "playback_event_count"])
@pytest.mark.parametrize(
    ("in_row", "in_history", "spikes"), [(9, None, 9), (None, 9, 9), (9, 12, 9), (0, 12, 0)]
)
def test_a_count_in_the_row_of_a_stock_comes_before_its_history(
    name: str, in_row: int | None, in_history: int | None, spikes: int
) -> None:
    row = _strong_leader_row("NVDA") | {name: in_row, "historical_context": {name: in_history}}
    opportunity = pf.build_opportunity_from_mover_row(row)
    assert opportunity is not None
    assert opportunity.n_ignition_events == spikes


def test_paper_never_gated_feedback_quarantine_and_live_fail_closed(tmp_path: Path) -> None:
    _write_quarantine_policy(tmp_path, "NVDA")
    farm, _ = _make_farm(tmp_path)
    row = _strong_leader_row("NVDA")

    # PAPER quality classification does NOT demote quarantined flagship to TIER_3.
    qual_paper = pf.classify_symbol_liquidity_quality(
        row, manifest_dir=tmp_path, lane_account="ALPACA_PA1", environment="PAPER"
    )
    assert qual_paper["symbol_quality_tier"] == "TIER_1_MEGA_FLAGSHIP_LIQUID"
    assert qual_paper["compounding_feedback_status"] == "QUARANTINED"
    assert qual_paper["compounding_feedback_observational_would_block"] is True

    # LIVE quality classification still strictly demotes quarantined symbol to TIER_3.
    qual_live = pf.classify_symbol_liquidity_quality(
        row, manifest_dir=tmp_path, lane_account="ALPACA_LIVE1", environment="LIVE"
    )
    assert qual_live["symbol_quality_tier"] == "TIER_3_SMALL_CAP_OR_WIDE_SPREAD"
    assert "COMPOUNDING_BLEED_QUARANTINE" in qual_live["reasons"]

    # PAPER decisive evaluation admits & stamps observational telemetry without disarming.
    dec_paper = pf.evaluate_mtf_decisive_entry(
        row, manifest_dir=tmp_path, lane_account="ALPACA_PA1", environment="PAPER"
    )
    assert dec_paper["admitted"] is True
    assert dec_paper["compounding_feedback_status"] == "QUARANTINED"
    assert dec_paper["compounding_feedback_observational_would_block"] is True
    assert "COMPOUNDING_BLEED_QUARANTINE" not in dec_paper["disarm_reasons"]

    # LIVE decisive evaluation remains strictly blocked.
    dec_live = pf.evaluate_mtf_decisive_entry(
        row, manifest_dir=tmp_path, lane_account="ALPACA_LIVE1", environment="LIVE"
    )
    assert dec_live["admitted"] is False
    assert "COMPOUNDING_BLEED_QUARANTINE" in dec_live["disarm_reasons"]

    # PaperFarmCoordinator routing + submit_guarded_entry admit on PAPER and record observation.
    plan = farm.route_situations(row, {"NVDA": row}, macro_regime=1, session="RTH")
    assert isinstance(plan, pf.PaperLaneEntryPlan)
    assert plan.compounding_feedback_status == "QUARANTINED"
    assert plan.compounding_feedback_observational_would_block is True

    lane = farm.lanes[plan.account]
    receipt = lane.submit_guarded_entry(
        symbol="NVDA",
        side="LONG",
        ref_price=plan.ref_price,
        natr_pct=plan.natr_pct,
        session="RTH",
        origin=plan.origin,
        entry_plan=plan,
    )
    assert receipt is not None
    assert receipt["compounding_feedback_status"] == "QUARANTINED"
    assert receipt["compounding_feedback_observational_would_block"] is True
    assert lane.counters.get("compounding_bleed_quarantine_observations", 0) >= 1
    assert lane.counters.get("compounding_bleed_quarantine_blocks", 0) == 0

    # LIVE lane remains strictly fail-closed blocked on QUARANTINED.
    live_sz = pf.resolve_dynamic_confidence_sizing(
        dec_paper,
        environment="LIVE",
        lane_profile=pf.ALPACA_LIVE_LANE_PROFILES["ALPACA_LIVE1"],
        equity=D("200000"),
        manifest_dir=tmp_path,
        symbol="NVDA",
        lane_account="ALPACA_LIVE1",
    )
    assert live_sz["admitted"] is False
    assert "COMPOUNDING_BLEED_QUARANTINE" in live_sz["disarm_reasons"]


def test_bug9_dii_k2_record_only_parity_paper_vs_live(tmp_path: Path) -> None:
    farm, _ = _make_farm(tmp_path)
    pa2 = farm.lanes["ALPACA_PA2"]
    assert not pa2.breaker.update(realized_pnl=D("-1600"))
    assert pa2.breaker.tripped is True
    assert pa2.is_under_paper_breaker_override is True
    assert pa2.daily_breaker_allows_entry() is True

    # K2 cannot change the clean opportunity, sizing or arming on PAPER.
    sig = conviction.ConvictionSignalInput.model_validate(
        {
            "symbol": "NVDA",
            "as_of_ns": conviction.PREWALL_CUTOFF_UTC_NS,
            "entry_price": "140",
            "research_conviction_score": 95,
            "realized_vol_annual": "0.15",
            "target_vol_annual": "0.35",
            "archetype": "LONG_TERM_CONVICTION_LEADER",
        }
    )
    opp = conviction.evaluate_symbol_opportunity_confidence(
        conviction.SymbolPlaybackQualityInput.model_validate(
            {
                "symbol": "NVDA",
                "side": "LONG",
                "session": "RTH",
                "n_ignition_events": 30,
                "n_reconcile_events": 12,
                "ignition_1r_hit_rate": "0.70",
                "ignition_stop_survival_rate": "0.88",
                "reconcile_reversal_hit_rate": "0.72",
                "spread_bps": "4",
                "mtf_alignment_score": "92",
                "intervals_available_count": 5,
                "macro_regime": 1,
            }
        )
    )
    row = _strong_leader_row("NVDA")
    plan = pf.resolve_lane_entry_plan(
        {"ALPACA_PA2": pa2},
        symbol="NVDA",
        side="LONG",
        session="RTH",
        market_rows={"NVDA": row},
        conviction_stage="STAGE2_VOL_MARGIN",
        signal=sig,
        opportunity=opp,
        archetype="LONG_TERM_CONVICTION_LEADER",
    )
    assert plan is not None
    assert plan.opportunity_leverage is not None
    clean_farm, _ = _make_farm(tmp_path / "clean")
    clean = pf.resolve_lane_entry_plan(
        {"ALPACA_PA2": clean_farm.lanes["ALPACA_PA2"]},
        symbol="NVDA",
        side="LONG",
        session="RTH",
        market_rows={"NVDA": row},
        conviction_stage="STAGE2_VOL_MARGIN",
        signal=sig,
        opportunity=opp,
        archetype="LONG_TERM_CONVICTION_LEADER",
    )
    assert clean is not None and clean.opportunity_leverage == plan.opportunity_leverage
    assert clean.qty == plan.qty and clean.stop_price == plan.stop_price
    assert (
        "K2_SIZE_CLAMP"
        in plan.feedback_policy_tags()["compounding_feedback_policy_observation"]["breaches"]
    )
    receipt = pa2.submit_guarded_entry(
        symbol="NVDA",
        side="LONG",
        ref_price=plan.ref_price,
        natr_pct=plan.natr_pct,
        session="RTH",
        entry_plan=plan,
    )
    assert receipt is not None
    assert receipt["taken_under_paper_breaker_override"] is True

    # LIVE lane with K2 tripped stays strictly hard-blocked.
    live_lane = _live_lane(tmp_path / "live_k2")
    assert not live_lane.breaker.update(realized_pnl=D("-1600"))
    assert live_lane.is_under_paper_breaker_override is False
    assert live_lane.daily_breaker_allows_entry() is False


# ---------------------------------------------------------------------------
# 3. Multi-pool merge (no 15-entry starvation) + deterministic priority sort
# ---------------------------------------------------------------------------


def test_paper_scanner_rows_merges_all_pools_without_15_entry_starvation() -> None:
    entries = [
        {
            "symbol": f"E{i:02d}",
            "side": "BUY",
            "session": "RTH",
            "last_price": 50.0 + i,
            "dollar_vol": 20_000_000.0,
            "spread_bps": 12.0,
            "daily_change_pct": 1.5,
            "tod_rvol": 1.8,
            "extreme_mover_eligible": True,
        }
        for i in range(15)
    ]
    # Add MOD (feedback-quarantined strong mover) and MU (hard negative edge) into entries.
    entries[0] = {
        "symbol": "MOD",
        "side": "BUY",
        "session": "RTH",
        "last_price": 150.0,
        "dollar_vol": 4_320_000_000.0,
        "spread_bps": 1.6,
        "daily_change_pct": 23.01,
        "tod_rvol": 28.70,
        "extreme_mover_eligible": True,
    }
    entries[1] = {
        "symbol": "MU",
        "side": "BUY",
        "session": "RTH",
        "last_price": 98.0,
        "dollar_vol": 120_000_000.0,
        "spread_bps": 6.0,
        "daily_change_pct": 2.1,
        "tod_rvol": 2.4,
        "extreme_mover_eligible": True,
    }
    doc: dict[str, Any] = {
        "generated_at_utc": _RTH_NOW.isoformat(),
        "active_session": "RTH",
        "macro_regime": {"regime": 1, "vix_available": True, "stress_vix_level": 17.5},
        "entries": entries,
        "early_stage_ignition_movers": [
            {
                "symbol": "IGN1",
                "side": "BUY",
                "last_price": 24.5,
                "dollar_vol": 45_000_000.0,
                "spread_bps": 7.0,
                "daily_change_pct": 4.8,
                "tod_rvol": 6.2,
                "early_ignition_detected": True,
            }
        ],
        "first_hint_unusual_volume_movers": [
            {
                "symbol": "UV1",
                "side": "BUY",
                "last_price": 32.0,
                "dollar_vol": 60_000_000.0,
                "spread_bps": 6.0,
                "daily_change_pct": 2.4,
                "tod_rvol": 5.5,
                "first_hint_uv_ignition": True,
            }
        ],
        "mtf_50": [
            {
                "symbol": "MTF4",
                "side": "BUY",
                "last_price": 110.0,
                "dollar_vol": 210_000_000.0,
                "spread_bps": 4.0,
                "daily_change_pct": 2.8,
                "tod_rvol": 2.9,
                "four_of_five_actionable": True,
                "mtf_aligned_count": 4,
                "substantiated_count": 4,
                "daily_aligned": True,
            }
        ],
        "grand_market_ranking": {
            "schema_version": "tier0.grand-market-ranking.v1",
            "paper_only": True,
            "live_execution_enabled": False,
            "risk_kernel_sha256": _RISK_PY_SHA256,
            "top_candidates": [
                _strong_leader_row("NVDA", grand_rank=1),
            ],
            "tracks": {
                "mega_trend_mtf_unanimous": [
                    _strong_leader_row("SMCI", last_price=65.0, grand_rank=2),
                ],
            },
            "landscape_extreme_movers": [
                {
                    "symbol": "RKT1",
                    "side": "BUY",
                    "last_price": 18.0,
                    "dollar_vol": 35_000_000.0,
                    "spread_bps": 9.0,
                    "daily_change_pct": 9.5,
                    "tod_rvol": 11.0,
                    "early_momentum_rocket": True,
                }
            ],
            "lossless_high_liq_mid_large_caps": [
                _strong_leader_row("PLTR", last_price=72.0, grand_rank=3),
            ],
            "disarmed_candidates": [
                {
                    "symbol": "MOD",
                    "compounding_feedback_status": "QUARANTINED",
                    "disarm_reasons": ["COMPOUNDING_BLEED_QUARANTINE", "SCORE_BELOW_65"],
                },
                {
                    "symbol": "MU",
                    "disarm_reasons": ["NEGATIVE_PREWALL_EDGE"],
                },
            ],
        },
    }

    rows = pf._paper_scanner_rows(doc, {})
    # Zero 15-entry starvation: all 15 entries + 7 secondary pool symbols merged (22 total).
    assert len(rows) == 22
    for sym in ("IGN1", "UV1", "MTF4", "NVDA", "SMCI", "RKT1", "PLTR"):
        assert sym in rows
        assert rows[sym]["extreme_mover_eligible"] is True
        assert rows[sym]["potential_priority_score"] > 0

    # MOD (feedback quarantine + strong mover) stays eligible; MU (negative edge) stays disarmed.
    assert rows["MOD"]["extreme_mover_eligible"] is True
    assert rows["MOD"]["compounding_feedback_observational_would_block"] is True
    assert rows["MU"]["extreme_mover_eligible"] is False

    # Priority order: 5/5 mega-trend > 4/5 > ignition > disarmed MU at the end.
    ordered_syms = list(rows.keys())
    assert ordered_syms.index("NVDA") < ordered_syms.index("MTF4")
    assert ordered_syms.index("MTF4") < ordered_syms.index("IGN1")
    assert ordered_syms[-1] == "MU"

    # Unverified / non-paper grand_market_ranking still fails closed.
    bad_doc = dict(doc)
    bad_doc["grand_market_ranking"] = dict(doc["grand_market_ranking"], live_execution_enabled=True)
    with pytest.raises(PermissionError, match="grand_market_ranking"):
        pf._paper_scanner_rows(bad_doc, {})


# ---------------------------------------------------------------------------
# 4. Per-lane aggressiveness profiles, 4 modes, 4/5->5/5 ladder, RPM & IBKR overflow
# ---------------------------------------------------------------------------


def test_per_lane_aggressiveness_routing_mode2_ladder_rpm_and_lock(tmp_path: Path) -> None:
    farm, _ = _make_farm(tmp_path, rpm=200)

    # PA1: Mode 1 + Mode 3 + Mode 4A (CONSEC_BUYIN_WAVE).
    m1_row = _strong_leader_row(
        "AAPL",
        last_price=220.0,
        auto_buy_mode="PAPER_MODE1_EARLY_MOMENTUM",
        mtf_mega_trend={},
        mtf_aligned_count=3,
    )
    p1 = pf.resolve_lane_entry_plan(
        farm.lanes, symbol="AAPL", side="LONG", session="RTH", market_rows={"AAPL": m1_row}
    )
    assert p1 is not None
    assert (p1.account, p1.lane_id, p1.auto_buy_mode, p1.lane_aggressiveness_profile) == (
        "ALPACA_PA1",
        "L1_ORB_BURST",
        "PAPER_MODE1_EARLY_MOMENTUM",
        "PA1_AGGRESSIVE_EARLY_IGNITION",
    )

    m3_row = _strong_leader_row(
        "MOD",
        last_price=150.0,
        auto_buy_mode="PAPER_MODE3_MTF_EXTREME_EARLY",
        early_momentum_rocket=True,
    )
    p3 = pf.resolve_lane_entry_plan(
        farm.lanes, symbol="MOD", side="LONG", session="RTH", market_rows={"MOD": m3_row}
    )
    assert p3 is not None
    assert (p3.account, p3.auto_buy_mode, p3.lane_aggressiveness_profile) == (
        "ALPACA_PA1",
        "PAPER_MODE3_MTF_EXTREME_EARLY",
        "PA1_AGGRESSIVE_EARLY_IGNITION",
    )

    m4a_row = _strong_leader_row(
        "META",
        last_price=580.0,
        consec_buyin_bars=3,
        buy_vol_source="LEE_READY_QUOTE",
    )
    p4a = pf.resolve_lane_entry_plan(
        farm.lanes, symbol="META", side="LONG", session="RTH", market_rows={"META": m4a_row}
    )
    assert p4a is not None
    assert (
        p4a.account,
        p4a.auto_buy_mode,
        p4a.mode4_subpattern,
        p4a.lane_aggressiveness_profile,
        p4a.buy_vol_source,
        p4a.consec_buyin_bars,
    ) == (
        "ALPACA_PA1",
        "PAPER_MODE4_CONSEC_CONCESSION_VOL_BUYIN",
        "CONSEC_BUYIN_WAVE",
        "PA1_AGGRESSIVE_EARLY_IGNITION",
        "LEE_READY_QUOTE",
        3,
    )

    # PA2: Mode 2 liquid leader 4/5 (0.50x, 0 pyramid) -> 5/5 (1.00x).
    row_4of5 = _strong_leader_row(
        "NVDA",
        mtf_aligned_count=4,
        substantiated_count=4,
        four_of_five_actionable=True,
        mtf_mega_trend={
            "aligned": True,
            "aligned_intervals_count": 4,
            "substantiated_count": 4,
            "daily_aligned": True,
            "mega_trend_tier": "STRONG_4_OF_5_MEGA_TREND",
            "four_of_five_actionable": True,
        },
    )
    row_5of5 = _strong_leader_row("NVDA")
    p_4of5 = pf.resolve_lane_entry_plan(
        farm.lanes, symbol="NVDA", side="LONG", session="RTH", market_rows={"NVDA": row_4of5}
    )
    p_5of5 = pf.resolve_lane_entry_plan(
        farm.lanes, symbol="NVDA", side="LONG", session="RTH", market_rows={"NVDA": row_5of5}
    )
    assert p_4of5 is not None and p_5of5 is not None
    assert (
        p_4of5.account,
        p_4of5.lane_id,
        p_4of5.auto_buy_mode,
        p_4of5.lane_aggressiveness_profile,
    ) == (
        "ALPACA_PA2",
        "L2_STRUCTURAL_TREND",
        "PAPER_MODE2_META_TREND_LEADER",
        "PA2_BALANCED_META_TREND_LEVERAGE",
    )
    assert p_4of5.four_of_five_entry_scale == D("0.50")
    assert p_5of5.four_of_five_entry_scale == D("1")
    assert p_4of5.qty < p_5of5.qty

    # PA3: Mode 4B tight-NATR concession absorption (<= 1.5%) + ETB-only SHORT fail-closed.
    m4b_tight = _strong_leader_row(
        "AAPL",
        last_price=220.0,
        natr_pct=0.012,
        concession_absorption_buyin=True,
        buy_vol_source="LEE_READY_QUOTE",
    )
    p4b = pf.resolve_lane_entry_plan(
        farm.lanes, symbol="AAPL", side="LONG", session="RTH", market_rows={"AAPL": m4b_tight}
    )
    assert p4b is not None
    assert (
        p4b.account,
        p4b.lane_id,
        p4b.auto_buy_mode,
        p4b.mode4_subpattern,
        p4b.lane_aggressiveness_profile,
    ) == (
        "ALPACA_PA3",
        "L3_AVWAP_TIGHT_LOCK",
        "PAPER_MODE4_CONSEC_CONCESSION_VOL_BUYIN",
        "CONCESSION_ABSORPTION_BUYIN",
        "PA3_SURGICAL_CONCESSION_ABSORPTION",
    )

    # Non-ETB SHORT fails closed (None); tight-NATR ETB SHORT routes cleanly to PA3.
    non_etb = _strong_leader_row(
        "AAPL",
        last_price=220.0,
        natr_pct=0.012,
        easy_to_borrow=False,
        mtf_mega_trend={},
        mtf_aligned_count=3,
    )
    assert (
        pf.resolve_lane_entry_plan(
            farm.lanes, symbol="AAPL", side="SHORT", session="RTH", market_rows={"AAPL": non_etb}
        )
        is None
    )
    etb_short = _strong_leader_row(
        "AAPL",
        last_price=220.0,
        natr_pct=0.012,
        easy_to_borrow=True,
        mtf_mega_trend={},
        mtf_aligned_count=3,
    )
    p_short = pf.resolve_lane_entry_plan(
        farm.lanes, symbol="AAPL", side="SHORT", session="RTH", market_rows={"AAPL": etb_short}
    )
    assert p_short is not None and p_short.account == "ALPACA_PA3" and p_short.side == "SHORT"

    # CrossLaneSymbolLock blocks duplicate cross-lane symbol claims.
    assert farm.symbol_lock.try_claim("NVDA", "ALPACA_PA2") is True
    assert (
        pf.resolve_lane_entry_plan(
            farm.lanes,
            symbol="NVDA",
            side="LONG",
            session="RTH",
            market_rows={"NVDA": row_5of5},
            symbol_lock=farm.symbol_lock,
        )
        is None
    )
    farm.symbol_lock.release("NVDA", "ALPACA_PA2")

    # 200 RPM (180 active + 20 untouchable exit reserve): exhausting PA1 overflows to PA2 while
    # preserving all 20 PA1 exit-reserve slots.
    pa1 = farm.lanes["ALPACA_PA1"]
    assert pa1.rate_budget.max_rpm == 200
    assert pa1.rate_budget.exit_reserve_rpm == 20
    now_s = _RTH_NOW.timestamp()
    for _ in range(180):
        assert pa1.rate_budget.try_consume(now_s, is_exit=False) is True
    assert pa1.rate_budget.try_consume(now_s, is_exit=False) is False
    overflow_pa2 = pf.resolve_lane_entry_plan(
        farm.lanes,
        symbol="MOD",
        side="LONG",
        session="RTH",
        market_rows={"MOD": m3_row},
        now_s=now_s,
    )
    assert overflow_pa2 is not None and overflow_pa2.account == "ALPACA_PA2"
    # Exit reserve (20 RPM) remains untouchable on PA1.
    assert pa1.rate_budget.try_consume(now_s, is_exit=True) is True


def test_ibkr_overflow_strictly_gated_on_first_broker_exercise_qualified(tmp_path: Path) -> None:
    farm, _ = _make_farm(tmp_path, rpm=200)
    now_s = _RTH_NOW.timestamp()
    # Saturate all 3 Alpaca lanes (180 active slots each; 20 exit reserve intact).
    for lane in farm.lanes.values():
        for _ in range(180):
            assert lane.rate_budget.try_consume(now_s, is_exit=False) is True

    m3_row = _strong_leader_row(
        "MOD",
        last_price=150.0,
        auto_buy_mode="PAPER_MODE3_MTF_EXTREME_EARLY",
        early_momentum_rocket=True,
    )

    # IBKR gateway ready but first_broker_exercise_qualified=False -> REFUSED (fail-closed None).
    farm.ibkr.write_status(
        gateway_ready=True, equity=200_000.0, tcp_reachable=True, now_utc=_RTH_NOW
    )
    assert farm.ibkr.is_overflow_qualified(now_utc=_RTH_NOW) is False
    assert (
        pf.resolve_lane_entry_plan(
            farm.lanes,
            symbol="MOD",
            side="LONG",
            session="RTH",
            market_rows={"MOD": m3_row},
            ibkr=farm.ibkr,
            ibkr_ready=True,
            now_s=now_s,
        )
        is None
    )

    # Once first_broker_exercise_qualified & native_submitter_wired are True -> overflow admits.
    ibkr_doc = json.loads(farm.ibkr.status_path.read_text("utf-8")) | {
        "native_submitter_wired": True,
        "first_broker_exercise_qualified": True,
    }
    farm.ibkr.status_path.write_text(json.dumps(ibkr_doc), encoding="utf-8")
    assert farm.ibkr.is_overflow_qualified(now_utc=_RTH_NOW) is True
    ibkr_plan = pf.resolve_lane_entry_plan(
        farm.lanes,
        symbol="MOD",
        side="LONG",
        session="RTH",
        market_rows={"MOD": m3_row},
        ibkr=farm.ibkr,
        ibkr_ready=True,
        now_s=now_s,
    )
    assert ibkr_plan is not None
    assert (ibkr_plan.account, ibkr_plan.lane_aggressiveness_profile) == (
        pf.IBKR_PAPER_ACCOUNT,
        "IBKR_OVERFLOW_NATIVE_V2",
    )


# ---------------------------------------------------------------------------
# 5. Pre-submit deterministic ownership (`noesis-pmtf-*`) & provenance persistence
# ---------------------------------------------------------------------------


def test_pre_submit_deterministic_ownership_persisted_before_broker_submit(tmp_path: Path) -> None:
    farm, clients = _make_farm(tmp_path)
    bar_ts = "2026-12-09T15:30:15+00:00"
    expected_cid = (
        "noesis-pmtf-" + hashlib.sha256(f"NVDA:15s:{bar_ts}:LONG".encode()).hexdigest()[:24]
    )
    assert (
        pf.build_deterministic_paper_client_order_id("nvda", "15s", bar_ts, "long") == expected_cid
    )

    row = _strong_leader_row("NVDA", trigger_iv="15s", mtf_bar_close_utc=bar_ts)
    plan = pf.resolve_lane_entry_plan(
        farm.lanes, symbol="NVDA", side="LONG", session="RTH", market_rows={"NVDA": row}
    )
    assert plan is not None
    lane = farm.lanes[plan.account]
    sim = clients[plan.account]

    # Spy inside submit_order to prove paper_entry_decisions is persisted BEFORE broker submit.
    pre_submit_rows: list[tuple[Any, ...]] = []
    broker_submit_calls: list[str] = []
    orig_submit = sim.submit_order

    def _spy_submit(order_data: Any) -> Any:
        broker_submit_calls.append(str(order_data.client_order_id))
        with pf.open_bounded_duckdb(lane.duckdb_path, read_only=True) as conn:
            found = conn.execute(
                "SELECT client_order_id, auto_buy_mode, lane_aggressiveness_profile, "
                "parameter_provenance, observational_postwall_paper, excluded_from_fit "
                "FROM paper_entry_decisions WHERE client_order_id = ?",
                [order_data.client_order_id],
            ).fetchall()
            pre_submit_rows.extend(found)
        return orig_submit(order_data)

    sim.submit_order = _spy_submit  # type: ignore[assignment]
    receipt = lane.submit_guarded_entry(
        symbol="NVDA",
        side="LONG",
        ref_price=plan.ref_price,
        natr_pct=plan.natr_pct,
        session="RTH",
        origin=plan.origin,
        entry_plan=plan,
        trigger_iv="15s",
        mtf_bar_close_utc=bar_ts,
    )
    assert receipt is not None
    assert receipt["client_order_id"] == expected_cid
    assert receipt["parameter_provenance"] == "PROSPECTIVE_PAPER_UNFITTED_PRIOR"
    assert receipt["observational_postwall_paper"] is True
    assert receipt["excluded_from_fit"] is True
    assert pre_submit_rows == [
        (
            expected_cid,
            "PAPER_MODE2_META_TREND_LEADER",
            "PA2_BALANCED_META_TREND_LEVERAGE",
            "PROSPECTIVE_PAPER_UNFITTED_PRIOR",
            True,
            True,
        )
    ]

    # Re-submitting the identical deterministic bar deduplicates cleanly (zero duplicate submits).
    farm.symbol_lock.release("NVDA", plan.account)
    dup = lane.submit_guarded_entry(
        symbol="NVDA",
        side="LONG",
        ref_price=plan.ref_price,
        natr_pct=plan.natr_pct,
        session="RTH",
        origin=plan.origin,
        entry_plan=plan,
        trigger_iv="15s",
        mtf_bar_close_utc=bar_ts,
    )
    assert dup is None
    assert broker_submit_calls == [expected_cid]


# ---------------------------------------------------------------------------
# 6. 24/5 session hygiene, overnight short refusal, LIVE_EXECUTION_ENABLED=false & risk.py hash
# ---------------------------------------------------------------------------


def test_24x5_session_hygiene_exclusion_flag_overnight_short_and_live_refusal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    farm, _ = _make_farm(tmp_path)
    row = _strong_leader_row("NVDA", session="AFTER_HOURS")

    # 18:00-20:30 EST exclusion is LIVE-only: PAPER 24/5 and SIM never gated, no env coupling.
    monkeypatch.delenv("TIER0_PAPER_24X5_EXEMPT_EXCLUSION", raising=False)
    assert pf.is_in_est_exclusion_window(_EST_EXCLUSION_NOW) is True
    assert pf.is_in_est_exclusion_window(_EST_POST_EXCLUSION_NOW) is False
    for paper_env in ("PAPER", "SIM"):
        assert (
            pf.is_session_entry_blocked_by_exclusion_window(
                _EST_EXCLUSION_NOW, environment=paper_env
            )
            is False
        )
    assert (
        pf.is_session_entry_blocked_by_exclusion_window(_EST_EXCLUSION_NOW, environment="LIVE")
        is True
    )

    monkeypatch.setenv("TIER0_PAPER_24X5_EXEMPT_EXCLUSION", "true")
    assert (
        pf.is_session_entry_blocked_by_exclusion_window(_EST_EXCLUSION_NOW, environment="PAPER")
        is False
    )
    assert (
        pf.is_session_entry_blocked_by_exclusion_window(_EST_EXCLUSION_NOW, environment="LIVE")
        is True
    )
    exempt_plan = pf.resolve_lane_entry_plan(
        farm.lanes,
        symbol="NVDA",
        side="LONG",
        session="AFTER_HOURS",
        market_rows={"NVDA": row},
        now_s=_EST_EXCLUSION_NOW.timestamp(),
    )
    assert exempt_plan is not None and exempt_plan.paper_only is True

    # Zero overnight shorting on Alpaca paper lane.
    assert (
        farm.lanes["ALPACA_PA3"].submit_guarded_entry(
            symbol="NVDA",
            side="SHORT",
            ref_price=D("140.00"),
            session="OVERNIGHT",
            overnight_tradable=True,
        )
        is None
    )

    # LIVE_EXECUTION_ENABLED=true strictly refused fail-closed.
    monkeypatch.setenv("LIVE_EXECUTION_ENABLED", "true")
    with pytest.raises(PermissionError, match="paper_only=True"):
        pf.resolve_lane_entry_plan(
            farm.lanes, symbol="NVDA", side="LONG", session="RTH", market_rows={"NVDA": row}
        )

    # Immutable risk.py SHA-256 intact.
    risk_sha = hashlib.sha256(Path(risk.__file__).read_bytes()).hexdigest()
    assert risk_sha == _RISK_PY_SHA256


# ---------------------------------------------------------------------------
# 7. Gate-verifier P0 fail-closed guards (env default LIVE, borrow_status, LIVE exclusion)
# ---------------------------------------------------------------------------


def test_p0_feedback_env_fails_closed_to_live_when_omitted_or_conflicting(tmp_path: Path) -> None:
    _write_quarantine_policy(tmp_path, "NVDA")
    row = _strong_leader_row("NVDA")

    # Omitting both environment and lane_account MUST fail closed to LIVE (never open to PAPER).
    qual_default = pf.classify_symbol_liquidity_quality(row, manifest_dir=tmp_path)
    assert qual_default["symbol_quality_tier"] == "TIER_3_SMALL_CAP_OR_WIDE_SPREAD"
    assert "COMPOUNDING_BLEED_QUARANTINE" in qual_default["reasons"]

    dec_default = pf.evaluate_mtf_decisive_entry(row, manifest_dir=tmp_path)
    assert dec_default["admitted"] is False
    assert "COMPOUNDING_BLEED_QUARANTINE" in dec_default["disarm_reasons"]

    # LIVE always wins on conflict (e.g. environment="PAPER" + lane_account="ALPACA_LIVE1").
    dec_conflict = pf.evaluate_mtf_decisive_entry(
        row, manifest_dir=tmp_path, lane_account="ALPACA_LIVE1", environment="PAPER"
    )
    assert dec_conflict["admitted"] is False
    assert "COMPOUNDING_BLEED_QUARANTINE" in dec_conflict["disarm_reasons"]

    # Explicit PAPER lane_account or meta["environment"]="PAPER" stays record-only.
    dec_paper_lane = pf.evaluate_mtf_decisive_entry(
        row, manifest_dir=tmp_path, lane_account="ALPACA_PA2"
    )
    assert dec_paper_lane["admitted"] is True
    assert dec_paper_lane["compounding_feedback_observational_would_block"] is True


def test_p0_verified_etb_enforces_borrow_status_allowlist_fail_closed(tmp_path: Path) -> None:
    farm, _ = _make_farm(tmp_path)
    base_short = _strong_leader_row(
        "AAPL",
        last_price=220.0,
        natr_pct=0.012,
        shortable=True,
        easy_to_borrow=True,
        borrow_source="alpaca_paper_asset",
        mtf_mega_trend={},
        mtf_aligned_count=3,
    )
    for bad_bs in ("HARD_TO_BORROW", "UNKNOWN", "", "HTB", "   "):
        bad_row = base_short | {"borrow_status": bad_bs}
        assert pf._verified_etb(bad_row) is False
        assert (
            pf.resolve_lane_entry_plan(
                farm.lanes,
                symbol="AAPL",
                side="SHORT",
                session="RTH",
                market_rows={"AAPL": bad_row},
            )
            is None
        )

    for good_bs in ("ETB", "EASY_TO_BORROW", "easy_to_borrow"):
        good_row = base_short | {"borrow_status": good_bs}
        assert pf._verified_etb(good_row) is True
        plan = pf.resolve_lane_entry_plan(
            farm.lanes,
            symbol="AAPL",
            side="SHORT",
            session="RTH",
            market_rows={"AAPL": good_row},
        )
        assert plan is not None and plan.account == "ALPACA_PA3" and plan.side == "SHORT"


def test_p0_live_est_exclusion_is_helper_only_not_a_paper_farm_entry_gate() -> None:
    # 18:00-20:30 EST exclusion is an ops/release-level LIVE cutover rule exported as a helper;
    # paper_farm.py entry paths never call it (alpaca_sim OVERNIGHT clock sits at 20:00 EST).
    assert (
        pf.is_session_entry_blocked_by_exclusion_window(_EST_EXCLUSION_NOW, environment="LIVE")
        is True
    )
    assert (
        pf.is_session_entry_blocked_by_exclusion_window(_EST_POST_EXCLUSION_NOW, environment="LIVE")
        is False
    )
    assert (
        pf.is_session_entry_blocked_by_exclusion_window(_EST_EXCLUSION_NOW, environment="PAPER")
        is False
    )
    assert "is_session_entry_blocked_by_exclusion_window" in pf.__all__


# ---------------------------------------------------------------------------
# 7. PR #329 R3: P1-1 hard feedback holds, P1-2 lock rollback, P1-3 status flock
# ---------------------------------------------------------------------------


def _scanner_doc(movers: list[dict[str, Any]], disarmed: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "generated_at_utc": _RTH_NOW.isoformat(),
        "active_session": "RTH",
        "macro_regime": {"regime": 1, "vix_available": True, "stress_vix_level": 17.5},
        "entries": movers,
        "grand_market_ranking": {
            "schema_version": "tier0.grand-market-ranking.v1",
            "paper_only": True,
            "live_execution_enabled": False,
            "risk_kernel_sha256": _RISK_PY_SHA256,
            "top_candidates": [],
            "disarmed_candidates": disarmed,
        },
    }


def _strong_mover(symbol: str) -> dict[str, Any]:
    return {
        "symbol": symbol,
        "side": "BUY",
        "session": "RTH",
        "last_price": 150.0,
        "dollar_vol": 4_320_000_000.0,
        "spread_bps": 1.6,
        "daily_change_pct": 23.0,
        "tod_rvol": 28.7,
        "extreme_mover_eligible": True,
    }


def test_corrupt_policy_and_zero_notional_are_reported_on_paper(tmp_path: Path) -> None:
    row = _strong_leader_row("NVDA")
    base = pf.evaluate_mtf_decisive_entry(row, lane_account="ALPACA_PA1", environment="PAPER")
    assert base["admitted"] is True

    # Corrupt manifest on disk -> POLICY_CORRUPT_FAIL_CLOSED holds on PAPER and SIM.
    corrupt_dir = tmp_path / "corrupt"
    corrupt_dir.mkdir()
    (corrupt_dir / compounding_feedback.COMPOUNDING_FEEDBACK_MANIFEST_FILENAME).write_text(
        "{not json", encoding="utf-8"
    )
    for env in ("PAPER", "SIM"):
        dec = pf.evaluate_mtf_decisive_entry(
            row, manifest_dir=corrupt_dir, lane_account="ALPACA_PA1", environment=env
        )
        assert dec["admitted"] is (env == "PAPER")
        assert dec["compounding_feedback_status"] == "POLICY_CORRUPT_FAIL_CLOSED"

    # Preserve the observed reasons outside the PAPER admission fields.
    for hard in ("POLICY_CORRUPT_FAIL_CLOSED", "FEEDBACK_NOTIONAL_ZERO"):
        dec = pf.evaluate_mtf_decisive_entry(
            row | {"disarm_reasons": [hard]}, lane_account="ALPACA_PA1", environment="PAPER"
        )
        assert dec["admitted"] is True
        assert hard in dec["compounding_feedback_policy_observation"]["breaches"]
    dec_status = pf.evaluate_mtf_decisive_entry(
        row | {"compounding_feedback_status": "POLICY_CORRUPT_FAIL_CLOSED"},
        lane_account="ALPACA_PA1",
        environment="PAPER",
    )
    assert dec_status["admitted"] is True

    # Ordinary record-only quarantine stays admitted on PAPER.
    dec_q = pf.evaluate_mtf_decisive_entry(
        row | {"disarm_reasons": ["COMPOUNDING_BLEED_QUARANTINE"]},
        lane_account="ALPACA_PA1",
        environment="PAPER",
    )
    assert dec_q["admitted"] is True
    assert dec_q["compounding_feedback_observational_would_block"] is True

    # Pre-evaluated decision dict (no manifest_dir) in resolve_dynamic_confidence_sizing.
    def _size(**overrides: Any) -> dict[str, Any]:
        return pf.resolve_dynamic_confidence_sizing(
            base | overrides,
            environment="PAPER",
            lane_profile=pf.ALPACA_LANE_PROFILES["ALPACA_PA1"],
            equity=D("100000"),
        )

    corrupt_sz = _size(compounding_feedback_status="POLICY_CORRUPT_FAIL_CLOSED")
    assert corrupt_sz["admitted"] is True
    assert (
        "POLICY_CORRUPT_FAIL_CLOSED"
        in corrupt_sz["compounding_feedback_policy_observation"]["breaches"]
    )
    zero_status_sz = _size(compounding_feedback_status="FEEDBACK_NOTIONAL_ZERO")
    assert zero_status_sz["admitted"] is True
    zero_mult_sz = _size(compounding_feedback_status="NEUTRAL", compounding_notional_multiplier=0)
    assert zero_mult_sz["admitted"] is True
    assert (
        "FEEDBACK_NOTIONAL_ZERO"
        in zero_mult_sz["compounding_feedback_policy_observation"]["breaches"]
    )
    quarantined_sz = _size(
        compounding_feedback_status="QUARANTINED", compounding_notional_multiplier=1
    )
    assert quarantined_sz["admitted"] is True
    assert quarantined_sz["compounding_feedback_status"] == "QUARANTINED"

    # The PAPER-only merge keeps rows with feedback-only holds eligible.
    rows = pf._paper_scanner_rows(
        _scanner_doc(
            [_strong_mover(s) for s in ("CORR", "ZERO", "STAT", "QUAR")],
            [
                {"symbol": "CORR", "disarm_reasons": ["POLICY_CORRUPT_FAIL_CLOSED"]},
                {"symbol": "ZERO", "disarm_reasons": ["FEEDBACK_NOTIONAL_ZERO"]},
                {
                    "symbol": "STAT",
                    "compounding_feedback_status": "POLICY_CORRUPT_FAIL_CLOSED",
                    "disarm_reasons": ["SCORE_BELOW_65"],
                },
                {
                    "symbol": "QUAR",
                    "compounding_feedback_status": "QUARANTINED",
                    "disarm_reasons": ["COMPOUNDING_BLEED_QUARANTINE"],
                },
            ],
        ),
        {},
    )
    for sym in ("CORR", "ZERO", "STAT"):
        assert rows[sym]["extreme_mover_eligible"] is True
    assert rows["QUAR"]["extreme_mover_eligible"] is True
    assert rows["QUAR"]["compounding_feedback_observational_would_block"] is True


def _journal_row_count(lane: Any, cid: str) -> int:
    if not lane.duckdb_path.is_file():
        return 0
    with pf.open_bounded_duckdb(lane.duckdb_path, read_only=True) as conn:
        tables = {r[0] for r in conn.execute("SHOW TABLES").fetchall()}
        if "paper_entry_decisions" not in tables:
            return 0
        found = conn.execute(
            "SELECT count(*) FROM paper_entry_decisions WHERE client_order_id = ?", [cid]
        ).fetchone()
        return int(found[0]) if found else 0


def test_r3_p1_2_pre_submit_failures_never_leak_symbol_lock_or_orphan_rows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    farm, clients = _make_farm(tmp_path)
    bar_ts = "2026-12-09T15:30:15+00:00"
    cid = pf.build_deterministic_paper_client_order_id("NVDA", "15s", bar_ts, "LONG")
    row = _strong_leader_row("NVDA", trigger_iv="15s", mtf_bar_close_utc=bar_ts)
    plan = pf.resolve_lane_entry_plan(
        farm.lanes, symbol="NVDA", side="LONG", session="RTH", market_rows={"NVDA": row}
    )
    assert plan is not None
    lane = farm.lanes[plan.account]
    sim = clients[plan.account]
    submits: list[str] = []
    orig_submit = sim.submit_order

    def _spy_submit(order_data: Any) -> Any:
        submits.append(str(order_data.client_order_id))
        return orig_submit(order_data)

    sim.submit_order = _spy_submit  # type: ignore[assignment]
    kw: dict[str, Any] = {
        "symbol": "NVDA",
        "side": "LONG",
        "ref_price": plan.ref_price,
        "natr_pct": plan.natr_pct,
        "session": "RTH",
        "origin": plan.origin,
        "entry_plan": plan,
        "trigger_iv": "15s",
        "mtf_bar_close_utc": bar_ts,
    }

    with pytest.raises(ValueError, match="symbol"):
        lane.submit_guarded_entry(symbol="   ", side="LONG", ref_price=D("140"), session="RTH")
    with pytest.raises(ValueError, match="now_s"):
        lane.submit_guarded_entry(**kw, now_s=float("nan"))
    bad_prios: tuple[Any, ...] = (D("NaN"), float("inf"), "not-a-score")
    for bad_prio in bad_prios:
        with pytest.raises(ValueError):
            lane.submit_guarded_entry(**kw, potential_priority_score=bad_prio)
    assert farm.symbol_lock.snapshot() == {}
    assert _journal_row_count(lane, cid) == 0

    # Pre-flight broker refusal (before trading_client.submit_order): claim + row rolled back.
    def _refuse(*_a: Any, **_k: Any) -> None:
        raise PermissionError("pre-flight refusal")

    monkeypatch.setattr(lane, "_authorize_broker_mutation", _refuse)
    with pytest.raises(PermissionError, match="pre-flight"):
        lane.submit_guarded_entry(**kw)
    monkeypatch.undo()
    assert farm.symbol_lock.snapshot() == {}
    assert _journal_row_count(lane, cid) == 0
    assert submits == []

    # Interleaved writer committed the same deterministic id first: idempotent None, no
    # ConstraintException, zero leaked claims, zero broker submits.
    with pf.open_bounded_duckdb(lane.duckdb_path) as conn:
        pf._ensure_entry_decisions_table(conn)
        conn.execute(
            "INSERT INTO paper_entry_decisions (client_order_id, symbol) VALUES (?, ?)",
            [cid, "NVDA"],
        )
    assert lane.submit_guarded_entry(**kw) is None
    assert farm.symbol_lock.snapshot() == {}
    assert _journal_row_count(lane, cid) == 1
    assert submits == []


def test_r3_p1_2_ambiguous_submit_failure_keeps_claim_for_reconcile(tmp_path: Path) -> None:
    farm, clients = _make_farm(tmp_path)
    bar_ts = "2026-12-09T15:31:00+00:00"
    cid = pf.build_deterministic_paper_client_order_id("NVDA", "1m", bar_ts, "LONG")
    row = _strong_leader_row("NVDA", mtf_bar_close_utc=bar_ts)
    plan = pf.resolve_lane_entry_plan(
        farm.lanes, symbol="NVDA", side="LONG", session="RTH", market_rows={"NVDA": row}
    )
    assert plan is not None
    lane = farm.lanes[plan.account]

    def _timeout(order_data: Any) -> Any:
        raise TimeoutError(f"broker timeout after send: {order_data.client_order_id}")

    clients[plan.account].submit_order = _timeout  # type: ignore[assignment]
    with pytest.raises(TimeoutError):
        lane.submit_guarded_entry(
            symbol="NVDA",
            side="LONG",
            ref_price=plan.ref_price,
            natr_pct=plan.natr_pct,
            session="RTH",
            origin=plan.origin,
            entry_plan=plan,
            mtf_bar_close_utc=bar_ts,
        )
    # submit_order ran: the broker may hold the order, so the claim and journal row stay.
    assert farm.symbol_lock.snapshot() == {"NVDA": plan.account}
    assert _journal_row_count(lane, cid) == 1


def test_r3_p1_2_concurrent_deterministic_journal_insert_is_atomic(tmp_path: Path) -> None:
    farm, _ = _make_farm(tmp_path)
    lane = farm.lanes["ALPACA_PA2"]
    cid = pf.build_deterministic_paper_client_order_id(
        "NVDA", "1m", "2026-12-09T15:32:00+00:00", "LONG"
    )
    with pf.open_bounded_duckdb(lane.duckdb_path) as conn:
        pf._ensure_entry_decisions_table(conn)
    sql = "INSERT INTO paper_entry_decisions (client_order_id, symbol) VALUES (?, ?)"
    n = 8
    barrier = threading.Barrier(n)
    results: list[bool] = []
    errors: list[BaseException] = []
    guard = threading.Lock()

    def _worker() -> None:
        barrier.wait()
        try:
            res = lane._journal_entry_decision(cid, sql, (cid, "NVDA"))
        except BaseException as exc:  # noqa: BLE001 - surfaced via assertion below
            with guard:
                errors.append(exc)
            return
        with guard:
            results.append(res)

    threads = [threading.Thread(target=_worker) for _ in range(n)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert errors == []
    assert sorted(results) == [False] * (n - 1) + [True]
    assert _journal_row_count(lane, cid) == 1


def test_r3_p1_3_ibkr_observer_preserves_submitter_telemetry(tmp_path: Path) -> None:
    farm, _ = _make_farm(tmp_path)
    ibkr = farm.ibkr
    assert ibkr.submitter is None
    ibkr.write_status(gateway_ready=True, equity=200_000.0, observation=False, now_utc=_RTH_NOW)
    seeded = json.loads(ibkr.status_path.read_text("utf-8")) | {
        "native_submitter_wired": True,
        "first_broker_exercise_qualified": True,
        "worker_active": True,
        "worker_client_id": 7,
        "unprotected_shares_count": 0,
    }
    ibkr.status_path.write_text(json.dumps(seeded), encoding="utf-8")
    assert ibkr.is_overflow_qualified(now_utc=_RTH_NOW) is True

    obs = ibkr.write_status(gateway_ready=True, equity=None, observation=True, now_utc=_RTH_NOW)
    persisted = json.loads(ibkr.status_path.read_text("utf-8"))
    for doc in (obs, persisted):
        assert doc["native_submitter_wired"] is True
        assert doc["first_broker_exercise_qualified"] is True
        assert doc["worker_active"] is True
        assert doc["worker_client_id"] == 7
    assert ibkr.is_overflow_qualified(now_utc=_RTH_NOW) is True
    assert ibkr.status_path.with_name(f"{ibkr.status_path.name}.lock").is_file()


def test_r3_p1_3_concurrent_status_writes_never_revert_newer_fields(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    daemon_farm, _ = _make_farm(tmp_path)
    observer_farm, _ = _make_farm(tmp_path)
    orig_write = pf._atomic_write_json

    def _slow_write(path: Path, payload: dict[str, Any]) -> None:
        time.sleep(0.002)  # widen the read -> write window so an unlocked RMW would revert
        orig_write(path, payload)

    monkeypatch.setattr(pf, "_atomic_write_json", _slow_write)
    n = 25

    def _run(daemon_tick: Any, observer_tick: Any) -> None:
        done = threading.Event()
        errors: list[BaseException] = []

        def _daemon() -> None:
            try:
                for i in range(1, n + 1):
                    daemon_tick(i)
            except BaseException as exc:  # noqa: BLE001
                errors.append(exc)
            finally:
                done.set()

        def _observer() -> None:
            try:
                extra = 0
                while extra < 5:
                    observer_tick()
                    if done.is_set():
                        extra += 1
            except BaseException as exc:  # noqa: BLE001
                errors.append(exc)

        threads = [threading.Thread(target=_daemon), threading.Thread(target=_observer)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert errors == []

    # Alpaca: daemon owns heartbeat / orders_submitted / open_positions_count.
    daemon_pa1 = daemon_farm.lanes["ALPACA_PA1"]
    observer_pa1 = observer_farm.lanes["ALPACA_PA1"]
    last_alpaca: dict[str, Any] = {}

    def _alpaca_daemon(i: int) -> None:
        daemon_pa1.counters["orders_submitted"] = i
        last_alpaca.update(daemon_pa1.write_status(open_positions_count=i, observation=False))

    _run(_alpaca_daemon, lambda: observer_pa1.write_status(observation=True))
    final = json.loads(daemon_pa1.status_path.read_text("utf-8"))
    assert final["orders_submitted"] == n
    assert final["open_positions_count"] == n
    assert final["heartbeat_utc"] == last_alpaca["heartbeat_utc"]

    # IBKR: same invariant for orders_submitted under overlapping observer ticks.
    daemon_ibkr = daemon_farm.ibkr
    observer_ibkr = observer_farm.ibkr

    def _ibkr_daemon(i: int) -> None:
        daemon_ibkr.counters["orders_submitted"] = i
        daemon_ibkr.write_status(gateway_ready=True, equity=200_000.0, observation=False)

    _run(
        _ibkr_daemon,
        lambda: observer_ibkr.write_status(gateway_ready=True, equity=None, observation=True),
    )
    final_ibkr = json.loads(daemon_ibkr.status_path.read_text("utf-8"))
    assert final_ibkr["orders_submitted"] == n
    assert final_ibkr["equity"] == 200_000.0
