"""Tests for H114 prereg, Wave-2 SimulationModules, calibrated fast-sell, re-entry & dry-run."""

from __future__ import annotations

import json
import sys
from datetime import date, datetime
from datetime import time as dt_time
from decimal import Decimal
from pathlib import Path
from zoneinfo import ZoneInfo

import polars as pl
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts import run_h112_prewall_study as h112  # noqa: E402
from scripts import run_h114_prewall_study as h114  # noqa: E402
from scripts.run_sim_backtest_tearsheet_suite import (  # noqa: E402
    populate_nautilus_parquet_catalog,
)

from tier0_sota import discovery as disc  # noqa: E402
from tier0_sota import risk as rk  # noqa: E402

ET_TZ = ZoneInfo("America/New_York")


def test_h114_prereg_contract_and_fail_closed_guards(tmp_path: Path) -> None:
    """Locked H114 prereg enforces <=6 arms, K: 1764->1770, paper-only & pre-wall cutoff."""
    doc, sha = h114.load_h114_preregistration()
    assert len(sha) == 64
    assert doc["prewall_cutoff_iso"] == "2026-10-15"
    assert doc["paper_only"] is True
    assert doc["live_execution_enabled"] is False
    arms = doc["candidate_arms"]
    assert len(arms) == 6
    assert sum(1 for a in arms if not a["auto_reverse"]) == 3
    assert sum(1 for a in arms if a["auto_reverse"]) == 3
    assert all(a["use_sim_modules"] is True for a in arms)
    assert all(a["use_calibrated_min_trailing"] is True for a in arms)
    assert all(a["min_reentry_lock_tier"] == 2 for a in arms if a["auto_reverse"])
    assert doc["trial_accounting"]["prior_ledger_cumulative_k_base"] == 1764
    assert doc["trial_accounting"]["cumulative_trials_total_floor"] == 1770
    assert doc["trial_accounting"]["hlz_t_hurdle_floor"] >= 4.8078

    # Over-cap arms (>6) must fail closed.
    bad_arms = dict(doc)
    bad_arms["candidate_arms"] = [*arms, dict(arms[0], arm_id="H114_A07")]
    bad_path = tmp_path / "bad_h114_arms.json"
    bad_path.write_text(json.dumps(bad_arms), encoding="utf-8")
    with pytest.raises(ValueError, match="1..6"):
        h114.load_h114_preregistration(bad_path)

    # Post-wall cutoff must fail closed.
    bad_cutoff = dict(doc)
    bad_cutoff["prewall_cutoff_iso"] = "2026-10-16"
    bad_cutoff_path = tmp_path / "bad_h114_cutoff.json"
    bad_cutoff_path.write_text(json.dumps(bad_cutoff), encoding="utf-8")
    with pytest.raises(disc.PreWallViolationError):
        h114.load_h114_preregistration(bad_cutoff_path)


def test_h114_causal_per_symbol_min_trailing_enforces_pit_and_bounds() -> None:
    """Tuning-only per-symbol min trailing stays <= MAX_STOP_LOSS_PCT & rejects post-wall rows."""
    df = h112._build_h112_dry_run_panel("2025-05-01", 30, 114)
    trail_map, arch_map, summary = h114.calibrate_causal_per_symbol_min_trailing(df)
    assert summary["strictly_causal_tuning_only"] is True
    assert summary["symbols_calibrated"] >= 4
    assert set(trail_map) == set(arch_map)
    for sym, trail in trail_map.items():
        assert Decimal("0") < trail <= rk.MAX_STOP_LOSS_PCT, sym

    post_df = df.with_columns(pl.lit("2026-10-16").alias("trade_date"))
    with pytest.raises(disc.PreWallViolationError):
        h114.calibrate_causal_per_symbol_min_trailing(post_df)


def test_h114_backtest_node_wires_sim_modules_fast_sell_and_profit_lock_reentry(
    tmp_path: Path,
) -> None:
    """Native Wave-2 BacktestNode runs 4 SimulationModules, fast-sell exits & lock-tier re-entry."""
    day0 = date(2025, 6, 10)
    t0_ns = int(datetime.combine(day0, dt_time(9, 30), tzinfo=ET_TZ).timestamp() * 1e9)
    step = 60_000_000_000

    # Trajectory A: LONG entry -> rallies +4.5% (tier>=2) -> sharp non-noise pullback triggers
    # fast_sell_exits >= 1, then +1 signal >= 60s later is admitted (auto_reentries_total >= 1).
    closes_fast = [
        100.0,
        100.0,
        100.0,
        100.0,
        100.0,
        100.0,
        100.1,  # 09:35 +1 entry
        101.8,
        103.5,
        104.8,  # +4.7% -> locks tier >= 2 profit lock
        103.8,  # -0.95% pullback from 104.8 >= calibrated 0.40% -> fast_sell_exits!
        103.9,
        104.0,
        104.2,
        104.4,  # >= 60s later +1 re-entry attempt -> ADMITTED!
        104.6,
        104.8,
        105.0,
        105.1,
        105.2,
    ]
    rows_fast = [
        {
            "symbol": "NVDA",
            "t_ns": t0_ns + i * step,
            "o": c - 0.08,
            "h": c + 0.15,
            "l": c - 0.15,
            "c": c,
            "v": 80_000.0,
        }
        for i, c in enumerate(closes_fast)
    ]
    cat_fast = tmp_path / "cat_fast"
    populate_nautilus_parquet_catalog(
        pl.DataFrame(rows_fast), cat_fast, clear_existing=True, verify_round_trip=False
    )
    arm = {
        "arm_id": "H114_A05",
        "rth_entry_mode": "COLLARED_LIMIT_OTO",
        "emulate_oto_stop": False,
        "r_lock_preset": "breathing_compound",
        "enable_half_r_micro_lock": False,
        "min_trail_floor_mult": "1.5",
        "enable_non_noise_fast_sell": True,
        "use_calibrated_min_trailing": True,
        "use_sim_modules": True,
    }
    rep_fast = h114.run_h114_backtest_node(
        cat_fast,
        symbols=["NVDA"],
        benchmark_symbols=(),
        signals_by_symbol={
            "NVDA": {
                t0_ns + 5 * step + step: 1,
                t0_ns + 14 * step + step: 1,
                t0_ns + 18 * step + step: 0,
            }
        },
        arm=arm,
        cost_bps_per_side=Decimal("4.0"),
        auto_reverse=True,
        auto_reentry=True,
        min_reentry_lock_tier=2,
        reentry_cooldown_secs=60,
        enable_non_noise_fast_sell=True,
        per_symbol_min_trailing_pct={"NVDA": Decimal("0.0040")},
        per_symbol_archetype={"NVDA": "PREMARKET_EARLY_IGNITION"},
    )
    assert rep_fast["risk_engine_bypass"] is False
    assert rep_fast["unprotected_shares_count"] == 0
    assert rep_fast["calibrated_min_trailing_symbols_applied"] == 1
    assert rep_fast["fast_sell_exits_total"] >= 1
    assert rep_fast["auto_reentries_total"] >= 1
    fid = rep_fast["venue_fidelity"]
    assert fid["bar_adaptive_high_low_ordering"] is True
    assert fid["liquidity_consumption"] is True
    assert fid["fill_model_class"] == "UsEquitiesMicrostructureFillModel"
    assert set(rep_fast["sim_modules_diagnostics"]["active_modules"]) == {
        "PitCorporateActionsModule",
        "RegShoRule201SsrModule",
        "LuldHaltReopenModule",
        "ShortBorrowCtbRecallModule",
    }

    # Trajectory B: LONG entry -> drops -3% (stopped out at LOSS, tier=0) -> +1 re-entry blocked!
    closes_lose = [
        100.0,
        100.0,
        100.0,
        100.0,
        100.0,
        100.0,
        100.1,
        99.4,
        98.4,
        97.0,
        98.0,
        98.5,
        99.0,
        99.5,
        100.0,
        100.2,
        100.4,
        100.6,
        100.8,
        101.0,
    ]
    rows_lose = [
        {
            "symbol": "NVDA",
            "t_ns": t0_ns + i * step,
            "o": c - 0.1,
            "h": c + 0.25,
            "l": c - 0.25,
            "c": c,
            "v": 80_000.0,
        }
        for i, c in enumerate(closes_lose)
    ]
    cat_lose = tmp_path / "cat_lose"
    populate_nautilus_parquet_catalog(
        pl.DataFrame(rows_lose), cat_lose, clear_existing=True, verify_round_trip=False
    )
    rep_lose = h114.run_h114_backtest_node(
        cat_lose,
        symbols=["NVDA"],
        benchmark_symbols=(),
        signals_by_symbol={
            "NVDA": {
                t0_ns + 5 * step + step: 1,
                t0_ns + 14 * step + step: 1,
                t0_ns + 18 * step + step: 0,
            }
        },
        arm=arm,
        cost_bps_per_side=Decimal("4.0"),
        auto_reverse=True,
        auto_reentry=True,
        min_reentry_lock_tier=2,
        reentry_cooldown_secs=60,
        enable_non_noise_fast_sell=True,
        per_symbol_min_trailing_pct={"NVDA": Decimal("0.0040")},
    )
    assert rep_lose["unprotected_shares_count"] == 0
    assert rep_lose["auto_reentries_total"] == 0
    assert rep_lose["reentry_loser_blocks_total"] >= 1


def test_h114_study_dry_run_and_no_ledger_mutation(tmp_path: Path) -> None:
    """--dry-run runs full H114 Wave-2 pipeline without mutating real ledger/MLflow."""
    out_dossier = tmp_path / "h114_dry.json"
    fake_ledger = tmp_path / "ledger.jsonl"
    dossier = h114.run_h114_study(
        output_path=out_dossier,
        prereg_snapshot_path=tmp_path / "prereg_snap.json",
        h111_dossier_path=tmp_path / "missing_h111.json",
        h112_dossier_path=tmp_path / "missing_h112.json",
        h113_dossier_path=tmp_path / "missing_h113.json",
        calibration_db_path=tmp_path / "missing_cal.duckdb",
        ledger_path=fake_ledger,
        tearsheet_dir=tmp_path / "ts",
        enable_mlflow=False,
        write_ledger=True,
        dry_run=True,
    )
    assert out_dossier.is_file()
    assert not fake_ledger.exists()
    assert dossier["dry_run"] is True
    assert dossier["paper_only"] is True
    assert dossier["live_execution_enabled"] is False
    assert dossier["trial_accounting"]["h114_arms_evaluated"] == 6
    assert dossier["trial_accounting"]["cumulative_trials_total"] == 1770
    assert dossier["trial_accounting"]["ledger_appended"] is False
    assert dossier["unprotected_shares_count"] == 0
    assert dossier["causal_per_symbol_min_trailing"]["strictly_causal_tuning_only"] is True
    assert set(dossier["holdout_six_gate"].keys()) == {
        "LONG",
        "SHORT",
        "COMBINED",
        "COMBINED_AUTOREVERSE",
    }
    assert "fast_sell_exits" in dossier
    assert "sim_modules_diagnostics" in dossier
    assert "h111_to_h114_comparison" in dossier
