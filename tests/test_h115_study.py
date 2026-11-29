"""Tests for H115 prereg, SSR uptick repricing, EOD short guard, decoupled arms & dry-run."""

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

from scripts import run_h115_prewall_study as h115  # noqa: E402
from scripts.run_sim_backtest_tearsheet_suite import (  # noqa: E402
    populate_nautilus_parquet_catalog,
)

from tier0_sota import discovery as disc  # noqa: E402

ET_TZ = ZoneInfo("America/New_York")


def test_h115_prereg_contract_and_fail_closed_guards(tmp_path: Path) -> None:
    """Locked H115 prereg enforces 6 LONG + 6 SHORT decoupled arms, K: 1770->1782 & PIT."""
    doc, sha = h115.load_h115_preregistration()
    assert len(sha) == 64
    assert doc["prewall_cutoff_iso"] == "2026-10-15"
    assert doc["paper_only"] is True
    assert doc["live_execution_enabled"] is False
    long_arms = doc["long_candidate_arms"]
    short_arms = doc["short_candidate_arms"]
    assert len(long_arms) == 6
    assert len(short_arms) == 6
    assert all(a["use_sim_modules"] is True for a in (*long_arms, *short_arms))
    assert all(a["r_lock_preset"] == "breathing_compound" for a in (*long_arms, *short_arms))
    assert any(a["short_routing"] == "INVERSE_ETF_BEAR_ROUTING" for a in short_arms)
    assert any(a["eod_flatten_shorts"] is True for a in short_arms)
    assert doc["trial_accounting"]["prior_ledger_cumulative_k_base"] == 1770
    assert doc["trial_accounting"]["cumulative_trials_total_floor"] == 1782
    assert doc["trial_accounting"]["hlz_t_hurdle_floor"] >= 4.8085

    # Over-cap LONG arms (>6) must fail closed.
    bad_arms = dict(doc)
    bad_arms["long_candidate_arms"] = [*long_arms, dict(long_arms[0], arm_id="H115_L07")]
    bad_path = tmp_path / "bad_h115_arms.json"
    bad_path.write_text(json.dumps(bad_arms), encoding="utf-8")
    with pytest.raises(ValueError, match="1..6"):
        h115.load_h115_preregistration(bad_path)

    # Post-wall cutoff must fail closed.
    bad_cutoff = dict(doc)
    bad_cutoff["prewall_cutoff_iso"] = "2026-10-16"
    bad_cutoff_path = tmp_path / "bad_h115_cutoff.json"
    bad_cutoff_path.write_text(json.dumps(bad_cutoff), encoding="utf-8")
    with pytest.raises(disc.PreWallViolationError):
        h115.load_h115_preregistration(bad_cutoff_path)


def test_h115_ssr_uptick_repricing_and_eod_short_guard_in_backtest_node(tmp_path: Path) -> None:
    """COLLARED_LIMIT_OTO under SSR reprices +1 tick (0 rejections) & EOD flattens shorts."""
    day0 = date(2025, 6, 10)
    day1 = date(2025, 6, 11)
    step = 60_000_000_000

    # Day 0: 09:30 opens at $100 -> 10:00 drops -11% to $89 (triggers SSR) -> stays ~$89.20
    # until 15:56 ET; Day 1 gaps up to $105 (overnight short squeeze avoided by EOD guard!).
    t_d0_start = int(datetime.combine(day0, dt_time(9, 30), tzinfo=ET_TZ).timestamp() * 1e9)
    rows: list[dict[str, float | int | str]] = []
    # 09:30..09:35 at $100, then drop to $89.00 at 09:36, then drift around $89.20..$89.50
    for idx in range(25):
        ts = t_d0_start + idx * step
        c = 100.0 if idx == 0 else (89.0 if idx == 1 else 89.20)
        lo = 99.8 if idx == 0 else (88.5 if idx == 1 else 89.05)
        hi = 100.2 if idx == 0 else (90.0 if idx == 1 else 89.35)
        rows.append({"symbol": "AMD", "t_ns": ts, "o": c, "h": hi, "l": lo, "c": c, "v": 60_000.0})

    # Add 15:54..15:58 bars on Day 0 where EOD guard flattens the open short
    t_eod_start = int(datetime.combine(day0, dt_time(15, 54), tzinfo=ET_TZ).timestamp() * 1e9)
    for idx in range(5):
        ts = t_eod_start + idx * step
        rows.append(
            {
                "symbol": "AMD",
                "t_ns": ts,
                "o": 89.10,
                "h": 89.25,
                "l": 89.00,
                "c": 89.10,
                "v": 60_000.0,
            }
        )

    # Day 1 09:30 gaps up to $105 (would be a -17.8% overnight short squeeze if not EOD-flattened)
    t_d1_start = int(datetime.combine(day1, dt_time(9, 30), tzinfo=ET_TZ).timestamp() * 1e9)
    for idx in range(5):
        ts = t_d1_start + idx * step
        rows.append(
            {
                "symbol": "AMD",
                "t_ns": ts,
                "o": 105.0,
                "h": 105.5,
                "l": 104.8,
                "c": 105.0,
                "v": 60_000.0,
            }
        )

    cat_dir = tmp_path / "cat_ssr_eod"
    populate_nautilus_parquet_catalog(
        pl.DataFrame(rows), cat_dir, clear_existing=True, verify_round_trip=False
    )
    arm = {
        "arm_id": "H115_S02",
        "rth_entry_mode": "COLLARED_LIMIT_OTO",
        "emulate_oto_stop": False,
        "r_lock_preset": "breathing_compound",
        "enable_half_r_micro_lock": False,
        "min_trail_floor_mult": "1.5",
        "enable_non_noise_fast_sell": False,
        "use_calibrated_min_trailing": False,
        "use_sim_modules": True,
        "reprice_aggressive_limits": True,
        "eod_flatten_shorts": True,
    }
    # Note: prior_close_by_symbol isn't hardcoded here because day0 bar 0 is $100 and day0/day1
    # triggers when prior day close is set; test explicit bar-1 drop vs day0's bar-0?
    # Wait: RegShoRule201SsrModule updates _prior_close on session date rollover, so let's add a
    # Day -1 close bar at $100 so Day 0 has prior_close=$100 automatically!
    day_prev = date(2025, 6, 9)
    t_prev = int(datetime.combine(day_prev, dt_time(15, 59), tzinfo=ET_TZ).timestamp() * 1e9)
    rows_with_prev = [
        {
            "symbol": "AMD",
            "t_ns": t_prev,
            "o": 100.0,
            "h": 100.2,
            "l": 99.8,
            "c": 100.0,
            "v": 60_000.0,
        },
        *rows,
    ]
    populate_nautilus_parquet_catalog(
        pl.DataFrame(rows_with_prev), cat_dir, clear_existing=True, verify_round_trip=False
    )

    entry_ts = t_d0_start + 3 * step  # 09:33 ET, after 09:31 SSR trigger (-11.5%)
    rep = h115.run_h115_backtest_node(
        cat_dir,
        symbols=["AMD"],
        benchmark_symbols=(),
        signals_by_symbol={"AMD": {entry_ts: -1}},
        arm=arm,
        cost_bps_per_side=Decimal("4.0"),
        auto_reverse=False,
        auto_reentry=False,
        eod_flatten_shorts=True,
        reprice_aggressive_limits=True,
    )
    assert rep["risk_engine_bypass"] is False
    assert rep["unprotected_shares_count"] == 0
    assert rep["eod_short_flattens_total"] >= 1
    assert rep["round_trip_trades_count"] >= 1
    # Trade closed flat on Day 0 at ~89.10 instead of holding into Day 1 $105 squeeze!
    rets = list(rep["trade_returns"])
    assert min(rets) > -0.02
    sm_diag = rep["sim_modules_diagnostics"]
    assert sm_diag["ssr_triggered_events_count"] >= 1
    assert sm_diag["ssr_rejected_short_orders"] == 0
    assert sm_diag["ssr_repriced_short_orders"] >= 1


def test_h115_study_dry_run_decoupled_and_no_ledger_mutation(tmp_path: Path) -> None:
    """--dry-run runs decoupled H115 pipeline without mutating real ledger or MLflow."""
    out_dossier = tmp_path / "h115_dry.json"
    fake_ledger = tmp_path / "ledger.jsonl"
    dossier = h115.run_h115_study(
        output_path=out_dossier,
        prereg_snapshot_path=tmp_path / "prereg_snap.json",
        h111_dossier_path=tmp_path / "missing_h111.json",
        h112_dossier_path=tmp_path / "missing_h112.json",
        h113_dossier_path=tmp_path / "missing_h113.json",
        h114_dossier_path=tmp_path / "missing_h114.json",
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
    assert dossier["tuning"]["decoupled"] is True
    assert dossier["tuning"]["selected_long_arm_id"].startswith("H115_L")
    assert dossier["tuning"]["selected_short_arm_id"].startswith("H115_S")
    assert dossier["trial_accounting"]["prereg_k_prev"] == 1770
    assert dossier["trial_accounting"]["prereg_k_new"] == 1782
    assert dossier["trial_accounting"]["h115_arms_evaluated"] == 12
    assert dossier["trial_accounting"]["ledger_appended"] is False
    assert dossier["unprotected_shares_count"] == 0
    assert set(dossier["holdout_six_gate"].keys()) == {
        "LONG",
        "SHORT",
        "COMBINED",
        "COMBINED_AUTOREVERSE",
    }
    assert "h111_to_h115_comparison" in dossier
