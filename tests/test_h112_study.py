"""Focused tests for H112 preregistration, leak-fix filters, conformal gate & auto-reverse node."""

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
from scripts.run_sim_backtest_tearsheet_suite import (  # noqa: E402
    populate_nautilus_parquet_catalog,
)

ET_TZ = ZoneInfo("America/New_York")


def test_h112_prereg_contract_and_arm_cap_enforced(tmp_path: Path) -> None:
    """Locked H112 preregistration satisfies <= 6 arms, K>=1758, paper-only & pre-wall cutoff."""
    doc, sha = h112.load_h112_preregistration()
    assert len(sha) == 64
    assert doc["prewall_cutoff_iso"] == "2026-10-15"
    assert doc["paper_only"] is True
    assert doc["live_execution_enabled"] is False
    arms = doc["candidate_arms"]
    assert len(arms) == 6
    assert sum(1 for a in arms if not a["auto_reverse"]) == 3
    assert sum(1 for a in arms if a["auto_reverse"]) == 3
    assert all(a["reentry_cooldown_secs"] == 60 for a in arms)
    assert all(a["r_lock_preset"] == "breathing_compound" for a in arms)
    assert doc["trial_accounting"]["prior_ledger_cumulative_k_base"] == 1752
    assert doc["trial_accounting"]["cumulative_trials_total_floor"] == 1758

    # Arm-cap fail-closed: > 6 arms must raise ValueError
    bad_doc = dict(doc)
    bad_doc["candidate_arms"] = [*arms, dict(arms[0], arm_id="H112_A07")]
    bad_path = tmp_path / "bad_h112_prereg.json"
    bad_path.write_text(json.dumps(bad_doc), encoding="utf-8")
    with pytest.raises(ValueError, match="1..6"):
        h112.load_h112_preregistration(bad_path)


def test_h112_squeeze_tail_veto_and_focused_long_filters() -> None:
    """Verify H112 filters block squeeze bombs / dilution traps and compute SPY/QQQ y_resid."""
    base = {
        "trade_date": "2025-06-10",
        "raw_open": 100.0,
        "split_open": 100.0,
        "split_close": 101.0,
        "mean_20d_vol": 2_000_000.0,
        "mean_20d_dvol": 80_000_000.0,
        "open_gap_pct": 0.04,
        "coil_5d_20d_range_ratio": 0.58,
        "vdu_5d_20d_ratio": 0.72,
        "prev_close_to_20d_high": -0.02,
        "prior_ret_5d": 0.06,
        "prior_ret_20d": 0.08,
        "prev_ret_1d": 0.01,
        "prev_rvol_20d": 1.3,
        "prev_vol_z_20d": 0.5,
        "mean_20d_range_pct": 0.03,
        "mean_5d_range_pct_prior": 0.018,
        "log_mean_20d_dvol": 18.2,
        "has_8k_202_ep_pit": 0,
        "has_8k_101_catalyst_pit": 0,
        "has_dilution_30d_pit": 0,
        "prev_short_vol_ratio": 0.45,
        "prev_short_exempt_ratio": 0.003,
        "pit_days_to_cover": 2.5,
        "pit_si_change_pct": 0.05,
        "pit_si_to_shares": 0.06,
        "pit_log_mktcap": 22.5,
        "regsho_restricted_pit": 0,
        "prev_vix": 16.0,
        "prev_vix_5d_chg": 0.0,
        "prev_hy_oas": 3.4,
        "prev_t10y2y": 0.25,
        "fwd1_oc_bps": 40.0,
        "fwd3_oc_bps": 120.0,
        "fwd5_oc_bps": 180.0,
        "long_setup_eligible": True,
        "short_setup_eligible": False,
    }
    rows = [
        # Benchmark SPY (+50 bps 3d)
        {**base, "symbol": "SPY", "fwd3_oc_bps": 50.0, "fwd5_oc_bps": 80.0},
        # Clean focused Stage-2 VCP LONG -> ELIGIBLE LONG, resid3 = +70 bps
        {**base, "symbol": "NVDA"},
        # Diluted LONG -> BLOCKED
        {**base, "symbol": "DILU", "has_dilution_30d_pit": 1},
        # Clean squeeze-vetoed parabolic SHORT -> ELIGIBLE SHORT
        {**base, "symbol": "PARB", "prior_ret_5d": 0.30, "prev_ret_1d": 0.06},
        # Micro-cap / SSR short-exempt squeeze bomb (like AIFF) -> BLOCKED SHORT
        {
            **base,
            "symbol": "SQZB",
            "prior_ret_5d": 0.35,
            "prev_ret_1d": 0.08,
            "prev_short_exempt_ratio": 0.095,
            "pit_log_mktcap": 18.4,
        },
        # Reg-SHO restricted parabolic -> BLOCKED SHORT
        {
            **base,
            "symbol": "RGSH",
            "prior_ret_5d": 0.30,
            "prev_ret_1d": 0.06,
            "regsho_restricted_pit": 1,
        },
    ]
    out = h112.apply_h112_leg_filters(pl.DataFrame(rows))
    by_sym = {str(r["symbol"]): r for r in out.iter_rows(named=True)}
    assert by_sym["NVDA"]["h112_long_eligible"] is True
    assert abs(float(by_sym["NVDA"]["resid3_bps"]) - 70.0) < 1e-6
    assert by_sym["DILU"]["h112_long_eligible"] is False
    assert by_sym["PARB"]["h112_short_eligible"] is True
    assert by_sym["SQZB"]["h112_short_eligible"] is False
    assert by_sym["RGSH"]["h112_short_eligible"] is False


def test_h112_backtest_node_autoreverse_reentry_and_zero_unprotected(tmp_path: Path) -> None:
    """Real Nautilus BacktestNode executes auto-reverse & 60s re-entry with 0 unprotected."""
    day0 = date(2025, 6, 10)
    t0_ns = int(datetime.combine(day0, dt_time(9, 30), tzinfo=ET_TZ).timestamp() * 1e9)
    step = 60_000_000_000
    # Synthetic 1m trajectory: flat -> rally -> sharp drop -> stop-out -> bounce -> close
    closes = [
        100.0,
        100.2,
        100.4,
        100.6,
        100.8,  # 09:30-09:34
        101.0,
        101.1,  # 09:35 signal +1 -> collared limit BUY 101.35 fills on 09:36 bar!
        101.6,
        102.2,
        102.8,  # 09:37-09:39 rally
        102.4,
        102.3,  # 09:40 signal -1 -> flatten LONG + auto-reverse SHORT fills on 09:41!
        102.2,
        102.5,
        105.5,  # 09:44 spike hits SHORT stop (2% cap ~104.3) -> closed SHORT!
        105.0,
        104.5,
        104.0,
        103.5,
        103.0,  # 09:45-09:49 cooldown elapsed (> 60s)
        102.5,
        102.4,  # 09:50 signal -1 -> 60s rapid re-entry SHORT fills on 09:51!
        102.0,
        101.5,
        101.0,  # 09:52-09:54
        100.8,
        100.6,
        100.4,
        100.2,
        100.0,  # 09:55-09:59 (exit flat at 09:58 -> 0)
    ]
    rows: list[dict[str, object]] = []
    for i, c_f in enumerate(closes):
        t_ns = t0_ns + i * step
        rows.append(
            {
                "symbol": "NVDA",
                "t_ns": t_ns,
                "o": c_f - 0.1,
                "h": c_f + 0.3,
                "l": c_f - 0.3,
                "c": c_f,
                "v": 50_000.0,
            }
        )
    bars_df = pl.DataFrame(rows)
    cat_dir = tmp_path / "cat"
    populate_nautilus_parquet_catalog(
        bars_df, cat_dir, clear_existing=True, verify_round_trip=False
    )

    # Bar close timestamps (t_ns + 60s)
    signals = {
        "NVDA": {
            t0_ns + 5 * step + step: 1,  # Enter LONG
            t0_ns + 10 * step + step: -1,  # Flatten-first Auto-Reverse to SHORT
            t0_ns + 20 * step + step: -1,  # 60s Rapid Re-Entry SHORT after stop-out
            t0_ns + 28 * step + step: 0,  # Flat exit
        }
    }
    arm = {
        "arm_id": "H112_A04",
        "rth_entry_mode": "COLLARED_LIMIT_OTO",
        "emulate_oto_stop": True,
        "r_lock_preset": "breathing_compound",
        "enable_half_r_micro_lock": False,
        "min_trail_floor_mult": "1.5",
    }
    rep = h112.run_h112_backtest_node(
        cat_dir,
        symbols=["NVDA"],
        benchmark_symbols=(),
        signals_by_symbol=signals,
        arm=arm,
        cost_bps_per_side=Decimal("4.0"),
        auto_reverse=True,
        auto_reentry=True,
        reentry_cooldown_secs=60,
    )
    assert rep["risk_engine_bypass"] is False
    assert rep["unprotected_shares_count"] == 0
    assert rep["auto_reverses_total"] >= 1
    assert rep["auto_reentries_total"] >= 1
    assert rep["rth_limit_oto_entries"] >= 2
    assert rep["oto_emulated_stops"] >= 2


def test_h112_study_dry_run_and_no_ledger_mutation(tmp_path: Path) -> None:
    """--dry-run runs full H112 pipeline cleanly without touching real ledger or MLflow."""
    out_dossier = tmp_path / "h112_dry.json"
    fake_ledger = tmp_path / "ledger.jsonl"
    dossier = h112.run_h112_study(
        output_path=out_dossier,
        h111_dossier_path=tmp_path / "missing_h111.json",
        ledger_path=fake_ledger,
        tearsheet_dir=tmp_path / "ts",
        enable_mlflow=False,
        write_ledger=True,  # Must stay blocked in dry_run!
        dry_run=True,
    )
    assert out_dossier.is_file()
    assert not fake_ledger.exists()
    assert dossier["dry_run"] is True
    assert dossier["paper_only"] is True
    assert dossier["live_execution_enabled"] is False
    assert dossier["trial_accounting"]["h112_arms_evaluated"] == 6
    assert dossier["trial_accounting"]["cumulative_trials_total"] == 1758
    assert dossier["trial_accounting"]["ledger_appended"] is False
    assert dossier["unprotected_shares_count"] == 0
    assert set(dossier["holdout_six_gate"].keys()) == {
        "LONG",
        "SHORT",
        "COMBINED",
        "COMBINED_AUTOREVERSE",
    }
    assert "auto_reverse_delta" in dossier["full_philosophy_autoreverse"]
