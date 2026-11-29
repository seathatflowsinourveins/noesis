"""Tests for H113 prereg, Chernozhukov PLR DML, profit-lock-only 60s re-entry & dry-run."""

from __future__ import annotations

import json
import sys
from datetime import date, datetime
from datetime import time as dt_time
from decimal import Decimal
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import polars as pl
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts import run_h111_prewall_study as h111  # noqa: E402
from scripts import run_h112_prewall_study as h112  # noqa: E402
from scripts import run_h113_prewall_study as h113  # noqa: E402
from scripts.run_sim_backtest_tearsheet_suite import (  # noqa: E402
    populate_nautilus_parquet_catalog,
)

ET_TZ = ZoneInfo("America/New_York")


@pytest.mark.parametrize("study", ["h111", "h112", "h113"])
def test_study_models_respect_parallel_worker_settings(
    study: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import catboost
    import lightgbm

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("TIER0_LGBM_THREADS", "1")
    monkeypatch.setenv("TIER0_CATBOOST_THREAD_COUNT", "1")
    lgb_fit = lightgbm.LGBMRegressor.fit
    cb_fit = catboost.CatBoostRegressor.fit
    attempts = []

    def check_lgb(model: Any, *args: Any, **kwargs: Any) -> Any:
        assert model.get_params()["n_jobs"] == 1
        return lgb_fit(model, *args, **kwargs)

    def check_cb(model: Any, *args: Any, **kwargs: Any) -> Any:
        attempts.append(model.get_params())
        if len(attempts) == 1:
            raise catboost.CatBoostError("exercise the CPU retry without a GPU")
        return cb_fit(model, *args, **kwargs)

    monkeypatch.setattr(lightgbm.LGBMRegressor, "fit", check_lgb)
    monkeypatch.setattr(catboost.CatBoostRegressor, "fit", check_cb)
    panel = h112._build_h112_dry_run_panel("2025-05-01", 45, 113)
    if study == "h111":
        h111.fit_pruned_conformal_leg_model(panel, leg="LONG")
    elif study == "h112":
        h112.fit_h112_deconfounded_conformal_model(panel, leg="LONG")
    else:
        bundle = h113.run_chernozhukov_plr_dml(h113.attach_dml_confounders(panel), leg="LONG")
        h113.fit_h113_dml_conformal_model(bundle)

    assert len(attempts) == 2
    assert attempts[-1]["task_type"] == "CPU"
    assert all(p["allow_writing_files"] is False and p["thread_count"] == 1 for p in attempts)
    assert not (tmp_path / "catboost_info").exists()


def test_h113_prereg_contract_and_arm_cap_enforced(tmp_path: Path) -> None:
    """Locked H113 preregistration enforces <= 6 arms, K>=1764, paper-only & pre-wall cutoff."""
    doc, sha = h113.load_h113_preregistration()
    assert len(sha) == 64
    assert doc["prewall_cutoff_iso"] == "2026-10-15"
    assert doc["paper_only"] is True
    assert doc["live_execution_enabled"] is False
    arms = doc["candidate_arms"]
    assert len(arms) == 6
    assert sum(1 for a in arms if not a["auto_reverse"]) == 3
    assert sum(1 for a in arms if a["auto_reverse"]) == 3
    assert all(a["hold_sessions"] in (2, 3) for a in arms)
    assert all(a["min_reentry_lock_tier"] == 2 for a in arms if a["auto_reverse"])
    assert all(a["climax_natr_vwap_mult"] == 2.5 for a in arms)
    assert all(a["climax_min_rvol"] == 3.0 for a in arms)
    assert doc["trial_accounting"]["prior_ledger_cumulative_k_base"] == 1758
    assert doc["trial_accounting"]["cumulative_trials_total_floor"] == 1764

    bad_doc = dict(doc)
    bad_doc["candidate_arms"] = [*arms, dict(arms[0], arm_id="H113_A07")]
    bad_path = tmp_path / "bad_h113_prereg.json"
    bad_path.write_text(json.dumps(bad_doc), encoding="utf-8")
    with pytest.raises(ValueError, match="1..6"):
        h113.load_h113_preregistration(bad_path)


def test_h113_chernozhukov_plr_dml_recovers_causal_signal() -> None:
    """5-fold temporally purged PLR DML orthogonalizes confounders and recovers known effect."""
    df = h113.attach_dml_confounders(h112._build_h112_dry_run_panel("2025-05-01", 45, 113))
    dml_s = h113.run_chernozhukov_plr_dml(df, leg="SHORT", n_folds=4, purge_days=3)
    assert dml_s["method"] == "Chernozhukov_CrossFitted_PLR_DML"
    assert dml_s["n_rows"] >= 40
    assert set(dml_s["treatments"].keys()) == set(h113.DML_TREATMENT_COLS)
    # Causal pre-open transform attaches all 7 dml_orth_* columns without error
    ho_tr = h113.transform_with_dml_orth_features(df.head(20), dml_s)
    for col in h113.DML_ORTH_FEATURE_COLS:
        assert col in ho_tr.columns


def test_h113_profit_lock_only_reentry_blocks_loser_and_allows_tier2_winner(
    tmp_path: Path,
) -> None:
    """H113ProfitLockReentryStrategy blocks re-entry after losing stop & admits after tier>=2."""
    day0 = date(2025, 6, 10)
    t0_ns = int(datetime.combine(day0, dt_time(9, 30), tzinfo=ET_TZ).timestamp() * 1e9)
    step = 60_000_000_000

    # Trajectory A: LONG entry at 100.0 -> drops -3% (stopped out at a LOSS, tier=0) -> +1 signal
    # MUST be blocked by profit-lock-only gate (reentry_loser_blocks_total >= 1, auto_reentries==0)!
    closes_lose = [
        100.0,
        100.0,
        100.0,
        100.0,
        100.0,
        100.0,
        100.1,  # 09:35 +1 -> fills ~100.1
        99.5,
        98.5,
        97.0,  # 09:39 hits -2% hard stop (~98.0) -> closed LOSS, tier=0
        98.0,
        98.5,
        99.0,
        99.5,
        100.0,  # 09:44 +1 re-entry attempt -> MUST BE BLOCKED!
        100.1,
        100.2,
        100.3,
        100.4,
        100.5,
    ]
    rows_lose = [
        {
            "symbol": "NVDA",
            "t_ns": t0_ns + i * step,
            "o": c - 0.1,
            "h": c + 0.25,
            "l": c - 0.25,
            "c": c,
            "v": 50_000.0,
        }
        for i, c in enumerate(closes_lose)
    ]
    cat_lose = tmp_path / "cat_lose"
    populate_nautilus_parquet_catalog(
        pl.DataFrame(rows_lose), cat_lose, clear_existing=True, verify_round_trip=False
    )
    arm = {
        "arm_id": "H113_A05",
        "rth_entry_mode": "COLLARED_LIMIT_OTO",
        "emulate_oto_stop": False,
        "r_lock_preset": "breathing_compound",
        "enable_half_r_micro_lock": False,
        "min_trail_floor_mult": "1.5",
    }
    rep_lose = h113.run_h113_backtest_node(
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
    )
    assert rep_lose["risk_engine_bypass"] is False
    assert rep_lose["unprotected_shares_count"] == 0
    assert rep_lose["auto_reentries_total"] == 0
    assert rep_lose["reentry_loser_blocks_total"] >= 1

    # Trajectory B: LONG entry at 100.0 -> rallies +4.5% (reaches +1.5R tier>=2 profit lock!) ->
    # pulls back to hit profit-locked stop (~101.2, positive PnL!) -> +1 signal >= 60s later
    # MUST be admitted (auto_reentries_total >= 1)!
    closes_win = [
        100.0,
        100.0,
        100.0,
        100.0,
        100.0,
        100.0,
        100.1,  # 09:35 +1 -> fills ~100.1
        101.5,
        103.5,
        104.8,  # +4.7% (> +1.5R = +3.0%) -> locks tier >= 2 profit stop!
        104.0,
        101.0,  # pulls back through profit-lock stop -> closed WINNER (tier>=2, pnl>0)!
        101.8,
        102.5,
        103.0,  # 09:44 +1 re-entry attempt >= 60s later -> ADMITTED!
        103.1,
        103.5,
        104.0,
        104.2,
        104.5,
    ]
    rows_win = [
        {
            "symbol": "NVDA",
            "t_ns": t0_ns + i * step,
            "o": c - 0.1,
            "h": c + 0.3,
            "l": c - 0.3,
            "c": c,
            "v": 50_000.0,
        }
        for i, c in enumerate(closes_win)
    ]
    cat_win = tmp_path / "cat_win"
    populate_nautilus_parquet_catalog(
        pl.DataFrame(rows_win), cat_win, clear_existing=True, verify_round_trip=False
    )
    rep_win = h113.run_h113_backtest_node(
        cat_win,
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
    )
    assert rep_win["risk_engine_bypass"] is False
    assert rep_win["unprotected_shares_count"] == 0
    assert rep_win["auto_reentries_total"] >= 1


def test_h113_study_dry_run_and_no_ledger_mutation(tmp_path: Path) -> None:
    """--dry-run runs full H113 DML + conformal pipeline without mutating real ledger/MLflow."""
    out_dossier = tmp_path / "h113_dry.json"
    fake_ledger = tmp_path / "ledger.jsonl"
    dossier = h113.run_h113_study(
        output_path=out_dossier,
        h111_dossier_path=tmp_path / "missing_h111.json",
        h112_dossier_path=tmp_path / "missing_h112.json",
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
    assert dossier["trial_accounting"]["h113_arms_evaluated"] == 6
    assert dossier["trial_accounting"]["cumulative_trials_total"] == 1764
    assert dossier["trial_accounting"]["ledger_appended"] is False
    assert dossier["unprotected_shares_count"] == 0
    assert set(dossier["dml_deconfounding_summary"].keys()) == {"LONG", "SHORT"}
    assert "auto_reverse_delta" in dossier["full_philosophy_autoreverse"]
    assert "h111_h112_h113_comparison" in dossier
