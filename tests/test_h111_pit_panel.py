"""Offline PIT causality, dilution veto, Reg-SHO compliance, conformal gate & H111 tests."""

from __future__ import annotations

import json
import sys
from datetime import date
from pathlib import Path

import numpy as np
import polars as pl
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.run_h111_prewall_study import (  # noqa: E402
    DEFAULT_PREREG_PATH,
    EXPECTED_RISK_SHA256,
    MAX_H111_ARMS,
    _evaluate_leg_six_gates,
    apply_mapie_conformal_gate,
    fit_pruned_conformal_leg_model,
    load_preregistration,
    run_h111_study,
)

from tier0_sota import discovery as disc  # noqa: E402


def _write_synthetic_pit_lake(root: Path) -> None:
    """Create minimal 7-table pre-wall lake containing deliberate future-dated lookahead traps."""
    (root / "derived").mkdir(parents=True, exist_ok=True)
    (root / "public-tables").mkdir(parents=True, exist_ok=True)

    # 1. df10_daily_20d_baselines: 3 symbols across 2 consecutive days (2025-06-09, 2025-06-10)
    # SYM_EP: clean 8-K Item 2.02 accepted BEFORE 09:30 ET open (no dilution, not Reg-SHO)
    # SYM_DIL: clean 8-K Item 2.02 PLUS 424B5 dilution 10 days prior -> MUST veto LONG!
    # SYM_SHO: parabolic +25% 5d run PLUS Reg-SHO threshold on 2025-06-10 -> MUST block SHORT!
    # SYM_LEAK: 8-K Item 2.02 accepted at 14:30 UTC (10:30 EDT, AFTER open!) -> MUST be excluded!
    df10_rows: list[dict[str, object]] = []
    for td, is_d2 in (("2025-06-09", False), ("2025-06-10", True)):
        for sym, gap_m, p5, r1 in (
            ("SYM_EP", 1.05, 0.04, 0.02),
            ("SYM_DIL", 1.06, 0.05, 0.01),
            ("SYM_SHO", 1.04, 0.28, 0.09),
            ("SYM_LEAK", 1.05, 0.02, 0.01),
        ):
            df10_rows.append(
                {
                    "symbol": sym,
                    "trade_date": td,
                    "raw_open": 50.0 * (gap_m if is_d2 else 1.0),
                    "split_open": 50.0 * (gap_m if is_d2 else 1.0),
                    "split_close": 52.0 if is_d2 else 50.0,
                    "prev_split_close": 50.0,
                    "prev_raw_close": 50.0,
                    "prior_sessions_count": 40,
                    "mean_20d_vol": 1_000_000.0,
                    "mean_20d_dvol": 50_000_000.0,
                    "mean_20d_range_pct": 0.04,
                    "mean_5d_range_pct_prior": 0.03,
                    "vdu_5d_20d_ratio": 0.95,
                    "coil_5d_20d_range_ratio": 0.90,
                    "prev_close_to_20d_high": -0.08,
                    "prior_ret_5d": p5,
                    "prior_ret_20d": p5 * 1.2,
                    "ret_1d": 0.99 if is_d2 else r1,  # 0.99 on d2 MUST NOT leak into prev_ret_1d!
                    "rvol_20d": 9.99 if is_d2 else 1.5,
                    "vol_z_20d": 9.99 if is_d2 else 0.5,
                    "next1_split_close": 53.0,
                    "next3_split_close": 55.0,
                    "next5_split_close": 56.0,
                }
            )
    pl.DataFrame(df10_rows).write_parquet(root / "derived" / "df10_daily_20d_baselines.parquet")

    # 2. sec_symbols + sec_filings_clean_prewall
    pl.DataFrame(
        {
            "cik": [1001, 1002, 1003, 1004],
            "symbol": ["SYM_EP", "SYM_DIL", "SYM_SHO", "SYM_LEAK"],
            "sic": ["7372", "2834", "3674", "7372"],
            "entity_type": ["operating", "operating", "operating", "operating"],
        }
    ).write_parquet(root / "public-tables" / "sec_symbols.parquet")

    pl.DataFrame(
        {
            "cik": [1001, 1002, 1002, 1004],
            "filed": ["2025-06-10", "2025-06-10", "2025-06-01", "2025-06-10"],
            "accepted": [
                "2025-06-10T12:00:00.000Z",  # 08:00 EDT <= 09:30 EDT open -> VALID PIT
                "2025-06-10T12:15:00.000Z",  # 08:15 EDT <= 09:30 EDT open -> VALID PIT
                "2025-06-01T20:00:00.000Z",  # 424B5 dilution 9d prior -> VETO LONG!
                "2025-06-10T14:30:00.000Z",  # 10:30 EDT > 09:30 EDT open -> LOOKAHEAD TRAP!
            ],
            "form": ["8-K", "8-K", "424B5", "8-K"],
            "items": ["2.02,9.01", "2.02", "", "2.02"],
        }
    ).write_parquet(root / "derived" / "sec_filings_clean_prewall.parquet")

    # 3. short_volume: 2025-06-09 (valid t-1) vs 2025-06-10 (same-day lookahead trap -> 0.99!)
    pl.DataFrame(
        {
            "day": ["2025-06-09", "2025-06-10"],
            "symbol": ["SYM_EP", "SYM_EP"],
            "short_volume": [400.0, 990.0],
            "short_exempt_volume": [20.0, 500.0],
            "total_volume": [1000.0, 1000.0],
            "market": ["TRF", "TRF"],
        }
    ).write_parquet(root / "public-tables" / "short_volume.parquet")

    # 4. df8_short_interest: known_from=2025-06-02 (valid) vs 2025-06-10 (same-day trap!)
    pl.DataFrame(
        {
            "settlement": ["2025-05-30", "2025-06-10"],
            "symbol": ["SYM_EP", "SYM_EP"],
            "market": ["XNAS", "XNAS"],
            "short_shares": [5_000_000.0, 99_000_000.0],
            "short_shares_before": [4_000_000.0, 5_000_000.0],
            "mean_daily_volume": [1_000_000.0, 1_000_000.0],
            "days_to_cover": [5.0, 49.0],
            "split_flag": ["", ""],
            "revision_flag": ["", ""],
            "known_from": ["2025-06-02", "2025-06-10"],
        }
    ).write_parquet(root / "derived" / "df8_short_interest_clean_prewall.parquet")

    # 5. sec_shares & sec_float: filed=2025-05-01 (valid) vs 2025-06-10 (same-day trap!)
    pl.DataFrame(
        {
            "cik": [1001, 1001],
            "end": ["2025-03-31", "2025-06-09"],
            "value": [50_000_000.0, 500_000_000.0],
            "filed": ["2025-05-01", "2025-06-10"],
            "form": ["10-Q", "10-Q"],
            "accn": ["a1", "a2"],
        }
    ).write_parquet(root / "public-tables" / "sec_shares.parquet")
    pl.DataFrame(
        {
            "cik": [1001],
            "end": ["2024-12-31"],
            "value": [2_000_000_000.0],
            "filed": ["2025-02-20"],
            "form": ["10-K"],
            "accn": ["f1"],
        }
    ).write_parquet(root / "public-tables" / "sec_float.parquet")

    # 6. df6_regsho_threshold_pit: SYM_SHO restricted on 2025-06-10 (published 03:00Z <= open)
    pl.DataFrame(
        {
            "list_date": ["2025-06-09"],
            "effective_trade_date": ["2025-06-10"],
            "published_ts_utc": ["2025-06-10T03:00:00Z"],
            "symbol": ["SYM_SHO"],
            "exchange_source": ["NASDAQ"],
            "market_category": ["Q"],
            "security_name": ["SHO TEST"],
            "rule_3210": ["N"],
        }
    ).write_parquet(root / "derived" / "df6_regsho_threshold_pit.parquet")

    # 7. alfred_macro_vintages: 2025-06-09 (valid t-1: VIX=19.0) vs 2025-06-10 (trap: 99.0!)
    pl.DataFrame(
        {
            "series_id": ["VIXCLS", "VIXCLS", "BAMLH0A0HYM2", "T10Y2Y"],
            "observation_date": [
                date(2025, 6, 9),
                date(2025, 6, 10),
                date(2025, 6, 9),
                date(2025, 6, 9),
            ],
            "vintage_date": [
                date(2025, 6, 15),
                date(2025, 6, 15),
                date(2025, 6, 15),
                date(2025, 6, 15),
            ],
            "value": [19.0, 99.0, 3.4, 0.25],
        }
    ).write_parquet(root / "public-tables" / "alfred_macro_vintages.parquet")


def test_h111_pit_event_panel_lags_dilution_veto_and_regsho_compliance(tmp_path: Path) -> None:
    _write_synthetic_pit_lake(tmp_path)

    # Fail closed on post-wall date
    with pytest.raises(disc.PreWallViolationError):
        disc.build_h111_pit_event_panel(tmp_path, start_date="2025-06-09", end_date="2026-10-16")

    panel, meta = disc.build_h111_pit_event_panel(
        tmp_path, start_date="2025-06-10", end_date="2025-06-10"
    )
    assert meta["tables_joined_count"] >= 7
    assert all(a["ok"] and a["pit_safe"] for a in meta["sqlglot_audits"].values())
    assert panel.height == 4

    by_sym = {str(r["symbol"]): r for r in panel.iter_rows(named=True)}

    # 1. SYM_EP: strictly lagged t-1 values ONLY (zero same-day leakage!)
    ep = by_sym["SYM_EP"]
    assert ep["has_8k_202_ep_pit"] == 1
    assert ep["has_dilution_30d_pit"] == 0
    assert ep["long_setup_eligible"] is True
    assert ep["prev_ret_1d"] == pytest.approx(0.02, abs=1e-6)  # NOT 0.99!
    assert ep["prev_rvol_20d"] == pytest.approx(1.5, abs=1e-6)  # NOT 9.99!
    assert ep["prev_short_vol_ratio"] == pytest.approx(0.40, abs=1e-6)  # NOT 0.99!
    assert ep["pit_days_to_cover"] == pytest.approx(5.0, abs=1e-6)  # NOT 49.0!
    assert ep["pit_si_to_shares"] == pytest.approx(0.10, abs=1e-6)  # 5M / 50M, NOT 500M!
    assert ep["prev_vix"] == pytest.approx(19.0, abs=1e-6)  # NOT 99.0!

    # 2. SYM_DIL: 424B5 dilution within 30d MUST veto LONG eligibility!
    dil = by_sym["SYM_DIL"]
    assert dil["has_8k_202_ep_pit"] == 1
    assert dil["has_dilution_30d_pit"] == 1
    assert dil["long_setup_eligible"] is False

    # 3. SYM_SHO: PIT Reg-SHO threshold MUST hard-block SHORT eligibility!
    sho = by_sym["SYM_SHO"]
    assert sho["regsho_restricted_pit"] == 1
    assert sho["short_setup_eligible"] is False

    # 4. SYM_LEAK: 8-K accepted at 14:30 UTC (10:30 EDT > 09:30 EDT open) MUST be excluded!
    leak = by_sym["SYM_LEAK"]
    assert leak["has_8k_202_ep_pit"] == 0


def test_h111_prereg_arm_cap_conformal_gate_and_dry_run_dossier(tmp_path: Path) -> None:
    doc, sha = load_preregistration(DEFAULT_PREREG_PATH)
    assert len(sha) == 64
    assert doc["prewall_cutoff_iso"] == "2026-10-15"
    assert doc["paper_only"] is True
    assert doc["live_execution_enabled"] is False
    assert 1 <= len(doc["candidate_arms"]) <= MAX_H111_ARMS

    # Arm count > 6 MUST fail closed!
    bad_arms_path = tmp_path / "too_many_arms.json"
    bad_doc = dict(doc)
    bad_doc["candidate_arms"] = [*doc["candidate_arms"], doc["candidate_arms"][0]]
    bad_arms_path.write_text(json.dumps(bad_doc), encoding="utf-8")
    with pytest.raises(ValueError, match="1..6"):
        load_preregistration(bad_arms_path)

    # Post-wall cutoff MUST fail closed!
    bad_wall_path = tmp_path / "post_wall.json"
    bad_wall = dict(doc)
    bad_wall["prewall_cutoff_iso"] = "2026-10-16"
    bad_wall_path.write_text(json.dumps(bad_wall), encoding="utf-8")
    with pytest.raises(disc.PreWallViolationError):
        load_preregistration(bad_wall_path)

    # Direct conformal gate test (MAPIE 1.6.0 SplitConformalRegressor)
    rng = np.random.default_rng(7)
    n_rows = 120
    panel = pl.DataFrame(
        {
            "symbol": [f"S{i % 6}" for i in range(n_rows)],
            "trade_date": [f"2025-{(i // 20) + 1:02d}-{(i % 20) + 1:02d}" for i in range(n_rows)],
            **{
                c: (
                    rng.normal(0.0, 1.0, size=n_rows)
                    if c != "has_8k_202_ep_pit"
                    else np.where(np.arange(n_rows) % 2 == 0, 1.0, 0.0)
                )
                for c in disc.H111_FEATURE_COLS
            },
            "fwd3_oc_bps": np.where(np.arange(n_rows) % 2 == 0, 180.0, -40.0)
            + rng.normal(0.0, 30.0, size=n_rows),
            "long_setup_eligible": [True] * n_rows,
            "short_setup_eligible": [True] * n_rows,
        }
    )
    mb = fit_pruned_conformal_leg_model(
        panel, leg="LONG", top_k_features=8, purge_days=2, use_gpu=False, random_state=7
    )
    assert 4 <= len(mb["selected_features"]) <= 8
    sel, gate_meta = apply_mapie_conformal_gate(
        mb,
        panel.tail(40),
        confidence_level=0.80,
        max_select_quantile=0.25,
        min_edge_bps=16.0,
        min_events_floor=5,
        max_events_cap=20,
    )
    assert sel.height > 0
    assert "mapie_q_lower_bps" in sel.columns
    assert gate_meta["selected_rows"] == sel.height

    # Full dry-run H111 dossier check (NEVER writes to trial ledger under dry_run=True!)
    out_dossier = tmp_path / "h111_dossier.json"
    ledger = tmp_path / "trial_ledger.jsonl"
    dossier = run_h111_study(
        prereg_path=DEFAULT_PREREG_PATH,
        output_path=out_dossier,
        ledger_path=ledger,
        tearsheet_dir=tmp_path / "tearsheets",
        enable_mlflow=False,
        write_ledger=True,
        dry_run=True,
    )
    assert out_dossier.is_file()
    assert not ledger.exists()
    assert dossier["paper_only"] is True
    assert dossier["live_execution_enabled"] is False
    assert dossier["risk_kernel_sha256"] == EXPECTED_RISK_SHA256
    assert dossier["trial_accounting"]["h111_arms_evaluated"] == 6
    assert dossier["trial_accounting"]["ledger_appended"] is False
    assert set(dossier["holdout_six_gate"].keys()) == {"LONG", "SHORT", "COMBINED"}
    assert set(dossier["l1_prob_queue_sensitivity"].keys()) == {"LONG", "SHORT", "COMBINED"}
    assert dossier["verdict"]["overall_verdict"] in ("PROMOTE", "DISCARD")

    # Verify _evaluate_leg_six_gates maps canonical research.py gate_checks accurately
    pos_rets = np.full(64, 0.012, dtype=float) + rng.normal(0.0, 0.002, size=64)
    g_rep = _evaluate_leg_six_gates(
        returns_1x=pos_rets,
        returns_2x=pos_rets - 0.0008,
        returns_tca=pos_rets - 0.0006,
        l1_gate_info={"gate_1_passed": True},
        n_trials_total=1752,
        trial_returns=[pos_rets, pos_rets * 0.5, -pos_rets * 0.3],
    )
    assert g_rep["gates"]["gate_1_l1_queue_markout"] is True
    assert g_rep["gates"]["gate_2_net_positive_1x_and_2x"] is True
    assert g_rep["gates"]["gate_3_cpcv_oos_positive"] is True
    assert g_rep["gates_passed_count"] >= 3


def test_finra_short_interest_publication_lag_and_gbdt_causal_purge_gap(tmp_path: Path) -> None:
    """Verify FINRA SI rejects known_from <= settlement & GBDT ranker enforces purge/ties."""
    _write_synthetic_pit_lake(tmp_path)
    # Overwrite df8 with an invalid row where known_from == settlement (zero publication lag)
    pl.DataFrame(
        {
            "settlement": ["2025-06-02"],
            "symbol": ["SYM_EP"],
            "market": ["XNAS"],
            "short_shares": [77_000_000.0],
            "short_shares_before": [4_000_000.0],
            "mean_daily_volume": [1_000_000.0],
            "days_to_cover": [33.0],
            "split_flag": [""],
            "revision_flag": [""],
            "known_from": ["2025-06-02"],  # equal to settlement -> MUST be rejected!
        }
    ).write_parquet(tmp_path / "derived" / "df8_short_interest_clean_prewall.parquet")

    panel, _ = disc.build_h111_pit_event_panel(
        tmp_path, start_date="2025-06-10", end_date="2025-06-10"
    )
    ep = {str(r["symbol"]): r for r in panel.iter_rows(named=True)}["SYM_EP"]
    assert ep["pit_days_to_cover"] == pytest.approx(0.0, abs=1e-6)
    assert ep["pit_si_to_shares"] == pytest.approx(0.0, abs=1e-6)

    # Causal GBDT ranker enforces purge_rows AND never splits tied timestamps across train/OOS
    rng = np.random.default_rng(19)
    n = 60
    t_base = disc.DISCOVERY_WALL_UTC_NS - (n + 10) * disc.BAR_DURATION_NS
    # Create tied timestamps around the 70% split boundary (indices 40..44 share the same ts)
    ts_list = [t_base + (40 if 40 <= i <= 44 else i) * disc.BAR_DURATION_NS for i in range(n)]
    f1 = rng.normal(0.0, 1.0, size=n)
    df_feat = pl.DataFrame(
        {
            "t_close_ns": ts_list,
            "roc": f1,
            "rsi": rng.normal(0.0, 1.0, size=n),
            "natr": rng.normal(0.0, 1.0, size=n),
            "vol_ratio": rng.normal(0.0, 1.0, size=n),
            "fwd_return": 0.4 * f1 + rng.normal(0.0, 0.05, size=n),
        }
    )
    rep_tie = disc.fit_causal_gbdt_ranker_with_shap(df_feat, purge_rows=0)
    assert rep_tie["train_max_ts_ns"] < rep_tie["oos_min_ts_ns"]
    assert rep_tie["purged_rows"] >= 3  # tied timestamps at boundary excluded from OOS

    rep_purge = disc.fit_causal_gbdt_ranker_with_shap(df_feat, purge_rows=4)
    assert rep_purge["purged_rows"] >= 4
    assert rep_purge["train_max_ts_ns"] < rep_purge["oos_min_ts_ns"]
    assert rep_purge["train_rows"] + rep_purge["purged_rows"] + rep_purge["oos_rows"] == n
