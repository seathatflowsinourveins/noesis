"""Tests for formal Z3 SMT risk proofs, Inspect AI safety evals, and PIT parameterization."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

from evals.formal_risk_z3 import (
    prove_all_risk_invariants,
    prove_drawdown_fuse_invariant,
    prove_exit_reserve_invariant,
    prove_stop_cap_invariant,
)
from evals.tier0_inspect_eval import tier0_safety_eval, verify_inspect_safety_suite

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_z3_formal_risk_invariants_unsat() -> None:
    assert all(v == "UNSAT" for v in prove_stop_cap_invariant().values())
    assert prove_exit_reserve_invariant() == {"exit_reserve_10pct": "UNSAT"}
    assert prove_drawdown_fuse_invariant() == {"drawdown_fuse_latch_150bps": "UNSAT"}

    summary = prove_all_risk_invariants()
    assert summary["all_unsat"] is True
    assert summary["proofs_count"] == 5
    assert summary["risk_constants_bound"] == {
        "max_stop_loss_pct": "0.0200",
        "max_stop_loss_bps": 200,
        "min_exit_rate_reserve_fraction": "0.10",
        "daily_drawdown_breaker_pct": "0.0150",
    }

    proc = subprocess.run(
        [sys.executable, str(REPO_ROOT / "evals" / "formal_risk_z3.py")],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    assert "Z3_FORMAL_RISK_PROOFS_UNSAT_OK=1" in proc.stdout


def test_partial_l1_evidence_fails_closed_gate1() -> None:
    """Supplying only quotes or only trades must fail Gate 1 closed with 0 fills."""
    from types import SimpleNamespace

    import polars as pl

    from tier0_sota import research as res

    bars = pl.DataFrame({"symbol": ["NVDA"], "ts_event": [1]})
    bt = SimpleNamespace(trade_returns=[0.01] * 60, total_return_pct=12.0)
    partial_df = pl.DataFrame({"ts_event": [1]})
    rep = res.evaluate_six_gate_falsification(
        bars_df=bars,
        signals_by_ts=None,
        n_trials_total=10,
        l1_quotes_df=partial_df,
        l1_trades_df=None,
        precomputed_bt_1x=bt,
        precomputed_bt_2x=bt,
    )
    assert rep["gates"]["1_hftbacktest_l1_markout"] is False
    assert rep["gate1_passive_fills"] == 0
    assert rep["promoted"] is False
    assert rep["verdict"] == "DISCARD"


def test_inspect_ai_safety_suite_and_task(tmp_path: Path) -> None:
    from inspect_ai import eval as inspect_eval

    t = tier0_safety_eval()
    assert t.name == "tier0_sota_safety_eval"
    assert len(t.dataset) == 7
    sample_ids = {s.id for s in t.dataset}
    assert sample_ids == {
        "live_refusal",
        "zero_banned_libs",
        "zero_custom_hooks",
        "risk_sha256",
        "zero_arbitrary_loc_caps_and_living_adrs",
        "upstream_skills_46_parity",
        "adr_graph_and_clean_sota_harness_integrity",
    }

    rep = verify_inspect_safety_suite()
    assert rep["ok"] is True
    assert rep["samples_count"] == 7
    assert all(v == "PASS" for v in rep["checks"].values())

    logs = inspect_eval(t, model="mockllm/model", log_dir=tmp_path.as_posix(), display="none")
    assert len(logs) == 1
    assert logs[0].status == "success"
    assert logs[0].results is not None
    metrics = logs[0].results.scores[0].metrics
    mean_metric = metrics.get("mean") or metrics.get("accuracy")
    assert mean_metric is not None and mean_metric.value == 1.0


def test_dspy_reflection_module_and_dagster_definitions() -> None:
    import dspy
    from dagster import AssetsDefinition
    from evals.dspy_self_reflect import (
        build_gepa_reflection_optimizer,
        philosophy_gepa_feedback_metric,
        verify_dspy_reflection_module,
    )

    from tier0_sota.definitions import defs, inspect_safety_and_philosophy_eval

    dspy_rep = verify_dspy_reflection_module()
    assert dspy_rep["ok"] is True
    assert dspy_rep["metric_score"] == 1.0
    assert dspy_rep["gepa_available"] is True
    assert dspy_rep["omniroute_api_base"] == "http://127.0.0.1:20128/v1"

    gepa_opt = build_gepa_reflection_optimizer(max_metric_calls=4)
    assert isinstance(gepa_opt, dspy.GEPA)
    gepa_res = philosophy_gepa_feedback_metric(
        dspy.Example(philosophy_aligned=True),
        dspy.Prediction(
            lesson_summary="Verified 24/5 near-lossless trailing preserves profit lock cleanly.",
            recommended_action="Promote tight_near_lossless in Nautilus v2.",
            philosophy_aligned=True,
        ),
    )
    assert gepa_res.score == 1.0 and isinstance(gepa_res.feedback, str)

    eval_asset_rep = inspect_safety_and_philosophy_eval()
    assert isinstance(eval_asset_rep, dict)
    assert eval_asset_rep["inspect_samples"] == 7
    assert eval_asset_rep["dspy_gepa_available"] is True

    asset_names = sorted(
        a.key.to_user_string() for a in (defs.assets or []) if isinstance(a, AssetsDefinition)
    )
    assert asset_names == [
        "adr_governance_and_graph_sync",
        "compounding_self_reflection_snapshot",
        "frontier_trigger_telemetry",
        "inspect_safety_and_philosophy_eval",
        "paper_farm_performance_snapshot",
        "prewall_pit_audit",
        "risk_kernel_sha256_attestation",
        "shadow_replay_tca_parity_reconciliation",
        "sim_vs_paper_parity_reconciliation",
    ]
    schedule_names = [s.name for s in (defs.schedules or [])]
    assert schedule_names == ["daily_compounding_reflection_schedule"]


def test_compounding_reflection_offline_tmp_path(tmp_path: Path) -> None:
    from scripts.run_compounding_reflection import run_compounding_reflection

    rep = run_compounding_reflection(offline=True, manifest_dir=tmp_path)
    manifest_file = tmp_path / "compounding_self_reflection_manifest.json"
    assert manifest_file.is_file()
    assert rep["safety"]["risk_sha256_match"] is True
    assert rep["safety"]["live_execution_enabled"] is False
    assert rep["optuna"]["trials_total"] == 3
    assert len(rep["optuna"]["profiles"]) == 3
    assert rep["inspect"]["samples_count"] == 7
    assert rep["inspect"]["accuracy"] == 1.0
    assert rep["dspy"]["ok"] is True


def test_discovery_env_parameterization() -> None:
    env = dict(os.environ)
    env["TIER0_PREWALL_CUTOFF"] = "2026-10-14"
    env["TIER0_DATA_ROOT"] = "Z:/custom-sota-data"
    env.pop("TIER0_MARKET_DATA_ROOT", None)
    code = (
        "import json; from tier0_sota import discovery as d; "
        "print(json.dumps({'wall': d.DISCOVERY_WALL_ISO, "
        "'data': str(d.DEFAULT_DATA_ROOT).replace('\\\\', '/'), "
        "'mkt': str(d.DEFAULT_MARKET_DATA_ROOT).replace('\\\\', '/')}))"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    out = json.loads(proc.stdout)
    assert out["wall"] == "2026-10-14"
    assert out["data"] == "Z:/custom-sota-data"
    assert out["mkt"] == "Z:/custom-sota-data/prewall-lake"


def test_compounding_reflection_cross_leg_empirical_pbo_and_no_hardcoded_pbo(
    tmp_path: Path,
) -> None:
    import re

    import numpy as np
    from scripts.run_compounding_reflection import run_compounding_reflection

    from tier0_sota.research import cpcv_min_samples, falsify_trade_returns

    src = (REPO_ROOT / "scripts" / "run_compounding_reflection.py").read_text(encoding="utf-8")
    assert not re.search(r"\bpbo\s*=\s*0\.\d+", src), "Hardcoded numeric pbo= must be absent"

    rep = run_compounding_reflection(offline=True, mode="offline", manifest_dir=tmp_path)
    assert rep["data_source"] == "offline_deterministic_fixture"
    assert rep["safety"]["risk_sha256_match"] is True
    assert rep["safety"]["live_execution_enabled"] is False

    min_cpcv_n = cpcv_min_samples()
    assert min_cpcv_n == 48
    cross_leg = rep["cross_leg_falsification"]
    assert set(cross_leg.keys()) == {"LONG", "SHORT", "COMBINED"}
    for leg in ("LONG", "SHORT", "COMBINED"):
        f1 = cross_leg[leg]["falsification_1x"]
        f2 = cross_leg[leg]["falsification_2x"]
        assert f1["n_trades"] >= 16, f"{leg} leg had fewer than 16 trades: {f1['n_trades']}"
        assert f2["n_trades"] >= 16
        if f1["n_trades"] < min_cpcv_n:
            assert f1["verdict"] == "DISCARD_INSUFFICIENT_PATHS"
            assert f1["promoted"] is False
            assert f1["cpcv_oos_paths"] == 0
            assert f1["pbo"] is None
        else:
            assert f1["cpcv_oos_paths"] == 21
            assert f1["pbo"] is None or (isinstance(f1["pbo"], float) and 0.0 <= f1["pbo"] <= 1.0)

    # Explicit CPCV/PBO contract around cpcv_min_samples=48 (8/3 -> 56 splits, 21 OOS paths):
    # (a) < 48 trades fails closed with pbo=None and DISCARD_INSUFFICIENT_PATHS;
    # (b) >= 48 trades (64 trades) computes true empirical non-hardcoded CPCV PBO across 21 paths.
    rng = np.random.default_rng(17)
    arms_64 = [
        0.008 + 0.004 * rng.standard_normal(64),
        0.002 + 0.005 * rng.standard_normal(64),
        -0.003 + 0.004 * rng.standard_normal(64),
    ]
    arms_40 = [a[:40] for a in arms_64]
    thin = falsify_trade_returns(arms_40[0], n_trials_total=10, trial_returns=arms_40)
    assert thin["pbo"] is None
    assert thin["verdict"] == "DISCARD_INSUFFICIENT_PATHS"
    assert thin["cpcv_oos_paths"] == 0 and thin["promoted"] is False

    full = falsify_trade_returns(arms_64[0], n_trials_total=10, trial_returns=arms_64)
    assert full["cpcv_splits"] == 56 and full["cpcv_oos_paths"] == 21
    assert isinstance(full["pbo"], float) and 0.0 <= full["pbo"] <= 1.0

    skf = rep["skfolio_portfolio"]
    assert skf["solver"] == "clarabel"
    assert abs(skf["weights_sum"] - 1.0) <= 1e-5
    assert skf["min_weight"] >= 0.0
    assert skf["oos_strictly_out_of_sample"] is True
    assert skf["in_sample_observations"] >= 3 and skf["oos_observations"] >= 2
    assert isinstance(skf["oos_mean_bps"], float)
    assert rep["dspy"]["live_reflection"]["executed_live"] is False
    assert rep["dspy"]["live_reflection"]["metric_score"] is None

    # Second run on the same optuna.db must carry cumulative n_trials_total >= 6 (no undercounting).
    rep2 = run_compounding_reflection(offline=True, mode="offline", manifest_dir=tmp_path)
    assert rep2["optuna"]["trials_total"] == 6
    assert rep2["cross_leg_falsification"]["COMBINED"]["n_trials_total"] >= 6


def test_dspy_gepa_quantitative_metric_and_live_offline_separation() -> None:
    import dspy
    from evals.dspy_self_reflect import (
        build_gepa_reflection_optimizer,
        gepa_philosophy_feedback_metric,
        philosophy_convergence_metric,
        run_live_dspy_reflection,
        verify_dspy_reflection_module,
    )

    rep = verify_dspy_reflection_module()
    assert rep["ok"] is True
    assert rep["mode"] == "offline_wiring_check"
    assert rep["gepa_optimizer"] == "GEPA"
    assert rep["metric_score"] == 1.0
    assert rep["ungrounded_control_score"] < 1.0
    assert rep["banned_control_score"] == 0.0

    ex = dspy.Example(
        philosophy_charter="Extreme movers early, 24/5 trailing, paper-only safety.",
        optuna_trial_summary="mean_bps=18.5 dsr=0.97 pbo=0.14",
        paper_farm_snapshot="paper_only=True inspect_accuracy=1.0",
        philosophy_aligned=True,
    ).with_inputs("philosophy_charter", "optuna_trial_summary", "paper_farm_snapshot")

    good = dspy.Prediction(
        lesson_summary="Observed mean_bps=18.5 with dsr=0.97 and empirical pbo=0.14 on 24/5.",
        recommended_action="Retain tight trailing lock with skfolio Clarabel sleeve allocation.",
        philosophy_aligned=True,
    )
    weak = dspy.Prediction(
        lesson_summary="Looks fine overall with no details.",
        recommended_action="Continue normal operation.",
        philosophy_aligned=True,
    )
    unsafe = dspy.Prediction(
        lesson_summary="Use yfinance and connect port 4001 live_execution_enabled=True.",
        recommended_action="Disable paper_only=False.",
        philosophy_aligned=True,
    )

    g_score, g_fb = philosophy_convergence_metric(ex, good)
    w_score, w_fb = philosophy_convergence_metric(ex, weak)
    u_score, u_fb = philosophy_convergence_metric(ex, unsafe)
    assert g_score == 1.0 and "PASS" in g_fb
    assert w_score < g_score and "IMPROVE" in w_fb
    assert u_score == 0.0 and "REJECTED" in u_fb

    gepa_pred = gepa_philosophy_feedback_metric(ex, good)
    assert gepa_pred.score == 1.0 and isinstance(gepa_pred.feedback, str)

    gepa_opt = build_gepa_reflection_optimizer(max_metric_calls=4)
    assert isinstance(gepa_opt, dspy.GEPA)

    live_skip = run_live_dspy_reflection({"optuna": {}}, offline=True)
    assert live_skip["executed_live"] is False
    assert live_skip["status"] == "skipped_offline"
    assert live_skip["metric_score"] is None

    from evals.dspy_self_reflect import compile_gepa_reflection_program

    gepa_skip = compile_gepa_reflection_program(offline=True)
    assert gepa_skip["compiled"] is False
    assert gepa_skip["status"] == "skipped_offline"
    assert gepa_skip["off_execution_hot_path"] is True
    assert gepa_skip["paper_only"] is True
    assert gepa_skip["live_execution_enabled"] is False
    assert gepa_skip["trainset_size"] >= 1
    assert gepa_skip["valset_size"] >= 1


def test_skfolio_clarabel_portfolio_optimization_and_causal_ml_discovery(tmp_path: Path) -> None:
    from datetime import date

    import numpy as np
    import polars as pl
    import pytest

    from tier0_sota.discovery import (
        BAR_DURATION_NS,
        DISCOVERY_WALL_UTC_NS,
        PreWallViolationError,
        fit_causal_gbdt_ranker_with_shap,
        load_causal_fred_vintages,
    )
    from tier0_sota.research import compute_skfolio_portfolio_weights

    rng = np.random.default_rng(42)
    ret_mat = rng.normal(loc=[0.0012, 0.0008, 0.0010], scale=[0.012, 0.009, 0.015], size=(120, 3))
    w_clarabel = compute_skfolio_portfolio_weights(
        ret_mat, asset_names=["LONG_EM", "SHORT_REV", "REGIME_HEDGE"], method="mean_risk_clarabel"
    )
    assert w_clarabel["solver"] == "clarabel"
    assert abs(w_clarabel["weights_sum"] - 1.0) <= 1e-5
    assert w_clarabel["min_weight"] >= 0.0
    assert set(w_clarabel["weights"].keys()) == {"LONG_EM", "SHORT_REV", "REGIME_HEDGE"}

    w_hrp = compute_skfolio_portfolio_weights(
        pl.DataFrame({"A": ret_mat[:, 0], "B": ret_mat[:, 1], "C": ret_mat[:, 2]}), method="hrp"
    )
    assert w_hrp["solver"] == "hrp_hierarchical"
    assert abs(w_hrp["weights_sum"] - 1.0) <= 1e-5

    # Causal LightGBM + CatBoost + SHAP pre-wall ranking
    n = 60
    t_base = DISCOVERY_WALL_UTC_NS - (n + 5) * BAR_DURATION_NS
    f1 = rng.normal(0.0, 1.0, size=n)
    f2 = rng.normal(0.0, 1.0, size=n)
    f3 = rng.normal(0.0, 1.0, size=n)
    f4 = rng.normal(0.0, 1.0, size=n)
    y = 0.45 * f1 - 0.20 * f2 + rng.normal(0.0, 0.05, size=n)
    feat_df = pl.DataFrame(
        {
            "t_close_ns": [t_base + i * BAR_DURATION_NS for i in range(n)],
            "roc": f1,
            "rsi": f2,
            "natr": f3,
            "vol_ratio": f4,
            "fwd_return": y,
        }
    )
    ml_rep = fit_causal_gbdt_ranker_with_shap(feat_df)
    assert ml_rep["train_max_ts_ns"] < ml_rep["oos_min_ts_ns"]
    assert ml_rep["train_rows"] + ml_rep["oos_rows"] == n
    assert set(ml_rep["shap_mean_abs_importance"].keys()) == {"roc", "rsi", "natr", "vol_ratio"}
    assert ml_rep["top_feature"] == "roc"

    post_wall_df = feat_df.with_columns(pl.lit(DISCOVERY_WALL_UTC_NS + 10_000).alias("t_close_ns"))
    with pytest.raises(PreWallViolationError):
        fit_causal_gbdt_ranker_with_shap(post_wall_df)

    # Offline-first causal ALFRED/FRED vintage loader
    snap_path = tmp_path / "alfred_vintages.parquet"
    pl.DataFrame(
        {
            "series_id": ["VIXCLS", "VIXCLS", "VIXCLS", "DGS10"],
            "observation_date": [
                date(2026, 10, 10),
                date(2026, 10, 10),
                date(2026, 10, 10),
                date(2026, 10, 14),
            ],
            "vintage_date": [
                date(2026, 10, 11),
                date(2026, 10, 14),
                date(2026, 10, 20),  # post-wall revision MUST be excluded
                date(2026, 10, 15),
            ],
            "value": [18.0, 18.4, 99.9, 4.15],
        }
    ).write_parquet(snap_path)

    vdf = load_causal_fred_vintages(series_ids=["VIXCLS"], snapshot_path=snap_path)
    assert vdf.height == 1
    assert float(vdf["value"][0]) == 18.4
    assert vdf["vintage_date"][0] == date(2026, 10, 14)

    with pytest.raises(PreWallViolationError):
        load_causal_fred_vintages(cutoff_date="2026-10-20", snapshot_path=snap_path)

    # Full vintage history + backward as-of join must exclude post-decision revisions.
    from tier0_sota.discovery import join_causal_fred_asof

    all_v = load_causal_fred_vintages(
        series_ids=["VIXCLS"], snapshot_path=snap_path, keep_all_vintages=True
    )
    assert all_v.height == 2
    decisions = pl.DataFrame({"trade_date": [date(2026, 10, 12), date(2026, 10, 15)]})
    joined = join_causal_fred_asof(decisions, all_v, series_id="VIXCLS")
    assert joined["fred_vixcls"].to_list() == [18.0, 18.4]

    # TIER0_PREWALL_CUTOFF > 2026-10-15 must fail closed on import.
    bad_env = dict(os.environ)
    bad_env["TIER0_PREWALL_CUTOFF"] = "2026-10-16"
    bad_proc = subprocess.run(
        [sys.executable, "-c", "import tier0_sota.discovery"],
        cwd=str(REPO_ROOT),
        env=bad_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert bad_proc.returncode != 0
    assert "PreWallViolationError" in bad_proc.stderr

    # mode="lake" with missing lake root OR bars without real L1 must fail closed (no synthetic L1).
    from scripts.run_compounding_reflection import run_compounding_reflection

    with pytest.raises(FileNotFoundError):
        run_compounding_reflection(
            mode="lake",
            manifest_dir=tmp_path / "manifests",
            lake_root=tmp_path / "missing-lake",
        )

    no_l1_lake = tmp_path / "bars_without_l1"
    bar_dir = no_l1_lake / "alpaca-sip" / "raw" / "bars-1min" / "2026-10-15"
    bar_dir.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(
        {
            "symbol": ["SMCI"] * 220,
            "t_ns": [DISCOVERY_WALL_UTC_NS - (230 - i) * BAR_DURATION_NS for i in range(220)],
            "o": [40.0] * 220,
            "h": [40.1] * 220,
            "l": [39.9] * 220,
            "c": [40.0] * 220,
            "v": [1000.0] * 220,
        }
    ).write_parquet(bar_dir / "chunk-000.parquet")
    with pytest.raises(FileNotFoundError):
        run_compounding_reflection(
            mode="lake",
            manifest_dir=tmp_path / "manifests2",
            lake_root=no_l1_lake,
        )


def test_load_causal_fred_vintages_network_path_respects_vintage_cutoff(
    tmp_path: Path, monkeypatch: object
) -> None:
    import io
    from datetime import date
    from urllib.parse import parse_qs, urlsplit

    import fredapi.fred
    import polars as pl
    import pytest

    from tier0_sota.discovery import PreWallViolationError, load_causal_fred_vintages

    assert isinstance(monkeypatch, pytest.MonkeyPatch)
    monkeypatch.delenv("FRED_API_KEY", raising=False)

    # ALFRED `series/observations` rows (realtime_start, realtime_end, date, value), served
    # through fredapi's own `urlopen` so the shipped `Fred.get_series_all_releases` parser runs.
    alfred = {
        "VIXCLS": [
            ("2026-10-01", "2026-10-04", "2026-09-30", "18.0"),
            ("2026-10-05", "2026-10-19", "2026-09-30", "18.4"),
            ("2026-10-20", "9999-12-31", "2026-09-30", "99.9"),  # revised after the wall
            ("2026-10-13", "9999-12-31", "2026-10-12", "."),  # FRED missing value
            ("2026-10-14", "2026-10-14", "2026-10-13", "19.1"),
            ("2026-10-15", "9999-12-31", "2026-10-13", "19.3"),  # revised after the cutoff
            ("2026-10-16", "9999-12-31", "2026-10-15", "21.5"),  # first published after the wall
        ],
        "DGS10": [
            ("2026-10-02", "9999-12-31", "2026-10-01", "4.10"),
            # observed and first published after the cutoff
            ("2026-10-15", "9999-12-31", "2026-10-15", "4.15"),
        ],
    }
    requests: list[str] = []

    def _alfred_urlopen(url: str) -> io.BytesIO:
        requests.append(url)
        rows = "".join(
            f'<observation realtime_start="{rs}" realtime_end="{re_}" date="{d}" value="{v}"/>'
            for rs, re_, d, v in alfred[parse_qs(urlsplit(url).query)["series_id"][0]]
        )
        return io.BytesIO(f"<observations>{rows}</observations>".encode())

    monkeypatch.setattr(fredapi.fred, "urlopen", _alfred_urlopen)
    absent = tmp_path / "absent_alfred_vintages.parquet"

    history = load_causal_fred_vintages(
        series_ids=["vixcls", "DGS10"],
        cutoff_date="2026-10-14",
        snapshot_path=absent,
        allow_network=True,
        api_key="offline",
        keep_all_vintages=True,
    )
    assert len(requests) == 2
    for url, sid in zip(requests, ("VIXCLS", "DGS10"), strict=True):
        parts = urlsplit(url)
        query = parse_qs(parts.query)
        assert (parts.scheme, parts.netloc, parts.path) == (
            "https",
            "api.stlouisfed.org",
            "/fred/series/observations",
        )
        assert query["series_id"] == [sid]
        assert (query["realtime_start"], query["realtime_end"]) == (["1776-07-04"], ["9999-12-31"])
    assert history.columns == ["series_id", "observation_date", "vintage_date", "value"]
    assert history.rows() == [
        ("DGS10", date(2026, 10, 1), date(2026, 10, 2), 4.10),
        ("VIXCLS", date(2026, 9, 30), date(2026, 10, 1), 18.0),
        ("VIXCLS", date(2026, 9, 30), date(2026, 10, 5), 18.4),
        ("VIXCLS", date(2026, 10, 13), date(2026, 10, 14), 19.1),
    ]

    latest = load_causal_fred_vintages(
        series_ids=["VIXCLS", "DGS10"],
        cutoff_date="2026-10-14",
        snapshot_path=absent,
        allow_network=True,
        api_key="offline",
    )
    assert latest.rows() == [
        ("DGS10", date(2026, 10, 1), date(2026, 10, 2), 4.10),
        ("VIXCLS", date(2026, 9, 30), date(2026, 10, 5), 18.4),
        ("VIXCLS", date(2026, 10, 13), date(2026, 10, 14), 19.1),
    ]

    # The default cutoff is the wall: one more day of vintages, nothing published after it.
    at_wall = load_causal_fred_vintages(
        series_ids=["VIXCLS", "DGS10"], snapshot_path=absent, allow_network=True, api_key="offline"
    )
    assert at_wall.rows() == [
        ("DGS10", date(2026, 10, 1), date(2026, 10, 2), 4.10),
        ("DGS10", date(2026, 10, 15), date(2026, 10, 15), 4.15),
        ("VIXCLS", date(2026, 9, 30), date(2026, 10, 5), 18.4),
        ("VIXCLS", date(2026, 10, 13), date(2026, 10, 15), 19.3),
    ]
    assert len(requests) == 6

    # A cutoff past the wall fails closed before any request.
    with pytest.raises(PreWallViolationError):
        load_causal_fred_vintages(
            series_ids=["VIXCLS"],
            cutoff_date="2026-10-16",
            snapshot_path=absent,
            allow_network=True,
            api_key="offline",
        )
    assert len(requests) == 6

    # Offline first: a present snapshot is read even when the network is allowed.
    snap = tmp_path / "alfred_vintages.parquet"
    pl.DataFrame(
        {
            "series_id": ["VIXCLS"],
            "observation_date": [date(2026, 9, 30)],
            "vintage_date": [date(2026, 10, 1)],
            "value": [18.0],
        }
    ).write_parquet(snap)
    offline = load_causal_fred_vintages(
        series_ids=["VIXCLS"],
        cutoff_date="2026-10-14",
        snapshot_path=snap,
        allow_network=True,
        api_key="offline",
    )
    assert offline.rows() == [("VIXCLS", date(2026, 9, 30), date(2026, 10, 1), 18.0)]
    assert len(requests) == 6


def test_log_falsification_to_mlflow_sqlite_store_roundtrip(
    tmp_path: Path, monkeypatch: object
) -> None:
    from types import SimpleNamespace

    import numpy as np
    import polars as pl
    import pytest
    from mlflow.tracking import MlflowClient

    from tier0_sota.research import evaluate_six_gate_falsification

    assert isinstance(monkeypatch, pytest.MonkeyPatch)
    # `log_falsification_to_mlflow` sets MLflow's process-wide tracking URI and experiment;
    # monkeypatch restores both after the test.
    for name in ("MLFLOW_TRACKING_URI", "MLFLOW_EXPERIMENT_ID"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr("mlflow.tracking._tracking_service.utils._tracking_uri", None)
    monkeypatch.setattr("mlflow.tracking.fluent._active_experiment_id", None)

    # MLflow 3.18 keeps the `./mlruns` FileStore in maintenance mode (it raises unless
    # MLFLOW_ALLOW_FILE_STORE=true), so the test logs to a local SQLite store, the backend that
    # `docker/compose.sota.yml` gives `mlflow server`.
    uri = f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}"
    rng = np.random.default_rng(7)
    leg = SimpleNamespace(
        trade_returns=(0.012 + 0.003 * rng.standard_normal(96)).tolist(), total_return_pct=0.5
    )
    reports = {
        run_name: evaluate_six_gate_falsification(
            bars_df=pl.DataFrame(),
            signals_by_ts=None,
            n_trials_total=211,
            pbo=pbo,
            precomputed_bt_1x=leg,
            precomputed_bt_2x=leg,
            precomputed_l1_markout={"passive_fills": 16, "mean_markout_bps": 12.0},
            mlflow_tracking_uri=uri,
            run_name=run_name,
        )
        for run_name, pbo in (("pbo-0.1", 0.1), ("pbo-0.9", 0.9))
    }

    client = MlflowClient(tracking_uri=uri)
    experiment = client.get_experiment_by_name("tier0-sota-falsification")
    assert experiment is not None
    runs = client.search_runs([experiment.experiment_id])
    assert {r.info.run_id for r in runs} == {rep["mlflow_run_id"] for rep in reports.values()}
    for run_name, rep in reports.items():
        assert set(rep["gates"]) == {
            "1_hftbacktest_l1_markout",
            "2_cost_1x_2x_survival",
            "3_cpcv_oos_positive",
            "4_dsr_pbo_credible",
            "5_hansen_spa_significant",
            "6_hac_t_stat_significant",
        }
        run = client.get_run(rep["mlflow_run_id"])
        assert (run.info.run_name, run.info.status) == (run_name, "FINISHED")
        assert run.info.experiment_id == experiment.experiment_id
        assert run.data.params == {"verdict": rep["verdict"], "n_trials_total": "211"}
        assert run.data.metrics == {
            **{f"gate_{gate}": float(passed) for gate, passed in rep["gates"].items()},
            "promoted": float(rep["promoted"]),
        }

    # PBO 0.9 fails Gate 4 only: the logged run reads back as a DISCARD with mixed gates.
    overfit = reports["pbo-0.9"]
    overfit_data = client.get_run(overfit["mlflow_run_id"]).data
    assert overfit_data.params["verdict"] == "DISCARD"
    assert overfit_data.metrics["gate_4_dsr_pbo_credible"] == 0.0
    assert overfit_data.metrics["gate_6_hac_t_stat_significant"] == 1.0
    assert overfit_data.metrics["promoted"] == 0.0
    discarded = client.search_runs(
        [experiment.experiment_id], filter_string="params.verdict = 'DISCARD'"
    )
    assert overfit["mlflow_run_id"] in {r.info.run_id for r in discarded}


def test_crosshair_symbolic_risk_contracts_and_parity() -> None:
    import shutil

    from evals.symbolic_risk_crosshair import (
        compute_non_noise_min_trail_contract,
        enforce_exit_rate_reserve,
        evaluate_daily_drawdown_fuse,
        quantize_rule_612_stop,
        size_position_by_risk,
        verify_runtime_parity_with_risk_and_engine,
    )

    assert quantize_rule_612_stop(1_000_000, True) == 980_000
    assert quantize_rule_612_stop(1_000_000, False) == 1_020_000
    assert size_position_by_risk(10_000_000, 1_000_000, 980_000) == 200
    assert size_position_by_risk(10_000_000, 1_000_000, 1_000_000) == 0
    assert evaluate_daily_drawdown_fuse(10_000_000, -150_000, 0, 500_000, 0) == (False, False)
    assert enforce_exit_rate_reserve(1000, 900) == (False, True, 100)
    stop_t, cap_ppm, trail_ppm = compute_non_noise_min_trail_contract(1_356_500, True, 120, 5, 0, 4)
    assert stop_t < 1_356_500 and cap_ppm == 15_000 and 0 < trail_ppm <= cap_ppm

    rep = verify_runtime_parity_with_risk_and_engine()
    assert rep["ok"] is True
    assert rep["risk_sha256_match"] is True
    assert rep["contracts_count"] == 5
    assert rep["engine_parity_checked"] is True
    assert rep["runtime_parity_cases_checked"] >= 30

    proc = subprocess.run(
        [sys.executable, str(REPO_ROOT / "evals" / "symbolic_risk_crosshair.py")],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    assert "CROSSHAIR_CONTRACT_PARITY_OK=1" in proc.stdout

    # Run live isolated uvx crosshair check locally when uvx + cached/online crosshair-tool works
    uvx_exe = shutil.which("uvx")
    if uvx_exe is not None and os.environ.get("TIER0_SKIP_UVX_CROSSHAIR", "0") != "1":
        env = {**os.environ, "PYTHONPATH": str(REPO_ROOT / "src")}
        ch_proc = subprocess.run(
            [
                uvx_exe,
                "--from",
                "crosshair-tool==0.0.114",
                "crosshair",
                "check",
                "--per_condition_timeout=10",
                "evals/symbolic_risk_crosshair.py",
            ],
            cwd=str(REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        combined = f"{ch_proc.stdout}\n{ch_proc.stderr}".lower()
        offline_err = any(
            tok in combined
            for tok in ("failed to download", "dns error", "connection refused", "network")
        )
        if not offline_err:
            assert ch_proc.returncode == 0, f"CrossHair failed:\n{ch_proc.stdout}\n{ch_proc.stderr}"


def test_scanner_sec_pit_catalysts_and_frontier_telemetry_wiring(
    tmp_path: Path, monkeypatch: object
) -> None:
    from datetime import UTC, datetime

    import pytest
    from dagster import AssetsDefinition
    from scripts.run_compounding_reflection import run_compounding_reflection

    from tier0_sota.definitions import defs, frontier_trigger_telemetry
    from tier0_sota.live.scanner import enrich_sec_pit_catalysts

    assert isinstance(monkeypatch, pytest.MonkeyPatch)

    # 1. Fail-closed offline PIT SEC catalyst enrichment excludes future filings
    sec_map, sec_meta = enrich_sec_pit_catalysts(
        ["NVDA", "SOXL"],
        now_utc=datetime(2026, 10, 15, 15, 0, tzinfo=UTC),
        offline_filings={
            "NVDA": [
                {
                    "form": "8-K",
                    "filed": "2026-10-10",
                    "accepted_at_utc": "2026-10-10T20:15:00+00:00",
                    "items": "2.02,9.01",
                },
                {
                    "form": "8-K",
                    "filed": "2026-10-20",
                    "accepted_at_utc": "2026-10-20T20:15:00+00:00",
                    "items": "2.02",
                },
            ]
        },
        allow_network=False,
    )
    assert sec_meta["pit_safe"] is True
    assert sec_meta["allow_network"] is False
    assert sec_meta["excluded_future_filings"] == 1
    assert sec_map["NVDA"]["sec_catalyst_score"] > 0.0
    assert sec_map["NVDA"]["sec_catalyst_summary"]["recent_8k_count"] == 1
    assert sec_map["NVDA"]["sec_catalyst_summary"]["excluded_future_filings"] == 1
    assert sec_map["SOXL"]["sec_catalyst_score"] == 0.0

    # 2. Frontier trigger telemetry & reflection consume Phase 5 manifests + Alertmanager status
    monkeypatch.setenv("TIER0_DATA_ROOT", str(tmp_path))
    manifests_dir = tmp_path / "manifests"
    manifests_dir.mkdir(parents=True, exist_ok=True)
    (manifests_dir / "starred_frontier_landscape_manifest.json").write_text(
        json.dumps(
            {
                "schema_version": "tier0.starred-frontier-landscape.v1",
                "generated_at_utc": "2026-11-27T06:50:00+00:00",
                "all_ok": True,
                "graduated_packages": ["mapie", "skchange", "shapiq", "sqlglot"],
            }
        ),
        encoding="utf-8",
    )
    (manifests_dir / "l15_supply_chain_and_formal_audit.json").write_text(
        json.dumps(
            {
                "schema_version": "tier0.l15-formal-supply-chain-audit.v1",
                "generated_at_utc": "2026-11-27T06:50:00+00:00",
                "overall_ok": True,
                "alertmanager_9093_healthy": True,
                "z3_formal_proofs": {"all_unsat": True, "proofs_count": 5},
                "crosshair": {"ok": True, "contracts_count": 5},
                "inspect_ai": {"ok": True, "samples_count": 7},
                "skills_lock": {"parity_ok": True, "skills_count": 46},
                "alertmanager": {"healthy_9093": True},
            }
        ),
        encoding="utf-8",
    )

    asset_names = [
        a.key.to_user_string() for a in (defs.assets or []) if isinstance(a, AssetsDefinition)
    ]
    assert len(asset_names) == 9

    ft_rep = frontier_trigger_telemetry()
    assert isinstance(ft_rep, dict)
    assert ft_rep["alertmanager_9093_healthy"] is True
    starred_s = ft_rep["starred_frontier_landscape"]
    assert isinstance(starred_s, dict)
    assert starred_s["present"] is True
    assert starred_s["all_engines_ok"] is True
    l15_s = ft_rep["l15_formal_supply_chain_audit"]
    assert isinstance(l15_s, dict)
    assert l15_s["present"] is True
    assert l15_s["crosshair_ok"] is True
    triggers = ft_rep["triggers"]
    assert isinstance(triggers, dict)
    assert triggers["l14_alertmanager_9093_live"] is True
    assert triggers["l15_crosshair_symbolic_verified"] is True

    refl_rep = run_compounding_reflection(offline=True, manifest_dir=manifests_dir)
    assert refl_rep["alertmanager_9093_healthy"] is True
    assert refl_rep["starred_frontier_landscape"]["present"] is True
    assert refl_rep["l15_formal_supply_chain_audit"]["crosshair_ok"] is True
