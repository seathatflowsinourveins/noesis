"""Tests for L1/L2/L5/L12/L13 Starred Repos & Frontier Quant Convergence helpers."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from tier0_sota import discovery as disc
from tier0_sota import research as res


def test_frontier_helpers_exported_in_all() -> None:
    for name in (
        "validate_pit_duckdb_sql",
        "load_causal_sec_catalysts",
        "detect_skchange_regime_anomalies",
        "compute_shapiq_interactions",
    ):
        assert name in disc.__all__
        assert callable(getattr(disc, name))

    for name in (
        "estimate_doubleml_plr_causal_effect",
        "fit_conformal_excursion_intervals",
        "run_starred_frontier_landscape_benchmark",
    ):
        assert name in res.__all__
        assert callable(getattr(res, name))


def test_frontier_lazy_imports_honored_adr0026() -> None:
    probe = (
        "import json, sys; "
        "import tier0_sota.discovery, tier0_sota.research; "
        "heavy = ['doubleml', 'mapie', 'skchange', 'sqlglot', 'edgar', "
        "'lightgbm', 'catboost', 'shap', 'skfolio']; "
        "print(json.dumps([m for m in heavy if m in sys.modules]))"
    )
    proc = subprocess.run(
        [sys.executable, "-c", probe],
        env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
        capture_output=True,
        text=True,
        check=True,
    )
    assert json.loads(proc.stdout.strip()) == []


def test_validate_pit_duckdb_sql_accepts_safe_and_refuses_mutation_and_lookahead() -> None:
    safe = disc.validate_pit_duckdb_sql(
        "WITH filtered AS (SELECT symbol, c FROM bars WHERE t_ns <= 1792108799999999999) "
        "SELECT symbol, AVG(c) AS mean_c FROM filtered GROUP BY symbol"
    )
    assert safe["ok"] is True
    assert safe["pit_safe"] is True
    assert safe["tables"] == ["bars"]
    assert safe["violations"] == []
    assert "SELECT" in safe["normalized_sql"]

    for mut_sql in (
        "DROP TABLE bars",
        "DELETE FROM bars WHERE symbol = 'NVDA'",
        "UPDATE bars SET c = 1.0 WHERE symbol = 'NVDA'",
        "INSERT INTO bars VALUES ('NVDA', 100.0)",
        "ALTER TABLE bars ADD COLUMN x INT",
        "CREATE TABLE leak AS SELECT * FROM bars",
        "SELECT 1; DROP TABLE bars",
    ):
        out = disc.validate_pit_duckdb_sql(mut_sql, read_only=True, require_pit_safe=True)
        assert out["ok"] is False, f"Expected mutation refusal for: {mut_sql}"
        assert out["violations"]

    for look_sql in (
        "SELECT symbol, CURRENT_TIMESTAMP FROM bars",
        "SELECT symbol, NOW() FROM bars",
        "SELECT symbol, CURRENT_DATE FROM bars",
        "SELECT symbol FROM bars WHERE trade_date <= TODAY()",
    ):
        out = disc.validate_pit_duckdb_sql(look_sql, read_only=True, require_pit_safe=True)
        assert out["ok"] is False, f"Expected lookahead refusal for: {look_sql}"
        assert out["pit_safe"] is False
        assert any(v.startswith("lookahead_wall_clock_function:") for v in out["violations"])

    empty = disc.validate_pit_duckdb_sql("   ")
    assert empty["ok"] is False
    assert "empty_sql" in empty["violations"]


def test_load_causal_sec_catalysts_enforces_strict_pit_and_fail_closed(tmp_path: Path) -> None:
    offline = {
        "NVDA": [
            {
                "form": "8-K",
                "filed": "2026-10-10",
                "accepted_at_utc": "2026-10-10T20:15:00Z",
                "items": "2.02,9.01",
            },
            {
                "form": "4",
                "filed": "2026-10-14",
                "accepted_at_utc": "2026-10-14T21:00:00Z",
                "items": "",
            },
            {
                "form": "8-K",
                "filed": "2026-10-16",
                "accepted_at_utc": "2026-10-16T12:00:00Z",
                "items": "2.02",
            },
        ],
        "AMD": [
            {
                "form": "10-Q",
                "filed": "2026-10-15",
                "accepted_at_utc": "2026-10-15T23:59:59Z",
                "items": "",
            },
            {
                "form": "8-K",
                "filed": "2026-10-15",
                "accepted_at_utc": "2026-10-16T00:00:01Z",
                "items": "8.01",
            },
        ],
    }

    rep = disc.load_causal_sec_catalysts(
        ["nvda", "amd", "pltr"],
        as_of_utc="2026-10-15T23:59:59+00:00",
        offline_filings=offline,
        allow_network=False,
    )
    assert rep["pit_safe"] is True
    assert rep["prewall_compliant"] is True
    assert rep["excluded_future_filings"] == 2
    assert rep["total_accepted_filings"] == 3

    nvda = rep["by_symbol"]["NVDA"]
    assert nvda["recent_8k_count"] == 1
    assert nvda["insider_form4_count"] == 1
    assert nvda["latest_form"] == "4"  # the newest accepted filing, not the first in the list
    assert nvda["excluded_future_filings"] == 1
    assert nvda["catalyst_score"] == 50.0  # 28 (8-K) + 10 (material 2.02) + 12 (Form 4)
    assert nvda["pit_safe"] is True

    amd = rep["by_symbol"]["AMD"]
    assert amd["recent_10q_10k_count"] == 1
    assert amd["recent_8k_count"] == 0
    assert amd["excluded_future_filings"] == 1
    assert amd["catalyst_score"] == 18.0

    pltr = rep["by_symbol"]["PLTR"]
    assert pltr["catalyst_score"] == 0.0
    assert pltr["accepted_filings_count"] == 0

    # Fail-closed empty offline cache when parquet dir has no tables and allow_network=False
    empty_rep = disc.load_causal_sec_catalysts(
        ["NVDA"],
        as_of_utc="2026-10-15T23:59:59Z",
        allow_network=False,
        parquet_dir=tmp_path,
    )
    assert empty_rep["pit_safe"] is True
    assert empty_rep["source"] == "offline_empty_fail_closed"
    assert empty_rep["by_symbol"]["NVDA"]["catalyst_score"] == 0.0


def test_detect_skchange_regime_anomalies_detects_breaks_and_anomalies() -> None:
    rng = np.random.default_rng(42)
    regime_series = np.concatenate(
        [
            rng.normal(0.0, 0.004, 40),
            rng.normal(0.035, 0.012, 20),
            rng.normal(-0.025, 0.005, 40),
        ]
    )
    rep = disc.detect_skchange_regime_anomalies(regime_series, min_segment_length=5)
    assert rep["n_observations"] == 100
    assert rep["n_changepoints"] >= 2
    assert any(37 <= cp <= 43 for cp in rep["changepoints"])
    assert any(57 <= cp <= 63 for cp in rep["changepoints"])
    assert rep["skchange_version"] != "unknown"

    # Volatility burst anomaly in middle should be captured by CAPA
    vol_burst = np.concatenate(
        [
            rng.normal(0.0, 0.002, 50),
            rng.normal(0.0, 0.020, 15),
            rng.normal(0.0, 0.002, 50),
        ]
    )
    rep_vol = disc.detect_skchange_regime_anomalies(vol_burst, min_segment_length=5)
    assert rep_vol["n_anomaly_segments"] >= 1
    assert any(45 <= seg["start"] <= 55 for seg in rep_vol["anomaly_segments"])

    # Recent regime break near end should set latest_regime_break=True
    recent = np.concatenate([rng.normal(0.0, 0.003, 70), rng.normal(-0.030, 0.015, 10)])
    rep_rec = disc.detect_skchange_regime_anomalies(recent, min_segment_length=5)
    assert rep_rec["latest_regime_break"] is True

    # Flat noise should not hallucinate structural breaks
    flat = rng.normal(0.0, 0.004, 80)
    rep_flat = disc.detect_skchange_regime_anomalies(flat, min_segment_length=5)
    assert rep_flat["n_changepoints"] == 0
    assert rep_flat["latest_regime_break"] is False


def test_compute_shapiq_interactions_extracts_synergistic_pair() -> None:
    import lightgbm as lgb

    rng = np.random.default_rng(7)
    x = rng.normal(size=(160, 4))
    # Inject strong synergistic interaction between feature 0 (rvol) and feature 2 (gap_range)
    y = 0.01 + 0.002 * x[:, 0] + 0.015 * (x[:, 0] * x[:, 2]) + rng.normal(0.0, 0.001, size=160)
    x = np.column_stack([x, np.zeros(160)])  # the model never uses "flat", so it has no pair
    fnames = ["rvol", "vbr", "gap_range", "trf_darkpool", "flat"]

    model = lgb.LGBMRegressor(
        n_estimators=24,
        max_depth=3,
        num_leaves=7,
        learning_rate=0.08,
        min_child_samples=5,
        n_jobs=2,
        random_state=42,
        verbosity=-1,
    )
    model.fit(x[:120], y[:120])

    rep = disc.compute_shapiq_interactions(
        model,
        x[:120],
        x[120:],
        fnames,
        max_order=2,
        max_eval_rows=16,
    )
    assert rep["index"] == "k-SII"
    assert rep["max_order"] == 2
    assert rep["explainer_backend"] == "TreeExplainer"
    assert rep["n_eval_rows"] == 16
    assert rep["top_interaction"] is not None
    assert set(rep["top_interaction"]["features"]) == {"rvol", "gap_range"}
    assert rep["top_interaction"]["mean_abs_interaction"] > 0.0
    assert rep["shap_version"]
    # What shapiq 1.9.0 gave for this model and these rows, rounded to six decimals:
    # the mean absolute and the mean signed k-SII value of each pair.
    from_shapiq = {
        "rvol x gap_range": [0.002564, -0.001537],
        "rvol x vbr": [0.001333, 0.000395],
        "rvol x trf_darkpool": [0.000175, -0.000111],
        "vbr x trf_darkpool": [0.0001, -0.00001],
        "gap_range x trf_darkpool": [0.000084, -0.000028],
        "vbr x gap_range": [0.000066, 0.000022],
    }
    pairs = rep["pairwise_interactions"]
    got = {p["pair"]: [p["mean_abs_interaction"], p["mean_signed_interaction"]] for p in pairs}
    assert list(got) == list(from_shapiq)
    np.testing.assert_allclose(list(got.values()), list(from_shapiq.values()), rtol=0, atol=2e-6)
    assert rep["main_effects"] == pytest.approx(
        dict(zip(fnames, [0.001195, 0.001073, 0.001468, 0.000254, 0.0], strict=True)), abs=2e-6
    )
    with pytest.raises(ValueError, match="max_order=2"):
        disc.compute_shapiq_interactions(model, x[:120], x[120:136], fnames, max_order=1)
    with pytest.raises(ValueError, match="Feature count mismatch"):
        disc.compute_shapiq_interactions(model, x[:120, :3], x[120:136, :3], fnames[:3])
    native = disc.compute_shapiq_interactions(
        model.booster_, x[:120], x[120:], fnames, max_eval_rows=16
    )
    assert native == rep


def test_compute_shapiq_interactions_averages_over_all_rows() -> None:
    import lightgbm as lgb

    # In the half of the rows with a = 0, "a" and the pair have no effect. In the others it is 0.5.
    # shapiq left the zeros out of its result, so the means were 0.5 instead of 0.25.
    x = np.array([[a, b] for a in (-1.0, 0.0, 0.0, 1.0) for b in (0.0, 1.0)] * 30)
    model = lgb.LGBMRegressor(n_estimators=1, learning_rate=1.0, n_jobs=1, verbosity=-1)
    model.fit(x, (x[:, 0] + 2) * x[:, 1])
    rep = disc.compute_shapiq_interactions(model, x, x[:8], ["a", "b"])
    assert rep["n_eval_rows"] == 8
    assert rep["main_effects"] == {"a": 0.25, "b": 1.0}
    assert rep["top_interaction"]["mean_abs_interaction"] == 0.25


def test_compute_shapiq_interactions_refuses_what_shap_gets_wrong() -> None:
    import lightgbm as lgb

    # shap 0.54.1 gives -0.25 for the row (0, 0) of this model. The right value is +0.25.
    x = np.array([[a, b] for a in (0.0, 1.0) for b in (0.0, 1.0)] * 30)
    options: dict[str, Any] = {"min_child_samples": 1, "n_jobs": 1, "verbosity": -1}
    category = lgb.LGBMRegressor(n_estimators=1, num_leaves=3, learning_rate=1.0, **options)
    category.fit(x, (1 - x[:, 0]) * (1 - x[:, 1]), categorical_feature=[0])
    with pytest.raises(ValueError, match="category splits"):
        disc.compute_shapiq_interactions(category, x, x[:1], ["a", "b"])
    classes = lgb.LGBMClassifier(n_estimators=2, **options).fit(x, x[:, 0] + x[:, 1])
    with pytest.raises(ValueError, match="one score per row"):
        disc.compute_shapiq_interactions(classes, x, x[:1], ["a", "b"])


def test_fit_conformal_excursion_intervals_coverage_and_hard_stop_cap() -> None:
    rng = np.random.default_rng(123)
    n = 180
    x = rng.normal(size=(n, 4))
    # True noise excursion centered around 1.2%..3.0% so upper bounds exceed 2.00% and MUST clamp
    y = np.clip(0.012 + 0.006 * np.abs(x[:, 0]) + rng.normal(0.0, 0.0025, size=n), 0.002, 0.04)

    rep = res.fit_conformal_excursion_intervals(
        x[:90],
        y[:90],
        x[90:135],
        y[90:135],
        x[135:],
        y_eval=y[135:],
        alpha=0.10,
        max_hard_cap_pct=0.02,
    )
    assert rep["method"] == "SplitConformalRegressor"
    assert rep["target_coverage"] == 0.9
    assert rep["risk_cap_enforced"] is True
    assert rep["n_eval"] == 45
    assert len(rep["intervals"]) == 45
    assert all(lo <= hi for lo, hi in rep["intervals"])
    assert rep["mean_interval_width"] > 0.0
    # Finite-sample conformal coverage should be well calibrated around 90%
    assert rep["empirical_coverage"] >= 0.75
    # Hard guardrail: conformal trailing NEVER exceeds 2.00% (risk.py invariant)
    assert rep["max_conformal_trailing_pct"] <= 0.02
    assert all(0.0 < t <= 0.02 for t in rep["conformal_trailing_pct"])
    assert rep["mapie_version"] != "unknown"

    # Must refuse any attempt to loosen max_hard_cap_pct beyond 2.00%
    with pytest.raises(ValueError, match="2.00%"):
        res.fit_conformal_excursion_intervals(
            x[:90],
            y[:90],
            x[90:135],
            y[90:135],
            x[135:],
            alpha=0.10,
            max_hard_cap_pct=0.03,
        )


def test_estimate_doubleml_plr_causal_effect_recovers_purged_treatment() -> None:
    rng = np.random.default_rng(42)
    n = 240
    x = rng.normal(size=(n, 2))
    d = 0.6 * x[:, 0] - 0.3 * x[:, 1] + rng.normal(0.0, 1.0, size=n)
    y = 2.5 * d + 1.2 * x[:, 0] - 0.8 * x[:, 1] + rng.normal(0.0, 0.5, size=n)

    rep = res.estimate_doubleml_plr_causal_effect(
        y,
        d,
        x,
        treatment_name="coil_5d_20d_range_ratio",
        x_names=["spy_ret", "vix_z"],
        n_folds=4,
        purge_gap=4,
    )
    assert rep["method"] == "DoubleMLPLR"
    assert rep["doubleml_version"] != "unknown"
    assert rep["treatment_name"] == "coil_5d_20d_range_ratio"
    assert rep["n_obs"] == n
    assert rep["n_folds"] == 4
    assert rep["n_clusters"] is None
    assert rep["se_type"] == "iid"
    assert rep["purge_unit"] == "row"
    assert rep["purge_gap"] == 4
    assert rep["verified_embargo_gap"] == 4
    assert rep["custom_sample_splitting"] is False
    assert rep["temporally_purged"] is True
    assert abs(float(rep["theta_hat"]) - 2.5) < 0.45
    assert rep["se"] > 0.0
    assert rep["ci95_low"] < rep["theta_hat"] < rep["ci95_high"]
    assert rep["causally_significant_p05"] is True
    assert rep["nuisance_loss_metric_l"] == "rmse"
    assert rep["nuisance_loss_metric_m"] == "rmse"
    assert rep["nuisance_loss_l"] is not None and rep["nuisance_loss_l"] > 0.0
    assert rep["nuisance_loss_m"] is not None and rep["nuisance_loss_m"] > 0.0

    # Non-finite input and constant (unidentified) treatment must fail closed.
    with pytest.raises(ValueError, match="finite"):
        bad_y = y.copy()
        bad_y[0] = np.nan
        res.estimate_doubleml_plr_causal_effect(bad_y, d, x)

    with pytest.raises(ValueError, match="constant"):
        res.estimate_doubleml_plr_causal_effect(y, np.full(n, 2.0), x)

    # Custom smpls must never certify in-sample, overlapping, or unpurged splits as purged.
    all_rows = np.arange(n, dtype=int)
    with pytest.raises(ValueError, match=">= 2 folds"):
        res.estimate_doubleml_plr_causal_effect(
            y, d, x, purge_gap=999, smpls=[(all_rows, all_rows)]
        )

    half = n // 2
    with pytest.raises(ValueError, match="overlapping"):
        res.estimate_doubleml_plr_causal_effect(
            y,
            d,
            x,
            purge_gap=4,
            smpls=[(all_rows, all_rows[:half]), (all_rows, all_rows[half:])],
        )

    with pytest.raises(ValueError, match="violates purge_gap"):
        res.estimate_doubleml_plr_causal_effect(
            y,
            d,
            x,
            purge_gap=5,
            smpls=[(all_rows[half:], all_rows[:half]), (all_rows[:half], all_rows[half:])],
        )


def test_estimate_doubleml_plr_clustered_sessions_reproducibility_and_classifier_loss() -> None:
    from datetime import date, timedelta
    from decimal import Decimal

    import lightgbm as lgb

    rng = np.random.default_rng(101)
    n_sessions = 40
    syms_per_session = 5
    session_idx = np.repeat(np.arange(n_sessions, dtype=int), syms_per_session)
    base_day = date(2026, 8, 1)
    session_dates = [(base_day + timedelta(days=int(s))).isoformat() for s in session_idx]
    n = session_idx.size

    # Correlated session shocks so naive iid SEs would severely understate variance.
    x = rng.normal(size=(n, 2))
    shock_d = rng.normal(0.0, 0.8, size=n_sessions)[session_idx]
    shock_y = rng.normal(0.0, 1.2, size=n_sessions)[session_idx]
    d = 0.5 * x[:, 0] + shock_d + rng.normal(0.0, 0.25, size=n)
    y = 2.0 * d + 1.0 * x[:, 1] + shock_y + rng.normal(0.0, 0.25, size=n)

    # Spy regressor verifies each fold's training set has exact session-purged row counts
    # and never straddles session boundaries (40 sessions / 4 folds = 10 test sessions/fold,
    # purge_gap=2 sessions => edge folds drop 12 sessions [28*5=140 rows], middle drop 14 [130]).
    seen_fit_sizes: list[int] = []

    class _SpyLGBM(lgb.LGBMRegressor):
        def fit(self, *args: Any, **kwargs: Any) -> _SpyLGBM:
            y_arg = args[1] if len(args) > 1 else kwargs["y"]
            seen_fit_sizes.append(len(y_arg))
            super().fit(*args, **kwargs)
            return self

    spy_l = _SpyLGBM(n_estimators=16, max_depth=3, num_leaves=7, random_state=7, verbosity=-1)
    spy_m = _SpyLGBM(n_estimators=16, max_depth=3, num_leaves=7, random_state=7, verbosity=-1)
    rep_1x = res.estimate_doubleml_plr_causal_effect(
        y,
        d,
        x,
        cluster_ids=session_dates,
        n_folds=4,
        purge_gap=2,
        ml_l=spy_l,
        ml_m=spy_m,
        random_state=7,
    )
    assert rep_1x["se_type"] == "cluster"
    assert rep_1x["purge_unit"] == "cluster"
    assert rep_1x["n_clusters"] == n_sessions
    assert rep_1x["verified_embargo_gap"] == 2
    assert rep_1x["temporally_purged"] is True
    assert abs(float(rep_1x["theta_hat"]) - 2.0) < 0.6
    assert seen_fit_sizes == [140, 130, 130, 140, 140, 130, 130, 140]

    # Repeating every panel observation 10x within the same trading sessions must preserve
    # cluster-robust SE (must NOT shrink by 1/sqrt(10) as iid SE would).
    rep_10x = res.estimate_doubleml_plr_causal_effect(
        np.repeat(y, 10),
        np.repeat(d, 10),
        np.repeat(x, 10, axis=0),
        cluster_ids=np.repeat(session_dates, 10),
        n_folds=4,
        purge_gap=2,
        ml_l=lgb.LGBMRegressor(
            n_estimators=16, max_depth=3, num_leaves=7, random_state=7, verbosity=-1
        ),
        ml_m=lgb.LGBMRegressor(
            n_estimators=16, max_depth=3, num_leaves=7, random_state=7, verbosity=-1
        ),
        random_state=7,
    )
    assert rep_10x["se_type"] == "cluster"
    assert abs(float(rep_10x["se"]) - float(rep_1x["se"])) / float(rep_1x["se"]) < 0.15

    # Custom smpls leaking one session across train and test must be rejected.
    bad_te0 = np.arange(0, 102, dtype=int)  # splits session 20 (rows 100..104)
    bad_te1 = np.arange(102, n, dtype=int)
    with pytest.raises(ValueError, match="leaks cluster/session"):
        res.estimate_doubleml_plr_causal_effect(
            y,
            d,
            x,
            cluster_ids=session_dates,
            smpls=[(bad_te1, bad_te0), (bad_te0, bad_te1)],
        )

    # Default (purge_gap=0) fit must be strictly reproducible for a fixed random_state.
    rep_a = res.estimate_doubleml_plr_causal_effect(
        y, d, x, n_folds=4, purge_gap=0, random_state=42
    )
    rep_b = res.estimate_doubleml_plr_causal_effect(
        y, d, x, n_folds=4, purge_gap=0, random_state=42
    )
    assert rep_a["temporally_purged"] is False
    assert rep_a["theta_hat"] == rep_b["theta_hat"]
    assert rep_a["se"] == rep_b["se"]
    assert rep_a["p_value"] == rep_b["p_value"]

    # Binary treatment with classifier ml_m must report log_loss honestly (never RMSE).
    d_bin = (x[:, 0] + rng.normal(0.0, 0.8, size=n) > 0.0).astype(float)
    y_bin = 1.5 * d_bin + 0.8 * x[:, 0] + rng.normal(0.0, 0.5, size=n)
    clf_m = lgb.LGBMClassifier(
        n_estimators=16, max_depth=3, num_leaves=7, random_state=42, verbosity=-1
    )
    rep_clf = res.estimate_doubleml_plr_causal_effect(
        y_bin,
        d_bin,
        x,
        n_folds=4,
        purge_gap=0,
        ml_m=clf_m,
        random_state=42,
    )
    assert rep_clf["nuisance_loss_metric_l"] == "rmse"
    assert rep_clf["nuisance_loss_metric_m"] == "log_loss"
    assert rep_clf["nuisance_loss_m"] is not None and rep_clf["nuisance_loss_m"] > 0.0

    # Legacy _estimator_type="classifier" without ClassifierMixin tags runs RMSE in DoubleML
    # and must NOT be mislabeled as log_loss.
    base_estimator_cls: Any = next(
        cls for cls in lgb.LGBMModel.__mro__ if cls.__name__ == "BaseEstimator"
    )

    class _LegacyAttrEstimator(base_estimator_cls):
        _estimator_type = "classifier"

        def fit(self, X: Any, y_target: Any) -> _LegacyAttrEstimator:
            self._mean = float(np.mean(y_target))
            return self

        def predict(self, X: Any) -> np.ndarray:
            return np.full(len(X), self._mean, dtype=float)

    rep_legacy = res.estimate_doubleml_plr_causal_effect(
        y_bin,
        d_bin,
        x,
        n_folds=4,
        purge_gap=0,
        ml_m=_LegacyAttrEstimator(),
        random_state=42,
    )
    assert rep_legacy["nuisance_loss_metric_m"] == "rmse"

    # Unordered/interleaved cluster_ids (even sessions then odd sessions) must rank
    # chronologically so adjacent sessions (0 vs 1) are never falsely certified as purged.
    even_rows = np.flatnonzero(session_idx % 2 == 0)
    odd_rows = np.flatnonzero(session_idx % 2 == 1)
    perm_order = np.concatenate([even_rows, odd_rows])
    unordered_sessions = session_idx[perm_order]
    half_len = n // 2
    with pytest.raises(ValueError, match="violates purge_gap"):
        res.estimate_doubleml_plr_causal_effect(
            y[perm_order],
            d[perm_order],
            x[perm_order],
            cluster_ids=unordered_sessions,
            purge_gap=2,
            smpls=[
                (np.arange(half_len, n, dtype=int), np.arange(0, half_len, dtype=int)),
                (np.arange(0, half_len, dtype=int), np.arange(half_len, n, dtype=int)),
            ],
        )

    # Generated purged folds on unordered sessions must enforce true chronological separation
    # verified directly on the original session numbers (fails under first-seen ranking).
    x_perm = x[perm_order]
    row_to_orig_session = {
        float(x_perm[row_i, 0]): int(unordered_sessions[row_i]) for row_i in range(n)
    }
    fit_session_sets: list[set[int]] = []
    pred_session_sets: list[set[int]] = []

    class _SpyChronoLGBM(lgb.LGBMRegressor):
        def fit(self, *args: Any, **kwargs: Any) -> _SpyChronoLGBM:
            x_in = np.asarray(args[0] if args else kwargs["X"], dtype=float)
            fit_session_sets.append({row_to_orig_session[float(v)] for v in x_in[:, 0]})
            super().fit(*args, **kwargs)
            return self

        def predict(self, *args: Any, **kwargs: Any) -> Any:
            x_in = np.asarray(args[0] if args else kwargs["X"], dtype=float)
            pred_session_sets.append({row_to_orig_session[float(v)] for v in x_in[:, 0]})
            return super().predict(*args, **kwargs)

    rep_unordered = res.estimate_doubleml_plr_causal_effect(
        y[perm_order],
        d[perm_order],
        x_perm,
        cluster_ids=unordered_sessions,
        n_folds=4,
        purge_gap=2,
        ml_l=_SpyChronoLGBM(
            n_estimators=12, max_depth=3, num_leaves=7, random_state=7, verbosity=-1
        ),
        ml_m=lgb.LGBMRegressor(
            n_estimators=12, max_depth=3, num_leaves=7, random_state=7, verbosity=-1
        ),
        random_state=7,
    )
    assert rep_unordered["verified_embargo_gap"] == 2
    assert rep_unordered["temporally_purged"] is True
    assert len(fit_session_sets) == 4 and len(pred_session_sets) == 4
    for tr_s, te_s in zip(fit_session_sets, pred_session_sets, strict=True):
        assert tr_s.isdisjoint(te_s)
        assert min(abs(a - b) for a in tr_s for b in te_s) > 2

    # Ambiguous string session IDs ("1".."40") must fail closed under purge_gap > 0
    # (lexical sort puts "10" before "2", violating true numeric chronology).
    numeric_str_sessions = [str(int(s) + 1) for s in session_idx]
    with pytest.raises(ValueError, match="unambiguous chronological"):
        res.estimate_doubleml_plr_causal_effect(
            y, d, x, cluster_ids=numeric_str_sessions, n_folds=4, purge_gap=2
        )

    # Equivalent ISO timestamps across distinct UTC offsets must collapse to 1 cluster
    # (never manufacture artificial sessions or fake a temporal embargo).
    same_instant_offsets = [f"2026-01-01T00:{int(s):02d}:00+00:{int(s):02d}" for s in session_idx]
    with pytest.raises(ValueError, match=">= 2 unique clusters"):
        res.estimate_doubleml_plr_causal_effect(
            y, d, x, cluster_ids=same_instant_offsets, n_folds=4, purge_gap=2
        )

    # Finite np.longdouble values exceeding float64 range must NOT be rejected as non-finite
    # (guarded for platforms like Windows MSVC where longdouble is 64-bit float64).
    if bool(np.isfinite(np.longdouble("1e400"))):
        ld_sessions = [np.longdouble("1e400") * np.longdouble(int(s) + 1) for s in session_idx]
        rep_ld = res.estimate_doubleml_plr_causal_effect(
            y,
            d,
            x,
            cluster_ids=ld_sessions,
            n_folds=4,
            purge_gap=2,
            ml_l=lgb.LGBMRegressor(n_estimators=10, max_depth=3, random_state=7, verbosity=-1),
            ml_m=lgb.LGBMRegressor(n_estimators=10, max_depth=3, random_state=7, verbosity=-1),
            random_state=7,
        )
        assert rep_ld["se_type"] == "cluster"
        assert rep_ld["n_clusters"] == n_sessions
        assert rep_ld["verified_embargo_gap"] == 2

    # Missing datetime64('NaT'), empty string, or non-finite Decimal cluster_ids fail closed.
    nat_clusters = np.array([np.datetime64("NaT")] * n)
    with pytest.raises(ValueError, match="NaT"):
        res.estimate_doubleml_plr_causal_effect(y, d, x, cluster_ids=nat_clusters, n_folds=4)

    empty_clusters = [""] * n
    with pytest.raises(ValueError, match="empty"):
        res.estimate_doubleml_plr_causal_effect(y, d, x, cluster_ids=empty_clusters, n_folds=4)

    for bad_dec in (Decimal("Infinity"), Decimal("NaN")):
        bad_decimal_clusters = [Decimal(int(s)) for s in session_idx]
        bad_decimal_clusters[0] = bad_dec
        with pytest.raises(ValueError, match="non-finite"):
            res.estimate_doubleml_plr_causal_effect(
                y, d, x, cluster_ids=bad_decimal_clusters, n_folds=4
            )

    # Full-precision floats: tiny-scale outcomes (1e-8) must never round to 0.0.
    scale = 1e-8
    rep_tiny = res.estimate_doubleml_plr_causal_effect(
        y * scale, d, x, n_folds=4, purge_gap=0, random_state=42
    )
    assert rep_tiny["theta_hat"] > 0.0
    assert rep_tiny["se"] > 0.0
    assert rep_tiny["ci95_low"] < rep_tiny["theta_hat"] < rep_tiny["ci95_high"]


def test_starred_frontier_manifest_contract_if_present() -> None:
    manifest_path = Path("/mnt/z/sota-data/manifests/starred_frontier_landscape_manifest.json")
    if not manifest_path.is_file():
        pytest.skip("Pre-wall starred frontier manifest not generated in this environment")
    doc = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert doc["schema_version"] == "tier0.starred-frontier-landscape.v1"
    assert doc["paper_only"] is True
    assert doc["live_execution_enabled"] is False
    assert doc["prewall_cutoff"] == "2026-10-15"
    assert doc["summary"]["engines_total"] == 5
    assert doc["summary"]["all_engines_pass"] is True
    assert doc["engines"]["mapie_conformal_excursion"]["max_conformal_trailing_pct"] <= 0.02
