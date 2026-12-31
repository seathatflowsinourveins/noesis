"""Tests for closed-loop compounding convergence, causal multi-symbol A/B, and health gating."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from datetime import UTC, date, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

import polars as pl
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _load_nonstop_module() -> Any:
    script_path = REPO_ROOT / "scripts" / "run_nonstop_compounding_loop.py"
    spec = importlib.util.spec_from_file_location("run_nonstop_compounding_loop", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_optuna_plateau_prevents_k_burn_and_respects_force_explore_and_new_digest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import optuna
    from scripts import run_early_mover_compounding as emc

    from tier0_sota import discovery as disc
    from tier0_sota import provenance as prov
    from tier0_sota import research as tier0_res

    panel = emc._build_offline_prewall_panel()
    extra_day = "2026-10-16"  # unused; we vary top_k / day list for digest test
    del extra_day

    monkeypatch.setattr(
        disc,
        "list_prewall_bar_days",
        lambda _lake, max_days=15: [date.fromisoformat(d) for d in panel["days"][:max_days]],
    )
    monkeypatch.setattr(
        disc,
        "build_prewall_early_mover_session_panel",
        lambda days, root=None: {
            **panel,
            "days": [d.isoformat() if isinstance(d, date) else str(d) for d in days],
        },
    )
    monkeypatch.setattr(
        emc,
        "audit_nvda_monday_and_recent_replay",
        lambda *, tuned_weights, monday_date=None, offline=False: {
            "dataset_tag": "out_of_sample_recent_replay",
            "mixed_into_prewall_training": False,
            "nvda_monday_premarket_audit": None,
            "recent_daily_movers_timeline": [],
        },
    )
    monkeypatch.setattr(
        tier0_res,
        "run_starred_frontier_landscape_benchmark",
        lambda **_kw: {"generated_at_utc": "2026-11-30T12:00:00+00:00", "summary": {}},
    )

    optuna_db = tmp_path / "optuna.db"
    ledger_path = tmp_path / "prewall_trial_ledger.jsonl"

    # 1. Seed 12 completed trials for the exact lake dataset_digest where trial #1 is best
    panel_days = list(panel["days"])
    dataset_digest = prov.compute_dataset_digest(
        metadata={"data_source": "prewall_lake_parquet", "days": panel_days, "top_k": 15},
        extra_parts=(emc.STUDY_NAME,),
    )
    storage_url = f"sqlite:///{optuna_db.as_posix()}"
    storage = optuna.storages.RDBStorage(url=storage_url)
    study = optuna.create_study(
        study_name=emc.STUDY_NAME,
        storage=storage,
        direction="maximize",
        load_if_exists=True,
    )
    study.set_user_attr("data_digest", dataset_digest)
    base_params = dict(disc.DEFAULT_EARLY_MOVER_WEIGHTS)
    for idx in range(12):
        val = 0.91 if idx == 1 else (0.70 - 0.005 * idx)
        t = optuna.trial.create_trial(
            params=base_params,
            distributions={
                "w_move": optuna.distributions.FloatDistribution(0.5, 8.0),
                "w_rvol": optuna.distributions.FloatDistribution(2.0, 24.0),
                "w_vol_buildup": optuna.distributions.FloatDistribution(0.5, 14.0),
                "w_trf_darkpool": optuna.distributions.FloatDistribution(1.0, 22.0),
                "w_hvr": optuna.distributions.FloatDistribution(0.0, 10.0),
                "w_tech_breakout": optuna.distributions.FloatDistribution(0.02, 0.50),
                "w_premarket_ignition": optuna.distributions.FloatDistribution(4.0, 36.0),
            },
            value=val,
            user_attrs={"data_digest": dataset_digest},
        )
        study.add_trial(t)
    storage.engine.dispose()

    prov.append_trial_ledger_entry(
        ledger_path,
        study_id=emc.STUDY_NAME,
        hypothesis_id="SEED",
        trials_evaluated=12,
        prior_k=0,
        compounding_run_id="seed-run",
        objective_kind="RECALL",
        registered_hypothesis=False,
        headline_arm="trial_1",
        verdict="ADOPTED",
        prewall_cutoff_iso="2026-10-15",
    )
    ledger_lines_before = ledger_path.read_text(encoding="utf-8").splitlines()

    # 2. Plateau window = 10 -> trials_since_best = 12 - 1 - 1 = 10 >= 10 -> skip optimize & ledger
    tuning_skip, _ = emc.run_early_mover_compounding(
        trials=4,
        n_prewall_days=15,
        top_k=15,
        plateau_window_trials=10,
        force_explore=False,
        manifest_dir=tmp_path,
        lake_root=tmp_path / "lake",
        optuna_db=optuna_db,
        ledger_path=ledger_path,
        offline=False,
    )
    assert tuning_skip["loop_status"] == "CONVERGED_PLATEAU_NO_K_BURN"
    assert tuning_skip["trials_this_cycle"] == 0
    assert tuning_skip["trials_total"] == 12
    assert tuning_skip["convergence_status"]["k_burn_prevented"] is True
    assert tuning_skip["convergence_status"]["trials_since_best"] == 10
    assert tuning_skip["convergence_status"]["n_run_effective"] == 0
    assert tuning_skip["trial_ledger"]["skipped_reason"] == "CONVERGED_PLATEAU_NO_K_BURN"
    assert tuning_skip["trial_ledger"]["trials_added_this_cycle"] == 0
    assert tuning_skip["trial_ledger"]["cumulative_trials_total"] == 12
    assert tuning_skip["trial_ledger"]["ledger_appended"] is False
    assert len(ledger_path.read_text(encoding="utf-8").splitlines()) == len(ledger_lines_before)

    # 3. force_explore=True bypasses plateau and runs trials
    tuning_forced, _ = emc.run_early_mover_compounding(
        trials=2,
        n_prewall_days=15,
        top_k=15,
        plateau_window_trials=10,
        force_explore=True,
        manifest_dir=tmp_path,
        lake_root=tmp_path / "lake",
        optuna_db=optuna_db,
        ledger_path=ledger_path,
        offline=False,
    )
    assert tuning_forced["loop_status"] == "ACTIVE_15MIN_TIMER"
    assert tuning_forced["trials_this_cycle"] == 2
    assert tuning_forced["trials_total"] == 14
    assert tuning_forced["convergence_status"]["k_burn_prevented"] is False
    assert tuning_forced["trial_ledger"]["ledger_appended"] is True

    # 4. New dataset_digest (top_k=10) does NOT trip plateau from old digest's trials
    tuning_new_digest, _ = emc.run_early_mover_compounding(
        trials=2,
        n_prewall_days=15,
        top_k=10,
        plateau_window_trials=10,
        force_explore=False,
        manifest_dir=tmp_path,
        lake_root=tmp_path / "lake",
        optuna_db=optuna_db,
        ledger_path=ledger_path,
        offline=False,
    )
    assert tuning_new_digest["loop_status"] == "ACTIVE_15MIN_TIMER"
    assert tuning_new_digest["trials_this_cycle"] == 2
    assert tuning_new_digest["trials_total"] == 16
    assert tuning_new_digest["convergence_status"]["existing_completed_trials_for_digest"] == 0

    # 5. CLI flag parser accepts --plateau-window-trials and --force-explore
    parsed = emc._parse_args(["--plateau-window-trials", "90", "--force-explore", "--offline"])
    assert parsed.plateau_window_trials == 90
    assert parsed.force_explore is True


def test_sota_closed_loop_v2_signals_strictly_causal_and_prewall_guarded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from scripts import run_compounding_reflection as reflection

    for kind, cols in [("quotes", ["bp", "bs", "ap", "as"]), ("trades", ["p", "s"])]:
        folder = tmp_path / "published-orb" / kind / "TEST"
        folder.mkdir(parents=True)
        pl.DataFrame(
            {"t_ns": [1777636800000000000] * 10 + [None], **{c: [1] * 11 for c in cols}}
        ).write_parquet(folder / "2026-05-01.parquet")
    collect = pl.LazyFrame.collect
    plans = []

    def capture(frame: pl.LazyFrame, *args: Any, **kwargs: Any) -> Any:
        plans.append(frame.explain())
        return collect(frame, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(pl.LazyFrame, "collect", capture)
        undated: dict[Path, int] = {}
        slices = reflection._load_lake_multi_l1_slices(
            tmp_path, preferred_symbols=("TEST",), undated=undated
        )
    assert sorted(undated.values()) == [1, 1]
    assert len(slices) == 1 and all(f.height == 10 for f in slices[0][1:])
    assert len(plans) >= 2 and all("SELECTION" in p or "FILTER" in p for p in plans[:2])

    from scripts.run_compounding_reflection import (
        _build_offline_ab_cohort,
        generate_sota_closed_loop_v2_signals,
    )

    from tier0_sota.discovery import BAR_DURATION_NS, DISCOVERY_WALL_UTC_NS, PreWallViolationError

    cohort = _build_offline_ab_cohort(n_bars=240)
    assert len(cohort) == 3
    bars_df = cohort[0]["bars_df"]
    full_sigs = generate_sota_closed_loop_v2_signals(bars_df)
    assert len(full_sigs) >= 4
    assert all(ts <= DISCOVERY_WALL_UTC_NS for ts in full_sigs)

    # Causal prefix invariance: truncating future bars must yield exact same signals up to cutoff
    cutoff_idx = 150
    prefix_df = bars_df.slice(0, cutoff_idx)
    cutoff_ts = int(prefix_df["t_close_ns"][-1])
    prefix_sigs = generate_sota_closed_loop_v2_signals(prefix_df)
    expected_prefix = {ts: sig for ts, sig in full_sigs.items() if ts <= cutoff_ts}
    assert prefix_sigs == expected_prefix

    # Post-wall timestamps fail closed
    postwall_t_ns = DISCOVERY_WALL_UTC_NS + BAR_DURATION_NS
    bad_df = pl.concat(
        [
            bars_df.slice(0, 60),
            pl.DataFrame(
                {
                    "symbol": ["NVDA"],
                    "t_ns": [postwall_t_ns],
                    "t_close_ns": [postwall_t_ns + BAR_DURATION_NS],
                    "o": [125.0],
                    "h": [126.0],
                    "l": [124.0],
                    "c": [125.5],
                    "v": [30_000.0],
                }
            ),
        ],
        how="vertical_relaxed",
    )
    with pytest.raises(PreWallViolationError):
        generate_sota_closed_loop_v2_signals(bad_df)


def test_prewall_ab_benchmark_determinism_and_compounding_reflection_scoreboard(
    tmp_path: Path,
) -> None:
    from scripts import run_compounding_reflection as reflection

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(reflection, "_default_data_root", lambda: tmp_path / "data")
        patch.setattr(
            reflection, "_resolve_optuna_storage_url", lambda *a: pytest.fail("unsafe target")
        )
        with pytest.raises(ValueError):
            reflection.run_compounding_reflection(
                offline=True, manifest_dir=tmp_path / "data" / "manifests"
            )

    from scripts.run_compounding_reflection import (
        _build_offline_ab_cohort,
        run_compounding_reflection,
        run_prewall_ab_benchmark,
    )

    cohort = _build_offline_ab_cohort(n_bars=240)
    ab1 = run_prewall_ab_benchmark(cohort, cost_bps_1x=Decimal("4.0"), enable_sim_modules=False)
    ab2 = run_prewall_ab_benchmark(cohort, cost_bps_1x=Decimal("4.0"), enable_sim_modules=False)
    assert ab1 == ab2
    assert ab1["strict_causal_pit"] is True
    assert ab1["zero_lookahead"] is True
    assert ab1["prewall_cutoff_iso"] == "2026-10-15"
    assert ab1["cohort_size"] == 3
    assert ab1["baseline"]["n_trades"] > 0
    assert ab1["sota_closed_loop_v2"]["n_trades"] > 0

    # Seed realistic bleeding paper_farm_live_performance_manifest so feedback policy is exercised
    fresh_ts = datetime.now(UTC).isoformat()
    (tmp_path / "paper_farm_live_performance_manifest.json").write_text(
        json.dumps(
            {
                "schema_version": "tier0.paper-farm-live-performance.v1",
                "as_of_utc": fresh_ts,
                "generated_at_utc": fresh_ts,
                "paper_only": True,
                "live_execution_enabled": False,
                "summary": {
                    "combined_equity_usd": 1_500_000.0,
                    "realized_pnl_usd": -25_000.0,
                    "profit_factor": 0.54,
                    "expectancy_usd": -117.6,
                    "win_rate": 0.42,
                    "avg_win_usd": 326.8,
                    "avg_loss_usd": -472.9,
                },
                "per_lane": {
                    "ALPACA_PA1": {
                        "per_symbol_roundtrip_pnl": {
                            "ANDD": {
                                "symbol": "ANDD",
                                "roundtrips": 3,
                                "win_count": 0,
                                "loss_count": 3,
                                "win_rate": 0.0,
                                "realized_pnl_usd": -9307.81,
                            },
                            "NVDA": {
                                "symbol": "NVDA",
                                "roundtrips": 8,
                                "win_count": 6,
                                "loss_count": 2,
                                "win_rate": 0.75,
                                "profit_factor": 2.4,
                                "realized_pnl_usd": 4200.0,
                            },
                        }
                    }
                },
                "live_1share_performance": {
                    "present": True,
                    "realized_pnl_usd": -2125.0,
                    "profit_factor": 0.22,
                    "expectancy_usd": -15.2,
                    "win_rate": 0.40,
                    "avg_win_usd": 11.0,
                    "avg_loss_usd": -33.4,
                    "per_symbol_roundtrip_pnl": {
                        "ANT": {
                            "symbol": "ANT",
                            "roundtrips": 40,
                            "win_count": 10,
                            "loss_count": 30,
                            "win_rate": 0.25,
                            "realized_pnl_usd": -2253.56,
                        }
                    },
                },
            }
        ),
        encoding="utf-8",
    )

    rep = run_compounding_reflection(offline=True, manifest_dir=tmp_path)
    assert "sim_ab_benchmark" in rep
    assert "compounding_improvement_scoreboard" in rep
    sb = rep["compounding_improvement_scoreboard"]
    assert sb["prewall_sim_isolated"] is True
    assert sb["observational_postwall_only"] is True
    assert sb["compounding_verdict"] in {"IMPROVING", "PLATEAU", "REGRESSING"}
    loss = {"baseline_pnl_usd": -5, "avoided_bleed_usd": 0}
    unknown = {"baseline_pnl_usd": None, "avoided_bleed_usd": None}
    assert reflection._compounding_verdict(0, -2, loss, unknown) == (
        "REGRESSING",
        {"paper": "BLEEDING", "live": "UNKNOWN"},
    )
    assert reflection._compounding_verdict(0, -2, unknown, loss) == (
        "REGRESSING",
        {"paper": "UNKNOWN", "live": "BLEEDING"},
    )
    partial = {"baseline_pnl_usd": None, "avoided_bleed_usd": 10}
    for delta in (0, 1):
        assert reflection._compounding_verdict(delta, -2, loss, partial) == (
            "REGRESSING",
            {"paper": "BLEEDING", "live": "UNKNOWN"},
        )
        assert reflection._compounding_verdict(delta, -2, partial, loss) == (
            "REGRESSING",
            {"paper": "UNKNOWN", "live": "BLEEDING"},
        )
    assert reflection._compounding_verdict(1, -2, unknown, partial)[0] == "PLATEAU"
    assert "ANDD" in sb["quarantined_symbols"]
    assert "ANT" in sb["quarantined_symbols"]
    assert sb["paper_counterfactual"]["observational_postwall_only"] is True
    assert sb["live_counterfactual"]["observational_postwall_only"] is True
    assert (tmp_path / "compounding_feedback_policy_manifest.json").is_file()

    # The report must NOT say HEALTHY when profit_factor < 1.0 and expectancy_usd < 0
    health = rep["performance_health"]
    assert health["performance_health_status"] in {"REMEDIATION_REQUIRED", "REGRESSING"}
    assert health["remediation_required"] is True
    assert health["required_upstream_remediations"]


def test_nonstop_loop_stage4_calls_tca_sync_and_feedback_policy_summary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mod = _load_nonstop_module()
    calls: dict[str, Any] = {}

    def _fake_tca_parity(**kw: Any) -> dict[str, Any]:
        calls["tca_parity_kwargs"] = kw
        doc = {
            "schema_version": "tier0.tca-parity-reconciliation-manifest.v1",
            "generated_at_utc": "2026-11-30T22:00:00+00:00",
            "parity_within_2x_envelope": True,
            "total_paper_fills": 42,
            "calibration_manifest_synced": bool(kw.get("sync_calibration_manifest")),
            "paper_only": True,
            "live_execution_enabled": False,
        }
        (kw["manifests_dir"] / mod.TCA_PARITY_FILENAME).write_text(
            json.dumps(doc), encoding="utf-8"
        )
        return doc

    def _fake_build_feedback(manifests_dir: Path, *, write_manifest: bool = True) -> dict[str, Any]:
        calls["feedback_call"] = {"manifests_dir": manifests_dir, "write_manifest": write_manifest}
        doc = {
            "schema_version": "tier0.compounding-feedback-policy.v1",
            "generated_at_utc": "2026-11-30T22:00:00+00:00",
            "observational_postwall_only": True,
            "prewall_training_isolated": True,
            "paper_only": True,
            "live_execution_enabled": False,
            "quarantined_symbols": ["SOXL", "ANDD"],
            "stepped_down_symbols": ["MU"],
            "promoted_winners": ["NVDA"],
            "lane_overrides": {"ALPACA_PA1:SOXL": "QUARANTINED"},
            "paper_counterfactual": {"avoided_bleed_usd": 94000.0},
            "live_counterfactual": {"avoided_bleed_usd": 2200.0},
        }
        if write_manifest:
            (manifests_dir / mod.COMPOUNDING_FEEDBACK_FILENAME).write_text(
                json.dumps(doc), encoding="utf-8"
            )
        return doc

    import tier0_sota.live.compounding_feedback as cf_mod
    import tier0_sota.live.performance as perf_mod
    import tier0_sota.live.tca_parity as tca_mod
    import tier0_sota.live.workflow_manifest as wf_mod

    monkeypatch.setattr(tca_mod, "run_tca_parity_reconciliation", _fake_tca_parity)
    monkeypatch.setattr(cf_mod, "build_compounding_feedback_policy", _fake_build_feedback)
    monkeypatch.setattr(
        perf_mod,
        "write_live_lane_performance_manifest",
        lambda mdir: (
            mdir / "live_lane_performance_manifest.json",
            {"live_summary": {"tca_fills_count": 10}, "cash_utilization_pct": 12.5},
        ),
    )
    monkeypatch.setattr(
        wf_mod,
        "write_1000rpm_lossless_workflow_manifest",
        lambda **_kw: (
            tmp_path / mod.WORKFLOW_1000RPM_FILENAME,
            {"manifest_health": "OK", "paper_only_enforced": True, "live_execution_enabled": False},
        ),
    )
    monkeypatch.setattr(
        mod,
        "_run_stage_subprocess",
        lambda *_a, **_k: {"status": "ok", "returncode": 0, "duration_secs": 0.01},
    )

    # Ensure adr0040_sim_e2e check passes if file absent; skip persymbol heavy run
    tcp = tmp_path / "tcp"
    tcp.write_text("  sl  local_address rem_address   st tx_queue rx_queue\n", encoding="utf-8")
    status = mod.run_compounding_iteration(
        proc_net_paths=(tcp,),
        manifest_dir=tmp_path,
        data_root=tmp_path,
        skip_calibration=True,
        skip_reflection=True,
        skip_manifest_refresh=False,
        refresh_persymbol=False,
        dry_run=False,
        probe_services=False,
    )
    assert calls["tca_parity_kwargs"]["sync_calibration_manifest"] is True
    assert calls["feedback_call"]["write_manifest"] is True
    s4 = status["stages"]["stage_4_parity_and_workflow_refresh"]
    assert s4["steps"]["tca_parity"]["calibration_manifest_synced"] is True
    assert s4["steps"]["compounding_feedback_policy"]["status"] == "ok"
    assert s4["manifests"]["tca_parity"]["calibration_manifest_synced"] is True
    fbs = status["compounding_feedback_summary"]
    assert fbs["present"] is True
    assert fbs["observational_postwall_only"] is True
    assert fbs["quarantined_symbols"] == ["SOXL", "ANDD"]
    assert fbs["promoted_winners"] == ["NVDA"]


def test_dspy_performance_health_gating_and_risk_invariants() -> None:
    from evals import dspy_self_reflect as reflect

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr("http.client.HTTPSConnection", lambda *a, **kw: pytest.fail("provider probe"))
        with pytest.raises(PermissionError):
            reflect.run_live_dspy_reflection({}, env={})
        with pytest.raises(PermissionError, match="DummyLM"):
            reflect.Tier0SelfReflectionProgram().forward(
                philosophy_charter="", optuna_trial_summary="", paper_farm_snapshot=""
            )

    from evals.dspy_self_reflect import verify_dspy_reflection_module
    from evals.pit_seal import SealedHoldoutViolationError
    from scripts import run_compounding_reflection as reflection

    # The date guard refuses days after the sealed window too, and it runs first: reading any
    # field before it would raise a TypeError.
    class Unread(dict[str, Any]):
        get = None

    with pytest.raises(SealedHoldoutViolationError):
        reflection.assess_performance_health(Unread(trade_date="2026-10-16"))

    empty = reflection.run_prewall_ab_benchmark(
        [], cost_bps_1x=Decimal("1"), enable_sim_modules=False
    )
    arm = empty["sota_closed_loop_v2"]
    assert arm["n_trades"] == 0
    assert all(
        arm[key] is None
        for key in (
            "profit_factor",
            "mean_return_bps",
            "oos_mean_bps",
            "win_rate",
            "expectancy_bps",
        )
    )
    assert empty["delta_oos_bps"] is None and empty["sota_beats_baseline"] is None
    assert (
        reflection.assess_performance_health({"sim_ab_benchmark": empty})[
            "performance_health_status"
        ]
        == "UNKNOWN"
    )
    assert (
        reflection.assess_performance_health(
            {"sim_ab_benchmark": {"sota_closed_loop_v2": {"n_trades": 0, "oos_mean_bps": 0}}}
        )["performance_health_status"]
        == "UNKNOWN"
    )
    neutral = {"roundtrips": 0, "profit_factor": 1.0, "expectancy_usd": 0.0}
    no_trades = reflection.assess_performance_health(
        {"performance_metrics": neutral, "live_performance_metrics": neutral}
    )
    assert no_trades["performance_health_status"] == "UNKNOWN"
    assert no_trades["performance_metrics"]["profit_factor"] is None
    assert no_trades["performance_metrics"]["expectancy_usd"] is None
    missing = reflection.assess_performance_health({})
    assert missing["performance_health_status"] == "UNKNOWN"
    assert missing["remediation_required"] is None
    wiring = verify_dspy_reflection_module()
    assert wiring["ok"] is True

    # Negative PF / expectancy -> REMEDIATION_REQUIRED or REGRESSING
    neg_res = reflection.assess_performance_health(
        {
            "optuna": {"best_profile": "core_24x5_compound"},
            "performance_metrics": {
                "realized_pnl_usd": -90789.23,
                "profit_factor": 0.543,
                "expectancy_usd": -117.6,
                "win_rate": 0.427,
                "avg_win_usd": 326.8,
                "avg_loss_usd": -472.9,
            },
            "sim_ab_benchmark": {"sota_closed_loop_v2": {"oos_mean_bps": -4.5}},
            "quarantined_symbols": ["SOXL", "ANDD"],
        }
    )
    assert neg_res["performance_health_status"] == "REGRESSING"
    assert neg_res["remediation_required"] is True
    assert any("profit_factor" in r for r in neg_res["remediation_reasons"])
    assert any("sim_oos_bps" in r for r in neg_res["remediation_reasons"])

    # Healthy positive PF / expectancy / OOS sim -> HEALTHY
    pos_res = reflection.assess_performance_health(
        {
            "optuna": {"best_profile": "core_24x5_compound"},
            "performance_metrics": {
                "realized_pnl_usd": 12500.0,
                "profit_factor": 1.65,
                "expectancy_usd": 85.0,
                "win_rate": 0.58,
                "avg_win_usd": 240.0,
                "avg_loss_usd": -130.0,
            },
            "sim_ab_benchmark": {"sota_closed_loop_v2": {"oos_mean_bps": 14.2}},
            "quarantined_symbols": [],
        }
    )
    assert pos_res["performance_health_status"] == "HEALTHY"
    assert pos_res["remediation_required"] is False

    # Immutable risk.py & ADR-0041 compounding anchor
    risk_sha = hashlib.sha256(
        (REPO_ROOT / "src" / "tier0_sota" / "risk.py").read_bytes()
    ).hexdigest()
    assert risk_sha == "ad8071dcd4196c4c529c02107114ebfdda6692bc9d7c220031f1b19ea3e4d847"
    assert (REPO_ROOT / "docs" / "adr" / "ADR-0041.md").exists()
