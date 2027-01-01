"""Tests for BacktestRunManifestV1, MLflow log_input/artifacts, Optuna single-DB,
PREWALL_LAKE_MANIFEST full sizing, canonical dossiers, and OSI DuckLake L11 ledger.
"""

from __future__ import annotations

import hashlib
import json
import tomllib
from datetime import date
from pathlib import Path
from typing import Any

import mlflow
import mlflow.tracking._tracking_service.utils as tracking_utils
import mlflow.tracking.fluent as fluent
import optuna
import polars as pl
import pytest
from pydantic import ValidationError

from tier0_sota import definitions as defs_mod
from tier0_sota import provenance as prov
from tier0_sota.live import merit

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_backtest_run_manifest_v1_strict_validation_and_catalog_snapshot(tmp_path: Path) -> None:
    cat1 = tmp_path / "nautilus-catalog" / "data" / "bar"
    cat2 = tmp_path / "nautilus-catalog-sim-lane" / "data" / "bar"
    cat1.mkdir(parents=True)
    cat2.mkdir(parents=True)
    (cat1 / "nvda.parquet").write_bytes(b"parquet-v1-a")
    (cat2 / "smci.parquet").write_bytes(b"parquet-v1-b")

    snap_out = tmp_path / "manifests" / "nautilus_catalog_snapshot_manifest.json"
    snap1 = prov.snapshot_nautilus_catalog_manifest(tmp_path, write_path=snap_out)
    assert snap_out.is_file()
    assert snap1.schema_version == prov.CATALOG_SNAPSHOT_SCHEMA
    assert [c.name for c in snap1.catalogs] == ["nautilus-catalog", "nautilus-catalog-sim-lane"]
    assert all(c.exists and c.file_count == 1 for c in snap1.catalogs)

    # Adding a file mutates aggregate_snapshot_sha256 deterministically.
    (cat2 / "amd.parquet").write_bytes(b"parquet-v1-c")
    snap2 = prov.snapshot_nautilus_catalog_manifest(tmp_path)
    assert snap2.aggregate_snapshot_sha256 != snap1.aggregate_snapshot_sha256

    df = pl.DataFrame(
        {
            "symbol": ["NVDA", "NVDA"],
            "t_ns": [1_760_000_000_000_000_000, 1_760_000_060_000_000_000],
            "c": [120.5, 121.25],
        }
    )
    bundle = prov.build_provenance_bundle(
        study_id="H112_UNIT_TEST",
        fill_model="UsEquitiesMicrostructureFillModel",
        latency_model="StaticLatencyModel(alpaca_sip_calibrated)",
        cost_table={"cost_1x_bps": 6.87, "cost_2x_bps": 13.74},
        seed=42,
        claim_ceiling="PREWALL_FALSIFICATION_PAPER_ONLY",
        n_trials_cumulative=1764,
        prereg_sha256="a" * 64,
        dataset_frame=df,
        dataset_metadata={"symbol": "NVDA", "window": "2025-01-02..2026-10-15"},
        data_root=tmp_path,
    )
    m = bundle.manifest
    assert m.schema_version == prov.BACKTEST_RUN_MANIFEST_SCHEMA
    assert len(m.compounding_run_id) >= 32
    assert m.risk_kernel_sha256 == prov.EXPECTED_RISK_SHA256
    assert len(m.uv_lock_sha256) == 64
    assert len(m.dataset_digest) == 64
    assert len(m.cost_table_sha256) == 64
    assert m.catalog_snapshot_sha256 == snap2.aggregate_snapshot_sha256
    assert m.engine_versions.nautilus_trader != "not-installed"
    assert m.engine_versions.hftbacktest != "not-installed"
    assert m.engine_versions.duckdb != "not-installed"
    assert m.engine_versions.polars != "not-installed"
    assert m.engine_versions.skfolio != "not-installed"
    assert m.split_config.prewall_cutoff == "2026-10-15"
    assert m.split_config.cpcv_n_folds == 8 and m.split_config.cpcv_n_test_folds == 3
    assert m.split_config.cpcv_min_samples == 48
    assert m.paper_only is True and m.live_execution_enabled is False

    # Strict Pydantic v2 extra="forbid" must reject undeclared keys.
    with pytest.raises(ValidationError):
        prov.BacktestRunManifestV1.model_validate({**m.model_dump(), "unexpected_field": 123})


def test_mlflow_log_input_and_fail_loud_artifacts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(tracking_utils, "_tracking_uri", tracking_utils._tracking_uri)
    monkeypatch.setattr(fluent, "_active_experiment_id", fluent._active_experiment_id)
    for env_name in ("MLFLOW_TRACKING_URI", "MLFLOW_EXPERIMENT_ID"):
        monkeypatch.setenv(env_name, "")
        monkeypatch.delenv(env_name)
    monkeypatch.setenv("MLFLOW_DISABLE_TELEMETRY", "true")

    db_uri = f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}"
    art_root = (tmp_path / "mlartifacts").as_uri()
    mlflow.set_tracking_uri(db_uri)
    exp_id = mlflow.create_experiment("test-provenance-lineage", artifact_location=art_root)
    mlflow.set_experiment(experiment_id=exp_id)

    bars_df = pl.DataFrame(
        {
            "symbol": ["NVDA", "AMD", "SMCI"],
            "close": [125.0, 160.5, 42.25],
            "volume": [100_000.0, 85_000.0, 150_000.0],
        }
    )
    trades_df = pl.DataFrame({"trade_idx": [0, 1], "return_1x": [0.012, -0.004]})
    eq_df = pl.DataFrame({"step": [0, 1], "equity_multiplier": [1.012, 1.007952]})
    sample_ts = tmp_path / "sample_tearsheet.html"
    sample_ts.write_text("<html><body>tearsheet</body></html>", encoding="utf-8")

    bundle = prov.build_provenance_bundle(
        study_id="UNIT_MLFLOW_LINEAGE",
        fill_model="UsEquitiesMicrostructureFillModel",
        latency_model="StaticLatencyModel",
        cost_table={"cost_1x_bps": 6.87, "cost_2x_bps": 13.74},
        seed=7,
        n_trials_cumulative=1764,
        dataset_frame=bars_df,
    )

    with mlflow.start_run(run_name="prov-test-run") as run:
        receipt = prov.log_mlflow_run_provenance(
            bundle,
            dataset_frame=bars_df,
            dataset_name="unit_prewall_bars",
            dataset_context="prewall_test",
            dossier={"verdict": {"overall_verdict": "DISCARD"}},
            prereg={"hypothesis_id": "H_UNIT"},
            cost_table={"cost_1x_bps": 6.87, "cost_2x_bps": 13.74},
            trades_df=trades_df,
            equity_curve_df=eq_df,
            extra_artifacts=[(sample_ts, "tearsheets")],
        )
        run_id = str(run.info.run_id)

    assert receipt["logged"] is True
    assert receipt["dataset_input_logged"] is True
    client = mlflow.MlflowClient(tracking_uri=db_uri)
    logged_run = client.get_run(run_id)
    assert logged_run.inputs is not None
    assert len(logged_run.inputs.dataset_inputs) == 1
    ds_input = logged_run.inputs.dataset_inputs[0].dataset
    assert ds_input.name == "unit_prewall_bars"
    assert ds_input.digest == bundle.manifest.dataset_digest[:16]
    assert logged_run.data.tags["compounding_run_id"] == bundle.manifest.compounding_run_id

    prov_arts = {a.path for a in client.list_artifacts(run_id, "provenance")}
    assert {
        "provenance/backtest_run_manifest.json",
        "provenance/cost_table.json",
        "provenance/dossier.json",
        "provenance/prereg.json",
        "provenance/trades.parquet",
        "provenance/equity_curve.parquet",
    }.issubset(prov_arts)
    ts_arts = {a.path for a in client.list_artifacts(run_id, "tearsheets")}
    assert "tearsheets/sample_tearsheet.html" in ts_arts

    # Active MLflow artifact errors MUST fail loudly (never silently suppressed).
    def _boom(*_args: object, **_kwargs: object) -> None:
        raise OSError("simulated artifact upload failure")

    monkeypatch.setattr(mlflow, "log_artifact", _boom)
    with mlflow.start_run(run_name="prov-fail-loud"), pytest.raises(OSError, match="simulated"):
        prov.log_mlflow_run_provenance(bundle, dataset_frame=bars_df)

    # Verify study scripts removed silent `suppress(OSError)` around mlflow.log_artifact.
    for script_name in (
        "run_h110_prewall_study.py",
        "run_h111_prewall_study.py",
        "run_h112_prewall_study.py",
        "run_h113_prewall_study.py",
    ):
        src = (REPO_ROOT / "scripts" / script_name).read_text(encoding="utf-8")
        assert "suppress(OSError)" not in src, f"{script_name} still suppresses OSError!"


def test_canonical_dossier_writer_and_merit_resolution(tmp_path: Path) -> None:
    dossier_doc = {
        "schema_version": merit.DOSSIER_SCHEMA,
        "generated_at_utc": "2026-11-29T08:00:00+00:00",
        "dry_run": False,
        "hypothesis_id": "H109_TEST",
    }
    legacy_path = tmp_path / merit.DOSSIER_FILE
    written = prov.write_canonical_dossier(
        dossier_doc,
        manifests_dir=tmp_path,
        study_slug="h109",
        legacy_path=legacy_path,
    )
    canon_path = Path(written["canonical_path"])
    assert canon_path == tmp_path / "dossiers" / "h109_prewall_dossier.json"
    assert canon_path.is_file() and legacy_path.is_file()
    assert canon_path.read_bytes() == legacy_path.read_bytes()

    # Remove legacy top-level file; merit.py MUST resolve `dossiers/h109_prewall_dossier.json`.
    legacy_path.unlink()
    ev = merit._read_evidence(tmp_path)
    assert ev.dossier.found is True
    assert ev.dossier.name == merit.DOSSIER_FILE
    assert ev.dossier.doc is not None and ev.dossier.doc["hypothesis_id"] == "H109_TEST"


def test_lake_rescores_after_another_study_appends(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from scripts import run_compounding_reflection as rcr
    from scripts.run_h111_prewall_study import read_prior_ledger_cumulative_k

    ledger = tmp_path / prov.DEFAULT_TRIAL_LEDGER_FILENAME
    ledger.write_bytes(b'{"K_counted_at_freeze":100}\n')
    monkeypatch.setattr(
        rcr, "_load_lake_prewall_dataset", lambda _, **_kw: rcr._build_offline_prewall_dataset()
    )
    monkeypatch.setattr(rcr, "_http_reachable", lambda *_a, **_kw: False)

    def race(path: Path, **kwargs: Any) -> dict[str, Any]:
        prov.append_trial_ledger_entry(
            path, study_id="other", trials_evaluated=3, prior_k=100, compounding_run_id="other"
        )
        return prov.append_trial_ledger_entry(path, **kwargs)

    monkeypatch.setattr(rcr, "append_trial_ledger_entry", race)
    report = rcr.run_compounding_reflection(manifest_dir=tmp_path)
    assert prov.read_trial_ledger_cumulative_k(ledger) == 106
    assert read_prior_ledger_cumulative_k(ledger, 103) == 106
    assert report["trial_ledger"]["initial_cumulative_k"] == 100
    assert report["trial_ledger"]["prior_cumulative_k"] == 103
    assert report["trial_ledger"]["cumulative_trials_total"] == 106
    assert report["provenance"]["n_trials_cumulative"] == 106
    for score in report["cross_leg_falsification"].values():
        assert score["n_trials_total"] == 106


def test_optuna_single_db_namespacing_and_trial_ledger_cumulative_k(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from scripts import run_compounding_reflection as rcr

    data_root = tmp_path / "sota-data"
    state_root = tmp_path / "state-root"
    canon_manifests = data_root / "manifests"
    canon_manifests.mkdir(parents=True)
    (state_root / "mlflow").mkdir(parents=True)
    (state_root / "inspect-logs").mkdir(parents=True)

    monkeypatch.setenv("TIER0_DATA_ROOT", str(data_root))
    monkeypatch.setenv("TIER0_STATE_ROOT", str(state_root))
    monkeypatch.delenv("TIER0_OPTUNA_STORAGE_URL", raising=False)
    monkeypatch.delenv("TIER0_OPTUNA_STORAGE", raising=False)

    # Pre-seed canonical trial ledger with K=1764 so reflection never undercounts as n_trials=3.
    ledger = canon_manifests / prov.DEFAULT_TRIAL_LEDGER_FILENAME
    ledger.write_text(
        json.dumps({"row_type": "REGISTRATION", "K_counted_at_freeze": 1732, "is_trial": False})
        + "\n"
        + json.dumps(
            {
                "row_type": "TRIAL",
                "study_id": "H113",
                "is_trial": True,
                "counted_in_K": True,
                "trials_evaluated": 32,
            }
        )
        + "\n",
        encoding="utf-8",
    )
    assert prov.read_trial_ledger_cumulative_k(ledger) == 1764

    # The default lake path must discover both the shared ledger and real Parquet scans.
    lake = data_root / "prewall-lake"
    bars, _, quotes, trades, _ = rcr._build_offline_prewall_dataset()
    for frame, rel in (
        (bars, "alpaca-sip/raw/bars-1min/2026-10-01/bars.parquet"),
        (quotes, "published-orb/quotes/NVDA/2026-10-01.parquet"),
        (trades, "published-orb/trades/NVDA/2026-10-01.parquet"),
    ):
        path = lake / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        undated = frame.head(2).with_columns(pl.lit(None, dtype=pl.Int64).alias("t_ns"))
        pl.concat([frame, undated], how="vertical_relaxed").write_parquet(path)

    monkeypatch.setattr(rcr, "_http_reachable", lambda *_a, **_kw: False)
    rep = rcr.run_compounding_reflection()
    assert rep["data_source"] == "prewall_lake_parquet"
    assert rep["dataset_provenance"]["days_loaded"] == ["2026-10-01"]
    assert rep["dataset_provenance"]["undated_rows"] == {"bars": 2, "quotes": 2, "trades": 2}
    assert rep["trial_ledger"]["prior_cumulative_k"] == 1764
    assert rep["trial_ledger"]["ledger_appended"] is True
    assert Path(rep["trial_ledger"]["ledger_path"]) == ledger
    assert prov.read_trial_ledger_cumulative_k(ledger) == 1767
    assert not (data_root / "reflection" / "lake" / ledger.name).exists()
    assert Path(rep["optuna"]["storage_path"]) == state_root / "mlflow" / "optuna.db"
    assert Path(rep["inspect"]["log_dir"]) == state_root / "inspect-logs"
    assert (
        Path(rep["manifest_path"]) == canon_manifests / "compounding_self_reflection_manifest.json"
    )
    assert not (canon_manifests / "compounding_feedback_policy_manifest.json").exists()

    from tier0_sota.openbb_backend import main as cockpit

    monkeypatch.setattr(cockpit, "MANIFEST_DIR", canon_manifests)
    assert any(
        row["source"] == "REFLECTION_LOOP" and row["k_trials"] == 1767
        for row in cockpit.prewall_trial_six_gate_scoreboard()
    )
    assert any(
        row["venue_or_model"].startswith("REFLECTION_L1")
        for row in cockpit.sim_vs_paper_tca_reconciliation()
    )

    # Study name must be namespaced by (mode, data_digest[:8]) with populated user_attrs.
    digest = rep["dataset_provenance"]["dataset_digest"]
    expected_study = f"tier0_sota_trailing_robustness_v2_lake_{digest[:8]}"
    assert rep["optuna"]["study_name"] == expected_study
    assert rep["provenance"]["schema_version"] == prov.BACKTEST_RUN_MANIFEST_SCHEMA
    assert rep["compounding_run_id"] == rep["provenance"]["compounding_run_id"]
    assert rep["cross_leg_falsification"]["COMBINED"]["n_trials_total"] == 1767
    assert rep["provenance"]["n_trials_cumulative"] == 1767

    storage = optuna.storages.RDBStorage(url=rep["optuna"]["storage_url"])
    try:
        loaded_study = optuna.load_study(study_name=expected_study, storage=storage)
        attrs = loaded_study.user_attrs
        assert attrs["mode"] == "lake"
        assert attrs["data_digest"] == digest
        assert attrs["compounding_run_id"] == rep["compounding_run_id"]
        assert "git_commit" in attrs and "split_window" in attrs
    finally:
        storage.engine.dispose()


def test_prewall_lake_manifest_full_size_fixes_19x_undercount(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    lake_dir = tmp_path / "prewall-lake"
    (lake_dir / "alpaca-sip" / "raw").mkdir(parents=True)
    (lake_dir / "derived").mkdir(parents=True)
    (tmp_path / "nautilus-catalog-sim-lane").mkdir(parents=True)

    # Legacy manifest reports only tar_bytes (~1.5353 GiB) without alpaca-sip / derived breakdown.
    tar_bytes = 1_648_465_920
    lm_path = lake_dir / "PREWALL_LAKE_MANIFEST.json"
    lm_path.write_text(
        json.dumps({"wall_date": "2026-10-15", "tar_bytes": tar_bytes}),
        encoding="utf-8",
    )
    (lake_dir / "alpaca-sip" / "raw" / "bars.bin").write_bytes(b"x" * (4 * 1024 * 1024))
    (lake_dir / "derived" / "panel.bin").write_bytes(b"y" * (2 * 1024 * 1024))
    (tmp_path / "nautilus-catalog-sim-lane" / "bars.parquet").write_bytes(b"z" * (1 * 1024 * 1024))

    monkeypatch.setenv("TIER0_DATA_ROOT", str(tmp_path))
    rep = defs_mod.frontier_trigger_telemetry()
    assert isinstance(rep, dict)
    storage = rep["prewall_lake_storage"]
    assert isinstance(storage, dict)
    assert storage["schema_version"] == defs_mod.PREWALL_LAKE_MANIFEST_SCHEMA
    assert storage["alpaca_sip_bytes"] == 4 * 1024 * 1024
    assert storage["derived_bytes"] == 2 * 1024 * 1024
    assert storage["nautilus_catalogs_bytes"] == 1 * 1024 * 1024
    # Must NOT short-circuit to tar_bytes alone!
    assert storage["total_lake_bytes"] >= tar_bytes + (7 * 1024 * 1024)
    assert float(rep["prewall_lake_disk_gb"]) > float(rep["prewall_lake_manifest_gb"])

    upgraded = json.loads(lm_path.read_text(encoding="utf-8"))
    assert upgraded["schema_version"] == defs_mod.PREWALL_LAKE_MANIFEST_SCHEMA
    assert "generated_at_utc" in upgraded
    assert upgraded["total_lake_bytes"] == storage["total_lake_bytes"]
    assert "prewall-lake/alpaca-sip" in upgraded["subtrees_bytes"]

    # When published-orb/ is on disk, disk scan measures all subtrees with zero double-count.
    (lake_dir / "published-orb").mkdir(parents=True)
    (lake_dir / "published-orb" / "q.bin").write_bytes(b"q" * (1 * 1024 * 1024))
    full_disk = defs_mod.measure_prewall_lake_storage(tmp_path, write_manifest=False)
    assert full_disk["total_lake_bytes"] == full_disk["disk_total_bytes"]
    assert full_disk["total_lake_bytes"] >= 8 * 1024 * 1024


def test_ducklake_snapshot_ledger_time_travel_and_fallback(tmp_path: Path) -> None:
    m1 = prov.build_provenance_bundle(
        study_id="H111_SNAP",
        fill_model="UsEquitiesMicrostructureFillModel",
        latency_model="StaticLatencyModel",
        cost_table={"cost_1x_bps": 6.87},
        n_trials_cumulative=1752,
    ).manifest
    m2 = prov.build_provenance_bundle(
        study_id="H112_SNAP",
        fill_model="UsEquitiesMicrostructureFillModel",
        latency_model="StaticLatencyModel",
        cost_table={"cost_1x_bps": 6.87},
        n_trials_cumulative=1758,
    ).manifest

    # 1. Native DuckLake (`INSTALL/LOAD ducklake`, `AT (VERSION => n)`) or offline fallback.
    ledger_real = prov.DuckLakeSnapshotLedger(tmp_path / "ducklake_pilot")
    r1 = ledger_real.record_snapshot(m1)
    r2 = ledger_real.record_snapshot(m2)
    assert r1["schema_version"] == prov.DUCKLAKE_SNAPSHOT_SCHEMA
    assert r2["snapshot_version"] > r1["snapshot_version"]
    rows_v1 = ledger_real.query_at_version(r1["snapshot_version"])
    rows_v2 = ledger_real.query_at_version(r2["snapshot_version"])
    assert [r["study_id"] for r in rows_v1] == ["H111_SNAP"]
    assert [r["study_id"] for r in rows_v2] == ["H111_SNAP", "H112_SNAP"]
    assert len(ledger_real.list_snapshots()) >= 2

    # 2. Explicit offline/uncached DuckDB fallback path.
    ledger_fb = prov.DuckLakeSnapshotLedger(tmp_path / "ducklake_fallback", force_fallback=True)
    fb1 = ledger_fb.record_snapshot(m1)
    fb2 = ledger_fb.record_snapshot(m2)
    assert fb1["backend"] == "duckdb_fallback" and fb1["ducklake_available"] is False
    assert fb1["fallback_reason"] == "force_fallback"
    assert [r["study_id"] for r in ledger_fb.query_at_version(fb1["snapshot_version"])] == [
        "H111_SNAP"
    ]
    assert [r["study_id"] for r in ledger_fb.query_at_version(fb2["snapshot_version"])] == [
        "H111_SNAP",
        "H112_SNAP",
    ]
    assert len(ledger_fb.list_snapshots()) == 2


def test_ducklake_l11_watch_admission_and_l10_perspective_hygiene() -> None:
    sota = json.loads(
        (REPO_ROOT / "SOTA_STARRED_AND_BEYOND_MANIFEST.json").read_text(encoding="utf-8")
    )
    l11 = sota["earned_trigger_frontier_l11_to_l15"]["L11"]
    assert "duckdb/ducklake" in l11["graduated_or_admitted_entries"]
    assert "duckdb/ducklake" not in l11["unadmitted_watch_candidates"]
    assert "duckdb/ducklake" in sota["active_winners_by_layer"]["L1"]["winners"]
    dl_cand = next(c for c in l11["candidates"] if c["slug"] == "duckdb/ducklake")
    assert dl_cand["spdx"] == "MIT"
    assert dl_cand["owner"] == "DuckDB Foundation"
    assert dl_cand["status"] == "graduated"
    assert dl_cand["graduated_to"] == "L1"
    assert dl_cand["version"] == "1.1"

    # An optional SDK pin does not make Perspective an active dashboard integration.
    assert "finos/perspective" not in sota["active_winners_by_layer"]["L10"]["winners"]
    assert "finos/perspective" in sota["active_winners_by_layer"]["L10"]["watches"]

    up = tomllib.loads((REPO_ROOT / "upstream-map.toml").read_text(encoding="utf-8"))
    assert "duckdb/ducklake" in up["layers"]["L1"]["winners"]
    assert "duckdb/ducklake" not in up["layers"]["L1"]["watches"]
    assert "duckdb/ducklake" not in up["layers"]["L11"]["watches"]
    assert "perspective" not in up["layers"]["L10"]["winners"]
    assert "perspective" not in up["layers"]["L10"]["watches"]
    project = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    group = "l10-dashboards"
    pin = "perspective-python==5.12.0"
    assert pin in project["dependency-groups"][group]
    assert group not in project["tool"]["uv"]["default-groups"]
    lock = tomllib.loads((REPO_ROOT / "uv.lock").read_text(encoding="utf-8"))
    assert any(f"{p['name']}=={p['version']}" == pin for p in lock["package"])
    for path in ("upstream-map.toml", "docs/adr/ADR-0021.md"):
        record = (REPO_ROOT / path).read_text(encoding="utf-8")
        assert any(pin in line and group in line for line in record.splitlines())
    for adr in ("ADR-0011.md", "ADR-0038.md"):
        record = (REPO_ROOT / "docs/adr" / adr).read_text(encoding="utf-8")
        assert any(
            "tier0-openbb-backend" in line and "16900" in line for line in record.splitlines()
        )

    watches = defs_mod._evaluate_upstream_watch_triggers(today_utc=date(2026, 12, 10))
    dl_watch = watches["ducklake_l11_pilot"]
    assert dl_watch["upstream"] == "duckdb/ducklake"
    assert dl_watch["spdx_license"] == "MIT"
    assert dl_watch["review_due"] is False
    watches_due = defs_mod._evaluate_upstream_watch_triggers(today_utc=date(2027, 3, 5))
    assert watches_due["ducklake_l11_pilot"]["review_due"] is True


def test_the_early_entry_evidence_stays_sealed() -> None:
    evidence = REPO_ROOT / "docs/evidence/prewall-early-entry"
    sealed = {
        "evidence.json": "69dadc9f3fe46c2557e71c048756a53675591f46db699602cdd24f5c0b6a02fd",
        "favorable_first_sensitivity.json": (
            "d5d201222cb275bdfa37fb94e57ade097ef3997a67c52a34c807ef53d6a392b5"
        ),
        "data_wall_receipt.json": (
            "c5eb84125fb4b48185f4ac696a2dce429fbdcaaead4cc0c9836c3f12dd7d911b"
        ),
        "run-20261202.md": "45b726f13ac9dd1f4edc3b55a2ae8b4b043e9b26455865dd4115c20b119276a8",
    }
    for name, digest in sealed.items():
        assert hashlib.sha256((evidence / name).read_bytes()).hexdigest() == digest, name
