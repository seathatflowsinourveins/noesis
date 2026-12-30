from __future__ import annotations

import json
import pathlib

import pytest
from dagster import DefaultScheduleStatus

from tier0_sota.definitions import (
    daily_compounding_reflection_schedule,
    daily_frontier_and_parity_schedule,
    defs,
    paper_farm_performance_snapshot,
    risk_kernel_sha256_attestation,
)


def test_dagster_definitions_schedule_and_risk_attestation() -> None:
    resolved_defs = defs
    jobs_by_name = {j.name: j for j in resolved_defs.resolve_all_job_defs()}
    assert "compounding_reflection_job" in jobs_by_name
    assert "frontier_and_parity_job" in jobs_by_name
    assert "prewall_backtest_launchpad_job" in jobs_by_name
    assert daily_compounding_reflection_schedule.default_status == DefaultScheduleStatus.RUNNING
    assert daily_compounding_reflection_schedule.cron_schedule == "0 21 * * 1-5"
    assert daily_compounding_reflection_schedule.execution_timezone == "America/New_York"
    assert daily_frontier_and_parity_schedule.default_status == DefaultScheduleStatus.STOPPED
    assert daily_frontier_and_parity_schedule.cron_schedule == "0 6 * * *"
    assert daily_frontier_and_parity_schedule.execution_timezone == "America/New_York"
    frontier_job = jobs_by_name["frontier_and_parity_job"]
    frontier_job_assets = {
        k.to_user_string() for k in frontier_job.asset_layer.executable_asset_keys
    }
    assert frontier_job_assets == {
        "prewall_pit_audit",
        "paper_farm_performance_snapshot",
        "adr_governance_and_graph_sync",
        "sim_vs_paper_parity_reconciliation",
        "frontier_trigger_telemetry",
        "persymbol_performance_manifest",
    }
    # frontier_trigger_telemetry must depend on sim_vs_paper_parity_reconciliation so daily runs
    # always write fresh tca_calibration_manifest.json before reading it.
    from dagster import AssetKey

    ft_parents = {
        k.to_user_string()
        for k in frontier_job.asset_layer.asset_graph.get(
            AssetKey("frontier_trigger_telemetry")
        ).parent_keys
    }
    assert "sim_vs_paper_parity_reconciliation" in ft_parents
    toposort_layers = [
        {k.to_user_string() for k in layer}
        for layer in frontier_job.asset_layer.asset_graph.toposorted_asset_keys_by_level
    ]
    parity_lvl = next(
        i for i, lvl in enumerate(toposort_layers) if "sim_vs_paper_parity_reconciliation" in lvl
    )
    frontier_lvl = next(
        i for i, lvl in enumerate(toposort_layers) if "frontier_trigger_telemetry" in lvl
    )
    assert parity_lvl < frontier_lvl

    risk_rep = risk_kernel_sha256_attestation()
    assert isinstance(risk_rep, dict)
    assert risk_rep["sha256_match"] is True


def test_paper_farm_performance_snapshot_nested_and_legacy_schemas(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import hashlib
    from datetime import UTC, datetime

    from tier0_sota.live.performance import compute_paper_farm_performance_payload_sha256

    monkeypatch.setenv("TIER0_DATA_ROOT", str(tmp_path))

    missing_rep = paper_farm_performance_snapshot()
    assert missing_rep == {
        "present": False,
        "valid": False,
        "status": "missing",
        "paper_only": True,
        "live_execution_enabled": False,
        "generated_at_utc": None,
        "content_sha256": None,
        "canonical_payload_integrity_verified": False,
        "raw_producer_witness_verified": False,
        "witness_status": "missing",
    }

    manifests_dir = tmp_path / "manifests"
    manifests_dir.mkdir(parents=True, exist_ok=True)
    perf_path = manifests_dir / "paper_farm_live_performance_manifest.json"
    witness_path = manifests_dir / "paper_farm_live_performance_manifest.json.sha256"

    now_iso = datetime.now(UTC).isoformat()
    valid_doc: dict[str, object] = {
        "schema_version": "tier0.paper-farm-live-performance.v1",
        "generated_at_utc": now_iso,
        "paper_only": True,
        "live_execution_enabled": False,
        "summary": {"combined_equity_usd": 400000.0},
        "per_lane": {
            "ALPACA_PA1": {},
            "ALPACA_PA2": {},
            "ALPACA_PA3": {},
            "IBKR_DU_4002": {},
        },
    }
    valid_doc["payload_sha256"] = compute_paper_farm_performance_payload_sha256(valid_doc)
    perf_path.write_text(json.dumps(valid_doc), encoding="utf-8")
    expected_sha = hashlib.sha256(perf_path.read_bytes()).hexdigest()
    witness_path.write_text(f"{expected_sha}  {perf_path.name}\n", encoding="utf-8")
    nested_rep = paper_farm_performance_snapshot()
    assert isinstance(nested_rep, dict)
    assert nested_rep["present"] is True
    assert nested_rep["valid"] is True
    assert nested_rep["status"] == "valid"
    assert nested_rep["paper_only"] is True
    assert nested_rep["live_execution_enabled"] is False
    assert nested_rep["generated_at_utc"] == now_iso
    assert nested_rep["content_sha256"] == expected_sha
    assert nested_rep["canonical_payload_integrity_verified"] is True
    assert nested_rep["raw_producer_witness_verified"] is True
    assert nested_rep["witness_status"] == "matched"
    assert nested_rep["combined_equity_usd"] == 400000.0
    assert nested_rep["accounts_count"] == 4

    perf_path.write_text(
        json.dumps(
            {
                "paper_only": True,
                "live_execution_enabled": False,
                "combined_equity_usd": 250000.0,
                "accounts": {"PA1": {}, "PA2": {}},
            }
        ),
        encoding="utf-8",
    )
    legacy_rep = paper_farm_performance_snapshot()
    assert isinstance(legacy_rep, dict)
    assert legacy_rep["present"] is False
    assert legacy_rep["valid"] is False
    assert legacy_rep["status"] == "legacy"
    assert legacy_rep["paper_only"] is True
    assert legacy_rep["live_execution_enabled"] is False
    assert legacy_rep["canonical_payload_integrity_verified"] is False
    assert legacy_rep["raw_producer_witness_verified"] is False
    assert legacy_rep["witness_status"] == "missing"


def test_active_dagster_compounding_assets_and_frontier_telemetry(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import duckdb
    from dagster import AssetsDefinition

    from tier0_sota.definitions import (
        adr_governance_and_graph_sync,
        compounding_self_reflection_snapshot,
        frontier_trigger_telemetry,
        sim_vs_paper_parity_reconciliation,
    )

    monkeypatch.setenv("TIER0_DATA_ROOT", str(tmp_path))
    monkeypatch.setenv("TIER0_DAGSTER_ACTIVE_REFLECT", "1")
    monkeypatch.setenv("TIER0_DAGSTER_OFFLINE", "1")

    asset_names = sorted(
        a.key.to_user_string() for a in (defs.assets or []) if isinstance(a, AssetsDefinition)
    )
    assert len(asset_names) == 14
    assert {
        "adr_governance_and_graph_sync",
        "catalyst_schedule_asset",
        "conviction_universe_bridge_snapshot",
        "sim_vs_paper_parity_reconciliation",
        "shadow_replay_tca_parity_reconciliation",
        "frontier_trigger_telemetry",
        "compounding_self_reflection_snapshot",
        "persymbol_performance_manifest",
    }.issubset(set(asset_names))

    manifests_dir = tmp_path / "manifests"
    manifests_dir.mkdir(parents=True, exist_ok=True)
    db_path = manifests_dir / "paper_lane_pa1.duckdb"
    con = duckdb.connect(str(db_path))
    try:
        con.execute("CREATE TABLE paper_tca_fills (implementation_shortfall_bps DOUBLE)")
        con.execute("INSERT INTO paper_tca_fills VALUES (3.2), (4.8)")
    finally:
        con.close()

    adr_rep = adr_governance_and_graph_sync()
    assert isinstance(adr_rep, dict)
    assert int(adr_rep["total_adrs"]) >= 24
    assert adr_rep["catalog_and_zensical_in_sync"] is True
    assert adr_rep["clean_sota_harness_ok"] is True
    assert adr_rep["quality_firewall_count"] == 9

    tca_rep = sim_vs_paper_parity_reconciliation()
    assert isinstance(tca_rep, dict)
    assert tca_rep["duckdb_tca_rows"] == 2
    assert tca_rep["realized_mean_is_bps"] == 4.0
    assert (manifests_dir / "tca_calibration_manifest.json").is_file()

    frontier_rep = frontier_trigger_telemetry()
    assert isinstance(frontier_rep, dict)
    assert int(frontier_rep["adr_count"]) >= 24
    assert int(frontier_rep["spdx_firewall_count"]) == 0
    assert int(frontier_rep["quality_firewall_count"]) == 9
    assert frontier_rep["unwired_lock_packages"] == []
    assert (manifests_dir / "frontier_trigger_status.json").is_file()

    refl_rep = compounding_self_reflection_snapshot()
    assert isinstance(refl_rep, dict)
    assert refl_rep["present"] is True
    assert refl_rep["active_materialized"] is True
    assert refl_rep["risk_sha256_match"] is True
    isolated = tmp_path / "reflection" / "offline"
    assert (isolated / "compounding_self_reflection_manifest.json").is_file()
    assert (isolated / "state" / "optuna.db").is_file()
    assert not (manifests_dir / "compounding_self_reflection_manifest.json").exists()
    assert not (manifests_dir / "compounding_feedback_policy_manifest.json").exists()


def test_sim_vs_paper_parity_perold_order_and_notional_weighting(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Partial-fill multiplicity must not falsely trip <= 8 bps; true slippage still blocks."""
    import duckdb

    from tier0_sota.definitions import sim_vs_paper_parity_reconciliation
    from tier0_sota.live.execution import cost_calibration_allows_entry

    monkeypatch.setenv("TIER0_DATA_ROOT", str(tmp_path))
    manifests_dir = tmp_path / "manifests"
    manifests_dir.mkdir(parents=True, exist_ok=True)
    db_path = manifests_dir / "paper_lane_pa1.duckdb"
    con = duckdb.connect(str(db_path))
    try:
        con.execute(
            "CREATE TABLE paper_tca_fills ("
            "account VARCHAR, broker_order_id VARCHAR, filled_qty DOUBLE, "
            "fill_price DOUBLE, implementation_shortfall_bps DOUBLE)"
        )
        # 10 clean 100-sh orders @ 3 bps + 1 order split into 10x 1-sh fills @ 25 bps:
        # Raw fill mean = 14 bps (> 8), but Perold order mean = 5 bps and notional ~ 3.2 bps.
        rows = [("ALPACA_PA1", f"clean-{i}", 100.0, 50.0, 3.0) for i in range(10)]
        rows += [("ALPACA_PA1", "split-1", 1.0, 50.0, 25.0) for _ in range(10)]
        con.executemany("INSERT INTO paper_tca_fills VALUES (?, ?, ?, ?, ?)", rows)
    finally:
        con.close()

    rep = sim_vs_paper_parity_reconciliation()
    assert isinstance(rep, dict)
    assert rep["tca_aggregation_method"] == "perold_order_and_notional_weighted"
    assert rep["duckdb_tca_rows"] == 20
    assert rep["liquid_ge10_orders_count"] == 11
    raw_mean = rep["liquid_ge10_mean_is_bps"]
    ord_mean = rep["liquid_ge10_order_mean_is_bps"]
    nw_mean = rep["liquid_ge10_notional_weighted_is_bps"]
    assert isinstance(raw_mean, float) and raw_mean > 8.0
    assert isinstance(ord_mean, float) and ord_mean <= 8.0
    assert isinstance(nw_mean, float) and nw_mean <= 8.0
    assert rep["liquid_ge10_within_2x_envelope"] is True
    assert cost_calibration_allows_entry(manifests_dir) is True

    # Genuine adverse order-level slippage (> 8 bps across orders) must still fail closed.
    con = duckdb.connect(str(db_path))
    try:
        con.execute("DELETE FROM paper_tca_fills")
        bad_rows = [("ALPACA_PA1", f"bad-{i}", 100.0, 50.0, 12.5) for i in range(5)]
        con.executemany("INSERT INTO paper_tca_fills VALUES (?, ?, ?, ?, ?)", bad_rows)
    finally:
        con.close()

    bad_rep = sim_vs_paper_parity_reconciliation()
    assert isinstance(bad_rep, dict)
    assert bad_rep["liquid_ge10_order_mean_is_bps"] == 12.5
    assert bad_rep["liquid_ge10_within_2x_envelope"] is False
    assert cost_calibration_allows_entry(manifests_dir) is False

    # Favorable negative IS (-14.09 bps price improvement) must pass and keep 1x sim floor >= 4.0.
    con = duckdb.connect(str(db_path))
    try:
        con.execute("DELETE FROM paper_tca_fills")
        fav_rows = [("ALPACA_PA1", f"fav-{i}", 100.0, 50.0, -14.09) for i in range(5)]
        con.executemany("INSERT INTO paper_tca_fills VALUES (?, ?, ?, ?, ?)", fav_rows)
    finally:
        con.close()

    fav_rep = sim_vs_paper_parity_reconciliation()
    assert isinstance(fav_rep, dict)
    assert fav_rep["liquid_ge10_order_mean_is_bps"] == -14.09
    assert fav_rep["liquid_ge10_within_2x_envelope"] is True
    assert fav_rep["parity_within_2x_envelope"] is True
    assert fav_rep["recommended_sim_cost_bps_1x"] == 4.0
    assert cost_calibration_allows_entry(manifests_dir) is True

    # Corrupt negative IS (< -100 bps, e.g., -250 bps) must fail closed.
    con = duckdb.connect(str(db_path))
    try:
        con.execute("DELETE FROM paper_tca_fills")
        corrupt_rows = [("ALPACA_PA1", f"corrupt-{i}", 100.0, 50.0, -250.0) for i in range(5)]
        con.executemany("INSERT INTO paper_tca_fills VALUES (?, ?, ?, ?, ?)", corrupt_rows)
    finally:
        con.close()

    corrupt_rep = sim_vs_paper_parity_reconciliation()
    assert isinstance(corrupt_rep, dict)
    assert corrupt_rep["liquid_ge10_order_mean_is_bps"] == -250.0
    assert corrupt_rep["liquid_ge10_within_2x_envelope"] is False
    assert corrupt_rep["parity_within_2x_envelope"] is False
    assert cost_calibration_allows_entry(manifests_dir) is False


def test_frontier_trigger_telemetry_mechanized_upstream_watches(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """All 4 ADR-0016/ADR-0024 prose watches emit deterministic structured telemetry & booleans."""
    from datetime import date
    from importlib.metadata import PackageNotFoundError
    from importlib.metadata import version as stdlib_version

    from packaging.version import Version

    import tier0_sota.definitions as defs_mod
    from tier0_sota.definitions import (
        _evaluate_upstream_watch_triggers,
        frontier_trigger_telemetry,
    )

    monkeypatch.setenv("TIER0_DATA_ROOT", str(tmp_path))
    manifests = tmp_path / "manifests"
    manifests.mkdir(exist_ok=True)
    for engines in ({"a": "FAIL", "b": "FAIL"}, {"a": {"status": "FAIL"}}):
        (manifests / "starred_frontier_landscape_manifest.json").write_text(
            json.dumps(
                {
                    "summary": {
                        "all_engines_pass": False,
                        "engines_verified_pass": 0,
                        "engines_total": len(engines),
                    },
                    "engines": engines,
                }
            )
        )
        failed = frontier_trigger_telemetry()
        assert isinstance(failed, dict)
        assert failed["starred_frontier_landscape"]["engines_verified_pass"] == 0
        assert failed["triggers"]["l11_l13_starred_frontier_graduated"] is False
    rep = frontier_trigger_telemetry()
    assert isinstance(rep, dict)

    watches = rep["upstream_watch_triggers"]
    triggers = rep["triggers"]
    assert isinstance(watches, dict) and isinstance(triggers, dict)

    # All existing trigger keys must remain intact alongside the 3 new mechanized booleans.
    for existing_key in (
        "l11_vortex_lake_gt_100gb",
        "l12_tabicl_benchmark_pending",
        "l13_multi_day_positions_gt_10",
        "l14_observability_tca_calibrated",
        "l14_alertmanager_9093_live",
        "l15_dspy_gepa_compiled",
        "l15_crosshair_symbolic_verified",
        "l11_l13_starred_frontier_graduated",
    ):
        assert existing_key in triggers

    # 1. NautilusTrader GA reverification (derived from live Version(...).is_prerelease, GA-safe).
    installed_nautilus = stdlib_version("nautilus_trader")
    expected_prerelease = bool(Version(installed_nautilus).is_prerelease)
    naut = watches["nautilus_ga_reverification"]
    assert naut["check_kind"] == "installed_package_metadata"
    assert naut["package"] == "nautilus_trader"
    assert naut["pinned_version"] == installed_nautilus
    assert naut["installed"] is True
    assert naut["is_prerelease"] is expected_prerelease
    assert naut["ga_reverification_required"] is expected_prerelease
    assert triggers["nautilus_ga_reverification"] is expected_prerelease

    # 2. hftbacktest release freshness (calendar review timer from 2025-12-10, >365d threshold).
    hft = watches["hftbacktest_release_freshness"]
    assert hft["check_kind"] == "calendar_review_timer"
    assert hft["package"] == "hftbacktest"
    assert isinstance(hft["pinned_version"], str) and hft["pinned_version"] != "not-installed"
    assert hft["last_verified_release_date"] == "2025-12-10"
    assert isinstance(hft["days_since_upstream_release"], int)
    assert hft["staleness_review_due"] == (hft["days_since_upstream_release"] > 365)
    assert triggers["hftbacktest_release_freshness"] is hft["staleness_review_due"]

    # 3. Promptfoo quarterly license & OpenAI acquisition audit (calendar timer, 90d cadence).
    pf = watches["promptfoo_quarterly_license_audit"]
    assert pf["check_kind"] == "calendar_review_timer"
    assert pf["spdx_license"] == "MIT"
    assert pf["last_audited_utc"] == "2026-11-27"
    assert pf["cadence_days"] == 90
    assert isinstance(pf["days_since_audit"], int)
    assert pf["audit_due"] == (pf["days_since_audit"] >= 90)
    assert triggers["promptfoo_quarterly_license_audit"] is pf["audit_due"]

    # 4. XERJ RC tarball freshness review (calendar timer, 90d cadence from 2026-11-29).
    xr = watches["xerj_rc_freshness"]
    assert xr["check_kind"] == "calendar_review_timer"
    assert xr["upstream"] == "xerj-org/xerj"
    assert xr["pinned_version"] == "1.0.0-rc.107"
    assert xr["spdx_license"] == "Apache-2.0"
    assert xr["last_audited_utc"] == "2026-11-29"
    assert xr["cadence_days"] == 90
    assert isinstance(xr["days_since_audit"], int)
    assert xr["review_due"] == (xr["days_since_audit"] >= 90)
    assert triggers["xerj_rc_freshness"] is xr["review_due"]

    # Explicit PEP-440 version cases (verified against packaging.version.Version.is_prerelease):
    for ver_str, exp_installed, exp_pre, exp_reverify in (
        ("2.0.0rc9", True, True, True),
        ("2.0.0a1", True, True, True),
        ("2.0.0.dev0", True, True, True),
        ("2.0.0.post1", True, False, False),
        ("2.0.0.post1.dev0", True, True, True),
        ("2.0.0", True, False, False),
        ("2.0.0+abc", True, False, False),
        ("2.0.0+ü", False, False, True),
        ("not-installed", False, False, True),
        ("invalid!!!version", False, False, True),
    ):
        if exp_installed:
            assert bool(Version(ver_str).is_prerelease) is exp_pre, ver_str
        if ver_str == "not-installed":

            def _missing(name: str) -> str:
                if name == "nautilus_trader":
                    raise PackageNotFoundError(name)
                return "2.4.4"

            monkeypatch.setattr(defs_mod, "pkg_version", _missing)
        else:
            monkeypatch.setattr(
                defs_mod,
                "pkg_version",
                lambda name, _v=ver_str: _v if name == "nautilus_trader" else "2.4.4",
            )
        w = _evaluate_upstream_watch_triggers(today_utc=date(2026, 12, 10))
        nw = w["nautilus_ga_reverification"]
        assert nw["installed"] is exp_installed, ver_str
        assert nw["is_prerelease"] is exp_pre, ver_str
        assert nw["ga_reverification_required"] is exp_reverify, ver_str

    # Calendar boundary flips: >365d trips hftbacktest; >=90d trips Promptfoo & XERJ RC.
    monkeypatch.setattr(defs_mod, "pkg_version", lambda _name: "2.0.0")
    fresh = _evaluate_upstream_watch_triggers(today_utc=date(2026, 12, 10))
    assert fresh["hftbacktest_release_freshness"]["days_since_upstream_release"] == 365
    assert fresh["hftbacktest_release_freshness"]["staleness_review_due"] is False
    assert fresh["promptfoo_quarterly_license_audit"]["audit_due"] is False
    assert fresh["xerj_rc_freshness"]["review_due"] is False

    due = _evaluate_upstream_watch_triggers(today_utc=date(2027, 2, 25))
    assert due["hftbacktest_release_freshness"]["days_since_upstream_release"] == 442
    assert due["hftbacktest_release_freshness"]["staleness_review_due"] is True
    assert due["promptfoo_quarterly_license_audit"]["days_since_audit"] == 90
    assert due["promptfoo_quarterly_license_audit"]["audit_due"] is True
    assert due["xerj_rc_freshness"]["days_since_audit"] == 88
    assert due["xerj_rc_freshness"]["review_due"] is False

    xerj_due = _evaluate_upstream_watch_triggers(today_utc=date(2027, 2, 27))
    assert xerj_due["xerj_rc_freshness"]["days_since_audit"] == 90
    assert xerj_due["xerj_rc_freshness"]["review_due"] is True


def test_frontier_trigger_telemetry_real_lake_disk_size_and_tabicl_artifact(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Real disk scan must not be masked by tar_bytes; TabICL pending must be artifact-backed."""
    import tier0_sota.definitions as defs_mod
    from tier0_sota.definitions import frontier_trigger_telemetry

    monkeypatch.setenv("TIER0_DATA_ROOT", str(tmp_path))
    monkeypatch.delenv("TIER0_LAKE_DEEP_SCAN", raising=False)

    lake_dir = tmp_path / "prewall-lake"
    (lake_dir / "orb_1m_bars").mkdir(parents=True, exist_ok=True)
    # Write a small tar_bytes manifest alongside a larger real file on disk.
    (lake_dir / "PREWALL_LAKE_MANIFEST.json").write_text(
        json.dumps({"tar_bytes": 1024 * 1024}),
        encoding="utf-8",
    )
    (lake_dir / "orb_1m_bars" / "sample.bin").write_bytes(b"x" * (4 * 1024 * 1024))

    rep1 = frontier_trigger_telemetry()
    assert isinstance(rep1, dict)
    assert rep1["prewall_lake_manifest_gb"] == round((1024 * 1024) / (1024.0**3), 4)
    assert rep1["prewall_lake_disk_source"] == "live_disk_scan"
    assert isinstance(rep1["prewall_lake_disk_gb"], (int, float))
    assert isinstance(rep1["prewall_lake_manifest_gb"], (int, float))
    assert float(rep1["prewall_lake_disk_gb"]) > float(rep1["prewall_lake_manifest_gb"])
    assert rep1["prewall_lake_gb"] == rep1["prewall_lake_disk_gb"]

    # Without lake changes, second call reuses the fingerprint cache without re-scanning.
    calls = {"scan": 0}
    orig_scan = defs_mod._measure_prewall_lake_disk_gb

    def _counting_scan(path: pathlib.Path) -> float:
        calls["scan"] += 1
        return orig_scan(path)

    monkeypatch.setattr(defs_mod, "_measure_prewall_lake_disk_gb", _counting_scan)
    rep2 = frontier_trigger_telemetry()
    assert isinstance(rep2, dict)
    assert rep2["prewall_lake_disk_source"] == "cached_disk_scan"
    assert rep2["prewall_lake_disk_gb"] == rep1["prewall_lake_disk_gb"]
    assert rep2["prewall_lake_disk_scanned_at_utc"] == rep1["prewall_lake_disk_scanned_at_utc"]
    assert calls["scan"] == 0

    # Appending to a depth-1 nested file invalidates the fingerprint cache immediately.
    with (lake_dir / "orb_1m_bars" / "sample.bin").open("ab") as fh:
        fh.write(b"y" * (4 * 1024 * 1024))
    rep_nested1 = frontier_trigger_telemetry()
    assert isinstance(rep_nested1, dict)
    assert rep_nested1["prewall_lake_disk_source"] == "live_disk_scan"
    assert isinstance(rep_nested1["prewall_lake_disk_gb"], (int, float))
    assert float(rep_nested1["prewall_lake_disk_gb"]) > float(rep1["prewall_lake_disk_gb"])
    assert calls["scan"] == 1

    # Appending to a deeply nested file is bounded by cache TTL (never stays stale forever).
    deep_file = lake_dir / "orb_1m_bars" / "2026" / "10" / "deep.bin"
    deep_file.parent.mkdir(parents=True, exist_ok=True)
    deep_file.write_bytes(b"z" * (2 * 1024 * 1024))
    rep_deep_init = frontier_trigger_telemetry()
    assert isinstance(rep_deep_init, dict)
    assert rep_deep_init["prewall_lake_disk_source"] == "live_disk_scan"
    assert isinstance(rep_deep_init["prewall_lake_disk_gb"], (int, float))
    # In-place append at depth >= 2 leaves depth-1 metadata unchanged; expire TTL to verify rescan.
    with deep_file.open("ab") as fh:
        fh.write(b"z" * (6 * 1024 * 1024))
    status_path = tmp_path / "manifests" / "frontier_trigger_status.json"
    stale_doc = json.loads(status_path.read_text(encoding="utf-8"))
    stale_doc["prewall_lake_disk_scanned_at_utc"] = "2020-01-01T00:00:00+00:00"
    status_path.write_text(json.dumps(stale_doc), encoding="utf-8")
    rep_ttl_expired = frontier_trigger_telemetry()
    assert isinstance(rep_ttl_expired, dict)
    assert rep_ttl_expired["prewall_lake_disk_source"] == "live_disk_scan"
    assert isinstance(rep_ttl_expired["prewall_lake_disk_gb"], (int, float))
    assert float(rep_ttl_expired["prewall_lake_disk_gb"]) > float(
        rep_deep_init["prewall_lake_disk_gb"]
    )

    # TIER0_LAKE_DEEP_SCAN=1 forces a live rescan.
    scans_before_deep = calls["scan"]
    monkeypatch.setenv("TIER0_LAKE_DEEP_SCAN", "1")
    rep3 = frontier_trigger_telemetry()
    assert isinstance(rep3, dict)
    assert rep3["prewall_lake_disk_source"] == "live_disk_scan"
    assert calls["scan"] == scans_before_deep + 1
    monkeypatch.delenv("TIER0_LAKE_DEEP_SCAN", raising=False)

    # Explicit disk_bytes in PREWALL_LAKE_MANIFEST.json takes O(1) precedence over tar_bytes.
    disk_bytes_28g = int(28.5405 * (1024.0**3))
    (lake_dir / "PREWALL_LAKE_MANIFEST.json").write_text(
        json.dumps({"tar_bytes": 1648465920, "disk_bytes": disk_bytes_28g}),
        encoding="utf-8",
    )
    rep4 = frontier_trigger_telemetry()
    assert isinstance(rep4, dict)
    assert rep4["prewall_lake_disk_source"] == "manifest_disk_bytes"
    assert rep4["prewall_lake_disk_gb"] == pytest.approx(28.5405, abs=0.001)
    assert rep4["prewall_lake_gb"] == rep4["prewall_lake_disk_gb"]
    triggers4 = rep4["triggers"]
    tabicl4 = rep4["l12_tabicl_benchmark"]
    assert isinstance(triggers4, dict) and isinstance(tabicl4, dict)
    assert triggers4["l11_vortex_lake_gt_100gb"] is False

    # TabICLv2 trigger is empirical and artifact-backed: pending=True until completed receipt.
    assert tabicl4["present"] is False
    assert tabicl4["pending"] is True
    assert triggers4["l12_tabicl_benchmark_pending"] is True

    # Stringified "false", non-terminal PENDING, and unrecognized statuses (e.g. CANCELLED)
    # must NEVER produce completed=True / promoted=True / pending=False.
    tabicl_path = tmp_path / "manifests" / "l12_tabicl_benchmark_manifest.json"
    for bad_payload in (
        {"status": "PENDING", "completed": "false", "promoted": "false"},
        {"status": "PENDING", "completed": True, "promoted": True},
        {"status": "CANCELLED", "completed": True, "promoted": True},
        {"status": "PROMOTE", "completed": False, "promoted": True},
        {"status": "UNKNOWN", "completed": "false", "promoted": "false"},
    ):
        tabicl_path.write_text(json.dumps(bad_payload), encoding="utf-8")
        rep_bad = frontier_trigger_telemetry()
        assert isinstance(rep_bad, dict)
        tabicl_b = rep_bad["l12_tabicl_benchmark"]
        triggers_b = rep_bad["triggers"]
        assert isinstance(tabicl_b, dict) and isinstance(triggers_b, dict)
        assert tabicl_b["present"] is True
        assert tabicl_b["completed"] is False
        assert tabicl_b["promoted"] is False
        assert tabicl_b["pending"] is True
        assert triggers_b["l12_tabicl_benchmark_pending"] is True

    # DISCARD cannot claim promoted=True even if a contradictory promoted flag is set.
    tabicl_path.write_text(
        json.dumps(
            {
                "status": "DISCARD",
                "completed": True,
                "promoted": True,
                "generated_at_utc": "2026-11-29T08:00:00+00:00",
            }
        ),
        encoding="utf-8",
    )
    rep_done = frontier_trigger_telemetry()
    assert isinstance(rep_done, dict)
    tabicl_d = rep_done["l12_tabicl_benchmark"]
    triggers_d = rep_done["triggers"]
    assert isinstance(tabicl_d, dict) and isinstance(triggers_d, dict)
    assert tabicl_d["completed"] is True
    assert tabicl_d["promoted"] is False
    assert triggers_d["l12_tabicl_benchmark_pending"] is False

    # Genuine terminal PROMOTE receipt sets completed=True, promoted=True, pending=False.
    tabicl_path.write_text(
        json.dumps(
            {
                "status": "PROMOTE",
                "completed": True,
                "promoted": True,
                "generated_at_utc": "2026-11-29T08:05:00+00:00",
            }
        ),
        encoding="utf-8",
    )
    rep_promote = frontier_trigger_telemetry()
    assert isinstance(rep_promote, dict)
    tabicl_pr = rep_promote["l12_tabicl_benchmark"]
    triggers_pr = rep_promote["triggers"]
    assert isinstance(tabicl_pr, dict) and isinstance(triggers_pr, dict)
    assert tabicl_pr["completed"] is True
    assert tabicl_pr["promoted"] is True
    assert tabicl_pr["pending"] is False
    assert triggers_pr["l12_tabicl_benchmark_pending"] is False


def test_prewall_backtest_launchpad_job_and_unified_manifest(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from dagster import RunConfig, materialize

    from tier0_sota.definitions import (
        PrewallBacktestSetupConfig,
        prewall_backtest_suite_run,
        prewall_pit_audit,
        risk_kernel_sha256_attestation,
        unified_sota_backtest_manifest,
    )

    monkeypatch.setenv("TIER0_DATA_ROOT", str(tmp_path))
    monkeypatch.setenv("TIER0_DAGSTER_OFFLINE", "1")
    manifests = tmp_path / "manifests"
    tearsheets = manifests / "tearsheets"
    tearsheets.mkdir(parents=True, exist_ok=True)
    (tearsheets / "qc_lean_prewall_report.html").write_text("<html/>", encoding="utf-8")
    (manifests / "sim_backtest_coverage_manifest.json").write_text(
        json.dumps(
            {
                "compounding_run_id": "test-run-001",
                "sessions": {"count": 15, "first_date": "2026-09-25", "last_date": "2026-10-15"},
                "empirical_backtest": {
                    "total_orders": 120,
                    "total_fills": 118,
                    "win_rate": 0.55,
                    "total_return_pct": 1.25,
                },
            }
        ),
        encoding="utf-8",
    )
    (manifests / "tv_official_backtest_v4_manifest.json").write_text(
        json.dumps(
            {
                "strategy_sync": {"cloud_version": "4.0"},
                "aggregate_v4_8symbols": {"aggregate_profit_factor": 0.7087},
                "aggregate_v3_vs_v4_matched7": {"delta_aggregate_pf": 0.0509},
                "mlflow": {"experiment_id": "16"},
            }
        ),
        encoding="utf-8",
    )
    # Include a synthetic user home path to confirm sanitizer strips it cleanly.
    fake_home_path = "/home/" + "alice/scratch/test.json"
    (manifests / "sota_upstream_native_manifest.json").write_text(
        json.dumps(
            {
                "summary": {"source_hint": fake_home_path, "mlflow_canonical_runs": 25},
                "engine_reports": {"quantconnect_lean": {"total_orders": 4987}},
            }
        ),
        encoding="utf-8",
    )

    # Crypto / disallowed symbols must be rejected cleanly.
    with pytest.raises(ValueError, match="rejected"):
        prewall_backtest_suite_run(
            PrewallBacktestSetupConfig(symbols=["BTC-USD"], offline_dry_run=True)
        )

    res = materialize(
        [
            prewall_pit_audit,
            risk_kernel_sha256_attestation,
            prewall_backtest_suite_run,
            unified_sota_backtest_manifest,
        ],
        run_config=RunConfig(
            ops={
                "prewall_backtest_suite_run": PrewallBacktestSetupConfig(
                    symbols=["spy", "nvda", "soxs"],
                    max_days=15,
                    offline_dry_run=True,
                )
            }
        ),
    )
    assert res.success is True
    suite_out = res.output_for_node("prewall_backtest_suite_run")
    assert isinstance(suite_out, dict)
    assert suite_out["mode"] == "offline_dry_run"
    assert suite_out["symbols"] == ["SPY", "NVDA", "SOXS"]
    assert suite_out["paper_only"] is True
    assert suite_out["live_execution_enabled"] is False

    manifest_path = manifests / "unified_sota_backtest_manifest.json"
    assert manifest_path.is_file()
    raw_manifest = manifest_path.read_text(encoding="utf-8")
    assert "/home/" not in raw_manifest
    manifest_doc = json.loads(raw_manifest)
    assert manifest_doc["schema_version"] == "tier0.unified-sota-backtest-manifest.v2"
    assert len(manifest_doc["manifest_sha256"]) == 64
    assert manifest_doc["zero_custom_html_js"] is True
    assert manifest_doc["zero_crypto"] is True
    assert manifest_doc["risk_kernel_sha256_match"] is True
    assert manifest_doc["nautilus_v2"]["compounding_run_id"] == "test-run-001"
    assert manifest_doc["quantconnect_lean"]["report_present"] is True
    assert manifest_doc["tradingview_official_v4"]["present"] is True


def test_persymbol_performance_manifest_dagster_asset_offline(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from dagster import materialize

    from tier0_sota.definitions import (
        paper_farm_performance_snapshot,
        persymbol_performance_manifest,
        prewall_pit_audit,
        risk_kernel_sha256_attestation,
        shadow_replay_tca_parity_reconciliation,
        unified_sota_backtest_manifest,
    )

    monkeypatch.setenv("TIER0_DATA_ROOT", str(tmp_path))
    monkeypatch.setenv("TIER0_DAGSTER_OFFLINE", "1")
    res = materialize(
        [
            prewall_pit_audit,
            risk_kernel_sha256_attestation,
            paper_farm_performance_snapshot,
            shadow_replay_tca_parity_reconciliation,
            unified_sota_backtest_manifest,
            persymbol_performance_manifest,
        ]
    )
    assert res.success is True
    out = res.output_for_node("persymbol_performance_manifest")
    assert isinstance(out, dict)
    assert out["paper_only"] is True
    assert out["live_execution_enabled"] is False
    assert out["risk_kernel_sha256_match"] is True
    manifests = tmp_path / "manifests"
    assert (manifests / "persymbol_e2e_2020_2026_manifest.json").is_file()
    assert (manifests / "persymbol_e2e_2020_2026_rows.parquet").is_file()
    assert (manifests / "persymbol_unified_summary.parquet").is_file()


def test_unified_manifest_discovers_prewall_dossiers_in_hypothesis_order(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tier0_sota.definitions import EXPECTED_RISK_SHA256, unified_sota_backtest_manifest

    monkeypatch.setenv("TIER0_DATA_ROOT", str(tmp_path))
    monkeypatch.setenv("TIER0_DAGSTER_OFFLINE", "1")
    manifests = tmp_path / "manifests"
    (manifests / "dossiers").mkdir(parents=True)
    stamp = "2026-11-29T22:35:11Z"
    for hid, doc in {
        "h1000": {"status": "PENDING", "selected_arm_id": "baseline"},
        "h117": {
            "schema_version": "tier0.h117.dossier.v1",
            "created_utc": stamp,
            "verdict": "DISCARD",
            "selected_arm": "selective",
        },
        "h116": {
            "schema_version": "tier0.prewall-h116-falsification-dossier.v1",
            "generated_at_utc": stamp,
            "verdict": {"overall_verdict": "DISCARD"},
            "tuning": {"widths": {"LONG": 4, "SHORT": 4}},
        },
        "h111": {"status": "COMPLETE", "tuning": {"selected_arm_id": "H111_A02"}},
        "h110": {"status": "OUT_OF_SCOPE"},
        "historical": {"status": "NOT_A_HYPOTHESIS"},
    }.items():
        (manifests / f"{hid}_prewall_dossier.json").write_text(json.dumps(doc), encoding="utf-8")

    unified_sota_backtest_manifest()
    output = manifests / "unified_sota_backtest_manifest.json"
    result = json.loads(output.read_bytes())
    hypotheses = result["nautilus_v2"]["hypotheses_dossiers"]
    assert list(hypotheses) == ["h111", "h116", "h117", "h1000"]
    assert hypotheses["h111"]["status"] == "COMPLETE"
    assert hypotheses["h111"]["selected_arm_id"] == "H111_A02"
    assert hypotheses["h116"]["status"] == hypotheses["h117"]["status"] == "DISCARD"
    assert hypotheses["h116"]["generated_at_utc"] == hypotheses["h117"]["generated_at_utc"] == stamp
    assert hypotheses["h116"]["selected_arm_id"] is None  # Per-leg widths, not a single arm ID.
    assert hypotheses["h117"]["selected_arm_id"] == "selective"
    assert hypotheses["h117"]["schema_version"] == "tier0.h117.dossier.v1"
    assert hypotheses["h1000"]["selected_arm_id"] == "baseline"
    assert result["conviction_leverage_dossier"] == {
        "present": False,
        "verdict": None,
        "dry_run": None,
        "risk_kernel_sha256": None,
        "generated_at_utc": None,
    }

    # research.write_conviction_leverage_prewall_dossier emits the verdict on its measured leg.
    conviction = {
        "holdout_six_gate": {"SHORT": {"verdict": "DISCARD"}},
        "promoted_1x_and_2x": False,
        "risk_kernel_sha256": EXPECTED_RISK_SHA256,
        "generated_at_utc": stamp,
    }
    (manifests / "dossiers" / "conviction_leverage_prewall_dossier.json").write_text(
        json.dumps(conviction), encoding="utf-8"
    )
    unified_sota_backtest_manifest()
    assert json.loads(output.read_bytes())["conviction_leverage_dossier"] == {
        "present": True,
        "verdict": "DISCARD",
        "dry_run": False,
        "risk_kernel_sha256": EXPECTED_RISK_SHA256,
        "generated_at_utc": stamp,
    }

    # A dry-run dossier must never appear as a measured promotion.
    (manifests / "dossiers" / "conviction_leverage_prewall_dossier.json").write_text(
        json.dumps(
            {
                "dry_run": True,
                "promoted_1x_and_2x": True,
                "risk_kernel_sha256": EXPECTED_RISK_SHA256,
                "generated_at_utc": stamp,
            }
        ),
        encoding="utf-8",
    )
    # Legacy prewall_h118_falsification_dossier fallback and non-dict tuning list must not crash.
    (manifests / "prewall_h118_falsification_dossier.json").write_text(
        json.dumps(
            {
                "status": "COMPLETE",
                "tuning": [{"arm": "A"}],
                "selected_arm": "H118_A",
            }
        ),
        encoding="utf-8",
    )
    unified_sota_backtest_manifest()
    res_dry = json.loads(output.read_bytes())
    assert res_dry["conviction_leverage_dossier"]["verdict"] == "DRY_RUN"
    assert res_dry["conviction_leverage_dossier"]["dry_run"] is True
    assert res_dry["nautilus_v2"]["hypotheses_dossiers"]["h118"]["selected_arm_id"] == "H118_A"


def test_paper_farm_performance_snapshot_sentinel590_companion_controls(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Paired Sentinel 590 controls separating canonical payload integrity and raw byte witness."""
    import hashlib

    from dagster import materialize

    from tier0_sota.live.performance import PaperPerformanceAggregator

    monkeypatch.delenv("TIER0_PAPER_PERF_EXPECTED_SHA256", raising=False)
    monkeypatch.setenv("TIER0_DATA_ROOT", str(tmp_path))

    manifests_dir = tmp_path / "manifests"
    manifests_dir.mkdir(parents=True, exist_ok=True)
    agg = PaperPerformanceAggregator(manifest_dir=manifests_dir)
    produced = agg.aggregate(accounts=("ALPACA_PA1",))

    perf_path = manifests_dir / "paper_farm_live_performance_manifest.json"
    witness_path = manifests_dir / "paper_farm_live_performance_manifest.json.sha256"
    assert perf_path.is_file() and witness_path.is_file()
    orig_bytes = perf_path.read_bytes()
    orig_sha = hashlib.sha256(orig_bytes).hexdigest()
    orig_witness_text = witness_path.read_text(encoding="utf-8")

    def _run_both() -> tuple[dict[str, object], dict[str, object]]:
        direct = paper_farm_performance_snapshot()
        assert isinstance(direct, dict)
        mat = materialize([paper_farm_performance_snapshot])
        assert mat.success is True
        mat_out = mat.output_for_node("paper_farm_performance_snapshot")
        assert isinstance(mat_out, dict)
        return direct, mat_out

    # (a) Valid producer output + matching companion -> valid=True, raw witness verified.
    for out in _run_both():
        assert out["present"] is True
        assert out["valid"] is True
        assert out["status"] == "valid"
        assert out["canonical_payload_integrity_verified"] is True
        assert out["raw_producer_witness_verified"] is True
        assert out["witness_status"] == "matched"
        assert out["content_sha256"] == orig_sha
        assert out["payload_sha256"] == produced["payload_sha256"]

    # (b) Missing companion (and no TIER0_PAPER_PERF_EXPECTED_SHA256) -> missing_witness.
    witness_path.unlink()
    for out in _run_both():
        assert out["present"] is False
        assert out["valid"] is False
        assert out["status"] == "missing_witness"
        assert out["canonical_payload_integrity_verified"] is True
        assert out["raw_producer_witness_verified"] is False
        assert out["witness_status"] == "missing"
        assert out["content_sha256"] == orig_sha

    # Explicit env witness without companion passes only on exact digest match; fails on mismatch.
    monkeypatch.setenv("TIER0_PAPER_PERF_EXPECTED_SHA256", orig_sha)
    env_ok = paper_farm_performance_snapshot()
    assert isinstance(env_ok, dict)
    assert env_ok["present"] is True
    assert env_ok["valid"] is True
    assert env_ok["status"] == "valid"
    assert env_ok["raw_producer_witness_verified"] is True
    assert env_ok["witness_status"] == "matched"

    monkeypatch.setenv("TIER0_PAPER_PERF_EXPECTED_SHA256", "0" * 64)
    env_bad = paper_farm_performance_snapshot()
    assert isinstance(env_bad, dict)
    assert env_bad["present"] is False
    assert env_bad["valid"] is False
    assert env_bad["status"] == "digest_mismatch"
    assert env_bad["canonical_payload_integrity_verified"] is True
    assert env_bad["raw_producer_witness_verified"] is False
    assert env_bad["witness_status"] == "mismatch"
    monkeypatch.delenv("TIER0_PAPER_PERF_EXPECTED_SHA256", raising=False)

    # (c1) Format-only re-serialization with missing companion (format-only-change-no-companion):
    # canonical payload hash still matches, raw bytes changed, companion absent -> missing_witness.
    parsed_doc = json.loads(orig_bytes.decode("utf-8"))
    reformatted_bytes = json.dumps(parsed_doc, separators=(",", ":"), sort_keys=True).encode(
        "utf-8"
    )
    assert reformatted_bytes != orig_bytes
    perf_path.write_bytes(reformatted_bytes)
    reformatted_sha = hashlib.sha256(reformatted_bytes).hexdigest()
    assert reformatted_sha != orig_sha
    for out in _run_both():
        assert out["present"] is False
        assert out["valid"] is False
        assert out["status"] == "missing_witness"
        assert out["canonical_payload_integrity_verified"] is True
        assert out["raw_producer_witness_verified"] is False
        assert out["witness_status"] == "missing"
        assert out["content_sha256"] == reformatted_sha

    # (c2) Format-only re-serialization with original companion -> digest_mismatch.
    witness_path.write_text(orig_witness_text, encoding="utf-8")
    for out in _run_both():
        assert out["present"] is False
        assert out["valid"] is False
        assert out["status"] == "digest_mismatch"
        assert out["canonical_payload_integrity_verified"] is True
        assert out["raw_producer_witness_verified"] is False
        assert out["witness_status"] == "mismatch"
        assert out["content_sha256"] == reformatted_sha

    # (d) Non-UTF-8 binary 0xff (and malformed/empty) companion -> fail-closed digest_mismatch,
    # never raises UnicodeDecodeError.
    perf_path.write_bytes(orig_bytes)
    for bad_companion in (b"\xff", b"\xff\xfe\x00not-utf8", b"", b"not-a-valid-sha256\n"):
        witness_path.write_bytes(bad_companion)
        for out in _run_both():
            assert out["present"] is False
            assert out["valid"] is False
            assert out["status"] == "digest_mismatch"
            assert out["canonical_payload_integrity_verified"] is True
            assert out["raw_producer_witness_verified"] is False
            assert out["witness_status"] == "mismatch"
            assert out["content_sha256"] == orig_sha


def test_item678_dagster_schedules_stopped_offline_default_and_reflection_fit_pit_cutoff(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Item 678 / Item 712: reflection schedule defaults RUNNING (FIT <= 2026-10-01, offline
    default outside 18:00-20:30 ET, LIVE_EXECUTION_ENABLED=false guard), frontier schedule stays
    STOPPED, and reflection rejects post-2026-10-01 sealed holdout inputs fail-closed."""
    from datetime import datetime
    from zoneinfo import ZoneInfo

    import polars as pl
    from scripts.run_compounding_reflection import (
        _load_lake_prewall_cohort,
        assert_reflection_fit_date,
        assert_reflection_fit_frame,
        generate_sota_closed_loop_v2_signals,
    )

    from tier0_sota.definitions import compounding_self_reflection_snapshot
    from tier0_sota.discovery import BAR_DURATION_NS, FIT_END_ISO, PreWallViolationError

    # 1. Reflection schedule defaults RUNNING (offline/FIT-only), frontier stays STOPPED,
    #    and reflection cron sits outside 18:00-20:30 ET live trading exclusion window.
    assert daily_compounding_reflection_schedule.default_status == DefaultScheduleStatus.RUNNING
    assert daily_frontier_and_parity_schedule.default_status == DefaultScheduleStatus.STOPPED
    minute_s, hour_s, *_ = str(daily_compounding_reflection_schedule.cron_schedule).split()
    cron_minutes = int(hour_s) * 60 + int(minute_s)
    assert not (18 * 60 <= cron_minutes <= 20 * 60 + 30), (
        f"reflection cron {daily_compounding_reflection_schedule.cron_schedule!r} "
        "falls inside 18:00-20:30 ET live trading exclusion window"
    )

    # 2. compounding_self_reflection_snapshot refuses LIVE_EXECUTION_ENABLED != false fail-closed
    #    and defaults to offline when env is unset.
    monkeypatch.setenv("TIER0_DATA_ROOT", str(tmp_path))
    monkeypatch.setenv("TIER0_DAGSTER_ACTIVE_REFLECT", "1")
    monkeypatch.delenv("TIER0_DAGSTER_OFFLINE", raising=False)
    monkeypatch.setenv("LIVE_EXECUTION_ENABLED", "true")
    with pytest.raises(PermissionError, match="LIVE_EXECUTION_ENABLED"):
        compounding_self_reflection_snapshot()
    monkeypatch.setenv("LIVE_EXECUTION_ENABLED", "false")
    captured_kwargs: dict[str, object] = {}

    def _fake_reflection(**kwargs: object) -> dict[str, object]:
        captured_kwargs.update(kwargs)
        return {
            "schema_version": "tier0.compounding-self-reflection-manifest.v2",
            "generated_at_utc": "2026-12-08T00:00:00+00:00",
            "data_source": "offline_deterministic_fixture",
            "optuna": {"best_profile": "core_24x5_compound", "best_value": 1.0},
            "cross_leg_falsification": {},
            "inspect": {"accuracy": 1.0},
            "safety": {"risk_sha256_match": True},
        }

    monkeypatch.setattr(
        "scripts.run_compounding_reflection.run_compounding_reflection",
        _fake_reflection,
    )
    rep = compounding_self_reflection_snapshot()
    assert isinstance(rep, dict)
    assert captured_kwargs["offline"] is True
    assert captured_kwargs["mode"] == "offline"
    assert "manifest_dir" not in captured_kwargs

    shared = tmp_path / "manifests"
    shared.mkdir(exist_ok=True)
    (shared / "compounding_self_reflection_manifest.json").write_text(
        '{"generated_at_utc":"2026-10-01T21:00:00Z"}', encoding="utf-8"
    )
    with monkeypatch.context() as inactive:
        inactive.setenv("TIER0_DAGSTER_ACTIVE_REFLECT", "0")
        inactive.setenv("TIER0_DAGSTER_OFFLINE", "0")
        from scripts import run_nonstop_compounding_loop as loop

        destinations = []
        inactive.setenv("TIER0_DAGSTER_NONSTOP_LOOP", "1")
        inactive.setattr(
            loop, "run_compounding_iteration", lambda **kw: destinations.append(kw["manifest_dir"])
        )
        lake = compounding_self_reflection_snapshot()
        assert destinations == [shared]
        assert isinstance(lake, dict)
        assert lake["generated_at_utc"] == "2026-10-01T21:00:00Z"
        inactive.setenv("TIER0_DAGSTER_OFFLINE", "1")
        offline = compounding_self_reflection_snapshot()
        assert isinstance(offline, dict)
        assert offline["present"] is False

    # 3. FIT PIT cutoff (2026-10-01) accepts <= 2026-10-01 and rejects Oct 2-15 holdout fail-closed.
    assert assert_reflection_fit_date("2026-10-01").isoformat() == FIT_END_ISO
    for holdout_day in ("2026-10-02", "2026-10-08", "2026-10-14", "2026-10-15"):
        with pytest.raises(PreWallViolationError, match="2026-10-01"):
            assert_reflection_fit_date(holdout_day)

    holdout_t_ns = (
        int(datetime(2026, 10, 2, 9, 30, tzinfo=ZoneInfo("America/New_York")).timestamp())
        * 1_000_000_000
    )
    holdout_bars = pl.DataFrame(
        {
            "symbol": ["NVDA"] * 45,
            "t_ns": [holdout_t_ns + i * BAR_DURATION_NS for i in range(45)],
            "t_close_ns": [holdout_t_ns + (i + 1) * BAR_DURATION_NS for i in range(45)],
            "o": [100.0] * 45,
            "h": [101.0] * 45,
            "l": [99.0] * 45,
            "c": [100.5] * 45,
            "v": [20_000.0] * 45,
        }
    )
    with pytest.raises(PreWallViolationError, match="2026-10-01"):
        assert_reflection_fit_frame(holdout_bars)
    with pytest.raises(PreWallViolationError, match="2026-10-01"):
        generate_sota_closed_loop_v2_signals(holdout_bars)

    # Lake dir containing only Oct 2-15 holdout dates raises PreWallViolationError fail-closed.
    fake_lake = tmp_path / "holdout-only-lake"
    (fake_lake / "alpaca-sip" / "raw" / "bars-1min" / "2026-10-02").mkdir(parents=True)
    with pytest.raises(PreWallViolationError, match="2026-10-01"):
        _load_lake_prewall_cohort(fake_lake)
