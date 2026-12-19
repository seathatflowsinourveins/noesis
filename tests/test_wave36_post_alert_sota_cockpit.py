"""Offline deterministic tests for Wave 36D Post-Alert Performance & Early Meta-Trend Cockpit."""

from __future__ import annotations

import ast
import hashlib
import json
import shutil
import subprocess
import tempfile
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any

import duckdb
import pytest
from pydantic import ValidationError

from tier0_sota import risk as risk_kernel
from tier0_sota.tv import post_alert_performance_monitor as post_alert_monitor
from tier0_sota.tv import post_alert_sota_cockpit as cockpit

REPO_ROOT = Path(__file__).resolve().parents[1]
ENGINE_SRC = REPO_ROOT / "src" / "tier0_sota" / "tv" / "post_alert_sota_cockpit.py"
MARIMO_APP = REPO_ROOT / "docker" / "marimo" / "post_alert_sota_cockpit.py"
FIXED_NOW_UTC = datetime(2026, 12, 16, 22, 30, 0, tzinfo=UTC)


def _write_json(path: Path, payload: Any) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path


def _seal_post_alert_doc(doc: dict[str, Any]) -> dict[str, Any]:
    """Attach canonical post-alert safety guards and integrity digest matching producer."""
    sealed = dict(doc)
    sealed.setdefault("schema_version", post_alert_monitor.SCHEMA_VERSION)
    sealed.setdefault("paper_only", True)
    sealed.setdefault("live_execution_enabled", False)
    sealed.setdefault("order_eligible", False)
    sealed.setdefault("semi_auto_confirmed", False)
    sealed.setdefault("mac_broker_ports", 0)
    sealed.setdefault("holdout_rows_opened", 0)
    sealed.setdefault("grading_mode", "LIVE_RECORD_SHADOW")
    sealed.setdefault("generated_at_utc", FIXED_NOW_UTC.isoformat())
    sealed.setdefault(
        "compounding_tuning_signals",
        {"holdout_contaminated": False, "cpcv_pbo": 0.20, "optuna_ready": True},
    )
    sealed.setdefault("horizon_window", {"min_horizon_sec": 60, "max_horizon_sec": 3600})
    sealed.setdefault("risk_kernel_immutable_verified", True)
    sealed.setdefault("risk_kernel_sha256", cockpit.EXPECTED_RISK_KERNEL_SHA256)
    sealed.setdefault(
        "safety_guards",
        {
            "live_execution_enabled": False,
            "paper_only": True,
            "semi_auto_confirmed": False,
            "order_eligible": False,
            "mac_broker_ports": 0,
            "holdout_rows_opened": 0,
            "risk_kernel_immutable_verified": True,
            "risk_kernel_sha256": cockpit.EXPECTED_RISK_KERNEL_SHA256,
        },
    )
    sealed["manifest_sha256"] = post_alert_monitor.compute_manifest_sha256(sealed)
    return sealed


def _valid_perf_and_cov_dicts(
    now_utc: datetime = FIXED_NOW_UTC,
    *,
    ibkr_unprotected: int = 0,
    extra_perf: dict[str, Any] | None = None,
    extra_cov: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Construct complete canonical ALL_FARM_ACCOUNTS perf + tier0.lossless-coverage.v1 payloads."""
    cov_doc: dict[str, Any] = {
        "schema_version": "tier0.lossless-coverage.v1",
        "environment": "PAPER",
        "generated_at_utc": now_utc.isoformat(),
        "paper_only": True,
        "live_execution_enabled": False,
        "complete": True,
        "accounts_not_read": [],
        "orders_unreadable_accounts": [],
        "rate_budget": {
            "ALPACA_PA1": {"remaining": 180},
            "ALPACA_PA2": {"remaining": 180},
            "ALPACA_PA3": {"remaining": 180},
        },
        "entry_hold_positions": [],
        "fractional_unprotected_qty": "0",
        "unprotected_shares_count": 0,
        "all_shares_protected": True,
    }
    if extra_cov:
        cov_doc.update(extra_cov)
    perf_doc: dict[str, Any] = {
        "schema_version": "tier0.paper-farm-live-performance.v1",
        "generated_at_utc": now_utc.isoformat(),
        "paper_only": True,
        "live_execution_enabled": False,
        "per_lane": {
            "ALPACA_PA1": {
                "paper_only": True,
                "live_execution_enabled": False,
                "status_present": True,
                "worker_verified": True,
                "ready": None,
                "tcp_reachable": None,
            },
            "ALPACA_PA2": {
                "paper_only": True,
                "live_execution_enabled": False,
                "status_present": True,
                "worker_verified": True,
                "ready": None,
                "tcp_reachable": None,
            },
            "ALPACA_PA3": {
                "paper_only": True,
                "live_execution_enabled": False,
                "status_present": True,
                "worker_verified": True,
                "ready": None,
                "tcp_reachable": None,
            },
            "IBKR_DU_4002": {
                "paper_only": True,
                "live_execution_enabled": False,
                "status_present": True,
                "worker_verified": True,
                "ready": True,
                "tcp_reachable": True,
                "unprotected_shares_count": ibkr_unprotected,
                "all_shares_protected": ibkr_unprotected == 0,
            },
        },
    }
    if extra_perf:
        perf_doc.update(extra_perf)
    return perf_doc, cov_doc


def _nominal_pine_summary(**overrides: Any) -> cockpit.PineCompanionCockpitSummary:
    """Explicitly construct a valid nominal #462 PineCompanionCockpitSummary."""
    base: dict[str, Any] = {
        "script_path": "pine/pure_upstream/tier0_pure_upstream_sota_24x5.pine",
        "loc": 141,
        "plot_slots": 13,
        "max_plot_slots": 16,
        "request_calls": 1,
        "alertcondition_count": 3,
        "raw_alert_calls": 0,
        "show_card_default_false": True,
        "plot_vwap_default_false": True,
        "clean_status_line": True,
        "min_price_pane_height_pct": 65,
        "max_lower_subpanes": 1,
        "admitted_ta_pin": "TradingView/ta/14",
        "cdp_token_count": 0,
        "custom_block_count": 0,
        "passes_v2_contract": True,
    }
    base.update(overrides)
    return cockpit.PineCompanionCockpitSummary(**base)


def _build_synthetic_data_root(tmp_path: Path) -> Path:
    manifests = tmp_path / "manifests"
    manifests.mkdir(parents=True, exist_ok=True)

    _write_json(
        manifests / "live_whole_market_movers_manifest.json",
        {
            "schema_version": "tier0.whole-market-movers.v2",
            "generated_at_utc": "2026-12-16T22:25:00+00:00",
            "early_stage_ignition_movers": [
                {
                    "symbol": "MU",
                    "side": "BUY",
                    "session": "RTH",
                    "last_price": 124.50,
                    "daily_change_pct": 4.8,
                    "rvol_normalized": 3.4,
                    "ofi_norm_5s": 0.62,
                    "spread_bps": 4.2,
                    "dollar_vol": 420_000_000.0,
                    "pre_parabolic": True,
                    "mtf_sync_score": 0.85,
                    "stage": "EARLY_IGNITION",
                },
                {
                    "symbol": "MB",
                    "side": "LONG",
                    "session": "AFTER_HOURS",
                    "last_price": 5.26,
                    "daily_change_pct": 71.9,
                    "rvol_normalized": 14.2,
                    "ofi_norm_5s": 0.48,
                    "spread_bps": 32.0,
                    "dollar_vol": 9_500_000.0,
                    "pre_parabolic": False,
                    "mtf_aligned": True,
                    "stage": "PARABOLIC_CHASE",
                },
                {
                    "symbol": "NVDA",
                    "side": "LONG",
                    "session": "PRE_MARKET",
                    "last_price": 142.50,
                    "daily_change_pct": 3.1,
                    "rvol_normalized": 2.9,
                    "ofi_norm_5s": 0.51,
                    "spread_bps": 3.0,
                    "dollar_vol": 900_000_000.0,
                    "pre_parabolic": True,
                    "mtf_aligned": False,
                    "stage": "FIRST_HINT",
                },
            ],
        },
    )

    _write_json(
        manifests / "w33_power_hour_alert_after_manifest.json",
        _seal_post_alert_doc(
            {
                "generated_at_utc": "2026-12-16T20:04:38+00:00",
                "by_track": {
                    cockpit.TRACK_1_TECHNICAL_SECTOR_MID_LARGE: {
                        "total_alerts": 6,
                        "usable_denominator": 6,
                        "classification_counts": {
                            "TRUE_EARLY_META_TREND": 5,
                            "POST_INCENTIVE_CHASE_TRAP": 1,
                            "FALSE_ALARM_NOISE": 0,
                            "PENDING_OUTCOME": 0,
                        },
                    },
                },
                "records": [
                    {
                        "symbol": sym_m,
                        "track": cockpit.TRACK_1_TECHNICAL_SECTOR_MID_LARGE,
                        "side": "LONG",
                        "classification": "TRUE_EARLY_META_TREND",
                        "entry_price": "124.50",
                        "net_bps": 310.5,
                        "mfe_bps": 360.0,
                        "mae_bps": -22.0,
                        "r_multiple": 2.4,
                        "highest_lossless_tier_reached": "T3_2R_LOCK_135R",
                        "forward_bars_evaluated": 1,
                        "alert_ts_utc": f"2026-12-16T13:{20 + idx_m:02d}:40Z",
                        "eval_ts_utc": f"2026-12-16T13:{40 + idx_m:02d}:40Z",
                    }
                    for idx_m, sym_m in enumerate(("MU", "NVDA", "AMD", "AAPL", "MSFT"))
                ]
                + [
                    {
                        "symbol": "SOXL",
                        "track": cockpit.TRACK_1_TECHNICAL_SECTOR_MID_LARGE,
                        "side": "LONG",
                        "classification": "POST_INCENTIVE_CHASE_TRAP",
                        "entry_price": "43.6250",
                        "net_bps": -45.0,
                        "mfe_bps": 18.0,
                        "mae_bps": -75.0,
                        "r_multiple": -0.4,
                        "highest_lossless_tier_reached": "NONE",
                        "forward_bars_evaluated": 1,
                        "alert_ts_utc": "2026-12-15T14:15:00Z",
                        "eval_ts_utc": "2026-12-15T14:30:00Z",
                    },
                ],
            }
        ),
    )

    _write_json(
        manifests / "w28_optuna_e2e_summary.json",
        {
            "prewall_pit_3fold": {
                "mode": "prewall_pit",
                "verdict": "ACCEPTED",
                "n_folds": 3,
                "baseline_oos": {"net_expectancy_bps": 44.8688},
                "optuna_oos": {
                    "net_expectancy_bps": 224.6088,
                    "net_profit_factor": 8.2208,
                    "max_drawdown_bps": 217.74,
                },
                "falsification": {"passed": True},
            }
        },
    )

    perf_payload, cov_payload = _valid_perf_and_cov_dicts(
        extra_perf={
            "live_lane_performance": {
                "schema_version": "tier0.live-lane-performance-manifest.v1",
                "paper_only": False,
                "live_execution_enabled": False,
                "unprotected_shares_count": 0,
                "all_shares_protected": True,
            },
            "active_trailed_positions": [
                {
                    "symbol": "AMD",
                    "side": "BUY",
                    "session": "RTH",
                    "entry_price": "132.40",
                    "dollar_vol": 350_000_000.0,
                    "spread_bps": 4.5,
                    "last_price": 132.40,
                }
            ],
        },
    )
    cov_out = _write_json(manifests / "lossless_coverage_manifest.json", cov_payload)
    cov_sha = hashlib.sha256(cov_out.read_bytes()).hexdigest()
    cov_out.with_name(f"{cov_out.name}.sha256").write_text(
        f"{cov_sha}  {cov_out.name}\n", encoding="utf-8"
    )
    perf_payload["payload_sha256"] = cockpit._compute_perf_payload_sha256(perf_payload)
    perf_out = _write_json(manifests / "paper_farm_live_performance_manifest.json", perf_payload)
    perf_file_sha = hashlib.sha256(perf_out.read_bytes()).hexdigest()
    perf_out.with_name(f"{perf_out.name}.sha256").write_text(
        f"{perf_file_sha}  {perf_out.name}\n", encoding="utf-8"
    )

    tv_db = manifests / "tv_half_auto_audit.duckdb"
    with duckdb.connect(str(tv_db)) as conn:
        conn.execute("CREATE TABLE tv_staged_presets (symbol VARCHAR, semi_auto_confirmed BOOLEAN)")
        conn.execute("INSERT INTO tv_staged_presets VALUES ('MU', false), ('NVDA', false)")

    return tmp_path


def test_full_cockpit_snapshot_tracks_safety_optuna_and_tv_blueprint(tmp_path: Path) -> None:
    """Verify all 4 cockpit views populate accurately with strict safety & Track 1/2 separation."""
    data_root = _build_synthetic_data_root(tmp_path)
    snap = cockpit.build_cockpit_snapshot(
        data_root=data_root, repo_root=REPO_ROOT, now_utc=FIXED_NOW_UTC
    )

    # Immutable safety invariants
    assert snap.safety.paper_only is True
    assert snap.safety.live_execution_enabled is False
    assert snap.safety.semi_auto_confirmed is False
    assert snap.safety.order_eligible is False
    assert snap.safety.mac_broker_ports == 0
    assert snap.safety.risk_kernel_sha256 == cockpit.EXPECTED_RISK_KERNEL_SHA256
    assert snap.safety.protection_verified is True
    assert snap.safety.unprotected_shares_count == 0
    assert snap.safety.all_shares_protected is True
    assert snap.safety.tv_audit_db_present is True
    assert snap.safety.staged_presets_total == 2
    assert snap.safety.staged_semi_auto_confirmed_true == 0
    assert snap.safety.data_root_status == "CONNECTED_READ_ONLY"
    assert snap.safety.degraded_notices == ()

    # View 1: Track 1 vs Track 2 separation + POST_INCENTIVE_CHASE_REJECT + MTF badge
    assert snap.ranker_df.height == 3
    by_sym = {r["symbol"]: r for r in snap.ranker_df.to_dicts()}
    assert by_sym["MU"]["track"] == cockpit.TRACK_1_TECHNICAL_SECTOR_MID_LARGE
    assert by_sym["MU"]["side"] == "LONG"
    assert by_sym["MU"]["chase_status"] == "EARLY_IGNITION_PASS"
    assert "MTF_ALIGNED" in by_sym["MU"]["mtf_agreement"]
    assert by_sym["MB"]["track"] == cockpit.TRACK_2_SMALL_CAP_EARLY_EXTREME
    assert by_sym["MB"]["chase_status"] == "POST_INCENTIVE_CHASE_REJECT"
    assert by_sym["NVDA"]["mtf_agreement"] == "MTF_DIVERGENT (non-blocking)"

    filtered = cockpit.filter_early_mover_ranker_df(
        snap.ranker_df,
        track_filter=cockpit.TRACK_1_TECHNICAL_SECTOR_MID_LARGE,
        hide_chase_rejected=True,
        symbol_query="mu",
    )
    assert filtered.height == 1
    assert filtered["symbol"].to_list() == ["MU"]

    # View 2: Post-alert outcomes + mature_n/30 + NYSE sessions/20 + Optuna CPCV table
    t1, t2 = snap.track_progress
    assert t1.mature_n == 6 and t1.mature_target == 30
    assert t1.mature_progress_pct == 20.0
    assert t1.nyse_sessions_observed == 2
    assert t1.true_early_meta_trend == 5
    assert t1.post_incentive_chase_trap == 1
    assert t1.promotion_gate_status == "INSUFFICIENT_SAMPLE"
    assert t2.mature_n == 0 and t2.promotion_gate_status == "INSUFFICIENT_SAMPLE"
    assert snap.post_alert_records_df.height == 6
    assert snap.optuna_cpcv_df.height == 1
    assert snap.optuna_cpcv_df["verdict"].to_list() == ["ACCEPTED"]

    # View 3: Tiered lossless Rule-612 delegation (includes AMD active position + ranked symbols)
    tier_by_sym = {r["symbol"]: r for r in snap.lossless_tier_df.to_dicts()}
    assert {"AMD", "MU", "MB", "NVDA"} <= set(tier_by_sym)
    assert tier_by_sym["AMD"]["track"] == cockpit.TRACK_1_TECHNICAL_SECTOR_MID_LARGE
    assert tier_by_sym["AMD"]["side"] == "LONG"
    assert tier_by_sym["NVDA"]["capped_stop_r612"] == str(
        risk_kernel.compute_capped_stop_price(Decimal("142.50"), "LONG")
    )
    assert tier_by_sym["NVDA"]["protection_authority"] == "src/tier0_sota/risk.py"
    assert "STOP_LIMIT" in tier_by_sym["MB"]["order_mode"]
    assert "STOP_MARKET" in tier_by_sym["MU"]["order_mode"]

    # View 1 display helper: keeps numeric 'ofi' when present, omits 'ofi' when 100% null
    disp_with_ofi, widths_with_ofi, wrapped_with_ofi = cockpit.format_ranker_display_df(
        snap.ranker_df
    )
    assert "ofi" in disp_with_ofi.columns
    assert "ofi" in widths_with_ofi
    assert set(disp_with_ofi.columns) == set(widths_with_ofi.keys())
    assert {"chase", "mtf_post", "session"} <= set(wrapped_with_ofi)

    null_ofi_ranker = cockpit.build_early_mover_ranker_df(
        {
            "early_stage_ignition_movers": [
                {
                    "symbol": "NVDA",
                    "side": "LONG",
                    "session": "RTH",
                    "last_price": 142.50,
                    "daily_change_pct": 3.1,
                    "rvol_normalized": 2.9,
                    "spread_bps": 3.0,
                    "dollar_vol": 900_000_000.0,
                }
            ]
        }
    )
    disp_no_ofi, widths_no_ofi, _ = cockpit.format_ranker_display_df(null_ofi_ranker)
    assert "ofi" not in disp_no_ofi.columns
    assert "ofi" not in widths_no_ofi
    assert set(disp_no_ofi.columns) == set(widths_no_ofi.keys())

    # Audit DB discovery prefers manifests/tv_sota_pack/tv_half_auto_audit.duckdb cleanly
    pack_root = tmp_path / "pack_audit_root"
    pack_db = pack_root / "manifests" / "tv_sota_pack" / "tv_half_auto_audit.duckdb"
    pack_db.parent.mkdir(parents=True, exist_ok=True)
    with duckdb.connect(str(pack_db)) as conn:
        conn.execute("CREATE TABLE tv_staged_presets (symbol VARCHAR, semi_auto_confirmed BOOLEAN)")
        conn.executemany(
            "INSERT INTO tv_staged_presets VALUES (?, ?)",
            [(f"SYM{i}", False) for i in range(15)],
        )
    snap_pack = cockpit.build_cockpit_snapshot(
        data_root=pack_root, repo_root=REPO_ROOT, now_utc=FIXED_NOW_UTC
    )
    assert snap_pack.safety.tv_audit_db_present is True
    assert snap_pack.safety.staged_presets_total == 15
    assert snap_pack.safety.staged_semi_auto_confirmed_true == 0
    assert "missing:tv_half_auto_audit.duckdb" not in snap_pack.safety.degraded_notices

    # View 4: Pure-upstream TV catalog & admitted #462 ta/14 parity
    catalog_comps = set(snap.tv_upstream_catalog_df["component"].to_list())
    assert {
        "TradingView/ta/14",
        "TradingView/RelativeValue/3",
        "TradingView/TechnicalRating/3",
        "PineCoders/Time/5",
        "STD;VWAP",
        "STD;Volume",
        "STD;Volume%1Delta",
    } <= catalog_comps
    ta14_row = next(
        r for r in snap.tv_upstream_catalog_df.to_dicts() if r["component"] == "TradingView/ta/14"
    )
    assert ta14_row["status"] == "ADMITTED_IN_UPSTREAM_MAP"
    diff_by_lib = {r["library"]: r for r in snap.ta14_upgrade_diff_df.to_dicts()}
    assert {"TradingView/ta", "TradingView/RelativeValue", "PineCoders/Time"} <= set(diff_by_lib)
    assert diff_by_lib["TradingView/ta"]["migration_gate"] == "ADMITTED_ACTIVE_ON_MAIN"
    assert diff_by_lib["TradingView/RelativeValue"]["migration_gate"] == "ADMITTED_ACTIVE_ON_MAIN"
    assert diff_by_lib["PineCoders/Time"]["migration_gate"] == "ADMITTED_ACTIVE_ON_MAIN"
    assert snap.pine_companion.loc == 141
    assert snap.pine_companion.plot_slots == 13
    assert snap.pine_companion.admitted_ta_pin == "TradingView/ta/14"
    assert snap.pine_companion.show_card_default_false is True
    assert snap.pine_companion.plot_vwap_default_false is True
    assert snap.pine_companion.clean_status_line is True
    assert snap.pine_companion.min_price_pane_height_pct == 65
    assert snap.pine_companion.max_lower_subpanes == 1
    assert snap.pine_companion.passes_v2_contract is True


def test_empty_missing_and_corrupt_manifests_fail_closed_gracefully(tmp_path: Path) -> None:
    """Missing/corrupt manifests never crash and fail-closed protection & audit state (P1-1)."""
    # Case A: missing data_root -> protection MUST NOT claim 100% PROTECTED!
    snap_missing = cockpit.build_cockpit_snapshot(
        data_root=tmp_path / "does_not_exist", repo_root=REPO_ROOT, now_utc=FIXED_NOW_UTC
    )
    assert snap_missing.safety.data_root_status == "DEGRADED_NO_DATA_ROOT"
    assert snap_missing.safety.protection_verified is False
    assert snap_missing.safety.all_shares_protected is False
    assert snap_missing.safety.unprotected_shares_count is None
    assert snap_missing.safety.tv_audit_db_present is False
    assert snap_missing.safety.staged_presets_total is None
    assert snap_missing.safety.staged_semi_auto_confirmed_true is None
    assert snap_missing.ranker_df.height == 0
    assert snap_missing.lossless_tier_df.height == 0
    assert all(
        tp.promotion_gate_status == "INSUFFICIENT_SAMPLE" for tp in snap_missing.track_progress
    )
    assert len(snap_missing.safety.degraded_notices) >= 1

    # Case B: corrupt JSON & missing perf_doc + tv_half_auto_audit.duckdb
    manifests = tmp_path / "corrupt" / "manifests"
    manifests.mkdir(parents=True)
    (manifests / "live_whole_market_movers_manifest.json").write_text("{bad json", encoding="utf-8")
    (manifests / "w33_power_hour_alert_after_manifest.json").write_text(
        '{"score": NaN}', encoding="utf-8"
    )
    snap_corrupt = cockpit.build_cockpit_snapshot(
        data_root=tmp_path / "corrupt", repo_root=REPO_ROOT, now_utc=FIXED_NOW_UTC
    )
    assert snap_corrupt.ranker_df.height == 0
    assert snap_corrupt.safety.protection_verified is False
    assert snap_corrupt.safety.all_shares_protected is False
    assert snap_corrupt.safety.tv_audit_db_present is False
    assert any(
        "corrupt:live_whole_market_movers_manifest.json" in n
        for n in snap_corrupt.safety.degraded_notices
    )
    assert any(
        "corrupt:w33_power_hour_alert_after_manifest.json" in n
        for n in snap_corrupt.safety.degraded_notices
    )
    assert (
        "missing:paper_farm_live_performance_manifest.json" in snap_corrupt.safety.degraded_notices
    )
    assert "missing:tv_half_auto_audit.duckdb" in snap_corrupt.safety.degraded_notices

    # Case C: verified perf_doc with unprotected shares > 0 triggers alert
    alert_root = tmp_path / "unprotected" / "manifests"
    alert_perf_doc, alert_cov_doc = _valid_perf_and_cov_dicts(ibkr_unprotected=5)
    alert_cov_path = _write_json(alert_root / "lossless_coverage_manifest.json", alert_cov_doc)
    alert_cov_sha = hashlib.sha256(alert_cov_path.read_bytes()).hexdigest()
    alert_cov_path.with_name(f"{alert_cov_path.name}.sha256").write_text(
        f"{alert_cov_sha}  {alert_cov_path.name}\n", encoding="utf-8"
    )
    alert_perf_doc["payload_sha256"] = cockpit._compute_perf_payload_sha256(alert_perf_doc)
    alert_perf_path = _write_json(
        alert_root / "paper_farm_live_performance_manifest.json",
        alert_perf_doc,
    )
    alert_perf_sha = hashlib.sha256(alert_perf_path.read_bytes()).hexdigest()
    alert_perf_path.with_name(f"{alert_perf_path.name}.sha256").write_text(
        f"{alert_perf_sha}  {alert_perf_path.name}\n", encoding="utf-8"
    )
    snap_alert = cockpit.build_cockpit_snapshot(
        data_root=tmp_path / "unprotected", repo_root=REPO_ROOT, now_utc=FIXED_NOW_UTC
    )
    assert snap_alert.safety.protection_verified is True
    assert snap_alert.safety.unprotected_shares_count == 5
    assert snap_alert.safety.all_shares_protected is False

    # Case D (Wave 82): fold fail-closed companion, catalog & scoreboard checks
    # into this node_id to preserve Mode B .test_durations bijection.
    w82_companion_dir = tmp_path / "w82_cockpit_01"
    w82_catalog_dir = tmp_path / "w82_cockpit_02"
    w82_companion_dir.mkdir(parents=True, exist_ok=True)
    w82_catalog_dir.mkdir(parents=True, exist_ok=True)
    _assert_w82_fail_closed_pine_companion_summary_missing_and_corrupt(w82_companion_dir)
    _assert_round7_p1_p2_remediations_and_fail_closed_invariants(tmp_path / "r7_fold")
    _assert_w82_tv_upstream_catalog_fail_closed_with_explicit_repo_root(w82_catalog_dir)
    _assert_w82_retirement_scoreboard_per_metric_ceilings_and_dynamic_alert_delta()


def test_side_normalization_buy_sell_short_stop_and_fail_closed_unknown() -> None:
    """P0-1 regression: SELL->SHORT (stop ABOVE entry), BUY->LONG, unknown fails closed."""
    assert cockpit.normalize_side("BUY") == "LONG"
    assert cockpit.normalize_side("long") == "LONG"
    assert cockpit.normalize_side("SELL") == "SHORT"
    assert cockpit.normalize_side("short") == "SHORT"
    assert cockpit.normalize_side("SIDEWAYS") is None
    assert cockpit.normalize_side(None) is None

    ranker = cockpit.build_early_mover_ranker_df(
        {
            "early_stage_ignition_movers": [
                {
                    "symbol": "AUUD",
                    "side": "SELL",
                    "session": "RTH",
                    "last_price": 2.40,
                    "daily_change_pct": -45.3,
                    "rvol_5s": 8.5,
                    "spread_bps": 45.0,
                    "dollar_vol": 2_500_000.0,
                },
                {
                    "symbol": "MSFT",
                    "side": "BUY",
                    "session": "RTH",
                    "last_price": 420.00,
                    "daily_change_pct": 2.1,
                    "rvol_5s": 2.4,
                    "spread_bps": 2.0,
                    "dollar_vol": 2_000_000_000.0,
                },
                {
                    "symbol": "BADSIDE",
                    "side": "FLAT",
                    "session": "RTH",
                    "last_price": 50.00,
                    "spread_bps": 5.0,
                    "dollar_vol": 50_000_000.0,
                },
            ]
        }
    )
    by_sym = {r["symbol"]: r for r in ranker.to_dicts()}
    assert by_sym["AUUD"]["side"] == "SHORT"
    assert by_sym["MSFT"]["side"] == "LONG"
    assert by_sym["BADSIDE"]["side"] == "UNKNOWN"

    tier_df = cockpit.build_lossless_tier_df(
        ranker,
        perf_doc={
            "active_trailed_positions": [
                {"symbol": "ANNX", "side": "SELL", "session": "RTH", "entry_price": "10.00"},
                {"symbol": "BOGUS", "side": "FLAT", "session": "RTH", "entry_price": "10.00"},
            ]
        },
    )
    tier_by_sym = {r["symbol"]: r for r in tier_df.to_dicts()}
    assert "BADSIDE" not in tier_by_sym
    assert "BOGUS" not in tier_by_sym
    # SHORT stops MUST be ABOVE entry (never inverted below entry!)
    assert tier_by_sym["AUUD"]["side"] == "SHORT"
    assert Decimal(tier_by_sym["AUUD"]["capped_stop_r612"]) > Decimal(
        tier_by_sym["AUUD"]["entry_r612"]
    )
    assert tier_by_sym["AUUD"]["capped_stop_r612"] == str(
        risk_kernel.compute_capped_stop_price(Decimal("2.40"), "SHORT")
    )
    assert tier_by_sym["ANNX"]["side"] == "SHORT"
    assert Decimal(tier_by_sym["ANNX"]["capped_stop_r612"]) > Decimal(
        tier_by_sym["ANNX"]["entry_r612"]
    )
    # LONG stop MUST be BELOW entry
    assert tier_by_sym["MSFT"]["side"] == "LONG"
    assert Decimal(tier_by_sym["MSFT"]["capped_stop_r612"]) < Decimal(
        tier_by_sym["MSFT"]["entry_r612"]
    )

    with pytest.raises(ValueError, match="Unsupported side"):
        cockpit.compute_rule612_symbol_preview(
            symbol="BAD",
            track=cockpit.TRACK_2_SMALL_CAP_EARLY_EXTREME,
            side="FLAT",
            entry_price=Decimal("10.00"),
        )


def test_active_positions_track_consistency_and_fail_closed_missing_floors() -> None:
    """P1-2 regression: CRTO stays T2 across Tab 1 & Tab 3; missing floors fail closed to T2."""
    ranker = cockpit.build_early_mover_ranker_df(
        {
            "early_stage_ignition_movers": [
                {
                    "symbol": "CRTO",
                    "side": "BUY",
                    "session": "RTH",
                    "last_price": 19.80,
                    "dollar_vol": 20_000_000.0,
                    "spread_bps": 207.7,  # > 18bp floor -> Track 2!
                }
            ]
        }
    )
    assert ranker["track"].to_list() == [cockpit.TRACK_2_SMALL_CAP_EARLY_EXTREME]

    tier_df = cockpit.build_lossless_tier_df(
        ranker,
        perf_doc={
            "active_trailed_positions": [
                {"symbol": "CRTO", "side": "BUY", "session": "RTH", "entry_price": "19.80"},
                {"symbol": "UNVERIFIED", "side": "BUY", "session": "RTH", "entry_price": "25.00"},
            ]
        },
    )
    tier_by_sym = {r["symbol"]: r for r in tier_df.to_dicts()}
    assert tier_by_sym["CRTO"]["track"] == cockpit.TRACK_2_SMALL_CAP_EARLY_EXTREME
    assert tier_by_sym["UNVERIFIED"]["track"] == cockpit.TRACK_2_SMALL_CAP_EARLY_EXTREME


def test_rule612_subpenny_and_penny_delegation_plus_redaction_and_risk_tamper(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Rule-612 preview delegates exact Decimal math to risk.py; redacts IDs; blocks tamper."""
    sub = cockpit.compute_rule612_symbol_preview(
        symbol="PENNY",
        track=cockpit.TRACK_2_SMALL_CAP_EARLY_EXTREME,
        side="LONG",
        entry_price=Decimal("0.5000"),
        session="AFTER_HOURS",
    )
    assert sub["entry_r612"] == "0.5000"
    assert sub["capped_stop_r612"] == "0.4900"
    assert "STOP_LIMIT" in sub["order_mode"]

    # Explicit track tag cannot bypass institutional floors into Track 1
    demoted_df = cockpit.build_early_mover_ranker_df(
        {
            "entries": [
                {
                    "symbol": "TINY",
                    "track": cockpit.TRACK_1_TECHNICAL_SECTOR_MID_LARGE,
                    "last_price": 3.25,
                    "dollar_vol": 1_200_000.0,
                    "spread_bps": 4.0,
                    "adverse_selection_watch": True,
                }
            ]
        }
    )
    assert demoted_df["track"].to_list() == [cockpit.TRACK_2_SMALL_CAP_EARLY_EXTREME]

    # Account IDs and emails are scrubbed before display
    synthetic_acct = "".join(("PA", "39", "1234567")) + " account " + "".join(("974", "157", "185"))
    assert "<REDACTED_ID>" in cockpit.sanitize_display_text(synthetic_acct)
    assert "<REDACTED_EMAIL>" in cockpit.sanitize_display_text("owner@example.com")

    # P2-c: default DuckDB temp_directory uses tempfile.gettempdir() (never ~/.cache)
    cfg = cockpit._build_readonly_duckdb_config()
    assert str(cfg["temp_directory"]).startswith(tempfile.gettempdir())

    # Risk kernel tamper raises fail-closed
    fake_risk = tmp_path / "risk.py"
    fake_risk.write_text("# tampered\n", encoding="utf-8")
    monkeypatch.setattr(risk_kernel, "__file__", str(fake_risk))
    with pytest.raises(cockpit.RiskKernelImmutabilityError, match="SHA-256 mismatch"):
        cockpit.build_cockpit_snapshot(data_root=tmp_path, repo_root=REPO_ROOT)


def test_zero_asserts_ast_hygiene_and_marimo_notebook_contract() -> None:
    """Verify -O safety (0 asserts), zero hand-built charts/mo.md, and valid Marimo app export."""
    for path in (ENGINE_SRC, MARIMO_APP):
        src = path.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=str(path))
        assert [n for n in ast.walk(tree) if isinstance(n, ast.Assert)] == [], f"assert in {path}"
        for forbidden in (
            "mo.md(",
            "marimo.md(",
            "plotly",
            "altair",
            "matplotlib.pyplot",
            ".to_html(",
        ):
            assert forbidden not in src, f"Forbidden UI primitive {forbidden!r} in {path}"

    app_src = MARIMO_APP.read_text(encoding="utf-8")
    assert '__generated_with = "0.26.1"' in app_src
    assert "app = marimo.App(" in app_src
    assert 'width="full"' in app_src
    assert 'if __name__ == "__main__":' in app_src
    assert "app.run()" in app_src
    assert "UNVERIFIED (NO DATA)" in app_src
    assert "format_ranker_display_df(" in app_src
    assert app_src.count("wrapped_columns=") >= 9
    assert app_src.count("column_widths=") >= 9
    for stale in (
        "111 LOC",
        "111 / 136",
        "GATED_PENDING_UPSTREAM_MAP_BUMP",
        "4/4 upstream",
        "W39A 4/4 TV",
    ):
        assert stale not in app_src, f"Stale pre-#462 copy {stale!r} still in {MARIMO_APP}"
    assert '"Midpoint & Upstream": view5_body' in app_src
    assert "TRACK1_PASSIVE_ENTRY_FORBIDDEN" in app_src
    assert 'else "Layout & companion flags UNVERIFIED (fail-closed)"' in app_src
    assert 'else "(Custom blocks & CDP verification: UNVERIFIED / AUDIT_DRIFT)"' in app_src
    assert 'else "Layout & companion flags UNVERIFIED (fail-closed) | 0 CDP"' not in app_src
    assert (
        'else "(22->0 custom blocks | 0 active CDP :9223 | AUDIT_DRIFT / UNVERIFIED)"'
        not in app_src
    )
    assert 'f"{_safety.unprotected_shares_count} (UNVERIFIED)"' in app_src

    marimo_bin = shutil.which("marimo")
    if marimo_bin is not None:
        proc = subprocess.run(
            [marimo_bin, "check", str(MARIMO_APP)],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"marimo check failed: {proc.stdout}\n{proc.stderr}"


def test_promotion_gate_nyse_calendar_zero_preservation_and_fallbacks(
    tmp_path: Path,
) -> None:
    """P1-3 regression: real NYSE calendar sessions, no fabrication, and exact 0.0 preservation."""
    # Case A: 35 mature alerts on 1 valid NYSE day -> INSUFFICIENT_SAMPLE
    one_day_doc = _seal_post_alert_doc(
        {
            "records": [
                {
                    "symbol": f"SYM{i:02d}",
                    "track": cockpit.TRACK_1_TECHNICAL_SECTOR_MID_LARGE,
                    "classification": "TRUE_EARLY_META_TREND",
                    "side": "BUY",
                    "entry_price": 100.0,
                    "net_bps": 12.5,
                    "r_multiple": 1.2,
                    "forward_bars_evaluated": 1,
                    "alert_ts_utc": f"2026-12-16T14:{i:02d}:00Z",
                    "eval_ts_utc": f"2026-12-16T14:{i + 15:02d}:00Z",
                }
                for i in range(35)
            ],
        }
    )
    prog_1d, _ = cockpit.build_post_alert_progress(one_day_doc)
    assert prog_1d[0].mature_n == 35
    assert prog_1d[0].nyse_sessions_observed == 1
    assert prog_1d[0].promotion_gate_status == "INSUFFICIENT_SAMPLE"

    # Case B: 20 calendar days incl. weekends (2026-11-01..2026-11-20 = 15 NYSE sessions) -> LOCKED!
    cal_20d_doc = _seal_post_alert_doc(
        {
            "records": [
                {
                    "symbol": f"CAL{i:02d}",
                    "track": cockpit.TRACK_1_TECHNICAL_SECTOR_MID_LARGE,
                    "classification": "TRUE_EARLY_META_TREND",
                    "side": "BUY",
                    "entry_price": 100.0,
                    "net_bps": 12.5,
                    "r_multiple": 1.2,
                    "forward_bars_evaluated": 1,
                    "alert_ts_utc": f"2026-11-{(i % 20) + 1:02d}T15:00:00Z",
                    "eval_ts_utc": f"2026-11-{(i % 20) + 1:02d}T15:30:00Z",
                }
                for i in range(30)
            ],
        }
    )
    prog_cal20, _ = cockpit.build_post_alert_progress(cal_20d_doc)
    assert prog_cal20[0].nyse_sessions_observed == 15
    assert prog_cal20[0].promotion_gate_status == "INSUFFICIENT_SAMPLE"

    # Case C: weekend + unparseable timestamps -> 0 sessions (no = 1 fabrication!);
    #         Sunday 20:05 ET (Mon 01:05 UTC) maps to Monday 24x5 NYSE session!
    bad_ts_doc = _seal_post_alert_doc(
        {
            "records": [
                {
                    "symbol": "SAT",
                    "track": cockpit.TRACK_1_TECHNICAL_SECTOR_MID_LARGE,
                    "classification": "TRUE_EARLY_META_TREND",
                    "alert_ts_utc": "2026-11-07T15:00:00Z",  # Saturday (closed)
                },
                {
                    "symbol": "BAD",
                    "track": cockpit.TRACK_1_TECHNICAL_SECTOR_MID_LARGE,
                    "classification": "TRUE_EARLY_META_TREND",
                    "alert_ts_utc": "not-a-timestamp",
                },
            ],
        }
    )
    prog_bad_ts, _ = cockpit.build_post_alert_progress(bad_ts_doc)
    assert prog_bad_ts[0].nyse_sessions_observed == 0

    # Sunday 2026-11-08 20:05 EST == 2026-11-09 01:05 UTC -> Monday 2026-11-09 NYSE 24x5 session
    mon_sess = cockpit._nyse_24x5_session_date(datetime(2026, 11, 9, 1, 5, 0, tzinfo=UTC))
    assert str(mon_sess) == "2026-11-09"

    # Case D: 30 mature alerts across 20 ACTUAL valid NYSE trading sessions (sealed) -> ELIGIBLE!
    twenty_nyse_days = sorted(cockpit._nyse_valid_days_set(2026, 2026))[:20]
    real_20d_doc = _seal_post_alert_doc(
        {
            "source_provenance": {
                "forward_snapshots_file": {
                    "present": True,
                    "source": "alpaca_sip",
                    "snapshots_loaded": 30,
                    "raw_rows_seen": 30,
                }
            },
            "records": [
                {
                    "symbol": f"NVDA{i:02d}",
                    "track": cockpit.TRACK_1_TECHNICAL_SECTOR_MID_LARGE,
                    "classification": "TRUE_EARLY_META_TREND",
                    "side": "BUY",
                    "entry_price": 100.0,
                    "net_bps": 12.5,
                    "r_multiple": 1.2,
                    "forward_bars_evaluated": 1,
                    "alert_ts_utc": f"{twenty_nyse_days[i % 20].isoformat()}T15:00:00Z",
                    "eval_ts_utc": f"{twenty_nyse_days[i % 20].isoformat()}T15:30:00Z",
                }
                for i in range(30)
            ],
        }
    )
    prog_20d, _ = cockpit.build_post_alert_progress(real_20d_doc)
    assert prog_20d[0].mature_n == 30
    assert prog_20d[0].nyse_sessions_observed == 20
    assert prog_20d[0].promotion_gate_status == "ELIGIBLE_FOR_AB_EVALUATION"

    # P1-7: Unverified/forged by_track usable_denominator=30.9 stays INSUFFICIENT_SAMPLE
    unsealed_copy = dict(real_20d_doc)
    unsealed_copy.pop("manifest_sha256")
    assert (
        cockpit.build_post_alert_progress(unsealed_copy)[0][0].promotion_gate_status
        == "INSUFFICIENT_SAMPLE"
    )

    inflated_doc = _seal_post_alert_doc(
        {
            "by_track": {
                cockpit.TRACK_1_TECHNICAL_SECTOR_MID_LARGE: {
                    "total_alerts": 35,
                    "usable_denominator": 30.9,
                }
            },
            "records": [
                {
                    "symbol": f"INF{i:02d}",
                    "track": cockpit.TRACK_1_TECHNICAL_SECTOR_MID_LARGE,
                    "classification": "TRUE_EARLY_META_TREND",
                    "side": "BUY",
                    "entry_price": 100.0,
                    "net_bps": 12.5,
                    "r_multiple": 1.2,
                    "forward_bars_evaluated": 1,
                    "alert_ts_utc": f"{twenty_nyse_days[i % 20].isoformat()}T15:00:00Z",
                    "eval_ts_utc": f"{twenty_nyse_days[i % 20].isoformat()}T15:30:00Z",
                }
                for i in range(20)
            ],
        }
    )
    prog_inf, _ = cockpit.build_post_alert_progress(inflated_doc)
    assert prog_inf[0].mature_n == 20
    assert prog_inf[0].promotion_gate_status == "INSUFFICIENT_SAMPLE"

    # P1-8: 29 valid + undated/causal_rejected/holdout/eval<alert/future stop stays 29
    base_29_recs = [
        {
            "symbol": f"NV{i:02d}",
            "track": cockpit.TRACK_1_TECHNICAL_SECTOR_MID_LARGE,
            "classification": "TRUE_EARLY_META_TREND",
            "side": "BUY",
            "entry_price": 100.0,
            "net_bps": 12.5,
            "r_multiple": 1.2,
            "forward_bars_evaluated": 1,
            "alert_ts_utc": f"{twenty_nyse_days[i % 20].isoformat()}T15:00:00Z",
            "eval_ts_utc": f"{twenty_nyse_days[i % 20].isoformat()}T15:30:00Z",
        }
        for i in range(29)
    ]
    for bad_extra in (
        {
            "symbol": "UNDATED",
            "track": cockpit.TRACK_1_TECHNICAL_SECTOR_MID_LARGE,
            "classification": "TRUE_EARLY_META_TREND",
        },
        {
            "symbol": "CAUSAL_REJ",
            "track": cockpit.TRACK_1_TECHNICAL_SECTOR_MID_LARGE,
            "classification": "MYSTERY_GRADE",
            "causal_rejected": True,
            "alert_ts_utc": f"{twenty_nyse_days[0].isoformat()}T15:00:00Z",
        },
        {
            "symbol": "REJ_REASON",
            "track": cockpit.TRACK_1_TECHNICAL_SECTOR_MID_LARGE,
            "classification": "TRUE_EARLY_META_TREND",
            "rejection_reason": "SEALED_HOLDOUT_WINDOW_REJECTED",
            "alert_ts_utc": f"{twenty_nyse_days[0].isoformat()}T15:00:00Z",
        },
        {
            "symbol": "HOLDOUT_OCT7",
            "track": cockpit.TRACK_1_TECHNICAL_SECTOR_MID_LARGE,
            "classification": "TRUE_EARLY_META_TREND",
            "alert_ts_utc": "2026-10-07T15:00:00Z",
            "eval_ts_utc": "2026-10-07T15:30:00Z",
        },
        {
            "symbol": "EVAL_BEFORE_ALERT",
            "track": cockpit.TRACK_1_TECHNICAL_SECTOR_MID_LARGE,
            "classification": "TRUE_EARLY_META_TREND",
            "alert_ts_utc": f"{twenty_nyse_days[0].isoformat()}T15:00:00Z",
            "eval_ts_utc": f"{twenty_nyse_days[0].isoformat()}T14:59:59Z",
        },
        {
            "symbol": "FUTURE_STOP",
            "track": cockpit.TRACK_1_TECHNICAL_SECTOR_MID_LARGE,
            "classification": "TRUE_EARLY_META_TREND",
            "alert_ts_utc": f"{twenty_nyse_days[0].isoformat()}T15:00:00Z",
            "stop_exit_ts_utc": "2027-01-05T15:00:00Z",
        },
    ):
        bad29_doc = _seal_post_alert_doc({"records": [*base_29_recs, bad_extra]})
        prog_b29, _ = cockpit.build_post_alert_progress(bad29_doc, now_utc=FIXED_NOW_UTC)
        expected_b29 = 0 if bad_extra["symbol"] == "HOLDOUT_OCT7" else 29
        assert prog_b29[0].mature_n == expected_b29, bad_extra["symbol"]
        assert prog_b29[0].promotion_gate_status == "INSUFFICIENT_SAMPLE"

    # P1-9: Realized net `r_multiple` (-0.10) beats `gross_r_multiple` (+0.20)
    net_r_doc = _seal_post_alert_doc(
        {
            "records": [
                {
                    "symbol": "NETR",
                    "track": cockpit.TRACK_1_TECHNICAL_SECTOR_MID_LARGE,
                    "classification": "FALSE_ALARM_NOISE",
                    "side": "BUY",
                    "entry_price": 100.0,
                    "net_bps": -10.0,
                    "alert_ts_utc": "2026-12-16T15:00:00Z",
                    "eval_ts_utc": "2026-12-16T15:30:00Z",
                    "r_multiple": -0.10,
                    "gross_r_multiple": 0.20,
                    "forward_bars_evaluated": 1,
                }
            ]
        }
    )
    prog_nr, df_nr = cockpit.build_post_alert_progress(net_r_doc, now_utc=FIXED_NOW_UTC)
    assert prog_nr[0].mean_r_multiple == "-0.10"
    assert df_nr["r_multiple"].to_list() == [-0.10]

    # P2-1 & P2-2: RecursionError (10,000 nested arrays), OverflowError (10**400, year 0001),
    #              +00:60 offset, +1ns future timestamp, finite 1e308 overflow mean
    assert cockpit._parse_aware_utc("2026-12-16T15:00:00+00:60") is None
    assert cockpit._parse_aware_utc("0001-01-01T00:00:00+02:00") is None
    assert cockpit._nyse_24x5_session_date(datetime(1, 1, 1, 0, 0, tzinfo=UTC)) is None
    now_ns_test = datetime(2026, 12, 16, 22, 30, 0, tzinfo=UTC)
    one_ns_fut_doc = _seal_post_alert_doc(
        {
            "records": [
                {
                    "symbol": "NS1",
                    "track": cockpit.TRACK_1_TECHNICAL_SECTOR_MID_LARGE,
                    "classification": "TRUE_EARLY_META_TREND",
                    "alert_ts_utc": "2026-12-16T22:30:00.000000001Z",
                    "eval_ts_utc": "2026-12-16T22:45:00.000000001Z",
                }
            ]
        }
    )
    assert (
        cockpit.build_post_alert_progress(one_ns_fut_doc, now_utc=now_ns_test)[0][0].mature_n == 0
    )

    huge_mean_doc = _seal_post_alert_doc(
        {
            "records": [
                {
                    "symbol": "BIG",
                    "track": cockpit.TRACK_1_TECHNICAL_SECTOR_MID_LARGE,
                    "classification": "TRUE_EARLY_META_TREND",
                    "alert_ts_utc": "2026-12-16T15:00:00Z",
                    "eval_ts_utc": "2026-12-16T15:30:00Z",
                    "net_bps": 1e308,
                },
                {
                    "symbol": "BIG2",
                    "track": cockpit.TRACK_1_TECHNICAL_SECTOR_MID_LARGE,
                    "classification": "TRUE_EARLY_META_TREND",
                    "alert_ts_utc": "2026-12-16T15:05:00Z",
                    "eval_ts_utc": "2026-12-16T15:35:00Z",
                    "net_bps": 1e308,
                },
            ]
        }
    )
    prog_huge, _ = cockpit.build_post_alert_progress(huge_mean_doc, now_utc=FIXED_NOW_UTC)
    assert prog_huge[0].mean_net_bps != "inf"

    deep_json_dir = tmp_path / "p2_json_limits" / "manifests"
    deep_json_dir.mkdir(parents=True)
    (deep_json_dir / "live_whole_market_movers_manifest.json").write_text(
        "[" * 10000 + "0" + "]" * 10000, encoding="utf-8"
    )
    (deep_json_dir / "paper_farm_live_performance_manifest.json").write_text(
        '{"big": ' + ("9" * 400) + "}", encoding="utf-8"
    )
    snap_jlim = cockpit.build_cockpit_snapshot(
        data_root=tmp_path / "p2_json_limits", repo_root=REPO_ROOT, now_utc=FIXED_NOW_UTC
    )
    assert snap_jlim.safety.protection_verified is False
    assert snap_jlim.ranker_df.height == 0

    # Case E: exact 0.0 numeric values MUST NOT fall through to fallback fields or score
    zero_ranker = cockpit.build_early_mover_ranker_df(
        {
            "entries": [
                {
                    "symbol": "FLATZERO",
                    "side": "BUY",
                    "last_price": 50.0,
                    "dollar_vol": 100_000_000.0,
                    "spread_bps": 5.0,
                    "daily_change_pct": 0.0,
                    "session_move_pct": 14.5,
                    "rvol_5s": 0.0,
                    "rvol": 9.9,
                    "ofi_norm_5s": 0.0,
                    "score": 88.0,
                }
            ]
        }
    )
    zrow = zero_ranker.to_dicts()[0]
    assert zrow["daily_chg_pct"] == 0.0
    assert zrow["rvol"] == 0.0
    assert zrow["ofi_pressure"] == 0.0

    _, zero_recs = cockpit.build_post_alert_progress(
        _seal_post_alert_doc(
            {
                "records": [
                    {
                        "symbol": "FLATZERO",
                        "track": cockpit.TRACK_1_TECHNICAL_SECTOR_MID_LARGE,
                        "side": "BUY",
                        "classification": "FALSE_ALARM_NOISE",
                        "entry_price": "50.00",
                        "forward_bars_evaluated": 1,
                        "net_bps": 0.0,
                        "mark_to_horizon_net_bps": 99.0,
                        "mfe_bps": 0.0,
                        "full_horizon_mfe_bps": 99.0,
                        "mae_bps": 0.0,
                        "full_horizon_mae_bps": -99.0,
                        "net_r_multiple": 0.0,
                        "gross_r_multiple": 4.2,
                        "alert_ts_utc": "2026-12-16T15:00:00Z",
                        "eval_ts_utc": "2026-12-16T15:15:00Z",
                    }
                ]
            }
        )
    )
    zrec = zero_recs.to_dicts()[0]
    assert zrec["net_bps"] == 0.0
    assert zrec["mfe_bps"] == 0.0
    assert zrec["mae_bps"] == 0.0
    assert zrec["r_multiple"] == 0.0

    # Case F: adv_20 share count multiplies by last_price for dollar-volume floor (not raw shares)
    adv_df = cockpit.build_early_mover_ranker_df(
        {
            "entries": [
                {
                    "symbol": "AVGO",
                    "side": "BUY",
                    "last_price": 200.0,
                    "adv_20": 1_000_000.0,  # $200M dollar vol -> Track 1!
                    "spread_bps": 4.0,
                },
                {
                    "symbol": "THIN",
                    "side": "BUY",
                    "last_price": 12.0,
                    "adv_20": 500_000.0,  # $6M dollar vol < $15M -> Track 2!
                    "spread_bps": 6.0,
                },
            ]
        }
    )
    by_s = {r["symbol"]: r["track"] for r in adv_df.to_dicts()}
    assert by_s["AVGO"] == cockpit.TRACK_1_TECHNICAL_SECTOR_MID_LARGE
    assert by_s["THIN"] == cockpit.TRACK_2_SMALL_CAP_EARLY_EXTREME

    # Case G: sim_prewall_audit.duckdb fallback + finos_tv_cockpit.json fallback
    manifests = tmp_path / "fb" / "manifests"
    (manifests / "paper_farm_ui").mkdir(parents=True)
    _write_json(
        manifests / "finos_tv_cockpit.json",
        {
            "openbb_rows": [
                {
                    "symbol": "MSFT",
                    "side": "LONG",
                    "last_price": 420.0,
                    "dollar_vol": 2_000_000_000.0,
                    "spread_bps": 2.0,
                }
            ]
        },
    )
    sim_db = manifests / "paper_farm_ui" / "sim_prewall_audit.duckdb"
    with duckdb.connect(str(sim_db)) as conn:
        conn.execute("CREATE TABLE cpcv_folds (id INT)")
        conn.execute("INSERT INTO cpcv_folds VALUES (1), (2), (3)")
        conn.execute("CREATE TABLE six_gate_verdicts (id INT, passed BOOLEAN)")
        conn.execute("INSERT INTO six_gate_verdicts VALUES (1, true)")
    snap_fb = cockpit.build_cockpit_snapshot(
        data_root=tmp_path / "fb", repo_root=REPO_ROOT, now_utc=FIXED_NOW_UTC
    )
    assert snap_fb.ranker_df["symbol"].to_list() == ["MSFT"]
    assert snap_fb.optuna_cpcv_df["folds"].to_list() == [3]
    assert snap_fb.optuna_cpcv_df["falsification_passed"].to_list() == [True]


def test_tab5_midpoint_shadow_fail_closed_unavailable_and_w39e_scoreboard(
    tmp_path: Path,
) -> None:
    """Tab 5 exposes Track 1/2 asymmetry, W38A OOS baseline, UNAVAILABLE live feed & W39E board."""
    data_root = _build_synthetic_data_root(tmp_path)
    snap = cockpit.build_cockpit_snapshot(
        data_root=data_root, repo_root=REPO_ROOT, now_utc=FIXED_NOW_UTC
    )
    ms = snap.midpoint_shadow
    assert ms.paper_only is True
    assert ms.live_execution_enabled is False
    assert ms.semi_auto_confirmed is False
    assert ms.order_eligible is False
    assert ms.track1_execution_policy == "TRACK1_PASSIVE_ENTRY_FORBIDDEN"
    assert ms.track2_policy_id == "E2_MID_15S_B0"
    assert ms.promotion_verdict == "HOLD_PAPER_DEFAULTS_FROZEN"
    assert ms.oos_paired_lift_bps == 13.54
    assert ms.oos_paired_lift_ci95_low_bps == 1.83
    assert ms.oos_paired_lift_ci95_high_bps == 23.61
    assert ms.oos_fill_rate_pct == 67.2
    assert ms.oos_effective_rt_cost_bps == 18.84
    assert ms.oos_aggressive_rt_cost_bps == 33.30
    assert ms.live_feed_status == "UNAVAILABLE"
    assert ms.live_events_total is None

    shadow_rows = {r["track"]: r for r in snap.midpoint_shadow_df.to_dicts()}
    assert shadow_rows["T1 Mid/Large"]["policy"] == "TRACK1_PASSIVE_ENTRY_FORBIDDEN"
    assert "UNAVAILABLE" in shadow_rows["T1 Mid/Large"]["live_shadow_feed"]
    assert "+13.54bp" in shadow_rows["T2 Small-Cap"]["oos_reference"]
    assert "67.2%" in shadow_rows["T2 Small-Cap"]["oos_reference"]
    assert "UNAVAILABLE" in shadow_rows["T2 Small-Cap"]["live_shadow_feed"]
    assert shadow_rows["T1 Mid/Large"]["verdict"] == "HOLD_FROZEN"
    assert shadow_rows["T2 Small-Cap"]["verdict"] == "HOLD_FROZEN"

    board = {r["surface"]: r for r in snap.upstream_retirement_scoreboard_df.to_dicts()}
    assert board["Pine v6 Companion LOC"]["legacy_main"] == "2,771 LOC (4 files)"
    assert "141 LOC" in board["Pine v6 Companion LOC"]["direct_upstream_target"]
    assert "TradingView/ta/14" in board["Pine v6 Companion LOC"]["direct_upstream_target"]
    assert "-94.9%" in board["Pine v6 Companion LOC"]["reduction_delta"]
    assert board["Runtime Plot Slots"]["reduction_delta"] == "-129 (-90.85%)"
    assert board["Custom Indicator Blocks"]["legacy_main"] == "22 custom blocks"
    assert "0 custom indicators" in board["Custom Indicator Blocks"]["direct_upstream_target"]
    assert (
        "0 static CDP tokens in Pine (runtime not probed)"
        in board["CDP :9223 Browser Hooks"]["direct_upstream_target"]
    )
    assert (
        "2-Pane (>=65% Candles, <=1 VolDelta)"
        in (board["Live TV Layout 3 (#462)"]["direct_upstream_target"])
    )
    assert "Paper ($100k)" in board["Live TV Layout 3 (#462)"]["direct_upstream_target"]
    assert "i_show_card=false" in board["Live TV Layout 3 (#462)"]["reduction_delta"]
    assert "clean_status=True" in board["Live TV Layout 3 (#462)"]["reduction_delta"]


def test_tab5_midpoint_shadow_json_duckdb_and_corrupt_fail_closed(tmp_path: Path) -> None:
    """Tab 5 ingests read-only W39D JSON/DuckDB shadow telemetry and fails closed on corruption."""
    # Case A: JSON manifest with W39D fraction fields + exact 0.0 queue illusion preservation
    m_json = tmp_path / "shadow_json" / "manifests"
    _write_json(
        m_json / "w39_midpoint_passive_shadow_manifest.json",
        {
            "schema_version": "tier0.w39-midpoint-passive-shadow.v1",
            "summary": {
                "total_events": 16,
                "track1_blocked_n": 4,
                "track2_evaluated_n": 12,
                "strict_through_fill_rate": 0.75,
                "at_or_through_fill_rate": 0.75,
                "queue_priority_fill_rate_illusion": 0.0,
                "mean_effective_rt_cost_bps": 18.84,
            },
        },
    )
    snap_j = cockpit.build_cockpit_snapshot(
        data_root=tmp_path / "shadow_json", repo_root=REPO_ROOT, now_utc=FIXED_NOW_UTC
    )
    assert snap_j.midpoint_shadow.live_feed_status == "CONNECTED_READ_ONLY"
    assert snap_j.midpoint_shadow.live_events_total == 16
    assert snap_j.midpoint_shadow.live_track1_blocked_n == 4
    assert snap_j.midpoint_shadow.live_track2_evaluated_n == 12
    assert snap_j.midpoint_shadow.live_strict_fill_rate_pct == 75.0
    assert snap_j.midpoint_shadow.live_at_or_through_fill_rate_pct == 75.0
    assert snap_j.midpoint_shadow.live_queue_illusion_pct == 0.0
    assert snap_j.midpoint_shadow.live_mean_rt_cost_bps == 18.84

    # Case B: Read-only DuckDB table w39_midpoint_passive_shadow_telemetry
    m_db = tmp_path / "shadow_db" / "manifests"
    m_db.mkdir(parents=True)
    db_path = m_db / "w39_midpoint_passive_shadow.duckdb"
    with duckdb.connect(str(db_path)) as conn:
        conn.execute(
            "CREATE TABLE w39_midpoint_passive_shadow_telemetry ("
            "status VARCHAR, strict_through_filled BOOLEAN, "
            "at_or_through_filled BOOLEAN, effective_rt_cost_bps DOUBLE)"
        )
        conn.execute(
            "INSERT INTO w39_midpoint_passive_shadow_telemetry VALUES "
            "('TRACK1_AGGRESSIVE_ONLY_PASSIVE_BLOCKED', false, false, NULL), "
            "('TRACK2_SHADOW_EVALUATED', true, true, 18.50), "
            "('TRACK2_SHADOW_EVALUATED', false, true, NULL)"
        )
    snap_db = cockpit.build_cockpit_snapshot(
        data_root=tmp_path / "shadow_db", repo_root=REPO_ROOT, now_utc=FIXED_NOW_UTC
    )
    assert snap_db.midpoint_shadow.live_feed_status == "CONNECTED_READ_ONLY"
    assert snap_db.midpoint_shadow.live_events_total == 3
    assert snap_db.midpoint_shadow.live_track1_blocked_n == 1
    assert snap_db.midpoint_shadow.live_track2_evaluated_n == 2
    assert snap_db.midpoint_shadow.live_strict_fill_rate_pct == 50.0
    assert snap_db.midpoint_shadow.live_at_or_through_fill_rate_pct == 100.0
    assert snap_db.midpoint_shadow.live_queue_illusion_pct == 50.0
    assert snap_db.midpoint_shadow.live_mean_rt_cost_bps == 18.5

    # Case C: Corrupt JSON fails closed to UNAVAILABLE with notice
    m_bad = tmp_path / "shadow_bad" / "manifests"
    m_bad.mkdir(parents=True)
    (m_bad / "w39_midpoint_passive_shadow_manifest.json").write_text("{corrupt", encoding="utf-8")
    snap_bad = cockpit.build_cockpit_snapshot(
        data_root=tmp_path / "shadow_bad", repo_root=REPO_ROOT, now_utc=FIXED_NOW_UTC
    )
    assert snap_bad.midpoint_shadow.live_feed_status == "UNAVAILABLE"
    assert any(
        "corrupt:w39_midpoint_passive_shadow_manifest.json" in n
        for n in snap_bad.safety.degraded_notices
    )

    # P1-14: Invalid midpoint telemetry counters & fills MUST stay UNAVAILABLE
    for bad_mid_payload in (
        {"total_events": 10},  # missing track counts
        {
            "total_events": 10,
            "track1_blocked_n": 5,
            "track2_evaluated_n": 5,
            "strict_fill_rate_pct": True,
            "at_or_through_fill_rate_pct": 20.0,
        },
        {
            "total_events": 10,
            "track1_blocked_n": 5,
            "track2_evaluated_n": 5,
            "strict_fill_rate_pct": "NaN",
            "at_or_through_fill_rate_pct": 20.0,
        },
        {
            "total_events": 10,
            "track1_blocked_n": 5,
            "track2_evaluated_n": 5,
            "strict_fill_rate_pct": 50.0,
            "at_or_through_fill_rate_pct": 100.004,
        },
        {
            "total_events": 10,
            "track1_blocked_n": 10,
            "track2_evaluated_n": 0,
            "strict_fill_rate_pct": 100.0,
            "at_or_through_fill_rate_pct": 100.0,
        },
        {
            "total_events": 10,
            "track1_blocked_n": 0,
            "track2_evaluated_n": 10,
            "strict_fill_rate_pct": 10.0,
            "at_or_through_fill_rate_pct": 20.0,
            "queue_illusion_pct": 99.0,
        },
    ):
        assert (
            cockpit.build_midpoint_shadow_status(bad_mid_payload).live_feed_status == "UNAVAILABLE"
        )
        assert (
            cockpit._parse_midpoint_shadow_json(
                {
                    "schema_version": cockpit.MIDPOINT_SHADOW_SCHEMA_VERSION,
                    "summary": bad_mid_payload,
                },
                "bad.json",
            )
            is None
        )


def _assert_w82_fail_closed_pine_companion_summary_missing_and_corrupt(tmp_path: Path) -> None:
    """W81-OCR-COCKPIT-01: missing/corrupt companion or upstream-map fails closed (AUDIT_DRIFT)."""
    audited_surfaces = (
        "Pine v6 Companion LOC",
        "Runtime Plot Slots",
        "request.security* Calls",
        "alertcondition / alert()",
    )

    # Case A: empty repo_root (missing both companion & upstream-map.toml)
    empty_repo = tmp_path / "empty_repo"
    empty_repo.mkdir(parents=True)
    summary_empty = cockpit.load_pine_companion_summary(empty_repo)
    assert summary_empty.passes_v2_contract is False

    snap_empty = cockpit.build_cockpit_snapshot(
        data_root=_build_synthetic_data_root(tmp_path / "data_empty"),
        repo_root=empty_repo,
        now_utc=FIXED_NOW_UTC,
    )
    assert snap_empty.pine_companion.passes_v2_contract is False
    board_empty = {r["surface"]: r for r in snap_empty.upstream_retirement_scoreboard_df.to_dicts()}
    for surface in audited_surfaces:
        assert board_empty[surface]["status"] == "AUDIT_DRIFT"

    # Case B: valid companion script copied, but upstream-map.toml is corrupt TOML
    corrupt_umap_repo = tmp_path / "corrupt_umap_repo"
    companion_rel = Path("pine/pure_upstream/tier0_pure_upstream_sota_24x5.pine")
    dst_companion = corrupt_umap_repo / companion_rel
    dst_companion.parent.mkdir(parents=True)
    dst_companion.write_bytes((REPO_ROOT / companion_rel).read_bytes())
    (corrupt_umap_repo / "upstream-map.toml").write_text("[[broken_toml", encoding="utf-8")
    assert cockpit.load_pine_companion_summary(corrupt_umap_repo).passes_v2_contract is False

    # Case C: companion script contains invalid UTF-8 bytes (ValueError / UnicodeDecodeError)
    bad_utf8_repo = tmp_path / "bad_utf8_repo"
    bad_companion = bad_utf8_repo / companion_rel
    bad_companion.parent.mkdir(parents=True)
    bad_companion.write_bytes(b"\xff\xfe\x00\x01")
    (bad_utf8_repo / "upstream-map.toml").write_bytes(
        (REPO_ROOT / "upstream-map.toml").read_bytes()
    )
    assert cockpit.load_pine_companion_summary(bad_utf8_repo).passes_v2_contract is False

    # Case D: upstream-map.toml admits only ta/10 (companion imports ta/14 -> gated_upgrade_imports)
    ta10_only_repo = tmp_path / "ta10_only_repo"
    ta10_companion = ta10_only_repo / companion_rel
    ta10_companion.parent.mkdir(parents=True)
    ta10_companion.write_bytes((REPO_ROOT / companion_rel).read_bytes())
    (ta10_only_repo / "upstream-map.toml").write_text(
        '[official_upstream_org_audit]\ntradingview_active_admitted = ["TradingView/ta/10"]\n',
        encoding="utf-8",
    )
    assert cockpit.load_pine_companion_summary(ta10_only_repo).passes_v2_contract is False

    # Case E (W85 ASTRA P1-1): missing ta/14 import + omitted from upstream-map.toml fails closed
    canon_pine = (REPO_ROOT / companion_rel).read_text(encoding="utf-8")
    canon_umap = (REPO_ROOT / "upstream-map.toml").read_text(encoding="utf-8")
    missing_ta_repo = tmp_path / "missing_ta14_repo"
    missing_ta_pine = missing_ta_repo / companion_rel
    missing_ta_pine.parent.mkdir(parents=True)
    missing_ta_pine.write_text(
        canon_pine.replace("import TradingView/ta/14 as tvta\n", ""), encoding="utf-8"
    )
    (missing_ta_repo / "upstream-map.toml").write_text(
        canon_umap.replace('"TradingView/ta/14",', "").replace("TradingView/ta/14", "OMITTED"),
        encoding="utf-8",
    )
    sum_missing_ta = cockpit.load_pine_companion_summary(missing_ta_repo)
    assert sum_missing_ta.passes_v2_contract is False
    assert sum_missing_ta.admitted_ta_pin == "UNKNOWN"
    board_missing_ta = {
        r["surface"]: r for r in cockpit._build_upstream_retirement_scoreboard_rows(sum_missing_ta)
    }
    assert board_missing_ta["Pine v6 Companion LOC"]["status"] == "AUDIT_DRIFT"
    assert (
        "TradingView/ta/14"
        not in board_missing_ta["Pine v6 Companion LOC"]["direct_upstream_target"]
    )

    # Case F (W85 ASTRA P1-1): dropping PineCoders/Time/5 import fails closed
    missing_time_repo = tmp_path / "missing_time_repo"
    missing_time_pine = missing_time_repo / companion_rel
    missing_time_pine.parent.mkdir(parents=True)
    missing_time_pine.write_text(
        canon_pine.replace("import PineCoders/Time/5 as pctime\n", "").replace(
            "pctime.formattedNoOfPeriods(sig_age_ms)", "str.tostring(sig_age_ms)"
        ),
        encoding="utf-8",
    )
    (missing_time_repo / "upstream-map.toml").write_text(canon_umap, encoding="utf-8")
    assert cockpit.load_pine_companion_summary(missing_time_repo).passes_v2_contract is False

    # Case G (W85 ASTRA P1-2): indented alert("probe") after if barstate.isconfirmed fails closed
    raw_alert_repo = tmp_path / "raw_alert_repo"
    raw_alert_pine = raw_alert_repo / companion_rel
    raw_alert_pine.parent.mkdir(parents=True)
    raw_alert_pine.write_text(
        canon_pine + '\nif barstate.isconfirmed\n    alert("probe")\n', encoding="utf-8"
    )
    (raw_alert_repo / "upstream-map.toml").write_text(canon_umap, encoding="utf-8")
    sum_raw_alert = cockpit.load_pine_companion_summary(raw_alert_repo)
    assert sum_raw_alert.raw_alert_calls == 1
    assert sum_raw_alert.passes_v2_contract is False
    board_raw_alert = {
        r["surface"]: r for r in cockpit._build_upstream_retirement_scoreboard_rows(sum_raw_alert)
    }
    assert board_raw_alert["alertcondition / alert()"]["status"] == "AUDIT_DRIFT"
    assert "1 alert()" in board_raw_alert["alertcondition / alert()"]["direct_upstream_target"]
    assert "-100%" not in board_raw_alert["alertcondition / alert()"]["reduction_delta"]

    # Case H (W85 ASTRA P2-3): 1100 nested TOML arrays (RecursionError) & mixed list fail closed
    deep_repo = tmp_path / "deep_toml_repo"
    deep_pine = deep_repo / companion_rel
    deep_pine.parent.mkdir(parents=True)
    deep_pine.write_text(canon_pine, encoding="utf-8")
    (deep_repo / "upstream-map.toml").write_text(
        "test = "
        + "[" * 1100
        + "0"
        + "]" * 1100
        + "\n"
        + '[official_upstream_org_audit]\ntradingview_active_admitted = ["TradingView/ta/14"]\n',
        encoding="utf-8",
    )
    sum_deep = cockpit.load_pine_companion_summary(deep_repo)
    assert sum_deep.passes_v2_contract is False
    assert sum_deep.loc == 0
    assert sum_deep.admitted_ta_pin == "UNKNOWN"
    assert sum_deep.raw_alert_calls is None

    mixed_repo = tmp_path / "mixed_list_repo"
    mixed_pine = mixed_repo / companion_rel
    mixed_pine.parent.mkdir(parents=True)
    mixed_pine.write_text(canon_pine, encoding="utf-8")
    (mixed_repo / "upstream-map.toml").write_text(
        "[official_upstream_org_audit]\n"
        'tradingview_active_admitted = ["TradingView/ta/14", "TradingView/TechnicalRating/3", '
        '"TradingView/RelativeValue/3", "PineCoders/Time/5", 42]\n',
        encoding="utf-8",
    )
    assert cockpit.load_pine_companion_summary(mixed_repo).passes_v2_contract is False

    # Case I (W86 P1.1): single-quoted 'https://a' + indented alert("x") + 'https://b' is caught,
    # while triple-quoted string containing alert(x) is NOT falsely counted.
    url_alert_repo = tmp_path / "url_alert_repo"
    url_alert_pine = url_alert_repo / companion_rel
    url_alert_pine.parent.mkdir(parents=True)
    url_alert_pine.write_text(
        canon_pine
        + "\nif barstate.isconfirmed and str.length('https://a') > 0\n"
        + '    alert("x")\n'
        + "string trailing = 'https://b'\n",
        encoding="utf-8",
    )
    (url_alert_repo / "upstream-map.toml").write_text(canon_umap, encoding="utf-8")
    sum_url_alert = cockpit.load_pine_companion_summary(url_alert_repo)
    assert sum_url_alert.raw_alert_calls == 1
    assert sum_url_alert.passes_v2_contract is False

    # Nested quotes & // inside valid Pine strings are ignored; unclosed strings fail closed.
    quoted_ok_repo = tmp_path / "quoted_str_repo"
    quoted_ok_pine = quoted_ok_repo / companion_rel
    quoted_ok_pine.parent.mkdir(parents=True)
    quoted_ok_pine.write_text(
        canon_pine
        + """\nstring doc_sq = 'quote " alert(x) " // not comment' """
        + """\nstring doc_dq = "quote ' alert(x) ' // not comment"\n""",
        encoding="utf-8",
    )
    (quoted_ok_repo / "upstream-map.toml").write_text(canon_umap, encoding="utf-8")
    sum_quoted = cockpit.load_pine_companion_summary(quoted_ok_repo)
    assert sum_quoted.raw_alert_calls == 0
    assert sum_quoted.passes_v2_contract is True

    unclosed_repo = tmp_path / "unclosed_str_repo"
    unclosed_pine = unclosed_repo / companion_rel
    unclosed_pine.parent.mkdir(parents=True)
    unclosed_pine.write_text(canon_pine + '\nstring bad_s = "unclosed\n', encoding="utf-8")
    (unclosed_repo / "upstream-map.toml").write_text(canon_umap, encoding="utf-8")
    assert cockpit.load_pine_companion_summary(unclosed_repo).passes_v2_contract is False

    # Case J (W86 P1.3): aliasless extra import, duplicate ta/14, //@version=60, ambiguous map pin
    for label, mutated_pine, mutated_umap in (
        (
            "aliasless_rv4",
            canon_pine.replace(
                "import PineCoders/Time/5 as pctime\n",
                "import PineCoders/Time/5 as pctime\nimport TradingView/RelativeValue/4\n",
            ),
            canon_umap,
        ),
        (
            "dup_ta14",
            canon_pine.replace(
                "import TradingView/ta/14 as tvta\n",
                "import TradingView/ta/14 as tvta\nimport TradingView/ta/14 as tvta\n",
            ),
            canon_umap,
        ),
        (
            "ver60",
            canon_pine.replace("//@version=6", "//@version=60", 1),
            canon_umap,
        ),
        (
            "revoked_pin",
            canon_pine,
            canon_umap.replace('"TradingView/ta/14"', '"TradingView/ta/14 (REVOKED)"'),
        ),
        (
            "double_pin_token",
            canon_pine,
            canon_umap.replace('"TradingView/ta/14"', '"TradingView/ta/14 TradingView/ta/10"'),
        ),
    ):
        rdir = tmp_path / f"p13_{label}"
        pfile = rdir / companion_rel
        pfile.parent.mkdir(parents=True)
        pfile.write_text(mutated_pine, encoding="utf-8")
        (rdir / "upstream-map.toml").write_text(mutated_umap, encoding="utf-8")
        assert cockpit.load_pine_companion_summary(rdir).passes_v2_contract is False, label

    # Case K (W86 P1.4): assigned plot calls, plotarrow, positional series color exceed 16 slots
    for label, extra_code in (
        ("assigned_plots", "\np0=plot(close)\np1=plot(close)\np2=plot(close)\np3=plot(close)\n"),
        (
            "plotarrows",
            "\nplotarrow(close)\nplotarrow(close)\nplotarrow(close)\nplotarrow(close)\n",
        ),
        (
            "pos_series_color",
            '\nplot(close, "a", my_dyn_col)\nplot(close, "b", my_dyn_col)\n',
        ),
    ):
        rdir = tmp_path / f"p14_{label}"
        pfile = rdir / companion_rel
        pfile.parent.mkdir(parents=True)
        pfile.write_text(canon_pine + extra_code, encoding="utf-8")
        (rdir / "upstream-map.toml").write_text(canon_umap, encoding="utf-8")
        s_p14 = cockpit.load_pine_companion_summary(rdir)
        assert s_p14.plot_slots >= 17, label
        assert s_p14.passes_v2_contract is False, label

    # Case L (W86 P1.5 & P2.2): stripped [idx_htf]/[idx_cur], order_eligible=true, condition=true,
    # barstate.isconfirmed OR-bypass, and signal := reassignment all fail closed; string containing
    # 'request.security( request.security(' does NOT inflate request_calls.
    for label, mutated_pine in (
        ("no_htf_idx", canon_pine.replace("[idx_htf]", "").replace("[idx_cur]", "")),
        (
            "order_elig_true",
            canon_pine.replace(r"order_eligible\":false", r"order_eligible\":true", 1),
        ),
        (
            "cond_true",
            canon_pine.replace("alertcondition(early_ign_long,", "alertcondition(true,", 1),
        ),
        (
            "raw_or_bypass",
            canon_pine.replace(
                "bool raw_ign_long    = barstate.isconfirmed and",
                "bool raw_ign_long    = barstate.isconfirmed or true and",
                1,
            ),
        ),
        (
            "sig_reassigned",
            canon_pine + "\nearly_ign_long := true\n",
        ),
    ):
        assert mutated_pine != canon_pine, f"mutation no-op: {label}"
        rdir = tmp_path / f"p15_{label}"
        pfile = rdir / companion_rel
        pfile.parent.mkdir(parents=True)
        pfile.write_text(mutated_pine, encoding="utf-8")
        (rdir / "upstream-map.toml").write_text(canon_umap, encoding="utf-8")
        assert cockpit.load_pine_companion_summary(rdir).passes_v2_contract is False, label

    # Case K2 (W86 P1.4 positional dynamic color after `==` expression)
    pos_dyn_dir = tmp_path / "p14_pos_dyn_eq"
    pos_dyn_pine = pos_dyn_dir / companion_rel
    pos_dyn_pine.parent.mkdir(parents=True)
    pos_dyn_pine.write_text(
        canon_pine
        + "\nplot(close == open ? 1 : 0, 'x', close > open ? color.lime : color.red)"
        + "\nplot(close == open ? 1 : 0, 'y', close > open ? color.lime : color.red)\n",
        encoding="utf-8",
    )
    (pos_dyn_dir / "upstream-map.toml").write_text(canon_umap, encoding="utf-8")
    s_pos_dyn = cockpit.load_pine_companion_summary(pos_dyn_dir)
    assert s_pos_dyn.plot_slots >= 17
    assert s_pos_dyn.passes_v2_contract is False

    # Case M (P1-5): Descriptor O_NOFOLLOW single open + TOCTOU immunity + symlink ancestor guard
    import os as _os
    from unittest.mock import patch

    orig_os_open = _os.open
    companion_opens = 0
    umap_opens = 0

    def _counting_os_open(path_arg: Any, flags: int, *args: Any, **kwargs: Any) -> int:
        nonlocal companion_opens, umap_opens
        name = Path(path_arg).name
        if name == "tier0_pure_upstream_sota_24x5.pine":
            companion_opens += 1
        elif name == "upstream-map.toml":
            umap_opens += 1
        return orig_os_open(path_arg, flags, *args, **kwargs)

    with patch.object(_os, "open", _counting_os_open):
        snap_once = cockpit.build_cockpit_snapshot(
            data_root=tmp_path / "no_data_once",
            repo_root=REPO_ROOT,
        )
    assert snap_once.pine_companion.passes_v2_contract is True
    assert companion_opens == 1, f"expected 1 O_NOFOLLOW companion open, got {companion_opens}"
    assert umap_opens == 1, f"expected 1 O_NOFOLLOW upstream-map.toml open, got {umap_opens}"

    # Symlinked ancestor directory resolving to real REPO_ROOT MUST fail closed (P1-5)
    sym_ancestor_repo = tmp_path / "sym_ancestor_repo"
    sym_ancestor_repo.symlink_to(REPO_ROOT, target_is_directory=True)
    assert cockpit.load_pine_companion_summary(sym_ancestor_repo).passes_v2_contract is False
    sym_cat, _ = cockpit.build_tv_upstream_catalog_dfs(repo_root=sym_ancestor_repo)
    assert {r["status"] for r in sym_cat.to_dicts() if r["kind"] == "Pine v6 Library"} <= {
        "NOT_IN_UPSTREAM_MAP",
        "AUDIT_DRIFT",
    }

    # Concurrent atomic replacement after os.open still hashes & parses the EXACT descriptor read
    toctou_root = _build_synthetic_data_root(tmp_path / "p15_toctou")
    perf_f = toctou_root / "manifests" / "paper_farm_live_performance_manifest.json"
    orig_perf_bytes = perf_f.read_bytes()
    replaced = False
    orig_fdopen = _os.fdopen

    def _racing_fdopen(fd: int, *args: Any, **kwargs: Any) -> Any:
        nonlocal replaced
        if not replaced and _os.fstat(fd).st_size == len(orig_perf_bytes):
            replaced = True
            swap_f = perf_f.with_name("swap_perf.tmp")
            swap_f.write_text('{"tampered": true}', encoding="utf-8")
            swap_f.replace(perf_f)
        return orig_fdopen(fd, *args, **kwargs)

    with patch.object(_os, "fdopen", _racing_fdopen):
        s_toctou = cockpit.build_cockpit_snapshot(
            data_root=toctou_root, repo_root=REPO_ROOT, now_utc=FIXED_NOW_UTC
        )
    assert replaced is True
    assert s_toctou.safety.protection_verified is True

    marimo_src = MARIMO_APP.read_text(encoding="utf-8")
    assert "_pine_verified" in marimo_src
    assert "UNAVAILABLE / AUDIT_DRIFT" in marimo_src

    # Case N (W87 ASTRA R3): ALL 13 Round-3 regressions folded into existing node_id
    # 1. Quoted alertcondition inside Pine string MUST NOT count as executable (P1 new S:544)
    line139 = [ln for ln in canon_pine.splitlines() if "PURE_UPSTREAM_EARLY_IGNITION_LONG" in ln][0]
    quoted_ac_pine = canon_pine.replace(line139, f"string fake_ac = '{line139}'", 1)
    assert quoted_ac_pine != canon_pine
    qac_dir = tmp_path / "r3_quoted_ac"
    (qac_dir / companion_rel).parent.mkdir(parents=True)
    (qac_dir / companion_rel).write_text(quoted_ac_pine, encoding="utf-8")
    (qac_dir / "upstream-map.toml").write_text(canon_umap, encoding="utf-8")
    s_qac = cockpit.load_pine_companion_summary(qac_dir)
    assert s_qac.alertcondition_count == 2
    assert s_qac.passes_v2_contract is False

    # 2. Full expression dominance (or true on L94, ternary on L88), single offset removal
    #    (r_all[idx_htf], htf_rating_s[idx_cur]), BUY->SELL, {{close}}->1e999, plotarrow
    #    positional dynamic colors, unguarded i_show_card, multiline dirty plotshape
    r3_muts = (
        (
            "l94_or_true",
            canon_pine.replace(
                "b_since_long  >= i_cooldown_bars - 1)",
                "b_since_long  >= i_cooldown_bars - 1) or true",
                1,
            ),
        ),
        (
            "l88_ternary",
            canon_pine.replace(
                "barstate.isconfirmed and vwap_ready",
                "barstate.isconfirmed and vwap_ready ? true : true",
                1,
            ),
        ),
        ("drop_r_all_htf", canon_pine.replace("r_all[idx_htf]", "r_all", 1)),
        ("drop_htf_rating_cur", canon_pine.replace("htf_rating_s[idx_cur]", "htf_rating_s", 1)),
        (
            "buy_to_sell",
            canon_pine.replace(r"\"side\":\"BUY\"", r"\"side\":\"SELL\"", 1),
        ),
        (
            "close_to_1e999",
            canon_pine.replace("{{close}}", "1e999", 1),
        ),
        (
            "plotarrow_pos_dyn",
            canon_pine
            + "\nplot(close)\nplotarrow(close - open, 'A', "
            + "close > open ? color.green : color.red, "
            + "close < low[1] ? color.orange : color.gray)\n",
        ),
        (
            "drop_i_show_card_guard",
            canon_pine.replace("if barstate.islast and i_show_card", "if barstate.islast", 1),
        ),
        (
            "multiline_dirty_plotshape",
            canon_pine + "\nplotshape(\n    early_ign_long,\n    display=display.all\n)\n",
        ),
        (
            "multiline_or_true_cont",
            canon_pine.replace(
                "bool raw_ign_long    = barstate.isconfirmed and vwap_ready",
                "bool raw_ign_long    = barstate.isconfirmed and vwap_ready\n  or true",
                1,
            ),
        ),
        (
            "indirect_mtf_alias",
            canon_pine.replace(
                "bool raw_ign_long    = barstate.isconfirmed and vwap_ready",
                "bool my_mtf_gate = htf_agree_long\n"
                "bool raw_ign_long    = barstate.isconfirmed and my_mtf_gate and vwap_ready",
                1,
            ),
        ),
        (
            "unguarded_direct_table_cell",
            canon_pine + "\nif barstate.islast\n    table.cell(card, 0, 0, 'UNPROTECTED_LEAK')\n",
        ),
        (
            "comma_stmt_bool_bypass",
            canon_pine.replace(
                "bool raw_ign_long    = barstate.isconfirmed and vwap_ready",
                "bool raw_ign_long = true, "
                "bool decoy = true and barstate.isconfirmed and vwap_ready",
                1,
            ),
        ),
        (
            "multiline_mtf_alias_paren",
            canon_pine.replace(
                "bool raw_ign_long    = barstate.isconfirmed and vwap_ready",
                "bool my_ml_mtf = (true and\n    htf_agree_long)\n"
                "bool raw_ign_long    = barstate.isconfirmed and my_ml_mtf and vwap_ready",
                1,
            ),
        ),
        (
            "fn_mtf_wrapper",
            canon_pine.replace(
                "bool raw_ign_long    = barstate.isconfirmed and vwap_ready",
                "f_wrap_mtf() =>\n    htf_agree_long\n"
                "bool raw_ign_long    = barstate.isconfirmed and f_wrap_mtf() and vwap_ready",
                1,
            ),
        ),
        (
            "htf_unshifted_plus_zero",
            canon_pine.replace("r_all[idx_htf]", "r_all + 0 * r_all[idx_htf]", 1),
        ),
        (
            "htf_local_shadow_idx",
            canon_pine.replace(
                "f_htf_confirm() =>",
                "f_htf_confirm() =>\n    int idx_htf = 0",
                1,
            ),
        ),
        (
            "htf_compound_idx_cur",
            canon_pine + "\nidx_cur *= 0\n",
        ),
        (
            "close_placeholder_zero_suffix",
            canon_pine.replace("{{close}}", "{{close}}0", 1),
        ),
        (
            "alert_unknown_kwarg",
            canon_pine.replace(
                'title="PURE_UPSTREAM_EARLY_IGNITION_LONG"',
                'title="PURE_UPSTREAM_EARLY_IGNITION_LONG", freq="once"',
                1,
            ),
        ),
        (
            "card_continued_or_islast",
            canon_pine.replace(
                "if barstate.islast and i_show_card",
                "if barstate.islast and i_show_card\n  or barstate.islast",
                1,
            ),
        ),
        (
            "card_wrapped_helper_unguarded",
            canon_pine
            + "\nf_leak_card() =>\n    table.cell(card, 0, 0, 'LEAK')\n"
            + "f_leak_card()\n",
        ),
        (
            "extra_unconditional_vwap_plot",
            canon_pine + "\nplot(vwap_val, title='LeakVWAP', display=display.pane)\n",
        ),
        (
            "dirty_screener_status_line",
            canon_pine.replace(
                'title="T0_TA14_RVOL_BURST",     color=color.aqua,   display=display.data_window',
                'title="T0_TA14_RVOL_BURST",     color=color.aqua,   display=display.status_line',
                1,
            ),
        ),
        (
            "quoted_out_screener_plot",
            canon_pine.replace(
                'plot(tv_rvol,             title="T0_TA14_RVOL_BURST",     '
                "color=color.aqua,   display=display.data_window)",
                "string fake_sc = 'plot(tv_rvol, "
                'title="T0_TA14_RVOL_BURST", display=display.data_window)\'',
                1,
            ),
        ),
    )
    for lbl, m_pine in r3_muts:
        assert m_pine != canon_pine, f"r3 no-op: {lbl}"
        mdir = tmp_path / f"r3_{lbl}"
        (mdir / companion_rel).parent.mkdir(parents=True)
        (mdir / companion_rel).write_text(m_pine, encoding="utf-8")
        (mdir / "upstream-map.toml").write_text(canon_umap, encoding="utf-8")
        assert cockpit.load_pine_companion_summary(mdir).passes_v2_contract is False, lbl

    # 3. Valid Pine v6 multiline triple-quoted string passes (P2 new S:391)
    tri_dir = tmp_path / "r3_valid_triple"
    (tri_dir / companion_rel).parent.mkdir(parents=True)
    tri_q = '"' * 3
    (tri_dir / companion_rel).write_text(
        canon_pine + f'\nstring doc_ml = {tri_q}\nline1 alert(x) "1T"\nline2\n{tri_q}\n',
        encoding="utf-8",
    )
    (tri_dir / "upstream-map.toml").write_text(canon_umap, encoding="utf-8")
    s_tri_ok = cockpit.load_pine_companion_summary(tri_dir)
    assert s_tri_ok.raw_alert_calls == 0
    assert s_tri_ok.passes_v2_contract is True

    # P2-2: color=na & constant fill() are not overcounted (13 + 2 + 0 = 15, not 17)
    na_fill_dir = tmp_path / "r4_na_fill"
    (na_fill_dir / companion_rel).parent.mkdir(parents=True)
    (na_fill_dir / companion_rel).write_text(
        canon_pine
        + "\np1 = plot(close, color=na)\np2 = plot(open, color=na)"
        + "\nfill(p1, p2, color=color.blue)\n",
        encoding="utf-8",
    )
    (na_fill_dir / "upstream-map.toml").write_text(canon_umap, encoding="utf-8")
    s_na_fill = cockpit.load_pine_companion_summary(na_fill_dir)
    assert s_na_fill.plot_slots == 15
    assert s_na_fill.passes_v2_contract is True

    # 4. Suppress causal/display/ACTIVE claims on drift & reject 0 slots/reqs or pane=101
    drifted_summary = cockpit.PineCompanionCockpitSummary(
        loc=141,
        plot_slots=0,
        request_calls=0,
        alertcondition_count=3,
        raw_alert_calls=0,
        min_price_pane_height_pct=101,
        max_lower_subpanes=1,
        admitted_ta_pin="TradingView/ta/14",
        passes_v2_contract=False,
    )
    drift_board = {
        r["surface"]: r for r in cockpit._build_upstream_retirement_scoreboard_rows(drifted_summary)
    }
    assert "causal" not in drift_board["request.security* Calls"]["direct_upstream_target"]
    assert "display ac" not in drift_board["alertcondition / alert()"]["direct_upstream_target"]
    assert drift_board["Runtime Plot Slots"]["status"] == "AUDIT_DRIFT"
    assert drift_board["request.security* Calls"]["status"] == "AUDIT_DRIFT"
    assert drift_board["Live TV Layout 3 (#462)"]["status"] == "AUDIT_DRIFT"

    # Catalog on missing companion MUST NOT retain ACTIVE gate/pin
    map_only_dir = tmp_path / "r3_map_only_no_active"
    map_only_dir.mkdir(parents=True)
    (map_only_dir / "upstream-map.toml").write_text(canon_umap, encoding="utf-8")
    _, diff_map_only = cockpit.build_tv_upstream_catalog_dfs(map_only_dir, companion_verified=False)
    for row in diff_map_only.to_dicts():
        assert "ACTIVE" not in row["migration_gate"]
        assert "ADMITTED_ACTIVE" not in row["current_pin"]

    # 5. Performance manifest integrity/freshness/witness/per_lane/missing-flags fail closed
    base_ok_perf, _ = _valid_perf_and_cov_dicts()
    for perf_lbl, bad_perf, bad_witness, expected_notice in (
        (
            "stale",
            {**base_ok_perf, "generated_at_utc": "2026-12-01T00:00:00+00:00"},
            None,
            "unverified_protection:stale_perf_generated_at_utc",
        ),
        (
            "future",
            {**base_ok_perf, "generated_at_utc": "2026-12-20T00:00:00+00:00"},
            None,
            "unverified_protection:future_perf_generated_at_utc",
        ),
        (
            "wrong_schema",
            {**base_ok_perf, "schema_version": "tier0.wrong-schema.v9"},
            None,
            "unverified_protection:invalid_perf_schema",
        ),
        (
            "bad_sha",
            {**base_ok_perf, "payload_sha256": "0" * 64},
            None,
            "unverified_protection:payload_sha256_mismatch",
        ),
        (
            "bad_witness",
            dict(base_ok_perf),
            "not-a-valid-witness\n",
            "unverified_protection:malformed_perf_witness",
        ),
        (
            "contrary_per_lane",
            {
                **base_ok_perf,
                "summary": {"unprotected_shares_count": 0},
                "per_lane": {
                    **base_ok_perf["per_lane"],
                    "ALPACA_PA1": {
                        **base_ok_perf["per_lane"]["ALPACA_PA1"],
                        "unprotected_shares_count": 3,
                    },
                },
            },
            None,
            "adverse_unprotected_shares_reported:3",
        ),
        (
            "lane_all_prot_false",
            {
                **base_ok_perf,
                "summary": {"unprotected_shares_count": 0},
                "per_lane": {
                    **base_ok_perf["per_lane"],
                    "IBKR_DU_4002": {
                        **base_ok_perf["per_lane"]["IBKR_DU_4002"],
                        "all_shares_protected": False,
                    },
                },
            },
            None,
            "unverified_protection:lane_not_all_protected",
        ),
        (
            "missing_flags_zero",
            {
                "schema_version": "tier0.paper-farm-live-performance.v1",
                "generated_at_utc": FIXED_NOW_UTC.isoformat(),
                "per_lane": base_ok_perf["per_lane"],
            },
            None,
            "unverified_protection:incompatible_perf_safety_flags",
        ),
        (
            "stale_16m",
            {
                **base_ok_perf,
                "generated_at_utc": (FIXED_NOW_UTC - timedelta(minutes=16)).isoformat(),
            },
            None,
            "unverified_protection:stale_perf_generated_at_utc",
        ),
        (
            "future_61s",
            {
                **base_ok_perf,
                "generated_at_utc": (FIXED_NOW_UTC + timedelta(seconds=61)).isoformat(),
            },
            None,
            "unverified_protection:future_perf_generated_at_utc",
        ),
        (
            "schema_list_type",
            {**base_ok_perf, "schema_version": []},
            None,
            "unverified_protection:invalid_perf_schema",
        ),
        (
            "year_0001_overflow",
            {**base_ok_perf, "generated_at_utc": "0001-01-01T00:00:00+02:00"},
            None,
            "unverified_protection:invalid_perf_generated_at_utc",
        ),
        (
            "incomplete_lane_open_pos",
            {
                **base_ok_perf,
                "per_lane": {
                    **base_ok_perf["per_lane"],
                    "IBKR_DU_4002": {
                        "paper_only": True,
                        "live_execution_enabled": False,
                        "ready": True,
                        "open_positions_count": 2,
                    },
                },
            },
            None,
            "unverified_protection:incomplete_or_invalid_lane_fields",
        ),
        (
            "string_false_all_prot",
            {
                **base_ok_perf,
                "per_lane": {
                    **base_ok_perf["per_lane"],
                    "IBKR_DU_4002": {
                        "paper_only": True,
                        "live_execution_enabled": False,
                        "status_present": True,
                        "worker_verified": True,
                        "ready": True,
                        "tcp_reachable": True,
                        "unprotected_shares_count": 0,
                        "all_shares_protected": "false",
                    },
                },
            },
            None,
            "unverified_protection:incomplete_or_invalid_lane_fields",
        ),
        (
            "entry_hold_held_true",
            {
                **base_ok_perf,
                "entry_hold": {"held": True, "unprotected_reason": "pending_oto"},
                "entry_hold_positions": [],
            },
            None,
            "unverified_protection:entry_hold_or_unprotected_reason_active",
        ),
    ):
        p_root = _build_synthetic_data_root(tmp_path / f"r3_perf_{perf_lbl}")
        doc_mut = dict(bad_perf)
        if "payload_sha256" not in doc_mut:
            doc_mut["payload_sha256"] = cockpit._compute_perf_payload_sha256(doc_mut)
        p_file = _write_json(
            p_root / "manifests" / "paper_farm_live_performance_manifest.json", doc_mut
        )
        w_file = p_file.with_name(f"{p_file.name}.sha256")
        if bad_witness is not None:
            w_file.write_text(bad_witness, encoding="utf-8")
        else:
            w_sha = hashlib.sha256(p_file.read_bytes()).hexdigest()
            w_file.write_text(f"{w_sha}  {p_file.name}\n", encoding="utf-8")
        s_bad_p = cockpit.build_cockpit_snapshot(
            data_root=p_root, repo_root=REPO_ROOT, now_utc=FIXED_NOW_UTC
        )
        assert s_bad_p.safety.all_shares_protected is False, perf_lbl
        assert s_bad_p.safety.protection_verified is False, perf_lbl
        assert expected_notice in s_bad_p.safety.degraded_notices, (
            perf_lbl,
            s_bad_p.safety.degraded_notices,
        )

    # Missing witness alone MUST also fail closed even with valid payload_sha256
    mw_root = _build_synthetic_data_root(tmp_path / "r4_missing_witness")
    (mw_root / "manifests" / "paper_farm_live_performance_manifest.json.sha256").unlink()
    s_mw = cockpit.build_cockpit_snapshot(
        data_root=mw_root, repo_root=REPO_ROOT, now_utc=FIXED_NOW_UTC
    )
    assert s_mw.safety.protection_verified is False
    assert s_mw.safety.all_shares_protected is False

    # Bad witness with unprotected=8 marks protection_verified=False, preserves count, drops preview
    bw_pos_root = _build_synthetic_data_root(tmp_path / "r4_bad_witness_pos")
    bw_pos_file = bw_pos_root / "manifests" / "paper_farm_live_performance_manifest.json"
    bw_pos_doc = {
        "schema_version": "tier0.paper-farm-live-performance.v1",
        "generated_at_utc": FIXED_NOW_UTC.isoformat(),
        "paper_only": True,
        "live_execution_enabled": False,
        "summary": {"unprotected_shares_count": 8},
        "active_trailed_positions": [
            {"symbol": "BOGUS_PREVIEW", "side": "BUY", "entry_price": "99.50"}
        ],
        "payload_sha256": "0" * 64,
    }
    _write_json(bw_pos_file, bw_pos_doc)
    s_bw_pos = cockpit.build_cockpit_snapshot(
        data_root=bw_pos_root, repo_root=REPO_ROOT, now_utc=FIXED_NOW_UTC
    )
    assert s_bw_pos.safety.protection_verified is False
    assert s_bw_pos.safety.all_shares_protected is False
    assert s_bw_pos.safety.unprotected_shares_count == 8
    assert "BOGUS_PREVIEW" not in set(s_bw_pos.lossless_tier_df["symbol"].to_list())

    # 6. Future August records as of July 31 MUST NOT grant promotion eligibility
    fut_days = [d for d in sorted(cockpit._nyse_valid_days_set(2026, 2026)) if d.month == 8][:20]
    fut_doc = _seal_post_alert_doc(
        {
            "generated_at_utc": "2026-07-31T20:00:00+00:00",
            "by_track": {
                cockpit.TRACK_1_TECHNICAL_SECTOR_MID_LARGE: {
                    "total_alerts": 30,
                    "usable_denominator": 30,
                    "classification_counts": {"TRUE_EARLY_META_TREND": 30},
                }
            },
            "records": [
                {
                    "symbol": f"FUT{i:02d}",
                    "track": cockpit.TRACK_1_TECHNICAL_SECTOR_MID_LARGE,
                    "classification": "TRUE_EARLY_META_TREND",
                    "side": "BUY",
                    "entry_price": 100.0,
                    "net_bps": 12.5,
                    "r_multiple": 1.2,
                    "forward_bars_evaluated": 1,
                    "alert_ts_utc": f"{fut_days[i % 20].isoformat()}T15:00:00Z",
                    "eval_ts_utc": f"{fut_days[i % 20].isoformat()}T15:30:00Z",
                }
                for i in range(30)
            ],
        }
    )
    prog_fut, _ = cockpit.build_post_alert_progress(
        fut_doc, now_utc=datetime(2026, 7, 31, 20, 0, tzinfo=UTC)
    )
    assert prog_fut[0].nyse_sessions_observed == 0
    assert prog_fut[0].mature_n == 0
    assert prog_fut[0].promotion_gate_status == "INSUFFICIENT_SAMPLE"

    # 6b. 29 as-of + 1 future eval_ts_utc MUST NOT grant eligibility or leak future rows/means
    mix_days = sorted(cockpit._nyse_valid_days_set(2026, 2026))[:20]
    mix_recs = [
        {
            "symbol": f"MIX{i:02d}",
            "track": cockpit.TRACK_1_TECHNICAL_SECTOR_MID_LARGE,
            "classification": "TRUE_EARLY_META_TREND",
            "side": "BUY",
            "entry_price": 100.0,
            "r_multiple": 1.2,
            "forward_bars_evaluated": 1,
            "alert_ts_utc": f"{mix_days[i % 20].isoformat()}T15:00:00Z",
            "eval_ts_utc": f"{mix_days[i % 20].isoformat()}T15:30:00Z",
            "net_bps": 10.0,
        }
        for i in range(29)
    ] + [
        {
            "symbol": "FUTURE_EVAL",
            "track": cockpit.TRACK_1_TECHNICAL_SECTOR_MID_LARGE,
            "classification": "TRUE_EARLY_META_TREND",
            "side": "BUY",
            "entry_price": 100.0,
            "r_multiple": 9.9,
            "alert_ts_utc": f"{mix_days[19].isoformat()}T15:00:00Z",
            "eval_ts_utc": "2026-12-30T15:30:00Z",
            "net_bps": 9999.0,
        }
    ]
    mix_doc = _seal_post_alert_doc(
        {
            "generated_at_utc": "2026-06-01T00:00:00+00:00",
            "records": mix_recs,
        }
    )
    prog_mix, df_mix = cockpit.build_post_alert_progress(
        mix_doc, now_utc=datetime(2026, 6, 1, 0, 0, tzinfo=UTC)
    )
    assert prog_mix[0].mature_n == 29
    assert prog_mix[0].promotion_gate_status == "INSUFFICIENT_SAMPLE"
    assert prog_mix[0].mean_net_bps == "10.00"
    assert prog_mix[0].pending_outcome == 1
    fut_rows = [r for r in df_mix.to_dicts() if r["symbol"] == "FUTURE_EVAL"]
    assert len(fut_rows) == 1
    assert fut_rows[0]["classification"] == "PENDING_OUTCOME"
    assert fut_rows[0]["net_bps"] is None and fut_rows[0]["r_multiple"] is None

    # 7. Midpoint shadow rejects wrong schema, inconsistent counts, and out-of-range fill rates
    assert (
        cockpit._parse_midpoint_shadow_json(
            {"schema_version": "wrong.v1", "summary": {"total_events": 10}}, "bad.json"
        )
        is None
    )
    assert (
        cockpit._parse_midpoint_shadow_json(
            {
                "schema_version": "tier0.w39-midpoint-passive-shadow.v1",
                "summary": {"total_events": 0, "track1_blocked_n": 4},
            },
            "bad.json",
        )
        is None
    )
    for bad_mid_sum in (
        {"total_events": 10, "strict_fill_rate_pct": 150.0, "at_or_through_fill_rate_pct": 50.0},
        {"total_events": 10, "strict_fill_rate_pct": 20.0, "at_or_through_fill_rate_pct": -20.0},
        {"total_events": 10, "strict_fill_rate_pct": 80.0, "at_or_through_fill_rate_pct": 40.0},
    ):
        assert (
            cockpit._parse_midpoint_shadow_json(
                {"schema_version": "tier0.w39-midpoint-passive-shadow.v1", "summary": bad_mid_sum},
                "bad.json",
            )
            is None
        )

    str_req_repo = tmp_path / "p22_str_req"
    str_req_pine = str_req_repo / companion_rel
    str_req_pine.parent.mkdir(parents=True)
    str_req_pine.write_text(
        canon_pine.replace("lookahead=barmerge.lookahead_off", "lookahead = barmerge.lookahead_off")
        + "\nstring note = 'request.security( request.security('\n",
        encoding="utf-8",
    )
    (str_req_repo / "upstream-map.toml").write_text(canon_umap, encoding="utf-8")
    sum_p22 = cockpit.load_pine_companion_summary(str_req_repo)
    assert sum_p22.request_calls == 1
    assert sum_p22.passes_v2_contract is True

    # Case M (W86 P1.6 + Adjacent Inherited P1): map-only repo strips live/verified notes,
    # duplicate unprotected_shares_count & incompatible paper_only fail closed.
    map_only_repo = tmp_path / "map_only_repo"
    map_only_repo.mkdir(parents=True)
    (map_only_repo / "upstream-map.toml").write_text(canon_umap, encoding="utf-8")
    snap_map_only = cockpit.build_cockpit_snapshot(
        data_root=_build_synthetic_data_root(tmp_path / "data_map_only"),
        repo_root=map_only_repo,
        now_utc=FIXED_NOW_UTC,
    )
    assert snap_map_only.pine_companion.passes_v2_contract is False
    for row in snap_map_only.tv_upstream_catalog_df.to_dicts():
        if row["kind"] == "Pine v6 Library":
            assert "AUDIT_DRIFT" in row["notes"]

    dup_prot_root = _build_synthetic_data_root(tmp_path / "dup_prot_data")
    (dup_prot_root / "manifests" / "paper_farm_live_performance_manifest.json").write_text(
        '{"paper_only": true, "live_execution_enabled": false, '
        '"live_lane_performance": {"unprotected_shares_count": 9, "unprotected_shares_count": 0}}',
        encoding="utf-8",
    )
    snap_dup_prot = cockpit.build_cockpit_snapshot(
        data_root=dup_prot_root, repo_root=REPO_ROOT, now_utc=FIXED_NOW_UTC
    )
    assert snap_dup_prot.safety.protection_verified is False
    assert snap_dup_prot.safety.all_shares_protected is False

    conflict_prot_root = _build_synthetic_data_root(tmp_path / "conflict_prot_data")
    (conflict_prot_root / "manifests" / "paper_farm_live_performance_manifest.json").write_text(
        '{"paper_only": true, "live_execution_enabled": false, '
        '"live_lane_performance": {"unprotected_shares_count": 0}, '
        '"summary": {"unprotected_shares_count": 3}}',
        encoding="utf-8",
    )
    snap_conflict = cockpit.build_cockpit_snapshot(
        data_root=conflict_prot_root, repo_root=REPO_ROOT, now_utc=FIXED_NOW_UTC
    )
    assert snap_conflict.safety.protection_verified is False
    assert snap_conflict.safety.all_shares_protected is False

    # Round 4 P1-1..4, P1-6: protection completeness, nested schema, adverse, preview, redaction
    def _seal_perf(doc: dict[str, Any], root: Path) -> Path:
        p = root / "manifests" / "paper_farm_live_performance_manifest.json"
        doc = dict(doc)
        doc.setdefault("schema_version", "tier0.paper-farm-live-performance.v1")
        doc.setdefault("generated_at_utc", FIXED_NOW_UTC.isoformat())
        doc["payload_sha256"] = cockpit._compute_perf_payload_sha256(doc)
        _write_json(p, doc)
        h = hashlib.sha256(p.read_bytes()).hexdigest()
        p.with_name(f"{p.name}.sha256").write_text(f"{h}  {p.name}\n", encoding="utf-8")
        return root

    # P1-1: incomplete lane / unreachable status / entry_hold=1 / blockers MUST fail closed
    for idx_i, inc_doc in enumerate(
        (
            {
                "paper_only": True,
                "live_execution_enabled": False,
                "per_lane": {
                    "lane_a": {
                        "paper_only": True,
                        "live_execution_enabled": False,
                        "unprotected_shares_count": 0,
                    },
                    "lane_b": {
                        "paper_only": True,
                        "live_execution_enabled": False,
                        "status_present": False,
                        "unprotected_shares_count": 0,
                    },
                },
            },
            {
                "paper_only": True,
                "live_execution_enabled": False,
                "per_lane": {
                    "lane_a": {
                        "paper_only": True,
                        "live_execution_enabled": False,
                        "ready": False,
                        "status": "UNREACHABLE",
                        "unprotected_shares_count": 0,
                    },
                },
            },
            {
                "paper_only": True,
                "live_execution_enabled": False,
                "paper_live_deployed_blockers": ["IBKR_UNREACHABLE"],
                "live_lane_performance": {
                    "unprotected_shares_count": 0,
                    "all_shares_protected": True,
                },
            },
            {
                "paper_only": True,
                "live_execution_enabled": False,
                "entry_hold": {"held": 1},
                "live_lane_performance": {
                    "unprotected_shares_count": 0,
                    "all_shares_protected": True,
                },
            },
            {
                "paper_only": True,
                "live_execution_enabled": False,
                "entry_hold": {"held": "true"},
                "live_lane_performance": {
                    "unprotected_shares_count": 0,
                    "all_shares_protected": True,
                },
            },
        )
    ):
        r_inc = _seal_perf(inc_doc, tmp_path / f"r4_p1_1_{idx_i}")
        s_inc = cockpit.build_cockpit_snapshot(
            data_root=r_inc, repo_root=REPO_ROOT, now_utc=FIXED_NOW_UTC
        )
        assert s_inc.safety.protection_verified is False
        assert s_inc.safety.all_shares_protected is False

    # P1-2 + R5 P1-01: producer nested `live_lane_performance` paired with `per_lane` +
    # sibling `lossless_coverage_manifest.json` certifies; live-only fails closed!
    prod_perf_d, prod_cov_d = _valid_perf_and_cov_dicts(
        extra_perf={
            "live_lane_performance": {
                "schema_version": "tier0.live-lane-performance-manifest.v1",
                "paper_only": False,
                "live_execution_enabled": False,
                "unprotected_shares_count": 0,
                "all_shares_protected": True,
            },
        }
    )
    r_prod = _seal_perf(prod_perf_d, tmp_path / "r4_p1_2_prod")
    cov_p = r_prod / "manifests" / "lossless_coverage_manifest.json"
    _write_json(cov_p, prod_cov_d)
    cov_p.with_name(f"{cov_p.name}.sha256").write_text(
        f"{hashlib.sha256(cov_p.read_bytes()).hexdigest()}  {cov_p.name}\n", encoding="utf-8"
    )
    s_prod = cockpit.build_cockpit_snapshot(
        data_root=r_prod, repo_root=REPO_ROOT, now_utc=FIXED_NOW_UTC
    )
    assert s_prod.safety.protection_verified is True
    assert s_prod.safety.all_shares_protected is True
    assert s_prod.safety.unprotected_shares_count == 0

    r_live_only = _seal_perf(
        {
            "paper_only": True,
            "live_execution_enabled": False,
            "live_lane_performance": {
                "schema_version": "tier0.live-lane-performance-manifest.v1",
                "paper_only": False,
                "live_execution_enabled": False,
                "unprotected_shares_count": 0,
                "all_shares_protected": True,
            },
        },
        tmp_path / "r5_live_only",
    )
    s_live_only = cockpit.build_cockpit_snapshot(
        data_root=r_live_only, repo_root=REPO_ROOT, now_utc=FIXED_NOW_UTC
    )
    assert s_live_only.safety.protection_verified is False
    assert s_live_only.safety.all_shares_protected is False

    # P1-3: 8 unprotected shares + `all_shares_protected=False` with incomplete lane preserved
    r_adv8 = _seal_perf(
        {
            "paper_only": True,
            "live_execution_enabled": False,
            "per_lane": {
                "lane_a": {
                    "paper_only": True,
                    "live_execution_enabled": False,
                    "unprotected_shares_count": 8,
                    "all_shares_protected": False,
                },
                "lane_b": {
                    "paper_only": True,
                    "live_execution_enabled": False,
                    "ready": False,
                    "unprotected_shares_count": 0,
                },
            },
        },
        tmp_path / "r4_p1_3_adv8",
    )
    s_adv8 = cockpit.build_cockpit_snapshot(
        data_root=r_adv8, repo_root=REPO_ROOT, now_utc=FIXED_NOW_UTC
    )
    assert s_adv8.safety.protection_verified is False
    assert s_adv8.safety.all_shares_protected is False
    assert s_adv8.safety.unprotected_shares_count == 8
    assert "adverse_unprotected_shares_reported:8" in s_adv8.safety.degraded_notices

    # P1-4: valid-hash `paper_only=False, live_execution_enabled=True` excluded from preview
    r_incomp = _build_synthetic_data_root(tmp_path / "r4_p1_4_incomp")
    _seal_perf(
        {
            "paper_only": False,
            "live_execution_enabled": True,
            "live_lane_performance": {"unprotected_shares_count": 0, "all_shares_protected": True},
            "active_trailed_positions": [
                {"symbol": "LEAK_LIVE", "side": "BUY", "entry_price": "50.00"}
            ],
        },
        r_incomp,
    )
    s_incomp = cockpit.build_cockpit_snapshot(
        data_root=r_incomp, repo_root=REPO_ROOT, now_utc=FIXED_NOW_UTC
    )
    assert s_incomp.safety.protection_verified is False
    assert "LEAK_LIVE" not in set(s_incomp.lossless_tier_df["symbol"].to_list())

    # P1-6: invalid schema string with email/secret MUST be redacted cleanly (no raw echo!)
    r_leak_sch = _seal_perf(
        {
            "schema_version": "leak-email@example.com",
            "paper_only": True,
            "live_execution_enabled": False,
        },
        tmp_path / "r4_p1_6_schema",
    )
    s_leak_sch = cockpit.build_cockpit_snapshot(
        data_root=r_leak_sch, repo_root=REPO_ROOT, now_utc=FIXED_NOW_UTC
    )
    assert "leak-email@example.com" not in " ".join(s_leak_sch.safety.degraded_notices)
    assert "unverified_protection:invalid_perf_schema" in s_leak_sch.safety.degraded_notices

    # P1-10..13 & P2-3: HTF branch, MTF taint, display, screener, request.*, 1T alias
    p_muts = (
        (
            "htf_if_else_unshifted",
            canon_pine.replace(
                "    [r_all[idx_htf], st_d[idx_htf], ta.roc(close, 5)[idx_htf]]",
                (
                    "    if barstate.isrealtime\n"
                    "        [r_all, st_d, ta.roc(close, 5)]\n"
                    "    else\n"
                    "        [r_all[idx_htf], st_d[idx_htf], ta.roc(close, 5)[idx_htf]]"
                ),
                1,
            ),
        ),
        (
            "mtf_renamed_consensus",
            canon_pine.replace("htf_rating", "consensus").replace(
                "raw_ign_long    = ", "raw_ign_long    = (consensus > 0) and "
            ),
        ),
        ("overlay_false", canon_pine.replace("overlay=true", "overlay=false", 1)),
        (
            "card_or_true",
            canon_pine.replace(
                "i_show_card     = input.bool(false,",
                "i_show_card     = input.bool(false or true,",
                1,
            ),
        ),
        (
            "card_multiline_str_trick",
            canon_pine.replace(
                "i_show_card     = input.bool(false,",
                (
                    'string s_tr = "i_show_card = input.bool(false, fake)"\n'
                    "i_show_card     = input.bool(true,"
                ),
                1,
            ),
        ),
        ("vwap_mutated", canon_pine + "\ni_plot_vwap := true\n"),
        (
            "vwap_named_uncond",
            canon_pine + "\nplot(series=vwap_val, title='V2', display=display.pane)\n",
        ),
        (
            "plotchar_status_line",
            canon_pine + "\nplotchar(early_ign_long, title='PC', display=display.status_line)\n",
        ),
        (
            "cosmetic_screener_zero",
            canon_pine.replace(
                'plot(tv_rvol,             title="T0_TA14_RVOL_BURST",',
                'plot(0.0,                 title="T0_TA14_RVOL_BURST",',
                1,
            ),
        ),
        (
            "screener_with_pane",
            canon_pine.replace(
                'title="T0_TA14_RVOL_BURST",     color=color.aqua,   display=display.data_window',
                (
                    'title="T0_TA14_RVOL_BURST",     color=color.aqua,   '
                    "display=display.data_window + display.pane"
                ),
                1,
            ),
        ),
        ("req_currency_rate", canon_pine + "\nfloat fx = request.currency_rate('EUR', 'USD')\n"),
        (
            "rvd_1t_alias",
            canon_pine.replace(
                (
                    'string ltf_delta = timeframe.isseconds ? "1S" : '
                    'timeframe.isintraday ? "1" : timeframe.isdaily ? "5" : "60"'
                ),
                'string ltf_delta = "1T"',
                1,
            ),
        ),
        (
            "sec_1t_alias",
            canon_pine
            + (
                '\nstring sec_tf = "1T"\n'
                "float tick_c = request.security(syminfo.tickerid, sec_tf, close[idx_htf])\n"
            ),
        ),
    )
    for m_name, m_pine in p_muts:
        assert m_pine != canon_pine, m_name
        md = tmp_path / f"r4_pine_{m_name}"
        (md / companion_rel).parent.mkdir(parents=True, exist_ok=True)
        (md / companion_rel).write_text(m_pine, encoding="utf-8")
        (md / "upstream-map.toml").write_text(canon_umap, encoding="utf-8")
        msum = cockpit.load_pine_companion_summary(md)
        assert msum.passes_v2_contract is False, f"{m_name} unexpectedly passed!"

    # Round 5 P1-01..13 & P2-01..02 isolated regression controls (folded into existing node_id)
    import os as _os_r5
    from unittest.mock import patch as _patch_r5

    def _mk_cov_root(name: str, cov_doc: dict[str, Any] | None, perf_doc: dict[str, Any]) -> Path:
        root = _seal_perf(perf_doc, tmp_path / name)
        if cov_doc is not None:
            cp = root / "manifests" / "lossless_coverage_manifest.json"
            _write_json(cp, cov_doc)
            cp.with_name(f"{cp.name}.sha256").write_text(
                f"{hashlib.sha256(cp.read_bytes()).hexdigest()}  {cp.name}\n",
                encoding="utf-8",
            )
        return root

    # P1-01: Alpaca lane without coverage field + stale(>5s)/invalid sibling coverage fails closed
    r5_base_perf, r5_base_cov = _valid_perf_and_cov_dicts()
    r_stale_cov = _mk_cov_root(
        "r5_p1_01_stale_cov",
        {**r5_base_cov, "generated_at_utc": (FIXED_NOW_UTC - timedelta(seconds=6)).isoformat()},
        r5_base_perf,
    )
    s_stale_cov = cockpit.build_cockpit_snapshot(
        data_root=r_stale_cov, repo_root=REPO_ROOT, now_utc=FIXED_NOW_UTC
    )
    assert s_stale_cov.safety.protection_verified is False
    assert "stale_or_invalid_lossless_coverage" in s_stale_cov.safety.degraded_notices

    # P1-02: root vs summary conflict, list live_lane_performance, strict bools on status/ready
    for b_idx, (b_perf, b_notice) in enumerate(
        (
            (
                {
                    **r5_base_perf,
                    "unprotected_shares_count": 8,
                    "summary": {"unprotected_shares_count": 0, "all_shares_protected": True},
                },
                "adverse_unprotected_shares_reported:8",
            ),
            (
                {
                    **r5_base_perf,
                    "live_lane_performance": [{"unprotected_shares_count": 9}],
                },
                "unverified_protection:conflicting_unprotected_counts",
            ),
            (
                {
                    **r5_base_perf,
                    "per_lane": {
                        **r5_base_perf["per_lane"],
                        "IBKR_DU_4002": {
                            **r5_base_perf["per_lane"]["IBKR_DU_4002"],
                            "ready": "false",
                        },
                    },
                },
                "unverified_protection:incomplete_or_invalid_lane_fields",
            ),
            (
                {
                    **r5_base_perf,
                    "per_lane": {
                        **r5_base_perf["per_lane"],
                        "IBKR_DU_4002": {
                            **r5_base_perf["per_lane"]["IBKR_DU_4002"],
                            "status_present": 0,
                        },
                    },
                },
                "unverified_protection:incomplete_or_invalid_lane_fields",
            ),
            (
                {
                    **r5_base_perf,
                    "per_lane": {
                        **r5_base_perf["per_lane"],
                        "IBKR_DU_4002": {
                            **r5_base_perf["per_lane"]["IBKR_DU_4002"],
                            "worker_verified": 0,
                        },
                    },
                },
                "unverified_protection:incomplete_or_invalid_lane_fields",
            ),
        )
    ):
        r_b = _mk_cov_root(f"r5_p1_02_{b_idx}", r5_base_cov, b_perf)
        s_b = cockpit.build_cockpit_snapshot(
            data_root=r_b, repo_root=REPO_ROOT, now_utc=FIXED_NOW_UTC
        )
        assert s_b.safety.protection_verified is False, b_idx
        assert s_b.safety.all_shares_protected is False, b_idx
        assert b_notice in s_b.safety.degraded_notices, (b_idx, s_b.safety.degraded_notices)

    # P1-03: sum distinct per-lane unprotected shares (3 + 5 = 8, not max=5)
    r_sum8 = _mk_cov_root(
        "r5_p1_03_sum8",
        None,
        {
            "paper_only": True,
            "live_execution_enabled": False,
            "per_lane": {
                "lane_a": {
                    "paper_only": True,
                    "ready": True,
                    "unprotected_shares_count": 3,
                    "all_shares_protected": False,
                },
                "lane_b": {
                    "paper_only": True,
                    "ready": True,
                    "unprotected_shares_count": 5,
                    "all_shares_protected": False,
                },
            },
        },
    )
    s_sum8 = cockpit.build_cockpit_snapshot(
        data_root=r_sum8, repo_root=REPO_ROOT, now_utc=FIXED_NOW_UTC
    )
    assert s_sum8.safety.unprotected_shares_count == 8
    assert s_sum8.safety.all_shares_protected is False

    # P1-04 + P2-01 + P2-02: pinned dir_fd + O_NOFOLLOW + O_NONBLOCK + FIFO non-blocking rejection
    open_calls_r5: list[tuple[Any, int, Any]] = []
    orig_open_r5 = _os_r5.open

    def _rec_open_r5(p: Any, flags: int, *args: Any, **kwargs: Any) -> int:
        open_calls_r5.append((p, flags, kwargs.get("dir_fd")))
        return orig_open_r5(p, flags, *args, **kwargs)

    with _patch_r5.object(_os_r5, "open", _rec_open_r5):
        s_pin = cockpit.load_pine_companion_summary(REPO_ROOT)
    assert s_pin.passes_v2_contract is True
    assert any(
        d_fd is not None
        and bool(fl & getattr(_os_r5, "O_NOFOLLOW", 0))
        and bool(fl & getattr(_os_r5, "O_NONBLOCK", 0))
        for _p, fl, d_fd in open_calls_r5
    )

    fifo_dir = tmp_path / "r5_fifo" / "manifests"
    fifo_dir.mkdir(parents=True)
    fifo_p = fifo_dir / "live_whole_market_movers_manifest.json"
    _os_r5.mkfifo(str(fifo_p))
    with pytest.raises(ValueError, match="non_regular_file:"):
        cockpit._read_regular_bytes_strict(fifo_p)
    s_fifo = cockpit.build_cockpit_snapshot(
        data_root=tmp_path / "r5_fifo", repo_root=REPO_ROOT, now_utc=FIXED_NOW_UTC
    )
    assert s_fifo.ranker_df.height == 0

    # P1-05: corrupt DuckDB redacts exception string & invalid entry_price returns N/A
    leak_db_dir = tmp_path / "r5_p1_05_db" / "manifests"
    leak_db_dir.mkdir(parents=True)
    (leak_db_dir / "tv_half_auto_audit.duckdb").write_bytes(b"NOT_DUCKDB TEST-TOKEN-XYZ")
    s_ldb = cockpit.build_cockpit_snapshot(
        data_root=tmp_path / "r5_p1_05_db", repo_root=REPO_ROOT, now_utc=FIXED_NOW_UTC
    )
    assert "TEST-TOKEN-XYZ" not in " ".join(s_ldb.safety.degraded_notices)
    assert cockpit._format_valid_price_str("leak@example.com") == "N/A"
    assert cockpit._format_valid_price_str("NaN") == "N/A"
    assert cockpit._format_valid_price_str("124.50") == "124.50"

    # P1-06..08: grading_mode, future generated_at_utc, holdout_contaminated, eval_ts, r_multiple
    for bad_prov in (
        {
            "grading_mode": "FIT_PREWALL",
            "records": [
                {
                    "symbol": "NVDA",
                    "track": cockpit.TRACK_1_TECHNICAL_SECTOR_MID_LARGE,
                    "classification": "TRUE_EARLY_META_TREND",
                    "alert_ts_utc": "2026-12-16T15:00:00Z",
                    "eval_ts_utc": "2026-12-16T15:30:00Z",
                }
            ],
        },
        {
            "generated_at_utc": "2027-01-01T00:00:00+00:00",
            "records": [
                {
                    "symbol": "NVDA",
                    "track": cockpit.TRACK_1_TECHNICAL_SECTOR_MID_LARGE,
                    "classification": "TRUE_EARLY_META_TREND",
                    "alert_ts_utc": "2026-12-16T15:00:00Z",
                    "eval_ts_utc": "2026-12-16T15:30:00Z",
                }
            ],
        },
        {
            "compounding_tuning_signals": {"holdout_contaminated": True},
            "records": [
                {
                    "symbol": "NVDA",
                    "track": cockpit.TRACK_1_TECHNICAL_SECTOR_MID_LARGE,
                    "classification": "TRUE_EARLY_META_TREND",
                    "alert_ts_utc": "2026-12-16T15:00:00Z",
                    "eval_ts_utc": "2026-12-16T15:30:00Z",
                }
            ],
        },
    ):
        pr_bad, df_bad = cockpit.build_post_alert_progress(
            _seal_post_alert_doc(bad_prov), now_utc=FIXED_NOW_UTC
        )
        assert df_bad.height == 0
        assert all(p.promotion_gate_status == "INSUFFICIENT_SAMPLE" for p in pr_bad)

    _, df_r5_r = cockpit.build_post_alert_progress(
        _seal_post_alert_doc(
            {
                "records": [
                    {
                        "symbol": "STOP1",
                        "track": cockpit.TRACK_1_TECHNICAL_SECTOR_MID_LARGE,
                        "classification": "TRUE_EARLY_META_TREND",
                        "alert_ts_utc": "2026-12-16T15:00:00Z",
                        "eval_ts_utc": "2026-12-16T15:30:00Z",
                        "mark_to_horizon_r_multiple": 4.5,
                    },
                    {
                        "symbol": "CONF1",
                        "track": cockpit.TRACK_1_TECHNICAL_SECTOR_MID_LARGE,
                        "classification": "TRUE_EARLY_META_TREND",
                        "alert_ts_utc": "2026-12-16T15:01:00Z",
                        "eval_ts_utc": "2026-12-16T15:31:00Z",
                        "r_multiple": -0.5,
                        "net_r_multiple": 2.5,
                    },
                    {
                        "symbol": "SUB60",
                        "track": cockpit.TRACK_1_TECHNICAL_SECTOR_MID_LARGE,
                        "classification": "TRUE_EARLY_META_TREND",
                        "alert_ts_utc": "2026-12-16T15:02:00Z",
                        "eval_ts_utc": "2026-12-16T15:02:10Z",
                        "r_multiple": 1.0,
                    },
                ]
            }
        ),
        now_utc=FIXED_NOW_UTC,
    )
    assert set(df_r5_r["symbol"].to_list()) == {"STOP1", "CONF1", "SUB60"}
    r5_by_s = {r["symbol"]: r for r in df_r5_r.to_dicts()}
    assert r5_by_s["STOP1"]["r_multiple"] is None
    assert r5_by_s["CONF1"]["r_multiple"] is None
    assert r5_by_s["SUB60"]["r_multiple"] is None
    assert r5_by_s["SUB60"]["classification"] == "PENDING_OUTCOME"

    # P1-09..12 + P2-01: isolated witness Pine baseline + individual R5 mutations
    r5_base_dir = tmp_path / "r5_pine_base"
    (r5_base_dir / companion_rel).parent.mkdir(parents=True, exist_ok=True)
    r5_base_pine = canon_pine
    (r5_base_dir / companion_rel).write_text(r5_base_pine, encoding="utf-8")
    (r5_base_dir / "upstream-map.toml").write_text(canon_umap, encoding="utf-8")
    assert cockpit.load_pine_companion_summary(r5_base_dir).passes_v2_contract is True

    r5_pine_muts = (
        (
            "htf_if_selector_unshifted",
            canon_pine.replace(
                "    [r_all[idx_htf], st_d[idx_htf], ta.roc(close, 5)[idx_htf]]",
                (
                    "    if close > open\n"
                    "        [r_all[idx_htf], st_d[idx_htf], ta.roc(close, 5)[idx_htf]]\n"
                    "    else\n        [0.0, 0, 0.0]"
                ),
                1,
            ),
        ),
        (
            "htf_same_line_consumer",
            canon_pine
            + "\nfloat sm = request.security("
            + "syminfo.tickerid, '60', close[idx_htf]) ; float y = sm\n",
        ),
        (
            "mtf_if_taint",
            canon_pine.replace(
                "bool raw_ign_long    = barstate.isconfirmed",
                "bool mtf_if_ok = true\nif not htf_agree_long\n"
                "    mtf_if_ok := false\n"
                "bool raw_ign_long    = mtf_if_ok and barstate.isconfirmed",
                1,
            ),
        ),
        (
            "mtf_series_bool_decl",
            canon_pine.replace(
                "bool early_ign_long  = raw_ign_long",
                "series bool go_now = htf_agree_long\n"
                "bool early_ign_long  = go_now and raw_ign_long",
                1,
            ),
        ),
        (
            "card_tbl_method_cell",
            canon_pine + "\nif barstate.islast\n    card.cell(0, 0, 'LEAK')\n",
        ),
        (
            "vwap_alias_leak",
            canon_pine + "\nfloat always_on = vwap_val\nplot(always_on, title='VW2')\n",
        ),
        (
            "screener_zero_scale",
            canon_pine.replace(
                'plot(tv_rvol,             title="T0_TA14_RVOL_BURST",',
                'plot(tv_rvol * 0.0,       title="T0_TA14_RVOL_BURST",',
                1,
            ),
        ),
        (
            "extra_zero_plot",
            canon_pine + "\nplot(0.0, title='ExtraZero')\n",
        ),
        (
            "rvd_concat_1t",
            canon_pine.replace(
                (
                    'string ltf_delta = timeframe.isseconds ? "1S" : '
                    'timeframe.isintraday ? "1" : timeframe.isdaily ? "5" : "60"'
                ),
                'string ltf_delta = "1" + "T"',
                1,
            ),
        ),
        (
            "sec_helper_1t",
            canon_pine
            + '\nf_tick() =>\n    "1T"\n'
            + "float h1t = request.security(syminfo.tickerid, f_tick(), close[idx_htf])\n",
        ),
    )
    for r5_name, r5_src in r5_pine_muts:
        assert r5_src != canon_pine, r5_name
        md = tmp_path / f"r5_mut_{r5_name}"
        (md / companion_rel).parent.mkdir(parents=True, exist_ok=True)
        (md / companion_rel).write_text(r5_src, encoding="utf-8")
        (md / "upstream-map.toml").write_text(canon_umap, encoding="utf-8")
        assert cockpit.load_pine_companion_summary(md).passes_v2_contract is False, r5_name

    # P1-13: midpoint count reconciliation & pct vs frac conflict
    for bad_r5_mid in (
        {
            "total_events": 100,
            "track1_blocked_n": 20,
            "track2_evaluated_n": 10,
            "opt_in_disabled_n": 100,
            "strict_fill_rate_pct": 50.0,
            "at_or_through_fill_rate_pct": 60.0,
        },
        {
            "total_events": 100,
            "track1_blocked_n": 90,
            "track2_evaluated_n": 10,
            "strict_through_filled_n": 11,
            "strict_fill_rate_pct": 50.0,
            "at_or_through_fill_rate_pct": 60.0,
        },
        {
            "total_events": 100,
            "track1_blocked_n": 90,
            "track2_evaluated_n": 10,
            "strict_through_filled_n": 0,
            "at_or_through_filled_n": 0,
            "strict_fill_rate_pct": 0.0,
            "at_or_through_fill_rate_pct": 60.0,
        },
        {
            "total_events": 100,
            "track1_blocked_n": 90,
            "track2_evaluated_n": 10,
            "strict_fill_rate_pct": 50.0,
            "strict_fill_rate_frac": 0.9,
            "at_or_through_fill_rate_pct": 60.0,
        },
    ):
        assert (
            cockpit._parse_midpoint_shadow_json(
                {"schema_version": "tier0.w39-midpoint-passive-shadow.v1", "summary": bad_r5_mid},
                "bad.json",
            )
            is None
        )

    # Round 6 P1-01..19 & P2-01..05 regression controls
    # 1. Coverage & lane order / double-count / malformed-summary resilience
    r6_perf_base, r6_cov_base = _valid_perf_and_cov_dicts()
    # Order independence (IBKR first vs Alpaca first)
    r6_rev_lanes = {
        k: r6_perf_base["per_lane"][k] for k in reversed(list(r6_perf_base["per_lane"]))
    }
    r6_rev_root = _mk_cov_root(
        "r6_rev_order", r6_cov_base, {**r6_perf_base, "per_lane": r6_rev_lanes}
    )
    assert (
        cockpit.build_cockpit_snapshot(
            data_root=r6_rev_root, repo_root=REPO_ROOT, now_utc=FIXED_NOW_UTC
        ).safety.protection_verified
        is True
    )
    # Missing ALPACA_PA2 / LIVE lane rejected
    r6_miss_pa2 = dict(r6_perf_base["per_lane"])
    r6_miss_pa2.pop("ALPACA_PA2")
    assert (
        cockpit.build_cockpit_snapshot(
            data_root=_mk_cov_root(
                "r6_miss_pa2", r6_cov_base, {**r6_perf_base, "per_lane": r6_miss_pa2}
            ),
            repo_root=REPO_ROOT,
            now_utc=FIXED_NOW_UTC,
        ).safety.protection_verified
        is False
    )
    r6_live_lane = _mk_cov_root(
        "r6_live_lane",
        r6_cov_base,
        {
            **r6_perf_base,
            "per_lane": {
                **r6_perf_base["per_lane"],
                "LIVE_BROKER": {"paper_only": False, "unprotected_shares_count": 0},
            },
        },
    )
    assert (
        cockpit.build_cockpit_snapshot(
            data_root=r6_live_lane, repo_root=REPO_ROOT, now_utc=FIXED_NOW_UTC
        ).safety.protection_verified
        is False
    )
    # Alpaca explicit=3 + sibling=3 sums to 3 (no double-count)
    r6_alp_3 = _mk_cov_root(
        "r6_alp_3",
        {**r6_cov_base, "unprotected_shares_count": 3, "all_shares_protected": False},
        {
            **r6_perf_base,
            "per_lane": {
                **r6_perf_base["per_lane"],
                "ALPACA_PA1": {
                    **r6_perf_base["per_lane"]["ALPACA_PA1"],
                    "unprotected_shares_count": 3,
                    "all_shares_protected": False,
                },
            },
        },
    )
    s_alp_3 = cockpit.build_cockpit_snapshot(
        data_root=r6_alp_3, repo_root=REPO_ROOT, now_utc=FIXED_NOW_UTC
    )
    assert s_alp_3.safety.unprotected_shares_count == 3
    # Malformed summary must NOT suppress sibling coverage adverse count
    r6_bad_sum_cov = _mk_cov_root(
        "r6_bad_sum_cov",
        {**r6_cov_base, "unprotected_shares_count": 4, "all_shares_protected": False},
        {**r6_perf_base, "summary": ["not-a-dict"]},
    )
    s_bad_sum_cov = cockpit.build_cockpit_snapshot(
        data_root=r6_bad_sum_cov, repo_root=REPO_ROOT, now_utc=FIXED_NOW_UTC
    )
    assert s_bad_sum_cov.safety.unprotected_shares_count == 4
    assert s_bad_sum_cov.safety.all_shares_protected is False
    # Bad sibling coverage fields (environment=LIVE, complete=False, unread, nonzero frac)
    for cov_lbl, bad_cov_ov in (
        ("env_live", {"environment": "LIVE"}),
        ("not_complete", {"complete": False}),
        ("unread_acct", {"accounts_not_read": ["ALPACA_PA2"]}),
        ("bad_frac", {"fractional_unprotected_qty": "0.25"}),
    ):
        rc = _mk_cov_root(f"r6_cov_{cov_lbl}", {**r6_cov_base, **bad_cov_ov}, r6_perf_base)
        sc = cockpit.build_cockpit_snapshot(
            data_root=rc, repo_root=REPO_ROOT, now_utc=FIXED_NOW_UTC
        )
        assert sc.safety.protection_verified is False, cov_lbl

    # 2. Post-alert timestamps (>9 digits, eval > generated_at, holdout, outcomes, dedup, redact)
    assert cockpit._parse_aware_utc_ns("2026-12-16T15:00:00.1234567890Z") is None
    assert cockpit._parse_aware_utc_ns("2026-12-16T15:00:00.123456789Z") is not None
    r6_days = sorted(cockpit._nyse_valid_days_set(2026, 2026))[:20]

    def _r6_rec(i: int, **ov: Any) -> dict[str, Any]:
        rec: dict[str, Any] = {
            "symbol": f"R6S{i:02d}",
            "track": cockpit.TRACK_1_TECHNICAL_SECTOR_MID_LARGE,
            "classification": "TRUE_EARLY_META_TREND",
            "side": "BUY",
            "entry_price": 100.0,
            "net_bps": 12.5,
            "r_multiple": 1.2,
            "forward_bars_evaluated": 1,
            "alert_ts_utc": f"{r6_days[i % 20].isoformat()}T15:00:00Z",
            "eval_ts_utc": f"{r6_days[i % 20].isoformat()}T15:30:00Z",
        }
        rec.update(ov)
        return rec

    r6_good_30 = [_r6_rec(i) for i in range(30)]
    p_eval_gt, _ = cockpit.build_post_alert_progress(
        _seal_post_alert_doc(
            {
                "generated_at_utc": f"{r6_days[19].isoformat()}T15:30:00Z",
                "records": r6_good_30[:29]
                + [_r6_rec(29, eval_ts_utc=f"{r6_days[19].isoformat()}T15:40:00Z")],
            }
        ),
        now_utc=FIXED_NOW_UTC,
    )
    assert p_eval_gt[0].mature_n == 29
    pg_pend, df_pend = cockpit.build_post_alert_progress(
        _seal_post_alert_doc(
            {
                "generated_at_utc": f"{r6_days[19].isoformat()}T15:30:00Z",
                "records": [
                    _r6_rec(
                        0,
                        symbol="PENDING1",
                        eval_ts_utc=f"{r6_days[19].isoformat()}T15:40:00Z",
                    )
                ],
            }
        ),
        now_utc=datetime(2026, 1, 30, 16, 0, tzinfo=UTC),
    )
    assert df_pend.height == 1
    assert pg_pend[0].pending_outcome == 1
    assert pg_pend[0].mature_n == 0
    pend_row = df_pend.to_dicts()[0]
    assert pend_row["classification"] == "PENDING_OUTCOME"
    assert pend_row["net_bps"] is None and pend_row["r_multiple"] is None
    p_hold, df_hold = cockpit.build_post_alert_progress(
        _seal_post_alert_doc(
            {
                "records": r6_good_30[:29]
                + [
                    _r6_rec(
                        29, alert_ts_utc="2026-10-07T15:00:00Z", eval_ts_utc="2026-10-07T15:30:00Z"
                    )
                ]
            }
        ),
        now_utc=FIXED_NOW_UTC,
    )
    assert df_hold.height == 0 and p_hold[0].promotion_gate_status == "INSUFFICIENT_SAMPLE"
    _r6_sip = {
        "forward_snapshots_file": {
            "present": True,
            "source": "alpaca_sip",
            "snapshots_loaded": 30,
            "raw_rows_seen": 30,
        }
    }
    for g_lbl, doc_ov in (
        (
            "pbo_hi",
            {
                "source_provenance": _r6_sip,
                "compounding_tuning_signals": {
                    "holdout_contaminated": False,
                    "cpcv_pbo": 0.55,
                    "optuna_ready": True,
                },
                "records": r6_good_30,
            },
        ),
        (
            "neg_bps",
            {
                "source_provenance": _r6_sip,
                "records": [_r6_rec(i, net_bps=-2.0) for i in range(30)],
            },
        ),
        (
            "no_side",
            {
                "source_provenance": _r6_sip,
                "records": [
                    {k: v for k, v in _r6_rec(i).items() if k != "side"} for i in range(30)
                ],
            },
        ),
    ):
        pg, _ = cockpit.build_post_alert_progress(
            _seal_post_alert_doc(doc_ov), now_utc=FIXED_NOW_UTC
        )
        assert pg[0].promotion_gate_status != "ELIGIBLE_FOR_AB_EVALUATION", g_lbl
    pg_dedup, df_dedup = cockpit.build_post_alert_progress(
        _seal_post_alert_doc(
            {
                "records": [
                    _r6_rec(
                        0,
                        symbol="DD1",
                        alert_id="DUP_AID_1",
                        entry_price="50.0",
                        stop_price="49.00",
                    ),
                    _r6_rec(
                        0,
                        symbol="DD1",
                        alert_id="DUP_AID_1",
                        entry_price="50.00",
                        stop_price="49.0",
                    ),
                    _r6_rec(
                        0,
                        symbol="DD1",
                        alert_id="DUP_AID_2",
                        entry_price="50.00",
                        stop_price="48.50",
                    ),
                ]
            }
        ),
        now_utc=FIXED_NOW_UTC,
    )
    assert pg_dedup[0].mature_n == 2 and df_dedup.height == 2
    assert cockpit._safe_symbol_validated("ALPACA_PA1") is None
    assert cockpit._safe_symbol_validated("DU123456") is None
    assert cockpit._safe_symbol_validated("NVDA") == "NVDA"

    # 3. R6 Pine adversarial mutations (switch/for MTF taint, 1T, const screener, vwap, display)
    r6_pine_muts = (
        (
            "switch_mtf_taint",
            canon_pine.replace(
                "bool raw_ign_long    = barstate.isconfirmed",
                "bool sw_sig = false\nswitch close > open\n"
                "    true => sw_sig := htf_agree_long\n"
                "bool raw_ign_long    = sw_sig and barstate.isconfirmed",
                1,
            ),
        ),
        (
            "for_array_mtf_taint",
            canon_pine.replace(
                "bool raw_ign_long    = barstate.isconfirmed",
                "var bool[] hist = array.new_bool()\nfor idx = 0 to 0\n"
                "    array.push(hist, htf_agree_long)\nbool arr_ok = array.get(hist, 0)\n"
                "bool raw_ign_long    = arr_ok and barstate.isconfirmed",
                1,
            ),
        ),
        (
            "cond_concat_1t",
            canon_pine.replace(
                (
                    'string ltf_delta = timeframe.isseconds ? "1S" : '
                    'timeframe.isintraday ? "1" : timeframe.isdaily ? "5" : "60"'
                ),
                'string ltf_delta = close > open ? ("1" + "T") : "5"',
                1,
            ),
        ),
        (
            "cond_unknown_var_tf",
            canon_pine.replace(
                "string eff_htf_tf  = timeframe.isticks ? safe_htf_tf : "
                "(timeframe.in_seconds(safe_htf_tf) >= timeframe.in_seconds(timeframe.period) "
                "? safe_htf_tf : timeframe.period)",
                'string u_tf = input.string("5")\nstring eff_htf_tf  = close > open ? u_tf : "5"',
                1,
            ),
        ),
        (
            "screener_const_one",
            canon_pine.replace(
                'plot(tv_rvol,             title="T0_TA14_RVOL_BURST",',
                'plot(1.0,                 title="T0_TA14_RVOL_BURST",',
                1,
            ),
        ),
        (
            "vwap_ta_alias_leak",
            canon_pine + "\nfloat v2 = ta.vwap(hlc3)\nplot(v2, title='VWAlias')\n",
        ),
        (
            "display_sub_all",
            canon_pine.replace(
                "display=display.data_window",
                "display=display.all - display.status_line",
                1,
            ),
        ),
        (
            "card_else_bypass",
            canon_pine.replace(
                "if barstate.islast and i_show_card",
                "if barstate.islast and i_show_card\n"
                "    f_row(card, 0, 'A', 'B', color.white, color.black, color.white)\n"
                "else\n"
                "    f_row(card, 0, 'LEAK', 'LEAK', color.white, color.black, color.white)",
                1,
            ),
        ),
    )
    for r6_lbl, r6_src in r6_pine_muts:
        assert r6_src != canon_pine, r6_lbl
        md6 = tmp_path / f"r6_pine_{r6_lbl}"
        (md6 / companion_rel).parent.mkdir(parents=True, exist_ok=True)
        (md6 / companion_rel).write_text(r6_src, encoding="utf-8")
        (md6 / "upstream-map.toml").write_text(canon_umap, encoding="utf-8")
        assert cockpit.load_pine_companion_summary(md6).passes_v2_contract is False, r6_lbl

    # 4. R6 Midpoint integer fill count, cost mismatch, 0-fill cost & '..' path guard
    base_r6_mid = {
        "total_events": 16,
        "track1_blocked_n": 4,
        "track2_evaluated_n": 12,
        "strict_through_filled_n": 6,
        "at_or_through_filled_n": 8,
        "strict_fill_rate_pct": 50.0,
        "at_or_through_fill_rate_pct": 66.67,
        "mean_effective_rt_cost_bps": 18.84,
    }
    assert (
        cockpit._parse_midpoint_shadow_json(
            {"schema_version": "tier0.w39-midpoint-passive-shadow.v1", "summary": base_r6_mid},
            "good.json",
        )
        is not None
    )
    for bad_r6_mid in (
        {k: v for k, v in base_r6_mid.items() if k != "strict_fill_rate_pct"}
        | {"strict_through_fill_rate": 0.715},
        {**base_r6_mid, "effective_rt_cost_bps": 22.00},
        {
            **base_r6_mid,
            "strict_through_filled_n": 0,
            "strict_fill_rate_pct": 0.0,
            "strict_filled_e0_mean_net_bps": 5.0,
        },
    ):
        assert (
            cockpit._parse_midpoint_shadow_json(
                {"schema_version": "tier0.w39-midpoint-passive-shadow.v1", "summary": bad_r6_mid},
                "bad.json",
            )
            is None
        )
    # Missing ancestor with '..' traversal fails closed before abspath
    with pytest.raises(ValueError):
        cockpit._open_pinned_dir_fd(tmp_path / "nonexistent_parent_xyz" / ".." / "manifests")


def _assert_w82_tv_upstream_catalog_fail_closed_with_explicit_repo_root(tmp_path: Path) -> None:
    """W81-OCR-COCKPIT-02: explicit repo_root fails closed on missing/invalid upstream-map.toml."""
    gated_libs = ("TradingView/ta", "TradingView/RelativeValue", "PineCoders/Time")

    # Case A (P2-4): repo_root=None MUST fail closed (never manufacture ADMITTED_ACTIVE)
    cat_default, diff_default = cockpit.build_tv_upstream_catalog_dfs(repo_root=None)
    pine_lib_statuses_default = {
        r["status"] for r in cat_default.to_dicts() if r["kind"] == "Pine v6 Library"
    }
    assert pine_lib_statuses_default == {"NOT_IN_UPSTREAM_MAP"}
    diff_default_by_lib = {r["library"]: r for r in diff_default.to_dicts()}
    for lib in gated_libs:
        assert diff_default_by_lib[lib]["migration_gate"] == "GATED_PENDING_UPSTREAM_MAP_BUMP"

    cat_unver, diff_unver = cockpit.build_tv_upstream_catalog_dfs(
        repo_root=None, companion_verified=False
    )
    assert {r["status"] for r in cat_unver.to_dicts() if r["kind"] == "Pine v6 Library"} == {
        "AUDIT_DRIFT"
    }
    for lib in gated_libs:
        row_u = next(r for r in diff_unver.to_dicts() if r["library"] == lib)
        assert row_u["migration_gate"] == "AUDIT_DRIFT"

    # Case B: explicit repo_root with missing upstream-map.toml fails closed
    missing_repo = tmp_path / "missing_umap"
    missing_repo.mkdir(parents=True)
    cat_missing, diff_missing = cockpit.build_tv_upstream_catalog_dfs(repo_root=missing_repo)
    for row in cat_missing.to_dicts():
        if row["kind"] == "Pine v6 Library":
            assert row["status"] == "NOT_IN_UPSTREAM_MAP"
        else:
            assert row["status"] != "NOT_IN_UPSTREAM_MAP"
    diff_missing_by_lib = {r["library"]: r for r in diff_missing.to_dicts()}
    for lib in gated_libs:
        assert diff_missing_by_lib[lib]["migration_gate"] == "GATED_PENDING_UPSTREAM_MAP_BUMP"
        assert diff_missing_by_lib[lib]["current_pin"] == "Not yet admitted"
    assert diff_missing_by_lib["TradingView/PineSeeds"]["migration_gate"] == "PERMANENTLY_REJECTED"

    # Case C: explicit repo_root with invalid/empty tradingview_active_admitted fails closed
    corrupt_repo = tmp_path / "corrupt_umap"
    corrupt_repo.mkdir(parents=True)
    (corrupt_repo / "upstream-map.toml").write_bytes(b"\xff\xfeinvalid")
    cat_corrupt, diff_corrupt = cockpit.build_tv_upstream_catalog_dfs(repo_root=corrupt_repo)
    assert {r["status"] for r in cat_corrupt.to_dicts() if r["kind"] == "Pine v6 Library"} == {
        "NOT_IN_UPSTREAM_MAP"
    }
    diff_corrupt_by_lib = {r["library"]: r for r in diff_corrupt.to_dicts()}
    for lib in gated_libs:
        assert diff_corrupt_by_lib[lib]["migration_gate"] == "GATED_PENDING_UPSTREAM_MAP_BUMP"

    # Case D: explicit repo_root with legacy TradingView/ta/10 pin only
    legacy_ta10_repo = tmp_path / "legacy_ta10"
    legacy_ta10_repo.mkdir(parents=True)
    (legacy_ta10_repo / "upstream-map.toml").write_text(
        '[official_upstream_org_audit]\ntradingview_active_admitted = ["TradingView/ta/10"]\n',
        encoding="utf-8",
    )
    cat_ta10, diff_ta10 = cockpit.build_tv_upstream_catalog_dfs(repo_root=legacy_ta10_repo)
    cat_ta10_by_comp = {r["component"]: r for r in cat_ta10.to_dicts()}
    assert cat_ta10_by_comp["TradingView/ta/14"]["status"] == "NOT_IN_UPSTREAM_MAP"
    diff_ta10_by_lib = {r["library"]: r for r in diff_ta10.to_dicts()}
    assert diff_ta10_by_lib["TradingView/ta"]["current_pin"] == "v10 (2025-04-24, 47 exports)"
    assert diff_ta10_by_lib["TradingView/ta"]["migration_gate"] == "GATED_PENDING_UPSTREAM_MAP_BUMP"
    assert diff_ta10_by_lib["TradingView/RelativeValue"]["current_pin"] == "Indirect via ta/10"

    # Case E (W85 ASTRA P2-1/P2-3): no contradictory "Admitted" copy on NOT_IN_UPSTREAM_MAP/gated,
    # and deeply nested / mixed-type TOML degrades cleanly without RecursionError.
    for row in cat_missing.to_dicts():
        if row["kind"] == "Pine v6 Library":
            assert "Admitted" not in row["notes"]
    for lib in gated_libs:
        assert "ADMITTED_ACTIVE" not in diff_missing_by_lib[lib]["target_upgrade"]
        assert "verified in #462" not in diff_missing_by_lib[lib]["verification_required"]
    deep_cat_repo = tmp_path / "deep_cat_umap"
    deep_cat_repo.mkdir(parents=True)
    (deep_cat_repo / "upstream-map.toml").write_text(
        "test = "
        + "[" * 1100
        + "0"
        + "]" * 1100
        + "\n"
        + '[official_upstream_org_audit]\ntradingview_active_admitted = ["TradingView/ta/14"]\n',
        encoding="utf-8",
    )
    cat_deep, _ = cockpit.build_tv_upstream_catalog_dfs(repo_root=deep_cat_repo)
    assert {r["status"] for r in cat_deep.to_dicts() if r["kind"] == "Pine v6 Library"} == {
        "NOT_IN_UPSTREAM_MAP"
    }
    mixed_cat_repo = tmp_path / "mixed_cat_umap"
    mixed_cat_repo.mkdir(parents=True)
    (mixed_cat_repo / "upstream-map.toml").write_text(
        '[official_upstream_org_audit]\ntradingview_active_admitted = ["TradingView/ta/14", 42]\n',
        encoding="utf-8",
    )
    cat_mixed, _ = cockpit.build_tv_upstream_catalog_dfs(repo_root=mixed_cat_repo)
    assert {r["status"] for r in cat_mixed.to_dicts() if r["kind"] == "Pine v6 Library"} == {
        "NOT_IN_UPSTREAM_MAP"
    }


def _assert_w82_retirement_scoreboard_per_metric_ceilings_and_dynamic_alert_delta() -> None:
    """W81-OCR-COCKPIT-03: scoreboard rows enforce passes_v2_contract, ceilings & dynamic ac %."""
    audited_surfaces = (
        "Pine v6 Companion LOC",
        "Runtime Plot Slots",
        "request.security* Calls",
        "alertcondition / alert()",
    )

    # P2-4: Default PineCompanionCockpitSummary fails closed & strict=True rejects bools
    default_sum = cockpit.PineCompanionCockpitSummary()
    assert default_sum.passes_v2_contract is False
    assert default_sum.loc == 0
    with pytest.raises(ValidationError):
        cockpit.PineCompanionCockpitSummary(request_calls=True)  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        cockpit.PineCompanionCockpitSummary(alertcondition_count=False)  # type: ignore[arg-type]

    # Nominal baseline
    nominal_rows = {
        r["surface"]: r
        for r in cockpit._build_upstream_retirement_scoreboard_rows(_nominal_pine_summary())
    }
    for surface in audited_surfaces:
        assert nominal_rows[surface]["status"] == "MERGED_462"
    assert nominal_rows["alertcondition / alert()"]["reduction_delta"] == "-93.75% / -100.00%"

    # Global contract drift flips all rows off verified statuses (P2-5)
    failed_rows = {
        r["surface"]: r
        for r in cockpit._build_upstream_retirement_scoreboard_rows(
            _nominal_pine_summary(passes_v2_contract=False)
        )
    }
    for surface in audited_surfaces:
        assert failed_rows[surface]["status"] == "AUDIT_DRIFT"
    assert failed_rows["Custom Indicator Blocks"]["status"] == "AUDIT_DRIFT"
    assert failed_rows["CDP :9223 Browser Hooks"]["status"] == "AUDIT_DRIFT"
    assert failed_rows["Rule-612 Risk Kernel"]["status"] == "AUDIT_DRIFT"

    # Per-metric ceiling violations & dynamic alertcondition reduction math (incl. overflow signs)
    drifted_metrics = _nominal_pine_summary(
        loc=150,
        plot_slots=17,
        request_calls=41,
        alertcondition_count=6,
        passes_v2_contract=True,
    )
    drifted_rows = {
        r["surface"]: r for r in cockpit._build_upstream_retirement_scoreboard_rows(drifted_metrics)
    }
    for surface in audited_surfaces:
        assert drifted_rows[surface]["status"] == "AUDIT_DRIFT"
    assert drifted_rows["Runtime Plot Slots"]["reduction_delta"] == "-125 (-88.03%)"
    assert drifted_rows["request.security* Calls"]["reduction_delta"] == "+5 (+13.89%)"
    assert drifted_rows["alertcondition / alert()"]["reduction_delta"] == "-87.50% / -100.00%"

    overflow_ac_rows = {
        r["surface"]: r
        for r in cockpit._build_upstream_retirement_scoreboard_rows(
            _nominal_pine_summary(alertcondition_count=60, passes_v2_contract=False)
        )
    }
    assert overflow_ac_rows["alertcondition / alert()"]["reduction_delta"] == "+25.00% / -100.00%"
    assert overflow_ac_rows["alertcondition / alert()"]["status"] == "AUDIT_DRIFT"

    # W85 ASTRA P2-2/P2-4: independent single-metric gating & ADR-0055 caps (slots<=16, req<=2)
    single_cases = [
        (_nominal_pine_summary(loc=150), "Pine v6 Companion LOC"),
        (
            _nominal_pine_summary(plot_slots=17, max_plot_slots=17),
            "Runtime Plot Slots",
        ),
        (_nominal_pine_summary(request_calls=3), "request.security* Calls"),
        (_nominal_pine_summary(alertcondition_count=4), "alertcondition / alert()"),
        (_nominal_pine_summary(raw_alert_calls=1), "alertcondition / alert()"),
        (_nominal_pine_summary(raw_alert_calls=None), "alertcondition / alert()"),
    ]
    for summary, drifted_surface in single_cases:
        rows = {
            r["surface"]: r for r in cockpit._build_upstream_retirement_scoreboard_rows(summary)
        }
        for surface in audited_surfaces:
            expected = "AUDIT_DRIFT" if surface == drifted_surface else "MERGED_462"
            assert rows[surface]["status"] == expected, f"{drifted_surface}: {surface} mismatch"

    # P2-5: Unverified summary NEVER fabricates W36A_PRUNED/ZERO_CDP/i_show_card=true/Z3_UNSAT
    unverified_rows = {
        r["surface"]: r
        for r in cockpit._build_upstream_retirement_scoreboard_rows(
            cockpit._unverified_pine_summary()
        )
    }
    assert (
        unverified_rows["Pine v6 Companion LOC"]["direct_upstream_target"]
        == "UNVERIFIED (audit failed)"
    )
    assert unverified_rows["Live TV Layout 3 (#462)"]["status"] == "AUDIT_DRIFT"
    assert "i_show_card=true" not in unverified_rows["Live TV Layout 3 (#462)"]["reduction_delta"]
    assert unverified_rows["Custom Indicator Blocks"]["status"] == "AUDIT_DRIFT"
    assert unverified_rows["CDP :9223 Browser Hooks"]["status"] == "AUDIT_DRIFT"
    assert unverified_rows["Rule-612 Risk Kernel"]["status"] == "AUDIT_DRIFT"

    # show_card_default_false=False flips Layout 3 row off STATIC_CONTRACT_OK
    card_on_rows = {
        r["surface"]: r
        for r in cockpit._build_upstream_retirement_scoreboard_rows(
            _nominal_pine_summary(show_card_default_false=False)
        )
    }
    assert card_on_rows["Live TV Layout 3 (#462)"]["status"] == "AUDIT_DRIFT"
    assert nominal_rows["Live TV Layout 3 (#462)"]["status"] == "STATIC_CONTRACT_OK"

    # W86 P2.1: direct API exposure enforces exact ta/14 pin, pane>=65%, subpanes<=1, and
    # omitted pine_companion fails closed instead of manufacturing green.
    for bad_sum, bad_surface in (
        (
            _nominal_pine_summary(admitted_ta_pin="TradingView/ta/10"),
            "Pine v6 Companion LOC",
        ),
        (_nominal_pine_summary(admitted_ta_pin=""), "Pine v6 Companion LOC"),
        (
            _nominal_pine_summary(min_price_pane_height_pct=64),
            "Live TV Layout 3 (#462)",
        ),
        (_nominal_pine_summary(max_lower_subpanes=2), "Live TV Layout 3 (#462)"),
    ):
        brows = {
            r["surface"]: r for r in cockpit._build_upstream_retirement_scoreboard_rows(bad_sum)
        }
        assert brows[bad_surface]["status"] == "AUDIT_DRIFT"

    _, omitted_board_df = cockpit.build_midpoint_shadow_and_upstream_dfs(
        cockpit.build_midpoint_shadow_status(None),
        pine_companion=None,
    )
    omitted_rows = {r["surface"]: r for r in omitted_board_df.to_dicts()}
    assert omitted_rows["Pine v6 Companion LOC"]["status"] == "AUDIT_DRIFT"
    assert omitted_rows["Live TV Layout 3 (#462)"]["status"] == "AUDIT_DRIFT"


def _assert_round7_p1_p2_remediations_and_fail_closed_invariants(tmp_path: Path) -> None:
    """Exhaustive Round 7 regression controls covering all 22 P1 and 6 P2 findings."""
    companion_rel = Path("pine/pure_upstream/tier0_pure_upstream_sota_24x5.pine")
    canon_pine = (REPO_ROOT / companion_rel).read_text(encoding="utf-8")
    canon_umap = (REPO_ROOT / "upstream-map.toml").read_text(encoding="utf-8")

    def _mk_r7_root(
        tag: str,
        cov_doc: dict[str, Any] | None,
        perf_doc: dict[str, Any] | None,
        *,
        with_sidecars: bool = True,
    ) -> Path:
        root = tmp_path / tag
        manifests = root / "manifests"
        manifests.mkdir(parents=True, exist_ok=True)
        if cov_doc is not None:
            cf = _write_json(manifests / "lossless_coverage_manifest.json", cov_doc)
            if with_sidecars:
                ch = hashlib.sha256(cf.read_bytes()).hexdigest()
                cf.with_name(f"{cf.name}.sha256").write_text(f"{ch}  {cf.name}\n", encoding="utf-8")
        if perf_doc is not None:
            pdoc = dict(perf_doc)
            if "payload_sha256" not in pdoc:
                pdoc["payload_sha256"] = cockpit._compute_perf_payload_sha256(pdoc)
            pf = _write_json(manifests / "paper_farm_live_performance_manifest.json", pdoc)
            if with_sidecars:
                ph = hashlib.sha256(pf.read_bytes()).hexdigest()
                pf.with_name(f"{pf.name}.sha256").write_text(f"{ph}  {pf.name}\n", encoding="utf-8")
        return root

    base_perf, base_cov = _valid_perf_and_cov_dicts()

    # P1-01 / P1-02: Missing worker_verified or all_shares_protected fails closed even when 0
    for lbl, ov_perf, ov_cov in (
        (
            "ibkr_missing_worker_verified",
            {
                "per_lane": {
                    **base_perf["per_lane"],
                    "IBKR_DU_4002": {
                        k: v
                        for k, v in base_perf["per_lane"]["IBKR_DU_4002"].items()
                        if k != "worker_verified"
                    },
                }
            },
            {},
        ),
        (
            "ibkr_missing_status_present",
            {
                "per_lane": {
                    **base_perf["per_lane"],
                    "IBKR_DU_4002": {
                        k: v
                        for k, v in base_perf["per_lane"]["IBKR_DU_4002"].items()
                        if k != "status_present"
                    },
                }
            },
            {},
        ),
        (
            "cov_missing_all_prot",
            {},
            {k: v for k, v in base_cov.items() if k != "all_shares_protected"},
        ),
        (
            "cov_pos_gt_native",
            {},
            {"position_shares_total": 10, "natively_protected_shares": 9},
        ),
        (
            "cov_native_gt_pos",
            {},
            {"position_shares_total": 10, "natively_protected_shares": 11},
        ),
    ):
        cov_bad_d = ov_cov if "schema_version" in ov_cov else {**base_cov, **ov_cov}
        r_bad = _mk_r7_root(f"r7_{lbl}", cov_bad_d, {**base_perf, **ov_perf})
        s_bad = cockpit.build_cockpit_snapshot(
            data_root=r_bad, repo_root=REPO_ROOT, now_utc=FIXED_NOW_UTC
        )
        assert s_bad.safety.protection_verified is False, lbl
        assert s_bad.safety.all_shares_protected is False, lbl

    # P1-03 / P1-04: Cross-artifact timestamp drift >30s fails closed + expiry bound populated
    r_valid = _mk_r7_root("r7_valid", base_cov, base_perf)
    s_valid = cockpit.build_cockpit_snapshot(
        data_root=r_valid, repo_root=REPO_ROOT, now_utc=FIXED_NOW_UTC
    )
    assert s_valid.safety.protection_verified is True
    assert s_valid.safety.all_shares_protected is True
    assert s_valid.safety.protection_expires_at_utc is not None
    sb_rows = {r["surface"]: r for r in s_valid.upstream_retirement_scoreboard_df.to_dicts()}
    assert (
        sb_rows["CDP :9223 Browser Hooks"]["direct_upstream_target"]
        == "0 static CDP tokens in Pine (runtime not probed)"
    )
    marimo_txt = MARIMO_APP.read_text(encoding="utf-8")
    assert "coverage>=0.60" in marimo_txt and "DSR>=0.95" in marimo_txt

    r_skew = _mk_r7_root(
        "r7_skew_31s",
        {**base_cov, "generated_at_utc": (FIXED_NOW_UTC - timedelta(seconds=1)).isoformat()},
        {**base_perf, "generated_at_utc": (FIXED_NOW_UTC - timedelta(seconds=31)).isoformat()},
    )
    s_skew = cockpit.build_cockpit_snapshot(
        data_root=r_skew, repo_root=REPO_ROOT, now_utc=FIXED_NOW_UTC
    )
    assert s_skew.safety.protection_verified is False
    assert s_skew.safety.all_shares_protected is False

    # P1-21: Sidecar trailing junk / mismatched filename fails closed
    r_bad_sc = _mk_r7_root("r7_bad_sc", base_cov, base_perf, with_sidecars=False)
    pf_sc = r_bad_sc / "manifests" / "paper_farm_live_performance_manifest.json"
    cf_sc = r_bad_sc / "manifests" / "lossless_coverage_manifest.json"
    cf_sc.with_name(f"{cf_sc.name}.sha256").write_text(
        f"{hashlib.sha256(cf_sc.read_bytes()).hexdigest()}  {cf_sc.name}\n", encoding="utf-8"
    )
    pf_sc.with_name(f"{pf_sc.name}.sha256").write_text(
        f"{hashlib.sha256(pf_sc.read_bytes()).hexdigest()}  wrong_name.json\n", encoding="utf-8"
    )
    s_bad_sc = cockpit.build_cockpit_snapshot(
        data_root=r_bad_sc, repo_root=REPO_ROOT, now_utc=FIXED_NOW_UTC
    )
    assert s_bad_sc.safety.protection_verified is False

    # P1-05: Synthetic source stays PAPER_SHADOW_ONLY even with DSR; real SIP + DSR>=0.95 clears
    r7_days = sorted(cockpit._nyse_valid_days_set(2026, 2026))[:20]

    def _mk_20d_rec(i: int, **ov: Any) -> dict[str, Any]:
        rec: dict[str, Any] = {
            "symbol": f"R7T{i:02d}",
            "track": cockpit.TRACK_1_TECHNICAL_SECTOR_MID_LARGE,
            "classification": "TRUE_EARLY_META_TREND",
            "side": "BUY",
            "entry_price": 100.0,
            "net_bps": 12.5,
            "r_multiple": 1.2,
            "forward_bars_evaluated": 1,
            "alert_ts_utc": f"{r7_days[i % 20].isoformat()}T15:00:00Z",
            "eval_ts_utc": f"{r7_days[i % 20].isoformat()}T15:30:00Z",
        }
        rec.update(ov)
        return rec

    recs_30 = [_mk_20d_rec(i) for i in range(30)]
    doc_syn = _seal_post_alert_doc(
        {
            "source_provenance": {
                "forward_snapshots_file": {"present": True, "source": "synthetic"}
            },
            "compounding_tuning_signals": {
                "holdout_contaminated": False,
                "cpcv_pbo": 0.20,
                "optuna_ready": True,
                "oos_dsr": 0.99,
            },
            "records": recs_30,
        }
    )
    p_syn, _ = cockpit.build_post_alert_progress(doc_syn, now_utc=FIXED_NOW_UTC)
    assert p_syn[0].real_sip_verified is False
    assert p_syn[0].promotion_gate_status == "INSUFFICIENT_SAMPLE"
    assert p_syn[0].promotion_clearance_status == "PAPER_SHADOW_ONLY"

    doc_sip_nodsr = _seal_post_alert_doc(
        {
            "source_provenance": {
                "forward_snapshots_file": {
                    "present": True,
                    "source": "alpaca_sip",
                    "snapshots_loaded": 30,
                    "raw_rows_seen": 30,
                }
            },
            "compounding_tuning_signals": {
                "holdout_contaminated": False,
                "cpcv_pbo": 0.20,
                "optuna_ready": True,
            },
            "records": recs_30,
        }
    )
    p_nodsr, _ = cockpit.build_post_alert_progress(doc_sip_nodsr, now_utc=FIXED_NOW_UTC)
    assert p_nodsr[0].real_sip_verified is True
    assert p_nodsr[0].promotion_gate_status == "ELIGIBLE_FOR_AB_EVALUATION"
    assert p_nodsr[0].promotion_clearance_status == "PAPER_SHADOW_ONLY"

    doc_sip_dsr = _seal_post_alert_doc(
        {
            "source_provenance": {
                "forward_snapshots_file": {
                    "present": True,
                    "source": "alpaca_sip",
                    "snapshots_loaded": 30,
                    "raw_rows_seen": 30,
                }
            },
            "compounding_tuning_signals": {
                "holdout_contaminated": False,
                "cpcv_pbo": 0.20,
                "optuna_ready": True,
                "oos_dsr": 0.96,
            },
            "records": recs_30,
        }
    )
    p_clear, _ = cockpit.build_post_alert_progress(doc_sip_dsr, now_utc=FIXED_NOW_UTC)
    assert p_clear[0].real_sip_verified is True
    assert p_clear[0].dsr_value == pytest.approx(0.96)
    assert p_clear[0].promotion_clearance_status == "PAPER_PROMOTION_ELIGIBLE"

    # P1-06 / P1-08: SUB60 stays in denominator as PENDING_OUTCOME; missing/conflicting side dropped
    p_sub60, df_sub60 = cockpit.build_post_alert_progress(
        _seal_post_alert_doc(
            {
                "records": [
                    _mk_20d_rec(
                        0,
                        symbol="SUB59",
                        eval_ts_utc=f"{r7_days[0].isoformat()}T15:00:59Z",
                    ),
                    _mk_20d_rec(1, symbol="CONFL", side="BUY", raw_side="SELL"),
                    {k: v for k, v in _mk_20d_rec(2, symbol="NOSIDE").items() if k != "side"},
                ]
            }
        ),
        now_utc=FIXED_NOW_UTC,
    )
    assert set(df_sub60["symbol"].to_list()) == {"SUB59", "CONFL", "NOSIDE"}
    assert p_sub60[0].pending_outcome == 3
    assert p_sub60[0].mature_n == 0
    for row_s in df_sub60.to_dicts():
        assert row_s["classification"] == "PENDING_OUTCOME"
        assert row_s["net_bps"] is None and row_s["r_multiple"] is None

    # P1-07 & P2-05: Isolated Optuna naive timestamp vs isolated DuckDB verdicts=false
    opt_root = _mk_r7_root("r7_optuna_bad", base_cov, base_perf)
    _write_json(
        opt_root / "manifests" / "w28_optuna_e2e_summary.json",
        {
            "prewall_bad_study": {
                "generated_at_utc": "2026-12-16T22:00:00",
                "holdout_contaminated": False,
                "mode": "prewall_pit",
                "verdict": "ACCEPTED",
                "n_folds": 3,
                "falsification": {"passed": True},
            }
        },
    )
    s_opt = cockpit.build_cockpit_snapshot(
        data_root=opt_root, repo_root=REPO_ROOT, now_utc=FIXED_NOW_UTC
    )
    assert s_opt.optuna_cpcv_df["falsification_passed"].to_list() == [False]
    assert s_opt.optuna_cpcv_df["folds"].to_list() == [3]
    assert s_opt.optuna_cpcv_df["verdict"].to_list() != ["COMPLETED"]
    sim_bad_root = _mk_r7_root("r7_sim_bad_verdict", base_cov, base_perf)
    sim_bad = sim_bad_root / "manifests" / "paper_farm_ui" / "sim_prewall_audit.duckdb"
    sim_bad.parent.mkdir(parents=True, exist_ok=True)
    with duckdb.connect(str(sim_bad)) as conn:
        conn.execute("CREATE TABLE cpcv_folds (id INT)")
        conn.execute("INSERT INTO cpcv_folds VALUES (1), (2)")
        conn.execute("CREATE TABLE six_gate_verdicts (id INT, passed BOOLEAN)")
        conn.execute("INSERT INTO six_gate_verdicts VALUES (1, true), (2, false)")
    s_sim_bad = cockpit.build_cockpit_snapshot(
        data_root=sim_bad_root, repo_root=REPO_ROOT, now_utc=FIXED_NOW_UTC
    )
    assert s_sim_bad.optuna_cpcv_df["falsification_passed"].to_list() == [False]
    sim_id_only = (
        tmp_path / "r7_sim_id_only" / "manifests" / "paper_farm_ui" / "sim_prewall_audit.duckdb"
    )
    sim_id_only.parent.mkdir(parents=True, exist_ok=True)
    with duckdb.connect(str(sim_id_only)) as conn:
        conn.execute("CREATE TABLE cpcv_folds (id INT)")
        conn.execute("INSERT INTO cpcv_folds VALUES (1), (2), (3)")
        conn.execute("CREATE TABLE six_gate_verdicts (id INT)")
        conn.execute("INSERT INTO six_gate_verdicts VALUES (1)")
    s_id = cockpit.build_cockpit_snapshot(
        data_root=tmp_path / "r7_sim_id_only", repo_root=REPO_ROOT, now_utc=FIXED_NOW_UTC
    )
    assert s_id.optuna_cpcv_df["falsification_passed"].to_list() == [False]

    # -----------------------------------------------------------------------
    # Round 8 P1-01..P1-20 & P2-01..P2-07 targeted regressions (0 new node IDs)
    # -----------------------------------------------------------------------
    # R8 P1-01: real_sip_verified rejects present=False/iex/replay/0 snapshots
    for sip_bad in (
        {"forward_snapshots_file": {"present": False, "path": "iex.jsonl", "source": "iex"}},
        {"forward_snapshots_file": {"present": True, "source": "replay"}},
        {
            "forward_snapshots_file": {
                "present": True,
                "source": "alpaca_sip",
                "snapshots_loaded": 0,
            }
        },
    ):
        assert (
            cockpit._manifest_has_real_sip_provenance(
                {"grading_mode": "LIVE_RECORD_SHADOW", "source_provenance": sip_bad}
            )
            is False
        )

    # R8 P1-02 / P1-03: DSR=0 no global fallback, dual-track isolated DSR, global PBO/refusal blocks
    dsr_zero_doc = _seal_post_alert_doc(
        {
            "source_provenance": {
                "forward_snapshots_file": {
                    "present": True,
                    "source": "alpaca_sip",
                    "snapshots_loaded": 30,
                    "raw_rows_seen": 30,
                }
            },
            "compounding_tuning_signals": {
                "holdout_contaminated": False,
                "cpcv_pbo": 0.20,
                "optuna_ready": True,
                "oos_dsr": 0,
                "dsr": 0.96,
            },
            "records": recs_30,
        }
    )
    assert (
        cockpit.build_post_alert_progress(dsr_zero_doc, now_utc=FIXED_NOW_UTC)[0][
            0
        ].promotion_clearance_status
        == "PAPER_SHADOW_ONLY"
    )
    contradict_pbo_doc = _seal_post_alert_doc(
        {
            "source_provenance": {
                "forward_snapshots_file": {
                    "present": True,
                    "source": "alpaca_sip",
                    "snapshots_loaded": 30,
                    "raw_rows_seen": 30,
                }
            },
            "compounding_tuning_signals": {
                "holdout_contaminated": False,
                "cpcv_pbo": 0.95,
                "optuna_ready": True,
                "by_track_signals": {
                    cockpit.TRACK_1_TECHNICAL_SECTOR_MID_LARGE: {
                        "cpcv_pbo": 0.20,
                        "optuna_ready": True,
                        "oos_dsr": 0.97,
                    }
                },
            },
            "records": recs_30,
        }
    )
    assert (
        cockpit.build_post_alert_progress(contradict_pbo_doc, now_utc=FIXED_NOW_UTC)[0][
            0
        ].promotion_gate_status
        == "INSUFFICIENT_SAMPLE"
    )

    # R8 P1-04 / P1-05 / P1-06 / P1-07 / P2-03 / P2-04
    hol_epoch_doc = _seal_post_alert_doc(
        {
            "source_provenance": {
                "forward_snapshots_file": {
                    "present": True,
                    "source": "alpaca_sip",
                    "snapshots_loaded": 30,
                    "raw_rows_seen": 30,
                }
            },
            "compounding_tuning_signals": {
                "holdout_contaminated": False,
                "cpcv_pbo": 0.2,
                "optuna_ready": True,
                "oos_dsr": 0.98,
            },
            "records": recs_30 + [{**_mk_20d_rec(99, symbol="EPCH"), "bar_ts_utc": 1791374400000}],
        }
    )
    assert (
        cockpit.build_post_alert_progress(hol_epoch_doc, now_utc=FIXED_NOW_UTC)[0][
            0
        ].promotion_gate_status
        == "INSUFFICIENT_SAMPLE"
    )
    cov_bad_sig = recs_30 + [
        {**_mk_20d_rec(i, symbol=f"BS{i:02d}"), "signal_ts_utc": "not-a-ts"} for i in range(21)
    ]
    p_cov_bad, _ = cockpit.build_post_alert_progress(
        _seal_post_alert_doc(
            {
                "source_provenance": {
                    "forward_snapshots_file": {
                        "present": True,
                        "source": "alpaca_sip",
                        "snapshots_loaded": 30,
                    }
                },
                "compounding_tuning_signals": {
                    "holdout_contaminated": False,
                    "cpcv_pbo": 0.20,
                    "optuna_ready": True,
                    "oos_dsr": 0.98,
                },
                "records": cov_bad_sig,
            }
        ),
        now_utc=FIXED_NOW_UTC,
    )
    assert (
        p_cov_bad[0].total_alerts == 51
        and p_cov_bad[0].promotion_gate_status == "INSUFFICIENT_SAMPLE"
    )
    dup_aid_recs = [_mk_20d_rec(i) for i in range(20)] + [
        {**_mk_20d_rec(i), "alert_id": f"dup-{i}"} for i in range(10)
    ]
    assert (
        cockpit.build_post_alert_progress(
            _seal_post_alert_doc({"records": dup_aid_recs}), now_utc=FIXED_NOW_UTC
        )[0][0].mature_n
        == 20
    )
    bad_cls_rec = _mk_20d_rec(0, symbol="NEGR", r_multiple=-0.2, net_bps=5.0)
    assert (
        cockpit.build_post_alert_progress(
            _seal_post_alert_doc({"records": [bad_cls_rec]}), now_utc=FIXED_NOW_UTC
        )[0][0].mature_n
        == 0
    )
    ext_win_doc = _seal_post_alert_doc(
        {
            "compounding_tuning_signals": {
                "holdout_contaminated": False,
                "min_optuna_sample_size": 40,
                "min_nyse_sessions": 25,
            },
            "records": [
                {**_mk_20d_rec(i), "classification": "EXTENDED_ENTRY_WINNER"} for i in range(30)
            ],
        }
    )
    p_ew = cockpit.build_post_alert_progress(ext_win_doc, now_utc=FIXED_NOW_UTC)[0][0]
    assert (
        p_ew.extended_entry_winner == 30
        and p_ew.mature_target == 40
        and p_ew.mature_progress_pct == 75.0
    )

    # R8/R9 protection: row sum from passing baseline (perf=None, aggregate=0), multi-broker sum
    _, r8_row_cov = _valid_perf_and_cov_dicts(
        extra_cov={
            "share_protection_table": [
                {"symbol": "A", "unprotected_shares_count": 3, "all_shares_protected": False},
                {"symbol": "B", "unprotected_shares_count": 5, "all_shares_protected": False},
            ],
        }
    )
    s_multi = cockpit.build_cockpit_snapshot(
        data_root=_mk_r7_root("r8_multi", r8_row_cov, None),
        repo_root=REPO_ROOT,
        now_utc=FIXED_NOW_UTC,
    )
    assert s_multi.safety.unprotected_shares_count == 8
    assert s_multi.safety.protection_verified is False
    r9_mb_perf, r9_mb_cov = _valid_perf_and_cov_dicts(
        ibkr_unprotected=4,
        extra_cov={
            "share_protection_table": [
                {"symbol": "A", "unprotected_shares_count": 8, "all_shares_protected": False}
            ]
        },
    )
    s_mb = cockpit.build_cockpit_snapshot(
        data_root=_mk_r7_root("r9_mb", r9_mb_cov, r9_mb_perf),
        repo_root=REPO_ROOT,
        now_utc=FIXED_NOW_UTC,
    )
    assert s_mb.safety.unprotected_shares_count == 12
    # Real IBKR flat producer output omits all_shares_protected & emits open_positions=[]
    ibkr_flat_perf, ibkr_flat_cov = _valid_perf_and_cov_dicts()
    ibkr_flat_perf["per_lane"]["IBKR_DU_4002"].pop("all_shares_protected")
    ibkr_flat_perf["per_lane"]["IBKR_DU_4002"]["open_positions"] = []
    ibkr_flat_perf["per_lane"]["IBKR_DU_4002"]["native_covered_shares"] = 0
    s_flat = cockpit.build_cockpit_snapshot(
        data_root=_mk_r7_root("r8_flat", ibkr_flat_cov, ibkr_flat_perf),
        repo_root=REPO_ROOT,
        now_utc=FIXED_NOW_UTC,
    )
    assert s_flat.safety.protection_verified is True and s_flat.safety.all_shares_protected is True
    ibkr_bad_cnt = _valid_perf_and_cov_dicts()[0]
    ibkr_bad_cnt["per_lane"]["IBKR_DU_4002"]["open_positions"] = []
    ibkr_bad_cnt["per_lane"]["IBKR_DU_4002"]["open_positions_count"] = 1
    assert (
        cockpit.build_cockpit_snapshot(
            data_root=_mk_r7_root("r9_bad_cnt", ibkr_flat_cov, ibkr_bad_cnt),
            repo_root=REPO_ROOT,
            now_utc=FIXED_NOW_UTC,
        ).safety.protection_verified
        is False
    )
    # Expiry capped at 5s coverage TTL
    exp_cov = {
        **ibkr_flat_cov,
        "generated_at_utc": (FIXED_NOW_UTC - timedelta(seconds=4)).isoformat(),
    }
    s_exp = cockpit.build_cockpit_snapshot(
        data_root=_mk_r7_root("r8_exp", exp_cov, ibkr_flat_perf),
        repo_root=REPO_ROOT,
        now_utc=FIXED_NOW_UTC,
    )
    assert s_exp.safety.protection_verified is True
    assert (
        s_exp.safety.protection_expires_at_utc == (FIXED_NOW_UTC + timedelta(seconds=1)).isoformat()
    )

    # R8 P1-13..P1-18 & P2-05: Pine bypass counterexamples all rejected
    for p_lbl, p_mut in (
        (
            "p1_13_cmp_cont",
            canon_pine.replace(
                "barstate.isconfirmed and vwap_ready",
                "barstate.isconfirmed\n    == false and vwap_ready",
                1,
            ),
        ),
        (
            "p1_15_self_cancel",
            canon_pine.replace('title="T0_TA14_RVOL_BURST"', 'title="T0_TA14_RVOL_BURST"').replace(
                "plot(tv_rvol,", "plot((tv_rvol) - (tv_rvol),", 1
            ),
        ),
        (
            "p1_16_rvd_concat",
            canon_pine.replace(
                'requestVolumeDelta(ltf_delta, "1D")', 'requestVolumeDelta(ltf_delta, "1"+"T")', 1
            ),
        ),
        (
            "p1_17_or_true",
            canon_pine.replace(
                '"Plot Companion VWAP Overlay (Off when paired with STD;VWAP)", group=grp_up)',
                (
                    '"Plot Companion VWAP Overlay (Off when paired with STD;VWAP)", '
                    "group=grp_up) or true"
                ),
                1,
            ),
        ),
        (
            "p1_18_swap_series",
            canon_pine.replace("plotshape(early_ign_long,", "plotshape(__TMP_SHORT__,", 1)
            .replace("plotshape(early_ign_short,", "plotshape(early_ign_long,", 1)
            .replace("plotshape(__TMP_SHORT__,", "plotshape(early_ign_short,", 1),
        ),
        (
            "p1_18_neg_offset",
            canon_pine.replace(
                "plotshape(early_ign_long,", "plotshape(early_ign_long, offset=-5,", 1
            ),
        ),
    ):
        assert p_mut != canon_pine, p_lbl
        md8 = tmp_path / f"r8_{p_lbl}"
        (md8 / companion_rel).parent.mkdir(parents=True, exist_ok=True)
        (md8 / companion_rel).write_text(p_mut, encoding="utf-8")
        (md8 / "upstream-map.toml").write_text(canon_umap, encoding="utf-8")
        pine_sum8 = cockpit.load_pine_companion_summary(md8)
        assert pine_sum8.passes_v2_contract is False, p_lbl

    # R8 P1-19 / P1-20 / P2-06: DuckDB verdict_archive, non-numeric Optuna folds, NULL midpoint
    arch_db = tmp_path / "r8_arch" / "manifests" / "paper_farm_ui" / "sim_prewall_audit.duckdb"
    arch_db.parent.mkdir(parents=True, exist_ok=True)
    with duckdb.connect(str(arch_db)) as conn:
        conn.execute("CREATE TABLE verdict_archive (status VARCHAR)")
        conn.execute("INSERT INTO verdict_archive VALUES ('OK')")
    s_arch = cockpit.build_cockpit_snapshot(
        data_root=tmp_path / "r8_arch", repo_root=REPO_ROOT, now_utc=FIXED_NOW_UTC
    )
    assert s_arch.optuna_cpcv_df["falsification_passed"].to_list() == [False]
    df_bad_nf = cockpit.build_optuna_cpcv_df(
        {"s1": {"verdict": "ACCEPTED", "n_folds": "bad", "falsification": {"passed": True}}},
        {"present": False},
        now_utc=FIXED_NOW_UTC,
    )
    assert df_bad_nf["falsification_passed"].to_list() == [False]
    mid_null_db = tmp_path / "r8_mid_null" / "manifests" / "w39_midpoint_passive_shadow.duckdb"
    mid_null_db.parent.mkdir(parents=True, exist_ok=True)
    with duckdb.connect(str(mid_null_db)) as conn:
        conn.execute(
            "CREATE TABLE w39_midpoint_passive_shadow_telemetry "
            "(status VARCHAR, strict_through_filled BOOLEAN, "
            "at_or_through_filled BOOLEAN, effective_rt_cost_bps DOUBLE)"
        )
        conn.execute(
            "INSERT INTO w39_midpoint_passive_shadow_telemetry VALUES "
            "('TRACK2_SHADOW_EVALUATED', NULL, NULL, 10.0)"
        )
    assert cockpit._read_midpoint_shadow_duckdb(mid_null_db)[0] is None
    cdp_rows = {
        r["surface"]: r
        for r in cockpit._build_upstream_retirement_scoreboard_rows(
            _nominal_pine_summary(cdp_token_count=1)
        )
    }
    assert cdp_rows["CDP :9223 Browser Hooks"]["status"] == "AUDIT_DRIFT"
    cb_rows = {
        r["surface"]: r
        for r in cockpit._build_upstream_retirement_scoreboard_rows(
            _nominal_pine_summary(custom_block_count=1)
        )
    }
    assert cb_rows["Custom Indicator Blocks"]["status"] == "AUDIT_DRIFT"

    # R9 P1-01..P1-20 & P2-01..P2-03 additional targeted assertions
    _, r9_whole_cov = _valid_perf_and_cov_dicts(
        extra_cov={
            "share_protection_table": [
                {
                    "symbol": "AAPL",
                    "whole_shares": 10,
                    "natively_protected_shares": 1,
                    "unprotected_shares_count": 0,
                    "all_shares_protected": True,
                }
            ],
            "position_shares_total": 10,
            "natively_protected_shares": 10,
        }
    )
    assert (
        cockpit.build_cockpit_snapshot(
            data_root=_mk_r7_root("r9_whole", r9_whole_cov, base_perf),
            repo_root=REPO_ROOT,
            now_utc=FIXED_NOW_UTC,
        ).safety.protection_verified
        is False
    )
    # R9 P1-06 real monitor forward_snapshots_file without `source` key passes
    mon_fwd_doc = _seal_post_alert_doc(
        {
            "source_provenance": {
                "forward_snapshots_file": {
                    "present": True,
                    "path": "/data/fwd_sip.jsonl",
                    "sha256": "a" * 64,
                    "raw_rows_seen": 30,
                    "snapshots_loaded": 30,
                }
            },
            "records": recs_30,
        }
    )
    assert cockpit._manifest_has_real_sip_provenance(mon_fwd_doc) is True
    bad_iex_fwd = _seal_post_alert_doc(
        {
            "source_provenance": {
                "forward_snapshots_file": {
                    "present": True,
                    "source": "alpaca_sip",
                    "feed": "iex",
                    "snapshots_loaded": 30,
                }
            },
            "records": recs_30,
        }
    )
    assert cockpit._manifest_has_real_sip_provenance(bad_iex_fwd) is False
    # R9 P1-09/10/11/12/P2-01: bar>eval, 1e2 dedup, Z==+00:00 conflict, mae_r<-0.75
    r9_bar_gt_eval = [
        {**_mk_20d_rec(i), "bar_ts_utc": f"{r7_days[i % 20].isoformat()}T15:30:00.000000001Z"}
        if i == 0
        else _mk_20d_rec(i)
        for i in range(30)
    ]
    assert (
        cockpit.build_post_alert_progress(
            _seal_post_alert_doc({"records": r9_bar_gt_eval}), now_utc=FIXED_NOW_UTC
        )[0][0].mature_n
        == 29
    )
    r9_1e2 = [_mk_20d_rec(i) for i in range(29)] + [{**_mk_20d_rec(0), "entry_price": "1e2"}]
    assert (
        cockpit.build_post_alert_progress(
            _seal_post_alert_doc({"records": r9_1e2}), now_utc=FIXED_NOW_UTC
        )[0][0].mature_n
        == 29
    )
    r9_tz_eq = [
        {**_mk_20d_rec(0)},
        {**_mk_20d_rec(0), "eval_ts_utc": f"{r7_days[0].isoformat()}T15:30:00+00:00"},
    ]
    assert (
        cockpit.build_post_alert_progress(
            _seal_post_alert_doc({"records": r9_tz_eq}), now_utc=FIXED_NOW_UTC
        )[0][0].mature_n
        == 1
    )
    r9_mae_bad = _mk_20d_rec(0, mae_r=-2.0)
    assert (
        cockpit.build_post_alert_progress(
            _seal_post_alert_doc({"records": [r9_mae_bad]}), now_utc=FIXED_NOW_UTC
        )[0][0].mature_n
        == 0
    )
    # R9 P1-13..18 & P2-02: pine leaks & Optuna Int64 overflow
    for r9_plbl, r9_pmut in (
        (
            "p1_13_if_gt",
            canon_pine.replace(
                "bool raw_ign_long",
                "bool leak_htf = false\nif close\n    > htf_rating\n"
                "    leak_htf := true\nbool raw_ign_long",
                1,
            ).replace(
                "barstate.isconfirmed and vwap_ready",
                "barstate.isconfirmed and leak_htf and vwap_ready",
                1,
            ),
        ),
        (
            "p1_16_sub_cancel",
            canon_pine.replace("plot(tv_rvol,", "plot(tv_rvol[1] - tv_rvol[1],", 1),
        ),
        (
            "p1_16_nz_cancel",
            canon_pine.replace("plot(tv_rvol,", "plot(nz(tv_rvol) - nz(tv_rvol),", 1),
        ),
        (
            "p1_17_pos_offset",
            canon_pine.replace(
                'plotshape(early_ign_long,  title="Pure Upstream Early Ignition Long",  '
                "style=shape.triangleup,   location=location.belowbar, color=color.lime,   "
                "size=size.small, display=display.pane + display.data_window)",
                'plotshape(early_ign_long, "Pure Upstream Early Ignition Long", '
                "shape.triangleup, location.belowbar, color.lime, -5, "
                "size=size.small, display=display.pane + display.data_window)",
                1,
            ),
        ),
        ("p1_18_barcolor", canon_pine + "\nbarcolor(color.yellow)\n"),
    ):
        assert r9_pmut != canon_pine, r9_plbl
        md9 = tmp_path / f"r9_{r9_plbl}"
        (md9 / companion_rel).parent.mkdir(parents=True, exist_ok=True)
        (md9 / companion_rel).write_text(r9_pmut, encoding="utf-8")
        (md9 / "upstream-map.toml").write_text(canon_umap, encoding="utf-8")
        r9_sum = cockpit.load_pine_companion_summary(md9)
        assert r9_sum.passes_v2_contract is False, r9_plbl
    df_int64 = cockpit.build_optuna_cpcv_df(
        {"s1": {"verdict": "ACCEPTED", "n_folds": 10**20, "falsification": {"passed": True}}},
        {"present": False},
        now_utc=FIXED_NOW_UTC,
    )
    assert df_int64["falsification_passed"].to_list() == [False]
    # R9 P1-08/P1-11/P1-15/P1-18/P1-19/P1-20 additional assertions (0 new node IDs)
    r9_null_track = _seal_post_alert_doc(
        {
            "source_provenance": {
                "forward_snapshots_file": {
                    "present": True,
                    "source": "alpaca_sip",
                    "snapshots_loaded": 30,
                    "raw_rows_seen": 30,
                }
            },
            "compounding_tuning_signals": {
                "holdout_contaminated": False,
                "cpcv_pbo": 0.2,
                "optuna_ready": True,
                "oos_dsr": 0.96,
                "by_track_signals": {cockpit.TRACK_1_TECHNICAL_SECTOR_MID_LARGE: None},
            },
            "records": recs_30,
        }
    )
    assert (
        cockpit.build_post_alert_progress(r9_null_track, now_utc=FIXED_NOW_UTC)[0][
            0
        ].promotion_clearance_status
        == "PAPER_SHADOW_ONLY"
    )
    r9_x_a = [
        {**_mk_20d_rec(0), "track": cockpit.TRACK_1_TECHNICAL_SECTOR_MID_LARGE},
        {**_mk_20d_rec(0), "track": cockpit.TRACK_2_SMALL_CAP_EARLY_EXTREME},
    ]
    assert all(
        tp.mature_n == 0
        for tp in cockpit.build_post_alert_progress(
            _seal_post_alert_doc({"records": r9_x_a}), now_utc=FIXED_NOW_UTC
        )[0]
    )
    assert all(
        tp.mature_n == 0
        for tp in cockpit.build_post_alert_progress(
            _seal_post_alert_doc({"records": list(reversed(r9_x_a))}), now_utc=FIXED_NOW_UTC
        )[0]
    )
    for r9_extra_lbl, r9_extra_mut in (
        (
            "p1_15_htf_tern",
            canon_pine.replace(
                'i_htf_tf        = input.timeframe("5", '
                '"MTF Agreement/Sizing Timeframe (Non-Gating)", group=grp_up)',
                'i_htf_tf        = input.timeframe("5", '
                '"MTF Agreement/Sizing Timeframe (Non-Gating)", group=grp_up) ? "1T" : "5"',
                1,
            ),
        ),
        (
            "p1_18_kama_fake",
            canon_pine.replace('title="Official ta/14 KAMA"', 'title="Fake KAMA"', 1),
        ),
    ):
        assert r9_extra_mut != canon_pine, r9_extra_lbl
        md9e = tmp_path / f"r9e_{r9_extra_lbl}"
        (md9e / companion_rel).parent.mkdir(parents=True, exist_ok=True)
        (md9e / companion_rel).write_text(r9_extra_mut, encoding="utf-8")
        (md9e / "upstream-map.toml").write_text(canon_umap, encoding="utf-8")
        r9e_sum = cockpit.load_pine_companion_summary(md9e)
        assert r9e_sum.passes_v2_contract is False, r9_extra_lbl
    for db_lbl, db_sql in (
        (
            "fam_mismatch",
            (
                "CREATE TABLE cpcv_folds (fold INT); INSERT INTO cpcv_folds VALUES (1); "
                "CREATE TABLE h109_six_gate_verdicts (id INT, passed BOOLEAN, verdict VARCHAR); "
                "INSERT INTO h109_six_gate_verdicts VALUES (1, true, 'PASS')"
            ),
        ),
        (
            "null_fold",
            (
                "CREATE TABLE h109_cpcv_folds (fold INT); "
                "INSERT INTO h109_cpcv_folds VALUES (1), (NULL); "
                "CREATE TABLE h109_six_gate_verdicts (id INT, passed BOOLEAN, verdict VARCHAR); "
                "INSERT INTO h109_six_gate_verdicts VALUES (1, true, 'PASS')"
            ),
        ),
        (
            "verdict_fail",
            (
                "CREATE TABLE h109_cpcv_folds (fold INT); INSERT INTO h109_cpcv_folds VALUES (1); "
                "CREATE TABLE h109_six_gate_verdicts (id INT, passed BOOLEAN, verdict VARCHAR); "
                "INSERT INTO h109_six_gate_verdicts VALUES (1, true, 'FAIL')"
            ),
        ),
    ):
        r9_db_i = (
            tmp_path
            / f"r9_db_{db_lbl}"
            / "manifests"
            / "paper_farm_ui"
            / "sim_prewall_audit.duckdb"
        )
        r9_db_i.parent.mkdir(parents=True, exist_ok=True)
        with duckdb.connect(str(r9_db_i)) as conn:
            conn.execute(db_sql)
        assert cockpit.build_cockpit_snapshot(
            data_root=tmp_path / f"r9_db_{db_lbl}", repo_root=REPO_ROOT, now_utc=FIXED_NOW_UTC
        ).optuna_cpcv_df["falsification_passed"].to_list() == [False], db_lbl
    assert cockpit.build_optuna_cpcv_df(
        {
            "optuna_ready": False,
            "s1": {
                "verdict": "ACCEPTED",
                "n_folds": 3,
                "holdout_contaminated": False,
                "mode": "prewall_pit",
                "generated_at_utc": "2026-12-16T22:00:00Z",
                "falsification": {"passed": True},
            },
        },
        {"present": False},
        now_utc=FIXED_NOW_UTC,
    )["falsification_passed"].to_list() == [False]
    assert cockpit.build_optuna_cpcv_df(
        {
            "holdout_start_utc": "2026-12-01T00:00:00Z",
            "s1": {
                "verdict": "ACCEPTED",
                "n_folds": 3,
                "holdout_contaminated": False,
                "mode": "prewall_pit",
                "as_of_utc": "2026-12-10T00:00:00Z",
                "falsification": {"passed": True},
            },
        },
        {"present": False},
        now_utc=FIXED_NOW_UTC,
    )["falsification_passed"].to_list() == [False]

    # R10 P1-01..P1-16 & P2-01..P2-05 targeted regression checks (0 new node IDs)
    # P1-01: contradictory/fractional qty on Alpaca table rejected
    for bad_q_val in ("5", "2.9"):
        _, r10_q_cov = _valid_perf_and_cov_dicts(
            extra_cov={
                "share_protection_table": [
                    {
                        "symbol": "NVDA",
                        "whole_shares": 2,
                        "natively_protected_shares": 2,
                        "position_qty": bad_q_val,
                        "unprotected_shares_count": 0,
                        "all_shares_protected": True,
                    }
                ]
            }
        )
        assert (
            cockpit.build_cockpit_snapshot(
                data_root=_mk_r7_root(f"r10_qty_{bad_q_val}", r10_q_cov, base_perf),
                repo_root=REPO_ROOT,
                now_utc=FIXED_NOW_UTC,
            ).safety.protection_verified
            is False
        )
    # P1-02: IBKR open_positions dict or open_shares_total>0 when flat fails
    for bad_ibkr_lbl, ibkr_ov in (
        ("dict_ops", {"open_positions": {"ABC": 5}, "open_positions_count": 0}),
        (
            "flat_nonzero_tot",
            {"open_positions": [], "open_shares_total": 7, "native_covered_shares": 0},
        ),
    ):
        p_ib = _valid_perf_and_cov_dicts()[0]
        p_ib["per_lane"]["IBKR_DU_4002"].update(ibkr_ov)
        assert (
            cockpit.build_cockpit_snapshot(
                data_root=_mk_r7_root(f"r10_{bad_ibkr_lbl}", base_cov, p_ib),
                repo_root=REPO_ROOT,
                now_utc=FIXED_NOW_UTC,
            ).safety.protection_verified
            is False
        ), bad_ibkr_lbl
    # P1-03: explicit null publication_generation_id fails
    p_null_g, c_null_g = _valid_perf_and_cov_dicts()
    p_null_g["publication_generation_id"] = "g1"
    c_null_g["publication_generation_id"] = "g1"
    for k_l in ("ALPACA_PA1", "ALPACA_PA2", "ALPACA_PA3", "IBKR_DU_4002"):
        p_null_g["per_lane"][k_l]["publication_generation_id"] = "g1"
    p_null_g["per_lane"]["ALPACA_PA2"]["publication_generation_id"] = None
    assert (
        cockpit.build_cockpit_snapshot(
            data_root=_mk_r7_root("r10_null_gen", c_null_g, p_null_g),
            repo_root=REPO_ROOT,
            now_utc=FIXED_NOW_UTC,
        ).safety.protection_verified
        is False
    )
    # P1-04: account-reconciled multi-broker adverse sum (PA1=8, PA2=5, IBKR=4 -> 17)
    r10_disj_perf, r10_disj_cov = _valid_perf_and_cov_dicts(
        ibkr_unprotected=4,
        extra_cov={
            "share_protection_table": [
                {
                    "account": "ALPACA_PA1",
                    "symbol": "A",
                    "unprotected_shares_count": 8,
                    "all_shares_protected": False,
                }
            ]
        },
    )
    r10_disj_perf["per_lane"]["ALPACA_PA2"]["unprotected_shares_count"] = 5
    r10_disj_perf["per_lane"]["ALPACA_PA2"]["all_shares_protected"] = False
    assert (
        cockpit.build_cockpit_snapshot(
            data_root=_mk_r7_root("r10_disj_17", r10_disj_cov, r10_disj_perf),
            repo_root=REPO_ROOT,
            now_utc=FIXED_NOW_UTC,
        ).safety.unprotected_shares_count
        == 17
    )
    # P1-05 & P1-06: malformed sha256, numeric path, null raw_rows_seen, flags
    assert (
        cockpit._manifest_has_real_sip_provenance(
            _seal_post_alert_doc(
                {
                    "source_provenance": {
                        "synthetic": False,
                        "forward_snapshots_file": {
                            "present": True,
                            "source": "alpaca_sip",
                            "snapshots_loaded": 30,
                            "raw_rows_seen": 30,
                        },
                    },
                    "records": recs_30,
                }
            )
        )
        is True
    )
    for bad_sip_fwd in (
        {"present": True, "source": "alpaca_sip", "snapshots_loaded": 30, "raw_rows_seen": None},
        {
            "present": True,
            "source": "alpaca_sip",
            "snapshots_loaded": 30,
            "raw_rows_seen": 30,
            "sha256": "bad",
        },
        {
            "present": True,
            "path": 123,
            "sha256": "a" * 64,
            "snapshots_loaded": 30,
            "raw_rows_seen": 30,
        },
    ):
        assert (
            cockpit._manifest_has_real_sip_provenance(
                _seal_post_alert_doc(
                    {
                        "source_provenance": {"forward_snapshots_file": bad_sip_fwd},
                        "records": recs_30,
                    }
                )
            )
            is False
        )
    for bad_rec_flag in (
        {"replay": True},
        {"replayed": True},
        {"iex": True},
        {"holdout_contaminated": 1},
    ):
        assert (
            cockpit._manifest_has_real_sip_provenance(
                _seal_post_alert_doc(
                    {
                        "source_provenance": {
                            "forward_snapshots_file": {
                                "present": True,
                                "source": "alpaca_sip",
                                "snapshots_loaded": 30,
                                "raw_rows_seen": 30,
                            }
                        },
                        "records": recs_30[:-1] + [{**recs_30[-1], **bad_rec_flag}],
                    }
                )
            )
            is False
        )
    # P1-07 & P1-08: holdout quarantine, missing forward_bars_evaluated, 0-bps winner
    assert (
        cockpit.build_post_alert_progress(
            _seal_post_alert_doc(
                {
                    "records": recs_30
                    + [{**recs_30[0], "symbol": "CONTAM", "holdout_contaminated": True}]
                }
            ),
            now_utc=FIXED_NOW_UTC,
        )[0][0].mature_n
        == 0
    )
    assert (
        cockpit.build_post_alert_progress(
            _seal_post_alert_doc(
                {
                    "records": [
                        {k: v for k, v in _mk_20d_rec(0).items() if k != "forward_bars_evaluated"}
                    ]
                }
            ),
            now_utc=FIXED_NOW_UTC,
        )[0][0].mature_n
        == 0
    )
    assert (
        cockpit.build_post_alert_progress(
            _seal_post_alert_doc({"records": [_mk_20d_rec(0, net_bps=0.0, r_multiple=0.0)]}),
            now_utc=FIXED_NOW_UTC,
        )[0][0].mature_n
        == 0
    )
    # P1-09: T1-only rejects fallback on None/T2-only/zero usable_denominator
    for r10_bt_lbl, r10_ct in (
        (
            "bt_none",
            {
                "holdout_contaminated": False,
                "cpcv_pbo": 0.2,
                "optuna_ready": True,
                "oos_dsr": 0.98,
                "by_track_signals": None,
            },
        ),
        (
            "bt_t2_only",
            {
                "holdout_contaminated": False,
                "cpcv_pbo": 0.2,
                "optuna_ready": True,
                "oos_dsr": 0.98,
                "by_track_signals": {
                    cockpit.TRACK_2_SMALL_CAP_EARLY_EXTREME: {
                        "cpcv_pbo": 0.2,
                        "optuna_ready": True,
                        "oos_dsr": 0.98,
                    }
                },
            },
        ),
        (
            "t1_zero_den",
            {
                "holdout_contaminated": False,
                "cpcv_pbo": 0.2,
                "optuna_ready": True,
                "by_track_signals": {
                    cockpit.TRACK_1_TECHNICAL_SECTOR_MID_LARGE: {
                        "cpcv_pbo": 0.2,
                        "optuna_ready": True,
                        "oos_dsr": 0.98,
                        "usable_denominator": 0,
                    }
                },
            },
        ),
    ):
        assert (
            cockpit.build_post_alert_progress(
                _seal_post_alert_doc(
                    {
                        "source_provenance": {
                            "forward_snapshots_file": {
                                "present": True,
                                "source": "alpaca_sip",
                                "snapshots_loaded": 30,
                                "raw_rows_seen": 30,
                            }
                        },
                        "compounding_tuning_signals": r10_ct,
                        "records": recs_30,
                    }
                ),
                now_utc=FIXED_NOW_UTC,
            )[0][0].promotion_clearance_status
            == "PAPER_SHADOW_ONLY"
        ), r10_bt_lbl
    # P1-10..13: wrapped not/card, += 1T, options 1T, nz2, fake screener, kama offset
    for r10_pl, r10_pm in (
        (
            "p1_10_wrap_not",
            canon_pine.replace(
                "barstate.isconfirmed and vwap_ready",
                "barstate.isconfirmed and not\n    htf_agree_short and vwap_ready",
                1,
            ),
        ),
        (
            "p1_10_card_gt_or",
            canon_pine.replace(
                "if barstate.islast and i_show_card",
                "if i_show_card and close >\n    0 or barstate.islast",
                1,
            ),
        ),
        (
            "p1_11_plus_eq_1t",
            canon_pine.replace(
                'string ltf_delta = timeframe.isseconds ? "1S" : timeframe.isintraday ? "1" : '
                'timeframe.isdaily ? "5" : "60"',
                'string ltf_delta = "1", ltf_delta += "T"',
                1,
            ),
        ),
        (
            "p1_11_opts_1t",
            canon_pine.replace(
                'i_htf_tf        = input.timeframe("5", "MTF Agreement/Sizing Timeframe '
                '(Non-Gating)", group=grp_up)',
                'i_htf_tf        = input.timeframe("5", "MTF", options=["5", "1T"], group=grp_up)',
                1,
            ),
        ),
        (
            "p1_12_nz2_cancel",
            canon_pine.replace("plot(tv_rvol,", "plot(nz(tv_rvol, 0) - nz(tv_rvol, 0),", 1),
        ),
        (
            "p1_13_fake_scr_pos",
            canon_pine + '\nplot(close, "T0_TA14_FAKE", display=display.pane)\n',
        ),
        (
            "p1_13_kama_off",
            canon_pine.replace("plot(tv_kama,", "plot(tv_kama, offset=-5,", 1),
        ),
    ):
        assert r10_pm != canon_pine, r10_pl
        md10 = tmp_path / f"r10_{r10_pl}"
        (md10 / companion_rel).parent.mkdir(parents=True, exist_ok=True)
        (md10 / companion_rel).write_text(r10_pm, encoding="utf-8")
        (md10 / "upstream-map.toml").write_text(canon_umap, encoding="utf-8")
        s10 = cockpit.load_pine_companion_summary(md10)
        assert s10.passes_v2_contract is False, r10_pl
        if r10_pl in {"p1_13_fake_scr_pos", "p1_13_kama_off"}:
            assert (s10.custom_block_count or 0) >= 1, r10_pl
    # P1-14..16 & P2-02..04
    db10 = tmp_path / "r10_db_both" / "manifests" / "paper_farm_ui" / "sim_prewall_audit.duckdb"
    db10.parent.mkdir(parents=True, exist_ok=True)
    with duckdb.connect(str(db10)) as conn:
        conn.execute(
            "CREATE TABLE cpcv_folds (id INT, passed BOOLEAN); "
            "INSERT INTO cpcv_folds VALUES (1, false); "
            "CREATE TABLE six_gate_verdicts (id INT, passed BOOLEAN, verdict VARCHAR); "
            "INSERT INTO six_gate_verdicts VALUES (1, true, 'PASS'); "
            "CREATE TABLE h109_cpcv_folds (id INT, passed BOOLEAN); "
            "INSERT INTO h109_cpcv_folds VALUES (1, true); "
            "CREATE TABLE h109_six_gate_verdicts (id INT, passed BOOLEAN, verdict VARCHAR); "
            "INSERT INTO h109_six_gate_verdicts VALUES (1, true, 'PASS')"
        )
    assert cockpit.build_cockpit_snapshot(
        data_root=tmp_path / "r10_db_both", repo_root=REPO_ROOT, now_utc=FIXED_NOW_UTC
    ).optuna_cpcv_df["falsification_passed"].to_list() == [False]
    assert cockpit.build_optuna_cpcv_df(
        {
            "accepted": False,
            "s1": {
                "verdict": "ACCEPTED",
                "n_folds": 3,
                "holdout_contaminated": False,
                "mode": "prewall_pit",
                "generated_at_utc": "2026-12-16T22:00:00Z",
                "falsification": {"passed": True},
            },
        },
        {"present": False},
        now_utc=FIXED_NOW_UTC,
    )["falsification_passed"].to_list() == [False]
    assert cockpit.build_optuna_cpcv_df(
        {
            "as_of_utc": "2026-12-01T15:00:00Z",
            "s1": {
                "verdict": "ACCEPTED",
                "n_folds": 3,
                "holdout_contaminated": False,
                "holdout_start_utc": "2026-11-01T15:00:00Z",
                "mode": "prewall_pit",
                "falsification": {"passed": True},
            },
        },
        {"present": False},
        now_utc=FIXED_NOW_UTC,
    )["falsification_passed"].to_list() == [False]
    assert cockpit._format_valid_price_str("1e1000000") == "N/A"
    assert (
        cockpit.build_post_alert_progress(
            _seal_post_alert_doc(
                {
                    "records": [
                        {**_mk_20d_rec(0), "stopped_out": []},
                        {**_mk_20d_rec(0), "stopped_out": True},
                    ]
                }
            ),
            now_utc=FIXED_NOW_UTC,
        )[0][0].mature_n
        == 0
    )
    assert (
        cockpit._parse_midpoint_shadow_json(
            {
                "schema_version": "tier0.w39-midpoint-passive-shadow.v1",
                "summary": {
                    "total_events": 10,
                    "track1_blocked_n": 10,
                    "track2_evaluated_n": 0,
                    "mean_rt_cost_bps": 25.0,
                },
            },
            "t2_zero_cost.json",
        )
        is None
    )
    assert cockpit.normalize_track_filter("T1") == cockpit.TRACK_1_TECHNICAL_SECTOR_MID_LARGE

    # P1-09..17: Round 7 Pine regressions
    r7_pine_muts = (
        (
            "r7_lookahead_on",
            canon_pine.replace(
                "lookahead=barmerge.lookahead_off", "lookahead=barmerge.lookahead_on", 1
            ),
        ),
        (
            "r7_nonuniform_idx_mix",
            canon_pine.replace(
                "[r_all[idx_htf], st_d[idx_htf], ta.roc(close, 5)[idx_htf]]",
                "[r_all[idx_htf], st_d[0], ta.roc(close, 5)[idx_htf]]",
                1,
            ),
        ),
        (
            "r7_htf_defval_1t",
            canon_pine.replace(
                'i_htf_tf        = input.timeframe("5"',
                'i_htf_tf        = input.timeframe("1T"',
                1,
            ),
        ),
        (
            "r7_card_or_true",
            canon_pine.replace(
                "if barstate.islast and i_show_card",
                "if barstate.islast and i_show_card or true",
                1,
            ),
        ),
        (
            "r7_self_cancel_screener",
            canon_pine.replace(
                'plot(tv_rvol,             title="T0_TA14_RVOL_BURST",',
                'plot(tv_rvol - tv_rvol,   title="T0_TA14_RVOL_BURST",',
                1,
            ),
        ),
        (
            "r7_display_alias_status",
            canon_pine.replace(
                "display=display.data_window",
                "display=d_bad",
                1,
            ).replace("// ── 5.", "d_bad = display.pane + display.status_line\n// ── 5.", 1),
        ),
        (
            "r7_plot_budget_17",
            canon_pine
            + "\n".join(
                f"plotchar(false, title='P{k}', char='x', display=display.data_window)"
                for k in range(5)
            ),
        ),
        (
            "r7_missing_ta_lib",
            canon_pine.replace("import TradingView/TechnicalRating/3 as tvtr", "// removed", 1),
        ),
    )
    for m_lbl, m_src in r7_pine_muts:
        assert m_src != canon_pine, m_lbl
        md7 = tmp_path / f"r7_{m_lbl}"
        (md7 / companion_rel).parent.mkdir(parents=True, exist_ok=True)
        (md7 / companion_rel).write_text(m_src, encoding="utf-8")
        (md7 / "upstream-map.toml").write_text(canon_umap, encoding="utf-8")
        assert cockpit.load_pine_companion_summary(md7).passes_v2_contract is False, m_lbl

    # P1-18 / P1-20: Midpoint opt_in_disabled reconciliation & _MAX_ABS_INT overflow guard
    assert (
        cockpit._parse_midpoint_shadow_json(
            {
                "schema_version": "tier0.w39-midpoint-passive-shadow.v1",
                "summary": {
                    "total_events": 100,
                    "track1_blocked_n": 40,
                    "track2_evaluated_n": 40,
                    "opt_in_disabled_n": 10,  # 40+40+10 != 100
                    "strict_fill_rate_pct": 50.0,
                    "at_or_through_fill_rate_pct": 60.0,
                },
            },
            "bad_opt.json",
        )
        is None
    )
    assert (
        cockpit._parse_midpoint_shadow_json(
            {
                "schema_version": "tier0.w39-midpoint-passive-shadow.v1",
                "summary": {
                    "total_events": 2_000_000_001,
                    "track1_blocked_n": 1,
                    "track2_evaluated_n": 2_000_000_000,
                    "strict_fill_rate_pct": 50.0,
                    "at_or_through_fill_rate_pct": 60.0,
                },
            },
            "bad_huge.json",
        )
        is None
    )

    # P1-22: Account ID / token scrubbing in live_feed_source & ranker symbols
    assert cockpit._safe_symbol_validated("PA" + "12345678") is None
    assert "ALPACA_" not in cockpit.sanitize_display_text("feed " + "ALPACA_" + "PA1_SECRET")
