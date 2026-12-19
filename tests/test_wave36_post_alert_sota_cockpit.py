"""Offline deterministic tests for Wave 36D Post-Alert Performance & Early Meta-Trend Cockpit."""

from __future__ import annotations

import ast
import json
import subprocess
import sys
import tempfile
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

import duckdb
import pytest

from tier0_sota import risk as risk_kernel
from tier0_sota.tv import post_alert_sota_cockpit as cockpit

REPO_ROOT = Path(__file__).resolve().parents[1]
ENGINE_SRC = REPO_ROOT / "src" / "tier0_sota" / "tv" / "post_alert_sota_cockpit.py"
MARIMO_APP = REPO_ROOT / "docker" / "marimo" / "post_alert_sota_cockpit.py"
FIXED_NOW_UTC = datetime(2026, 12, 16, 22, 30, 0, tzinfo=UTC)


def _write_json(path: Path, payload: Any) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path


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
        {
            "schema_version": "tier0.alert-after-performance.v1",
            "generated_at_utc": "2026-12-16T20:04:38+00:00",
            "by_track": {
                cockpit.TRACK_1_TECHNICAL_SECTOR_MID_LARGE: {
                    "total_alerts": 131,
                    "usable_denominator": 6,
                    "classification_counts": {
                        "TRUE_EARLY_META_TREND": 5,
                        "POST_INCENTIVE_CHASE_TRAP": 1,
                        "FALSE_ALARM_NOISE": 0,
                        "PENDING_OUTCOME": 125,
                    },
                    "mean_net_bps": "281.9933",
                    "mean_mfe_bps": "327.8143",
                    "mean_mae_bps": "-37.8210",
                    "mean_r_multiple": "2.1472",
                },
                cockpit.TRACK_2_SMALL_CAP_EARLY_EXTREME: {
                    "total_alerts": 8,
                    "usable_denominator": 0,
                    "classification_counts": {
                        "TRUE_EARLY_META_TREND": 0,
                        "POST_INCENTIVE_CHASE_TRAP": 0,
                        "FALSE_ALARM_NOISE": 0,
                        "PENDING_OUTCOME": 8,
                    },
                    "mean_net_bps": None,
                    "mean_mfe_bps": None,
                    "mean_mae_bps": None,
                    "mean_r_multiple": None,
                },
            },
            "records": [
                {
                    "symbol": "MU",
                    "track": cockpit.TRACK_1_TECHNICAL_SECTOR_MID_LARGE,
                    "side": "LONG",
                    "classification": "TRUE_EARLY_META_TREND",
                    "entry_price": "124.50",
                    "net_bps": 310.5,
                    "mfe_bps": 360.0,
                    "mae_bps": -22.0,
                    "net_r_multiple": 2.4,
                    "highest_lossless_tier_reached": "T3_2R_LOCK_135R",
                    "alert_ts_utc": "2026-12-16T13:22:40Z",
                },
                {
                    "symbol": "SOXL",
                    "track": cockpit.TRACK_1_TECHNICAL_SECTOR_MID_LARGE,
                    "side": "LONG",
                    "classification": "POST_INCENTIVE_CHASE_TRAP",
                    "entry_price": "43.6250",
                    "net_bps": -45.0,
                    "mfe_bps": 18.0,
                    "mae_bps": -75.0,
                    "net_r_multiple": -0.4,
                    "highest_lossless_tier_reached": "NONE",
                    "alert_ts_utc": "2026-12-15T14:15:00Z",
                },
            ],
        },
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

    _write_json(
        manifests / "paper_farm_live_performance_manifest.json",
        {
            "schema_version": "tier0.paper-farm-live-performance.v1",
            "paper_only": True,
            "live_execution_enabled": False,
            "live_lane_performance": {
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
    assert snap.post_alert_records_df.height == 2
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
    _write_json(
        alert_root / "paper_farm_live_performance_manifest.json",
        {
            "live_lane_performance": {
                "unprotected_shares_count": 5,
                "all_shares_protected": False,
            }
        },
    )
    snap_alert = cockpit.build_cockpit_snapshot(
        data_root=tmp_path / "unprotected", repo_root=REPO_ROOT, now_utc=FIXED_NOW_UTC
    )
    assert snap_alert.safety.protection_verified is True
    assert snap_alert.safety.unprotected_shares_count == 5
    assert snap_alert.safety.all_shares_protected is False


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
    """Verify -O safety (0 asserts), zero hand-built charts/mo.md, and Marimo retirement stub."""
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
    assert "RETIRED_MARIMO_COCKPIT: Final[bool] = True" in app_src
    assert 'if __name__ == "__main__":' in app_src
    assert "raise SystemExit(" in app_src
    for forbidden_marimo in (
        "import marimo",
        "marimo.App(",
        "app.run(",
        ":2718",
        ":2719",
        ":12720",
        ":12736",
    ):
        assert forbidden_marimo not in app_src, (
            f"Retired Marimo serving token {forbidden_marimo!r} still in {MARIMO_APP}"
        )
    proc = subprocess.run(
        [sys.executable, "-B", "-O", str(MARIMO_APP)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode != 0
    assert "retired" in proc.stderr.lower()


def test_promotion_gate_nyse_calendar_zero_preservation_and_fallbacks(
    tmp_path: Path,
) -> None:
    """P1-3 regression: real NYSE calendar sessions, no fabrication, and exact 0.0 preservation."""
    # Case A: 35 mature alerts on 1 valid NYSE day -> INSUFFICIENT_SAMPLE
    one_day_doc = {
        "by_track": {
            cockpit.TRACK_1_TECHNICAL_SECTOR_MID_LARGE: {
                "total_alerts": 35,
                "usable_denominator": 35,
                "classification_counts": {"TRUE_EARLY_META_TREND": 35},
            }
        },
        "records": [
            {
                "symbol": f"SYM{i:02d}",
                "track": cockpit.TRACK_1_TECHNICAL_SECTOR_MID_LARGE,
                "classification": "TRUE_EARLY_META_TREND",
                "alert_ts_utc": f"2026-12-16T14:{i:02d}:00Z",
            }
            for i in range(35)
        ],
    }
    prog_1d, _ = cockpit.build_post_alert_progress(one_day_doc)
    assert prog_1d[0].mature_n == 35
    assert prog_1d[0].nyse_sessions_observed == 1
    assert prog_1d[0].promotion_gate_status == "INSUFFICIENT_SAMPLE"

    # Case B: 20 calendar days incl. weekends (2026-11-01..2026-11-20 = 15 NYSE sessions) -> LOCKED!
    cal_20d_doc = {
        "by_track": {
            cockpit.TRACK_1_TECHNICAL_SECTOR_MID_LARGE: {
                "total_alerts": 30,
                "usable_denominator": 30,
                "classification_counts": {"TRUE_EARLY_META_TREND": 30},
            }
        },
        "records": [
            {
                "symbol": "NVDA",
                "track": cockpit.TRACK_1_TECHNICAL_SECTOR_MID_LARGE,
                "classification": "TRUE_EARLY_META_TREND",
                "alert_ts_utc": f"2026-11-{(i % 20) + 1:02d}T15:00:00Z",
            }
            for i in range(30)
        ],
    }
    prog_cal20, _ = cockpit.build_post_alert_progress(cal_20d_doc)
    assert prog_cal20[0].nyse_sessions_observed == 15
    assert prog_cal20[0].promotion_gate_status == "INSUFFICIENT_SAMPLE"

    # Case C: weekend + unparseable timestamps -> 0 sessions (no = 1 fabrication!);
    #         Sunday 20:05 ET (Mon 01:05 UTC) maps to Monday 24x5 NYSE session!
    bad_ts_doc = {
        "by_track": {
            cockpit.TRACK_1_TECHNICAL_SECTOR_MID_LARGE: {
                "total_alerts": 10,
                "usable_denominator": 10,
                "classification_counts": {"TRUE_EARLY_META_TREND": 10},
            }
        },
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
    prog_bad_ts, _ = cockpit.build_post_alert_progress(bad_ts_doc)
    assert prog_bad_ts[0].nyse_sessions_observed == 0

    # Sunday 2026-11-08 20:05 EST == 2026-11-09 01:05 UTC -> Monday 2026-11-09 NYSE 24x5 session
    mon_sess = cockpit._nyse_24x5_session_date(datetime(2026, 11, 9, 1, 5, 0, tzinfo=UTC))
    assert str(mon_sess) == "2026-11-09"

    # Case D: 30 mature alerts across 20 ACTUAL valid NYSE trading sessions -> ELIGIBLE!
    twenty_nyse_days = sorted(cockpit._nyse_valid_days_set(2026, 2026))[:20]
    real_20d_doc = {
        "by_track": {
            cockpit.TRACK_1_TECHNICAL_SECTOR_MID_LARGE: {
                "total_alerts": 30,
                "usable_denominator": 30,
                "classification_counts": {"TRUE_EARLY_META_TREND": 30},
            }
        },
        "records": [
            {
                "symbol": "NVDA",
                "track": cockpit.TRACK_1_TECHNICAL_SECTOR_MID_LARGE,
                "classification": "TRUE_EARLY_META_TREND",
                "alert_ts_utc": f"{twenty_nyse_days[i % 20].isoformat()}T15:00:00Z",
            }
            for i in range(30)
        ],
    }
    prog_20d, _ = cockpit.build_post_alert_progress(real_20d_doc)
    assert prog_20d[0].mature_n == 30
    assert prog_20d[0].nyse_sessions_observed == 20
    assert prog_20d[0].promotion_gate_status == "ELIGIBLE_FOR_AB_EVALUATION"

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
        {
            "records": [
                {
                    "symbol": "FLATZERO",
                    "track": cockpit.TRACK_1_TECHNICAL_SECTOR_MID_LARGE,
                    "side": "BUY",
                    "classification": "TRUE_EARLY_META_TREND",
                    "entry_price": "50.00",
                    "net_bps": 0.0,
                    "mark_to_horizon_net_bps": 99.0,
                    "mfe_bps": 0.0,
                    "full_horizon_mfe_bps": 99.0,
                    "mae_bps": 0.0,
                    "full_horizon_mae_bps": -99.0,
                    "net_r_multiple": 0.0,
                    "gross_r_multiple": 4.2,
                }
            ]
        }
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
        conn.execute("CREATE TABLE six_gate_verdicts (id INT)")
        conn.execute("INSERT INTO six_gate_verdicts VALUES (1)")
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
    assert "0 active hooks" in board["CDP :9223 Browser Hooks"]["direct_upstream_target"]
    assert (
        "2-Pane (>=65% Candles, <=1 VolDelta)"
        in (board["Live TV Layout 3 (#462)"]["direct_upstream_target"])
    )
    assert "Paper ($100k)" in board["Live TV Layout 3 (#462)"]["direct_upstream_target"]
    assert "i_show_card=false" in board["Live TV Layout 3 (#462)"]["reduction_delta"]
    assert "clean_status=True" in board["Live TV Layout 3 (#462)"]["reduction_delta"]

    # W81 fail-closed regressions: missing companion/upstream-map.toml and drifted summary
    missing_root = tmp_path / "missing_repo"
    missing_root.mkdir()
    missing_pine = cockpit.load_pine_companion_summary(missing_root)
    assert missing_pine.passes_v2_contract is False
    drift_cat_df, drift_diff_df = cockpit.build_tv_upstream_catalog_dfs(missing_root)
    pine_lib_statuses = {
        r["status"] for r in drift_cat_df.to_dicts() if r["kind"] == "Pine v6 Library"
    }
    assert pine_lib_statuses == {"NOT_IN_UPSTREAM_MAP"}
    drift_gates = {r["library"]: r["migration_gate"] for r in drift_diff_df.to_dicts()}
    assert drift_gates["TradingView/ta"] == "GATED_PENDING_UPSTREAM_MAP_BUMP"
    drifted_summary = missing_pine.model_copy(
        update={"loc": 180, "plot_slots": 20, "request_calls": 4, "alertcondition_count": 6}
    )
    drift_board = {
        r["surface"]: r for r in cockpit._build_upstream_retirement_scoreboard_rows(drifted_summary)
    }
    for surf in (
        "Pine v6 Companion LOC",
        "Runtime Plot Slots",
        "request.security* Calls",
        "alertcondition / alert()",
    ):
        assert drift_board[surf]["status"] == "AUDIT_DRIFT"
    assert drift_board["alertcondition / alert()"]["reduction_delta"] == (
        "-87.50% / DRIFT(UNVERIFIED)"
    )
    # P2-13: start from a passing summary and mutate each budget independently (incl. boundaries).
    passing_pine = cockpit.load_pine_companion_summary(REPO_ROOT)
    assert passing_pine.passes_v2_contract is True
    assert passing_pine.raw_alert_calls == 0
    assert passing_pine.cv_verified is False
    pass_board = {
        r["surface"]: r for r in cockpit._build_upstream_retirement_scoreboard_rows(passing_pine)
    }
    assert pass_board["Live TV Layout 3 (#462)"]["status"] == "UNVERIFIED_VISUAL"
    for field_name, bad_val, surface in (
        ("loc", 150, "Pine v6 Companion LOC"),
        ("plot_slots", 17, "Runtime Plot Slots"),
        ("request_calls", 2, "request.security* Calls"),
        ("alertcondition_count", 4, "alertcondition / alert()"),
        ("raw_alert_calls", 1, "alertcondition / alert()"),
        ("admitted_ta_pin", "MISSING", "Pine v6 Companion LOC"),
        ("show_card_default_false", False, "Live TV Layout 3 (#462)"),
    ):
        mut_board = {
            r["surface"]: r
            for r in cockpit._build_upstream_retirement_scoreboard_rows(
                passing_pine.model_copy(update={field_name: bad_val})
            )
        }
        assert mut_board[surface]["status"] == "AUDIT_DRIFT", f"{field_name}={bad_val}"
    assert {
        r["surface"]: r
        for r in cockpit._build_upstream_retirement_scoreboard_rows(
            passing_pine.model_copy(update={"plot_slots": 16})
        )
    }["Runtime Plot Slots"]["status"] == "MERGED_462"
    # P1-15/16: string literal alert() does not false-fail; tampered message does; bad UTF-8 safe.
    pine_orig = (REPO_ROOT / "pine/pure_upstream/tier0_pure_upstream_sota_24x5.pine").read_text(
        encoding="utf-8"
    )
    p15_root = tmp_path / "p15_repo"
    (p15_root / "pine" / "pure_upstream").mkdir(parents=True)
    (p15_root / "upstream-map.toml").write_bytes((REPO_ROOT / "upstream-map.toml").read_bytes())
    p15_pine = p15_root / "pine" / "pure_upstream" / "tier0_pure_upstream_sota_24x5.pine"
    p15_pine.write_text(
        pine_orig.replace("Pure Upstream Card", "alert() disabled"), encoding="utf-8"
    )
    assert cockpit.load_pine_companion_summary(p15_root).raw_alert_calls == 0
    p15_pine.write_text(
        pine_orig.replace('\\"order_eligible\\":false', '\\"order_eligible\\":true'),
        encoding="utf-8",
    )
    assert cockpit.load_pine_companion_summary(p15_root).passes_v2_contract is False
    # P1-17: duplicate JSON keys or wrong condition->signal binding fail closed.
    p15_pine.write_text(
        pine_orig.replace(
            '\\"order_eligible\\":false',
            '\\"order_eligible\\":true,\\"order_eligible\\":false',
        ),
        encoding="utf-8",
    )
    assert cockpit.load_pine_companion_summary(p15_root).passes_v2_contract is False
    p15_pine.write_text(
        pine_orig.replace(
            "PURE_UPSTREAM_EARLY_IGNITION_SHORT", "PURE_UPSTREAM_EARLY_IGNITION_LONG"
        ).replace('\\"side\\":\\"SELL\\"', '\\"side\\":\\"BUY\\"'),
        encoding="utf-8",
    )
    assert cockpit.load_pine_companion_summary(p15_root).passes_v2_contract is False
    # R4 #2/#3/#4: suffix {{close}}e2, string concat, and single-quoted alert() bypass fail closed.
    p15_pine.write_text(pine_orig.replace("{{close}}", "{{close}}e2", 1), encoding="utf-8")
    assert cockpit.load_pine_companion_summary(p15_root).passes_v2_contract is False
    p15_pine.write_text(
        pine_orig.replace(
            '\\"data_source\\":\\"tradingview_pine_v6\\"}")',
            '\\"data_source\\":\\"tradingview_pine_v6\\"}" + " extra")',
            1,
        ),
        encoding="utf-8",
    )
    assert cockpit.load_pine_companion_summary(p15_root).passes_v2_contract is False
    p15_pine.write_text(
        pine_orig
        + "\nif early_ign_long\n"
        + "    string p = 'price=\"'\n"
        + "    alert(p + str.tostring(close) + '\"')\n",
        encoding="utf-8",
    )
    assert cockpit.load_pine_companion_summary(p15_root).passes_v2_contract is False
    # Phase-4 P1 #3: single-quoted URL literal must not swallow the following alert() call.
    p15_pine.write_text(
        pine_orig
        + "\nif early_ign_long\n"
        + "    string link = 'https://example.com'\n"
        + "    alert(link)\n",
        encoding="utf-8",
    )
    url_sum = cockpit.load_pine_companion_summary(p15_root)
    assert url_sum.raw_alert_calls == 1
    assert url_sum.passes_v2_contract is False
    # Phase-4 P1 #4: alertcondition() lines inside triple-quoted literals must not count.
    ac_block_lines = [
        ln for ln in pine_orig.splitlines() if ln.lstrip().startswith("alertcondition(")
    ]
    non_ac_src = "\n".join(
        ln for ln in pine_orig.splitlines() if not ln.lstrip().startswith("alertcondition(")
    )
    p15_pine.write_text(
        non_ac_src + "\nstring examples = '''\n" + "\n".join(ac_block_lines) + "\n'''\n",
        encoding="utf-8",
    )
    triple_sum = cockpit.load_pine_companion_summary(p15_root)
    assert triple_sum.alertcondition_count == 0
    assert triple_sum.passes_v2_contract is False
    triple_rows = {
        r["surface"]: r for r in cockpit._build_upstream_retirement_scoreboard_rows(triple_sum)
    }
    assert triple_rows["alertcondition / alert()"]["status"] != "MERGED_462"
    # Unterminated string literal fails closed.
    p15_pine.write_text(pine_orig + "\nstring broken = 'unclosed\n", encoding="utf-8")
    assert cockpit.load_pine_companion_summary(p15_root).passes_v2_contract is False
    # Phase-5 P1 #1: message= from a following log.info() call cannot satisfy alertcondition.
    _long_msg = (
        r'message="{\"schema_version\":\"tier0.tv-display-alert.v1\",'
        r"\"signal\":\"PURE_UPSTREAM_EARLY_IGNITION_LONG\",\"symbol\":\"{{ticker}}\","
        r"\"bar_confirmed\":true,\"side\":\"BUY\",\"trigger_price\":{{close}},"
        r"\"qty\":1,\"paper_only\":true,\"semi_auto_confirmed\":false,"
        r'\"order_eligible\":false,\"data_source\":\"tradingview_pine_v6\"}"'
    )
    p15_pine.write_text(
        pine_orig.replace(
            _long_msg,
            'message="BAD"), log.info(' + _long_msg,
            1,
        ),
        encoding="utf-8",
    )
    assert cockpit.load_pine_companion_summary(p15_root).passes_v2_contract is False
    # Phase-5 P1 #4: swapped LONG/SHORT alertcondition titles fail closed.
    p15_pine.write_text(
        pine_orig.replace('title="PURE_UPSTREAM_EARLY_IGNITION_LONG"', 'title="__SWAP_TMP__"', 1)
        .replace(
            'title="PURE_UPSTREAM_EARLY_IGNITION_SHORT"',
            'title="PURE_UPSTREAM_EARLY_IGNITION_LONG"',
            1,
        )
        .replace('title="__SWAP_TMP__"', 'title="PURE_UPSTREAM_EARLY_IGNITION_SHORT"', 1),
        encoding="utf-8",
    )
    assert cockpit.load_pine_companion_summary(p15_root).passes_v2_contract is False
    # Phase-5 P1 #5: triple-quoted alertcondition(false) example must not cause AUDIT_DRIFT.
    for _delim in ("'''", '"""'):
        p15_pine.write_text(
            pine_orig + f"\nstring ex = {_delim}\nalertcondition(false)\n{_delim}\n",
            encoding="utf-8",
        )
        ex_sum = cockpit.load_pine_companion_summary(p15_root)
        assert ex_sum.alertcondition_count == 3
        assert ex_sum.plot_slots == 13
        assert ex_sum.passes_v2_contract is True
        ex_rows = {
            r["surface"]: r for r in cockpit._build_upstream_retirement_scoreboard_rows(ex_sum)
        }
        assert ex_rows["alertcondition / alert()"]["status"] == "MERGED_462"
    # Phase-6 P1 #3/#4: mismatched closing bracket, positional args, and trailing extra token.
    _long_line = next(
        ln
        for ln in pine_orig.splitlines()
        if ln.lstrip().startswith("alertcondition(early_ign_long,")
    )
    p15_pine.write_text(
        pine_orig.replace(_long_line, _long_line[:-1] + "]", 1),
        encoding="utf-8",
    )
    assert cockpit.load_pine_companion_summary(p15_root).passes_v2_contract is False
    p15_pine.write_text(
        pine_orig.replace(
            _long_line,
            _long_line.replace("title=", "").replace("message=", ""),
            1,
        ),
        encoding="utf-8",
    )
    pos_sum = cockpit.load_pine_companion_summary(p15_root)
    assert pos_sum.passes_v2_contract is True
    assert {r["surface"]: r for r in cockpit._build_upstream_retirement_scoreboard_rows(pos_sum)}[
        "alertcondition / alert()"
    ]["status"] == "MERGED_462"
    p15_pine.write_text(
        pine_orig.replace(
            "alertcondition(early_ign_long,",
            'alertcondition(early_ign_long "extra",',
            1,
        ),
        encoding="utf-8",
    )
    assert cockpit.load_pine_companion_summary(p15_root).passes_v2_contract is False
    # Final P1-3 & P2-6: single-quoted positional title passes; card 'request.security()' ignored.
    p15_pine.write_text(
        pine_orig.replace(
            _long_line,
            _long_line.replace(
                'title="PURE_UPSTREAM_EARLY_IGNITION_LONG"', "'PURE_UPSTREAM_EARLY_IGNITION_LONG'"
            ).replace("message=", ""),
            1,
        ),
        encoding="utf-8",
    )
    sq_sum = cockpit.load_pine_companion_summary(p15_root)
    assert sq_sum.passes_v2_contract is True
    assert {r["surface"]: r for r in cockpit._build_upstream_retirement_scoreboard_rows(sq_sum)}[
        "alertcondition / alert()"
    ]["status"] == "MERGED_462"
    p15_pine.write_text(
        pine_orig.replace("Pure Upstream Card", "request.security()"), encoding="utf-8"
    )
    req_sum = cockpit.load_pine_companion_summary(p15_root)
    assert req_sum.request_calls == 1
    assert req_sum.passes_v2_contract is True
    assert {r["surface"]: r for r in cockpit._build_upstream_retirement_scoreboard_rows(req_sum)}[
        "request.security* Calls"
    ]["status"] == "MERGED_462"
    # P1-16: digest mismatch between file read and upstream audit fails closed.
    p15_pine.write_text(pine_orig, encoding="utf-8")
    from unittest.mock import patch

    real_audit = cockpit._tv_layout.audit_pure_upstream_pine_script(p15_pine, p15_root)
    with patch.object(
        cockpit._tv_layout,
        "audit_pure_upstream_pine_script",
        return_value=real_audit.model_copy(update={"script_sha256": "0" * 64}),
    ):
        assert cockpit.load_pine_companion_summary(p15_root).passes_v2_contract is False
    bad_utf8_root = tmp_path / "bad_utf8_repo"
    bad_utf8_root.mkdir()
    (bad_utf8_root / "upstream-map.toml").write_bytes(b"\xff\xfe\x00")
    _, bad_utf8_diff = cockpit.build_tv_upstream_catalog_dfs(bad_utf8_root)
    assert {r["library"]: r["current_pin"] for r in bad_utf8_diff.to_dicts()}[
        "TradingView/ta"
    ] == "UNAVAILABLE"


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
                "strict_through_fill_rate": 0.672,
                "at_or_through_fill_rate": 0.715,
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
    assert snap_j.midpoint_shadow.live_strict_fill_rate_pct == 67.2
    assert snap_j.midpoint_shadow.live_at_or_through_fill_rate_pct == 71.5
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
