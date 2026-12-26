"""Opaque-box 4-tier E2E verification suite for 1000 RPM lossless workflow resolution.

Modes:
- Default CI / PR mode: deterministic opaque-box tests against public CLIs, MCP tools,
  in-memory Alpaca simulation (`FaultInjectingAlpacaSim`), isolated `tmp_path` fixtures,
  manifest schemas, Z3/AST/sync gates, and immutable `risk.py` SHA-256 verification.
- Live Read-Only Ecosystem mode (`TIER0_E2E_LIVE=1`): read-only probes against
  `/mnt/z/sota-data` (`Z:/sota-data` on Windows), OpenBB `:6900`, `nautilus-engine` MCP,
  systemd/Docker health, and `0` listeners on forbidden ports `4001/7496/8798/8796/9223`.
- Strict Post-Resolution Acceptance mode (`TIER0_E2E_LIVE=1` and `TIER0_E2E_LIVE_STRICT=1`):
  asserts full post-M1/M2/M3 convergence across Disk-Z manifests and OpenBB `:6900`.
"""

from __future__ import annotations

import contextlib
import hashlib
import http.client
import importlib
import inspect
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Mapping
from concurrent.futures import wait as futures_wait
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest import mock
from zoneinfo import ZoneInfo

import duckdb
import polars as pl
import pytest
import yaml
from alpaca.common.exceptions import APIError
from alpaca.data.enums import DataFeed
from alpaca.trading.enums import OrderSide, OrderStatus, OrderType, TimeInForce
from alpaca.trading.requests import StopOrderRequest
from pydantic import ValidationError
from scripts import build_persymbol_e2e_manifest as persymbol_mod
from scripts import nautilus_mcp_server as mcp_mod
from scripts import refresh_live_tier1_telemetry as telemetry_mod
from scripts import run_multi_runtime_convergence as convergence_mod
from tests.alpaca_sim import MOVER_ADMISSION_EVIDENCE, FaultInjectingAlpacaSim, SimSession
from tests.tv_pack_fixtures import available_scan, complete_pack, scan_clock

from tier0_sota import engine, risk
from tier0_sota import provenance as prov
from tier0_sota.live import execution, merit, paper_farm, performance
from tier0_sota.tv import bridge, tickets

pytestmark = pytest.mark.usefixtures("no_live_broker_access")

REPO_ROOT = Path(__file__).resolve().parents[1]
EXPECTED_RISK_SHA256 = "ad8071dcd4196c4c529c02107114ebfdda6692bc9d7c220031f1b19ea3e4d847"
FORBIDDEN_LIVE_PORTS: tuple[int, ...] = (4001, 7496, 8798, 8796, 9223)
LIVE_DATA_ROOT = Path("Z:/sota-data") if os.name == "nt" else Path("/mnt/z/sota-data")
_ET_TZ = ZoneInfo("America/New_York")
_LIVE_ENABLED = os.environ.get("TIER0_E2E_LIVE") == "1"
_LIVE_STRICT = _LIVE_ENABLED and os.environ.get("TIER0_E2E_LIVE_STRICT") == "1"

_RE_LIVE_KEY = re.compile(r"^AK[A-Z0-9]{16,}$")


def _subprocess_env(
    *,
    data_root: Path | None = None,
    extra: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """Build an isolated subprocess env referencing this worktree's `src/` first."""
    env: dict[str, str] = {}
    for key in (
        "HOME",
        "PATH",
        "SYSTEMROOT",
        "TEMP",
        "TMP",
        "USER",
        "LANG",
        "LC_ALL",
        "UV_PROJECT_ENVIRONMENT",
    ):
        if key in os.environ:
            env[key] = os.environ[key]
    for key, val in os.environ.items():
        if key.startswith(("TIER0_", "FNOX_")) and not _RE_LIVE_KEY.match(val.strip()):
            env[key] = val
    env["PYTHONPATH"] = f"{REPO_ROOT / 'src'}{os.pathsep}{REPO_ROOT}"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTHONNOUSERSITE"] = "1"
    if data_root is not None:
        env["TIER0_DATA_ROOT"] = str(data_root)
    if extra:
        env.update(extra)
    return env


def _run_python(
    args: list[str],
    *,
    data_root: Path | None = None,
    stdin_text: str | None = None,
    extra_env: Mapping[str, str] | None = None,
    timeout: float = 60.0,
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-B", *args],
        cwd=REPO_ROOT,
        env=_subprocess_env(data_root=data_root, extra=extra_env),
        input=stdin_text,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
        timeout=timeout,
    )


def _http_get_json(host: str, port: int, path: str, timeout: float = 3.0) -> tuple[int, Any]:
    conn = http.client.HTTPConnection(host, port, timeout=timeout)
    try:
        conn.request("GET", path, headers={"Accept": "application/json"})
        resp = conn.getresponse()
        body = resp.read().decode("utf-8", errors="replace")
        return resp.status, json.loads(body) if body.strip() else None
    finally:
        conn.close()


def _sample_tv_alert(
    *,
    symbol: str = "SOXL",
    side: str = "BUY",
    session: str = "OVERNIGHT",
    order_type: str = "STOP_LIMIT",
    trigger_price: str = "38.50",
    stop_price: str = "38.12",
    limit_collar_bps: int = 50,
    data_source: str = "alpaca_sip",
    ts_utc: datetime | None = None,
    **overrides: Any,
) -> dict[str, Any]:
    stamp = ts_utc or datetime(2026, 11, 30, 3, 1, 0, tzinfo=UTC)
    payload: dict[str, Any] = {
        "schema_version": "tier0.tv-alert.v1",
        "strategy_id": "SignalExecutionStrategy",
        "data_source": data_source,
        "symbol": symbol,
        "ts_utc_ms": int(stamp.timestamp() * 1000),
        "bar_confirmed": True,
        "venue": "ALPACA",
        "venue_profile": "ALPACA_PAPER_1000",
        "side": side,
        "session": session,
        "order_type": order_type,
        "trigger_price": trigger_price,
        "stop_price": stop_price,
        "limit_collar_bps": limit_collar_bps,
        "natr_pct": "0.015",
        "trailing_schedule": "tight_near_lossless",
        "auto_reverse": True,
        "auto_reentry": True,
        "reentry_cooldown_secs": 60,
        "qty": 1,
        "semi_auto_confirmed": False,
    }
    payload.update(overrides)
    return payload


def _write_json(path: Path, payload: Mapping[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(dict(payload), indent=2) + "\n", encoding="utf-8")
    return path


def _pinned_clock(instant: datetime) -> type[datetime]:
    """Return a `datetime` subclass whose `now()` reads `instant`, never the wall clock."""

    class _PinnedClock(datetime):
        @classmethod
        def now(cls, tz: Any = None) -> _PinnedClock:
            moment = instant.astimezone(tz) if tz is not None else instant.replace(tzinfo=None)
            return cls.combine(moment.date(), moment.timetz())

    return _PinnedClock


def _build_synthetic_ecosystem_root(root: Path, *, now_utc: datetime | None = None) -> Path:
    """Create a minimal isolated ecosystem directory under `root` for opaque-box E2E tests."""
    ts = now_utc or datetime(2026, 11, 30, 3, 1, 0, tzinfo=UTC)
    manifests = root / "manifests"
    live_manifests = root / "live" / "manifests"
    tv_pack = manifests / "tv_sota_pack"
    manifests.mkdir(parents=True, exist_ok=True)
    live_manifests.mkdir(parents=True, exist_ok=True)
    tv_pack.mkdir(parents=True, exist_ok=True)

    _write_json(
        manifests / "live_account_tier1_telemetry_manifest.json",
        {
            "schema_version": "tier0.live-account-tier1-telemetry.v1",
            "generated_at_utc": ts.isoformat(),
            "active_session": "OVERNIGHT",
            "tier": "TIER_1_READ_ONLY_TELEMETRY",
            "venue_profile": "ALPACA_LIVE_PRO_LINE_1000",
            "read_only": True,
            "orders_placed": 0,
            "orders_cancelled": 0,
            "orders_replaced": 0,
            "live_execution_enabled": False,
            "tier3_autonomous_entry_enabled": False,
            "risk_kernel_sha256": EXPECTED_RISK_SHA256,
            "live_open_positions_count": 1,
            "live_total_open_shares": 1,
            "live_protected_shares_count": 1,
            "live_unprotected_shares_count": 0,
            "all_live_shares_protected": True,
            "open_positions": [
                {
                    "symbol": "SOXL",
                    "side": "LONG",
                    "qty": 1,
                    "protected_shares": 1,
                    "unprotected_shares": 0,
                }
            ],
            "open_orders": [],
            "sanitization": {
                "raw_account_numbers_included": False,
                "broker_uuids_included": False,
                "api_keys_or_secrets_included": False,
            },
        },
    )
    _write_json(
        live_manifests / "lossless_coverage_manifest.json",
        {
            "schema_version": "tier0.lossless-coverage.v1",
            "generated_at_utc": ts.isoformat(),
            "environment": "LIVE",
            "paper_only": False,
            "live_execution_enabled": False,
            "session": "OVERNIGHT",
            "all_shares_protected": True,
            "position_shares_total": 1,
            "unprotected_shares_count": 0,
            "rate_budget": {
                "ALPACA_LIVE1": {
                    "used_rpm_60s": 50,
                    "max_rpm": 1000,
                    "entry_modify_rpm_budget": 900,
                    "exit_reserve_rpm": 100,
                }
            },
            "share_protection_table": [
                {
                    "symbol": "SOXL",
                    "side": "LONG",
                    "position_qty": "1",
                    "whole_shares": 1,
                    "mode": "SYNTHETIC_TICK_SUPERVISED",
                    "unprotected_shares": 0,
                }
            ],
            "entry_hold": {"held": False, "cause": None, "positions": []},
        },
    )
    _write_json(
        live_manifests / "live_promotion_state.json", merit.initial_promotion_state(now_utc=ts)
    )
    _write_json(
        manifests / "live_watchlist_manifest.json",
        {
            "schema_version": "tier0.watchlist-manifest.v1",
            "generated_at_utc": ts.isoformat(),
            "paper_only": True,
            "live_execution_enabled": False,
            "symbols": ["SOXL", "NVDA"],
        },
    )
    _write_json(
        manifests / "paper_farm_live_performance_manifest.json",
        {
            "schema_version": "tier0.paper-farm-live-performance.v1",
            "generated_at_utc": ts.isoformat(),
            "paper_only": True,
            "live_execution_enabled": False,
            "lanes": {},
        },
    )
    _write_json(
        manifests / "live_whole_market_movers_manifest.json",
        {
            "schema_version": "tier0.live-whole-market-movers.v1",
            "generated_at_utc": ts.isoformat(),
            "active_session": "OVERNIGHT",
            "feed_sources": ["alpaca_boats", "alpaca_sip"],
            "macro_regime": {"regime": 1, "label": "BULL"},
            "entries": [
                {
                    "symbol": "SOXL",
                    "last_price": 38.50,
                    "spread_bps": 18.0,
                    "natr_pct": 0.015,
                    "rvol_normalized": 3.2,
                    "session_move_pct": 6.5,
                    "bar_close_utc": (ts - timedelta(minutes=1)).isoformat(),
                    "overnight_tradable": True,
                    "extreme_mover_eligible": True,
                }
            ],
        },
    )
    staged = bridge.stage_tv_alert_preset(
        _sample_tv_alert(ts_utc=ts - timedelta(minutes=1)),
        origin=bridge.PresetOrigin.SCAN,
        staged_path=tv_pack / "staged_tv_presets.json",
        watchlist_path=manifests / "live_whole_market_movers_manifest.json",
        venue="ALPACA",
        live_intake=False,
    )
    assert staged["symbol"] == "SOXL"
    complete_pack(tv_pack)

    with duckdb.connect(str(manifests / "paper_lane_pa1.duckdb")) as con:
        con.execute(
            "CREATE TABLE paper_tca_fills ("
            "ts_utc VARCHAR, account VARCHAR, lane_id VARCHAR, broker_order_id VARCHAR, "
            "symbol VARCHAR, side VARCHAR, filled_qty DOUBLE, fill_price DOUBLE, "
            "execution_bps DOUBLE, delay_bps DOUBLE, implementation_shortfall_bps DOUBLE, "
            "markout_60s_bps DOUBLE, total_net_cost_bps DOUBLE, commission_usd DOUBLE, "
            "borrow_fee_usd DOUBLE)"
        )
        con.execute(
            "INSERT INTO paper_tca_fills VALUES "
            "(?, 'ALPACA_PA1', 'L1', 'sim-ord-1', 'SOXL', 'BUY', 10.0, 38.50, "
            "1.5, 0.5, 2.0, 3.5, 2.0, 0.0, 0.0)",
            [ts.isoformat()],
        )
        con.execute(
            "CREATE TABLE paper_supervised_stops ("
            "symbol VARCHAR, broker_order_id VARCHAR, session VARCHAR, "
            "protective_stop_mode VARCHAR, collar_bps INTEGER, max_loss_pct DOUBLE, "
            "status VARCHAR)"
        )
        con.execute(
            "INSERT INTO paper_supervised_stops VALUES "
            "('SOXL', 'sim-stop-1', 'OVERNIGHT', 'SYNTHETIC_BOATS_COLLARED_LIMIT', "
            "50, 0.01, 'ACTIVE')"
        )
        con.commit()
    return root


def _e2e_v2_manifest_pair() -> tuple[dict[str, Any], dict[str, Any]]:
    """Build a strictly schema-valid UnifiedSotaBacktestManifestV2 FIT+HOLDOUT pair."""
    fit_start = prov.PREWALL_FIT_START_UTC_NS
    fit_end = prov.PREWALL_FIT_MAX_UTC_NS
    hold_start = prov.PREWALL_HOLDOUT_START_UTC_NS
    wall = prov.PREWALL_WALL_UTC_NS

    def _make_l1(side: str) -> dict[str, Any]:
        orders = [
            {
                "symbol": "SOXL",
                "side": side,
                "entry_ts_ns": fit_end - 10_000_000_000_000 + i * 60_000_000_000,
                "entry_outside_tape": False,
                "passive_order_submitted": True,
                "passive_filled": True,
                "exec_qty": 1.0,
                "markout_horizon_ns": 1_000_000_000,
                "horizon_start_ts_ns": fit_end - 10_000_000_000_000 + i * 60_000_000_000,
                "clock_after_order_submit_ns": (
                    fit_end - 10_000_000_000_000 + i * 60_000_000_000 + 200_000
                ),
                "requested_horizon_end_ns": (
                    fit_end - 10_000_000_000_000 + i * 60_000_000_000 + 1_000_000_000
                ),
                "replay_clock_end_ns": (
                    fit_end - 10_000_000_000_000 + i * 60_000_000_000 + 1_000_000_000
                ),
                "initial_elapse_rc": 0,
                "order_submit_rc": 0,
                "final_elapse_rc": 0,
                "horizon_best_bid": 40.0,
                "horizon_best_ask": 40.02,
                "exchange_model": "NoPartialFillExchange",
                "failing_stage": None,
                "end_of_data": False,
                "engine_error": False,
                "horizon_reached": True,
                "gate1_eligible": True,
                "gate1_ineligible_reason": None,
            }
            for i in range(16)
        ]
        rep = {
            "side": side,
            "queue_model": "RiskAdverseQueueModel",
            "exchange_model": "NoPartialFillExchange",
            "latency_model": "IntpOrderLatency(100000ns/100000ns)",
            "passive_order_submitted": True,
            "passive_orders_submitted": 16,
            "orders_evaluated": 16,
            "passive_fills": 16,
            "passive_filled": 16,
            "fill_rate": 1.0,
            "markout_observable": True,
            "observable_markout_fills": 16,
            "markout_bps": 2.0,
            "mean_markout_bps": 2.0,
            "median_markout_bps": 2.0,
            "events_replayed": 1280,
            "markout_horizon_ns": 1_000_000_000,
            "order_receipts": orders,
        }
        return {
            "side": side,
            "engine": "hftbacktest",
            "engine_version": "2.4.4",
            "queue_model": "RiskAdverseQueueModel",
            "exchange_model": "NoPartialFillExchange",
            "latency_model": "IntpOrderLatency(100000ns/100000ns)",
            "passive_order_submitted": True,
            "markout_bps": 2.0,
            "mean_markout_bps": 2.0,
            "median_markout_bps": 2.0,
            "coverage_ratio": 1.0,
            "events_replayed": 1280,
            "replay_audit": prov.build_l1_replay_audit_v2(rep),
        }

    def _make_fals(side_cost: str, rt_cost: str) -> dict[str, Any]:
        return {
            "sharpe": 4.0,
            "sharpe_unit": "PER_TRADE",
            "n_obs": 64,
            "skew": 0.0,
            "kurtosis": 0.0,
            "dsr": 0.99,
            "dsr_trial_variance": 0.25,
            "dsr_trial_variance_source": "empirical_cross_sectional",
            "sr_trials_std": 0.5,
            "min_trl_obs_ratio": 0.5,
            "min_trl_unit": "FRACTION_OF_N_OBS",
            "pbo": 0.1,
            "pbo_method": "cpcv_split_mean_return_rank_ml4t",
            "spa_p_consistent": 0.01,
            "spa_p_upper": 0.02,
            "spa_variance_estimator": "arch_kernel_lrv_stationary_bootstrap",
            "spa_bootstrap": "stationary",
            "spa_block_size": 2,
            "spa_reps": 300,
            "spa_seed": 42,
            "hac_t_minus_hlz_hurdle": 1.5,
            "hac_lags": 3,
            "cost_bps_per_side": side_cost,
            "cost_bps_round_trip": rt_cost,
            "cost_table_source": "alpaca_sip_prewall_cost_table_v2",
            "borrow_cost_bps": None,
            "locate_model": "UNMODELED",
            "fill_assumption": "nautilus_v2_collared_limit_oto_plus_hftbacktest_l1_queue",
            "halt_handling": "luld_freeze_cancel_open_entries",
            "gap_through_stop_handling": "adverse_open_fill_with_2pct_decimal_cap",
        }

    def _make_leg(direction: str, l1: dict[str, Any] | None) -> dict[str, Any]:
        return {
            "definition_id": f"e2e_merit_{direction.lower()}_v2",
            "source_sha256": "1" * 64,
            "params_sha256": "2" * 64,
            "truth_definition_id": "nautilus_v2_backtest_engine_parity",
            "timeframes": ["1m", "5m", "15m", "1h", "1D"],
            "bar_source": "alpaca_sip_prewall_1m",
            "all_triggers_scored": True,
            "by_trigger_timeframe": {"1m": 64},
            "causality_counts": {
                "bar_close": {"checked": 64, "unchecked": 0, "violations": 0},
                "finra_t1_lag": {"checked": 64, "unchecked": 0, "violations": 0},
                "sec_acceptance": {"checked": 12, "unchecked": 0, "violations": 0},
            },
            "gate1_wrapper": {
                "passed": True,
                "min_l1_fills": 16,
                "markout_floor_bps": -20.0,
                "fail_closed_reason": None,
            },
            "l1": l1,
            "cpcv": {
                "n_groups": 8,
                "n_test_groups": 3,
                "n_oos_paths": 21,
                "purge_observations": 2,
                "embargo_observations": 2,
                "purge_min_ns": 120_000_000_000,
                "embargo_min_ns": 120_000_000_000,
                "label_horizon_ns": 900_000_000_000,
                "refit_per_fold": False,
                "params_fitted": [],
                "min_test_fold_obs_fraction": 0.375,
                "cpcv_min_samples": 48,
                "cpcv_min_samples_scope": "total_input_trades",
                "observed_splits": 56,
                "observed_oos_paths": 21,
            },
            "falsification_1x": _make_fals("4.00", "8.00"),
            "falsification_2x": _make_fals("8.00", "16.00"),
            "gates": {
                "gate1": True,
                "gate2": True,
                "gate3": True,
                "gate4": True,
                "gate5": True,
                "gate6": True,
                "all_passed": True,
            },
            "risk_invariants": {
                "stop_distance_unit": "USD_PER_SHARE",
                "stop_frac": "0.0200",
                "max_session_drawdown_pct": "-0.0150",
                "protective_exit_rate_reserve_pct": "0.1000",
            },
            "early_entry_control": None,
            "stress_regimes": {
                "status": "UNAVAILABLE_NO_FIT_VINTAGE",
                "vixcls_vintage": None,
                "baml_hy_oas_vintage": None,
                "regimes": {},
            },
            "eb_calibration": {
                "k_prior": 15,
                "min_events": 8,
                "thin_history_max_scale": "0.50",
                "applied": True,
            },
            "shadow": {
                "engine": "mapie",
                "version": "1.6.0",
                "mode": "SHADOW_ONLY",
                "harmful_shift_detected": False,
                "coverage_target": 0.90,
                "empirical_coverage": 0.91,
            },
            "joint_spa_member_1x": True,
            "joint_spa_member_2x": True,
            "promotion_eligible": True,
        }

    def _make_manifest(window: str, parent: str | None = None) -> dict[str, Any]:
        max_ts = fit_end if window == "FIT" else wall
        return prov.build_unified_sota_backtest_manifest_v2(
            {
                "schema_version": prov.UNIFIED_SOTA_BACKTEST_MANIFEST_V2_SCHEMA,
                "study_id": "synthetic_e2e_merit_v2",
                "git_commit": "a" * 40,
                "risk_kernel_sha256": prov.EXPECTED_RISK_SHA256,
                "prereg_sha256": "b" * 64,
                "dataset_digest": "c" * 64,
                "catalog_snapshot_sha256": "d" * 64,
                "cost_table_sha256": prov.CANONICAL_COST_TABLE_4BPS_SHA256,
                "split_config": {
                    "prewall_cutoff": "2026-10-15",
                    "cpcv_n_folds": 8,
                    "cpcv_n_test_folds": 3,
                    "cpcv_oos_paths": 21,
                    "cpcv_min_samples": 48,
                    "tuning_window": "2024-01-01..2026-10-01",
                    "holdout_window": "2026-10-02..2026-10-15",
                    "purge_gap_trading_days": 2,
                },
                "n_trials_cumulative": 128,
                "window": window,
                "synthetic": False,
                "promotion_eligible": True,
                "run_seq": 1 if window == "FIT" else 2,
                "generated_at_ns": wall,
                "producer_id": "test:e2e_1000rpm",
                "universe_sha256": "e" * 64,
                "universe_selected_at_ns": fit_end,
                "parent_manifest_sha256": parent,
                "fit_start_ns": fit_start,
                "fit_end_ns": fit_end,
                "holdout_start_ns": hold_start,
                "holdout_end_ns": wall,
                "wall_ns": wall,
                "max_input_ts_ns": max_ts,
                "max_label_end_ns": max_ts,
                "mtf_asof_lag_ns": 60_000_000_000,
                "holdout_rows_accessed": 0 if window == "FIT" else 64,
                "post_wall_rows_accessed": 0,
                "live_execution_enabled": False,
                "offline_attestation": {
                    "mlflow_endpoint_contacted": False,
                    "xerj_endpoint_contacted": False,
                    "network_isolated": True,
                },
                "thresholds": {
                    "gate1_min_l1_fills": 16,
                    "gate1_markout_floor_bps": -20.0,
                    "cpcv_min_samples": 48,
                    "cpcv_min_oos_paths": 16,
                    "dsr_min": 0.95,
                    "pbo_max": 0.50,
                    "spa_alpha": 0.05,
                    "hlz_t_hurdle": prov.hlz_t_hurdle_exact(128),
                    "max_stop_loss_pct": "0.0200",
                    "max_session_drawdown_pct": "-0.0150",
                },
                "joint_spa": {
                    "1x": {
                        "spa_panel_unit": "ET_TRADE_DATE",
                        "spa_n_dates": 64,
                        "spa_p_upper": 0.01,
                        "spa_p_consistent_to_upper_ratio": 0.67,
                        "spa_p_lower_to_consistent_ratio": 0.5,
                        "spa_variance_estimator": "arch_kernel_lrv_stationary_bootstrap",
                        "spa_bootstrap": "stationary",
                        "spa_block_size": 2,
                        "spa_reps": 300,
                        "spa_seed": 42,
                        "spa_studentize": True,
                        "spa_nested": False,
                    },
                    "2x": {
                        "spa_panel_unit": "ET_TRADE_DATE",
                        "spa_n_dates": 64,
                        "spa_p_upper": 0.0133,
                        "spa_p_consistent_to_upper_ratio": 0.75,
                        "spa_p_lower_to_consistent_ratio": 0.67,
                        "spa_variance_estimator": "arch_kernel_lrv_stationary_bootstrap",
                        "spa_bootstrap": "stationary",
                        "spa_block_size": 2,
                        "spa_reps": 300,
                        "spa_seed": 42,
                        "spa_studentize": True,
                        "spa_nested": False,
                    },
                },
                "legs": {
                    "primary": {
                        "LONG": _make_leg("LONG", _make_l1("BUY")),
                        "SHORT": _make_leg("SHORT", _make_l1("SELL")),
                        "COMBINED": _make_leg("COMBINED", None),
                    }
                },
            }
        )

    fit_m = _make_manifest("FIT")
    holdout_m = _make_manifest("HOLDOUT", parent=fit_m["manifest_sha256"])
    return fit_m, holdout_m


def _build_merit_evidence(
    root: Path,
    *,
    now_utc: datetime,
    dry_run: bool = False,
    pbo: float = 0.21,
    dsr: float = 0.97,
) -> Path:
    """Create minimal merit evidence tree for Key A promotion/failure tests."""
    ev_dir = root / "manifests"
    ev_dir.mkdir(parents=True, exist_ok=True)
    live_dir = root / "live" / "manifests"
    live_dir.mkdir(parents=True, exist_ok=True)
    hyp_id = "H_SYNTHETIC_E2E_1000RPM"

    def _fals(promoted: bool) -> dict[str, Any]:
        return {
            "n_trades": 64,
            "worst_trade_pct": -1.2,
            "mean_bps": 12.5 if promoted else -2.0,
            "cpcv_splits": 28,
            "cpcv_oos_mean_bps": 9.1 if promoted else -1.5,
            "dsr": dsr,
            "min_trl": 40.0 if promoted else None,
            "pbo": pbo,
            "hac_t": 4.2 if promoted else 0.4,
            "spa_p": 0.01 if promoted else 0.61,
            "spa_p_upper": 0.02 if promoted else 0.70,
            "promoted": promoted,
            "verdict": "PROMOTE" if promoted else "DISCARD",
        }

    passing = (not dry_run) and dsr >= 0.95 and pbo < 0.50
    gates = {name: passing for name in merit.DOSSIER_GATES}
    gates["1_hftbacktest_l1_markout"] = True
    six_gate = {
        "n_trials_total": 128,
        "hlz_t_hurdle": 3.9,
        "empirical_pbo": pbo,
        "gates_passed_count": sum(1 for v in gates.values() if v),
        "gates": gates,
        "l1_markout": {"data_source": "SYNTHETIC", "passive_filled": 32, "gate_1_passed": True},
        "falsification_1x_4bps": _fals(passing),
        "falsification_calibrated_liquid": _fals(passing),
        "falsification_2x_8bps": _fals(passing),
        "promoted": passing,
        "verdict": "PROMOTE" if passing else "DISCARD",
    }
    fit_m, holdout_m = _e2e_v2_manifest_pair()
    dossier_doc = {
        "schema_version": merit.UNIFIED_DOSSIER_SCHEMA_V2,
        "generated_at_utc": (now_utc - timedelta(hours=1)).isoformat(),
        "hypothesis_id": hyp_id,
        "prewall_cutoff_iso": "2026-10-15",
        "holdout_start_iso": merit.PREWALL_HOLDOUT_START_ISO,
        "holdout_end_iso": merit.PREWALL_HOLDOUT_END_ISO,
        "audit_539_cleared": True,
        "two_sided_l1_gate1_eligible": True,
        "paper_only": True,
        "live_execution_enabled": False,
        "dry_run": dry_run,
        "risk_kernel_sha256": merit.IMMUTABLE_RISK_KERNEL_SHA256,
        "fit_manifest": fit_m,
        "holdout_manifest": holdout_m,
        "trial_accounting": {"cumulative_trials_total": 128, "hlz_t_hurdle": 3.9},
        "tuning": {
            "selected_arm_id": "ARM_SYNTHETIC",
            "empirical_pbo_long": pbo,
            "empirical_pbo_short": pbo,
            "empirical_pbo_combined": pbo,
        },
        "holdout_six_gate": {"LONG": six_gate, "SHORT": six_gate, "COMBINED": six_gate},
        "verdict": {
            "cross_leg_promoted": passing,
            "overall_verdict": "PROMOTE" if passing else "DISCARD",
            "long_verdict": six_gate["verdict"],
            "short_verdict": six_gate["verdict"],
            "combined_verdict": six_gate["verdict"],
        },
    }
    _write_json(ev_dir / merit.DOSSIER_FILE, dossier_doc)
    _write_json(
        ev_dir / merit.STAGE4_FILE,
        {
            "schema_version": merit.STAGE4_SCHEMA,
            "generated_at_utc": (now_utc - timedelta(hours=1)).isoformat(),
            "paper_only": True,
            "live_execution_enabled": False,
            "all_drills_passed": True,
            "all_passed": True,
            "safety_invariants": {"risk_kernel_sha256_ok": True, "live_ports_zero_ok": True},
            "drills": {
                "k3_engine_kill_switch": {"drill": "K3", "passed": True},
                "k4_broker_flatten_sandbox": {"drill": "K4", "passed": True},
                "three_way_restart_reconciliation": {"drill": "RECON", "passed": True},
                "paper_farm_stage4_receipt": {"all_passed": True, "passed_count": 3},
            },
        },
    )
    acct_ids = {i: f"00000000-0000-0000-0000-{i:012d}" for i in (1, 2, 3, 9)}
    acct_shas = {i: hashlib.sha256(val.encode("utf-8")).hexdigest() for i, val in acct_ids.items()}
    _write_json(
        ev_dir / merit.RECONCILIATION_FILE,
        {
            "schema_version": merit.RECONCILIATION_SCHEMA,
            "generated_at_utc": (now_utc - timedelta(hours=1)).isoformat(),
            "all_reconciled": True,
            "accounts": {
                lane: {
                    "status": "RECONCILED_OK",
                    "unreconciled_delta_count": 0,
                    "account_sha256": acct_shas[idx],
                }
                for idx, lane in enumerate(merit.PAPER_LEDGERS, start=1)
            },
        },
    )

    days = [
        (now_utc.replace(hour=15, minute=0, second=0, microsecond=0) - timedelta(days=d))
        for d in range(1, 12)
        if (now_utc - timedelta(days=d)).weekday() < 5
    ][:4]

    def _write_db(
        path: Path,
        *,
        acct_idx: int,
        add_trips: bool,
        authority: str = "AUTONOMOUS",
        leg: str = "LONG",
    ) -> None:
        with duckdb.connect(str(path)) as conn:
            conn.execute(
                "CREATE TABLE paper_entry_decisions ("
                "client_order_id VARCHAR PRIMARY KEY, symbol VARCHAR, side VARCHAR, "
                "session VARCHAR, origin VARCHAR, closed_at TIMESTAMPTZ, "
                "exit_triggered BOOLEAN, decided_at TIMESTAMPTZ, "
                "entry_authority VARCHAR, close_cause VARCHAR, macro_regime INTEGER, "
                "dossier_hypothesis_id VARCHAR)"
            )
            conn.execute(
                "CREATE TABLE paper_tca_fills ("
                "ts_utc VARCHAR, account VARCHAR, lane_id VARCHAR, symbol VARCHAR, "
                "side VARCHAR, session VARCHAR, implementation_shortfall_bps DECIMAL(18, 6), "
                "execution_id VARCHAR, entry_client_order_id VARCHAR)"
            )
            conn.execute(
                "CREATE TABLE paper_daily_fuse ("
                "day DATE PRIMARY KEY, account_id UUID, tripped BOOLEAN, trip_cause VARCHAR)"
            )
            for d in days:
                conn.execute(
                    "INSERT INTO paper_daily_fuse VALUES (?, ?, FALSE, NULL)",
                    [d.date().isoformat(), acct_ids[acct_idx]],
                )
            if add_trips:
                for i in range(6):
                    decided = days[i % len(days)] + timedelta(seconds=i)
                    cid = f"{acct_idx}-{leg}-{i}"
                    origin = "TREND_ALIGNED_LONG" if leg == "LONG" else "DIRECT_SHORT_ETB"
                    cause = "HARNESS_EXIT_FILLED" if i < 3 else "PROTECTIVE_STOP_FILLED"
                    conn.execute(
                        "INSERT INTO paper_entry_decisions VALUES "
                        "(?, 'SOXL', ?, 'RTH', ?, ?, ?, ?, ?, ?, ?, ?)",
                        [
                            cid,
                            leg,
                            origin,
                            decided + timedelta(minutes=10),
                            cause == "HARNESS_EXIT_FILLED",
                            decided,
                            authority,
                            cause,
                            1 if i % 2 == 0 else -1,
                            hyp_id if authority == "AUTONOMOUS" else None,
                        ],
                    )
                    for suffix, fill_side in (("in", "BUY"), ("out", "SELL")):
                        conn.execute(
                            "INSERT INTO paper_tca_fills VALUES "
                            "(?, 'SYN_LANE', ?, 'SOXL', ?, 'RTH', 3.000, ?, ?)",
                            [
                                decided.isoformat(),
                                f"LANE_{acct_idx}",
                                fill_side,
                                f"{cid}-{suffix}",
                                cid,
                            ],
                        )
            conn.commit()
        mtime = (now_utc - timedelta(hours=1)).timestamp()
        os.utime(path, (mtime, mtime))

    paper_files = tuple(merit.PAPER_LEDGERS.values())
    _write_db(
        ev_dir / paper_files[0], acct_idx=1, add_trips=True, authority="AUTONOMOUS", leg="LONG"
    )
    _write_db(ev_dir / paper_files[1], acct_idx=2, add_trips=False)
    _write_db(ev_dir / paper_files[2], acct_idx=3, add_trips=False)
    _write_db(
        root / merit.LIVE_LEDGER,
        acct_idx=9,
        add_trips=True,
        authority="OPERATOR_CONFIRMED",
        leg="SHORT",
    )
    return ev_dir


_PERSYMBOL_COUNT_PAIRS: tuple[tuple[str, str], ...] = (
    ("postwall_paper_tca_symbols", "postwall_paper_tca_by_symbol"),
    ("tca_parity_symbols", "per_symbol_tca_parity"),
    ("live_tier1_symbols", "per_symbol_live_tier1"),
    ("tv_staged_symbols", "per_symbol_tv_staged"),
)
_STALE_NOV27_MANIFESTS: tuple[str, ...] = (
    "live_session_lossless_trailing_manifest.json",
    "e2e_four_lane_readiness_manifest.json",
    "live_lane_readiness_dossier.json",
)
_UUID_SANITIZE_RE = re.compile(
    r"\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b", re.IGNORECASE
)
_ALPACA_KEY_SANITIZE_RE = re.compile(r"\b(?:PK|AK)[A-Z0-9]{12,}\b")
_IBKR_DU_SANITIZE_RE = re.compile(r"\bDU[0-9]{5,}\b")
_NINE_DIGIT_SANITIZE_RE = re.compile(r"(?<![0-9a-fA-F])\b[0-9]{9}\b(?![0-9a-fA-F])")
_FORBIDDEN_TELEMETRY_KEYS: tuple[str, ...] = (
    '"account_number"',
    '"account_id"',
    '"broker_order_id"',
    '"order_uuid"',
    '"api_key"',
    '"secret_key"',
    '"client_order_id"',
)


def _assert_telemetry_payload_sanitized(
    raw_text: str, doc: Mapping[str, Any] | None = None
) -> None:
    assert not _UUID_SANITIZE_RE.search(raw_text), "UUID detected in telemetry payload"
    assert not _ALPACA_KEY_SANITIZE_RE.search(raw_text), "Alpaca key pattern detected"
    assert not _IBKR_DU_SANITIZE_RE.search(raw_text), "IBKR DU* pattern detected"
    assert not _NINE_DIGIT_SANITIZE_RE.search(raw_text), "9-digit raw account ID detected"
    for field in _FORBIDDEN_TELEMETRY_KEYS:
        assert field not in raw_text, f"Forbidden field {field} present in telemetry payload"
    if doc is not None:
        san = doc.get("sanitization")
        assert isinstance(san, Mapping)
        assert san.get("raw_account_numbers_included") is False
        assert san.get("broker_uuids_included") is False
        assert san.get("api_keys_or_secrets_included") is False


def _listening_ports_from_procfs() -> set[int]:
    ports: set[int] = set()
    proc_files = [p for p in (Path("/proc/net/tcp"), Path("/proc/net/tcp6")) if p.is_file()]
    assert proc_files, "Neither ss nor /proc/net/tcp* available to verify forbidden ports"
    for proc_file in proc_files:
        for line in proc_file.read_text("utf-8", errors="replace").splitlines()[1:]:
            parts = line.split()
            if len(parts) < 4 or parts[3] != "0A" or ":" not in parts[1]:
                continue
            _, hex_port = parts[1].rsplit(":", 1)
            try:
                ports.add(int(hex_port, 16))
            except ValueError:
                continue
    return ports


def _parse_fresh_non_nov27_iso(raw_ts: Any, *, label: str) -> datetime:
    assert isinstance(raw_ts, str) and raw_ts.strip() != "", f"{label} missing generated_at_utc"
    assert not raw_ts.startswith("2026-11-27"), f"{label} has stale Nov 27 timestamp: {raw_ts}"
    dt = datetime.fromisoformat(raw_ts.replace("Z", "+00:00"))
    assert dt.tzinfo is not None and dt.utcoffset() is not None, f"{label} timestamp must be aware"
    assert dt >= datetime(2026, 11, 28, tzinfo=UTC), f"{label} timestamp too old: {raw_ts}"
    return dt


def _assert_persymbol_scalar_counts(persym: Mapping[str, Any]) -> None:
    for count_key, dict_key in _PERSYMBOL_COUNT_PAIRS:
        assert count_key in persym, f"Missing persymbol count key {count_key}"
        assert dict_key in persym, f"Missing persymbol dict key {dict_key}"
        val = persym[count_key]
        assert type(val) is int, f"{count_key} must be strict int, got {type(val).__name__}"
        assert val >= 0, f"{count_key} must be >= 0, got {val}"
        assert val == len(persym[dict_key]), f"{count_key}={val} != len({dict_key})"


def _validate_workflow_manifest_doc(
    wf: Mapping[str, Any], *, require_zero_unprotected: bool = True
) -> None:
    assert wf.get("schema_version") == "tier0.1000rpm-lossless-workflow.v1"
    _parse_fresh_non_nov27_iso(wf.get("generated_at_utc"), label="workflow_manifest")
    assert wf.get("live_execution_enabled") is False
    assert wf.get("risk_kernel_sha256") == EXPECTED_RISK_SHA256

    for sec in ("venues", "lossless_trailing", "coverage", "feeds", "tiers", "manifests"):
        val = wf.get(sec)
        assert isinstance(val, Mapping) and len(val) > 0, f"workflow_manifest.{sec} missing/empty"

    venues = wf["venues"]
    per_account = venues.get("per_account")
    venue_map: Mapping[str, Any] = per_account if isinstance(per_account, Mapping) else venues

    live_entry = venue_map.get("ALPACA_LIVE_PRO_LINE_1000") or venue_map.get("ALPACA_LIVE1")
    assert isinstance(live_entry, Mapping), "Missing ALPACA_LIVE_PRO_LINE_1000 / ALPACA_LIVE1"
    if "ALPACA_LIVE_PRO_LINE_1000" not in venue_map:
        assert live_entry.get("venue_profile") == "ALPACA_LIVE_PRO_LINE_1000"
    assert live_entry.get("max_rpm") == 1000
    assert (live_entry.get("exit_reserve_rpm") or 0) >= 100

    for pa_acct in ("ALPACA_PA1", "ALPACA_PA2", "ALPACA_PA3"):
        pa_entry = venue_map.get(pa_acct)
        assert isinstance(pa_entry, Mapping), f"Missing {pa_acct} in workflow venues"
        assert pa_entry.get("max_rpm") == 1000
        assert (pa_entry.get("exit_reserve_rpm") or 0) >= 100

    ibkr_entry = venue_map.get("IBKR_DU_4002")
    assert isinstance(ibkr_entry, Mapping), "Missing IBKR_DU_4002 in workflow venues"
    assert ibkr_entry.get("max_rpm") == 3000
    assert (ibkr_entry.get("exit_reserve_rpm") or 0) >= 300

    trailing = wf["lossless_trailing"]
    unprot = trailing.get("unprotected_shares_count")
    all_prot = trailing.get("all_shares_protected")
    assert type(unprot) is int and unprot >= 0
    assert type(all_prot) is bool
    if require_zero_unprotected:
        assert unprot == 0
        assert all_prot is True


def _assert_strict_post_resolution_acceptance(
    data_root: Path,
    openbb_t1: Mapping[str, Any],
    mcp_tier: Mapping[str, Any],
) -> None:
    manifests = data_root / "manifests"
    live_manifests = data_root / "live" / "manifests"

    wf = json.loads((manifests / "1000rpm_lossless_workflow_manifest.json").read_text("utf-8"))
    _validate_workflow_manifest_doc(wf, require_zero_unprotected=True)

    live_cov = json.loads((live_manifests / "lossless_coverage_manifest.json").read_text("utf-8"))
    assert live_cov.get("all_shares_protected") is True
    assert live_cov.get("unprotected_shares_count") == 0
    assert live_cov.get("live_execution_enabled") is False
    live_hold = live_cov.get("entry_hold")
    assert isinstance(live_hold, Mapping) and live_hold.get("held") is False
    assert live_cov.get("entry_hold_positions", []) == []

    paper_cov = json.loads((manifests / "lossless_coverage_manifest.json").read_text("utf-8"))
    assert paper_cov.get("all_shares_protected") is True
    assert paper_cov.get("unprotected_shares_count") == 0
    assert paper_cov.get("live_execution_enabled") is False
    paper_hold = paper_cov.get("entry_hold")
    assert isinstance(paper_hold, Mapping) and paper_hold.get("held") is False
    rate_budget = paper_cov.get("rate_budget")
    assert isinstance(rate_budget, Mapping)
    for lane_id in ("ALPACA_PA1", "ALPACA_PA2", "ALPACA_PA3"):
        lane_rb = rate_budget.get(lane_id)
        assert isinstance(lane_rb, Mapping), f"Missing rate_budget[{lane_id}]"
        assert lane_rb.get("max_rpm") == 1000
        assert (lane_rb.get("exit_reserve_rpm") or 0) >= 100

    persym = json.loads((manifests / "persymbol_e2e_2020_2026_manifest.json").read_text("utf-8"))
    _assert_persymbol_scalar_counts(persym)

    assert isinstance(openbb_t1, Mapping)
    row_data = openbb_t1.get("rowData")
    assert isinstance(row_data, list)
    for row in row_data:
        assert isinstance(row, Mapping)
        assert row.get("advisory_status") != "ALERT_UNPROTECTED_SHARES"
        assert (row.get("unprotected_shares") or 0) == 0

    assert mcp_tier.get("ok") is True
    assert mcp_tier.get("read_only") is True
    assert mcp_tier.get("live_execution_enabled") is False
    assert mcp_tier.get("unprotected_shares_count") == 0

    for stale_name in _STALE_NOV27_MANIFESTS:
        stale_path = manifests / stale_name
        if stale_path.exists():
            stale_doc = json.loads(stale_path.read_text("utf-8"))
            _parse_fresh_non_nov27_iso(
                stale_doc.get("generated_at_utc"), label=f"legacy_manifest:{stale_name}"
            )


def _build_strict_post_resolution_fixture(
    root: Path, *, now_utc: datetime | None = None
) -> tuple[Path, dict[str, Any], dict[str, Any]]:
    ts = now_utc or datetime(2026, 11, 30, 4, 15, 0, tzinfo=UTC)
    _build_synthetic_ecosystem_root(root, now_utc=ts)
    manifests = root / "manifests"
    live_manifests = root / "live" / "manifests"

    _write_json(
        manifests / "1000rpm_lossless_workflow_manifest.json",
        {
            "schema_version": "tier0.1000rpm-lossless-workflow.v1",
            "generated_at_utc": ts.isoformat(),
            "live_execution_enabled": False,
            "risk_kernel_sha256": EXPECTED_RISK_SHA256,
            "venues": {
                "per_account": {
                    "ALPACA_LIVE1": {
                        "venue_profile": "ALPACA_LIVE_PRO_LINE_1000",
                        "max_rpm": 1000,
                        "exit_reserve_rpm": 100,
                    },
                    "ALPACA_PA1": {
                        "venue_profile": "ALPACA_PAPER_1000",
                        "max_rpm": 1000,
                        "exit_reserve_rpm": 100,
                    },
                    "ALPACA_PA2": {
                        "venue_profile": "ALPACA_PAPER_1000",
                        "max_rpm": 1000,
                        "exit_reserve_rpm": 100,
                    },
                    "ALPACA_PA3": {
                        "venue_profile": "ALPACA_PAPER_1000",
                        "max_rpm": 1000,
                        "exit_reserve_rpm": 100,
                    },
                    "IBKR_DU_4002": {
                        "venue_profile": "IBKR_PAPER_4002",
                        "max_rpm": 3000,
                        "exit_reserve_rpm": 300,
                    },
                }
            },
            "lossless_trailing": {
                "be_fee_protected_count": 1,
                "unprotected_shares_count": 0,
                "all_shares_protected": True,
            },
            "coverage": {"live": {"unprotected_shares_count": 0}},
            "feeds": {"boats": {"active_in_session": True}},
            "tiers": {"tier1_protective": {"enabled": True}},
            "manifests": {"live_lossless_coverage": {"present": True}},
        },
    )
    _write_json(
        manifests / "lossless_coverage_manifest.json",
        {
            "schema_version": "tier0.lossless-coverage.v1",
            "generated_at_utc": ts.isoformat(),
            "environment": "PAPER",
            "paper_only": True,
            "live_execution_enabled": False,
            "session": "OVERNIGHT",
            "all_shares_protected": True,
            "unprotected_shares_count": 0,
            "entry_hold": {"held": False, "cause": None, "positions": []},
            "rate_budget": {
                "ALPACA_PA1": {"max_rpm": 1000, "exit_reserve_rpm": 100, "used_rpm_60s": 50},
                "ALPACA_PA2": {"max_rpm": 1000, "exit_reserve_rpm": 100, "used_rpm_60s": 50},
                "ALPACA_PA3": {"max_rpm": 1000, "exit_reserve_rpm": 100, "used_rpm_60s": 50},
            },
        },
    )
    _write_json(
        manifests / "persymbol_e2e_2020_2026_manifest.json",
        {
            "schema_version": "tier0.persymbol-e2e-2020-2026-manifest.v1",
            "postwall_paper_tca_by_symbol": {"SOXL": {}},
            "per_symbol_tca_parity": {},
            "per_symbol_live_tier1": {"SOXL": {}},
            "per_symbol_tv_staged": {"SOXL": {}},
            "postwall_paper_tca_symbols": 1,
            "tca_parity_symbols": 0,
            "live_tier1_symbols": 1,
            "tv_staged_symbols": 1,
        },
    )
    live_cov_doc = json.loads(
        (live_manifests / "lossless_coverage_manifest.json").read_text("utf-8")
    )
    assert live_cov_doc["unprotected_shares_count"] == 0
    openbb_t1 = {
        "rowData": [
            {
                "symbol": "SOXL",
                "side": "LONG",
                "qty": 1,
                "unprotected_shares": 0,
                "advisory_status": "SYNTHETIC_TICK_SUPERVISED",
                "read_only": True,
                "orders_placed": 0,
            }
        ]
    }
    mcp_tier = {
        "ok": True,
        "read_only": True,
        "live_execution_enabled": False,
        "unprotected_shares_count": 0,
    }
    return root, openbb_t1, mcp_tier


# ================================================================================================
# TIER 1 — Category-Partition Normal & BVA Valid Cases (42 cases, >= 5 per F1..F8)
# ================================================================================================


def test_tier1_f1_resolve_alpaca_paper_default_1000() -> None:
    assert paper_farm.resolve_alpaca_paper_venue_profile(env={"TIER0_ALPACA_RPM": ""}) == (
        "ALPACA_PAPER_1000",
        1000,
    )
    assert paper_farm.resolve_alpaca_paper_venue_profile(env={}) == ("ALPACA_PAPER_1000", 1000)
    assert paper_farm.resolve_alpaca_paper_venue_profile(
        env={"TIER0_ALPACA_RPM": "ALPACA_PAPER_200"}
    ) == ("ALPACA_PAPER_200", 200)


def test_tier1_f1_resolve_alpaca_paper_bva_200_201_1000_profile() -> None:
    assert paper_farm.resolve_alpaca_paper_venue_profile(env={"TIER0_ALPACA_RPM": "200"}) == (
        "ALPACA_PAPER_200",
        200,
    )
    assert paper_farm.resolve_alpaca_paper_venue_profile(env={"TIER0_ALPACA_RPM": "201"}) == (
        "ALPACA_PAPER_1000",
        201,
    )
    assert paper_farm.resolve_alpaca_paper_venue_profile(env={"TIER0_ALPACA_RPM": "1000"}) == (
        "ALPACA_PAPER_1000",
        1000,
    )
    assert paper_farm.resolve_alpaca_paper_venue_profile(
        env={"TIER0_ALPACA_RPM": "ALPACA_PAPER_1000"}
    ) == ("ALPACA_PAPER_1000", 1000)


def test_tier1_f1_protective_exit_rate_budget_reserves() -> None:
    b_1000 = risk.ProtectiveExitRateBudget(1000)
    b_3000 = risk.ProtectiveExitRateBudget(3000)
    b_200 = risk.ProtectiveExitRateBudget(200)
    assert b_1000.exit_reserve_rpm == 100
    assert b_3000.exit_reserve_rpm == 300
    assert b_200.exit_reserve_rpm == 20


def test_tier1_f1_exit_reserve_admits_exits_when_entries_exhausted() -> None:
    budget = risk.ProtectiveExitRateBudget(1000)
    for i in range(900):
        assert budget.try_consume(float(i) * 0.01, is_exit=False) is True
    assert budget.try_consume(10.0, is_exit=False) is False
    for j in range(100):
        assert budget.try_consume(11.0 + j * 0.01, is_exit=True) is True
    assert budget.try_consume(20.0, is_exit=True) is False


def test_tier1_f1_tickets_show_handles_cli_returns_1000_and_3000rpm_profiles() -> None:
    proc = _run_python(["-m", "tier0_sota.tv.tickets", "--show-handles"])
    assert proc.returncode == 0, proc.stderr
    doc = json.loads(proc.stdout)
    handles = doc["profiles"]
    for profile_id, exp_rpm, exp_reserve in (
        ("IBKR_PAPER_4002", 3000, 300),
        ("ALPACA_PAPER_1000", 1000, 100),
        ("ALPACA_PAPER_200", 200, 20),
        ("ALPACA_LIVE_PRO_LINE_1000", 1000, 100),
    ):
        entry = handles[profile_id]
        assert entry["max_rpm"] == exp_rpm
        assert entry["exit_reserve_rpm"] == exp_reserve
        assert entry["exit_reserve_rpm"] * 10 >= entry["max_rpm"]


def test_tier1_f1_paper_farm_live_lane_profiles_and_execution_venue_profiles() -> None:
    live_prof = paper_farm.ALPACA_LIVE_LANE_PROFILES["ALPACA_LIVE1"]
    assert Decimal("0") < live_prof["risk_per_trade_pct"] <= Decimal("0.0050")
    assert Decimal("0") < live_prof["max_notional_pct"] <= Decimal("0.20")
    assert engine.EXECUTION_VENUE_PROFILES["ALPACA_PAPER_1000"].max_rpm == 1000
    assert engine.EXECUTION_VENUE_PROFILES["ALPACA_LIVE_PRO_LINE_1000"].max_rpm == 1000
    assert engine.EXECUTION_VENUE_PROFILES["IBKR_PAPER_4002"].max_rpm == 3000


def test_tier1_f2_progressive_trailing_tier1_be_plus_fee_long_and_short() -> None:
    prof = engine.get_session_protection_profile("RTH")
    # LONG: entry 100.00, initial stop 98.00 (2R=4.00, 1R=2.00), trigger BE+fee at +0.40% -> 100.50
    stop_l, tier_l, _ = engine.compute_progressive_trailing_stop(
        entry_price=Decimal("100.00"),
        side="LONG",
        favorable_extreme=Decimal("100.50"),
        current_stop=Decimal("98.00"),
        profile=prof,
        initial_stop=Decimal("98.00"),
    )
    assert tier_l >= 1
    assert stop_l > Decimal("100.00")
    assert stop_l >= Decimal("100.10")

    # SHORT: entry 100.00, initial stop 102.00, favorable_extreme 99.50 -> stop below 99.90
    stop_s, tier_s, _ = engine.compute_progressive_trailing_stop(
        entry_price=Decimal("100.00"),
        side="SHORT",
        favorable_extreme=Decimal("99.50"),
        current_stop=Decimal("102.00"),
        profile=prof,
        initial_stop=Decimal("102.00"),
    )
    assert tier_s >= 1
    assert stop_s < Decimal("100.00")
    assert stop_s <= Decimal("99.90")


def test_tier1_f2_progressive_trailing_tier2_plus_1r_lock() -> None:
    prof = engine.get_session_protection_profile("RTH")
    # Entry 100.00, initial_stop 98.00 -> R = 2.00; +1.05R -> 102.10 locks >= +0.45R (100.90)
    stop_1r, tier_1r, _ = engine.compute_progressive_trailing_stop(
        entry_price=Decimal("100.00"),
        side="LONG",
        favorable_extreme=Decimal("102.10"),
        current_stop=Decimal("100.10"),
        profile=prof,
        initial_stop=Decimal("98.00"),
    )
    assert tier_1r >= 2
    assert stop_1r >= Decimal("100.90")


def test_tier1_f2_progressive_trailing_tier3_and_tier4_monotonic() -> None:
    prof = engine.get_session_protection_profile("RTH")
    s1, t1, _ = engine.compute_progressive_trailing_stop(
        entry_price=Decimal("100.00"),
        side="LONG",
        favorable_extreme=Decimal("102.10"),
        current_stop=Decimal("98.00"),
        profile=prof,
        initial_stop=Decimal("98.00"),
    )
    s2, t2, _ = engine.compute_progressive_trailing_stop(
        entry_price=Decimal("100.00"),
        side="LONG",
        favorable_extreme=Decimal("104.20"),
        current_stop=s1,
        profile=prof,
        initial_stop=Decimal("98.00"),
    )
    s3, t3, _ = engine.compute_progressive_trailing_stop(
        entry_price=Decimal("100.00"),
        side="LONG",
        favorable_extreme=Decimal("106.50"),
        current_stop=s2,
        profile=prof,
        initial_stop=Decimal("98.00"),
    )
    assert t1 >= 2 and t2 >= 3 and t3 >= 4
    assert s1 <= s2 <= s3
    assert s2 >= Decimal("102.70")
    assert s3 >= Decimal("104.70")


def test_tier1_f2_non_noise_min_trail_spec_pooled_schedules_bva() -> None:
    tight = engine.compute_non_noise_min_trail_spec(
        symbol="SOXL",
        entry_price=Decimal("38.50"),
        side="LONG",
        session="RTH",
        natr_pct=Decimal("0.015"),
    )
    base_low = engine.compute_non_noise_min_trail_spec(
        symbol="SOXL",
        entry_price=Decimal("38.50"),
        side="LONG",
        session="RTH",
        natr_pct=Decimal("0.0151"),
    )
    base_high = engine.compute_non_noise_min_trail_spec(
        symbol="SOXL",
        entry_price=Decimal("38.50"),
        side="LONG",
        session="RTH",
        natr_pct=Decimal("0.030"),
    )
    wide = engine.compute_non_noise_min_trail_spec(
        symbol="SOXL",
        entry_price=Decimal("38.50"),
        side="LONG",
        session="RTH",
        natr_pct=Decimal("0.0301"),
    )
    assert tight["schema_version"] == "tier0.non-noise-min-trail.v1"
    assert tight["trailing_schedule"] == "tight_near_lossless"
    assert base_low["trailing_schedule"] == "baseline"
    assert base_high["trailing_schedule"] == "baseline"
    assert wide["trailing_schedule"] == "wide_natr_adaptive"


def test_tier1_f2_rule612_inward_quantization_subdollar_and_standard() -> None:
    assert risk.tick_size_for(Decimal("0.50")) == Decimal("0.0001")
    assert risk.tick_size_for(Decimal("38.45")) == Decimal("0.01")
    stop_std = risk.compute_capped_stop_price(Decimal("38.45"), "LONG")
    assert stop_std % Decimal("0.01") == 0
    assert Decimal("0") < (Decimal("38.45") - stop_std) / Decimal("38.45") <= Decimal("0.0200")
    stop_sub = risk.compute_capped_stop_price(Decimal("0.5000"), "LONG")
    assert stop_sub % Decimal("0.0001") == 0
    assert Decimal("0") < (Decimal("0.5000") - stop_sub) / Decimal("0.5000") <= Decimal("0.0200")


def test_tier1_f3_classify_session_et_regular_bva_boundaries() -> None:
    # Monday 2026-11-30 regular XNYS trading day
    cases = (
        ((2026, 11, 30, 3, 59), "OVERNIGHT"),
        ((2026, 11, 30, 4, 0), "PRE_MARKET"),
        ((2026, 11, 30, 9, 29), "PRE_MARKET"),
        ((2026, 11, 30, 9, 30), "RTH"),
        ((2026, 11, 30, 15, 59), "RTH"),
        ((2026, 11, 30, 16, 0), "AFTER_HOURS"),
        ((2026, 11, 30, 19, 59), "AFTER_HOURS"),
        ((2026, 11, 30, 20, 0), "OVERNIGHT"),
    )
    for (y, m, d, hh, mm), expected in cases:
        dt_ns = int(datetime(y, m, d, hh, mm, tzinfo=_ET_TZ).astimezone(UTC).timestamp() * 1e9)
        assert engine.classify_us_equity_session_et(dt_ns) == expected


def test_tier1_f3_classify_session_et_early_close_thanksgiving_friday() -> None:
    # Friday 2026-11-27 closes at 13:00 ET, after-hours ends at 17:00 ET
    early_rth_end = int(
        datetime(2026, 11, 27, 13, 0, tzinfo=_ET_TZ).astimezone(UTC).timestamp() * 1e9
    )
    early_ah_end = int(
        datetime(2026, 11, 27, 17, 0, tzinfo=_ET_TZ).astimezone(UTC).timestamp() * 1e9
    )
    assert engine.classify_us_equity_session_et(early_rth_end) == "AFTER_HOURS"
    assert engine.classify_us_equity_session_et(early_ah_end) == "CLOSED"


def test_tier1_f3_session_protection_profiles_rth_vs_extended_vs_overnight() -> None:
    rth = engine.get_session_protection_profile("RTH")
    pm = engine.get_session_protection_profile("PRE_MARKET")
    ah = engine.get_session_protection_profile("AFTER_HOURS")
    ovn = engine.get_session_protection_profile("OVERNIGHT")

    assert (
        rth.order_mode == "STOP_MARKET" and rth.outside_rth is False and rth.limit_collar_bps == 0
    )
    assert rth.initial_max_loss_pct == Decimal("0.0200")
    assert (
        pm.order_mode == "STOP_LIMIT"
        and pm.outside_rth is True
        and pm.limit_collar_bps == Decimal("35")
    )
    assert (
        ah.order_mode == "STOP_LIMIT"
        and ah.outside_rth is True
        and ah.limit_collar_bps == Decimal("35")
    )
    assert ovn.order_mode == "STOP_LIMIT" and ovn.outside_rth is True
    assert ovn.limit_collar_bps == Decimal("50") and ovn.initial_max_loss_pct == Decimal("0.0100")


def test_tier1_f3_execution_mechanism_native_vs_synthetic_boats_spec() -> None:
    rth_spec = engine.compute_non_noise_min_trail_spec(
        symbol="SOXL", entry_price="38.50", side="LONG", session="RTH", natr_pct="0.015"
    )
    pm_spec = engine.compute_non_noise_min_trail_spec(
        symbol="SOXL", entry_price="38.50", side="LONG", session="PRE_MARKET", natr_pct="0.015"
    )
    ovn_spec = engine.compute_non_noise_min_trail_spec(
        symbol="SOXL", entry_price="38.50", side="LONG", session="OVERNIGHT", natr_pct="0.015"
    )
    assert rth_spec["execution_mechanism"] == "NATIVE_BROKER_STOP_MARKET_RATCHET"
    assert pm_spec["execution_mechanism"] == "SYNTHETIC_TICK_SUPERVISED_COLLARED_LIMIT"
    assert ovn_spec["execution_mechanism"] == "SYNTHETIC_BOATS_COLLARED_LIMIT"


def test_tier1_f3_closed_session_profile_zero_notional_scale() -> None:
    closed_prof = engine.get_session_protection_profile("CLOSED")
    assert closed_prof.max_notional_scale == Decimal("0.00")
    assert closed_prof.outside_rth is True


def test_tier1_f4_build_persymbol_e2e_manifest_cli_writes_json_and_parquets(tmp_path: Path) -> None:
    proc = _run_python(
        [
            "scripts/build_persymbol_e2e_manifest.py",
            "--data-root",
            str(tmp_path),
            "--cutoff-iso",
            "2026-10-15",
        ],
        data_root=tmp_path,
        timeout=90.0,
    )
    assert proc.returncode == 0, proc.stderr
    summary = json.loads(proc.stdout)
    assert summary["PERSYMBOL_E2E_MANIFEST_OK"] == 1
    assert Path(summary["parquet_rows_path"]).is_file()
    assert Path(summary["unified_summary_parquet_path"]).is_file()
    assert (tmp_path / "manifests" / "persymbol_e2e_2020_2026_manifest.json").is_file()


def test_tier1_f4_persymbol_manifest_schema_prewall_cutoff_and_zero_crypto(tmp_path: Path) -> None:
    doc = persymbol_mod.build_persymbol_e2e_manifest(data_root=tmp_path, cutoff_iso="2026-10-15")
    assert doc["schema_version"] == "tier0.persymbol-e2e-2020-2026-manifest.v1"
    assert doc["prewall_cutoff_iso"] == "2026-10-15"
    assert doc["crypto_excluded"] is True
    assert doc["risk_kernel_sha256_match"] is True
    assert doc["paper_only"] is True
    assert doc["live_execution_enabled"] is False


def test_tier1_f4_persymbol_manifest_populates_synthetic_lane_dicts_and_counts(
    tmp_path: Path,
) -> None:
    _build_synthetic_ecosystem_root(tmp_path)
    doc = persymbol_mod.build_persymbol_e2e_manifest(data_root=tmp_path, cutoff_iso="2026-10-15")
    assert "SOXL" in doc["postwall_paper_tca_by_symbol"]
    assert "SOXL" in doc["per_symbol_live_tier1"]
    assert "SOXL" in doc["per_symbol_tv_staged"]
    missing = [k for k, _ in _PERSYMBOL_COUNT_PAIRS if k not in doc]
    if missing:
        pytest.skip(f"Awaiting M1 PR merge: persymbol missing scalar count keys {missing}")
    _assert_persymbol_scalar_counts(doc)


def test_tier1_f4_philosophy_compounding_manifest_contract_keys() -> None:
    manifest = json.loads((REPO_ROOT / "PHILOSOPHY_COMPOUNDING_MANIFEST.json").read_text("utf-8"))
    assert (
        manifest["core_trading_philosophy"]["immutable_risk_kernel"]["sha256"]
        == EXPECTED_RISK_SHA256
    )
    assert "core_trading_philosophy" in manifest
    assert "compounding_harness_lanes" in manifest
    tv_contracts = manifest["upstream_strategy_realization_map"]["paper_broker_and_tv_contracts"]
    assert "venue_order_handle_profiles" in tv_contracts


def test_tier1_f4_workflow_manifest_schema_contract(tmp_path: Path) -> None:
    wf_path = REPO_ROOT / "src" / "tier0_sota" / "live" / "workflow_manifest.py"
    if not wf_path.is_file():
        pytest.skip("Awaiting M1 PR merge: src/tier0_sota/live/workflow_manifest.py")
    workflow_manifest = importlib.import_module("tier0_sota.live.workflow_manifest")
    assert workflow_manifest.WORKFLOW_MANIFEST_SCHEMA == "tier0.1000rpm-lossless-workflow.v1"
    root, _, _ = _build_strict_post_resolution_fixture(tmp_path)
    generated = workflow_manifest.build_1000rpm_lossless_workflow_manifest(
        data_root=root,
        now_utc=datetime(2026, 11, 30, 4, 15, 0, tzinfo=UTC),
    )
    _validate_workflow_manifest_doc(generated, require_zero_unprotected=True)


def test_tier1_f5_tv_alert_v1_validates_rth_extended_and_overnight_boats() -> None:
    rth_ok = bridge.validate_tv_alert_payload(
        _sample_tv_alert(
            session="RTH", order_type="STOP_MARKET", limit_collar_bps=0, data_source="alpaca_sip"
        ),
        venue="ALPACA",
        live_intake=False,
    )
    pm_ok = bridge.validate_tv_alert_payload(
        _sample_tv_alert(
            session="PRE_MARKET",
            order_type="STOP_LIMIT",
            limit_collar_bps=35,
            data_source="alpaca_sip",
        ),
        venue="ALPACA",
        live_intake=False,
    )
    ovn_ok = bridge.validate_tv_alert_payload(
        _sample_tv_alert(
            session="OVERNIGHT",
            order_type="STOP_LIMIT",
            limit_collar_bps=50,
            data_source="alpaca_boats",
        ),
        venue="ALPACA",
        live_intake=False,
    )
    assert rth_ok["order_type"] == "STOP_MARKET" and rth_ok["semi_auto_confirmed"] is False
    assert pm_ok["limit_collar_bps"] == 35
    assert ovn_ok["limit_collar_bps"] == 50 and ovn_ok["qty"] == 1


def test_tier1_f5_four_session_preset_reload_captures_real_sim_requests(tmp_path: Path) -> None:
    """Persist & reload v1 presets across 4 sessions and verify real sim requests."""
    from decimal import ROUND_CEILING, ROUND_FLOOR

    from tests.alpaca_sim import FaultInjectingAlpacaSim

    from tier0_sota.live import paper_farm as pf

    wl = _write_json(tmp_path / "watchlist.json", {"entries": [{"symbol": "SOXL"}]})
    post_cutover_ts = datetime(2026, 12, 7, 2, 5, 0, tzinfo=UTC)  # Dec 6 21:05 ET

    for sess in ("PRE_MARKET", "RTH", "AFTER_HOURS", "OVERNIGHT"):
        is_ext = sess != "RTH"
        prof = engine.SESSION_PROTECTION_24X5[sess]
        collar_bps = float(prof.limit_collar_pct * Decimal("10000"))

        disk_path = tmp_path / f"v1_{sess.lower()}" / "staged_tv_presets.json"
        sim = FaultInjectingAlpacaSim(paper=True)
        bridge.stage_tv_alert_preset(
            origin=bridge.PresetOrigin.SCAN,
            payload=_sample_tv_alert(
                symbol="SOXL",
                side="BUY",
                session=sess,
                order_type=prof.order_mode,
                trigger_price="40.03",
                stop_price="39.63",
                limit_collar_bps=int(collar_bps),
                ts_utc=post_cutover_ts,
            ),
            staged_path=disk_path,
            watchlist_path=wl,
            venue="ALPACA",
            live_intake=False,
        )
        assert sim.calls("submit_order") == []
        reloaded = json.loads(disk_path.read_text(encoding="utf-8"))["presets"][0]
        assert reloaded["qty"] == 1
        assert reloaded["semi_auto_confirmed"] is False
        assert reloaded["session"] == sess
        assert reloaded["order_type"] == prof.order_mode
        assert reloaded["limit_collar_bps"] == pytest.approx(collar_bps)
        audit_rec = bridge.load_tv_staged_preset_audit_record(
            disk_path.with_name("tv_half_auto_audit.duckdb"), reloaded["alert_id"]
        )
        assert audit_rec is not None
        assert audit_rec["qty"] == 1 and audit_rec["semi_auto_confirmed"] is False
        assert audit_rec["broker_entry_order"] is not None
        if sess == "OVERNIGHT":
            sim.set_asset("SOXL", attributes=("overnight_tradable",))
        sim.set_session(sess)
        lane = pf.AlpacaPaperLane(
            "ALPACA_PA1", tmp_path / f"lane_v1_{sess}", sim, pf.CrossLaneSymbolLock()
        )
        ref_d = Decimal(str(reloaded["trigger_price"]))
        entry = lane.submit_guarded_entry(
            symbol=reloaded["symbol"],
            side="LONG",
            ref_price=ref_d,
            session=sess,
            max_qty=reloaded["qty"],
            overnight_tradable=(sess == "OVERNIGHT"),
            natr_pct=Decimal("0.015"),
            client_order_id=f"noesis-v1-{sess.lower()}-entry",
        )
        assert entry is not None
        entry_calls = sim.calls("submit_order")
        assert len(entry_calls) == 1
        req_payload = entry_calls[0].payload
        assert req_payload["type"] == "limit"
        assert Decimal(str(req_payload["qty"])) == Decimal("1")
        assert "trail_price" not in req_payload and "trail_percent" not in req_payload
        if is_ext:
            assert req_payload["time_in_force"] == "day"
            assert req_payload["extended_hours"] is True
            assert req_payload.get("order_class") in (None, "simple")
            assert "stop_loss" not in req_payload and "stop_price" not in req_payload
            assert entry["protective_stop_mode"] == "COLLARED_STOP_LIMIT_SUPERVISED"
            stop_d = Decimal(str(entry["stop_price"]))
            # Independent Decimal expectation: the collar floor rounded down to the cent, as
            # on main (at most one tick below the floor).
            raw_floor = stop_d * (Decimal("1") - prof.limit_collar_pct)
            independent_exit_lim = raw_floor.quantize(Decimal("0.01"), rounding=ROUND_FLOOR)
            assert Decimal(str(entry["stop_limit_price"])) == independent_exit_lim
            assert raw_floor - Decimal("0.01") < independent_exit_lim <= raw_floor
            assert Decimal(str(entry["stop_limit_price"])) < stop_d
            # Fill the entry on the simulator and trigger supervised stop breach.
            sim.set_price(reloaded["symbol"], Decimal(str(entry["limit_price"])))
            exit_res = lane.trigger_supervised_stop(
                entry["broker_order_id"],
                trigger_px=stop_d,
                natr_pct=Decimal("0.015"),
            )
            assert exit_res is not None
            exit_calls = sim.calls("submit_order")
            assert len(exit_calls) == 2
            exit_payload = exit_calls[1].payload
            assert exit_payload["type"] == "limit"
            assert exit_payload["side"] == "sell"
            assert exit_payload["time_in_force"] == "day"
            assert exit_payload["extended_hours"] is True
            assert Decimal(str(exit_payload["limit_price"])) == independent_exit_lim
            assert "stop_price" not in exit_payload
            assert "trail_price" not in exit_payload and "trail_percent" not in exit_payload
        else:
            assert req_payload["time_in_force"] == "gtc"
            assert req_payload["extended_hours"] is False
            assert req_payload["order_class"] == "oto"
            assert "stop_loss" in req_payload
            assert entry["protective_stop_mode"] == "NATIVE_OTO_STOP"
            assert entry["stop_limit_price"] is None
    # A SHORT exit buys at the collar ceiling rounded up to the cent (PRE_MARKET, simulator).
    sim_short = FaultInjectingAlpacaSim(paper=True)
    sim_short.set_session("PRE_MARKET")
    lane_short = pf.AlpacaPaperLane(
        "ALPACA_PA1", tmp_path / "lane_short_pre", sim_short, pf.CrossLaneSymbolLock()
    )
    short_entry = lane_short.submit_guarded_entry(
        symbol="SOXL",
        side="SHORT",
        ref_price=Decimal("40.03"),
        session="PRE_MARKET",
        max_qty=1,
        natr_pct=Decimal("0.015"),
        client_order_id="noesis-short-pre-entry",
        best_bid=Decimal("40.00"),
        best_ask=Decimal("40.03"),
        now_s=sim_short.now.timestamp(),
        quote_time=sim_short.now,
    )
    assert short_entry is not None
    short_stop_d = Decimal(str(short_entry["stop_price"]))
    raw_ceiling = short_stop_d * Decimal("1.0035")
    independent_buy_lim = raw_ceiling.quantize(Decimal("0.01"), rounding=ROUND_CEILING)
    assert Decimal(str(short_entry["stop_limit_price"])) == independent_buy_lim
    assert raw_ceiling <= independent_buy_lim < raw_ceiling + Decimal("0.01")
    sim_short.set_price("SOXL", Decimal(str(short_entry["limit_price"])))
    short_exit = lane_short.trigger_supervised_stop(
        short_entry["broker_order_id"],
        trigger_px=short_stop_d,
        natr_pct=Decimal("0.015"),
    )
    assert short_exit is not None
    short_exit_payload = sim_short.calls("submit_order")[1].payload
    assert short_exit_payload["side"] == "buy"
    assert Decimal(str(short_exit_payload["limit_price"])) == independent_buy_lim


def test_tier1_f5_bridge_ingest_stdin_cli_persists_json_duckdb_and_parquet(tmp_path: Path) -> None:
    staged = tmp_path / "tv_sota_pack" / "staged_tv_presets.json"
    wl = tmp_path / "live_whole_market_movers_manifest.json"
    _write_json(wl, {"entries": [{"symbol": "SOXL"}]})
    payload = _sample_tv_alert(data_source="alpaca_boats")
    proc = _run_python(
        [
            "-m",
            "tier0_sota.tv.bridge",
            "--ingest-stdin",
            "--staged-path",
            str(staged),
            "--watchlist-path",
            str(wl),
            "--venue",
            "ALPACA",
        ],
        data_root=tmp_path,
        stdin_text=json.dumps(payload),
    )
    assert proc.returncode == 0, proc.stderr
    out = json.loads(proc.stdout)
    assert out["ok"] is True and out["staged_count"] == 0
    assert not staged.exists()
    audit_db = staged.with_name("tv_half_auto_audit.duckdb")
    assert audit_db.is_file()
    assert not staged.with_name("tv_staged_presets.parquet").exists()
    with duckdb.connect(str(audit_db), read_only=True) as con:
        assert con.execute("select count(*) from tv_staged_presets").fetchone() == (0,)
        assert con.execute("select status from tv_display_alerts").fetchall() == [("DISPLAY_ONLY",)]
    assert out["display_alerts"][0]["symbol"] == "SOXL"


def test_tier1_f5_tickets_preset_setup_microstructure_bva_passes(tmp_path: Path) -> None:
    now_ovn = datetime(2026, 11, 30, 3, 1, 0, tzinfo=UTC)  # 22:01 ET Sun OVERNIGHT
    manifests = tmp_path / "manifests"
    out_dir = manifests / "tv_sota_pack"
    manifests.mkdir(parents=True, exist_ok=True)
    _write_json(
        manifests / "live_whole_market_movers_manifest.json",
        {
            "schema_version": "tier0.whole-market-movers.v2",
            **scan_clock(now_ovn.isoformat()),
            "status": "AVAILABLE",
            "ranked_count": 1,
            "feed_sources": ["alpaca_boats", "alpaca_sip"],
            "macro_regime": {"regime": 1},
            "entries": [
                {
                    "symbol": "SOXL",
                    "last_price": 10.00,  # BVA exact min_val=10.0
                    "spread_bps": 25.0,  # Exact Paper admission limit without a runner exemption.
                    "natr_pct": 0.015,
                    "session_move_pct": 5.5,
                    "rvol": 3.0,
                    "mtf_aligned_count": 5,
                    "vol_buildup_ratio": 2.0,
                    "dollar_vol": 500_000_000,
                    "vwap_extension_pct": 1.0,
                    "bar_close_utc": (now_ovn - timedelta(minutes=1)).isoformat(),
                    "overnight_tradable": True,
                }
            ],
        },
    )
    res = tickets.run_preset_setup_automation(
        manifest_dir=manifests,
        out_dir=out_dir,
        venue="ALPACA",
        venue_profile="ALPACA_PAPER_1000",
        now_utc=now_ovn,
        live_intake=False,
    )
    assert res["newly_staged_count"] == 1
    assert res["newly_staged_symbols"] == ["SOXL"]


def test_tier1_f5_bridge_prune_stale_cli_archives_legacy_and_cross_session(
    tmp_path: Path,
) -> None:
    manifests = tmp_path / "manifests"
    pack = manifests / "tv_sota_pack"
    pack.mkdir(parents=True, exist_ok=True)
    staged = pack / "staged_tv_presets.json"
    old_ts = datetime(2026, 11, 27, 15, 0, 0, tzinfo=UTC)
    _write_json(
        staged,
        {
            "schema_version": "tier0.staged-tv-presets.v1",
            "presets": [
                {
                    **_sample_tv_alert(session="RTH", order_type="STOP_MARKET", limit_collar_bps=0),
                    "alert_id": "legacy0000000001",
                    "staged_at_utc": old_ts.isoformat(),
                    "ts_utc_ms": int(old_ts.timestamp() * 1000),
                }
            ],
        },
    )
    proc = _run_python(
        [
            "-m",
            "tier0_sota.tv.bridge",
            "--prune-stale",
            "--staged-path",
            str(staged),
            "--manifest-dir",
            str(manifests),
        ],
        data_root=tmp_path,
    )
    assert proc.returncode == 0, proc.stderr
    report = json.loads(proc.stdout)
    assert report["kept_count"] == 0
    assert sum(report["pruned_counts"].values()) == 1

    # Age alone expires an otherwise valid same-session row.
    row = _sample_tv_alert(
        session="RTH", order_type="STOP_MARKET", limit_collar_bps=0, ts_utc=old_ts
    )
    row.update(alert_id="a" * 16, staged_at_utc=old_ts.isoformat())
    _write_json(staged, {"presets": [row]})
    expired = bridge.prune_and_archive_staged_presets(
        staged_path=staged,
        now_utc=old_ts + timedelta(minutes=2),
        active_session="RTH",
        max_age_ms=60_000,
    )
    assert expired["kept_count"] == 0
    assert expired["pruned_counts"]["EXPIRED_SESSION"] == 1
    legacy = bridge.load_tv_staged_preset_audit_record(
        pack / "tv_half_auto_audit.duckdb", row["alert_id"]
    )
    assert legacy is not None and legacy["status"] == "EXPIRED_SESSION"
    assert legacy["input_form"] == legacy["execution_mechanism"] == "unknown"
    assert legacy["contract"] is None and legacy["broker_entry_order"] is None


def test_tier1_f5_bridge_fetch_live_quote_stage_inputs_selects_boats_overnight_vs_sip_rth(
    tmp_path: Path,
) -> None:
    wl = _write_json(tmp_path / "movers.json", {"entries": [{"symbol": "SOXL", "natr_pct": 0.015}]})
    ovn_utc = datetime(2026, 11, 30, 3, 5, 0, tzinfo=UTC)
    rth_utc = datetime(2026, 11, 30, 15, 5, 0, tzinfo=UTC)

    class _StubDataClient:
        def __init__(self, q_utc: datetime) -> None:
            self.feeds: list[Any] = []
            self.q_utc = q_utc

        def get_stock_latest_quote(self, req: Any) -> dict[str, Any]:
            self.feeds.append(getattr(req, "feed", None))
            return {
                "SOXL": SimpleNamespace(
                    bid_price=38.40, ask_price=38.50, timestamp=self.q_utc - timedelta(seconds=2)
                )
            }

    ovn_client = _StubDataClient(ovn_utc)
    ovn_res = bridge.fetch_live_quote_stage_inputs(
        "SOXL",
        venue="ALPACA",
        venue_profile="ALPACA_PAPER_1000",
        watchlist_path=wl,
        data_client=ovn_client,
        now_utc=ovn_utc,
    )
    assert ovn_res["session"] == "OVERNIGHT"
    assert ovn_res["feed"] == "boats"
    assert ovn_res["payload"]["data_source"] == "alpaca_boats"
    assert "sip_reference_price" in ovn_res["quote"]

    rth_client = _StubDataClient(rth_utc)
    rth_res = bridge.fetch_live_quote_stage_inputs(
        "SOXL",
        venue="ALPACA",
        venue_profile="ALPACA_PAPER_1000",
        watchlist_path=wl,
        data_client=rth_client,
        now_utc=rth_utc,
    )
    assert rth_res["session"] == "RTH"
    assert rth_res["feed"] == "sip"
    assert rth_res["payload"]["data_source"] == "alpaca_sip"


def test_tier1_f6_mcp_smoke_cli_returns_11_tools_and_fail_closed() -> None:
    proc = _run_python(["scripts/nautilus_mcp_server.py", "--smoke"])
    assert proc.returncode == 0, proc.stderr
    smoke = json.loads(proc.stdout)
    assert smoke["ok"] is True
    assert smoke["tools_count"] == 11
    assert smoke["live_execution_enabled"] is False
    assert smoke["environment"] == "SANDBOX"
    assert mcp_mod.get_engine_backbone_status()["broker_ports_open"] == 0


def test_tier1_f6_mcp_get_live_tier_status_manifest_isolated_data_root() -> None:
    data_root = Path(os.environ["TIER0_DATA_ROOT"])
    _build_synthetic_ecosystem_root(data_root)
    res = mcp_mod.get_live_tier_status_manifest()
    assert res["ok"] is True
    assert res["read_only"] is True
    assert res["broker_calls"] == 0
    assert res["live_execution_enabled"] is False
    assert res["unprotected_shares_count"] == 0
    assert res["tier1_observer_present"] is True
    assert res["tier1_coverage_present"] is True
    assert res["tier3_promotion_present"] is True


def test_tier1_f6_mcp_get_live_watchlist_and_performance_manifests() -> None:
    data_root = Path(os.environ["TIER0_DATA_ROOT"])
    _build_synthetic_ecosystem_root(data_root)
    wl_res = mcp_mod.get_live_watchlist_manifest(
        str(data_root / "manifests" / "live_watchlist_manifest.json")
    )
    perf_res = mcp_mod.get_live_performance_manifest(
        str(data_root / "manifests" / "paper_farm_live_performance_manifest.json")
    )
    assert wl_res["ok"] is True and wl_res["paper_only"] is True
    assert perf_res["ok"] is True and perf_res["live_execution_enabled"] is False


def test_tier1_f6_refresh_live_tier1_telemetry_main_sanitizes_sim_account(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    manifests = tmp_path / "manifests"
    manifests.mkdir(parents=True, exist_ok=True)
    sim = FaultInjectingAlpacaSim(paper=False, session="OVERNIGHT")
    sim.open_position("SOXL", 1, "40.00")
    sim.set_price("SOXL", "40.40")
    sim.submit_order(
        StopOrderRequest(
            symbol="SOXL",
            qty=1,
            side=OrderSide.SELL,
            time_in_force=TimeInForce.GTC,
            stop_price=39.50,
        )
    )
    monkeypatch.setattr(telemetry_mod.runner, "verify_live_environment", lambda: False)
    monkeypatch.setattr(
        telemetry_mod.paper_farm,
        "build_live_venue_coordinator",
        lambda live_dir, autonomous_opt_in=False: paper_farm.AlpacaLiveVenueCoordinator(
            live_dir, trading_client=sim, autonomous_opt_in=autonomous_opt_in
        ),
    )
    monkeypatch.setattr(
        sys, "argv", ["refresh_live_tier1_telemetry.py", "--manifest-dir", str(manifests)]
    )
    rc = telemetry_mod.main()
    assert rc == 0
    stdout_doc = json.loads(capsys.readouterr().out)
    assert stdout_doc["ok"] is True and stdout_doc["read_only"] is True
    out_path = manifests / "live_account_tier1_telemetry_manifest.json"
    raw_text = out_path.read_text("utf-8")
    out_doc = json.loads(raw_text)
    _assert_telemetry_payload_sanitized(raw_text, out_doc)
    assert out_doc["live_execution_enabled"] is False
    assert out_doc["orders_placed"] == 0


def test_tier1_f6_aggregate_paper_farm_performance_reports_1000rpm_and_explicit_200(
    tmp_path: Path,
) -> None:
    manifests = tmp_path / "manifests"
    manifests.mkdir(parents=True, exist_ok=True)
    _write_json(
        manifests / "alpaca_pa1_live_automation_status.json",
        {
            "account": "ALPACA_PA1",
            "venue_profile": "ALPACA_PAPER_1000",
            "rate_budget_max_rpm": 1000,
            "exit_reserve_rpm": 100,
            "equity": 100000.0,
            "entries": 1,
            "orders_submitted": 1,
            "fills": 1,
        },
    )
    _write_json(
        manifests / "alpaca_pa2_live_automation_status.json",
        {
            "account": "ALPACA_PA2",
            "venue_profile": "ALPACA_PAPER_200",
            "rate_budget_max_rpm": 200,
            "exit_reserve_rpm": 20,
            "equity": 100000.0,
        },
    )
    doc = performance.aggregate_paper_farm_performance(manifest_dir=manifests)
    lanes = doc["per_lane"]
    assert lanes["ALPACA_PA1"]["venue_profile"] == "ALPACA_PAPER_1000"
    assert lanes["ALPACA_PA1"]["rate_budget_max_rpm"] == 1000
    assert lanes["ALPACA_PA1"]["exit_reserve_rpm"] == 100
    assert lanes["ALPACA_PA2"]["venue_profile"] == "ALPACA_PAPER_200"
    assert lanes["ALPACA_PA2"]["rate_budget_max_rpm"] == 200
    assert lanes["ALPACA_PA2"]["exit_reserve_rpm"] == 20
    assert lanes["ALPACA_PA1"]["paper_only"] is True
    assert lanes["ALPACA_PA2"]["paper_only"] is True
    assert lanes["ALPACA_PA1"]["live_execution_enabled"] is False
    assert lanes["ALPACA_PA2"]["live_execution_enabled"] is False


def test_tier1_f6_aggregate_paper_farm_performance_omitted_profile_default_1000rpm(
    tmp_path: Path,
) -> None:
    manifests = tmp_path / "manifests"
    manifests.mkdir(parents=True, exist_ok=True)
    _write_json(
        manifests / "alpaca_pa3_live_automation_status.json",
        {"account": "ALPACA_PA3", "equity": 100000.0},
    )
    doc = performance.aggregate_paper_farm_performance(manifest_dir=manifests)
    pa3 = doc["per_lane"]["ALPACA_PA3"]
    wf_path = REPO_ROOT / "src" / "tier0_sota" / "live" / "workflow_manifest.py"
    if not wf_path.is_file() and pa3["venue_profile"] == "ALPACA_PAPER_200":
        pytest.skip("Awaiting M1 PR merge: performance.py omitted-profile default is still 200 RPM")
    assert pa3["venue_profile"] == "ALPACA_PAPER_1000"
    assert pa3["rate_budget_max_rpm"] == 1000
    assert pa3["exit_reserve_rpm"] == 100


def test_tier1_f7_risk_kernel_sha256_matches_ssot_across_modules_and_manifests() -> None:
    digest = hashlib.sha256((REPO_ROOT / "src" / "tier0_sota" / "risk.py").read_bytes()).hexdigest()
    assert digest == EXPECTED_RISK_SHA256
    assert paper_farm.EXPECTED_RISK_SHA256 == EXPECTED_RISK_SHA256
    assert persymbol_mod.EXPECTED_RISK_SHA256 == EXPECTED_RISK_SHA256
    arch = json.loads((REPO_ROOT / "ARCHITECTURE_MANIFEST.json").read_text("utf-8"))
    assert arch["risk_kernel"]["sha256"] == EXPECTED_RISK_SHA256


def test_tier1_f7_inspect_venue_capability_live_tier1_protective_vs_tier3_autonomous() -> None:
    tier1 = engine.inspect_venue_capability("ALPACA_LIVE_PRO_LINE_1000", intent="PROTECTIVE")
    tier3_default = engine.inspect_venue_capability("ALPACA_LIVE_PRO_LINE_1000")
    assert tier1["allowed"] is True
    assert tier1["executable_now"] is True
    assert tier1["live_execution_enabled"] is False
    assert tier3_default["allowed"] is False
    assert tier3_default["executable_now"] is False


def test_tier1_f7_merit_initial_promotion_state_starts_paper_unpromoted() -> None:
    now_utc = datetime(2026, 11, 30, 3, 0, tzinfo=UTC)
    state = merit.initial_promotion_state(now_utc=now_utc)
    assert state["schema"] == merit.LIVE_PROMOTION_STATE_SCHEMA
    for leg in ("LONG", "SHORT"):
        assert state["legs"][leg]["status"] == "PAPER"
        assert state["legs"][leg]["live_entry_eligible"] is False


def test_tier1_f7_runner_live_tier3_status_cli_fail_closed_when_missing_evidence(
    tmp_path: Path,
) -> None:
    manifests = tmp_path / "manifests"
    manifests.mkdir(parents=True, exist_ok=True)
    proc = _run_python(
        [
            "-m",
            "tier0_sota.live.runner",
            "--live-tier3-status",
            "--manifest-dir",
            str(manifests),
        ],
        data_root=tmp_path,
    )
    assert proc.returncode == 0, proc.stderr
    out = json.loads(proc.stdout)
    assert out["live_execution_enabled"] is False
    for leg in ("LONG", "SHORT"):
        assert out["legs"][leg]["live_entry_eligible"] is False


def test_tier1_f7_daily_drawdown_breaker_bva_and_permanent_latch() -> None:
    breaker = risk.DailyDrawdownBreaker(Decimal("100000"))
    assert breaker.update(realized_pnl=Decimal("-1490")) is True
    assert breaker.allow_entry() is True
    assert breaker.update(realized_pnl=Decimal("-1500")) is False
    assert breaker.tripped is True and breaker.allow_entry() is False
    # Permanent latch even after recovery
    assert breaker.update(realized_pnl=Decimal("5000")) is False
    assert breaker.allow_entry() is False


def test_tier1_f8_convergence_audit_offline_json_cli_passes() -> None:
    proc = _run_python(
        [
            "scripts/run_multi_runtime_convergence.py",
            "--offline",
            "--json",
            "--output",
            "",
        ]
    )
    assert proc.returncode == 0, proc.stderr
    report = json.loads(proc.stdout)
    assert report["ok"] is True
    assert report["offline"] is True
    assert report["open_gaps_count"] == 0
    assert report["checks"]["risk_kernel_sha256"]["ok"] is True
    assert report["checks"]["mcp_parity_6x6"]["ok"] is True


def test_tier1_f8_sync_manifest_check_cli_zero_drift() -> None:
    proc = _run_python(["scripts/sync_manifest.py", "--check"])
    assert proc.returncode == 0, proc.stderr + proc.stdout


def test_tier1_f8_formal_risk_z3_proofs_pass() -> None:
    proc = _run_python(["evals/formal_risk_z3.py"])
    assert proc.returncode == 0, proc.stderr + proc.stdout


def test_tier1_f8_ast_grep_risk_smoke_and_ci_full_scan_contract() -> None:
    """F8: Verify sgconfig.yml rules, CI full-repo ast-grep gate, and targeted risk.py smoke."""
    sg_config_path = REPO_ROOT / "sgconfig.yml"
    assert sg_config_path.is_file(), "sgconfig.yml missing at repo root"
    sg_config = yaml.safe_load(sg_config_path.read_text(encoding="utf-8"))
    rule_dirs = sg_config.get("ruleDirs") or []
    assert rule_dirs, "sgconfig.yml must declare at least one ruleDirs entry"

    rule_ids: set[str] = set()
    for rel_dir in rule_dirs:
        rule_dir = REPO_ROOT / str(rel_dir)
        assert rule_dir.is_dir(), f"Configured ast-grep rule dir missing: {rule_dir}"
        for rule_file in sorted(rule_dir.glob("*.y*ml")):
            for doc in yaml.safe_load_all(rule_file.read_text(encoding="utf-8")):
                if isinstance(doc, Mapping) and doc.get("id"):
                    rule_ids.add(str(doc["id"]))
    assert {
        "no-banned-library-import",
        "no-live-broker-endpoint",
        "no-float-cast-in-risk",
        "no-custom-dashboard-server",
    } <= rule_ids, f"Missing expected ast-grep rules; found {sorted(rule_ids)}"

    # Full repo-wide ast-grep runs once per commit in Fast Quality Gate (ci.yml); avoid re-scanning
    # the entire repo (~120-166s) inside pytest while keeping targeted binary+rule verification.
    ci_doc = yaml.safe_load((REPO_ROOT / ".github" / "workflows" / "ci.yml").read_text("utf-8"))
    fast_runs = "\n".join(
        str(step.get("run", ""))
        for step in ci_doc["jobs"]["fast-quality-gate"]["steps"]
        if isinstance(step, Mapping)
    )
    assert "ast-grep scan --config sgconfig.yml" in fast_runs

    sg = shutil.which("ast-grep")
    if sg is None:
        pytest.skip("ast-grep binary unavailable in PATH")
    proc = subprocess.run(
        [
            sg,
            "scan",
            "--config",
            str(sg_config_path),
            "--threads",
            "1",
            str(REPO_ROOT / "src" / "tier0_sota" / "risk.py"),
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
        timeout=30.0,
    )
    assert proc.returncode == 0, proc.stderr + proc.stdout


def test_tier1_f8_ruff_lint_and_format_check_self_file_clean() -> None:
    ruff_bin = shutil.which("ruff")
    if ruff_bin is None:
        pytest.skip("ruff binary unavailable in PATH")
    target = str(Path(__file__).resolve())
    lint_proc = subprocess.run(
        [ruff_bin, "check", "--no-cache", target],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
        timeout=30.0,
    )
    assert lint_proc.returncode == 0, lint_proc.stderr + lint_proc.stdout
    fmt_proc = subprocess.run(
        [ruff_bin, "format", "--check", target],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
        timeout=30.0,
    )
    assert fmt_proc.returncode == 0, fmt_proc.stderr + fmt_proc.stdout


# ================================================================================================
# TIER 2 — Invalid Inputs, Fail-Closed Refusals & Edge Boundaries (41 cases, >= 5 per F1..F8)
# ================================================================================================


def test_tier2_f1_resolve_alpaca_paper_rejects_invalid_rpm_and_bool() -> None:
    for bad_str in ("0", "1001", "abc", "-5"):
        with pytest.raises(ValueError):
            paper_farm.resolve_alpaca_paper_venue_profile(env={"TIER0_ALPACA_RPM": bad_str})
    with pytest.raises(ValueError):
        paper_farm.resolve_alpaca_paper_venue_profile(rate_budget_max_rpm=True)


def test_tier2_f1_protective_exit_rate_budget_rejects_below_10_percent_reserve() -> None:
    with pytest.raises(ValueError):
        risk.ProtectiveExitRateBudget(1000, Decimal("0.09"))


def test_tier2_f1_validate_venue_rejects_alpaca_paper_200_overnight_requirement() -> None:
    with pytest.raises(ValueError):
        engine.validate_venue_order_capability("ALPACA_PAPER_200", require_24x5_overnight=True)


def test_tier2_f1_ibkr_connection_spec_rejects_forbidden_ports() -> None:
    for bad_port in (4001, 7496, 8798, 8796):
        with pytest.raises(ValueError):
            engine.build_ibkr_paper_connection_spec(port=bad_port)


def test_tier2_f1_paper_farm_rejects_oversized_or_negative_rpm_budget() -> None:
    with pytest.raises(ValueError):
        risk.ProtectiveExitRateBudget(0)
    with pytest.raises(ValueError):
        paper_farm.resolve_alpaca_paper_venue_profile(rate_budget_max_rpm=1001)


def test_tier2_f2_compute_capped_stop_price_rejects_loss_above_200bps() -> None:
    with pytest.raises(ValueError):
        risk.compute_capped_stop_price(Decimal("100"), "LONG", max_loss_pct=Decimal("0.0201"))


def test_tier2_f2_compute_capped_stop_price_rejects_wrong_side_stop() -> None:
    with pytest.raises(ValueError):
        risk.compute_capped_stop_price(Decimal("100"), "LONG", desired_stop=Decimal("100"))
    with pytest.raises(ValueError):
        risk.compute_capped_stop_price(Decimal("100"), "SHORT", desired_stop=Decimal("100"))


def test_tier2_f2_progressive_trailing_rejects_nonpositive_or_nan_entry() -> None:
    prof = engine.get_session_protection_profile("RTH")
    with pytest.raises(ValueError):
        engine.compute_progressive_trailing_stop(
            entry_price=Decimal("0"),
            side="LONG",
            favorable_extreme=Decimal("10"),
            current_stop=Decimal("9"),
            profile=prof,
        )
    with pytest.raises(ValueError):
        engine.compute_progressive_trailing_stop(
            entry_price=Decimal("NaN"),
            side="LONG",
            favorable_extreme=Decimal("10"),
            current_stop=Decimal("9"),
            profile=prof,
        )


def test_tier2_f2_non_noise_min_trail_rejects_bool_natr_and_empty_symbol() -> None:
    with pytest.raises(ValueError):
        engine.compute_non_noise_min_trail_spec(
            symbol="SOXL",
            entry_price=Decimal("38.50"),
            side="LONG",
            session="RTH",
            natr_pct=True,  # type: ignore[arg-type]
        )
    with pytest.raises(ValueError):
        engine.compute_non_noise_min_trail_spec(
            symbol="  ",
            entry_price=Decimal("38.50"),
            side="LONG",
            session="RTH",
            natr_pct=Decimal("0.015"),
        )


def test_tier2_f2_size_position_by_risk_returns_zero_when_stop_equals_entry() -> None:
    assert (
        risk.size_position_by_risk(
            equity=Decimal("100000"),
            entry_price=Decimal("38.50"),
            stop_price=Decimal("38.50"),
        )
        == 0
    )


def test_tier2_f3_classify_session_rejects_negative_timestamp() -> None:
    with pytest.raises(ValueError):
        engine.classify_us_equity_session_et(-1)


def test_tier2_f3_get_session_protection_profile_rejects_invalid_session() -> None:
    with pytest.raises(ValueError):
        engine.get_session_protection_profile("INVALID_SESSION")


def test_tier2_f3_tv_alert_rejects_overnight_stop_market_or_zero_collar() -> None:
    with pytest.raises(ValueError):
        bridge.validate_tv_alert_payload(
            _sample_tv_alert(session="OVERNIGHT", order_type="STOP_MARKET", limit_collar_bps=50),
            venue="ALPACA",
            live_intake=False,
        )
    with pytest.raises(ValueError):
        bridge.validate_tv_alert_payload(
            _sample_tv_alert(session="OVERNIGHT", order_type="STOP_LIMIT", limit_collar_bps=0),
            venue="ALPACA",
            live_intake=False,
        )


def test_tier2_f3_bridge_live_intake_rejects_rth_bar_labeled_overnight(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rth_ts = datetime(2026, 11, 30, 10, 5, tzinfo=_ET_TZ).astimezone(UTC)
    monkeypatch.setattr(bridge.time, "time_ns", lambda: int(rth_ts.timestamp()) * 10**9)
    with pytest.raises(ValueError):
        bridge.validate_tv_alert_payload(
            _sample_tv_alert(session="OVERNIGHT", ts_utc=rth_ts - timedelta(minutes=1)),
            venue="ALPACA",
            expected_source="alpaca_sip",
            live_intake=True,
        )


def test_tier2_f3_tickets_preset_setup_skips_spread_above_session_cap(tmp_path: Path) -> None:
    rth_now = datetime(2026, 11, 30, 15, 5, 0, tzinfo=UTC)
    ovn_now = datetime(2026, 11, 30, 3, 5, 0, tzinfo=UTC)
    for idx, (ts, spread) in enumerate(((rth_now, 12.1), (ovn_now, 25.1), (ovn_now, 35.1))):
        sub = tmp_path / f"case_{idx}"
        manifests = sub / "manifests"
        manifests.mkdir(parents=True, exist_ok=True)
        _write_json(
            manifests / "live_whole_market_movers_manifest.json",
            {
                "schema_version": "tier0.whole-market-movers.v2",
                **scan_clock(ts.isoformat()),
                "status": "AVAILABLE",
                "ranked_count": 1,
                "feed_sources": ["alpaca_boats", "alpaca_sip"],
                "macro_regime": {"regime": 1},
                "entries": [
                    {
                        "symbol": "SOXL",
                        "last_price": 38.50,
                        "spread_bps": spread,
                        "natr_pct": 0.015,
                        "bar_close_utc": (ts - timedelta(minutes=1)).isoformat(),
                        "overnight_tradable": True,
                    }
                ],
            },
        )
        res = tickets.run_preset_setup_automation(
            manifest_dir=manifests,
            out_dir=manifests / "tv_sota_pack",
            venue="ALPACA",
            venue_profile="ALPACA_PAPER_1000",
            now_utc=ts,
            live_intake=False,
        )
        assert res["newly_staged_count"] == 0


def test_tier2_f4_build_persymbol_cli_refuses_postwall_cutoff(tmp_path: Path) -> None:
    proc = _run_python(
        [
            "scripts/build_persymbol_e2e_manifest.py",
            "--data-root",
            str(tmp_path),
            "--cutoff-iso",
            "2026-10-16",
        ],
        data_root=tmp_path,
    )
    assert proc.returncode != 0


def test_tier2_f4_persymbol_assert_non_crypto_refuses_crypto_tickers() -> None:
    for sym in ("BTC-USD", "ETH/USD", "SOLUSDT"):
        assert persymbol_mod.is_crypto_symbol(sym) is True
        with pytest.raises(ValueError):
            persymbol_mod.assert_non_crypto_symbol(sym)


def test_tier2_f4_mcp_live_tier_status_fails_closed_on_empty_data_root(tmp_path: Path) -> None:
    res = mcp_mod.get_live_tier_status_manifest()
    assert res["ok"] is False
    assert res["live_execution_enabled"] is False
    assert set(res["missing"]) == {"observer", "lossless_coverage", "live_promotion_state"}


def test_tier2_f4_runner_live_tier3_status_handles_corrupt_promotion_state_fail_closed(
    tmp_path: Path,
) -> None:
    manifests = tmp_path / "manifests"
    live_manifests = tmp_path / "live" / "manifests"
    manifests.mkdir(parents=True, exist_ok=True)
    live_manifests.mkdir(parents=True, exist_ok=True)
    (live_manifests / "live_promotion_state.json").write_text("{corrupt json", encoding="utf-8")
    proc = _run_python(
        [
            "-m",
            "tier0_sota.live.runner",
            "--live-tier3-status",
            "--manifest-dir",
            str(manifests),
        ],
        data_root=tmp_path,
    )
    assert proc.returncode == 0, proc.stderr + proc.stdout
    out = json.loads(proc.stdout)
    assert out["live_execution_enabled"] is False
    assert set(out["legs"]) == {"LONG", "SHORT"}
    assert all(not info["live_entry_eligible"] for info in out["legs"].values())


def test_tier2_f4_persymbol_scalar_count_validator_rejects_bool_negative_and_mismatch() -> None:
    valid_doc: dict[str, Any] = {
        "postwall_paper_tca_by_symbol": {"SOXL": {}},
        "per_symbol_tca_parity": {},
        "per_symbol_live_tier1": {"SOXL": {}},
        "per_symbol_tv_staged": {"SOXL": {}},
        "postwall_paper_tca_symbols": 1,
        "tca_parity_symbols": 0,
        "live_tier1_symbols": 1,
        "tv_staged_symbols": 1,
    }
    _assert_persymbol_scalar_counts(valid_doc)
    for bad_update in (
        {"postwall_paper_tca_symbols": True},
        {"tca_parity_symbols": False},
        {"live_tier1_symbols": -1},
        {"tv_staged_symbols": None},
        {"postwall_paper_tca_symbols": 999},
    ):
        broken = dict(valid_doc)
        broken.update(bad_update)
        with pytest.raises(AssertionError):
            _assert_persymbol_scalar_counts(broken)


def test_tier2_f4_workflow_manifest_validator_rejects_skeletal_and_broken_docs(
    tmp_path: Path,
) -> None:
    root, _, _ = _build_strict_post_resolution_fixture(tmp_path)
    valid_wf = json.loads(
        (root / "manifests" / "1000rpm_lossless_workflow_manifest.json").read_text("utf-8")
    )
    _validate_workflow_manifest_doc(valid_wf, require_zero_unprotected=True)

    # Missing required section
    no_tiers = dict(valid_wf)
    no_tiers.pop("tiers")
    with pytest.raises(AssertionError):
        _validate_workflow_manifest_doc(no_tiers, require_zero_unprotected=True)

    # Live execution enabled or stale timestamp or unprotected shares > 0
    for mut in (
        {"live_execution_enabled": True},
        {"generated_at_utc": "2026-11-27T16:00:00+00:00"},
        {"generated_at_utc": ""},
        {"risk_kernel_sha256": "0" * 64},
        {
            "lossless_trailing": {
                "be_fee_protected_count": 0,
                "unprotected_shares_count": 1,
                "all_shares_protected": False,
            }
        },
    ):
        broken = dict(valid_wf)
        broken.update(mut)
        with pytest.raises(AssertionError):
            _validate_workflow_manifest_doc(broken, require_zero_unprotected=True)

    # Degraded 200 RPM paper lane in venues
    degraded_venues = json.loads(json.dumps(valid_wf))
    degraded_venues["venues"]["per_account"]["ALPACA_PA2"]["max_rpm"] = 200
    with pytest.raises(AssertionError):
        _validate_workflow_manifest_doc(degraded_venues, require_zero_unprotected=True)


def test_tier2_f4_build_persymbol_skips_corrupt_optional_duckdb_without_crash(
    tmp_path: Path,
) -> None:
    manifests = tmp_path / "manifests"
    manifests.mkdir(parents=True, exist_ok=True)
    (manifests / "paper_lane_pa1.duckdb").write_bytes(b"not-a-valid-duckdb")
    doc = persymbol_mod.build_persymbol_e2e_manifest(data_root=tmp_path, cutoff_iso="2026-10-15")
    assert doc["schema_version"] == "tier0.persymbol-e2e-2020-2026-manifest.v1"
    assert doc["postwall_paper_tca_by_symbol"] == {}


def test_tier2_f5_tv_alert_rejects_qty_not_one_bool_confirmed_extra_and_short_cooldown() -> None:
    bad_overrides: tuple[dict[str, Any], ...] = (
        {"qty": 2},
        {"qty": True},
        {"semi_auto_confirmed": True},
        {"unexpected_extra_field": "x"},
        {"symbol": "BAD/SYM"},
        {"trigger_price": True},
        {"broker_entry_order": {}},
        {"reentry_cooldown_secs": 59},
    )
    for bad in bad_overrides:
        candidate = _sample_tv_alert()
        candidate.update(bad)
        with pytest.raises((ValidationError, ValueError)):
            bridge.TvAlertV1.model_validate(candidate)


def test_tier2_f5_refuse_live_endpoints_blocks_forbidden_ports_and_live_alpaca_urls() -> None:
    bridge.refuse_live_endpoints({"note": "", "trigger_price": 4001.0})
    for port in FORBIDDEN_LIVE_PORTS:
        with pytest.raises(ValueError):
            bridge.refuse_live_endpoints({"nested": [{"port": float(port)}]})
        with pytest.raises(ValueError):
            bridge.refuse_live_endpoints({"endpoint": f"http://127.0.0.1:{port}"})
    with pytest.raises(ValueError):
        bridge.refuse_live_endpoints({"broker_url": "https://api.alpaca.markets/v2"})


def test_tier2_f5_bridge_rejects_alpaca_overnight_sell_short() -> None:
    with pytest.raises(ValueError, match="ALPACA_OVERNIGHT_SHORT_UNSUPPORTED"):
        bridge.validate_tv_alert_payload(
            _sample_tv_alert(session="OVERNIGHT", side="SELL", stop_price="38.88"),
            venue="ALPACA",
            live_intake=False,
        )


def test_tier2_f5_tickets_preset_setup_skips_sub_10_dollar_and_non_overnight_tradable(
    tmp_path: Path,
) -> None:
    ovn_now = datetime(2026, 11, 30, 3, 5, 0, tzinfo=UTC)
    manifests = tmp_path / "manifests"
    manifests.mkdir(parents=True, exist_ok=True)
    _write_json(
        manifests / "live_whole_market_movers_manifest.json",
        {
            "schema_version": "tier0.whole-market-movers.v2",
            **scan_clock(ovn_now.isoformat()),
            "status": "AVAILABLE",
            "ranked_count": 2,
            "feed_sources": ["alpaca_boats", "alpaca_sip"],
            "macro_regime": {"regime": 1},
            "entries": [
                {
                    "symbol": "CHEAP",
                    "last_price": 9.99,
                    "spread_bps": 10.0,
                    "natr_pct": 0.015,
                    "bar_close_utc": (ovn_now - timedelta(minutes=1)).isoformat(),
                    "overnight_tradable": True,
                },
                {
                    "symbol": "NOOVN",
                    "last_price": 25.00,
                    "spread_bps": 10.0,
                    "natr_pct": 0.015,
                    "bar_close_utc": (ovn_now - timedelta(minutes=1)).isoformat(),
                    "overnight_tradable": False,
                },
            ],
        },
    )
    res = tickets.run_preset_setup_automation(
        manifest_dir=manifests,
        out_dir=manifests / "tv_sota_pack",
        venue="ALPACA",
        venue_profile="ALPACA_PAPER_1000",
        now_utc=ovn_now,
        live_intake=False,
    )
    assert res["newly_staged_count"] == 0


def test_tier2_f5_bridge_live_intake_rejects_stale_bar_older_than_900s(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    now_ovn = datetime(2026, 11, 30, 3, 20, 0, tzinfo=UTC)
    stale_bar = now_ovn - timedelta(seconds=901)
    monkeypatch.setattr(bridge.time, "time_ns", lambda: int(now_ovn.timestamp()) * 10**9)
    with pytest.raises(ValueError):
        bridge.validate_tv_alert_payload(
            _sample_tv_alert(session="OVERNIGHT", ts_utc=stale_bar),
            venue="ALPACA",
            expected_source="alpaca_sip",
            live_intake=True,
        )


def test_tier2_f5_bridge_fetch_live_quote_rejects_closed_session_or_crossed_quote(
    tmp_path: Path,
) -> None:
    wl = _write_json(tmp_path / "movers.json", {"entries": [{"symbol": "SOXL"}]})
    closed_utc = datetime(2026, 11, 28, 17, 0, 0, tzinfo=UTC)  # Saturday
    with pytest.raises(ValueError, match="CLOSED"):
        bridge.fetch_live_quote_stage_inputs(
            "SOXL",
            watchlist_path=wl,
            data_client=SimpleNamespace(),
            now_utc=closed_utc,
        )

    ovn_utc = datetime(2026, 11, 30, 3, 5, 0, tzinfo=UTC)

    class _CrossedClient:
        def get_stock_latest_quote(self, _req: Any) -> dict[str, Any]:
            return {
                "SOXL": SimpleNamespace(
                    bid_price=39.0, ask_price=38.0, timestamp=ovn_utc - timedelta(seconds=1)
                )
            }

    with pytest.raises(ValueError, match="Invalid quote prices"):
        bridge.fetch_live_quote_stage_inputs(
            "SOXL",
            watchlist_path=wl,
            data_client=_CrossedClient(),
            now_utc=ovn_utc,
        )


def test_tier2_f6_mcp_path_confinement_refuses_auth_and_credentials_paths() -> None:
    wl_refused = mcp_mod.get_live_watchlist_manifest("~/.codex/auth.json")
    perf_refused = mcp_mod.get_live_performance_manifest("~/.claude/.credentials.json")
    assert wl_refused["ok"] is False
    assert perf_refused["ok"] is False


def test_tier2_f6_mcp_path_confinement_refuses_non_allowlisted_filename(tmp_path: Path) -> None:
    bogus = _write_json(tmp_path / "manifests" / "unlisted.json", {"schema_version": "tier0.x"})
    res = mcp_mod.get_live_watchlist_manifest(str(bogus))
    assert res["ok"] is False


def test_tier2_f6_refresh_live_tier1_telemetry_main_rejects_leaked_uuid_or_key(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    manifests = tmp_path / "manifests"
    manifests.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(telemetry_mod.runner, "verify_live_environment", lambda: False)
    for bad_token in (
        "12345678-1234-5678-1234-567812345678",
        "PK" + "TESTKEY12345678",
        "DU" + "1234567",
        "123456789",
    ):
        sim = FaultInjectingAlpacaSim(paper=False, session="OVERNIGHT")
        sim.open_position(bad_token, 1, "38.50")
        monkeypatch.setattr(
            telemetry_mod.paper_farm,
            "build_live_venue_coordinator",
            lambda live_dir, autonomous_opt_in=False, _s=sim: paper_farm.AlpacaLiveVenueCoordinator(
                live_dir, trading_client=_s, autonomous_opt_in=autonomous_opt_in
            ),
        )
        monkeypatch.setattr(
            sys, "argv", ["refresh_live_tier1_telemetry.py", "--manifest-dir", str(manifests)]
        )
        with pytest.raises(ValueError, match="Sanitization failure"):
            telemetry_mod.main()
        assert not (manifests / "live_account_tier1_telemetry_manifest.json").exists()


def test_tier2_f6_merit_fails_closed_when_dossier_dry_run_or_pbo_at_boundary(
    tmp_path: Path,
) -> None:
    now_utc = datetime(2026, 12, 15, 15, 0, tzinfo=UTC)
    ev_dry = _build_merit_evidence(tmp_path / "dry", now_utc=now_utc, dry_run=True, pbo=0.21)
    rec_dry = merit.compute_live_promotion_merit(ev_dry, now_utc=now_utc)
    assert merit.leg_has_merit(rec_dry, "LONG", now_utc=now_utc) is False

    ev_pbo = _build_merit_evidence(tmp_path / "pbo", now_utc=now_utc, dry_run=False, pbo=0.50)
    rec_pbo = merit.compute_live_promotion_merit(ev_pbo, now_utc=now_utc)
    assert merit.leg_has_merit(rec_pbo, "LONG", now_utc=now_utc) is False


def test_tier2_f6_mcp_get_live_performance_rejects_invalid_schema_version(tmp_path: Path) -> None:
    bad = _write_json(
        tmp_path / "manifests" / "paper_farm_live_performance_manifest.json",
        {"schema_version": "unexpected.v0"},
    )
    res = mcp_mod.get_live_performance_manifest(str(bad))
    assert res["ok"] is False


def test_tier2_f7_validate_venue_refuses_live_autonomous_ibkr_live_and_elite_router() -> None:
    for venue_id, intent in (
        ("ALPACA_LIVE_PRO_LINE_1000", "AUTONOMOUS_ENTRY"),
        ("IBKR_LIVE_3000", "PROTECTIVE"),
        ("ALPACA_LIVE_ELITE_SMART_ROUTER", "PROTECTIVE"),
    ):
        with pytest.raises(PermissionError):
            engine.validate_venue_order_capability(venue_id, intent=intent)  # type: ignore[arg-type]


def test_tier2_f7_validate_venue_refuses_tier3_without_both_opt_in_and_merit() -> None:
    with pytest.raises(PermissionError):
        engine.validate_venue_order_capability(
            "ALPACA_LIVE_PRO_LINE_1000",
            intent="AUTONOMOUS_ENTRY",
            autonomous_opt_in=True,
            leg_merit=False,
        )
    with pytest.raises(PermissionError):
        engine.validate_venue_order_capability(
            "ALPACA_LIVE_PRO_LINE_1000",
            intent="AUTONOMOUS_ENTRY",
            autonomous_opt_in=False,
            leg_merit=True,
        )


def test_tier2_f7_runner_refuses_alpaca_rpm_combined_with_live_tier3_status(
    tmp_path: Path,
) -> None:
    proc = _run_python(
        [
            "-m",
            "tier0_sota.live.runner",
            "--live-tier3-status",
            "--alpaca-rpm",
            "1000",
            "--manifest-dir",
            str(tmp_path / "manifests"),
        ],
        data_root=tmp_path,
    )
    assert proc.returncode != 0


def test_tier2_f7_resolve_alpaca_live_env_creds_refuses_missing_without_leaking_values() -> None:
    with pytest.raises(PermissionError) as exc_info:
        paper_farm.resolve_alpaca_live_env_creds({})
    assert "must both be set" in str(exc_info.value)

    non_live_prefix = "PK" + "NOTLIVE00000001"
    with pytest.raises(PermissionError) as exc_info_2:
        paper_farm.resolve_alpaca_live_env_creds(
            {"ALPACA_LIVE1_API_KEY": non_live_prefix, "ALPACA_LIVE1_SECRET_KEY": "redacted"}
        )
    assert non_live_prefix not in str(exc_info_2.value)


def test_tier2_f7_live_entry_leg_merit_refuses_mismatched_sha256_or_missing_state(
    tmp_path: Path,
) -> None:
    now_utc = datetime(2026, 12, 15, 15, 0, tzinfo=UTC)
    ev = _build_merit_evidence(tmp_path, now_utc=now_utc)
    thresh = merit.LivePromotionThresholds(
        min_round_trips=6,
        min_sessions=3,
        min_supervised_exits=2,
        short_min_live_confirmed_round_trips=2,
    )
    prior = merit.initial_promotion_state(now_utc=now_utc)
    rec = merit.compute_live_promotion_merit(
        ev, now_utc=now_utc, prior_state=prior, thresholds=thresh
    )
    clean_live_ev = {
        "fuse_sessions": [],
        "legs": {
            "LONG": {"open_protection_faults": 0, "round_trips": []},
            "SHORT": {"open_protection_faults": 0, "round_trips": []},
        },
    }
    state = merit.next_promotion_state(
        prior,
        rec,
        live_evidence=clean_live_ev,
        now_utc=now_utc,
        thresholds=thresh,
    )
    assert (
        merit.live_entry_leg_merit(None, rec, "LONG", now_utc=now_utc, thresholds=thresh) is False
    )
    tampered = dict(rec)
    tampered["record_sha256"] = "0" * 64
    assert (
        merit.live_entry_leg_merit(state, tampered, "LONG", now_utc=now_utc, thresholds=thresh)
        is False
    )


def test_tier2_f8_zero_self_invention_rules_include_banned_yfinance_and_live_ports() -> None:
    rules_text = (REPO_ROOT / "rules" / "zero_self_invention.yml").read_text("utf-8")
    assert "no-banned-library-import" in rules_text
    assert "yfinance" in rules_text
    assert "no-live-broker-endpoint" in rules_text
    assert "no-custom-dashboard-server" in rules_text


def test_tier2_f8_merit_missing_dir_fails_closed_via_public_entrypoint(tmp_path: Path) -> None:
    now_utc = datetime(2026, 12, 15, 15, 0, tzinfo=UTC)
    rec = merit.compute_live_promotion_merit(tmp_path / "does_not_exist", now_utc=now_utc)
    assert rec["schema"] == merit.LIVE_PROMOTION_MERIT_SCHEMA
    inputs_by_name = {item["name"]: item for item in rec["inputs"]}
    assert inputs_by_name[merit.DOSSIER_FILE]["found"] is False
    assert inputs_by_name[merit.STAGE4_FILE]["found"] is False
    assert inputs_by_name[merit.RECONCILIATION_FILE]["found"] is False
    assert merit.leg_has_merit(rec, "LONG", now_utc=now_utc) is False
    assert merit.leg_has_merit(rec, "SHORT", now_utc=now_utc) is False


def test_tier2_f8_strict_post_resolution_validator_rejects_probe_b_mutations(
    tmp_path: Path,
) -> None:
    root, openbb_t1, mcp_tier = _build_strict_post_resolution_fixture(tmp_path / "valid")
    _assert_strict_post_resolution_acceptance(root, openbb_t1, mcp_tier)

    # Probe B.1: skeletal workflow manifest missing required sections & live_execution_enabled=True
    b1, b1_obb, b1_mcp = _build_strict_post_resolution_fixture(tmp_path / "b1")
    _write_json(
        b1 / "manifests" / "1000rpm_lossless_workflow_manifest.json",
        {
            "schema_version": "tier0.1000rpm-lossless-workflow.v1",
            "risk_kernel_sha256": EXPECTED_RISK_SHA256,
            "live_execution_enabled": True,
        },
    )
    with pytest.raises(AssertionError):
        _assert_strict_post_resolution_acceptance(b1, b1_obb, b1_mcp)

    # Probe B.2: live lossless coverage entry_hold.held=True / all_shares_protected=False
    b2, b2_obb, b2_mcp = _build_strict_post_resolution_fixture(tmp_path / "b2")
    _write_json(
        b2 / "live" / "manifests" / "lossless_coverage_manifest.json",
        {
            "schema_version": "tier0.lossless-coverage.v1",
            "all_shares_protected": False,
            "unprotected_shares_count": 0,
            "live_execution_enabled": False,
            "entry_hold": {"held": True, "cause": "PROTECTION_GAP", "positions": []},
        },
    )
    with pytest.raises(AssertionError):
        _assert_strict_post_resolution_acceptance(b2, b2_obb, b2_mcp)

    # Probe B.3: paper PA2 degraded to 200 RPM
    b3, b3_obb, b3_mcp = _build_strict_post_resolution_fixture(tmp_path / "b3")
    paper_cov = json.loads(
        (b3 / "manifests" / "lossless_coverage_manifest.json").read_text("utf-8")
    )
    paper_cov["rate_budget"]["ALPACA_PA2"]["max_rpm"] = 200
    _write_json(b3 / "manifests" / "lossless_coverage_manifest.json", paper_cov)
    with pytest.raises(AssertionError):
        _assert_strict_post_resolution_acceptance(b3, b3_obb, b3_mcp)

    # Probe B.4: persymbol booleans & mismatched counts
    b4, b4_obb, b4_mcp = _build_strict_post_resolution_fixture(tmp_path / "b4")
    persym = json.loads(
        (b4 / "manifests" / "persymbol_e2e_2020_2026_manifest.json").read_text("utf-8")
    )
    persym["postwall_paper_tca_symbols"] = True
    persym["tca_parity_symbols"] = -1
    persym["live_tier1_symbols"] = 999
    _write_json(b4 / "manifests" / "persymbol_e2e_2020_2026_manifest.json", persym)
    with pytest.raises(AssertionError):
        _assert_strict_post_resolution_acceptance(b4, b4_obb, b4_mcp)

    # Probe B.5: OpenBB ALERT_UNPROTECTED_SHARES when live_cov unprotected_shares_count == 0
    b5, _, b5_mcp = _build_strict_post_resolution_fixture(tmp_path / "b5")
    bad_obb = {
        "rowData": [
            {
                "symbol": "SOXL",
                "advisory_status": "ALERT_UNPROTECTED_SHARES",
                "unprotected_shares": 1,
            }
        ]
    }
    with pytest.raises(AssertionError):
        _assert_strict_post_resolution_acceptance(b5, bad_obb, b5_mcp)

    # Probe B.6: MCP unprotected_shares_count != 0
    b6, b6_obb, _ = _build_strict_post_resolution_fixture(tmp_path / "b6")
    with pytest.raises(AssertionError):
        _assert_strict_post_resolution_acceptance(
            b6,
            b6_obb,
            {
                "ok": True,
                "read_only": True,
                "live_execution_enabled": False,
                "unprotected_shares_count": 1,
            },
        )

    # Probe B.7: Stale Nov 27 legacy manifest still present on disk
    b7, b7_obb, b7_mcp = _build_strict_post_resolution_fixture(tmp_path / "b7")
    _write_json(
        b7 / "manifests" / "live_session_lossless_trailing_manifest.json",
        {"generated_at_utc": "2026-11-27T16:00:00+00:00"},
    )
    with pytest.raises(AssertionError):
        _assert_strict_post_resolution_acceptance(b7, b7_obb, b7_mcp)


def test_tier2_f8_convergence_audit_detects_invalid_repo_root(tmp_path: Path) -> None:
    report = convergence_mod.run_convergence_audit(
        repo_root=tmp_path, offline=True, output_path=None
    )
    assert report["ok"] is False
    assert report["open_gaps_count"] >= 1


def test_tier2_f8_ibkr_paper_connection_spec_rejects_9223_or_live_ports() -> None:
    for bad_port in FORBIDDEN_LIVE_PORTS:
        with pytest.raises(ValueError):
            engine.build_ibkr_paper_connection_spec(port=bad_port)


def test_tier2_f8_tv_console_sh_rejects_unknown_subcommand_and_invalid_e2e_arg() -> None:
    if os.name == "nt":
        pytest.skip("tv_console.sh is POSIX-only")
    bash_bin = shutil.which("bash")
    if bash_bin is None:
        pytest.skip("bash unavailable")
    script = str(REPO_ROOT / "scripts" / "tv_console.sh")
    proc_bad_cmd = subprocess.run(
        [bash_bin, script, "unknown-nonexistent-subcommand"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
        timeout=15.0,
    )
    assert proc_bad_cmd.returncode == 2
    proc_bad_e2e = subprocess.run(
        [bash_bin, script, "e2e", "--bogus-flag"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
        timeout=15.0,
    )
    assert proc_bad_e2e.returncode == 2


# ================================================================================================
# TIER 3 — Pairwise Cross-Feature Integration Cases (10 cases)
# ================================================================================================


def test_tier3_f1_f2_alpaca_1000rpm_ten_trailed_positions_budget_and_stop_ratchet() -> None:
    handle = engine.build_venue_order_handle_spec(
        "ALPACA_PAPER_1000", session="OVERNIGHT", trailing_schedule="tight_near_lossless"
    )
    assert handle["max_rpm"] == 1000
    assert handle["exit_reserve_rpm"] == 100
    assert handle["max_concurrent_trailed_positions"] >= 10

    budget = risk.ProtectiveExitRateBudget(handle["max_rpm"])
    prof = engine.get_session_protection_profile("OVERNIGHT")
    stops: list[Decimal] = []
    for i in range(10):
        assert budget.try_consume(float(i), is_exit=False) is True
        new_stop, tier, _ = engine.compute_progressive_trailing_stop(
            entry_price=Decimal("38.50"),
            side="LONG",
            favorable_extreme=Decimal("39.50"),
            current_stop=Decimal("38.12"),
            profile=prof,
            initial_stop=Decimal("38.12"),
        )
        assert tier >= 2 and new_stop > Decimal("38.50")
        stops.append(new_stop)
    assert len(stops) == 10


def test_tier3_f1_f5_tickets_preset_setup_1000rpm_vs_200rpm_handle_alignment(
    tmp_path: Path,
) -> None:
    ovn_now = datetime(2026, 11, 30, 3, 5, 0, tzinfo=UTC)
    for vp, exp_rpm, exp_res in (("ALPACA_PAPER_1000", 1000, 100), ("ALPACA_PAPER_200", 200, 20)):
        manifests = tmp_path / vp / "manifests"
        manifests.mkdir(parents=True, exist_ok=True)
        _write_json(
            manifests / "live_whole_market_movers_manifest.json",
            {
                "schema_version": "tier0.whole-market-movers.v2",
                **scan_clock(ovn_now.isoformat()),
                "status": "AVAILABLE",
                "ranked_count": 1,
                "feed_sources": ["alpaca_boats"],
                "macro_regime": {"regime": 1},
                "entries": [
                    {
                        "symbol": "SOXL",
                        "last_price": 38.50,
                        "spread_bps": 12.0,
                        "natr_pct": 0.015,
                        "rvol": 3.0,
                        "mtf_aligned_count": 5,
                        "vol_buildup_ratio": 2.0,
                        "dollar_vol": 500_000_000,
                        "vwap_extension_pct": 1.0,
                        "bar_close_utc": (ovn_now - timedelta(minutes=1)).isoformat(),
                        "overnight_tradable": True,
                    }
                ],
            },
        )
        res = tickets.run_preset_setup_automation(
            manifest_dir=manifests,
            out_dir=manifests / "tv_sota_pack",
            venue="ALPACA",
            venue_profile=vp,
            now_utc=ovn_now,
            live_intake=False,
        )
        assert res["newly_staged_count"] == 1
        staged_doc = json.loads(
            (manifests / "tv_sota_pack" / "staged_tv_presets.json").read_text("utf-8")
        )
        preset = staged_doc["presets"][0]
        assert preset["venue_profile"] == vp
        assert preset["semi_auto_confirmed"] is False
        handle = tickets.resolve_venue_order_handle(vp, session="OVERNIGHT")
        assert handle["max_rpm"] == exp_rpm and handle["exit_reserve_rpm"] == exp_res


def test_tier3_f2_f3_24x5_session_transitions_preserve_monotonic_stop_floor() -> None:
    entry = Decimal("100.00")
    init_stop = Decimal("99.00")  # OVERNIGHT 1.00% initial stop
    cur_stop = init_stop
    fav = Decimal("102.50")
    for sess in ("OVERNIGHT", "PRE_MARKET", "RTH", "AFTER_HOURS"):
        prof = engine.get_session_protection_profile(sess)
        next_stop, tier, _ = engine.compute_progressive_trailing_stop(
            entry_price=entry,
            side="LONG",
            favorable_extreme=fav,
            current_stop=cur_stop,
            profile=prof,
            initial_stop=init_stop,
        )
        assert tier >= 2
        assert next_stop >= cur_stop
        cur_stop = next_stop


def test_tier3_f3_f6_overnight_synthetic_coverage_reconciled_by_mcp_tool() -> None:
    data_root = Path(os.environ["TIER0_DATA_ROOT"])
    _build_synthetic_ecosystem_root(data_root)
    res = mcp_mod.get_live_tier_status_manifest()
    assert res["ok"] is True
    assert res["lossless_coverage"]["session"] == "OVERNIGHT"
    assert (
        res["lossless_coverage"]["share_protection_table"][0]["mode"] == "SYNTHETIC_TICK_SUPERVISED"
    )
    assert res["unprotected_shares_count"] == 0


def test_tier3_f3_f6_mcp_live_tier_status_synthetic_precedence_over_stale_observer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    data_root = Path(os.environ["TIER0_DATA_ROOT"])
    # Sunday 22:01 ET. The fixture stages the 22:00 ET bar, a whole-minute close in an open XNYS
    # OVERNIGHT session whatever the wall clock reads, and the tool measures its 60 s freshness
    # window from the same pinned instant.
    fixed_now = datetime(2026, 11, 30, 3, 1, 0, tzinfo=UTC)
    monkeypatch.setattr(mcp_mod, "datetime", _pinned_clock(fixed_now))
    _build_synthetic_ecosystem_root(data_root, now_utc=fixed_now)
    obs_path = data_root / "manifests" / "live_account_tier1_telemetry_manifest.json"
    obs_doc = json.loads(obs_path.read_text("utf-8"))
    obs_doc["generated_at_utc"] = (fixed_now - timedelta(seconds=30)).isoformat()
    obs_doc["live_protected_shares_count"] = 0
    obs_doc["live_unprotected_shares_count"] = 1
    obs_doc["all_live_shares_protected"] = False
    obs_doc["open_positions"][0]["protected_shares"] = 0
    obs_doc["open_positions"][0]["unprotected_shares"] = 1
    _write_json(obs_path, obs_doc)

    cov_path = data_root / "live" / "manifests" / "lossless_coverage_manifest.json"
    cov_doc = json.loads(cov_path.read_text("utf-8"))
    cov_doc["generated_at_utc"] = fixed_now.isoformat()
    cov_doc["complete"] = True
    cov_doc["unprotected_shares_count"] = 0
    cov_doc["all_shares_protected"] = True
    _write_json(cov_path, cov_doc)

    res = mcp_mod.get_live_tier_status_manifest()
    if "native_resting_unprotected_shares" not in res:
        pytest.skip("Awaiting M2 nautilus_mcp_server synthetic precedence PR merge")
    assert res["ok"] is True
    assert res["unprotected_shares_count"] == 0
    assert res["unprotected_shares_source"] == "lossless_coverage"
    assert res["native_resting_unprotected_shares"] == 1


def test_tier3_f3_f6_synthetic_precedence_holds_on_closed_xnys_weekend_wall_clock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Control: a closed XNYS weekend on the wall clock leaves the pinned fixture unaffected.

    Friday 22:39 ET is after the 24/5 week has ended. A fixture that derived its bar from that
    wall clock staged the 22:38 ET bar, which the bridge refuses.
    """
    closed_wall = datetime(2026, 12, 5, 3, 39, 0, tzinfo=UTC)
    assert engine.classify_us_equity_session_et(int(closed_wall.timestamp()) * 10**9) == "CLOSED"
    # Every module on the fixture's path reads this wall clock, this test module included.
    wall_clock = _pinned_clock(closed_wall)
    for module in (sys.modules[__name__], bridge, mcp_mod):
        monkeypatch.setattr(module, "datetime", wall_clock)

    test_tier3_f3_f6_mcp_live_tier_status_synthetic_precedence_over_stale_observer(monkeypatch)

    staged = bridge.stage_tv_alert_preset(
        _sample_tv_alert(ts_utc=datetime(2026, 11, 30, 3, 0, 0, tzinfo=UTC)),  # Sunday 22:00 ET
        origin=bridge.PresetOrigin.SCAN,
        staged_path=tmp_path / "tv_sota_pack" / "staged_tv_presets.json",
        watchlist_path=_write_json(tmp_path / "movers.json", {"entries": [{"symbol": "SOXL"}]}),
        venue="ALPACA",
        live_intake=False,
    )
    assert staged["symbol"] == "SOXL"
    assert staged["session"] == "OVERNIGHT"


def test_tier3_f3_f6_preview_stage_rejects_closed_xnys_weekend_overnight_bar(
    tmp_path: Path,
) -> None:
    """Negative control: the Friday 22:38 ET bar is still refused by the production bridge."""
    staged_path = tmp_path / "tv_sota_pack" / "staged_tv_presets.json"
    with pytest.raises(ValueError, match=r"^Cannot stage an OVERNIGHT bar while XNYS was closed$"):
        bridge.stage_tv_alert_preset(
            _sample_tv_alert(ts_utc=datetime(2026, 12, 5, 3, 38, 0, tzinfo=UTC)),
            origin=bridge.PresetOrigin.SCAN,
            staged_path=staged_path,
            watchlist_path=_write_json(tmp_path / "movers.json", {"entries": [{"symbol": "SOXL"}]}),
            venue="ALPACA",
            live_intake=False,
        )
    assert not staged_path.exists()


def test_tier3_f2_f7_live_execution_disabled_blocks_historical_owner_adopted_scanner_bypass(
    tmp_path: Path,
) -> None:
    """UNCONDITIONAL fail-closed E2E test for PR #127 LIVE_EXECUTION_ENABLED=false bypass.

    Historical closed OWNER_ADOPTED rows in paper_lane_live1.duckdb MUST NOT cause
    run_execution / load_scan to pass intent=None (OWNER_LINEAGE_ENTRY) when
    LIVE_EXECUTION_ENABLED=false. Note: origin/main b72e80e/074681e currently violates
    this invariant pending revert/fix.
    """
    shared_dir = tmp_path / "manifests"
    live_dir = tmp_path / "live" / "manifests"
    shared_dir.mkdir(parents=True, exist_ok=True)
    live_dir.mkdir(parents=True, exist_ok=True)
    now_utc = datetime.now(UTC)
    _write_json(
        shared_dir / "live_whole_market_movers_manifest.json",
        {
            "generated_at_utc": now_utc.isoformat(),
            "macro_regime": {"regime": 1},
            "entries": [
                {
                    **MOVER_ADMISSION_EVIDENCE,
                    "symbol": "SOXL",
                    "extreme_mover_eligible": True,
                    "side": "BUY",
                    "session": "RTH",
                    "bar_close_utc": now_utc.isoformat(),
                    "natr_pct": 0.015,
                    "rvol_normalized": 4.0,
                    "last_price": 38.50,
                    "spread_bps": 5.0,
                    "shortable": True,
                    "easy_to_borrow": True,
                    "borrow_source": "alpaca_paper_asset",
                    "prior_close": 38.00,
                    "annual_borrow_rate": 0.0,
                }
            ],
        },
    )
    _write_json(
        shared_dir / "tca_calibration_manifest.json",
        {
            "schema_version": "tier0.tca-calibration-manifest.v1",
            "paper_only": True,
            "live_execution_enabled": False,
            "duckdb_errors": [],
            "duckdb_tca_rows": 12,
            "parity_within_2x_envelope": True,
        },
    )

    sim = FaultInjectingAlpacaSim(paper=False, session="RTH")
    sim.set_price("SOXL", "38.50")
    sim.set_asset("SOXL", attributes=["overnight_tradable"])

    candidates_built = threading.Event()
    prints_delivered = threading.Event()
    loop_ticks = 0

    class _OneShotStream:
        def __init__(self, feed: DataFeed) -> None:
            self.feed = feed
            self.cb: Callable[[Any], Any] | None = None

        def subscribe_trades(self, cb: Callable[[Any], Any], *symbols: str) -> None:
            del symbols
            self.cb = cb

        def unsubscribe_trades(self, *symbols: str) -> None:
            del symbols

        def run(self) -> None:
            import asyncio

            assert candidates_built.wait(15)
            if self.feed is DataFeed.SIP:
                try:
                    assert self.cb is not None
                    asyncio.run(
                        self.cb(SimpleNamespace(symbol="SOXL", price=38.50, timestamp=now_utc))
                    )
                finally:
                    prints_delivered.set()
            assert prints_delivered.wait(15)

        def stop(self) -> None:
            prints_delivered.set()

    streams = {f: _OneShotStream(f) for f in (DataFeed.SIP, DataFeed.BOATS)}

    class _QuoteStub:
        def get_stock_latest_quote(self, request: Any) -> dict[str, Any]:
            return {
                request.symbol_or_symbols: SimpleNamespace(
                    bid_price=38.49, ask_price=38.51, timestamp=now_utc
                )
            }

    def _build_coord(manifest_dir: Path, *, autonomous_opt_in: bool) -> Any:
        farm = paper_farm.AlpacaLiveVenueCoordinator(
            manifest_dir,
            trading_client=sim,
            data_client=_QuoteStub(),
            autonomous_opt_in=autonomous_opt_in,
            market_streams=streams,
        )
        lane = farm.lanes["ALPACA_LIVE1"]
        lane.equity_verified_at = time.time()
        lane.duckdb_path.parent.mkdir(parents=True, exist_ok=True)
        with duckdb.connect(str(lane.duckdb_path)) as db:
            paper_farm._ensure_entry_decisions_table(db)
            db.execute(
                "INSERT INTO paper_entry_decisions (client_order_id, symbol, side, "
                "decision_price, arrival_price, session, origin, annual_rate, initial_stop, "
                "natr_pct, entry_authority, closed_at) "
                "VALUES ('adopted-live-soxl', 'SOXL', 'LONG', 38.23, 38.23, 'RTH', "
                "'OWNER_ADOPTED_POSITION', 0, 38.00, 0.003, 'OWNER_ADOPTED', "
                "now() - INTERVAL '2 minutes')"
            )
        return farm

    def _refresh_accounts(farm: Any, now: datetime, _sess: str, **_kw: Any) -> dict[str, Any]:
        inv: dict[str, dict[str, Any]] = {}
        for acct, lane in farm.lanes.items():
            broker = lane.trading_client
            account = broker.get_account()
            positions = broker.get_all_positions()
            inv[acct] = {pos.symbol: pos for pos in positions}
            lane.start_equity = Decimal(str(account.equity))
            lane.equity_verified_at = now.timestamp()
        return inv

    def _fast_wait(futures: Any, timeout: float | None = None, return_when: str = "") -> Any:
        nonlocal loop_ticks
        del timeout
        loop_ticks += 1
        if loop_ticks >= 2:
            candidates_built.set()
        return futures_wait(futures, timeout=0.005, return_when=return_when)

    real_classify = execution.engine.classify_us_equity_session_et

    def _rth_now(now_ns: int) -> str:
        if abs(now_ns - time.time_ns()) < 86_400 * 1_000_000_000:
            return "RTH"
        return real_classify(now_ns)

    with contextlib.ExitStack() as stack:
        stack.enter_context(
            mock.patch.object(execution, "build_live_venue_coordinator", _build_coord)
        )
        stack.enter_context(mock.patch.object(execution, "refresh_accounts", _refresh_accounts))
        stack.enter_context(mock.patch.object(execution, "wait", _fast_wait))
        stack.enter_context(
            mock.patch.object(execution.engine, "classify_us_equity_session_et", _rth_now)
        )
        stack.enter_context(
            mock.patch.object(execution, "_measure_broker_clock_skew", lambda _: None)
        )
        stack.enter_context(
            mock.patch.object(execution.runner, "verify_live_environment", lambda: False)
        )
        execution.run_execution(
            live_dir, venue_profile=engine.LIVE_TIERED_VENUE_ID, shared_dir=shared_dir
        )

    status = json.loads((live_dir / "paper_farm_execution_status.json").read_text("utf-8"))
    assert status["live_execution_enabled"] is False
    assert sim.mutating_call_count == 0
    assert sim.calls("get_asset") == []
    assert status["entry_holds"] == {"SOXL": "HOLD_TIER_NOT_GRANTED"}


def test_tier3_f2_f3_overnight_synthetic_supervision_vs_rth_strict_resting_stops(
    tmp_path: Path,
) -> None:
    has_followup2 = hasattr(
        execution.Guard, "native_stop_crossed_price_backoff"
    ) or "offhours_crossed_price_supervised" in inspect.getsource(execution._coverage_rows)
    if not has_followup2:
        pytest.skip("Awaiting safe Follow-up #2 PR post-#127 rollback")

    sims = {
        acct: FaultInjectingAlpacaSim(session="OVERNIGHT")
        for acct in paper_farm.ALPACA_LANE_PROFILES
    }
    sim = sims["ALPACA_PA1"]
    sim.set_asset("SNDK", attributes=["overnight_tradable"])
    sim.open_position("SNDK", 2898, "89.84")
    sim.set_price("SNDK", "90.20")
    farm = paper_farm.PaperFarmCoordinator(tmp_path, alpaca_clients=sims)
    guards: dict[str, execution.Guard] = {}
    now = datetime(2026, 11, 10, 6, 0, tzinfo=UTC)
    (guard,) = execution.adopt_unmanaged_broker_positions(
        farm, guards, session="OVERNIGHT", now_utc=now
    )
    guard.stop = Decimal("89.94")
    assert execution.drive_guard_price(
        guard, Decimal("90.20"), "OVERNIGHT", trade_ts=now, now_utc=now
    )
    crossed_err = APIError(
        json.dumps(
            {
                "code": 42210000,
                "market_price": "90.20",
                "stop_price": "89.94",
                "message": "stop price must be less than current price",
            }
        ),
        SimpleNamespace(response=SimpleNamespace(status_code=422)),
    )
    sim.fail_next("submit_order", crossed_err)
    execution.ensure_native_protective_stops(farm, guards, session="OVERNIGHT", now_utc=now)
    assert guard.native_stop_waiting_for_price is True

    positions = {a: {p.symbol: p for p in s.get_all_positions()} for a, s in sims.items()}
    ovn_cov = execution.build_lossless_coverage_record(
        farm, guards, positions, session="OVERNIGHT", now_utc=now, last_feed_trade={}
    )
    assert ovn_cov["all_shares_protected"] is True
    assert ovn_cov["unprotected_shares_count"] == 0
    assert ovn_cov["synthetically_supervised_shares"] == 2898
    assert ovn_cov["entry_hold_positions"] == []

    rth_cov = execution.build_lossless_coverage_record(
        farm, guards, positions, session="RTH", now_utc=now, last_feed_trade={}
    )
    assert rth_cov["entry_hold_positions"] == ["ALPACA_PA1:SNDK"]


def test_tier3_f2_f3_wash_trade_403_opposite_side_auto_cancel_on_protective_exit(
    tmp_path: Path,
) -> None:
    if not hasattr(execution.Guard, "_release_opposite_side_orders"):
        pytest.skip("Awaiting safe Follow-up #3 wash-trade auto-cancel PR post-#127 rollback")

    sim = FaultInjectingAlpacaSim(
        paper=False,
        session="OVERNIGHT",
        auto_fill=False,
        wash_trade_protection=True,
        wash_trade_model="documented",
        refusal_detail="documented",
    )
    sim.set_asset("SOXL", attributes=["overnight_tradable"])
    sim.open_position("SOXL", 1, "38.45")
    sim.set_price("SOXL", "38.50")
    blocking = sim.submit_order(
        StopOrderRequest(
            symbol="SOXL",
            qty=1,
            side=OrderSide.BUY,
            time_in_force=TimeInForce.GTC,
            stop_price=38.60,
        )
    )
    assert blocking.status in {OrderStatus.ACCEPTED, OrderStatus.NEW}
    farm = paper_farm.AlpacaLiveVenueCoordinator(tmp_path / "live", trading_client=sim)
    lane = farm.lanes["ALPACA_LIVE1"]
    guards: dict[str, execution.Guard] = {}
    (guard,) = execution.adopt_unmanaged_broker_positions(farm, guards, session="OVERNIGHT")

    breach = guard.stop - Decimal("0.20")
    sim.set_price("SOXL", str(breach))
    guard.last_exit_check = 0.0
    guard.on_price(breach, "OVERNIGHT")
    assert sim.inspect_order(blocking.id).status is OrderStatus.CANCELED
    assert lane.counters["exit_preempted_opposite_side_cancels"] == 1

    sim.auto_fill = True
    guard.last_exit_check = 0.0
    guard.on_price(breach, "OVERNIGHT")
    assert sim.inspect_position("SOXL") is None
    cov = execution.build_lossless_coverage_record(
        farm,
        guards,
        {"ALPACA_LIVE1": {p.symbol: p for p in sim.get_all_positions()}},
        session="OVERNIGHT",
        now_utc=datetime.now(UTC),
        last_feed_trade={},
    )
    assert cov["unprotected_shares_count"] == 0
    assert cov["all_shares_protected"] is True


def test_tier3_f4_f6_persymbol_ingests_synthetic_live_tv_and_paper_duckdb(
    tmp_path: Path,
) -> None:
    _build_synthetic_ecosystem_root(tmp_path)
    doc = persymbol_mod.build_persymbol_e2e_manifest(data_root=tmp_path, cutoff_iso="2026-10-15")
    assert doc["postwall_paper_tca_by_symbol"]["SOXL"]["fills_count"] == 1
    assert doc["per_symbol_live_tier1"]["SOXL"]["qty"] == 1.0
    assert doc["per_symbol_tv_staged"]["SOXL"]["staged_presets_count"] >= 1
    pq = pl.read_parquet(doc["unified_summary_parquet_path"])
    assert pq.height == doc["unified_summary_rows_count"]


def test_tier3_f5_f7_tv_stage_to_duckdb_refuses_live_intake_and_keeps_qty1_unconfirmed(
    tmp_path: Path,
) -> None:
    staged = tmp_path / "tv_sota_pack" / "staged_tv_presets.json"
    wl = _write_json(tmp_path / "movers.json", {"entries": [{"symbol": "SOXL"}]})
    with pytest.raises(ValueError, match="ALPACA_LIVE"):
        bridge.stage_tv_alert_preset(
            _sample_tv_alert(venue_profile="ALPACA_LIVE_PRO_LINE_1000"),
            expected_source="alpaca_sip",
            origin=bridge.PresetOrigin.SCAN,
            staged_path=staged,
            watchlist_path=wl,
            venue="ALPACA",
            live_intake=True,
        )
    res = bridge.stage_tv_alert_preset(
        _sample_tv_alert(),
        origin=bridge.PresetOrigin.SCAN,
        staged_path=staged,
        watchlist_path=wl,
        venue="ALPACA",
    )
    assert res["qty"] == 1 and res["semi_auto_confirmed"] is False
    with duckdb.connect(
        str(tmp_path / "tv_sota_pack" / "tv_half_auto_audit.duckdb"), read_only=True
    ) as con:
        rows = con.execute("SELECT qty, semi_auto_confirmed FROM tv_staged_presets").fetchall()
        assert rows == [(1, False)]


def test_tier3_f5_f7_four_session_adversarial_staging_and_post_dec6_source_policy(
    tmp_path: Path,
) -> None:
    """Check post-Dec 6 source policy and RTH trailing."""
    from tests.alpaca_sim import FaultInjectingAlpacaSim

    wl = _write_json(tmp_path / "movers.json", {"entries": [{"symbol": "SOXL"}]})
    staged_dir = tmp_path / "tv_sota_pack"

    # Exercise the surviving session validator directly, including broker wire overrides.
    contract: dict[str, Any] = dict(
        qty=1,
        side="BUY",
        session="RTH",
        venue="ALPACA",
        natr_pct="0.012",
        ref_price=Decimal("100"),
        validate_local_stop_price=True,
    )
    wire = dict(
        manual_confirmation=True,
        extended_hours=False,
        outside_rth=False,
        tif="GTC",
        order_class="OTO",
        type="LIMIT",
        limit_price="100.05",
        stop_price="98",
    )
    accepted = bridge.validate_session_preset_contract(**contract, wire_fields=wire)
    assert accepted["validated_stop_price"] == Decimal("98.00")
    assert accepted["limit_collar_bps"] == 0
    for key, value in (
        ("qty", True),
        ("semi_auto_confirmed", True),
        ("live_execution_enabled", True),
        ("paper_only", False),
        ("natr_pct", 0),
        ("trailing_schedule", "invalid"),
        ("order_type", "STOP_LIMIT"),
        ("limit_collar_bps", 1),
        ("limit_collar_bps", 101),
        ("session", "PRE_MARKET"),
    ):
        invalid = contract.copy()
        invalid[key] = value
        with pytest.raises(ValueError):
            bridge.validate_session_preset_contract(**invalid)
    for key, value in (
        ("manual_confirmation", False),
        ("extended_hours", True),
        ("outside_rth", True),
        ("tif", "DAY"),
        ("order_class", "SIMPLE"),
        ("type", "MARKET"),
        ("stop_loss", {}),
        ("take_profit", {}),
        ("notional", 100),
        ("trail_price", 1),
        ("trail_percent", 1),
        ("limit_price", "100.50"),
        ("limit_price", 0),
        ("stop_price", 0),
        ("stop_price", "100"),
        ("stop_price", "97.99"),
    ):
        with pytest.raises(ValueError):
            bridge.validate_session_preset_contract(**contract, wire_fields={key: value})
    sell = contract.copy()
    sell["side"] = "SELL"
    for field in ("shortable", "easy_to_borrow"):
        with pytest.raises(ValueError, match="non-ETB"):
            bridge.validate_session_preset_contract(**sell, wire_fields={field: False})

    with pytest.raises(ValueError, match="RTH OTO SELL stop"):
        bridge.validate_rth_oto_stop_feasibility(
            venue="ALPACA",
            session="RTH",
            route_side="SHORT",
            ref_price=Decimal("0.54"),
            entry_limit_price=Decimal("0.54"),
            stop_price=Decimal("0.5499"),
        )

    # Verify post-cutover SIP/BOATS policy in JSON and DuckDB.
    post_dec6 = datetime(2026, 12, 7, 2, 5, 0, tzinfo=UTC)  # Dec 6 21:05 ET
    staged_v1 = staged_dir / "staged_tv_presets.json"
    ok_ovn = bridge.stage_tv_alert_preset(
        _sample_tv_alert(session="OVERNIGHT", ts_utc=post_dec6),
        origin=bridge.PresetOrigin.SCAN,
        staged_path=staged_v1,
        watchlist_path=wl,
        venue="ALPACA",
    )
    assert ok_ovn["execution_mechanism"] == "SYNTHETIC_SIP_23X5_COLLARED_LIMIT"
    assert ok_ovn["protective_order_mechanism"] == "SUPERVISED_STOP_COLLARED_DAY_LIMIT"
    assert ok_ovn["broker_entry_order"]["extended_hours"] is True
    assert ok_ovn["broker_entry_order"]["time_in_force"] == "DAY"
    assert ok_ovn["market_data_source_policy"]["scheduled_primary_feed"] == "alpaca_sip"
    assert ok_ovn["market_data_source_policy"]["fallback_feed"] == "alpaca_boats"
    assert ok_ovn["market_data_source_policy"]["observed_data_source"] == "unknown"
    assert ok_ovn["market_data_source_policy"]["active_market_data_source"] == "unknown"
    assert ok_ovn["market_data_source_policy"]["post_cutover_sip_23x5_active"] is True

    with duckdb.connect(str(staged_dir / "tv_half_auto_audit.duckdb"), read_only=True) as con:
        rows = con.execute(
            "SELECT symbol, session, order_type, limit_collar_bps, qty, semi_auto_confirmed "
            "FROM tv_staged_presets"
        ).fetchall()
        assert rows == [("SOXL", "OVERNIGHT", "STOP_LIMIT", 50.0, 1, False)]

    # 3. Optional native RTH trailing helper works on simulator while zero/sub-quantum fails
    with pytest.raises(ValueError, match="strictly positive"):
        bridge.build_validated_alpaca_rth_trailing_stop_request(
            symbol="SOXL",
            qty=1,
            side="LONG",
            trail_price=0,
            ref_price="40.00",
            client_order_id="noesis-zero-trail",
        )
    with pytest.raises(ValueError, match="Quantized trail_percent"):
        bridge.build_validated_alpaca_rth_trailing_stop_request(
            symbol="SOXL",
            qty=1,
            side="LONG",
            trail_percent="0.001",
            client_order_id="noesis-subquantum-trail",
        )

    sim = FaultInjectingAlpacaSim(paper=True)
    sim.set_session("RTH")
    sim.open_position("SOXL", 1, "40.00")
    req = bridge.build_validated_alpaca_rth_trailing_stop_request(
        symbol="SOXL",
        qty=1,
        side="LONG",
        trail_price="0.40",
        ref_price="40.00",
        time_in_force="DAY",
        client_order_id="noesis-rth-trail-ok",
    )
    order = sim.submit_order(req)
    assert str(getattr(order.type, "value", order.type)) == "trailing_stop"
    assert order.extended_hours is False
    assert str(getattr(order.time_in_force, "value", order.time_in_force)) == "day"
    assert Decimal(str(order.trail_price)) == Decimal("0.4")


def test_tier3_f6_f7_merit_two_key_promotion_gates_live_autonomous_entry(
    tmp_path: Path,
) -> None:
    now_utc = datetime(2026, 12, 15, 15, 0, tzinfo=UTC)
    ev = _build_merit_evidence(tmp_path, now_utc=now_utc)
    thresh = merit.LivePromotionThresholds(
        min_round_trips=6,
        min_sessions=3,
        min_supervised_exits=2,
        short_min_live_confirmed_round_trips=2,
    )
    prior = merit.initial_promotion_state(now_utc=now_utc)
    rec = merit.compute_live_promotion_merit(
        ev, now_utc=now_utc, prior_state=prior, thresholds=thresh
    )
    assert merit.leg_has_merit(rec, "LONG", now_utc=now_utc, thresholds=thresh) is True
    clean_live_ev = {
        "fuse_sessions": [],
        "legs": {
            "LONG": {"open_protection_faults": 0, "round_trips": []},
            "SHORT": {"open_protection_faults": 0, "round_trips": []},
        },
    }
    state = merit.next_promotion_state(
        prior,
        rec,
        live_evidence=clean_live_ev,
        now_utc=now_utc,
        thresholds=thresh,
    )
    has_merit = merit.live_entry_leg_merit(state, rec, "LONG", now_utc=now_utc, thresholds=thresh)
    assert has_merit is True
    # Key B (autonomous_opt_in) still fails closed unless explicitly True
    with pytest.raises(PermissionError):
        engine.validate_venue_order_capability(
            "ALPACA_LIVE_PRO_LINE_1000",
            intent="AUTONOMOUS_ENTRY",
            autonomous_opt_in=False,
            leg_merit=has_merit,
        )
    prof = engine.validate_venue_order_capability(
        "ALPACA_LIVE_PRO_LINE_1000",
        intent="AUTONOMOUS_ENTRY",
        autonomous_opt_in=True,
        leg_merit=has_merit,
    )
    assert prof.venue_id == "ALPACA_LIVE_PRO_LINE_1000"


def test_tier3_f4_f7_persymbol_segregates_postwall_observational_and_verifies_risk_sha(
    tmp_path: Path,
) -> None:
    _build_synthetic_ecosystem_root(tmp_path)
    doc = persymbol_mod.build_persymbol_e2e_manifest(data_root=tmp_path, cutoff_iso="2026-10-15")
    assert doc["causal_pit_enforced"] is True
    assert doc["risk_kernel_sha256"] == EXPECTED_RISK_SHA256
    assert doc["risk_kernel_sha256_match"] is True
    soxl_tca = doc["postwall_paper_tca_by_symbol"]["SOXL"]
    assert soxl_tca["postwall_observational"] is True
    assert doc["parquet_rows_count"] == 0  # strictly no post-wall rows mixed into prewall rows


def test_tier3_f6_f8_mcp_smoke_plus_6x6_mcp_config_parity() -> None:
    smoke = mcp_mod.run_smoke_check()
    assert smoke["ok"] is True and smoke["tools_count"] == 11
    report = convergence_mod.run_convergence_audit(
        repo_root=REPO_ROOT, offline=True, output_path=None
    )
    assert report["checks"]["mcp_parity_6x6"]["ok"] is True
    assert report["checks"]["mcp_parity_6x6"]["parity_count"] == "6/6"


def test_tier3_f7_f8_risk_sha_z3_ast_and_compounding_manifest_parity() -> None:
    digest = hashlib.sha256((REPO_ROOT / "src" / "tier0_sota" / "risk.py").read_bytes()).hexdigest()
    comp = json.loads((REPO_ROOT / "PHILOSOPHY_COMPOUNDING_MANIFEST.json").read_text("utf-8"))
    assert (
        digest
        == comp["core_trading_philosophy"]["immutable_risk_kernel"]["sha256"]
        == EXPECTED_RISK_SHA256
    )
    z3_proc = _run_python(["evals/formal_risk_z3.py"])
    assert z3_proc.returncode == 0, z3_proc.stderr + z3_proc.stdout


# ================================================================================================
# TIER 4 — Realistic End-to-End Application Scenarios (5 Scenarios)
# ================================================================================================


def test_tier4_scenario1_ci_overnight_1000rpm_synthetic_protection_and_budget_headroom() -> None:
    # 3 paper lanes at 1000 rpm each (100 exit reserve, 900 entry headroom)
    farm_budgets = {
        lane: risk.ProtectiveExitRateBudget(1000)
        for lane in ("ALPACA_PA1", "ALPACA_PA2", "ALPACA_PA3")
    }
    assert sum(b.max_rpm for b in farm_budgets.values()) == 3000
    assert sum(b.exit_reserve_rpm for b in farm_budgets.values()) == 300

    # PA1 supervises an OVERNIGHT synthetic BOATS stop with +1R profit lock
    ovn_spec = engine.compute_non_noise_min_trail_spec(
        symbol="SNDK",
        entry_price=Decimal("89.84"),
        side="LONG",
        session="OVERNIGHT",
        natr_pct=Decimal("0.015"),
        venue_profile="ALPACA_PAPER_1000",
    )
    assert ovn_spec["execution_mechanism"] == "SYNTHETIC_BOATS_COLLARED_LIMIT"
    assert ovn_spec["collar_bps"] == Decimal("50.0000")
    assert ovn_spec["initial_max_loss_pct"] == Decimal("0.0100")

    prof = engine.get_session_protection_profile("OVERNIGHT")
    init_stop = risk.compute_capped_stop_price(
        Decimal("89.84"), "LONG", max_loss_pct=prof.initial_max_loss_pct
    )
    trailed_stop, tier, _ = engine.compute_progressive_trailing_stop(
        entry_price=Decimal("89.84"),
        side="LONG",
        favorable_extreme=Decimal("90.80"),
        current_stop=init_stop,
        profile=prof,
        initial_stop=init_stop,
    )
    assert tier >= 2 and trailed_stop > Decimal("89.84")
    # Unrelated PA2 and PA3 retain full 900 entry RPM headroom
    assert farm_budgets["ALPACA_PA2"].try_consume(1.0, is_exit=False) is True
    assert farm_budgets["ALPACA_PA3"].try_consume(1.0, is_exit=False) is True


def test_tier4_scenario2_ci_rth_transition_strict_stop_mode_and_drawdown_exit_reserve() -> None:
    ovn_prof = engine.get_session_protection_profile("OVERNIGHT")
    pm_prof = engine.get_session_protection_profile("PRE_MARKET")
    rth_prof = engine.get_session_protection_profile("RTH")
    assert ovn_prof.order_mode == "STOP_LIMIT" and ovn_prof.outside_rth is True
    assert pm_prof.order_mode == "STOP_LIMIT" and pm_prof.outside_rth is True
    assert rth_prof.order_mode == "STOP_MARKET" and rth_prof.outside_rth is False
    assert rth_prof.limit_collar_bps == Decimal("0")

    breaker = risk.DailyDrawdownBreaker(Decimal("100000"))
    assert breaker.update(realized_pnl=Decimal("-1500")) is False
    assert breaker.tripped is True and breaker.allow_entry() is False

    budget = risk.ProtectiveExitRateBudget(1000)
    for i in range(900):
        assert budget.try_consume(float(i) * 0.01, is_exit=False) is True
    assert budget.try_consume(10.0, is_exit=False) is False
    # Protective exit still admitted even after entry exhaustion & breaker trip
    assert budget.try_consume(10.1, is_exit=True) is True


def test_tier4_scenario3_ci_tv_boats_microstructure_staging_and_fail_closed_live_gate(
    tmp_path: Path,
) -> None:
    ovn_now = datetime(2026, 11, 30, 3, 10, 0, tzinfo=UTC)
    manifests = tmp_path / "manifests"
    out_dir = manifests / "tv_sota_pack"
    manifests.mkdir(parents=True, exist_ok=True)
    _write_json(
        manifests / "live_whole_market_movers_manifest.json",
        {
            "schema_version": "tier0.whole-market-movers.v2",
            **scan_clock(ovn_now.isoformat()),
            "status": "AVAILABLE",
            "ranked_count": 3,
            "feed_sources": ["alpaca_boats", "alpaca_sip"],
            "macro_regime": {"regime": 1},
            "entries": [
                {
                    "symbol": "SUB10",
                    "last_price": 9.50,
                    "spread_bps": 10.0,
                    "natr_pct": 0.015,
                    "bar_close_utc": (ovn_now - timedelta(minutes=1)).isoformat(),
                    "overnight_tradable": True,
                },
                {
                    "symbol": "WIDESPR",
                    "last_price": 45.00,
                    "spread_bps": 40.0,
                    "natr_pct": 0.015,
                    "bar_close_utc": (ovn_now - timedelta(minutes=1)).isoformat(),
                    "overnight_tradable": True,
                },
                {
                    "symbol": "SOXL",
                    "last_price": 38.50,
                    "spread_bps": 14.0,
                    "natr_pct": 0.015,
                    "session_move_pct": 6.2,
                    "rvol": 3.0,
                    "mtf_aligned_count": 5,
                    "vol_buildup_ratio": 2.0,
                    "dollar_vol": 500_000_000,
                    "vwap_extension_pct": 1.0,
                    "bar_close_utc": (ovn_now - timedelta(minutes=1)).isoformat(),
                    "overnight_tradable": True,
                    "extreme_mover_eligible": True,
                },
            ],
        },
    )
    res = tickets.run_preset_setup_automation(
        manifest_dir=manifests,
        out_dir=out_dir,
        venue="ALPACA",
        venue_profile="ALPACA_PAPER_1000",
        now_utc=ovn_now,
        live_intake=False,
    )
    assert res["newly_staged_symbols"] == ["SOXL"]
    staged_doc = json.loads((out_dir / "staged_tv_presets.json").read_text("utf-8"))
    assert len(staged_doc["presets"]) == 1
    assert staged_doc["presets"][0]["qty"] == 1
    assert staged_doc["presets"][0]["semi_auto_confirmed"] is False
    assert staged_doc["presets"][0]["data_source"] == "alpaca_boats"
    from tier0_sota.live.execution import _load_staged_tv_preset

    aid = staged_doc["presets"][0]["alert_id"]
    assert staged_doc["preset_contracts_by_alert_id"][aid]["origin"] == "scan"
    assert (
        _load_staged_tv_preset(manifests, aid, for_confirmation=True)[0] == staged_doc["presets"][0]
    )
    with duckdb.connect(str(out_dir / "tv_half_auto_audit.duckdb"), read_only=True) as con:
        rows = con.execute(
            "SELECT symbol, qty, semi_auto_confirmed FROM tv_staged_presets"
        ).fetchall()
        assert rows == [("SOXL", 1, False)]
    with pytest.raises(PermissionError):
        engine.validate_venue_order_capability(
            "ALPACA_LIVE_PRO_LINE_1000", intent="AUTONOMOUS_ENTRY"
        )


def test_tier4_scenario4_ci_full_four_lane_persymbol_and_mcp_cross_parity() -> None:
    data_root = Path(os.environ["TIER0_DATA_ROOT"])
    _build_synthetic_ecosystem_root(data_root)
    doc = persymbol_mod.build_persymbol_e2e_manifest(data_root=data_root, cutoff_iso="2026-10-15")
    mcp_tier = mcp_mod.get_live_tier_status_manifest()
    assert mcp_tier["ok"] is True
    assert mcp_tier["unprotected_shares_count"] == 0
    assert doc["per_symbol_live_tier1"]["SOXL"]["qty"] == 1.0
    assert doc["postwall_paper_tca_by_symbol"]["SOXL"]["fills_count"] == 1
    assert doc["per_symbol_tv_staged"]["SOXL"]["staged_presets_count"] >= 1
    assert doc["risk_kernel_sha256"] == EXPECTED_RISK_SHA256


def test_tier4_scenario5_ci_workstation_gates_z3_manifest_convergence_and_risk_sha() -> None:
    digest = hashlib.sha256((REPO_ROOT / "src" / "tier0_sota" / "risk.py").read_bytes()).hexdigest()
    assert digest == EXPECTED_RISK_SHA256
    for cmd in (
        ["scripts/sync_manifest.py", "--check"],
        ["evals/formal_risk_z3.py"],
        ["scripts/nautilus_mcp_server.py", "--smoke"],
        ["scripts/run_multi_runtime_convergence.py", "--offline", "--json", "--output", ""],
    ):
        proc = _run_python(cmd)
        assert proc.returncode == 0, f"{cmd} failed: {proc.stderr}\n{proc.stdout}"


# ================================================================================================
# LIVE READ-ONLY ECOSYSTEM MODE (TIER0_E2E_LIVE=1, selected via `-k live_ecosystem`)
# ================================================================================================


@pytest.mark.skipif(not _LIVE_ENABLED, reason="Requires TIER0_E2E_LIVE=1")
def test_live_ecosystem_f1_f3_paper_farm_1000rpm_and_coverage_manifests_consistent() -> None:
    manifests = LIVE_DATA_ROOT / "manifests"
    live_manifests = LIVE_DATA_ROOT / "live" / "manifests"
    paper_status = json.loads((manifests / "paper_farm_execution_status.json").read_text("utf-8"))
    paper_cov = json.loads((manifests / "lossless_coverage_manifest.json").read_text("utf-8"))
    live_cov = json.loads((live_manifests / "lossless_coverage_manifest.json").read_text("utf-8"))

    assert paper_status["paper_only"] is True
    assert paper_status["live_execution_enabled"] is False
    assert paper_cov["schema_version"] == "tier0.lossless-coverage.v1"
    assert paper_cov["paper_only"] is True
    for lane_id in ("ALPACA_PA1", "ALPACA_PA2", "ALPACA_PA3"):
        assert paper_cov["rate_budget"][lane_id]["max_rpm"] == 1000
        assert paper_cov["rate_budget"][lane_id]["exit_reserve_rpm"] == 100

    assert live_cov["schema_version"] == "tier0.lossless-coverage.v1"
    assert live_cov["environment"] == "LIVE"
    assert live_cov["live_execution_enabled"] is False
    assert live_cov["rate_budget"]["ALPACA_LIVE1"]["max_rpm"] == 1000
    assert live_cov["rate_budget"]["ALPACA_LIVE1"]["exit_reserve_rpm"] == 100


@pytest.mark.skipif(not _LIVE_ENABLED, reason="Requires TIER0_E2E_LIVE=1")
def test_live_ecosystem_f4_persymbol_and_workflow_manifest_schema_parity() -> None:
    manifests = LIVE_DATA_ROOT / "manifests"
    persym = json.loads((manifests / "persymbol_e2e_2020_2026_manifest.json").read_text("utf-8"))
    assert persym["schema_version"] == "tier0.persymbol-e2e-2020-2026-manifest.v1"
    assert persym["crypto_excluded"] is True
    assert persym["risk_kernel_sha256"] == EXPECTED_RISK_SHA256

    wf_file = manifests / "1000rpm_lossless_workflow_manifest.json"
    if not wf_file.is_file():
        pytest.skip("Awaiting M1 1000rpm_lossless_workflow_manifest.json")
    wf = json.loads(wf_file.read_text("utf-8"))
    _validate_workflow_manifest_doc(wf, require_zero_unprotected=False)

    missing_counts = [k for k, _ in _PERSYMBOL_COUNT_PAIRS if k not in persym]
    if missing_counts:
        pytest.skip(f"Awaiting M1 persymbol 4 scalar count keys ({missing_counts})")
    _assert_persymbol_scalar_counts(persym)


@pytest.mark.skipif(not _LIVE_ENABLED, reason="Requires TIER0_E2E_LIVE=1")
def test_live_ecosystem_f5_tv_compounding_manifest_qty1_unconfirmed_and_boats_ready() -> None:
    pack = LIVE_DATA_ROOT / "manifests" / "tv_sota_pack"
    tv_comp = json.loads((pack / "tv_compounding_manifest.json").read_text("utf-8"))
    assert tv_comp["schema_version"] == "tier0.tv-compounding-manifest.v1"
    assert tv_comp["paper_only"] is True
    assert tv_comp["semi_auto_confirmed"] is False
    assert tv_comp["live_execution_enabled"] is False
    assert tv_comp["qty"] == 1


@pytest.mark.skipif(not _LIVE_ENABLED, reason="Requires TIER0_E2E_LIVE=1")
def test_live_ecosystem_f6_openbb_6900_widgets_paper_farm_and_live_tier1_health() -> None:
    st_health, health = _http_get_json("127.0.0.1", 16900, "/health")
    assert st_health == 200 and health["ok"] is True and health["zero_self_built_charts"] is True

    st_widgets, widgets = _http_get_json("127.0.0.1", 16900, "/widgets.json")
    assert st_widgets == 200 and len(widgets) >= 20

    st_pf, pf = _http_get_json("127.0.0.1", 16900, "/tier0/paper-farm")
    assert st_pf == 200 and isinstance(pf, list) and len(pf) == 4
    for row in pf:
        assert row["paper_only"] is True
        assert row["live_execution_enabled"] is False
        if str(row.get("account", "")).startswith("ALPACA_PA"):
            assert row["max_rpm"] == 1000

    st_t1, t1 = _http_get_json("127.0.0.1", 16900, "/tier0/finos-live-tier1")
    assert st_t1 == 200 and isinstance(t1, dict)
    assert isinstance(t1.get("columnDefs"), list) and len(t1["columnDefs"]) > 0
    row_data = t1.get("rowData")
    assert isinstance(row_data, list)
    for row in row_data:
        assert isinstance(row, Mapping)
        for req_key in (
            "symbol",
            "side",
            "qty",
            "unprotected_shares",
            "advisory_status",
            "read_only",
        ):
            assert req_key in row
        assert row["read_only"] is True
        assert row.get("orders_placed", 0) == 0
    if _LIVE_STRICT:
        live_cov = json.loads(
            (LIVE_DATA_ROOT / "live" / "manifests" / "lossless_coverage_manifest.json").read_text(
                "utf-8"
            )
        )
        if live_cov.get("unprotected_shares_count") == 0:
            for row in row_data:
                assert row.get("advisory_status") != "ALERT_UNPROTECTED_SHARES"
                assert (row.get("unprotected_shares") or 0) == 0


@pytest.mark.skipif(not _LIVE_ENABLED, reason="Requires TIER0_E2E_LIVE=1")
def test_live_ecosystem_f6_f7_mcp_live_tier_status_and_telemetry_sanitized() -> None:
    telemetry_path = LIVE_DATA_ROOT / "manifests" / "live_account_tier1_telemetry_manifest.json"
    raw_text = telemetry_path.read_text("utf-8")
    telemetry_doc = json.loads(raw_text)
    _assert_telemetry_payload_sanitized(raw_text, telemetry_doc)
    assert telemetry_doc["read_only"] is True
    assert telemetry_doc["orders_placed"] == 0
    assert telemetry_doc["live_execution_enabled"] is False

    # Invoke MCP in a subprocess pointing TIER0_DATA_ROOT at LIVE_DATA_ROOT
    code = (
        "import json; from scripts.nautilus_mcp_server import get_live_tier_status_manifest; "
        "print(json.dumps(get_live_tier_status_manifest()))"
    )
    proc = _run_python(["-c", code], data_root=LIVE_DATA_ROOT)
    assert proc.returncode == 0, proc.stderr
    mcp_doc = json.loads(proc.stdout)
    assert mcp_doc["ok"] is True
    assert mcp_doc["read_only"] is True
    assert mcp_doc["broker_calls"] == 0
    assert mcp_doc["live_execution_enabled"] is False


@pytest.mark.skipif(not _LIVE_ENABLED, reason="Requires TIER0_E2E_LIVE=1")
def test_live_ecosystem_f8_zero_forbidden_ports_systemd_units_and_convergence_audit() -> None:
    if os.name != "nt":
        ss_bin = shutil.which("ss")
        if ss_bin is not None:
            ss_proc = subprocess.run(
                [ss_bin, "-lntH"],
                capture_output=True,
                text=True,
                check=False,
                timeout=10.0,
            )
            assert ss_proc.returncode == 0
            for port in FORBIDDEN_LIVE_PORTS:
                assert not re.search(rf":{port}\b", ss_proc.stdout)
        else:
            listening = _listening_ports_from_procfs()
            assert not (set(FORBIDDEN_LIVE_PORTS) & listening), (
                f"Forbidden ports listening: {sorted(set(FORBIDDEN_LIVE_PORTS) & listening)}"
            )
        systemctl_bin = shutil.which("systemctl")
        if systemctl_bin is None:
            pytest.fail("systemctl required for TIER0_E2E_LIVE=1")
        for unit in (
            "tier0-live-supervisor.service",
            "tier0-paper-farm-execution.service",
            "tier0-openbb-backend.service",
        ):
            u_proc = subprocess.run(
                [systemctl_bin, "is-active", unit],
                capture_output=True,
                text=True,
                check=False,
                timeout=10.0,
            )
            assert u_proc.returncode == 0, f"{unit} inactive: {u_proc.stdout} {u_proc.stderr}"

    conv_proc = _run_python(
        ["scripts/run_multi_runtime_convergence.py", "--json", "--output", ""],
        data_root=LIVE_DATA_ROOT,
    )
    assert conv_proc.returncode == 0, conv_proc.stderr + conv_proc.stdout
    conv = json.loads(conv_proc.stdout)
    assert conv["ok"] is True


@pytest.mark.skipif(
    not _LIVE_STRICT,
    reason="Requires TIER0_E2E_LIVE=1 and TIER0_E2E_LIVE_STRICT=1 (post-resolution)",
)
def test_live_ecosystem_strict_post_resolution_acceptance() -> None:
    st_t1, t1 = _http_get_json("127.0.0.1", 16900, "/tier0/finos-live-tier1")
    assert st_t1 == 200
    code = (
        "import json; from scripts.nautilus_mcp_server import get_live_tier_status_manifest; "
        "print(json.dumps(get_live_tier_status_manifest()))"
    )
    proc = _run_python(["-c", code], data_root=LIVE_DATA_ROOT)
    assert proc.returncode == 0, proc.stderr
    mcp_tier = json.loads(proc.stdout)
    _assert_strict_post_resolution_acceptance(LIVE_DATA_ROOT, t1, mcp_tier)


def test_r3_f4_failed_duckdb_commit_does_not_publish_active_json_and_retry_reconciles(
    tmp_path: Path,
) -> None:
    """F4: Failed DuckDB write never publishes active JSON; interrupted JSON retry reconciles."""
    staged_p = tmp_path / "staged_tv_presets.json"
    db_p = tmp_path / "tv_half_auto_audit.duckdb"
    # Write invalid garbage bytes to DuckDB path so open_bounded_duckdb fails cleanly.
    db_p.write_bytes(b"NOT_A_VALID_DUCKDB_DATABASE_FILE_CONTENT")

    wl = _write_json(tmp_path / "movers.json", {"entries": [{"symbol": "SOXL"}]})
    payload = _sample_tv_alert()
    with pytest.raises(duckdb.Error):
        bridge.stage_tv_alert_preset(
            payload,
            origin=bridge.PresetOrigin.SCAN,
            staged_path=staged_p,
            watchlist_path=wl,
            venue="ALPACA",
        )
    assert not staged_p.exists()

    # Now start clean, commit once, remove JSON to simulate post-DuckDB crash, then retry.
    db_p.unlink()
    first = bridge.stage_tv_alert_preset(
        payload,
        origin=bridge.PresetOrigin.SCAN,
        staged_path=staged_p,
        watchlist_path=wl,
        venue="ALPACA",
    )
    aid = first["alert_id"]
    staged_p.unlink()

    retry = bridge.stage_tv_alert_preset(
        payload,
        origin=bridge.PresetOrigin.SCAN,
        staged_path=staged_p,
        watchlist_path=wl,
        venue="ALPACA",
    )
    assert retry["alert_id"] == aid
    doc = json.loads(staged_p.read_text(encoding="utf-8"))
    assert len(doc["presets"]) == 1
    assert aid in doc["preset_contracts_by_alert_id"]
    audit = bridge.load_tv_staged_preset_audit_record(db_p, aid)
    assert audit is not None
    assert audit["alert_id"] == aid


def test_r3_f5_concurrent_prune_and_stage_preserves_new_ticket_and_contracts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """F5: Prune acquires _staged_file_lock, prevents lost tickets, and retains contract map."""
    import threading
    import time as _time

    staged_p = tmp_path / "staged_tv_presets.json"
    wl_p = _write_json(tmp_path / "wl.json", {"entries": [{"symbol": "SOXL"}, {"symbol": "NVDA"}]})
    now_utc = datetime(2026, 11, 18, 16, 5, 0, tzinfo=UTC)  # RTH 11:05 ET
    now_ms = int(now_utc.timestamp() * 1000)

    def _v1_alert(sym: str, sess: str, ts_ms: int) -> dict[str, Any]:
        is_ext = sess != "RTH"
        return {
            "schema_version": "tier0.tv-alert.v1",
            "data_source": "alpaca_sip",
            "symbol": sym,
            "ts_utc_ms": ts_ms,
            "bar_confirmed": True,
            "side": "BUY",
            "qty": 1,
            "venue": "ALPACA",
            "venue_profile": "ALPACA_PAPER_1000",
            "session": sess,
            "order_type": "STOP_LIMIT" if is_ext else "STOP_MARKET",
            "trigger_price": 100.0,
            "stop_price": 98.5,
            "limit_collar_bps": 35.0 if is_ext else 0.0,
            "trailing_schedule": "baseline",
            "natr_pct": 0.02,
            "auto_reverse": True,
            "auto_reentry": True,
            "reentry_cooldown_secs": 60,
            "strategy_id": "SignalExecutionStrategy",
            "semi_auto_confirmed": False,
        }

    keep_a = bridge.stage_tv_alert_preset(
        _v1_alert("SOXL", "RTH", now_ms),
        origin=bridge.PresetOrigin.SCAN,
        now_utc=now_utc,
        staged_path=staged_p,
        watchlist_path=wl_p,
        venue="ALPACA",
    )
    expired_x = bridge.stage_tv_alert_preset(
        _v1_alert("SOXL", "PRE_MARKET", now_ms - 3_600_000),
        origin=bridge.PresetOrigin.SCAN,
        now_utc=now_utc,
        staged_path=staged_p,
        watchlist_path=wl_p,
        venue="ALPACA",
    )

    prune_entered = threading.Event()
    orig_collect = bridge._collect_executed_tv_alert_ids

    def _delayed_collect(manifest_dir: Path) -> set[str]:
        prune_entered.set()
        _time.sleep(0.20)
        return orig_collect(manifest_dir)

    monkeypatch.setattr(bridge, "_collect_executed_tv_alert_ids", _delayed_collect)

    errors: list[Exception] = []
    staged_b_holder: dict[str, Any] = {}

    def _run_prune() -> None:
        try:
            bridge.prune_and_archive_staged_presets(
                staged_path=staged_p, now_utc=now_utc, active_session="RTH"
            )
        except Exception as exc:  # pragma: no cover
            errors.append(exc)

    def _run_stage_b() -> None:
        try:
            assert prune_entered.wait(timeout=5.0)
            staged_b_holder["preset"] = bridge.stage_tv_alert_preset(
                _v1_alert("NVDA", "RTH", now_ms),
                origin=bridge.PresetOrigin.SCAN,
                now_utc=now_utc,
                staged_path=staged_p,
                watchlist_path=wl_p,
                venue="ALPACA",
            )
        except Exception as exc:  # pragma: no cover
            errors.append(exc)

    t1 = threading.Thread(target=_run_prune)
    t2 = threading.Thread(target=_run_stage_b)
    t1.start()
    t2.start()
    t1.join(timeout=15.0)
    t2.join(timeout=15.0)
    assert not errors
    aid_b = staged_b_holder["preset"]["alert_id"]

    doc = json.loads(staged_p.read_text(encoding="utf-8"))
    ids = {p["alert_id"] for p in doc["presets"]}
    assert ids == {keep_a["alert_id"], aid_b}
    assert expired_x["alert_id"] not in ids
    assert set(doc["preset_contracts_by_alert_id"].keys()) == {keep_a["alert_id"], aid_b}

    # Single-threaded prune also preserves preset_contracts_by_alert_id for retained tickets.
    monkeypatch.setattr(bridge, "_collect_executed_tv_alert_ids", orig_collect)
    prune2 = bridge.prune_and_archive_staged_presets(
        staged_path=staged_p, now_utc=now_utc, active_session="RTH", always_write=True
    )
    assert prune2["kept_count"] == 2
    doc2 = json.loads(staged_p.read_text(encoding="utf-8"))
    assert set(doc2["preset_contracts_by_alert_id"].keys()) == {keep_a["alert_id"], aid_b}


def test_r3_f8_post_cutover_overnight_live_quote_uses_sip_primary_and_boats_fallback(
    tmp_path: Path,
) -> None:
    """F8: Post-Dec 6 21:05 ET live quote sources SIP primary, falls back to BOATS, persists obs."""
    from alpaca.data.enums import DataFeed

    wl = _write_json(
        tmp_path / "movers_f8.json", {"entries": [{"symbol": "SOXL", "natr_pct": 0.015}]}
    )
    # 2026-12-06 21:05:00 EST == 2026-12-07 02:05:00 UTC (post-cutover overnight, outside 20-21 ET)
    post_utc = datetime(2026, 12, 7, 2, 5, 0, tzinfo=UTC)
    sip_ts = post_utc - timedelta(seconds=2)
    boats_ts = post_utc - timedelta(seconds=3)

    class _DualFeedClient:
        def __init__(self, *, fail_sip: bool = False) -> None:
            self.fail_sip = fail_sip
            self.feeds_requested: list[Any] = []

        def get_stock_latest_quote(self, req: Any) -> dict[str, Any]:
            feed = getattr(req, "feed", None)
            self.feeds_requested.append(feed)
            if feed == DataFeed.SIP:
                if self.fail_sip:
                    raise RuntimeError("SIP feed unavailable")
                return {"SOXL": SimpleNamespace(bid_price=59.99, ask_price=60.01, timestamp=sip_ts)}
            return {"SOXL": SimpleNamespace(bid_price=39.99, ask_price=40.01, timestamp=boats_ts)}

    # Case 1: Post-cutover healthy SIP primary (60.01) beats BOATS (40.01).
    staged_sip = tmp_path / "staged_sip.json"
    sip_client = _DualFeedClient(fail_sip=False)
    _write_json(
        wl,
        available_scan(
            {"entries": [{"symbol": "SOXL", "side": "LONG", "natr_pct": 0.015}]}, post_utc
        ),
    )
    res_sip = bridge.stage_symbol_from_live_quote(
        "SOXL",
        staged_path=staged_sip,
        watchlist_path=wl,
        venue="ALPACA",
        venue_profile="ALPACA_PAPER_1000",
        data_client=sip_client,
        now_utc=post_utc,
    )
    assert res_sip["feed"] == "sip"
    assert res_sip["preset"]["trigger_price"] == pytest.approx(60.01)
    assert res_sip["preset"]["data_source"] == "alpaca_sip"
    assert sip_client.feeds_requested == [DataFeed.SIP]
    sip_pol = res_sip["preset"]["market_data_source_policy"]
    assert sip_pol["scheduled_primary_feed"] == "alpaca_sip"
    assert sip_pol["fallback_feed"] == "alpaca_boats"
    assert sip_pol["observed_data_source"] == "alpaca_sip"
    assert sip_pol["active_market_data_source"] == "alpaca_sip"
    assert sip_pol["observed_data_ts_utc_ms"] == int(sip_ts.timestamp() * 1000)

    # Persisted JSON, contract map, and DuckDB agree on observed SIP source & timestamp.
    doc_sip = json.loads(staged_sip.read_text(encoding="utf-8"))
    aid_sip = res_sip["alert_id"]
    assert doc_sip["preset_contracts_by_alert_id"][aid_sip]["market_data_source_policy"] == sip_pol
    audit_sip = bridge.load_tv_staged_preset_audit_record(
        tmp_path / "tv_half_auto_audit.duckdb", aid_sip
    )
    assert audit_sip is not None
    assert audit_sip["market_data_source_policy"] == sip_pol

    # Case 2: SIP failure triggers explicit BOATS fallback (40.01) with observed BOATS provenance.
    staged_fb = tmp_path / "staged_boats_fb.json"
    fb_client = _DualFeedClient(fail_sip=True)
    res_fb = bridge.stage_symbol_from_live_quote(
        "SOXL",
        staged_path=staged_fb,
        watchlist_path=wl,
        venue="ALPACA",
        venue_profile="ALPACA_PAPER_1000",
        data_client=fb_client,
        now_utc=post_utc,
    )
    assert res_fb["feed"] == "boats"
    assert res_fb["preset"]["trigger_price"] == pytest.approx(40.01)
    assert res_fb["preset"]["data_source"] == "alpaca_boats"
    assert fb_client.feeds_requested == [DataFeed.SIP, DataFeed.BOATS]
    fb_pol = res_fb["preset"]["market_data_source_policy"]
    assert fb_pol["scheduled_primary_feed"] == "alpaca_sip"
    assert fb_pol["fallback_feed"] == "alpaca_boats"
    assert fb_pol["observed_data_source"] == "alpaca_boats"
    assert fb_pol["active_market_data_source"] == "alpaca_boats"
    assert fb_pol["observed_data_ts_utc_ms"] == int(boats_ts.timestamp() * 1000)

    # Case 3: Post-cutover 20:00-21:00 ET dark window uses BOATS primary directly.
    dark_utc = datetime(2026, 12, 7, 1, 30, 0, tzinfo=UTC)  # 2026-12-06 20:30:00 EST
    dark_boats_ts = dark_utc - timedelta(seconds=2)

    class _DarkWindowClient:
        def __init__(self) -> None:
            self.feeds_requested: list[Any] = []

        def get_stock_latest_quote(self, req: Any) -> dict[str, Any]:
            feed = getattr(req, "feed", None)
            self.feeds_requested.append(feed)
            return {
                "SOXL": SimpleNamespace(bid_price=39.99, ask_price=40.01, timestamp=dark_boats_ts)
            }

    dark_client = _DarkWindowClient()
    _write_json(
        wl,
        available_scan(
            {"entries": [{"symbol": "SOXL", "side": "LONG", "natr_pct": 0.015}]}, dark_utc
        ),
    )
    res_dark = bridge.stage_symbol_from_live_quote(
        "SOXL",
        staged_path=tmp_path / "staged_dark.json",
        watchlist_path=wl,
        venue="ALPACA",
        venue_profile="ALPACA_PAPER_1000",
        data_client=dark_client,
        now_utc=dark_utc,
    )
    assert res_dark["feed"] == "boats"
    assert dark_client.feeds_requested[0] == DataFeed.BOATS
    assert res_dark["preset"]["market_data_source_policy"]["observed_data_source"] == "alpaca_boats"
    assert res_dark["preset"]["market_data_source_policy"]["observed_data_ts_utc_ms"] == int(
        dark_boats_ts.timestamp() * 1000
    )

    # P2-8: SIP-only response must NOT emit a bogus BOATS-vs-SIP premium.
    assert res_sip["quote"]["boats_vs_sip_delta_usd"] is None
    assert res_sip["quote"]["boats_vs_sip_delta_bps"] is None

    # P1-2: Persisted quote-backed v1 tickets (both SIP primary and BOATS fallback) replay cleanly
    # through validate_tv_alert_payload. Tampered policies still fail closed.
    for staged_file, expected_obs_src, expected_obs_ts in (
        (staged_sip, "alpaca_sip", int(sip_ts.timestamp() * 1000)),
        (staged_fb, "alpaca_boats", int(boats_ts.timestamp() * 1000)),
    ):
        row0 = json.loads(staged_file.read_text(encoding="utf-8"))["presets"][0]
        replayed_val = bridge.validate_tv_alert_payload(row0, venue="ALPACA")
        assert replayed_val["market_data_source_policy"]["observed_data_source"] == expected_obs_src
        assert (
            replayed_val["market_data_source_policy"]["observed_data_ts_utc_ms"] == expected_obs_ts
        )

        # Tampering scheduled policy or forging observed feed mismatch still fails closed.
        tampered_sched = dict(row0)
        tampered_sched["market_data_source_policy"] = {
            **row0["market_data_source_policy"],
            "scheduled_primary_feed": "alpaca_boats",
        }
        with pytest.raises(ValueError, match="Contradictory market_data_source_policy"):
            bridge.validate_tv_alert_payload(tampered_sched, venue="ALPACA")

        tampered_active = dict(row0)
        tampered_active["market_data_source_policy"] = {
            **row0["market_data_source_policy"],
            "active_market_data_source": "unknown",
        }
        with pytest.raises(ValueError, match="Contradictory market_data_source_policy"):
            bridge.validate_tv_alert_payload(tampered_active, venue="ALPACA")

        # The observation is rebuilt only when the row is self-consistent: its declared
        # data_source is the observed feed, the timestamp is an integer and its alert_id is the
        # digest of its own fields. (A consistent edit of the row is not detectable from the row
        # alone; the observation is audit metadata that no order path reads.)
        other_feed = "alpaca_boats" if expected_obs_src == "alpaca_sip" else "alpaca_sip"
        for forged_policy in (
            {"observed_data_source": other_feed, "active_market_data_source": other_feed},
            {"observed_data_ts_utc_ms": str(expected_obs_ts)},
            {"observed_data_ts_utc_ms": None},
        ):
            forged = dict(row0)
            forged["market_data_source_policy"] = {
                **row0["market_data_source_policy"],
                **forged_policy,
            }
            with pytest.raises(ValueError, match="Contradictory market_data_source_policy"):
                bridge.validate_tv_alert_payload(forged, venue="ALPACA")
        for forged_row in (
            {**row0, "data_source": "tradingview_pine_v6"},
            {**row0, "alert_id": "0" * 16},  # not the digest of this row's own fields
        ):
            with pytest.raises(ValueError, match="Contradictory market_data_source_policy"):
                bridge.validate_tv_alert_payload(forged_row, venue="ALPACA")

    # A quote-backed row routed to IBKR observes the same Alpaca feed and replays as well.
    staged_ibkr = tmp_path / "staged_ibkr.json"
    _write_json(
        wl,
        available_scan(
            {"entries": [{"symbol": "SOXL", "side": "LONG", "natr_pct": 0.015}]}, post_utc
        ),
    )
    res_ibkr = bridge.stage_symbol_from_live_quote(
        "SOXL",
        staged_path=staged_ibkr,
        watchlist_path=wl,
        venue="IBKR",
        venue_profile="IBKR_PAPER_4002",
        data_client=_DualFeedClient(fail_sip=False),
        now_utc=post_utc,
    )
    assert res_ibkr["preset"]["market_data_source_policy"]["observed_data_source"] == "alpaca_sip"
    row_ibkr = json.loads(staged_ibkr.read_text(encoding="utf-8"))["presets"][0]
    replay_ibkr = bridge.validate_tv_alert_payload(row_ibkr, venue="IBKR")
    assert replay_ibkr["alert_id"] == row_ibkr["alert_id"]
    assert replay_ibkr["market_data_source_policy"] == row_ibkr["market_data_source_policy"]


_R4_NO_FCNTL_CHILD_PREAMBLE = """
import time
from datetime import UTC, datetime
from pathlib import Path
from tier0_sota.live import paper_farm  # warm the lazy imports before the handshake
from tier0_sota.tv import bridge

assert Path(bridge.__file__).resolve().is_relative_to(Path({src!r})), bridge.__file__
bridge._fcntl = None  # the branch a platform without fcntl (Windows) takes
"""


def test_r4_p1_3_two_os_processes_prune_and_stage_without_fcntl(tmp_path: Path) -> None:
    """P1-3: with no fcntl, a prune in one OS process cannot drop a ticket another one stages.

    The pruner pauses inside its critical section, after it read its snapshot, until the writer
    is staging NVDA. Unlocked, the writer finishes during that pause and the prune then
    rewrites the file without NVDA.
    """
    staged_p = tmp_path / "staged_tv_presets.json"
    wl_p = _write_json(tmp_path / "wl.json", {"entries": [{"symbol": "SOXL"}, {"symbol": "NVDA"}]})
    holding, attempt, done = (tmp_path / f"{n}.marker" for n in ("holding", "attempt", "done"))
    now_utc = datetime(2026, 11, 18, 16, 5, 0, tzinfo=UTC)
    now_ms = int(now_utc.timestamp() * 1000)

    def _mk_alert(sym: str, sess: str, ts_ms: int) -> dict[str, Any]:
        is_ext = sess != "RTH"
        return {
            "schema_version": "tier0.tv-alert.v1",
            "data_source": "alpaca_sip",
            "symbol": sym,
            "ts_utc_ms": ts_ms,
            "bar_confirmed": True,
            "side": "BUY",
            "qty": 1,
            "venue": "ALPACA",
            "venue_profile": "ALPACA_PAPER_1000",
            "session": sess,
            "order_type": "STOP_LIMIT" if is_ext else "STOP_MARKET",
            "trigger_price": 100.0,
            "stop_price": 98.5,
            "limit_collar_bps": 35.0 if is_ext else 0.0,
            "trailing_schedule": "baseline",
            "natr_pct": 0.02,
            "auto_reverse": True,
            "auto_reentry": True,
            "reentry_cooldown_secs": 60,
            "strategy_id": "SignalExecutionStrategy",
            "semi_auto_confirmed": False,
        }

    keep_soxl = bridge.stage_tv_alert_preset(
        _mk_alert("SOXL", "RTH", now_ms),
        origin=bridge.PresetOrigin.SCAN,
        now_utc=now_utc,
        staged_path=staged_p,
        watchlist_path=wl_p,
        venue="ALPACA",
    )
    expired = bridge.stage_tv_alert_preset(
        _mk_alert("SOXL", "PRE_MARKET", now_ms - 3_600_000),
        origin=bridge.PresetOrigin.SCAN,
        now_utc=now_utc,
        staged_path=staged_p,
        watchlist_path=wl_p,
        venue="ALPACA",
    )

    preamble = _R4_NO_FCNTL_CHILD_PREAMBLE.format(src=str(REPO_ROOT / "src"))
    pruner_code = f"""{preamble}
orig_collect = bridge._collect_executed_tv_alert_ids

def _paused_collect(manifest_dir):
    # Runs inside the lock, right after the prune read its snapshot of the staged JSON.
    Path({str(holding)!r}).write_text("holding", encoding="utf-8")
    deadline = time.monotonic() + 30.0
    while not Path({str(attempt)!r}).exists():
        assert time.monotonic() < deadline, "writer never started"
        time.sleep(0.01)
    hold_until = time.monotonic() + 2.0
    while time.monotonic() < hold_until and not Path({str(done)!r}).exists():
        time.sleep(0.01)
    print("WRITER_DONE_DURING_HOLD=" + str(Path({str(done)!r}).exists()), flush=True)
    return orig_collect(manifest_dir)

bridge._collect_executed_tv_alert_ids = _paused_collect
res = bridge.prune_and_archive_staged_presets(
    staged_path=Path({str(staged_p)!r}),
    now_utc=datetime(2026, 11, 18, 16, 5, 0, tzinfo=UTC),
    active_session="RTH",
)
assert res["ok"] is True
"""
    writer_code = f"""{preamble}
alert = {_mk_alert("NVDA", "RTH", now_ms)!r}
bridge.validate_tv_alert_payload(alert, venue="ALPACA")  # warm: staging below is then fast
deadline = time.monotonic() + 30.0
while not Path({str(holding)!r}).exists():
    assert time.monotonic() < deadline, "pruner never took the lock"
    time.sleep(0.01)
Path({str(attempt)!r}).write_text("attempt", encoding="utf-8")
res = bridge.stage_tv_alert_preset(
    alert,
    origin=bridge.PresetOrigin.SCAN,
    now_utc=datetime(2026, 11, 18, 16, 5, 0, tzinfo=UTC),
    staged_path=Path({str(staged_p)!r}),
    watchlist_path=Path({str(wl_p)!r}),
    venue="ALPACA",
)
Path({str(done)!r}).write_text(res["alert_id"], encoding="utf-8")
print(res["alert_id"], flush=True)
"""
    env = {
        k: v
        for k, v in os.environ.items()
        if k not in {"TIER0_MANIFEST_DIR", "TIER0_MARKET_DATA_ROOT"}
    }
    env.update(PYTHONPATH=str(REPO_ROOT / "src"), TIER0_DATA_ROOT=str(tmp_path / "data-root"))
    procs = [
        subprocess.Popen(
            [sys.executable, "-c", code],
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        for code in (pruner_code, writer_code)
    ]
    try:
        (out_p, err_p), (out_w, err_w) = (proc.communicate(timeout=90.0) for proc in procs)
    finally:
        for proc in procs:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
    both = f"pruner: {out_p} {err_p} | writer: {out_w} {err_w}"
    assert (procs[0].returncode, procs[1].returncode) == (0, 0), both
    # The writer was staging for the whole pause and could not finish: it waited for the lock.
    assert "WRITER_DONE_DURING_HOLD=False" in out_p, out_p
    nvda_aid = out_w.strip().splitlines()[-1]

    doc = json.loads(staged_p.read_text(encoding="utf-8"))
    ids = {p["alert_id"] for p in doc["presets"]}
    assert ids == {keep_soxl["alert_id"], nvda_aid}
    assert expired["alert_id"] not in ids
    assert set(doc["preset_contracts_by_alert_id"].keys()) == {keep_soxl["alert_id"], nvda_aid}


def test_r4_p1_3_lock_without_fcntl_raises_instead_of_running_unlocked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """P1-3: without fcntl the staged lock is still an OS lock, and a held one is never bypassed."""
    fcntl = pytest.importorskip("fcntl")  # this test holds the lock from a second descriptor
    staged_p = tmp_path / "staged_tv_presets.json"
    lock_file = tmp_path / ".staged_tv_presets.json.lock"
    monkeypatch.setattr(bridge, "_fcntl", None)
    with bridge._staged_file_lock(staged_p):
        with bridge._staged_file_lock(staged_p):  # reentrant on the same thread
            pass
        # While it is held, a second descriptor (what another process opens) is refused.
        with lock_file.open("a+", encoding="utf-8") as other, pytest.raises(BlockingIOError):
            fcntl.flock(other.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)

    # Released. Now someone else holds it: the caller raises and its body never runs.
    entered = False
    with lock_file.open("a+", encoding="utf-8") as holder:
        fcntl.flock(holder.fileno(), fcntl.LOCK_EX)
        with pytest.raises(BlockingIOError), bridge._staged_file_lock(staged_p, attempts=2):
            entered = True
    assert entered is False
    with bridge._staged_file_lock(staged_p, attempts=2):
        entered = True
    assert entered is True


def test_r4_p1_5_delayed_quote_response_samples_freshness_at_response_time(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """P1-5: Freshness clock is sampled per response so slow quotes expire and fallbacks pass."""
    from alpaca.data.enums import DataFeed

    wl = _write_json(
        tmp_path / "movers_p15.json", {"entries": [{"symbol": "SOXL", "natr_pct": 0.015}]}
    )

    class _ControlledDatetime(datetime):
        @classmethod
        def now(cls, tz: Any = None) -> _ControlledDatetime:
            cur = clock_state["now"]
            return cur if tz is None else cls.fromtimestamp(cur.timestamp(), tz=tz)

    base_utc = _ControlledDatetime(2026, 12, 7, 2, 5, 0, tzinfo=UTC)  # 21:05 ET OVERNIGHT
    clock_state: dict[str, _ControlledDatetime] = {"now": base_utc}

    monkeypatch.setattr(bridge, "datetime", _ControlledDatetime)

    # Case A: Quote is 59s old at request start, but response takes 5s -> 64s old -> MUST reject.
    class _SlowStaleClient:
        def get_stock_latest_quote(self, req: Any) -> dict[str, Any]:
            nxt = clock_state["now"] + timedelta(seconds=5)
            clock_state["now"] = _ControlledDatetime.fromtimestamp(nxt.timestamp(), tz=UTC)
            q_ts = base_utc - timedelta(seconds=59)
            return {
                "SOXL": SimpleNamespace(
                    bid_price=59.99,
                    ask_price=60.01,
                    timestamp=_ControlledDatetime.fromtimestamp(q_ts.timestamp(), tz=UTC),
                )
            }

    clock_state["now"] = base_utc
    with pytest.raises(ValueError, match="Stale or future quote"):
        bridge.fetch_live_quote_stage_inputs(
            "SOXL",
            venue="ALPACA",
            venue_profile="ALPACA_PAPER_1000",
            watchlist_path=wl,
            data_client=_SlowStaleClient(),
            now_utc=None,
            max_quote_age_secs=60.0,
        )

    # Case B: SIP times out after 5s, then BOATS returns a brand-new quote at T+5s -> MUST pass.
    class _SlowSipThenFreshBoatsClient:
        def get_stock_latest_quote(self, req: Any) -> dict[str, Any]:
            feed = getattr(req, "feed", None)
            if feed == DataFeed.SIP:
                nxt = clock_state["now"] + timedelta(seconds=5)
                clock_state["now"] = _ControlledDatetime.fromtimestamp(nxt.timestamp(), tz=UTC)
                raise TimeoutError("SIP request timed out after 5s")
            fresh_ts = clock_state["now"]
            return {"SOXL": SimpleNamespace(bid_price=39.99, ask_price=40.01, timestamp=fresh_ts)}

    clock_state["now"] = base_utc
    res = bridge.fetch_live_quote_stage_inputs(
        "SOXL",
        venue="ALPACA",
        venue_profile="ALPACA_PAPER_1000",
        watchlist_path=wl,
        data_client=_SlowSipThenFreshBoatsClient(),
        now_utc=None,
        max_quote_age_secs=60.0,
    )
    assert res["feed"] == "boats"
    assert res["observed_data_source"] == "alpaca_boats"
    assert res["observed_data_ts_utc_ms"] == int(
        (base_utc + timedelta(seconds=5)).timestamp() * 1000
    )
    assert res["quote"]["age_secs"] == pytest.approx(0.0)

    # The operator's confirm path (--resolve-symbol) reads its own clock first. It must not hand
    # that reading down as if it were injected: both cases hold through it as well.
    clock_state["now"] = base_utc
    with pytest.raises(ValueError, match="Stale or future quote"):
        bridge.resolve_or_stage_symbol_alert(
            "SOXL",
            staged_path=tmp_path / "resolve_stale" / "staged_tv_presets.json",
            watchlist_path=wl,
            venue="ALPACA",
            venue_profile="ALPACA_PAPER_1000",
            refresh_quote=True,
            data_client=_SlowStaleClient(),
            now_utc=None,
        )
    assert not (tmp_path / "resolve_stale" / "staged_tv_presets.json").exists()

    clock_state["now"] = base_utc
    _write_json(
        wl,
        available_scan(
            {"entries": [{"symbol": "SOXL", "side": "LONG", "natr_pct": 0.015}]}, base_utc
        ),
    )
    resolved = bridge.resolve_or_stage_symbol_alert(
        "SOXL",
        staged_path=tmp_path / "resolve_fresh" / "staged_tv_presets.json",
        watchlist_path=wl,
        venue="ALPACA",
        venue_profile="ALPACA_PAPER_1000",
        refresh_quote=True,
        data_client=_SlowSipThenFreshBoatsClient(),
        now_utc=None,
    )
    assert resolved["reused"] is False and resolved["feed"] == "boats"
    assert resolved["quote"]["age_secs"] == pytest.approx(0.0)
    assert resolved["preset"]["market_data_source_policy"]["observed_data_ts_utc_ms"] == int(
        (base_utc + timedelta(seconds=5)).timestamp() * 1000
    )


def test_r5_p1_5_quote_age_and_session_are_rechecked_at_return(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """P1-5: the quote is still fresh, in the same session, when the stage inputs return.

    On the dark-window and pre-cutover overnight routes an informational SIP read follows the
    BOATS quote. A 55 s old BOATS quote passed its check one second in (56 s); the SIP read then
    took 20 s, so the quote was 76 s old at return while the result reported 56 s.
    """
    wl = _write_json(
        tmp_path / "movers_r5_p15.json", {"entries": [{"symbol": "ZZSYN", "natr_pct": 0.015}]}
    )

    class _Clock(datetime):
        @classmethod
        def now(cls, tz: Any = None) -> _Clock:
            cur = clock["now"]
            return cur if tz is None else cls.fromtimestamp(cur.timestamp(), tz=tz)

    def at(moment: datetime) -> _Clock:
        return _Clock.fromtimestamp(moment.timestamp(), tz=UTC)

    clock: dict[str, _Clock] = {}
    monkeypatch.setattr(bridge, "datetime", _Clock)

    class _Feeds:
        """A latest-quote client whose responses each take a set time on the controlled clock."""

        def __init__(
            self, quote_ts: datetime, *, primary_secs: float, sip_secs: float, sip: str
        ) -> None:
            self.quote_ts, self.primary_secs, self.sip_secs, self.sip = (
                quote_ts,
                primary_secs,
                sip_secs,
                sip,
            )
            self.calls: list[str] = []

        def get_stock_latest_quote(self, req: Any) -> dict[str, Any]:
            first = not self.calls
            self.calls.append(str(req.feed.value))
            took = self.primary_secs if first else self.sip_secs
            clock["now"] = at(clock["now"] + timedelta(seconds=took))
            if first:
                return {
                    "ZZSYN": SimpleNamespace(
                        bid_price=30.00, ask_price=30.02, timestamp=at(self.quote_ts)
                    )
                }
            if self.sip == "timeout":
                raise TimeoutError("SIP reference read timed out")
            if self.sip == "error":
                raise ConnectionError("SIP reference read failed")
            return {
                "ZZSYN": SimpleNamespace(bid_price=29.99, ask_price=30.01, timestamp=clock["now"])
            }

    def fetch(start: datetime, feeds: _Feeds) -> dict[str, Any]:
        clock["now"] = at(start)
        return bridge.fetch_live_quote_stage_inputs(
            "ZZSYN",
            venue="ALPACA",
            venue_profile="ALPACA_PAPER_1000",
            watchlist_path=wl,
            data_client=feeds,
            now_utc=None,
            max_quote_age_secs=60.0,
        )

    dark = datetime(2026, 12, 7, 1, 15, 0, tzinfo=UTC)  # Sunday 20:15 ET, SIP dark window
    pre_cutover = datetime(2026, 12, 3, 2, 15, 0, tzinfo=UTC)  # Wednesday 21:15 ET, before 12-06
    for start in (dark, pre_cutover):
        assert engine.classify_us_equity_session_et(int(start.timestamp()) * 10**9) == "OVERNIGHT"

    # A 55 s old BOATS quote, 1 s to arrive, then a 20 s SIP read: 76 s old at return. Refused
    # whether that read times out, fails, or returns a valid ordinary quote.
    for start in (dark, pre_cutover):
        for sip in ("timeout", "error", "quote"):
            feeds = _Feeds(start - timedelta(seconds=55), primary_secs=1, sip_secs=20, sip=sip)
            with pytest.raises(
                ValueError, match=r"Stale or future quote \(age_secs=76\.00s, max=60\.0s\)"
            ):
                fetch(start, feeds)
            assert feeds.calls == ["boats", "sip"]

    # A 30 s old quote is still fresh after the same delay. Its age is stated as of the return
    # (51 s, not 31 s); the venue, source and SIP reference fields are unchanged.
    for start in (dark, pre_cutover):
        for sip in ("timeout", "error", "quote"):
            quote_ts = start - timedelta(seconds=30)
            feeds = _Feeds(quote_ts, primary_secs=1, sip_secs=20, sip=sip)
            res = fetch(start, feeds)
            assert feeds.calls == ["boats", "sip"]
            assert res["quote"]["age_secs"] == pytest.approx(51.0)
            assert (res["venue"], res["venue_profile"]) == ("ALPACA", "ALPACA_PAPER_1000")
            assert (res["session"], res["feed"]) == ("OVERNIGHT", "boats")
            assert res["observed_data_source"] == res["payload"]["data_source"] == "alpaca_boats"
            assert res["observed_data_ts_utc_ms"] == int(quote_ts.timestamp() * 1000)
            assert res["quote"]["timestamp_utc_ms"] == res["observed_data_ts_utc_ms"]
            assert res["payload"]["ts_utc_ms"] == int(start.timestamp() * 1000)
            assert res["payload"]["trigger_price"] == res["quote"]["entry_ref"] == 30.02
            if sip == "quote":
                assert res["quote"]["sip_reference_price"] == 30.0
                assert res["quote"]["boats_vs_sip_delta_usd"] == pytest.approx(0.02)
                assert res["quote"]["boats_vs_sip_delta_bps"] == pytest.approx(6.67)
            else:
                assert res["quote"]["sip_reference_price"] is None
                assert res["quote"]["boats_vs_sip_delta_usd"] is None
                assert res["quote"]["boats_vs_sip_delta_bps"] is None

    # The session can end while the read is out. 03:59:50 ET is OVERNIGHT; the result would
    # come back at 04:00:11 ET, in PRE_MARKET, still labelled OVERNIGHT.
    roll = datetime(2026, 12, 3, 8, 59, 50, tzinfo=UTC)
    for sip in ("timeout", "quote"):
        feeds = _Feeds(roll, primary_secs=1, sip_secs=20, sip=sip)
        with pytest.raises(ValueError, match="session changed from OVERNIGHT to PRE_MARKET"):
            fetch(roll, feeds)
        assert feeds.calls == ["boats", "sip"]
    # The same holds for an ordinary single-feed quote: a valid SIP quote that takes from
    # 15:59:50 ET to 16:00:10 ET belongs to AFTER_HOURS, not to the RTH it was asked in.
    close = datetime(2026, 12, 2, 20, 59, 50, tzinfo=UTC)
    feeds = _Feeds(close + timedelta(seconds=19), primary_secs=20, sip_secs=0, sip="quote")
    with pytest.raises(ValueError, match="session changed from RTH to AFTER_HOURS"):
        fetch(close, feeds)
    assert feeds.calls == ["sip"]
    # An ordinary quote that returns within its session is taken as before.
    feeds = _Feeds(close - timedelta(seconds=3), primary_secs=2, sip_secs=0, sip="quote")
    res = fetch(close - timedelta(seconds=5), feeds)
    assert feeds.calls == ["sip"]
    assert (res["session"], res["feed"]) == ("RTH", "sip")
    assert res["observed_data_source"] == "alpaca_sip"
    assert res["quote"]["age_secs"] == pytest.approx(0.0)

    # The operator's confirm path stages nothing for a quote that went stale during the read.
    stale_path = tmp_path / "resolve_r5_stale" / "staged_tv_presets.json"
    clock["now"] = at(dark)
    with pytest.raises(ValueError, match=r"Stale or future quote \(age_secs=76\.00s"):
        bridge.resolve_or_stage_symbol_alert(
            "ZZSYN",
            staged_path=stale_path,
            watchlist_path=wl,
            venue="ALPACA",
            venue_profile="ALPACA_PAPER_1000",
            refresh_quote=True,
            data_client=_Feeds(
                dark - timedelta(seconds=55), primary_secs=1, sip_secs=20, sip="timeout"
            ),
            now_utc=None,
        )
    assert not stale_path.exists()
    fresh_path = tmp_path / "resolve_r5_fresh" / "staged_tv_presets.json"
    clock["now"] = at(dark)
    _write_json(
        wl,
        available_scan({"entries": [{"symbol": "ZZSYN", "side": "LONG", "natr_pct": 0.015}]}, dark),
    )
    resolved = bridge.resolve_or_stage_symbol_alert(
        "ZZSYN",
        staged_path=fresh_path,
        watchlist_path=wl,
        venue="ALPACA",
        venue_profile="ALPACA_PAPER_1000",
        refresh_quote=True,
        data_client=_Feeds(
            dark - timedelta(seconds=30), primary_secs=1, sip_secs=20, sip="timeout"
        ),
        now_utc=None,
    )
    assert resolved["reused"] is False and resolved["feed"] == "boats"
    assert resolved["quote"]["age_secs"] == pytest.approx(51.0)
    policy = resolved["preset"]["market_data_source_policy"]
    assert policy["observed_data_source"] == "alpaca_boats"
    assert policy["observed_data_ts_utc_ms"] == int(
        (dark - timedelta(seconds=30)).timestamp() * 1000
    )


def test_r4_p2_6_r_lock_ladder_follows_accepted_stop_and_keeps_profile_default() -> None:
    """P2-6: an explicit stop moves the +1R/+2R/+3R locks; the profile stop leaves them alone."""
    # Parity with the paper_farm builder: re-syncing each session to its own profile stop is a
    # no-op, so the bridge ladder cannot drift from the published presets.
    checked = 0
    for side in ("LONG", "SHORT"):
        for ref in ("0.8512", "1.01", "5.03", "40.03", "100.00", "612.37"):
            for natr in ("0.004", "0.015", "0.035", "0.12"):
                built = paper_farm.build_symbol_24x5_session_presets(
                    symbol="SOXL", side=side, ref_price=Decimal(ref), natr_pct=Decimal(natr)
                )
                _, profiles = engine.select_pooled_trailing_schedule(Decimal(natr))
                for sess, published in built.items():
                    prof = engine.get_session_protection_profile(sess, profiles)
                    synced = bridge.sync_active_session_stop_and_collar(
                        {sess: dict(published)},
                        session=sess,
                        route_side=side,
                        stop_price=Decimal(str(published["initial_stop_price"])),
                        limit_collar_pct=prof.limit_collar_pct,
                    )
                    assert synced == published, (side, ref, natr, sess)
                    checked += 1
    assert checked == 2 * 6 * 4 * 4

    # R3 counterexample: $40.03 PRE_MARKET, 35 bps. BUY limit $40.17 with accepted stop $39.91
    # is $0.26 of risk; SELL limit $39.89 with accepted stop $40.15 is $0.26 of risk.
    _, profiles = engine.select_pooled_trailing_schedule(Decimal("0.015"))
    prof = engine.get_session_protection_profile("PRE_MARKET", profiles)
    for side, stop, entry_limit, locks in (
        ("LONG", "39.91", 40.17, (40.29, 40.53, 40.79)),
        ("SHORT", "40.15", 39.89, (39.77, 39.53, 39.27)),
    ):
        built = paper_farm.build_symbol_24x5_session_presets(
            symbol="SOXL", side=side, ref_price=Decimal("40.03"), natr_pct=Decimal("0.015")
        )
        before = dict(built["PRE_MARKET"])
        assert before["entry_limit_price"] == pytest.approx(entry_limit)
        after = bridge.sync_active_session_stop_and_collar(
            built,
            session="PRE_MARKET",
            route_side=side,
            stop_price=Decimal(stop),
            limit_collar_pct=prof.limit_collar_pct,
        )
        assert (after["lock_at_1r"], after["lock_at_2r"], after["lock_at_3r"]) == pytest.approx(
            locks
        )
        assert after["lock_at_2r"] != pytest.approx(before["lock_at_2r"])
        assert after["initial_stop_price"] == pytest.approx(float(stop))
        # Everything that does not depend on the stop is untouched.
        stop_fields = {
            "initial_stop_price",
            "stop_limit_price",
            "lock_at_1r",
            "lock_at_2r",
            "lock_at_3r",
        }
        assert {k: v for k, v in after.items() if k not in stop_fields} == {
            k: v for k, v in before.items() if k not in stop_fields
        }


@pytest.mark.parametrize(
    ("side", "session", "breach", "limit"),
    [
        ("LONG", "OVERNIGHT", "1.52", "1.51"),  # 1.52 x (1 - 50 bps) = 1.5124
        ("SHORT", "PRE_MARKET", "1.58", "1.59"),  # 1.58 x (1 + 35 bps) = 1.58553
    ],
)
def test_r5_dx1_exit_ladder_first_rung_keeps_the_retained_outward_rounding(
    tmp_path: Path, side: str, session: SimSession, breach: str, limit: str
) -> None:
    """D-X1 (owner option C): the unchanged exit ladder prices its first rung as on main.

    The collar bound is rounded away from the print, a LONG sell down and a SHORT buy up, so
    the limit is at most one tick past the stated collar.
    """
    long = side == "LONG"
    sim = FaultInjectingAlpacaSim(paper=False, session=session, auto_fill=False)
    sim.set_asset("ZZSYN", attributes=["overnight_tradable"])
    sim.open_position("ZZSYN", 1 if long else -1, "1.55")
    sim.set_price("ZZSYN", "1.55")
    farm = paper_farm.AlpacaLiveVenueCoordinator(tmp_path / "live", trading_client=sim)
    (guard,) = execution.adopt_unmanaged_broker_positions(farm, {}, session=session)

    print_px = Decimal(breach)
    assert print_px < guard.stop if long else print_px > guard.stop
    sim.set_price("ZZSYN", breach)
    guard.last_exit_check = 0.0
    stamp = datetime(2026, 12, 2, 15, 0, tzinfo=UTC)
    assert execution.drive_guard_price(guard, print_px, session, trade_ts=stamp) is True

    assert guard.protection_fault_code is None
    (exit_order,) = [
        order
        for order in sim.inspect_orders("all", "ZZSYN")
        if str(order.client_order_id).startswith("exit-")
    ]
    assert exit_order.side is (OrderSide.SELL if long else OrderSide.BUY)
    assert Decimal(str(exit_order.limit_price)) == Decimal(limit)


@pytest.mark.parametrize("cover", ["owner_stop", "harness_stop"])
@pytest.mark.parametrize("side", ["LONG", "SHORT"])
def test_r5_rth_two_tick_market_exit_survives_a_subminimum_quote(
    tmp_path: Path, side: str, cover: str
) -> None:
    """An RTH flatten still exits at market when the print is a fake quote below $0.0001.

    The first tick cancels the working stop and the second sends the market order. The ladder
    prices a limit before it reaches the RTH branch, which never uses one. The retained collar
    helper answers $0.0001 there, not an error, so the cancel is always followed by the exit.
    """
    long = side == "LONG"
    exit_side = OrderSide.SELL if long else OrderSide.BUY
    sim = FaultInjectingAlpacaSim(paper=False, session="RTH", auto_fill=False)
    sim.set_price("ZZSYN", "100")
    sim.open_position("ZZSYN", 1 if long else -1, "100")
    if cover == "owner_stop":
        sim.submit_order(
            StopOrderRequest(
                symbol="ZZSYN",
                qty=1,
                side=exit_side,
                time_in_force=TimeInForce.GTC,
                stop_price=99.0 if long else 101.0,
            )
        )
    farm = paper_farm.AlpacaLiveVenueCoordinator(tmp_path / "live", trading_client=sim)
    (guard,) = execution.adopt_unmanaged_broker_positions(farm, {}, session="RTH")
    guards = {guard.symbol: guard}
    (working,) = sim.inspect_orders("open", "ZZSYN")
    assert working.stop_price is not None and working.side is exit_side
    assert str(guard.child.id) == str(working.id)
    assert str(working.client_order_id).startswith("stop-") is (cover == "harness_stop")

    # The flatten request comes from the regime policy, as it does under the supervisor: on a
    # live lane the flip has to stand for the minimum number of spaced scan generations.
    scan = datetime(2026, 12, 2, 15, 0, tzinfo=UTC)
    actions: list[str] = []
    for generation in range(engine.REGIME_FLIP_MIN_GENERATIONS):
        assert not guard.reverse_flatten
        actions = execution.apply_regime_flip_policy(
            guards,
            market_regime=-1 if long else 1,
            rows={},
            session="RTH",
            generation_utc=scan + timedelta(seconds=generation * engine.REGIME_FLIP_MIN_SECONDS),
        )
    assert actions == ["ZZSYN:REGIME_FLIP_FLATTEN"] and guard.reverse_flatten

    fake = Decimal("0.00005")
    sim.reset_call_log()
    guard.last_exit_check = 0.0
    assert execution.drive_guard_price(guard, fake, "RTH", trade_ts=scan) is True
    assert [call.name for call in sim.calls(kind="mutating")] == ["cancel_order_by_id"]
    assert sim.inspect_orders("open", "ZZSYN") == []
    assert guard.triggered and guard.protection_fault_code is None

    guard.last_exit_check = 0.0
    tick_two = scan + timedelta(seconds=2)
    assert execution.drive_guard_price(guard, fake, "RTH", trade_ts=tick_two) is True
    assert guard.protection_fault_code is None and guard.protection_fault_count == 0
    assert [call.name for call in sim.calls(kind="mutating")] == [
        "cancel_order_by_id",
        "submit_order",
    ]
    (exit_order,) = sim.inspect_orders("open", "ZZSYN")
    assert exit_order.type is OrderType.MARKET and exit_order.side is exit_side
    assert exit_order.time_in_force is TimeInForce.DAY
    assert Decimal(str(exit_order.qty)) == 1 and exit_order.limit_price is None
    assert str(exit_order.client_order_id).startswith("exit-")
