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

import hashlib
import http.client
import importlib
import json
import os
import re
import shutil
import subprocess
import sys
from collections.abc import Mapping
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from zoneinfo import ZoneInfo

import duckdb
import polars as pl
import pytest
from pydantic import ValidationError
from scripts import build_persymbol_e2e_manifest as persymbol_mod
from scripts import nautilus_mcp_server as mcp_mod
from scripts import refresh_live_tier1_telemetry as telemetry_mod
from scripts import run_multi_runtime_convergence as convergence_mod

from tier0_sota import engine, risk
from tier0_sota.live import merit, paper_farm, performance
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
    data_source: str = "tradingview_pine_v6",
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
        staged_path=tv_pack / "staged_tv_presets.json",
        watchlist_path=manifests / "live_whole_market_movers_manifest.json",
        venue="ALPACA",
        live_intake=False,
    )
    assert staged["symbol"] == "SOXL"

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
    dossier_doc = {
        "schema_version": merit.DOSSIER_SCHEMA,
        "generated_at_utc": (now_utc - timedelta(hours=1)).isoformat(),
        "hypothesis_id": hyp_id,
        "prewall_cutoff_iso": "2026-10-15",
        "paper_only": True,
        "live_execution_enabled": False,
        "dry_run": dry_run,
        "risk_kernel_sha256": EXPECTED_RISK_SHA256,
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


# ================================================================================================
# TIER 1 — Category-Partition Normal & BVA Valid Cases (42 cases, >= 5 per F1..F8)
# ================================================================================================


def test_tier1_f1_resolve_alpaca_paper_default_200() -> None:
    assert paper_farm.resolve_alpaca_paper_venue_profile(env={"TIER0_ALPACA_RPM": ""}) == (
        "ALPACA_PAPER_200",
        200,
    )
    assert paper_farm.resolve_alpaca_paper_venue_profile(env={}) == ("ALPACA_PAPER_200", 200)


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
    # Capability-gated check for M1 top-level scalar counts once merged
    for count_key, dict_key in (
        ("postwall_paper_tca_symbols", "postwall_paper_tca_by_symbol"),
        ("tca_parity_symbols", "per_symbol_tca_parity"),
        ("live_tier1_symbols", "per_symbol_live_tier1"),
        ("tv_staged_symbols", "per_symbol_tv_staged"),
    ):
        if count_key in doc:
            assert isinstance(doc[count_key], int)
            assert doc[count_key] == len(doc[dict_key])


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


def test_tier1_f4_workflow_manifest_schema_contract_if_present_or_spec() -> None:
    # Verifies M1 workflow_manifest module contract when present, or ARCHITECTURE_MANIFEST SSOT
    wf_path = REPO_ROOT / "src" / "tier0_sota" / "live" / "workflow_manifest.py"
    if wf_path.is_file():
        workflow_manifest = importlib.import_module("tier0_sota.live.workflow_manifest")
        assert workflow_manifest.SCHEMA_VERSION == "tier0.1000rpm-lossless-workflow.v1"
    else:
        arch = json.loads((REPO_ROOT / "ARCHITECTURE_MANIFEST.json").read_text("utf-8"))
        assert arch["risk_kernel"]["sha256"] == EXPECTED_RISK_SHA256
        assert "tests/test_e2e_1000rpm_ecosystem_resolution.py" in arch["repository_files"]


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


def test_tier1_f5_mcp_stage_semi_auto_preset_forces_qty1_and_unconfirmed(tmp_path: Path) -> None:
    staged_file = tmp_path / "staged.json"
    res = mcp_mod.stage_semi_auto_order_preset(
        symbol="SOXL",
        side="BUY",
        session="OVERNIGHT",
        qty=1,
        staged_path=str(staged_file),
        venue="ALPACA",
        venue_profile="ALPACA_PAPER_1000",
    )
    assert res["ok"] is True
    assert res["qty"] == 1
    assert res["semi_auto_confirmed"] is False
    assert res["paper_only"] is True
    assert res["live_execution_enabled"] is False
    assert staged_file.is_file()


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
    assert out["ok"] is True and out["staged_count"] == 1
    assert staged.is_file()
    audit_db = tmp_path / "tv_sota_pack" / "tv_half_auto_audit.duckdb"
    assert audit_db.is_file()
    assert (tmp_path / "tv_sota_pack" / "tv_staged_presets.parquet").is_file()
    with duckdb.connect(str(audit_db), read_only=True) as con:
        rows = con.execute(
            "SELECT symbol, qty, semi_auto_confirmed FROM tv_staged_presets"
        ).fetchall()
        assert rows == [("SOXL", 1, False)]


def test_tier1_f5_tickets_preset_setup_microstructure_bva_passes(tmp_path: Path) -> None:
    now_ovn = datetime(2026, 11, 30, 3, 1, 0, tzinfo=UTC)  # 22:01 ET Sun OVERNIGHT
    manifests = tmp_path / "manifests"
    out_dir = manifests / "tv_sota_pack"
    manifests.mkdir(parents=True, exist_ok=True)
    _write_json(
        manifests / "live_whole_market_movers_manifest.json",
        {
            "schema_version": "tier0.live-whole-market-movers.v1",
            "generated_at_utc": now_ovn.isoformat(),
            "feed_sources": ["alpaca_boats", "alpaca_sip"],
            "macro_regime": {"regime": 1},
            "entries": [
                {
                    "symbol": "SOXL",
                    "last_price": 10.00,  # BVA exact min_val=10.0
                    "spread_bps": 35.0,  # BVA exact max off-hours spread=35.0
                    "natr_pct": 0.015,
                    "session_move_pct": 5.5,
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


def test_tier1_f6_refresh_live_tier1_telemetry_assert_sanitized_clean_payload() -> None:
    clean_payload = {
        "schema_version": "tier0.live-account-tier1-telemetry.v1",
        "read_only": True,
        "orders_placed": 0,
        "live_execution_enabled": False,
        "risk_kernel_sha256": EXPECTED_RISK_SHA256,
        "live_unprotected_shares_count": 0,
    }
    telemetry_mod._assert_sanitized(json.dumps(clean_payload))


def test_tier1_f6_aggregate_paper_farm_performance_tracks_1000rpm_and_fallback_200(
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
            "equity": 100000.0,
        },
    )
    doc = performance.aggregate_paper_farm_performance(manifest_dir=manifests)
    lanes = doc["per_lane"]
    assert lanes["ALPACA_PA1"]["venue_profile"] == "ALPACA_PAPER_1000"
    assert lanes["ALPACA_PA1"]["rate_budget_max_rpm"] == 1000
    assert lanes["ALPACA_PA1"]["exit_reserve_rpm"] == 100
    # PA2 without explicit venue_profile falls back to ALPACA_PAPER_200/200/20 on current main
    # or ALPACA_PAPER_1000 if M1 changes default fallback — both are explicit valid profiles
    assert lanes["ALPACA_PA2"]["venue_profile"] in {"ALPACA_PAPER_200", "ALPACA_PAPER_1000"}
    assert lanes["ALPACA_PA2"]["paper_only"] is True
    assert lanes["ALPACA_PA2"]["live_execution_enabled"] is False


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


def test_tier1_f8_ast_grep_scan_zero_violations() -> None:
    sg = shutil.which("ast-grep")
    if sg is None:
        pytest.skip("ast-grep binary unavailable in PATH")
    proc = subprocess.run(
        [sg, "scan", "--config", str(REPO_ROOT / "sgconfig.yml")],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
        timeout=60.0,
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
            live_intake=True,
        )


def test_tier2_f3_tickets_preset_setup_skips_spread_above_session_cap(tmp_path: Path) -> None:
    rth_now = datetime(2026, 11, 30, 15, 5, 0, tzinfo=UTC)
    ovn_now = datetime(2026, 11, 30, 3, 5, 0, tzinfo=UTC)
    for idx, (ts, spread) in enumerate(((rth_now, 12.1), (ovn_now, 35.1))):
        sub = tmp_path / f"case_{idx}"
        manifests = sub / "manifests"
        manifests.mkdir(parents=True, exist_ok=True)
        _write_json(
            manifests / "live_whole_market_movers_manifest.json",
            {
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
    if proc.returncode == 0:
        out = json.loads(proc.stdout)
        assert out["live_execution_enabled"] is False
        assert all(not info["live_entry_eligible"] for info in out["legs"].values())
    else:
        assert proc.returncode != 0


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
        {"reentry_cooldown_secs": 59},
    )
    for bad in bad_overrides:
        candidate = _sample_tv_alert()
        candidate.update(bad)
        with pytest.raises((ValidationError, ValueError)):
            bridge.TvAlertV1.model_validate(candidate)


def test_tier2_f5_refuse_live_endpoints_blocks_forbidden_ports_and_live_alpaca_urls() -> None:
    for port in FORBIDDEN_LIVE_PORTS:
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


def test_tier2_f6_refresh_live_tier1_telemetry_sanitization_rejects_uuids_and_keys() -> None:
    bad_samples = (
        json.dumps({"id": "12345678-1234-5678-1234-567812345678"}),
        json.dumps({"key": "PK" + "TESTKEY12345678"}),
        json.dumps({"acct": "DU" + "1234567"}),
        json.dumps({"num": "123456789"}),
        json.dumps({"account_id": "redacted"}),
    )
    for sample in bad_samples:
        with pytest.raises(ValueError, match="Sanitization failure"):
            telemetry_mod._assert_sanitized(sample)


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


def test_tier2_f8_merit_read_evidence_handles_missing_dir_cleanly(tmp_path: Path) -> None:
    ev = merit._read_evidence(tmp_path / "does_not_exist")
    assert ev.dossier.found is False
    assert ev.stage4.found is False
    assert ev.reconciliation.found is False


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
                "feed_sources": ["alpaca_boats"],
                "macro_regime": {"regime": 1},
                "entries": [
                    {
                        "symbol": "SOXL",
                        "last_price": 38.50,
                        "spread_bps": 12.0,
                        "natr_pct": 0.015,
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
            staged_path=staged,
            watchlist_path=wl,
            venue="ALPACA",
            live_intake=True,
        )
    res = mcp_mod.stage_semi_auto_order_preset(
        payload=_sample_tv_alert(),
        staged_path=str(staged),
        watchlist_path=str(wl),
        venue="ALPACA",
        venue_profile="ALPACA_PAPER_1000",
        live_intake=False,
    )
    assert res["ok"] is True and res["qty"] == 1 and res["semi_auto_confirmed"] is False
    with duckdb.connect(
        str(tmp_path / "tv_sota_pack" / "tv_half_auto_audit.duckdb"), read_only=True
    ) as con:
        rows = con.execute("SELECT qty, semi_auto_confirmed FROM tv_staged_presets").fetchall()
        assert rows == [(1, False)]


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
            "schema_version": "tier0.live-whole-market-movers.v1",
            "generated_at_utc": ovn_now.isoformat(),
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
    if wf_file.is_file():
        wf = json.loads(wf_file.read_text("utf-8"))
        assert wf["schema_version"] == "tier0.1000rpm-lossless-workflow.v1"
        assert wf["risk_kernel_sha256"] == EXPECTED_RISK_SHA256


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
    st_health, health = _http_get_json("127.0.0.1", 6900, "/health")
    assert st_health == 200 and health["ok"] is True and health["zero_self_built_charts"] is True

    st_widgets, widgets = _http_get_json("127.0.0.1", 6900, "/widgets.json")
    assert st_widgets == 200 and len(widgets) >= 20

    st_pf, pf = _http_get_json("127.0.0.1", 6900, "/tier0/paper-farm")
    assert st_pf == 200 and isinstance(pf, list) and len(pf) == 4
    for row in pf:
        assert row["paper_only"] is True
        assert row["live_execution_enabled"] is False
        if str(row.get("account", "")).startswith("ALPACA_PA"):
            assert row["max_rpm"] == 1000

    st_t1, t1 = _http_get_json("127.0.0.1", 6900, "/tier0/finos-live-tier1")
    assert st_t1 == 200 and isinstance(t1, dict) and "rowData" in t1


@pytest.mark.skipif(not _LIVE_ENABLED, reason="Requires TIER0_E2E_LIVE=1")
def test_live_ecosystem_f6_f7_mcp_live_tier_status_and_telemetry_sanitized() -> None:
    telemetry_path = LIVE_DATA_ROOT / "manifests" / "live_account_tier1_telemetry_manifest.json"
    raw_text = telemetry_path.read_text("utf-8")
    telemetry_mod._assert_sanitized(raw_text)
    telemetry_doc = json.loads(raw_text)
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
                assert f":{port}" not in ss_proc.stdout
        systemctl_bin = shutil.which("systemctl")
        if systemctl_bin is not None:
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
    manifests = LIVE_DATA_ROOT / "manifests"
    live_manifests = LIVE_DATA_ROOT / "live" / "manifests"
    wf = json.loads((manifests / "1000rpm_lossless_workflow_manifest.json").read_text("utf-8"))
    assert wf["schema_version"] == "tier0.1000rpm-lossless-workflow.v1"
    assert wf["risk_kernel_sha256"] == EXPECTED_RISK_SHA256

    live_cov = json.loads((live_manifests / "lossless_coverage_manifest.json").read_text("utf-8"))
    paper_cov = json.loads((manifests / "lossless_coverage_manifest.json").read_text("utf-8"))
    assert live_cov["unprotected_shares_count"] == 0
    assert paper_cov["unprotected_shares_count"] == 0
    assert paper_cov["entry_hold"]["held"] is False

    persym = json.loads((manifests / "persymbol_e2e_2020_2026_manifest.json").read_text("utf-8"))
    for key in (
        "postwall_paper_tca_symbols",
        "tca_parity_symbols",
        "live_tier1_symbols",
        "tv_staged_symbols",
    ):
        assert isinstance(persym[key], int)

    st_t1, t1 = _http_get_json("127.0.0.1", 6900, "/tier0/finos-live-tier1")
    assert st_t1 == 200
    assert isinstance(t1.get("rowData"), list)
